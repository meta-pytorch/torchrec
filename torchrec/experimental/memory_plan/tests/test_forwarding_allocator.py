#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Checks that the forwarding wrapper behaves like the native allocator.

The wrapper must be installed before CUDA initializes, so every case runs in a
fresh spawned process.
"""

import ctypes.util
import multiprocessing
import os
import queue as queue_module
import time
import traceback
import unittest
from typing import Any, Callable
from unittest import mock

import torch
from torchrec.experimental.memory_plan import forwarding

MIB: int = 1 << 20


def _run_child(
    body: Callable[[], None],
    queue: "multiprocessing.Queue[str]",
    install_first: bool,
) -> None:
    try:

        if install_first:
            result = forwarding.install()
            if result != forwarding.InstallResult.INSTALLED:
                raise AssertionError(f"install returned {result!r}")
        body()
        queue.put("")
    except BaseException:  # noqa: B036 report every child failure to the parent
        queue.put(traceback.format_exc())


def _child_result(proc: multiprocessing.process.BaseProcess, queue: Any) -> str:
    """The child's error text ("" if it passed); a child that dies without
    reporting (e.g. a segfault) is an error, not a 600 s queue timeout."""
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            return queue.get(timeout=5)
        except queue_module.Empty:
            if not proc.is_alive():
                try:
                    return queue.get(timeout=1)
                except queue_module.Empty:
                    return f"child exited with code {proc.exitcode} without a result"
    return "child timed out"


def _in_fresh_process(
    body: Callable[[], None],
    install_first: bool = True,
    env: dict[str, str] | None = None,
) -> str:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        proc = ctx.Process(target=_run_child, args=(body, queue, install_first))
        proc.start()
        error = _child_result(proc, queue)
        proc.join(timeout=60)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return error


def _counters() -> dict[str, int]:

    return forwarding.counters()


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _alloc_free_reaches_wrapper() -> None:

    _check(forwarding.is_installed(), "wrapper is not the current allocator")
    _check(forwarding.registry_is_wrapper(), "c10 registry is not the wrapper")
    before = _counters()["allocate"]
    x = torch.ones(4 * MIB, device="cuda")
    _check(_counters()["allocate"] > before, "allocation bypassed the wrapper")
    _check(torch.cuda.memory_allocated() >= x.nbytes, "allocated stat too low")
    del x
    torch.cuda.synchronize()
    _check(torch.cuda.memory_allocated() == 0, "memory not freed")


def _record_stream_reaches_wrapper() -> None:
    side = torch.cuda.Stream()
    x = torch.ones(MIB, device="cuda")
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        y = x * 2
    x.record_stream(side)
    _check(_counters()["record_stream"] >= 1, "record_stream bypassed wrapper")
    del x
    side.synchronize()
    _check(int(y.sum().item()) == 2 * MIB, "wrong result on side stream")


def _empty_cache_releases() -> None:
    x = torch.ones(16 * MIB, device="cuda")
    del x
    _check(torch.cuda.memory_reserved() > 0, "nothing cached")
    torch.cuda.empty_cache()
    _check(_counters()["empty_cache"] >= 1, "empty_cache bypassed wrapper")
    _check(torch.cuda.memory_reserved() == 0, "cache not released")


def _stats_and_snapshot() -> None:
    torch.cuda.memory._record_memory_history(max_entries=1000)
    x = torch.ones(8 * MIB, device="cuda")
    stats = torch.cuda.memory_stats()
    _check(stats["allocated_bytes.all.current"] >= x.nbytes, "allocated stat wrong")
    _check(
        torch.cuda.memory_reserved() >= torch.cuda.memory_allocated(),
        "reserved below allocated",
    )
    snap = torch.cuda.memory._snapshot()
    _check(len(snap["segments"]) > 0, "snapshot has no segments")
    traces = [e for dev in snap["device_traces"] for e in dev]
    _check(any(e["action"] == "alloc" for e in traces), "no alloc traces")
    torch.cuda.memory._record_memory_history(enabled=None)
    del x


def _cuda_graph_matches_eager() -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 512), torch.nn.ReLU(), torch.nn.Linear(512, 64)
    ).to("cuda")
    static_in = torch.randn(32, 256, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model(static_in)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = model(static_in)
    _check(_counters()["begin_allocate_to_pool"] >= 1, "capture pool bypassed")
    for _ in range(3):
        new_in = torch.randn(32, 256, device="cuda")
        static_in.copy_(new_in)
        graph.replay()
        torch.testing.assert_close(static_out, model(new_in))


def _mem_pool_routes_through_wrapper() -> None:
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        x = torch.ones(4 * MIB, device="cuda")
    _check(_counters()["begin_allocate_to_pool"] >= 1, "use_mem_pool bypassed")
    pool_segments = pool.snapshot()
    _check(len(pool_segments) > 0, "allocation not in the pool")
    del x


def _mem_pool_no_grow_falls_back() -> None:
    """An empty no_grow pool has no free block, so the allocation falls back
    to the default pool."""
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool, no_grow=True):
        x = torch.ones(4 * MIB, device="cuda")
    _check(_counters()["begin_allocate_to_pool"] >= 1, "use_mem_pool bypassed")
    _check(len(pool.snapshot()) == 0, "no_grow pool grew")
    _check(torch.cuda.memory_allocated() >= x.nbytes, "allocation not counted")
    del x


def _expandable_segments_honored() -> None:
    x = torch.ones(64 * MIB, device="cuda")
    segments = torch.cuda.memory._snapshot()["segments"]
    _check(
        any(s.get("is_expandable", False) for s in segments),
        "expandable_segments:True was not applied",
    )
    del x


def _two_devices() -> None:
    a = torch.ones(MIB, device="cuda:0")
    b = torch.ones(MIB, device="cuda:1")
    _check(torch.cuda.memory_allocated(1) >= b.nbytes, "device 1 stats wrong")
    _check(int((a.sum() + b.cpu().sum().to("cuda:0")).item()) == 2 * MIB, "bad sum")


def _bench_right_after_install() -> None:
    """Right after install nothing has initialized CUDA: the bench op does it."""
    ns = forwarding.bench_alloc_free(MIB, 10, False)
    raw = forwarding.counters()["raw_alloc"]
    if not (ns > 0 and raw >= 11):
        raise AssertionError(f"{ns} ns per alloc+free, {raw} raw allocations")


def _install_after_init() -> None:

    early = torch.ones(MIB, device="cuda")
    refused = forwarding.install()
    _check(
        refused == forwarding.InstallResult.REFUSED_INITIALIZED,
        f"expected a refusal, got {refused!r}",
    )
    _check(not forwarding.is_installed(), "refused install left wrapper active")
    forced = forwarding.install(allow_after_init=True)
    _check(forced == forwarding.InstallResult.INSTALLED, f"got {forced!r}")
    _check(not forwarding.registry_is_wrapper(), "late install wrote the registry")
    late = torch.ones(MIB, device="cuda")
    _check(_counters()["allocate"] >= 1, "late allocation bypassed wrapper")
    del early, late
    torch.cuda.synchronize()
    _check(torch.cuda.memory_allocated() == 0, "earlier allocation leaked")


def _refuses_a_non_native_backend() -> None:
    result = forwarding.install()
    _check(
        result == forwarding.InstallResult.REFUSED_BACKEND,
        f"expected a refusal, got {result!r}",
    )
    _check(not forwarding.is_installed(), "refused install changed the allocator")
    _check(not forwarding.registry_is_wrapper(), "refused install wrote the registry")
    _check(
        torch.cuda.get_allocator_backend() == "cudaMallocAsync",
        torch.cuda.get_allocator_backend(),
    )


def _later_swap_replaces_both_entry_points() -> None:
    """A swap before initialization, as CUDAPluggableAllocator does it, leaves
    neither the allocator nor the c10 registry on the wrapper. CUDA is never
    used afterwards, so libc's functions only stand in as the allocator's
    symbols."""
    _check(forwarding.registry_is_wrapper(), "pre-init install skipped the registry")
    other = torch.cuda.memory.CUDAPluggableAllocator(
        ctypes.util.find_library("c") or "libc.so.6", "malloc", "free"
    )
    torch.cuda.memory.change_current_allocator(other)
    _check(not forwarding.is_installed(), "allocator still on the wrapper")
    _check(not forwarding.registry_is_wrapper(), "registry still on the wrapper")


def _cuda_works_in_a_child_forked_after_install() -> None:
    pid = os.fork()
    if pid == 0:
        try:
            torch.ones(MIB, device="cuda")
            torch.cuda.synchronize()
            os._exit(0)
        except BaseException:  # noqa: B036 any failure is the exit code
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    _check(
        os.waitstatus_to_exitcode(status) == 0,
        "CUDA failed in a child forked after install",
    )


def _install_from_env_when_requested() -> None:
    result = forwarding.install_from_env()
    _check(result == forwarding.InstallResult.INSTALLED, f"got {result!r}")
    _check(forwarding.is_installed(), "wrapper is not the current allocator")


def _install_from_env_after_init() -> None:
    torch.ones(MIB, device="cuda")
    result = forwarding.install_from_env()
    _check(result == forwarding.InstallResult.INSTALLED, f"got {result!r}")
    _check(forwarding.is_installed(), "wrapper is not the current allocator")
    _check(not forwarding.registry_is_wrapper(), "late install wrote the registry")


def _install_from_env_not_requested() -> None:
    result = forwarding.install_from_env()
    _check(result == forwarding.InstallResult.NOT_REQUESTED, f"got {result!r}")
    _check(not forwarding.is_installed(), "installed without the setting")


class MissingExtensionTest(unittest.TestCase):
    def test_missing_extension_is_reported(self) -> None:
        missing = "/nonexistent/_memory_plan_ops.so"
        with (
            mock.patch.object(forwarding, "_PACKAGED_LIBRARY", missing),
            mock.patch.object(forwarding, "_BUCK_LIBRARY", missing),
            self.assertRaisesRegex(RuntimeError, "not built"),
        ):
            forwarding.ops.__wrapped__()

    def test_missing_extension_is_unavailable(self) -> None:
        missing = "/nonexistent/_memory_plan_ops.so"
        forwarding.ops.cache_clear()
        try:
            with (
                mock.patch.object(forwarding, "_PACKAGED_LIBRARY", missing),
                mock.patch.object(forwarding, "_BUCK_LIBRARY", missing),
            ):
                self.assertFalse(forwarding.available())
        finally:
            forwarding.ops.cache_clear()


@unittest.skipUnless(
    torch.cuda.is_available() and forwarding.available(),
    "needs a CUDA device and TorchRec's native memory plan extension, which "
    "the open-source build doesn't compile yet",
)
class ForwardingAllocatorTest(unittest.TestCase):
    def _assert_child_ok(self, error: str) -> None:
        self.assertEqual(error, "", msg=error)

    def test_counters_empty_before_install(self) -> None:
        self.assertFalse(forwarding.is_installed())
        self.assertFalse(forwarding.registry_is_wrapper())
        self.assertEqual(forwarding.counters(), {})

    def test_bench_right_after_install(self) -> None:
        self._assert_child_ok(_in_fresh_process(_bench_right_after_install))

    def test_bench_rejects_nonpositive_arguments(self) -> None:
        for nbytes, iters in ((0, 10), (MIB, 0), (-1, 10)):
            with self.assertRaisesRegex(RuntimeError, "positive"):
                forwarding.bench_alloc_free(nbytes, iters, False)

    def test_alloc_free_reaches_wrapper(self) -> None:
        self._assert_child_ok(_in_fresh_process(_alloc_free_reaches_wrapper))

    def test_record_stream_reaches_wrapper(self) -> None:
        self._assert_child_ok(_in_fresh_process(_record_stream_reaches_wrapper))

    def test_empty_cache_releases(self) -> None:
        self._assert_child_ok(_in_fresh_process(_empty_cache_releases))

    def test_stats_and_snapshot(self) -> None:
        self._assert_child_ok(_in_fresh_process(_stats_and_snapshot))

    def test_cuda_graph_matches_eager(self) -> None:
        self._assert_child_ok(_in_fresh_process(_cuda_graph_matches_eager))

    def test_mem_pool_routes_through_wrapper(self) -> None:
        self._assert_child_ok(_in_fresh_process(_mem_pool_routes_through_wrapper))

    def test_mem_pool_no_grow_falls_back(self) -> None:
        self._assert_child_ok(_in_fresh_process(_mem_pool_no_grow_falls_back))

    def test_expandable_segments_honored(self) -> None:
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        self._assert_child_ok(_in_fresh_process(_expandable_segments_honored, env=env))

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two CUDA devices")
    def test_two_devices(self) -> None:
        self._assert_child_ok(_in_fresh_process(_two_devices))

    def test_install_leaves_cuda_uninitialized(self) -> None:
        # The NVML check keeps this module's skipIf from initializing CUDA when
        # the child imports it.
        env = {"PYTORCH_NVML_BASED_CUDA_CHECK": "1"}
        self._assert_child_ok(
            _in_fresh_process(_cuda_works_in_a_child_forked_after_install, env=env)
        )

    def test_install_after_init(self) -> None:
        self._assert_child_ok(
            _in_fresh_process(_install_after_init, install_first=False)
        )

    def test_refuses_a_non_native_backend(self) -> None:
        env = {"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}
        self._assert_child_ok(
            _in_fresh_process(
                _refuses_a_non_native_backend, install_first=False, env=env
            )
        )

    def test_later_swap_replaces_both_entry_points(self) -> None:
        self._assert_child_ok(_in_fresh_process(_later_swap_replaces_both_entry_points))

    def test_install_from_env(self) -> None:
        env = {forwarding.BACKEND_ENV: "planned"}
        self._assert_child_ok(
            _in_fresh_process(
                _install_from_env_when_requested, install_first=False, env=env
            )
        )
        self._assert_child_ok(
            _in_fresh_process(_install_from_env_not_requested, install_first=False)
        )
        self._assert_child_ok(
            _in_fresh_process(
                _install_from_env_after_init, install_first=False, env=env
            )
        )


if __name__ == "__main__":
    unittest.main()
