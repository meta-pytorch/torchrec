#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The planned arena behind the forwarding allocator, on a GPU.

The forwarding allocator must be installed before CUDA initializes, so every
case runs in a fresh spawned process.
"""

import multiprocessing
import os
import queue as queue_module
import tempfile
import time
import traceback
import unittest
from typing import Any, Callable

import torch
from torchrec.experimental.memory_plan import forwarding, planned
from torchrec.experimental.memory_plan.planner import MemoryPlan

MIB: int = 1 << 20
# One step: large temporaries of these sizes, at most four alive at a time.
SIZES_MIB: tuple[int, ...] = (64, 24, 128, 8, 96, 40, 160, 16, 72, 48)


def _run_child(body: Callable[[], None], queue: "multiprocessing.Queue[str]") -> None:
    try:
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


def _in_fresh_process(body: Callable[[], None]) -> str:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_run_child, args=(body, queue))
    proc.start()
    error = _child_result(proc, queue)
    proc.join(timeout=60)
    return error


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _plan(
    sizes: list[int],
    offsets: list[int],
    slots: list[int] | None = None,
    lives: list[int] | None = None,
    arena: int | None = None,
    min_size: int | None = None,
) -> MemoryPlan:
    """One position per size at the given offset; slots default to the sizes,
    lifetimes to 0 (a request placed out of plan avoids only live tensors), the
    arena to the end of the last slot, the smallest planned request to the
    smallest size."""
    slots = sizes if slots is None else slots
    return MemoryPlan(
        sizes=sizes,
        slots=slots,
        offsets=offsets,
        arena=max(o + z for z, o in zip(slots, offsets)) if arena is None else arena,
        min_size=min(sizes) if min_size is None else min_size,
        lives=[0] * len(sizes) if lives is None else lives,
    )


def _load(
    pool: planned.PlannedPool,
    sizes: list[int],
    offsets: list[int],
    tolerance: float = 0.0,
    **options: bool,
) -> None:
    pool.load_plan(_plan(sizes, offsets), tolerance, **options)


def _step(x: torch.Tensor, ptrs: list[int] | None = None) -> torch.Tensor:
    live = []
    acc = x.clone()
    for k, mib in enumerate(SIZES_MIB):
        t = torch.full((mib * MIB // 4,), float(k + 1), device="cuda")
        if ptrs is not None:
            ptrs.append(t.data_ptr())
        live.append(t)
        if len(live) > 3:
            acc += live.pop(0)[: acc.numel()].sum()
    for t in live:
        acc += t[: acc.numel()].sum()
    return acc / 1e6


def _run(steps: int, ptrs: list[int] | None = None) -> torch.Tensor:
    x = torch.ones(1024, device="cuda")
    for _ in range(steps):
        x = _step(x, ptrs)
        # A step boundary, as MemoryPlanManager marks it in the job.
        forwarding.ops().plan_boundary()
    torch.cuda.synchronize()
    return x


def _distinct_offsets() -> tuple[list[int], list[int]]:
    sizes = [mib * MIB for mib in SIZES_MIB]
    offsets = [sum(sizes[:k]) for k in range(len(sizes))]
    return sizes, offsets


def _plan_places_every_step_at_its_offsets() -> None:
    expected = _run(5)
    sizes, offsets = _distinct_offsets()
    pool = planned.PlannedPool()
    with tempfile.TemporaryDirectory() as d:
        _load(pool, sizes, offsets, log=True)
        _check(pool.min_size() == min(sizes), f"min size {pool.min_size()}")
        ptrs: list[int] = []
        got = _run(5, ptrs)
        log_lines = pool.dump_log(os.path.join(d, "plan.log"))
    stats = pool.stats()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    _check(stats["hits"] == 5 * len(sizes), f"hits {stats}")
    _check(stats["misses"] == 0 and stats["overlaps"] == 0, f"stats {stats}")
    _check(log_lines == stats["hits"], f"{log_lines} log lines")
    base = ptrs[0] - offsets[0]
    _check(
        ptrs == [base + o for o in offsets] * 5,
        "planned tensors are not at the plan's offsets",
    )
    pool.disable()
    _run(1)
    stats = pool.stats()
    _check(stats["hits"] == 5 * len(sizes), f"planned after disable: {stats}")


def _no_planning_inside_pool_scope_or_capture() -> None:
    sizes, offsets = _distinct_offsets()
    pool = planned.PlannedPool()
    _load(pool, sizes, offsets)
    x = torch.ones(1024, device="cuda")
    with torch.cuda.use_mem_pool(torch.cuda.MemPool()):
        _step(x)
    _check(pool.stats()["requests"] == 0, f"MemPool scope: {pool.stats()}")
    with torch.cuda.use_mem_pool(torch.cuda.MemPool(), no_grow=True):
        _step(x)
    _check(pool.stats()["requests"] == 0, f"no_grow scope: {pool.stats()}")
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _step(x)  # warm up off the default stream, as torch.cuda.graph asks
    torch.cuda.current_stream().wait_stream(s)
    warmed = pool.stats()["requests"]
    with torch.cuda.graph(graph):
        _step(x)
    graph.replay()
    _check(pool.stats()["requests"] == warmed, f"capture: {pool.stats()}")
    _check(pool.stats()["hits"] == 0, f"capture: {pool.stats()}")
    _run(1)
    _check(pool.stats()["hits"] == len(sizes), f"after scopes: {pool.stats()}")


def _record_stream_defers_reuse() -> None:
    pool = planned.PlannedPool()
    side = torch.cuda.Stream()
    _load(pool, [64 * MIB] * 3, [0, 0, 0])
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    a_ptr = a.data_ptr()
    side.wait_stream(torch.cuda.current_stream())
    # One long kernel and nothing after it: later launches can wait for it.
    with torch.cuda.stream(side):
        torch.cuda._sleep(2_000_000_000)
    a.record_stream(side)
    del a
    _check(not side.query(), "side stream finished before the check")
    b = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    _check(b.data_ptr() != a_ptr, "reused a range another stream still uses")
    del b
    side.synchronize()
    c = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    _check(c.data_ptr() == a_ptr, "range not reused after the stream finished")
    del c
    stats = pool.stats()
    _check(stats["deferred_frees"] == 1, f"stats {stats}")
    _check(stats["overlaps"] == 1 and stats["hits"] == 2, f"stats {stats}")


def _arena_mapped(sizes: list[int], large: bool = True) -> int:
    """Bytes a fully used arena maps: on ROCm with 64 MiB handles, the tail is
    mapped with a whole 64 MiB handle too (one handle size per range)."""
    total = sum(sizes)
    if torch.version.hip and large:
        return -(-total // (64 * MIB)) * 64 * MIB
    return total


def _turned_off_plan_stays_off_until_the_new_one_starts() -> None:
    """A plan loaded after a turn-off waits for the old plan's tensors; the old
    plan doesn't serve in the meantime."""
    pool = planned.PlannedPool()
    _load(pool, [512 * MIB] * 2, [0, 512 * MIB])
    held = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 1, f"not planned: {pool.stats()}")
    pool.disable()
    _load(pool, [512 * MIB] * 2, [0, 512 * MIB])
    # The old plan's second position is free: it must not serve it.
    x = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 1, f"old plan served: {pool.stats()}")
    del held, x
    y = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 2, f"new plan not started: {pool.stats()}")
    del y


def _active_plan_keeps_its_min_size_until_the_switch() -> None:
    """A plan loaded over an active one with a larger smallest request: until
    the switch, the active plan still gets its requests below that size."""
    pool = planned.PlannedPool()
    pool.load_plan(_plan([512 * MIB, 64 * MIB], [0, 512 * MIB]), 0.0)
    held = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    pool.load_plan(_plan([512 * MIB] * 2, [0, 512 * MIB]), 0.0)
    small = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 2, f"active plan missed: {pool.stats()}")
    del held, small


def _invalid_plans_are_rejected() -> None:
    """The load op checks a plan before the arena takes it."""
    pool = planned.PlannedPool()
    two = _plan([512 * MIB] * 2, [0, 512 * MIB])
    cases = {
        "past the end of its arena": (
            _plan([64 * MIB], [500 * MIB], arena=512 * MIB),
            0.1,
        ),
        "differ in length": (two._replace(slots=[512 * MIB]), 0.1),
        "lives": (two._replace(lives=()), 0.1),  # lifetimes are required
        "negative slot": (two._replace(slots=[512 * MIB, -1]), 0.1),
        "negative life": (two._replace(lives=[0, -1]), 0.1),
        "negative arena": (two._replace(arena=-1), 0.1),
        "multiple of 512": (two._replace(offsets=[100, 512 * MIB]), 0.1),
        "non-positive min size": (two._replace(min_size=0), 0.1),
        "tolerance": (two, -0.5),
    }
    for message, (plan, tolerance) in cases.items():
        try:
            pool.load_plan(plan, tolerance)
        except RuntimeError as e:
            _check(message in str(e), f"{message}: unexpected error: {e}")
            continue
        raise AssertionError(f"{message}: an invalid plan was loaded")
    _check(pool.stats()["requests"] == 0, f"stats {pool.stats()}")


def _side_stream_misses_a_default_stream_plan() -> None:
    pool = planned.PlannedPool()
    side = torch.cuda.Stream()
    # One position: it locks on its first request, with no history.
    pool.load_plan(_plan([512 * MIB], [0]), 0.1, aligned=False)
    with torch.cuda.stream(side):
        s = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 0, f"side stream planned: {pool.stats()}")
    t = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 1, f"default stream missed: {pool.stats()}")
    del s, t


def _out_of_plan_request_keeps_clear_of_later_positions() -> None:
    """With oob_fit, a request that misses the plan is placed out of plan,
    around the slots of the positions due within the lifetime of the position
    it stands in for (here position 2's, which first fit would take)."""
    pool = planned.PlannedPool()
    plan = _plan(
        [64 * MIB] * 3, [0, 128 * MIB, 64 * MIB], lives=[0, 1, 0], min_size=MIB
    )
    pool.load_plan(plan, 0.1, oob_fit=True)
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    b = torch.empty(32 * MIB, dtype=torch.uint8, device="cuda")  # misses
    stats = pool.stats()
    _check(stats["hits"] == 1 and stats["lends"] == 1, f"{stats}")
    _check(b.data_ptr() - a.data_ptr() == 128 * MIB, "placed in a later slot")
    del a, b


def _unplanned_storages_keep_the_standard_deleter() -> None:
    """CUDA graph trees and record_stream recognize the native allocator's
    memory by the allocator's raw deleter; the wrapper must report that one."""
    pool = planned.PlannedPool()
    _load(pool, [64 * MIB], [0])
    t = torch.empty(MIB, dtype=torch.uint8, device="cuda")  # below the plan
    _check(torch._C._has_Standard_Deleter(t.untyped_storage()._cdata), "deleter")


def _plan_serves_the_device_it_was_loaded_on() -> None:
    """A request on another device before the first planned one doesn't take
    the plan there."""
    pool = planned.PlannedPool()
    _load(pool, [64 * MIB], [0])
    other = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda:1")
    _check(pool.stats()["hits"] == 0, f"served device 1: {pool.stats()}")
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda:0")
    _check(pool.stats()["hits"] == 1, f"device 0 not served: {pool.stats()}")
    del a, other


def _maps_with(reject: int) -> None:
    """Runs planned steps with the driver's access to 64 MiB handles rejected as
    ``reject`` says (see setTestRejectLargeAccess) and checks the mapping."""
    forwarding.ops().test_reject_large_access(reject)
    expected = _run(2)
    sizes, offsets = _distinct_offsets()
    pool = planned.PlannedPool()
    _load(pool, sizes, offsets)
    got = _run(2)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    stats = pool.stats()
    _check(stats["hits"] == 2 * len(sizes), f"stats {stats}")
    mapped = _arena_mapped(sizes, large=reject != 2)
    _check(stats["arena_mapped"] == mapped, f"mapped {stats['arena_mapped']}")
    # 656 MiB: ten whole 64 MiB slots, then a 16 MiB tail of 2 MiB handles.
    want = 0 if reject == 2 else mapped // (64 * MIB)
    _check(pool.large_handles() == want, f"{pool.large_handles()} large handles")


def _maps_64_mib_handles() -> None:
    _maps_with(0)


def _retries_rejected_64_mib_access_with_device_access() -> None:
    _maps_with(1)


def _falls_back_to_2_mib_handles() -> None:
    _maps_with(2)


@unittest.skipUnless(
    torch.cuda.is_available() and forwarding.available(),
    "needs a GPU and TorchRec's native memory plan extension, which the "
    "open-source build doesn't compile yet",
)
class PlannedPoolTest(unittest.TestCase):
    maxDiff: int | None = None

    def test_plan_places_every_step_at_its_offsets(self) -> None:
        self.assertEqual(_in_fresh_process(_plan_places_every_step_at_its_offsets), "")

    def test_no_planning_inside_pool_scope_or_capture(self) -> None:
        self.assertEqual(
            _in_fresh_process(_no_planning_inside_pool_scope_or_capture), ""
        )

    def test_record_stream_defers_reuse(self) -> None:
        self.assertEqual(_in_fresh_process(_record_stream_defers_reuse), "")

    def test_turned_off_plan_stays_off_until_the_new_one_starts(self) -> None:
        self.assertEqual(
            _in_fresh_process(_turned_off_plan_stays_off_until_the_new_one_starts),
            "",
        )

    def test_active_plan_keeps_its_min_size_until_the_switch(self) -> None:
        self.assertEqual(
            _in_fresh_process(_active_plan_keeps_its_min_size_until_the_switch), ""
        )

    def test_invalid_plans_are_rejected(self) -> None:
        self.assertEqual(_in_fresh_process(_invalid_plans_are_rejected), "")

    def test_side_stream_misses_a_default_stream_plan(self) -> None:
        self.assertEqual(
            _in_fresh_process(_side_stream_misses_a_default_stream_plan), ""
        )

    def test_out_of_plan_request_keeps_clear_of_later_positions(self) -> None:
        self.assertEqual(
            _in_fresh_process(_out_of_plan_request_keeps_clear_of_later_positions),
            "",
        )

    def test_unplanned_storages_keep_the_standard_deleter(self) -> None:
        self.assertEqual(
            _in_fresh_process(_unplanned_storages_keep_the_standard_deleter), ""
        )

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_plan_serves_the_device_it_was_loaded_on(self) -> None:
        self.assertEqual(
            _in_fresh_process(_plan_serves_the_device_it_was_loaded_on), ""
        )

    def test_maps_64_mib_handles(self) -> None:
        self.assertEqual(_in_fresh_process(_maps_64_mib_handles), "")

    def test_retries_rejected_64_mib_access_with_device_access(self) -> None:
        self.assertEqual(
            _in_fresh_process(_retries_rejected_64_mib_access_with_device_access), ""
        )

    def test_falls_back_to_2_mib_handles(self) -> None:
        self.assertEqual(_in_fresh_process(_falls_back_to_2_mib_handles), "")
