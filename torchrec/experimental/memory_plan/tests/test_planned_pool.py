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
    _check(stats["arena_mapped"] == 0, f"arena kept after disable: {stats}")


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


def _stats_and_snapshot_include_the_arena() -> None:
    sizes, offsets = _distinct_offsets()
    pool = planned.PlannedPool()
    _load(pool, sizes, offsets)
    ptrs: list[int] = []
    _run(2, ptrs)
    mapped = pool.stats()["arena_mapped"]
    # 656 MiB: whole 64 MiB handles, then 2 MiB handles for the 16 MiB tail.
    _check(
        mapped == _arena_mapped(sizes), f"mapped {mapped} for an arena of {sum(sizes)}"
    )
    segments = torch.cuda.memory._snapshot()["segments"]
    _check(
        torch.cuda.memory_reserved() == sum(s["total_size"] for s in segments),
        "reserved != sum of snapshot segments",
    )
    base = ptrs[0] - offsets[0]
    arena = [s for s in segments if base <= s["address"] < base + sum(sizes)]
    _check(sum(s["total_size"] for s in arena) == mapped, "arena segments")
    before = torch.cuda.memory_reserved()
    released = pool.release_idle()
    _check(released == mapped, f"released {released} of {mapped}")
    _check(torch.cuda.memory_reserved() == before - mapped, "reserved after release")


def _release_waits_for_unrecorded_streams() -> None:
    """A planned tensor used on another stream without record_stream (as FSDP2
    does with its reduce-scatter outputs) is free in the arena once deleted;
    releasing its pages must still wait for that stream."""
    # As in production: with expandable segments the wrapped allocator's own
    # cache release doesn't wait for the whole device either.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    # Load the kernels first: a kernel's first (lazy) load waits for the device.
    torch.cuda._sleep(1)
    torch.zeros(1, dtype=torch.uint8, device="cuda").fill_(1)
    torch.cuda.synchronize()
    pool = planned.PlannedPool()
    user = torch.cuda.Stream()
    _load(pool, [64 * MIB] * 2, [0, 0])
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda").zero_()
    a_ptr = a.data_ptr()
    _check(pool.stats()["hits"] == 1, f"a not planned: {pool.stats()}")
    user.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(user):
        torch.cuda._sleep(500_000_000)
        a.fill_(1)
    del a  # no record_stream: the arena treats the range as free
    _check(pool.release_idle() > 0, "nothing released")
    b = torch.full((64 * MIB,), 2, dtype=torch.uint8, device="cuda")
    _check(b.data_ptr() == a_ptr, "b not at a's offset")
    torch.cuda.current_stream().wait_stream(user)
    torch.cuda.synchronize()
    _check(int(b.min()) == 2, "a late write from the other stream landed in b")


def _load_chunk_plan(pool: planned.PlannedPool, n: int) -> list[torch.Tensor]:
    """Loads a plan of n positions of one 512 MiB arena piece each and
    allocates them (all planned)."""
    _load(pool, [512 * MIB] * n, [k * 512 * MIB for k in range(n)])
    tensors = [
        torch.empty(512 * MIB, dtype=torch.uint8, device="cuda") for _ in range(n)
    ]
    _check(pool.stats()["hits"] == n, f"not all planned: {pool.stats()}")
    return tensors


def _disable_unmaps_pieces_as_they_drain() -> None:
    """Turned off, the arena unmaps each piece once its last planned tensor is
    freed, before the normal pool needs that memory, not when the last of all
    of them goes."""
    pool = planned.PlannedPool()
    a, b, c = _load_chunk_plan(pool, 3)
    del a
    pool.disable()
    stats = pool.stats()
    _check(stats["arena_mapped"] == 1024 * MIB, f"after disable: {stats}")
    _check(stats["orphan_mapped"] == 1024 * MIB, f"after disable: {stats}")
    del b
    stats = pool.stats()
    _check(stats["arena_mapped"] == 512 * MIB, f"after freeing b: {stats}")
    del c
    stats = pool.stats()
    _check(stats["arena_mapped"] == 0 and stats["arena_bytes"] == 0, f"{stats}")
    _check(stats["orphan_mapped"] == 0, f"orphaned pages left: {stats}")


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


def _denied_piece_releases_the_cache_once_per_step() -> None:
    """While the memory fraction denies an arena piece, the cache is released
    once per step, not for every request that reaches the piece."""
    total = torch.cuda.get_device_properties(0).total_memory
    held = torch.empty(200 * MIB, dtype=torch.uint8, device="cuda")
    torch.cuda.set_per_process_memory_fraction(250 * MIB / total)
    pool = planned.PlannedPool()
    _load(pool, [32 * MIB] * 2, [0, 32 * MIB])

    def requests(n: int) -> int:
        before = pool.stats()["release_calls"]
        for _ in range(n):
            torch.empty(32 * MIB, dtype=torch.uint8, device="cuda")
        return pool.stats()["release_calls"] - before

    requests(2)  # switch-on step: releases the cache to activate the plan
    forwarding.ops().plan_boundary()
    _check(requests(2) == 1, f"released per request: {pool.stats()}")
    forwarding.ops().plan_boundary()
    _check(requests(1) == 1, f"no release in the next step: {pool.stats()}")
    _check(
        pool.stats()["arena_mapped"] == 0, f"mapped past the fraction: {pool.stats()}"
    )
    del held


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


def _drain_covers_the_whole_slot() -> None:
    """A block whose slot is larger than its size maps into the next piece; once
    it is freed after a turn-off, both pieces are unmapped."""
    pool = planned.PlannedPool()
    plan = _plan([500 * MIB, 512 * MIB], [0, 1024 * MIB], slots=[600 * MIB, 512 * MIB])
    pool.load_plan(plan, 0.1)
    a = torch.empty(500 * MIB, dtype=torch.uint8, device="cuda")
    c = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 2, f"not all planned: {pool.stats()}")
    pool.disable()
    del a
    stats = pool.stats()
    _check(stats["arena_mapped"] == 512 * MIB, f"after freeing a: {stats}")
    del c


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


def _deferred_free_releases_a_turned_off_arena() -> None:
    """A turned-off plan whose last tensor was freed with record_stream gives
    its arena back once the other stream is done."""
    pool = planned.PlannedPool()
    side = torch.cuda.Stream()
    _load(pool, [64 * MIB], [0])
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda")
    _check(pool.stats()["hits"] == 1, f"not planned: {pool.stats()}")
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(1_000_000_000)
    a.record_stream(side)
    pool.disable()
    del a
    _check(pool.stats()["deferred_frees"] == 1, f"not deferred: {pool.stats()}")
    side.synchronize()
    pool.release_idle()
    stats = pool.stats()
    _check(stats["arena_mapped"] == 0 and stats["arena_bytes"] == 0, f"{stats}")


def _record_stream_on_another_device_is_retired() -> None:
    _retired_after_a_stream_of_device_1(torch.cuda.Stream(device=1))


def _record_stream_on_another_devices_default_stream_is_retired() -> None:
    # Its handle is null, like the default stream the arena allocates on.
    _retired_after_a_stream_of_device_1(torch.cuda.default_stream(1))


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


def _retired_after_a_stream_of_device_1(side: torch.cuda.Stream) -> None:
    """A planned tensor recorded on a stream of another device is retired once
    that stream is done: its event is recorded on the stream's own device."""
    pool = planned.PlannedPool()
    _load(pool, [64 * MIB], [0])
    a = torch.empty(64 * MIB, dtype=torch.uint8, device="cuda:0")
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        torch.cuda._sleep(1_000_000_000)
    a.record_stream(side)
    pool.disable()
    del a
    _check(pool.stats()["deferred_frees"] == 1, f"not deferred: {pool.stats()}")
    side.synchronize()
    pool.release_idle()
    stats = pool.stats()
    _check(stats["arena_mapped"] == 0 and stats["arena_bytes"] == 0, f"{stats}")


def _arena_freed_during_a_capture_is_released_after_it() -> None:
    _released_after_a_capture_on(0)


def _arena_freed_during_a_capture_on_another_device_is_released_after_it() -> None:
    # A device sync on device 0 would invalidate device 1's global capture.
    _released_after_a_capture_on(1)


def _released_after_a_capture_on(device: int) -> None:
    """A turned-off plan (on device 0) whose last tensor is freed while a CUDA
    graph is captured can't unmap then; its arena is released by the first
    request after the capture."""
    pool = planned.PlannedPool()
    a, b = _load_chunk_plan(pool, 2)
    pool.disable()
    del a
    x = torch.ones(1024, device=f"cuda:{device}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.device(device), torch.cuda.graph(graph):
        x.add_(1)
        del b
    stats = pool.stats()
    _check(stats["arena_mapped"] == 512 * MIB, f"unmapped in capture: {stats}")
    after = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    stats = pool.stats()
    _check(stats["arena_mapped"] == 0 and stats["arena_bytes"] == 0, f"{stats}")
    del after, graph


def _peaks_outlive_the_arena() -> None:
    """The combined peaks stay after a turned-off arena is released, until the
    peak stats are reset."""
    pool = planned.PlannedPool()
    planned_tensors = _load_chunk_plan(pool, 2)
    reserved = torch.cuda.max_memory_reserved()
    allocated = torch.cuda.max_memory_allocated()
    _check(reserved >= 1024 * MIB and allocated >= 1024 * MIB, "arena not counted")
    pool.disable()
    del planned_tensors
    _check(pool.stats()["arena_bytes"] == 0, f"arena kept: {pool.stats()}")
    _check(torch.cuda.max_memory_reserved() == reserved, "reserved peak dropped")
    _check(torch.cuda.max_memory_allocated() == allocated, "allocated peak dropped")
    torch.cuda.reset_peak_memory_stats()
    _check(torch.cuda.max_memory_reserved() < 1024 * MIB, "peak not reset")


def _memory_fraction_caps_the_arena() -> None:
    """Under a per-process memory fraction the arena maps only what fits; a
    piece that doesn't fit is out of memory like any other allocation."""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(700 * MIB / total)
    pool = planned.PlannedPool()
    _load(pool, [512 * MIB] * 2, [0, 512 * MIB])
    a = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    try:
        b = torch.empty(512 * MIB, dtype=torch.uint8, device="cuda")
    except torch.OutOfMemoryError:
        b = None
    stats = pool.stats()
    _check(b is None, f"allocated past the memory fraction: {stats}")
    _check(stats["arena_mapped"] == 512 * MIB, f"arena past the fraction: {stats}")
    # The denied piece gives back the cap it reserved: the wrapped allocator
    # still has the 188 MiB the arena doesn't use.
    c = torch.empty(150 * MIB, dtype=torch.uint8, device="cuda")
    del a, c


def _memory_fraction_follows_the_arena_back() -> None:
    """With a per-process memory fraction, the wrapped allocator gets what the
    arena doesn't use; once a turned-off arena drains, it gets that memory back
    without flushing its cache."""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(2560 * MIB / total)
    pool = planned.PlannedPool()
    planned_tensors = _load_chunk_plan(pool, 2)
    held = torch.empty(1200 * MIB, dtype=torch.uint8, device="cuda")
    pool.disable()
    del planned_tensors
    _check(pool.stats()["arena_bytes"] == 0, f"arena kept: {pool.stats()}")
    retries = torch.cuda.memory_stats()["num_alloc_retries"]
    more = torch.empty(1000 * MIB, dtype=torch.uint8, device="cuda")
    _check(
        torch.cuda.memory_stats()["num_alloc_retries"] == retries,
        "the wrapped allocator flushed its cache for memory the arena gave back",
    )
    del held, more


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

    def test_stats_and_snapshot_include_the_arena(self) -> None:
        self.assertEqual(_in_fresh_process(_stats_and_snapshot_include_the_arena), "")

    def test_release_waits_for_unrecorded_streams(self) -> None:
        self.assertEqual(_in_fresh_process(_release_waits_for_unrecorded_streams), "")

    def test_disable_unmaps_pieces_as_they_drain(self) -> None:
        self.assertEqual(_in_fresh_process(_disable_unmaps_pieces_as_they_drain), "")

    def test_memory_fraction_follows_the_arena_back(self) -> None:
        self.assertEqual(_in_fresh_process(_memory_fraction_follows_the_arena_back), "")

    def test_turned_off_plan_stays_off_until_the_new_one_starts(self) -> None:
        self.assertEqual(
            _in_fresh_process(_turned_off_plan_stays_off_until_the_new_one_starts),
            "",
        )

    def test_active_plan_keeps_its_min_size_until_the_switch(self) -> None:
        self.assertEqual(
            _in_fresh_process(_active_plan_keeps_its_min_size_until_the_switch), ""
        )

    def test_denied_piece_releases_the_cache_once_per_step(self) -> None:
        self.assertEqual(
            _in_fresh_process(_denied_piece_releases_the_cache_once_per_step), ""
        )

    def test_invalid_plans_are_rejected(self) -> None:
        self.assertEqual(_in_fresh_process(_invalid_plans_are_rejected), "")

    def test_drain_covers_the_whole_slot(self) -> None:
        self.assertEqual(_in_fresh_process(_drain_covers_the_whole_slot), "")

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

    def test_deferred_free_releases_a_turned_off_arena(self) -> None:
        self.assertEqual(
            _in_fresh_process(_deferred_free_releases_a_turned_off_arena), ""
        )

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_plan_serves_the_device_it_was_loaded_on(self) -> None:
        self.assertEqual(
            _in_fresh_process(_plan_serves_the_device_it_was_loaded_on), ""
        )

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_record_stream_on_another_device_is_retired(self) -> None:
        self.assertEqual(
            _in_fresh_process(_record_stream_on_another_device_is_retired), ""
        )
        self.assertEqual(
            _in_fresh_process(
                _record_stream_on_another_devices_default_stream_is_retired
            ),
            "",
        )

    def test_arena_freed_during_a_capture_is_released_after_it(self) -> None:
        self.assertEqual(
            _in_fresh_process(_arena_freed_during_a_capture_is_released_after_it), ""
        )

    @unittest.skipIf(torch.cuda.device_count() < 2, "needs two GPUs")
    def test_arena_freed_during_a_capture_on_another_device_is_released_after_it(
        self,
    ) -> None:
        self.assertEqual(
            _in_fresh_process(
                _arena_freed_during_a_capture_on_another_device_is_released_after_it
            ),
            "",
        )

    def test_peaks_outlive_the_arena(self) -> None:
        self.assertEqual(_in_fresh_process(_peaks_outlive_the_arena), "")

    def test_memory_fraction_caps_the_arena(self) -> None:
        self.assertEqual(_in_fresh_process(_memory_fraction_caps_the_arena), "")

    def test_maps_64_mib_handles(self) -> None:
        self.assertEqual(_in_fresh_process(_maps_64_mib_handles), "")

    def test_retries_rejected_64_mib_access_with_device_access(self) -> None:
        self.assertEqual(
            _in_fresh_process(_retries_rejected_64_mib_access_with_device_access), ""
        )

    def test_falls_back_to_2_mib_handles(self) -> None:
        self.assertEqual(_in_fresh_process(_falls_back_to_2_mib_handles), "")
