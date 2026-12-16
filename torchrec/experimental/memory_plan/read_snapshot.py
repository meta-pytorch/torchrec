#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Read a recorded CUDA memory snapshot into what memory planning learns from.

This module only reads snapshots; it records nothing. A snapshot is what
``torch.cuda.memory._snapshot()`` returns while PyTorch records allocator history
(``torch.cuda.memory._record_memory_history``). Inside the job the planner records
one itself (``learning.MemoryHistorySource``); APF's ``trainer.memory_snapshot``
plugin saves them to Manifold.

From a snapshot this finds the step boundaries, the large allocations of each
period with their lifetimes, and the memory reserved over time. Nothing here
knows about plans.
"""

from __future__ import annotations

import bisect
from typing import Any

__all__ = [
    "NEVER",
    "STEP_MARKER",
    "allocated_by_event",
    "by_period",
    "candidates",
    "frees",
    "iteration_bounds",
    "lifetimes",
    "regular_window",
    "reserved_bytes",
    "round_size",
    "window_reserved_peak",
]

# Default annotation that marks step boundaries in a snapshot
# (``torch.profiler.record_function(STEP_MARKER)`` once per step).
STEP_MARKER: str = "## memory_plan_step ##"

# Lifetime, in positions, of a tensor whose free never completes in the trace.
NEVER: int = 10**9


def round_size(size: int) -> int:
    return max(512, -(-size // 512) * 512)


def iteration_bounds(snapshot: dict[str, Any], device: int, marker: str) -> list[int]:
    """END times of ``marker`` inside the trace window, one per marker (none for
    an empty trace)."""
    trace = snapshot["device_traces"][device]
    if not trace:
        return []
    raw = sorted(
        a["time_us"]
        for a in snapshot.get("external_annotations", [])
        if a["device"] == device and a["name"] == marker and a["stage"] == "END"
    )
    t_first, t_last = trace[0]["time_us"], trace[-1]["time_us"]
    # Annotations can cover the whole job while the trace keeps only its tail.
    return [t for t in raw if t_first <= t <= t_last]


def candidates(
    trace: list[dict[str, Any]], min_bytes: int
) -> tuple[list[int], list[int]]:
    """(trace indices, rounded sizes) of large allocations on the default stream.

    Sizes are compared rounded, as the forwarding allocator compares them with
    a plan's ``min_size``."""
    idx, sizes = [], []
    threshold = round_size(min_bytes)
    for i, e in enumerate(trace):
        if (
            e["action"] == "alloc"
            and e.get("stream") in (0, None)
            and round_size(e["size"]) >= threshold
        ):
            idx.append(i)
            sizes.append(round_size(e["size"]))
    return idx, sizes


def frees(trace: list[dict[str, Any]]) -> tuple[dict[int, int], dict[int, int]]:
    """Trace index of each allocation's free request and of its completed free."""
    requested_at: dict[int, int] = {}
    free_at: dict[int, int] = {}
    open_by_addr: dict[int, int] = {}
    for i, e in enumerate(trace):
        if e["action"] == "alloc":
            open_by_addr[e["addr"]] = i
        elif e["action"] == "free_requested" and e["addr"] in open_by_addr:
            requested_at[open_by_addr[e["addr"]]] = i
        elif e["action"] == "free_completed" and e["addr"] in open_by_addr:
            free_at[open_by_addr.pop(e["addr"])] = i
    return requested_at, free_at


def lifetimes(
    idx: list[int], trace: list[dict[str, Any]]
) -> tuple[list[int], list[int]]:
    """Each candidate's lifetime in positions (candidates issued before its free),
    up to the free request and up to when the allocator could reuse it.

    The two differ when other streams still used the tensor (record_stream).
    """
    requested_at, free_at = frees(trace)
    requested, completed = [], []
    for pos, i in enumerate(idx):
        f = free_at.get(i)
        done = NEVER if f is None else bisect.bisect_left(idx, f) - pos
        r = requested_at.get(i)
        completed.append(done)
        requested.append(done if r is None else bisect.bisect_left(idx, r) - pos)
    return requested, completed


def by_period(
    trace: list[dict[str, Any]], idx: list[int], bounds: list[int]
) -> dict[int, list[int]]:
    """Candidate numbers (indices into ``idx``) per period."""
    periods: dict[int, list[int]] = {}
    for k, i in enumerate(idx):
        period = bisect.bisect_right(bounds, trace[i]["time_us"])
        periods.setdefault(period, []).append(k)
    return periods


def regular_window(
    snapshot: dict[str, Any],
    device: int,
    min_bytes: int,
    marker: str,
    train: int,
    steps_per_period: int,
    lo: int,
    hi: int,
) -> int | None:
    """Start of the latest run of ``train`` periods in ``lo..hi`` (numbered as in
    ``MemoryPlanner.plan``) whose number of large requests is the most common one:
    periods with extra work (a metric or optimizer computation every N steps) are
    left out of learning. Runs with exactly that count are preferred, then runs
    within 2% of it. None if there is no such run."""
    bounds = iteration_bounds(snapshot, device, marker)[::steps_per_period]
    if len(bounds) < 2:
        return None
    counts = [0] * (len(bounds) - 1)
    for e in snapshot["device_traces"][device]:
        if e["action"] != "alloc" or round_size(e["size"]) < round_size(min_bytes):
            continue
        if (e.get("stream") or 0) != 0:
            continue
        # Numbered as in MemoryPlanner.plan: period k lies between markers k and k + 1.
        k = bisect.bisect_right(bounds, e["time_us"])
        if 1 <= k <= len(counts):
            counts[k - 1] += 1
    lo, hi = max(lo, 1), min(hi, len(counts))
    pool = counts[lo - 1 : hi]
    if not pool:
        return None
    mode = max(set(pool), key=pool.count)
    for slack in (0.0, 0.02):
        regular = [abs(c - mode) <= slack * mode for c in counts]
        for start in range(hi - train + 1, lo - 1, -1):
            if all(regular[start - 1 : start - 1 + train]):
                return start
    return None


def allocated_by_event(
    snapshot: dict[str, Any], device: int, trace: list[dict[str, Any]]
) -> list[int]:
    """Requested bytes live after each trace event (trace events carry the
    requested size, not the allocator's rounded block size). They are only known
    at the snapshot, so the trace is walked back from there."""
    allocated = sum(
        blk.get("requested_size", blk["size"])
        for seg in snapshot.get("segments", [])
        if seg["device"] == device
        for blk in seg["blocks"]
        # Frees pending at the snapshot complete later, so they still count.
        if blk["state"] in ("active_allocated", "active_pending_free")
    )
    total = [0] * len(trace)
    for i in range(len(trace) - 1, -1, -1):
        total[i] = allocated
        e = trace[i]
        if e["action"] == "alloc":
            allocated -= e["size"]
        elif e["action"] == "free_completed":
            allocated += e["size"]
    return total


def reserved_bytes(snapshot: dict[str, Any], device: int) -> int:
    """Memory reserved on ``device`` when the snapshot was taken."""
    return sum(
        seg["total_size"]
        for seg in snapshot.get("segments", [])
        if seg["device"] == device
    )


def window_reserved_peak(
    snapshot: dict[str, Any],
    device: int,
    start: int,
    reserved_at_end: int,
    end: int | None = None,
) -> int:
    """Highest memory reserved from time ``start`` to ``end`` (default: the end
    of the trace).

    Reserved memory is sampled only at the snapshot (``reserved_at_end``); segment
    events walked back from there give it at every point of the trace. At a memory
    cap, where every step's allocation retry releases the cache, reserved memory
    between steps is well below what the steps reach.
    """
    reserved, peak = reserved_at_end, 0
    for e in reversed(snapshot["device_traces"][device]):
        if e["time_us"] < start:
            break
        if end is None or e["time_us"] <= end:
            peak = max(peak, reserved)
        action = e["action"]
        if action in ("segment_alloc", "segment_map"):
            reserved -= e["size"]
        elif action in ("segment_free", "segment_unmap"):
            reserved += e["size"]
    return max(peak, reserved)
