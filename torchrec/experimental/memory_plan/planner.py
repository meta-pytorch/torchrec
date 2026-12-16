#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Profile-guided memory planning (PMP): fixed arena offsets for the recurring
large allocations of a training step.

Training issues nearly the same sequence of large, short-lived allocations every
step. The CUDA caching allocator places them first-come, first-served, so their
interleaved lifetimes leave free memory split into holes that later requests can't
use. A memory plan gives each recurring allocation a fixed offset in one arena,
packed by lifetime, so that memory can't fragment.

``MemoryPlanner`` learns the plan from a recorded memory snapshot (read by
``read_snapshot``): inside the job, by ``MemoryPlanManager`` in a learning
subprocess, or from a snapshot a job saved. As in TorchRec's sharding planner,
the algorithm that places slots in the arena is injected: a ``Packer``. Serving
a plan at runtime needs allocator support that is not part of this module.
"""

from __future__ import annotations

import abc
import difflib
import statistics
from collections import Counter
from collections.abc import Collection, Sequence
from typing import Any, NamedTuple

from .read_snapshot import (
    allocated_by_event,
    by_period,
    candidates,
    frees,
    iteration_bounds,
    lifetimes,
    NEVER,
    round_size,
)

__all__ = [
    "CyclicFirstFit",
    "MemoryPlan",
    "MemoryPlanner",
    "Packer",
    "plan_owned",
    "unplanned_peak",
]


class MemoryPlan(NamedTuple):
    """Fixed arena offsets for the large allocations of one period, by position.

    Position ``p`` is the ``p``-th large allocation of a period (in issue order).
    The planned arena loads it as is (``PlannedPool.load_plan``); ``plan_file``
    saves it for a later run to reuse.
    """

    sizes: list[int]  # template size per position
    slots: list[int]  # slot size per position
    offsets: list[int]  # -1 = unplanned
    arena: int
    min_size: int  # smallest request the plan covers
    lives: Sequence[int] = ()  # longest lifetime per position, in positions
    # Share of the learning periods' candidate bytes outside the match tolerance
    # of their template position (requests that would miss the plan).
    out_of_tolerance: float = 0.0
    # Trace indices of those requests.
    out_of_tolerance_allocs: Sequence[int] = ()


class Packer(abc.ABC):
    """Places each planned position's slot at a fixed offset in the arena.

    Positions repeat every period, so a lifetime can wrap around its end.
    ``MemoryPlanner`` decides which positions are planned, their slot sizes and
    lifetimes; a packer only decides where the slots go.
    """

    @abc.abstractmethod
    def pack(
        self, slots: Sequence[int], lives: Sequence[int], period: int
    ) -> tuple[list[int], int]:
        """Offset per position (-1 where its lifetime is negative: unplanned)
        and the arena size the offsets need."""
        ...


class CyclicFirstFit(Packer):
    """Greedy first fit on the circular timeline, largest slots first and
    longest-lived first; keeps the order that needs the smaller arena.

    TODO: other packers can implement ``Packer``, e.g. LP/ILP packing (as the
    sharding planner has a linear-programming variant next to its greedy one).
    """

    def pack(
        self, slots: Sequence[int], lives: Sequence[int], period: int
    ) -> tuple[list[int], int]:
        return min(
            (_pack_cyclic(slots, lives, period, order) for order in ("size", "life")),
            key=lambda packed: packed[1],
        )


def _pack_cyclic(
    sizes: Sequence[int], lives: Sequence[int], period: int, order: str = "size"
) -> tuple[list[int], int]:
    """Greedy first-fit packing on a circular timeline of ``period`` positions,
    largest first (``order="size"``) or longest-lived first (``order="life"``).

    A negative lifetime leaves the position unplanned.
    """
    offsets = [-1] * len(sizes)
    # Placed pieces (start, end, offset, size), indexed by the time buckets they
    # cover, so each placement only checks pieces near its own lifetime.
    width = 64
    placed: dict[int, list[tuple[int, int, int, int]]] = {}

    def pieces(start: int, life: int) -> list[tuple[int, int]]:
        end = start + max(1, life)
        if end <= period:
            return [(start, end)]
        return [(start, period), (0, end - period)]

    def key(k: int) -> tuple[int, ...]:
        if order == "size":
            return (-sizes[k], k)
        return (-max(1, lives[k]), -sizes[k], k)

    top = 0
    for k in sorted((k for k in range(len(sizes)) if lives[k] >= 0), key=key):
        mine = pieces(k, lives[k])
        near = {
            piece
            for ms, me in mine
            for bucket in range(ms // width, (me - 1) // width + 1)
            for piece in placed.get(bucket, ())
        }
        busy = sorted(
            (po, po + pz)
            for ps, pe, po, pz in near
            if any(ps < me and ms < pe for ms, me in mine)
        )
        off = 0
        for lo, hi in busy:
            if lo - off >= sizes[k]:
                break
            off = max(off, hi)
        offsets[k] = off
        top = max(top, off + sizes[k])
        for ms, me in mine:
            for bucket in range(ms // width, (me - 1) // width + 1):
                placed.setdefault(bucket, []).append((ms, me, off, sizes[k]))
    return offsets, top


def _aligned_positions(
    tpl: list[int], seq: list[int], tolerance: float
) -> list[tuple[int, int]]:
    """(template position, sequence index) pairs that correspond."""

    def close(p: int, j: int) -> bool:
        return abs(seq[j] - tpl[p]) <= tolerance * tpl[p]

    if len(seq) == len(tpl):
        same = [(p, p) for p in range(len(tpl)) if close(p, p)]
        if len(same) == len(tpl):
            return same

    # SequenceMatcher is quadratic in how often a size repeats, so it only gets
    # what lies between the common ends (around an extra or missing request).
    n = min(len(tpl), len(seq))
    lo = 0
    while lo < n and tpl[lo] == seq[lo]:
        lo += 1
    hi = 0
    while hi < n - lo and tpl[-1 - hi] == seq[-1 - hi]:
        hi += 1
    pairs = [(d, d) for d in range(lo)]
    matcher = difflib.SequenceMatcher(
        None, tpl[lo : len(tpl) - hi], seq[lo : len(seq) - hi], autojunk=False
    )
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        i1, i2, j1, j2 = i1 + lo, i2 + lo, j1 + lo, j2 + lo
        if op == "equal":
            pairs += [(i1 + d, j1 + d) for d in range(i2 - i1)]
        elif op == "replace" and i2 - i1 == j2 - j1:
            pairs += [(i1 + d, j1 + d) for d in range(i2 - i1) if close(i1 + d, j1 + d)]
        elif op == "replace":
            # Sizes that vary step to step around an extra or missing request:
            # pair from both ends of the run while sizes correspond.
            n = min(i2 - i1, j2 - j1)
            head = 0
            while head < n and close(i1 + head, j1 + head):
                head += 1
            tail = 0
            while tail < n - head and close(i2 - 1 - tail, j2 - 1 - tail):
                tail += 1
            pairs += [(i1 + d, j1 + d) for d in range(head)]
            pairs += [(i2 - tail + d, j2 - tail + d) for d in range(tail)]
    pairs += [(len(tpl) - hi + d, len(seq) - hi + d) for d in range(hi)]
    return pairs


def _pooled_delays(
    sizes: list[int], delays: list[list[int]], medians: list[int], quantile: float
) -> list[int]:
    """Per size class (MiB), ``quantile`` of the delays seen at the positions with a
    release delay; positions without one keep 0."""
    pooled: dict[int, list[int]] = {}
    for z, d, m in zip(sizes, delays, medians):
        if m > 0:
            pooled.setdefault(z >> 20, []).extend(d)
    by_size = {
        z: sorted(v)[min(len(v) - 1, int(quantile * len(v)))] for z, v in pooled.items()
    }
    return [by_size[z >> 20] if m > 0 else 0 for z, m in zip(sizes, medians)]


class _Merged(NamedTuple):
    """What the training periods say about each template position."""

    slot: list[int]  # largest size seen
    requested: list[int]  # longest lifetime to the free request (NEVER: unknown)
    requested_min: list[int]  # shortest such lifetime
    delays: list[list[int]]  # release delays seen
    varies: list[bool]  # whether the size varied


def _pick_template(ids: list[int], seq: dict[int, list[int]]) -> int:
    """The period with the most common allocation count that agrees most,
    position by position, with the other periods of that count."""
    modal = Counter(len(seq[k]) for k in ids).most_common(1)[0][0]
    modal_ids = [k for k in ids if len(seq[k]) == modal]
    # Each candidate scores how many of the other modal periods share its size
    # at each position: the pairwise agreement in one pass.
    agree = dict.fromkeys(modal_ids, 0)
    for column in zip(*(seq[k] for k in modal_ids)):
        counts = Counter(column)
        for k, v in zip(modal_ids, column):
            agree[k] += counts[v]
    return max(modal_ids, key=agree.__getitem__)


def _matches_template(
    tpl: list[int], sizes: list[int], tolerance: float, cut_off: bool
) -> bool:
    """Whether a period's large requests are the template's one to one (only
    their start for a period the trace ``cut_off``)."""
    if len(sizes) > len(tpl) or (not cut_off and len(sizes) != len(tpl)):
        return False
    return all(abs(z - t) <= tolerance * t for z, t in zip(sizes, tpl))


def _merge_positions(
    tpl: list[int],
    pairs: dict[int, list[tuple[int, int]]],
    seq: dict[int, list[int]],
    periods: dict[int, list[int]],
    requested_all: list[int],
    completed_all: list[int],
    one_to_one: set[int],
    last_period: int,
) -> _Merged:
    n = len(tpl)
    slot = list(tpl)
    requested = [0] * len(tpl)
    requested_min = [NEVER] * len(tpl)
    delays: list[list[int]] = [[] for _ in tpl]
    varies = [False] * len(tpl)
    for k, period_pairs in pairs.items():
        for p, j in period_pairs:
            c = periods[k][j]
            varies[p] = varies[p] or seq[k][j] != tpl[p]
            slot[p] = max(slot[p], seq[k][j])
            # Lifetimes count requests in issue order: they are template
            # positions only while the periods they span match the template one
            # to one.
            done = completed_all[c]
            if k not in one_to_one or (j + done > n and k + 1 not in one_to_one):
                continue
            if done != NEVER:
                delays[p].append(done - requested_all[c])
            if requested_all[c] == NEVER and k == last_period:
                continue  # freed after the trace ends: its lifetime is unknown
            requested[p] = max(requested[p], requested_all[c])
            requested_min[p] = min(requested_min[p], requested_all[c])
    # Positions with no known lifetime stay unplanned.
    requested = [NEVER if m == NEVER else r for r, m in zip(requested, requested_min)]
    return _Merged(slot, requested, requested_min, delays, varies)


def _unmatched(
    seq: dict[int, list[int]],
    pairs: dict[int, list[tuple[int, int]]],
    trace_index: list[list[int]] | dict[int, list[int]],
) -> tuple[float, list[int]]:
    """Share of the periods' bytes no template position matches, and the trace
    indices of those requests."""
    total = out = 0
    out_allocs: list[int] = []
    for k, sizes in seq.items():
        paired = {j for _, j in pairs[k]}
        total += sum(sizes)
        out += sum(z for j, z in enumerate(sizes) if j not in paired)
        out_allocs += [trace_index[k][j] for j in range(len(sizes)) if j not in paired]
    return out / max(1, total), out_allocs


def _slot_sizes(
    slot: list[int], varies: list[bool], headroom: float, fixed_headroom: float
) -> list[int]:
    """Slots get ``headroom`` where the size varied, else ``fixed_headroom``."""
    return [
        (
            round_size(int(z * (1 + (headroom if v else fixed_headroom))))
            if v or fixed_headroom
            else z
        )
        for z, v in zip(slot, varies)
    ]


class _Aligned(NamedTuple):
    """The learning periods aligned to the template period."""

    tpl: list[int]  # template size per position
    merged: _Merged
    out_of_tolerance: float
    out_allocs: list[int]


class MemoryPlanner:
    """Learns a ``MemoryPlan`` from a memory snapshot.

    Shaped like TorchRec's ``EmbeddingShardingPlanner``: the planner owns the
    settings and decides which positions are planned, with their slot sizes and
    lifetimes; where the slots go in the arena is up to the injected ``packer``
    (``CyclicFirstFit`` by default), so other packing algorithms can be swapped in.

    A plan covers the large default-stream allocations of one period. The
    template is the learning period with the most common allocation count; the
    other periods align to it position by position (by difflib when their count
    differs). Each position keeps its largest size and longest lifetime;
    positions that live a full period stay unplanned. Lifetimes are learned only
    where the periods match the template one to one, so they are measured on
    the template's positions; the other periods still set slot sizes and count
    toward ``out_of_tolerance``. A tensor freed while other
    streams still use it (``record_stream``) counts as live until that work
    usually ends: its lifetime includes a learned release delay.

    Args:
        packer: places the planned slots in the arena (None: ``CyclicFirstFit``).
        tolerance: sizes within this fraction of a template position's size
            correspond to it.
        slot_headroom: added to a position's largest size if its size varied
            (None: ``tolerance``).
        release_delay_quantile: release delay of every position freed while
            other streams still use it: this quantile of the delays seen at
            positions of its size (None: each position's median).
        max_life_jitter: leave positions unplanned if their lifetime varied by
            more than this fraction (None: plan them all).
        min_bytes: smallest request the plan covers.
    """

    def __init__(
        self,
        packer: Packer | None = None,
        tolerance: float = 0.3,
        slot_headroom: float | None = None,
        release_delay_quantile: float | None = None,
        max_life_jitter: float | None = None,
        min_bytes: int = 8 << 20,
    ) -> None:
        self.packer: Packer = packer or CyclicFirstFit()
        self.tolerance = tolerance
        self.slot_headroom = slot_headroom
        self.release_delay_quantile = release_delay_quantile
        self.max_life_jitter = max_life_jitter
        self.min_bytes = min_bytes

    def plan(
        self,
        snapshot: dict[str, Any],
        device: int,
        marker: str,
        train: int,
        train_start: int = 1,
        steps_per_period: int = 1,
        fixed_headroom: float = 0.0,
        gate_periods: Sequence[int] = (),
    ) -> MemoryPlan:
        """The ``MemoryPlan`` for ``device``'s trace in ``snapshot``.

        A period is ``steps_per_period`` iterations between END annotations of
        ``marker``; the plan learns from periods ``train_start`` to
        ``train_start + train - 1``, minus any cut off by the trace's start or end.
        ``fixed_headroom`` is added to slots whose size didn't vary.
        ``gate_periods`` are aligned too but only count toward ``out_of_tolerance``.
        Raises ``ValueError`` if the learning periods have no large allocations.
        """
        aligned = self._align(
            snapshot, device, marker, train, train_start, steps_per_period, gate_periods
        )
        return self._size_and_pack(aligned, fixed_headroom)

    def _align(
        self,
        snapshot: dict[str, Any],
        device: int,
        marker: str,
        train: int,
        train_start: int,
        steps_per_period: int,
        gate_periods: Sequence[int],
    ) -> _Aligned:
        trace = snapshot["device_traces"][device]
        # One period spans steps_per_period iterations, so tensors that live across a
        # few iteration boundaries (e.g. with memory stashing) still fit in a period.
        bounds = iteration_bounds(snapshot, device, marker)[::steps_per_period]
        idx_all, sizes_all = candidates(trace, self.min_bytes)
        requested_all, completed_all = lifetimes(idx_all, trace)
        periods = by_period(trace, idx_all, bounds)
        # Periods 0 and len(bounds) are cut off by the start and end of the trace.
        full = range(max(1, train_start), min(train_start + train, len(bounds)))
        train_ids = [k for k in sorted(periods) if k in full]
        if not train_ids:
            raise ValueError(
                f"no allocations in periods {train_start}..{train_start + train - 1}"
            )
        gate_ids = [
            k
            for k in gate_periods
            if k not in train_ids and k in periods and 1 <= k < len(bounds)
        ]
        seq = {k: [sizes_all[c] for c in periods[k]] for k in train_ids + gate_ids}
        tpl = seq[_pick_template(train_ids, seq)]
        pairs = {k: _aligned_positions(tpl, seq[k], self.tolerance) for k in seq}
        one_to_one = {
            k
            for k in {*train_ids, *(k + 1 for k in train_ids)}
            if _matches_template(
                tpl,
                [sizes_all[c] for c in periods.get(k, [])],
                self.tolerance,
                cut_off=k == len(bounds),
            )
        }
        merged = _merge_positions(
            tpl,
            {k: pairs[k] for k in train_ids},
            seq,
            periods,
            requested_all,
            completed_all,
            one_to_one,
            len(bounds) - 1,
        )
        trace_index = {k: [idx_all[c] for c in periods[k]] for k in seq}
        return _Aligned(tpl, merged, *_unmatched(seq, pairs, trace_index))

    def _size_and_pack(self, aligned: _Aligned, fixed_headroom: float) -> MemoryPlan:
        tpl, merged = aligned.tpl, aligned.merged
        delays = [int(statistics.median(d)) if d else 0 for d in merged.delays]
        if self.release_delay_quantile is not None:
            delays = _pooled_delays(
                tpl, merged.delays, delays, self.release_delay_quantile
            )
        lives = [r + d for r, d in zip(merged.requested, delays)]
        lives_min = [r + d for r, d in zip(merged.requested_min, delays)]
        headroom = self.tolerance if self.slot_headroom is None else self.slot_headroom
        slot = _slot_sizes(merged.slot, merged.varies, headroom, fixed_headroom)
        n = len(tpl)
        planned = [
            life < n
            and (
                self.max_life_jitter is None
                or life - low <= self.max_life_jitter * max(life, 1)
            )
            for life, low in zip(lives, lives_min)
        ]
        packed_lives = [life if ok else -1 for life, ok in zip(lives, planned)]
        offsets, arena = self.packer.pack(slot, packed_lives, n)
        return MemoryPlan(
            tpl,
            slot,
            offsets,
            -(-arena // (2 << 20)) * (2 << 20),
            round_size(self.min_bytes),
            lives,
            aligned.out_of_tolerance,
            aligned.out_allocs,
        )


def plan_owned(
    snapshot: dict[str, Any],
    device: int,
    plan: MemoryPlan,
    marker: str,
    first: int,
    last: int,
    steps_per_period: int = 1,
    tolerance: float = 0.3,
) -> set[int]:
    """Trace indices of the allocations ``plan`` would serve from its arena in
    periods ``first - 1`` to ``last``: those that match a planned position
    within ``tolerance`` and fit its slot. A lower bound on the misses: the
    arena may also decline an allocation that outlives its planned lifetime."""
    trace = snapshot["device_traces"][device]
    bounds = iteration_bounds(snapshot, device, marker)[::steps_per_period]
    idx, sizes = candidates(trace, plan.min_size)
    periods = by_period(trace, idx, bounds)
    owned: set[int] = set()
    # Period 0, cut off by the trace's start, aligns by its end.
    for k in range(first - 1, min(last, len(bounds) - 1) + 1):
        ks = periods.get(k, [])
        for p, j in _aligned_positions(plan.sizes, [sizes[c] for c in ks], tolerance):
            if plan.offsets[p] >= 0 and sizes[ks[j]] <= plan.slots[p]:
                owned.add(idx[ks[j]])
    return owned


def unplanned_peak(
    snapshot: dict[str, Any],
    device: int,
    marker: str,
    first: int,
    last: int,
    owned: Collection[int],
    steps_per_period: int = 1,
    lend_arena: int = 0,
) -> int:
    """Peak bytes of everything outside the arena over periods ``first .. last``,
    given the trace indices of the allocations the arena ``owned``
    (``plan_owned``). With ``lend_arena`` (the arena size), the rest may also
    borrow arena space the owned allocations aren't using: an optimistic bound,
    since the runtime arena only fits a request in a contiguous gap that no
    later slot needs. A plan helps only if its arena plus this peak is below
    the memory reserved without it."""
    trace = snapshot["device_traces"][device]
    bounds = iteration_bounds(snapshot, device, marker)[::steps_per_period]
    if not 1 <= first <= last or first >= len(bounds):
        raise ValueError(
            f"periods {first}..{last} are outside the trace's full periods"
            f" 1..{len(bounds) - 1}"
        )
    lo, hi = bounds[first - 1], bounds[min(last, len(bounds) - 1)]
    owned = set(owned)
    free_at = frees(trace)[1]
    owned_free = {free_at[i]: trace[i]["size"] for i in owned if i in free_at}
    total = allocated_by_event(snapshot, device, trace)
    live = peak = 0
    for i, e in enumerate(trace):
        if i in owned:
            live += e["size"]
        elif i in owned_free:
            live -= owned_free[i]
        if lo <= e["time_us"] < hi:
            rest = total[i] - live
            if lend_arena:
                rest = max(0, rest - max(0, lend_arena - live))
            peak = max(peak, rest)
    return peak
