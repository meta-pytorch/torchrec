#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import random
import unittest
from collections.abc import Sequence
from typing import Any

from torchrec.experimental.memory_plan.planner import (
    _aligned_positions,
    _pack_cyclic,
    CyclicFirstFit,
    MemoryPlan,
    MemoryPlanner,
    Packer,
    plan_owned,
    unplanned_peak,
)
from torchrec.experimental.memory_plan.read_snapshot import STEP_MARKER
from torchrec.experimental.memory_plan.tests.fake_snapshot import FakeSnapshot, MIB


_SETTINGS: frozenset[str] = frozenset(
    ("packer", "slot_headroom", "release_delay_quantile", "max_life_jitter")
)


def _planner(**settings: Any) -> MemoryPlanner:
    return MemoryPlanner(tolerance=0.3, min_bytes=MIB, **settings)


def _plan_steps(steps: list[dict[str, Any]], **kwargs: Any) -> MemoryPlan:
    """Plans ``steps``; ``kwargs`` are planner settings or ``plan`` arguments."""
    snap = FakeSnapshot()
    snap.step()  # period 0: not used for learning
    for sizes in steps:
        snap.step(**sizes)
    snap.step()  # its marker is past the trace end: not used either
    settings = {k: v for k, v in kwargs.items() if k in _SETTINGS}
    args = {k: v for k, v in kwargs.items() if k not in _SETTINGS}
    return _planner(**settings).plan(
        snap.snapshot(), device=0, marker=STEP_MARKER, train=len(steps), **args
    )


def _pack_cyclic_reference(
    sizes: list[int], lives: list[int], period: int, order: str
) -> tuple[list[int], int]:
    """First-fit cyclic packing that checks every placed slot."""
    offsets = [-1] * len(sizes)
    placed: list[tuple[int, int, int, int]] = []
    if order == "size":
        ranked = sorted(range(len(sizes)), key=lambda k: (-sizes[k], k))
    else:
        ranked = sorted(
            range(len(sizes)), key=lambda k: (-max(1, lives[k]), -sizes[k], k)
        )
    top = 0
    for k in (k for k in ranked if lives[k] >= 0):
        end = k + max(1, lives[k])
        mine = [(k, end)] if end <= period else [(k, period), (0, end - period)]
        off = 0
        for lo, hi in sorted(
            (po, po + pz)
            for ps, pe, po, pz in placed
            if any(ps < me and ms < pe for ms, me in mine)
        ):
            if lo - off >= sizes[k]:
                break
            off = max(off, hi)
        offsets[k] = off
        top = max(top, off + sizes[k])
        placed += [(ms, me, off, sizes[k]) for ms, me in mine]
    return offsets, top


class PackCyclicTest(unittest.TestCase):
    def test_matches_reference(self) -> None:
        rng = random.Random(0)
        for n in (1, 7, 300):
            sizes = [rng.choice((1, 2, 3, 8)) * MIB for _ in range(n)]
            lives = [rng.choice((-1, 0, 1, 2, 5, 70, n - 1)) for _ in range(n)]
            for order in ("size", "life"):
                self.assertEqual(
                    _pack_cyclic(sizes, lives, n, order),
                    _pack_cyclic_reference(sizes, lives, n, order),
                )


class _FixedPacker(Packer):
    """Places every planned slot at offset 0; for checking injection only."""

    def pack(
        self, slots: Sequence[int], lives: Sequence[int], period: int
    ) -> tuple[list[int], int]:
        return [0 if life >= 0 else -1 for life in lives], max(slots)


class PackerTest(unittest.TestCase):
    def test_default_packer_keeps_the_smaller_of_both_orders(self) -> None:
        rng = random.Random(1)
        n = 50
        sizes = [rng.choice((1, 2, 3, 8)) * MIB for _ in range(n)]
        lives = [rng.choice((-1, 1, 2, 5, 20)) for _ in range(n)]
        best = min(
            (_pack_cyclic(sizes, lives, n, order) for order in ("size", "life")),
            key=lambda packed: packed[1],
        )
        self.assertEqual(CyclicFirstFit().pack(sizes, lives, n), best)

    def test_planner_uses_the_given_packer(self) -> None:
        steps = [{}, {}, {}]
        plan = _plan_steps(steps, packer=_FixedPacker())
        self.assertEqual(plan.offsets, [0, 0, 0])
        self.assertEqual(plan.arena, 4 * MIB)
        self.assertNotEqual(_plan_steps(steps).offsets, plan.offsets)


class MemoryPlanTest(unittest.TestCase):
    def test_disjoint_lifetimes_share_an_offset(self) -> None:
        plan = _plan_steps([{}, {}, {}])
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])
        self.assertEqual(list(plan.lives), [2, 2, 1])
        # A and C never overlap, so they share offset 0; B sits above them.
        self.assertEqual(plan.offsets, [0, 4 * MIB, 0])
        self.assertEqual(plan.arena, 6 * MIB)
        self.assertEqual(plan.out_of_tolerance, 0.0)

    def test_varying_size_gets_headroom(self) -> None:
        plan = _plan_steps([{}, {"a": 4 * MIB + MIB // 2}, {}])
        self.assertEqual(plan.out_of_tolerance, 0.0)
        # The largest size seen, plus the tolerance as headroom.
        self.assertGreaterEqual(plan.slots[0], int((4 * MIB + MIB // 2) * 1.3))
        self.assertEqual(plan.slots[1], 2 * MIB)

    def test_size_outside_tolerance_misses_the_plan(self) -> None:
        plan = _plan_steps([{}, {"a": 8 * MIB}, {}])
        self.assertGreater(plan.out_of_tolerance, 0.0)
        self.assertEqual(len(plan.out_of_tolerance_allocs), 1)

    def test_extra_request_aligns_by_sequence(self) -> None:
        # A step with an extra 16 MiB request and a slightly larger A: A, B and C
        # still align to the template, and only the extra request misses.
        plan = _plan_steps([{}, {"a": 4 * MIB + MIB // 2, "extra": 16 * MIB}, {}])
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])
        self.assertGreaterEqual(plan.slots[0], 4 * MIB + MIB // 2)
        self.assertEqual(len(plan.out_of_tolerance_allocs), 1)
        # Counted in requests, A lives 3 in that step (A, the extra request, B):
        # lifetimes come only from the steps that match the template one to one.
        self.assertEqual(list(plan.lives), [2, 2, 1])

    def test_template_is_the_period_the_others_agree_with(self) -> None:
        # The first period's A is larger; the template comes from the others.
        plan = _plan_steps([{"a": 4 * MIB + MIB // 2}, {}, {}])
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])

    def test_period_cut_off_by_the_trace_end_is_not_learned(self) -> None:
        snap = FakeSnapshot()
        for _ in range(3):
            snap.step()
        snap.alloc(16 * MIB)  # after the last marker, still live
        plan = _planner().plan(
            snap.snapshot(), device=0, marker=STEP_MARKER, train=3, gate_periods=[3]
        )
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])
        self.assertEqual(plan.out_of_tolerance, 0.0)

    def test_tensor_freed_after_the_trace_end_is_planned(self) -> None:
        snap = FakeSnapshot()
        for _ in range(3):
            snap.step()
        # The last training step's C is freed only after the snapshot.
        a = snap.alloc(4 * MIB)
        b = snap.alloc(2 * MIB)
        snap.free(a)
        snap.alloc(4 * MIB)
        snap.free(b)
        snap.end_step()
        snap.alloc(MIB // 2)  # keeps the last marker inside the trace
        plan = _planner().plan(snap.snapshot(), 0, STEP_MARKER, 3)
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])
        self.assertTrue(all(o >= 0 for o in plan.offsets))

    def test_gate_periods_only_count_misses(self) -> None:
        snap = FakeSnapshot()
        for a in (4 * MIB, 4 * MIB, 4 * MIB, 8 * MIB, 4 * MIB):
            snap.step(a=a)
        plan = _planner().plan(snap.snapshot(), 0, STEP_MARKER, 2, gate_periods=(3,))
        self.assertEqual(plan.sizes, [4 * MIB, 2 * MIB, 4 * MIB])
        self.assertGreater(plan.out_of_tolerance, 0.0)

    def test_lifetime_jitter_leaves_position_unplanned(self) -> None:
        steps = [{}, {"early_free_b": True}, {}]
        self.assertGreaterEqual(_plan_steps(steps).offsets[1], 0)
        self.assertEqual(_plan_steps(steps, max_life_jitter=0.1).offsets[1], -1)

    def test_release_delay_extends_lifetime(self) -> None:
        # A's free is requested before B is allocated, but other-stream work keeps
        # A busy until after (as with record_stream).
        snap = FakeSnapshot()
        for _ in range(4):
            a = snap.alloc(4 * MIB)
            snap.event("free_requested", a, 4 * MIB)
            b = snap.alloc(2 * MIB)
            snap.event("free_completed", a, 4 * MIB)
            snap.free(b)
            snap.end_step()
        for quantile in (None, 0.5):
            planner = _planner(release_delay_quantile=quantile)
            plan = planner.plan(snap.snapshot(), 0, STEP_MARKER, train=3)
            self.assertEqual(list(plan.lives), [2, 1])
            self.assertNotEqual(plan.offsets[0], plan.offsets[1])

    def test_free_pending_at_trace_end_adds_no_release_delay(self) -> None:
        snap = FakeSnapshot()
        for p in range(4):
            a = snap.alloc(4 * MIB)
            snap.event("free_requested", a, 4 * MIB)
            b = snap.alloc(2 * MIB)
            if p < 3:
                snap.event("free_completed", a, 4 * MIB)
            snap.free(b)
            snap.end_step()
        snap.alloc(MIB)  # keeps the last marker inside the trace
        planner = _planner(release_delay_quantile=1.0)
        plan = planner.plan(snap.snapshot(), 0, STEP_MARKER, train=3)
        self.assertEqual(list(plan.lives), [2, 1])

    def test_extra_request_in_a_long_step_aligns_quickly(self) -> None:
        tpl = [MIB, 2 * MIB] * 50_000
        seq = tpl[:50_000] + [3 * MIB] + tpl[50_000:]
        pairs = _aligned_positions(tpl, seq, 0.3)
        self.assertEqual(len(pairs), len(tpl))
        self.assertEqual(pairs[50_000], (50_000, 50_001))

    def test_unequal_steps_pair_only_sizes_within_tolerance(self) -> None:
        tpl = [MIB, 10 * MIB, MIB, MIB]
        pairs = _aligned_positions(tpl, [MIB, 500 * MIB, MIB], 0.3)
        self.assertNotIn((1, 1), pairs)
        self.assertIn((0, 0), pairs)

    def test_shifted_step_of_the_same_length_aligns_by_sequence(self) -> None:
        # One request missing at the start and one extra at the end.
        tpl = [8 * MIB, 16 * MIB, 24 * MIB, 32 * MIB]
        seq = [16 * MIB, 24 * MIB, 32 * MIB, 64 * MIB]
        self.assertEqual(_aligned_positions(tpl, seq, 0.3), [(1, 0), (2, 1), (3, 2)])

    def test_fixed_headroom_pads_steady_sizes(self) -> None:
        plan = _plan_steps([{}, {}], fixed_headroom=0.5)
        self.assertEqual(plan.slots, [6 * MIB, 3 * MIB, 6 * MIB])

    def test_side_stream_allocations_stay_unplanned(self) -> None:
        snap = FakeSnapshot()
        for _ in range(4):
            side = snap.alloc(2 * MIB, stream=7)
            main = snap.alloc(4 * MIB)
            snap.free(side)
            snap.free(main)
            snap.end_step()
        plan = _planner().plan(snap.snapshot(), 0, STEP_MARKER, train=3)
        self.assertEqual(plan.sizes, [4 * MIB])

    def test_no_allocations_in_training_periods(self) -> None:
        snap = FakeSnapshot()
        snap.step()
        with self.assertRaises(ValueError):
            _planner().plan(snap.snapshot(), 0, STEP_MARKER, 2, train_start=5)

    def test_empty_trace_raises_value_error(self) -> None:
        snapshot = FakeSnapshot().snapshot()
        with self.assertRaises(ValueError):
            _planner().plan(snapshot, 0, STEP_MARKER, 2)
        with self.assertRaises(ValueError):
            unplanned_peak(snapshot, 0, STEP_MARKER, 1, 1, owned=())


def _rest(snapshot: dict[str, Any], first: int, last: int, min_bytes: int = MIB) -> int:
    """Peak outside the arena of a plan learned from periods ``first .. last``."""
    plan = MemoryPlanner(tolerance=0.3, min_bytes=min_bytes).plan(
        snapshot, 0, STEP_MARKER, last - first + 1, train_start=first
    )
    owned = plan_owned(snapshot, 0, plan, STEP_MARKER, first, last)
    return unplanned_peak(snapshot, 0, STEP_MARKER, first, last, owned)


def _carried_steps(snap: FakeSnapshot, steps: int, carried_life: int) -> None:
    """Steps that request A (4 MiB), B (2 MiB) and X (10 MiB) last; each X is
    freed in the next step after ``carried_life - 1`` of its requests."""
    x = None
    for _ in range(steps):
        a = snap.alloc(4 * MIB)
        if x is not None and carried_life == 2:
            snap.free(x)
        b = snap.alloc(2 * MIB)
        if x is not None and carried_life == 3:
            snap.free(x)
        snap.free(a)
        snap.free(b)
        x = snap.alloc(10 * MIB)
        snap.end_step()
    if x is not None:
        snap.free(x)


class UnplannedPeakTest(unittest.TestCase):

    def test_unplanned_peak_excludes_planned_allocations(self) -> None:
        snap = FakeSnapshot()
        for _ in range(4):
            snap.step()
        snapshot = snap.snapshot(resident=100 * MIB)
        # Every large allocation is planned; only the resident memory remains.
        self.assertEqual(_rest(snapshot, 1, 3), 100 * MIB)
        # Without an arena, the steps' 6 MiB peak adds on top.
        self.assertEqual(
            unplanned_peak(snapshot, 0, STEP_MARKER, 1, 3, owned=()), 106 * MIB
        )

    def test_lent_arena_absorbs_unplanned_allocations(self) -> None:
        snap = FakeSnapshot()
        for _ in range(4):
            snap.step()
        snapshot = snap.snapshot()
        # With 3 MiB as the threshold, B (2 MiB) is the only unplanned allocation.
        self.assertEqual(_rest(snapshot, 1, 3, min_bytes=3 * MIB), 2 * MIB)
        # A and C never use more than 4 MiB of an 8 MiB arena, so B fits beside them.
        plan = MemoryPlanner(tolerance=0.3, min_bytes=3 * MIB).plan(
            snapshot, 0, STEP_MARKER, 3
        )
        owned = plan_owned(snapshot, 0, plan, STEP_MARKER, 1, 3)
        lent = unplanned_peak(snapshot, 0, STEP_MARKER, 1, 3, owned, lend_arena=8 * MIB)
        self.assertEqual(lent, 0)

    def test_unplanned_peak_counts_frees_pending_at_the_snapshot(self) -> None:
        snap = FakeSnapshot()
        for _ in range(4):
            snap.step()
        # Allocated after the window; its free is still pending at the snapshot.
        late = snap.alloc(10 * MIB)
        snap.event("free_requested", late, 10 * MIB)
        snapshot = snap.snapshot(resident=100 * MIB)
        snapshot["segments"][0]["blocks"].append(
            {"size": 10 * MIB, "state": "active_pending_free"}
        )
        self.assertEqual(_rest(snapshot, 1, 3), 100 * MIB)

    def test_tensor_from_the_period_before_is_planned(self) -> None:
        snap = FakeSnapshot()
        _carried_steps(snap, 6, carried_life=2)
        snapshot = snap.snapshot(resident=100 * MIB)
        # The X of period 1 is live in period 2 next to its A: both in the arena.
        self.assertEqual(_rest(snapshot, 2, 3), 100 * MIB)

    def test_unplanned_peak_rejects_windows_outside_the_trace(self) -> None:
        snap = FakeSnapshot()
        for _ in range(4):
            snap.step()
        snapshot = snap.snapshot()
        for first, last in ((0, 3), (3, 3), (3, 2)):
            with self.assertRaisesRegex(ValueError, "full periods"):
                unplanned_peak(snapshot, 0, STEP_MARKER, first, last, owned=())

    def test_tensor_living_longer_than_a_period_is_unplanned(self) -> None:
        snap = FakeSnapshot()
        _carried_steps(snap, 6, carried_life=3)
        snapshot = snap.snapshot(resident=100 * MIB)
        # X lives a full period (3 requests), so the plan leaves it out: at the
        # next B, the 10 MiB X is outside the arena.
        self.assertEqual(_rest(snapshot, 2, 3), 110 * MIB)

    def test_threshold_between_rounding_steps_selects_the_same_requests(self) -> None:
        snap = FakeSnapshot()
        for _ in range(5):
            snap.step(b=MIB + 200)
        snapshot = snap.snapshot(resident=100 * MIB)
        # B is above min_bytes but below it rounded up to 512 bytes; learning and
        # the plan's min_size must agree on it.
        self.assertEqual(_rest(snapshot, 1, 3, min_bytes=MIB + 100), 100 * MIB)

    def test_allocation_the_plan_declines_is_unplanned(self) -> None:
        snap = FakeSnapshot()
        for a in (4 * MIB, 4 * MIB, 4 * MIB, 8 * MIB, 4 * MIB):
            snap.step(a=a)
        snapshot = snap.snapshot(resident=100 * MIB)
        plan = MemoryPlanner(tolerance=0.3, min_bytes=MIB).plan(
            snapshot, 0, STEP_MARKER, 2
        )
        # Period 3's A (8 MiB) matches no position within the tolerance.
        owned = plan_owned(snapshot, 0, plan, STEP_MARKER, 3, 3)
        self.assertEqual(
            unplanned_peak(snapshot, 0, STEP_MARKER, 3, 3, owned), 108 * MIB
        )
