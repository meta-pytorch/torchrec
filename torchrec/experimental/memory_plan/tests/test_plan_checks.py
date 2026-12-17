#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""PlanGate and PlanGuard on plain numbers (no GPU, no plan manager)."""

import unittest

from torchrec.experimental.memory_plan.plan_checks import (
    CheckWindow,
    PlanGate,
    PlanGuard,
    Verdict,
)
from torchrec.experimental.memory_plan.planner import MemoryPlan

GIB: int = 1 << 30


def _plan(arena: int, positions: int = 10, out_of_tolerance: float = 0.0) -> MemoryPlan:
    return MemoryPlan(
        [GIB] * positions,
        [GIB] * positions,
        [0] * positions,
        arena,
        1,
        out_of_tolerance=out_of_tolerance,
    )


def _window(rate: float = 1.0, missed: int = 0, extra: int = 0) -> CheckWindow:
    return CheckWindow(rate, rate, missed, 300, extra, False)


class PlanGateTest(unittest.TestCase):
    def test_first_plan_must_save_enough(self) -> None:
        gate = PlanGate(min_saving=0.1)
        self.assertTrue(gate.worth_loading(_plan(4 * GIB), 4 * GIB, 10 * GIB, 20 * GIB))
        self.assertFalse(
            gate.worth_loading(_plan(6 * GIB), 4 * GIB, 10 * GIB, 20 * GIB)
        )

    def test_plan_must_fit_the_switch_on_limit(self) -> None:
        gate = PlanGate(min_saving=0.0)
        self.assertFalse(gate.worth_loading(_plan(4 * GIB), 4 * GIB, 10 * GIB, 8 * GIB))

    def test_empty_arena_defers_then_gives_up(self) -> None:
        gate = PlanGate(max_deferred_learns=1)
        self.assertFalse(gate.worth_loading(_plan(0), 0, 10 * GIB, 20 * GIB))
        self.assertTrue(gate.defer_learn)
        gate.defer_learn = False
        self.assertFalse(gate.worth_loading(_plan(0), 0, 10 * GIB, 20 * GIB))
        self.assertFalse(gate.defer_learn)

    def test_relearned_plan_is_held_to_the_first(self) -> None:
        gate = PlanGate(min_saving=0.5, max_arena_growth=0.25)
        self.assertEqual(gate.loaded(10 * GIB, 10, 4 * GIB), 10 * GIB)
        self.assertTrue(gate.relearned)
        # No minimum saving for a re-learned plan, but no worse than the first.
        self.assertTrue(gate.worth_loading(_plan(4 * GIB), 5 * GIB, 10 * GIB, 20 * GIB))
        self.assertFalse(
            gate.worth_loading(_plan(6 * GIB), 3 * GIB, 10 * GIB, 20 * GIB)
        )
        self.assertFalse(
            gate.worth_loading(_plan(4 * GIB), 7 * GIB, 10 * GIB, 20 * GIB)
        )
        # Nor much smaller than the previous plan.
        self.assertFalse(gate.worth_loading(_plan(GIB // 2), 0, 10 * GIB, 20 * GIB))
        self.assertTrue(gate.defer_learn)

    def test_loaded_baseline_never_rises_above_the_first(self) -> None:
        gate = PlanGate()
        gate.deferred_learns = 2
        self.assertEqual(gate.loaded(10 * GIB, 10, GIB), 10 * GIB)
        self.assertEqual(gate.deferred_learns, 0)
        self.assertEqual(gate.loaded(13 * GIB, 10, GIB), 10 * GIB)
        self.assertEqual(gate.loaded(9 * GIB, 10, GIB), 9 * GIB)
        self.assertEqual(
            PlanGate(relearn_never_worse=False).loaded(13 * GIB, 1, 1), 13 * GIB
        )

    def test_sizes_outside_the_tolerance(self) -> None:
        gate = PlanGate(max_out_of_tolerance=0.01, loose_out_of_tolerance=0.1)
        steady = _plan(GIB, out_of_tolerance=0.005)
        self.assertTrue(gate.tolerance_ok(steady, 10 * GIB, lambda: self.fail("read")))
        loose = _plan(GIB, out_of_tolerance=0.05)
        # Within loose_out_of_tolerance, it depends on what the misses cost.
        self.assertTrue(
            gate.tolerance_ok(loose, 10 * GIB, lambda: (GIB, GIB + GIB // 10))
        )
        self.assertFalse(gate.tolerance_ok(loose, 10 * GIB, lambda: (GIB, 2 * GIB)))
        wild = _plan(GIB, out_of_tolerance=0.2)
        self.assertFalse(gate.tolerance_ok(wild, 10 * GIB, lambda: self.fail("read")))


def _check(
    guard: PlanGuard,
    window: CheckWindow,
    reserved_gib: float,
    allocated_gib: float = 0,
    step: int = 0,
    retries: int = 0,
    relearned: bool = False,
) -> Verdict:
    reserved = int(reserved_gib * GIB)
    return guard.check(
        window,
        reserved,
        reserved - int(allocated_gib * GIB),
        baseline=10 * GIB,
        stock_cached=0,
        relearned=relearned,
        step=step,
        retries=retries,
    )


class PlanGuardTest(unittest.TestCase):
    def test_window_counts_positions_and_irregular_steps(self) -> None:
        guard = PlanGuard(check_periods=3)
        window = guard.window(270, 30, 100)
        self.assertEqual((window.rate, window.request_rate), (0.9, 0.9))
        self.assertEqual(
            (window.expected, window.extra, window.irregular), (300, 0, False)
        )
        window = guard.window(300, 120, 100)
        self.assertEqual(
            (window.rate, window.extra, window.irregular), (1.0, 120, True)
        )
        # Far fewer requests than the plan expects (e.g. eval steps) is irregular too.
        self.assertTrue(guard.window(30, 0, 100).irregular)
        # Without known positions, the rate is the share of requests matched.
        self.assertEqual(guard.window(30, 10, 0).rate, 0.75)

    def test_low_match_rate_turns_the_plan_off(self) -> None:
        verdict = _check(PlanGuard(min_match_rate=0.5), _window(rate=0.2), 10)
        self.assertIn("match rate 20.0%", verdict.disable or "")

    def test_grace_skips_the_memory_check(self) -> None:
        guard = PlanGuard(grace_checks=1, trim_cache=False)
        guard.start(0, 0)
        self.assertEqual(_check(guard, _window(), 12), Verdict())
        self.assertIn("without the plan", _check(guard, _window(), 12).disable or "")

    def test_irregular_window_pauses_and_releases_its_cache(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_cache=False)
        _check(guard, _window(), 10)
        irregular = CheckWindow(1.0, 1.0, 120, 300, 120, True)
        self.assertEqual(_check(guard, irregular, 12), Verdict())
        self.assertEqual(_check(guard, _window(), 12), Verdict(release=True))
        self.assertIsNotNone(_check(guard, _window(), 12).disable)

    def test_cache_creep_is_trimmed_once_settled(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_after_checks=0)
        _check(guard, _window(), 10, allocated_gib=9)
        self.assertEqual(
            _check(guard, _window(), 11, allocated_gib=9),
            Verdict(release=True, trimmed=True),
        )
        self.assertEqual(guard.trims, 1)
        # Crossing again right after a release, beyond the stock cache, turns it off.
        verdict = _check(guard, _window(), 11, allocated_gib=9)
        self.assertIn("right after a cache release", verdict.disable or "")

    def test_growth_in_live_tensors_turns_the_plan_off(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_after_checks=0)
        _check(guard, _window(), 10, allocated_gib=9)
        verdict = _check(guard, _window(), 12, allocated_gib=11.8)
        self.assertFalse(verdict.release)
        self.assertIsNotNone(verdict.disable)

    def test_misses_make_it_size_variation(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_cache=False)
        verdict = _check(guard, _window(missed=20), 12)
        self.assertEqual(verdict.variation_misses, 20)

    def test_relearned_plan_over_the_level_is_final(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_cache=False)
        verdict = _check(guard, _window(), 12, relearned=True)
        self.assertTrue(verdict.final)
        self.assertIn("first plan's level", verdict.disable or "")

    def test_allocation_retries_above_the_rate_before_the_plan(self) -> None:
        guard = PlanGuard(grace_checks=0, trim_cache=False, max_plan_retries=2)
        guard.retries_start = (0, 0)
        guard.start(100, 50)  # 50 retries in the 100 steps before the plan
        self.assertEqual(_check(guard, _window(), 10, step=120, retries=60), Verdict())
        verdict = _check(guard, _window(), 10, step=140, retries=80)
        self.assertIn("10 more allocation retries", verdict.disable or "")
