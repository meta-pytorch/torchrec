#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The two checks around a memory plan in the job: :class:`PlanGate` decides
whether a learned plan is worth loading, :class:`PlanGuard` whether a loaded plan
still helps. Both work on numbers the plan manager reads; settings are described
in :class:`.plan_manager.MemoryPlanManager`."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import NamedTuple

import torch

from .planner import MemoryPlan

logger: logging.Logger = logging.getLogger(__name__)

# Fewest extra requests that make a check window irregular (small plans).
_IRREGULAR_MIN_REQUESTS = 4


def switch_on_limit(device: int, reserved: int) -> int:
    """Memory the arena plus the unplanned peak must stay under to switch on;
    ``reserved`` is the memory reserved now.

    A job keeps growing its reserved memory toward what it can use, so the plan
    only has to fit there (with 2% slack): under the per-process memory cap if
    one is set, otherwise in the device's free memory plus what the allocator
    reserved. The guard after switch-on still catches a plan that makes reserved
    memory grow.
    """
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    if fraction >= 1.0:
        free, _ = torch.cuda.mem_get_info(device)
        usable = free + reserved
    else:
        usable = fraction * torch.cuda.get_device_properties(device).total_memory
    return max(reserved, int(0.98 * usable))


class PlanGate:
    """Decides whether a learned plan is worth loading: not degenerate, sizes
    steady enough, no worse than the job's first plan, under the switch-on
    limit, and (for a first plan) saving enough."""

    def __init__(
        self,
        *,
        min_saving: float = 0.02,
        max_out_of_tolerance: float | None = 0.01,
        loose_out_of_tolerance: float | None = 0.1,
        max_miss_cost: float = 0.02,
        relearn_never_worse: bool = True,
        max_arena_growth: float | None = 0.25,
        max_reserved_growth: float = 0.01,
        min_reserved_growth: int = 512 << 20,
        min_plan_fraction: float = 0.25,
        max_deferred_learns: int = 3,
    ) -> None:
        self.min_saving = max(0.0, min_saving)
        self.max_out_of_tolerance = max_out_of_tolerance
        self.loose_out_of_tolerance = loose_out_of_tolerance
        self.max_miss_cost = max_miss_cost
        self.relearn_never_worse = relearn_never_worse
        self.max_arena_growth = max_arena_growth
        self.max_reserved_growth = max_reserved_growth
        self.min_reserved_growth = min_reserved_growth
        self.min_plan_fraction = max(0.0, min_plan_fraction)
        self.max_deferred_learns = max(0, max_deferred_learns)
        # Guard baseline and arena of the first plan learned in the job: a re-learned
        # plan is held to them, so a recording that caught a burst (or the old arena's
        # pages) can't raise the level it is judged against.
        self.first_baseline = 0
        self.first_arena = 0
        self.prev_positions = 0
        self.prev_arena = 0
        # A degenerate window asks for a new recording, up to max_deferred_learns in a row.
        self.defer_learn = False
        self.deferred_learns = 0

    @property
    def relearned(self) -> bool:
        """Whether the job already loaded a plan it learned."""
        return self.first_baseline > 0

    def tolerance_ok(
        self, plan: MemoryPlan, level: int, miss_peaks: Callable[[], tuple[int, int]]
    ) -> bool:
        """Whether few enough learned bytes fall outside the size tolerance. Up to
        ``loose_out_of_tolerance`` they may, if the requests outside it would raise
        the peak of the tensors the plan doesn't own by at most ``max_miss_cost`` of
        ``level``; ``miss_peaks`` returns that peak without and with them."""
        if (
            self.max_out_of_tolerance is None
            or plan.out_of_tolerance <= self.max_out_of_tolerance
            or self._misses_are_cheap(plan, level, miss_peaks)
        ):
            return True
        logger.warning(
            "memory plan: %.1f%% of the learned bytes are outside the size tolerance, not planning",
            100 * plan.out_of_tolerance,
        )
        return False

    def worth_loading(
        self, plan: MemoryPlan, rest: int, level: int, switch_on_limit: int
    ) -> bool:
        """The gates a learned plan passes before it is loaded: not degenerate,
        no worse than the first plan (for a re-learned one), under the switch-on
        limit, and saving enough of ``level`` (for a first plan); ``rest`` is the
        peak of the tensors it doesn't own."""
        if self._is_degenerate(plan):
            return False
        if (
            self.relearned
            and self.relearn_never_worse
            and self._worse_than_first(plan, rest)
        ):
            return False
        if plan.arena + rest >= switch_on_limit:
            logger.warning(
                "memory plan: arena %.2f GiB + unplanned peak %.2f GiB >= limit %.2f GiB, not planning",
                plan.arena / 2**30,
                rest / 2**30,
                switch_on_limit / 2**30,
            )
            return False
        return self.relearned or self._saves_enough(plan.arena, rest, level)

    def loaded(self, baseline: int, positions: int, arena: int) -> int:
        """Records a plan learned in the job as it loads; returns the guard
        baseline to use, never above the first plan's with ``relearn_never_worse``."""
        if not self.first_baseline:
            self.first_baseline = baseline
            self.first_arena = arena
        elif self.relearn_never_worse:
            baseline = min(baseline, self.first_baseline)
        self.prev_positions = positions
        self.prev_arena = arena
        self.deferred_learns = 0
        return baseline

    def _is_degenerate(self, plan: MemoryPlan) -> bool:
        """An empty arena, or a plan much smaller than the previous one: the
        window caught something unusual, so it is recorded again later (up to
        ``max_deferred_learns`` times in a row)."""
        if not (
            plan.arena == 0
            or (
                self.prev_positions
                and (
                    len(plan.sizes) < self.min_plan_fraction * self.prev_positions
                    or plan.arena < self.min_plan_fraction * self.prev_arena
                )
            )
        ):
            return False
        if self.deferred_learns < self.max_deferred_learns:
            self.deferred_learns += 1
            self.defer_learn = True
            logger.warning(
                "memory plan: learned window is degenerate (%d positions, arena %.2f GiB), "
                "recording again later (%d of %d)",
                len(plan.sizes),
                plan.arena / 2**30,
                self.deferred_learns,
                self.max_deferred_learns,
            )
        else:
            logger.warning("memory plan: learned windows stay degenerate, not planning")
        return True

    def _worse_than_first(self, plan: MemoryPlan, rest: int) -> bool:
        """A re-learned plan whose arena grew too much, or whose footprint is
        above the first plan's guard level."""
        if (
            self.max_arena_growth is not None
            and self.first_arena
            and plan.arena > self.first_arena * (1 + self.max_arena_growth)
        ):
            logger.warning(
                "memory plan: re-learned arena %.2f GiB is more than %.0f%% above the first plan's %.2f GiB, not planning",
                plan.arena / 2**30,
                100 * self.max_arena_growth,
                self.first_arena / 2**30,
            )
            return True
        allowed = max(
            self.first_baseline * self.max_reserved_growth, self.min_reserved_growth
        )
        if plan.arena + rest > self.first_baseline + allowed:
            logger.warning(
                "memory plan: re-learned arena %.2f GiB + unplanned peak %.2f GiB exceed %.2f GiB "
                "(the first plan's level), not planning",
                plan.arena / 2**30,
                rest / 2**30,
                self.first_baseline / 2**30,
            )
            return True
        return False

    def _saves_enough(self, arena: int, rest: int, level: int) -> bool:
        """Whether a first plan is predicted to save at least ``min_saving`` of
        ``level``, the memory reserved without it (the guard's baseline)."""
        saving = level - (arena + rest)
        if self.min_saving <= 0 or saving >= self.min_saving * level:
            return True
        logger.warning(
            "memory plan: arena %.2f GiB + unplanned peak %.2f GiB would save %.2f GiB of the %.2f GiB "
            "reserved without the plan (below %.0f%%), not planning",
            arena / 2**30,
            rest / 2**30,
            saving / 2**30,
            level / 2**30,
            100 * self.min_saving,
        )
        return False

    def _misses_are_cheap(
        self, plan: MemoryPlan, level: int, miss_peaks: Callable[[], tuple[int, int]]
    ) -> bool:
        if (
            self.loose_out_of_tolerance is None
            or plan.out_of_tolerance > self.loose_out_of_tolerance
            or not level
        ):
            return False
        rest, missed = miss_peaks()
        logger.info(
            "memory plan: %.1f%% of the learned bytes are outside the size tolerance; they would add "
            "%.2f GiB to the unplanned peak (%.2f GiB reserved without the plan)",
            100 * plan.out_of_tolerance,
            (missed - rest) / 2**30,
            level / 2**30,
        )
        return missed - rest <= self.max_miss_cost * level


class CheckWindow(NamedTuple):
    """Match counts of one check window."""

    rate: float  # positions matched (requests matched if positions aren't known)
    request_rate: float
    missed: int
    expected: int  # requests the plan expects in a window
    extra: int  # requests beyond that
    irregular: bool


class Verdict(NamedTuple):
    """What the plan manager does after a check."""

    release: bool = False  # release the normal pool's cache
    trimmed: bool = False  # the release keeps a plan on whose cache crept up
    disable: str | None = None  # turn the plan off, for this reason
    variation_misses: int = 0  # misses that make the turn-off step-to-step variation
    final: bool = False  # turned off for good, no re-learn


class PlanGuard:
    """Decides, every check window, whether the active plan still helps: its
    match rate, allocation retries under it, and reserved memory against the
    level without it, with irregular windows pausing the checks and slow cache
    creep released instead of turning the plan off."""

    def __init__(
        self,
        *,
        min_match_rate: float = 0.5,
        check_periods: int = 3,
        grace_checks: int = 1,
        irregular_slack: float = 0.005,
        max_irregular_windows: int = 4,
        max_reserved_growth: float = 0.01,
        min_reserved_growth: int = 512 << 20,
        trim_cache: bool = True,
        trim_spacing: int = 2,
        trim_after_checks: int = 20,
        material_misses: float = 0.01,
        stock_cache_slack: float = 0.05,
        max_plan_retries: int | None = 2,
        relearn_never_worse: bool = True,
    ) -> None:
        self.min_match_rate = min_match_rate
        self.check_periods = max(1, check_periods)
        self.grace_checks = max(0, grace_checks)
        self.irregular_slack = irregular_slack
        self.max_irregular_windows = max(0, max_irregular_windows)
        self.max_reserved_growth = max_reserved_growth
        self.min_reserved_growth = min_reserved_growth
        self.trim_cache = trim_cache
        self.trim_spacing = max(1, trim_spacing)
        self.trim_after_checks = max(0, trim_after_checks)
        self.material_misses = material_misses
        self.stock_cache_slack = max(0.0, stock_cache_slack)
        self.max_plan_retries = max_plan_retries
        self.relearn_never_worse = relearn_never_worse
        self.trims = 0  # cache releases that kept a plan on
        # (step, allocation retries) when the plan manager started (or, for a plan
        # learned in the job, when its recording started; for a reused plan, a
        # period before it loads) and when the plan was loaded: the retry guard's
        # baseline rate. ``retries_ref`` is the start of the current check window
        # (None: the load).
        self.retries_start: tuple[int, int] | None = None
        self.start(0, 0)
        self.grace_left = 0  # grace starts when a plan loads

    def start(self, step: int, retries: int) -> None:
        """Resets the per-plan state as a plan loads at ``step``, with ``retries``
        allocation retries so far."""
        self.retries_at_load = (step, retries)
        self.retries_ref: tuple[int, int] | None = None
        self.grace_left = self.grace_checks  # checks left that skip the memory check
        self.irregular_streak = 0
        self.release_pending = False  # irregular steps may have left cache behind
        self.recent_extra: list[int] = []  # extra requests of the last windows
        # Reserved minus allocated memory at the first check after loading, then at
        # each check that wasn't paused.
        self.cached_ref: int | None = None
        self.first_cached: int | None = None  # cached memory at the plan's first check
        self.checks_since_trim = -1  # memory checks since the last cache release
        self.memory_checks = 0  # memory checks of the current plan

    def window(self, matched: int, missed: int, positions: int) -> CheckWindow:
        """The check window ending now, from the requests the plan matched and
        missed in it; ``positions`` is the plan's positions per period (0 if
        unknown)."""
        total = matched + missed
        request_rate = matched / total if total else 0.0
        rate = request_rate
        # Share of the plan's positions served in sequence: requests the plan
        # doesn't know (extra work in some steps, e.g. a metric every N steps) go
        # to the normal pool and don't lower it.
        if positions:
            rate = min(1.0, matched / (positions * self.check_periods))
        expected = positions * self.check_periods
        extra = max(0, total - expected)
        usual = min(self.recent_extra, default=0)
        self.recent_extra = (self.recent_extra + [extra])[-8:]
        slack = max(self.irregular_slack * expected, _IRREGULAR_MIN_REQUESTS)
        # Windows with far fewer requests than the plan's (e.g. forward-only eval
        # steps between training steps) are irregular too, not a mismatch.
        irregular = bool(expected) and (
            extra - usual > slack or expected - total > slack
        )
        return CheckWindow(rate, request_rate, missed, expected, extra, irregular)

    def check(
        self,
        window: CheckWindow,
        reserved: int,
        cached: int,
        *,
        baseline: int,
        stock_cached: int,
        relearned: bool,
        step: int,
        retries: int,
    ) -> Verdict:
        """Decides after ``window`` from reserved and cached memory now against
        ``baseline``, the level without the plan. ``stock_cached`` is what the
        stock allocator kept cached when the plan was learned; ``relearned``, whether
        the plan replaced an earlier one; ``retries``, allocation retries so far."""
        added = self._retries_added(step, retries)
        if self.cached_ref is None:
            self.cached_ref = cached
            self.first_cached = cached
        if self._paused(window):
            return Verdict()
        if window.rate < self.min_match_rate:
            return Verdict(
                disable=f"match rate {100 * window.rate:.1f}% below {100 * self.min_match_rate:.0f}%"
            )
        if self.grace_left > 0:
            self.grace_left -= 1
            return Verdict()
        if added is not None:
            return Verdict(
                disable=f"{added} more allocation retries (cache flushes) in a check window "
                "than before the plan"
            )
        return self._memory_check(
            window, reserved, cached, baseline, stock_cached, relearned
        )

    def _paused(self, window: CheckWindow) -> bool:
        """Irregular windows (e.g. a checkpoint save) pause the checks, up to
        ``max_irregular_windows`` in a row."""
        if window.irregular and self.irregular_streak < self.max_irregular_windows:
            self.irregular_streak += 1
            self.grace_left = max(0, self.grace_left - 1)
            self.release_pending = True
            logger.info(
                "memory plan: %d requests beyond the plan's %d (irregular steps), checks paused",
                window.extra,
                window.expected,
            )
            return True
        if not window.irregular:
            self.irregular_streak = 0
        return False

    def _memory_check(
        self,
        window: CheckWindow,
        reserved: int,
        cached: int,
        baseline: int,
        stock_cached: int,
        relearned: bool,
    ) -> Verdict:
        """Keeps the plan, releases the cache, or turns the plan off, from reserved
        memory against the level without the plan."""
        allowed = max(baseline * self.max_reserved_growth, self.min_reserved_growth)
        varied = max(0, window.missed - window.extra)
        material = varied >= self.material_misses * max(1, window.expected)
        # Nothing was reserved before loading (e.g. a plan loaded at startup), so
        # there is no baseline to compare against.
        over = bool(baseline) and reserved > baseline + allowed
        assert self.cached_ref is not None  # set by check
        cache_grew = cached - self.cached_ref > allowed
        self.cached_ref = cached
        if over and self.release_pending and cache_grew:
            self.release_pending = False
            logger.info(
                "memory plan: reserved %.2f GiB above %.2f GiB after irregular steps; cache released",
                reserved / 2**30,
                baseline / 2**30,
            )
            return Verdict(release=True)
        self.release_pending = False
        self.memory_checks += 1
        if self.checks_since_trim >= 0:
            self.checks_since_trim += 1
        recent_trim = 0 <= self.checks_since_trim <= self.trim_spacing
        if not over:
            return Verdict()
        stock_like = reserved - cached <= baseline + allowed
        if (
            self.trim_cache
            and not material
            and not recent_trim
            and self.memory_checks > self.trim_after_checks
            and stock_like
        ):
            # Reserved memory crossed the level only through cached memory (slow
            # fragmentation over hours) of a plan that has settled.
            self.trims += 1
            self.checks_since_trim = 0
            logger.info(
                "memory plan: reserved %.2f GiB above %.2f GiB from cached memory; cache released (%d)",
                reserved / 2**30,
                baseline / 2**30,
                self.trims,
            )
            return Verdict(release=True, trimmed=True)
        if (
            recent_trim
            and self.trim_cache
            and not material
            and stock_like
            and cached
            <= max(stock_cached, self.first_cached or 0)
            + max(allowed, self.stock_cache_slack * baseline)
        ):
            # The cache regrew right after a release, but no further than the stock
            # allocator kept cached: that is the pool's normal level, not the plan's.
            logger.info(
                "memory plan: reserved %.2f GiB above %.2f GiB right after a cache release, "
                "within the stock allocator's cache; plan kept",
                reserved / 2**30,
                baseline / 2**30,
            )
            return Verdict()
        if self.relearn_never_worse and relearned:
            return Verdict(
                disable=f"re-learned plan: reserved {reserved / 2**30:.2f} GiB above {baseline / 2**30:.2f} GiB "
                "(the first plan's level)",
                final=True,
            )
        # Most requests matched but a material share of the plan's positions
        # didn't (sizes outside the plan): the growth comes from step-to-step
        # variation, which a new plan meets with more slot headroom.
        return Verdict(
            disable=f"reserved {reserved / 2**30:.2f} GiB above {baseline / 2**30:.2f} GiB without the plan"
            + (" right after a cache release" if recent_trim else ""),
            variation_misses=varied if material else 0,
        )

    def _retries_added(self, step: int, retries: int) -> int | None:
        """Allocation retries the caching allocator added under the plan in the
        check window ending now beyond its rate before the plan, if more than
        ``max_plan_retries``; starts the next window."""
        now = (step, retries)
        ref = self.retries_ref or self.retries_at_load
        self.retries_ref = now
        if self.max_plan_retries is None or self.retries_start is None:
            return None
        start_step, start_retries = self.retries_start
        load_step, load_retries = self.retries_at_load
        rate = (load_retries - start_retries) / max(1, load_step - start_step)
        added = (now[1] - ref[1]) - rate * (now[0] - ref[0])
        return int(added) if added > self.max_plan_retries else None
