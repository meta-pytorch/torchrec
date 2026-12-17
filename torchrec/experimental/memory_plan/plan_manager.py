#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Learns a memory plan inside a training job and serves it from the forwarding allocator.

:class:`MemoryPlanManager` records the caching allocator's trace for a few steps,
builds a plan from it with :class:`.planner.MemoryPlanner`, and loads it into the
forwarding allocator's arena. Call :meth:`MemoryPlanManager.step` once per training
step, at the same point of each.
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from collections.abc import Collection
from typing import Any

import torch

from . import forwarding
from .learning import (
    _LearnInputs,
    BackgroundLearning,
    Learned,
    LearningSource,
    MemoryHistorySource,
)
from .plan_checks import CheckWindow, PlanGate, PlanGuard, switch_on_limit
from .plan_file import read_plan, SavedPlan, write_plan
from .planned import PlannedPool
from .planner import MemoryPlan, MemoryPlanner, plan_owned, unplanned_peak
from .read_snapshot import (
    iteration_bounds,
    regular_window,
    STEP_MARKER,
    window_reserved_peak,
)

__all__ = ["LearningSource", "MemoryHistorySource", "MemoryPlanManager"]

logger: logging.Logger = logging.getLogger(__name__)

_STAT_NAMES: tuple[str, ...] = (
    "hits",
    "hit_bytes",
    "unplanned",
    "misses",
    "overlaps",
    "locks",
    "resyncs",
    "arena_bytes",
    "refits",
    "stream_waits",
    "lends",
    "arena_mapped",
    "orphan_mapped",
)
# The expected footprint (arena + unplanned peak) leaves out the normal pool's own
# fragmentation; a reused plan's guard allows this much above it.
_REUSE_FOOTPRINT_MARGIN = 0.05


# What _learn reads and writes on the manager besides its arguments: a learning
# subprocess gets a copy and sends the written ones back.
_LEARN_WRITES: tuple[str, ...] = (
    "_gate",
    "_last_arena",
    "_period_positions",
    "_recorded_peak",
    "_stock_cached",
)
# Manager attributes a learning subprocess doesn't get (the background runner,
# the trace source, the allocator backend).
_NOT_FOR_LEARNING: frozenset[str] = frozenset(("_backend", "_source", "_background"))


def _learn_in_subprocess(
    state: dict[str, Any], snapshot: dict[str, Any], inputs: _LearnInputs
) -> tuple[Learned | None, dict[str, Any], str | None]:
    """Runs MemoryPlanManager._learn on a copy of the plan manager's state, in a learning
    subprocess (no CUDA: _learn reads the device only through ``inputs``).

    Returns the plan, the attributes ``_learn`` wrote, and the error
    ``_learn`` raised (None if it didn't): an error in ``_learn`` itself would
    repeat on a thread, so only a failure to run here falls back to one."""
    logging.basicConfig(level=logging.INFO)
    manager = MemoryPlanManager.__new__(MemoryPlanManager)
    manager.__dict__.update(state)
    try:
        learned = manager._learn(snapshot, inputs=inputs)
    except Exception:  # reported by the training process
        return None, {}, traceback.format_exc()
    return learned, {k: getattr(manager, k) for k in _LEARN_WRITES}, None


def _alloc_retries() -> int:
    return torch.cuda.memory_stats().get("num_alloc_retries", 0)


def _expandable_segments() -> bool:
    settings = torch._C._accelerator_getAllocatorSettings().replace(" ", "").lower()
    return "expandable_segments:true" in settings


def _read_saved(path: str) -> SavedPlan | None:
    """The plan saved at ``path``; None if there is none or it can't be read."""
    try:
        saved = read_plan(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("memory plan: can't read the plan at %s: %s", path, e)
        return None
    period = saved.metadata.get("steps_per_period", 1)
    footprint = saved.metadata.get("expected_footprint", 0)
    period_ok = isinstance(period, int) and _is_number(period) and period >= 1
    if not period_ok or not (_is_number(footprint) and footprint >= 0):
        logger.warning(
            "memory plan: bad metadata in the plan at %s (steps_per_period %r,"
            " expected_footprint %r)",
            path,
            period,
            footprint,
        )
        return None
    return saved


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class MemoryPlanManager:
    """Learns a memory plan inside the job, loads it, and drops it if it stops matching.

    The plan is served by the forwarding allocator (:mod:`.forwarding`), which the
    job installs before anything touches CUDA (late installation works too). The
    plan manager learns from the caching allocator's memory history: it records only
    while no plan is active, when every allocation goes through the caching
    allocator.

    Call :meth:`step` once per training step, at the same point in each step.
    The plan manager records the allocator trace for the ``learn_steps`` periods (plus
    one) before step ``start_after``, builds a plan from it, releases the allocator cache and
    loads the plan; the arena is reserved by the next large allocation. Learning
    in the job matters because compiled graphs (e.g. with benchmark-driven
    Inductor choices) are not always identical between runs, so a plan from
    another run can mismatch even with the same code.

    Every ``check_periods`` periods after loading, the plan manager disables the plan if
    fewer than ``min_match_rate`` of the large default-stream requests matched it
    in that window, or if reserved memory is above the run's level without the
    plan by more than ``max_reserved_growth`` of it (and at least
    ``min_reserved_growth`` bytes). That level is the highest memory reserved
    from the learning window to the end of the recording, read from the trace
    (between steps it can be far lower, e.g. at a memory cap, where each step's
    allocation retry releases the cache), and the highest of all recordings
    after a re-learn. A plan learned from unrepresentative steps (e.g. warmup)
    can match most requests and still cost memory, so the match rate alone is
    not enough. Over hours, a run's cached free memory keeps growing as its
    pool fragments (a run that never planned too), so reserved memory can cross
    the level while the plan still saves memory. When reserved memory is above
    the level, few of the plan's positions missed (``material_misses``) and
    the arena plus allocated memory fit under it, the plan manager releases the
    normal pool's cache (``trim_cache``) instead of turning the plan off, once
    the plan has passed ``trim_after_checks`` memory checks (growth soon after
    loading is the plan settling, and a pool emptied that early meets the next
    burst of extra requests with no cache); the plan turns off if memory is
    above the level again within ``trim_spacing`` checks of a release (cache
    regrowing that fast comes from the plan, not from slow fragmentation). The first ``grace_checks`` checks after loading
    skip the memory check, while the arena maps and tensors from before the
    switch are freed.
    A check window with more requests than the plan's periods, by
    ``irregular_slack`` of them beyond the fewest extra requests of the recent
    windows (irregular steps, e.g. a checkpoint save or a metric computed every N
    steps), pauses both checks, for at most ``max_irregular_windows`` windows in
    a row; if reserved memory is then above the level and the growth is cached
    memory rather than live tensors, the cache those steps left is released once
    and the next window decides. Misses in such a window are its extra requests,
    not size variation. On disable, the arena returns
    to the allocator's pool once its last tensor is freed; the normal pool keeps
    its cache (releasing it made the pool regrow above a run that never
    planned), except without expandable segments, where the arena was one
    allocation and the cache is released once it is back, and except with
    ``release_after_off``, where a plan that stays off releases the normal
    pool's cache once, that many steps after the arena is back, when the pool
    regrown around the old arena's tensors holds more cache than a run that
    never planned would. Up to
    ``max_relearns`` times, once the old arena is released and at least
    ``relearn_spacing`` steps after the previous plan loaded, the plan manager then records and learns a new plan from the steps that follow (e.g. after a
    recompile changed the allocation pattern, when the first plan was learned from
    steps that were still changing, or when the footprint drifted over a long
    run) instead of staying disabled.

    Before loading, the plan manager skips the plan if its arena plus the peak of the
    tensors it would not own (from the recorded steps) doesn't fit in the memory
    the job can use: 98% of the per-process memory cap if one is set, otherwise
    98% of the device memory that is free or reserved by the allocator. It also
    skips the plan if more than ``max_out_of_tolerance`` of the recorded large
    allocation bytes fall outside ``tolerance`` of their position (e.g. steps
    with variable sequence lengths), over up to twice ``learn_steps`` regular
    periods: those requests would miss the plan and grow the normal pool next to
    the arena. Up to ``loose_out_of_tolerance``, it plans anyway if counting
    those requests outside the plan raises the recorded peak of the tensors it
    would not own by at most ``max_miss_cost`` of the level without the plan.

    Disabling stops placements in the arena; with ``drain_unmap`` (the default)
    the allocator lets go of the arena at once and unmaps each of its 2 MiB pages
    as soon as nothing in it is live (before the normal pool grows), so turning a
    plan off never needs memory for the whole arena, only the pages of planned
    tensors still alive stay mapped, and a new plan can load right away. Without
    ``drain_unmap``, if the GPU's free memory plus the allocator's cached free
    memory is smaller than the arena, the plan manager keeps the plan and logs a
    warning instead of risking an out-of-memory error.

    A turn-off from reserved growth while a material share of the plan's
    positions missed (``material_misses``) is attributed to step-to-step size
    variation; the next plan is learned with ``slot_headroom`` raised by
    ``variation_headroom_step`` (within ``max_relearns``), positions that didn't
    vary in its learning periods get the raised part as headroom too (sizes that
    drift slowly), and the ``max_out_of_tolerance`` check still applies to it.

    In the allocator, a planned tensor whose slot is still busy goes to an arena
    gap that no planned position needs during its expected lifetime; after a run
    of misses the matcher searches the whole plan again. A planned tensor freed
    while another stream still uses it (``record_stream``, e.g. an asynchronous
    copy to host) releases its slot after the delay learned for its position, and
    the next tensor placed there waits on the GPU for that stream's work instead
    of the slot counting as busy. With expandable segments, the arena is mapped
    in chunks as planned tensors first reach them, so loading a plan doesn't
    reserve the whole arena at once.

    If memory history is already being recorded (e.g. a snapshot window), the
    plan manager reads that recording instead of starting its own.

    With ``background_learn`` (the default), the plan is computed on a background
    thread while training continues on the caching allocator: the recording's
    snapshot and the device readings learning needs are taken at the step that
    ends the recording, and the plan loads at the first step after the thread
    finishes. Without it, that step waits for the plan (several seconds on large
    traces). The fastest start is a saved plan (``save_plan`` in one run,
    ``plan_path`` in the next): no recording and no learning, and with a matching
    fingerprint the plan loads right at ``start_after``.

    A plan learned in one run can be reused by the next one to cover the steps
    before the in-job plan would switch on. ``save_plan`` writes the learned plan
    to one JSON file (``plan_file``), with a fingerprint of the run, the period
    and the expected footprint (arena plus unplanned peak). With ``plan_path`` and a saved
    fingerprint equal to this run's (``reuse_fast``), the allocator matches the
    period starting at ``start_after`` against the plan; otherwise it matches the
    period before ``start_after``. Either way it doesn't serve from the plan or map
    its arena while checking, and the plan loads only if at least ``verify_match``
    of those requests matched; else the run learns its own, with no arena ever
    mapped. A loaded reused plan is checked again on its first period.
    The memory guard of a reused plan compares reserved memory against the saved
    expected footprint (plus 5% for the normal pool's own fragmentation), since
    memory reserved right before an early load is not a steady-state baseline.
    Runs can allocate groups of same-size tensors in different orders; the
    matcher resyncs within 128 positions of its cursor.

    Args:
        start_after: step count at which the plan is loaded.
        learn_steps: periods recorded to learn the plan.
        spare_periods: extra periods recorded so the learning window can skip
            periods with extra requests (e.g. a metric computed every N steps).
        steps_per_period: steps covered by one plan period; tensors that live
            across step boundaries (e.g. with memory stashing) need a longer one.
        min_size: smallest allocation (bytes) the plan covers.
        tolerance: relative size change still matched to a planned allocation.
        slot_headroom: margin added to the largest learned size of a position
            whose size varied (None: ``tolerance``).
        max_out_of_tolerance: skip planning if more than this share of the
            learned large allocation bytes is outside ``tolerance`` of its
            position (None: no check).
        loose_out_of_tolerance: plan up to this share outside ``tolerance`` if
            those requests would cost the normal pool at most ``max_miss_cost``
            (None: ``max_out_of_tolerance`` is final).
        max_miss_cost: share of the level without the plan that requests outside
            ``tolerance`` may add to the peak of the tensors the plan doesn't own.
        min_match_rate: below this match rate (the share of the plan's positions
            served in sequence over a check window) the plan is disabled. The plan is
            kept instead if the GPU has too little free memory to hold the arena
            while the normal pool regrows.
        check_periods: periods per match-rate and memory check.
        grace_checks: checks after loading that skip the memory check.
        irregular_slack: a check window with this share of the plan's requests
            more than the recent windows is irregular and pauses the checks.
        max_irregular_windows: irregular windows in a row that pause the checks.
        max_reserved_growth: allowed relative growth of reserved memory over the
            level without the plan (the highest reserved while recording, at most
            the per-process memory cap).
        trim_cache: release the normal pool's cache when reserved memory crosses
            the level through cached free memory, instead of turning the plan off.
        trim_spacing: checks after a cache release within which crossing the
            level again turns the plan off.
        trim_after_checks: memory checks of a plan before its cache may be
            released.
        release_after_off: steps after a final turn-off's arena is back to release
            the normal pool's cache once (None: never).
        min_reserved_growth: allowed growth in bytes, whichever of the two is
            larger.
        material_misses: share of the plan's positions per check window that must
            miss for a reserved-growth turn-off to count as step-to-step size
            variation (fewer misses: the plan is re-learned as is).
        variation_headroom_step: added to ``slot_headroom`` for the plan learned
            after a variation turn-off.
        plan_path: reuse this plan (written by ``save_plan`` or :func:`write_plan`)
            instead of learning one, after the ``verify_match`` check.
        save_plan: write the plan learned in the job (with its metadata) here.
        verify_match: share of the large requests of the checked period that must
            match the reused plan (None: load without the check).
        fingerprint: caller's description of the run (e.g. package version,
            batch size, model-config hash), saved with the plan together with the
            torch build; a reused plan with a different fingerprint is logged.
        reuse_fast: for a reused plan whose saved fingerprint equals this run's,
            check the period starting at ``start_after`` (right after compile, for
            example) instead of the one before it.
        release_delay_quantile: release delay of positions freed while other
            streams still use them (``record_stream``): this quantile of the delays
            seen at positions of the same size over the learning periods (None: each
            position's median).
        max_life_jitter: leave positions unplanned if their lifetime varied by more
            than this fraction across the learning periods (None: plan them all).
        settle_release: release the allocator cache once more one period after
            loading, when tensors allocated before the switch are gone; without it
            their memory stays reserved next to the arena.
        max_relearns: how many times a disabled plan is replaced by a newly learned
            one; 0 keeps the first disable final.
        relearn_spacing: steps from loading a plan to recording its replacement.
        relearn_never_worse: hold a re-learned plan to the first plan's guard
            level: its baseline never rises above it, a re-learned plan whose arena
            plus unplanned peak exceeds it isn't loaded, and a re-learned plan that
            crosses it is disabled for good. Without this, a recording taken right
            after a burst (or while the old arena's pages are still mapped) can raise
            the baseline and let an inflated plan stay on.
        max_relearn_headroom: total slot headroom re-learns may add after
            step-to-step size variation.
        max_arena_growth: largest arena of a re-learned plan, as a fraction above
            the first plan's arena (None: no limit).
        min_plan_fraction: a learned window with fewer positions or a smaller arena
            than this fraction of the previous plan's (or an empty arena) is
            recorded again ``relearn_spacing`` steps later instead of loaded.
        max_deferred_learns: how many degenerate windows in a row are recorded
            again before the plan manager gives up.
        oob_fit: a request that misses the plan (size outside the tolerance or above
            its slot, e.g. a step with longer sequences) takes an arena gap no planned
            position needs during the expected position's lifetime before the normal
            pool grows.
        drain_unmap: once the plan is turned off, unmap arena pages nothing uses
            any more before the normal pool grows, instead of holding the whole arena
            until its last tensor is freed.
        relearn_after_variation: also re-learn (with more slot headroom) after a
            turn-off attributed to step-to-step size variation. False keeps such a
            plan off. Turn-offs from a low match rate (e.g. the pattern changed)
            re-learn either way.
        stop_recording: stop the memory-history recording the plan manager started once
            it has learned the plan. Pass False when another component (e.g. a
            memory snapshot window) may turn recording on during the learning
            steps: stopping would end that recording too.
        background_learn: compute the plan in the background while training
            continues, and load it at the first step after it is ready, instead of
            at the step that ends the recording.
        learn_in_subprocess: with ``background_learn``, compute the plan in a
            spawned subprocess, so the pure-Python packing doesn't hold the
            training process's GIL; on any failure to use one, a background
            thread computes it instead.
        learning_source: where the allocation trace comes from (default: the
            caching allocator's memory history).
        min_saving: the first plan learned in the job switches on only if it is
            predicted to save at least this fraction of the memory reserved
            without it (arena plus unplanned peak against the reserved level);
            below that, switching on and off again costs more than it saves
            (0: no minimum).
        max_plan_retries: allocation retries (cache flushes) the caching
            allocator may add under the plan in one check window beyond its rate
            before the plan; more turns the plan off (None: no limit).
        learn_timeout_s: background learning that takes longer than this many
            seconds is abandoned and planning turned off (None: no limit).
    """

    def __init__(
        self,
        *,
        start_after: int = 8,
        learn_steps: int = 3,
        spare_periods: int = 4,
        steps_per_period: int = 1,
        min_size: int = 8 << 20,
        tolerance: float = 0.3,
        min_match_rate: float = 0.5,
        check_periods: int = 3,
        grace_checks: int = 1,
        irregular_slack: float = 0.005,
        max_irregular_windows: int = 4,
        max_reserved_growth: float = 0.01,
        trim_cache: bool = True,
        trim_spacing: int = 2,
        trim_after_checks: int = 20,
        min_reserved_growth: int = 512 << 20,
        material_misses: float = 0.01,
        variation_headroom_step: float = 0.15,
        plan_path: str | None = None,
        stop_recording: bool = True,
        max_life_jitter: float | None = None,
        settle_release: bool = True,
        max_relearns: int = 3,
        relearn_spacing: int = 200,
        slot_headroom: float | None = 0.15,
        max_out_of_tolerance: float | None = 0.01,
        loose_out_of_tolerance: float | None = 0.1,
        max_miss_cost: float = 0.02,
        oob_fit: bool = True,
        drain_unmap: bool = True,
        release_after_off: int | None = 20,
        relearn_after_variation: bool = True,
        save_plan: str | None = None,
        verify_match: float | None = 0.9,
        fingerprint: dict[str, Any] | None = None,
        reuse_fast: bool = True,
        release_delay_quantile: float | None = 0.9,
        relearn_never_worse: bool = True,
        max_relearn_headroom: float = 0.15,
        max_arena_growth: float | None = 0.25,
        min_plan_fraction: float = 0.25,
        max_deferred_learns: int = 3,
        stock_cache_slack: float = 0.05,
        background_learn: bool = True,
        learning_source: LearningSource | None = None,
        min_saving: float = 0.02,
        max_plan_retries: int | None = 2,
        learn_in_subprocess: bool = True,
        learn_timeout_s: float | None = 900.0,
    ) -> None:
        self.start_after = start_after
        self.learn_steps = max(1, learn_steps)
        self.spare_periods = max(0, spare_periods)
        self.steps_per_period = max(1, steps_per_period)
        # A reused plan's period applies only while it is in use.
        self._job_steps_per_period = self.steps_per_period
        self.min_size = min_size
        self.tolerance = tolerance
        self.slot_headroom = slot_headroom
        self.check_periods = max(1, check_periods)
        self.release_after_off = release_after_off
        self.variation_headroom_step = variation_headroom_step
        self.max_life_jitter = max_life_jitter
        self.settle_release = settle_release
        self.plan_path = plan_path
        self.save_plan = save_plan
        self.verify_match = verify_match
        self.fingerprint = dict(fingerprint or {})
        self.reuse_fast = reuse_fast
        self.release_delay_quantile = release_delay_quantile
        self.verify_ratio: float | None = None
        # A reused plan is checked again on its first period after loading.
        self._check_first_period = False
        self._verify_until = 0
        self._reuse_fast: bool | None = None  # decided at the first idle step
        self._expected_footprint = 0
        self._reused = False
        # The reused plan, once read.
        self._saved: SavedPlan | None = None
        if plan_path is not None:
            self._saved = _read_saved(plan_path)
            period = (
                self._saved.metadata.get("steps_per_period") if self._saved else None
            )
            if period and period != steps_per_period:
                logger.warning(
                    "memory plan: reused plan has a %d-step period, not %d; using %d",
                    period,
                    steps_per_period,
                    period,
                )
                self.steps_per_period = max(1, period)
        self.max_relearns = max_relearns
        self.relearn_spacing = max(0, relearn_spacing)
        self._loaded_at = 0  # step the current plan loaded at
        self._awaiting_arena = False
        self._backend = PlannedPool()
        self.oob_fit = oob_fit
        self.drain_unmap = drain_unmap
        self.relearn_after_variation = relearn_after_variation
        self.max_relearn_headroom = max(0.0, max_relearn_headroom)
        self._added_headroom = 0.0  # variation headroom added by re-learns so far
        self._last_arena = 0  # arena of the plan _learn returned
        self.background_learn = background_learn
        self._background = BackgroundLearning(learn_in_subprocess, learn_timeout_s)
        self._gate = PlanGate(
            min_saving=min_saving,
            max_out_of_tolerance=max_out_of_tolerance,
            loose_out_of_tolerance=loose_out_of_tolerance,
            max_miss_cost=max_miss_cost,
            relearn_never_worse=relearn_never_worse,
            max_arena_growth=max_arena_growth,
            max_reserved_growth=max_reserved_growth,
            min_reserved_growth=min_reserved_growth,
            min_plan_fraction=min_plan_fraction,
            max_deferred_learns=max_deferred_learns,
        )
        self._guard = PlanGuard(
            min_match_rate=min_match_rate,
            check_periods=check_periods,
            grace_checks=grace_checks,
            irregular_slack=irregular_slack,
            max_irregular_windows=max_irregular_windows,
            max_reserved_growth=max_reserved_growth,
            min_reserved_growth=min_reserved_growth,
            trim_cache=trim_cache,
            trim_spacing=trim_spacing,
            trim_after_checks=trim_after_checks,
            material_misses=material_misses,
            stock_cache_slack=stock_cache_slack,
            max_plan_retries=max_plan_retries,
            relearn_never_worse=relearn_never_worse,
        )
        self._source: LearningSource = learning_source or MemoryHistorySource()
        # Cached (reserved but free) memory when the plan was learned, i.e. what the
        # stock allocator kept cached: the plan's own cache may regrow that far.
        self._stock_cached = 0
        self.relearns = 0
        # Whether the active plan replaced an earlier plan learned in this job.
        self._plan_relearned = False
        # Turn-offs attributed to step-to-step size variation (not re-learned).
        self.variation_disables = 0
        self._fixed_headroom = 0.0  # slot headroom of positions that didn't vary
        self.disable_reason = ""
        self._device: int | None = None  # device the plan was loaded on
        # idle -> recording -> active -> disabled; with re-learning, a disabled plan
        # goes active -> draining -> idle and the cycle repeats. A reused plan goes
        # idle -> (verifying ->) active.
        self.state = "idle"
        # Result of the latest match-rate and memory check, for callers to log.
        self.last_check: dict[str, Any] = {}
        self._steps = 0
        self._since_load = 0
        self._last_counts = (0, 0)
        self._owns_recording = False
        self.stop_recording = stop_recording
        self._reserved_before = 0
        self._period_positions = (
            0  # positions per period of the plan learned in the job
        )
        # Highest reserved memory from the learning window to the end of the
        # recording (any recording, so a re-learned plan's baseline never drops
        # after a turn-off): the guard's baseline, since memory reserved at load
        # can sit right after a cache flush (e.g. at a cap).
        self._recorded_peak = 0
        self._off_release_at = -1  # step to release the cache at after a final turn-off
        self._release_in = -1  # steps until the arena is released after a disable
        self._record_at = start_after - self._record_len()
        self._learn_at = start_after

    def step(self) -> None:
        """Mark the end of a training step.

        An error in the plan manager turns planning off (and is logged) instead of
        reaching the training loop."""
        try:
            self._step()
        except Exception:  # a plan manager bug must never stop training
            logger.exception("memory plan: plan manager error, planning turned off")
            self._fail("plan manager error")

    def close(self) -> None:
        """Turns planning off for good: stops background learning and an owned
        recording, and turns the plan off. Call when training ends or fails: a
        learning subprocess still running would otherwise hold up the
        interpreter's exit. A later ``step()`` only releases the arena."""
        if self.state == "disabled":
            self._background.stop()
            self._stop_owned_recording()
        else:
            self._fail("closed")

    def _fail(self, reason: str) -> None:
        """Turns planning off for good after an error or a stuck learning run."""
        # A plan that served keeps its arena: release it as _disable does, unless
        # the error came from that release (the state is already disabled).
        release = self.state in ("active", "draining") or (
            self.state != "disabled" and (self._release_in > 0 or self._awaiting_arena)
        )
        self.state = "disabled"
        self.disable_reason = reason
        self._release_in = self.steps_per_period + 1 if release else -1
        self._awaiting_arena = False
        self._off_release_at = -1
        self._background.stop()
        self._stop_owned_recording()
        try:
            if forwarding.is_installed():
                self._backend.disable()
        except Exception:  # _fail runs inside step()'s error handling
            logger.exception("memory plan: could not turn the plan off")

    def _stop_owned_recording(self) -> None:
        if self._owns_recording:
            self._owns_recording = False
            try:
                self._source.stop()
            except Exception:  # runs inside step()'s error handling
                logger.exception("memory plan: could not stop the recording")

    def _step(self) -> None:
        with torch.autograd.profiler.record_function(STEP_MARKER):
            pass
        self._steps += 1
        if self._guard.retries_start is None:
            self._guard.retries_start = (self._steps, _alloc_retries())
        if self.state == "idle":
            self._idle_step()
        elif self.state == "recording":
            if self._steps >= self._learn_at:
                self._end_recording()
        elif self.state == "learning":
            self._finish_learning()
        elif self.state == "verifying":
            if self._steps >= self._verify_until:
                self._finish_verify()
        elif self.state == "active":
            self._active_step()
        else:
            self._off_step()

    def _idle_step(self) -> None:
        if self.plan_path is not None:
            self._reuse_step()
            return
        if self._steps < self._record_at:
            return
        # Without the forwarding allocator no plan can load: don't record.
        self._require_wrapper()
        # Reuse a recording someone else started (e.g. a snapshot window).
        # Restart its own, so a re-learn sees only steps without the plan.
        if self._owns_recording:
            self._source.stop()
        self._owns_recording = self._source.start()
        # The retry guard's baseline: steps without a plan, past startup.
        self._guard.retries_start = (self._steps, _alloc_retries())
        self.state = "recording"

    def _end_recording(self) -> None:
        snapshot = self._source.snapshot()
        reserved = torch.cuda.memory_reserved() + self._backend.footprint_adjustment()
        if self._owns_recording and self.stop_recording:
            self._source.stop()
            self._owns_recording = False
        if self.background_learn:
            self._start_learning(snapshot, self._learn_inputs(reserved))
        else:
            self._apply_learned(self._learn(snapshot, reserved))

    def _active_step(self) -> None:
        self._since_load += 1
        if self._since_load % self.steps_per_period != 0:
            return
        self._backend.boundary()
        if self._check_first_period:
            self._check_first_period = False
            if not self._first_period_matches():
                return
        if self.settle_release and self._since_load == self.steps_per_period:
            torch.cuda.empty_cache()
        if self._since_load % (self.check_periods * self.steps_per_period) == 0:
            self._check()

    def _off_step(self) -> None:
        """Disabled or draining: release the arena, then (after a final turn-off)
        the normal pool's cache, when they are due."""
        if self._release_in > 0:
            self._release_in -= 1
            if self._release_in == 0:
                self._after_release()
        elif self._awaiting_arena:
            self._after_release()
        elif 0 <= self._off_release_at <= self._steps:
            self._off_release_at = -1
            torch.cuda.empty_cache()
            logger.info("memory plan: normal pool cache released after the turn-off")

    def _start_learning(self, snapshot: dict[str, Any], inputs: _LearnInputs) -> None:
        self.state = "learning"
        state = {k: v for k, v in self.__dict__.items() if k not in _NOT_FOR_LEARNING}
        self._background.start(
            snapshot, inputs, self._learn_on_thread, _learn_in_subprocess, state
        )

    def _learn_on_thread(
        self, snapshot: dict[str, Any], inputs: _LearnInputs
    ) -> Learned | None:
        return self._learn(snapshot, inputs=inputs)

    def _finish_learning(self) -> None:
        """At a step boundary: apply the background run's plan once it is ready."""
        background = self._background
        result = background.poll()
        if result is None:
            if background.timed_out():
                logger.warning(
                    "memory plan: learning took over %.0f s, not planning",
                    background.timeout_s,
                )
                self._fail(f"learning took over {background.timeout_s:.0f} s")
            return
        learned, error, updates = result
        if error is not None:
            logger.warning("memory plan: learning failed, not planning:\n%s", error)
            self._fail("learning failed")
            return
        # What a learning subprocess wrote on its copy of the plan manager.
        self.__dict__.update(updates)
        self._apply_learned(learned)

    def _apply_learned(self, learned: Learned | None) -> None:
        if learned is None and self._gate.defer_learn:
            self._gate.defer_learn = False
            self._schedule_record(self._steps + self.relearn_spacing)
        elif learned is None:
            self._fail("no plan learned")
        else:
            if self.save_plan is not None:
                self._save(learned.plan, learned.unplanned_peak, learned.fingerprint)
            # Learned in this job, even if a reused plan came before it.
            self._reused = False
            self._load(learned.plan, self.tolerance)

    def _after_release(self) -> None:
        # The allocator picks up a new plan only once the old arena is back, which
        # (without drain_unmap) waits for planned tensors that outlive the turn-off.
        self._awaiting_arena = self.stats()["arena_mapped"] > 0
        if self._awaiting_arena:
            return
        if not _expandable_segments():
            # The arena was one allocation, now cached in the normal pool.
            torch.cuda.empty_cache()
        elif self.state == "disabled" and self.release_after_off is not None:
            self._off_release_at = self._steps + self.release_after_off
        if self.state == "draining":
            self._schedule_record(
                max(
                    self._steps + 1,
                    self._loaded_at + self.relearn_spacing - self._record_len(),
                )
            )

    def _record_len(self) -> int:
        """Steps recorded to learn a plan: the training and spare periods, one
        extra period so tensors that outlive the last of them still get a free
        time, and one step early, since the first marker opens the first period."""
        return (self.learn_steps + 1 + self.spare_periods) * self.steps_per_period + 1

    def _schedule_record(self, at: int) -> None:
        self._record_at = at
        self._learn_at = at + self._record_len()
        self.state = "idle"

    def stats(self) -> dict[str, int]:
        """Allocator plan counters of the device the plan was loaded on."""
        stats = self._backend.stats()
        return {name: stats[name] for name in _STAT_NAMES}

    def _orphan_mapped(self) -> int:
        """Bytes still mapped in turned-off arenas: memory a new plan isn't charged for."""
        if not forwarding.is_installed():
            return 0
        return self._backend.stats()["orphan_mapped"]

    def _require_wrapper(self) -> None:
        if not forwarding.is_installed():
            raise RuntimeError(
                "MemoryPlanManager needs the forwarding allocator installed "
                "(torchrec.experimental.memory_plan.forwarding.install)"
            )

    def _learn_inputs(self, reserved: int | None = None) -> _LearnInputs:
        """The device readings :meth:`_learn` needs; ``reserved`` is the memory
        reserved when the snapshot was taken (read now if None)."""
        device = torch.cuda.current_device()
        if reserved is None:
            reserved = (
                torch.cuda.memory_reserved(device)
                + self._backend.footprint_adjustment()
            )
        live_level, cap = self._live_level_and_cap(device)
        return _LearnInputs(
            device=device,
            reserved=reserved,
            allocated=torch.cuda.memory_allocated(device),
            orphan=self._orphan_mapped(),
            live_level=live_level,
            cap=cap,
            switch_on_limit=switch_on_limit(
                device,
                torch.cuda.memory_reserved(device)
                + self._backend.footprint_adjustment(),
            ),
            fingerprint=self._run_fingerprint(),
        )

    def _learn(
        self,
        snapshot: dict[str, Any],
        reserved: int | None = None,
        inputs: _LearnInputs | None = None,
    ) -> Learned | None:
        """Plan from ``snapshot``; ``reserved`` is the memory reserved when it was
        taken. Reads the device only through ``inputs`` (taken now if None), so it
        can run off the training thread."""
        if inputs is None:
            inputs = self._learn_inputs(reserved)
        device = inputs.device
        bounds = iteration_bounds(snapshot, device, STEP_MARKER)
        periods = len(bounds[:: self.steps_per_period]) - 1
        train = min(self.learn_steps, periods - 1)
        if train < 1:
            logger.warning(
                "memory plan: too few periods recorded (%d), not planning", periods
            )
            return None
        train_start, gate, first, last = self._learning_windows(
            snapshot, device, periods, train
        )
        start = bounds[:: self.steps_per_period][first - 1]
        self._recorded_peak = max(
            self._recorded_peak,
            window_reserved_peak(snapshot, device, start, inputs.reserved)
            - inputs.orphan,
        )
        # Mapped arena pages count as allocated too, so they cancel out here.
        self._stock_cached = max(0, inputs.reserved - inputs.allocated)
        level = self._level(inputs.live_level, inputs.cap)
        # Built per learn: a re-learn can raise slot_headroom.
        planner = MemoryPlanner(
            tolerance=self.tolerance,
            slot_headroom=self.slot_headroom,
            release_delay_quantile=self.release_delay_quantile,
            max_life_jitter=self.max_life_jitter,
            min_bytes=self.min_size,
        )
        plan = planner.plan(
            snapshot,
            device,
            STEP_MARKER,
            train,
            train_start=train_start,
            steps_per_period=self.steps_per_period,
            fixed_headroom=self._fixed_headroom,
            gate_periods=gate,
        )
        if not self._gate.tolerance_ok(
            plan, level, lambda: self._miss_peaks(snapshot, device, plan, first, last)
        ):
            return None
        rest = self._rest_peak(
            snapshot, device, plan, train_start, train_start + train - 1
        )
        if not self._gate.worth_loading(plan, rest, level, inputs.switch_on_limit):
            return None
        self._period_positions = len(plan.sizes)
        self._last_arena = plan.arena
        logger.info(
            "memory plan: learned from %d periods: %d positions, %d unplanned, arena %.2f GiB",
            train,
            len(plan.sizes),
            sum(o < 0 for o in plan.offsets),
            plan.arena / 2**30,
        )
        return Learned(plan, rest, inputs.fingerprint)

    def _learning_windows(
        self, snapshot: dict[str, Any], device: int, periods: int, train: int
    ) -> tuple[int, range, int, int]:
        """The ``train`` periods to learn from (the latest regular ones), the
        wider window the gate also checks, and the first and last period of the
        two together."""
        train_start = periods - train
        regular = regular_window(
            snapshot,
            device,
            self.min_size,
            STEP_MARKER,
            train,
            self.steps_per_period,
            1,
            periods - 1,
        )
        if regular is not None and regular != train_start:
            logger.info(
                "memory plan: learning from periods %d-%d (later periods had extra requests)",
                regular,
                regular + train - 1,
            )
            train_start = regular
        # The gate also checks the steps around the learning window, up to twice
        # its length: a short window of varying steps can look steadier than the
        # steps that follow.
        wide = min(2 * train, periods - 1)
        wide_start = regular_window(
            snapshot,
            device,
            self.min_size,
            STEP_MARKER,
            wide,
            self.steps_per_period,
            1,
            periods - 1,
        )
        if wide_start is None:
            return train_start, range(0), train_start, train_start + train - 1
        return (
            train_start,
            range(wide_start, wide_start + wide),
            min(train_start, wide_start),
            max(train_start + train, wide_start + wide) - 1,
        )

    def _miss_peaks(
        self,
        snapshot: dict[str, Any],
        device: int,
        plan: MemoryPlan,
        first: int,
        last: int,
    ) -> tuple[int, int]:
        """Peak of the tensors ``plan`` doesn't own over periods ``first`` to
        ``last``, without and with the requests outside its size tolerance."""
        caught = set(plan.out_of_tolerance_allocs)
        return self._rest_peak(snapshot, device, plan, first, last, caught), (
            self._rest_peak(snapshot, device, plan, first, last)
        )

    def _rest_peak(
        self,
        snapshot: dict[str, Any],
        device: int,
        plan: MemoryPlan,
        first: int,
        last: int,
        also_owned: Collection[int] = (),
    ) -> int:
        """Peak of the tensors ``plan`` doesn't serve over periods ``first`` to
        ``last``, if it also served ``also_owned``."""
        spp = self.steps_per_period
        owned = plan_owned(
            snapshot, device, plan, STEP_MARKER, first, last, spp, self.tolerance
        )
        return unplanned_peak(
            snapshot, device, STEP_MARKER, first, last, owned.union(also_owned), spp
        )

    def _run_fingerprint(self) -> dict[str, Any]:
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        world = (
            torch.distributed.get_world_size()
            if dist
            else int(os.environ.get("WORLD_SIZE", "1"))
        )
        # Ranks run different allocation sequences: one rank's plan doesn't fit another.
        rank = (
            torch.distributed.get_rank() if dist else int(os.environ.get("RANK", "0"))
        )
        return {
            "torch": torch.__version__,
            "torch_git": getattr(torch.version, "git_version", None),
            "gpu_runtime": torch.version.hip or torch.version.cuda,
            "world_size": world,
            "rank": rank,
            **self.fingerprint,
        }

    def _save(self, plan: MemoryPlan, rest: int, fingerprint: dict[str, Any]) -> None:
        assert self.save_plan is not None
        metadata = {
            "fingerprint": fingerprint,
            "steps_per_period": self.steps_per_period,
            "expected_footprint": plan.arena + rest,
        }
        # Saving is optional: a failure here must not cost the job its plan.
        try:
            write_plan(self.save_plan, plan, self.tolerance, metadata)
        except (TypeError, ValueError) as e:
            logger.warning(
                "memory plan: not saving to %s, metadata is not JSON: %s",
                self.save_plan,
                e,
            )
            return
        except OSError as e:
            logger.warning("memory plan: could not save to %s: %s", self.save_plan, e)
            return
        logger.info("memory plan: saved to %s", self.save_plan)

    def _reuse_step(self) -> None:
        """Idle with a plan to reuse: load it, or check it first."""
        assert self.plan_path is not None
        # The retry guard's baseline: from the period before the plan loads, past
        # startup.
        if self._steps == max(1, self.start_after - self.steps_per_period):
            self._guard.retries_start = (self._steps, _alloc_retries())
        if self._saved is None:
            self._saved = _read_saved(self.plan_path)
        if self._saved is None:
            logger.warning(
                "memory plan: no plan at %s, learning a plan in the job", self.plan_path
            )
            self._learn_in_job()
            return
        if self._reuse_fast is None:
            self._reuse_fast = self.reuse_fast and self._fingerprint_matches()
        if self.verify_match is None:
            if self._steps >= self.start_after:
                self._load_reused()
            return
        # The allocator matches one period against the plan without serving from
        # it or mapping its arena; a mismatched plan is never mapped.
        verify_at = self.start_after - (
            0 if self._reuse_fast else self.steps_per_period
        )
        if self._steps >= verify_at:
            self._require_wrapper()
            self._backend.load_plan(
                self._saved.plan, self._saved.tolerance, verify_only=True
            )
            self._device = torch.cuda.current_device()
            self._last_counts = self._counts()
            self._verify_until = verify_at + self.steps_per_period
            self.state = "verifying"

    def _fingerprint_matches(self) -> bool:
        assert self._saved is not None
        saved = self._saved.metadata.get("fingerprint")
        # As it would be saved: JSON turns tuples into lists and keys into strings.
        live = json.loads(json.dumps(self._run_fingerprint(), default=str))
        if saved and saved != live:
            logger.warning(
                "memory plan: reused plan's fingerprint %s differs from this run's %s",
                saved,
                live,
            )
        return bool(saved) and saved == live

    def _counts(self) -> tuple[int, int]:
        """(requests matched, missed) so far."""
        stats = self.stats()
        return stats["hits"] + stats["unplanned"], stats["misses"]

    def _counts_since(self) -> tuple[int, int]:
        """(requests matched, missed) since ``_last_counts``, which moves to now."""
        counts = self._counts()
        matched, missed = (c - p for c, p in zip(counts, self._last_counts))
        self._last_counts = counts
        return matched, missed

    def _match_rate_since(self) -> tuple[float, int]:
        """Share of large requests matched since ``_last_counts``, and their number."""
        matched, missed = self._counts_since()
        total = matched + missed
        return (matched / total if total else 0.0), total

    def _finish_verify(self) -> None:
        self.verify_ratio, total = self._match_rate_since()
        if self.verify_ratio >= (self.verify_match or 0.0):
            logger.info(
                "memory plan: reuse check %.1f%% of %d requests match the plan, loading it",
                100 * self.verify_ratio,
                total,
            )
            self._check_first_period = True
            self._load_reused()
            return
        self._backend.disable()
        logger.warning(
            "memory plan: reuse check %.1f%% of %d requests match the plan (need %.0f%%), "
            "learning a plan in the job instead",
            100 * self.verify_ratio,
            total,
            100 * (self.verify_match or 0.0),
        )
        self._learn_in_job()

    def _first_period_matches(self) -> bool:
        """Check of a plan loaded on its fingerprint; turns it off if it mismatches."""
        counts = self._last_counts
        self.verify_ratio, total = self._match_rate_since()
        # The guard's first check window still counts this period.
        self._last_counts = counts
        if self.verify_ratio >= (self.verify_match or 0.0):
            logger.info(
                "memory plan: reused plan matched %.1f%% of %d requests in its first period",
                100 * self.verify_ratio,
                total,
            )
            return True
        self._disable(
            f"reuse check {100 * self.verify_ratio:.1f}% of {total} requests match the plan "
            f"(need {100 * (self.verify_match or 0.0):.0f}%)"
        )
        return self.state == "active"

    def _stop_reusing(self) -> None:
        """Learn plans in the job from now on, with the caller's period."""
        self.plan_path = None
        self._saved = None
        self.steps_per_period = self._job_steps_per_period

    def _learn_in_job(self) -> None:
        self._stop_reusing()
        # Record on the usual schedule; right away if its start has passed.
        self._schedule_record(
            max(self._steps + 1, self.start_after - self._record_len())
        )

    def _load_reused(self) -> None:
        saved = self._saved
        assert saved is not None
        self._reused = True
        # The guard's irregular-window and per-position checks need the plan's
        # positions per period.
        self._period_positions = len(saved.plan.sizes)
        self._load(saved.plan, saved.tolerance)
        footprint = saved.metadata.get("expected_footprint")
        if footprint:
            self._reserved_before = int(footprint * (1 + _REUSE_FOOTPRINT_MARGIN))

    def _pre_release_reserved(self) -> int:
        """Reserved memory before the plan's cache release (the guard's baseline):
        the highest seen while recording, capped at the per-process memory cap."""
        return self._level(*self._live_level_and_cap(torch.cuda.current_device()))

    def _live_level_and_cap(self, device: int) -> tuple[int, int | None]:
        live = (
            torch.cuda.memory_reserved(device)
            + self._backend.footprint_adjustment()
            - self._orphan_mapped()
        )
        fraction = torch.cuda.get_per_process_memory_fraction(device)
        if fraction >= 1.0:
            return live, None
        return live, int(
            fraction * torch.cuda.get_device_properties(device).total_memory
        )

    def _level(self, live_level: int, cap: int | None) -> int:
        reserved = max(live_level, self._recorded_peak)
        return reserved if cap is None else min(reserved, cap)

    def _load(self, plan: MemoryPlan, tolerance: float) -> None:
        self._reserved_before = self._pre_release_reserved()
        self._plan_relearned = not self._reused and self._gate.relearned
        if not self._reused:
            self._reserved_before = self._gate.loaded(
                self._reserved_before, self._period_positions, self._last_arena
            )
        self._require_wrapper()
        torch.cuda.empty_cache()
        self._device = torch.cuda.current_device()
        self._backend.load_plan(
            plan,
            tolerance,
            # A reused plan meets steps it wasn't learned on (e.g. right after compile).
            oob_fit=self.oob_fit or self._reused,
        )
        # The allocator's counters keep counting across plans.
        self._last_counts = self._counts()
        self._guard.start(self._steps, _alloc_retries())
        self._since_load = 0
        self._loaded_at = self._steps
        self.state = "active"

    @property
    def trims(self) -> int:
        """Cache releases that kept a plan on."""
        return self._guard.trims

    def _check(self) -> None:
        window = self._guard.window(*self._counts_since(), self._period_positions)
        reserved, cached = self._record_check(window)
        verdict = self._guard.check(
            window,
            reserved,
            cached,
            baseline=self._reserved_before,
            stock_cached=self._stock_cached,
            relearned=self._plan_relearned,
            step=self._steps,
            retries=self.last_check["num_alloc_retries"],
        )
        if verdict.release:
            torch.cuda.empty_cache()
        if verdict.trimmed:
            self.last_check["trimmed"] = True
        if verdict.disable is not None:
            self._disable(verdict.disable, verdict.variation_misses, verdict.final)

    def _record_check(self, window: CheckWindow) -> tuple[int, int]:
        """Reserved and cached memory now, without the pages of a turned-off
        arena still held by its last tensors (not the current plan's doing);
        sets ``last_check``."""
        stats = self.stats()
        allocator = torch.cuda.memory_stats()
        adjustment = self._backend.footprint_adjustment()
        reserved = (
            allocator.get("reserved_bytes.all.current", 0)
            + adjustment
            - stats.get("orphan_mapped", 0)
        )
        cached = (
            reserved
            - (allocator.get("allocated_bytes.all.current", 0) + adjustment)
            + stats.get("orphan_mapped", 0)
        )
        self.last_check = {
            "step": self._steps,
            "match_rate": window.rate,
            "request_match_rate": window.request_rate,
            "reserved_gib": reserved / 2**30,
            "reserved_before_gib": self._reserved_before / 2**30,
            "extra_requests": window.extra,
            # Cache flushes and OOMs so far (whole job), for the QPS / OOM-risk case.
            "num_alloc_retries": allocator.get("num_alloc_retries", 0),
            "num_ooms": allocator.get("num_ooms", 0),
            **stats,
        }
        logger.info(
            "memory plan: match rate %.1f%%, reserved %.2f GiB (%.2f without the plan) at step %d",
            100 * window.rate,
            reserved / 2**30,
            self._reserved_before / 2**30,
            self._steps,
        )
        return reserved, cached

    def _headroom(self) -> int:
        free, _ = torch.cuda.mem_get_info()
        return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()

    def _disable(
        self, reason: str, variation_misses: int = 0, final: bool = False
    ) -> None:
        # The arena stays allocated until its tensors are freed while the normal pool
        # regrows; if both don't fit, keeping the plan is safer than an OOM.
        arena = self.stats()["arena_bytes"]
        headroom = self._headroom()
        # With drain_unmap the allocator unmaps arena pages as they drain, before
        # the normal pool grows, so turning off never needs room for the whole arena.
        drains = self.drain_unmap or self._reused
        if not drains and headroom < arena:
            logger.warning(
                "memory plan: %s, but disabling needs %.2f GiB and %.2f GiB is free; plan kept",
                reason,
                arena / 2**30,
                headroom / 2**30,
            )
            return
        self._backend.disable()
        # Planned tensors can outlive the current period; release the arena after they are freed.
        self._release_in = self.steps_per_period + 1
        self.disable_reason = reason
        if variation_misses:
            self.variation_disables += 1
            self.disable_reason = f"{reason}; step-to-step size variation ({variation_misses} requests outside the plan)"
        if final:
            self.state = "disabled"
            logger.warning("memory plan: %s, plan disabled, not re-learning", reason)
        elif variation_misses and not self.relearn_after_variation:
            self.state = "disabled"
            logger.warning(
                "memory plan: %s, plan disabled, not re-learning", self.disable_reason
            )
        elif variation_misses and self.relearns < self.max_relearns:
            self.relearns += 1
            step = min(
                self.variation_headroom_step,
                max(0.0, self.max_relearn_headroom - self._added_headroom),
            )
            self._added_headroom += step
            base = self.tolerance if self.slot_headroom is None else self.slot_headroom
            self.slot_headroom = base + step
            self._fixed_headroom += step
            self.state = "draining"
            logger.warning(
                "memory plan: %s, plan disabled; re-learning with slot headroom %.2f (%d of %d)",
                self.disable_reason,
                self.slot_headroom,
                self.relearns,
                self.max_relearns,
            )
        elif self.relearns < self.max_relearns:
            self.relearns += 1
            self.state = "draining"
            logger.warning(
                "memory plan: %s, plan disabled; re-learning (%d of %d)",
                reason,
                self.relearns,
                self.max_relearns,
            )
        else:
            self.state = "disabled"
            logger.warning("memory plan: %s, plan disabled", reason)
        if self.state == "draining":
            self._stop_reusing()
        else:
            self._stop_owned_recording()
