#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MemoryPlanManager's learning gates and memory guard, without a GPU.

Device queries, the allocator's memory stats and the plan backend are faked, so
these cases check the plan manager's decisions only.
"""

import concurrent.futures
import contextlib
import itertools
import os
import tempfile
import threading
import time
import types
import unittest
from collections.abc import Iterator
from typing import Any
from unittest import mock

from torchrec.experimental.memory_plan import forwarding, plan_manager as manager_module
from torchrec.experimental.memory_plan.learning import Learned
from torchrec.experimental.memory_plan.plan_file import read_plan, write_plan
from torchrec.experimental.memory_plan.plan_manager import (
    _STAT_NAMES,
    MemoryPlanManager,
)
from torchrec.experimental.memory_plan.planner import (
    MemoryPlan,
    MemoryPlanner,
    plan_owned,
    unplanned_peak,
)
from torchrec.experimental.memory_plan.read_snapshot import STEP_MARKER

MIB: int = 1 << 20
GIB: int = 1 << 30
SIZES_MIB: list[int] = [512, 64, 96, 64, 128, 32]
PLAN = MemoryPlan(
    [64 * MIB] * 3, [64 * MIB] * 3, [0, 64 * MIB, -1], 128 * MIB, MIB, [1, 0, 0]
)


def learned() -> Learned:
    return Learned(PLAN, 0, {})


def saved_plan(directory: str, **metadata: Any) -> str:
    path = os.path.join(directory, "plan.json")
    write_plan(path, PLAN, 0.1, metadata)
    return path


def synthetic_snapshot(
    sizes_mib: list[int], live_for: int, steps: int
) -> dict[str, Any]:
    """Each step allocates ``sizes_mib`` in order; each tensor is freed after
    ``live_for`` more allocations, and the first one of each step lives forever."""
    trace: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    t = 0
    forever: list[tuple[int, int]] = []
    sizes: dict[int, int] = {}
    pending: list[tuple[int, int]] = []
    addr = 0
    for _ in range(steps):
        for k, mib in enumerate(sizes_mib):
            t += 1000
            addr += 1
            trace.append(
                {
                    "action": "alloc",
                    "addr": addr,
                    "size": mib * MIB,
                    "stream": 0,
                    "time_us": t,
                }
            )
            sizes[addr] = mib * MIB
            pending = [(n - 1, a) for n, a in pending]
            for _, a in [p for p in pending if p[0] <= 0]:
                t += 1000
                trace.append(
                    {
                        "action": "free_completed",
                        "addr": a,
                        "size": sizes[a],
                        "stream": 0,
                        "time_us": t,
                    }
                )
            pending = [p for p in pending if p[0] > 0]
            if k > 0:
                pending.append((live_for, addr))
            else:
                forever.append((addr, mib * MIB))
        t += 100_000
        annotations.append(
            {"device": 0, "name": STEP_MARKER, "stage": "END", "time_us": t}
        )
    live = forever + [(a, sizes[a]) for _, a in pending]
    return {
        "device_traces": [trace],
        "external_annotations": annotations,
        "segments": [
            {
                "device": 0,
                "blocks": [{"state": "active_allocated", "size": z} for _, z in live],
            }
        ],
    }


class FakePool:
    """Stands in for PlannedPool: records calls, no allocator behind it."""

    def __init__(self) -> None:
        self.loads: list[tuple[MemoryPlan, float, dict[str, bool]]] = []
        self.disables = 0

    def load_plan(self, plan: MemoryPlan, tolerance: float, **options: bool) -> None:
        self.loads.append((plan, tolerance, options))

    def boundary(self) -> None:
        pass

    def disable(self) -> None:
        self.disables += 1

    def stats(self) -> dict[str, int]:
        return dict.fromkeys(_STAT_NAMES, 0)

    def footprint_adjustment(self) -> int:
        return 0


@contextlib.contextmanager
def fake_device(
    reserved: int = 0,
    allocated: int = 0,
    free: int = 1 << 40,
    total: int = 1 << 40,
    fraction: float = 1.0,
    installed: bool = False,
) -> Iterator[None]:
    with (
        mock.patch("torch.cuda.current_device", return_value=0),
        mock.patch("torch.cuda.memory_reserved", return_value=reserved),
        mock.patch("torch.cuda.memory_allocated", return_value=allocated),
        mock.patch("torch.cuda.mem_get_info", return_value=(free, total)),
        mock.patch("torch.cuda.get_per_process_memory_fraction", return_value=fraction),
        mock.patch(
            "torch.cuda.get_device_properties",
            return_value=types.SimpleNamespace(total_memory=total),
        ),
        mock.patch("torch.cuda.empty_cache"),
        mock.patch.object(forwarding, "is_installed", return_value=installed),
    ):
        yield


def _planner(**kw: Any) -> MemoryPlanManager:
    # The synthetic traces save little, and mocks don't reach a subprocess.
    kw.setdefault("min_saving", 0.0)
    kw.setdefault("learn_in_subprocess", False)
    planner = MemoryPlanManager(**kw)
    planner._backend = FakePool()  # pyrefly: ignore[bad-assignment]
    return planner


def _guarded(**kw: Any) -> MemoryPlanManager:
    planner = _planner(check_periods=3, **kw)
    planner.state = "active"
    planner._device = 0
    planner._period_positions = 100
    planner._reserved_before = 10 * GIB
    return planner


def _check_with(
    planner: MemoryPlanManager,
    hits: int,
    misses: int,
    reserved_gib: float,
    allocated_gib: float = 0,
    retries: int = 0,
) -> None:
    """One check window: counters are cumulative, so each call adds a window."""
    hits += planner._last_counts[0]
    misses += planner._last_counts[1]
    stats = dict.fromkeys(_STAT_NAMES, 0)
    stats.update(hits=hits, misses=misses, arena_bytes=10)
    memory = {
        "reserved_bytes.all.current": int(reserved_gib * GIB),
        "allocated_bytes.all.current": int(allocated_gib * GIB),
        "num_alloc_retries": retries,
    }
    with (
        mock.patch.object(planner, "stats", return_value=stats),
        mock.patch.object(planner, "_headroom", return_value=1 << 40),
        mock.patch("torch.cuda.memory_stats", return_value=memory),
    ):
        planner._check()


class MemoryGuardTest(unittest.TestCase):
    def test_check_reads_allocator_stats_once(self) -> None:
        planner = _guarded()
        with mock.patch(
            "torch.cuda.memory_stats", return_value={"num_alloc_retries": 7}
        ) as memory_stats:
            with (
                mock.patch.object(
                    planner, "stats", return_value=dict.fromkeys(_STAT_NAMES, 0)
                ),
                mock.patch.object(planner, "_headroom", return_value=1 << 40),
                mock.patch.object(
                    planner._guard, "check", wraps=planner._guard.check
                ) as check,
            ):
                planner._check()
        memory_stats.assert_called_once()
        self.assertEqual(check.call_args.kwargs["retries"], 7)

    def test_irregular_window_pauses_the_guard(self) -> None:
        planner = _guarded(trim_cache=False)
        with mock.patch("torch.cuda.empty_cache") as release:
            _check_with(planner, 300, 0, 10)
            _check_with(planner, 300, 120, 12)
            self.assertEqual(
                (planner.state, planner.last_check["extra_requests"]), ("active", 120)
            )
            _check_with(planner, 300, 0, 12)
            self.assertEqual(planner.state, "active")
            release.assert_called_once()
            _check_with(planner, 300, 0, 10.2)
            self.assertEqual(planner.state, "active")
            _check_with(planner, 300, 0, 12)
        self.assertEqual((planner.state, planner.variation_disables), ("draining", 0))

    def test_grace_after_loading(self) -> None:
        planner = _guarded(trim_cache=False)
        planner._guard.grace_left = 1
        _check_with(planner, 300, 0, 12)
        self.assertEqual(planner.state, "active")
        _check_with(planner, 300, 0, 12)
        self.assertEqual(planner.state, "draining")

    def test_low_match_rate_turns_the_plan_off(self) -> None:
        planner = _guarded()
        planner._guard.grace_left = 1
        _check_with(planner, 60, 240, 10)
        self.assertNotEqual(planner.state, "active")
        self.assertIn("match rate", planner.disable_reason)

    def test_cache_creep_is_trimmed(self) -> None:
        planner = _guarded(trim_after_checks=0)
        with mock.patch("torch.cuda.empty_cache") as release:
            _check_with(planner, 300, 0, 10, allocated_gib=9)
            _check_with(planner, 300, 0, 11, allocated_gib=9)
            self.assertEqual((planner.state, planner.trims), ("active", 1))
            release.assert_called_once()
            for _ in range(3):
                _check_with(planner, 300, 0, 10, allocated_gib=9)
            _check_with(planner, 300, 0, 11, allocated_gib=9)
            self.assertEqual((planner.state, planner.trims), ("active", 2))
            _check_with(planner, 300, 0, 11, allocated_gib=9)
        self.assertEqual(planner.state, "draining")
        self.assertIn("right after a cache release", planner.disable_reason)

    def test_growth_in_live_tensors_is_not_trimmed(self) -> None:
        planner = _guarded(trim_after_checks=0)
        with mock.patch("torch.cuda.empty_cache") as release:
            _check_with(planner, 300, 0, 10, allocated_gib=9)
            _check_with(planner, 300, 0, 12, allocated_gib=11.8)
        release.assert_not_called()
        self.assertEqual(planner.state, "draining")

    def test_cache_flushes_under_the_plan_turn_it_off(self) -> None:
        planner = _guarded(trim_cache=False)
        planner._guard.retries_start, planner._guard.retries_at_load = (0, 0), (10, 0)
        planner._steps = 20
        _check_with(planner, 300, 0, 10, retries=5)
        self.assertEqual(planner.state, "draining")
        self.assertIn("allocation retries", planner.disable_reason)

    def test_cache_flushes_at_the_rate_before_the_plan_keep_it(self) -> None:
        planner = _guarded(trim_cache=False)
        # 50 flushes in the 100 steps before the plan: 10 more in 20 steps is usual.
        planner._guard.retries_start, planner._guard.retries_at_load = (0, 0), (100, 50)
        planner._steps = 120
        _check_with(planner, 300, 0, 10, retries=60)
        self.assertEqual(planner.state, "active")

    def test_cache_flushes_during_grace_are_not_counted(self) -> None:
        planner = _guarded(trim_cache=False)
        planner._guard.grace_left = 1
        planner._guard.retries_start, planner._guard.retries_at_load = (0, 0), (10, 0)
        planner._steps = 20
        _check_with(planner, 300, 0, 10, retries=5)
        self.assertEqual(planner.state, "active")
        planner._steps = 30
        _check_with(planner, 300, 0, 10, retries=5)
        self.assertEqual(planner.state, "active")

    def test_cache_flushes_are_counted_per_window(self) -> None:
        planner = _guarded(trim_cache=False)
        planner._guard.retries_start, planner._guard.retries_at_load = (0, 0), (10, 0)
        for window in range(1, 6):
            planner._steps = 10 + 10 * window
            _check_with(planner, 300, 0, 10, retries=2 * window)
            self.assertEqual(planner.state, "active")

    def test_short_window_pauses_the_guard(self) -> None:
        planner = _guarded(trim_cache=False)
        _check_with(planner, 30, 0, 10)
        self.assertEqual(planner.state, "active")
        _check_with(planner, 300, 0, 10)
        self.assertEqual(planner.state, "active")

    def test_variation_turn_off_relearns_with_headroom(self) -> None:
        planner = _guarded(trim_after_checks=0)
        with mock.patch("torch.cuda.empty_cache"):
            _check_with(planner, 300, 0, 10, allocated_gib=9)
            _check_with(planner, 280, 20, 11, allocated_gib=9)
        self.assertEqual((planner.state, planner.variation_disables), ("draining", 1))
        self.assertAlmostEqual(planner.slot_headroom or 0.0, 0.30)
        fake = planner._backend
        assert isinstance(fake, FakePool)
        self.assertEqual(fake.disables, 1)

    def test_relearned_plan_is_held_to_the_first_level(self) -> None:
        held = _guarded(trim_cache=False)
        held.relearns, held._gate.first_baseline = 1, 10 * GIB
        held._plan_relearned = True
        with mock.patch("torch.cuda.empty_cache"):
            _check_with(held, 300, 0, 12)
        self.assertEqual(held.state, "disabled")
        self.assertIn("first plan's level", held.disable_reason)
        loose = _guarded(trim_cache=False, relearn_never_worse=False)
        loose.relearns, loose._gate.first_baseline = 1, 10 * GIB
        loose._plan_relearned = True
        with mock.patch("torch.cuda.empty_cache"):
            _check_with(loose, 300, 0, 12)
        self.assertEqual(loose.state, "draining")

    def test_first_plan_after_a_failed_reuse_can_relearn(self) -> None:
        # The failed reuse check used up a relearn, but this is the job's first plan.
        planner = _guarded(trim_cache=False)
        planner.relearns, planner._gate.first_baseline = 1, 10 * GIB
        with mock.patch("torch.cuda.empty_cache"):
            _check_with(planner, 300, 0, 12)
        self.assertEqual(planner.state, "draining")

    def test_relearn_headroom_is_capped(self) -> None:
        planner = _guarded(trim_cache=False, relearn_never_worse=False, max_relearns=3)
        for _ in range(3):
            planner.state = "active"
            with mock.patch("torch.cuda.empty_cache"):
                _check_with(planner, 295, 5, 12)
            self.assertEqual(planner.state, "draining")
        self.assertEqual(planner.relearns, 3)
        self.assertAlmostEqual(planner.slot_headroom or 0.0, 0.30)

    def test_release_after_final_turn_off(self) -> None:
        planner = _planner(release_after_off=3, max_relearns=0)
        planner.state = "disabled"
        planner._device = 0
        planner._release_in = 1
        with (
            mock.patch("torch.cuda.empty_cache") as release,
            mock.patch("torch.autograd.profiler.record_function"),
            mock.patch.object(
                manager_module, "_expandable_segments", return_value=True
            ),
        ):
            planner.step()
            release.assert_not_called()
            for _ in range(3):
                planner.step()
            release.assert_called_once()
            for _ in range(3):
                planner.step()
            release.assert_called_once()


class LoadTest(unittest.TestCase):
    def test_load_needs_the_forwarding_allocator(self) -> None:
        planner = _planner()
        with (
            fake_device(installed=False),
            self.assertRaisesRegex(RuntimeError, "forwarding allocator"),
        ):
            planner._load(PLAN, 0.1)

    def test_relearn_baseline_never_rises_above_the_first(self) -> None:
        planner = _planner()
        planner._period_positions, planner._last_arena = 100, 4 * GIB
        with (
            fake_device(installed=True),
            mock.patch.object(
                planner,
                "_pre_release_reserved",
                side_effect=[10 * GIB, 13 * GIB, 9 * GIB],
            ),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
        ):
            planner._load(PLAN, 0.1)
            self.assertEqual(
                (planner._reserved_before, planner._gate.first_baseline),
                (10 * GIB, 10 * GIB),
            )
            planner._load(PLAN, 0.1)
            self.assertEqual(planner._reserved_before, 10 * GIB)
            planner._load(PLAN, 0.1)
            self.assertEqual(planner._reserved_before, 9 * GIB)
        fake = planner._backend
        assert isinstance(fake, FakePool)
        self.assertEqual(len(fake.loads), 3)


class FakeSource:
    def __init__(self, recording: bool = False) -> None:
        self.recording = recording
        self.snapshots = 0
        self.starts = 0

    def start(self) -> bool:
        started, self.recording = not self.recording, True
        self.starts += started
        return started

    def snapshot(self) -> dict[str, Any]:
        self.snapshots += 1
        return {}

    def stop(self) -> None:
        self.recording = False


class LearningSourceTest(unittest.TestCase):
    def _run(self, source: FakeSource, steps: int) -> MemoryPlanManager:
        planner = _planner(
            learning_source=source, background_learn=False, start_after=4
        )
        with (
            fake_device(installed=True),
            mock.patch("torch.autograd.profiler.record_function"),
            mock.patch.object(planner, "_learn", return_value=None),
        ):
            for _ in range(steps):
                planner.step()
        return planner

    def test_planner_records_and_reads_through_the_source(self) -> None:
        source = FakeSource()
        planner = self._run(source, steps=6)
        self.assertEqual((source.snapshots, source.recording), (1, False))
        self.assertEqual(planner.state, "disabled")  # _learn found no plan

    def test_planner_leaves_someone_elses_recording_on(self) -> None:
        source = FakeSource(recording=True)
        self._run(source, steps=6)
        self.assertEqual((source.snapshots, source.recording), (1, True))


class FailureTest(unittest.TestCase):
    def _steps(
        self, planner: MemoryPlanManager, n: int, installed: bool = True
    ) -> None:
        with (
            fake_device(installed=installed),
            mock.patch("torch.cuda.memory._snapshot", return_value={}),
            mock.patch("torch.autograd.profiler.record_function"),
        ):
            for _ in range(n):
                planner.step()

    def test_learning_error_turns_planning_off(self) -> None:
        planner = _planner(
            learning_source=FakeSource(), background_learn=False, start_after=4
        )
        with mock.patch.object(planner, "_learn", side_effect=ValueError("no plan")):
            self._steps(planner, 6)
        self.assertEqual(planner.state, "disabled")
        self.assertEqual(planner.disable_reason, "plan manager error")

    def test_without_the_forwarding_allocator_nothing_is_recorded(self) -> None:
        source = FakeSource()
        planner = _planner(learning_source=source, start_after=4)
        self._steps(planner, 6, installed=False)
        self.assertEqual(planner.state, "disabled")
        self.assertFalse(source.recording)

    def test_relearn_leaves_someone_elses_recording_on(self) -> None:
        source = FakeSource()
        planner = _planner(learning_source=source, background_learn=False)
        planner._schedule_record(1)
        with mock.patch.object(planner, "_learn", return_value=None):
            self._steps(planner, 1)
            self.assertTrue(planner._owns_recording)
            planner._learn_at = 0
            self._steps(planner, 1)  # stops its own recording
        self.assertFalse(source.recording)
        source.recording = True  # e.g. a snapshot window
        planner._schedule_record(planner._steps + 1)
        with mock.patch.object(planner, "_learn", return_value=None):
            self._steps(planner, 1)
            self.assertFalse(planner._owns_recording)
            planner._learn_at = 0
            self._steps(planner, 1)
        self.assertTrue(source.recording)

    def test_relearn_restarts_its_own_recording(self) -> None:
        source = FakeSource()
        planner = _planner(
            learning_source=source, background_learn=False, stop_recording=False
        )
        for _ in range(2):  # the first learn, then a re-learn
            planner._schedule_record(planner._steps + 1)
            with (
                mock.patch.object(planner, "_learn", return_value=None),
                mock.patch.object(planner, "_apply_learned"),  # no plan, no turn-off
            ):
                self._steps(planner, 1)
                self.assertTrue(planner._owns_recording)
                planner._learn_at = 0
                self._steps(planner, 1)
            self.assertTrue(source.recording)
        self.assertEqual(source.starts, 2)

    def test_error_while_a_plan_serves_still_releases_its_arena(self) -> None:
        planner = _guarded()
        planner._since_load = planner.steps_per_period - 1
        with (
            mock.patch.object(planner, "_check", side_effect=RuntimeError("bug")),
            mock.patch.object(planner, "_after_release") as after_release,
        ):
            planner.check_periods = 1
            self._steps(planner, 1)
            self.assertEqual(planner.state, "disabled")
            self._steps(planner, planner.steps_per_period + 1)
        after_release.assert_called_once()

    def test_failed_learning_stops_its_own_recording(self) -> None:
        for background, learn in (
            (True, mock.Mock(side_effect=ValueError("bad trace"))),
            (False, mock.Mock(return_value=None)),  # no plan learned
        ):
            with self.subTest(background=background):
                source = FakeSource()
                planner = _planner(
                    learning_source=source,
                    background_learn=background,
                    stop_recording=False,
                )
                planner._schedule_record(1)
                with mock.patch.object(planner, "_learn", learn):
                    self._steps(planner, 1)
                    planner._learn_at = 0
                    self._steps(planner, 1)
                    if planner._background._thread is not None:
                        planner._background._thread.join()
                        self._steps(planner, 1)
                self.assertEqual(planner.state, "disabled")
                self.assertFalse(source.recording)

    def test_learning_error_on_a_thread_logs_its_traceback(self) -> None:
        planner = _planner(learning_source=FakeSource())
        planner._schedule_record(1)

        def deep_in_a_helper(*args: Any, **kwargs: Any) -> str:
            raise ValueError("bad trace")

        with mock.patch.object(planner, "_learn", side_effect=deep_in_a_helper):
            self._steps(planner, 1)
            planner._learn_at = 0
            self._steps(planner, 1)
            assert planner._background._thread is not None
            planner._background._thread.join()
            with self.assertLogs(
                "torchrec.experimental.memory_plan.plan_manager"
            ) as logs:
                self._steps(planner, 1)
        self.assertEqual(planner.disable_reason, "learning failed")
        self.assertIn("deep_in_a_helper", logs.output[0])

    def test_learning_timeout_turns_planning_off(self) -> None:
        planner = _planner(learn_timeout_s=10)
        planner.state = "learning"
        planner._background._started = time.monotonic() - 11
        release = threading.Event()
        planner._background._thread = threading.Thread(target=release.wait, args=(60,))
        planner._background._thread.start()
        self._steps(planner, 1)
        release.set()
        self.assertEqual(planner.state, "disabled")
        self.assertIn("learning took over", planner.disable_reason)

    def test_plan_ready_before_the_timeout_is_used(self) -> None:
        planner = _planner(learn_timeout_s=10)
        planner.state = "learning"
        planner._background._started = time.monotonic() - 11
        planner._background._thread = threading.Thread(target=lambda: None)
        planner._background._thread.start()
        planner._background._thread.join()
        plan = learned()
        planner._background._result = (plan, None, {})
        with mock.patch.object(planner, "_apply_learned") as apply:
            self._steps(planner, 1)
        apply.assert_called_once_with(plan)

    def test_close_drops_a_plan_nobody_collected(self) -> None:
        for subprocess in (False, True):
            planner = _planner()
            planner.state = "learning"
            if subprocess:
                done: concurrent.futures.Future[Any] = concurrent.futures.Future()
                done.set_result((learned(), {}, None))
                planner._background._future = done
            else:
                planner._background._result = (learned(), None, {})
            planner.close()
            self.assertIsNone(planner._background._result)
            self.assertIsNone(planner._background._future)

    def test_learning_error_in_the_subprocess_is_not_retried(self) -> None:
        planner = _planner(learn_in_subprocess=True)
        planner.state = "learning"
        planner._background._started = time.monotonic()
        failed: concurrent.futures.Future[Any] = concurrent.futures.Future()
        failed.set_result((None, {}, "ValueError('no plan')"))
        planner._background._future = failed
        with fake_device():
            planner._background._args = ({}, planner._learn_inputs(0))
        self._steps(planner, 1)
        self.assertIsNone(planner._background._thread)
        self.assertEqual(planner.state, "disabled")
        self.assertEqual(planner.disable_reason, "learning failed")

    def test_learning_timeout_stops_the_worker(self) -> None:
        worker = mock.Mock()
        # Before Python 3.14, the executor has no terminate_workers().
        old_pool = mock.Mock(spec=["shutdown", "_processes"])
        old_pool._processes = {1: worker}
        new_pool = mock.Mock(spec=["shutdown", "terminate_workers"])
        for pool in (old_pool, new_pool):
            planner = _planner(learn_timeout_s=10)
            planner.state = "learning"
            planner._background._started = time.monotonic() - 11
            planner._background._pool = pool
            planner._background._future = concurrent.futures.Future()
            self._steps(planner, 1)
            self.assertEqual(planner.state, "disabled")
        worker.terminate.assert_called_once()
        new_pool.terminate_workers.assert_called_once()

    def test_close_stops_recording_and_later_steps_do_nothing(self) -> None:
        source = FakeSource()
        planner = _planner(learning_source=source, start_after=4)
        self._steps(planner, 1)
        planner._record_at = 0
        self._steps(planner, 1)
        self.assertEqual((planner.state, source.recording), ("recording", True))
        planner.state = "learning"
        planner.close()
        self.assertEqual((planner.state, source.recording), ("disabled", False))
        self.assertEqual(planner.disable_reason, "closed")
        with self.assertNoLogs(manager_module.logger, "ERROR"):
            self._steps(planner, 2)
        self.assertEqual(planner.state, "disabled")

    def test_final_turn_off_stops_an_owned_recording(self) -> None:
        for kw in ({"final": True}, {}):  # final, or no re-learns left
            with self.subTest(**kw):
                source = FakeSource()
                planner = _planner(
                    learning_source=source, stop_recording=False, max_relearns=0
                )
                planner._owns_recording = source.start()
                planner.state = "active"
                with mock.patch.object(planner, "_headroom", return_value=1 << 40):
                    planner._disable("test", **kw)
                self.assertEqual((planner.state, source.recording), ("disabled", False))

    def test_stats_reads_the_backend_once(self) -> None:
        planner = _planner()
        fake = planner._backend
        assert isinstance(fake, FakePool)
        with mock.patch.object(fake, "stats", wraps=fake.stats) as stats:
            planner.stats()
        stats.assert_called_once()

    def test_close_stops_the_worker(self) -> None:
        pool = mock.Mock(spec=["shutdown", "terminate_workers"])
        planner = _planner()
        planner.state = "learning"
        planner._background._pool = pool
        planner._background._future = concurrent.futures.Future()
        planner.close()
        pool.terminate_workers.assert_called_once()
        self.assertIsNone(planner._background._pool)

    def test_timed_out_learning_thread_leaves_no_plan(self) -> None:
        planner = _planner(learn_timeout_s=10)
        planner.state = "recording"
        planner._learn_at = 0
        release = threading.Event()

        def learn(*args: Any, **kwargs: Any) -> Learned:
            release.wait(timeout=60)
            return learned()

        with mock.patch.object(planner, "_learn", side_effect=learn):
            self._steps(planner, 1)
            thread = planner._background._thread
            assert thread is not None
            planner._background._started = time.monotonic() - 11
            self._steps(planner, 1)
            self.assertEqual(planner.state, "disabled")
            release.set()
            thread.join()
        self.assertIsNone(planner._background._result)


class ReuseTest(unittest.TestCase):
    def test_plan_learned_after_a_reused_one_is_not_reused(self) -> None:
        reused = saved_plan(self.enterContext(tempfile.TemporaryDirectory()))
        planner = _planner(plan_path=reused)
        with (
            fake_device(installed=True),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
            mock.patch.object(planner, "_pre_release_reserved", return_value=GIB),
        ):
            planner._load_reused()
            self.assertEqual(planner._gate.first_baseline, 0)
            planner._apply_learned(learned())
        self.assertFalse(planner._reused)
        self.assertEqual(planner._gate.first_baseline, GIB)
        fake = planner._backend
        assert isinstance(fake, FakePool)
        # The reused plan loads with its saved tolerance, the learned one with
        # the plan manager's.
        self.assertEqual(
            [(tolerance, options) for _, tolerance, options in fake.loads],
            [
                (0.1, {"oob_fit": True}),
                (planner.tolerance, {"oob_fit": planner.oob_fit}),
            ],
        )

    def test_reused_plan_retry_baseline_skips_startup(self) -> None:
        out = saved_plan(self.enterContext(tempfile.TemporaryDirectory()))
        planner = _planner(plan_path=out, start_after=10, verify_match=None)
        with (
            fake_device(installed=True),
            mock.patch("torch.autograd.profiler.record_function"),
            mock.patch.object(
                manager_module, "_alloc_retries", side_effect=itertools.count(100)
            ),
        ):
            for _ in range(9):
                planner.step()
        self.assertEqual(planner.state, "idle")
        # Step 1 took 100; the period before the plan loads (step 9) restarts it.
        self.assertEqual(planner._guard.retries_start, (9, 101))

    def test_reused_plan_keeps_positions_per_period(self) -> None:
        out = saved_plan(
            self.enterContext(tempfile.TemporaryDirectory()), expected_footprint=GIB
        )
        planner = _planner(plan_path=out)
        with (
            fake_device(installed=True),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
        ):
            planner._load_reused()
        self.assertEqual(
            (planner.state, planner._period_positions), ("active", len(PLAN.sizes))
        )
        self.assertEqual(planner._reserved_before, int(GIB * 1.05))

    def test_unreadable_plan_is_learned_in_the_job(self) -> None:
        out = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "p.json")
        with open(out, "w") as f:
            f.write("not a plan")
        with self.assertLogs(manager_module.logger, "WARNING") as logs:
            planner = _planner(plan_path=out, start_after=2, verify_match=None)
            with (
                fake_device(installed=True),
                mock.patch("torch.autograd.profiler.record_function"),
            ):
                planner.step()
        self.assertIsNone(planner.plan_path)
        self.assertIn("can't read the plan", logs.output[0])

    def test_plan_with_bad_metadata_is_learned_in_the_job(self) -> None:
        out = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "p.json")
        for metadata in ({"steps_per_period": "2"}, {"expected_footprint": None}):
            write_plan(out, PLAN, 0.3, metadata)
            with self.assertLogs(manager_module.logger, "WARNING") as logs:
                planner = _planner(plan_path=out)
            self.assertIsNone(planner._saved)
            self.assertIn("bad metadata", logs.output[0])

    def test_missing_plan_keeps_the_recording_schedule(self) -> None:
        missing = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "p")
        planner = _planner(plan_path=missing, start_after=50, verify_match=None)
        record_at = planner._record_at
        with (
            fake_device(installed=True),
            mock.patch("torch.autograd.profiler.record_function"),
        ):
            planner.step()
        self.assertIsNone(planner.plan_path)
        self.assertEqual((planner.state, planner._record_at), ("idle", record_at))
        self.assertGreater(record_at, 2)

    def test_fingerprint_matches_after_the_json_round_trip(self) -> None:
        directory = self.enterContext(tempfile.TemporaryDirectory())
        fingerprint = {"shape": (128, 64), "ranks": {0: "a"}}
        live = _planner(fingerprint=fingerprint)._run_fingerprint()
        out = saved_plan(directory, fingerprint=live)
        self.assertTrue(
            _planner(plan_path=out, fingerprint=fingerprint)._fingerprint_matches()
        )
        self.assertFalse(
            _planner(plan_path=out, fingerprint={"shape": (64,)})._fingerprint_matches()
        )

    def test_reused_plan_turned_off_by_the_guard_relearns(self) -> None:
        out = saved_plan(
            self.enterContext(tempfile.TemporaryDirectory()), steps_per_period=2
        )
        planner = _planner(plan_path=out, steps_per_period=1, check_periods=3)
        with (
            fake_device(installed=True),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
            mock.patch.object(planner, "_pre_release_reserved", return_value=GIB),
        ):
            planner._load_reused()
        planner._guard.grace_left = 0
        # One regular window (3 positions x 3 periods) that mostly misses.
        with mock.patch("torch.cuda.empty_cache"):
            _check_with(planner, 2, 7, 1)
        self.assertEqual((planner.state, planner.relearns), ("draining", 1))
        # Later plans are learned in the job, over the caller's period.
        self.assertIsNone(planner.plan_path)
        self.assertEqual(planner.steps_per_period, 1)

    def test_failed_reuse_check_learns_over_the_callers_period(self) -> None:
        out = saved_plan(
            self.enterContext(tempfile.TemporaryDirectory()), steps_per_period=4
        )
        planner = _planner(plan_path=out, steps_per_period=2)
        self.assertEqual(planner.steps_per_period, 4)
        with fake_device(installed=True):
            planner._learn_in_job()
        self.assertEqual(planner.steps_per_period, 2)
        self.assertEqual(planner._learn_at - planner._record_at, planner._record_len())

    def test_first_period_check_keeps_the_guard_window(self) -> None:
        # Period 1 matches the reused plan; periods 2-3 mostly miss. The guard's
        # first window covers all three periods, so the plan turns off there
        # instead of the window looking short (irregular) and pausing the check.
        planner = _guarded(trim_cache=False, verify_match=0.9)
        planner._check_first_period = True
        counts = {"hits": 0, "misses": 0}

        def stats() -> dict[str, int]:
            out = dict.fromkeys(_STAT_NAMES, 0)
            out.update(counts, arena_bytes=10)
            return out

        memory = {"reserved_bytes.all.current": 10 * GIB}
        with (
            mock.patch.object(planner, "stats", side_effect=stats),
            mock.patch.object(planner, "_headroom", return_value=1 << 40),
            mock.patch("torch.cuda.memory_stats", return_value=memory),
            mock.patch("torch.cuda.empty_cache"),
        ):
            for hits, misses in ((100, 0), (10, 90), (10, 90)):
                counts["hits"] += hits
                counts["misses"] += misses
                planner._active_step()
        self.assertNotEqual(planner.state, "active")
        self.assertIn("match rate", planner.disable_reason)


class BackgroundLearnTest(unittest.TestCase):
    def _end_recording(self, planner: MemoryPlanManager) -> None:
        """Puts ``planner`` at the step that ends its recording."""
        planner.state = "recording"
        planner._learn_at = 0

    def _step(self, planner: MemoryPlanManager) -> None:
        with (
            fake_device(installed=True),
            mock.patch("torch.cuda.memory._snapshot", return_value={}),
            mock.patch("torch.autograd.profiler.record_function"),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
        ):
            planner.step()

    def test_plan_loads_at_the_first_step_after_learning(self) -> None:
        planner = _planner()
        self._end_recording(planner)
        ready = threading.Event()

        def learn(*args: Any, **kwargs: Any) -> Learned:
            ready.wait(timeout=60)
            return learned()

        with mock.patch.object(planner, "_learn", side_effect=learn):
            self._step(planner)
            self.assertEqual(planner.state, "learning")
            self._step(planner)  # still learning: training goes on
            self.assertEqual(planner.state, "learning")
            ready.set()
            assert planner._background._thread is not None
            planner._background._thread.join()
            self._step(planner)
        self.assertEqual(planner.state, "active")
        fake = planner._backend
        assert isinstance(fake, FakePool)
        self.assertEqual(len(fake.loads), 1)

    def test_failed_learning_turns_planning_off(self) -> None:
        planner = _planner()
        self._end_recording(planner)
        with mock.patch.object(planner, "_learn", side_effect=ValueError("bad trace")):
            self._step(planner)
            assert planner._background._thread is not None
            planner._background._thread.join()
            self._step(planner)
        self.assertEqual(planner.state, "disabled")
        fake = planner._backend
        assert isinstance(fake, FakePool)
        self.assertEqual(fake.loads, [])

    def test_subprocess_learns_the_same_plan(self) -> None:
        snap = synthetic_snapshot(SIZES_MIB, live_for=2, steps=6)
        inline = _planner(learn_steps=3, min_size=16 * MIB)
        with fake_device():
            inputs = inline._learn_inputs(0)
            expected = inline._learn(snap, inputs=inputs)
        assert expected is not None
        sub = _planner(learn_steps=3, min_size=16 * MIB, learn_in_subprocess=True)
        sub._start_learning(snap, inputs)
        background = sub._background
        self.assertIsNone(background._thread)  # not a thread
        future = background._future
        assert future is not None
        concurrent.futures.wait([future], timeout=300)
        result = background.poll()
        assert result is not None
        got, error, updates = result
        self.assertIsNone(error)
        self.assertEqual(got, expected)
        # The subprocess sends back what it wrote on its copy of the plan manager.
        self.assertEqual(
            (updates["_last_arena"], updates["_period_positions"]),
            (inline._last_arena, inline._period_positions),
        )

    def test_failed_subprocess_falls_back_to_a_thread(self) -> None:
        planner = _planner(learn_in_subprocess=True)
        self._end_recording(planner)
        broken: concurrent.futures.Future[Any] = concurrent.futures.Future()
        broken.set_exception(RuntimeError("learning subprocess died"))
        with (
            mock.patch.object(planner._background, "_submit", return_value=True),
            mock.patch.object(planner, "_learn", return_value=learned()),
        ):
            self._step(planner)
            planner._background._future = broken
            with fake_device():
                planner._background._args = ({}, planner._learn_inputs(0))
            planner._background._started = time.monotonic() - 100
            self._step(planner)  # the subprocess failed: a thread takes over
            # with a timeout of its own
            self.assertGreater(planner._background._started, time.monotonic() - 50)
            assert planner._background._thread is not None
            planner._background._thread.join()
            self._step(planner)
        self.assertEqual(planner.state, "active")

    def test_blocking_learning_loads_in_the_same_step(self) -> None:
        planner = _planner(background_learn=False)
        self._end_recording(planner)
        with mock.patch.object(planner, "_learn", return_value=learned()):
            self._step(planner)
        self.assertEqual(planner.state, "active")


class LearnTest(unittest.TestCase):
    def setUp(self) -> None:
        self.snap: dict[str, Any] = synthetic_snapshot(SIZES_MIB, live_for=2, steps=6)

    def _learn(
        self, planner: MemoryPlanManager, snap: dict[str, Any] | None = None
    ) -> Learned | None:
        with fake_device():
            return planner._learn(snap or self.snap)

    def _learn_and_apply(self, planner: MemoryPlanManager) -> Learned:
        result = self._learn(planner)
        assert result is not None
        with (
            fake_device(installed=True),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
        ):
            planner._apply_learned(result)
        self.assertEqual(planner.state, "active")
        return result

    def test_learns_a_plan(self) -> None:
        planner = _planner(learn_steps=3, min_size=16 * MIB)
        self.assertIsNotNone(self._learn(planner))
        self.assertGreater(planner._last_arena, 0)
        self.assertEqual(planner._period_positions, len(SIZES_MIB))

    def test_plan_that_saves_too_little_is_not_loaded(self) -> None:
        self.assertIsNotNone(self._learn(_planner(learn_steps=3)))
        # The same trace, but the plan must save half of the reserved memory.
        self.assertIsNone(self._learn(_planner(learn_steps=3, min_saving=0.5)))

    def test_switch_on_limit_uses_memory_cap(self) -> None:
        planner = _planner(learn_steps=3)
        with (
            fake_device(reserved=1 << 20, free=1 << 20),
            mock.patch.object(
                manager_module, "window_reserved_peak", return_value=1 << 40
            ),
        ):
            self.assertIsNone(planner._learn(self.snap))
        with (
            fake_device(reserved=1 << 20, free=1 << 20, fraction=0.9),
            mock.patch.object(
                manager_module, "window_reserved_peak", return_value=1 << 40
            ),
        ):
            self.assertIsNotNone(planner._learn(self.snap))

    def test_degenerate_window_is_recorded_again(self) -> None:
        empty = MemoryPlan([32 * MIB] * 2, [32 * MIB] * 2, [-1, -1], 0, 8 * MIB)
        planner = _planner(learn_steps=3, max_deferred_learns=1)
        with mock.patch.object(MemoryPlanner, "plan", return_value=empty):
            self.assertIsNone(self._learn(planner))
            self.assertTrue(planner._gate.defer_learn)
            planner._gate.defer_learn = False
            self.assertIsNone(self._learn(planner))
            self.assertFalse(planner._gate.defer_learn)
        shrunk = _planner(learn_steps=3)
        shrunk._gate.prev_positions, shrunk._gate.prev_arena = 1000, 1 << 30
        self.assertIsNone(self._learn(shrunk))
        self.assertTrue(shrunk._gate.defer_learn)

    def test_relearn_footprint_above_the_first_level_is_not_loaded(self) -> None:
        first = _planner(learn_steps=3)
        self.assertIsNotNone(self._learn(first))
        arena = first._last_arena
        relearn = _planner(learn_steps=3, max_arena_growth=None)
        relearn._gate.first_baseline, relearn._gate.first_arena = arena // 2, arena
        relearn._gate.prev_positions, relearn._gate.prev_arena = (
            first._period_positions,
            arena,
        )
        self.assertIsNone(self._learn(relearn))
        self.assertFalse(relearn._gate.defer_learn)
        grown = _planner(learn_steps=3, max_arena_growth=0.1)
        grown._gate.first_baseline, grown._gate.first_arena = 1 << 40, arena // 2
        grown._gate.prev_positions, grown._gate.prev_arena = (
            first._period_positions,
            arena,
        )
        self.assertIsNone(self._learn(grown))
        ok = _planner(learn_steps=3)
        ok._gate.first_baseline, ok._gate.first_arena = 1 << 40, arena
        ok._gate.prev_positions, ok._gate.prev_arena = first._period_positions, arena
        self.assertIsNotNone(self._learn(ok))

    def test_out_of_tolerance_skips_planning(self) -> None:
        big = [
            e
            for e in self.snap["device_traces"][0]
            if e["action"] == "alloc" and e["size"] == 128 * MIB
        ]
        big[2]["size"] = 256 * MIB
        strict = _planner(
            learn_steps=3, max_out_of_tolerance=0.01, loose_out_of_tolerance=None
        )
        self.assertIsNone(self._learn(strict))

    def test_out_of_tolerance_gate_looks_past_the_window(self) -> None:
        snap = synthetic_snapshot(SIZES_MIB, live_for=2, steps=10)
        big = [
            e
            for e in snap["device_traces"][0]
            if e["action"] == "alloc" and e["size"] == 128 * MIB
        ]
        big[4]["size"] = 256 * MIB
        planner = MemoryPlanner(tolerance=0.3, min_bytes=16 * MIB)
        window = planner.plan(snap, 0, STEP_MARKER, 3, train_start=6)
        self.assertEqual(window.out_of_tolerance, 0.0)
        strict = _planner(
            learn_steps=3, max_out_of_tolerance=0.01, loose_out_of_tolerance=None
        )
        self.assertIsNone(self._learn(strict, snap))

    def test_loose_out_of_tolerance_plans_only_if_it_saves(self) -> None:
        snap = synthetic_snapshot(SIZES_MIB, live_for=2, steps=10)
        big = [
            e
            for e in snap["device_traces"][0]
            if e["action"] == "alloc" and e["size"] == 128 * MIB
        ]
        big[7]["size"] = 256 * MIB
        plan = MemoryPlanner(tolerance=0.3, min_bytes=16 * MIB).plan(
            snap, 0, STEP_MARKER, 3, train_start=5, gate_periods=range(2, 8)
        )
        self.assertGreater(plan.out_of_tolerance, 0.01)
        owned = plan_owned(snap, 0, plan, STEP_MARKER, 2, 7, tolerance=0.3)
        with_out = unplanned_peak(snap, 0, STEP_MARKER, 2, 7, owned)
        caught = owned | set(plan.out_of_tolerance_allocs)
        cost = with_out - unplanned_peak(snap, 0, STEP_MARKER, 2, 7, caught)
        self.assertGreater(cost, 0)

        def learn(level: int) -> Learned | None:
            planner = _planner(learn_steps=3, max_out_of_tolerance=0.01)
            with mock.patch.object(
                manager_module, "window_reserved_peak", return_value=level
            ):
                return self._learn(planner, snap)

        self.assertIsNotNone(learn(int(cost / 0.02) + MIB))
        self.assertIsNone(learn(int(cost / 0.02) - MIB))

    def test_plan_is_saved_when_it_is_applied(self) -> None:
        out = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "p.json")
        planner = _planner(learn_steps=3, save_plan=out)
        result = self._learn(planner)
        assert result is not None
        self.assertFalse(os.path.exists(out))  # learning writes nothing
        with (
            fake_device(installed=True),
            mock.patch.object(planner, "_counts", return_value=(0, 0)),
        ):
            planner._apply_learned(result)
        self.assertTrue(os.path.exists(out))

    def test_plan_is_kept_when_its_metadata_is_not_json(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        out = os.path.join(tmp, "plan.json")
        planner = _planner(learn_steps=3, save_plan=out, fingerprint={"ids": {1, 2}})
        self._learn_and_apply(planner)
        self.assertEqual(os.listdir(tmp), [])

    def test_plan_is_kept_when_saving_fails(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        planner = _planner(learn_steps=3, save_plan=os.path.join(tmp, "plan.json"))
        with mock.patch.object(
            manager_module, "write_plan", side_effect=OSError("full")
        ):
            self._learn_and_apply(planner)
        self.assertEqual(os.listdir(tmp), [])

    def test_save_plan_writes_metadata(self) -> None:
        out = os.path.join(self.enterContext(tempfile.TemporaryDirectory()), "p.json")
        planner = _planner(learn_steps=3, save_plan=out, fingerprint={"model": "x"})
        result = self._learn_and_apply(planner)
        saved = read_plan(out)
        self.assertEqual(saved.plan.sizes, result.plan.sizes)
        self.assertEqual(saved.tolerance, planner.tolerance)
        self.assertEqual(saved.metadata["fingerprint"]["model"], "x")
        self.assertEqual(
            saved.metadata["expected_footprint"],
            result.plan.arena + result.unplanned_peak,
        )
