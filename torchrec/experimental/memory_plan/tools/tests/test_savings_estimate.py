#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import contextlib
import io
import json
import math
import os
import pickle
import tempfile
import unittest
from typing import Any

from torchrec.experimental.memory_plan.plan_file import read_plan
from torchrec.experimental.memory_plan.tests.fake_snapshot import FakeSnapshot, MIB
from torchrec.experimental.memory_plan.tools.savings_estimate import estimate, main


def _snapshot(steps: int = 6, a: int = 4 * MIB, a_from: int = 99) -> dict[str, Any]:
    """Steps with a 6 MiB plannable peak over 8 MiB resident: 14 MiB requested
    and 28 MiB reserved. From step ``a_from`` on, A requests ``a`` bytes."""
    snap = FakeSnapshot()
    for k in range(steps):
        snap.step(a=a if k >= a_from else 4 * MIB)
    return snap.snapshot(resident=8 * MIB, reserved=28 * MIB)


class SavingsEstimateTest(unittest.TestCase):
    def test_estimate(self) -> None:
        plan, result = estimate(_snapshot(), min_bytes=MIB, train=2, score=2)
        # The last marker is past the end of the trace, so periods 1..4 are
        # complete: learned from 1..2 and scored on 3..4.
        self.assertEqual((result.train_start, result.scored), (1, 2))
        self.assertEqual(result.positions, 3)
        self.assertEqual(result.planned_positions, 3)
        self.assertEqual(result.planned_bytes, 10 * MIB)
        self.assertEqual(result.arena, plan.arena)
        self.assertEqual(result.arena, 6 * MIB)
        self.assertEqual(result.unplanned_peak, 8 * MIB)
        self.assertEqual(result.requested_peak, 14 * MIB)
        self.assertEqual(result.reserved_peak, 28 * MIB)
        # The 8 MiB left outside the arena keeps the job's 2x overhead.
        self.assertEqual(result.overhead, 2.0)
        self.assertEqual(result.planned_footprint, 22 * MIB)
        self.assertEqual(result.saving, 6 * MIB)

    def test_plan_that_serves_nothing_saves_nothing(self) -> None:
        snap = FakeSnapshot()
        x = None
        for _ in range(6):
            # Each tensor lives into the next step: a full period, so unplanned.
            new = snap.alloc(4 * MIB)
            if x is not None:
                snap.free(x)
            x = new
            snap.end_step()
        snapshot = snap.snapshot(resident=8 * MIB, reserved=28 * MIB)
        _, result = estimate(snapshot, min_bytes=MIB, train=2, score=2)
        self.assertEqual((result.planned_positions, result.arena), (0, 0))
        self.assertEqual(result.saving, 0)

    def test_default_window_leaves_steps_to_score(self) -> None:
        _, result = estimate(_snapshot(steps=8), min_bytes=MIB, train=2, score=2)
        self.assertEqual((result.train_start, result.scored), (3, 2))

    def test_allocations_the_plan_declines_fall_back(self) -> None:
        # From step 3 on, A is twice the size it was learned at: no position matches it.
        snapshot = _snapshot(a=8 * MIB, a_from=3)
        _, result = estimate(snapshot, min_bytes=MIB, train=2, score=2)
        self.assertEqual(result.unplanned_peak, 16 * MIB)  # A next to the resident
        self.assertEqual(result.requested_peak, 18 * MIB)
        fallback = math.ceil(16 * MIB * 28 / 18)
        self.assertEqual(result.saving, 28 * MIB - 6 * MIB - fallback)
        self.assertLess(result.saving, 0)
        # Borrowing the arena space B and C don't use is only the optimistic bound.
        self.assertEqual(result.shared_peak, 12 * MIB)
        self.assertEqual(result.optimistic_saving, 10 * MIB)

    def test_explicit_train_start(self) -> None:
        _, result = estimate(
            _snapshot(), min_bytes=MIB, train=2, train_start=2, score=2
        )
        self.assertEqual((result.train_start, result.scored), (2, 1))

    def test_train_start_out_of_range(self) -> None:
        for train_start in (0, 3, 100):
            with self.assertRaises(ValueError):
                estimate(
                    _snapshot(),
                    min_bytes=MIB,
                    train=2,
                    train_start=train_start,
                    score=2,
                )

    def test_reserved_peak_covers_only_the_scored_steps(self) -> None:
        for spike_at, peak in ((1, 20 * MIB), (3, 70 * MIB)):
            snap = FakeSnapshot()
            for k in range(6):
                if k == spike_at:
                    snap.segment("segment_alloc", 50 * MIB)
                    snap.segment("segment_free", 50 * MIB)
                snap.step()
            snapshot = snap.snapshot(resident=8 * MIB, reserved=20 * MIB)
            _, result = estimate(snapshot, min_bytes=MIB, train=2, score=2)
            self.assertEqual(result.reserved_peak, peak)

    def test_train_and_score_must_be_positive(self) -> None:
        for train, score in ((0, 2), (-1, 2), (2, 0)):
            with self.assertRaisesRegex(ValueError, "must be at least 1"):
                estimate(_snapshot(), min_bytes=MIB, train=train, score=score)

    def test_too_few_steps(self) -> None:
        with self.assertRaises(ValueError):
            estimate(_snapshot(), min_bytes=MIB, train=3, score=2)

    def test_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "snapshot.pickle")
            plan_path = os.path.join(tmp, "plan.json")
            with open(path, "wb") as f:
                pickle.dump(_snapshot(), f)
            args = [path, "--min-mib", "1", "--train", "2", "--score", "2"]
            for extra in ([], ["--json", "-o", plan_path]):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main(args + extra)
                if extra:
                    self.assertEqual(json.loads(out.getvalue())["saving"], 6 * MIB)
                    self.assertEqual(read_plan(plan_path).plan.arena, 6 * MIB)
                else:
                    self.assertIn("saving 0.01 GiB", out.getvalue())
