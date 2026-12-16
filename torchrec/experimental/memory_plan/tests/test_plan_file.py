#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import json
import os
import tempfile
import unittest

from torchrec.experimental.memory_plan.plan_file import read_plan, write_plan
from torchrec.experimental.memory_plan.planner import MemoryPlan
from torchrec.experimental.memory_plan.tests.fake_snapshot import MIB

# Every ``MemoryPlan`` field the saved plan stores.
_STORED_FIELDS: tuple[str, ...] = (
    "sizes",
    "slots",
    "offsets",
    "arena",
    "min_size",
    "lives",
)
_PLAN = MemoryPlan(
    sizes=[4 * MIB, 2 * MIB],
    slots=[4 * MIB, 3 * MIB],
    offsets=[0, -1],
    arena=4 * MIB,
    min_size=MIB,
    lives=[2, 1],
)


class PlanFileTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        metadata = {"fingerprint": {"rank": 3}, "steps_per_period": 2}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.json")
            write_plan(path, _PLAN, tolerance=0.25, metadata=metadata)
            saved = read_plan(path)
            self.assertEqual(os.listdir(tmp), ["plan.json"])  # no temp file left
        self.assertEqual(saved.tolerance, 0.25)
        self.assertEqual(saved.metadata, metadata)
        for field in _STORED_FIELDS:
            want, got = getattr(_PLAN, field), getattr(saved.plan, field)
            if isinstance(want, int):
                self.assertEqual(got, want, field)
            else:
                self.assertEqual(list(got), list(want), field)

    def test_metadata_cannot_replace_the_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_plan(os.path.join(tmp, "p.json"), _PLAN, 0.1, {"arena": 0})

    def test_failed_write_keeps_the_old_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.json")
            write_plan(path, _PLAN, tolerance=0.25)
            with self.assertRaises(TypeError):
                write_plan(path, _PLAN, 0.5, {"fingerprint": object()})
            self.assertEqual(read_plan(path).tolerance, 0.25)
            self.assertEqual(os.listdir(tmp), ["plan.json"])

    def test_unwritable_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                write_plan(os.path.join(tmp, "missing", "plan.json"), _PLAN, 0.1)

    def test_rejects_other_files(self) -> None:
        good = {
            "tolerance": 0.1,
            "arena": MIB,
            "min_size": MIB,
            "sizes": [MIB],
            "slots": [MIB],
            "offsets": [0],
            "lives": [0],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.json")
            for text in (
                "not a plan",
                "[1, 2]",
                json.dumps({k: v for k, v in good.items() if k != "lives"}),
                json.dumps({**good, "slots": [MIB, MIB]}),
            ):
                with self.subTest(text=text):
                    with open(path, "w") as f:
                        f.write(text)
                    with self.assertRaises(ValueError):
                        read_plan(path)
