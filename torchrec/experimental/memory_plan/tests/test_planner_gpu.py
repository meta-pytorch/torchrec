#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""A plan learned from a real snapshot, recorded by PyTorch on this GPU."""

import os
import tempfile
import unittest
from typing import Any, cast

import torch
from torchrec.experimental.memory_plan.plan_file import read_plan, write_plan
from torchrec.experimental.memory_plan.planner import MemoryPlanner
from torchrec.experimental.memory_plan.read_snapshot import STEP_MARKER

MIB: int = 1 << 20
SIZES_MIB: tuple[int, ...] = (64, 24, 128, 16, 96)


def _step(x: torch.Tensor) -> torch.Tensor:
    """Allocates SIZES_MIB in order, each living until two later ones exist."""
    live = []
    for mib in SIZES_MIB:
        live.append(torch.empty(mib * MIB, dtype=torch.uint8, device=x.device))
        if len(live) > 2:
            x = x + live.pop(0)[:1].float()
    return x


def _record(steps: int) -> dict[str, Any]:
    torch.cuda.memory._record_memory_history(
        enabled="all", context=None, max_entries=100_000, clear_history=True
    )
    try:
        x = torch.zeros(1, device="cuda")
        for _ in range(steps):
            x = _step(x)
            with torch.autograd.profiler.record_function(STEP_MARKER):
                pass
        torch.cuda.synchronize()
        return cast(dict[str, Any], torch.cuda.memory._snapshot())
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class RealSnapshotTest(unittest.TestCase):
    def test_plan_finds_the_recurring_allocations(self) -> None:
        snapshot = _record(steps=8)
        planner = MemoryPlanner(tolerance=0.1, min_bytes=8 * MIB)
        plan = planner.plan(
            snapshot,
            torch.cuda.current_device(),
            marker=STEP_MARKER,
            train=3,
            train_start=2,
        )
        self.assertEqual(plan.sizes, [mib * MIB for mib in SIZES_MIB])
        self.assertTrue(all(offset >= 0 for offset in plan.offsets))
        self.assertLess(plan.arena, sum(SIZES_MIB) * MIB)  # slots share memory
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plan.json")
            write_plan(path, plan, tolerance=0.1)
            loaded = read_plan(path).plan
        self.assertEqual(
            (loaded.sizes, loaded.offsets, loaded.arena),
            (plan.sizes, plan.offsets, plan.arena),
        )
