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
import os
import pickle
import tempfile
import unittest
from typing import Any

import torch
from torchrec.utils.memory_snapshot_replay import (
    main,
    preexisting_blocks,
    recorded_peak_reserved,
    replay,
)

MIB: int = 1 << 20
MARKER = "## step ##"
# Address of the resident block, far above the trace's allocations.
RESIDENT_ADDRESS: int = 1 << 40


class FakeSnapshot:
    """Builds a snapshot in the format of ``torch.cuda.memory._snapshot()``."""

    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self.annotations: list[dict[str, Any]] = []
        self.time = 0
        self.next_addr = 0
        self.sizes: dict[int, int] = {}

    def event(self, action: str, addr: int, size: int, stream: int = 0) -> None:
        self.time += 1
        self.trace.append(
            {
                "action": action,
                "addr": addr,
                "size": size,
                "stream": stream,
                "time_us": self.time,
            }
        )

    def alloc(self, size: int, stream: int = 0) -> int:
        self.next_addr += size
        self.sizes[self.next_addr] = size
        self.event("alloc", self.next_addr, size, stream)
        return self.next_addr

    def free(self, addr: int) -> None:
        self.event("free_requested", addr, self.sizes[addr])
        self.event("free_completed", addr, self.sizes.pop(addr))

    def step(self) -> None:
        """4 MiB lives until a later 4 MiB is allocated; 2 MiB lives across both."""
        a = self.alloc(4 * MIB)
        b = self.alloc(2 * MIB)
        self.free(a)
        c = self.alloc(4 * MIB)
        self.free(b)
        self.free(c)
        self.time += 1
        self.annotations.append(
            {"device": 0, "name": MARKER, "stage": "END", "time_us": self.time}
        )

    def snapshot(self, resident: int = 0, reserved: int = 0) -> dict[str, Any]:
        """``resident`` bytes stay allocated at the end; ``reserved`` is reserved."""
        blocks = [{"size": resident, "state": "active_allocated"}] if resident else []
        return {
            "device_traces": [self.trace],
            "external_annotations": self.annotations,
            "segments": [
                {
                    "device": 0,
                    "address": RESIDENT_ADDRESS,
                    "total_size": max(reserved, resident),
                    "blocks": blocks,
                }
            ],
        }


def _snapshot() -> dict[str, Any]:
    """Four steps with a 6 MiB peak (one side-stream request) over 8 MiB resident."""
    snap = FakeSnapshot()
    for _ in range(4):
        side = snap.alloc(MIB, stream=1)
        snap.free(side)
        snap.step()
    return snap.snapshot(resident=8 * MIB, reserved=20 * MIB)


class RecordedPeakTest(unittest.TestCase):
    def test_walks_segment_events_back_from_the_snapshot(self) -> None:
        snap = FakeSnapshot()
        snap.event("segment_alloc", 0, 8 * MIB)
        snap.event("segment_free", 0, 8 * MIB)
        self.assertEqual(
            recorded_peak_reserved(snap.snapshot(reserved=4 * MIB), 0), 12 * MIB
        )


class PreexistingBlocksTest(unittest.TestCase):
    def test_blocks_from_before_the_trace(self) -> None:
        snap = FakeSnapshot()
        snap.event("free_completed", 7, 3 * MIB)  # freed but never allocated
        kept = snap.alloc(2 * MIB)  # allocated in the trace, live at the end
        self.assertEqual(
            preexisting_blocks(snap.snapshot(resident=8 * MIB), 0),
            [(7, 3 * MIB, 0), (RESIDENT_ADDRESS, 8 * MIB, 0)],
        )
        self.assertNotIn(kept, [b[0] for b in preexisting_blocks(snap.snapshot(), 0)])

    def test_blocks_keep_their_stream_and_pending_frees_count(self) -> None:
        snap = FakeSnapshot()
        snap.event("free_completed", 7, 3 * MIB, stream=5)
        snapshot = snap.snapshot(resident=8 * MIB)
        segment = snapshot["segments"][0]
        segment["stream"] = 9
        segment["blocks"][0]["state"] = "active_pending_free"
        self.assertEqual(
            preexisting_blocks(snapshot, 0),
            [(7, 3 * MIB, 5), (RESIDENT_ADDRESS, 8 * MIB, 9)],
        )


@unittest.skipIf(not torch.cuda.is_available(), "needs a CUDA device")
class ReplayTest(unittest.TestCase):
    def test_replay(self) -> None:
        for scale in (1.0, 0.5):
            result = replay(
                _snapshot(), scale=scale, marker=MARKER, empty_cache_after=(1,)
            )
            self.assertEqual(result.peak_allocated, 14 * MIB)
            self.assertGreaterEqual(result.peak_reserved, result.peak_allocated)
            self.assertEqual(result.recorded_peak_reserved, 20 * MIB)
            # Three markers fall inside the trace: four steps.
            self.assertEqual(len(result.peak_reserved_by_step), 4)
            self.assertEqual(result.ooms, 0)

    def test_memory_held_before_the_replay_is_left_out(self) -> None:
        held = torch.empty(52 * 1024 + 1, dtype=torch.uint8, device="cuda")
        result = replay(_snapshot(), marker=MARKER)
        self.assertEqual(result.peak_allocated, 14 * MIB)
        del held

    def test_scale_must_be_positive(self) -> None:
        for scale in (0.0, -1.0):
            with self.assertRaises(ValueError):
                replay(_snapshot(), scale=scale)

    def test_empty_cache_after_must_name_a_step_in_the_trace(self) -> None:
        for steps in ((0,), (5,), (1, 5)):  # the trace has steps 1..4
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                replay(_snapshot(), marker=MARKER, empty_cache_after=steps)

    def test_without_a_marker_the_trace_is_one_step(self) -> None:
        result = replay(_snapshot())
        self.assertEqual(len(result.peak_reserved_by_step), 1)
        with self.assertRaises(ValueError):
            replay(_snapshot(), empty_cache_after=(1,))

    def test_failed_allocations_are_counted_per_replay(self) -> None:
        snap = FakeSnapshot()
        snap.step()
        snap.free(snap.alloc(1 << 50))  # more than any GPU has
        snap.step()
        for _ in range(2):
            self.assertEqual(replay(snap.snapshot()).ooms, 1)

    def test_block_from_before_the_trace_that_does_not_fit_is_counted(self) -> None:
        snap = FakeSnapshot()
        snap.step()
        snap.step()
        snapshot = snap.snapshot(resident=1 << 50)  # more than any GPU has
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        self.assertEqual(replay(snapshot).ooms, 1)
        self.assertEqual(torch.cuda.memory_reserved(), before)

    def test_main(self) -> None:
        # main() applies --cap-gib as a memory fraction.
        self.addCleanup(torch.cuda.set_per_process_memory_fraction, 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "snapshot.pickle")
            with open(path, "wb") as f:
                pickle.dump(_snapshot(), f)
            for extra in ([], ["--json", "--cap-gib", "1000"]):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main([path] + extra)
                if extra:
                    result = json.loads(out.getvalue())
                    self.assertEqual(result["peak_allocated"], 14 * MIB)
                else:
                    self.assertIn(
                        "recorded job: peak reserved 0.02 GiB", out.getvalue()
                    )
