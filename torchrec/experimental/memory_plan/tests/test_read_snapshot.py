#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest

from torchrec.experimental.memory_plan.read_snapshot import (
    allocated_by_event,
    by_period,
    candidates,
    iteration_bounds,
    lifetimes,
    NEVER,
    regular_window,
    reserved_bytes,
    STEP_MARKER,
    window_reserved_peak,
)
from torchrec.experimental.memory_plan.tests.fake_snapshot import FakeSnapshot, MIB


class LearnSnapshotTest(unittest.TestCase):
    def test_iteration_bounds_ignore_markers_outside_trace(self) -> None:
        snap = FakeSnapshot()
        snap.end_step()  # before the first trace event
        snap.step()
        snap.step()
        snap.alloc(MIB)
        snap.end_step()  # after the last trace event
        self.assertEqual(len(iteration_bounds(snap.snapshot(), 0, STEP_MARKER)), 2)

    def test_regular_window_skips_irregular_periods(self) -> None:
        snap = FakeSnapshot()
        for p in range(6):
            snap.step(extra=8 * MIB if p == 4 else 0)
        snap.alloc(MIB)  # keeps the last marker inside the trace
        snapshot = snap.snapshot()
        args = (snapshot, 0, MIB, STEP_MARKER)
        # Period 4 has an extra request, so the latest regular pair is 2..3.
        self.assertEqual(regular_window(*args, 2, 1, 1, 5), 2)
        self.assertEqual(regular_window(*args, 3, 1, 3, 5), None)
        self.assertEqual(regular_window(*args, 2, 1, 9, 9), None)
        # Periods past the trace are not candidates.
        self.assertEqual(regular_window(*args, 2, 1, 1, 20), 2)
        # Allocations recorded with stream None are on the default stream.
        for e in snapshot["device_traces"][0]:
            e["stream"] = None
        self.assertEqual(regular_window(*args, 2, 1, 1, 5), 2)

    def test_reserved_peaks(self) -> None:
        snap = FakeSnapshot()
        snap.segment("segment_alloc", 8 * MIB)
        snap.segment("segment_free", 8 * MIB)
        snap.segment("segment_alloc", 2 * MIB)
        snapshot = snap.snapshot(reserved=100 * MIB)
        self.assertEqual(reserved_bytes(snapshot, 0), 100 * MIB)
        self.assertEqual(reserved_bytes(snapshot, 1), 0)
        self.assertEqual(
            window_reserved_peak(snapshot, 0, 0, reserved_at_end=100 * MIB),
            106 * MIB,
        )
        snap = FakeSnapshot()
        snap.segment("segment_alloc", 8 * MIB)
        snap.segment("segment_alloc", 50 * MIB)
        snap.segment("segment_free", 50 * MIB)
        snapshot = snap.snapshot(reserved=100 * MIB)
        self.assertEqual(window_reserved_peak(snapshot, 0, 0, 100 * MIB), 150 * MIB)
        # A spike after the window's end doesn't count.
        self.assertEqual(
            window_reserved_peak(snapshot, 0, 0, 100 * MIB, end=1), 100 * MIB
        )

    def test_empty_trace_has_no_steps(self) -> None:
        snapshot = FakeSnapshot().snapshot()
        self.assertEqual(iteration_bounds(snapshot, 0, STEP_MARKER), [])
        self.assertIsNone(regular_window(snapshot, 0, MIB, STEP_MARKER, 2, 1, 1, 5))

    def test_candidates_are_large_default_stream_allocations(self) -> None:
        snap = FakeSnapshot()
        big = snap.alloc(2 * MIB + 1)
        snap.alloc(MIB // 2)  # too small
        snap.alloc(4 * MIB, stream=7)  # side stream
        trace = snap.snapshot()["device_traces"][0]
        self.assertEqual(candidates(trace, MIB), ([0], [2 * MIB + 512]))
        self.assertEqual(trace[0]["addr"], big)

    def test_lifetimes_to_the_free_request_and_to_reuse(self) -> None:
        snap = FakeSnapshot()
        a = snap.alloc(4 * MIB)
        snap.event("free_requested", a, 4 * MIB)
        b = snap.alloc(4 * MIB)
        snap.event("free_completed", a, 4 * MIB)  # another stream finished late
        snap.alloc(4 * MIB)
        snap.free(b)
        trace = snap.snapshot()["device_traces"][0]
        idx = candidates(trace, MIB)[0]
        requested, completed = lifetimes(idx, trace)
        self.assertEqual(requested, [1, 2, NEVER])
        self.assertEqual(completed, [2, 2, NEVER])

    def test_by_period_and_allocated_by_event(self) -> None:
        snap = FakeSnapshot()
        snap.step()
        snap.step()
        snap.alloc(MIB)
        snapshot = snap.snapshot(resident=MIB)  # the 1 MiB still live at the end
        trace = snapshot["device_traces"][0]
        idx = candidates(trace, MIB)[0]
        bounds = iteration_bounds(snapshot, 0, STEP_MARKER)
        periods = by_period(trace, idx, bounds)
        self.assertEqual([len(periods[k]) for k in sorted(periods)], [3, 3, 1])
        total = allocated_by_event(snapshot, 0, trace)
        self.assertEqual(total[-1], MIB)
        self.assertEqual(max(total), 6 * MIB)  # B and C live together each step

    def test_allocated_by_event_counts_requested_bytes(self) -> None:
        snap = FakeSnapshot()
        snap.alloc(3 * MIB)
        pending = snap.alloc(2 * MIB)
        snap.event("free_requested", pending, 2 * MIB)
        snapshot = snap.snapshot()
        # The allocator backs each request with a larger 4 MiB block.
        snapshot["segments"][0]["blocks"] = [
            {"size": 4 * MIB, "requested_size": 3 * MIB, "state": "active_allocated"},
            {
                "size": 4 * MIB,
                "requested_size": 2 * MIB,
                "state": "active_pending_free",
            },
        ]
        self.assertEqual(
            allocated_by_event(snapshot, 0, snapshot["device_traces"][0]),
            [3 * MIB, 5 * MIB, 5 * MIB],
        )
