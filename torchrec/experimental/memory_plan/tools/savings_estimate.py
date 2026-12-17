#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Estimate from a memory snapshot how much a memory plan would save.

Learns a plan for some of the snapshot's steps (see ``planner.MemoryPlanner``)
with ``MemoryPlanManager``'s default settings, and scores it on the steps after
them, periodic extra work included: what the job would need with the plan, its
arena plus the peak of everything it doesn't serve (``planner.plan_owned``),
against the memory the job reserved over those steps. That peak is in requested
bytes, while what falls back still pays the native allocator's rounding and
fragmentation; it is scaled by the job's own reserved-to-requested ratio
without a plan, so a plan that serves nothing saves nothing. Calibrate it against
reserved memory in an A/B before ranking jobs by it. A second, optimistic
figure lets everything else borrow arena space the plan isn't using.

Usage::

    python -m torchrec.experimental.memory_plan.tools.savings_estimate \\
        snapshot.pickle --marker "## memory_plan_step ##" --train 10 -o plan.json
"""

import argparse
import dataclasses
import json
import math
import pickle
from dataclasses import dataclass
from typing import Any

from torchrec.experimental.memory_plan.plan_file import write_plan
from torchrec.experimental.memory_plan.planner import (
    MemoryPlan,
    MemoryPlanner,
    plan_owned,
    unplanned_peak,
)
from torchrec.experimental.memory_plan.read_snapshot import (
    iteration_bounds,
    regular_window,
    reserved_bytes,
    STEP_MARKER,
    window_reserved_peak,
)

_MIB: int = 1 << 20
_GIB: float = float(1 << 30)
# MemoryPlanManager's defaults.
_MIN_BYTES: int = 8 * _MIB
_TOLERANCE: float = 0.3
_SLOT_HEADROOM: float = 0.15
_RELEASE_DELAY_QUANTILE: float = 0.9


@dataclass
class PlanEstimate:
    """What a plan learned from a snapshot would own and save, in bytes.

    Attributes:
        train_start: first step the plan was learned from.
        train: number of steps it was learned from.
        scored: number of steps after them it was scored on.
        positions: large allocations per step.
        planned_positions: positions the plan gives an offset.
        planned_bytes: bytes per step the planned positions request.
        arena: arena the plan needs.
        unplanned_peak: peak requested bytes of everything the arena doesn't
            serve over the scored steps.
        requested_peak: peak requested bytes without a plan over those steps.
        shared_peak: the same, if it could also borrow arena space the plan
            isn't using (an optimistic bound).
        reserved_peak: memory the job reserved over the scored steps.
        out_of_tolerance: share of the training steps' candidate bytes that
            would miss the plan.
    """

    train_start: int
    train: int
    scored: int
    positions: int
    planned_positions: int
    planned_bytes: int
    arena: int
    unplanned_peak: int
    requested_peak: int
    shared_peak: int
    reserved_peak: int
    out_of_tolerance: float

    @property
    def overhead(self) -> float:
        """Reserved memory per requested byte without a plan (at least 1)."""
        return max(1.0, self.reserved_peak / max(1, self.requested_peak))

    @property
    def planned_footprint(self) -> int:
        """Memory the job would need with the plan: the arena, plus what falls
        back with the native allocator's overhead."""
        return self.arena + math.ceil(self.unplanned_peak * self.overhead)

    @property
    def saving(self) -> int:
        """Reserved memory the plan would save; negative if it would cost memory."""
        return self.reserved_peak - self.planned_footprint

    @property
    def optimistic_saving(self) -> int:
        """``saving`` if everything else could borrow unused arena space."""
        return self.reserved_peak - self.arena - self.shared_peak


def estimate(
    snapshot: dict[str, Any],
    device: int = 0,
    min_bytes: int = _MIN_BYTES,
    marker: str = STEP_MARKER,
    train: int = 10,
    train_start: int | None = None,
    tolerance: float = _TOLERANCE,
    score: int = 10,
) -> tuple[MemoryPlan, PlanEstimate]:
    """Learn a plan from ``train`` steps of ``snapshot`` and score it on up to
    ``score`` steps after them.

    With ``train_start=None``, the plan is learned from the latest ``train``
    steps without periodic extra work (``read_snapshot.regular_window``) that
    leave ``score`` steps after them, or from step 1 if there are none. The
    last step of the trace is never used: it may be cut off by the snapshot.
    """
    if train < 1 or score < 1:
        raise ValueError(f"train and score must be at least 1, got {train}, {score}")
    bounds = iteration_bounds(snapshot, device, marker)
    # Period k lies between markers k and k + 1, so the last full one is
    # len(bounds) - 1.
    full = len(bounds) - 1
    if full < train + score:
        raise ValueError(
            f"the trace has {len(bounds)} '{marker}' markers; need at least"
            f" {train + score + 1}"
        )
    if train_start is None:
        start = regular_window(
            snapshot, device, min_bytes, marker, train, 1, 1, full - score
        )
        train_start = 1 if start is None else start
    last = train_start + train - 1
    if train_start < 1 or last >= full:
        raise ValueError(
            f"train_start must be in 1..{full - train} for {train} steps"
            f" and {len(bounds)} markers, got {train_start}"
        )
    planner = MemoryPlanner(
        tolerance=tolerance,
        slot_headroom=_SLOT_HEADROOM,
        release_delay_quantile=_RELEASE_DELAY_QUANTILE,
        min_bytes=min_bytes,
    )
    plan = planner.plan(snapshot, device, marker, train, train_start)
    first, end = last + 1, min(last + score, full)
    owned = plan_owned(snapshot, device, plan, marker, first, end, tolerance=tolerance)
    planned = [p for p, offset in enumerate(plan.offsets) if offset >= 0]
    return plan, PlanEstimate(
        train_start=train_start,
        train=train,
        scored=end - last,
        positions=len(plan.sizes),
        planned_positions=len(planned),
        planned_bytes=sum(plan.sizes[p] for p in planned),
        arena=plan.arena,
        unplanned_peak=unplanned_peak(snapshot, device, marker, first, end, owned),
        requested_peak=unplanned_peak(snapshot, device, marker, first, end, ()),
        shared_peak=unplanned_peak(
            snapshot, device, marker, first, end, owned, lend_arena=plan.arena
        ),
        reserved_peak=window_reserved_peak(
            snapshot,
            device,
            bounds[first - 1],
            reserved_bytes(snapshot, device),
            end=bounds[end],
        ),
        out_of_tolerance=plan.out_of_tolerance,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("snapshot", help="pickle from torch.cuda.memory._snapshot()")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--min-mib", type=float, default=_MIN_BYTES / _MIB)
    parser.add_argument(
        "--marker",
        default=STEP_MARKER,
        help="record_function name whose END marks a step boundary",
    )
    parser.add_argument("--train", type=int, default=10)
    parser.add_argument(
        "--train-start",
        type=int,
        default=None,
        help="first step to learn from (default: latest regular steps)",
    )
    parser.add_argument("--tolerance", type=float, default=_TOLERANCE)
    parser.add_argument(
        "--score", type=int, default=10, help="steps after training to score on"
    )
    parser.add_argument(
        "-o", "--output", help="also save the plan here (JSON, see plan_file)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)

    with open(args.snapshot, "rb") as f:
        # Snapshots are local files written by torch.cuda.memory._snapshot(),
        # which only exist as pickles.
        # @lint-ignore PYTHONPICKLEISBAD
        snapshot = pickle.load(f)
    plan, result = estimate(
        snapshot,
        args.device,
        int(args.min_mib * _MIB),
        args.marker,
        args.train,
        args.train_start,
        args.tolerance,
        args.score,
    )
    if args.output:
        write_plan(args.output, plan, args.tolerance)
    if args.json:
        print(
            json.dumps(
                dataclasses.asdict(result)
                | {
                    "overhead": result.overhead,
                    "planned_footprint": result.planned_footprint,
                    "saving": result.saving,
                    "optimistic_saving": result.optimistic_saving,
                },
                indent=2,
            )
        )
        return
    last = result.train_start + result.train - 1
    print(
        f"learned from steps {result.train_start}..{last}: "
        f"{result.planned_positions}/{result.positions} large allocations per step "
        f"planned ({result.planned_bytes / _GIB:.2f} GiB), "
        f"{result.out_of_tolerance:.1%} of their bytes outside the tolerance\n"
        f"scored on steps {last + 1}..{last + result.scored}: reserved peak "
        f"{result.reserved_peak / _GIB:.2f} GiB; with the plan: arena "
        f"{result.arena / _GIB:.2f} + fallback peak "
        f"{result.unplanned_peak / _GIB:.2f} x {result.overhead:.2f} = "
        f"{result.planned_footprint / _GIB:.2f} GiB; saving "
        f"{result.saving / _GIB:.2f} GiB (optimistic, sharing the arena: "
        f"{result.optimistic_saving / _GIB:.2f} GiB)"
    )


if __name__ == "__main__":
    main()
