#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Allocator-path overhead of the forwarding wrapper vs the native allocator.

Run once with --wrapped and once without; each run is its own process. With
--plan, the wrapper also has a memory plan loaded: "idle" (its minimum size
is above every benchmarked allocation), "declined" (64 MiB requests reach the
planner and miss) or "active" (64 MiB DataPtr allocations are plan hits). Each
benchmark run starts a new step of the plan (a step boundary, as the planner
marks them in a job).
"""

import argparse
import json
import time

import torch

KIB: int = 1 << 10
MIB: int = 1 << 20


def _mlp_step_ms(steps: int) -> float:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 4096),
        torch.nn.ReLU(),
        torch.nn.Linear(4096, 4096),
        torch.nn.ReLU(),
        torch.nn.Linear(4096, 1024),
    ).to("cuda")
    opt = torch.optim.SGD(model.parameters(), lr=0.01, foreach=True)
    x = torch.randn(256, 1024, device="cuda")
    for _ in range(20):
        model(x).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(steps):
        model(x).sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / steps


LARGE_ITERS: int = 10_000
# (min_size, size, positions) of the plan per --plan mode; every position is at
# offset 0. "active" has a position for each 64 MiB DataPtr allocation of a run
# (raw allocations are never planned).
PLANS: dict[str, tuple[int, int, int]] = {
    "idle": (1 << 30, 1 << 30, 1),
    "declined": (MIB, 128 * MIB, 1),
    "active": (MIB, 64 * MIB, LARGE_ITERS),
}


def _load_plan(mode: str) -> None:
    from torchrec.experimental.memory_plan import planned
    from torchrec.experimental.memory_plan.planner import MemoryPlan

    min_size, size, n = PLANS[mode]
    plan = MemoryPlan(
        sizes=[size] * n,
        slots=[size] * n,
        offsets=[0] * n,
        arena=size,
        min_size=min_size,
        lives=[0] * n,
    )
    planned.PlannedPool().load_plan(plan, tolerance=0.0)


def _new_step(planning: bool) -> None:
    if planning:
        from torchrec.experimental.memory_plan import forwarding

        forwarding.ops().plan_boundary()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrapped", action="store_true")
    parser.add_argument("--plan", choices=sorted(PLANS))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from torchrec.experimental.memory_plan import forwarding

    if args.wrapped or args.plan:
        forwarding.install()
    torch.cuda.init()
    planning = args.plan is not None
    if planning:
        _load_plan(args.plan)
    results: dict[str, object] = {
        "wrapped": forwarding.is_installed(),
        "plan": args.plan,
    }
    cases = {
        "raw_4KiB_ns": (4 * KIB, 1_000_000, False),
        "raw_64MiB_ns": (64 * MIB, LARGE_ITERS, False),
        "dataptr_4KiB_ns": (4 * KIB, 1_000_000, True),
        "dataptr_64MiB_ns": (64 * MIB, LARGE_ITERS, True),
    }
    for name, (nbytes, iters, use_data_ptr) in cases.items():
        runs = []
        for _ in range(args.repeats):
            _new_step(planning)
            runs.append(forwarding.bench_alloc_free(nbytes, iters, use_data_ptr))
        results[name] = min(runs)
    mlp_runs = []
    for _ in range(args.repeats):
        _new_step(planning)
        mlp_runs.append(_mlp_step_ms(200))
    results["mlp_step_ms"] = min(mlp_runs)
    if args.plan:
        from torchrec.experimental.memory_plan import planned

        stats = planned.PlannedPool().stats()
        results["plan_hits"] = stats["hits"]
        results["plan_misses"] = stats["misses"]
    print(json.dumps(results))


if __name__ == "__main__":
    main()
