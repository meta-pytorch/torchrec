#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Allocator-path overhead of the forwarding wrapper vs the native allocator.

Run once with --wrapped and once without; each run is its own process.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrapped", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from torchrec.experimental.memory_plan import forwarding

    if args.wrapped:
        forwarding.install()
    torch.cuda.init()
    results: dict[str, object] = {"wrapped": forwarding.is_installed()}
    cases = {
        "raw_4KiB_ns": (4 * KIB, 1_000_000, False),
        "raw_64MiB_ns": (64 * MIB, 10_000, False),
        "dataptr_4KiB_ns": (4 * KIB, 1_000_000, True),
        "dataptr_64MiB_ns": (64 * MIB, 10_000, True),
    }
    for name, (nbytes, iters, use_data_ptr) in cases.items():
        runs = [
            forwarding.bench_alloc_free(nbytes, iters, use_data_ptr)
            for _ in range(args.repeats)
        ]
        results[name] = min(runs)
    results["mlp_step_ms"] = min(_mlp_step_ms(200) for _ in range(args.repeats))
    print(json.dumps(results))


if __name__ == "__main__":
    main()
