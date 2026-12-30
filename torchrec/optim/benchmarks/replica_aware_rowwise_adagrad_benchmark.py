#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark dense replica-gradient all-reduce against an authoritative update."""

import argparse
import json
import socket
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.profiler import profile, ProfilerActivity, record_function
from torchrec.optim.replica_aware_rowwise_adagrad import ReplicaAwareRowWiseAdagrad
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad


def _ids(
    step: int, rank: int, rows: int, batch: int, device: torch.device
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(1729 + 97 * step + rank)
    return torch.randint(rows, (batch,), generator=generator, device=device)


def _distributed_step(
    embedding: torch.nn.EmbeddingBag,
    optimizer: ReplicaAwareRowWiseAdagrad,
    ids: torch.Tensor,
) -> None:
    optimizer.zero_grad()
    embedding(ids, torch.tensor([0], device=ids.device)).square().mean().backward()
    optimizer.step()


def _reference_step(
    embedding: torch.nn.EmbeddingBag,
    optimizer: RowWiseAdagrad,
    rank_ids: tuple[torch.Tensor, ...],
) -> None:
    optimizer.zero_grad()
    for ids in rank_ids:
        embedding(ids, torch.tensor([0], device=ids.device)).square().mean().backward()
    optimizer.step()


def _worker(
    rank: int,
    world_size: int,
    port: int,
    rows: int,
    dim: int,
    batch: int,
    warmup: int,
    iters: int,
    trace_dir: str | None,
    output_dir: str,
) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:{port}",
        device_id=device,
    )
    try:
        torch.manual_seed(0)
        replica = torch.nn.EmbeddingBag(
            rows, dim, mode="sum", sparse=True, device=device
        )
        reference = torch.nn.EmbeddingBag(
            rows, dim, mode="sum", sparse=True, device=device
        )
        reference.load_state_dict(replica.state_dict())
        process_group = dist.group.WORLD
        if process_group is None:
            raise RuntimeError("default process group was not initialized")
        distributed_opt = ReplicaAwareRowWiseAdagrad(
            replica.parameters(), process_group=process_group, lr=0.05, eps=1e-8
        )
        reference_opt = RowWiseAdagrad(
            reference.parameters(), lr=0.05, eps=1e-8, sparse_gradients=True
        )

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for step in range(warmup + iters):
            if step == warmup:
                dist.barrier()
                torch.cuda.synchronize(device)
                start.record()
            _distributed_step(
                replica,
                distributed_opt,
                _ids(step, rank, rows, batch, device),
            )
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end) / iters

        for step in range(warmup + iters):
            _reference_step(
                reference,
                reference_opt,
                tuple(
                    _ids(step, owner, rows, batch, device)
                    for owner in range(world_size)
                ),
            )

        torch.testing.assert_close(
            replica.weight, reference.weight, rtol=2e-5, atol=2e-6
        )
        torch.testing.assert_close(
            distributed_opt.state[replica.weight]["sum"],
            reference_opt.state[reference.weight]["sum"],
            rtol=2e-5,
            atol=2e-6,
        )
        if replica.weight.grad is None or replica.weight.grad.is_sparse:
            raise AssertionError("replica optimizer did not produce a dense gradient")
        replica_max = torch.tensor(elapsed_ms, device=device)
        dist.all_reduce(replica_max, op=dist.ReduceOp.MAX)

        if trace_dir is not None:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            trace_ids = tuple(
                _ids(warmup + iters, owner, rows, batch, device)
                for owner in range(world_size)
            )
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                with record_function("replica_aware_rowwise_adagrad_step"):
                    _distributed_step(replica, distributed_opt, trace_ids[rank])
                torch.cuda.synchronize(device)
            prof.export_chrome_trace(
                str(Path(trace_dir, f"replica_adagrad_rank_{rank}.pt.trace.json"))
            )

        Path(output_dir, f"rank_{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "max_step_ms": float(replica_max.cpu()),
                    "dense_gradient_bytes": replica.weight.numel()
                    * replica.weight.element_size(),
                    "gradient_layout": str(replica.weight.grad.layout),
                    "weights_match": True,
                    "optimizer_state_matches": True,
                }
            )
        )
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--rows", type=int, default=400_000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument(
        "--ids-per-rank", "--batch", dest="batch", type=int, default=4096
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trace-dir")
    args = parser.parse_args()
    if args.iters <= 0 or args.warmup < 0:
        raise ValueError("iters must be positive and warmup must be non-negative")

    with tempfile.TemporaryDirectory(prefix="replica_adagrad_") as output_dir:
        mp.spawn(
            _worker,
            args=(
                args.world_size,
                _free_port(),
                args.rows,
                args.dim,
                args.batch,
                args.warmup,
                args.iters,
                args.trace_dir,
                output_dir,
            ),
            nprocs=args.world_size,
            join=True,
        )
        results = [
            json.loads(Path(output_dir, f"rank_{rank}.json").read_text())
            for rank in range(args.world_size)
        ]
        print(
            json.dumps(
                {
                    "world_size": args.world_size,
                    "rows": args.rows,
                    "dim": args.dim,
                    "ids_per_rank": args.batch,
                    "results": results,
                },
                indent=2,
            )
        )
