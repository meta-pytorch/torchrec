#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Replica gradient sync on real FBGEMM ``OptimType.NONE`` TBEs."""

import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torchrec.distributed.model_parallel import DMPCollection
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.optim.keyed import CombinedOptimizer

_ROWS: list[int] = [300, 120]
_DIM: int = 16
_BATCH: int = 8
_LR: float = 0.05
_EPS: float = 1e-8
_STEPS: int = 3


def _make_tbe(
    optimizer: EmbOptimType, device: torch.device
) -> SplitTableBatchedEmbeddingBagsCodegen:
    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        [(rows, _DIM, EmbeddingLocation.DEVICE, ComputeDevice.CUDA) for rows in _ROWS],
        optimizer=optimizer,
        pooling_mode=PoolingMode.SUM,
        learning_rate=_LR,
        eps=_EPS,
        device=device,
    )
    with torch.no_grad():
        generator = torch.Generator().manual_seed(1)
        for weight in tbe.split_embedding_weights():
            initial = torch.rand(weight.shape, generator=generator) * 0.02 - 0.01
            weight.copy_(initial.to(weight))
    return tbe


def _batch(seed: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Per table: the bag lengths and ids of ``_BATCH`` bags."""
    generator = torch.Generator().manual_seed(seed)
    lengths, values = [], []
    for rows in _ROWS:
        bag_lengths = torch.randint(0, 6, (_BATCH,), generator=generator)
        lengths.append(bag_lengths)
        values.append(
            torch.randint(0, rows, (int(bag_lengths.sum()),), generator=generator)
        )
    return lengths, values


def _tbe_input(
    batches: list[tuple[list[torch.Tensor], list[torch.Tensor]]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate batches into one TBE input, table-major."""
    lengths = [
        torch.cat([batch[0][table] for batch in batches]) for table in range(len(_ROWS))
    ]
    values = [
        torch.cat([batch[1][table] for batch in batches]) for table in range(len(_ROWS))
    ]
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.cat(lengths).cumsum(0)]
    )
    return torch.cat(values).to(device), offsets.to(device)


def _output_grad(seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(_BATCH, _DIM * len(_ROWS), generator=generator, device=device)


def _run_matches_fused_rowwise_adagrad(rank: int, world_size: int) -> None:
    """Two replicas with gradient sync train like one fused TBE on both batches.

    Each rank holds a replica (an ``OptimType.NONE`` TBE) and trains it on its
    own batch through ``DMPCollection.enable_replica_gradient_sync``. The
    reference is FBGEMM's fused row-wise Adagrad TBE trained on both ranks'
    batches as one batch.
    """
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        assert ctx.pg is not None
        device = ctx.device
        replica = _make_tbe(EmbOptimType.NONE, device)
        reference = _make_tbe(EmbOptimType.EXACT_ROWWISE_ADAGRAD, device)
        replica.table_names = [f"t{index}" for index in range(len(_ROWS))]

        dmp = DMPCollection.__new__(DMPCollection)
        nn.Module.__init__(dmp)
        dmp._replica_gradient_sync_enabled = False
        dmp._optim = CombinedOptimizer([])
        dmp._ctxs = cast(
            Any,
            [SimpleNamespace(replica_pg=ctx.pg, modules_to_sync=[(replica, None)])],
        )
        dmp.enable_replica_gradient_sync(lr=_LR, eps=_EPS)

        for step in range(_STEPS):
            batches = [_batch(seed=100 * step + r) for r in range(world_size)]
            output_grads = [
                _output_grad(seed=1000 * step + r, device=device)
                for r in range(world_size)
            ]
            indices, offsets = _tbe_input([batches[rank]], device)
            replica(indices, offsets).backward(output_grads[rank])
            dmp._optim.step()
            dmp._optim.zero_grad()

            indices, offsets = _tbe_input(batches, device)
            reference(indices, offsets).backward(torch.cat(output_grads))

        torch.cuda.synchronize()
        replica_weights = replica.split_embedding_weights()
        replica_grad = cast(torch.Tensor, replica.weights_dev).grad
        assert replica_grad is None
        for replica_weight, reference_weight in zip(
            replica_weights, reference.split_embedding_weights()
        ):
            torch.testing.assert_close(
                replica_weight, reference_weight, rtol=1e-5, atol=1e-6
            )
        # FBGEMM keeps one row-wise state per row, like the RowWise Adagrad sum.
        replica_states = [
            state["sum"].reshape(-1)
            for state in dmp._optim.state.values()
            if isinstance(state, dict) and "sum" in state
        ]
        reference_states = [
            states[0].reshape(-1) for states in reference.split_optimizer_states()
        ]
        torch.testing.assert_close(
            torch.cat(replica_states), torch.cat(reference_states), rtol=1e-5, atol=1e-7
        )

        gathered = [torch.empty_like(replica_weights[0]) for _ in range(world_size)]
        dist.all_gather(gathered, replica_weights[0].contiguous(), group=ctx.pg)
        assert torch.equal(gathered[0], gathered[1])


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.device_count() >= 2,
    "needs two GPUs",
)
@unittest.skipIf(
    not hasattr(SplitTableBatchedEmbeddingBagsCodegen, "enable_none_fp32_gradients"),
    "needs an fbgemm_gpu with OptimType.NONE training support",
)
class ReplicaGradientSyncGPUTest(MultiProcessTestBase):
    def test_matches_fused_rowwise_adagrad_on_both_batches(self) -> None:
        self._run_multi_process_test(
            callable=_run_matches_fused_rowwise_adagrad, world_size=2
        )
