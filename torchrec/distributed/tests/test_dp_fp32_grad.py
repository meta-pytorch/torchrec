#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import cast, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import PoolingMode
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    DenseTableBatchedEmbeddingBagsCodegen,
)
from pyre_extensions import none_throws
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.batched_embedding_kernel import BatchedDenseEmbeddingBag
from torchrec.distributed.dp_fp32_grad import DpFp32GradDenseLookup
from torchrec.distributed.embedding_lookup import GroupedPooledEmbeddingsLookup
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionSharder,
    ShardedEmbeddingBagCollection,
)
from torchrec.distributed.fused_params import FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.sharding.dp_sharding import DpPooledEmbeddingSharding
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    data_parallel,
    table_wise,
)
from torchrec.distributed.test_utils.process_runner import (
    run_local_multi_process_func,
    SingleProcessContext,
)
from torchrec.distributed.types import ModuleSharder, ShardingEnv, ShardingPlan
from torchrec.modules.embedding_configs import DataType, EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

ROWS, DIM, BATCH = 32, 8, 4


def _features(rank: int, keys: Tuple[str, ...] = ("f0",)) -> KeyedJaggedTensor:
    gen = torch.Generator().manual_seed(rank)
    lengths = torch.randint(0, 4, (len(keys) * BATCH,), generator=gen)
    values = torch.randint(0, ROWS, (int(lengths.sum()),), generator=gen)
    return KeyedJaggedTensor.from_lengths_sync(
        keys=list(keys), values=values, lengths=lengths
    )


class DpFp32GradDenseLookupTest(unittest.TestCase):
    def test_grad_matches_dense_autograd(self) -> None:
        emb = DenseTableBatchedEmbeddingBagsCodegen(
            [(ROWS, DIM)],
            pooling_mode=PoolingMode.SUM,
            use_cpu=True,
            weights_precision=SparseType.FP32,
        )
        kjt = _features(0)
        indices, offsets = kjt.values(), kjt.offsets()
        grad_out = torch.randn(BATCH, DIM)

        expected = emb(indices, offsets)
        expected.backward(grad_out)
        expected_grad = none_throws(emb.weights.grad).clone()
        emb.weights.grad = None

        out = DpFp32GradDenseLookup.apply(
            emb.weights, indices, offsets, None, emb, None
        )
        out.backward(grad_out)

        torch.testing.assert_close(out, expected.detach())
        self.assertEqual(none_throws(emb.weights.grad).dtype, torch.float32)
        torch.testing.assert_close(emb.weights.grad, expected_grad)


class _Wrapper(nn.Module):
    def __init__(self, ebc: EmbeddingBagCollection) -> None:
        super().__init__()
        self.ebc = ebc

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        return self.ebc(features).values()


def _train_step(
    ctx: SingleProcessContext, rank: int, world_size: int, data_type: DataType
) -> List[str]:
    """One forward/backward of a DATA_PARALLEL table next to a TABLE_WISE one, with
    `FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD` in the sharder's fused params."""
    failures: List[str] = []
    keys = ("f0", "f1")
    tables = [
        EmbeddingBagConfig(
            name=f"t{i}",
            embedding_dim=DIM,
            num_embeddings=ROWS,
            feature_names=[key],
            data_type=data_type,
        )
        for i, key in enumerate(keys)
    ]
    sharder = cast(
        ModuleSharder[nn.Module],
        EmbeddingBagCollectionSharder(
            fused_params={
                FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD: True,
                "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                "learning_rate": 0.01,
            }
        ),
    )
    model = _Wrapper(EmbeddingBagCollection(tables, device=torch.device("meta")))
    plan = construct_module_sharding_plan(
        model.ebc,
        per_param_sharding={"t0": data_parallel(), "t1": table_wise(rank=0)},
        local_size=world_size,
        world_size=world_size,
        device_type=ctx.device.type,
        sharder=sharder,
    )
    # The TABLE_WISE table runs on the fused kernel, which fails on unknown fused params.
    sharded = DistributedModelParallel(
        model,
        env=ShardingEnv.from_process_group(none_throws(ctx.pg)),
        device=ctx.device,
        plan=ShardingPlan({"ebc": plan}),
        sharders=[sharder],
    )
    ebc = sharded.module.ebc
    assert isinstance(ebc, ShardedEmbeddingBagCollection)
    dp_index = next(
        i
        for i, sharding in enumerate(ebc._embedding_shardings)
        if isinstance(sharding, DpPooledEmbeddingSharding)
    )
    lookup = ebc._lookups[dp_index]
    # FP32 weights already get an FP32 gradient, so they keep the DDP path.
    fp32_grad_path = data_type != DataType.FP32
    if isinstance(lookup, DistributedDataParallel) == fp32_grad_path:
        failures.append(
            f"{data_type} DATA_PARALLEL lookup: DDP wrapped = {not fp32_grad_path} expected"
        )
        return failures
    if isinstance(lookup, DistributedDataParallel):
        lookup = lookup.module
    assert isinstance(lookup, GroupedPooledEmbeddingsLookup)

    sharded(_features(rank, keys).to(ctx.device)).sum().backward()

    kernel = lookup._emb_modules[0]
    assert isinstance(kernel, BatchedDenseEmbeddingBag)
    grad = kernel.emb_module.weights.grad
    if grad is None or grad.dtype != torch.float32:
        failures.append(f"expected an FP32 gradient, got {grad}")
        return failures
    # SUM pooling with loss = sum(outputs): row r's local gradient is how often rank
    # r's batch looked it up, so the averaged gradient is the mean count over ranks.
    counts = torch.zeros(ROWS, dtype=torch.float32)
    for r in range(world_size):
        f0 = _features(r, keys)["f0"].values()
        counts += torch.bincount(f0, minlength=ROWS).float()
    expected = (counts / world_size).unsqueeze(1).expand(ROWS, DIM).reshape(-1)
    if not torch.equal(grad.cpu(), expected):
        failures.append(f"rank {rank}: averaged gradient does not match")
    gathered = [torch.empty_like(grad) for _ in range(world_size)]
    dist.all_gather(gathered, grad, group=ctx.pg)
    if not all(torch.equal(g, grad) for g in gathered):
        failures.append(f"rank {rank}: gradients differ across ranks")
    return failures


class DpFp32GradDataParallelTest(unittest.TestCase):
    def _run(self, backend: str, data_type: DataType) -> None:
        results = run_local_multi_process_func(
            _train_step, world_size=2, backend=backend, data_type=data_type
        )
        for rank, failures in enumerate(results):
            self.assertEqual(failures, [], f"rank {rank}")

    def test_fp32_table_cpu(self) -> None:
        self._run(backend="gloo", data_type=DataType.FP32)

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_fp16_table_gpu(self) -> None:
        self._run(backend="nccl", data_type=DataType.FP16)
