#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import inspect
import unittest
from typing import cast, Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.tbe.ssd import SSDTableBatchedEmbeddingBags
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._tensor import DTensor
from torch.distributed._tensor.placement_types import Replicate, Shard
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.model_parallel import DMPCollection
from torchrec.distributed.planner import (
    EmbeddingShardingPlanner,
    ParameterConstraints,
    Topology,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import (
    Awaitable,
    DMPCollectionConfig,
    ModuleSharder,
    ShardingPlan,
    ShardingType,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor
from torchrec.test_utils import skip_if_asan_class

NUM_EMBEDDINGS = 64
EMBEDDING_DIM = 16
BATCH_SIZE = 4
KV_TABLE = "kv_table"
FUSED_TABLE = "fused_table"
EBC_TABLE = "ebc_table"
EC_FEATURES: List[str] = [f"{KV_TABLE}_feature", f"{FUSED_TABLE}_feature"]
EBC_FEATURES: List[str] = [f"{EBC_TABLE}_feature"]
FUSED_PARAMS: Dict[str, object] = {
    "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
    "learning_rate": 0.1,
}


class _SparseArch(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=EBC_TABLE,
                    num_embeddings=NUM_EMBEDDINGS,
                    embedding_dim=EMBEDDING_DIM,
                    feature_names=EBC_FEATURES,
                )
            ],
            device=device,
        )
        self.ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name=name,
                    num_embeddings=NUM_EMBEDDINGS,
                    embedding_dim=EMBEDDING_DIM,
                    feature_names=[feature],
                )
                for name, feature in zip([KV_TABLE, FUSED_TABLE], EC_FEATURES)
            ],
            device=device,
        )

    def forward(
        self, ebc_features: KeyedJaggedTensor, ec_features: KeyedJaggedTensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled = self.ebc(ebc_features).values()
        sequence = self.ec(ec_features)
        if isinstance(sequence, Awaitable):
            sequence = sequence.wait()
        sequence = cast(Dict[str, JaggedTensor], sequence)
        return pooled, torch.cat([sequence[f].values() for f in EC_FEATURES])


def _make_kjt(
    features: List[str], seed: int, device: torch.device
) -> KeyedJaggedTensor:
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, 4, (len(features) * BATCH_SIZE,), generator=g)
    values = torch.randint(0, NUM_EMBEDDINGS, (int(lengths.sum().item()),), generator=g)
    return KeyedJaggedTensor.from_lengths_sync(
        keys=features, values=values.to(device), lengths=lengths.to(device)
    )


def _plan(
    model: nn.Module,
    sharder: ModuleSharder[nn.Module],
    constraints: Dict[str, ParameterConstraints],
    sharding_group_size: int,
    ctx: MultiProcessContext,
) -> ShardingPlan:
    planner = EmbeddingShardingPlanner(
        topology=Topology(
            world_size=sharding_group_size,
            compute_device=ctx.device.type,
            local_world_size=sharding_group_size,
        ),
        constraints=constraints,
    )
    return planner.collective_plan(model, [sharder], ctx.pg)


def _test_kv_table_under_2d(
    rank: int,
    world_size: int,
    sharding_group_size: int,
    excluded_from_sync: bool,
    backend: str,
) -> None:
    with MultiProcessContext(rank, world_size, backend) as ctx:
        assert ctx.pg is not None
        model = _SparseArch(device=torch.device("meta"))
        ebc_sharder = cast(
            ModuleSharder[nn.Module],
            EmbeddingBagCollectionSharder(fused_params=FUSED_PARAMS),
        )
        ec_sharder = cast(
            ModuleSharder[nn.Module],
            EmbeddingCollectionSharder(fused_params=FUSED_PARAMS),
        )
        ebc_plan = _plan(
            model,
            ebc_sharder,
            {
                EBC_TABLE: ParameterConstraints(
                    sharding_types=[ShardingType.ROW_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                )
            },
            sharding_group_size,
            ctx,
        )
        ec_plan = _plan(
            model,
            ec_sharder,
            {
                KV_TABLE: ParameterConstraints(
                    sharding_types=[ShardingType.ROW_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.KEY_VALUE.value],
                ),
                FUSED_TABLE: ParameterConstraints(
                    sharding_types=[ShardingType.ROW_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                ),
            },
            sharding_group_size,
            ctx,
        )

        def build() -> DMPCollection:
            return DMPCollection(
                module=model,
                device=ctx.device,
                plan=ebc_plan,
                world_size=world_size,
                sharding_group_size=sharding_group_size,
                global_pg=ctx.pg,
                sharders=[ebc_sharder, ec_sharder],
                submodule_configs=[
                    DMPCollectionConfig(
                        module=EmbeddingCollection,
                        plan=ec_plan,
                        sharding_group_size=sharding_group_size,
                        excluded_from_sync=excluded_from_sync,
                    )
                ],
            )

        if not excluded_from_sync:
            # DMPCollection.sync() would not sync the KEY_VALUE table across
            # replicas, so it is rejected before sharding
            try:
                build()
            except ValueError as e:
                assert "excluded_from_sync=True" in str(e), str(e)
            else:
                raise AssertionError("expected ValueError for KEY_VALUE table")
            return

        # A caller that keeps its KEY_VALUE replicas consistent itself sets
        # excluded_from_sync on its EmbeddingCollection
        dmp = build()
        ec_ctx = dmp._submodule_ctxs[0]
        sharding_pg = ec_ctx.sharding_pg

        state_dict = dmp.state_dict()
        kv_weight = state_dict[f"ec.embeddings.{KV_TABLE}.weight"]
        assert isinstance(kv_weight, ShardedTensor), type(kv_weight)
        assert kv_weight._process_group is sharding_pg
        assert sorted(
            # pyrefly: ignore[missing-attribute]
            s.placement.rank()
            for s in kv_weight.metadata().shards_metadata
        ) == sorted(dist.get_process_group_ranks(sharding_pg))
        assert list(kv_weight.size()) == [NUM_EMBEDDINGS, EMBEDDING_DIM]

        fused_weight = state_dict[f"ec.embeddings.{FUSED_TABLE}.weight"]
        assert isinstance(fused_weight, DTensor), type(fused_weight)
        assert fused_weight.placements == (Replicate(), Shard(0))

        optim_state = dmp.fused_optimizer.state_dict()["state"]
        kv_momentum = optim_state[f"ec.embeddings.{KV_TABLE}.weight"][
            f"{KV_TABLE}.momentum1"
        ]
        assert isinstance(kv_momentum, ShardedTensor), type(kv_momentum)
        assert kv_momentum._process_group is sharding_pg
        fused_momentum = optim_state[f"ec.embeddings.{FUSED_TABLE}.weight"][
            f"{FUSED_TABLE}.momentum1"
        ]
        assert isinstance(fused_momentum, DTensor), type(fused_momentum)

        # smoke forward/backward/sync with different inputs on every rank; this
        # does not check replica consistency, which is the caller's job when
        # excluded_from_sync is set
        seed = dist.get_rank(ctx.pg)
        ebc_kjt = _make_kjt(EBC_FEATURES, seed, ctx.device)
        ec_kjt = _make_kjt(EC_FEATURES, seed + 1000, ctx.device)
        for _ in range(2):
            pooled, sequence = dmp(ebc_kjt, ec_kjt)
            (pooled.sum() + sequence.sum()).backward()
            dmp.sync()


@skip_if_asan_class
class TestKeyValueTable2DParallel(MultiProcessTestBase):
    """
    Row-wise KEY_VALUE tables of an EmbeddingCollection under DMPCollection use
    ShardedTensor over the sharding group while other tables keep DTensor; the
    context must be excluded from DMPCollection.sync().
    """

    def _skip_if_ssd_tbe_device_unsupported(self) -> None:
        parameters = inspect.signature(SSDTableBatchedEmbeddingBags.__init__).parameters
        if "device" not in parameters:
            self.skipTest("Installed FBGEMM SSD TBE does not accept device=")

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_kv_table_2_replicas_sharding_group_1(self) -> None:
        self._skip_if_ssd_tbe_device_unsupported()
        self._run_multi_process_test(
            callable=_test_kv_table_under_2d,
            world_size=2,
            sharding_group_size=1,
            excluded_from_sync=True,
            backend="nccl",
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 4,
        "Not enough GPUs, this test requires at least four GPUs",
    )
    def test_kv_table_2_replicas_sharding_group_2(self) -> None:
        self._skip_if_ssd_tbe_device_unsupported()
        self._run_multi_process_test(
            callable=_test_kv_table_under_2d,
            world_size=4,
            sharding_group_size=2,
            excluded_from_sync=True,
            backend="nccl",
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_kv_table_rejected_when_synced(self) -> None:
        self._run_multi_process_test(
            callable=_test_kv_table_under_2d,
            world_size=2,
            sharding_group_size=1,
            excluded_from_sync=False,
            backend="nccl",
        )
