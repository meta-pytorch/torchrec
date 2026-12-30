#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from typing import cast

import torch
import torch.distributed as dist
from torch import nn
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.model_parallel import _sync_tensors_by_dtype, DMPCollection
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    table_wise,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import ShardingPlan
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)

_EBC_TABLES = ("table_0", "table_1")
_EC_TABLE = "ec_table"


class _Model(nn.Module):
    """An EBC whose two tables share one fused TBE, and an EC with one table."""

    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=8,
                    num_embeddings=16 + 8 * i,
                    feature_names=[f"f{i}"],
                )
                for i, name in enumerate(_EBC_TABLES)
            ],
            device=torch.device("meta"),
        )
        self.ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name=_EC_TABLE,
                    embedding_dim=8,
                    num_embeddings=16,
                    feature_names=["ec_f"],
                )
            ],
            device=torch.device("meta"),
        )


def _replicated_dmp(ctx: MultiProcessContext, world_size: int) -> DMPCollection:
    """`_Model` sharded on a one-rank sharding group: every rank holds a full
    replica of every table."""
    assert ctx.pg is not None
    model = _Model()
    plan = ShardingPlan(
        {
            name: construct_module_sharding_plan(
                module,
                {
                    table: table_wise(
                        rank=0, compute_kernel=EmbeddingComputeKernel.FUSED.value
                    )
                    for table in tables
                },
                local_size=1,
                world_size=1,
                device_type="cuda",
            )
            for name, module, tables in (
                ("ebc", model.ebc, _EBC_TABLES),
                ("ec", model.ec, (_EC_TABLE,)),
            )
        }
    )
    return DMPCollection(
        module=model,
        device=ctx.device,
        plan=plan,
        world_size=world_size,
        sharding_group_size=1,
        global_pg=ctx.pg,
        init_data_parallel=False,
    )


def _test_flat_sync_matches_per_table_sync(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        dmp = _replicated_dmp(ctx, world_size)
        per_table = [
            t
            for c in dmp._ctxs
            for by_dtype in _sync_tensors_by_dtype(c.modules_to_sync)
            for tensors in by_dtype.values()
            for t in tensors
        ]
        # One flat buffer per TBE: the EBC's two tables share one, the EC has one.
        num_flat = dmp.set_flat_sync(True)
        num_per_table = dmp.set_flat_sync(False)
        assert (num_flat, num_per_table) == (2, 3), (num_flat, num_per_table)

        gen = torch.Generator(device=ctx.device).manual_seed(rank)
        initial = [
            torch.rand(t.shape, generator=gen, device=t.device).to(t.dtype)
            for t in per_table
        ]

        def _sync(flat: bool) -> list[torch.Tensor]:
            for t, x in zip(per_table, initial):
                t.copy_(x)
            dmp.set_flat_sync(flat)
            dmp.sync()
            torch.cuda.synchronize()
            return [t.clone() for t in per_table]

        by_table = _sync(False)
        by_flat = _sync(True)

        for i, (x, a, b) in enumerate(zip(initial, by_table, by_flat)):
            gathered = [torch.empty_like(x) for _ in range(world_size)]
            dist.all_gather(gathered, x, group=ctx.pg)
            expected = torch.stack(gathered).mean(dim=0)
            torch.testing.assert_close(a, expected, msg=f"tensor {i}: per-table sync")
            # With two replicas the average does not depend on summation order.
            assert torch.equal(a, b), f"tensor {i}: flat sync differs from per-table"


def _test_flat_sync_with_a_sync_group(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        dmp = _replicated_dmp(ctx, world_size)
        sharded_ec_type = type(cast(nn.Module, dmp.module).get_submodule("ec"))
        # In either order the EC's kernel forms the group and every sync
        # all-reduces flat buffers: one for the EBC's two tables, one for the EC.
        assert dmp.set_sync_groups({"ec": sharded_ec_type}) == {"ec": 1}
        assert dmp.set_flat_sync(True) == 2
        assert dmp.set_sync_groups({"ec": sharded_ec_type}) == {"ec": 1}
        assert dmp.set_flat_sync(True) == 2

        state = dmp.state_dict()
        ebc_shards = [
            state[f"ebc.embedding_bags.{table}.weight"].to_local().local_shards()[0]
            for table in _EBC_TABLES
        ]
        ec_shard = (
            state[f"ec.embeddings.{_EC_TABLE}.weight"].to_local().local_shards()[0]
        )
        shards = [*ebc_shards, ec_shard]
        expected = sum(range(world_size)) / world_size

        for shard in shards:
            shard.fill_(float(rank))
        dmp.sync(exclude_group="ec")
        torch.cuda.synchronize()
        for shard in ebc_shards:
            assert torch.all(shard == expected), f"ebc: {shard}"
        assert torch.all(ec_shard == rank), f"ec synced without it: {ec_shard}"

        dmp.sync(group="ec")
        torch.cuda.synchronize()
        assert torch.all(ec_shard == expected), f"ec: {ec_shard}"

        # sync() with neither argument still syncs every table.
        for shard in shards:
            shard.fill_(float(rank))
        dmp.sync()
        torch.cuda.synchronize()
        for shard in shards:
            assert torch.all(shard == expected), f"after sync(): {shard}"


class DMPCollectionFlatSyncGPUTest(MultiProcessTestBase):
    @unittest.skipIf(torch.cuda.device_count() < 2, "Requires two GPUs")
    def test_flat_sync_matches_per_table_sync(self) -> None:
        self._run_multi_process_test(
            callable=_test_flat_sync_matches_per_table_sync,
            world_size=2,
        )

    @unittest.skipIf(torch.cuda.device_count() < 2, "Requires two GPUs")
    def test_flat_sync_with_a_sync_group(self) -> None:
        self._run_multi_process_test(
            callable=_test_flat_sync_with_a_sync_group,
            world_size=2,
        )
