#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from typing import Dict, List, Optional, Tuple
from unittest import mock

import torch
import torch.nn as nn
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torchrec.distributed.embedding import ShardedEmbeddingCollection
from torchrec.distributed.embedding_sharding import EmbeddingShardingInfo
from torchrec.distributed.embedding_types import (
    DPLookupAwaitable,
    EmbeddingComputeKernel,
    KJTList,
    output_dtensor_for_table,
    ShardedEmbeddingModule,
)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionContext
from torchrec.distributed.model_parallel import DMPCollection
from torchrec.distributed.sharding.rw_sequence_sharding import (
    RwSequenceEmbeddingSharding,
)
from torchrec.distributed.types import (
    Awaitable,
    DMPCollectionContext,
    EmbeddingModuleShardingPlan,
    LazyAwaitable,
    NoWait,
    ParameterSharding,
    ShardingEnv,
    ShardingEnv2D,
    ShardingPlan,
    ShardingStrategy,
    ShardingType,
    ShardMetadata,
)
from torchrec.modules.embedding_configs import EmbeddingConfig, EmbeddingTableConfig

Out = Dict[str, torch.Tensor]
CompIn = KJTList
DistOut = List[torch.Tensor]
ShrdCtx = EmbeddingBagCollectionContext


class FakeShardedEmbeddingModule(ShardedEmbeddingModule[CompIn, DistOut, Out, ShrdCtx]):
    def __init__(self) -> None:
        # pyrefly: ignore[missing-attribute]
        super().__init__()
        self._lookups = [
            torch.nn.Module(),
            torch.nn.Module(),
        ]

    #  return value of `None`.
    # pyrefly: ignore[bad-return]
    def create_context(self) -> ShrdCtx:
        pass

    def input_dist(
        self,
        ctx: ShrdCtx,
        *input,
        **kwargs,
        #  return value of `None`.
        # pyrefly: ignore[bad-return]
    ) -> Awaitable[Awaitable[CompIn]]:
        pass

    # pyrefly: ignore[bad-return]
    def compute(self, ctx: ShrdCtx, dist_input: CompIn) -> DistOut:
        pass

    #  return value of `None`.
    # pyrefly: ignore[bad-return]
    def output_dist(self, ctx: ShrdCtx, output: DistOut) -> LazyAwaitable[Out]:
        pass


class TestShardedEmbeddingModule(unittest.TestCase):
    def test_train_mode(self) -> None:
        embedding_module = FakeShardedEmbeddingModule()
        for mode in [True, False]:
            with self.subTest(mode=mode):
                embedding_module.train(mode)
                self.assertEqual(embedding_module.training, mode)
                for lookup in embedding_module._lookups:
                    self.assertEqual(lookup.training, mode)


class DPLookupAwaitableTest(unittest.TestCase):
    def test_lookup_is_deferred_and_started_once(self) -> None:
        calls = 0

        def lookup() -> Awaitable[int]:
            nonlocal calls
            calls += 1
            return NoWait(1)

        awaitable = DPLookupAwaitable(lookup)

        self.assertEqual(calls, 0)
        self.assertEqual(awaitable.wait(), 1)
        self.assertEqual(awaitable.wait(), 1)
        self.assertEqual(calls, 1)


def _fake_sharding_env_2d(world_size: int, rank: int) -> ShardingEnv2D:
    # ShardingEnv2D without process groups; only attributes are read by the
    # code under test (isinstance check, sharding_pg identity, device_mesh)
    env = ShardingEnv2D.__new__(ShardingEnv2D)
    env.world_size = world_size
    env.global_world_size = world_size
    env.rank = rank
    env.global_rank = rank
    # pyrefly: ignore[bad-assignment]
    env.process_group = mock.sentinel.global_pg
    # pyrefly: ignore[bad-assignment]
    env.sharding_pg = mock.sentinel.sharding_pg
    # pyrefly: ignore[bad-assignment]
    env.replica_pg = mock.sentinel.replica_pg
    # pyrefly: ignore[bad-assignment]
    env.device_mesh = None
    env.node_group_size = None
    env.output_dtensor = True
    env.use_inter_host_allreduce = False
    env.sharding_strategy = ShardingStrategy.DEFAULT
    return env


_KV: str = EmbeddingComputeKernel.KEY_VALUE.value
_RW: str = ShardingType.ROW_WISE.value
_NON_RW_SHARDING_TYPES: Tuple[str, ...] = (
    ShardingType.TABLE_WISE.value,
    ShardingType.COLUMN_WISE.value,
    ShardingType.TABLE_ROW_WISE.value,
    ShardingType.TABLE_COLUMN_WISE.value,
    ShardingType.GRID_SHARD.value,
)


class TestOutputDTensorForTable(unittest.TestCase):
    def test_explicit_cases(self) -> None:
        # (output_dtensor, is_2d, kernel, sharding_type, expected); None = raises
        cases: List[Tuple[bool, bool, str, str, Optional[bool]]] = [
            # output_dtensor off: always ShardedTensor, never raises
            (False, False, _KV, _RW, False),
            (False, False, _KV, ShardingType.TABLE_WISE.value, False),
            (False, True, _KV, ShardingType.COLUMN_WISE.value, False),
            (False, False, EmbeddingComputeKernel.FUSED.value, _RW, False),
            # non KEY_VALUE kernels keep DTensor (virtual tables are rejected
            # separately by ShardedEmbeddingCollection)
            (True, True, EmbeddingComputeKernel.FUSED.value, _RW, True),
            (True, False, EmbeddingComputeKernel.FUSED.value, _RW, True),
            (
                True,
                True,
                EmbeddingComputeKernel.DENSE.value,
                ShardingType.TABLE_WISE.value,
                True,
            ),
            (
                True,
                True,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                ShardingType.GRID_SHARD.value,
                True,
            ),
            (True, True, EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value, _RW, True),
            (True, True, EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value, _RW, True),
            # the only fallback: row_wise KEY_VALUE under 2D
            (True, True, _KV, _RW, False),
            # row_wise KEY_VALUE with 1D output_dtensor still fails
            (True, False, _KV, _RW, None),
        ] + [(True, True, _KV, st, None) for st in _NON_RW_SHARDING_TYPES]
        for output_dtensor, is_2d, kernel, sharding_type, expected in cases:
            for kernel_arg, sharding_arg in (
                (kernel, sharding_type),
                (EmbeddingComputeKernel(kernel), ShardingType(sharding_type)),
            ):
                with self.subTest(
                    output_dtensor=output_dtensor,
                    is_2d=is_2d,
                    kernel=kernel_arg,
                    sharding_type=sharding_arg,
                ):
                    if expected is None:
                        with self.assertRaisesRegex(
                            ValueError,
                            f"KEY_VALUE table t with {sharding_type} sharding",
                        ):
                            output_dtensor_for_table(
                                output_dtensor, is_2d, kernel_arg, sharding_arg, "t"
                            )
                    else:
                        self.assertEqual(
                            output_dtensor_for_table(
                                output_dtensor, is_2d, kernel_arg, sharding_arg, "t"
                            ),
                            expected,
                        )


class TestRwShardingDTensorMetadata(unittest.TestCase):
    def _sharding_info(self, name: str, compute_kernel: str) -> EmbeddingShardingInfo:
        num_embeddings, dim, world_size = 8, 4, 2
        rows = num_embeddings // world_size
        shards = [
            ShardMetadata(
                shard_offsets=[rank * rows, 0],
                shard_sizes=[rows, dim],
                placement=f"rank:{rank}/cpu",
            )
            for rank in range(world_size)
        ]
        return EmbeddingShardingInfo(
            embedding_config=EmbeddingTableConfig(
                name=name,
                num_embeddings=num_embeddings,
                embedding_dim=dim,
                feature_names=[f"{name}_feature"],
                embedding_names=[f"{name}_feature"],
            ),
            param_sharding=ParameterSharding(
                sharding_type=_RW,
                compute_kernel=compute_kernel,
                ranks=list(range(world_size)),
                sharding_spec=EnumerableShardingSpec(shards),
            ),
            param=torch.empty(num_embeddings, dim),
        )

    def _tables(self, env: ShardingEnv) -> Dict[str, object]:
        sharding = RwSequenceEmbeddingSharding(
            sharding_infos=[
                self._sharding_info("kv", _KV),
                self._sharding_info("fused", EmbeddingComputeKernel.FUSED.value),
            ],
            env=env,
            device=torch.device("cpu"),
        )
        return {
            table.name: table
            for config in sharding._grouped_embedding_configs
            for table in config.embedding_tables
        }

    def test_2d_key_value_table_has_no_dtensor_metadata(self) -> None:
        tables = self._tables(_fake_sharding_env_2d(world_size=2, rank=0))
        # pyrefly: ignore[missing-attribute]
        self.assertIsNone(tables["kv"].dtensor_metadata)
        # pyrefly: ignore[missing-attribute]
        self.assertIsNotNone(tables["kv"].global_metadata)
        # pyrefly: ignore[missing-attribute]
        self.assertIsNotNone(tables["fused"].dtensor_metadata)

    def test_1d_without_output_dtensor_unchanged(self) -> None:
        tables = self._tables(ShardingEnv(world_size=2, rank=0))
        # pyrefly: ignore[missing-attribute]
        self.assertIsNone(tables["kv"].dtensor_metadata)
        # pyrefly: ignore[missing-attribute]
        self.assertIsNone(tables["fused"].dtensor_metadata)

    def test_1d_output_dtensor_key_value_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "KEY_VALUE table kv with row_wise"):
            self._tables(ShardingEnv(world_size=2, rank=0, output_dtensor=True))


class TestShardedEmbeddingCollectionKeyValueDTensor(unittest.TestCase):
    def _bare_sec(
        self, sharding_type: str, compute_kernel: str, env: ShardingEnv
    ) -> ShardedEmbeddingCollection:
        # bypass __init__ (needs lookups/process groups) and exercise only the
        # per-table DTensor decision in _initialize_torch_state
        sec = ShardedEmbeddingCollection.__new__(ShardedEmbeddingCollection)
        nn.Module.__init__(sec)
        config = EmbeddingConfig(
            name="t", num_embeddings=8, embedding_dim=4, feature_names=["f"]
        )
        sec._embedding_configs = [config]
        sec._table_names = [config.name]
        sec._table_name_to_config = {config.name: config}
        sec.module_sharding_plan = EmbeddingModuleShardingPlan(
            {
                config.name: ParameterSharding(
                    sharding_type=sharding_type,
                    compute_kernel=compute_kernel,
                    ranks=[0],
                )
            }
        )
        sec._sharding_type_to_sharding = {}
        sec._lookups = []
        sec._env = env
        sec._output_dtensor = env.output_dtensor
        # skip reset_parameters at the end of _initialize_torch_state
        sec._device = torch.device("meta")
        return sec

    def test_non_row_wise_key_value_raises_under_2d(self) -> None:
        for sharding_type in _NON_RW_SHARDING_TYPES:
            with self.subTest(sharding_type=sharding_type):
                sec = self._bare_sec(sharding_type, _KV, _fake_sharding_env_2d(1, 0))
                with self.assertRaisesRegex(
                    ValueError, f"KEY_VALUE table t with {sharding_type} sharding"
                ):
                    sec._initialize_torch_state()

    def test_row_wise_key_value_raises_under_1d_output_dtensor(self) -> None:
        sec = self._bare_sec(
            _RW, _KV, ShardingEnv(world_size=1, rank=0, output_dtensor=True)
        )
        with self.assertRaisesRegex(ValueError, "KEY_VALUE table t with row_wise"):
            sec._initialize_torch_state()

    def test_row_wise_key_value_uses_sharded_tensor_under_2d(self) -> None:
        env = _fake_sharding_env_2d(1, 0)
        sec = self._bare_sec(_RW, _KV, env)
        with mock.patch.object(
            ShardedTensor, "_init_from_local_shards", return_value=mock.sentinel.st
        ) as init_st, self.assertLogs(level="WARNING") as logs:
            sec._initialize_torch_state()
        init_st.assert_called_once()
        self.assertIs(init_st.call_args.kwargs["process_group"], env.sharding_pg)
        self.assertIs(sec._model_parallel_name_to_sharded_tensor["t"], mock.sentinel.st)
        self.assertNotIn("t", sec._model_parallel_name_to_dtensor)
        self.assertTrue(any("excluded_from_sync" in line for line in logs.output))

    def test_virtual_tables_still_assert_under_2d(self) -> None:
        for kernel in (
            EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
            EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
        ):
            with self.subTest(kernel=kernel):
                sec = self._bare_sec(_RW, kernel, _fake_sharding_env_2d(1, 0))
                with self.assertRaises(AssertionError):
                    sec._initialize_torch_state()

    def test_fused_table_keeps_dtensor_under_2d(self) -> None:
        sec = self._bare_sec(
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            _fake_sharding_env_2d(1, 0),
        )
        with mock.patch(
            "torchrec.distributed.embedding."
            "create_global_tensor_shape_stride_from_metadata",
            return_value=((8, 4), (4, 1)),
        ), mock.patch(
            "torchrec.distributed.embedding.DTensor.from_local",
            return_value=mock.sentinel.dtensor,
        ):
            sec._initialize_torch_state()
        self.assertIs(sec._model_parallel_name_to_dtensor["t"], mock.sentinel.dtensor)
        self.assertNotIn("t", sec._model_parallel_name_to_sharded_tensor)


class TestDMPCollectionKeyValueSyncValidation(unittest.TestCase):
    def _ctx(
        self, compute_kernel: str, sharding_group_size: int, excluded: bool
    ) -> DMPCollectionContext:
        return DMPCollectionContext(
            module=nn.Module,
            plan=ShardingPlan(
                {
                    "ec": EmbeddingModuleShardingPlan(
                        {
                            "t": ParameterSharding(
                                sharding_type=_RW,
                                compute_kernel=compute_kernel,
                                ranks=[0],
                            )
                        }
                    )
                }
            ),
            sharding_group_size=sharding_group_size,
            excluded_from_sync=excluded,
        )

    def test_key_value_in_synced_context_with_replicas_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"KEY_VALUE tables \['ec.t'\]"):
            DMPCollection._validate_key_value_tables_excluded_from_sync(
                [self._ctx(_KV, sharding_group_size=2, excluded=False)], world_size=4
            )

    def test_allowed_contexts(self) -> None:
        for ctx in (
            # KEY_VALUE context excluded from sync
            self._ctx(_KV, sharding_group_size=2, excluded=True),
            # single replica
            self._ctx(_KV, sharding_group_size=4, excluded=False),
            # no KEY_VALUE table
            self._ctx(
                EmbeddingComputeKernel.FUSED.value,
                sharding_group_size=2,
                excluded=False,
            ),
        ):
            with self.subTest(ctx=ctx):
                DMPCollection._validate_key_value_tables_excluded_from_sync(
                    [ctx], world_size=4
                )
