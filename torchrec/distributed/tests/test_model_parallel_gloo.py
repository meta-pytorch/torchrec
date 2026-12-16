#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from typing import cast

import torch
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.planner import ParameterConstraints
from torchrec.distributed.test_utils.test_model_parallel import (
    GRID_4_RANK_MIN_PARTITIONS,
    GRID_8_RANK_MIN_PARTITIONS,
    grid_shard_constraints,
    ModelParallelTestBase,
)
from torchrec.distributed.test_utils.test_model_parallel_base import (
    ModelParallelSparseOnlyBase,
    ModelParallelStateDictTestBase,
)
from torchrec.distributed.test_utils.test_sharding import (
    create_test_sharder,
    SharderType,
)
from torchrec.distributed.types import ModuleSharder, ShardingType

_cpu_only = unittest.skipIf(
    torch.cuda.is_available(),
    "CPU-only tests; run with CUDA_VISIBLE_DEVICES=''",
)


@_cpu_only
class ModelParallelTestGloo(ModelParallelTestBase):
    backend = "gloo"
    num_hosts = 2

    def _test_cpu_sharding(
        self,
        sharding_type: ShardingType,
        world_size: int = 2,
        local_size: int | None = None,
        constraints: dict[str, ParameterConstraints] | None = None,
        use_offsets: bool = False,
        index_dtype: torch.dtype = torch.int64,
    ) -> None:
        self._test_sharding(
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    create_test_sharder(
                        SharderType.EMBEDDING_BAG_COLLECTION.value,
                        sharding_type.value,
                        EmbeddingComputeKernel.FUSED.value,
                    ),
                ),
            ],
            backend=self.backend,
            world_size=world_size,
            local_size=local_size,
            constraints=constraints,
            use_offsets=use_offsets,
            indices_dtype=index_dtype,
            offsets_dtype=index_dtype,
            lengths_dtype=index_dtype,
        )

    def test_sharding_rw(self) -> None:
        self._test_cpu_sharding(ShardingType.ROW_WISE)

    def test_sharding_twrw(self) -> None:
        self._test_cpu_sharding(
            ShardingType.TABLE_ROW_WISE, world_size=2 * self.num_hosts, local_size=2
        )

    def test_sharding_grid(self) -> None:
        self._test_cpu_sharding(
            ShardingType.GRID_SHARD,
            world_size=4,
            local_size=2,
            constraints=grid_shard_constraints(GRID_4_RANK_MIN_PARTITIONS),
        )

    def test_sharding_grid_8gpu(self) -> None:
        self._test_cpu_sharding(
            ShardingType.GRID_SHARD,
            world_size=8,
            local_size=2,
            constraints=grid_shard_constraints(GRID_8_RANK_MIN_PARTITIONS),
        )

    def test_sharding_diff_table_index_type(self) -> None:
        for index_dtype in (torch.int32, torch.int64):
            for use_offsets in (False, True):
                with self.subTest(index_dtype=index_dtype, use_offsets=use_offsets):
                    self._test_cpu_sharding(
                        ShardingType.ROW_WISE,
                        use_offsets=use_offsets,
                        index_dtype=index_dtype,
                    )


del ModelParallelTestBase


@_cpu_only
class ModelParallelStateDictTestGloo(ModelParallelStateDictTestBase):
    backend = "gloo"


@_cpu_only
class ModelParallelSparseOnlyTestGloo(ModelParallelSparseOnlyBase):
    backend = "gloo"


del ModelParallelSparseOnlyBase
del ModelParallelStateDictTestBase
