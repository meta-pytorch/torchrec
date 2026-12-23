#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import io
import os
import random
import unittest
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import hypothesis.strategies as st
import torch
import torch.distributed as dist
from fbgemm_gpu.split_embedding_configs import EmbOptimType

try:
    from fbgemm_gpu.tbe.ssd import BackendType, EnrichmentPolicy, EnrichmentType
except ImportError:
    # Track via _log_api_usage_once so we can quantify the callers still on
    # a pre-D103282820 fbgemm_gpu and remove this fallback once those base
    # layers roll forward.
    torch._C._log_api_usage_once(
        "torchrec.distributed.tests.test_embedding_sharding.import_failure.tbe_ssd_enrichment_types"
    )
    # Fallback for fbgemm_gpu < D103282820 (BackendType, EnrichmentPolicy,
    # EnrichmentType moved from split_table_batched_embeddings_ops_common
    # to tbe/ssd).
    from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
        BackendType,
        EnrichmentPolicy,
        EnrichmentType,
    )
from hypothesis import example, given, settings
from torchrec.distributed.batched_embedding_kernel import (
    _get_sharded_local_buckets_for_zero_collision,
    ZeroCollisionKeyValueEmbedding,
)
from torchrec.distributed.embedding import (
    EmbeddingCollectionAwaitable,
    EmbeddingCollectionContext,
)
from torchrec.distributed.embedding_lookup import (
    EmbeddingComputeKernel,
    GroupedEmbeddingsLookup,
    GroupedPooledEmbeddingsLookup,
)
from torchrec.distributed.embedding_sharding import (
    _get_compute_kernel_type,
    _get_grouping_fused_params,
    _get_weighted_avg_cache_load_factor,
    _MaxFeaturesPerTBE,
    _prefetch_and_cached,
    _set_sharding_context_post_a2a,
    group_tables,
    MAX_FEATURES_PER_TBE_ENV,
    MAX_FEATURES_PER_TBE_MARKER_ENV,
)
from torchrec.distributed.embedding_types import (
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionSharder,
    ShardedEmbeddingBagCollection,
)
from torchrec.distributed.sharding.sequence_sharding import SequenceShardingContext
from torchrec.distributed.sharding_plan import (
    column_wise,
    construct_module_sharding_plan,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import (
    ShardedTensor,
    ShardedTensorMetadata,
    ShardingEnv,
    ShardMetadata,
)
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingBagConfig,
    NoEvictionPolicy,
    PoolingType,
)
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim.keyed import KeyedOptimizer
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.test_utils import init_process_group_single_rank

WORLD_SIZE = 2


class TestGetWeightedAverageCacheLoadFactor(unittest.TestCase):
    def test_get_avg_cache_load_factor_hbm(self) -> None:
        cache_load_factors = [random.random() for _ in range(5)]
        embedding_tables: List[ShardedEmbeddingTable] = [
            ShardedEmbeddingTable(
                num_embeddings=1000,
                embedding_dim=MagicMock(),
                fused_params={"cache_load_factor": cache_load_factor},
            )
            for cache_load_factor in cache_load_factors
        ]

        weighted_avg_cache_load_factor = _get_weighted_avg_cache_load_factor(
            embedding_tables
        )
        self.assertIsNone(weighted_avg_cache_load_factor)

    def test_get_avg_cache_load_factor(self) -> None:
        cache_load_factors = [random.random() for _ in range(5)]
        embedding_tables: List[ShardedEmbeddingTable] = [
            ShardedEmbeddingTable(
                num_embeddings=1000,
                embedding_dim=MagicMock(),
                compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING,
                fused_params={"cache_load_factor": cache_load_factor},
            )
            for cache_load_factor in cache_load_factors
        ]

        weighted_avg_cache_load_factor = _get_weighted_avg_cache_load_factor(
            embedding_tables
        )
        expected_avg = sum(cache_load_factors) / len(cache_load_factors)
        self.assertIsNotNone(weighted_avg_cache_load_factor)
        self.assertAlmostEqual(weighted_avg_cache_load_factor, expected_avg)

    def test_get_weighted_avg_cache_load_factor(self) -> None:
        hash_sizes = [random.randint(100, 1000) for _ in range(5)]
        cache_load_factors = [random.random() for _ in range(5)]
        embedding_tables: List[ShardedEmbeddingTable] = [
            ShardedEmbeddingTable(
                num_embeddings=hash_size,
                embedding_dim=MagicMock(),
                compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING,
                fused_params={"cache_load_factor": cache_load_factor},
            )
            for cache_load_factor, hash_size in zip(cache_load_factors, hash_sizes)
        ]

        weighted_avg_cache_load_factor = _get_weighted_avg_cache_load_factor(
            embedding_tables
        )
        expected_weighted_avg = sum(
            cache_load_factor * hash_size
            for cache_load_factor, hash_size in zip(cache_load_factors, hash_sizes)
        ) / sum(hash_sizes)

        self.assertIsNotNone(weighted_avg_cache_load_factor)
        self.assertAlmostEqual(weighted_avg_cache_load_factor, expected_weighted_avg)


class TestGetGroupingFusedParams(unittest.TestCase):
    def test_get_grouping_fused_params(self) -> None:
        fused_params_groups = [
            None,
            {},
            {"stochastic_rounding": False},
            {"stochastic_rounding": False, "cache_load_factor": 0.4},
        ]
        grouping_fused_params_groups = [
            _get_grouping_fused_params(fused_params, "table_1")
            for fused_params in fused_params_groups
        ]
        expected_grouping_fused_params_groups = [
            None,
            {},
            {"stochastic_rounding": False},
            {"stochastic_rounding": False},
        ]

        self.assertEqual(
            grouping_fused_params_groups, expected_grouping_fused_params_groups
        )


class TestPerTBECacheLoadFactor(unittest.TestCase):
    @given(
        data_type=st.sampled_from([DataType.FP16, DataType.FP32]),
        has_feature_processor=st.sampled_from([False, True]),
        embedding_dim=st.sampled_from(list(range(160, 320, 40))),
        pooling_type=st.sampled_from(list(PoolingType)),
    )
    @settings(max_examples=10, deadline=10000)
    def test_per_tbe_clf_weighted_average(
        self,
        data_type: DataType,
        has_feature_processor: bool,
        embedding_dim: int,
        pooling_type: PoolingType,
    ) -> None:
        compute_kernels = [
            EmbeddingComputeKernel.FUSED_UVM_CACHING,
            EmbeddingComputeKernel.FUSED_UVM_CACHING,
            EmbeddingComputeKernel.FUSED,
            EmbeddingComputeKernel.FUSED_UVM,
        ]
        fused_params_groups = [
            {"cache_load_factor": 0.5},
            {"cache_load_factor": 0.3},
            {"cache_load_factor": 0.9},  # hbm table, would have no effect
            {"cache_load_factor": 0.4},  # uvm table, would have no effect
        ]
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                data_type=data_type,
                pooling=pooling_type,
                has_feature_processor=has_feature_processor,
                fused_params=fused_params_groups[i],
                compute_kernel=compute_kernels[i],
                embedding_dim=embedding_dim,
                num_embeddings=10000 * (2 * i + 1),  # 10000 and 30000
            )
            for i in range(4)
        ]

        # since we don't have access to _group_tables_per_rank
        tables_per_rank: List[List[ShardedEmbeddingTable]] = [tables]

        # taking only the list for the first rank
        table_groups: List[GroupedEmbeddingConfig] = group_tables(tables_per_rank)[0]

        # assert that they are grouped together
        self.assertEqual(len(table_groups), 1)

        table_group = table_groups[0]
        self.assertIsNotNone(table_group.fused_params)
        self.assertEqual(table_group.fused_params.get("cache_load_factor"), 0.35)


def _get_table_names_by_groups(
    embedding_tables: List[ShardedEmbeddingTable],
) -> List[List[str]]:
    # since we don't have access to _group_tables_per_rank
    tables_per_rank: List[List[ShardedEmbeddingTable]] = [embedding_tables]

    # taking only the list for the first rank
    table_groups: List[GroupedEmbeddingConfig] = group_tables(tables_per_rank)[0]
    return [table_group.table_names() for table_group in table_groups]


class TestGroupTablesPerRank(unittest.TestCase):
    def test_triton_uvm_only_fused_params_are_removed_from_other_groups(self) -> None:
        fused_params = {
            "learning_rate": 0.1,
            "forward_block_limit": 48,
            "uvm_cache_materialize_block_limit": 96,
            "vbe_forward_block_limit": 24,
        }
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{kernel.value}",
                feature_names=[f"feature_{kernel.value}"],
                embedding_names=[f"feature_{kernel.value}"],
                data_type=DataType.FP16,
                pooling=PoolingType.SUM,
                fused_params=fused_params,
                compute_kernel=kernel,
                embedding_dim=64,
                local_cols=64,
                num_embeddings=64,
            )
            for kernel in (
                EmbeddingComputeKernel.FUSED,
                EmbeddingComputeKernel.FUSED_TRITON,
                EmbeddingComputeKernel.TRITON_UVM,
            )
        ]

        groups = {group.compute_kernel: group for group in group_tables([tables])[0]}
        fbgemm_params = groups[EmbeddingComputeKernel.FUSED].fused_params or {}
        triton_hbm_params = (
            groups[EmbeddingComputeKernel.FUSED_TRITON].fused_params or {}
        )
        triton_uvm_params = groups[EmbeddingComputeKernel.TRITON_UVM].fused_params or {}

        self.assertEqual(fbgemm_params, {"learning_rate": 0.1})
        self.assertEqual(triton_hbm_params, {"learning_rate": 0.1})
        self.assertEqual(triton_uvm_params, fused_params)

    def test_triton_cache_load_factor_is_preserved_across_grouping(self) -> None:
        table = ShardedEmbeddingTable(
            name="table_0",
            feature_names=["feature_0"],
            embedding_names=["feature_0"],
            data_type=DataType.FP16,
            pooling=PoolingType.SUM,
            fused_params={
                "cache_sets": 0,
                "cache_load_factor": 0.25,
            },
            compute_kernel=EmbeddingComputeKernel.TRITON_UVM,
            embedding_dim=64,
            local_cols=64,
            num_embeddings=64,
        )

        groups = group_tables([[table]])[0]

        self.assertEqual(len(groups), 1)
        fused_params = groups[0].fused_params or {}
        self.assertEqual(fused_params["cache_sets"], 0)
        self.assertEqual(fused_params["cache_load_factor"], 0.25)

    def test_triton_bag_size_hints_follow_grouped_feature_order(self) -> None:
        tables = [
            ShardedEmbeddingTable(
                name="table_0",
                feature_names=["feature_0", "feature_1"],
                embedding_names=["feature_0", "feature_1"],
                data_type=DataType.FP16,
                pooling=PoolingType.SUM,
                fused_params={"bag_size_hints": [64, 80]},
                compute_kernel=EmbeddingComputeKernel.FUSED_TRITON,
                embedding_dim=64,
                local_cols=64,
                num_embeddings=64,
            ),
            ShardedEmbeddingTable(
                name="table_1",
                feature_names=["feature_2"],
                embedding_names=["feature_2"],
                data_type=DataType.FP16,
                pooling=PoolingType.SUM,
                fused_params={"bag_size_hints": [128]},
                compute_kernel=EmbeddingComputeKernel.FUSED_TRITON,
                embedding_dim=64,
                local_cols=64,
                num_embeddings=64,
            ),
        ]

        table_groups = group_tables([tables])[0]

        self.assertEqual(len(table_groups), 1)
        self.assertIsNotNone(table_groups[0].fused_params)
        self.assertEqual(
            table_groups[0].fused_params.get("bag_size_hints"),
            [64, 80, 128],
        )

    @given(
        data_type=st.sampled_from([DataType.FP16, DataType.FP32]),
        has_feature_processor=st.sampled_from([False, True]),
        fused_params_group=st.sampled_from(
            [
                {
                    "cache_load_factor": 0.5,
                    "prefetch_pipeline": False,
                },
                {
                    "cache_load_factor": 0.3,
                    "prefetch_pipeline": True,
                },
            ]
        ),
        local_dim=st.sampled_from(list(range(160, 320, 40))),
        num_cw_shards=st.sampled_from([1, 2]),
        pooling_type=st.sampled_from(list(PoolingType)),
        compute_kernel=st.sampled_from(list(EmbeddingComputeKernel)),
    )
    @settings(max_examples=10, deadline=10000)
    def test_should_group_together(
        self,
        data_type: DataType,
        has_feature_processor: bool,
        fused_params_group: Dict[str, Any],
        local_dim: int,
        num_cw_shards: int,
        pooling_type: PoolingType,
        compute_kernel: EmbeddingComputeKernel,
    ) -> None:
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                data_type=data_type,
                pooling=pooling_type,
                has_feature_processor=has_feature_processor,
                fused_params=fused_params_group,
                compute_kernel=compute_kernel,
                embedding_dim=local_dim * num_cw_shards,
                local_cols=local_dim,
                num_embeddings=10000,
            )
            for i in range(2)
        ]

        expected_table_names_by_groups = [["table_0", "table_1"]]
        self.assertEqual(
            _get_table_names_by_groups(tables),
            expected_table_names_by_groups,
        )

    @given(
        data_type=st.sampled_from([DataType.FP16, DataType.FP32]),
        has_feature_processor=st.sampled_from([False, True]),
        local_dim=st.sampled_from(list(range(160, 320, 40))),
        num_cw_shards=st.sampled_from([1, 2]),
        pooling_type=st.sampled_from(list(PoolingType)),
        compute_kernel=st.sampled_from(list(EmbeddingComputeKernel)),
    )
    @settings(max_examples=10, deadline=10000)
    def test_should_group_together_with_prefetch(
        self,
        data_type: DataType,
        has_feature_processor: bool,
        local_dim: int,
        num_cw_shards: int,
        pooling_type: PoolingType,
        compute_kernel: EmbeddingComputeKernel,
    ) -> None:
        fused_params_groups = [
            {
                "cache_load_factor": 0.3,
                "prefetch_pipeline": True,
            },
            {
                "cache_load_factor": 0.5,
                "prefetch_pipeline": True,
            },
        ]
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                data_type=data_type,
                pooling=pooling_type,
                has_feature_processor=has_feature_processor,
                fused_params=fused_params_groups[i],
                compute_kernel=compute_kernel,
                embedding_dim=local_dim * num_cw_shards,
                local_cols=local_dim,
                num_embeddings=10000,
            )
            for i in range(2)
        ]

        expected_table_names_by_groups = [["table_0", "table_1"]]
        self.assertEqual(
            _get_table_names_by_groups(tables),
            expected_table_names_by_groups,
        )

    @given(
        data_types=st.lists(
            st.sampled_from([DataType.FP16, DataType.FP32]),
            min_size=2,
            max_size=2,
            unique=True,
        ),
        has_feature_processors=st.lists(
            st.sampled_from([False, True]), min_size=2, max_size=2, unique=True
        ),
        fused_params_group=st.sampled_from(
            [
                {
                    "cache_load_factor": 0.5,
                    "prefetch_pipeline": True,
                },
                {
                    "cache_load_factor": 0.3,
                    "prefetch_pipeline": True,
                },
            ],
        ),
        local_dim=st.lists(
            st.sampled_from([4, 10, 40]),
            min_size=2,
            max_size=2,
            unique=True,
        ),
        embedding_dims=st.lists(
            st.sampled_from(list(range(160, 320, 40))),
            min_size=2,
            max_size=2,
            unique=True,
        ),
        pooling_types=st.lists(
            st.sampled_from(list(PoolingType)), min_size=2, max_size=2, unique=True
        ),
        compute_kernels=st.lists(
            st.sampled_from(list(EmbeddingComputeKernel)),
            min_size=2,
            max_size=2,
            unique=True,
        ),
        distinct_key=st.sampled_from(
            [
                "data_type",
                "has_feature_processor",
                "embedding_dim",
                "local_dim",
                "pooling_type",
                "compute_kernel",
            ]
        ),
    )
    @settings(max_examples=100, deadline=10000)
    def test_should_not_group_together(
        self,
        data_types: List[DataType],
        has_feature_processors: List[bool],
        fused_params_group: Dict[str, Any],
        local_dim: List[int],
        embedding_dims: List[int],
        pooling_types: List[PoolingType],
        compute_kernels: List[EmbeddingComputeKernel],
        distinct_key: str,
    ) -> None:
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                data_type=(
                    data_types[i] if distinct_key == "data_type" else data_types[0]
                ),
                pooling=(
                    pooling_types[i]
                    if distinct_key == "pooling_type"
                    else pooling_types[0]
                ),
                has_feature_processor=(
                    has_feature_processors[i]
                    if distinct_key == "has_feature_processor"
                    else has_feature_processors[0]
                ),
                fused_params=fused_params_group,  # can't hash dicts
                compute_kernel=(
                    compute_kernels[i]
                    if distinct_key == "compute_kernel"
                    else compute_kernels[0]
                ),
                embedding_dim=(
                    embedding_dims[i]
                    if distinct_key == "embedding_dim"
                    else embedding_dims[0]
                ),
                local_cols=(
                    local_dim[i] if distinct_key == "local_dim" else local_dim[0]
                ),
                num_embeddings=10000,
            )
            for i in range(2)
        ]

        if distinct_key == "compute_kernel" and _get_compute_kernel_type(
            compute_kernels[0]
        ) == _get_compute_kernel_type(compute_kernels[1]):
            # Typically, a table with same group of kernel (e.g. FUSED vs FUSED_UVM)
            # would be grouped together. But if one of them are related to CACHE,
            # we'll group them separately because we don't want to add the burden of
            # prefetch()
            if _prefetch_and_cached(tables[0]) != _prefetch_and_cached(tables[1]):
                self.assertEqual(
                    sorted(_get_table_names_by_groups(tables)),
                    [["table_0"], ["table_1"]],
                )
            else:
                self.assertEqual(
                    _get_table_names_by_groups(tables),
                    [["table_0", "table_1"]],
                )
            return

        # emb dim bucketizier only in use when computer kernel is caching. Otherwise
        # they shall be grouped into the same bucket even with different dimensions
        if distinct_key == "local_dim" and not _prefetch_and_cached(tables[0]):
            self.assertEqual(
                _get_table_names_by_groups(tables),
                [["table_0", "table_1"]],
            )
            return

        # We never separate-group by embedding dim. So we don't care if it's distinct
        # or not. Just group them together.
        if distinct_key == "embedding_dim":
            self.assertEqual(
                _get_table_names_by_groups(tables),
                [["table_0", "table_1"]],
            )
            return

        # If both kernels are quantized, we assume this is inference which we no longer split by data_type
        # So if other attributes are the same between the two tables (regardless of data type), we combine them
        if (
            tables[0].compute_kernel == EmbeddingComputeKernel.QUANT
            and tables[1].compute_kernel == EmbeddingComputeKernel.QUANT
            and tables[0].pooling == tables[1].pooling
            and tables[0].has_feature_processor == tables[1].has_feature_processor
        ):

            self.assertEqual(
                sorted(_get_table_names_by_groups(tables)),
                [["table_0", "table_1"]],
            )
            return

        self.assertEqual(
            sorted(_get_table_names_by_groups(tables)),
            [["table_0"], ["table_1"]],
        )

    def test_use_one_tbe_per_table(
        self,
    ) -> None:

        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                data_type=DataType.FP16,
                pooling=PoolingType.SUM,
                has_feature_processor=False,
                fused_params={"use_one_tbe_per_table": i % 2 != 0},
                compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING,
                embedding_dim=10,
                local_cols=5,
                num_embeddings=10000,
            )
            for i in range(5)
        ]

        # table_1 has two shards in the rank
        tables.append(
            ShardedEmbeddingTable(
                name="table_1",
                data_type=DataType.FP16,
                pooling=PoolingType.SUM,
                has_feature_processor=False,
                fused_params={"use_one_tbe_per_table": True},
                compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING,
                embedding_dim=10,
                local_cols=3,
                num_embeddings=10000,
            )
        )

        # Even tables should all be grouped in a single TBE, odd tables should be in
        # their own TBEs.
        self.assertEqual(
            _get_table_names_by_groups(tables),
            [["table_0", "table_2", "table_4"], ["table_1", "table_1"], ["table_3"]],
        )

    def test_set_sharding_context_post_a2a(self) -> None:
        kjts = [
            KeyedJaggedTensor(
                keys=["dummy_id", "video_id", "owner_id", "xray_concepts", "dummy_id2"],
                values=torch.IntTensor([1] * 10),
                lengths=torch.IntTensor([1] * 10),
                stride_per_key_per_rank=[
                    [1, 2],
                    [1, 2],
                    [2, 3],
                    [5, 7],
                    [3, 4],
                ],
            ),
            KeyedJaggedTensor(
                keys=["dummy_id", "video_id", "owner_id", "xray_concepts", "dummy_id2"],
                values=torch.IntTensor([1] * 10),
                lengths=torch.IntTensor([1] * 10),
                stride_per_key_per_rank=[[3, 1], [5, 2], [7, 3], [1, 2], [6, 8]],
            ),
        ]
        for kjt in kjts:
            kjt._variable_stride_per_key = True

        ctx = EmbeddingCollectionContext(
            sharding_contexts=[
                SequenceShardingContext(batch_size_per_rank_per_feature=[]),
                SequenceShardingContext(batch_size_per_rank_per_feature=[]),
            ]
        )
        results = [
            [[1, 1, 2, 5, 3], [2, 2, 3, 7, 4]],
            [[3, 5, 7, 1, 6], [1, 2, 3, 2, 8]],
        ]
        _set_sharding_context_post_a2a(kjts, ctx)
        for context, result in zip(ctx.sharding_contexts, results):
            self.assertEqual(context.batch_size_per_rank_per_feature, result)


class TestECBucketMetadata(unittest.TestCase):
    @given(
        total_bucket=st.sampled_from([14, 20, 32, 40]),
        my_rank=st.integers(min_value=0, max_value=WORLD_SIZE - 1),
    )
    @example(total_bucket=14, my_rank=0)
    @example(total_bucket=32, my_rank=1)
    @example(total_bucket=20, my_rank=0)
    @example(total_bucket=40, my_rank=1)
    @settings(max_examples=10, deadline=10000)
    def test_bucket_metadata_calculation_util_disabled_in_oss_compatibility(
        self, total_bucket: int, my_rank: int
    ) -> None:
        tables = [
            ShardedEmbeddingTable(
                name=f"table_{i}",
                embedding_dim=160,
                num_embeddings=10000 * (2 * i + 1),
                total_num_buckets=total_bucket,
            )
            for i in range(WORLD_SIZE)
        ]
        with patch(
            "torchrec.distributed.batched_embedding_kernel.dist.get_world_size",
            return_value=WORLD_SIZE,
        ), patch(
            "torchrec.distributed.batched_embedding_kernel.dist.get_rank",
            return_value=my_rank,
        ):
            if any(table.num_embeddings % total_bucket != 0 for table in tables):
                with self.assertRaisesRegex(
                    AssertionError, "must be divisible by num_buckets"
                ):
                    _get_sharded_local_buckets_for_zero_collision(tables)
            else:
                self.assertEqual(total_bucket % WORLD_SIZE, 0)
                expected = [
                    (
                        total_bucket // WORLD_SIZE * my_rank,
                        total_bucket // WORLD_SIZE * (my_rank + 1),
                        table.num_embeddings // total_bucket,
                    )
                    for table in tables
                ]
                self.assertEqual(
                    _get_sharded_local_buckets_for_zero_collision(tables), expected
                )

    def _make_ssd_config(
        self, data_type: DataType, total_bucket: int
    ) -> GroupedEmbeddingConfig:
        tables = []
        for i in range(WORLD_SIZE):
            num_embeddings = 10000 * (2 * i + 1)
            shards = [
                ShardMetadata(
                    shard_offsets=[j * (num_embeddings // WORLD_SIZE), 0],
                    shard_sizes=[num_embeddings // WORLD_SIZE, 160],
                    placement=f"rank:{j}/cuda:{j}",
                )
                for j in range(WORLD_SIZE)
            ]
            tables.append(
                ShardedEmbeddingTable(
                    name=f"table_{i}",
                    data_type=data_type,
                    pooling=PoolingType.NONE,
                    has_feature_processor=False,
                    fused_params={"cache_load_factor": 0.5},
                    feature_names=[f"feature_{i}"],
                    compute_kernel=EmbeddingComputeKernel.SSD_VIRTUAL_TABLE,
                    embedding_dim=160,
                    local_rows=num_embeddings // WORLD_SIZE,
                    local_cols=160,
                    num_embeddings=num_embeddings,
                    total_num_buckets=total_bucket,
                    use_virtual_table=True,
                    local_metadata=shards[i],
                    global_metadata=ShardedTensorMetadata(
                        shards_metadata=shards,
                        size=torch.Size([num_embeddings, 160]),
                    ),
                    virtual_table_eviction_policy=NoEvictionPolicy(),
                )
            )
        groups = group_tables([tables])[0]
        self.assertEqual(len(groups), 1)
        return groups[0]

    @unittest.skipIf(not torch.cuda.is_available(), "This test requires one GPU")
    def test_ssd_constructor_bucket_metadata_disabled_in_oss_compatibility(
        self,
    ) -> None:
        with patch(
            "torchrec.distributed.batched_embedding_kernel.dist.get_world_size",
            return_value=WORLD_SIZE,
        ), patch(
            "torchrec.distributed.batched_embedding_kernel.dist.get_rank",
            return_value=1,
        ):
            for data_type in (DataType.FP16, DataType.FP32):
                with self.subTest(data_type=data_type):
                    config = self._make_ssd_config(data_type, 40)
                    embedding = ZeroCollisionKeyValueEmbedding(
                        config, None, torch.device("cuda")
                    )
                    self.assertEqual(
                        embedding._bucket_spec, [(20, 40, 250), (20, 40, 750)]
                    )
                    del embedding
                    invalid_config = self._make_ssd_config(data_type, 14)
                    with self.assertRaisesRegex(
                        AssertionError, "must be divisible by num_buckets"
                    ):
                        ZeroCollisionKeyValueEmbedding(
                            invalid_config, None, torch.device("cuda")
                        )


class TestCreateEmbeddingKernelEnrichment(unittest.TestCase):
    """Tests for _create_embedding_kernel routing with enrichment policy."""

    def _make_dram_vt_config(
        self,
        enable_embedding_update: bool = True,
        fused_params: Optional[Dict[str, Any]] = None,
    ) -> GroupedEmbeddingConfig:
        tables = [
            ShardedEmbeddingTable(
                name="table_0",
                data_type=DataType.FP32,
                pooling=PoolingType.NONE,
                has_feature_processor=False,
                feature_names=["feature_0"],
                compute_kernel=EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE,
                embedding_dim=64,
                num_embeddings=10000,
                use_virtual_table=True,
            )
        ]
        return GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.NONE,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE,
            embedding_tables=tables,
            fused_params=fused_params,
            enable_embedding_update=enable_embedding_update,
        )

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    def test_enrichment_policy_routes_to_enrichment_cache(
        self,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """When enrichment_policy with truthy enrichment_type is set,
        should route to ZeroCollisionEmbeddingEnrichmentCache."""
        enrichment_policy = EnrichmentPolicy(
            # pyrefly: ignore[bad-argument-type]
            enrichment_type=EnrichmentType.IGR_LASER_SID,
        )
        kvzch_tbe_config = MagicMock()
        kvzch_tbe_config.enrichment_policy = enrichment_policy

        config = self._make_dram_vt_config(
            fused_params={"kvzch_tbe_config": kvzch_tbe_config},
        )

        lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
        lookup._create_embedding_kernel(config, None, torch.device("cpu"))

        mock_zc_enrichment_cls.assert_called_once_with(
            config=config,
            pg=None,
            device=torch.device("cpu"),
            backend_type=BackendType.DRAM,
        )
        mock_zc_cache_cls.assert_not_called()

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    def test_no_enrichment_policy_routes_to_cache(
        self,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """When no enrichment_policy is set, should route to ZeroCollisionEmbeddingCache."""
        kvzch_tbe_config = MagicMock()
        kvzch_tbe_config.enrichment_policy = None

        config = self._make_dram_vt_config(
            fused_params={"kvzch_tbe_config": kvzch_tbe_config},
        )

        lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
        lookup._create_embedding_kernel(config, None, torch.device("cpu"))

        mock_zc_cache_cls.assert_called_once_with(
            config=config,
            pg=None,
            device=torch.device("cpu"),
            backend_type=BackendType.DRAM,
        )
        mock_zc_enrichment_cls.assert_not_called()

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    def test_no_kvzch_tbe_config_routes_to_cache(
        self,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """When fused_params has no kvzch_tbe_config, should route to ZeroCollisionEmbeddingCache."""
        config = self._make_dram_vt_config(
            fused_params={"other_param": "value"},
        )

        lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
        lookup._create_embedding_kernel(config, None, torch.device("cpu"))

        mock_zc_cache_cls.assert_called_once_with(
            config=config,
            pg=None,
            device=torch.device("cpu"),
            backend_type=BackendType.DRAM,
        )
        mock_zc_enrichment_cls.assert_not_called()

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionKeyValueEmbedding")
    def test_embedding_update_disabled_routes_to_kv_embedding(
        self,
        mock_kv_emb_cls: MagicMock,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """When enable_embedding_update is False, should route to ZeroCollisionKeyValueEmbedding."""
        config = self._make_dram_vt_config(
            enable_embedding_update=False,
        )

        lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
        lookup._create_embedding_kernel(config, None, torch.device("cpu"))

        mock_kv_emb_cls.assert_called_once_with(
            config=config,
            pg=None,
            device=torch.device("cpu"),
            backend_type=BackendType.DRAM,
        )
        mock_zc_cache_cls.assert_not_called()
        mock_zc_enrichment_cls.assert_not_called()

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    def test_enrichment_policy_with_multiple_enrichment_types(
        self,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """Verify routing for different non-zero EnrichmentType values."""
        for enrichment_type in [
            EnrichmentType.IGR_LASER_SID,
            EnrichmentType.IGR_LASER_EMBEDDING,
        ]:
            mock_zc_cache_cls.reset_mock()
            mock_zc_enrichment_cls.reset_mock()

            enrichment_policy = EnrichmentPolicy(
                # pyrefly: ignore[bad-argument-type]
                enrichment_type=enrichment_type,
            )
            kvzch_tbe_config = MagicMock()
            kvzch_tbe_config.enrichment_policy = enrichment_policy

            config = self._make_dram_vt_config(
                fused_params={"kvzch_tbe_config": kvzch_tbe_config},
            )

            lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
            lookup._create_embedding_kernel(config, None, torch.device("cpu"))

            mock_zc_enrichment_cls.assert_called_once_with(
                config=config,
                pg=None,
                device=torch.device("cpu"),
                backend_type=BackendType.DRAM,
            )
            mock_zc_cache_cls.assert_not_called()

    @patch(
        "torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingEnrichmentCache"
    )
    @patch("torchrec.distributed.embedding_lookup.ZeroCollisionEmbeddingCache")
    def test_no_fused_params_routes_to_cache(
        self,
        mock_zc_cache_cls: MagicMock,
        mock_zc_enrichment_cls: MagicMock,
    ) -> None:
        """When fused_params is None, should route to ZeroCollisionEmbeddingCache."""
        config = self._make_dram_vt_config(
            fused_params=None,
        )

        lookup = GroupedEmbeddingsLookup([], device=torch.device("cpu"))
        lookup._create_embedding_kernel(config, None, torch.device("cpu"))

        mock_zc_cache_cls.assert_called_once_with(
            config=config,
            pg=None,
            device=torch.device("cpu"),
            backend_type=BackendType.DRAM,
        )
        mock_zc_enrichment_cls.assert_not_called()


class EmbeddingCollectionAwaitableUseGatherSelectTest(unittest.TestCase):
    """Tests per-sharding-type resolution of use_gather_select in _wait_impl."""

    def _build_awaitable(
        self,
        sharding_types: List[str],
        use_gather_select: bool,
        use_gather_select_per_sharding: Optional[Dict[str, bool]],
    ) -> EmbeddingCollectionAwaitable:
        num_shardings = len(sharding_types)
        awaitables = []
        for _ in range(num_shardings):
            w = MagicMock()
            w.wait.return_value = torch.empty(0)
            awaitables.append(w)
        return EmbeddingCollectionAwaitable(
            awaitables_per_sharding=awaitables,
            features_per_sharding=[MagicMock() for _ in range(num_shardings)],
            embedding_names_per_sharding=[[] for _ in range(num_shardings)],
            ctx=EmbeddingCollectionContext(),
            sharding_types=sharding_types,
            use_gather_select=use_gather_select,
            use_gather_select_per_sharding=use_gather_select_per_sharding,
        )

    @patch("torchrec.distributed.embedding.construct_jagged_tensors")
    def test_per_sharding_override_and_fallback(
        self, mock_construct: MagicMock
    ) -> None:
        mock_construct.return_value = {}
        awaitable = self._build_awaitable(
            sharding_types=["row_wise", "table_wise", "column_wise"],
            use_gather_select=False,
            # row_wise overridden to True, table_wise overridden to False,
            # column_wise absent -> falls back to use_gather_select (False).
            use_gather_select_per_sharding={"row_wise": True, "table_wise": False},
        )

        awaitable._wait_impl()

        selected = [
            call.kwargs["use_gather_select"] for call in mock_construct.call_args_list
        ]
        self.assertEqual(selected, [True, False, False])

    @patch("torchrec.distributed.embedding.construct_jagged_tensors")
    def test_lean_gather_backward_is_forwarded(self, mock_construct: MagicMock) -> None:
        mock_construct.return_value = {}
        w = MagicMock()
        w.wait.return_value = torch.empty(0)
        awaitable = EmbeddingCollectionAwaitable(
            awaitables_per_sharding=[w],
            features_per_sharding=[MagicMock()],
            embedding_names_per_sharding=[[]],
            ctx=EmbeddingCollectionContext(),
            sharding_types=["row_wise"],
            use_gather_select=True,
            use_lean_gather_backward=True,
        )

        awaitable._wait_impl()

        self.assertTrue(mock_construct.call_args.kwargs["use_lean_gather_backward"])

    @patch("torchrec.distributed.embedding.construct_jagged_tensors")
    def test_no_per_sharding_uses_default(self, mock_construct: MagicMock) -> None:
        mock_construct.return_value = {}
        awaitable = self._build_awaitable(
            sharding_types=["row_wise"],
            use_gather_select=True,
            use_gather_select_per_sharding=None,
        )

        awaitable._wait_impl()

        selected = [
            call.kwargs["use_gather_select"] for call in mock_construct.call_args_list
        ]
        self.assertEqual(selected, [True])


def _single_table_config(index: int, device: torch.device) -> GroupedEmbeddingConfig:
    rows, dim = 8, 4
    metadata = ShardMetadata(
        shard_offsets=[0, 0], shard_sizes=[rows, dim], placement=f"rank:0/{device}"
    )
    table = ShardedEmbeddingTable(
        name=f"t{index}",
        feature_names=[f"f{index}"],
        embedding_names=[f"f{index}"],
        data_type=DataType.FP32,
        pooling=PoolingType.SUM,
        compute_kernel=EmbeddingComputeKernel.FUSED,
        embedding_dim=dim,
        num_embeddings=rows,
        local_rows=rows,
        local_cols=dim,
        local_metadata=metadata,
        global_metadata=ShardedTensorMetadata(
            shards_metadata=[metadata], size=torch.Size([rows, dim])
        ),
        fused_params={},
    )
    return GroupedEmbeddingConfig(
        data_type=DataType.FP32,
        pooling=PoolingType.SUM,
        is_weighted=False,
        has_feature_processor=False,
        compute_kernel=EmbeddingComputeKernel.FUSED,
        embedding_tables=[table],
        fused_params={},
    )


class TestMultiTBEVariableBatchLookup(unittest.TestCase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "VBE across several TBEs needs CUDA for its pre-allocated output",
    )
    def test_merged_output_without_host_sync(self) -> None:
        if not dist.is_initialized():
            init_process_group_single_rank()
            self.addCleanup(dist.destroy_process_group)
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda:0")
        lookup = GroupedPooledEmbeddingsLookup(
            grouped_configs=[_single_table_config(i, device) for i in range(2)],
            device=device,
            pg=pg,
        )
        # Citrine C3: create test inputs directly on the lookup device.
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["f0", "f1"],
            values=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 1, 3], device=device),
            lengths=torch.tensor([2, 1, 3, 2, 2], device=device),
            stride_per_key_per_rank=[[2], [3]],
        )
        features_by_group = kjt.split(lookup._feature_splits)
        expected = lookup._merge_variable_batch_embeddings(
            lookup._forward(features_by_group), lookup._vbe_splits(features_by_group)
        )

        # Warm lazy metadata before checking the steady-state lookup.
        lookup(kjt)
        sync_debug_mode = torch.cuda.get_sync_debug_mode()
        try:
            # Offset uploads must not wait for previously queued GPU work.
            torch.cuda.set_sync_debug_mode("error")
            actual = lookup(kjt)
        finally:
            torch.cuda.set_sync_debug_mode(sync_debug_mode)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


_MARKER: str = "EVENT_BASED"


def _cap_test_tables(
    num_tables: int,
    features_per_table: int = 1,
    marked: bool = True,
    name_prefix: str = "t",
    cache_load_factors: Optional[List[float]] = None,
) -> List[ShardedEmbeddingTable]:
    """Tables identical in every grouping-key field, so they form one group."""
    feature_prefix = f"F3_{_MARKER}_" if marked else "F3_FIR_"
    return [
        ShardedEmbeddingTable(
            name=f"{name_prefix}{i}",
            data_type=DataType.FP16,
            pooling=PoolingType.SUM,
            has_feature_processor=False,
            fused_params=(
                {"cache_load_factor": cache_load_factors[i]}
                if cache_load_factors is not None
                else {}
            ),
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING,
            embedding_dim=64,
            local_cols=64,
            num_embeddings=10,
            feature_names=[
                f"{feature_prefix}{name_prefix}{i}_f{j}"
                for j in range(features_per_table)
            ],
        )
        for i in range(num_tables)
    ]


def _feature_names_by_group(
    tables: List[ShardedEmbeddingTable],
) -> List[List[str]]:
    return [group.feature_names() for group in group_tables([tables])[0]]


def _feature_cap(cap: Optional[int], marker: str = _MARKER) -> Any:
    """Patch the per-TBE feature cap that `group_tables` applies."""
    return patch(
        "torchrec.distributed.embedding_sharding._max_features_per_tbe_override",
        return_value=None if cap is None else _MaxFeaturesPerTBE(cap, marker),
    )


def _assert_tbe_state_equal(actual: Dict[str, Any], expected: Dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        reference = expected[key]
        if isinstance(value, dict):
            _assert_tbe_state_equal(value, reference)
        elif isinstance(value, ShardedTensor):
            assert isinstance(reference, ShardedTensor)
            assert value.metadata() == reference.metadata(), key
            shards = value.local_shards()
            reference_shards = reference.local_shards()
            assert len(shards) == len(reference_shards), key
            for shard, reference_shard in zip(shards, reference_shards):
                assert shard.metadata == reference_shard.metadata, key
                torch.testing.assert_close(
                    shard.tensor, reference_shard.tensor, rtol=1e-5, atol=1e-6
                )
        else:
            torch.testing.assert_close(value, reference)


def _restore_tbe_checkpoint(
    source: torch.nn.Module,
    source_optimizer: KeyedOptimizer,
    destination: torch.nn.Module,
    destination_optimizer: KeyedOptimizer,
) -> None:
    with io.BytesIO() as checkpoint_file:
        torch.save(
            {
                "model": source.state_dict(),
                "optimizer": source_optimizer.state_dict(),
            },
            checkpoint_file,
        )
        checkpoint_file.seek(0)
        checkpoint = torch.load(checkpoint_file, weights_only=False)
    incompatible = destination.load_state_dict(checkpoint["model"])
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    destination_optimizer.load_state_dict(checkpoint["optimizer"])
    _assert_tbe_state_equal(destination.state_dict(), source.state_dict())
    _assert_tbe_state_equal(
        destination_optimizer.state_dict(), source_optimizer.state_dict()
    )


class TestMaxFeaturesPerTBE(unittest.TestCase):
    """Covers the per-TBE feature cap in `group_tables`."""

    def test_disabled_by_default(self) -> None:
        tables = _cap_test_tables(7)
        with _feature_cap(None):
            groups = group_tables([tables])[0]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].num_features(), 7)

    def test_marked_group_is_split_to_cap(self) -> None:
        tables = _cap_test_tables(7)
        with _feature_cap(3):
            groups = group_tables([tables])[0]
        self.assertEqual([g.num_features() for g in groups], [3, 3, 1])
        for group in groups:
            self.assertLessEqual(group.num_features(), 3)

    def test_unmarked_group_untouched(self) -> None:
        tables = _cap_test_tables(7, marked=False)
        with _feature_cap(3), self.assertNoLogs(
            "torchrec.distributed.embedding_sharding", level="WARNING"
        ):
            groups = group_tables([tables])[0]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].num_features(), 7)

    def test_feature_order_is_preserved(self) -> None:
        tables = _cap_test_tables(7)
        expected = [name for t in tables for name in t.feature_names]
        with _feature_cap(3):
            split = [n for group in _feature_names_by_group(tables) for n in group]
        self.assertEqual(split, expected)

    def test_counts_features_not_tables(self) -> None:
        # 3 tables x 2 features = 6 features; cap 3 must give 2 groups, not 1.
        tables = _cap_test_tables(3, features_per_table=2)
        with _feature_cap(3):
            groups = group_tables([tables])[0]
        self.assertEqual([g.num_features() for g in groups], [2, 2, 2])

    def test_single_table_over_cap_is_not_dropped(self) -> None:
        tables = _cap_test_tables(1, features_per_table=5)
        with _feature_cap(3):
            groups = group_tables([tables])[0]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].num_features(), 5)

    def test_mixed_marked_and_unmarked_group_is_split(self) -> None:
        # Mirrors rank 5 of the failing job: DataFM traits fused with FIR
        # features into one T=7 group.
        tables = _cap_test_tables(5, name_prefix="dfm") + _cap_test_tables(
            2, marked=False, name_prefix="fir"
        )
        with _feature_cap(3):
            groups = group_tables([tables])[0]
        self.assertEqual([g.num_features() for g in groups], [3, 3, 1])

    def test_cache_load_factor_recomputed_per_chunk(self) -> None:
        tables = _cap_test_tables(4, cache_load_factors=[0.2, 0.4, 0.6, 0.8])
        with _feature_cap(2):
            groups = group_tables([tables])[0]
        self.assertEqual(len(groups), 2)
        for group, expected in zip(groups, (0.3, 0.7)):
            assert group.fused_params is not None
            self.assertAlmostEqual(
                group.fused_params["cache_load_factor"], expected, places=6
            )

    def test_custom_marker(self) -> None:
        tables = _cap_test_tables(4, marked=False)
        with _feature_cap(2, marker="F3_FIR_"):
            groups = group_tables([tables])[0]
        self.assertEqual([g.num_features() for g in groups], [2, 2])

    def test_local_shards_stay_together(self) -> None:
        # Repeated indices are local shards of one table, as with column-wise
        # sharding that places two shards of a table on the same rank.
        base = _cap_test_tables(5)
        for order, expected_sizes in (
            ([0, 1, 2, 2, 3, 4], [2, 3, 1]),
            ([0, 1, 2, 1, 3], [1, 3, 1]),
        ):
            with self.subTest(order=order):
                tables = [copy.deepcopy(base[i]) for i in order]
                with _feature_cap(3):
                    groups = group_tables([tables])[0]
                chunks = [g.embedding_tables for g in groups]
                self.assertEqual([len(chunk) for chunk in chunks], expected_sizes)
                self.assertEqual(
                    [id(t) for chunk in chunks for t in chunk], list(map(id, tables))
                )
                names_per_chunk = [{t.name for t in chunk} for chunk in chunks]
                self.assertEqual(
                    sum(map(len, names_per_chunk)), len(set().union(*names_per_chunk))
                )

    def test_shared_features_count_for_every_local_shard(self) -> None:
        tables = _cap_test_tables(3, features_per_table=2)
        tables.insert(2, copy.deepcopy(tables[1]))
        with _feature_cap(3), self.assertLogs(
            "torchrec.distributed.embedding_sharding", level="WARNING"
        ) as logs:
            groups = group_tables([tables])[0]
        self.assertEqual([g.num_features() for g in groups], [2, 4, 2])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("local shards of a table must share a TBE", logs.output[0])


class TestMaxFeaturesPerTBEEnv(unittest.TestCase):
    """Covers reading the per-TBE feature cap from the environment."""

    def _groups(self, env: Dict[str, str]) -> List[GroupedEmbeddingConfig]:
        with patch.dict(os.environ, env):
            return group_tables([_cap_test_tables(7)])[0]

    def test_unset_empty_or_zero_cap_disables(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop(MAX_FEATURES_PER_TBE_ENV, None)
            self.assertEqual(len(group_tables([_cap_test_tables(7)])[0]), 1)
        for value in ("", "0"):
            with self.subTest(value=value):
                groups = self._groups({MAX_FEATURES_PER_TBE_ENV: value})
                self.assertEqual(len(groups), 1)

    def test_cap_and_marker_split_marked_buckets(self) -> None:
        groups = self._groups(
            {MAX_FEATURES_PER_TBE_ENV: "3", MAX_FEATURES_PER_TBE_MARKER_ENV: _MARKER}
        )
        self.assertEqual([g.num_features() for g in groups], [3, 3, 1])

    def test_cap_without_marker_explains_both_fixes(self) -> None:
        for marker_env in ({}, {MAX_FEATURES_PER_TBE_MARKER_ENV: ""}):
            with self.subTest(marker_env=marker_env), patch.dict(os.environ):
                os.environ.pop(MAX_FEATURES_PER_TBE_MARKER_ENV, None)
                with self.assertRaises(ValueError) as error:
                    self._groups({MAX_FEATURES_PER_TBE_ENV: "3", **marker_env})
                self.assertIn(f"unset {MAX_FEATURES_PER_TBE_ENV}", str(error.exception))
                self.assertIn(
                    f"set {MAX_FEATURES_PER_TBE_MARKER_ENV}", str(error.exception)
                )

    def test_malformed_cap_is_rejected(self) -> None:
        for value in ("not_an_int", "-1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "not a positive integer"):
                    self._groups(
                        {
                            MAX_FEATURES_PER_TBE_ENV: value,
                            MAX_FEATURES_PER_TBE_MARKER_ENV: _MARKER,
                        }
                    )


class TestMaxFeaturesPerTBEEndToEnd(unittest.TestCase):
    """
    Instantiates real TBEs from the grouped configs and runs a lookup.

    Builds one `GroupedPooledEmbeddingsLookup` from the uncapped grouping and
    one from the capped grouping, copies the same weights into both, and
    asserts the pooled output is identical. This is what exercises the
    multi-TBE path that the cap newly activates: `_feature_splits` goes from
    `[T]` to several smaller splits, so the KJT is split across several TBEs
    and their outputs reassembled.
    """

    _NUM_TABLES: int = 6
    _DIM: int = 4
    _ROWS: int = 8

    @staticmethod
    def _free_port() -> int:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("localhost", 0))
            return sock.getsockname()[1]

    def setUp(self) -> None:
        super().setUp()
        if not dist.is_initialized():
            os.environ["MASTER_ADDR"] = "localhost"
            os.environ["MASTER_PORT"] = str(self._free_port())
            dist.init_process_group(backend="gloo", rank=0, world_size=1)
        # VBE across several TBEs needs a pre-allocated vbe_output, which
        # fbgemm supports only on CUDA, so prefer a GPU when there is one.
        self.device: torch.device = (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        pg = dist.group.WORLD
        assert pg is not None
        self.pg: dist.ProcessGroup = pg

    def _tables(
        self, compute_kernel: EmbeddingComputeKernel = EmbeddingComputeKernel.FUSED
    ) -> List[ShardedEmbeddingTable]:
        tables = _cap_test_tables(self._NUM_TABLES)
        for table in tables:
            table.embedding_dim = self._DIM
            table.local_cols = self._DIM
            table.num_embeddings = self._ROWS
            table.local_rows = self._ROWS
            table.compute_kernel = compute_kernel
            table.fused_params = {}
            # BatchedFusedEmbeddingBag builds an EmbeddingFusedOptimizer, which
            # requires shard metadata. Single unsharded shard on rank 0.
            table.local_metadata = ShardMetadata(
                shard_offsets=[0, 0],
                shard_sizes=[self._ROWS, self._DIM],
                placement=(
                    "rank:0/cuda:0" if torch.cuda.is_available() else "rank:0/cpu"
                ),
            )
            table.global_metadata = ShardedTensorMetadata(
                shards_metadata=[table.local_metadata],
                size=torch.Size([self._ROWS, self._DIM]),
            )
        return tables

    def _lookup(
        self, configs: List[GroupedEmbeddingConfig]
    ) -> GroupedPooledEmbeddingsLookup:
        return GroupedPooledEmbeddingsLookup(
            grouped_configs=configs,
            device=self.device,
            pg=self.pg,
        )

    def _seed_weights(
        self,
        lookup: GroupedPooledEmbeddingsLookup,
        weights_by_table: Dict[str, torch.Tensor],
    ) -> None:
        """Copy the same per-table weights into every TBE of the lookup.

        A batched kernel keeps all of its tables in one flat tensor, so the
        per-table views come from `split_embedding_weights()`, in
        `embedding_specs` order (i.e. `config.embedding_tables` order).
        """
        with torch.no_grad():
            for emb_op in lookup._emb_modules:
                # pyre-ignore[29]
                names = [t.name for t in emb_op.config.embedding_tables]
                # pyre-ignore[29]
                shards = emb_op.emb_module.split_embedding_weights()
                self.assertEqual(
                    len(shards),
                    len(names),
                    f"expected one weight shard per table, got {len(shards)} "
                    f"for {names}",
                )
                for name, shard in zip(names, shards):
                    shard.copy_(weights_by_table[name])

    def _kjt(self, feature_names: List[str], variable_stride: bool) -> Any:
        """One bag per (feature, sample), 2 ids each, deterministic values."""
        strides = (
            [2 + (i % 3) for i in range(len(feature_names))]
            if variable_stride
            else [3] * len(feature_names)
        )
        lengths: List[int] = []
        values: List[int] = []
        for f_idx, stride in enumerate(strides):
            for b in range(stride):
                lengths.append(2)
                values.extend([(f_idx + b) % self._ROWS, (f_idx + 2 * b) % self._ROWS])
        kwargs: Dict[str, Any] = {}
        if variable_stride:
            kwargs["stride_per_key_per_rank"] = [[s] for s in strides]
        return KeyedJaggedTensor(
            keys=feature_names,
            values=torch.tensor(values, dtype=torch.int64),
            lengths=torch.tensor(lengths, dtype=torch.int64),
            **kwargs,
        )

    def _run(
        self,
        variable_stride: bool,
        compute_kernel: EmbeddingComputeKernel = EmbeddingComputeKernel.FUSED,
    ) -> None:
        tables = self._tables(compute_kernel)
        feature_names = [n for t in tables for n in t.feature_names]

        torch.manual_seed(0)
        weights_by_table = {t.name: torch.rand(self._ROWS, self._DIM) for t in tables}

        uncapped = group_tables([self._tables(compute_kernel)])[0]
        with _feature_cap(2):
            capped = group_tables([self._tables(compute_kernel)])[0]

        # Precondition: the cap really did split the group.
        self.assertEqual([g.num_features() for g in uncapped], [self._NUM_TABLES])
        self.assertEqual([g.num_features() for g in capped], [2, 2, 2])

        lookup_uncapped = self._lookup(uncapped)
        lookup_capped = self._lookup(capped)
        self.assertEqual(len(lookup_uncapped._emb_modules), 1)
        self.assertEqual(len(lookup_capped._emb_modules), 3)
        self.assertEqual(lookup_uncapped._feature_splits, [self._NUM_TABLES])
        self.assertEqual(lookup_capped._feature_splits, [2, 2, 2])

        self._seed_weights(lookup_uncapped, weights_by_table)
        self._seed_weights(lookup_capped, weights_by_table)

        kjt = self._kjt(feature_names, variable_stride).to(self.device)
        out_uncapped = lookup_uncapped(kjt)
        out_capped = lookup_capped(kjt)

        self.assertEqual(out_uncapped.shape, out_capped.shape)
        torch.testing.assert_close(out_uncapped, out_capped, rtol=0, atol=0)

    def test_lookup_matches_uniform_stride_dense(self) -> None:
        self._run(variable_stride=False, compute_kernel=EmbeddingComputeKernel.DENSE)

    def test_lookup_matches_uniform_stride_fused(self) -> None:
        self._run(variable_stride=False)

    def test_lookup_matches_variable_stride(self) -> None:
        """VBE equivalence across several TBEs. Requires a GPU.

        VBE with more than one TBE routes through `_forward_with_vbe_merging`,
        which needs a pre-allocated `vbe_output`; fbgemm asserts against that on
        CPU ("[TBE API v2] Using pre-allocated vbe_output is not supported on
        CPU", `split_table_batched_embeddings_ops_training.py:4201`).

        This target runs on `gpu-remote-execution`, but not every host that
        picks it up reports CUDA, and a silent skip reads as a green run. Set
        `TORCHREC_REQUIRE_VBE_TEST=1` to turn a missing GPU into a failure so
        the result cannot be mistaken for a pass.
        """
        if not torch.cuda.is_available():
            message = (
                "VBE across multiple TBEs needs CUDA; fbgemm does not support a "
                "pre-allocated vbe_output on CPU."
            )
            if os.environ.get("TORCHREC_REQUIRE_VBE_TEST"):
                self.fail(f"{message} TORCHREC_REQUIRE_VBE_TEST is set.")
            self.skipTest(message)
        self._run(variable_stride=True)


def _repeated_rank_ebc() -> EmbeddingBagCollection:
    """Five one-feature tables; `t2` is 12 wide, so it has three column shards."""
    torch.manual_seed(0)
    return EmbeddingBagCollection(
        tables=[
            EmbeddingBagConfig(
                name=f"t{i}",
                num_embeddings=8,
                embedding_dim=12 if i == 2 else 8,
                feature_names=[f"{_MARKER}_{i}"],
            )
            for i in range(5)
        ],
        device=torch.device("cpu"),
    )


def _repeated_rank_kjt(rank: int) -> KeyedJaggedTensor:
    return KeyedJaggedTensor(
        keys=[f"{_MARKER}_{i}" for i in range(5)],
        values=torch.tensor([(rank + i) % 8 for i in range(15)], dtype=torch.int64),
        lengths=torch.tensor([2, 1] * 5, dtype=torch.int64),
    )


def _sharding_env(ctx: MultiProcessContext) -> ShardingEnv:
    assert ctx.pg is not None
    return ShardingEnv.from_process_group(ctx.pg)


def _shard_repeated_rank_ebc(
    module: EmbeddingBagCollection, env: ShardingEnv, cap: Optional[int]
) -> ShardedEmbeddingBagCollection:
    """
    Shard `module` column-wise over two ranks, with two of `t2`'s three shards
    on rank 0, and load its weights.
    """
    plan = construct_module_sharding_plan(
        module,
        {
            f"t{i}": column_wise(
                ranks=[0, 0, 1] if i == 2 else [0, 1],
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
            )
            for i in range(5)
        },
        local_size=env.world_size,
        world_size=env.world_size,
        device_type="cpu",
    )
    sharder = EmbeddingBagCollectionSharder(
        fused_params={
            "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
            "learning_rate": 0.1,
            "eps": 1e-8,
            "stochastic_rounding": False,
        }
    )
    with _feature_cap(cap):
        sharded = sharder.shard(
            copy.deepcopy(module), plan, env, device=torch.device("cpu")
        )
    sharded.load_state_dict(module.state_dict())
    return sharded


def _check_tbe_layout(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank, world_size, backend="gloo") as ctx:
        capped = _shard_repeated_rank_ebc(_repeated_rank_ebc(), _sharding_env(ctx), 3)
        lookups = [
            lookup
            for lookup in capped._lookups
            if isinstance(lookup, GroupedPooledEmbeddingsLookup)
        ]
        assert len(lookups) == 1
        # Rank 0's two `t2` shards share the middle TBE.
        assert lookups[0]._feature_splits == ([2, 3, 1] if rank == 0 else [3, 2])
        t2_weight = capped.state_dict()["embedding_bags.t2.weight"]
        assert len(t2_weight.local_shards()) == (2 if rank == 0 else 1)


def _check_forward_matches_unsharded(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank, world_size, backend="gloo") as ctx:
        module = _repeated_rank_ebc()
        kjt = _repeated_rank_kjt(rank)
        expected = module(kjt).values()
        for cap in (None, 3):
            sharded = _shard_repeated_rank_ebc(module, _sharding_env(ctx), cap)
            torch.testing.assert_close(
                sharded(kjt).wait().values(), expected, rtol=1e-5, atol=1e-6
            )


def _check_training_matches_uncapped(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank, world_size, backend="gloo") as ctx:
        module = _repeated_rank_ebc()
        kjt = _repeated_rank_kjt(rank)
        uncapped, capped = (
            _shard_repeated_rank_ebc(module, _sharding_env(ctx), cap)
            for cap in (None, 3)
        )
        for _ in range(2):
            outputs = [model(kjt).wait().values() for model in (uncapped, capped)]
            torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-6)
            for output in outputs:
                output.square().sum().backward()
            _assert_tbe_state_equal(capped.state_dict(), uncapped.state_dict())
            _assert_tbe_state_equal(
                capped.fused_optimizer.state_dict(),
                uncapped.fused_optimizer.state_dict(),
            )
        # Matching optimizer state only counts if training updated it.
        for parameter_state in capped.fused_optimizer.state_dict()["state"].values():
            for momentum in parameter_state.values():
                for shard in momentum.local_shards():
                    assert torch.count_nonzero(shard.tensor).item() > 0


def _check_checkpoint_transfer(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank, world_size, backend="gloo") as ctx:
        module = _repeated_rank_ebc()
        kjt = _repeated_rank_kjt(rank)
        for source_cap, destination_cap in ((None, 3), (3, None)):
            source = _shard_repeated_rank_ebc(module, _sharding_env(ctx), source_cap)
            # One step, so the transferred optimizer state is not all zeros.
            source(kjt).wait().values().square().sum().backward()
            destination = _shard_repeated_rank_ebc(
                module, _sharding_env(ctx), destination_cap
            )
            _restore_tbe_checkpoint(
                source, source.fused_optimizer, destination, destination.fused_optimizer
            )
            # Both models continue identically from the restored state.
            outputs = [model(kjt).wait().values() for model in (source, destination)]
            torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-6)
            for output in outputs:
                output.square().sum().backward()
            _assert_tbe_state_equal(destination.state_dict(), source.state_dict())
            _assert_tbe_state_equal(
                destination.fused_optimizer.state_dict(),
                source.fused_optimizer.state_dict(),
            )


class TestMaxFeaturesPerTBEDistributed(MultiProcessTestBase):
    """
    Two ranks and five column-wise tables, with two of `t2`'s shards on rank 0:
    the layout where the cap used to split a table's local shards across TBEs.
    """

    def test_tbe_layout(self) -> None:
        self._run_multi_process_test(callable=_check_tbe_layout, world_size=2)

    def test_forward_matches_unsharded(self) -> None:
        self._run_multi_process_test(
            callable=_check_forward_matches_unsharded, world_size=2
        )

    def test_training_matches_uncapped(self) -> None:
        self._run_multi_process_test(
            callable=_check_training_matches_uncapped, world_size=2
        )

    def test_checkpoint_transfer(self) -> None:
        self._run_multi_process_test(callable=_check_checkpoint_transfer, world_size=2)
