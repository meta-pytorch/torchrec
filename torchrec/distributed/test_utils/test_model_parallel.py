#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from datetime import timedelta
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Type
from unittest.mock import patch

import torch
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from hypothesis import assume, example, given, settings, strategies as st, Verbosity
from torchrec.distributed.embedding_lookup import GroupedPooledEmbeddingsLookup
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.fbgemm_qcomm_codec import CommType, QCommsConfig
from torchrec.distributed.planner import ParameterConstraints
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.test_utils.test_model import TestSparseNN, TestSparseNNBase
from torchrec.distributed.test_utils.test_sharding import (
    create_test_sharder,
    dynamic_sharding_test,
    SharderType,
    sharding_single_rank_test,
)
from torchrec.distributed.types import ModuleSharder, ShardingStrategy, ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig, PoolingType
from torchrec.test_utils import skip_if_asan_class
from torchrec.types import DataType


# pyre-ignore[2,3]
def sharding_single_rank_test_concat_vbe_merge(*args, **kwargs):
    """Wrapper around sharding_single_rank_test that forces the concat-based
    VBE merge path (instead of pre-allocated) to verify its correctness.
    """

    # pyre-ignore[2,3]
    def _concat_forward_with_vbe_merging(self, features_by_group, device):
        vbe_splits = self._vbe_splits(features_by_group)
        return self._merge_variable_batch_embeddings(
            self._forward(features_by_group), vbe_splits
        )

    with patch.object(
        GroupedPooledEmbeddingsLookup,
        "_forward_with_vbe_merging",
        _concat_forward_with_vbe_merging,
    ):
        return sharding_single_rank_test(*args, **kwargs)


def _sharding_single_rank_test_with_nccl_timeout(**kwargs: Any) -> None:
    # Bound both WORLD and newly created subgroups below TPX's 600s deadline.
    with patch(
        "torch.distributed.distributed_c10d.default_pg_nccl_timeout",
        timedelta(seconds=180),
    ):
        sharding_single_rank_test(**kwargs)


class ModelParallelTestShared(MultiProcessTestBase):
    def setUp(self, backend: str = "nccl") -> None:
        super().setUp()

        self.num_features = 4
        self.num_weighted_features = 2
        self.num_shared_features = 2

        self.table_names = [
            "table_" + str(i)
            for i in range(self.num_features + self.num_shared_features)
        ]
        self.tables = []
        self.mean_tables = []
        self.weighted_tables = []
        self.embedding_groups = {}
        self.shared_features = []

        self.backend = backend
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        if self.backend == "nccl" and self.device == torch.device("cpu"):
            self.skipTest("NCCL not supported on CPUs.")

    def _build_tables_and_groups(
        self,
        data_type: DataType = DataType.FP32,
    ) -> None:
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 8,
                name=self.table_names[i],
                feature_names=["feature_" + str(i)],
                data_type=data_type,
            )
            for i in range(self.num_features)
        ]
        shared_features_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 8,
                name=self.table_names[i + self.num_features],
                feature_names=["feature_" + str(i)],
                data_type=data_type,
            )
            for i in range(self.num_shared_features)
        ]
        self.tables += shared_features_tables

        self.mean_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 8,
                name=self.table_names[i],
                feature_names=["feature_" + str(i)],
                pooling=PoolingType.MEAN,
                data_type=data_type,
            )
            for i in range(self.num_features)
        ]

        shared_features_tables_mean = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 8,
                name=self.table_names[i + self.num_features],
                feature_names=["feature_" + str(i)],
                pooling=PoolingType.MEAN,
                data_type=data_type,
            )
            for i in range(self.num_shared_features)
        ]
        self.mean_tables += shared_features_tables_mean

        self.weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 4,
                name="weighted_table_" + str(i),
                feature_names=["weighted_feature_" + str(i)],
                data_type=data_type,
            )
            for i in range(self.num_weighted_features)
        ]
        self.shared_features = [f"feature_{i}" for i in range(self.num_shared_features)]
        self.embedding_groups = {
            "group_0": [
                (
                    f"{feature}@{table.name}"
                    if feature in self.shared_features
                    else feature
                )
                for table in self.tables
                for feature in table.feature_names
            ]
        }

    def _test_sharding(
        self,
        sharders: List[ModuleSharder[nn.Module]],
        backend: str = "gloo",
        world_size: int = 2,
        local_size: Optional[int] = None,
        pod_size: Optional[int] = None,
        world_size_2D: Optional[int] = None,
        node_group_size: Optional[int] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        model_class: Type[TestSparseNNBase] = TestSparseNN,
        qcomms_config: Optional[QCommsConfig] = None,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ] = None,
        variable_batch_size: bool = False,
        variable_batch_per_feature: bool = False,
        has_weighted_tables: bool = True,
        global_constant_batch: bool = False,
        pooling: PoolingType = PoolingType.SUM,
        data_type: DataType = DataType.FP32,
        use_inter_host_allreduce: bool = False,
        allow_zero_batch_size: bool = False,
        custom_all_reduce: bool = False,
        use_offsets: bool = False,
        indices_dtype: torch.dtype = torch.int64,
        offsets_dtype: torch.dtype = torch.int64,
        lengths_dtype: torch.dtype = torch.int64,
        sharding_strategy: ShardingStrategy = ShardingStrategy.DEFAULT,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
        rs_awaitable_hook_module: Optional[str] = None,
        # pyre-ignore[24]
        test_callable: Optional[Callable] = None,
    ) -> None:
        self._build_tables_and_groups(data_type=data_type)
        callable_fn = test_callable or sharding_single_rank_test
        # directly run the test with single process
        if world_size == 1:
            callable_fn(
                rank=0,
                world_size=world_size,
                local_size=local_size,
                pod_size=pod_size,
                world_size_2D=world_size_2D,
                node_group_size=node_group_size,
                # pyrefly: ignore[bad-argument-type]
                model_class=model_class,
                tables=self.tables if pooling == PoolingType.SUM else self.mean_tables,
                weighted_tables=self.weighted_tables if has_weighted_tables else None,
                embedding_groups=self.embedding_groups,
                sharders=sharders,
                backend=backend,
                optim=EmbOptimType.EXACT_SGD,
                constraints=constraints,
                qcomms_config=qcomms_config,
                variable_batch_size=variable_batch_size,
                apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
                variable_batch_per_feature=variable_batch_per_feature,
                global_constant_batch=global_constant_batch,
                use_inter_host_allreduce=use_inter_host_allreduce,
                allow_zero_batch_size=allow_zero_batch_size,
                custom_all_reduce=custom_all_reduce,
                use_offsets=use_offsets,
                indices_dtype=indices_dtype,
                offsets_dtype=offsets_dtype,
                lengths_dtype=lengths_dtype,
                sharding_strategy=sharding_strategy,
                atol=atol,
                rtol=rtol,
                rs_awaitable_hook_module=rs_awaitable_hook_module,
            )
        else:
            self._run_multi_process_test(
                callable=callable_fn,
                world_size=world_size,
                local_size=local_size,
                pod_size=pod_size,
                world_size_2D=world_size_2D,
                node_group_size=node_group_size,
                model_class=model_class,
                tables=self.tables if pooling == PoolingType.SUM else self.mean_tables,
                weighted_tables=self.weighted_tables if has_weighted_tables else None,
                embedding_groups=self.embedding_groups,
                sharders=sharders,
                backend=backend,
                optim=EmbOptimType.EXACT_SGD,
                constraints=constraints,
                qcomms_config=qcomms_config,
                variable_batch_size=variable_batch_size,
                apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
                variable_batch_per_feature=variable_batch_per_feature,
                global_constant_batch=global_constant_batch,
                use_inter_host_allreduce=use_inter_host_allreduce,
                allow_zero_batch_size=allow_zero_batch_size,
                custom_all_reduce=custom_all_reduce,
                use_offsets=use_offsets,
                indices_dtype=indices_dtype,
                offsets_dtype=offsets_dtype,
                lengths_dtype=lengths_dtype,
                sharding_strategy=sharding_strategy,
                atol=atol,
                rtol=rtol,
                rs_awaitable_hook_module=rs_awaitable_hook_module,
            )

    def _test_dynamic_sharding(
        self,
        sharders: List[ModuleSharder[nn.Module]],
        backend: str = "gloo",
        world_size: int = 2,
        local_size: Optional[int] = None,
        world_size_2D: Optional[int] = None,
        node_group_size: Optional[int] = None,
        model_class: Type[TestSparseNNBase] = TestSparseNN,
        qcomms_config: Optional[QCommsConfig] = None,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ] = None,
        variable_batch_size: bool = False,
        variable_batch_per_feature: bool = False,
        has_weighted_tables: bool = True,
        global_constant_batch: bool = False,
        pooling: PoolingType = PoolingType.SUM,
        data_type: DataType = DataType.FP32,
        use_inter_host_allreduce: bool = False,
        allow_zero_batch_size: bool = False,
        custom_all_reduce: bool = False,
        use_offsets: bool = False,
        indices_dtype: torch.dtype = torch.int64,
        offsets_dtype: torch.dtype = torch.int64,
        lengths_dtype: torch.dtype = torch.int64,
        # pyrefly: ignore[bad-function-definition]
        sharding_type: ShardingType = None,
        random_seed: int = 0,
        skip_passing_resharding_fqn: bool = False,
    ) -> None:
        """
        Tests the reshard API with dynamic_sharding_test, which creates 2 identical models
        one of which is resharded, and then compares the predictions of the 2 models.
        """
        self._build_tables_and_groups(data_type=data_type)
        constraints = {}
        if sharding_type is not None:
            for table in self.tables:
                name = table.name
                # Default sharding type constraints
                constraints[name] = ParameterConstraints(
                    sharding_types=[sharding_type.value],
                )
                if sharding_type == ShardingType.COLUMN_WISE:
                    constraints[name] = ParameterConstraints(
                        sharding_types=[sharding_type.value],
                        min_partition=4,
                    )

        self._run_multi_process_test(
            callable=dynamic_sharding_test,
            world_size=world_size,
            local_size=local_size,
            world_size_2D=world_size_2D,
            node_group_size=node_group_size,
            model_class=model_class,
            tables=self.tables if pooling == PoolingType.SUM else self.mean_tables,
            weighted_tables=self.weighted_tables if has_weighted_tables else None,
            embedding_groups=self.embedding_groups,
            sharders=sharders,
            backend=backend,
            optim=EmbOptimType.EXACT_SGD,
            constraints=constraints,
            qcomms_config=qcomms_config,
            variable_batch_size=variable_batch_size,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_per_feature=variable_batch_per_feature,
            global_constant_batch=global_constant_batch,
            use_inter_host_allreduce=use_inter_host_allreduce,
            allow_zero_batch_size=allow_zero_batch_size,
            custom_all_reduce=custom_all_reduce,
            use_offsets=use_offsets,
            indices_dtype=indices_dtype,
            offsets_dtype=offsets_dtype,
            lengths_dtype=lengths_dtype,
            random_seed=random_seed,
            sharding_type=sharding_type,
            skip_passing_resharding_fqn=skip_passing_resharding_fqn,
        )


@skip_if_asan_class
class _ModelParallelBase(ModelParallelTestShared):
    # tests will skip if no backend specified
    backend = ""

    @classmethod
    def setUpClass(cls) -> None:
        if cls.backend == "":
            raise unittest.SkipTest("This test class is intentionally skipped.")
        if cls.backend not in ("nccl", "gloo"):
            raise unittest.SkipTest(f"No valid backend specified: {cls.backend}")

    # pyrefly: ignore[bad-override]
    def setUp(self) -> None:
        super().setUp(backend=self.backend)

    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.just(EmbeddingComputeKernel.DENSE.value),
        apply_optimizer_in_backward_config=st.just(None),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
        # TODO - need to enable optimizer overlapped behavior for data_parallel tables
    )
    @settings(verbosity=Verbosity.verbose, max_examples=2, deadline=None)
    def test_sharding_dp(
        self,
        sharder_type: str,
        kernel_type: str,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        data_type: DataType,
    ) -> None:
        sharding_type = ShardingType.DATA_PARALLEL.value
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(sharder_type, sharding_type, kernel_type),
            ],
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            data_type=data_type,
        )

    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
        allow_zero_batch_size=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=6, deadline=None)
    def test_sharding_cw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        data_type: DataType,
        allow_zero_batch_size: bool,
    ) -> None:
        assume(
            self.device != torch.device("cpu")
            or kernel_type == EmbeddingComputeKernel.FUSED.value
        )

        sharding_type = ShardingType.COLUMN_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    sharding_type,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            backend=self.backend,
            qcomms_config=qcomms_config,
            constraints={
                table_name: ParameterConstraints(min_partition=4)
                for table_name in self.table_names
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            data_type=data_type,
            allow_zero_batch_size=allow_zero_batch_size,
        )

    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_sharding_twcw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        data_type: DataType,
    ) -> None:
        assume(
            self.device != torch.device("cpu")
            or kernel_type == EmbeddingComputeKernel.FUSED.value
        )

        sharding_type = ShardingType.TABLE_COLUMN_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    sharding_type,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            backend=self.backend,
            qcomms_config=qcomms_config,
            constraints={
                table_name: ParameterConstraints(min_partition=4)
                for table_name in self.table_names
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            data_type=data_type,
        )

    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                # None,
                QCommsConfig(
                    forward_precision=CommType.FP16,
                    backward_precision=CommType.BF16,
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_sharding_tw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        data_type: DataType,
    ) -> None:
        assume(
            self.device != torch.device("cpu")
            or kernel_type == EmbeddingComputeKernel.FUSED.value
        )

        sharding_type = ShardingType.TABLE_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    sharding_type,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            backend=self.backend,
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            data_type=data_type,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.COLUMN_WISE.value),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
        is_jk_enabled=st.just(True),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=4, deadline=None)
    def test_sharding_multiple_kernels(
        self,
        sharding_type: str,
        data_type: DataType,
        is_jk_enabled: bool,
    ) -> None:
        # prefetch_pipeline is neeeded to enable multiple kernels
        fused_params = {"prefetch_pipeline": True}
        constraints = {
            table_name: ParameterConstraints(
                min_partition=4,
                compute_kernels=(
                    [EmbeddingComputeKernel.FUSED.value]
                    if i % 2 == 0
                    else [EmbeddingComputeKernel.FUSED_UVM_CACHING.value]
                ),
                sharding_types=[sharding_type],
            )
            for i, table_name in enumerate(self.table_names)
        }

        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingBagCollectionSharder(fused_params=fused_params)],
            backend=self.backend,
            constraints=constraints,
            variable_batch_per_feature=True,
            has_weighted_tables=False,
            data_type=data_type,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.COLUMN_WISE.value),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=4, deadline=None)
    def test_sharding_multiple_kernels_concat_merge(
        self,
        sharding_type: str,
        data_type: DataType,
    ) -> None:
        fused_params = {"prefetch_pipeline": True}
        constraints = {
            table_name: ParameterConstraints(
                min_partition=4,
                compute_kernels=(
                    [EmbeddingComputeKernel.FUSED.value]
                    if i % 2 == 0
                    else [EmbeddingComputeKernel.FUSED_UVM_CACHING.value]
                ),
                sharding_types=[sharding_type],
            )
            for i, table_name in enumerate(self.table_names)
        }

        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingBagCollectionSharder(fused_params=fused_params)],
            backend=self.backend,
            constraints=constraints,
            variable_batch_per_feature=True,
            has_weighted_tables=False,
            data_type=data_type,
            test_callable=sharding_single_rank_test_concat_vbe_merge,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 4,
        "Not enough GPUs, this test requires at least four GPUs",
    )
    @given(
        sharder_type=st.sampled_from(
            [
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM, PoolingType.MEAN]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=1, deadline=None)
    def test_sharding_grid(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
    ) -> None:
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    ShardingType.GRID_SHARD.value,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            world_size=4,
            local_size=2,
            backend=self.backend,
            qcomms_config=qcomms_config,
            constraints={
                "table_0": ParameterConstraints(
                    min_partition=8, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_1": ParameterConstraints(
                    min_partition=12, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_2": ParameterConstraints(
                    min_partition=16, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_3": ParameterConstraints(
                    min_partition=20, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_4": ParameterConstraints(
                    min_partition=8, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_5": ParameterConstraints(
                    min_partition=12, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "weighted_table_0": ParameterConstraints(
                    min_partition=8, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "weighted_table_1": ParameterConstraints(
                    min_partition=12, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 8,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharder_type=st.sampled_from(
            [
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM, PoolingType.MEAN]),
    )
    @example(
        sharder_type=SharderType.EMBEDDING_BAG_COLLECTION.value,
        kernel_type=EmbeddingComputeKernel.FUSED.value,
        qcomms_config=None,
        apply_optimizer_in_backward_config=None,
        pooling=PoolingType.SUM,
    )
    @settings(verbosity=Verbosity.verbose, max_examples=1, deadline=None)
    def test_sharding_grid_8gpu(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
    ) -> None:
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    ShardingType.GRID_SHARD.value,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            world_size=8,
            local_size=2,
            backend=self.backend,
            test_callable=_sharding_single_rank_test_with_nccl_timeout,
            qcomms_config=qcomms_config,
            constraints={
                "table_0": ParameterConstraints(
                    min_partition=8, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_1": ParameterConstraints(
                    min_partition=12, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_2": ParameterConstraints(
                    min_partition=8, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_3": ParameterConstraints(
                    min_partition=10, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_4": ParameterConstraints(
                    min_partition=4, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "table_5": ParameterConstraints(
                    min_partition=6, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "weighted_table_0": ParameterConstraints(
                    min_partition=2, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
                "weighted_table_1": ParameterConstraints(
                    min_partition=3, sharding_types=[ShardingType.GRID_SHARD.value]
                ),
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        dtype=st.sampled_from([torch.int32, torch.int64]),
        use_offsets=st.booleans(),
        sharder_type=st.sampled_from(
            [
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ],
        ),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=2, deadline=None)
    def test_sharding_diff_table_index_type(
        self,
        dtype: torch.dtype,
        use_offsets: bool,
        sharder_type: str,
        kernel_type: str,
    ) -> None:
        """
        Test that the model correctly handles input indices and offsets
        with both int32 and int64 data types.
        """
        sharders = [
            cast(
                ModuleSharder[nn.Module],
                create_test_sharder(
                    sharder_type=sharder_type,
                    sharding_type=ShardingType.ROW_WISE.value,  # or any other relevant sharding type
                    kernel_type=kernel_type,
                    device=self.device,
                ),
            ),
        ]
        # TODO - how to pass dtype so that sampled data uses different type indices/offsets?
        self._test_sharding(
            sharders=sharders,
            backend=self.backend,
            apply_optimizer_in_backward_config=None,
            variable_batch_size=False,
            pooling=PoolingType.SUM,
            use_offsets=use_offsets,
            indices_dtype=dtype,
            offsets_dtype=dtype,
            lengths_dtype=dtype,
        )


# pyrefly: ignore [invalid-inheritance]
class _ModelParallelNonGlooBase(_ModelParallelBase):
    """
    Sharding tests that Gloo does not support: the Gloo `reduce_scatter_base`
    fallback does not support `async_op=True`, and FBGEMM `bounds_check_indices`
    on CPU does not support variable batch sizes. The Gloo test classes inherit
    `_ModelParallelBase` directly so these tests are never listed for them.
    """

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM, PoolingType.MEAN]),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=6, deadline=None)
    def test_sharding_rw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        data_type: DataType,
    ) -> None:
        sharding_type = ShardingType.ROW_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )

        self._test_sharding(
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    create_test_sharder(
                        sharder_type,
                        sharding_type,
                        kernel_type,
                        qcomms_config=qcomms_config,
                        device=self.device,
                    ),
                ),
            ],
            qcomms_config=qcomms_config,
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            data_type=data_type,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        sharder_type=st.sampled_from(
            [
                # SharderType.EMBEDDING_BAG.value,
                SharderType.EMBEDDING_BAG_COLLECTION.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                # None,
                QCommsConfig(
                    forward_precision=CommType.FP16,
                    backward_precision=CommType.BF16,
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
                    "embeddings": (torch.optim.SGD, {"lr": 0.2}),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM, PoolingType.MEAN]),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_sharding_twrw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        data_type: DataType,
    ) -> None:
        sharding_type = ShardingType.TABLE_ROW_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type,
                    sharding_type,
                    kernel_type,
                    qcomms_config=qcomms_config,
                    device=self.device,
                ),
            ],
            backend=self.backend,
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.COLUMN_WISE.value,
                ShardingType.ROW_WISE.value,
                ShardingType.DATA_PARALLEL.value,
            ]
        ),
        global_constant_batch=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM, PoolingType.MEAN]),
        data_type=st.sampled_from([DataType.FP32, DataType.FP16]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=10, deadline=None)
    def test_sharding_variable_batch(
        self,
        sharding_type: str,
        global_constant_batch: bool,
        pooling: PoolingType,
        data_type: DataType,
    ) -> None:
        kernel = (
            EmbeddingComputeKernel.DENSE.value
            if sharding_type == ShardingType.DATA_PARALLEL.value
            else EmbeddingComputeKernel.FUSED.value
        )
        self._test_sharding(
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                create_test_sharder(
                    sharder_type=SharderType.EMBEDDING_BAG_COLLECTION.value,
                    sharding_type=sharding_type,
                    kernel_type=kernel,
                    device=self.device,
                ),
            ],
            backend=self.backend,
            constraints={
                table_name: ParameterConstraints(min_partition=4)
                for table_name in self.table_names
            },
            variable_batch_per_feature=True,
            has_weighted_tables=False,
            global_constant_batch=global_constant_batch,
            pooling=pooling,
            data_type=data_type,
        )
