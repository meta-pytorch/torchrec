#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from typing import Any, cast, Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from hypothesis import (
    assume,
    example,
    given,
    Phase,
    settings,
    strategies as st,
    Verbosity,
)
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.fbgemm_qcomm_codec import CommType, QCommsConfig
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
from torchrec.distributed.test_utils.test_model import (
    TestMixedEmbeddingSparseArch,
    TestSparseNNBase,
)
from torchrec.distributed.test_utils.test_model_parallel import ModelParallelTestShared
from torchrec.distributed.test_utils.test_sharding import (
    create_test_sharder,
    SharderType,
    sharding_single_rank_test,
)
from torchrec.distributed.tests.test_sequence_model import (
    TestEmbeddingCollectionSharder,
    TestSequenceSparseNN,
)
from torchrec.distributed.types import (
    DMPCollectionConfig,
    ModuleSharder,
    ShardingStrategy,
    ShardingType,
)
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.test_utils import cuda_device_count, skip_if_asan_class


CUDA_DEVICE_COUNT: int = cuda_device_count()


@skip_if_asan_class
class TestEmbeddingBagCollection2DParallel(ModelParallelTestShared):
    """
    Tests for 2D parallelism of embeddingbagcollection tables
    """

    WORLD_SIZE = 8
    WORLD_SIZE_2D = 4

    def setUp(self, backend: str = "nccl") -> None:
        super().setUp(backend=backend)

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                # QCommsConfig(
                #     forward_precision=CommType.FP16, backward_precision=CommType.BF16
                # ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                # None,
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_cw_2D(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.COLUMN_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                # None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_tw_2D(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.TABLE_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            node_group_size=self.WORLD_SIZE_2D // 2,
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
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
                # QCommsConfig(
                #     forward_precision=CommType.FP16, backward_precision=CommType.BF16
                # ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                # None,
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
        variable_batch_per_feature=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    @example(
        sharder_type=SharderType.EMBEDDING_BAG_COLLECTION.value,
        kernel_type=EmbeddingComputeKernel.FUSED.value,
        qcomms_config=None,
        apply_optimizer_in_backward_config={
            "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
        },
        pooling=PoolingType.SUM,
        use_inter_host_allreduce=False,
        custom_all_reduce=False,
        variable_batch_per_feature=True,
    )
    @example(
        sharder_type=SharderType.EMBEDDING_BAG_COLLECTION.value,
        kernel_type=EmbeddingComputeKernel.FUSED.value,
        qcomms_config=None,
        apply_optimizer_in_backward_config={
            "embedding_bags": (torch.optim.SGD, {"lr": 0.01}),
        },
        pooling=PoolingType.SUM,
        use_inter_host_allreduce=False,
        custom_all_reduce=False,
        variable_batch_per_feature=False,
    )
    def test_sharding_grid_2D(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
        variable_batch_per_feature: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.GRID_SHARD.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            node_group_size=self.WORLD_SIZE // 4,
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
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            variable_batch_per_feature=variable_batch_per_feature,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                # None,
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
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_rw_2D(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if self.backend == "gloo":
            self.skipTest(
                "Gloo reduce_scatter_base fallback not supported with async_op=True"
            )

        sharding_type = ShardingType.ROW_WISE.value
        assume(
            sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value
            or not variable_batch_size
        )

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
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
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                # None,
                QCommsConfig(
                    forward_precision=CommType.FP16, backward_precision=CommType.BF16
                ),
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                None,
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_twrw_2D(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.TABLE_ROW_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            node_group_size=self.WORLD_SIZE // 4,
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
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
        )


@skip_if_asan_class
class TestEmbeddingCollection2DParallel(MultiProcessTestBase):
    """
    Tests for 2D parallelism of embeddingcollection tables
    """

    WORLD_SIZE = 8
    WORLD_SIZE_2D = 4

    def setUp(self) -> None:
        super().setUp()

        num_features = 4
        shared_features = 2

        initial_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 11,
                embedding_dim=16,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_features)
        ]

        shared_features_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 11,
                embedding_dim=16,
                name="table_" + str(i + num_features),
                feature_names=["feature_" + str(i)],
            )
            for i in range(shared_features)
        ]

        self.tables = initial_tables + shared_features_tables
        self.shared_features = [f"feature_{i}" for i in range(shared_features)]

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

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.ROW_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_ec_rw_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            atol=1e-4,
            rtol=1e-4,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.COLUMN_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_ec_cw_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            atol=1e-4,
            rtol=1e-4,
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.TABLE_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_ec_tw_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            atol=1e-4,
            rtol=1e-4,
        )

    def _test_sharding(
        self,
        sharders: List[TestEmbeddingCollectionSharder],
        backend: str = "gloo",
        world_size: int = 2,
        world_size_2D: int = 1,
        local_size: Optional[int] = None,
        node_group_size: Optional[int] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        model_class: Type[TestSparseNNBase] = TestSequenceSparseNN,
        qcomms_config: Optional[QCommsConfig] = None,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ] = None,
        variable_batch_size: bool = False,
        variable_batch_per_feature: bool = False,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
    ) -> None:
        self._run_multi_process_test(
            callable=sharding_single_rank_test,
            world_size=world_size,
            world_size_2D=world_size_2D,
            local_size=local_size,
            model_class=model_class,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            sharders=sharders,
            optim=EmbOptimType.EXACT_SGD,
            backend=backend,
            constraints=constraints,
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            variable_batch_per_feature=variable_batch_per_feature,
            global_constant_batch=True,
            atol=atol,
            rtol=rtol,
        )


class TestDynamic2DParallel(MultiProcessTestBase):
    """
    Tests for dynamic 2D parallelism
    """

    WORLD_SIZE = 8
    WORLD_SIZE_2D = 4

    def setUp(self) -> None:
        super().setUp()

        num_ec_features = 2
        num_ebc_features = 2
        num_features = num_ec_features + num_ebc_features

        ec_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 11,
                embedding_dim=16,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_ec_features)
        ]

        ebc_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 2) * 8,
                name="table_" + str(i + num_ec_features),
                feature_names=["feature_" + str(i)],
                data_type=DataType.FP32,
            )
            for i in range(num_features)
        ]

        self.tables = ec_tables + ebc_tables

        self.embedding_groups = {
            "group_0": [
                (feature) for table in self.tables for feature in table.feature_names
            ]
        }

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.ROW_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_sharding_dynamic_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )

        # add sharding plan for embedding collection later
        ec_submodule_config = DMPCollectionConfig(
            module=EmbeddingCollection,
            sharding_group_size=2,
            # pyrefly: ignore[bad-argument-type]
            plan=None,
        )

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    create_test_sharder(
                        SharderType.EMBEDDING_BAG_COLLECTION.value,
                        sharding_type,
                        kernel_type,
                        qcomms_config=qcomms_config,
                        device=torch.device("cuda"),
                    ),
                ),
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            submodule_configs=[ec_submodule_config],
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.ROW_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_dynamic_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )

        # add sharding plan for embedding collection later
        ec_submodule_config = DMPCollectionConfig(
            module=EmbeddingCollection,
            sharding_group_size=2,
            # pyrefly: ignore[bad-argument-type]
            plan=None,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
        )

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    create_test_sharder(
                        SharderType.EMBEDDING_BAG_COLLECTION.value,
                        sharding_type,
                        kernel_type,
                        qcomms_config=qcomms_config,
                        device=torch.device("cuda"),
                    ),
                ),
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            submodule_configs=[ec_submodule_config],
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="ebc",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.ROW_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_partially_fully_sharded_dynamic_2D(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )

        # add sharding plan for embedding collection later
        ec_submodule_config = DMPCollectionConfig(
            module=EmbeddingCollection,
            sharding_group_size=2,
            # pyrefly: ignore[bad-argument-type]
            plan=None,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,  # only apply fully sharded to EC tables
        )

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    create_test_sharder(
                        SharderType.EMBEDDING_BAG_COLLECTION.value,
                        sharding_type,
                        kernel_type,
                        qcomms_config=qcomms_config,
                        device=torch.device("cuda"),
                    ),
                ),
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            submodule_configs=[ec_submodule_config],
            sharding_strategy=ShardingStrategy.DEFAULT,
        )

    def _test_sharding(
        self,
        sharders: List[TestEmbeddingCollectionSharder],
        backend: str = "gloo",
        world_size: int = 2,
        world_size_2D: int = 1,
        local_size: Optional[int] = None,
        node_group_size: Optional[int] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        model_class: Type[TestSparseNNBase] = TestMixedEmbeddingSparseArch,
        qcomms_config: Optional[QCommsConfig] = None,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ] = None,
        variable_batch_size: bool = False,
        variable_batch_per_feature: bool = False,
        submodule_configs: Optional[List[DMPCollectionConfig]] = None,
        sharding_strategy: ShardingStrategy = ShardingStrategy.DEFAULT,
        rs_awaitable_hook_module: Optional[str] = None,
    ) -> None:
        self._run_multi_process_test(
            callable=sharding_single_rank_test,
            world_size=world_size,
            world_size_2D=world_size_2D,
            local_size=local_size,
            model_class=model_class,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            sharders=sharders,
            optim=EmbOptimType.EXACT_SGD,
            backend=backend,
            constraints=constraints,
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            variable_batch_per_feature=variable_batch_per_feature,
            global_constant_batch=True,
            submodule_configs=submodule_configs,
            sharding_strategy=sharding_strategy,
            rs_awaitable_hook_module=rs_awaitable_hook_module,
        )


class TestFullySharded2DEBCParallel(ModelParallelTestShared):
    """
    Tests for hybrid sharded 2D parallelism
    """

    WORLD_SIZE = 8
    WORLD_SIZE_2D = 4

    def setUp(self, backend: str = "nccl") -> None:
        super().setUp(backend=backend)

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_cw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.COLUMN_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_rw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.ROW_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_twrw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.TABLE_ROW_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            node_group_size=self.WORLD_SIZE // 4,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_tw(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.TABLE_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            node_group_size=self.WORLD_SIZE_2D // 2,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 5,
        "Not enough GPUs, this test requires at least six GPUs",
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
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                EmbeddingComputeKernel.FUSED_UVM.value,
            ],
        ),
        qcomms_config=st.sampled_from(
            [
                None,
            ]
        ),
        apply_optimizer_in_backward_config=st.sampled_from(
            [
                {
                    "embedding_bags": (
                        torch.optim.SGD,
                        {
                            "lr": 0.01,
                        },
                    ),
                },
            ]
        ),
        variable_batch_size=st.booleans(),
        pooling=st.sampled_from([PoolingType.SUM]),
        use_inter_host_allreduce=st.booleans(),
        custom_all_reduce=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=1, deadline=None)
    def test_fully_sharded_cw_uneven(
        self,
        sharder_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
        pooling: PoolingType,
        use_inter_host_allreduce: bool,
        custom_all_reduce: bool,
    ) -> None:
        if (
            self.device == torch.device("cpu")
            and kernel_type != EmbeddingComputeKernel.FUSED.value
        ):
            self.skipTest("CPU does not support uvm.")

        sharding_type = ShardingType.COLUMN_WISE.value
        assume(sharder_type == SharderType.EMBEDDING_BAG_COLLECTION.value)

        self._test_sharding(
            world_size=6,
            world_size_2D=2,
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
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            backend=self.backend,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            pooling=pooling,
            use_inter_host_allreduce=use_inter_host_allreduce,
            custom_all_reduce=custom_all_reduce,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )


@skip_if_asan_class
class TestFullySharded2DECParallel(MultiProcessTestBase):
    """
    Tests for fully sharded 2D parallelism of embeddingcollection tables
    """

    WORLD_SIZE = 8
    WORLD_SIZE_2D = 4

    def setUp(self) -> None:
        super().setUp()

        num_features = 4
        shared_features = 2

        initial_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 11,
                embedding_dim=16,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_features)
        ]

        shared_features_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 11,
                embedding_dim=16,
                name="table_" + str(i + num_features),
                feature_names=["feature_" + str(i)],
            )
            for i in range(shared_features)
        ]

        self.tables = initial_tables + shared_features_tables
        self.shared_features = [f"feature_{i}" for i in range(shared_features)]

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

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.COLUMN_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_sequence_cw(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.ROW_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_sequence_rw(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 7,
        "Not enough GPUs, this test requires at least eight GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.TABLE_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=1,
        deadline=None,
        phases=[Phase.explicit, Phase.generate, Phase.target],
    )
    def test_fully_sharded_sequence_tw(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    @unittest.skipIf(
        CUDA_DEVICE_COUNT <= 5,
        "Not enough GPUs, this test requires at least six GPUs",
    )
    @given(
        sharding_type=st.just(ShardingType.COLUMN_WISE.value),
        kernel_type=st.sampled_from(
            [
                # EmbeddingComputeKernel.DENSE.value,
                EmbeddingComputeKernel.FUSED.value,
            ]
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
    )
    @settings(verbosity=Verbosity.verbose, max_examples=1, deadline=None)
    def test_fully_sharded_sequence_cw_uneven(
        self,
        sharding_type: str,
        kernel_type: str,
        qcomms_config: Optional[QCommsConfig],
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ],
        variable_batch_size: bool,
    ) -> None:
        assume(
            apply_optimizer_in_backward_config is None
            or kernel_type != EmbeddingComputeKernel.DENSE.value
        )
        self._test_sharding(
            world_size=6,
            world_size_2D=2,
            sharders=[
                TestEmbeddingCollectionSharder(
                    sharding_type=sharding_type,
                    kernel_type=kernel_type,
                    qcomms_config=qcomms_config,
                )
            ],
            backend="nccl",
            qcomms_config=qcomms_config,
            constraints={
                table.name: ParameterConstraints(min_partition=4)
                for table in self.tables
            },
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            rs_awaitable_hook_module="sparse",
        )

    def _test_sharding(
        self,
        sharders: List[TestEmbeddingCollectionSharder],
        backend: str = "gloo",
        world_size: int = 2,
        world_size_2D: int = 1,
        local_size: Optional[int] = None,
        node_group_size: Optional[int] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        model_class: Type[TestSparseNNBase] = TestSequenceSparseNN,
        qcomms_config: Optional[QCommsConfig] = None,
        apply_optimizer_in_backward_config: Optional[
            Dict[str, Tuple[Type[torch.optim.Optimizer], Dict[str, Any]]]
        ] = None,
        variable_batch_size: bool = False,
        variable_batch_per_feature: bool = False,
        sharding_strategy: ShardingStrategy = ShardingStrategy.DEFAULT,
        rs_awaitable_hook_module: Optional[str] = None,
    ) -> None:
        self._run_multi_process_test(
            callable=sharding_single_rank_test,
            world_size=world_size,
            world_size_2D=world_size_2D,
            local_size=local_size,
            model_class=model_class,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            sharders=sharders,
            optim=EmbOptimType.EXACT_SGD,
            backend=backend,
            constraints=constraints,
            qcomms_config=qcomms_config,
            apply_optimizer_in_backward_config=apply_optimizer_in_backward_config,
            variable_batch_size=variable_batch_size,
            variable_batch_per_feature=variable_batch_per_feature,
            global_constant_batch=True,
            sharding_strategy=sharding_strategy,
            rs_awaitable_hook_module=rs_awaitable_hook_module,
        )


def _test_submodule_pg_reuse(
    rank: int,
    world_size: int,
    world_size_2D: int,
    tables: List[Any],
    embedding_groups: Dict[str, List[str]],
    submodule_sharding_group_size: int,
    expect_pg_reuse: bool,
    backend: str = "nccl",
) -> None:
    """Worker that builds a 2D DMPCollection with a FULLY_SHARDED top-level model
    plus a DEFAULT-strategy EmbeddingCollection submodule, then asserts whether the
    submodule context reuses the default context's process groups.

    Reuse is expected iff the submodule resolves to the same 2D topology as the
    top-level (same sharding group size and inter-host-allreduce setting).
    """
    with MultiProcessContext(rank, world_size, backend) as ctx:
        assert ctx.pg is not None
        constraints = {
            table.name: ParameterConstraints(min_partition=2) for table in tables
        }
        local_model = TestMixedEmbeddingSparseArch(
            tables=tables,
            embedding_groups=embedding_groups,
            dense_device=ctx.device,
            sparse_device=torch.device("meta"),
            device=torch.device("meta"),
        )

        ebc_sharder = cast(
            ModuleSharder[nn.Module],
            create_test_sharder(
                SharderType.EMBEDDING_BAG_COLLECTION.value,
                ShardingType.ROW_WISE.value,
                EmbeddingComputeKernel.FUSED.value,
                device=ctx.device,
            ),
        )
        sharders: List[ModuleSharder[nn.Module]] = [ebc_sharder]

        # Top-level plan over the 2D sharding group (EBC tables only).
        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=world_size_2D,
                compute_device=ctx.device.type,
                local_world_size=world_size_2D,
            ),
            constraints=constraints,
        )
        plan = planner.collective_plan(local_model, sharders, ctx.pg)

        # DEFAULT-strategy submodule for the EmbeddingCollection tables.
        ec_submodule_config = DMPCollectionConfig(
            module=EmbeddingCollection,
            sharding_group_size=submodule_sharding_group_size,
            # pyrefly: ignore[bad-argument-type]
            plan=None,
            sharding_strategy=ShardingStrategy.DEFAULT,
            reuse_process_groups=True,
        )
        ec_sharder = cast(
            ModuleSharder[nn.Module],
            TestEmbeddingCollectionSharder(
                sharding_type=ShardingType.ROW_WISE.value,
                kernel_type=EmbeddingComputeKernel.FUSED.value,
            ),
        )
        sub_planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=submodule_sharding_group_size,
                compute_device=ctx.device.type,
                local_world_size=submodule_sharding_group_size,
            ),
            constraints=constraints,
        )
        ec_submodule_config.plan = sub_planner.collective_plan(
            local_model, [ec_sharder], ctx.pg
        )
        sharders.append(ec_sharder)

        dmpc = DMPCollection(
            module=local_model,
            sharding_group_size=world_size_2D,
            world_size=world_size,
            global_pg=ctx.pg,
            node_group_size=world_size_2D,
            plan=plan,
            sharders=sharders,
            device=ctx.device,
            use_inter_host_allreduce=False,
            submodule_configs=[ec_submodule_config],
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
        )

        default_ctx = dmpc._default_ctx
        sub_ctx = dmpc._submodule_ctxs[0]

        # Strategy must remain per-context regardless of pg sharing.
        assert default_ctx.sharding_strategy == ShardingStrategy.FULLY_SHARDED
        assert sub_ctx.sharding_strategy == ShardingStrategy.DEFAULT

        if expect_pg_reuse:
            assert (
                sub_ctx.sharding_pg is default_ctx.sharding_pg
            ), "expected submodule to reuse the default context's sharding_pg"
            assert (
                sub_ctx.replica_pg is default_ctx.replica_pg
            ), "expected submodule to reuse the default context's replica_pg"
            assert (
                sub_ctx.device_mesh is default_ctx.device_mesh
            ), "expected submodule to reuse the default context's device_mesh"
        else:
            assert (
                sub_ctx.sharding_pg is not default_ctx.sharding_pg
            ), "expected submodule with a different topology to get its own sharding_pg"
            assert (
                sub_ctx.replica_pg is not default_ctx.replica_pg
            ), "expected submodule with a different topology to get its own replica_pg"
            assert (
                sub_ctx.device_mesh is not default_ctx.device_mesh
            ), "expected submodule with a different topology to get its own device_mesh"


class TestDynamic2DSubmodulePgReuse(MultiProcessTestBase):
    """Tests that 2D submodule contexts reuse process groups when their topology
    matches the top-level, instead of spawning duplicate communicators over an
    identical rank set."""

    WORLD_SIZE = 4
    WORLD_SIZE_2D = 2

    def setUp(self, backend: str = "nccl") -> None:
        super().setUp()
        self.backend = backend

        ec_tables = [
            EmbeddingConfig(
                num_embeddings=(i + 1) * 16,
                embedding_dim=16,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]
        ebc_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 16,
                embedding_dim=16,
                name="table_" + str(i + 2),
                feature_names=["feature_" + str(i + 2)],
                data_type=DataType.FP32,
            )
            for i in range(2)
        ]
        self.tables = ec_tables + ebc_tables
        self.embedding_groups = {
            "group_0": [
                feature for table in self.tables for feature in table.feature_names
            ]
        }

    @unittest.skipIf(
        torch.cuda.device_count() < 4,
        "Not enough GPUs, this test requires at least four GPUs",
    )
    def test_submodule_reuses_pg_when_topology_matches(self) -> None:
        self._run_multi_process_test(
            callable=_test_submodule_pg_reuse,
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            # Same sharding group size as the top-level -> reuse.
            submodule_sharding_group_size=self.WORLD_SIZE_2D,
            expect_pg_reuse=True,
            backend=self.backend,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 4,
        "Not enough GPUs, this test requires at least four GPUs",
    )
    def test_submodule_gets_own_pg_when_topology_differs(self) -> None:
        self._run_multi_process_test(
            callable=_test_submodule_pg_reuse,
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            # Different sharding group size -> distinct process groups.
            submodule_sharding_group_size=self.WORLD_SIZE,
            expect_pg_reuse=False,
            backend=self.backend,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 4,
        "Not enough GPUs, this test requires at least four GPUs",
    )
    def test_submodule_reuses_pg_training_step(self) -> None:
        ec_submodule_config = DMPCollectionConfig(
            module=EmbeddingCollection,
            sharding_group_size=self.WORLD_SIZE_2D,
            # pyrefly: ignore[bad-argument-type]
            plan=None,
            sharding_strategy=ShardingStrategy.DEFAULT,
            reuse_process_groups=True,
        )
        self._run_multi_process_test(
            callable=sharding_single_rank_test,
            world_size=self.WORLD_SIZE,
            world_size_2D=self.WORLD_SIZE_2D,
            model_class=TestMixedEmbeddingSparseArch,
            tables=self.tables,
            embedding_groups=self.embedding_groups,
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    create_test_sharder(
                        SharderType.EMBEDDING_BAG_COLLECTION.value,
                        ShardingType.ROW_WISE.value,
                        EmbeddingComputeKernel.FUSED.value,
                        device=torch.device("cuda"),
                    ),
                ),
            ],
            optim=EmbOptimType.EXACT_SGD,
            backend=self.backend,
            constraints={
                table.name: ParameterConstraints(min_partition=2)
                for table in self.tables
            },
            global_constant_batch=True,
            submodule_configs=[ec_submodule_config],
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
        )
