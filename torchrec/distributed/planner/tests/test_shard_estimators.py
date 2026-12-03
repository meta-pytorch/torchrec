#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
import unittest
from typing import cast, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, Mock, patch

import torch
import torchrec.optim as trec_optim
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    EmbeddingLocation,
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs_registry,
    QCommsConfig,
)
from torchrec.distributed.planner.constants import (
    BATCH_SIZE,
    CROSS_NODE_BANDWIDTH,
    DEFAULT_PERF_ESTIMATOR,
    INTRA_NODE_BANDWIDTH,
)
from torchrec.distributed.planner.enumerators import EmbeddingEnumerator
from torchrec.distributed.planner.estimator import EmbeddingPerfEstimatorFactory
from torchrec.distributed.planner.planners import to_sharding_plan
from torchrec.distributed.planner.shard_estimators import (
    _calculate_intnbit_weight_sizes,
    _calculate_quantized_weight_bytes,
    _calculate_shard_io_sizes,
    _calculate_storage_specific_sizes,
    _maybe_charge_weights_to_ddr,
    _validate_io_sizes,
    _validate_perf,
    EmbeddingOffloadStats,
    EmbeddingStorageEstimator,
)
from torchrec.distributed.planner.types import (
    BasicCommsBandwidths,
    ParameterConstraints,
    Perf,
    Shard,
    SharderData,
    ShardingOption,
    Storage,
    Topology,
)
from torchrec.distributed.quant_embeddingbag import QuantEmbeddingBagCollectionSharder
from torchrec.distributed.test_utils.emb_sharder import TestEBCSharder
from torchrec.distributed.test_utils.infer_utils import quantize
from torchrec.distributed.test_utils.test_model import TestSparseNN
from torchrec.distributed.tests.test_sequence_model import TestSequenceSparseNN
from torchrec.distributed.types import (
    CacheParams,
    CacheStatistics,
    compute_storage_usage,
    EmbeddingModuleShardingPlan,
    get_tensor_size_bytes,
    KeyValueParams,
    ModuleSharder,
    MultiPassPrefetchConfig,
    PipelineType,
    ShardingType,
    StorageUsageType,
)
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingBagConfig,
    EmbeddingConfig,
)


@patch(
    "torchrec.distributed.utils.is_planner_per_shard_input_dist_estimate_enabled",
    new=Mock(return_value=True),
)
class TestEmbeddingPerfEstimator(unittest.TestCase):
    def setUp(self) -> None:
        self.topology = Topology(world_size=2, compute_device="cuda")
        self.estimator = EmbeddingPerfEstimatorFactory.create(
            DEFAULT_PERF_ESTIMATOR, topology=self.topology
        )
        self.enumerator = EmbeddingEnumerator(
            topology=self.topology, batch_size=BATCH_SIZE, estimator=self.estimator
        )
        self._sharding_types = [x.value for x in ShardingType]

    def test_basic_comms_bandwidth(self) -> None:
        # Ensure the generalized comms setup is identical if we use BasicComms with defaults.
        topology2 = Topology(
            world_size=2,
            compute_device="cuda",
            generalized_comms_bandwidths=BasicCommsBandwidths(),
        )

        self.assertEqual(topology2.inter_host_bw, self.topology.inter_host_bw)
        self.assertEqual(topology2.intra_host_bw, self.topology.intra_host_bw)

        # Ensure the generalized comms setup is identical if we pass defaults to bw.
        topology3 = Topology(
            world_size=2,
            compute_device="cuda",
            intra_host_bw=INTRA_NODE_BANDWIDTH,
            inter_host_bw=CROSS_NODE_BANDWIDTH,
        )

        self.assertEqual(topology3.inter_host_bw, self.topology.inter_host_bw)
        self.assertEqual(topology3.intra_host_bw, self.topology.intra_host_bw)

    def test_1_table_perf(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        """
        GRID_SHARD only is available if specified by user in parameter constraints, however,
        adding parameter constraints does not work because of the non deterministic nature of
        _filter_sharding_types (set & set) operation when constraints are present, we mock the
        call to _filter_sharding_types to ensure the order of the sharding types list is always
        the same.
        """
        self.enumerator._filter_sharding_types = MagicMock(
            return_value=self._sharding_types
        )
        sharding_options = self.enumerator.enumerate(
            module=model,
            sharders=[
                cast(ModuleSharder[torch.nn.Module], EmbeddingBagCollectionSharder())
            ],
        )

        expected_perfs = {
            ("dense", "data_parallel"): [
                Perf(
                    fwd_compute=9.356002212235228e-05,
                    fwd_comms=0,
                    bwd_compute=0.00018712004424470456,
                    bwd_comms=0.000225593945387348,
                ),
                Perf(
                    fwd_compute=9.356002212235228e-05,
                    fwd_comms=0,
                    bwd_compute=0.00018712004424470456,
                    bwd_comms=0.000225593945387348,
                ),
            ],
            ("fused", "table_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "table_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "table_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused", "column_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "column_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "column_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused", "table_column_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "table_column_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "table_column_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused", "row_wise"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "row_wise"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "row_wise"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused", "table_row_wise"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "table_row_wise"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "table_row_wise"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            # grid_shard is the same as table_row_wise
            ("fused", "grid_shard"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "grid_shard"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "grid_shard"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
        }

        perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [shard.perf for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        self.assertEqual(expected_perfs, perfs)

    def test_1_weighted_table_perf(self) -> None:
        """
        Test perf estimation for a single weighted table.
        Weighted tables have additional overhead for processing per-sample weights
        during backward computation (bwd_grad_indice_weights_kernel).
        """
        weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="weighted_table_0",
                feature_names=["weighted_feature_0"],
            )
        ]
        model = TestSparseNN(tables=[], weighted_tables=weighted_tables)
        """
        GRID_SHARD only is available if specified by user in parameter constraints, however,
        adding parameter constraints does not work because of the non deterministic nature of
        _filter_sharding_types (set & set) operation when constraints are present, we mock the
        call to _filter_sharding_types to ensure the order of the sharding types list is always
        the same.
        """
        self.enumerator._filter_sharding_types = MagicMock(
            return_value=self._sharding_types
        )
        sharding_options = self.enumerator.enumerate(
            module=model,
            sharders=[
                cast(ModuleSharder[torch.nn.Module], EmbeddingBagCollectionSharder())
            ],
        )

        # Weighted tables should have higher bwd_compute due to bwd_grad_indice_weights_kernel
        expected_perfs = {
            ("dense", "data_parallel"): [
                Perf(
                    fwd_compute=0.00010206547867892977,
                    fwd_comms=0,
                    bwd_compute=0.00031640298390468225,
                    bwd_comms=0.000225593945387348,
                ),
                Perf(
                    fwd_compute=0.00010206547867892977,
                    fwd_comms=0,
                    bwd_compute=0.00031640298390468225,
                    bwd_comms=0.000225593945387348,
                ),
            ],
            ("fused", "table_wise"): [
                Perf(
                    fwd_compute=0.00034234462640224357,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.001061268341846955,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "table_wise"): [
                Perf(
                    fwd_compute=0.0959634780883789,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.2974867820739746,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "table_wise"): [
                Perf(
                    fwd_compute=0.014979664872332316,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.04643696110423018,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused", "column_wise"): [
                Perf(
                    fwd_compute=0.00034234462640224357,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.001061268341846955,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "column_wise"): [
                Perf(
                    fwd_compute=0.0959634780883789,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.2974867820739746,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "column_wise"): [
                Perf(
                    fwd_compute=0.014979664872332316,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.04643696110423018,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused", "row_wise"): [
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "row_wise"): [
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "row_wise"): [
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused", "table_row_wise"): [
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "table_row_wise"): [
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "table_row_wise"): [
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused", "table_column_wise"): [
                Perf(
                    fwd_compute=0.00034234462640224357,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.001061268341846955,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm", "table_column_wise"): [
                Perf(
                    fwd_compute=0.0959634780883789,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.2974867820739746,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            ("fused_uvm_caching", "table_column_wise"): [
                Perf(
                    fwd_compute=0.014979664872332316,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.04643696110423018,
                    bwd_comms=6.357828776041667e-05,
                    input_dist_comms=2.5431315104166668e-05,
                )
            ],
            # grid_shard is the same as table_row_wise
            ("fused", "grid_shard"): [
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=7.229638073090858e-05,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.0002241187802658166,
                    bwd_comms=0.00016798276699240525,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm", "grid_shard"): [
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.020265579223632812,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.06282329559326172,
                    bwd_comms=0.029329458872477215,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
            ("fused_uvm_caching", "grid_shard"): [
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
                Perf(
                    fwd_compute=0.003163407488567073,
                    fwd_comms=6.357828776041667e-05,
                    bwd_compute=0.009806563214557928,
                    bwd_comms=0.004631910866838161,
                    input_dist_comms=1.9073486328125e-05,
                ),
            ],
        }

        perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [shard.perf for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        self.assertEqual(expected_perfs, perfs)

    def test_1_table_perf_with_fp8_comm(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])

        # will get warning for POOLED_EMBEDDINGS_REDUCE_SCATTER not supporting fp8
        qcomm_codecs_registry = get_qcomm_codecs_registry(
            qcomms_config=QCommsConfig(
                forward_precision=CommType.FP8, backward_precision=CommType.FP8
            )
        )

        """
        GRID_SHARD only is available if specified by user in parameter constraints, however,
        adding parameter constraints does not work because of the non deterministic nature of
        _filter_sharding_types (set & set) operation when constraints are present, we mock the
        call to _filter_sharding_types to ensure the order of the sharding types list is always
        the same.
        """
        self.enumerator._filter_sharding_types = MagicMock(
            return_value=self._sharding_types
        )

        sharding_options = self.enumerator.enumerate(
            module=model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(
                        qcomm_codecs_registry=qcomm_codecs_registry
                    ),
                )
            ],
        )

        expected_total_perfs = {
            ("dense", "data_parallel"): [0.0005062740117544049, 0.0005062740117544049],
            ("fused", "table_wise"): [0.000846718200207288],
            ("fused_uvm", "table_wise"): [0.22846659024556476],
            ("fused_uvm_caching", "table_wise"): [0.03568990443780169],
            ("fused", "column_wise"): [0.000846718200207288],
            ("fused_uvm", "column_wise"): [0.22846659024556476],
            ("fused_uvm_caching", "column_wise"): [0.03568990443780169],
            ("fused", "table_column_wise"): [0.000846718200207288],
            ("fused_uvm", "table_column_wise"): [0.22846659024556476],
            ("fused_uvm_caching", "table_column_wise"): [0.03568990443780169],
            ("fused", "row_wise"): [0.0002561205605599394, 0.0002561205605599394],
            ("fused_uvm", "row_wise"): [0.05403558413187663, 0.05403558413187663],
            ("fused_uvm_caching", "row_wise"): [
                0.008488476760988312,
                0.008488476760988312,
            ],
            ("fused", "table_row_wise"): [0.0002561205605599394, 0.0002561205605599394],
            ("fused_uvm", "table_row_wise"): [0.05403558413187663, 0.05403558413187663],
            ("fused_uvm_caching", "table_row_wise"): [
                0.008488476760988312,
                0.008488476760988312,
            ],
            ("fused", "grid_shard"): [0.0002561205605599394, 0.0002561205605599394],
            ("fused_uvm", "grid_shard"): [0.05403558413187663, 0.05403558413187663],
            ("fused_uvm_caching", "grid_shard"): [
                0.008488476760988312,
                0.008488476760988312,
            ],
        }

        total_perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [cast(Perf, shard.perf).total for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        self.assertEqual(expected_total_perfs, total_perfs)

    def test_sequence_2_table_perf(self) -> None:
        tables = [
            EmbeddingConfig(
                num_embeddings=128,
                embedding_dim=32,
                name="table_0",
                feature_names=["feature_0"],
            ),
            EmbeddingConfig(
                num_embeddings=256,
                embedding_dim=32,
                name="table_1",
                feature_names=["feature_1"],
            ),
        ]
        model = TestSequenceSparseNN(tables=tables)
        sharding_options = self.enumerator.enumerate(
            module=model,
            sharders=[
                cast(ModuleSharder[torch.nn.Module], EmbeddingCollectionSharder())
            ],
        )

        expected_total_perfs = {
            ("dense", "data_parallel"): [0.0026901057997143255, 0.0026901057997143255],
            ("fused", "table_wise"): [0.001880471390093715],
            ("fused_uvm", "table_wise"): [0.41346708933512366],
            ("fused_uvm_caching", "table_wise"): [0.06488458897040142],
            ("fused", "column_wise"): [0.001880471390093715],
            ("fused_uvm", "column_wise"): [0.41346708933512366],
            ("fused_uvm_caching", "column_wise"): [0.06488458897040142],
            ("fused", "row_wise"): [0.0007915177871551004, 0.0007915177871551004],
            ("fused_uvm", "row_wise"): [0.16504605611165366, 0.16504605611165366],
            ("fused_uvm_caching", "row_wise"): [
                0.025934979198424798,
                0.025934979198424798,
            ],
        }

        total_perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [cast(Perf, shard.perf).total for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        self.assertEqual(expected_total_perfs, total_perfs)

    def test_inference_1_table_perf(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        quant_model = quantize(model, inplace=True)

        inference_estimator = EmbeddingPerfEstimatorFactory.create(
            DEFAULT_PERF_ESTIMATOR, topology=self.topology, is_inference=True
        )
        inference_enumerator = EmbeddingEnumerator(
            topology=self.topology, batch_size=BATCH_SIZE, estimator=inference_estimator
        )
        sharding_options = inference_enumerator.enumerate(
            module=quant_model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module], QuantEmbeddingBagCollectionSharder()
                )
            ],
        )

        expected_total_perfs = {
            ("quant", "table_wise"): [0.0001296231579222408],
            ("quant_uvm", "table_wise"): [0.029231707255045574],
            ("quant_uvm_caching", "table_wise"): [0.004584459754509654],
            ("quant", "row_wise"): [5.5200413052187844e-05, 5.5200413052187844e-05],
            ("quant_uvm", "row_wise"): [0.008370081583658854, 0.008370081583658854],
            ("quant_uvm_caching", "row_wise"): [
                0.0013280108692200203,
                0.0013280108692200203,
            ],
            ("quant", "column_wise"): [0.0001296231579222408],
            ("quant_uvm", "column_wise"): [0.029231707255045574],
            ("quant_uvm_caching", "column_wise"): [0.004584459754509654],
        }

        total_perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [cast(Perf, shard.perf).total for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        self.assertEqual(total_perfs, expected_total_perfs)

    def test_prefetch_compute(self) -> None:
        class MyCacheStatistics(CacheStatistics):
            def __init__(self, expected_lookups: int, cacheability: float) -> None:
                self._expected_lookups = expected_lookups
                self._cacheability = cacheability

            @property
            def expected_lookups(self) -> int:
                return self._expected_lookups

            def expected_miss_rate(self, clf: float) -> float:
                return clf

            @property
            def cacheability(self) -> float:
                return self._cacheability

            def stable_fingerprint(self) -> Tuple[object, ...]:
                return (
                    "my_cache_statistics",
                    1,
                    self._expected_lookups,
                    self._cacheability,
                )

        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            ),
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_1",
                feature_names=["feature_1"],
            ),
        ]
        constraints = {
            "table_0": ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.FUSED_UVM_CACHING.value],
                cache_params=CacheParams(
                    load_factor=0.1,
                    stats=MyCacheStatistics(expected_lookups=200_000, cacheability=0.2),
                ),
            ),
            # simulate promoting a uvm caching table to HBM during scaleup.
            "table_1": ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                cache_params=CacheParams(
                    load_factor=None,
                    stats=MyCacheStatistics(expected_lookups=200_000, cacheability=0.2),
                ),
            ),
        }
        enumerator = EmbeddingEnumerator(
            topology=self.topology,
            batch_size=BATCH_SIZE,
            estimator=self.estimator,
            constraints=constraints,
        )
        """
        GRID_SHARD only is available if specified by user in parameter constraints, however,
        adding parameter constraints does not work because of the non deterministic nature of
        _filter_sharding_types (set & set) operation when constraints are present, we mock the
        call to _filter_sharding_types to ensure the order of the sharding types list is always
        the same.
        """
        enumerator._filter_sharding_types = MagicMock(return_value=self._sharding_types)
        model = TestSparseNN(tables=tables, weighted_tables=[])
        sharding_options = enumerator.enumerate(
            module=model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(
                        fused_params={"cache_load_factor": 0.2}
                    ),
                )
            ],
        )

        expected_prefetch_computes = {
            ("table_0", "fused_uvm_caching", "column_wise"): [0.023283064365386963],
            ("table_0", "fused_uvm_caching", "row_wise"): [
                0.011641532182693481,
                0.011641532182693481,
            ],
            ("table_0", "fused_uvm_caching", "table_column_wise"): [
                0.023283064365386963
            ],
            ("table_0", "fused_uvm_caching", "table_row_wise"): [
                0.011641532182693481,
                0.011641532182693481,
            ],
            ("table_0", "fused_uvm_caching", "grid_shard"): [
                0.011641532182693481,
                0.011641532182693481,
            ],
            ("table_0", "fused_uvm_caching", "table_wise"): [0.023283064365386963],
            ("table_1", "fused", "column_wise"): [0.0],
            ("table_1", "fused", "row_wise"): [0.0, 0.0],
            ("table_1", "fused", "table_column_wise"): [0.0],
            ("table_1", "fused", "table_row_wise"): [0.0, 0.0],
            ("table_1", "fused", "table_wise"): [0.0],
            ("table_1", "fused", "grid_shard"): [0.0, 0.0],
        }

        prefetch_computes = {
            (
                sharding_option.name,
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [
                shard.perf.prefetch_compute if shard.perf else -1
                for shard in sharding_option.shards
            ]
            for sharding_option in sharding_options
        }
        self.assertEqual(expected_prefetch_computes, prefetch_computes)

    def test_weighted_feature_bwd_compute_multiplier(self) -> None:
        def _get_bwd_computes(
            model: torch.nn.Module,
            weighted_feature_bwd_compute_multiplier: float,
        ) -> Dict[Tuple[str, str, str], List[float]]:
            topology = Topology(
                world_size=2,
                compute_device="cuda",
                weighted_feature_bwd_compute_multiplier=weighted_feature_bwd_compute_multiplier,
            )
            estimator = EmbeddingPerfEstimatorFactory.create(
                DEFAULT_PERF_ESTIMATOR, topology=topology
            )
            enumerator = EmbeddingEnumerator(
                topology=topology, batch_size=BATCH_SIZE, estimator=estimator
            )
            sharding_options = enumerator.enumerate(
                module=model,
                sharders=[
                    cast(
                        ModuleSharder[torch.nn.Module], EmbeddingBagCollectionSharder()
                    )
                ],
            )
            bwd_computes = {
                (
                    sharding_option.name,
                    sharding_option.compute_kernel,
                    sharding_option.sharding_type,
                ): [
                    shard.perf.bwd_compute if shard.perf else -1
                    for shard in sharding_option.shards
                ]
                for sharding_option in sharding_options
            }
            return bwd_computes

        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="weighted_table_0",
                feature_names=["weighted_feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=weighted_tables)

        MULTIPLIER = 7
        bwd_computes_1 = _get_bwd_computes(
            model, weighted_feature_bwd_compute_multiplier=1
        )
        bwd_computes_2 = _get_bwd_computes(
            model,
            weighted_feature_bwd_compute_multiplier=2,
        )
        bwd_computes_n = _get_bwd_computes(
            model,
            weighted_feature_bwd_compute_multiplier=MULTIPLIER,
        )
        self.assertEqual(bwd_computes_1.keys(), bwd_computes_2.keys())
        self.assertEqual(bwd_computes_1.keys(), bwd_computes_n.keys())
        for key in bwd_computes_1.keys():
            table_name, _, sharding_type = key
            if table_name.startswith("weighted"):
                self.assertEqual(len(bwd_computes_1), len(bwd_computes_2))
                self.assertEqual(len(bwd_computes_1), len(bwd_computes_n))
                for bwd_compute_1, bwd_compute_2, bwd_compute_n in zip(
                    bwd_computes_1[key], bwd_computes_2[key], bwd_computes_n[key]
                ):
                    # bwd_compute_1 = base_bwd_compute + offset
                    # bwd_compute_2 = base_bwd_compute * 2 + offset
                    # bwd_compute_n = base_bwd_compute * MULTIPLIER + offset
                    # (where offset = bwd_grad_indice_weights_kernel in production
                    # https://fburl.com/code/u9hq6vhf)
                    base_bwd_compute = bwd_compute_2 - bwd_compute_1
                    offset = bwd_compute_1 - base_bwd_compute
                    self.assertAlmostEqual(
                        base_bwd_compute * MULTIPLIER,
                        bwd_compute_n - offset,
                    )
            else:
                self.assertEqual(bwd_computes_1[key], bwd_computes_2[key])


def calculate_storage_specific_size_data_provider():
    return (
        {
            "sharding_type": ShardingType.TABLE_ROW_WISE,
            "optimizer_class": torch.optim.SGD,
            "expected_storage": [50, 50],
            "clf": None,
        },
        {
            "sharding_type": ShardingType.COLUMN_WISE,
            "optimizer_class": torch.optim.Adam,
            "expected_storage": [
                150 + math.ceil(5 * (4 + 0.5 * 16)),
                150 + math.ceil(5 * (4 + 0.5 * 16)),
            ],
            "clf": 0.5,
        },
        {
            "sharding_type": ShardingType.TABLE_ROW_WISE,
            "optimizer_class": None,
            "expected_storage": [
                50 + math.ceil(5 * (4 + 0.0 * 16)),
                50 + math.ceil(5 * (4 + 0.0 * 16)),
            ],
            "clf": 0.0,
        },
        {
            "sharding_type": ShardingType.DATA_PARALLEL,
            "optimizer_class": trec_optim.RowWiseAdagrad,
            "expected_storage": [
                134 + math.ceil(5 * (4 + 1.0 * 16)),
                134 + math.ceil(5 * (4 + 1.0 * 16)),
            ],
            "clf": 1.0,
        },
        {
            "sharding_type": ShardingType.TABLE_ROW_WISE,
            # FTRL keeps two elementwise states per row (accum + linear), so it
            # costs 2x the shard tensor, the same as Adam.
            "optimizer_class": trec_optim.FTRL,
            "expected_storage": [150, 150],
            "clf": None,
        },
    )


@patch(
    "torchrec.distributed.utils.is_planner_per_shard_input_dist_estimate_enabled",
    new=Mock(return_value=True),
)
class TestEmbeddingPerfEstimatorWithGeneralizedComms(unittest.TestCase):
    def setUp(self) -> None:
        # Testing with non-default invokes BasicCommsBandwidths.
        self.topology = Topology(
            world_size=2,
            compute_device="cuda",
            inter_host_bw=40.0 * 1024**3 / 1000,
            intra_host_bw=300.0 * 1024**3 / 1000,
        )
        self.estimator = EmbeddingPerfEstimatorFactory.create(
            DEFAULT_PERF_ESTIMATOR, topology=self.topology
        )
        self.enumerator = EmbeddingEnumerator(
            topology=self.topology, batch_size=BATCH_SIZE, estimator=self.estimator
        )
        self._sharding_types = [x.value for x in ShardingType]

        self.topology2 = Topology(
            world_size=2,
            compute_device="cuda",
            generalized_comms_bandwidths=BasicCommsBandwidths(
                inter_host_bw=40.0 * 1024**3 / 1000,
                intra_host_bw=300.0 * 1024**3 / 1000,
            ),
        )
        self.estimator2 = EmbeddingPerfEstimatorFactory.create(
            DEFAULT_PERF_ESTIMATOR, topology=self.topology2
        )
        self.enumerator2 = EmbeddingEnumerator(
            topology=self.topology2, batch_size=BATCH_SIZE, estimator=self.estimator2
        )
        self._sharding_types2 = [x.value for x in ShardingType]

    def test_1_table_perf(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        """
        GRID_SHARD only is available if specified by user in parameter constraints, however,
        adding parameter constraints does not work because of the non deterministic nature of
        _filter_sharding_types (set & set) operation when constraints are present, we mock the
        call to _filter_sharding_types to ensure the order of the sharding types list is always
        the same.
        """
        self.enumerator._filter_sharding_types = MagicMock(
            return_value=self._sharding_types
        )
        sharding_options = self.enumerator.enumerate(
            module=model,
            sharders=[
                cast(ModuleSharder[torch.nn.Module], EmbeddingBagCollectionSharder())
            ],
        )
        self.enumerator2._filter_sharding_types = MagicMock(
            return_value=self._sharding_types2
        )
        sharding_options2 = self.enumerator2.enumerate(
            module=model,
            sharders=[
                cast(ModuleSharder[torch.nn.Module], EmbeddingBagCollectionSharder())
            ],
        )

        expected_perfs = {
            ("dense", "data_parallel"): [
                Perf(
                    fwd_compute=9.356002212235228e-05,
                    fwd_comms=0,
                    bwd_compute=0.00018712004424470456,
                    bwd_comms=0.00012314846217964537,
                ),
                Perf(
                    fwd_compute=9.356002212235228e-05,
                    fwd_comms=0,
                    bwd_compute=0.00018712004424470456,
                    bwd_comms=0.00012314846217964537,
                ),
            ],
            ("fused", "table_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05
                    * 2,  # bw is set to half in this test
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05
                    * 2,  # bw is set to half in this test
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm", "table_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm_caching", "table_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused", "column_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm", "column_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm_caching", "column_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused", "table_column_wise"): [
                Perf(
                    fwd_compute=0.000327460077428233,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.000654920154856466,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm", "table_column_wise"): [
                Perf(
                    fwd_compute=0.09179115295410156,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.18358230590820312,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused_uvm_caching", "table_column_wise"): [
                Perf(
                    fwd_compute=0.01432837509527439,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.02865675019054878,
                    bwd_comms=6.357828776041667e-05 * 2,
                    input_dist_comms=5.0862630208333336e-05,
                )
            ],
            ("fused", "row_wise"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm", "row_wise"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm_caching", "row_wise"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused", "table_row_wise"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm", "table_row_wise"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm_caching", "table_row_wise"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            # grid_shard is the same as table_row_wise
            ("fused", "grid_shard"): [
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=6.804365245261984e-05,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0001360873049052397,
                    bwd_comms=0.00016798276699240525 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm", "grid_shard"): [
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.019073486328125,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.03814697265625,
                    bwd_comms=0.02939303716023763,  # 0.029329458872477215 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
            ("fused_uvm_caching", "grid_shard"): [
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05,
                    input_dist_comms=3.814697265625e-05,
                ),
                Perf(
                    fwd_compute=0.0029773246951219513,
                    fwd_comms=6.357828776041667e-05 * 2,
                    bwd_compute=0.0059546493902439025,
                    bwd_comms=0.004695489154598577,  # 0.004631910866838161 + 6.357828776041667e-05
                    input_dist_comms=3.814697265625e-05,
                ),
            ],
        }

        perfs = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [shard.perf for shard in sharding_option.shards]
            for sharding_option in sharding_options
        }

        perfs2 = {
            (
                sharding_option.compute_kernel,
                sharding_option.sharding_type,
            ): [shard.perf for shard in sharding_option.shards]
            for sharding_option in sharding_options2
        }

        self.assertEqual(expected_perfs, perfs)
        self.assertEqual(expected_perfs, perfs2)


class TestEmbeddingStorageEstimator(unittest.TestCase):
    def test_calculate_storage_specific_sizes(self) -> None:
        for inputs in calculate_storage_specific_size_data_provider():
            sharding_type, optimizer_class, expected_storage, clf = inputs.values()
            estimates = _calculate_storage_specific_sizes(
                storage=100,
                shape=torch.Size((10, 5, 3)),
                shard_sizes=[[5, 5, 3], [5, 5, 3]],
                sharding_type=sharding_type.value,
                optimizer_class=optimizer_class,
                clf=clf,
            )

            self.assertEqual(estimates, expected_storage)

    def test_hbm_cache_storage_apportions_cache_bytes_across_shards(self) -> None:
        table = EmbeddingBagConfig(
            num_embeddings=100,
            embedding_dim=10,
            name="table_0",
            feature_names=["feature_0"],
            data_type=DataType.FP32,
        )
        table_cache_bytes = 50 * 10 * 4
        # Row-wise shards split 100 rows into [50, 50] and [34, 34, 32] and share the
        # cache by rows; data-parallel shards each hold a full replica of the cache.
        for sharding_type, world_size, expected_cache_bytes in (
            (ShardingType.ROW_WISE.value, 2, [1000, 1000]),
            (ShardingType.ROW_WISE.value, 3, [680, 680, 640]),
            (ShardingType.DATA_PARALLEL.value, 2, [2000, 2000]),
        ):
            with self.subTest(sharding_type=sharding_type, world_size=world_size):
                topology = Topology(world_size=world_size, compute_device="cuda")
                (option,) = EmbeddingEnumerator(
                    topology=topology,
                    batch_size=BATCH_SIZE,
                    estimator=EmbeddingStorageEstimator(topology=topology),
                    constraints={
                        table.name: ParameterConstraints(
                            sharding_types=[sharding_type],
                            compute_kernels=[
                                EmbeddingComputeKernel.FUSED_UVM_CACHING.value
                            ],
                            cache_params=CacheParams(load_factor=0.5),
                        )
                    },
                ).enumerate(
                    module=TestSparseNN(tables=[table], weighted_tables=[]),
                    sharders=[
                        cast(
                            ModuleSharder[torch.nn.Module],
                            TestEBCSharder(
                                sharding_type=sharding_type,
                                kernel_type=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                            ),
                        )
                    ],
                )

                cache_bytes = [shard.cache_weight_bytes for shard in option.shards]
                self.assertEqual(expected_cache_bytes, cache_bytes)
                self.assertGreaterEqual(sum(cache_bytes), table_cache_bytes)

    def test_hbm_cache_storage_returns_per_shard_cache_bytes(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name=f"table_{index}",
                feature_names=[f"feature_{index}"],
                data_type=DataType.FP32,
            )
            for index in range(2)
        ]
        constraints = {
            table.name: ParameterConstraints(
                sharding_types=[ShardingType.TABLE_WISE.value],
                compute_kernels=[EmbeddingComputeKernel.FUSED_UVM_CACHING.value],
                cache_params=CacheParams(load_factor=0.5),
            )
            for table in tables
        }
        topology = Topology(world_size=1, compute_device="cuda")
        with patch(
            "torchrec.distributed.planner.shard_estimators.compute_storage_usage",
            wraps=compute_storage_usage,
        ) as storage_usage:
            options = EmbeddingEnumerator(
                topology=topology,
                batch_size=BATCH_SIZE,
                estimator=EmbeddingStorageEstimator(topology=topology),
                constraints=constraints,
            ).enumerate(
                module=TestSparseNN(tables=tables, weighted_tables=[]),
                sharders=[
                    cast(
                        ModuleSharder[torch.nn.Module],
                        TestEBCSharder(
                            sharding_type=ShardingType.TABLE_WISE.value,
                            kernel_type=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                        ),
                    )
                ],
            )

        self.assertEqual(len(tables), storage_usage.call_count)
        self.assertEqual(
            [50 * 10 * 4] * len(tables),
            [option.shards[0].cache_weight_bytes for option in options],
        )

    @patch(
        "torchrec.distributed.planner.shard_estimators._calculate_shard_io_sizes",
        return_value=([1024], [3333]),
    )
    @patch(
        "torchrec.distributed.planner.shard_estimators._calculate_storage_specific_sizes",
        return_value=[100],
    )
    def test_pipelined_storage(self, p1: Mock, p2: Mock) -> None:
        for pipeline_type in list(PipelineType):
            for run_embedding_at_peak_memory in [False, True]:
                topology = Topology(world_size=2, compute_device="cuda")
                estimator = EmbeddingStorageEstimator(
                    topology=topology,
                    pipeline_type=pipeline_type,
                    run_embedding_at_peak_memory=run_embedding_at_peak_memory,
                )
                tables = [
                    EmbeddingBagConfig(
                        num_embeddings=100,
                        embedding_dim=10,
                        name="table_0",
                        feature_names=["feature_0"],
                    ),
                    EmbeddingBagConfig(
                        num_embeddings=100,
                        embedding_dim=10,
                        name="table_1",
                        feature_names=["feature_1"],
                    ),
                    EmbeddingBagConfig(
                        num_embeddings=100,
                        embedding_dim=10,
                        name="table_2",
                        feature_names=["feature_2"],
                    ),
                ]
                constraints = {
                    "table_0": ParameterConstraints(
                        compute_kernels=[
                            EmbeddingComputeKernel.FUSED_UVM_CACHING.value
                        ],
                        sharding_types=[ShardingType.TABLE_WISE.value],
                        cache_params=CacheParams(
                            load_factor=0.1,
                        ),
                    ),
                    # simulate promoting a uvm caching table to HBM during scaleup.
                    "table_1": ParameterConstraints(
                        compute_kernels=[EmbeddingComputeKernel.FUSED.value],
                        sharding_types=[ShardingType.TABLE_WISE.value],
                        cache_params=CacheParams(
                            load_factor=None,
                        ),
                    ),
                    "table_2": ParameterConstraints(
                        compute_kernels=[
                            EmbeddingComputeKernel.FUSED_UVM_CACHING.value
                        ],
                        sharding_types=[ShardingType.TABLE_WISE.value],
                        cache_params=CacheParams(
                            load_factor=0.1,
                            multipass_prefetch_config=MultiPassPrefetchConfig(
                                num_passes=10,
                            ),
                        ),
                    ),
                }
                enumerator = EmbeddingEnumerator(
                    topology=topology,
                    batch_size=BATCH_SIZE,
                    estimator=estimator,
                    constraints=constraints,
                )

                model = TestSparseNN(tables=tables, weighted_tables=[])
                sharding_options = enumerator.enumerate(
                    module=model,
                    sharders=[
                        cast(
                            ModuleSharder[torch.nn.Module],
                            EmbeddingBagCollectionSharder(
                                fused_params={
                                    "cache_load_factor": 0.2,
                                }
                            ),
                        )
                    ],
                )

                output_on_pipeline = 3333 if run_embedding_at_peak_memory else 0
                if pipeline_type == PipelineType.TRAIN_SPARSE_DIST:
                    expected_storage = {
                        ("table_0", "fused_uvm_caching", "table_wise"): [
                            (100 + 2048 + output_on_pipeline, 100)
                        ],
                        ("table_1", "fused", "table_wise"): [
                            (100 + 2048 + output_on_pipeline, 100)
                        ],
                        ("table_2", "fused_uvm_caching", "table_wise"): [
                            (100 + 2048 + output_on_pipeline, 100)
                        ],
                    }
                elif pipeline_type == PipelineType.TRAIN_PREFETCH_SPARSE_DIST:
                    expected_storage = {
                        ("table_0", "fused_uvm_caching", "table_wise"): [
                            (100 + 1024 * 10 + output_on_pipeline, 100)
                        ],
                        ("table_1", "fused", "table_wise"): [
                            (100 + 3072 + output_on_pipeline, 100)
                        ],
                        ("table_2", "fused_uvm_caching", "table_wise"): [
                            (100 + 1024 * 3 + int(1024 * 1.6) + output_on_pipeline, 100)
                        ],
                    }
                else:
                    # Backward compatible path, using old formula when pipeline
                    # type is None or unrecognized.
                    expected_storage = {
                        ("table_0", "fused_uvm_caching", "table_wise"): [
                            (100 + 3333 + 1024, 100)
                        ],
                        ("table_1", "fused", "table_wise"): [(100 + 3333 + 1024, 100)],
                        ("table_2", "fused_uvm_caching", "table_wise"): [
                            (100 + 3333 + 1024, 100)
                        ],
                    }
                actual_storage = {
                    (
                        sharding_option.name,
                        sharding_option.compute_kernel,
                        sharding_option.sharding_type,
                    ): [
                        (shard.storage.hbm, shard.storage.ddr)
                        for shard in sharding_option.shards
                        if shard.storage is not None
                    ]
                    for sharding_option in sharding_options
                }
                self.assertEqual(expected_storage, actual_storage)

    def test_default_output_sizes(self) -> None:
        topology = Topology(world_size=2, compute_device="cuda")
        constraint_list = [
            None,
            {"table_0": ParameterConstraints(output_dtype=DataType.FP32)},
        ]

        table_list = [
            [
                EmbeddingBagConfig(
                    num_embeddings=50,
                    embedding_dim=10,
                    name="table_0",
                    feature_names=["feature_0"],
                    data_type=DataType.FP32,
                )
            ],
            [
                EmbeddingBagConfig(
                    num_embeddings=100,
                    embedding_dim=10,
                    name="table_0",
                    feature_names=["feature_0"],
                    data_type=DataType.FP16,
                )
            ],
        ]
        hbms = []

        for tables, constraints in zip(table_list, constraint_list):
            enumerator = EmbeddingEnumerator(
                topology=topology, batch_size=BATCH_SIZE, constraints=constraints
            )
            model = TestSparseNN(tables=tables, weighted_tables=[])
            sharding_options = enumerator.enumerate(
                module=model,
                sharders=[
                    cast(
                        ModuleSharder[torch.nn.Module],
                        TestEBCSharder(
                            sharding_type=ShardingType.TABLE_WISE.value,
                            kernel_type=EmbeddingComputeKernel.FUSED.value,
                        ),
                    )
                ],
            )
            self.assertEqual(len(sharding_options), 1)
            self.assertEqual(len(sharding_options[0].shards), 1)
            self.assertIsNotNone(sharding_options[0].shards[0].storage)
            hbms.append(sharding_options[0].shards[0].storage.hbm)

        self.assertEqual(hbms[0], hbms[1])

    def test_zero_dimension_tensor_raises_value_error(self) -> None:
        topology = Topology(world_size=2, compute_device="cuda")
        estimator = EmbeddingStorageEstimator(topology=topology)

        # Construct a ShardingOption directly with a zero-dimension tensor
        # to simulate the crash path: prod(shape)==0 in _calculate_tensor_sizes
        zero_dim_tensor = torch.zeros(100, 0, device="meta")
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_dummy",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        # Get a valid module reference from the model
        ebc_module = model.sparse.ebc
        assert isinstance(ebc_module, torch.nn.Module)

        sharding_option = ShardingOption(
            name="table_zero_dim",
            tensor=zero_dim_tensor,
            module=("sparse.ebc", ebc_module),
            input_lengths=[1.0],
            batch_size=BATCH_SIZE,
            sharding_type=ShardingType.TABLE_WISE.value,
            partition_by="host",
            compute_kernel=EmbeddingComputeKernel.FUSED.value,
            shards=[Shard(size=[100, 0], offset=[0, 0])],
        )

        sharder_data_map = {
            sharding_option.module_type_key: SharderData(
                fused_params={},
                qcomm_dtype_sizes={},
                storage_usage_type=StorageUsageType.DEFAULT,
            ),
        }

        with self.assertRaises(ValueError) as ctx:
            estimator.estimate([sharding_option], sharder_data_map=sharder_data_map)

        error_msg = str(ctx.exception)
        self.assertIn("table_zero_dim", error_msg)
        self.assertIn("tensor.shape=", error_msg)
        self.assertIn("sharding_type=", error_msg)
        self.assertIn("compute_kernel=", error_msg)

    def _estimate_key_value_hbm(
        self,
        so_key_value_params: Optional[KeyValueParams],
        constraint_key_value_params: Optional[KeyValueParams],
    ) -> int:
        """Total HBM estimate for one KEY_VALUE option, with key_value_params set
        on the option and/or its ParameterConstraints. The option is built
        directly (not via the enumerator) so the two sources can differ."""
        topology = Topology(world_size=2, compute_device="cuda")
        constraints = (
            {
                "table_kv": ParameterConstraints(
                    key_value_params=constraint_key_value_params
                )
            }
            if constraint_key_value_params is not None
            else None
        )
        estimator = EmbeddingStorageEstimator(
            topology=topology, constraints=constraints
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=1_000_000,
                embedding_dim=128,
                name="table_kv",
                feature_names=["feature_0"],
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        ebc_module = model.sparse.ebc
        assert isinstance(ebc_module, torch.nn.Module)
        sharding_option = ShardingOption(
            name="table_kv",
            tensor=torch.zeros(1_000_000, 128, device="meta"),
            module=("sparse.ebc", ebc_module),
            input_lengths=[1.0],
            batch_size=BATCH_SIZE,
            sharding_type=ShardingType.TABLE_WISE.value,
            partition_by="host",
            compute_kernel=EmbeddingComputeKernel.KEY_VALUE.value,
            shards=[Shard(size=[1_000_000, 128], offset=[0, 0])],
            key_value_params=so_key_value_params,
        )
        sharder_data_map = {
            sharding_option.module_type_key: SharderData(
                fused_params={},
                qcomm_dtype_sizes={},
                storage_usage_type=StorageUsageType.DEFAULT,
            ),
        }
        estimator.estimate([sharding_option], sharder_data_map=sharder_data_map)
        return sum(
            shard.storage.hbm
            for shard in sharding_option.shards
            if shard.storage is not None
        )

    def test_key_value_params_sourced_from_sharding_option(self) -> None:
        # A larger max_l1_cache_size on the option must raise the estimated HBM
        # cache. With no ParameterConstraints, only an option-sourced read can
        # see it; the prior estimator fell back to max_l1_cache_size=0 for both
        # and produced identical HBM.
        small = self._estimate_key_value_hbm(
            so_key_value_params=KeyValueParams(max_l1_cache_size=1),
            constraint_key_value_params=None,
        )
        large = self._estimate_key_value_hbm(
            so_key_value_params=KeyValueParams(max_l1_cache_size=8),
            constraint_key_value_params=None,
        )
        self.assertGreater(large, small)

    def test_key_value_params_option_overrides_constraint(self) -> None:
        # The option's key_value_params takes precedence over the constraint's,
        # mirroring how cache_load_factor is read from the option.
        option_cap = self._estimate_key_value_hbm(
            so_key_value_params=KeyValueParams(max_l1_cache_size=1),
            constraint_key_value_params=KeyValueParams(max_l1_cache_size=8),
        )
        constraint_cap = self._estimate_key_value_hbm(
            so_key_value_params=None,
            constraint_key_value_params=KeyValueParams(max_l1_cache_size=8),
        )
        self.assertLess(option_cap, constraint_cap)

    def test_key_value_params_falls_back_to_constraint(self) -> None:
        # When the option carries no key_value_params, the estimator still reads
        # the constraint (the canonical enumerator path copies it onto the
        # option), so a larger constraint cap raises HBM. Guards backward compat.
        small = self._estimate_key_value_hbm(
            so_key_value_params=None,
            constraint_key_value_params=KeyValueParams(max_l1_cache_size=1),
        )
        large = self._estimate_key_value_hbm(
            so_key_value_params=None,
            constraint_key_value_params=KeyValueParams(max_l1_cache_size=8),
        )
        self.assertGreater(large, small)

    # Key-value storage goldens: one 1M x 128 FP32 table (its whole-table L1 at the
    # default 0.2 load factor is ceil(1e6 * 0.2 * 4 * 128) = 102,400,000 B), sharded
    # three ways, under every route into the key-value booking: the four key-value
    # and virtual-table kernels, and a FUSED table with use_virtual_table set.
    _KV_ROWS, _KV_DIM = 1_000_000, 128
    _KV_TABLE_L1_BYTES = 102_400_000
    _KV_SHARDINGS: Dict[str, List[Shard]] = {
        ShardingType.TABLE_WISE.value: [Shard(size=[1_000_000, 128], offset=[0, 0])],
        ShardingType.COLUMN_WISE.value: [
            Shard(size=[1_000_000, 64], offset=[0, 0]),
            Shard(size=[1_000_000, 64], offset=[0, 64]),
        ],
        ShardingType.ROW_WISE.value: [
            Shard(size=[500_000, 128], offset=[0, 0]),
            Shard(size=[500_000, 128], offset=[500_000, 0]),
        ],
    }
    # route label -> (compute kernel, ParameterConstraints.use_virtual_table)
    _KV_ROUTES: Dict[str, Tuple[str, bool]] = {
        "key_value": (EmbeddingComputeKernel.KEY_VALUE.value, False),
        "ssd_virtual_table": (EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value, False),
        "dram_virtual_table": (EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value, False),
        "dram_ssd_virtual_table": (
            EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
            False,
        ),
        "fused_use_virtual_table": (EmbeddingComputeKernel.FUSED.value, True),
    }

    def _estimate_key_value_storages(
        self,
        sharding_type: str,
        route: str,
        key_value_params: Optional[KeyValueParams],
    ) -> List[Storage]:
        """Per-shard storage estimates for the golden key-value table."""
        compute_kernel, use_virtual_table = self._KV_ROUTES[route]
        topology = Topology(world_size=2, compute_device="cuda")
        tables = [
            EmbeddingBagConfig(
                num_embeddings=self._KV_ROWS,
                embedding_dim=self._KV_DIM,
                name="table_kv",
                feature_names=["feature_0"],
            )
        ]
        # The estimate reads only the option's meta tensor; a meta module keeps the
        # 1M x 128 table from being allocated on every call.
        ebc_module = TestSparseNN(
            tables=tables, weighted_tables=[], sparse_device=torch.device("meta")
        ).sparse.ebc
        assert isinstance(ebc_module, torch.nn.Module)
        sharding_option = ShardingOption(
            name="table_kv",
            tensor=torch.zeros(self._KV_ROWS, self._KV_DIM, device="meta"),
            module=("sparse.ebc", ebc_module),
            input_lengths=[1.0],
            batch_size=BATCH_SIZE,
            sharding_type=sharding_type,
            partition_by="host",
            compute_kernel=compute_kernel,
            shards=[
                Shard(size=list(s.size), offset=list(s.offset))
                for s in self._KV_SHARDINGS[sharding_type]
            ],
            key_value_params=key_value_params,
        )
        EmbeddingStorageEstimator(
            topology=topology,
            constraints={
                "table_kv": ParameterConstraints(use_virtual_table=use_virtual_table)
            },
        ).estimate(
            [sharding_option],
            sharder_data_map={
                sharding_option.module_type_key: SharderData(
                    fused_params={},
                    qcomm_dtype_sizes={},
                    storage_usage_type=StorageUsageType.DEFAULT,
                ),
            },
        )
        storages = [shard.storage for shard in sharding_option.shards]
        assert all(storage is not None for storage in storages)
        return cast(List[Storage], storages)

    def test_key_value_l1_booked_per_shard_from_whole_table(self) -> None:
        # Today's booking: every shard is charged min(cap, the WHOLE table's L1),
        # whatever its own size, and no params, an unset cap or a 0 cap books 0. The
        # no-params estimate is the L1-free baseline (pipeline I/O only), so the
        # difference isolates L1.
        cases = [
            (KeyValueParams(), 0),
            (KeyValueParams(max_l1_cache_size=0), 0),
            (KeyValueParams(max_l1_cache_size=8), 8 * 1024 * 1024),
            (KeyValueParams(max_l1_cache_size=1024), self._KV_TABLE_L1_BYTES),
        ]
        for sharding_type in self._KV_SHARDINGS:
            for route in self._KV_ROUTES:
                baseline = self._estimate_key_value_storages(sharding_type, route, None)
                for key_value_params, l1_bytes in cases:
                    with self.subTest(
                        sharding_type=sharding_type,
                        route=route,
                        key_value_params=key_value_params,
                    ):
                        storages = self._estimate_key_value_storages(
                            sharding_type, route, key_value_params
                        )
                        self.assertEqual(
                            [s.hbm - b.hbm for s, b in zip(storages, baseline)],
                            [l1_bytes] * len(storages),
                        )
                        self.assertEqual([s.ddr for s in storages], [0] * len(storages))
                        self.assertEqual(
                            [s.ssd for s in storages], [b.ssd for b in baseline]
                        )

    def test_key_value_storage_goldens(self) -> None:
        # Pins today's full per-shard Storage (hbm, ddr, ssd) for key-value tables,
        # so a change to key-value booking cannot silently move a default plan.
        # Keyed (sharding type, route, max_l1_cache_size in MiB). Each hbm is the
        # shard's pipeline I/O (the no-cap row) plus min(cap, the whole table's L1).
        tw, cw, rw = "table_wise", "column_wise", "row_wise"
        kv, ssd, dram = "key_value", "ssd_virtual_table", "dram_virtual_table"
        dram_ssd, fused_vt = "dram_ssd_virtual_table", "fused_use_virtual_table"
        goldens: Dict[Tuple[str, str, Optional[int]], List[Tuple[int, int, int]]] = {
            (tw, kv, None): [(532480, 0, 519200000)],
            (tw, kv, 8): [(8921088, 0, 519200000)],
            (tw, kv, 1024): [(102932480, 0, 519200000)],
            (tw, ssd, None): [(532480, 0, 0)],
            (tw, ssd, 8): [(8921088, 0, 0)],
            (tw, ssd, 1024): [(102932480, 0, 0)],
            (tw, dram, None): [(532480, 0, 0)],
            (tw, dram, 8): [(8921088, 0, 0)],
            (tw, dram, 1024): [(102932480, 0, 0)],
            (tw, dram_ssd, None): [(532480, 0, 0)],
            (tw, dram_ssd, 8): [(8921088, 0, 0)],
            (tw, dram_ssd, 1024): [(102932480, 0, 0)],
            (tw, fused_vt, None): [(532480, 0, 0)],
            (tw, fused_vt, 8): [(8921088, 0, 0)],
            (tw, fused_vt, 1024): [(102932480, 0, 0)],
            (cw, kv, None): [(270336, 0, 263200000)] * 2,
            (cw, kv, 8): [(8658944, 0, 263200000)] * 2,
            (cw, kv, 1024): [(102670336, 0, 263200000)] * 2,
            (cw, ssd, None): [(270336, 0, 0)] * 2,
            (cw, ssd, 8): [(8658944, 0, 0)] * 2,
            (cw, ssd, 1024): [(102670336, 0, 0)] * 2,
            (cw, dram, None): [(270336, 0, 0)] * 2,
            (cw, dram, 8): [(8658944, 0, 0)] * 2,
            (cw, dram, 1024): [(102670336, 0, 0)] * 2,
            (cw, dram_ssd, None): [(270336, 0, 0)] * 2,
            (cw, dram_ssd, 8): [(8658944, 0, 0)] * 2,
            (cw, dram_ssd, 1024): [(102670336, 0, 0)] * 2,
            (cw, fused_vt, None): [(270336, 0, 0)] * 2,
            (cw, fused_vt, 8): [(8658944, 0, 0)] * 2,
            (cw, fused_vt, 1024): [(102670336, 0, 0)] * 2,
            (rw, kv, None): [(528384, 0, 259600000)] * 2,
            (rw, kv, 8): [(8916992, 0, 259600000)] * 2,
            (rw, kv, 1024): [(102928384, 0, 259600000)] * 2,
            (rw, ssd, None): [(528384, 0, 0)] * 2,
            (rw, ssd, 8): [(8916992, 0, 0)] * 2,
            (rw, ssd, 1024): [(102928384, 0, 0)] * 2,
            (rw, dram, None): [(528384, 0, 0)] * 2,
            (rw, dram, 8): [(8916992, 0, 0)] * 2,
            (rw, dram, 1024): [(102928384, 0, 0)] * 2,
            (rw, dram_ssd, None): [(528384, 0, 0)] * 2,
            (rw, dram_ssd, 8): [(8916992, 0, 0)] * 2,
            (rw, dram_ssd, 1024): [(102928384, 0, 0)] * 2,
            (rw, fused_vt, None): [(528384, 0, 0)] * 2,
            (rw, fused_vt, 8): [(8916992, 0, 0)] * 2,
            (rw, fused_vt, 1024): [(102928384, 0, 0)] * 2,
        }
        actual = {
            (sharding_type, route, cap): [
                (s.hbm, s.ddr, s.ssd)
                for s in self._estimate_key_value_storages(
                    sharding_type,
                    route,
                    None if cap is None else KeyValueParams(max_l1_cache_size=cap),
                )
            ]
            for sharding_type in self._KV_SHARDINGS
            for route in self._KV_ROUTES
            for cap in (None, 8, 1024)
        }
        self.assertEqual(actual, goldens, msg=repr(actual))

    def _weight_init_on_cpu_storage(
        self,
        weight_init_on_cpu: bool,
        quantized_weight_dtype: Optional[DataType] = None,
    ) -> Storage:
        topology = Topology(world_size=2, compute_device="cuda")
        # The flag reaches the estimator the same way it reaches the kernel --
        # through the sharder's `fused_params` -- so a plan can never disagree
        # with where the weights actually get allocated.
        enumerator = EmbeddingEnumerator(
            topology=topology,
            batch_size=BATCH_SIZE,
            constraints=(
                {
                    "table_0": ParameterConstraints(
                        quantized_weight_dtype=quantized_weight_dtype
                    )
                }
                if quantized_weight_dtype is not None
                else None
            ),
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
                data_type=DataType.FP32,
            )
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])
        sharding_options = enumerator.enumerate(
            module=model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    TestEBCSharder(
                        sharding_type=ShardingType.TABLE_WISE.value,
                        kernel_type=EmbeddingComputeKernel.FUSED.value,
                        fused_params=(
                            {"weight_init_on_cpu": True} if weight_init_on_cpu else {}
                        ),
                    ),
                )
            ],
        )
        self.assertEqual(len(sharding_options), 1)
        self.assertEqual(len(sharding_options[0].shards), 1)
        storage = sharding_options[0].shards[0].storage
        assert storage is not None
        return storage

    def test_weight_init_on_cpu_without_quantized_dtype_keeps_hbm(self) -> None:
        # FP32 weight tensor bytes for the full (table-wise) shard.
        weight_bytes = 100 * 64 * 4
        baseline = self._weight_init_on_cpu_storage(weight_init_on_cpu=False)
        cpu_init = self._weight_init_on_cpu_storage(weight_init_on_cpu=True)

        # Without a quantized dtype the HBM footprint after quantization is
        # unknown, so HBM keeps the full-precision charge; DDR gains the weights.
        self.assertEqual(cpu_init.hbm, baseline.hbm)
        self.assertEqual(cpu_init.ddr - baseline.ddr, weight_bytes)

    def test_weight_init_on_cpu_charges_quantized_weights_to_hbm(self) -> None:
        weight_bytes = 100 * 64 * 4
        baseline = self._weight_init_on_cpu_storage(weight_init_on_cpu=False)
        for quantized_weight_dtype, quantized_bytes in [
            (DataType.FP16, weight_bytes // 2),
            (DataType.BF16, weight_bytes // 2),
            (DataType.NFP8, weight_bytes // 4),
        ]:
            with self.subTest(quantized_weight_dtype=quantized_weight_dtype):
                cpu_init = self._weight_init_on_cpu_storage(
                    weight_init_on_cpu=True,
                    quantized_weight_dtype=quantized_weight_dtype,
                )
                # Full-precision weights move to DDR; HBM holds them at the
                # quantized dtype. Everything else (optimizer/cache/pipeline)
                # stays put.
                self.assertEqual(
                    baseline.hbm - cpu_init.hbm, weight_bytes - quantized_bytes
                )
                self.assertEqual(cpu_init.ddr - baseline.ddr, weight_bytes)

    def test_quantized_weight_dtype_ignored_without_weight_init_on_cpu(self) -> None:
        baseline = self._weight_init_on_cpu_storage(weight_init_on_cpu=False)
        with_dtype = self._weight_init_on_cpu_storage(
            weight_init_on_cpu=False, quantized_weight_dtype=DataType.FP16
        )
        self.assertEqual(with_dtype, baseline)

    def _shards_by_option(
        self,
        weight_init_on_cpu: bool,
        quantized_weight_dtype: Optional[DataType] = None,
    ) -> Dict[Tuple[str, str], List[Shard]]:
        enumerator = EmbeddingEnumerator(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=BATCH_SIZE,
            constraints=(
                {
                    "table_0": ParameterConstraints(
                        quantized_weight_dtype=quantized_weight_dtype
                    )
                }
                if quantized_weight_dtype is not None
                else None
            ),
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
                data_type=DataType.FP32,
            )
        ]
        sharding_options = enumerator.enumerate(
            module=TestSparseNN(tables=tables, weighted_tables=[]),
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(
                        fused_params=(
                            {"weight_init_on_cpu": True} if weight_init_on_cpu else None
                        )
                    ),
                )
            ],
        )
        return {
            (option.sharding_type, option.compute_kernel): option.shards
            for option in sharding_options
        }

    def test_weight_init_on_cpu_only_changes_fused_storage(self) -> None:
        # The flag and dtype only re-account weight storage, and only for the
        # fused kernel: its TBE is the one that allocates weights on the host and
        # gets quantized onto the device. Perf must be unchanged for every option.
        baseline = self._shards_by_option(weight_init_on_cpu=False)
        cpu_init = self._shards_by_option(
            weight_init_on_cpu=True, quantized_weight_dtype=DataType.NFP8
        )
        self.assertEqual(baseline.keys(), cpu_init.keys())
        for key, baseline_shards in baseline.items():
            sharding_type, compute_kernel = key
            with self.subTest(
                sharding_type=sharding_type, compute_kernel=compute_kernel
            ):
                cpu_init_shards = cpu_init[key]
                self.assertEqual(
                    [shard.perf for shard in cpu_init_shards],
                    [shard.perf for shard in baseline_shards],
                )
                if compute_kernel != EmbeddingComputeKernel.FUSED.value:
                    self.assertEqual(
                        [shard.storage for shard in cpu_init_shards],
                        [shard.storage for shard in baseline_shards],
                    )

    def test_quantized_weights_split_per_shard(self) -> None:
        # Row-wise over 2 shards: each shard holds half the rows, so it is
        # charged half of the full-precision bytes to DDR and half of the
        # quantized bytes to HBM.
        tensor = torch.empty(10, 10, dtype=torch.float32, device="meta")
        hbm_sizes, ddr_sizes = _maybe_charge_weights_to_ddr(
            hbm_specific_sizes=[1000, 1000],
            ddr_specific_sizes=[0, 0],
            hbm_storage=400,
            tensor=tensor,
            shard_sizes=[[5, 10], [5, 10]],
            sharding_type=ShardingType.ROW_WISE.value,
            compute_device="cuda",
            weight_init_on_cpu=True,
            compute_kernel=EmbeddingComputeKernel.FUSED.value,
            use_virtual_table=False,
            quantized_weight_dtype=DataType.FP16,
        )
        self.assertEqual(hbm_sizes, [1000 - 200 + 100, 1000 - 200 + 100])
        self.assertEqual(ddr_sizes, [200, 200])

    def test_unsupported_quantized_weight_dtype_raises(self) -> None:
        tensor = torch.empty(10, 10, dtype=torch.float32, device="meta")
        with self.assertRaisesRegex(ValueError, "Unsupported quantized_weight_dtype"):
            _calculate_quantized_weight_bytes(tensor, DataType.INT8)

    def test_wider_quantized_weight_dtype_raises(self) -> None:
        tensor = torch.empty(10, 10, dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "wider than the table's weight dtype"):
            _calculate_quantized_weight_bytes(tensor, DataType.FP32)

    def test_weight_init_on_cpu_negative_hbm_raises(self) -> None:
        # HBM sizes smaller than the weight tensor would go negative after the
        # move, which the planner would read as free HBM.
        with self.assertRaises(ValueError) as ctx:
            _maybe_charge_weights_to_ddr(
                hbm_specific_sizes=[100],
                ddr_specific_sizes=[0],
                hbm_storage=1000,
                tensor=torch.empty(10, 10, dtype=torch.float32, device="meta"),
                shard_sizes=[[10, 10]],
                sharding_type=ShardingType.TABLE_WISE.value,
                compute_device="cuda",
                weight_init_on_cpu=True,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
                use_virtual_table=False,
                quantized_weight_dtype=DataType.FP16,
            )
        self.assertIn(
            "Negative HBM size detected in hbm_specific_sizes[0]=-700",
            str(ctx.exception),
        )


def _intnbit_tbe_bytes(
    rows: int, cols: int, dtype: DataType, row_alignment: int
) -> int:
    """Weight bytes of a real CPU-built inference TBE holding one rows x cols table."""
    sparse_type = SparseType.INT8 if dtype == DataType.INT8 else SparseType.INT4
    tbe = IntNBitTableBatchedEmbeddingBagsCodegen(
        embedding_specs=[("t", rows, cols, sparse_type, EmbeddingLocation.HOST)],
        device="cpu",
        row_alignment=row_alignment,
    )
    tbe.initialize_weights()
    return tbe.host_size


class TestTrainingQuantUvmPlanning(unittest.TestCase):
    """A training sharder's QUANT_UVM table: the inference TBE, IntNBit rows in host
    memory, planned only when its constraint names the kernel and an INT8/INT4 dtype."""

    def _enumerate(
        self,
        constraint: Optional[ParameterConstraints],
        embedding_dim: int = 160,
        sharding_type: str = ShardingType.TABLE_WISE.value,
        estimator: Optional[EmbeddingStorageEstimator] = None,
    ) -> List[ShardingOption]:
        enumerator = EmbeddingEnumerator(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=BATCH_SIZE,
            constraints={"table_0": constraint} if constraint is not None else None,
            estimator=estimator,
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=embedding_dim,
                name="table_0",
                feature_names=["feature_0"],
                data_type=DataType.FP16,
            )
        ]
        return enumerator.enumerate(
            module=TestSparseNN(tables=tables, weighted_tables=[]),
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    TestEBCSharder(
                        sharding_type=sharding_type,
                        kernel_type=EmbeddingComputeKernel.QUANT_UVM.value,
                    ),
                )
            ],
        )

    def test_intnbit_weight_sizes_match_inference_tbe(self) -> None:
        for dtype in (DataType.INT8, DataType.INT4):
            for cols in (64, 96, 160, 256):
                for compute_device, row_alignment in (("cuda", 16), ("cpu", 1)):
                    with self.subTest(
                        dtype=dtype, cols=cols, compute_device=compute_device
                    ):
                        self.assertEqual(
                            _calculate_intnbit_weight_sizes(
                                shard_sizes=[[100, cols]],
                                quantized_weight_dtype=dtype,
                                compute_device=compute_device,
                            ),
                            [_intnbit_tbe_bytes(100, cols, dtype, row_alignment)],
                        )

    def test_intnbit_weight_sizes_refuse_a_float_dtype(self) -> None:
        with self.assertRaisesRegex(ValueError, "INT8 or INT4"):
            _calculate_intnbit_weight_sizes([[100, 64]], DataType.FP16, "cuda")

    def test_table_wise_option_charges_intnbit_rows_to_ddr(self) -> None:
        for dtype in (DataType.INT8, DataType.INT4):
            with self.subTest(dtype=dtype):
                (option,) = self._enumerate(
                    ParameterConstraints(
                        compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                        quantized_weight_dtype=dtype,
                    )
                )
                self.assertEqual(option.quantized_weight_dtype, dtype)
                (shard,) = option.shards
                assert shard.storage is not None and shard.perf is not None
                # Exactly the TBE's rows: no optimizer or cache-auxiliary bytes.
                self.assertEqual(
                    shard.storage.ddr, _intnbit_tbe_bytes(100, 160, dtype, 16)
                )
                # The inference TBE has no backward pass.
                self.assertEqual(shard.perf.bwd_compute, 0.0)
                self.assertEqual(shard.perf.bwd_comms, 0.0)
                self.assertGreater(shard.perf.fwd_compute, 0.0)

    def test_priced_from_the_option_when_the_estimator_has_no_constraints(self) -> None:
        # The option carries the dtype the enumerator validated; an estimator built
        # without the enumerator's constraints prices the same IntNBit rows.
        (option,) = self._enumerate(
            ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                quantized_weight_dtype=DataType.INT4,
            ),
            estimator=EmbeddingStorageEstimator(
                topology=Topology(world_size=2, compute_device="cuda")
            ),
        )
        self.assertEqual(
            cast(Storage, option.shards[0].storage).ddr,
            _intnbit_tbe_bytes(100, 160, DataType.INT4, 16),
        )

    def test_virtual_table_flag_does_not_reprice_intnbit_rows(self) -> None:
        (option,) = self._enumerate(
            ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                quantized_weight_dtype=DataType.INT8,
                use_virtual_table=True,
            )
        )
        (shard,) = option.shards
        assert shard.storage is not None
        self.assertEqual(
            shard.storage.ddr, _intnbit_tbe_bytes(100, 160, DataType.INT8, 16)
        )

    def test_column_wise_option_prices_each_shard(self) -> None:
        options = self._enumerate(
            ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                quantized_weight_dtype=DataType.INT8,
                min_partition=128,
            ),
            embedding_dim=256,
            sharding_type=ShardingType.COLUMN_WISE.value,
        )
        (option,) = options
        self.assertEqual([shard.size for shard in option.shards], [[100, 128]] * 2)
        expected = _intnbit_tbe_bytes(100, 128, DataType.INT8, 16)
        self.assertEqual(
            [cast(Storage, shard.storage).ddr for shard in option.shards],
            [expected, expected],
        )

    def test_not_offered_without_a_constraint_naming_it(self) -> None:
        # The test sharder offers only QUANT_UVM, so a table planned without a
        # constraint naming it has no option at all.
        for constraint in (None, ParameterConstraints()):
            with self.subTest(constraint=constraint):
                with self.assertRaisesRegex(
                    RuntimeError, "No available sharding type and compute kernel"
                ):
                    self._enumerate(constraint)

    def test_refuses_a_missing_or_float_dtype(self) -> None:
        for dtype in (None, DataType.FP16, DataType.NFP8):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, "quantized_weight_dtype"):
                    self._enumerate(
                        ParameterConstraints(
                            compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                            quantized_weight_dtype=dtype,
                        )
                    )

    def test_sharding_plan_carries_the_dtype(self) -> None:
        (option,) = self._enumerate(
            ParameterConstraints(
                compute_kernels=[EmbeddingComputeKernel.QUANT_UVM.value],
                quantized_weight_dtype=DataType.INT4,
            )
        )
        option.shards[0].rank = 1
        plan = to_sharding_plan([option], Topology(world_size=2, compute_device="cuda"))
        (module_plan,) = plan.plan.values()
        parameter_sharding = cast(EmbeddingModuleShardingPlan, module_plan)["table_0"]
        self.assertEqual(parameter_sharding.quantized_weight_dtype, DataType.INT4)

    def test_inference_sharder_quant_uvm_is_unchanged(self) -> None:
        # The quant sharder keeps its own pricing (BASE_QUANT) and needs no
        # constraint; the training-only guard and dtype never apply to it.
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        quant_model = quantize(
            TestSparseNN(tables=tables, weighted_tables=[]), inplace=True
        )
        enumerator = EmbeddingEnumerator(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=BATCH_SIZE,
            estimator=EmbeddingStorageEstimator(
                topology=Topology(world_size=2, compute_device="cuda"),
                is_inference=True,
            ),
        )
        options = [
            option
            for option in enumerator.enumerate(
                module=quant_model,
                sharders=[
                    cast(
                        ModuleSharder[torch.nn.Module],
                        QuantEmbeddingBagCollectionSharder(),
                    )
                ],
            )
            if option.compute_kernel == EmbeddingComputeKernel.QUANT_UVM.value
            and option.sharding_type == ShardingType.TABLE_WISE.value
        ]
        (option,) = options
        self.assertIsNone(option.quantized_weight_dtype)
        expected_ddr = compute_storage_usage(
            option.tensor,
            "cuda",
            EmbeddingComputeKernel.QUANT_UVM.value,
            StorageUsageType.BASE_QUANT,
        )["ddr"]
        self.assertEqual(cast(Storage, option.shards[0].storage).ddr, expected_ddr)


class TestEmbeddingOffloadStats(unittest.TestCase):
    def test_basic(self) -> None:
        stats = EmbeddingOffloadStats(
            cacheability=0.42,
            expected_lookups=31,
            mrc_hist_counts=torch.tensor([99, 98, 97]),
            height=92,
        )
        self.assertEqual(stats.cacheability, 0.42)
        self.assertEqual(stats.expected_lookups, 31)
        self.assertEqual(stats.expected_miss_rate(0), 1.0)
        self.assertEqual(stats.expected_miss_rate(1), 0.0)
        self.assertAlmostEqual(
            stats.expected_miss_rate(0.5), 1 - (99 + 98) / (99 + 98 + 97)
        )

    def test_estimate_cache_miss_rate(self) -> None:
        hist = torch.tensor([0, 6, 0, 8])
        bins = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        miss_rates = EmbeddingOffloadStats.estimate_cache_miss_rate(
            torch.tensor([0, 1, 2, 3, 4]), hist, bins
        )
        m = 1 - (6 / (6 + 8))  # from hist counts above
        want = [
            1,  # size 0 - 100% miss
            1,  # size 1 - 100%, no immediate repetitions
            m,  # size 2 - m (~57%) miss, 6 occurrences
            m,  # size 3 - same as size 2, no 3 stack distances,
            #              so increasing cache by 1 doesn't help
            0,  # size 4 - 0% miss rate, everything fits
        ]
        torch.testing.assert_close(miss_rates, torch.tensor(want))

        # test with bigger bins to better validate boundary conditions
        # create simple linear miss rate curve
        trace = torch.arange(100.0)
        hist = torch.histc(trace, bins=10, min=0, max=100)
        bins = torch.linspace(0, 100, len(hist) + 1)
        cache_heights = [0, 9, 10, 11, 89, 99, 100]
        miss_rates = EmbeddingOffloadStats.estimate_cache_miss_rate(
            torch.tensor(cache_heights), hist, bins
        )
        want = [
            1,  # 0 ->  no cache, 100% miss
            0.9,  # 9 ->  bin 0, which is all cache sizes <= 10, has 90 misses of 100, so 90% miss
            0.9,  # 10 -> bin 0, same as above
            0.8,  # 11 -> bin 1, cache sizes (10, 20], 80 misses out of 100, so 80% miss
            0.1,  # 89 -> bin 8, cache sizes (80, 90], 10 misses out of 100, so 10% miss
            0,  # 99 -> bin 9, cache sizes (90, 100], final last bin gets scaled to 1, so 0% misses
            0,  # 100 -> off the end of the histogram, 0% misses
        ]
        torch.testing.assert_close(miss_rates, torch.tensor(want))
        # test using 0-d tensors works as well
        miss_rates = torch.tensor(
            [
                EmbeddingOffloadStats.estimate_cache_miss_rate(
                    torch.tensor(x), hist, bins
                )
                for x in cache_heights
            ]
        )
        torch.testing.assert_close(miss_rates, torch.tensor(want))

        # test features no with no data return non-nan
        hist = torch.tensor([0, 0])
        bins = torch.tensor([0, 1, 2])
        miss_rates = EmbeddingOffloadStats.estimate_cache_miss_rate(
            torch.tensor([0, 1, 2]), hist, bins
        )
        torch.testing.assert_close(miss_rates, torch.tensor([0.0, 0.0, 0.0]))
        # test 0-d case
        miss_rates = torch.tensor(
            [
                EmbeddingOffloadStats.estimate_cache_miss_rate(
                    torch.tensor(x), hist, bins
                )
                for x in [0, 1, 2]
            ]
        )
        torch.testing.assert_close(miss_rates, torch.tensor([0.0, 0.0, 0.0]))


class TestComputeStorageUsage(unittest.TestCase):
    def test_base_quant_hbm(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="fused",
            storage_usage_type=StorageUsageType.BASE_QUANT,
        )
        expected = get_tensor_size_bytes(tensor) + tensor.shape[0] * 4
        self.assertEqual(result, {"hbm": expected})

    def test_base_quant_uvm(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="quant_uvm",
            storage_usage_type=StorageUsageType.BASE_QUANT,
        )
        expected = get_tensor_size_bytes(tensor) + tensor.shape[0] * 4
        self.assertEqual(result, {"ddr": expected})

    def test_base_fused_uvm(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="fused_uvm",
            storage_usage_type=StorageUsageType.BASE,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"ddr": expected})

    def test_base_triton_uvm(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="triton_uvm",
            storage_usage_type=StorageUsageType.BASE,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"ddr": expected})

    def test_base_cuda(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="fused",
            storage_usage_type=StorageUsageType.BASE,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"hbm": expected})

    def test_base_cpu(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cpu",
            compute_kernel="fused",
            storage_usage_type=StorageUsageType.BASE,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"ddr": expected})

    def test_default_cuda(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="cuda",
            compute_kernel="fused",
            storage_usage_type=StorageUsageType.DEFAULT,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"hbm": expected})

    def test_unknown_device_defaults_to_hbm(self) -> None:
        tensor = torch.zeros(100, 64)
        result = compute_storage_usage(
            tensor,
            compute_device_type="tpu",
            compute_kernel="fused",
            storage_usage_type=StorageUsageType.DEFAULT,
        )
        expected = get_tensor_size_bytes(tensor)
        self.assertEqual(result, {"hbm": expected})


class TestValidateIoSizes(unittest.TestCase):
    def test_valid_sizes_no_assertion(self) -> None:
        result = _validate_io_sizes([100, 200], [300, 400], "table_wise")
        self.assertIsNone(result)

    def test_negative_input_size_asserts(self) -> None:
        with self.assertRaises(AssertionError) as ctx:
            _validate_io_sizes([-1, 100], [200, 300], "table_wise")
        self.assertIn(
            "Negative value detected in input_sizes[0]=-1", str(ctx.exception)
        )

    def test_negative_output_size_asserts(self) -> None:
        with self.assertRaises(AssertionError) as ctx:
            _validate_io_sizes([100, 200], [-5, 300], "row_wise")
        self.assertIn(
            "Negative value detected in output_sizes[0]=-5", str(ctx.exception)
        )

    def test_nan_input_size_asserts(self) -> None:
        with self.assertRaises(AssertionError) as ctx:
            _validate_io_sizes([float("nan"), 100], [200, 300], "column_wise")
        self.assertIn("NaN detected in input_sizes[0]", str(ctx.exception))

    def test_nan_output_size_asserts(self) -> None:
        with self.assertRaises(AssertionError) as ctx:
            _validate_io_sizes([100, 200], [300, float("nan")], "data_parallel")
        self.assertIn("NaN detected in output_sizes[1]", str(ctx.exception))


class TestCalculateShardIoSizesValidation(unittest.TestCase):
    def test_valid_tw_sizes_are_non_negative(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="table_wise",
            batch_sizes=[32],
            world_size=2,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[100, 64]],
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        for size in input_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))
        for size in output_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))

    def test_valid_rw_sizes_are_non_negative(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="row_wise",
            batch_sizes=[32],
            world_size=2,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[50, 64], [50, 64]],
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        for size in input_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))
        for size in output_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))

    def test_valid_cw_sizes_are_non_negative(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="column_wise",
            batch_sizes=[32],
            world_size=2,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[100, 32], [100, 32]],
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        for size in input_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))
        for size in output_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))

    def test_valid_dp_sizes_are_non_negative(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="data_parallel",
            batch_sizes=[32],
            world_size=2,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[100, 64], [100, 64]],
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        for size in input_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))
        for size in output_sizes:
            self.assertGreaterEqual(size, 0)
            self.assertFalse(math.isnan(size))

    def test_twrw_input_sizes_use_all_row_shards(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="table_row_wise",
            batch_sizes=[32],
            world_size=4,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[25, 64]] * 4,
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        self.assertEqual(input_sizes, [1280] * 4)
        self.assertEqual(output_sizes, [32768] * 4)

    def test_grid_input_sizes_keep_local_world_size_divisor(self) -> None:
        input_sizes, _ = _calculate_shard_io_sizes(
            sharding_type="grid_shard",
            batch_sizes=[32],
            world_size=4,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[50, 32]] * 4,
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        self.assertEqual(input_sizes, [2560] * 4)

    def test_zero_shard_sizes_produce_zero_io(self) -> None:
        input_sizes, output_sizes = _calculate_shard_io_sizes(
            sharding_type="row_wise",
            batch_sizes=[32],
            world_size=2,
            local_world_size=2,
            input_lengths=[10.0],
            emb_dim=64,
            shard_sizes=[[0, 0], [100, 64]],
            input_data_type_size=4.0,
            output_data_type_size=4.0,
            num_poolings=[1.0],
            is_pooled=True,
        )
        self.assertEqual(input_sizes[0], 0)
        self.assertEqual(output_sizes[0], 0)
        self.assertGreater(input_sizes[1], 0)
        self.assertGreater(output_sizes[1], 0)


class TestValidatePerf(unittest.TestCase):
    def test_valid_perf_no_assertion(self) -> None:
        perf = Perf(
            fwd_compute=1.0,
            fwd_comms=2.0,
            bwd_compute=1.5,
            bwd_comms=2.5,
        )
        _validate_perf(perf, "table_0", "table_wise")

    def test_nan_fwd_compute_asserts(self) -> None:
        perf = Perf(
            fwd_compute=float("nan"),
            fwd_comms=2.0,
            bwd_compute=1.5,
            bwd_comms=2.5,
        )
        with self.assertRaises(AssertionError) as ctx:
            _validate_perf(perf, "table_0", "table_wise")
        self.assertIn("NaN detected in Perf.fwd_compute", str(ctx.exception))

    def test_negative_bwd_comms_asserts(self) -> None:
        perf = Perf(
            fwd_compute=1.0,
            fwd_comms=2.0,
            bwd_compute=1.5,
            bwd_comms=-3.0,
        )
        with self.assertRaises(AssertionError) as ctx:
            _validate_perf(perf, "table_0", "row_wise")
        self.assertIn(
            "Negative value detected in Perf.bwd_comms=-3.0", str(ctx.exception)
        )

    def test_nan_prefetch_compute_asserts(self) -> None:
        perf = Perf(
            fwd_compute=1.0,
            fwd_comms=2.0,
            bwd_compute=1.5,
            bwd_comms=2.5,
            prefetch_compute=float("nan"),
        )
        with self.assertRaises(AssertionError) as ctx:
            _validate_perf(perf, "table_0", "table_wise")
        self.assertIn("NaN detected in Perf.prefetch_compute", str(ctx.exception))

    def test_negative_input_dist_comms_asserts(self) -> None:
        perf = Perf(
            fwd_compute=1.0,
            fwd_comms=2.0,
            bwd_compute=1.5,
            bwd_comms=2.5,
            input_dist_comms=-0.5,
        )
        with self.assertRaises(AssertionError) as ctx:
            _validate_perf(perf, "table_0", "column_wise")
        self.assertIn(
            "Negative value detected in Perf.input_dist_comms=-0.5", str(ctx.exception)
        )

    def test_multiple_invalid_fields_first_fails(self) -> None:
        perf = Perf(
            fwd_compute=-1.0,
            fwd_comms=float("nan"),
            bwd_compute=1.5,
            bwd_comms=2.5,
        )
        with self.assertRaises(AssertionError) as ctx:
            _validate_perf(perf, "table_0", "table_wise")
        self.assertIn("Negative value detected in Perf.fwd_compute", str(ctx.exception))
