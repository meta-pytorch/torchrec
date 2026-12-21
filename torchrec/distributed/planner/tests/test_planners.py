#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import dataclasses
import tempfile
import unittest
from typing import cast, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from torchrec import EmbeddingBagCollection, EmbeddingConfig
from torchrec.distributed.batched_embedding_kernel import (
    _populate_ssd_tbe_params,
    key_value_l1_device_bytes,
)
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.fp_embeddingbag import (
    FeatureProcessedEmbeddingBagCollectionSharder,
)
from torchrec.distributed.planner.constants import BATCH_SIZE, HBM_CAP
from torchrec.distributed.planner.enumerators import EmbeddingEnumerator
from torchrec.distributed.planner.estimator.types import (
    HardwarePerfConfig,
    ShardPerfContext,
)
from torchrec.distributed.planner.partitioners import (
    GreedyPerfPartitioner,
    ShardingOptionGroup,
)
from torchrec.distributed.planner.perf_models import NoopPerfModel
from torchrec.distributed.planner.planners import (
    _key_value_l1_left_out,
    EmbeddingShardingPlanner,
    extract_plan,
    validate_compute_kernels,
    validate_modules_inclusion_in_sharding_plan,
)
from torchrec.distributed.planner.proposers import EmbeddingOffloadScaleupProposer
from torchrec.distributed.planner.shard_estimators import EmbeddingStorageEstimator
from torchrec.distributed.planner.stats import EmbeddingStats
from torchrec.distributed.planner.storage_reservations import (
    FixedAbsoluteStorageReservation,
    HeuristicalStorageReservation,
    SKUAwareStorageReservation,
)
from torchrec.distributed.planner.types import (
    DeviceHardware,
    hash_planner_context_inputs_str,
    KeyValueL1Booking,
    ParameterConstraints,
    PartitionByType,
    Perf,
    PlanLoader,
    PlannerContextFingerprintError,
    PlannerError,
    PlannerErrorType,
    Shard,
    SharderData,
    ShardingOption,
    Stats,
    Storage,
    Topology,
)
from torchrec.distributed.sharding_plan import get_default_sharders
from torchrec.distributed.test_utils.test_model import TestSparseNN
from torchrec.distributed.types import (
    BoundsCheckMode,
    CacheAlgorithm,
    CacheParams,
    DataType,
    EmbeddingModuleShardingPlan,
    EnumerableShardingSpec,
    KeyValueParams,
    ModuleSharder,
    ShardingEnv,
    ShardingPlan,
    ShardingType,
    StorageUsageType,
)
from torchrec.distributed.utils import none_throws
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.feature_processor_ import PositionWeightedModuleCollection
from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection


class TWvsRWSharder(EmbeddingBagCollectionSharder):
    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.ROW_WISE.value, ShardingType.TABLE_WISE.value]

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        return [EmbeddingComputeKernel.FUSED.value]


class TWSharder(EmbeddingBagCollectionSharder):
    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.TABLE_WISE.value]

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        return [EmbeddingComputeKernel.FUSED.value]


class TestEmbeddingShardingPlanner(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
        )
        self.planner = EmbeddingShardingPlanner(topology=self.topology)

    def test_tw_rank_assignment(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[TWSharder()])
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        ]
        for rank_list in ranks:
            for rank in rank_list:
                self.assertTrue(0 <= rank <= 1, f"Rank {rank} not in [0,1]")

    def test_tw_solution(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[TWvsRWSharder()])
        expected_ranks = [[0], [0], [1], [1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        ]

        self.assertEqual(sorted(expected_ranks), sorted(ranks))

    def test_hidden_rw_solution(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(3)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[TWvsRWSharder()])
        expected_ranks = [[0], [0, 1], [1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        ]

        self.assertEqual(sorted(expected_ranks), sorted(ranks))

    def test_never_fit(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=10000000,
                embedding_dim=10000000,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))

        with self.assertRaises(PlannerError) as context:
            # pyrefly: ignore[bad-argument-type, missing-argument]
            self.planner.plan(module=model, sharders=[TWvsRWSharder()])
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )

        # since it has negative storage_constraint
        self.assertEqual(self.planner._num_proposals, 0)

    def test_fail_then_rerun(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=4096,
                embedding_dim=128,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(1)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))

        with self.assertRaises(PlannerError) as context:
            # pyrefly: ignore[bad-argument-type, missing-argument]
            self.planner.plan(module=model, sharders=[TWSharder()])
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.STRICT_CONSTRAINTS
        )

        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[TWvsRWSharder()])
        expected_ranks = [[0, 1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        ]

        self.assertEqual(sorted(expected_ranks), sorted(ranks))

    def test_no_sharders(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[])

        self.assertEqual(sharding_plan, ShardingPlan({}))


class TestNoPlanDiagnostic(unittest.TestCase):
    """The no-plan diagnostic must never fail on a non-percentage reservation.

    The message is built only when planning has ALREADY failed, so raising inside
    it replaces a real PlannerError with an unrelated AttributeError and hides the
    error type the caller needs. `SKUAwareStorageReservation` has no `_percentage`.
    """

    def test_sku_aware_reports_planner_error_not_attribute_error(self) -> None:
        # The reservation must SUCCEED and planning must then fail, so execution
        # reaches the no-plan diagnostic. Tables large enough to fail reserve()
        # would raise INSUFFICIENT_STORAGE first and never exercise the branch --
        # which is how the first version of this test passed against the bug.
        tables = [
            EmbeddingBagConfig(
                num_embeddings=10000000,
                embedding_dim=256,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=2, hbm_cap=1024 * 1024 * 1024, compute_device="cuda"
            ),
            storage_reservation=SKUAwareStorageReservation(margin_bytes=0),
        )
        with self.assertRaises(PlannerError) as context:
            # pyrefly: ignore[bad-argument-type, missing-argument]
            planner.plan(module=model, sharders=[TWvsRWSharder()])
        # The specific type matters: an AttributeError escaping the diagnostic
        # would surface as a non-PlannerError and mask the real cause.
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )


class TestDefaultTopology(unittest.TestCase):
    """Without a topology, the planner uses the memory of the CUDA device as
    the HBM capacity instead of the 32 GB HBM_CAP default."""

    @patch("torch.cuda.get_device_properties")
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torchrec.distributed.planner.planners.get_device_type", return_value="cuda")
    @patch("torch.distributed.get_world_size", return_value=2)
    def test_hbm_cap_from_cuda_device(
        self,
        _get_world_size: MagicMock,
        _get_device_type: MagicMock,
        _is_available: MagicMock,
        get_device_properties: MagicMock,
    ) -> None:
        get_device_properties.return_value = MagicMock(total_memory=141 << 30)
        planner = EmbeddingShardingPlanner()
        self.assertEqual(
            [device.storage.hbm for device in planner._topology.devices],
            [141 << 30, 141 << 30],
        )

    @patch("torchrec.distributed.planner.planners.get_device_type", return_value="cuda")
    @patch("torch.distributed.get_world_size", return_value=2)
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.get_device_properties")
    def test_collective_capacity(
        self,
        props: MagicMock,
        available: MagicMock,
        _world: MagicMock,
        device_type: MagicMock,
    ) -> None:
        props.return_value = MagicMock(total_memory=80 << 30)
        pg = MagicMock(spec=torch.distributed.ProcessGroup)
        pg.rank.return_value = 0
        pg.size.return_value = 2

        def peer_limit(
            tensor: torch.Tensor, op: object, group: object, group_dst: int
        ) -> None:
            self.assertEqual(group_dst, 0)
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            self.assertIs(group, pg)
            tensor.clamp_max_(24 << 30)

        def check(planner: EmbeddingShardingPlanner, expected: int) -> None:
            def record(*args: object) -> None:
                self.assertEqual(
                    [d.storage.hbm for d in planner._topology.devices], [expected] * 2
                )

            with patch.object(planner, "plan", side_effect=record) as plan:
                planner.collective_plan(nn.Identity(), [], pg)
                plan.assert_called_once()

        with (
            patch("torch.distributed.reduce", side_effect=peer_limit) as reduce,
            patch("torch.distributed.broadcast_object_list"),
            patch.object(pg, "_device_types", [torch.device("cpu")]),
        ):
            planner = EmbeddingShardingPlanner()
            reduce.assert_not_called()
            check(planner, 24 << 30)
            self.assertEqual(
                [d.storage.hbm for d in planner._topology.devices], [80 << 30] * 2
            )
            # A CUDA dry run may have only the fallback budget on rank 0.
            # A smaller peer should still constrain the collective plan.
            available.return_value = False
            fallback = EmbeddingShardingPlanner()
            check(fallback, 24 << 30)
            self.assertEqual(
                [d.storage.hbm for d in fallback._topology.devices], [HBM_CAP] * 2
            )
            device_type.return_value = "cpu"
            check(EmbeddingShardingPlanner(), 0)
            override = Topology(world_size=2, compute_device="cuda", hbm_cap=48 << 30)
            check(EmbeddingShardingPlanner(topology=override), 48 << 30)
            with patch.object(planner, "plan", side_effect=RuntimeError("plan failed")):
                with self.assertRaisesRegex(RuntimeError, "plan failed"):
                    planner.collective_plan(nn.Identity(), [], pg)
            self.assertEqual(
                [d.storage.hbm for d in planner._topology.devices], [80 << 30] * 2
            )
            pg.rank.return_value = 1
            reduce.reset_mock()
            with (
                patch.object(planner, "plan") as plan,
                patch.object(torch.Tensor, "item") as read_capacity,
            ):
                planner.collective_plan(nn.Identity(), [], pg)
                plan.assert_not_called()
                reduce.assert_called_once()
                read_capacity.assert_not_called()
            pg.rank.return_value = 0
            pg.size.return_value = 1
            reduce.reset_mock()
            check(planner, 80 << 30)
            reduce.assert_not_called()


class TestEmbeddingShardingPlannerWithConstraints(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        self.constraints = {
            "table_0": ParameterConstraints(
                enforce_hbm=True,
                cache_params=CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                ),
                feature_names=self.tables[0].feature_names,
            ),
            "table_1": ParameterConstraints(
                enforce_hbm=False,
                stochastic_rounding=True,
                feature_names=self.tables[1].feature_names,
            ),
            "table_2": ParameterConstraints(
                bounds_check_mode=BoundsCheckMode.FATAL,
                feature_names=self.tables[2].feature_names,
            ),
            "table_3": ParameterConstraints(
                cache_params=CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                    load_factor=0.1,
                    reserved_memory=1.0,
                    precision=DataType.FP16,
                ),
                feature_names=self.tables[3].feature_names,
            ),
        }
        self.planner = EmbeddingShardingPlanner(
            topology=self.topology, constraints=self.constraints
        )

    def test_fused_paramters_from_constraints(self) -> None:
        model = TestSparseNN(tables=self.tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=get_default_sharders())

        expected_fused_params = {
            "table_0": (
                CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                    load_factor=None,
                    reserved_memory=None,
                    precision=None,
                ),
                True,
                None,
                None,
            ),
            "table_1": (None, False, True, None),
            "table_2": (None, None, None, BoundsCheckMode.FATAL),
            "table_3": (
                CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                    load_factor=0.1,
                    reserved_memory=1.0,
                    precision=DataType.FP16,
                ),
                None,
                None,
                None,
            ),
        }

        table_names = ["table_" + str(i) for i in range(4)]
        for table in table_names:
            parameter_sharding = cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            )[table]
            self.assertEqual(
                (
                    parameter_sharding.cache_params,
                    parameter_sharding.enforce_hbm,
                    parameter_sharding.stochastic_rounding,
                    parameter_sharding.bounds_check_mode,
                ),
                expected_fused_params[table],
            )

    def test_passing_info_through_constraints(self) -> None:
        model = TestSparseNN(tables=self.tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[missing-argument]
        _ = self.planner.plan(module=model, sharders=get_default_sharders())

        best_plan: Optional[List[ShardingOption]] = self.planner._best_plan
        self.assertIsNotNone(best_plan)

        for table, constraint, sharding_option in zip(
            self.tables, self.constraints.values(), best_plan
        ):
            self.assertEqual(table.name, sharding_option.name)

            self.assertEqual(table.feature_names, sharding_option.feature_names)
            self.assertEqual(table.feature_names, constraint.feature_names)

            self.assertEqual(constraint.cache_params, sharding_option.cache_params)
            self.assertEqual(constraint.enforce_hbm, sharding_option.enforce_hbm)
            self.assertEqual(
                constraint.stochastic_rounding, sharding_option.stochastic_rounding
            )
            self.assertEqual(
                constraint.bounds_check_mode, sharding_option.bounds_check_mode
            )
            self.assertEqual(constraint.is_weighted, sharding_option.is_weighted)


class TWRWSharder(EmbeddingBagCollectionSharder):
    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.TABLE_ROW_WISE.value]

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        return [EmbeddingComputeKernel.FUSED.value]


def _multi_group_devices(
    num_groups: int, group_load: Optional[List[float]] = None
) -> List[List[DeviceHardware]]:
    """TWRW groups of two ranks, optionally preloaded to set perf order."""
    return [
        [
            DeviceHardware(
                rank=group * 2 + local,
                storage=Storage(hbm=1024 * 1024, ddr=0),
                perf=Perf(
                    fwd_compute=group_load[group] if group_load else 0.0,
                    fwd_comms=0,
                    bwd_compute=0,
                    bwd_comms=0,
                ),
            )
            for local in range(2)
        ]
        for group in range(num_groups)
    ]


def _multi_group_option(
    sharding_type: str, num_twrw_groups: int, rows: int
) -> ShardingOptionGroup:
    """One table split across two-rank TWRW groups."""
    num_shards = num_twrw_groups * 2
    block = rows // num_shards
    return ShardingOptionGroup(
        sharding_options=[
            ShardingOption(
                name="table_0",
                tensor=torch.empty((rows, 64), device="meta"),
                module=("sparse.ebc", nn.Module()),
                input_lengths=[1.0],
                batch_size=BATCH_SIZE,
                sharding_type=sharding_type,
                partition_by=PartitionByType.MULTI_HOST.value,
                compute_kernel=EmbeddingComputeKernel.FUSED.value,
                # The bare test module has no pooling metadata.
                is_pooled=True,
                shards=[
                    Shard(
                        size=[block, 64],
                        offset=[block * i, 0],
                        storage=Storage(hbm=1024, ddr=0),
                        perf=Perf(
                            fwd_compute=0, fwd_comms=0, bwd_compute=0, bwd_comms=0
                        ),
                    )
                    for i in range(num_shards)
                ],
                num_twrw_groups=num_twrw_groups,
            )
        ],
        storage_sum=Storage(hbm=num_shards * 1024, ddr=0),
        perf_sum=0.0,
        param_count=1,
    )


class TableRowWiseNumTwrwGroupsTest(unittest.TestCase):
    def setUp(self) -> None:
        gate = patch(
            "torchrec.distributed.utils.is_twrw_multi_group_enabled",
            return_value=True,
        )
        gate.start()
        self.addCleanup(gate.stop)
        self.topology = Topology(
            world_size=4,
            local_world_size=2,
            hbm_cap=1024 * 1024 * 8,
            compute_device="cuda",
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=1000,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]

    def _plan(
        self,
        constraints: Dict[str, ParameterConstraints],
        topology: Optional[Topology] = None,
    ) -> EmbeddingModuleShardingPlan:
        planner = EmbeddingShardingPlanner(
            topology=topology or self.topology, constraints=constraints
        )
        model = TestSparseNN(tables=self.tables, sparse_device=torch.device("meta"))
        plan = planner.plan(
            module=model,
            sharders=[cast(ModuleSharder[nn.Module], TWRWSharder())],
        )
        return cast(EmbeddingModuleShardingPlan, plan.plan["sparse.ebc"])

    def test_num_twrw_groups_reaches_parameter_sharding(self) -> None:
        """The constraint controls row cuts; an unset table stays unchanged."""
        ebc_plan = self._plan(
            {
                "table_0": ParameterConstraints(num_twrw_groups=2),
                "table_1": ParameterConstraints(),
            }
        )

        split = ebc_plan["table_0"]
        self.assertEqual(split.num_twrw_groups, 2)
        # An exact list catches duplicate-rank placement.
        self.assertEqual(none_throws(split.ranks), [0, 1, 2, 3])
        # Rows are partitioned, not replicated across groups.
        shards = none_throws(
            cast(EnumerableShardingSpec, none_throws(split.sharding_spec)).shards
        )
        self.assertEqual([tuple(s.shard_sizes) for s in shards], [(250, 64)] * 4)
        self.assertEqual(
            [tuple(s.shard_offsets) for s in shards],
            [(0, 0), (250, 0), (500, 0), (750, 0)],
        )

        # Unset preserves the stock single-group plan.
        stock = ebc_plan["table_1"]
        self.assertIsNone(stock.num_twrw_groups)
        self.assertIn(none_throws(stock.ranks), ([0, 1], [2, 3]))
        stock_shards = none_throws(
            cast(EnumerableShardingSpec, none_throws(stock.sharding_spec)).shards
        )
        self.assertEqual([tuple(s.shard_sizes) for s in stock_shards], [(500, 64)] * 2)

    def test_one_group_preserves_single_group_plan(self) -> None:
        sharding = self._plan({"table_0": ParameterConstraints(num_twrw_groups=1)})[
            "table_0"
        ]
        self.assertIsNone(sharding.num_twrw_groups)
        self.assertEqual(len(none_throws(sharding.ranks)), 2)

    def test_killswitch_preserves_validation_and_disables_multi_group(self) -> None:
        with patch(
            "torchrec.distributed.utils.is_twrw_multi_group_enabled",
            return_value=False,
        ):
            sharding = self._plan({"table_0": ParameterConstraints(num_twrw_groups=2)})[
                "table_0"
            ]
            self.assertIsNone(sharding.num_twrw_groups)
            self.assertEqual(len(none_throws(sharding.ranks)), 2)

            with self.assertRaisesRegex(PlannerError, "must be >= 1"):
                self._plan({"table_0": ParameterConstraints(num_twrw_groups=0)})

    def test_pod_aware_group_width(self) -> None:
        sharding = self._plan(
            {"table_0": ParameterConstraints(num_twrw_groups=2)},
            topology=Topology(
                world_size=8,
                local_world_size=2,
                pod_size=2,
                hbm_cap=1024 * 1024 * 8,
                compute_device="cuda",
            ),
        )["table_0"]
        self.assertEqual(none_throws(sharding.ranks), list(range(8)))
        shards = none_throws(
            cast(EnumerableShardingSpec, none_throws(sharding.sharding_spec)).shards
        )
        self.assertEqual([tuple(s.shard_sizes) for s in shards], [(125, 64)] * 8)

    def test_estimator_context_uses_group_count_and_validates_shards(self) -> None:
        option = _multi_group_option(
            ShardingType.TABLE_ROW_WISE.value, num_twrw_groups=2, rows=1000
        ).sharding_options[0]
        sharder_data = SharderData(
            fused_params={},
            qcomm_dtype_sizes={},
            storage_usage_type=StorageUsageType.DEFAULT,
        )

        def build_contexts(shard_sizes: List[List[int]]) -> List[ShardPerfContext]:
            return ShardPerfContext.build_shard_perf_contexts(
                config=HardwarePerfConfig(),
                shard_sizes=shard_sizes,
                sharding_option=option,
                topology=self.topology,
                constraints=None,
                sharder_data=sharder_data,
            )

        contexts = build_contexts([[250, 64]] * 4)
        self.assertEqual([ctx.table_num_twrw_groups for ctx in contexts], [2] * 4)

        with self.assertRaisesRegex(ValueError, "needs 4 shards.*got 3"):
            build_contexts([[250, 64]] * 3)

    def test_num_twrw_groups_is_always_hashed(self) -> None:
        """Every declared value contributes to the stored-plan digest."""
        hashes = {
            hash(ParameterConstraints()),
            hash(ParameterConstraints(num_twrw_groups=1)),
            hash(ParameterConstraints(num_twrw_groups=2)),
        }
        self.assertEqual(len(hashes), 3)

    def test_unusable_num_twrw_groups_is_rejected(self) -> None:
        """Reject non-positive and unavailable group counts."""
        for num_twrw_groups, message in (
            (3, "exceeds the 2 TWRW group"),
            (0, "must be >= 1"),
            (-1, "must be >= 1"),
        ):
            with self.subTest(num_twrw_groups=num_twrw_groups):
                with self.assertRaisesRegex(PlannerError, message):
                    self._plan(
                        {
                            "table_0": ParameterConstraints(
                                num_twrw_groups=num_twrw_groups
                            )
                        }
                    )

    def test_unusable_num_twrw_groups_is_rejected_for_another_sharding_type(
        self,
    ) -> None:
        """Validate values that still affect another sharding type's hash."""
        planner = EmbeddingShardingPlanner(
            topology=self.topology,
            constraints={"table_0": ParameterConstraints(num_twrw_groups=3)},
        )
        model = TestSparseNN(tables=self.tables, sparse_device=torch.device("meta"))
        with self.assertRaisesRegex(PlannerError, "exceeds the 2 TWRW group"):
            planner.plan(
                module=model,
                sharders=[cast(ModuleSharder[nn.Module], TWvsRWSharder())],
            )

    def test_multi_group_partition_places_row_blocks_in_rank_order(self) -> None:
        """TWRW placement order must remain stable across plan reloads."""
        row_wise = _multi_group_option(ShardingType.TABLE_ROW_WISE.value, 2, 1000)
        GreedyPerfPartitioner._multi_hosts_partition(
            row_wise, _multi_group_devices(2, group_load=[100.0, 0.0])
        )
        self.assertEqual(
            [shard.rank for shard in row_wise.sharding_options[0].shards], [0, 1, 2, 3]
        )

        # GRID_SHARD retains performance order.
        grid = _multi_group_option(ShardingType.GRID_SHARD.value, 2, 1000)
        GreedyPerfPartitioner._multi_hosts_partition(
            grid, _multi_group_devices(2, group_load=[100.0, 0.0])
        )
        self.assertEqual(
            [shard.rank for shard in grid.sharding_options[0].shards], [2, 3, 0, 1]
        )

    def test_multi_group_partition_rejects_insufficient_groups(self) -> None:
        """TWRW requires one available topology group per requested group."""
        with self.assertRaisesRegex(
            PlannerError, "needs 3 TWRW groups, but only 2 are available"
        ):
            GreedyPerfPartitioner._multi_hosts_partition(
                _multi_group_option(ShardingType.TABLE_ROW_WISE.value, 3, 1002),
                _multi_group_devices(2),
            )

        group = _multi_group_option(ShardingType.TABLE_ROW_WISE.value, 3, 1002)
        GreedyPerfPartitioner._multi_hosts_partition(group, _multi_group_devices(3))
        self.assertEqual(
            [shard.rank for shard in group.sharding_options[0].shards],
            [0, 1, 2, 3, 4, 5],
        )

    def test_multi_group_partition_rejects_duplicate_ranks(self) -> None:
        devices = _multi_group_devices(2)
        devices[1][0].rank = devices[0][0].rank

        with self.assertRaisesRegex(PlannerError, "requires a distinct rank"):
            GreedyPerfPartitioner._multi_hosts_partition(
                _multi_group_option(ShardingType.TABLE_ROW_WISE.value, 2, 1000),
                devices,
            )


class TestEmbeddingShardingHashPlannerContextInputs(unittest.TestCase):

    def setUp(self) -> None:
        eb_config = EmbeddingBagConfig(
            name="table_0",
            embedding_dim=160,
            num_embeddings=10000,
            feature_names=["f1"],
            data_type=DataType.FP16,
        )
        module = EmbeddingBagCollection(
            tables=[eb_config],
            is_weighted=False,
            device=torch.device(
                "meta"
            ),  # Using meta device for now since only getting search space
        )
        sharders = [EmbeddingBagCollectionSharder()]

        self.topology = Topology(
            local_world_size=8,
            world_size=1,
            compute_device="cuda",
        )
        self.batch_size = 128
        self.enumerator = EmbeddingEnumerator(
            topology=self.topology, batch_size=self.batch_size
        )
        # pyrefly: ignore[bad-argument-type]
        self.enumerator.enumerate(module, sharders)

        self.storage_reservation = HeuristicalStorageReservation(percentage=0.15)
        self.perf_model = NoopPerfModel(topology=self.topology)
        self.constraints = {"table1": ParameterConstraints()}

        self.storage_reservation.reserve(
            topology=self.topology,
            batch_size=self.batch_size,
            module=module,
            # pyrefly: ignore[bad-argument-type]
            sharders=sharders,
            constraints=self.constraints,
        )

    def test_hash_equality(self) -> None:
        planner1 = EmbeddingShardingPlanner(
            topology=self.topology,
            batch_size=self.batch_size,
            enumerator=self.enumerator,
            storage_reservation=self.storage_reservation,
            performance_model=self.perf_model,
            constraints=self.constraints,
        )

        planner2 = EmbeddingShardingPlanner(
            topology=self.topology,
            batch_size=self.batch_size,
            enumerator=self.enumerator,
            storage_reservation=self.storage_reservation,
            performance_model=self.perf_model,
            constraints=self.constraints,
        )

        self.assertEqual(
            planner1.hash_planner_context_inputs(),
            planner2.hash_planner_context_inputs(),
            "Hashes should be equal for identical planners",
        )

    def test_unhashable_inputs_raise_the_fingerprint_error(self) -> None:
        # The loader, the planner and every stats sink fail open on this error; an
        # assert here would instead fail plan() after a successful search.
        for enumerator, storage_reservation in (
            (MagicMock(spec=[]), self.storage_reservation),
            (self.enumerator, HeuristicalStorageReservation(percentage=0.15)),
        ):
            planner = EmbeddingShardingPlanner(
                topology=self.topology,
                batch_size=self.batch_size,
                enumerator=enumerator,
                storage_reservation=storage_reservation,
                constraints=self.constraints,
            )
            with self.assertRaises(PlannerContextFingerprintError):
                planner.hash_planner_context_inputs_str()

    def test_hash_inequality(self) -> None:
        planner1 = EmbeddingShardingPlanner(
            topology=self.topology,
            batch_size=self.batch_size,
            enumerator=self.enumerator,
            storage_reservation=self.storage_reservation,
            performance_model=self.perf_model,
            constraints=self.constraints,
        )

        different_topology = Topology(
            local_world_size=8,
            world_size=2,  # Different world size
            compute_device="cuda",
        )

        planner2 = EmbeddingShardingPlanner(
            topology=different_topology,  # Different topology
            batch_size=self.batch_size * 2,  # Different batch size
            enumerator=self.enumerator,
            storage_reservation=self.storage_reservation,
            performance_model=self.perf_model,
            constraints=self.constraints,
        )

        self.assertNotEqual(
            planner1.hash_planner_context_inputs(),
            planner2.hash_planner_context_inputs(),
            "Hashes should be different for different planners",
        )


class AutoSharder(EmbeddingBagCollectionSharder):
    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.ROW_WISE.value, ShardingType.TABLE_WISE.value]

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        return [
            k.value
            for k in EmbeddingComputeKernel
            if k
            not in (
                EmbeddingComputeKernel.CUSTOMIZED_KERNEL,
                EmbeddingComputeKernel.UNFUSED_TPU,
            )
        ]


class TestAutoPlannerWithScaleupProposer(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 2,
            compute_device=compute_device,
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        self.constraints = {
            f"table_{i}": ParameterConstraints(
                # Just needs to be non-None for ScaleupProposer to work.
                cache_params=CacheParams(algorithm=CacheAlgorithm.LRU),
            )
            for i in range(4)
        }
        self.planner = EmbeddingShardingPlanner(
            topology=self.topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=self.constraints,
        )

    def test_auto_sharder_solution(self) -> None:
        model = TestSparseNN(tables=self.tables, sparse_device=torch.device("meta"))
        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = self.planner.plan(module=model, sharders=[AutoSharder()])
        expected_ranks = [[0, 1], [0, 1], [0, 1], [0, 1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        ]
        compute_kernels = {
            param_shard.compute_kernel
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ebc"]
            ).values()
        }

        self.assertEqual(sorted(expected_ranks), sorted(ranks))
        self.assertSetEqual(
            {EmbeddingComputeKernel.FUSED_UVM_CACHING.value}, compute_kernels
        )

    def test_planner_with_virtual_table(self) -> None:
        table_count = 4
        tables = [
            EmbeddingConfig(
                num_embeddings=1_125_899_902_955_520,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
                use_virtual_table=True,
                total_num_buckets=3_991_680,
            )
            for i in range(table_count // 2)
        ] + [
            EmbeddingConfig(
                num_embeddings=100_000,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(table_count // 2, table_count)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))

        constraints = {
            **{
                f"table_{i}": ParameterConstraints(
                    sharding_types=["row_wise"],
                    compute_kernels=["dram_virtual_table"],
                )
                for i in range(table_count // 2)
            },
            **{
                f"table_{i}": ParameterConstraints(
                    cache_params=CacheParams(algorithm=CacheAlgorithm.LRU)
                )
                for i in range(table_count // 2, table_count)
            },
        }

        topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 1024 * 2,
            ddr_cap=1024 * 1024 * 1024 * 256,
            compute_device="cuda",
        )

        planner = EmbeddingShardingPlanner(
            topology=topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=constraints,
        )

        # pyrefly: ignore[missing-argument]
        sharding_plan = planner.plan(
            module=model,
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingCollectionSharder()],
        )

        for table_index in range(4):
            # pyrefly: ignore[bad-index]
            shards = sharding_plan.plan["sparse.ec"][
                f"table_{table_index}"
            ].sharding_spec.shards
            self.assertEqual(len(shards), 2)
            self.assertEqual(shards[0].shard_offsets, [0, 0])
            self.assertEqual(
                shards[0].shard_sizes,
                [562949951477760 if table_index < 2 else 50_000, 64],
            )
            self.assertEqual(
                shards[1].shard_offsets,
                [562949951477760 if table_index < 2 else 50_000, 0],
            )
            self.assertEqual(
                shards[1].shard_sizes,
                [562949951477760 if table_index < 2 else 50_000, 64],
            )
        stats: List[str] = cast(EmbeddingStats, planner._stats[0])._stats_table
        # L1 cache size is 64GB per shard and L2 cache size is 128MB per shard per table
        self.assertTrue(
            any(
                "dram_virtual_table: HBM: 0.001 GB, DDR: 0.0 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any(
                "fused_uvm_caching: HBM: 0.011 GB, DDR: 0.048 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any("Max HBM: 0.006 GB on ranks [0, 1]" in line for line in stats)
        )
        self.assertTrue(
            any("Max HBM: 0.006 GB on ranks [0, 1]" in line for line in stats)
        )

        constraints = {
            **{
                f"table_{i}": ParameterConstraints(
                    sharding_types=["row_wise"],
                    compute_kernels=["dram_virtual_table"],
                    key_value_params=KeyValueParams(
                        l2_cache_size=64, max_l1_cache_size=128
                    ),
                )
                for i in range(table_count // 2)
            },
            **{
                f"table_{i}": ParameterConstraints(
                    cache_params=CacheParams(algorithm=CacheAlgorithm.LRU),
                )
                for i in range(table_count // 2, table_count)
            },
        }

        topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 1024 * 2,
            ddr_cap=1024 * 1024 * 1024 * 256,
            compute_device="cuda",
        )

        planner = EmbeddingShardingPlanner(
            topology=topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=constraints,
        )
        # pyrefly: ignore[missing-argument]
        sharding_plan = planner.plan(
            module=model,
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingCollectionSharder()],
        )

        expected_ranks = [[0, 1], [0, 1], [0, 1], [0, 1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ec"]
            ).values()
        ]
        compute_kernels = {
            param_shard.compute_kernel
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ec"]
            ).values()
        }
        self.assertEqual(sorted(expected_ranks), sorted(ranks))
        self.assertSetEqual(
            {
                EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            },
            compute_kernels,
        )

        for table_index in range(4):
            # pyrefly: ignore[bad-index]
            shards = sharding_plan.plan["sparse.ec"][
                f"table_{table_index}"
            ].sharding_spec.shards
            self.assertEqual(len(shards), 2)
            self.assertEqual(shards[0].shard_offsets, [0, 0])
            self.assertEqual(
                shards[0].shard_sizes,
                [562949951477760 if table_index < 2 else 50_000, 64],
            )
            self.assertEqual(
                shards[1].shard_offsets,
                [562949951477760 if table_index < 2 else 50_000, 0],
            )
            self.assertEqual(
                shards[1].shard_sizes,
                [562949951477760 if table_index < 2 else 50_000, 64],
            )
        stats: List[str] = cast(EmbeddingStats, planner._stats[0])._stats_table
        # L1 cache size is 64GB per shard and L2 cache size is 128MB per shard per table
        self.assertTrue(
            any(
                "dram_virtual_table: HBM: 0.501 GB, DDR: 0.0 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any(
                "fused_uvm_caching: HBM: 0.011 GB, DDR: 0.048 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any("Max HBM: 0.256 GB on ranks [0, 1]" in line for line in stats)
        )
        self.assertTrue(
            any("Min HBM: 0.256 GB on ranks [0, 1]" in line for line in stats)
        )

        constraints = {
            **{
                f"table_{i}": ParameterConstraints(
                    sharding_types=["row_wise"],
                    compute_kernels=["dram_virtual_table"],
                    key_value_params=KeyValueParams(
                        l2_cache_size=64, max_l1_cache_size=128
                    ),
                )
                for i in range(table_count // 2)
            },
            **{
                f"table_{i}": ParameterConstraints(
                    cache_params=CacheParams(algorithm=CacheAlgorithm.LRU),
                )
                for i in range(table_count // 2, table_count)
            },
        }

        topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 1024 * 2,
            ddr_cap=1024 * 1024 * 1024 * 256,
            compute_device="cuda",
        )

        planner = EmbeddingShardingPlanner(
            topology=topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=constraints,
        )
        # pyrefly: ignore[missing-argument]
        sharding_plan = planner.plan(
            module=model,
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingCollectionSharder()],
        )

        expected_ranks = [[0, 1], [0, 1], [0, 1], [0, 1]]
        ranks = [
            cast(List[int], param_shard.ranks)
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ec"]
            ).values()
        ]
        compute_kernels = {
            param_shard.compute_kernel
            for param_shard in cast(
                EmbeddingModuleShardingPlan, sharding_plan.plan["sparse.ec"]
            ).values()
        }
        self.assertEqual(sorted(expected_ranks), sorted(ranks))
        self.assertSetEqual(
            {
                EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            },
            compute_kernels,
        )

        tables = [
            EmbeddingConfig(
                num_embeddings=10000,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
                use_virtual_table=True,
                total_num_buckets=10,
            )
            for i in range(table_count // 2)
        ] + [
            EmbeddingConfig(
                num_embeddings=100_000,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(table_count // 2, table_count)
        ]

        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))

        planner = EmbeddingShardingPlanner(
            topology=topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=constraints,
        )

        #  L1 cache size > size of embedding table * default cache load factor

        # pyrefly: ignore[missing-argument]
        sharding_plan = planner.plan(
            module=model,
            # pyrefly: ignore[bad-argument-type]
            sharders=[EmbeddingCollectionSharder()],
        )
        for table_index in range(4):
            # pyrefly: ignore[bad-index]
            shards = sharding_plan.plan["sparse.ec"][
                f"table_{table_index}"
            ].sharding_spec.shards
            self.assertEqual(len(shards), 2)
            self.assertEqual(shards[0].shard_offsets, [0, 0])
            self.assertEqual(
                shards[0].shard_sizes,
                [5000 if table_index < 2 else 50_000, 64],
            )
            self.assertEqual(
                shards[1].shard_offsets,
                [5000 if table_index < 2 else 50_000, 0],
            )
            self.assertEqual(
                shards[1].shard_sizes,
                [5000 if table_index < 2 else 50_000, 64],
            )
        stats: List[str] = cast(EmbeddingStats, planner._stats[0])._stats_table
        # L1 cache size of 64GB > size of embedding table * cache load factor. We use the smaller value.
        # L2 cache size is 128MB per shard per table
        self.assertTrue(
            any(
                "dram_virtual_table: HBM: 0.002 GB, DDR: 0.0 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any(
                "fused_uvm_caching: HBM: 0.011 GB, DDR: 0.048 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any("Max HBM: 0.007 GB on ranks [0, 1]" in line for line in stats)
        )
        self.assertTrue(
            any("Min HBM: 0.007 GB on ranks [0, 1]" in line for line in stats)
        )

        # Override cache load factor
        planner = EmbeddingShardingPlanner(
            topology=topology,
            proposer=EmbeddingOffloadScaleupProposer(),
            constraints=constraints,
        )
        # pyrefly: ignore[missing-argument]
        sharding_plan = planner.plan(
            module=model,
            # pyrefly: ignore[bad-argument-type]
            sharders=[
                EmbeddingCollectionSharder(fused_params={"cache_load_factor": 0.5})
            ],
        )
        for table_index in range(4):
            # pyrefly: ignore[bad-index]
            shards = sharding_plan.plan["sparse.ec"][
                f"table_{table_index}"
            ].sharding_spec.shards
            self.assertEqual(len(shards), 2)
            self.assertEqual(shards[0].shard_offsets, [0, 0])
            self.assertEqual(
                shards[0].shard_sizes,
                [5000 if table_index < 2 else 50_000, 64],
            )
            self.assertEqual(
                shards[1].shard_offsets,
                [5000 if table_index < 2 else 50_000, 0],
            )
            self.assertEqual(
                shards[1].shard_sizes,
                [5000 if table_index < 2 else 50_000, 64],
            )
        stats: List[str] = cast(EmbeddingStats, planner._stats[0])._stats_table
        # L1 cache size of 64GB > size of embedding table * cache load factor. We use the smaller value.
        # L2 cache size is 128MB per shard per table
        self.assertTrue(
            any(
                "dram_virtual_table: HBM: 0.005 GB, DDR: 0.0 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any(
                "fused_uvm_caching: HBM: 0.027 GB, DDR: 0.048 GB" in line
                for line in stats
            )
        )
        self.assertTrue(
            any("Max HBM: 0.016 GB on ranks [0, 1]" in line for line in stats)
        )
        self.assertTrue(
            any("Min HBM: 0.016 GB on ranks [0, 1]" in line for line in stats)
        )


class MockPlanLoader(PlanLoader):
    """Mock PlanLoader implementation for testing."""

    def __init__(
        self,
        loaded_sharding_options: Optional[Dict[int, ShardingOption]] = None,
        context_hash: Optional[str] = None,
        plan_id: str = "test_plan_123",
    ) -> None:
        self._loaded_sharding_options = loaded_sharding_options
        self._context_hash = context_hash
        self._plan_id = plan_id

    def load(self) -> Optional[Dict[int, ShardingOption]]:
        return self._loaded_sharding_options

    def plan_context_hash(self) -> Optional[str]:
        return self._context_hash

    def get_plan_id(self) -> str:
        return self._plan_id


class TestPlanLoaderIntegration(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)  # Reduced to 2 tables for simplicity
        ]
        self.constraints = {
            "table_0": ParameterConstraints(
                enforce_hbm=True,
                cache_params=CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                ),
                feature_names=self.tables[0].feature_names,
            ),
            "table_1": ParameterConstraints(
                enforce_hbm=False,
                stochastic_rounding=True,
                feature_names=self.tables[1].feature_names,
            ),
        }
        self.model = TestSparseNN(
            tables=self.tables, sparse_device=torch.device("meta")
        )

    def test_plan_loader_with_valid_plan(self) -> None:
        """Test EmbeddingShardingPlanner with PlanLoader that provides a valid plan."""
        # First, create a planner without loader to generate a baseline plan
        baseline_planner = EmbeddingShardingPlanner(
            topology=self.topology, constraints=self.constraints
        )
        # pyrefly: ignore[missing-argument]
        baseline_plan = baseline_planner.plan(
            module=self.model, sharders=get_default_sharders()
        )

        # Extract the best plan from baseline planner
        best_plan = baseline_planner._best_plan
        self.assertIsNotNone(best_plan)

        # Create loaded sharding options map from the best plan
        loaded_sharding_options = {}
        for so in best_plan:
            # Modify the shards to simulate a loaded plan with different shard assignments
            modified_shards = [
                Shard(
                    size=shard.size,
                    offset=shard.offset,
                    storage=shard.storage,
                    perf=shard.perf,
                    rank=(
                        1 - shard.rank if shard.rank is not None else None
                    ),  # Flip ranks
                )
                for shard in so.shards
            ]
            loaded_so = ShardingOption(
                name=so.name,
                tensor=so.tensor,
                module=so.module,
                input_lengths=so.input_lengths,
                batch_size=so.batch_size,
                compute_kernel=so.compute_kernel,
                sharding_type=so.sharding_type,
                partition_by=so.partition_by,
                shards=modified_shards,
                cache_params=so.cache_params,
                enforce_hbm=so.enforce_hbm,
                stochastic_rounding=so.stochastic_rounding,
                bounds_check_mode=so.bounds_check_mode,
                feature_names=so.feature_names,
            )
            loaded_sharding_options[so.storage_hash()] = loaded_so

        # Create mock plan loader with matching context hash
        context_hash = baseline_planner.hash_planner_context_inputs_str()
        mock_loader = MockPlanLoader(
            loaded_sharding_options=loaded_sharding_options,
            context_hash=context_hash,
        )

        # Create planner with plan loader
        planner_with_loader = EmbeddingShardingPlanner(
            topology=self.topology,
            constraints=self.constraints,
            plan_loader=mock_loader,
        )

        # Plan with loader should use the loaded plan
        # pyrefly: ignore[missing-argument]
        loaded_plan = planner_with_loader.plan(
            module=self.model, sharders=get_default_sharders()
        )

        # Verify the plan was loaded (should have flipped rank assignments)
        self.assertIsNotNone(loaded_plan)
        self.assertEqual(len(loaded_plan.plan), len(baseline_plan.plan))

        # Check that ranks were actually flipped in the loaded plan
        for module_name, module_plan in loaded_plan.plan.items():
            baseline_module_plan = baseline_plan.plan[module_name]
            for param_name, param_sharding in cast(
                EmbeddingModuleShardingPlan, module_plan
            ).items():
                baseline_param_sharding = cast(
                    EmbeddingModuleShardingPlan, baseline_module_plan
                )[param_name]
                # The ranks should be different (flipped) from baseline
                self.assertNotEqual(param_sharding.ranks, baseline_param_sharding.ranks)

    def test_plan_loader_with_context_mismatch(self) -> None:
        """Test EmbeddingShardingPlanner with PlanLoader that has mismatched context hash."""
        # Create mock plan loader with different context hash
        mock_loader = MockPlanLoader(
            loaded_sharding_options={},
            context_hash="mismatched_hash",
        )

        # Create planner with plan loader
        planner_with_loader = EmbeddingShardingPlanner(
            topology=self.topology,
            constraints=self.constraints,
            plan_loader=mock_loader,
        )

        # Planning should raise PlannerError due to context mismatch
        with self.assertRaises(PlannerError) as context:
            # pyrefly: ignore[missing-argument]
            planner_with_loader.plan(module=self.model, sharders=get_default_sharders())

        self.assertEqual(
            context.exception.error_type,
            PlannerErrorType.PLANNER_INPUT_CONTEXT_MISMATCH,
        )
        self.assertIn("planner input mismatch", str(context.exception))

    def test_plan_loader_with_no_loaded_options(self) -> None:
        """Test EmbeddingShardingPlanner with PlanLoader that returns no loaded options."""
        # First get the correct context hash
        baseline_planner = EmbeddingShardingPlanner(
            topology=self.topology, constraints=self.constraints
        )
        # pyrefly: ignore[missing-argument]
        baseline_planner.plan(module=self.model, sharders=get_default_sharders())
        context_hash = baseline_planner.hash_planner_context_inputs_str()

        # Create mock plan loader with no loaded options but matching context
        mock_loader = MockPlanLoader(
            loaded_sharding_options=None,
            context_hash=context_hash,
        )

        # Create planner with plan loader
        planner_with_loader = EmbeddingShardingPlanner(
            topology=self.topology,
            constraints=self.constraints,
            plan_loader=mock_loader,
        )

        # Planning should succeed and generate a new plan (no loading)
        # pyrefly: ignore[missing-argument]
        loaded_plan = planner_with_loader.plan(
            module=self.model, sharders=get_default_sharders()
        )

        # Verify a plan was generated
        self.assertIsNotNone(loaded_plan)
        self.assertGreater(len(loaded_plan.plan), 0)

    def test_plan_loader_skips_unverifiable_stored_plan(self) -> None:
        mock_loader = MockPlanLoader(
            loaded_sharding_options={},
            context_hash="unused",
        )
        planner = EmbeddingShardingPlanner(
            topology=self.topology,
            constraints=self.constraints,
            plan_loader=mock_loader,
        )

        with (
            patch.object(
                planner,
                "hash_planner_context_inputs_str",
                side_effect=PlannerContextFingerprintError("unsupported fingerprint"),
            ),
            patch.object(
                mock_loader, "plan_context_hash", wraps=mock_loader.plan_context_hash
            ) as mock_context_hash,
            patch.object(mock_loader, "load", wraps=mock_loader.load) as mock_load,
        ):
            # pyrefly: ignore[missing-argument]
            plan = planner.plan(module=self.model, sharders=get_default_sharders())

        self.assertGreater(len(plan.plan), 0)
        mock_context_hash.assert_not_called()
        mock_load.assert_not_called()


class TestExtractPlan(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        self.constraints = {
            "table_0": ParameterConstraints(
                enforce_hbm=True,
                cache_params=CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                ),
                feature_names=self.tables[0].feature_names,
            ),
            "table_1": ParameterConstraints(
                enforce_hbm=False,
                stochastic_rounding=True,
                feature_names=self.tables[1].feature_names,
            ),
            "table_2": ParameterConstraints(
                bounds_check_mode=BoundsCheckMode.FATAL,
                feature_names=self.tables[2].feature_names,
            ),
            "table_3": ParameterConstraints(
                cache_params=CacheParams(
                    algorithm=CacheAlgorithm.LFU,
                    load_factor=0.1,
                    reserved_memory=1.0,
                    precision=DataType.FP16,
                ),
                feature_names=self.tables[3].feature_names,
            ),
        }
        self.planner = EmbeddingShardingPlanner(
            topology=self.topology, constraints=self.constraints
        )
        self.model = TestSparseNN(
            tables=self.tables, sparse_device=torch.device("meta")
        )
        # pyrefly: ignore[missing-argument]
        self.sharding_plan = self.planner.plan(
            module=self.model, sharders=get_default_sharders()
        )

    def _create_loaded_sharding_options_map(
        self, best_plan: List[ShardingOption]
    ) -> Dict[int, ShardingOption]:
        """Creates a loaded sharding options map from enumerated sharding options."""
        loaded_map = {}
        for so in best_plan:
            sharding_options = ShardingOption(
                name=so.name,
                tensor=so.tensor,
                module=so.module,
                input_lengths=so.input_lengths,
                sharding_type=so.sharding_type,
                batch_size=so.batch_size,
                partition_by=so.partition_by,
                compute_kernel=so.compute_kernel,
                shards=so.shards,
                is_pooled=so.is_pooled,
                feature_names=so.feature_names,
                cache_params=so.cache_params,
            )

            loaded_map[so.storage_hash()] = sharding_options

        return loaded_map

    def test_extract_plan_success(self) -> None:
        """Test successful extraction of plan."""
        # pyrefly: ignore[missing-attribute]
        enumerated_plan = self.planner._enumerator.last_stored_search_space
        best_plan = none_throws(self.planner._best_plan)
        loaded_sharding_options = self._create_loaded_sharding_options_map(best_plan)

        result = extract_plan(enumerated_plan, loaded_sharding_options)

        self.assertEqual(len(result), len(best_plan))

        for i, result_so in enumerate(result):
            expected_so = best_plan[i]
            self.assertEqual(result_so.name, expected_so.name)
            self.assertEqual(result_so.tensor.shape, expected_so.tensor.shape)
            self.assertEqual(result_so.tensor.dtype, expected_so.tensor.dtype)
            self.assertEqual(result_so.tensor.device, expected_so.tensor.device)
            self.assertEqual(result_so.module, expected_so.module)
            self.assertEqual(result_so.input_lengths, expected_so.input_lengths)
            self.assertEqual(result_so.batch_size, expected_so.batch_size)
            self.assertEqual(result_so.compute_kernel, expected_so.compute_kernel)
            self.assertEqual(result_so.sharding_type, expected_so.sharding_type)
            self.assertEqual(result_so.partition_by, expected_so.partition_by)
            self.assertEqual(result_so.shards, expected_so.shards)
            self.assertEqual(result_so.is_pooled, expected_so.is_pooled)
            self.assertEqual(result_so.feature_names, expected_so.feature_names)
            self.assertEqual(result_so.cache_params, expected_so.cache_params)

    def test_extract_plan_duplicate_storage_hash_error(self) -> None:
        """Test extract_plan failure when duplicate storage hashes exist."""
        # Create search space with duplicate storage hashes by modifying sharding options
        # to have the same storage hash
        # pyrefly: ignore[missing-attribute]
        enumerated_plan = self.planner._enumerator.last_stored_search_space
        best_plan = none_throws(self.planner._best_plan)
        loaded_sharding_options = self._create_loaded_sharding_options_map(best_plan)

        # Create a search space with duplicate storage hashes by duplicating first option
        duplicate_search_space = [
            enumerated_plan[0],
            enumerated_plan[0],
        ]  # Same option twice

        with self.assertRaises(PlannerError) as context:
            extract_plan(duplicate_search_space, loaded_sharding_options)

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.PLAN_LOADING_FAILED
        )
        self.assertIn("Found a duplicate storage hash", str(context.exception))

    def test_extract_plan_empty_search_space(self) -> None:
        """Test extract_plan with empty search space."""
        result = extract_plan([], {})
        self.assertEqual(result, [])

    def test_extract_plan_empty_loaded_options(self) -> None:
        """Test extract_plan with empty loaded options but non-empty search space."""
        # pyrefly: ignore[missing-attribute]
        enumerated_plan = self.planner._enumerator.last_stored_search_space

        # When loaded options is empty, extract_plan should return empty list
        # This is actually the correct behavior - no matching options means no extracted options
        result = extract_plan(enumerated_plan, {})
        self.assertEqual(result, [])

    def test_extract_plan_excess_loaded_options(self) -> None:
        """Test extract_plan when loaded options contain more entries than search space."""
        # pyrefly: ignore[missing-attribute]
        enumerated_plan = self.planner._enumerator.last_stored_search_space
        best_plan = none_throws(self.planner._best_plan)
        loaded_sharding_options = self._create_loaded_sharding_options_map(best_plan)

        extra_so = ShardingOption(
            name="extra_table",
            tensor=torch.tensor([1, 2, 3], device=torch.device("meta")),
            module=("extra_table.test", torch.nn.Module()),
            input_lengths=[100],
            batch_size=128,
            compute_kernel="fused",
            sharding_type=ShardingType.TABLE_WISE.value,
            partition_by="uniform",
            shards=[Shard(size=[100, 64], offset=[0, 0])],
            feature_names=["extra_feature"],
        )
        loaded_sharding_options[99999] = extra_so  # Arbitrary hash that won't match

        with self.assertRaises(PlannerError) as context:
            extract_plan(enumerated_plan, loaded_sharding_options)

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.PLAN_LOADING_FAILED
        )
        self.assertIn("not all search space is covered", str(context.exception))

    def test_extract_plan_properties_preservation(self) -> None:
        """Test that extract_plan preserves all non-shard properties from search space."""
        # pyrefly: ignore[missing-attribute]
        enumerated_plan = self.planner._enumerator.last_stored_search_space
        best_plan = none_throws(self.planner._best_plan)
        loaded_sharding_options = self._create_loaded_sharding_options_map(best_plan)

        # Modify loaded options to have different shards but keep other properties
        for loaded_so in loaded_sharding_options.values():
            # Change the shard data to verify only shards are updated
            loaded_so.shards = [
                Shard(size=[200, 128], offset=[0, 0], rank=0)  # Different shard
            ]

        result = extract_plan(enumerated_plan, loaded_sharding_options)

        # Verify that result has search space properties but loaded shards
        for result_so in result:
            # Find the matching search space option by storage hash
            search_so = next(
                so
                for so in enumerated_plan
                if so.storage_hash() == result_so.storage_hash()
            )
            loaded_so = loaded_sharding_options[result_so.storage_hash()]

            # Properties from search space should be preserved
            self.assertEqual(result_so.name, search_so.name)
            self.assertEqual(result_so.compute_kernel, search_so.compute_kernel)
            self.assertEqual(result_so.sharding_type, search_so.sharding_type)
            self.assertEqual(result_so.batch_size, search_so.batch_size)
            self.assertEqual(result_so.feature_names, search_so.feature_names)

            # Shards should come from loaded options
            self.assertEqual(result_so.shards, loaded_so.shards)
            self.assertEqual(len(result_so.shards), 1)
            self.assertEqual(result_so.shards[0].size, [200, 128])


class TestStorageEstimation(unittest.TestCase):
    """Regression tests for planner storage estimation consistency.

    These tests validate that storage estimates for known model configurations
    remain stable. Changes to estimator code (e.g., how batch_sizes are passed,
    or switching between estimator implementations) can silently alter storage
    estimates, causing models near the capacity boundary to fail with
    "insufficient storage" errors. See T258946334 for context.
    """

    def setUp(self) -> None:
        self.topology = Topology(world_size=2, compute_device="cuda")

    def test_storage_estimates_table_wise(self) -> None:
        """Validate storage estimates for table-wise sharding remain consistent.

        This test creates a representative model and runs the full enumeration +
        storage estimation pipeline. If estimator code changes cause different
        storage values, this test will catch it.
        """
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
            ),
            EmbeddingBagConfig(
                num_embeddings=200,
                embedding_dim=128,
                name="table_1",
                feature_names=["feature_1"],
            ),
        ]

        model = TestSparseNN(tables=tables, weighted_tables=[])

        storage_estimator = EmbeddingStorageEstimator(topology=self.topology)
        enumerator = EmbeddingEnumerator(
            topology=self.topology,
            batch_size=BATCH_SIZE,
            estimator=storage_estimator,
        )

        sharding_options = enumerator.enumerate(
            module=model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(),
                )
            ],
        )

        # Collect storage estimates keyed by (table_name, compute_kernel, sharding_type)
        storage_by_option: Dict[tuple, list[tuple[int, int]]] = {}
        for so in sharding_options:
            key = (so.name, so.compute_kernel, so.sharding_type)
            storage_by_option[key] = [
                (shard.storage.hbm, shard.storage.ddr)
                for shard in so.shards
                if shard.storage is not None
            ]

        # Validate that all sharding options have storage estimates populated
        for key, shard_storages in storage_by_option.items():
            table_name, compute_kernel, sharding_type = key
            self.assertTrue(
                len(shard_storages) > 0,
                f"No storage estimates for {table_name} "
                f"({compute_kernel}, {sharding_type})",
            )
            for hbm, ddr in shard_storages:
                # Storage estimates must be non-negative
                self.assertGreaterEqual(
                    hbm,
                    0,
                    f"Negative HBM for {table_name} "
                    f"({compute_kernel}, {sharding_type})",
                )
                self.assertGreaterEqual(
                    ddr,
                    0,
                    f"Negative DDR for {table_name} "
                    f"({compute_kernel}, {sharding_type})",
                )

        # Validate specific known estimates for fused table-wise sharding.
        # These values are the baseline; if they change, it signals an estimator
        # regression that could push models over the storage boundary.
        tw_fused_table_0 = storage_by_option.get(("table_0", "fused", "table_wise"))
        tw_fused_table_1 = storage_by_option.get(("table_1", "fused", "table_wise"))

        self.assertIsNotNone(
            tw_fused_table_0,
            "Missing fused table-wise sharding option for table_0",
        )
        self.assertIsNotNone(
            tw_fused_table_1,
            "Missing fused table-wise sharding option for table_1",
        )

        # table_0: 100 rows * 64 dim * 4 bytes = 25600 bytes for embedding tensor
        # table_1: 200 rows * 128 dim * 4 bytes = 102400 bytes for embedding tensor
        # Storage includes tensor + optimizer state. Assert the estimates are
        # proportional to table sizes and within expected bounds.
        table_0_hbm = tw_fused_table_0[0][0]
        table_1_hbm = tw_fused_table_1[0][0]

        # table_1 has 4x the storage of table_0 (200*128 vs 100*64), so its
        # HBM estimate should be larger.
        self.assertGreater(
            table_1_hbm,
            table_0_hbm,
            "table_1 (200x128) should have larger HBM estimate than table_0 (100x64)",
        )

        # The HBM estimate for table_0 should be at least the raw tensor size
        # (25600 bytes) since storage includes the tensor itself.
        raw_table_0_bytes = 100 * 64 * 4  # num_embeddings * dim * sizeof(float32)
        self.assertGreaterEqual(
            table_0_hbm,
            raw_table_0_bytes,
            f"table_0 HBM ({table_0_hbm}) should be >= raw tensor size "
            f"({raw_table_0_bytes})",
        )

        raw_table_1_bytes = 200 * 128 * 4
        self.assertGreaterEqual(
            table_1_hbm,
            raw_table_1_bytes,
            f"table_1 HBM ({table_1_hbm}) should be >= raw tensor size "
            f"({raw_table_1_bytes})",
        )

        # Snapshot the exact values so any estimator change triggers a test
        # failure. Update these values intentionally if the estimator is changed
        # on purpose, after verifying the new estimates don't break production
        # models.
        #
        # table_0: 100 rows * 64 dim * 4 bytes = 25600 bytes raw tensor
        #   + optimizer state + IO = 295936 bytes HBM
        # table_1: 200 rows * 128 dim * 4 bytes = 102400 bytes raw tensor
        #   + optimizer state + IO = 634880 bytes HBM
        EXPECTED_TABLE_0_TW_FUSED_HBM = 295936
        EXPECTED_TABLE_1_TW_FUSED_HBM = 634880

        # fmt: off
        self.assertEqual(
            table_0_hbm, EXPECTED_TABLE_0_TW_FUSED_HBM,
            f"table_0 fused TW HBM estimate changed from {EXPECTED_TABLE_0_TW_FUSED_HBM} "
            f"to {table_0_hbm} — verify this does not cause insufficient storage "
            "errors for production models",
        )
        self.assertEqual(
            table_1_hbm, EXPECTED_TABLE_1_TW_FUSED_HBM,
            f"table_1 fused TW HBM estimate changed from {EXPECTED_TABLE_1_TW_FUSED_HBM} "
            f"to {table_1_hbm} — verify this does not cause insufficient storage "
            "errors for production models",
        )
        # fmt: on

    def test_storage_estimates_row_wise(self) -> None:
        """Validate storage estimates for row-wise sharding remain consistent."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=1000,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
            ),
        ]
        model = TestSparseNN(tables=tables, weighted_tables=[])

        storage_estimator = EmbeddingStorageEstimator(topology=self.topology)
        enumerator = EmbeddingEnumerator(
            topology=self.topology,
            batch_size=BATCH_SIZE,
            estimator=storage_estimator,
        )

        sharding_options = enumerator.enumerate(
            module=model,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(),
                )
            ],
        )

        rw_options = [
            so
            for so in sharding_options
            if so.sharding_type == "row_wise" and so.compute_kernel == "fused"
        ]
        self.assertTrue(
            len(rw_options) > 0,
            "No fused row-wise sharding options found for table_0",
        )
        rw_option = rw_options[0]

        # For row-wise sharding with world_size=2, the table is split into 2 shards
        self.assertEqual(
            len(rw_option.shards),
            2,
            "Expected 2 shards for row-wise with world_size=2",
        )

        # Both shards should have roughly equal storage since rows are evenly split
        shard_0_storage = rw_option.shards[0].storage
        shard_1_storage = rw_option.shards[1].storage
        self.assertIsNotNone(shard_0_storage, "shard 0 storage should not be None")
        self.assertIsNotNone(shard_1_storage, "shard 1 storage should not be None")
        assert shard_0_storage is not None  # for type narrowing
        assert shard_1_storage is not None  # for type narrowing

        # Verify the row distribution before asserting storage equality
        shard_0_rows = rw_option.shards[0].size[0]
        shard_1_rows = rw_option.shards[1].size[0]
        self.assertEqual(
            shard_0_rows,
            shard_1_rows,
            f"Expected equal row distribution for 1000 rows with world_size=2, "
            f"but got shard_0={shard_0_rows} rows, shard_1={shard_1_rows} rows",
        )
        self.assertEqual(
            shard_0_rows,
            500,
            f"Expected 500 rows per shard (1000 / 2), got {shard_0_rows}",
        )

        shard_0_hbm = shard_0_storage.hbm
        shard_1_hbm = shard_1_storage.hbm
        self.assertEqual(
            shard_0_hbm,
            shard_1_hbm,
            "Row-wise shards should have equal HBM estimates for even row counts",
        )

        # Each shard holds half the table: 500 rows * 64 dim * 4 bytes = 128000 bytes
        raw_shard_bytes = 500 * 64 * 4
        self.assertGreaterEqual(
            shard_0_hbm,
            raw_shard_bytes,
            f"RW shard HBM ({shard_0_hbm}) should be >= raw shard size "
            f"({raw_shard_bytes})",
        )

    def test_storage_estimates_with_batch_sizes(self) -> None:
        """Validate that batch_sizes in constraints are correctly reflected in storage
        estimates.

        This specifically guards against regressions like D93786471 where changes
        to how batch_sizes are passed to the storage estimator can alter estimates.
        """
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_0",
                feature_names=["feature_0"],
            ),
        ]

        # Run estimation with default batch size
        storage_estimator_default = EmbeddingStorageEstimator(
            topology=self.topology,
        )
        enumerator_default = EmbeddingEnumerator(
            topology=self.topology,
            batch_size=BATCH_SIZE,
            estimator=storage_estimator_default,
        )
        model_default = TestSparseNN(tables=tables, weighted_tables=[])
        options_default = enumerator_default.enumerate(
            module=model_default,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(),
                )
            ],
        )

        # Run estimation with custom batch_sizes in constraints
        custom_batch_size = BATCH_SIZE * 2
        constraints = {
            "table_0": ParameterConstraints(
                batch_sizes=[custom_batch_size],
            ),
        }
        storage_estimator_custom = EmbeddingStorageEstimator(
            topology=self.topology,
            constraints=constraints,
        )
        enumerator_custom = EmbeddingEnumerator(
            topology=self.topology,
            batch_size=BATCH_SIZE,
            estimator=storage_estimator_custom,
            constraints=constraints,
        )
        model_custom = TestSparseNN(tables=tables, weighted_tables=[])
        options_custom = enumerator_custom.enumerate(
            module=model_custom,
            sharders=[
                cast(
                    ModuleSharder[torch.nn.Module],
                    EmbeddingBagCollectionSharder(),
                )
            ],
        )

        # With larger batch sizes, storage for IO-related components should be
        # >= the default batch size estimates for sharding types that have
        # batch-dependent IO (e.g. table-wise).
        sorted_default = sorted(
            options_default,
            key=lambda x: (x.name, x.compute_kernel, x.sharding_type),
        )
        sorted_custom = sorted(
            options_custom,
            key=lambda x: (x.name, x.compute_kernel, x.sharding_type),
        )

        # Verify both enumerations produced the same set of sharding options
        self.assertEqual(
            len(sorted_default),
            len(sorted_custom),
            f"Default and custom enumerations produced different numbers of "
            f"sharding options: {len(sorted_default)} vs {len(sorted_custom)}",
        )
        default_keys = [
            (so.name, so.compute_kernel, so.sharding_type) for so in sorted_default
        ]
        custom_keys = [
            (so.name, so.compute_kernel, so.sharding_type) for so in sorted_custom
        ]
        self.assertEqual(
            default_keys,
            custom_keys,
            "Default and custom enumerations produced different sharding option keys",
        )

        for so_default, so_custom in zip(sorted_default, sorted_custom):
            self.assertEqual(so_default.name, so_custom.name)
            self.assertEqual(so_default.compute_kernel, so_custom.compute_kernel)
            self.assertEqual(so_default.sharding_type, so_custom.sharding_type)

            for shard_d, shard_c in zip(so_default.shards, so_custom.shards):
                if shard_d.storage is not None and shard_c.storage is not None:
                    if so_default.sharding_type in (
                        "table_wise",
                        "column_wise",
                    ):
                        # Table-wise and column-wise sharding have IO buffers
                        # that scale directly with batch size, so doubling
                        # batch_size must strictly increase HBM.
                        self.assertGreater(
                            shard_c.storage.hbm,
                            shard_d.storage.hbm,
                            f"Doubling batch_size should strictly increase HBM "
                            f"for {so_default.name} ({so_default.compute_kernel}"
                            f", {so_default.sharding_type})",
                        )
                    else:
                        # For other sharding types (e.g. row_wise,
                        # data_parallel), IO buffers may not scale with batch
                        # size, so equality is acceptable.
                        self.assertGreaterEqual(
                            shard_c.storage.hbm,
                            shard_d.storage.hbm,
                            f"Doubling batch_size should not decrease HBM for "
                            f"{so_default.name} ({so_default.compute_kernel}, "
                            f"{so_default.sharding_type})",
                        )


class TestValidateModulesInclusionInShardingPlan(unittest.TestCase):
    """Test cases for validate_modules_inclusion_in_sharding_plan function."""

    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
        )
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        self.model = TestSparseNN(
            tables=self.tables, sparse_device=torch.device("meta")
        )
        self.planner = EmbeddingShardingPlanner(topology=self.topology)

    def test_validate_modules_inclusion_success(self) -> None:
        """Test that validation passes when all shardable modules are in the plan."""
        sharders: List[ModuleSharder[nn.Module]] = [
            cast(ModuleSharder[nn.Module], TWvsRWSharder())
        ]
        sharding_plan = self.planner.plan(module=self.model, sharders=sharders)

        # Should not raise any exception
        validate_modules_inclusion_in_sharding_plan(sharding_plan, self.model, sharders)

    def test_validate_modules_inclusion_missing_module(self) -> None:
        """Test that validation fails when a shardable module is missing from the plan."""
        sharders: List[ModuleSharder[nn.Module]] = [
            cast(ModuleSharder[nn.Module], TWvsRWSharder())
        ]
        sharding_plan = self.planner.plan(module=self.model, sharders=sharders)

        # Remove a module from the plan to simulate missing module
        if "sparse.ebc" in sharding_plan.plan:
            del sharding_plan.plan["sparse.ebc"]

        with self.assertRaises(PlannerError) as context:
            validate_modules_inclusion_in_sharding_plan(
                sharding_plan, self.model, sharders
            )

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.MISSING_MODULE_IN_PLAN
        )
        self.assertIn("not present in the sharding plan", str(context.exception))

    def test_validate_modules_inclusion_empty_plan(self) -> None:
        """Test that validation fails with empty sharding plan when model has shardable modules."""
        sharders: List[ModuleSharder[nn.Module]] = [
            cast(ModuleSharder[nn.Module], TWvsRWSharder())
        ]
        empty_plan = ShardingPlan({})

        with self.assertRaises(PlannerError) as context:
            validate_modules_inclusion_in_sharding_plan(
                empty_plan, self.model, sharders
            )

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.MISSING_MODULE_IN_PLAN
        )

    def test_validate_modules_inclusion_no_shardable_modules(self) -> None:
        """Test that validation passes when model has no shardable modules."""
        # Use a simple model with no embedding tables
        simple_model = nn.Linear(10, 10)
        empty_plan = ShardingPlan({})
        sharders: List[ModuleSharder[nn.Module]] = [
            cast(ModuleSharder[nn.Module], TWvsRWSharder())
        ]

        # Should not raise any exception since there are no shardable modules
        validate_modules_inclusion_in_sharding_plan(empty_plan, simple_model, sharders)

    def test_validate_modules_inclusion_no_sharders(self) -> None:
        """Test that validation passes when no sharders are provided."""
        empty_plan = ShardingPlan({})

        # Should not raise any exception since no sharders means no modules are considered shardable
        validate_modules_inclusion_in_sharding_plan(empty_plan, self.model, [])

    def test_validate_modules_inclusion_partial_shardable_params(self) -> None:
        """Test that validation passes when sharder filters out some modules via shardable_params.

        When a sharder is configured with shardable_params to only shard specific tables,
        modules that exist but have no shardable parameters (due to the filter) should
        NOT be flagged as missing from the sharding plan.
        """
        # Create a model with multiple EBC modules (weighted and non-weighted)
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]
        weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=32,
                name="weighted_table_" + str(i),
                feature_names=["weighted_feature_" + str(i)],
            )
            for i in range(2)
        ]
        model = TestSparseNN(
            tables=tables,
            weighted_tables=weighted_tables,
            sparse_device=torch.device("meta"),
        )

        # Create a sharder that only shards the non-weighted tables
        # This simulates the scenario where weighted_ebc module has a matching sharder type
        # but the sharder filters out all its parameters via shardable_params
        class PartialEBCSharder(EmbeddingBagCollectionSharder):
            def __init__(self, shardable_params: List[str]) -> None:
                super().__init__()
                self._shardable_params = shardable_params

            def sharding_types(self, compute_device_type: str) -> List[str]:
                return [ShardingType.TABLE_WISE.value]

            def compute_kernels(
                self, sharding_type: str, compute_device_type: str
            ) -> List[str]:
                return [EmbeddingComputeKernel.FUSED.value]

            def shardable_parameters(
                self, module: nn.Module
            ) -> Dict[str, nn.Parameter]:
                # Filter to only include parameters that are in shardable_params
                all_params = super().shardable_parameters(
                    cast(EmbeddingBagCollection, module)
                )
                return {
                    name: param
                    for name, param in all_params.items()
                    if name in self._shardable_params
                }

        # Only include non-weighted table names in shardable_params
        sharder = PartialEBCSharder(shardable_params=[table.name for table in tables])
        sharders = [cast(ModuleSharder[nn.Module], sharder)]

        # Plan with the partial sharder - this should only plan for non-weighted tables
        planner = EmbeddingShardingPlanner(topology=self.topology)
        sharding_plan = planner.plan(module=model, sharders=sharders)

        # The validation should pass because weighted_ebc has no shardable parameters
        # (they were filtered out by shardable_params), so it shouldn't be expected
        # in the sharding plan
        validate_modules_inclusion_in_sharding_plan(sharding_plan, model, sharders)

        # Verify that only non-weighted ebc is in the plan
        self.assertIn("sparse.ebc", sharding_plan.plan)
        # weighted_ebc should not be in the plan since it has no shardable params
        self.assertNotIn("sparse.weighted_ebc", sharding_plan.plan)

    def test_validate_modules_inclusion_device_group_without_constraints(self) -> None:
        """Test that validation raises ValueError when device_group is set but constraints is None."""
        sharders: List[ModuleSharder[nn.Module]] = [
            cast(ModuleSharder[nn.Module], TWvsRWSharder())
        ]

        # Should raise ValueError when device_group is set but constraints is None
        empty_plan = ShardingPlan({})
        with self.assertRaises(ValueError) as context:
            validate_modules_inclusion_in_sharding_plan(
                empty_plan,
                self.model,
                sharders,
                constraints=None,
                device_group="test_group",
            )
        self.assertIn(
            "device_group is set but constraints is None", str(context.exception)
        )


class TestValidateComputeKernels(unittest.TestCase):

    def _make_sharding_option(
        self,
        name: str = "table_0",
        module_path: str = "sparse.ebc",
        compute_kernel: str = EmbeddingComputeKernel.FUSED.value,
        sharding_type: str = ShardingType.TABLE_WISE.value,
        cache_params: Optional[CacheParams] = None,
        key_value_params: Optional[KeyValueParams] = None,
        storage: Optional[Storage] = None,
    ) -> ShardingOption:
        shard_storage = storage if storage is not None else Storage(hbm=1000, ddr=0)
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    num_embeddings=100,
                    embedding_dim=64,
                    name=name,
                    feature_names=[f"feature_{name}"],
                )
            ],
            device=torch.device("meta"),
        )
        return ShardingOption(
            name=name,
            tensor=torch.zeros(100, 64, device="meta"),
            module=(module_path, ebc),
            input_lengths=[1.0],
            batch_size=128,
            sharding_type=sharding_type,
            partition_by="device",
            compute_kernel=compute_kernel,
            shards=[
                Shard(
                    size=[100, 64],
                    offset=[0, 0],
                    storage=shard_storage,
                    rank=0,
                ),
            ],
            cache_params=cache_params,
            key_value_params=key_value_params,
        )

    def test_valid_fused_kernel(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            storage=Storage(hbm=1000, ddr=0),
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_valid_dense_kernel(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.DENSE.value,
            sharding_type=ShardingType.DATA_PARALLEL.value,
            storage=Storage(hbm=1000, ddr=0),
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_valid_fused_uvm_caching_kernel(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=0.5),
            storage=Storage(hbm=500, ddr=1000),
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_valid_quant_uvm_caching_kernel(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.QUANT_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=0.2),
            storage=Storage(hbm=200, ddr=1000),
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_valid_key_value_kernel(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.KEY_VALUE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            key_value_params=KeyValueParams(),
            storage=Storage(hbm=500, ddr=0),
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_unknown_compute_kernel(self) -> None:
        so = self._make_sharding_option(compute_kernel="invalid_kernel")
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertEqual(
            ctx.exception.error_type, PlannerErrorType.INVALID_COMPUTE_KERNEL
        )
        self.assertIn("unknown compute kernel", str(ctx.exception))

    def test_dense_kernel_wrong_sharding_type(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.DENSE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertEqual(
            ctx.exception.error_type, PlannerErrorType.INVALID_COMPUTE_KERNEL
        )
        self.assertIn("DENSE kernel requires DATA_PARALLEL", str(ctx.exception))

    def test_fused_uvm_caching_missing_cache_load_factor(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            storage=Storage(hbm=500, ddr=1000),
        )
        # cache_load_factor=None is allowed because the OSS planner UVM path
        # stores cache_load_factor in sharder.fused_params and computes the
        # precise value post-planning via calc_cache_load_factor.
        # Should not raise
        validate_compute_kernels([so])

    def test_fused_uvm_caching_invalid_cache_load_factor(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=1.0),
            storage=Storage(hbm=500, ddr=1000),
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertIn("cache_load_factor", str(ctx.exception))

    def test_key_value_kernel_without_params(self) -> None:
        # key_value_params is optional - estimator creates defaults if needed
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.KEY_VALUE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_fused_uvm_caching_negative_hbm(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=0.5),
            storage=Storage(hbm=-100, ddr=1000),
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertIn("negative HBM", str(ctx.exception))

    def test_fused_uvm_caching_negative_ddr(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=0.5),
            storage=Storage(hbm=500, ddr=-100),
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertIn("negative DDR", str(ctx.exception))

    def test_ssd_virtual_table_without_params(self) -> None:
        # key_value_params is optional - estimator creates defaults if needed
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_multiple_violations(self) -> None:
        so1 = self._make_sharding_option(
            name="table_0",
            compute_kernel=EmbeddingComputeKernel.DENSE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        so2 = self._make_sharding_option(
            name="table_1",
            compute_kernel="invalid_kernel",
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so1, so2])
        self.assertIn("2 violation(s)", str(ctx.exception))

    def test_empty_plan(self) -> None:
        # Should not raise
        validate_compute_kernels([])

    def test_fused_uvm_caching_zero_cache_load_factor(self) -> None:
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            cache_params=CacheParams(load_factor=0.0),
            storage=Storage(hbm=500, ddr=1000),
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertIn("cache_load_factor", str(ctx.exception))

    def test_dram_virtual_table_without_params(self) -> None:
        # key_value_params is optional - estimator creates defaults if needed
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
            sharding_type=ShardingType.TABLE_WISE.value,
        )
        # Should not raise
        validate_compute_kernels([so])

    def test_valid_with_negative_storage(self) -> None:
        # Negative storage should fail validation for caching kernels
        # Production data shows this never occurs (0 in 6.6M+ plans), so validation is safe
        so = self._make_sharding_option(
            compute_kernel=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            sharding_type=ShardingType.TABLE_WISE.value,
            storage=Storage(hbm=-100, ddr=-200),
        )
        with self.assertRaises(PlannerError) as ctx:
            validate_compute_kernels([so])
        self.assertIn("negative HBM", str(ctx.exception))
        self.assertIn("negative DDR", str(ctx.exception))
        self.assertIn("2 violation(s)", str(ctx.exception))


class TestFixedAbsoluteStorageReservation(unittest.TestCase):
    def test_planner_with_fixed_absolute_reservation(self) -> None:
        """Verify FixedAbsoluteStorageReservation can be used in the planner
        to produce a valid sharding plan."""
        topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 1024,  # 1 GB per device
            compute_device="cuda",
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        planner = EmbeddingShardingPlanner(
            topology=topology,
            storage_reservation=FixedAbsoluteStorageReservation.from_gb(0.1),
        )
        # pyrefly: ignore[bad-argument-type, missing-argument]
        sharding_plan = planner.plan(module=model, sharders=[TWvsRWSharder()])
        self.assertIsInstance(sharding_plan, ShardingPlan)
        self.assertIn("sparse.ebc", sharding_plan.plan)

    def test_error_message_with_fixed_absolute_reservation(self) -> None:
        """Verify the no-plan error message formats correctly for
        FixedAbsoluteStorageReservation, showing 'GB per device'
        instead of percentage-based output."""
        topology = Topology(
            world_size=2,
            hbm_cap=1024 * 1024 * 2,  # 2 MiB — tiny, will force failure
            compute_device="cuda",
        )
        tables = [
            EmbeddingBagConfig(
                num_embeddings=10000000,
                embedding_dim=10000000,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(2)
        ]
        model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        planner = EmbeddingShardingPlanner(
            topology=topology,
            storage_reservation=FixedAbsoluteStorageReservation.from_gb(0.5),
        )
        with self.assertRaises(PlannerError) as context:
            # pyrefly: ignore[bad-argument-type, missing-argument]
            planner.plan(module=model, sharders=[TWvsRWSharder()])
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )
        error_message = str(context.exception)
        self.assertIn("GB per device", error_message)
        self.assertIn("0.5", error_message)
        # Should NOT contain percentage-based formatting
        self.assertNotIn("Storage reservation percentage", error_message)


# One FP32 key-value table of 1,000,000 rows x 512 cols, column-wise in four 128-col
# shards. PER_SHARD charges every shard the WHOLE table's L1:
# min(2048 MiB, ceil(1e6 * 0.2 * 4 B * 512)) = 409,600,000 B. The runtime gives each
# shard's rows 0.2 * 1e6 / 32 = 6,250 sets x 32 slots, each 128 * 4 B of weights + 16 B
# of slot state: 105,600,000 B, and shards of one table on one rank share a TBE whose
# sets scale with the rows, so the four shards' L1 totals 4 x 105,600,000 B wherever
# they land.
_KV_ROWS = 1_000_000
_KV_SHARD_RUNTIME_L1 = 6_250 * 32 * (128 * 4 + 16)


class KeyValueL1BookingTest(unittest.TestCase):
    def _plan(
        self,
        booking: KeyValueL1Booking,
        hbm_cap: int,
        cap_mib: Optional[int] = 2048,
        stats: Optional[Stats] = None,
    ) -> EmbeddingShardingPlanner:
        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="kv",
                    embedding_dim=512,
                    num_embeddings=_KV_ROWS,
                    feature_names=["f_kv"],
                )
            ],
            device=torch.device("meta"),
        )
        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=4,
                hbm_cap=hbm_cap,
                ddr_cap=1024**4,
                compute_device="cuda",
            ),
            storage_reservation=HeuristicalStorageReservation(percentage=0.0),
            constraints={
                "kv": ParameterConstraints(
                    sharding_types=[ShardingType.COLUMN_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.KEY_VALUE.value],
                    min_partition=128,
                    key_value_params=KeyValueParams(max_l1_cache_size=cap_mib),
                )
            },
            key_value_l1_booking=booking,
            stats=stats,
        )
        self.ebc = ebc
        self.sharding_plan: ShardingPlan = planner.plan(
            module=ebc, sharders=[EmbeddingBagCollectionSharder()]
        )
        return planner

    def _grouped_configs(self) -> List[GroupedEmbeddingConfig]:
        """The key-value TBE groups of the last `_plan`'s plan, on every rank."""
        configs_per_rank = (
            EmbeddingBagCollectionSharder().key_value_grouped_configs_per_rank(
                self.ebc,
                cast(EmbeddingModuleShardingPlan, self.sharding_plan.plan[""]),
                ShardingEnv(world_size=4, rank=0),
            )
        )
        configs = [c for per_rank in configs_per_rank for c in per_rank]
        self.assertTrue(configs)
        return configs

    def _assert_plan_storage_is_per_shard(
        self, planner: EmbeddingShardingPlanner
    ) -> None:
        # The chosen plan's storages carry the PER_SHARD booking again (stats read
        # it): exactly the search space's, so the L1 was added back once, not twice.
        def key(option: ShardingOption, shard: Shard) -> object:
            return (
                option.name,
                option.sharding_type,
                option.compute_kernel,
                tuple(shard.offset),
                tuple(shard.size),
            )

        booked = {
            key(o, s): s.storage
            for o in none_throws(planner.get_search_space())
            for s in o.shards
        }
        selected = planner.get_selected_options()
        self.assertTrue(selected)
        for option in selected:
            for shard in option.shards:
                self.assertEqual(shard.storage, booked[key(option, shard)])

    def test_runtime_l1_sizing_is_the_planners(self) -> None:
        # The SSD TBE parameters the runtime builds and the L1 the planner checks come
        # from one sizing, with and without the max_l1_cache_size cap biting.
        for cap_mib, capped in ((2048, False), (16, True)):
            self._plan(
                KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3, cap_mib=cap_mib
            )
            for config in self._grouped_configs():
                rows = sum(t.local_rows for t in config.embedding_tables)
                # 16 MiB / (32 slots * 4 B * 128 cols) = 1,024 sets, under 0.2 * rows / 32
                expected_sets = 1_024 if capped else int(0.2 * rows / 32)
                with tempfile.TemporaryDirectory() as d:
                    runtime_config = dataclasses.replace(
                        config,
                        fused_params={
                            **(config.fused_params or {}),
                            "ssd_storage_directory": d,
                        },
                    )
                    if capped:
                        with self.assertLogs(level="WARNING") as logs:
                            ssd_params, _ = _populate_ssd_tbe_params(runtime_config)
                        self.assertTrue(
                            any("cap at max_cache_sets" in m for m in logs.output)
                        )
                    else:
                        ssd_params, _ = _populate_ssd_tbe_params(runtime_config)
                self.assertEqual(ssd_params["cache_sets"], expected_sets)
                self.assertEqual(
                    key_value_l1_device_bytes(config),
                    expected_sets * 32 * (4 * 128 + 16),
                )

    def test_physical_l1_cap_caps_the_sets_and_refuses_less_than_one_set(
        self,
    ) -> None:
        self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        config = self._grouped_configs()[0]

        def with_physical_cap(mib: int) -> GroupedEmbeddingConfig:
            return dataclasses.replace(
                config,
                fused_params={
                    **(config.fused_params or {}),
                    "max_physical_l1_cache_size_mb": mib,
                },
            )

        # 1 MiB / (32 slots * 4 B * 128 cols) = 64 sets, under the 6,250 uncapped
        self.assertEqual(
            key_value_l1_device_bytes(with_physical_cap(1)), 64 * 32 * (4 * 128 + 16)
        )
        with self.assertRaises(ValueError):
            key_value_l1_device_bytes(with_physical_cap(0))

    def test_default_is_per_shard(self) -> None:
        planner = self._plan(KeyValueL1Booking.PER_SHARD, hbm_cap=4 * 1024**3)
        self.assertEqual(
            EmbeddingShardingPlanner(
                topology=Topology(world_size=4, compute_device="cuda")
            )._key_value_l1_booking,
            KeyValueL1Booking.PER_SHARD,
        )
        self.assertIsNone(planner.get_key_value_l1_per_rank())

    def test_rejects_a_booking_that_is_not_the_enum(self) -> None:
        with self.assertRaises(TypeError):
            EmbeddingShardingPlanner(
                topology=Topology(world_size=4, compute_device="cuda"),
                # pyrefly: ignore[bad-argument-type]
                key_value_l1_booking="post_partition",
            )

    def test_post_partition_plans_where_per_shard_overbooks(self) -> None:
        hbm_cap = 250 * 1000**2  # > a shard's runtime L1, < its PER_SHARD booking
        with self.assertRaises(PlannerError):
            self._plan(KeyValueL1Booking.PER_SHARD, hbm_cap=hbm_cap)
        planner = self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=hbm_cap)
        self.assertEqual(
            sum(none_throws(planner.get_key_value_l1_per_rank())),
            4 * _KV_SHARD_RUNTIME_L1,
        )
        # The shards record the L1 part of the PER_SHARD booking their storage carries.
        self._assert_plan_storage_is_per_shard(planner)
        for option in planner.get_selected_options():
            for shard in option.shards:
                self.assertEqual(shard.key_value_l1_bytes, 409_600_000)

    def test_post_partition_leaves_the_search_space_storage_unchanged(self) -> None:
        per_shard = self._plan(KeyValueL1Booking.PER_SHARD, hbm_cap=4 * 1024**3)
        post = self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        self.assertEqual(
            [
                [s.storage for s in o.shards]
                for o in none_throws(per_shard.get_search_space())
            ],
            [
                [s.storage for s in o.shards]
                for o in none_throws(post.get_search_space())
            ],
        )

    def test_l1_left_out_restores_storage_when_its_setup_raises(self) -> None:
        planner = self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        options = none_throws(planner.get_search_space())
        shards = options[0].shards
        first = shards[0].storage
        shards[1].storage = None  # taking it out raises after shards[0] was swapped
        with self.assertRaises(AssertionError):
            with _key_value_l1_left_out(
                options,
                {
                    options[0].module_type_key: cast(
                        ModuleSharder[nn.Module], EmbeddingBagCollectionSharder()
                    )
                },
                enabled=True,
            ):
                pass
        self.assertIs(shards[0].storage, first)

    def test_post_partition_rejects_a_rank_the_runtime_l1_overflows(self) -> None:
        with self.assertRaises(PlannerError) as context:
            self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=100 * 1000**2)
        self.assertIn("KeyValueL1Booking.POST_PARTITION: rank", str(context.exception))

    def test_post_partition_falls_back_to_the_per_shard_booking(self) -> None:
        # Make every proposal of the first (L1 left out) search fail the check, so
        # only the second search, on the PER_SHARD booking, can produce the plan.
        checked = []
        original = EmbeddingShardingPlanner._check_key_value_l1

        def first_search_fails(
            planner: EmbeddingShardingPlanner,
            plan: List[ShardingOption],
            storage_constraint: Topology,
            sharders_by_type: Dict[str, ModuleSharder[nn.Module]],
            l1_in_storage: bool,
        ) -> Tuple[List[int], List[int]]:
            checked.append(l1_in_storage)
            if not l1_in_storage:
                raise PlannerError(
                    "first search", PlannerErrorType.INSUFFICIENT_STORAGE
                )
            return original(
                planner, plan, storage_constraint, sharders_by_type, l1_in_storage
            )

        with patch.object(
            EmbeddingShardingPlanner, "_check_key_value_l1", first_search_fails
        ):
            planner = self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        self.assertIn(False, checked)
        self.assertIn(True, checked)
        self.assertEqual(checked[-1], True)
        self.assertEqual(
            sum(none_throws(planner.get_key_value_l1_per_rank())),
            4 * _KV_SHARD_RUNTIME_L1,
        )
        # The fallback's plan was searched on the PER_SHARD booking: nothing added back.
        self._assert_plan_storage_is_per_shard(planner)

    def test_post_partition_searches_once_when_no_l1_is_booked(self) -> None:
        # Without max_l1_cache_size PER_SHARD books no L1, so leaving it out would
        # repeat the same search: only the checked PER_SHARD search runs, and fails
        # here, since a shard's uncapped runtime L1 (105.6 MB) overflows each rank.
        with patch.object(
            EmbeddingShardingPlanner,
            "_search",
            autospec=True,
            side_effect=EmbeddingShardingPlanner._search,
        ) as search:
            with self.assertRaises(PlannerError):
                self._plan(
                    KeyValueL1Booking.POST_PARTITION,
                    hbm_cap=100 * 1000**2,
                    cap_mib=None,
                )
        self.assertEqual(search.call_count, 1)
        self.assertTrue(search.call_args.kwargs["l1_in_storage"])
        self.assertEqual(search.call_args.kwargs["stats_key_prefix"], "")

    def test_a_sizing_error_fails_the_proposal_not_the_plan(self) -> None:
        with patch(
            "torchrec.distributed.batched_embedding_kernel.key_value_l1_device_bytes",
            side_effect=ValueError("sizing"),
        ):
            with self.assertRaises(PlannerError) as context:
                self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        self.assertIn("could not size the key-value L1", str(context.exception))
        self.assertIn("sizing", str(context.exception))

    def test_the_booking_is_in_the_planner_context_fingerprint(self) -> None:
        per_shard = self._plan(KeyValueL1Booking.PER_SHARD, hbm_cap=4 * 1024**3)
        post = self._plan(KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3)
        self.assertNotEqual(
            per_shard.hash_planner_context_inputs(), post.hash_planner_context_inputs()
        )
        self.assertNotEqual(
            per_shard.hash_planner_context_inputs_str(),
            post.hash_planner_context_inputs_str(),
        )
        # PER_SHARD keeps the key a planner without the option computes.
        self.assertEqual(
            per_shard.hash_planner_context_inputs_str(),
            hash_planner_context_inputs_str(
                per_shard._topology,
                per_shard._batch_size,
                per_shard._enumerator,
                per_shard._storage_reservation,
                per_shard._constraints,
            ),
        )

    def test_stats_get_the_planners_own_fingerprint(self) -> None:
        # A stats sink that saves the plan persists this value, so a POST_PARTITION
        # plan reloads under the fingerprint the loader computes for it.
        stats = MagicMock(spec=Stats)
        planner = self._plan(
            KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3, stats=stats
        )
        self.assertEqual(
            stats.log.call_args.kwargs["debug_stats"].planner_input_context_hash_str,
            planner.hash_planner_context_inputs_str(),
        )

    def test_per_shard_does_not_hash_for_stats(self) -> None:
        # Under PER_SHARD a sink's recompute is the planner's value, so plan() hashes
        # nothing it did not hash before.
        stats = MagicMock(spec=Stats)
        with patch.object(
            EmbeddingShardingPlanner, "hash_planner_context_inputs_str"
        ) as mock_hash:
            self._plan(KeyValueL1Booking.PER_SHARD, hbm_cap=4 * 1024**3, stats=stats)
        mock_hash.assert_not_called()
        self.assertIsNone(
            stats.log.call_args.kwargs["debug_stats"].planner_input_context_hash_str
        )

    def test_stats_get_no_fingerprint_when_it_cannot_be_computed(self) -> None:
        stats = MagicMock(spec=Stats)
        with patch.object(
            EmbeddingShardingPlanner,
            "hash_planner_context_inputs_str",
            side_effect=PlannerContextFingerprintError("unstable"),
        ):
            self._plan(
                KeyValueL1Booking.POST_PARTITION, hbm_cap=4 * 1024**3, stats=stats
            )
        self.assertIsNone(
            stats.log.call_args.kwargs["debug_stats"].planner_input_context_hash_str
        )

    def test_table_wise_tables_on_one_rank_share_one_capped_l1(self) -> None:
        # Two table-wise key-value tables on one rank share one TBE, and the
        # max_l1_cache_size cap bounds its L1 once: 16 MiB / (32 slots * 4 B * 128
        # cols) = 1,024 sets of 32 slots, each 128 * 4 B + 16 B. PER_SHARD books the
        # whole cap for each table.
        tables = [
            EmbeddingBagConfig(
                name=f"kv{i}",
                embedding_dim=128,
                num_embeddings=_KV_ROWS,
                feature_names=[f"f_kv{i}"],
            )
            for i in range(2)
        ]
        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=1,
                hbm_cap=4 * 1024**3,
                ddr_cap=1024**4,
                compute_device="cuda",
            ),
            storage_reservation=HeuristicalStorageReservation(percentage=0.0),
            constraints={
                table.name: ParameterConstraints(
                    sharding_types=[ShardingType.TABLE_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.KEY_VALUE.value],
                    key_value_params=KeyValueParams(max_l1_cache_size=16),
                )
                for table in tables
            },
            key_value_l1_booking=KeyValueL1Booking.POST_PARTITION,
        )
        planner.plan(
            module=EmbeddingBagCollection(tables=tables, device=torch.device("meta")),
            sharders=[EmbeddingBagCollectionSharder()],
        )
        self.assertEqual(
            planner.get_key_value_l1_per_rank(), [1_024 * 32 * (128 * 4 + 16)]
        )
        self.assertEqual(
            sum(
                shard.key_value_l1_bytes
                for option in planner.get_selected_options()
                for shard in option.shards
            ),
            2 * 16 * 1024**2,
        )

    def test_feature_processed_ebc_books_its_inner_ebcs_l1(self) -> None:
        # The FP-EBC sharder delegates to its EBC sharder, so the same table plans
        # with the same runtime L1 as the plain EBC's above.
        fp_ebc = FeatureProcessedEmbeddingBagCollection(
            EmbeddingBagCollection(
                tables=[
                    EmbeddingBagConfig(
                        name="kv",
                        embedding_dim=512,
                        num_embeddings=_KV_ROWS,
                        feature_names=["f_kv"],
                    )
                ],
                is_weighted=True,
                device=torch.device("meta"),
            ),
            PositionWeightedModuleCollection(max_feature_lengths={"f_kv": 10}),
        )
        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=4,
                hbm_cap=4 * 1024**3,
                ddr_cap=1024**4,
                compute_device="cuda",
            ),
            storage_reservation=HeuristicalStorageReservation(percentage=0.0),
            constraints={
                "kv": ParameterConstraints(
                    sharding_types=[ShardingType.COLUMN_WISE.value],
                    compute_kernels=[EmbeddingComputeKernel.KEY_VALUE.value],
                    min_partition=128,
                    key_value_params=KeyValueParams(max_l1_cache_size=2048),
                )
            },
            key_value_l1_booking=KeyValueL1Booking.POST_PARTITION,
        )
        planner.plan(
            module=fp_ebc, sharders=[FeatureProcessedEmbeddingBagCollectionSharder()]
        )
        self.assertEqual(
            sum(none_throws(planner.get_key_value_l1_per_rank())),
            4 * _KV_SHARD_RUNTIME_L1,
        )
