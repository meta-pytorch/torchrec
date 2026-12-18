#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import math
import pickle
import unittest
from typing import cast, List
from unittest.mock import patch

import hypothesis.strategies as st
import torch
from hypothesis import given, settings
from torch import nn
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.planner.planners import EmbeddingShardingPlanner
from torchrec.distributed.planner.stats import (
    _calc_max_chi_sq_divergence,
    _calc_max_kl_divergence,
    _chi_sq_divergence,
    _compute_effective_reserved_hbm_percent,
    _compute_storage,
    _kl_divergence,
    _normalize_float,
    _normalize_int,
    _total_distance,
    _total_variation,
    EmbeddingStats,
    NoopEmbeddingStats,
)
from torchrec.distributed.planner.storage_reservations import (
    FixedPercentageStorageReservation,
    HeuristicalStorageReservation,
    SKUAwareStorageReservation,
)
from torchrec.distributed.planner.types import Storage, StorageReservation, Topology
from torchrec.distributed.test_utils.test_model import TestSparseNN
from torchrec.distributed.types import ModuleSharder, ShardingType
from torchrec.modules.embedding_configs import EmbeddingBagConfig


class TWvsRWSharder(EmbeddingBagCollectionSharder):
    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.ROW_WISE.value, ShardingType.TABLE_WISE.value]

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        return [EmbeddingComputeKernel.FUSED.value]


class TestEmbeddingStats(unittest.TestCase):
    def setUp(self) -> None:
        compute_device = "cuda"
        self.topology = Topology(
            world_size=2, hbm_cap=1024 * 1024 * 2, compute_device=compute_device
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
        self.model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))

    def test_embedding_stats_runs(self) -> None:
        planner = EmbeddingShardingPlanner(topology=self.topology)
        # pyrefly: ignore[bad-argument-type, missing-argument]
        _ = planner.plan(module=self.model, sharders=[TWvsRWSharder()])
        self.assertEqual(len(planner._stats), 1)
        stats_data = planner._stats[0]
        self.assertIsInstance(stats_data, EmbeddingStats)
        stats: List[str] = stats_data._stats_table
        self.assertTrue(isinstance(stats, list))
        self.assertTrue(stats[0].startswith("####"))

    def test_empty_embedding_stats_runs(self) -> None:
        planner = EmbeddingShardingPlanner(topology=self.topology, stats=[])
        # pyrefly: ignore[bad-argument-type, missing-argument]
        _ = planner.plan(module=self.model, sharders=[TWvsRWSharder()])
        self.assertEqual(len(planner._stats), 0)

    def test_noop_embedding_stats_runs(self) -> None:
        planner = EmbeddingShardingPlanner(
            topology=self.topology, stats=NoopEmbeddingStats()
        )
        # pyrefly: ignore[bad-argument-type, missing-argument]
        _ = planner.plan(module=self.model, sharders=[TWvsRWSharder()])
        self.assertEqual(len(planner._stats), 1)

    def test_embedding_stats_output_with_top_hbm_usage(self) -> None:
        planner = EmbeddingShardingPlanner(topology=self.topology)
        # pyrefly: ignore[bad-argument-type, missing-argument]
        _ = planner.plan(module=self.model, sharders=[TWvsRWSharder()])
        self.assertEqual(len(planner._stats), 1)
        stats_data = planner._stats[0]
        self.assertIsInstance(stats_data, EmbeddingStats)
        stats: List[str] = stats_data._stats_table
        self.assertTrue(isinstance(stats, list))
        top_hbm_usage_keyword = "Top HBM Memory Usage Estimation:"
        self.assertTrue(any(top_hbm_usage_keyword in row for row in stats))
        top_hbm_mem_usage = None
        for row in stats:
            if top_hbm_usage_keyword in row:
                top_hbm_mem_usage = float(row.split(" ")[6])
        self.assertIsNotNone(top_hbm_mem_usage)

    def test_embedding_stats_output_with_hardcoded_compute_kernel_stats(self) -> None:
        planner = EmbeddingShardingPlanner(topology=self.topology)
        # pyrefly: ignore[bad-argument-type, missing-argument]
        _ = planner.plan(module=self.model, sharders=[TWvsRWSharder()])
        self.assertEqual(len(planner._stats), 1)
        stats_data = planner._stats[0]
        self.assertIsInstance(stats_data, EmbeddingStats)
        stats: List[str] = stats_data._stats_table
        self.assertTrue(isinstance(stats, list))
        constraint_keyword = "Compute Kernel Constraints:"
        self.assertTrue(any(constraint_keyword in row for row in stats))
        # No constraints passed, so all tables should be auto-selected
        auto_keyword = "Hardcoded: 0, Auto-selected: 4"
        self.assertTrue(any(auto_keyword in row for row in stats))

    def test_normalize_float(self) -> None:
        p = [2.0, 2.0]
        self.assertEqual(_normalize_float(p), [0.5, 0.5])

    def test_normalize_int(self) -> None:
        p = [2, 2]
        self.assertEqual(_normalize_int(p), [0.5, 0.5])

    def test_total_variation(self) -> None:
        p_1 = [0.5, 0.5]
        self.assertEqual(_total_variation(p_1), 0.0)

        p_2 = [0.0, 1.0]
        self.assertEqual(_total_variation(p_2), 0.5)

    def test_total_distance(self) -> None:
        p_1 = [0.5, 0.5]
        self.assertEqual(_total_distance(p_1), 0.0)

        p_2 = [0.0, 1.0]
        self.assertEqual(_total_distance(p_2), 1.0)

    def test_chi_divergence(self) -> None:
        p_1 = [0.5, 0.5]
        self.assertEqual(_chi_sq_divergence(p_1), 0.0)

        p_2 = [0.0, 1.0]
        self.assertEqual(_chi_sq_divergence(p_2), 1.0)

    def test_kl_divergence(self) -> None:
        p_1 = [0.5, 0.5]
        self.assertEqual(_kl_divergence(p_1), 0.0)

        p_2 = [0.1, 0.9]
        self.assertAlmostEqual(_kl_divergence(p_2), 0.368, 3)

    @given(
        N=st.integers(min_value=10, max_value=200),
    )
    @settings(max_examples=4, deadline=None)
    def test_kl_divergence_upper_bound(self, N: int) -> None:
        # Generate most imbalanced distribution
        normalized_p = [
            1.0,
        ] + [
            0.0
        ] * (N - 1)
        N = len(normalized_p)
        self.assertEqual(_kl_divergence(normalized_p), _calc_max_kl_divergence(N))

    @given(
        N=st.integers(min_value=10, max_value=200),
        alpha=st.floats(min_value=1.0, max_value=5.0),
    )
    @settings(max_examples=4, deadline=None)
    def test_chi_divergence_upper_bound(self, N: int, alpha: float) -> None:
        # Generate most imbalanced distribution
        normalized_p = [
            1.0,
        ] + [
            0.0
        ] * (N - 1)
        N = len(normalized_p)

        self.assertTrue(
            math.isclose(
                _chi_sq_divergence(normalized_p),
                _calc_max_chi_sq_divergence(N),
                abs_tol=1e-10,
            )
        )


class TestComputeStorage(unittest.TestCase):
    """`_compute_storage` must report SKUAware's reservation rather than zeroing it.

    SKUAware reserves absolute bytes instead of a percentage of the device, so it
    fell through to the catch-all branch and every stat derived from
    `reserved_hbm_percent` -- reserved memory, planning memory, and the per-rank
    utilization denominator -- reported a reservation of zero.
    """

    def setUp(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(4)
        ]
        self.model = TestSparseNN(tables=tables, sparse_device=torch.device("meta"))
        self.sharders: List[ModuleSharder[nn.Module]] = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )
        self.hbm_cap = 8 * 1024 * 1024 * 1024

    def _topology(self) -> Topology:
        return Topology(world_size=2, compute_device="cuda", hbm_cap=self.hbm_cap)

    def _reserve(self, reservation: StorageReservation) -> Topology:
        topology = self._topology()
        # reserve() works on a deep copy, so `topology` stays at full capacity and
        # remains the correct denominator to hand to _compute_storage.
        reservation.reserve(
            topology=topology,
            batch_size=10,
            module=self.model,
            sharders=self.sharders,
        )
        return topology

    def test_sku_aware_reports_static_base(self) -> None:
        margin = 2 * 1024 * 1024 * 1024
        overhead = 512 * 1024 * 1024
        reservation = SKUAwareStorageReservation(
            margin_bytes=margin, runtime_overhead_bytes=overhead
        )
        topology = self._reserve(reservation)

        reserved_hbm_percent, dense_storage, kjt_storage = _compute_storage(
            reservation, topology
        )

        self.assertAlmostEqual(
            reserved_hbm_percent * self.hbm_cap, margin + overhead, delta=1
        )
        self.assertGreater(dense_storage.hbm, 0)
        self.assertGreater(kjt_storage.hbm, 0)

    def test_sku_aware_model_base_bytes_replaces_margin_and_dense(self) -> None:
        model_base_bytes = 3 * 1024 * 1024 * 1024
        reservation = SKUAwareStorageReservation(
            margin_bytes=2 * 1024 * 1024 * 1024,
            model_base_bytes=model_base_bytes,
        )
        topology = self._reserve(reservation)

        reserved_hbm_percent, dense_storage, kjt_storage = _compute_storage(
            reservation, topology
        )

        self.assertAlmostEqual(
            reserved_hbm_percent * self.hbm_cap, model_base_bytes, delta=1
        )
        # Dense is subsumed into the explicit base, so it is not reported twice.
        self.assertEqual(dense_storage.hbm, 0)
        self.assertGreater(kjt_storage.hbm, 0)

    def test_sku_aware_matches_heuristical_on_home_sku(self) -> None:
        # The stats-layer expression of SKUAware's documented no-op invariant: with
        # overhead 0 and margin == percentage * hbm[home], the two policies report
        # the same reservation on the home SKU.
        percentage = 0.25
        heuristical = HeuristicalStorageReservation(percentage=percentage)
        sku_aware = SKUAwareStorageReservation(
            margin_bytes=int(percentage * self.hbm_cap), runtime_overhead_bytes=0
        )

        heuristical_percent, heuristical_dense, heuristical_kjt = _compute_storage(
            heuristical, self._reserve(heuristical)
        )
        sku_aware_percent, sku_aware_dense, sku_aware_kjt = _compute_storage(
            sku_aware, self._reserve(sku_aware)
        )

        self.assertAlmostEqual(heuristical_percent, sku_aware_percent, places=6)
        self.assertEqual(heuristical_dense.hbm, sku_aware_dense.hbm)
        self.assertEqual(heuristical_kjt.hbm, sku_aware_kjt.hbm)

    def test_effective_reservation_subtracts_hbm_credit(self) -> None:
        credit = 1024 * 1024 * 1024

        def policies(credit: int) -> List[StorageReservation]:
            return [
                FixedPercentageStorageReservation(0.5, hbm_credit_bytes=credit),
                HeuristicalStorageReservation(0.25, hbm_credit_bytes=credit),
                SKUAwareStorageReservation(
                    margin_bytes=self.hbm_cap // 4, hbm_credit_bytes=credit
                ),
            ]

        for reservation, uncredited in zip(policies(credit), policies(0)):
            with self.subTest(policy=type(reservation).__name__):
                for policy, expected_credit in ((uncredited, 0), (reservation, credit)):
                    topology = self._reserve(policy)
                    configured, dense_storage, kjt_storage = _compute_storage(
                        policy, topology
                    )
                    effective, _ = _compute_effective_reserved_hbm_percent(
                        policy, topology, configured, dense_storage, kjt_storage
                    )
                    # A credited FixedPercentage budget also counts its kjt headroom.
                    if expected_credit and isinstance(
                        policy, FixedPercentageStorageReservation
                    ):
                        expected_credit += kjt_storage.hbm
                    for rank_percent in effective:
                        self.assertAlmostEqual(
                            rank_percent * self.hbm_cap,
                            configured * self.hbm_cap - expected_credit,
                            delta=1,
                        )

    def test_effective_reservation_credit_beyond_static(self) -> None:
        gib = 1024**3
        reservation = HeuristicalStorageReservation(
            0.5, dense_tensor_estimate=gib, hbm_credit_bytes=6 * gib
        )
        with patch(
            "torchrec.distributed.planner.storage_reservations._get_kjt_storage",
            return_value=Storage(hbm=2 * gib, ddr=0),
        ):
            topology = self._reserve(reservation)
        configured, dense_storage, kjt_storage = _compute_storage(reservation, topology)
        effective, credited = _compute_effective_reserved_hbm_percent(
            reservation, topology, configured, dense_storage, kjt_storage
        )
        # 8 GiB - 4 (percentage) - 1 (dense) - 2 (kjt) + 6 (credit, capped at 8 - kjt)
        # leaves 6 GiB for embeddings; the credit returned all 4 GiB of percentage
        # and 1 GiB of dense, so only the kjt is still charged.
        for rank_percent, rank_credited in zip(effective, credited):
            self.assertAlmostEqual(rank_percent, 0.0)
            self.assertEqual(rank_credited, gib)

    def test_effective_reservation_fixed_percentage_counts_kjt_headroom(self) -> None:
        gib = 1024**3
        reservation = FixedPercentageStorageReservation(0.5, hbm_credit_bytes=6 * gib)
        with patch(
            "torchrec.distributed.planner.storage_reservations._get_kjt_storage",
            return_value=Storage(hbm=gib, ddr=0),
        ):
            topology = self._reserve(reservation)
        configured, dense_storage, kjt_storage = _compute_storage(reservation, topology)
        effective, credited = _compute_effective_reserved_hbm_percent(
            reservation, topology, configured, dense_storage, kjt_storage
        )
        # The credit stops at 8 - 1 GiB of kjt, so 7 GiB of sparse placements plus the
        # 1 GiB kjt stats counts as used fill exactly the 8 GiB budget.
        for rank_percent, rank_credited in zip(effective, credited):
            self.assertAlmostEqual(rank_percent, 0.0)
            self.assertEqual(rank_credited, 0)

    def test_effective_reservation_fixed_percentage_below_kjt_is_uncredited(
        self,
    ) -> None:
        gib = 1024**3
        reservation = FixedPercentageStorageReservation(0.1, hbm_credit_bytes=gib)
        with patch(
            "torchrec.distributed.planner.storage_reservations._get_kjt_storage",
            return_value=Storage(hbm=2 * gib, ddr=0),
        ):
            topology = self._reserve(reservation)
        configured, dense_storage, kjt_storage = _compute_storage(reservation, topology)
        effective, credited = _compute_effective_reserved_hbm_percent(
            reservation, topology, configured, dense_storage, kjt_storage
        )
        # A 0.8 GiB reservation cannot hold the 2 GiB kjt, so nothing is credited.
        self.assertEqual(effective, [configured] * topology.world_size)
        self.assertEqual(credited, [0] * topology.world_size)

    def test_effective_reservation_restored_without_credit(self) -> None:
        # A reservation pickled before the credit existed has no credit attribute.
        reservation = FixedPercentageStorageReservation(0.5)
        del reservation.__dict__["_hbm_credit_bytes"]
        restored = pickle.loads(pickle.dumps(reservation))
        topology = self._reserve(restored)
        configured, dense_storage, kjt_storage = _compute_storage(restored, topology)
        effective, credited = _compute_effective_reserved_hbm_percent(
            restored, topology, configured, dense_storage, kjt_storage
        )
        self.assertEqual(effective, [configured] * topology.world_size)
        self.assertEqual(credited, [0] * topology.world_size)
        self.assertIsNone(restored.request_hash_extension())
