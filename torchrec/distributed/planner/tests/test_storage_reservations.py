#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
import pickle
import unittest
from typing import cast, List, Optional
from unittest.mock import MagicMock, patch

from torch import nn
from torchrec.distributed.embedding_tower_sharding import (
    EmbeddingTowerCollectionSharder,
)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.planner.constants import BIGINT_DTYPE
from torchrec.distributed.planner.storage_reservations import (
    _get_batch_inputs_and_shardable_parameters,
    _get_kjt_storage,
    _get_module_size,
    FixedAbsoluteStorageReservation,
    FixedPercentageStorageReservation,
    HeuristicalStorageReservation,
    SKUAwareStorageReservation,
)
from torchrec.distributed.planner.types import (
    hash_planner_context_inputs,
    PlannerError,
    PlannerErrorType,
    Storage,
    StorageReservation,
    Topology,
)
from torchrec.distributed.planner.utils import gb_to_bytes
from torchrec.distributed.test_utils.test_model import TestTowerInteraction
from torchrec.distributed.types import ModuleSharder
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.modules.embedding_tower import EmbeddingTower, EmbeddingTowerCollection


class TestModel(nn.Module):
    def __init__(self, shardable_sparse: nn.Module) -> None:
        super().__init__()
        self.dense_arch = nn.Linear(10, 10)
        self.shardable_sparse = shardable_sparse


class TestForwardOnlyReservationCredit(unittest.TestCase):
    """Byte credits change only accelerator HBM, bounded by device capacity."""

    def test_credit_changes_legacy_cache_key_below_topology_rounding(self) -> None:
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=80 * 1024**3)
        enumerator = MagicMock()
        enumerator.last_stored_search_space = []
        keys = []
        for credit in (0, 0, 40):
            reservation = FixedPercentageStorageReservation(
                0.6, hbm_credit_bytes=credit
            )
            reservation.reserve(topology, 1, nn.Linear(2, 1), [])
            keys.append(
                hash_planner_context_inputs(topology, 1, enumerator, reservation, None)
            )
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])

    def test_credit_raises_accelerator_hbm_capped_at_capacity(self) -> None:
        def fixed(credit: int) -> StorageReservation:
            return FixedPercentageStorageReservation(0.6, hbm_credit_bytes=credit)

        def heuristical(credit: int) -> StorageReservation:
            return HeuristicalStorageReservation(0.6, hbm_credit_bytes=credit)

        def sku_aware(credit: int) -> StorageReservation:
            return SKUAwareStorageReservation(margin_bytes=600, hbm_credit_bytes=credit)

        # CPU topologies have no HBM, which SKUAware rejects before any credit. TPU
        # input memory is not modeled, so TPU gets no credit.
        cases = [
            *itertools.product(
                (fixed, heuristical, sku_aware), ("cuda", "mtia", "tpu")
            ),
            (fixed, "cpu"),
        ]
        for (make, compute_device), credit in itertools.product(cases, (100, 900)):
            with self.subTest(
                policy=make.__name__, device=compute_device, credit=credit
            ):
                topology = Topology(
                    world_size=2,
                    compute_device=compute_device,
                    hbm_cap=1000,
                    ddr_cap=2000,
                )
                baseline = make(0).reserve(topology, 1, nn.Linear(2, 1), [])
                reservation = make(credit)
                actual = reservation.reserve(topology, 1, nn.Linear(2, 1), [])
                for base, device in zip(baseline.devices, actual.devices):
                    expected = base.storage.hbm
                    if compute_device in ("cuda", "mtia"):
                        expected = min(1000, expected + credit)
                    self.assertEqual(device.storage.hbm, expected)
                    self.assertEqual(device.storage.ddr, base.storage.ddr)
                cached = cast(Topology, reservation.last_reserved_topology)
                self.assertEqual(
                    cached.devices[0].storage.hbm, actual.devices[0].storage.hbm
                )
                self.assertEqual(reservation.request_hash_extension(), (credit,))
                self.assertIsNone(make(0).request_hash_extension())

    def test_credit_never_returns_kjt_reservation(self) -> None:
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=1000)

        def reserve(reservation: StorageReservation, kjt_hbm: int) -> int:
            with patch(
                "torchrec.distributed.planner.storage_reservations._get_kjt_storage",
                return_value=Storage(hbm=kjt_hbm, ddr=0),
            ):
                reserved = reservation.reserve(topology, 1, nn.Linear(2, 1), [])
            return reserved.devices[0].storage.hbm

        # Credit beyond the static/percentage and dense terms stops at capacity - kjt.
        sku_aware = SKUAwareStorageReservation(margin_bytes=200, hbm_credit_bytes=500)
        self.assertEqual(reserve(sku_aware, 900), 100)
        heuristical = HeuristicalStorageReservation(0.5, hbm_credit_bytes=900)
        self.assertEqual(reserve(heuristical, 300), 700)
        with self.assertRaises(PlannerError):
            reserve(sku_aware, 1000)

        # When the reservation is the whole budget it also holds the input batches:
        # an 80-unit rank reserving 8 with a kjt of 4 can get back only 4, and a
        # reservation already below the kjt gets nothing (and never less).
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=80)
        fixed = FixedPercentageStorageReservation(0.1, hbm_credit_bytes=6)
        self.assertEqual(reserve(fixed, 4), 76)
        self.assertEqual(reserve(fixed, 10), 72)
        sku_aware = SKUAwareStorageReservation(
            margin_bytes=8, reserve_module_terms=False, hbm_credit_bytes=6
        )
        self.assertEqual(reserve(sku_aware, 4), 76)
        self.assertEqual(reserve(sku_aware, 10), 72)

    def test_credit_defaults_to_zero_when_restored_from_old_pickle(self) -> None:
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=1000)
        for reservation in (
            FixedPercentageStorageReservation(0.6),
            HeuristicalStorageReservation(0.6),
            SKUAwareStorageReservation(margin_bytes=600),
        ):
            with self.subTest(policy=type(reservation).__name__):
                baseline = reservation.reserve(topology, 1, nn.Linear(2, 1), [])
                del reservation.__dict__["_hbm_credit_bytes"]
                restored = pickle.loads(pickle.dumps(reservation))
                self.assertIsNone(restored.request_hash_extension())
                self.assertEqual(
                    restored.reserve(topology, 1, nn.Linear(2, 1), [])
                    .devices[0]
                    .storage.hbm,
                    baseline.devices[0].storage.hbm,
                )

    def test_sku_aware_credit_keeps_static_deficit(self) -> None:
        gib = 1024**3
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=40 * gib)

        def reserve(credit: int) -> Topology:
            return SKUAwareStorageReservation(
                margin_bytes=0,
                model_base_bytes=48 * gib,
                reserve_module_terms=False,
                hbm_credit_bytes=credit,
            ).reserve(topology, 1, nn.Linear(2, 1), [])

        # A 5 GiB credit leaves an 8 GiB static over-reservation 3 GiB short.
        with self.assertRaises(PlannerError) as context:
            reserve(5 * gib)
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )
        self.assertEqual(reserve(10 * gib).devices[0].storage.hbm, 2 * gib)


class TestHeuristicalStorageReservation(unittest.TestCase):

    def test_validate_storage_reservations_errors(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=1_000_000,
                embedding_dim=1024,
                name="table_0",
                feature_names=["feature_0"],
            ),
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)

        # Reserving 100% of HBM to make sure the heuristic storage reservation fails
        heuristical_storage_reservation = HeuristicalStorageReservation(percentage=1)
        with self.assertRaises(PlannerError) as context:
            heuristical_storage_reservation.reserve(
                topology=Topology(world_size=1, compute_device="cuda"),
                batch_size=1024,
                module=model,
                sharders=cast(
                    List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
                ),
            )

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )

    def test_storage_reservations_ebc(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)

        heuristical_storage_reservation = HeuristicalStorageReservation(percentage=0.0)

        heuristical_storage_reservation.reserve(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=10,
            module=model,
            sharders=cast(
                List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
            ),
        )

        self.assertEqual(
            _get_module_size(model.dense_arch, multiplier=6),
            # pyrefly: ignore[missing-attribute]
            heuristical_storage_reservation._dense_storage.hbm,
        )

    def test_storage_reservations_tower(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name=f"table_{idx}",
                feature_names=[f"feature_{idx}"],
            )
            for idx in range(3)
        ]

        tower_0 = EmbeddingTower(
            embedding_module=EmbeddingBagCollection(tables=[tables[0], tables[2]]),
            interaction_module=TestTowerInteraction(tables=[tables[0], tables[2]]),
        )
        tower_1 = EmbeddingTower(
            embedding_module=EmbeddingBagCollection(tables=[tables[1]]),
            interaction_module=TestTowerInteraction(tables=[tables[1]]),
        )
        tower_arch = EmbeddingTowerCollection(towers=[tower_0, tower_1])

        model = TestModel(shardable_sparse=tower_arch)

        heuristical_storage_reservation = HeuristicalStorageReservation(percentage=0.0)

        heuristical_storage_reservation.reserve(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=10,
            module=model,
            sharders=cast(
                List[ModuleSharder[nn.Module]], [EmbeddingTowerCollectionSharder()]
            ),
        )

        self.assertEqual(
            _get_module_size(model.dense_arch, multiplier=6),
            # pyrefly: ignore[missing-attribute]
            heuristical_storage_reservation._dense_storage.hbm,
        )

    def test_storage_reservations_tower_nested_sharders(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name=f"table_{idx}",
                feature_names=[f"feature_{idx}"],
            )
            for idx in range(3)
        ]

        tower_0 = EmbeddingTower(
            embedding_module=EmbeddingBagCollection(tables=[tables[0], tables[2]]),
            interaction_module=TestTowerInteraction(tables=[tables[0], tables[2]]),
        )
        tower_1 = EmbeddingTower(
            embedding_module=EmbeddingBagCollection(tables=[tables[1]]),
            interaction_module=TestTowerInteraction(tables=[tables[1]]),
        )
        tower_arch = EmbeddingTowerCollection(towers=[tower_0, tower_1])

        model = TestModel(shardable_sparse=tower_arch)

        heuristical_storage_reservation = HeuristicalStorageReservation(percentage=0.0)

        heuristical_storage_reservation.reserve(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=10,
            module=model,
            sharders=cast(
                List[ModuleSharder[nn.Module]],
                [EmbeddingTowerCollectionSharder(), EmbeddingBagCollectionSharder()],
            ),
        )

        self.assertEqual(
            _get_module_size(model.dense_arch, multiplier=6),
            # pyrefly: ignore[missing-attribute]
            heuristical_storage_reservation._dense_storage.hbm,
        )

    def test_storage_reservations_with_dense_estimation(self) -> None:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)

        dense_tensor_estimate = 1000000
        heuristical_storage_reservation = HeuristicalStorageReservation(
            percentage=0.0, dense_tensor_estimate=dense_tensor_estimate
        )

        heuristical_storage_reservation.reserve(
            topology=Topology(world_size=2, compute_device="cuda"),
            batch_size=10,
            module=model,
            sharders=cast(
                List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
            ),
        )

        self.assertEqual(
            dense_tensor_estimate,
            # pyrefly: ignore[missing-attribute]
            heuristical_storage_reservation._dense_storage.hbm,
        )


class TestGetKjtStorage(unittest.TestCase):
    def test_get_kjt_storage_cuda(self) -> None:
        """Test _get_kjt_storage with CUDA topology returns storage with HBM."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cuda")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        batch_inputs, _ = _get_batch_inputs_and_shardable_parameters(
            model, sharders, batch_size=10
        )
        kjt_storage = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=20,
        )

        self.assertGreater(kjt_storage.hbm, 0)
        self.assertEqual(kjt_storage.ddr, 0)

    def test_get_kjt_storage_cpu(self) -> None:
        """Test _get_kjt_storage with CPU topology returns storage with DDR."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cpu")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        batch_inputs, _ = _get_batch_inputs_and_shardable_parameters(
            model, sharders, batch_size=10
        )
        kjt_storage = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=20,
        )

        self.assertEqual(kjt_storage.hbm, 0)
        self.assertGreater(kjt_storage.ddr, 0)

    def test_get_kjt_storage_mtia(self) -> None:
        """Test _get_kjt_storage with MTIA topology returns storage with HBM."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="mtia")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        batch_inputs, _ = _get_batch_inputs_and_shardable_parameters(
            model, sharders, batch_size=10
        )
        kjt_storage = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=20,
        )

        self.assertGreater(kjt_storage.hbm, 0)
        self.assertEqual(kjt_storage.ddr, 0)

    def test_get_kjt_storage_multiple_tables(self) -> None:
        """Test _get_kjt_storage with multiple tables computes aggregate size."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name=f"table_{idx}",
                feature_names=[f"feature_{idx}"],
            )
            for idx in range(3)
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cuda")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        batch_inputs, _ = _get_batch_inputs_and_shardable_parameters(
            model, sharders, batch_size=10
        )
        kjt_storage = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=20,
        )

        self.assertGreater(kjt_storage.hbm, 0)

    def test_get_kjt_storage_custom_multiplier(self) -> None:
        """Test _get_kjt_storage with custom multiplier."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cuda")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        batch_inputs, _ = _get_batch_inputs_and_shardable_parameters(
            model, sharders, batch_size=10
        )

        kjt_storage_default = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=20,
        )

        kjt_storage_half = _get_kjt_storage(
            topology=topology,
            batch_inputs=batch_inputs,
            input_data_type_size=BIGINT_DTYPE,
            multiplier=10,
        )

        self.assertEqual(kjt_storage_default.hbm, kjt_storage_half.hbm * 2)


class TestFixedPercentageStorageReservation(unittest.TestCase):
    def test_fixed_percentage_reserves_kjt_storage(self) -> None:
        """Test that FixedPercentageStorageReservation computes and saves _kjt_storage."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cuda")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        fixed_storage_reservation = FixedPercentageStorageReservation(percentage=0.25)

        self.assertIsNone(fixed_storage_reservation._kjt_storage)

        fixed_storage_reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertIsNotNone(fixed_storage_reservation._kjt_storage)
        self.assertGreater(fixed_storage_reservation._kjt_storage.hbm, 0)
        self.assertEqual(fixed_storage_reservation._kjt_storage.ddr, 0)

    def test_fixed_percentage_reserves_kjt_storage_cpu(self) -> None:
        """Test that FixedPercentageStorageReservation saves _kjt_storage for CPU."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(world_size=2, compute_device="cpu")
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        fixed_storage_reservation = FixedPercentageStorageReservation(percentage=0.25)

        fixed_storage_reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertIsNotNone(fixed_storage_reservation._kjt_storage)
        self.assertEqual(fixed_storage_reservation._kjt_storage.hbm, 0)
        self.assertGreater(fixed_storage_reservation._kjt_storage.ddr, 0)

    def test_fixed_percentage_kjt_storage_not_reserved_from_topology(self) -> None:
        """Test that _kjt_storage is saved but NOT reserved from the topology."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]

        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        topology = Topology(
            world_size=2, compute_device="cuda", hbm_cap=10 * 1024 * 1024 * 1024
        )
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )

        fixed_storage_reservation = FixedPercentageStorageReservation(percentage=0.25)

        reserved_topology = fixed_storage_reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        expected_hbm = int((1 - 0.25) * topology.devices[0].storage.hbm)
        self.assertEqual(reserved_topology.devices[0].storage.hbm, expected_hbm)


class TestFixedAbsoluteStorageReservation(unittest.TestCase):
    def _create_model_and_sharders(
        self,
    ) -> tuple[TestModel, List[ModuleSharder[nn.Module]]]:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )
        return model, sharders

    def test_reserves_absolute_bytes(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024  # 10 GB
        topology = Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap)

        reserved_bytes = gb_to_bytes(2.5)
        reservation = FixedAbsoluteStorageReservation(hbm_reserved_bytes=reserved_bytes)

        reserved_topology = reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        expected_hbm = hbm_cap - reserved_bytes
        self.assertEqual(reserved_topology.devices[0].storage.hbm, expected_hbm)
        self.assertEqual(reserved_topology.devices[1].storage.hbm, expected_hbm)

    def test_from_gb(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap)

        reservation = FixedAbsoluteStorageReservation.from_gb(2.0)

        reserved_topology = reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        expected_hbm = hbm_cap - gb_to_bytes(2.0)
        self.assertEqual(reserved_topology.devices[0].storage.hbm, expected_hbm)

    def test_zero_bytes_matches_no_reservation(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap)

        reservation = FixedAbsoluteStorageReservation(hbm_reserved_bytes=0)

        reserved_topology = reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertEqual(reserved_topology.devices[0].storage.hbm, hbm_cap)

    def test_kjt_storage_is_computed(self) -> None:
        model, sharders = self._create_model_and_sharders()
        topology = Topology(world_size=2, compute_device="cuda")

        reservation = FixedAbsoluteStorageReservation.from_gb(1.0)

        self.assertIsNone(reservation._kjt_storage)

        reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertIsNotNone(reservation._kjt_storage)
        self.assertGreater(reservation._kjt_storage.hbm, 0)

    def test_last_reserved_topology_returns_copy(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap)

        reservation = FixedAbsoluteStorageReservation.from_gb(2.0)

        self.assertIsNone(reservation.last_reserved_topology)

        reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        cached = reservation.last_reserved_topology
        self.assertIsNotNone(cached)
        expected_hbm = hbm_cap - gb_to_bytes(2.0)
        self.assertEqual(cached.devices[0].storage.hbm, expected_hbm)

    def test_negative_bytes_raises(self) -> None:
        with self.assertRaises(AssertionError):
            FixedAbsoluteStorageReservation(hbm_reserved_bytes=-1)


class TestSKUAwareStorageReservation(unittest.TestCase):
    def _create_model_and_sharders(
        self,
    ) -> tuple[TestModel, List[ModuleSharder[nn.Module]]]:
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=10,
                name="table_0",
                feature_names=["feature_0"],
            )
        ]
        ebc = EmbeddingBagCollection(tables)
        model = TestModel(shardable_sparse=ebc)
        sharders = cast(
            List[ModuleSharder[nn.Module]], [EmbeddingBagCollectionSharder()]
        )
        return model, sharders

    def test_matches_heuristical_on_home_sku(self) -> None:
        # No-regression: with overhead=0 and margin=percentage*hbm[home], on the
        # home SKU SKUAware reserves exactly what HeuristicalStorageReservation
        # does. Both compute dense + kjt from the same module via the same
        # underlying primitives; the only difference is the margin (absolute) vs
        # percentage term, which coincide when hbm[home] == the device hbm and
        # percentage*hbm is integral.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 8 * 1024 * 1024 * 1024  # 8 GB; 0.25 * cap is integral
        percentage = 0.25

        heuristical = HeuristicalStorageReservation(
            percentage=percentage, parameter_multiplier=6.0
        )
        sku_aware = SKUAwareStorageReservation(
            margin_bytes=int(percentage * hbm_cap),
            runtime_overhead_bytes=0,
            parameter_multiplier=6.0,
        )

        heuristical_topology = heuristical.reserve(
            topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )
        sku_aware_topology = sku_aware.reserve(
            topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertEqual(
            sku_aware_topology.devices[0].storage.hbm,
            heuristical_topology.devices[0].storage.hbm,
        )

    def test_reserves_margin_and_overhead_on_top_of_dense_kjt(self) -> None:
        # margin + overhead are reserved in addition to the computed dense + kjt,
        # so a reservation with margin M and overhead O reserves exactly M + O
        # more than one with zero margin/overhead on the same model.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024
        margin_bytes = gb_to_bytes(2.0)
        runtime_overhead_bytes = gb_to_bytes(0.5)

        def _reserve(margin: int, overhead: int) -> int:
            reserved = SKUAwareStorageReservation(
                margin_bytes=margin,
                runtime_overhead_bytes=overhead,
            ).reserve(
                topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=10,
                module=model,
                sharders=sharders,
            )
            return reserved.devices[0].storage.hbm

        with_flat = _reserve(margin_bytes, runtime_overhead_bytes)
        without_flat = _reserve(0, 0)
        self.assertEqual(
            without_flat - with_flat, margin_bytes + runtime_overhead_bytes
        )

    def test_reservation_is_invariant_across_hbm_caps(self) -> None:
        # The defining SKU-aware property: with a fixed home-anchored margin the
        # reserved amount does not scale with device hbm, so a model reserves the
        # same bytes regardless of the SKU it lands on (unlike percentage-of-hbm).
        model, sharders = self._create_model_and_sharders()
        margin_bytes = gb_to_bytes(2.0)
        runtime_overhead_bytes = gb_to_bytes(0.5)

        small_cap = 16 * 1024 * 1024 * 1024
        large_cap = 80 * 1024 * 1024 * 1024

        small_reserved = SKUAwareStorageReservation(
            margin_bytes=margin_bytes,
            runtime_overhead_bytes=runtime_overhead_bytes,
        ).reserve(
            topology=Topology(world_size=1, compute_device="cuda", hbm_cap=small_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )
        large_reserved = SKUAwareStorageReservation(
            margin_bytes=margin_bytes,
            runtime_overhead_bytes=runtime_overhead_bytes,
        ).reserve(
            topology=Topology(world_size=1, compute_device="cuda", hbm_cap=large_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertEqual(
            small_cap - small_reserved.devices[0].storage.hbm,
            large_cap - large_reserved.devices[0].storage.hbm,
        )

    def test_dense_tensor_estimate_overrides_computed(self) -> None:
        # An explicit dense estimate overrides the computed dense footprint, so a
        # larger estimate reserves proportionally more.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024
        margin_bytes = gb_to_bytes(1.0)

        def _reserve_with_dense(dense_gb: float) -> int:
            reserved = SKUAwareStorageReservation(
                margin_bytes=margin_bytes,
                dense_tensor_estimate=gb_to_bytes(dense_gb),
            ).reserve(
                topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=10,
                module=model,
                sharders=sharders,
            )
            return reserved.devices[0].storage.hbm

        small_dense_hbm = _reserve_with_dense(1.0)
        large_dense_hbm = _reserve_with_dense(3.0)
        self.assertEqual(small_dense_hbm - large_dense_hbm, gb_to_bytes(2.0))

    def test_model_base_bytes_replaces_static_base(self) -> None:
        # An explicit model_base_bytes REPLACES the whole static base: the
        # reservation becomes model_base_bytes + kjt + overhead, with neither the
        # home-anchored margin nor the computed dense added on top. Reserving
        # against a kjt-only baseline (static base == 0) must give back exactly
        # model_base_bytes - proving dense is not double-counted.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024
        model_base_bytes = gb_to_bytes(3.0)

        def _reserve(margin: int, model_base: Optional[int]) -> int:
            reserved = SKUAwareStorageReservation(
                margin_bytes=margin,
                model_base_bytes=model_base,
            ).reserve(
                topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=10,
                module=model,
                sharders=sharders,
            )
            return reserved.devices[0].storage.hbm

        # Static base == 0 reserves only kjt; the baseline for the delta below.
        kjt_only = _reserve(margin=0, model_base=0)
        # A deliberately large margin that MUST be ignored when model_base is set.
        with_model_base = _reserve(margin=gb_to_bytes(5.0), model_base=model_base_bytes)
        self.assertEqual(kjt_only - with_model_base, model_base_bytes)

    def test_model_base_bytes_ignores_margin(self) -> None:
        # When model_base_bytes is set, margin_bytes has no effect (the static
        # base is fully replaced), so two different margins reserve identically.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024
        model_base_bytes = gb_to_bytes(3.0)

        def _reserve(margin: int) -> int:
            reserved = SKUAwareStorageReservation(
                margin_bytes=margin,
                model_base_bytes=model_base_bytes,
            ).reserve(
                topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=10,
                module=model,
                sharders=sharders,
            )
            return reserved.devices[0].storage.hbm

        self.assertEqual(_reserve(gb_to_bytes(1.0)), _reserve(gb_to_bytes(4.0)))

    def test_model_base_bytes_skips_dense_computation(self) -> None:
        # With an explicit static base the computed-dense branch is skipped, so
        # _dense_storage stays None while _kjt_storage (the live term) is set.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024

        reservation = SKUAwareStorageReservation(
            margin_bytes=0,
            model_base_bytes=gb_to_bytes(3.0),
        )
        reservation.reserve(
            topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        self.assertIsNone(reservation._dense_storage)
        self.assertIsNotNone(reservation._kjt_storage)

    def test_over_capacity_raises(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024  # 10 GB
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap)

        # Dense estimate alone exceeds what is left after the margin, driving the
        # available hbm negative (the <= 0 guard must fire).
        reservation = SKUAwareStorageReservation(
            margin_bytes=gb_to_bytes(2.0),
            dense_tensor_estimate=gb_to_bytes(9.0),
        )

        with self.assertRaises(PlannerError) as context:
            reservation.reserve(
                topology=topology,
                batch_size=10,
                module=model,
                sharders=sharders,
            )

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )

    def test_exact_capacity_raises(self) -> None:
        # Boundary: when the full reservation (static base + overhead + kjt) exactly
        # equals available hbm, 0 hbm is left for sharded tables -- still infeasible,
        # so the <= 0 guard must fire (not only the strictly-negative case). Size the
        # static base against the live kjt so the reservation lands exactly at capacity.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 20 * 1024 * 1024 * 1024

        # Measure the live kjt term on a roomy cap (static base 0 -> no raise).
        probe = SKUAwareStorageReservation(margin_bytes=0, model_base_bytes=0)
        probe.reserve(
            topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
            batch_size=10,
            module=model,
            sharders=sharders,
        )
        kjt_storage = probe._kjt_storage
        assert kjt_storage is not None

        # model_base_bytes == cap - kjt, overhead 0 -> reserved == cap -> hbm == 0.
        reservation = SKUAwareStorageReservation(
            margin_bytes=0,
            model_base_bytes=hbm_cap - kjt_storage.hbm,
        )
        with self.assertRaises(PlannerError) as context:
            reservation.reserve(
                topology=Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=10,
                module=model,
                sharders=sharders,
            )

        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )

    def test_last_reserved_topology_returns_copy(self) -> None:
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 10 * 1024 * 1024 * 1024
        topology = Topology(world_size=1, compute_device="cuda", hbm_cap=hbm_cap)

        reservation = SKUAwareStorageReservation(
            margin_bytes=gb_to_bytes(2.0),
            runtime_overhead_bytes=gb_to_bytes(0.5),
        )

        self.assertIsNone(reservation.last_reserved_topology)

        reserved = reservation.reserve(
            topology=topology,
            batch_size=10,
            module=model,
            sharders=sharders,
        )

        cached = reservation.last_reserved_topology
        self.assertIsNotNone(cached)
        self.assertEqual(cached.devices[0].storage.hbm, reserved.devices[0].storage.hbm)

    def test_matches_fixed_percentage_on_home_sku(self) -> None:
        # The FixedPercentage counterpart of test_matches_heuristical_on_home_sku:
        # that policy's percentage is the whole reservation, so with the module
        # terms off SKUAware reserves exactly what it does on the home SKU.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 8 * 1024 * 1024 * 1024
        percentage = 0.25

        fixed = FixedPercentageStorageReservation(percentage=percentage)
        sku_aware = SKUAwareStorageReservation(
            margin_bytes=int(percentage * hbm_cap),
            runtime_overhead_bytes=0,
            reserve_module_terms=False,
        )

        kwargs = {"batch_size": 10, "module": model, "sharders": sharders}
        fixed_topology = fixed.reserve(
            topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
            **kwargs,
        )
        sku_aware_topology = sku_aware.reserve(
            topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
            **kwargs,
        )

        self.assertEqual(
            sku_aware_topology.devices[0].storage.hbm,
            fixed_topology.devices[0].storage.hbm,
        )

    def test_high_percentage_fits_only_without_module_terms(self) -> None:
        # A percentage calibrated as a whole reservation leaves only a sliver above
        # the margin, so a real model's dense does not fit on top of it: adding the
        # module terms exhausts the device. That is the regression
        # reserve_module_terms=False exists to prevent. dense_tensor_estimate stands
        # in for a production-sized dense, which the toy model here does not have.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 8 * 1024 * 1024 * 1024
        margin_bytes = int(0.86 * hbm_cap)

        def reserve(reserve_module_terms: bool) -> Topology:
            return SKUAwareStorageReservation(
                margin_bytes=margin_bytes,
                dense_tensor_estimate=2 * 1024 * 1024 * 1024,
                reserve_module_terms=reserve_module_terms,
            ).reserve(
                topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=4096,
                module=model,
                sharders=sharders,
            )

        with self.assertRaises(PlannerError) as context:
            reserve(reserve_module_terms=True)
        self.assertEqual(
            context.exception.error_type, PlannerErrorType.INSUFFICIENT_STORAGE
        )

        # With the module terms off the dense override is ignored too, so the whole
        # reservation is the margin and the rest of the device stays available.
        self.assertEqual(
            reserve(reserve_module_terms=False).devices[0].storage.hbm,
            hbm_cap - margin_bytes,
        )

    def test_insufficient_storage_message_omits_skipped_module_terms(self) -> None:
        # The message is what an on-call reads first when a plan dies, so the skipped
        # terms must not appear as empty fragments and the surviving solutions must
        # stay contiguously numbered -- a "1) ... 3)" gap reads as a lost solution.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 8 * 1024 * 1024 * 1024

        with self.assertRaises(PlannerError) as context:
            SKUAwareStorageReservation(
                margin_bytes=hbm_cap,
                reserve_module_terms=False,
            ).reserve(
                topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=4096,
                module=model,
                sharders=sharders,
            )

        message = context.exception.args[0]
        # Match the rendered term fragments, not the bare words: solution 1 names
        # dense_tensor_estimate, so a substring check on "dense" alone would match
        # the remedy text rather than a reserved term.
        self.assertNotIn(" + dense ", message)
        self.assertNotIn(" + kjt ", message)
        self.assertIn("(home-anchored margin ", message)
        self.assertNotIn("Reduce the local batch size", message)
        self.assertIn("\n  1) ", message)
        self.assertIn("\n  2) Use hardware with a higher hbm cap.", message)
        self.assertNotIn("\n  3) ", message)

    def test_insufficient_storage_message_numbers_all_three_solutions(self) -> None:
        # The counterpart: with the module terms on, the kjt solution is present and
        # the numbering runs 1..3 with no gap.
        model, sharders = self._create_model_and_sharders()
        hbm_cap = 8 * 1024 * 1024 * 1024

        with self.assertRaises(PlannerError) as context:
            SKUAwareStorageReservation(
                margin_bytes=hbm_cap,
                reserve_module_terms=True,
            ).reserve(
                topology=Topology(world_size=2, compute_device="cuda", hbm_cap=hbm_cap),
                batch_size=4096,
                module=model,
                sharders=sharders,
            )

        message = context.exception.args[0]
        self.assertIn("kjt", message)
        self.assertIn("\n  1) ", message)
        self.assertIn("\n  2) Reduce the local batch size (4096)", message)
        self.assertIn("\n  3) Use hardware with a higher hbm cap.", message)

    def test_negative_margin_bytes_raises(self) -> None:
        with self.assertRaises(AssertionError):
            SKUAwareStorageReservation(margin_bytes=-1)

    def test_negative_runtime_overhead_bytes_raises(self) -> None:
        with self.assertRaises(AssertionError):
            SKUAwareStorageReservation(margin_bytes=0, runtime_overhead_bytes=-1)

    def test_negative_model_base_bytes_raises(self) -> None:
        with self.assertRaises(AssertionError):
            SKUAwareStorageReservation(margin_bytes=0, model_base_bytes=-1)
