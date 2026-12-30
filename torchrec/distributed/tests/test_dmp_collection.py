#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from typing import cast
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._C._distributed_c10d import Backend as C10dBackend
from torch.distributed.device_mesh import BackendConfig
from torch.distributed.remote_device import _remote_device
from torch.distributed.tensor import DTensor
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.model_parallel import _sync_tensors_by_dtype, DMPCollection
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    table_wise,
)
from torchrec.distributed.shards_wrapper import LocalShardsWrapper
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import (
    DMPCollectionConfig,
    DMPCollectionContext,
    EmbeddingModuleShardingPlan,
    EnumerableShardingSpec,
    ParameterSharding,
    ShardingPlan,
    ShardingStrategy,
    ShardMetadata,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)


class MockModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(10, 10)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.linear(x)


class MockSyncableEmbeddingKernel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._is_triton_tbe = True
        self.weight = nn.Parameter(torch.ones(2, 3))
        self.optimizer_state = torch.ones(2)

    def split_embedding_weights(self) -> list[torch.Tensor]:
        return [self.weight]

    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        return [{"sum": self.optimizer_state}]


class MockFlatEmbeddingKernel(MockSyncableEmbeddingKernel):
    """Like a device TBE: its per-table weights and ``sum`` states are views of
    one ``weights_dev`` and one ``momentum1_dev`` buffer."""

    def __init__(self, rows: tuple[int, ...] = (3, 5), dim: int = 4) -> None:
        super().__init__()
        self._rows = rows
        self._dim = dim
        self.weights_dev = torch.zeros(sum(rows) * dim, dtype=torch.float16)
        self.momentum1_dev = torch.zeros(sum(rows))

    def split_embedding_weights(self) -> list[torch.Tensor]:
        views, offset = [], 0
        for rows in self._rows:
            size = rows * self._dim
            views.append(self.weights_dev[offset : offset + size].view(rows, -1))
            offset += size
        return views

    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        states, offset = [], 0
        for rows in self._rows:
            states.append({"sum": self.momentum1_dev[offset : offset + rows]})
            offset += rows
        return states


class MockFlatKernelWithTableOutsideBuffer(MockFlatEmbeddingKernel):
    def split_embedding_weights(self) -> list[torch.Tensor]:
        outside = torch.zeros(2, self._dim, dtype=torch.float16)
        return super().split_embedding_weights() + [outside]


class MockFlatKernelWithStatesOutsideBuffer(MockFlatEmbeddingKernel):
    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        return [{"sum": torch.zeros(rows)} for rows in self._rows]


class MockFlatKernelWithoutSumStates(MockFlatEmbeddingKernel):
    """Like a TBE whose optimizer keeps no ``sum`` state, e.g. SGD."""

    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        return [{} for _ in self._rows]


class MockLookupContainer(nn.Module):
    def __init__(self, kernel: MockSyncableEmbeddingKernel) -> None:
        super().__init__()
        self.kernel = kernel
        self._lookups = [kernel]


class MockModuleWithRegisteredLookup(nn.Module):
    """Like ``ShardedEmbeddingBag``: its lookup is a registered submodule."""

    def __init__(self, kernel: MockSyncableEmbeddingKernel) -> None:
        super().__init__()
        self._lookup = kernel


class MockModuleWithUnregisteredLookups(nn.Module):
    """Like ``ShardedEmbeddingBagCollection``: its lookups are a plain list."""

    def __init__(self, kernel: MockSyncableEmbeddingKernel) -> None:
        super().__init__()
        self._lookups = [kernel]


class MockTower(nn.Module):
    """Like ``ShardedEmbeddingTower``: no lookups of its own, a sharded child."""

    def __init__(self, embedding: nn.Module) -> None:
        super().__init__()
        self.embedding = embedding


class MockChunkAwareLookupContainer(MockLookupContainer):
    def __init__(self, kernel: MockSyncableEmbeddingKernel) -> None:
        super().__init__(kernel)
        self.sync_weight_chunks = [torch.ones(4), torch.ones(2)]

    def get_sync_weight_tensors(self) -> list[torch.Tensor]:
        return self.sync_weight_chunks


class MockExactSgdEmbeddingKernel(MockSyncableEmbeddingKernel):
    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        return [{}]


class MockCounterOptimizerEmbeddingKernel(MockSyncableEmbeddingKernel):
    def __init__(self) -> None:
        super().__init__()
        self.second_optimizer_state = torch.ones(3)
        self.prev_iter = torch.ones(2, dtype=torch.int64)
        self.shared_iter = torch.tensor(7, dtype=torch.int64)

    def get_optimizer_state(self) -> list[dict[str, torch.Tensor]]:
        return [
            {
                "sum": self.optimizer_state,
                "prev_iter": self.prev_iter,
                "iter": self.shared_iter,
            },
            {
                "sum": self.second_optimizer_state,
                "iter": self.shared_iter,
            },
        ]


class MockManagedCollisionKernel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._table_to_tbe_and_index = {"table_0": (MagicMock(), 0)}


def _num_tensors(tensors_by_dtype: dict[torch.dtype, list[torch.Tensor]]) -> int:
    return sum(len(tensors) for tensors in tensors_by_dtype.values())


def _flat_sync_tensors(
    *kernels: MockFlatEmbeddingKernel,
) -> tuple[
    dict[torch.dtype, list[torch.Tensor]], dict[torch.dtype, list[torch.Tensor]]
]:
    """What a flat sync of ``kernels`` all-reduces: their buffers."""
    return (
        {torch.float16: [kernel.weights_dev for kernel in kernels]},
        {torch.float32: [kernel.momentum1_dev for kernel in kernels]},
    )


class TestDMPCollectionConfig(unittest.TestCase):

    def test_construction_with_required_args(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        self.assertEqual(config.module, MockModule)
        self.assertEqual(config.plan, mock_plan)
        self.assertEqual(config.sharding_group_size, 4)
        self.assertIsNone(config.node_group_size)
        self.assertFalse(config.use_inter_host_allreduce)
        self.assertEqual(config.sharding_strategy, ShardingStrategy.DEFAULT)
        self.assertFalse(config.reuse_process_groups)
        self.assertFalse(config.excluded_from_sync)

    def test_excluded_from_sync_explicit(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            excluded_from_sync=True,
        )

        self.assertTrue(config.excluded_from_sync)
        self.assertIn("excluded_from_sync=True", repr(config))

    def test_excluded_from_sync_affects_equality(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config1 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            excluded_from_sync=False,
        )
        config2 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            excluded_from_sync=True,
        )

        self.assertNotEqual(config1, config2)

    def test_excluded_from_sync_rejects_fully_sharded(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        with self.assertRaisesRegex(ValueError, "FULLY_SHARDED"):
            DMPCollectionConfig(
                module=MockModule,
                plan=mock_plan,
                sharding_group_size=4,
                sharding_strategy=ShardingStrategy.FULLY_SHARDED,
                excluded_from_sync=True,
            )

    def test_construction_with_all_args(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=8,
            node_group_size=4,
            use_inter_host_allreduce=True,
            sharding_strategy=ShardingStrategy.FULLY_SHARDED,
            reuse_process_groups=True,
        )

        self.assertEqual(config.module, MockModule)
        self.assertEqual(config.sharding_group_size, 8)
        self.assertEqual(config.node_group_size, 4)
        self.assertTrue(config.use_inter_host_allreduce)
        self.assertEqual(config.sharding_strategy, ShardingStrategy.FULLY_SHARDED)
        self.assertTrue(config.reuse_process_groups)

    def test_repr_excludes_plan(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        repr_str = repr(config)
        self.assertIn("MockModule", repr_str)
        self.assertIn("sharding_group_size=4", repr_str)
        self.assertNotIn("plan=", repr_str)

    def test_equality(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config1 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )
        config2 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        self.assertEqual(config1, config2)

    def test_inequality(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        config1 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )
        config2 = DMPCollectionConfig(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=8,  # Different sharding_group_size
        )

        self.assertNotEqual(config1, config2)


class TestDMPCollectionContext(unittest.TestCase):

    def test_inherits_from_config(self) -> None:
        self.assertTrue(issubclass(DMPCollectionContext, DMPCollectionConfig))

    def test_construction_with_none_module(self) -> None:
        """Test that module=None is allowed for default context in DMPCollection."""
        mock_plan = MagicMock(spec=ShardingPlan)

        # This is used in model_parallel.py for default context
        context = DMPCollectionContext(
            module=None,  # type: ignore[arg-type]
            plan=mock_plan,
            sharding_group_size=4,
        )

        self.assertIsNone(context.module)
        self.assertEqual(context.sharding_group_size, 4)

    def test_construction_preserves_parent_signature(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            node_group_size=2,
            use_inter_host_allreduce=True,
            sharding_strategy=ShardingStrategy.PER_MODULE,
            excluded_from_sync=True,
        )

        self.assertEqual(context.module, MockModule)
        self.assertEqual(context.sharding_group_size, 4)
        self.assertEqual(context.node_group_size, 2)
        self.assertTrue(context.use_inter_host_allreduce)
        self.assertEqual(context.sharding_strategy, ShardingStrategy.PER_MODULE)
        self.assertTrue(context.excluded_from_sync)

    def test_excluded_from_sync_default(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        self.assertFalse(context.excluded_from_sync)

    def test_runtime_fields_have_defaults(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        self.assertEqual(context.modules_to_sync, [])
        self.assertIsNone(context.sharded_module)
        self.assertIsNone(context.device_mesh)
        self.assertIsNone(context.sharding_pg)
        self.assertIsNone(context.replica_pg)
        self.assertEqual(context.weights_by_dtype, {})
        self.assertEqual(context.optimizer_tensors_by_dtype, {})

    def test_modules_to_sync_can_be_passed_to_constructor(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)
        mock_module1 = MagicMock(spec=nn.Module)
        mock_module2 = MagicMock(spec=nn.Module)
        modules_to_sync = [(mock_module1, mock_module2)]

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            modules_to_sync=modules_to_sync,
        )

        self.assertEqual(context.modules_to_sync, modules_to_sync)

    def test_sharded_module_can_be_passed_to_constructor(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)
        mock_sharded = MagicMock(spec=nn.Module)

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            sharded_module=mock_sharded,
        )

        self.assertEqual(context.sharded_module, mock_sharded)

    def test_all_runtime_fields_can_be_passed_to_constructor(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)
        mock_device_mesh = MagicMock()
        mock_sharding_pg = MagicMock()
        mock_replica_pg = MagicMock()
        mock_sharded = MagicMock(spec=nn.Module)
        modules_to_sync = [(MagicMock(spec=nn.Module), MagicMock(spec=nn.Module))]

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            modules_to_sync=modules_to_sync,
            sharded_module=mock_sharded,
            device_mesh=mock_device_mesh,
            sharding_pg=mock_sharding_pg,
            replica_pg=mock_replica_pg,
        )

        self.assertEqual(context.modules_to_sync, modules_to_sync)
        self.assertEqual(context.sharded_module, mock_sharded)
        self.assertEqual(context.device_mesh, mock_device_mesh)
        self.assertEqual(context.sharding_pg, mock_sharding_pg)
        self.assertEqual(context.replica_pg, mock_replica_pg)

    def test_runtime_fields_can_be_set_after_construction(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)
        mock_device_mesh = MagicMock()
        mock_pg = MagicMock()

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        context.device_mesh = mock_device_mesh
        context.sharding_pg = mock_pg
        context.replica_pg = mock_pg

        self.assertEqual(context.device_mesh, mock_device_mesh)
        self.assertEqual(context.sharding_pg, mock_pg)
        self.assertEqual(context.replica_pg, mock_pg)

    def test_repr_excludes_runtime_fields(self) -> None:
        mock_plan = MagicMock(spec=ShardingPlan)

        context = DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
        )

        repr_str = repr(context)
        self.assertNotIn("device_mesh=", repr_str)
        self.assertNotIn("sharding_pg=", repr_str)
        self.assertNotIn("replica_pg=", repr_str)
        self.assertNotIn("modules_to_sync=", repr_str)
        self.assertNotIn("weights_by_dtype=", repr_str)
        self.assertNotIn("optimizer_tensors_by_dtype=", repr_str)
        self.assertNotIn("sharded_module=", repr_str)


class TestDMPCollectionAllReduceHook(unittest.TestCase):
    def _dmp(self) -> DMPCollection:
        dmp = DMPCollection.__new__(DMPCollection)
        dmp._custom_all_reduce = None
        dmp._all_reduce_hook = None
        return dmp

    def test_set_hook_receives_process_group_and_tensors(self) -> None:
        dmp = self._dmp()
        process_group = MagicMock(spec=dist.ProcessGroup)
        context = MagicMock(spec=DMPCollectionContext)
        context.replica_pg = process_group
        tensors = [torch.ones(2)]
        hook = MagicMock()

        dmp.set_all_reduce_hook(hook)
        dmp._allreduce_tensors(
            context,
            {torch.float32: tensors},
            "test_all_reduce",
        )

        hook.assert_called_once_with(process_group, tensors)

    def test_set_hook_overrides_legacy_constructor_hook(self) -> None:
        dmp = self._dmp()
        legacy_hook = MagicMock()
        setter_hook = MagicMock()
        process_group = MagicMock(spec=dist.ProcessGroup)
        context = MagicMock(spec=DMPCollectionContext)
        context.replica_pg = process_group
        tensors = [torch.ones(2)]
        dmp._custom_all_reduce = legacy_hook

        dmp.set_all_reduce_hook(setter_hook)
        dmp._allreduce_tensors(
            context,
            {torch.float32: tensors},
            "test_all_reduce",
        )

        legacy_hook.assert_not_called()
        setter_hook.assert_called_once_with(process_group, tensors)


class TestDMPCollectionSyncTensors(unittest.TestCase):
    def _context(
        self,
        sharding_strategy: ShardingStrategy = ShardingStrategy.DEFAULT,
    ) -> DMPCollectionContext:
        return DMPCollectionContext(
            module=MockModule,
            plan=MagicMock(spec=ShardingPlan),
            sharding_group_size=1,
            sharding_strategy=sharding_strategy,
        )

    def _dmp_shell(self, module: nn.Module) -> DMPCollection:
        dmp = DMPCollection.__new__(DMPCollection)
        nn.Module.__init__(dmp)
        dmp._all_reduce_hook = None
        dmp._dmp_wrapped_module = module
        dmp._sync_groups = {}
        dmp._flat_sync = False
        return dmp

    def test_marked_triton_kernel_discovery_caches_sync_tensors_once(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        dmp = self._dmp_shell(MockLookupContainer(kernel))
        context = self._context()

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(len(context.modules_to_sync), 1)
        self.assertEqual(context.weights_by_dtype, {torch.float32: [kernel.weight]})
        self.assertEqual(
            context.optimizer_tensors_by_dtype,
            {torch.float32: [kernel.optimizer_state]},
        )

    def test_unmarked_structural_kernel_is_ignored(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        del kernel._is_triton_tbe
        dmp = self._dmp_shell(MockLookupContainer(kernel))
        context = self._context()

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(context.modules_to_sync, [])
        self.assertEqual(context.weights_by_dtype, {})
        self.assertEqual(context.optimizer_tensors_by_dtype, {})

    def test_fully_sharded_context_preserves_legacy_sync_tensors(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        dmp = self._dmp_shell(MockLookupContainer(kernel))
        context = self._context(ShardingStrategy.FULLY_SHARDED)

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(len(context.modules_to_sync), 1)
        self.assertEqual(context.weights_by_dtype, {torch.float32: [kernel.weight]})
        self.assertEqual(
            context.optimizer_tensors_by_dtype,
            {torch.float32: [kernel.optimizer_state]},
        )

    def test_fully_sharded_context_caches_chunk_aware_sync_tensors(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        container = MockChunkAwareLookupContainer(kernel)
        dmp = self._dmp_shell(container)
        context = self._context(ShardingStrategy.FULLY_SHARDED)

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(
            context.weights_by_dtype,
            {torch.float32: container.sync_weight_chunks},
        )
        self.assertEqual(
            context.optimizer_tensors_by_dtype,
            {torch.float32: [kernel.optimizer_state]},
        )

    def test_exact_sgd_empty_optimizer_state_is_not_cached(self) -> None:
        kernel = MockExactSgdEmbeddingKernel()
        dmp = self._dmp_shell(MockLookupContainer(kernel))
        context = self._context(ShardingStrategy.FULLY_SHARDED)

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(context.weights_by_dtype, {torch.float32: [kernel.weight]})
        self.assertEqual(context.optimizer_tensors_by_dtype, {})

    def test_non_sum_optimizer_state_is_not_cached(self) -> None:
        kernel = MockCounterOptimizerEmbeddingKernel()
        dmp = self._dmp_shell(MockLookupContainer(kernel))
        context = self._context(ShardingStrategy.FULLY_SHARDED)

        dmp._group_sharded_modules([context])
        dmp._cache_sync_tensors([context])

        self.assertEqual(
            context.optimizer_tensors_by_dtype,
            {
                torch.float32: [
                    kernel.optimizer_state,
                    kernel.second_optimizer_state,
                ]
            },
        )
        self.assertNotIn(torch.int64, context.optimizer_tensors_by_dtype)

    def test_fully_sharded_context_retains_managed_collision_tables(self) -> None:
        kernel = MockManagedCollisionKernel()
        dmp = self._dmp_shell(kernel)
        context = self._context(ShardingStrategy.FULLY_SHARDED)
        context.modules_to_sync = [(kernel, kernel)]

        with patch(
            "torchrec.distributed.model_parallel.BaseShardedManagedCollisionEmbeddingCollection",
            MockManagedCollisionKernel,
        ):
            dmp._cache_sync_tensors([context])

        self.assertEqual(context.weights_by_dtype, {})
        self.assertEqual(context.optimizer_tensors_by_dtype, {})
        self.assertEqual(context.hash_zch_modules, [(kernel, "table_0")])

    def test_excluded_context_rejects_managed_collision_tables(self) -> None:
        kernel = MockManagedCollisionKernel()
        dmp = self._dmp_shell(kernel)
        context = self._context()
        context.excluded_from_sync = True
        context.modules_to_sync = [(kernel, kernel)]

        with patch(
            "torchrec.distributed.model_parallel.BaseShardedManagedCollisionEmbeddingCollection",
            MockManagedCollisionKernel,
        ):
            with self.assertRaisesRegex(ValueError, "managed-collision"):
                dmp._cache_sync_tensors([context])

    def test_sync_skips_default_allreduce_for_single_replica(self) -> None:
        dmp = self._dmp_shell(MockModule())
        dmp._custom_all_reduce = None
        dmp._allreduce_tensors = MagicMock()
        context = self._context()
        kernel = MockSyncableEmbeddingKernel()
        context.modules_to_sync = [(kernel, kernel)]
        context.replica_pg = MagicMock()
        context.replica_pg.size.return_value = 1

        dmp._sync(context)

        dmp._allreduce_tensors.assert_not_called()

    def test_sync_skips_default_allreduce_for_empty_modules(self) -> None:
        dmp = self._dmp_shell(MockModule())
        dmp._custom_all_reduce = None
        dmp._restore_stashed_sync_tensors = MagicMock()
        dmp._allreduce_tensors = MagicMock()
        context = self._context()
        context.replica_pg = MagicMock()
        context.replica_pg.size.return_value = 1

        dmp._sync(context)

        dmp._restore_stashed_sync_tensors.assert_not_called()
        dmp._allreduce_tensors.assert_not_called()

    def test_sync_selects_the_tensors_of_a_group_or_of_the_rest(self) -> None:
        dmp = self._dmp_shell(MockModule())
        dmp._custom_all_reduce = None
        dmp._restore_stashed_sync_tensors = MagicMock()
        dmp._allreduce_tensors = MagicMock()
        context = self._context()
        module = MockModule()
        context.modules_to_sync = [(module, module)]
        context.replica_pg = MagicMock()
        context.replica_pg.size.return_value = 2
        everything = {torch.float32: [torch.ones(1)]}
        weights = {torch.float16: [torch.ones(2)]}
        states = {torch.float32: [torch.ones(3)]}
        rest = {torch.float32: [torch.ones(4)]}
        context.weights_by_dtype = everything
        context.sync_group_tensors = {"g": (weights, states)}
        context.sync_tensors_outside_group = {"g": (rest, {})}

        dmp._sync(context, group="g")
        dmp._sync(context, group="other")
        dmp._sync(context, exclude_group="g")
        dmp._sync(context, exclude_group="other")
        dmp._sync(context)

        self.assertEqual(
            [(c.args[1], c.args[2]) for c in dmp._allreduce_tensors.call_args_list],
            [
                (weights, "## 2d_weight_sync g ##"),
                (states, "## 2d_optimizer_sync g ##"),
                (rest, "## 2d_weight_sync without g ##"),
                (everything, "## 2d_weight_sync without other ##"),
                (everything, "## 2d_weight_sync ##"),
            ],
        )
        self.assertEqual(
            [c.args for c in dmp._restore_stashed_sync_tensors.call_args_list],
            [
                (context, True, "g", None),
                (context, True, None, "g"),
                (context, True, None, "other"),
                (context, True, None, None),
            ],
        )

    def test_sync_rejects_unknown_groups_and_both_selectors(self) -> None:
        dmp = self._dmp_shell(MockModule())
        dmp._sync_groups = {"g": set()}

        with self.assertRaisesRegex(ValueError, "Unknown sync group"):
            dmp.sync(group="other")
        with self.assertRaisesRegex(ValueError, "Unknown sync group"):
            dmp.sync(exclude_group="other")
        with self.assertRaisesRegex(ValueError, "not both"):
            dmp.sync(group="g", exclude_group="g")

    def test_only_a_group_sync_skips_the_managed_collision_modules(self) -> None:
        dmp = self._dmp_shell(MockModule())
        context = self._context()
        context.hash_zch_modules = [(MockManagedCollisionKernel(), "table_0")]
        dmp._ctxs = [context]
        dmp._sync_groups = {"g": set()}
        dmp._sync = MagicMock()
        dmp._sync_mcc_modules = MagicMock()

        dmp.sync(group="g")

        dmp._sync_mcc_modules.assert_not_called()
        dmp._sync.assert_called_once_with(context, True, "g", None)

        dmp.sync(exclude_group="g")
        dmp.sync()

        self.assertEqual(
            [c.args for c in dmp._sync_mcc_modules.call_args_list],
            [(context, True), (context, True)],
        )

    def test_sync_group_holds_only_the_kernels_inside_the_selected_modules(
        self,
    ) -> None:
        selected_kernel = MockSyncableEmbeddingKernel()
        sibling_kernel = MockSyncableEmbeddingKernel()
        selected = MockLookupContainer(selected_kernel)
        sibling = MockModuleWithRegisteredLookup(sibling_kernel)
        root = nn.Module()
        root.selected = selected
        root.sibling = sibling
        dmp = self._dmp_shell(root)
        context = self._context()
        context.modules_to_sync = [
            (selected_kernel, selected),
            (sibling_kernel, sibling),
        ]
        dmp._ctxs = [context]
        dmp._cache_sync_tensors([context])

        self.assertEqual(dmp.set_sync_groups({"g": MockLookupContainer}), {"g": 1})

        group_weights, _ = context.sync_group_tensors["g"]
        rest_weights, _ = context.sync_tensors_outside_group["g"]
        self.assertEqual(
            [t is selected_kernel.weight for t in group_weights[torch.float32]],
            [True],
        )
        self.assertEqual(
            [t is sibling_kernel.weight for t in rest_weights[torch.float32]],
            [True],
        )
        self.assertEqual(len(context.weights_by_dtype[torch.float32]), 2)

    def test_sync_group_reaches_the_lookups_of_nested_sharded_modules(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        nested = MockModuleWithUnregisteredLookups(kernel)
        root = nn.Module()
        root.tower = MockTower(nested)
        dmp = self._dmp_shell(root)
        context = self._context()
        context.modules_to_sync = [(kernel, nested)]
        dmp._ctxs = [context]
        dmp._cache_sync_tensors([context])

        self.assertEqual(dmp.set_sync_groups({"g": MockTower}), {"g": 1})

        group_weights, _ = context.sync_group_tensors["g"]
        self.assertEqual(
            [t is kernel.weight for t in group_weights[torch.float32]], [True]
        )

    def test_overlapping_sync_groups_raise_before_changing_anything(self) -> None:
        kernel = MockSyncableEmbeddingKernel()
        chunked = MockChunkAwareLookupContainer(kernel)
        root = nn.Module()
        root.chunked = chunked
        dmp = self._dmp_shell(root)
        context = self._context()
        context.modules_to_sync = [(kernel, chunked)]
        dmp._ctxs = [context]

        # A type and its subclass both select the subclass instance's kernel.
        with self.assertRaisesRegex(ValueError, "share embedding kernels"):
            dmp.set_sync_groups(
                {"a": MockLookupContainer, "b": MockChunkAwareLookupContainer}
            )

        self.assertEqual(context.sync_group_tensors, {})
        self.assertEqual(context.sync_tensors_outside_group, {})
        self.assertEqual(dmp._sync_groups, {})

    def test_flat_sync_tensors_are_the_device_buffers_of_each_kernel(self) -> None:
        kernel = MockFlatEmbeddingKernel()
        without_states = MockFlatKernelWithoutSumStates()

        weights, states = _sync_tensors_by_dtype(
            [(kernel, kernel), (without_states, without_states)], flat=True
        )

        self.assertEqual(
            weights, {torch.float16: [kernel.weights_dev, without_states.weights_dev]}
        )
        self.assertEqual(states, {torch.float32: [kernel.momentum1_dev]})

    def test_flat_sync_keeps_per_table_tensors_its_buffers_do_not_hold(self) -> None:
        empty_momentum = MockFlatEmbeddingKernel()
        empty_momentum.momentum1_dev = torch.zeros(0)
        larger_weights_dev = MockFlatEmbeddingKernel()
        larger_weights_dev.weights_dev = torch.zeros(
            larger_weights_dev.weights_dev.numel() + 4, dtype=torch.float16
        )
        larger_momentum1_dev = MockFlatEmbeddingKernel()
        larger_momentum1_dev.momentum1_dev = torch.zeros(
            larger_momentum1_dev.momentum1_dev.numel() + 1
        )
        for case, kernel in (
            ("table outside weights_dev", MockFlatKernelWithTableOutsideBuffer()),
            ("states outside momentum1_dev", MockFlatKernelWithStatesOutsideBuffer()),
            ("weights_dev larger than its tables", larger_weights_dev),
            ("momentum1_dev larger than its states", larger_momentum1_dev),
            ("empty momentum1_dev", empty_momentum),
            ("no weights_dev", MockSyncableEmbeddingKernel()),
        ):
            with self.subTest(case):
                weights, states = _sync_tensors_by_dtype([(kernel, kernel)], flat=True)

                self.assertEqual(
                    (_num_tensors(weights), _num_tensors(states)),
                    (
                        len(kernel.split_embedding_weights()),
                        len(kernel.get_optimizer_state()),
                    ),
                )

    def test_flat_sync_keeps_the_weights_a_parent_picks(self) -> None:
        kernel = MockFlatEmbeddingKernel()
        container = MockChunkAwareLookupContainer(kernel)

        weights, _ = _sync_tensors_by_dtype([(kernel, container)], flat=True)

        self.assertEqual(weights, {torch.float32: container.sync_weight_chunks})

    def test_flat_sync_and_sync_groups_build_every_sync_in_either_order(
        self,
    ) -> None:
        for flat_first in (True, False):
            with self.subTest(flat_first=flat_first):
                grouped = MockFlatEmbeddingKernel()
                kept = MockFlatEmbeddingKernel()
                root = nn.Module()
                root.selected = MockLookupContainer(grouped)
                root.sibling = MockModuleWithRegisteredLookup(kept)
                dmp = self._dmp_shell(root)
                context = self._context()
                dmp._ctxs = [context]
                dmp._group_sharded_modules([context])
                dmp._cache_sync_tensors([context])

                if flat_first:
                    self.assertEqual(dmp.set_flat_sync(True), 2)
                    self.assertEqual(
                        dmp.set_sync_groups({"g": MockLookupContainer}), {"g": 1}
                    )
                else:
                    self.assertEqual(
                        dmp.set_sync_groups({"g": MockLookupContainer}), {"g": 2}
                    )
                    self.assertEqual(dmp.set_flat_sync(True), 2)

                self.assertEqual(
                    (context.weights_by_dtype, context.optimizer_tensors_by_dtype),
                    _flat_sync_tensors(grouped, kept),
                )
                self.assertEqual(
                    context.sync_group_tensors, {"g": _flat_sync_tensors(grouped)}
                )
                self.assertEqual(
                    context.sync_tensors_outside_group, {"g": _flat_sync_tensors(kept)}
                )

                # Turning flat sync off keeps the group, and clearing the groups
                # keeps flat sync.
                self.assertEqual(dmp.set_flat_sync(False), 4)
                self.assertEqual(dmp._num_sync_weight_tensors("g"), 2)
                dmp.set_flat_sync(True)
                self.assertEqual(dmp.set_sync_groups({}), {})
                self.assertEqual(context.sync_group_tensors, {})
                self.assertEqual(
                    (context.weights_by_dtype, context.optimizer_tensors_by_dtype),
                    _flat_sync_tensors(grouped, kept),
                )

    def test_sync_keeps_default_allreduce_for_non_triton_module(self) -> None:
        dmp = self._dmp_shell(MockModule())
        dmp._custom_all_reduce = None
        dmp._restore_stashed_sync_tensors = MagicMock()
        dmp._allreduce_tensors = MagicMock()
        context = self._context()
        module = MockModule()
        context.modules_to_sync = [(module, module)]
        context.replica_pg = MagicMock()
        context.replica_pg.size.return_value = 1

        dmp._sync(context)

        dmp._allreduce_tensors.assert_called_once()


class TestShardingStrategy(unittest.TestCase):

    def test_strategy_values(self) -> None:
        self.assertEqual(ShardingStrategy.DEFAULT.value, "default")
        self.assertEqual(ShardingStrategy.PER_MODULE.value, "per_module")
        self.assertEqual(ShardingStrategy.FULLY_SHARDED.value, "fully_sharded")


class TestEnsureReduceScatterComplete(unittest.TestCase):
    """Tests for the ensure_reduce_scatter_complete() method."""

    def test_ensure_reduce_scatter_complete_with_no_awaitable(self) -> None:
        """Test that ensure_reduce_scatter_complete is a no-op when _rs_awaitable is None."""
        mock_module = MagicMock()
        mock_module._rs_awaitable = None

        if mock_module._rs_awaitable is not None:
            mock_module._rs_awaitable.wait()
            mock_module._rs_awaitable = None

        self.assertIsNone(mock_module._rs_awaitable)

    def test_ensure_reduce_scatter_complete_with_awaitable(self) -> None:
        """Test that ensure_reduce_scatter_complete waits and clears the awaitable."""
        mock_awaitable = MagicMock()
        mock_module = MagicMock()
        mock_module._rs_awaitable = mock_awaitable

        if mock_module._rs_awaitable is not None:
            mock_module._rs_awaitable.wait()
            mock_module._rs_awaitable = None

        mock_awaitable.wait.assert_called_once()
        self.assertIsNone(mock_module._rs_awaitable)

    def test_dmp_collection_ensure_reduce_scatter_complete_iterates_modules(
        self,
    ) -> None:
        mock_child1 = MagicMock()
        mock_child1.ensure_reduce_scatter_complete = MagicMock()

        mock_child2 = MagicMock()
        mock_child2.ensure_reduce_scatter_complete = MagicMock()

        mock_child3 = MagicMock(spec=["forward"])

        mock_dmp = MagicMock()
        mock_dmp.modules = MagicMock(
            return_value=[mock_dmp, mock_child1, mock_child2, mock_child3]
        )

        for module in mock_dmp.modules():
            if (
                hasattr(module, "ensure_reduce_scatter_complete")
                and module is not mock_dmp
            ):
                module.ensure_reduce_scatter_complete()

        mock_child1.ensure_reduce_scatter_complete.assert_called_once()
        mock_child2.ensure_reduce_scatter_complete.assert_called_once()

    def test_ensure_reduce_scatter_complete_is_idempotent(self) -> None:
        """Test that calling ensure_reduce_scatter_complete multiple times is safe."""
        mock_awaitable = MagicMock()
        mock_module = MagicMock()
        mock_module._rs_awaitable = mock_awaitable

        if mock_module._rs_awaitable is not None:
            mock_module._rs_awaitable.wait()
            mock_module._rs_awaitable = None

        mock_awaitable.wait.assert_called_once()

        if mock_module._rs_awaitable is not None:
            mock_module._rs_awaitable.wait()
            mock_module._rs_awaitable = None

        mock_awaitable.wait.assert_called_once()


def _sharding_plan(device_str: str) -> ShardingPlan:
    return ShardingPlan(
        {
            "ebc": EmbeddingModuleShardingPlan(
                {
                    "table_0": ParameterSharding(
                        sharding_type="column_wise",
                        compute_kernel="dense",
                        ranks=[0, 1],
                        sharding_spec=EnumerableShardingSpec(
                            shards=[
                                ShardMetadata(
                                    shard_offsets=[0, 0],
                                    shard_sizes=[64, 32],
                                    placement=f"rank:0/{device_str}",
                                ),
                                ShardMetadata(
                                    shard_offsets=[0, 32],
                                    shard_sizes=[64, 32],
                                    placement=f"rank:1/{device_str}",
                                ),
                            ]
                        ),
                    )
                }
            )
        }
    )


class TestDMPCollectionRemapPlacement(unittest.TestCase):
    """Device index in the placements `_remap_sharding_plan` rewrites."""

    def _dmp(self, device: torch.device) -> DMPCollection:
        dmp = DMPCollection.__new__(DMPCollection)
        dmp._device = device
        return dmp

    def _remap(self, device_str: str) -> ShardingPlan:
        # rank 1 with step 2 puts group_start at 1, so both shards remap onto odd
        # global ranks, where `rank % local_size` is 1 rather than 0.
        plan = _sharding_plan(device_str)
        with patch(
            "torchrec.distributed.model_parallel.get_local_size", return_value=2
        ):
            self._dmp(torch.device(device_str))._remap_sharding_plan(
                plan=plan, rank=1, step=2, sharding_group_size=2
            )
        return plan

    def _table(self, plan: ShardingPlan) -> ParameterSharding:
        return cast(EmbeddingModuleShardingPlan, plan.plan["ebc"])["table_0"]

    def _placements(self, plan: ShardingPlan) -> list[_remote_device]:
        spec = self._table(plan).sharding_spec
        assert isinstance(spec, EnumerableShardingSpec)
        placements = []
        for shard in spec.shards:
            assert shard.placement is not None
            placements.append(shard.placement)
        return placements

    def _devices(self, plan: ShardingPlan) -> list[torch.device]:
        return [p.device() for p in self._placements(plan)]

    def _ranks(self, plan: ShardingPlan) -> list[int | None]:
        return [p.rank() for p in self._placements(plan)]

    def test_cpu_placement_carries_no_device_index(self) -> None:
        plan = self._remap("cpu")

        # Shard.__post_init__ compares placement.device() against the local
        # tensor's device with `!=`, and torch.device("cpu:0") is not equal to
        # torch.device("cpu"), so any index here fails every shard built from
        # this plan at ShardedTensor construction.
        self.assertEqual(
            self._devices(plan), [torch.device("cpu"), torch.device("cpu")]
        )
        self.assertEqual(self._ranks(plan), [1, 3])

    def test_accelerator_placements_keep_their_device_index(self) -> None:
        for device_str in ("cuda", "mtia"):
            with self.subTest(device=device_str):
                plan = self._remap(device_str)

                self.assertEqual(
                    self._devices(plan),
                    [torch.device(device_str, 1), torch.device(device_str, 1)],
                )
                self.assertEqual(self._ranks(plan), [1, 3])

    def test_ranks_are_remapped_regardless_of_device(self) -> None:
        for device_str in ("cpu", "cuda"):
            with self.subTest(device=device_str):
                plan = self._remap(device_str)
                self.assertEqual(self._table(plan).ranks, [1, 3])


class TestDMPCollectionDeviceCheck(unittest.TestCase):
    """The device check at the top of `DMPCollection.__init__`."""

    def test_rejects_a_device_other_than_cuda_mtia_or_cpu(self) -> None:
        # The check runs before the constructor uses the process group, so a
        # mock group is enough: a constructor that accepted the device would
        # fail on the mock with a different error.
        with self.assertRaisesRegex(
            AssertionError, "only supports CUDA, MTIA or CPU, got meta"
        ):
            DMPCollection(
                module=MockModule(),
                device=torch.device("meta"),
                plan=ShardingPlan({}),
                world_size=2,
                sharding_group_size=1,
                global_pg=MagicMock(spec=dist.ProcessGroup),
            )


def _test_cpu_construction(
    rank: int,
    world_size: int,
    sharding_group_size: int,
) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        # Not ctx.device: it resolves to CUDA whenever the host has GPUs, which is
        # precisely the CPU-job-on-a-GPU-host case that must keep working.
        dmp = DMPCollection(
            module=MockModule(),
            device=torch.device("cpu"),
            plan=ShardingPlan({}),
            world_size=world_size,
            sharding_group_size=sharding_group_size,
            global_pg=ctx.pg,
            init_parameters=False,
            init_data_parallel=False,
        )

        mesh = dmp.device_mesh
        assert mesh.device_type == "cpu", f"expected a cpu mesh, got {mesh.device_type}"
        expected_shape = (world_size // sharding_group_size, sharding_group_size)
        assert (
            tuple(mesh.mesh.shape) == expected_shape
        ), f"expected mesh {expected_shape}, got {tuple(mesh.mesh.shape)}"


class _TableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="table_0",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f0"],
                )
            ],
            device=torch.device("meta"),
        )


def _test_cpu_sharded_table_sync(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        model = _TableModel()
        # A plan for a one-rank sharding group; DMPCollection remaps it onto
        # each replica's rank.
        plan = ShardingPlan(
            {
                "ebc": construct_module_sharding_plan(
                    model.ebc,
                    {
                        "table_0": table_wise(
                            rank=0, compute_kernel=EmbeddingComputeKernel.FUSED.value
                        )
                    },
                    local_size=1,
                    world_size=1,
                    device_type="cpu",
                )
            }
        )
        dmp = DMPCollection(
            module=model,
            device=torch.device("cpu"),
            plan=plan,
            world_size=world_size,
            sharding_group_size=1,
            global_pg=ctx.pg,
            init_data_parallel=False,
        )

        weight = dmp.state_dict()["ebc.embedding_bags.table_0.weight"]
        assert isinstance(weight, DTensor), f"got {type(weight)}"
        local = weight.to_local()
        assert isinstance(local, LocalShardsWrapper), f"got {type(local)}"
        shard = local.local_shards()[0]
        assert shard.device == torch.device("cpu"), f"got {shard.device}"

        # Each replica holds a full copy of the table, and sync() averages the
        # copies over the replica group.
        shard.fill_(float(rank))
        dmp.sync()
        expected = sum(range(world_size)) / world_size
        assert torch.all(shard == expected), f"expected {expected}, got {shard}"


class TestDMPCollectionCPUConstruction(MultiProcessTestBase):
    """DMPCollection must build and sync on a CPU topology, not just CUDA and MTIA."""

    def test_cpu_two_replicas(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_construction,
            world_size=2,
            sharding_group_size=1,
        )

    def test_cpu_single_replica(self) -> None:
        # num_parallel_worlds=1 in APF, so sharding_group_size == world_size and the
        # replica dimension collapses to 1. This is the shape Ads CPU transfer
        # learning runs, and the rank remap degenerates to identity.
        self._run_multi_process_test(
            callable=_test_cpu_construction,
            world_size=2,
            sharding_group_size=2,
        )

    def test_cpu_sharded_table_syncs_across_replicas(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_sharded_table_sync,
            world_size=2,
        )


class _MixedTableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="ebc_table_0",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f0"],
                )
            ],
            device=torch.device("meta"),
        )
        self.ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="ec_table_0",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=["f1"],
                )
            ],
            device=torch.device("meta"),
        )


def _test_cpu_sync_groups(rank: int, world_size: int, with_hook: bool) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        model = _MixedTableModel()
        plan = ShardingPlan(
            {
                name: construct_module_sharding_plan(
                    module,
                    {
                        table: table_wise(
                            rank=0, compute_kernel=EmbeddingComputeKernel.FUSED.value
                        )
                    },
                    local_size=1,
                    world_size=1,
                    device_type="cpu",
                )
                for name, module, table in (
                    ("ebc", model.ebc, "ebc_table_0"),
                    ("ec", model.ec, "ec_table_0"),
                )
            }
        )
        # One-rank sharding group: every rank holds a full replica of both tables.
        dmp = DMPCollection(
            module=model,
            device=torch.device("cpu"),
            plan=plan,
            world_size=world_size,
            sharding_group_size=1,
            global_pg=ctx.pg,
            init_data_parallel=False,
        )
        hooked: list[torch.Tensor] = []
        if with_hook:

            def _hook(pg: dist.ProcessGroup, tensors: list[torch.Tensor]) -> None:
                hooked.extend(tensors)
                opts = dist.AllreduceCoalescedOptions()
                opts.reduceOp = dist.ReduceOp.AVG
                pg.allreduce_coalesced(tensors, opts=opts).wait()

            dmp.set_all_reduce_hook(_hook)

        state = dmp.state_dict()
        ebc_shard = (
            state["ebc.embedding_bags.ebc_table_0.weight"].to_local().local_shards()[0]
        )
        ec_shard = state["ec.embeddings.ec_table_0.weight"].to_local().local_shards()[0]
        sharded_ec_type = type(cast(nn.Module, dmp.module).get_submodule("ec"))
        assert dmp.set_sync_groups({"ec": sharded_ec_type}) == {"ec": 1}
        expected = sum(range(world_size)) / world_size

        ebc_shard.fill_(float(rank))
        ec_shard.fill_(float(rank))
        dmp.sync(exclude_group="ec")
        assert torch.all(ebc_shard == expected), f"ebc: {ebc_shard}"
        assert torch.all(ec_shard == rank), f"ec synced without it: {ec_shard}"
        assert all(t.data_ptr() != ec_shard.data_ptr() for t in hooked)

        dmp.sync(group="ec")
        assert torch.all(ec_shard == expected), f"ec: {ec_shard}"
        if with_hook:
            assert any(t.data_ptr() == ec_shard.data_ptr() for t in hooked)

        # sync() with no group argument still syncs every table.
        ebc_shard.fill_(float(rank))
        ec_shard.fill_(float(rank))
        dmp.sync()
        assert torch.all(ebc_shard == expected), f"ebc after sync(): {ebc_shard}"
        assert torch.all(ec_shard == expected), f"ec after sync(): {ec_shard}"

        assert dmp.set_sync_groups({}) == {}
        try:
            dmp.sync(group="ec")
            raise AssertionError("sync() of a removed group did not raise")
        except ValueError:
            pass


class TestDMPCollectionSyncGroups(MultiProcessTestBase):
    def test_sync_of_a_group_of_the_rest_and_of_everything(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_sync_groups, world_size=2, with_hook=False
        )

    def test_group_sync_goes_through_the_all_reduce_hook(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_sync_groups, world_size=2, with_hook=True
        )


def _test_cpu_pg_reuse(
    rank: int,
    world_size: int,
    default_sharding_group_size: int,
    submodule_sharding_group_size: int,
    default_inter_host: bool,
    submodule_inter_host: bool,
    default_override_kind: str,
    submodule_override_kind: str,
    expect_pg_reuse: bool,
    reuse_process_groups: bool = True,
    verify_sync: bool = False,
) -> None:
    def _make_override(kind: str) -> tuple[BackendConfig, ...] | None:
        if kind == "none":
            return None
        if kind == "gloo_str":
            return (("gloo", None), ("gloo", None))
        if kind == "gloo_options":
            return (("gloo", C10dBackend.Options("gloo")), ("gloo", None))
        raise ValueError(f"Unknown override kind: {kind}")

    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        model = _MixedTableModel()
        ebc_plan = ShardingPlan(
            {
                "ebc": construct_module_sharding_plan(
                    model.ebc,
                    {
                        "ebc_table_0": table_wise(
                            rank=0, compute_kernel=EmbeddingComputeKernel.FUSED.value
                        )
                    },
                    local_size=default_sharding_group_size,
                    world_size=default_sharding_group_size,
                    device_type="cpu",
                )
            }
        )
        ec_plan = ShardingPlan(
            {
                "ec": construct_module_sharding_plan(
                    model.ec,
                    {
                        "ec_table_0": table_wise(
                            rank=0, compute_kernel=EmbeddingComputeKernel.FUSED.value
                        )
                    },
                    local_size=submodule_sharding_group_size,
                    world_size=submodule_sharding_group_size,
                    device_type="cpu",
                )
            }
        )
        sub_cfg = DMPCollectionConfig(
            module=EmbeddingCollection,
            plan=ec_plan,
            sharding_group_size=submodule_sharding_group_size,
            use_inter_host_allreduce=submodule_inter_host,
            sharding_strategy=ShardingStrategy.DEFAULT,
            device_mesh_backend_override=_make_override(submodule_override_kind),
            reuse_process_groups=reuse_process_groups,
        )
        dmp = DMPCollection(
            module=model,
            device=torch.device("cpu"),
            plan=ebc_plan,
            world_size=world_size,
            sharding_group_size=default_sharding_group_size,
            global_pg=ctx.pg,
            use_inter_host_allreduce=default_inter_host,
            submodule_configs=[sub_cfg],
            device_mesh_backend_override=_make_override(default_override_kind),
            init_data_parallel=False,
        )

        default_ctx = dmp._default_ctx
        sub_ctx = dmp._submodule_ctxs[0]

        if expect_pg_reuse:
            assert sub_ctx.sharding_pg is default_ctx.sharding_pg
            assert sub_ctx.replica_pg is default_ctx.replica_pg
            assert sub_ctx.device_mesh is default_ctx.device_mesh
        else:
            assert sub_ctx.sharding_pg is not default_ctx.sharding_pg
            assert sub_ctx.replica_pg is not default_ctx.replica_pg
            assert sub_ctx.device_mesh is not default_ctx.device_mesh

        if verify_sync:
            state = dmp.state_dict()
            mesh = default_ctx.device_mesh.mesh
            replica_col = torch.where(mesh == rank)[1][0]
            replica_ranks = mesh[:, replica_col].tolist()
            expected = sum(float(r + 1) for r in replica_ranks) / len(replica_ranks)
            for key in (
                "ebc.embedding_bags.ebc_table_0.weight",
                "ec.embeddings.ec_table_0.weight",
            ):
                local_shards = state[key].to_local().local_shards()
                for shard in local_shards:
                    shard.fill_(float(rank + 1))
            dmp.sync()
            for key in (
                "ebc.embedding_bags.ebc_table_0.weight",
                "ec.embeddings.ec_table_0.weight",
            ):
                for shard in state[key].to_local().local_shards():
                    assert torch.allclose(
                        shard, torch.full_like(shard, expected)
                    ), f"{key} rank {rank}: expected {expected}, got {shard}"


class TestDMPCollectionProcessGroupReuse(MultiProcessTestBase):
    """Tests opt-in process-group reuse across DMPCollection contexts with matching
    topology and backend overrides."""

    WORLD_SIZE = 4

    def test_distinct_pg_by_default_when_reuse_not_opted_in(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=2,
            default_inter_host=False,
            submodule_inter_host=False,
            default_override_kind="none",
            submodule_override_kind="none",
            expect_pg_reuse=False,
            reuse_process_groups=False,
        )

    def test_reuses_pg_and_syncs_when_topology_matches(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=2,
            default_inter_host=False,
            submodule_inter_host=False,
            default_override_kind="none",
            submodule_override_kind="none",
            expect_pg_reuse=True,
            verify_sync=True,
        )

    def test_reuses_pg_when_backend_override_matches(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=2,
            default_inter_host=False,
            submodule_inter_host=False,
            default_override_kind="gloo_str",
            submodule_override_kind="gloo_str",
            expect_pg_reuse=True,
        )

    def test_distinct_pg_when_sharding_group_size_differs(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=4,
            default_inter_host=False,
            submodule_inter_host=False,
            default_override_kind="none",
            submodule_override_kind="none",
            expect_pg_reuse=False,
        )

    def test_distinct_pg_when_inter_host_allreduce_differs(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=2,
            default_inter_host=False,
            submodule_inter_host=True,
            default_override_kind="none",
            submodule_override_kind="none",
            expect_pg_reuse=False,
        )

    def test_distinct_pg_when_backend_override_differs(self) -> None:
        self._run_multi_process_test(
            callable=_test_cpu_pg_reuse,
            world_size=self.WORLD_SIZE,
            default_sharding_group_size=2,
            submodule_sharding_group_size=2,
            default_inter_host=False,
            submodule_inter_host=False,
            default_override_kind="none",
            submodule_override_kind="gloo_options",
            expect_pg_reuse=False,
        )


class TestDMPCollectionSyncExclusion(unittest.TestCase):
    """Tests that DMPCollection.sync() skips contexts flagged excluded_from_sync."""

    def _make_ctx(self, excluded_from_sync: bool) -> DMPCollectionContext:
        mock_plan = MagicMock(spec=ShardingPlan)
        return DMPCollectionContext(
            module=MockModule,
            plan=mock_plan,
            sharding_group_size=4,
            excluded_from_sync=excluded_from_sync,
        )

    def _run_sync(
        self, ctxs: "list[DMPCollectionContext]"
    ) -> "list[DMPCollectionContext]":
        from torchrec.distributed.model_parallel import DMPCollection

        stub = MagicMock()
        stub._ctxs = ctxs
        synced: "list[DMPCollectionContext]" = []
        stub._sync = lambda ctx, include_optimizer_state=True, group=None, exclude_group=None: synced.append(
            ctx
        )
        stub._sync_mcc_modules = MagicMock()
        DMPCollection.sync(stub)
        return synced

    def test_cache_sync_tensors_skips_excluded_ctx(self) -> None:
        from torchrec.distributed.model_parallel import DMPCollection

        default_ctx = self._make_ctx(excluded_from_sync=False)
        excluded_ctx = self._make_ctx(excluded_from_sync=True)
        default_weights = default_ctx.weights_by_dtype
        excluded_weights = excluded_ctx.weights_by_dtype

        DMPCollection._cache_sync_tensors(MagicMock(), [default_ctx, excluded_ctx])

        self.assertIsNot(default_ctx.weights_by_dtype, default_weights)
        self.assertIs(excluded_ctx.weights_by_dtype, excluded_weights)

    def test_excluded_ctx_skipped_others_synced(self) -> None:
        default_ctx = self._make_ctx(excluded_from_sync=False)
        excluded_ctx = self._make_ctx(excluded_from_sync=True)

        synced = self._run_sync([default_ctx, excluded_ctx])

        self.assertEqual(synced, [default_ctx])

    def test_all_synced_when_none_excluded(self) -> None:
        ctx1 = self._make_ctx(excluded_from_sync=False)
        ctx2 = self._make_ctx(excluded_from_sync=False)

        synced = self._run_sync([ctx1, ctx2])

        self.assertEqual(synced, [ctx1, ctx2])


if __name__ == "__main__":
    unittest.main()
