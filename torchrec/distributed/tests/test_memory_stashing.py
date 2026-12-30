#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import ast
import inspect
import json
import math
import os
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock, patch

import hypothesis.strategies as st
import torch
from hypothesis import given, settings
from torch import distributed as dist, nn
from torch.distributed._shard.sharded_tensor import init_from_local_shards, Shard
from torch.distributed._tensor import DeviceMesh, distribute_tensor, DTensor, Replicate
from torchrec.distributed import memory_stashing
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.logging_utils import OptimizationTechnique
from torchrec.distributed.memory_stashing import (
    _collect_cuda_tensors_from_value,
    _DEFAULT_CHUNK_SIZE_BYTES,
    _partition_tensors_into_slices,
    _select_optimizer_stash_tensors,
    chunked_copy_,
    MemoryStashingManager,
)
from torchrec.distributed.model_parallel import DMPCollection
from torchrec.modules.embedding_configs import DataType, EmbeddingBagConfig, PoolingType
from torchrec.modules.embedding_modules import EmbeddingBagCollection


class TestOptimizerStashBudget(unittest.TestCase):
    def test_packs_largest_whole_storages_within_budget(self) -> None:
        mib = 1 << 20
        small = torch.empty(2 * mib, dtype=torch.uint8)
        large = torch.empty(3 * mib, dtype=torch.uint8)
        oversize = torch.empty(6 * mib, dtype=torch.uint8)
        tied = torch.empty(3 * mib, dtype=torch.uint8)
        candidates = [small, oversize, large, tied]
        selected = _select_optimizer_stash_tensors(candidates, 5 * mib)
        self.assertEqual([id(t) for t in selected], [id(large), id(small)])
        self.assertEqual(_select_optimizer_stash_tensors(candidates, 0), [])

    def test_budget_skips_unsafe_layouts(self) -> None:
        external = torch.frombuffer(bytearray(64), dtype=torch.uint8)
        transposed = torch.empty(4, 4).t()
        conjugate = torch.empty(8, dtype=torch.complex64).conj()
        grad = torch.empty(16, requires_grad=True)
        with torch.inference_mode():
            inference = torch.empty(16)
        self.assertEqual(
            _select_optimizer_stash_tensors(
                [external, transposed, conjugate, grad, inference], 320
            ),
            [],
        )

    def test_budget_skips_repeated_storage(self) -> None:
        shared = torch.empty(4, 4)
        other = torch.empty_like(shared)
        for alias in (shared, shared.view(-1), shared.t()):
            with self.subTest(stride=alias.stride()):
                selected = _select_optimizer_stash_tensors(
                    [shared, alias, other], 2 * shared.nbytes
                )
                self.assertEqual([id(t) for t in selected], [id(other)])

    def test_skips_tensors_smaller_than_their_storage(self) -> None:
        mib = 1 << 20
        whole = torch.empty(3 * mib, dtype=torch.uint8)
        halves = torch.empty(4 * mib, dtype=torch.uint8).chunk(2)
        # Only one half fits; taking it would free the other without a copy.
        selected = _select_optimizer_stash_tensors([*halves, whole], 3 * mib)
        self.assertEqual([id(t) for t in selected], [id(whole)])
        self.assertEqual(_select_optimizer_stash_tensors(halves, 3 * mib), [])


class TestStashTensors(unittest.TestCase):
    """Tests for MemoryStashingManager._stash_tensors."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def test_budget_below_minimum_and_sub_mib_override(self) -> None:
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        small = torch.randn(128, device=self.device)
        original = small.clone()
        empty = torch.empty(0, device=self.device)
        optimizer.state[param].update(small=small, empty=empty)
        budget = small.nbytes
        for minimum in (None, budget + 1, budget, 0):
            with self.subTest(minimum=minimum):
                if minimum is None:
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer, num_slices=2, max_stash_bytes=budget
                    )
                else:
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer,
                        num_slices=2,
                        min_stash_tensor_bytes=minimum,
                        max_stash_bytes=budget,
                    )
                self.assertEqual(small.is_cpu, minimum in (budget, 0))
                self.assertTrue(empty.is_cuda)
                MemoryStashingManager.restore_optimizer_state()
                wait(None)
                self.assertTrue(torch.equal(small, original))

    def test_capped_optimizer_stash_moves_only_selected_state(self) -> None:
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.Adam([param], foreach=True)
        selected = torch.full((3 << 20,), 7, dtype=torch.uint8, device=self.device)
        resident = torch.full((2 << 20,), 9, dtype=torch.uint8, device=self.device)
        optimizer.state[param].update(selected=selected, resident=resident)

        await_restore, _ = MemoryStashingManager.stash_optimizer_state(
            optimizer, max_stash_bytes=4 << 20
        )
        self.assertFalse(selected.is_cuda)
        self.assertTrue(resident.is_cuda)

        MemoryStashingManager.restore_optimizer_state_next()
        await_restore(None)
        self.assertTrue(selected.is_cuda)
        torch.testing.assert_close(selected, torch.full_like(selected, 7))
        torch.testing.assert_close(resident, torch.full_like(resident, 9))

    def test_basic_stash_and_restore(self) -> None:
        """Test basic stash and restore with a single tensor."""
        tensor = torch.randn(100, 64, device=self.device)
        original = tensor.clone()

        await_restore, restore, _execute_stash = MemoryStashingManager._stash_tensors(
            [tensor], use_case="activation"
        )

        # Verify tensor is on CPU (HBM freed, data readable for checkpoint)
        self.assertFalse(tensor.is_cuda)

        # Restore
        restore(None)
        await_restore(None)

        # Verify tensor is back on CUDA with correct values
        self.assertTrue(tensor.is_cuda)
        torch.testing.assert_close(tensor, original, rtol=1e-05, atol=1e-08)

    def test_multiple_tensors(self) -> None:
        """Test stash and restore with multiple tensors."""
        t1 = torch.randn(50, 32, device=self.device)
        t2 = torch.ones(80, 64, device=self.device) * 2
        originals = [t1.clone(), t2.clone()]

        await_restore, restore, _execute_stash = MemoryStashingManager._stash_tensors(
            [t1, t2], use_case="activation"
        )

        # All on CPU (HBM freed)
        self.assertFalse(t1.is_cuda)
        self.assertFalse(t2.is_cuda)

        # Restore
        restore(None)
        await_restore(None)

        # All restored correctly
        torch.testing.assert_close(t1, originals[0], rtol=1e-05, atol=1e-08)
        torch.testing.assert_close(t2, originals[1], rtol=1e-05, atol=1e-08)

    def test_empty_list(self) -> None:
        """Test that an empty tensor list returns no-op callbacks."""
        await_restore, restore, _execute_stash = MemoryStashingManager._stash_tensors(
            [], use_case="activation"
        )
        # No-op callbacks must be callable and must not raise.
        self.assertTrue(callable(restore))
        self.assertTrue(callable(await_restore))
        restore(None)
        await_restore(None)

    def test_preserves_autograd_version(self) -> None:
        """Test that restore does not increment the tensor version counter."""
        tensor = torch.randn(10, 5, device=self.device, requires_grad=True)
        version_before = tensor._version

        await_restore, restore, _execute_stash = MemoryStashingManager._stash_tensors(
            [tensor], use_case="activation"
        )
        restore(None)
        await_restore(None)

        self.assertEqual(tensor._version, version_before)

    def test_callbacks_accept_grad_argument(self) -> None:
        """Test that callbacks work as backward hooks (accept a grad tensor)."""
        tensor = torch.randn(10, 5, device=self.device)
        original = tensor.clone()

        await_restore, restore, _execute_stash = MemoryStashingManager._stash_tensors(
            [tensor], use_case="activation"
        )

        dummy_grad = torch.tensor([1.0])
        restore(dummy_grad)
        await_restore(dummy_grad)

        torch.testing.assert_close(tensor, original, rtol=1e-05, atol=1e-08)


class TestStashEmbeddingWeights(unittest.TestCase):
    """Tests for stash_embedding_weights function."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _create_mock_lookup(
        self,
        weights_list: List[torch.Tensor],
        stash_weights_list: Optional[List[bool]] = None,
    ) -> Mock:
        """Helper to create a mock lookup with multiple embedding modules.

        Args:
            weights_list: List of weight tensors, one per TBE group.
            stash_weights_list: If provided, sets _config to a
                GroupedEmbeddingConfig with a single ShardedEmbeddingTable
                per group whose stash_weights matches this list. If None,
                no _config is set (backward-compatible: stash everything).
        """
        emb_modules = []
        for i, weights in enumerate(weights_list):
            inner = Mock()
            inner.weights_dev = weights
            emb_module = Mock()
            emb_module._emb_module = inner
            if stash_weights_list is not None:
                emb_module._config = GroupedEmbeddingConfig(
                    data_type=DataType.FP32,
                    pooling=PoolingType.SUM,
                    is_weighted=False,
                    has_feature_processor=False,
                    compute_kernel=EmbeddingComputeKernel.FUSED,
                    embedding_tables=[
                        ShardedEmbeddingTable(
                            num_embeddings=weights.shape[0],
                            embedding_dim=weights.shape[1],
                            name=f"table_{i}",
                            feature_names=[f"feature_{i}"],
                            pooling=PoolingType.SUM,
                            is_weighted=False,
                            has_feature_processor=False,
                            compute_kernel=EmbeddingComputeKernel.FUSED,
                            local_rows=weights.shape[0],
                            local_cols=weights.shape[1],
                            stash_weights=stash_weights_list[i],
                        ),
                    ],
                )
            emb_modules.append(emb_module)

        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = emb_modules
        return lookup

    def test_basic_stash_and_restore(self) -> None:
        """Test basic stash and restore functionality with the two-callback API."""
        original_weights = torch.ones((100, 64), device=self.device)
        original_values = original_weights.clone()

        lookup = self._create_mock_lookup([original_weights])

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Verify tensor is on CPU (HBM freed, data readable for checkpoint)
        self.assertFalse(original_weights.is_cuda)

        # Restore weights
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        # Verify tensor is back on CUDA with correct values
        self.assertTrue(original_weights.is_cuda)
        torch.testing.assert_close(
            original_weights, original_values, rtol=1e-05, atol=1e-08
        )

    def test_multiple_emb_modules_stashed(self) -> None:
        """Test that multiple embedding modules are all stashed and restored."""
        weights_1 = torch.ones((50, 32), device=self.device)
        weights_2 = torch.ones((80, 64), device=self.device) * 2
        weights_3 = torch.ones((100, 128), device=self.device) * 3

        original_values_1 = weights_1.clone()
        original_values_2 = weights_2.clone()
        original_values_3 = weights_3.clone()

        lookup = self._create_mock_lookup([weights_1, weights_2, weights_3])

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Verify all are on CPU (HBM freed)
        self.assertFalse(weights_1.is_cuda)
        self.assertFalse(weights_2.is_cuda)
        self.assertFalse(weights_3.is_cuda)

        # Restore all
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        # Verify all are restored correctly
        torch.testing.assert_close(weights_1, original_values_1, rtol=1e-05, atol=1e-08)
        torch.testing.assert_close(weights_2, original_values_2, rtol=1e-05, atol=1e-08)
        torch.testing.assert_close(weights_3, original_values_3, rtol=1e-05, atol=1e-08)

    def test_custom_d2h_stream(self) -> None:
        """Test stash and restore with custom D2H CUDA stream."""
        custom_stream = torch.cuda.Stream(device=self.device)
        MemoryStashingManager.set_streams(
            host_to_device_stream=MemoryStashingManager.h2d_stream(),
            device_to_host_stream=custom_stream,
        )

        original_weights = torch.randn(50, 32, device=self.device)
        original_values = original_weights.clone()

        lookup = self._create_mock_lookup([original_weights])

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Verify stash worked (tensor on CPU)
        self.assertFalse(original_weights.is_cuda)

        # Restore
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        # Verify restoration
        torch.testing.assert_close(
            original_weights, original_values, rtol=1e-05, atol=1e-08
        )

    def test_restore_does_not_break_autograd(self) -> None:
        """Test that restore doesn't break autograd for backward pass."""
        weights = torch.randn(10, 5, device=self.device, requires_grad=True)
        initial_version = weights._version

        lookup = self._create_mock_lookup([weights])

        # Forward pass
        x = torch.randn(3, 5, device=self.device)
        output = torch.matmul(x, weights.t())

        # Stash and restore
        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        # Version should not have changed
        self.assertEqual(weights._version, initial_version)

        # Backward should work without errors
        loss = output.sum()
        loss.backward()

        self.assertIsNotNone(weights.grad)
        self.assertGreater(weights.grad.abs().sum().item(), 0)

    def test_skip_non_cuda_weights(self) -> None:
        """Test that non-CUDA weights are skipped."""
        cuda_weights = torch.randn(50, 32, device=self.device)
        cpu_weights = torch.randn(50, 32, device="cpu")

        cuda_original = cuda_weights.clone()

        # Create mock with both CUDA and CPU weights
        emb_modules = []

        inner_cuda = Mock()
        inner_cuda.weights_dev = cuda_weights
        emb_cuda = Mock()
        emb_cuda._emb_module = inner_cuda
        emb_modules.append(emb_cuda)

        inner_cpu = Mock()
        inner_cpu.weights_dev = cpu_weights
        emb_cpu = Mock()
        emb_cpu._emb_module = inner_cpu
        emb_modules.append(emb_cpu)

        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = emb_modules

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Only CUDA weights should be stashed (moved to CPU)
        self.assertFalse(cuda_weights.is_cuda)
        self.assertGreater(cpu_weights.untyped_storage().size(), 0)

        # Restore
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        torch.testing.assert_close(cuda_weights, cuda_original, rtol=1e-05, atol=1e-08)

    def test_skip_none_weights(self) -> None:
        """Test that None weights are handled gracefully."""
        valid_weights = torch.randn(50, 32, device=self.device)
        valid_original = valid_weights.clone()

        emb_modules = []

        # Module with valid weights
        inner_valid = Mock()
        inner_valid.weights_dev = valid_weights
        emb_valid = Mock()
        emb_valid._emb_module = inner_valid
        emb_modules.append(emb_valid)

        # Module with None weights
        inner_none = Mock()
        inner_none.weights_dev = None
        emb_none = Mock()
        emb_none._emb_module = inner_none
        emb_modules.append(emb_none)

        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = emb_modules

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Valid weights should be stashed (moved to CPU)
        self.assertFalse(valid_weights.is_cuda)

        # Restore
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        torch.testing.assert_close(
            valid_weights, valid_original, rtol=1e-05, atol=1e-08
        )

    def test_callback_signature_compatibility_with_register_hook(self) -> None:
        """Test that await_restore can be used as backward hook."""
        weights = torch.randn(10, 5, device=self.device, requires_grad=True)
        original_values = weights.clone()

        lookup = self._create_mock_lookup([weights])

        # Create a tensor that we'll register hooks on
        x = torch.randn(3, 5, device=self.device, requires_grad=True)
        output = torch.matmul(x, weights.t())

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Register restore via class method
        output.register_hook(
            lambda _grad: MemoryStashingManager.restore_embedding_weights()
        )
        output.register_hook(await_restore)

        # Backward pass should trigger the hooks
        loss = output.sum()
        loss.backward()

        # Weights should be restored after backward
        self.assertGreater(weights.untyped_storage().size(), 0)
        torch.testing.assert_close(weights, original_values, rtol=1e-05, atol=1e-08)

    def test_stash_weights_config_filters_tbe_groups(self) -> None:
        """Test that only TBE groups with stash_weights=True are stashed."""
        stash_weights = torch.ones((50, 32), device=self.device)
        no_stash_weights = torch.ones((80, 64), device=self.device) * 2

        stash_original = stash_weights.clone()
        no_stash_original = no_stash_weights.clone()

        lookup = self._create_mock_lookup(
            [stash_weights, no_stash_weights],
            stash_weights_list=[True, False],
        )

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Only the stash_weights=True group should be stashed (moved to CPU)
        self.assertFalse(stash_weights.is_cuda)
        # The stash_weights=False group should NOT be stashed
        self.assertTrue(no_stash_weights.is_cuda)
        self.assertTrue(torch.allclose(no_stash_weights, no_stash_original))

        # Restore
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        # Stashed weights should be restored correctly
        self.assertTrue(torch.allclose(stash_weights, stash_original))
        # Non-stashed weights should remain unchanged
        self.assertTrue(torch.allclose(no_stash_weights, no_stash_original))

    def test_stash_weights_all_false_returns_none(self) -> None:
        """Test that stash_embedding_weights returns None when all tables have stash_weights=False."""
        weights_1 = torch.ones((50, 32), device=self.device)
        weights_2 = torch.ones((80, 64), device=self.device)

        lookup = self._create_mock_lookup(
            [weights_1, weights_2],
            stash_weights_list=[False, False],
        )

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNone(result)

        # No weights should be stashed
        self.assertGreater(weights_1.untyped_storage().size(), 0)
        self.assertGreater(weights_2.untyped_storage().size(), 0)

    def test_stash_weights_all_true_stashes_all(self) -> None:
        """Test that all TBE groups are stashed when all have stash_weights=True."""
        weights_1 = torch.ones((50, 32), device=self.device)
        weights_2 = torch.ones((80, 64), device=self.device) * 2

        original_1 = weights_1.clone()
        original_2 = weights_2.clone()

        lookup = self._create_mock_lookup(
            [weights_1, weights_2],
            stash_weights_list=[True, True],
        )

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)
        await_restore, _restore, _execute_stash = result

        # Both should be stashed (moved to CPU)
        self.assertFalse(weights_1.is_cuda)
        self.assertFalse(weights_2.is_cuda)

        # Restore
        MemoryStashingManager.restore_embedding_weights()
        await_restore(None)

        self.assertTrue(torch.allclose(weights_1, original_1))
        self.assertTrue(torch.allclose(weights_2, original_2))

    def test_stash_weights_no_config_stashes_all(self) -> None:
        """Test backward compat: without _config, all TBE groups are stashed."""
        weights_1 = torch.ones((50, 32), device=self.device)
        weights_2 = torch.ones((80, 64), device=self.device)

        lookup = self._create_mock_lookup(
            [weights_1, weights_2],
            stash_weights_list=None,  # No config set
        )

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)

        # Both should be stashed (no config = stash everything)
        self.assertFalse(weights_1.is_cuda)
        self.assertFalse(weights_2.is_cuda)

    def test_is_enabled(self) -> None:
        """Test is_enabled reflects stream initialization state."""
        self.assertTrue(MemoryStashingManager.is_enabled())
        MemoryStashingManager.reset()
        self.assertFalse(MemoryStashingManager.is_enabled())


class TestStashCycleSummary(unittest.TestCase):
    """Tests for the per-rank ``ems_stash_cycle_summary`` event."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        MemoryStashingManager._logged_event_keys.clear()
        MemoryStashingManager._last_cycle_signatures.clear()
        MemoryStashingManager._cycle_summary_log_counts.clear()
        patcher = patch(
            "torchrec.distributed.memory_stashing.log_ems_event", autospec=True
        )
        self.log_ems_event: Mock = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _lookup(self, weights: torch.Tensor) -> Mock:
        inner = Mock()
        inner.weights_dev = weights
        emb_module = Mock()
        emb_module._emb_module = inner
        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = [emb_module]
        return lookup

    def _logged(self, event_name: str) -> List[Dict[str, str]]:
        return [
            c.args[1]
            for c in self.log_ems_event.call_args_list
            if c.args[0] == event_name
        ]

    def test_summary_sums_every_lookup(self) -> None:
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((100, 64), device=self.device)), caller="EBC"
        )
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((50, 32), device=self.device)), caller="VLE"
        )
        MemoryStashingManager.restore_embedding_weights()

        summaries = self._logged("ems_stash_cycle_summary")
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["use_case"], "embedding")
        self.assertEqual(summaries[0]["stashed_bytes"], str((100 * 64 + 50 * 32) * 4))
        self.assertEqual(summaries[0]["num_stashes"], "2")
        self.assertEqual(
            json.loads(summaries[0]["by_caller"]),
            {
                "EBC": {
                    "stashed_bytes": 100 * 64 * 4,
                    "num_tensors": 1,
                    "num_stashes": 1,
                },
                "VLE": {
                    "stashed_bytes": 50 * 32 * 4,
                    "num_tensors": 1,
                    "num_stashes": 1,
                },
            },
        )

    def test_summary_relogged_only_when_value_changes(self) -> None:
        weights = torch.ones((100, 64), device=self.device)
        for _ in range(2):
            MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
            MemoryStashingManager.restore_embedding_weights()
        self.assertEqual(len(self._logged("ems_stash_cycle_summary")), 1)

        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((10, 64), device=self.device))
        )
        MemoryStashingManager.restore_embedding_weights()
        summaries = self._logged("ems_stash_cycle_summary")
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[1]["stashed_bytes"], str(10 * 64 * 4))

    def test_reset_lets_an_identical_summary_log_again(self) -> None:
        weights = torch.ones((100, 64), device=self.device)
        MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
        MemoryStashingManager.restore_embedding_weights()

        MemoryStashingManager.reset()
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
        MemoryStashingManager.restore_embedding_weights()

        self.assertEqual(len(self._logged("ems_stash_cycle_summary")), 2)

    def test_failing_emit_does_not_fail_the_restore(self) -> None:
        weights = torch.ones((100, 64), device=self.device)
        original = weights.clone()

        def _fail_summary(event_name: str, *args: Any, **kwargs: Any) -> None:
            if event_name == "ems_stash_cycle_summary":
                raise RuntimeError("logger down")

        self.log_ems_event.side_effect = _fail_summary
        result = MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
        assert result is not None

        MemoryStashingManager.restore_embedding_weights()
        result[0](None)

        self.assertEqual(len(self._logged("ems_stash_cycle_summary")), 1)
        torch.testing.assert_close(weights, original)

    def test_delayed_stash_is_tallied_when_executed(self) -> None:
        MemoryStashingManager.set_delay_stash(True)
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((100, 64), device=self.device))
        )
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((50, 32), device=self.device))
        )
        self.assertEqual(MemoryStashingManager._cycle_tallies, {})

        MemoryStashingManager.execute_pending_stashes()
        MemoryStashingManager.restore_embedding_weights()
        summaries = self._logged("ems_stash_cycle_summary")
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["stashed_bytes"], str((100 * 64 + 50 * 32) * 4))

    def _adam_with_state(self) -> torch.optim.Optimizer:
        # The 1 MB weight gives two stashable Adam moments; the bias state is
        # under the 1 MB stash threshold.
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
        model(torch.randn(32, 512, device=self.device)).sum().backward()
        optimizer.step()
        return optimizer

    def test_optimizer_summary_covers_every_slice(self) -> None:
        MemoryStashingManager.stash_optimizer_state(
            self._adam_with_state(), num_slices=2
        )
        self.assertEqual(self._logged("oms_stash_cycle_summary"), [])

        MemoryStashingManager.restore_optimizer_state_next()
        MemoryStashingManager.restore_optimizer_state_next()

        summaries = self._logged("oms_stash_cycle_summary")
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["use_case"], "optimizer_state")
        self.assertEqual(summaries[0]["stashed_bytes"], str(2 * 512 * 512 * 4))
        self.assertEqual(summaries[0]["num_stashes"], "2")

    def test_optimizer_summary_sums_every_optimizer(self) -> None:
        MemoryStashingManager.stash_optimizer_state(self._adam_with_state())
        MemoryStashingManager.stash_optimizer_state(self._adam_with_state())
        MemoryStashingManager.restore_optimizer_state()

        summaries = self._logged("oms_stash_cycle_summary")
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]["stashed_bytes"], str(2 * 2 * 512 * 512 * 4))
        self.assertEqual(
            json.loads(summaries[0]["by_caller"])["Adam"]["num_stashes"], 2
        )

    def test_embedding_summary_reports_its_settings(self) -> None:
        weights = torch.ones((100, 64), device=self.device)
        MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
        MemoryStashingManager.restore_embedding_weights()
        MemoryStashingManager.set_stashed_tables({"t0", "t1"})
        MemoryStashingManager.stash_embedding_weights(self._lookup(weights))
        MemoryStashingManager.restore_embedding_weights()

        summaries = self._logged("ems_stash_cycle_summary")
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[0]["stash_selection"], "per_table_flags")
        self.assertNotIn("num_planner_selected_tables", summaries[0])
        self.assertEqual(summaries[0]["delay_stash"], "False")
        self.assertEqual(
            summaries[0]["stash_chunk_size_bytes"],
            str(MemoryStashingManager._embedding_stash_chunk_size_bytes),
        )
        self.assertEqual(
            summaries[0]["restore_chunk_size_bytes"],
            str(MemoryStashingManager._embedding_restore_chunk_size_bytes),
        )
        self.assertEqual(summaries[1]["stash_selection"], "planner")
        self.assertEqual(summaries[1]["num_planner_selected_tables"], "2")

    def test_optimizer_summary_reports_its_settings(self) -> None:
        optimizer = self._adam_with_state()
        MemoryStashingManager.stash_optimizer_state(optimizer, num_slices=2)
        MemoryStashingManager.restore_optimizer_state()
        MemoryStashingManager.stash_optimizer_state_threaded(optimizer).result()
        MemoryStashingManager.restore_optimizer_state()

        summaries = self._logged("oms_stash_cycle_summary")
        self.assertEqual(len(summaries), 2)
        self.assertEqual(summaries[0]["num_slices"], "2")
        self.assertEqual(summaries[0]["stash_async"], "False")
        self.assertEqual(
            summaries[0]["stash_chunk_size_bytes"],
            str(MemoryStashingManager._optimizer_stash_chunk_size_bytes),
        )
        self.assertEqual(
            summaries[0]["restore_chunk_size_bytes"],
            str(MemoryStashingManager._optimizer_restore_chunk_size_bytes),
        )
        self.assertEqual(summaries[1]["num_slices"], "1")
        self.assertEqual(summaries[1]["stash_async"], "True")

    def test_collected_event_skips_lookups_with_nothing_to_stash(self) -> None:
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((10, 8))), caller="NoStash"
        )
        MemoryStashingManager.stash_embedding_weights(
            self._lookup(torch.ones((10, 8), device=self.device)), caller="Stash"
        )
        collected = self._logged("ems_stash_embedding_weights_collected")
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0]["caller"], "Stash")
        self.assertEqual(collected[0]["num_tensors"], "1")


class TestStashTechniqueTagging(unittest.TestCase):
    """Optimizer stashing is logged as OMS, never as EMS."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager._logged_event_keys.clear()
        MemoryStashingManager._last_cycle_signatures.clear()
        MemoryStashingManager._cycle_summary_log_counts.clear()
        patcher = patch(
            "torchrec.distributed.memory_stashing.log_ems_event", autospec=True
        )
        self.log_ems_event: Mock = patcher.start()
        self.addCleanup(patcher.stop)
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _techniques_by_event(self) -> Dict[str, OptimizationTechnique]:
        return {
            c.args[0]: c.kwargs["technique"] for c in self.log_ems_event.call_args_list
        }

    def test_optimizer_only_flow_logs_no_ems_event(self) -> None:
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
        model(torch.randn(32, 512, device=self.device)).sum().backward()
        optimizer.step()

        MemoryStashingManager.stash_optimizer_state(optimizer)
        # An optimizer-only pipeline still runs the embedding restore hook.
        MemoryStashingManager.restore_embedding_weights()
        MemoryStashingManager.restore_optimizer_state()

        techniques = self._techniques_by_event()
        self.assertIn("oms_stash_cycle_summary", techniques)
        self.assertIn("oms_stash_summary_optimizer_state", techniques)
        self.assertEqual(
            set(techniques.values()) - {OptimizationTechnique.NONE},
            {OptimizationTechnique.OMS},
        )
        self.assertTrue(
            all(
                name.startswith("oms_")
                for name, technique in techniques.items()
                if technique != OptimizationTechnique.NONE
            )
        )

    def test_restores_with_nothing_stashed_log_nothing(self) -> None:
        MemoryStashingManager.restore_embedding_weights()
        MemoryStashingManager.restore_optimizer_state()
        MemoryStashingManager.restore_emo_cache()
        self.assertEqual(
            set(self._techniques_by_event()), {"memory_stashing_streams_initialized"}
        )

    def test_unregistered_use_case_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "_USE_CASE_TECHNIQUES"):
            MemoryStashingManager._stash_tensors(
                [torch.ones(4, device=self.device)], use_case="bogus"
            )

    def test_activation_stash_is_not_counted_as_a_technique(self) -> None:
        tensor = torch.ones((512, 512), device=self.device)
        MemoryStashingManager._stash_tensors([tensor], use_case="activation")
        self.assertEqual(
            self._techniques_by_event()["activation_stash_summary_tensor"],
            OptimizationTechnique.NONE,
        )
        self.assertEqual(MemoryStashingManager._cycle_tallies, {})

    def test_streams_setup_event_is_technique_neutral(self) -> None:
        self.assertEqual(
            self._techniques_by_event()["memory_stashing_streams_initialized"],
            OptimizationTechnique.NONE,
        )

    def test_emo_cache_restore_is_tagged_as_stashing(self) -> None:
        MemoryStashingManager._emo_cache_restore_callbacks.append(lambda *_: None)
        MemoryStashingManager.restore_emo_cache()
        self.assertEqual(
            self._techniques_by_event()["emo_restore_cache_callbacks"],
            OptimizationTechnique.EMS,
        )

    def test_threaded_optimizer_restore_is_oms(self) -> None:
        MemoryStashingManager.restore_optimizer_state_threaded().result()
        self.assertEqual(
            self._techniques_by_event()["oms_restore_optimizer_state_threaded"],
            OptimizationTechnique.OMS,
        )

    def test_embedding_events_are_ems(self) -> None:
        inner = Mock()
        inner.weights_dev = torch.ones((10, 8), device=self.device)
        emb_module = Mock()
        emb_module._emb_module = inner
        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = [emb_module]

        MemoryStashingManager.stash_embedding_weights(lookup)
        MemoryStashingManager.restore_embedding_weights()

        techniques = self._techniques_by_event()
        self.assertIn("ems_stash_cycle_summary", techniques)
        self.assertEqual(
            set(techniques.values()) - {OptimizationTechnique.NONE},
            {OptimizationTechnique.EMS},
        )


class TestStashOptimizerState(unittest.TestCase):
    """Tests for MemoryStashingManager.stash_optimizer_state method."""

    # Citrine C2: use foreach for the dense optimizer fixtures in this class.

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        # Use a large tensor size to exceed the 1MB threshold
        self.large_size = (512, 512)  # 512*512*4 = 1MB for float32

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def test_custom_cutoff_before_slicing(self) -> None:
        minimum = 2 << 20
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                param = nn.Parameter(torch.ones(1, device=self.device))
                optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
                below = torch.ones(minimum - 1, dtype=torch.uint8, device=self.device)
                exact = torch.randn(minimum // 4, device=self.device)
                above = torch.randn(minimum // 4 + 1, device=self.device)
                originals = [t.clone() for t in (below, exact, above)]
                optimizer.state[param] = {
                    "nested": [below, {"moments": (exact, above)}]
                }
                if threaded:
                    wait, _ = MemoryStashingManager.stash_optimizer_state_threaded(
                        optimizer, num_slices=2, min_stash_tensor_bytes=minimum
                    ).result()
                else:
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer, num_slices=2, min_stash_tensor_bytes=minimum
                    )
                self.assertTrue(below.is_cuda)
                self.assertTrue(exact.is_cpu)
                self.assertTrue(above.is_cpu)
                MemoryStashingManager.restore_optimizer_state_next()
                MemoryStashingManager.restore_optimizer_state_next()
                wait(None)
                for t, expected in zip((below, exact, above), originals, strict=True):
                    self.assertTrue(torch.equal(t, expected))

    def test_mixed_size_views_stay_resident(self) -> None:
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        slab = torch.randn(3 << 18, device=self.device)
        original = slab.clone()
        large, small = slab.split([2 << 18, 1 << 18])
        optimizer.state[param] = {"large": large, "nested": [small]}
        wait, _ = MemoryStashingManager.stash_optimizer_state(
            optimizer, min_stash_tensor_bytes=2 << 20
        )
        self.assertTrue(large.is_cuda)
        self.assertTrue(small.is_cuda)
        self.assertEqual(slab.untyped_storage().nbytes(), original.nbytes)
        MemoryStashingManager.restore_optimizer_state()
        wait(None)
        self.assertTrue(torch.equal(slab, original))

    def test_zero_cutoff_includes_small_nonempty_cuda_tensors(self) -> None:
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        small = torch.randn(4, device=self.device)
        original = small.clone()
        empty = torch.empty(0, device=self.device)
        optimizer.state[param] = {"small": small, "empty": empty}
        wait, _ = MemoryStashingManager.stash_optimizer_state(
            optimizer, min_stash_tensor_bytes=0
        )
        self.assertTrue(small.is_cpu)
        self.assertTrue(empty.is_cuda)
        MemoryStashingManager.restore_optimizer_state()
        wait(None)
        self.assertTrue(torch.equal(small, original))

    def test_negative_cutoff_rejected_before_stash(self) -> None:
        optimizer = torch.optim.SGD(
            [nn.Parameter(torch.ones(1, device=self.device))], lr=0.1, foreach=True
        )
        with self.assertRaisesRegex(ValueError, "min_stash_tensor_bytes"):
            MemoryStashingManager.stash_optimizer_state(
                optimizer, min_stash_tensor_bytes=-1
            )
        with self.assertRaisesRegex(ValueError, "min_stash_tensor_bytes"):
            MemoryStashingManager.stash_optimizer_state_threaded(
                optimizer, min_stash_tensor_bytes=-1
            ).result()

    def test_negative_budget_rejected_before_stash(self) -> None:
        optimizer = torch.optim.SGD(
            [nn.Parameter(torch.ones(1, device=self.device))], lr=0.1, foreach=True
        )
        with self.assertRaisesRegex(ValueError, "max_stash_bytes"):
            MemoryStashingManager.stash_optimizer_state(optimizer, max_stash_bytes=-1)
        with self.assertRaisesRegex(ValueError, "max_stash_bytes"):
            MemoryStashingManager.stash_optimizer_state_threaded(
                optimizer, max_stash_bytes=-1
            ).result()

    def test_budget_keeps_transposed_state_and_checkpoint_view_resident(self) -> None:
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                param = nn.Parameter(torch.ones(1, device=self.device))
                optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
                backing = torch.arange(1 << 19, device=self.device, dtype=torch.float32)
                moment = backing.view(512, 1024).t()
                captured = backing[9:109]
                before = backing.clone()
                stride = moment.stride()
                safe = torch.full((1 << 18,), 7.0, device=self.device)
                optimizer.state[param] = {"moment": moment, "safe": safe}
                if threaded:
                    wait, _ = MemoryStashingManager.stash_optimizer_state_threaded(
                        optimizer, max_stash_bytes=moment.nbytes
                    ).result()
                else:
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer, max_stash_bytes=moment.nbytes
                    )
                try:
                    self.assertIsNone(
                        MemoryStashingManager.staged_cpu_view_for(captured)
                    )
                    self.assertTrue(moment.is_cuda)
                    self.assertTrue(safe.is_cpu)
                    self.assertTrue(torch.equal(captured, before[9:109]))
                finally:
                    MemoryStashingManager.restore_optimizer_state()
                    wait(None)
                self.assertEqual(moment.stride(), stride)
                self.assertTrue(torch.equal(backing, before))
                self.assertTrue(torch.equal(safe, torch.full_like(safe, 7.0)))

    def test_budget_restores_a_small_view_of_a_stashed_tensor(self) -> None:
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                param = nn.Parameter(torch.ones(1, device=self.device))
                optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
                large = torch.randn(1 << 19, device=self.device)
                view = large[100:200]
                originals = [large.clone(), view.clone()]
                optimizer.state[param] = {"large": large, "view": view}
                if threaded:
                    wait, _ = MemoryStashingManager.stash_optimizer_state_threaded(
                        optimizer, max_stash_bytes=2 << 20
                    ).result()
                else:
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer, max_stash_bytes=2 << 20
                    )
                self.assertTrue(large.is_cpu)
                staged = MemoryStashingManager.staged_cpu_view_for(view)
                self.assertIsNotNone(staged)
                torch.testing.assert_close(staged, originals[1].cpu())
                MemoryStashingManager.restore_optimizer_state()
                wait(None)
                self.assertTrue(torch.equal(large, originals[0]))
                self.assertTrue(torch.equal(view, originals[1]))

    def test_sparse_momentum_stays_resident(self) -> None:
        # The momentum's dense size is 128 bytes, then 4 MiB.
        for rows in (8, 1 << 18):
            for minimum in (0, 1 << 20, 2 << 20):
                with self.subTest(rows=rows, minimum=minimum):
                    embedding = nn.Embedding(rows, 4, sparse=True, device=self.device)
                    optimizer = torch.optim.SGD(
                        embedding.parameters(), lr=0.1, momentum=0.9, foreach=False
                    )
                    embedding(torch.tensor([1], device=self.device)).sum().backward()
                    optimizer.step()
                    state = optimizer.state[embedding.weight]
                    momentum = state["momentum_buffer"]
                    self.assertTrue(momentum.is_sparse)
                    dense = torch.randn(1 << 20, device=self.device)
                    state["dense"] = dense
                    originals = [momentum.to_dense(), dense.clone()]
                    wait, _ = MemoryStashingManager.stash_optimizer_state(
                        optimizer, min_stash_tensor_bytes=minimum
                    )
                    self.assertTrue(momentum.is_cuda)
                    self.assertTrue(dense.is_cpu)
                    MemoryStashingManager.restore_optimizer_state()
                    wait(None)
                    self.assertTrue(torch.equal(momentum.to_dense(), originals[0]))
                    self.assertTrue(torch.equal(dense, originals[1]))

    def test_basic_adam_optimizer_stash_and_restore(self) -> None:
        """Test basic stash and restore with Adam optimizer."""
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)

        # Run a step to populate optimizer state
        x = torch.randn(32, 512, device=self.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        # Get original state values
        original_states: Dict[Any, Dict[str, torch.Tensor]] = {}
        for param, state in optimizer.state.items():
            if isinstance(state, dict):
                original_states[param] = {
                    k: v.clone()
                    for k, v in state.items()
                    if isinstance(v, torch.Tensor)
                }

        # Stash optimizer state
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)

        # Verify large state tensors are stashed to CPU
        for _param, state in optimizer.state.items():
            if isinstance(state, dict):
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        tensor_size = value.numel() * value.element_size()
                        if tensor_size >= 1024 * 1024:
                            self.assertFalse(
                                value.is_cuda,
                                f"Tensor {key} should be stashed to CPU",
                            )

        # Restore
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)

        # Verify restored values match original
        for param, state in optimizer.state.items():
            if param in original_states and isinstance(state, dict):
                for key, value in state.items():
                    if key in original_states[param]:
                        self.assertTrue(
                            torch.allclose(value, original_states[param][key]),
                            f"State {key} not restored correctly",
                        )

    def test_sgd_with_momentum_stash_and_restore(self) -> None:
        """Test stash and restore with SGD optimizer with momentum."""
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.01, momentum=0.9, foreach=True
        )

        # Run a step to populate momentum buffers
        x = torch.randn(32, 512, device=self.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        # Get original momentum buffer values
        original_momentum: Dict[Any, torch.Tensor] = {}
        for param, state in optimizer.state.items():
            if isinstance(state, dict) and "momentum_buffer" in state:
                original_momentum[param] = state["momentum_buffer"].clone()

        # Stash optimizer state
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)

        # Restore
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)

        # Verify momentum buffers are restored correctly
        for param, state in optimizer.state.items():
            if param in original_momentum and isinstance(state, dict):
                self.assertTrue(
                    torch.allclose(state["momentum_buffer"], original_momentum[param]),
                    "Momentum buffer not restored correctly",
                )

    def test_optimizer_step_works_after_restore(self) -> None:
        """Test that optimizer.step() works correctly after restore."""
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)

        # Initial training step
        x = torch.randn(32, 512, device=self.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Store weights before stash
        weights_before = model.weight.clone()

        # Stash, restore
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)

        # Another training step after restore
        x = torch.randn(32, 512, device=self.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        # Weights should have changed (optimizer step worked)
        self.assertFalse(
            torch.allclose(model.weight, weights_before),
            "Weights should change after optimizer step",
        )

    def test_skip_small_tensors(self) -> None:
        """Test that small tensors (< 1MB) are not stashed."""
        # Create a small model with small optimizer state
        model = nn.Linear(10, 10).to(self.device)  # Very small
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)

        # Run a step to populate optimizer state
        x = torch.randn(5, 10, device=self.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        # Stash optimizer state
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)

        # Small tensors should NOT be stashed (storage size > 0)
        for param, state in optimizer.state.items():
            if isinstance(state, dict):
                for key, value in state.items():
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        tensor_size = value.numel() * value.element_size()
                        if tensor_size < 1024 * 1024:
                            self.assertGreater(
                                value.untyped_storage().size(),
                                0,
                                f"Small tensor {key} should NOT be stashed",
                            )

    def test_nested_dataclass_state(self) -> None:
        """Test stash and restore with nested dataclass-like optimizer state."""

        @dataclass
        class MockKroneckerFactors:
            """Mock class similar to ShampooKroneckerFactors."""

            factor_matrices: Tuple[torch.Tensor, ...]
            inv_factor_matrices: Tuple[torch.Tensor, ...]

        # Create a mock optimizer with nested state
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=True)

        # Manually inject nested dataclass state (simulating Shampoo)
        for param in model.parameters():
            factor_mat = torch.randn(512, 512, device=self.device)
            inv_factor_mat = torch.randn(512, 512, device=self.device)
            optimizer.state[param] = {
                "step": torch.tensor(1),
                "shampoo": MockKroneckerFactors(
                    factor_matrices=(factor_mat,),
                    inv_factor_matrices=(inv_factor_mat,),
                ),
            }

        # Store original values
        original_factors: List[torch.Tensor] = []
        original_inv_factors: List[torch.Tensor] = []
        for param, state in optimizer.state.items():
            if isinstance(state, dict) and "shampoo" in state:
                shampoo_state = state["shampoo"]
                for t in shampoo_state.factor_matrices:
                    original_factors.append(t.clone())
                for t in shampoo_state.inv_factor_matrices:
                    original_inv_factors.append(t.clone())

        # Stash
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)

        # Verify nested tensors are stashed to CPU
        for param, state in optimizer.state.items():
            if isinstance(state, dict) and "shampoo" in state:
                shampoo_state = state["shampoo"]
                for t in shampoo_state.factor_matrices:
                    if t.numel() * t.element_size() >= 1024 * 1024:
                        self.assertFalse(
                            t.is_cuda,
                            "Factor matrix should be stashed to CPU",
                        )
                for t in shampoo_state.inv_factor_matrices:
                    if t.numel() * t.element_size() >= 1024 * 1024:
                        self.assertFalse(
                            t.is_cuda,
                            "Inv factor matrix should be stashed to CPU",
                        )

        # Restore
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)

        # Verify values are restored correctly
        idx = 0
        inv_idx = 0
        for param, state in optimizer.state.items():
            if isinstance(state, dict) and "shampoo" in state:
                shampoo_state = state["shampoo"]
                for t in shampoo_state.factor_matrices:
                    self.assertTrue(
                        torch.allclose(t, original_factors[idx]),
                        "Factor matrix not restored correctly",
                    )
                    idx += 1
                for t in shampoo_state.inv_factor_matrices:
                    self.assertTrue(
                        torch.allclose(t, original_inv_factors[inv_idx]),
                        "Inv factor matrix not restored correctly",
                    )
                    inv_idx += 1

    def test_callback_signature_compatibility_with_register_hook(self) -> None:
        """Test that await_restore can be used as backward hook."""
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)

        # Run a step to populate optimizer state
        x = torch.randn(32, 512, device=self.device)
        output = model(x)
        loss = output.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Get original state values
        original_states: Dict[Any, Dict[str, torch.Tensor]] = {}
        for param, state in optimizer.state.items():
            if isinstance(state, dict):
                original_states[param] = {
                    k: v.clone()
                    for k, v in state.items()
                    if isinstance(v, torch.Tensor)
                }

        # Stash and register hooks
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(optimizer)

        # New forward pass with hooks registered
        x = torch.randn(32, 512, device=self.device)
        output = model(x)
        output.register_hook(
            lambda _grad: MemoryStashingManager.restore_optimizer_state()
        )
        output.register_hook(await_restore)

        # Backward pass should trigger the hooks and restore state
        loss = output.sum()
        loss.backward()

        # Verify state is restored
        for param, state in optimizer.state.items():
            if param in original_states and isinstance(state, dict):
                for key, value in state.items():
                    if key in original_states[param]:
                        self.assertGreater(
                            value.untyped_storage().size(),
                            0,
                            f"State {key} should be restored",
                        )


class TestEmsConfigWiring(unittest.TestCase):
    """Tests that EMS config is correctly wired from EmbeddingBagConfig through to MemoryStashingManager."""

    def test_ebc_stash_weights_propagates_to_stashing_manager(self) -> None:
        """When stash_weights=True on EmbeddingBagConfig, MemoryStashingManager stashes that TBE group."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=device))

        stash_weights = torch.ones((50, 32), device=device)
        no_stash_weights = torch.ones((80, 64), device=device) * 2

        stash_original = stash_weights.clone()
        no_stash_original = no_stash_weights.clone()

        # Build mock lookup where TBE groups have ShardedEmbeddingTable configs
        # with stash_weights derived from the EmbeddingBagConfig value
        emb_modules = []
        for i, (weights, should_stash) in enumerate(
            [(stash_weights, True), (no_stash_weights, False)]
        ):
            inner = Mock()
            inner.weights_dev = weights
            emb_module = Mock()
            emb_module._emb_module = inner
            emb_module._config = GroupedEmbeddingConfig(
                data_type=DataType.FP32,
                pooling=PoolingType.SUM,
                is_weighted=False,
                has_feature_processor=False,
                compute_kernel=EmbeddingComputeKernel.FUSED,
                embedding_tables=[
                    ShardedEmbeddingTable(
                        num_embeddings=weights.shape[0],
                        embedding_dim=weights.shape[1],
                        name=f"table_{i}",
                        feature_names=[f"feature_{i}"],
                        pooling=PoolingType.SUM,
                        is_weighted=False,
                        has_feature_processor=False,
                        compute_kernel=EmbeddingComputeKernel.FUSED,
                        local_rows=weights.shape[0],
                        local_cols=weights.shape[1],
                        stash_weights=should_stash,
                    ),
                ],
            )
            emb_modules.append(emb_module)

        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = emb_modules

        result = MemoryStashingManager.stash_embedding_weights(lookup)
        self.assertIsNotNone(result)

        # Only the stash_weights=True TBE group should be stashed (moved to CPU)
        self.assertFalse(stash_weights.is_cuda)
        # The stash_weights=False TBE group should NOT be stashed
        self.assertTrue(no_stash_weights.is_cuda)
        self.assertTrue(torch.allclose(no_stash_weights, no_stash_original))

        # Restore and verify
        MemoryStashingManager.restore_embedding_weights()
        result[0](None)  # await_restore
        self.assertTrue(torch.allclose(stash_weights, stash_original))

        MemoryStashingManager.reset()

    def test_ebc_model_stash_weights_mutation(self) -> None:
        """Simulates the factory bridge: setting stash_weights=True on EBC configs in a model."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name=f"table_{i}",
                feature_names=[f"feat_{i}"],
            )
            for i in range(3)
        ]

        # Verify default is False
        for t in tables:
            self.assertFalse(t.stash_weights)

        ebc = EmbeddingBagCollection(tables=tables, device=torch.device("meta"))
        model = nn.Module()
        model.ebc = ebc

        # Apply the same bridge logic as ads_rec_train_factory
        for module in model.modules():
            if isinstance(module, EmbeddingBagCollection):
                for eb_config in module.embedding_bag_configs():
                    eb_config.stash_weights = True

        # Verify stash_weights is now True on all configs
        for eb_config in ebc.embedding_bag_configs():
            self.assertTrue(
                eb_config.stash_weights,
                f"{eb_config.name} should have stash_weights=True",
            )

    def test_ebc_model_stash_weights_not_set_when_disabled(self) -> None:
        """When EMS is disabled, stash_weights remains False on all EBC configs."""
        tables = [
            EmbeddingBagConfig(
                num_embeddings=100,
                embedding_dim=64,
                name=f"table_{i}",
                feature_names=[f"feat_{i}"],
            )
            for i in range(3)
        ]

        ebc = EmbeddingBagCollection(tables=tables, device=torch.device("meta"))
        model = nn.Module()
        model.ebc = ebc

        # Do NOT apply the bridge logic (EMS disabled)
        for eb_config in ebc.embedding_bag_configs():
            self.assertFalse(
                eb_config.stash_weights,
                f"{eb_config.name} should have stash_weights=False when EMS disabled",
            )


def _expected_num_chunks(numel: int, element_size: int, chunk_size_bytes: int) -> int:
    """Mirror chunked_copy_'s chunk arithmetic to predict the per-chunk op count."""
    chunk_elems = max(1, chunk_size_bytes // element_size)
    return math.ceil(numel / chunk_elems)


def _filled(
    shape: Tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Create a deterministically-filled tensor of the given dtype/device."""
    if dtype.is_floating_point:
        return torch.randn(shape, device=device).to(dtype)
    return torch.randint(-1000, 1000, shape, dtype=dtype, device=device)


class ChunkedCopyTest(unittest.TestCase):
    """Tests for chunked_copy_ exercising real cross-device (H2D / D2H) transfers.

    ``chunked_copy_`` exists to chunk host<->device copies, so every test moves
    data between CPU and CUDA (src and dst on different devices) rather than
    CPU->CPU. Requires a GPU; skipped otherwise.
    """

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")

    def _src_dst(
        self, shape: Tuple[int, ...], dtype: torch.dtype, direction: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build (src, dst) on opposite devices for the given direction."""
        host = _filled(shape, dtype, torch.device("cpu"))
        if direction == "h2d":  # CPU src -> CUDA dst
            return host.pin_memory(), torch.zeros(
                shape, dtype=dtype, device=self.device
            )
        # d2h: CUDA src -> CPU dst
        return host.to(self.device), torch.zeros(shape, dtype=dtype).pin_memory()

    @given(
        direction=st.sampled_from(["h2d", "d2h"]),
        dtype=st.sampled_from(
            [torch.float32, torch.float16, torch.float64, torch.int32]
        ),
        dims=st.lists(st.integers(min_value=1, max_value=64), min_size=1, max_size=3),
        chunk_size_bytes=st.sampled_from([256, 1024, 65536, 1024**2]),
    )
    @settings(max_examples=100, deadline=None)
    def test_numerical_correctness_h2d_and_d2h(
        self,
        direction: str,
        dtype: torch.dtype,
        dims: List[int],
        chunk_size_bytes: int,
    ) -> None:
        """Chunked H2D/D2H copy reproduces the source bit-for-bit across shapes."""
        src, dst = self._src_dst(tuple(dims), dtype, direction)
        chunked_copy_(dst, src, chunk_size_bytes=chunk_size_bytes)
        torch.cuda.synchronize()
        # Exact match: copy_ between same dtype is lossless.
        self.assertTrue(torch.equal(dst.cpu(), src.cpu()))

    def test_default_chunk_size_copies_correctly(self) -> None:
        """Calling without chunk_size_bytes uses the default and copies correctly."""
        src, dst = self._src_dst((10000,), torch.float32, "h2d")
        chunked_copy_(dst, src)  # no chunk_size_bytes -> use default
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(dst.cpu(), src.cpu()))

    def test_h2d_in_place_and_location(self) -> None:
        """H2D writes dst in place and keeps it on the GPU (no realloc)."""
        src, dst = self._src_dst((50000,), torch.float32, "h2d")
        ptr_before = dst.data_ptr()

        # 64 KiB chunks -> many chunks, exercising the loop + dummy compute.
        chunked_copy_(dst, src, chunk_size_bytes=64 * 1024, dummy_compute=True)
        torch.cuda.synchronize()

        self.assertTrue(dst.is_cuda)
        self.assertEqual(dst.data_ptr(), ptr_before)
        self.assertEqual(dst.shape, src.shape)
        self.assertEqual(dst.dtype, src.dtype)
        self.assertTrue(torch.equal(dst.cpu(), src.cpu()))

    def test_d2h_in_place_and_location(self) -> None:
        """D2H writes dst in place and keeps it on the host."""
        src, dst = self._src_dst((50000,), torch.float32, "d2h")
        ptr_before = dst.data_ptr()

        chunked_copy_(dst, src, chunk_size_bytes=64 * 1024, dummy_compute=True)
        torch.cuda.synchronize()

        self.assertFalse(dst.is_cuda)
        self.assertEqual(dst.data_ptr(), ptr_before)
        self.assertTrue(torch.equal(dst, src.cpu()))

    def test_source_is_not_mutated(self) -> None:
        """Copying does not modify the source tensor (including with dummy_compute)."""
        src, dst = self._src_dst((1000,), torch.float32, "h2d")
        src_snapshot = src.clone()
        chunked_copy_(dst, src, chunk_size_bytes=1024, dummy_compute=True)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(src, src_snapshot))

    def test_size_mismatch_raises(self) -> None:
        """Mismatched element counts raise ValueError."""
        dst = torch.zeros(100, device=self.device)
        src = torch.randn(99)
        with self.assertRaises(ValueError):
            chunked_copy_(dst, src, chunk_size_bytes=1024)

    def test_zero_and_negative_chunk_size_copies_correctly(self) -> None:
        """chunk_size_bytes <= 0 disables chunking but still copies correctly."""
        for chunk_size_bytes in (0, -1):
            with self.subTest(nbytes=chunk_size_bytes):
                src, dst = self._src_dst((1000,), torch.float32, "h2d")
                chunked_copy_(dst, src, chunk_size_bytes=chunk_size_bytes)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(dst.cpu(), src.cpu()))

    def test_empty_tensor_is_noop(self) -> None:
        """Empty tensors copy without error and stay empty."""
        src = torch.randn(0, device=self.device)
        dst = torch.zeros(0)
        chunked_copy_(dst, src, chunk_size_bytes=1024)
        self.assertEqual(dst.numel(), 0)

    def test_non_contiguous_stays_correct(self) -> None:
        """Non-contiguous dst/src (fallback path) still copy correctly across devices."""
        # Non-contiguous CPU source (transposed view) -> contiguous CUDA dst.
        src = torch.randn(20, 10).t()
        dst = torch.zeros(10, 20, device=self.device)
        self.assertFalse(src.is_contiguous())
        chunked_copy_(dst, src, chunk_size_bytes=256)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(dst.cpu(), src))

        # Non-contiguous CUDA destination (transposed view) <- contiguous CPU src.
        src2 = torch.randn(10, 20)
        dst2 = torch.zeros(20, 10, device=self.device).t()
        self.assertFalse(dst2.is_contiguous())
        chunked_copy_(dst2, src2, chunk_size_bytes=256)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(dst2.cpu(), src2))

    def test_dummy_compute_count_matches_chunks(self) -> None:
        """With dummy_compute, exactly (num_chunks - 1) add_ ops are enqueued."""
        numel = 50000
        src, dst = self._src_dst((numel,), torch.float32, "h2d")
        chunk_size_bytes = 64 * 1024
        expected_chunks = _expected_num_chunks(
            numel, dst.element_size(), chunk_size_bytes
        )
        self.assertGreater(expected_chunks, 1)

        real_add = torch.Tensor.add_
        add_calls: List[int] = []

        def counting_add(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            add_calls.append(1)
            return real_add(self, *args, **kwargs)

        with patch.object(torch.Tensor, "add_", counting_add):
            chunked_copy_(
                dst, src, chunk_size_bytes=chunk_size_bytes, dummy_compute=True
            )
        torch.cuda.synchronize()

        # A dummy op sits between consecutive chunks: one fewer than chunk count.
        self.assertEqual(len(add_calls), expected_chunks - 1)
        self.assertTrue(torch.equal(dst.cpu(), src.cpu()))


class TestTrunkSizeConfiguration(unittest.TestCase):
    """Tests for the four independent trunk-size knobs (no GPU required)."""

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def test_defaults_are_the_shared_default(self) -> None:
        """All four knobs start at _DEFAULT_CHUNK_SIZE_BYTES (32 MiB)."""
        self.assertEqual(_DEFAULT_CHUNK_SIZE_BYTES, 32 * 1024**2)
        self.assertEqual(
            MemoryStashingManager._embedding_stash_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._embedding_restore_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_stash_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_restore_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )

    def test_embedding_and_optimizer_are_independent(self) -> None:
        """Setting one use case must not disturb the other."""
        MemoryStashingManager.set_embedding_trunk_size(64 * 1024**2, 64 * 1024**2)
        MemoryStashingManager.set_optimizer_trunk_size(128 * 1024**2, 128 * 1024**2)

        self.assertEqual(
            MemoryStashingManager._embedding_stash_chunk_size_bytes, 64 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._embedding_restore_chunk_size_bytes, 64 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_stash_chunk_size_bytes, 128 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_restore_chunk_size_bytes, 128 * 1024**2
        )

    def test_stash_and_restore_directions_are_independent(self) -> None:
        """Within a use case, each direction is set separately."""
        MemoryStashingManager.set_embedding_trunk_size(
            stash_size_bytes=8 * 1024**2, restore_size_bytes=64 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._embedding_stash_chunk_size_bytes, 8 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._embedding_restore_chunk_size_bytes, 64 * 1024**2
        )

    def test_omitted_direction_is_left_untouched(self) -> None:
        """``None`` means 'leave as is', so one direction can be tuned alone."""
        MemoryStashingManager.set_optimizer_trunk_size(4 * 1024**2, 4 * 1024**2)
        MemoryStashingManager.set_optimizer_trunk_size(stash_size_bytes=16 * 1024**2)

        self.assertEqual(
            MemoryStashingManager._optimizer_stash_chunk_size_bytes, 16 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_restore_chunk_size_bytes, 4 * 1024**2
        )

    def test_set_trunk_size_sets_every_knob(self) -> None:
        """The set-both shortcut still applies to all four."""
        MemoryStashingManager.set_trunk_size(7 * 1024**2)
        self.assertEqual(
            MemoryStashingManager._embedding_stash_chunk_size_bytes, 7 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._embedding_restore_chunk_size_bytes, 7 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_stash_chunk_size_bytes, 7 * 1024**2
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_restore_chunk_size_bytes, 7 * 1024**2
        )

    def test_reset_restores_all_defaults(self) -> None:
        """reset() must clear every knob, not just one."""
        MemoryStashingManager.set_embedding_trunk_size(1, 2)
        MemoryStashingManager.set_optimizer_trunk_size(3, 4)

        MemoryStashingManager.reset()

        self.assertEqual(
            MemoryStashingManager._embedding_stash_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._embedding_restore_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_stash_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )
        self.assertEqual(
            MemoryStashingManager._optimizer_restore_chunk_size_bytes,
            _DEFAULT_CHUNK_SIZE_BYTES,
        )


class TestTrunkSizeWiring(unittest.TestCase):
    """Each stash path must reach chunked_copy_ with its own trunk size.

    Guards the wiring that makes the four knobs actually independent: embedding
    and optimizer stashing share ``_stash_tensors``, so a regression there would
    silently collapse all four back onto one value.
    """

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        # Distinct, deliberately small values so each call is attributable and
        # the chunk loop actually runs (rather than falling back to one copy_).
        self.emb_stash_bytes = 64 * 1024
        self.emb_restore_bytes = 16 * 1024
        self.opt_stash_bytes = 128 * 1024
        self.opt_restore_bytes = 8 * 1024
        MemoryStashingManager.set_embedding_trunk_size(
            stash_size_bytes=self.emb_stash_bytes,
            restore_size_bytes=self.emb_restore_bytes,
        )
        MemoryStashingManager.set_optimizer_trunk_size(
            stash_size_bytes=self.opt_stash_bytes,
            restore_size_bytes=self.opt_restore_bytes,
        )

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _record_chunked_copy(self, calls: List[Tuple[str, int]]) -> Any:
        """Patch chunked_copy_ to record (direction, chunk_size) and call through.

        Direction is read off the destination: a CPU dst is the D2H stash, a
        CUDA dst is the H2D restore.
        """
        real = chunked_copy_

        def recording(
            dst: torch.Tensor,
            src: torch.Tensor,
            chunk_size_bytes: int = 512 * 1024**2,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            calls.append(("h2d" if dst.is_cuda else "d2h", chunk_size_bytes))
            real(dst, src, chunk_size_bytes, *args, **kwargs)

        return patch(
            "torchrec.distributed.memory_stashing.chunked_copy_", new=recording
        )

    def test_embedding_stash_and_restore_use_the_embedding_sizes(self) -> None:
        weights = torch.randn(512, 512, device=self.device)  # 1 MiB
        original = weights.clone()
        inner = Mock()
        inner.weights_dev = weights
        emb_module = Mock()
        emb_module._emb_module = inner
        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = [emb_module]

        calls: List[Tuple[str, int]] = []
        with self._record_chunked_copy(calls):
            result = MemoryStashingManager.stash_embedding_weights(lookup)
            self.assertIsNotNone(result)
            assert result is not None
            await_restore, restore, _execute_stash = result
            restore(None)
            await_restore(None)
        torch.cuda.synchronize()

        self.assertEqual(
            calls, [("d2h", self.emb_stash_bytes), ("h2d", self.emb_restore_bytes)]
        )
        torch.testing.assert_close(weights, original, rtol=1e-05, atol=1e-08)

    def test_optimizer_stash_and_restore_use_the_optimizer_sizes(self) -> None:
        model = nn.Linear(4, 4).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
        param = next(model.parameters())
        state = torch.randn(512, 512, device=self.device)  # 1 MiB, over the threshold
        original = state.clone()
        optimizer.state[param] = {"exp_avg": state}

        calls: List[Tuple[str, int]] = []
        with self._record_chunked_copy(calls):
            await_restore, restore = MemoryStashingManager.stash_optimizer_state(
                optimizer
            )
            restore(None)
            await_restore(None)
        torch.cuda.synchronize()

        self.assertEqual(
            calls, [("d2h", self.opt_stash_bytes), ("h2d", self.opt_restore_bytes)]
        )
        torch.testing.assert_close(state, original, rtol=1e-05, atol=1e-08)

    def test_optimizer_slices_all_use_the_optimizer_sizes(self) -> None:
        """A multi-slice restore must not fall back to the shared default."""
        model = nn.Linear(4, 4).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
        params = list(model.parameters())
        for param in params[:2]:
            optimizer.state[param] = {
                "exp_avg": torch.randn(512, 512, device=self.device)
            }

        calls: List[Tuple[str, int]] = []
        with self._record_chunked_copy(calls):
            await_restore, restore = MemoryStashingManager.stash_optimizer_state(
                optimizer, num_slices=2
            )
            restore(None)
            await_restore(None)
        torch.cuda.synchronize()

        self.assertEqual(
            sorted(calls),
            sorted(
                [
                    ("d2h", self.opt_stash_bytes),
                    ("d2h", self.opt_stash_bytes),
                    ("h2d", self.opt_restore_bytes),
                    ("h2d", self.opt_restore_bytes),
                ]
            ),
        )


class TestCollectCudaTensorsSharded(unittest.TestCase):
    """``_collect_cuda_tensors_from_value`` must unwrap ShardedTensor / DTensor
    optimizer state into their local CUDA shard tensors instead of crashing on
    ``.is_cuda`` (which routes through their ``__torch_function__`` and raises).
    """

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if not dist.is_available():
            self.skipTest("torch.distributed not available")
        self.device = torch.device("cuda:0")
        self._created_pg = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="cpu:gloo,cuda:nccl",
                rank=0,
                world_size=1,
                init_method=f"file:///tmp/trec_memstash_pg_{os.getpid()}",
            )
            self._created_pg = True

    def tearDown(self) -> None:
        if self._created_pg and dist.is_initialized():
            dist.destroy_process_group()

    def test_collect_unwraps_sharded_tensor(self) -> None:
        # 1024 * 512 * 4 bytes = 2MB, above the 1MB stash threshold.
        local = torch.randn(1024, 512, device=self.device)
        shard = Shard.from_tensor_and_offsets(local, shard_offsets=[0, 0], rank=0)
        st = init_from_local_shards([shard], 1024, 512)

        collected = _collect_cuda_tensors_from_value(st)

        self.assertEqual(len(collected), 1)
        self.assertTrue(collected[0].is_cuda)
        self.assertEqual(collected[0].data_ptr(), local.data_ptr())

    def test_collect_sharded_tensor_in_optimizer_state_dict(self) -> None:
        # Mirrors the real failure: a sharded optimizer-state tensor nested in
        # the per-param state dict, as iterated by ``stash_optimizer_state``.
        local = torch.randn(1024, 512, device=self.device)
        shard = Shard.from_tensor_and_offsets(local, shard_offsets=[0, 0], rank=0)
        st = init_from_local_shards([shard], 1024, 512)
        state_value = {"exp_avg": st, "step": torch.tensor(1)}

        collected = _collect_cuda_tensors_from_value(state_value)

        # exp_avg (sharded, 2MB) is collected; step (tiny CPU scalar) is skipped.
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0].data_ptr(), local.data_ptr())

    def test_collect_unwraps_dtensor(self) -> None:
        mesh = DeviceMesh("cuda", [0])
        # 2MB, above the 1MB stash threshold.
        local = torch.randn(1024, 512, device=self.device)
        # Wrap the already-local tensor as a Replicate DTensor without a
        # broadcast collective; distribute_tensor's broadcast needs an NCCL
        # comm that cannot bootstrap in the single-host test sandbox.
        dt = DTensor.from_local(local, mesh, [Replicate()], run_check=False)

        collected = _collect_cuda_tensors_from_value(dt)

        self.assertEqual(len(collected), 1)
        self.assertTrue(collected[0].is_cuda)


class TestPartitionTensorsIntoSlices(unittest.TestCase):
    """Tests for the byte-balanced slice partitioning helper (CUDA-free)."""

    def test_single_slice_returns_all_tensors(self) -> None:
        tensors = [torch.empty(100), torch.empty(200)]
        slices = _partition_tensors_into_slices(tensors, num_slices=1)
        self.assertEqual(len(slices), 1)
        # num_slices <= 1 returns the original list unmodified.
        self.assertIs(slices[0], tensors)

    def test_nonpositive_slices_returns_all_tensors(self) -> None:
        tensors = [torch.empty(100)]
        slices = _partition_tensors_into_slices(tensors, num_slices=0)
        self.assertEqual(len(slices), 1)
        self.assertIs(slices[0], tensors)

    def test_empty_tensor_list_returns_empty(self) -> None:
        self.assertEqual(_partition_tensors_into_slices([], num_slices=4), [])

    def test_partition_covers_every_tensor_exactly_once(self) -> None:
        sizes = [100, 200, 300, 400, 500, 600, 700, 800]
        tensors = [torch.empty(s, dtype=torch.float32) for s in sizes]
        slices = _partition_tensors_into_slices(tensors, num_slices=4)
        self.assertEqual(len(slices), 4)
        flat = [t for one_slice in slices for t in one_slice]
        self.assertCountEqual(
            [t.data_ptr() for t in flat],
            [t.data_ptr() for t in tensors],
        )

    def test_partition_is_byte_balanced(self) -> None:
        sizes = [100, 200, 300, 400, 500, 600, 700, 800]
        tensors = [torch.empty(s, dtype=torch.float32) for s in sizes]
        slices = _partition_tensors_into_slices(tensors, num_slices=4)
        bin_bytes = [
            sum(t.numel() * t.element_size() for t in one_slice) for one_slice in slices
        ]
        # Greedy LPT keeps bins within a tensor's worth of each other.
        self.assertLessEqual(max(bin_bytes) - min(bin_bytes), 800 * 4)

    def test_shared_storage_tensors_stay_in_same_slice(self) -> None:
        # Two views of one storage must never be split across slices (a
        # resize_(0)/resize_(size) pair would otherwise corrupt the buffer).
        base = torch.empty(1000, dtype=torch.float32)
        view_a = base[:500]
        view_b = base[500:]
        other = torch.empty(4000, dtype=torch.float32)
        tensors = [view_a, other, view_b]
        slices = _partition_tensors_into_slices(tensors, num_slices=2)
        slice_of_a = next(
            i for i, s in enumerate(slices) if any(t is view_a for t in s)
        )
        slice_of_b = next(
            i for i, s in enumerate(slices) if any(t is view_b for t in s)
        )
        self.assertEqual(slice_of_a, slice_of_b)

    def test_fewer_groups_than_requested_slices(self) -> None:
        tensors = [torch.empty(100), torch.empty(200)]
        slices = _partition_tensors_into_slices(tensors, num_slices=5)
        # Bounded by the number of distinct storage groups.
        self.assertEqual(len(slices), 2)


class TestStashOptimizerStateSliced(unittest.TestCase):
    """Tests for gradual (sliced) optimizer-state stash/restore."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _adam_with_state(self) -> torch.optim.Optimizer:
        # nn.Linear(512, 512): weight is exactly 1MB so Adam keeps two large
        # state tensors (exp_avg, exp_avg_sq) -> the state forms 2 slices.
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
        x = torch.randn(32, 512, device=self.device)
        model(x).sum().backward()
        optimizer.step()
        return optimizer

    def _clone_state(
        self, optimizer: torch.optim.Optimizer
    ) -> Dict[Any, Dict[str, torch.Tensor]]:
        original: Dict[Any, Dict[str, torch.Tensor]] = {}
        for param, state in optimizer.state.items():
            if isinstance(state, dict):
                original[param] = {
                    k: v.clone()
                    for k, v in state.items()
                    if isinstance(v, torch.Tensor)
                }
        return original

    def _assert_restored(
        self,
        optimizer: torch.optim.Optimizer,
        original: Dict[Any, Dict[str, torch.Tensor]],
    ) -> None:
        for param, state in optimizer.state.items():
            if param in original and isinstance(state, dict):
                for key, value in state.items():
                    if key in original[param]:
                        self.assertTrue(
                            torch.allclose(value, original[param][key]),
                            f"State {key} not restored correctly",
                        )

    def test_budget_applies_before_slicing_on_worker(self) -> None:
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        shared, first, second, extra, small = [
            torch.full((size << 20,), size, dtype=torch.uint8, device=self.device)
            for size in (6, 3, 2, 2, 1)
        ]
        optimizer.state[param].update(
            nested=[shared, first, {"alias": shared[:1], "other": second}],
            extra=extra,
            small=small,
        )
        # 3 + 2 MiB fit. The other 2 MiB would exceed the shared budget;
        # the remaining 1 MiB slot is big enough for small but below the cutoff.
        await_restore, _ = MemoryStashingManager.stash_optimizer_state_threaded(
            optimizer,
            num_slices=2,
            min_stash_tensor_bytes=2 << 20,
            max_stash_bytes=6 << 20,
        ).result()
        self.assertTrue(shared.is_cuda and extra.is_cuda and small.is_cuda)
        self.assertTrue(first.is_cpu and second.is_cpu)
        MemoryStashingManager.restore_optimizer_state_next()
        self.assertTrue(first.is_cuda and second.is_cpu)
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)
        for tensor, size in zip(
            (shared, first, second, extra, small), (6, 3, 2, 2, 1), strict=True
        ):
            self.assertTrue(tensor.is_cuda)
            torch.testing.assert_close(tensor, torch.full_like(tensor, size))

    def test_zero_budget_keeps_state_resident(self) -> None:
        optimizer = self._adam_with_state()
        original = self._clone_state(optimizer)
        await_restore, _ = MemoryStashingManager.stash_optimizer_state(
            optimizer, num_slices=2, max_stash_bytes=0
        )
        self._assert_restored(optimizer, original)
        self.assertFalse(MemoryStashingManager._optimizer_state_restore_callbacks)
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)

    def test_sliced_stash_registers_one_callback_per_slice(self) -> None:
        optimizer = self._adam_with_state()
        MemoryStashingManager.stash_optimizer_state(optimizer, num_slices=2)
        self.assertEqual(
            len(MemoryStashingManager._optimizer_state_restore_callbacks), 2
        )

    def test_restore_optimizer_state_next_pops_one_slice(self) -> None:
        optimizer = self._adam_with_state()
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(
            optimizer, num_slices=2
        )
        callbacks = MemoryStashingManager._optimizer_state_restore_callbacks
        self.assertEqual(len(callbacks), 2)
        MemoryStashingManager.restore_optimizer_state_next()
        self.assertEqual(len(callbacks), 1)
        MemoryStashingManager.restore_optimizer_state_next()
        self.assertEqual(len(callbacks), 0)
        # Popping again with an empty stack is a safe no-op.
        MemoryStashingManager.restore_optimizer_state_next()
        self.assertEqual(len(callbacks), 0)
        await_restore(None)

    def test_pop_all_restores_remaining_slices(self) -> None:
        optimizer = self._adam_with_state()
        original = self._clone_state(optimizer)
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(
            optimizer, num_slices=2
        )
        # Drive one slice via the per-hook path, the rest via the pop-all guard.
        MemoryStashingManager.restore_optimizer_state_next()
        self.assertEqual(
            len(MemoryStashingManager._optimizer_state_restore_callbacks), 1
        )
        MemoryStashingManager.restore_optimizer_state()
        self.assertEqual(
            len(MemoryStashingManager._optimizer_state_restore_callbacks), 0
        )
        await_restore(None)
        torch.cuda.synchronize()
        self._assert_restored(optimizer, original)

    def test_sliced_round_trip_matches_original(self) -> None:
        optimizer = self._adam_with_state()
        original = self._clone_state(optimizer)
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(
            optimizer, num_slices=2
        )
        # All large state tensors should be freed after the sliced stash.
        for _param, state in optimizer.state.items():
            if isinstance(state, dict):
                for value in state.values():
                    if (
                        isinstance(value, torch.Tensor)
                        and value.is_cuda
                        and value.numel() * value.element_size() >= 1024 * 1024
                    ):
                        self.assertEqual(value.untyped_storage().size(), 0)
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)
        torch.cuda.synchronize()
        self._assert_restored(optimizer, original)

    def test_sliced_optimizer_step_works_after_restore(self) -> None:
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
        x = torch.randn(32, 512, device=self.device)
        model(x).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        weights_before = model.weight.detach().clone()
        await_restore, _restore = MemoryStashingManager.stash_optimizer_state(
            optimizer, num_slices=2
        )
        MemoryStashingManager.restore_optimizer_state()
        await_restore(None)
        # Another training step after the sliced restore must update weights.
        model(torch.randn(32, 512, device=self.device)).sum().backward()
        optimizer.step()
        self.assertFalse(
            torch.allclose(model.weight, weights_before),
            "Weights should change after optimizer step",
        )


class TestRestoreOnDefaultStream(unittest.TestCase):
    """Tests for which stream's pool a restore allocates its HBM from."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        self.side_stream = torch.cuda.Stream(device=self.device)

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    # Returns the stream of the allocator segment holding the tensor's storage
    def _segment_stream(self, tensor: torch.Tensor) -> int:
        ptr = tensor.data_ptr()
        for segment in torch.cuda.memory_snapshot():
            if segment["address"] <= ptr < segment["address"] + segment["total_size"]:
                return segment["stream"]
        self.fail("restored tensor is not in any allocator segment")

    # Stashes Adam state on stash_stream, restores it from the side stream, and
    # returns exp_avg
    def _restore_from_side_stream(
        self, stash_stream: torch.cuda.Stream, threaded: bool = False
    ) -> torch.Tensor:
        model = nn.Linear(512, 512).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, foreach=True)
        model(torch.randn(32, 512, device=self.device)).sum().backward()
        optimizer.step()
        torch.cuda.synchronize()
        original = {
            k: v.clone()
            for k, v in optimizer.state[model.weight].items()
            if isinstance(v, torch.Tensor)
        }
        with torch.cuda.stream(stash_stream):
            if threaded:
                await_restore, _restore = (
                    MemoryStashingManager.stash_optimizer_state_threaded(
                        optimizer
                    ).result()
                )
            else:
                await_restore, _restore = MemoryStashingManager.stash_optimizer_state(
                    optimizer
                )
        torch.cuda.synchronize()
        # Restore hooks fire inside backward on a side stream, e.g. FSDP's
        # reduce-scatter stream
        with torch.cuda.stream(self.side_stream):
            MemoryStashingManager.restore_optimizer_state()
            await_restore(None)
        torch.cuda.synchronize()

        state = optimizer.state[model.weight]
        for key, value in original.items():
            self.assertTrue(torch.allclose(state[key], value), f"{key} not restored")
        return state["exp_avg"]

    def test_restore_allocates_on_the_default_stream(self) -> None:
        default_stream = torch.cuda.default_stream(self.device)
        exp_avg = self._restore_from_side_stream(default_stream)
        self.assertEqual(self._segment_stream(exp_avg), default_stream.cuda_stream)

    def test_stash_on_another_stream_still_restores_on_the_default_stream(
        self,
    ) -> None:
        train_stream = torch.cuda.Stream(device=self.device)
        exp_avg = self._restore_from_side_stream(train_stream)
        self.assertEqual(
            self._segment_stream(exp_avg),
            torch.cuda.default_stream(self.device).cuda_stream,
        )

    def test_threaded_stash_restores_on_the_default_stream(self) -> None:
        train_stream = torch.cuda.Stream(device=self.device)
        exp_avg = self._restore_from_side_stream(train_stream, threaded=True)
        self.assertEqual(
            self._segment_stream(exp_avg),
            torch.cuda.default_stream(self.device).cuda_stream,
        )


class TestRestoreStashedSyncTensors(unittest.TestCase):
    """Tests for DMPCollection._restore_stashed_sync_tensors (the 2D-sync IMA fix).

    The helper restores any memory-stashed TBE weight / optimizer tensors back
    to HBM before DMPCollection.sync()'s allreduce, so the collective never
    reads freed memory (cudaErrorIllegalAddress). It is gated to be a no-op when
    stashing is disabled or the tensors are already resident.
    """

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _call_helper(
        self,
        ctx: object,
        include_optimizer_state: bool = True,
    ) -> None:
        # The method does not use `self`, so None is fine for this unit test.
        # pyre-ignore[6]: None self (unused) + SimpleNamespace ctx are test stubs.
        DMPCollection._restore_stashed_sync_tensors(None, ctx, include_optimizer_state)

    def _stash(self, tensor: torch.Tensor) -> None:
        """Stash a tensor via the embedding path (registers global restore)."""
        inner = Mock()
        inner.weights_dev = tensor
        emb = Mock()
        emb._emb_module = inner
        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = [emb]
        self.assertIsNotNone(MemoryStashingManager.stash_embedding_weights(lookup))

    def test_restores_stashed_weight_before_sync(self) -> None:
        """A stashed sync weight view is restored bit-exact before the allreduce."""
        # ``weights_dev`` is the TBE weight slab that EMS stashes; ``sync_view``
        # mirrors the separate per-table tensor DMPCollection caches from
        # ``split_embedding_weights()`` -- a view sharing weights_dev's storage.
        weights_dev = torch.randn(256, 128, device=self.device)
        original = weights_dev.clone()
        sync_view = weights_dev.detach().view(-1)

        self._stash(weights_dev)
        # EMS re-points weights_dev to CPU, but the sync view keeps the original
        # (now freed) CUDA storage -- exactly the signal the helper detects.
        self.assertTrue(sync_view.is_cuda)
        self.assertEqual(sync_view.untyped_storage().size(), 0)

        ctx = SimpleNamespace(
            weights_by_dtype={sync_view.dtype: [sync_view]},
            optimizer_tensors_by_dtype={},
        )
        self._call_helper(ctx)
        torch.cuda.synchronize()

        # Restored to HBM and bit-exact, so a subsequent allreduce is safe.
        self.assertGreater(sync_view.untyped_storage().size(), 0)
        torch.testing.assert_close(
            sync_view.view(256, 128), original, rtol=1e-05, atol=1e-08
        )

    def test_restores_stashed_optimizer_tensor(self) -> None:
        """A stashed optimizer sync tensor view is also restored."""
        # ``momentum_dev`` is the fused-optimizer slab that EMS stashes;
        # ``sync_view`` mirrors the per-table tensor DMPCollection caches from
        # ``get_optimizer_state()["sum"]`` -- a view sharing momentum_dev's
        # storage. Stash through _stash_tensors and register on the optimizer
        # callback stack directly to mirror optimizer stashing.
        momentum_dev = torch.randn(512, 512, device=self.device)
        original = momentum_dev.clone()
        sync_view = momentum_dev.detach().view(-1)

        _await, restore, _exec = MemoryStashingManager._stash_tensors(
            [momentum_dev], use_case="activation"
        )
        MemoryStashingManager._optimizer_state_restore_callbacks.append(restore)
        # The sync view keeps the original (now freed) CUDA storage.
        self.assertTrue(sync_view.is_cuda)
        self.assertEqual(sync_view.untyped_storage().size(), 0)

        ctx = SimpleNamespace(
            weights_by_dtype={},
            optimizer_tensors_by_dtype={sync_view.dtype: [sync_view]},
        )
        self._call_helper(ctx)
        torch.cuda.synchronize()

        self.assertGreater(sync_view.untyped_storage().size(), 0)
        torch.testing.assert_close(
            sync_view.view(512, 512), original, rtol=1e-05, atol=1e-08
        )

    def test_noop_when_tensors_resident(self) -> None:
        """Steady state (tensors resident): no-op, data untouched, no extra IO."""
        weight = torch.randn(64, 64, device=self.device)
        original = weight.clone()
        ctx = SimpleNamespace(
            weights_by_dtype={weight.dtype: [weight]},
            optimizer_tensors_by_dtype={},
        )
        self._call_helper(ctx)
        torch.cuda.synchronize()
        self.assertGreater(weight.untyped_storage().size(), 0)
        torch.testing.assert_close(weight, original, rtol=1e-05, atol=1e-08)

    def test_noop_when_stashing_disabled(self) -> None:
        """When stashing is disabled the helper returns before touching streams."""
        MemoryStashingManager.reset()
        self.assertFalse(MemoryStashingManager.is_enabled())
        weight = torch.randn(32, 32, device=self.device)
        ctx = SimpleNamespace(
            weights_by_dtype={weight.dtype: [weight]},
            optimizer_tensors_by_dtype={},
        )
        # Must not raise (e.g. from h2d_stream() asserting an unset stream).
        self._call_helper(ctx)


class TestCheckpointWhileStashed(unittest.TestCase):
    """Repro for the checkpoint-while-stashed corruption path.

    When a DCP checkpoint is captured between steps (dense optimizer state stashed
    to CPU, GPU storage ``resize_(0)``'d), the stager must read the correct
    pre-stash values via ``staged_cpu_view_for``. If the redirect misses, DCP
    reads a freed CUDA storage -> corrupt optimizer state is persisted -> the
    model diverges (NE spike) when the job resumes from that checkpoint.
    """

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        if not dist.is_available():
            self.skipTest("torch.distributed not available")
        self.device = torch.device("cuda:0")
        self._created_pg = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="cpu:gloo,cuda:nccl",
                rank=0,
                world_size=1,
                init_method=f"file:///tmp/trec_memstash_ckpt_pg_{os.getpid()}",
            )
            self._created_pg = True
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))

    def tearDown(self) -> None:
        MemoryStashingManager.reset()
        if self._created_pg and dist.is_initialized():
            dist.destroy_process_group()

    def test_dcp_redirect_plain_tensor(self) -> None:
        """Baseline: a stashed plain CUDA tensor is readable via the redirect.

        Faithfully models DCP: the stager holds a SEPARATE view that keeps
        referencing the GPU storage, so when the stash swaps ``tensor.data`` to
        CPU and ``resize_(0)``'s the GPU storage, the captured view points at the
        freed storage the redirect is keyed on.
        """
        tensor = torch.randn(1024, 512, device=self.device)  # 2 MiB
        original = tensor.detach().clone()
        captured = tensor.detach().view_as(tensor)  # separate view, shares GPU storage

        MemoryStashingManager._stash_tensors([tensor], use_case="activation")
        self.assertEqual(captured.untyped_storage().size(), 0)  # GPU storage freed

        cpu_src = MemoryStashingManager.staged_cpu_view_for(captured)
        self.assertIsNotNone(cpu_src)
        assert cpu_src is not None
        torch.testing.assert_close(cpu_src, original.cpu())

    def test_budgeted_dtensor_checkpoint_only_redirects_selected_state(self) -> None:
        mesh = DeviceMesh("cuda", [0])
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        moments = [
            DTensor.from_local(
                torch.randn(rows, 512, device=self.device),
                mesh,
                [Replicate()],
                run_check=False,
            )
            for rows in (512, 1024, 1536)
        ]
        optimizer.state[param] = {"moments": moments}
        captured = [moment.to_local() for moment in moments]
        originals = [t.clone() for t in captured]
        wait, _ = MemoryStashingManager.stash_optimizer_state(
            optimizer, min_stash_tensor_bytes=2 << 20, max_stash_bytes=4 << 20
        )
        for t in captured[:2]:
            self.assertIsNone(MemoryStashingManager.staged_cpu_view_for(t))
            self.assertGreater(t.untyped_storage().nbytes(), 0)
        self.assertEqual(captured[2].untyped_storage().nbytes(), 0)
        staged = MemoryStashingManager.staged_cpu_view_for(captured[2])
        self.assertIsNotNone(staged)
        torch.testing.assert_close(staged, originals[2].cpu())
        MemoryStashingManager.restore_optimizer_state()
        wait(None)
        for t, expected in zip(captured, originals, strict=True):
            self.assertTrue(torch.equal(t, expected))
            self.assertIsNone(MemoryStashingManager.staged_cpu_view_for(t))

    def test_cutoff_redirects_only_eligible_dtensor_state(self) -> None:
        mesh = DeviceMesh("cuda", [0])
        param = nn.Parameter(torch.ones(1, device=self.device))
        optimizer = torch.optim.SGD([param], lr=0.1, foreach=True)
        moments = [
            DTensor.from_local(
                torch.randn(rows, 512, device=self.device),
                mesh,
                [Replicate()],
                run_check=False,
            )
            for rows in (512, 1024)
        ]
        optimizer.state[param] = {"moments": moments}
        small, large = (t.to_local() for t in moments)
        expected = large.clone()
        wait, _ = MemoryStashingManager.stash_optimizer_state_threaded(
            optimizer, min_stash_tensor_bytes=2 << 20
        ).result()
        self.assertIsNone(MemoryStashingManager.staged_cpu_view_for(small))
        self.assertEqual(small.untyped_storage().nbytes(), 1 << 20)
        self.assertEqual(large.untyped_storage().nbytes(), 0)
        staged = MemoryStashingManager.staged_cpu_view_for(large)
        self.assertIsNotNone(staged)
        torch.testing.assert_close(staged, expected.cpu())
        MemoryStashingManager.restore_optimizer_state()
        wait(None)
        self.assertTrue(torch.equal(large, expected))
        self.assertIsNone(MemoryStashingManager.staged_cpu_view_for(large))

    def test_dcp_redirect_dtensor_state(self) -> None:
        """Shampoo-style DTensor optimizer state must round-trip through a
        checkpoint captured while the state is stashed."""
        mesh = DeviceMesh("cuda", [0])
        local = torch.randn(1024, 512, device=self.device)
        original = local.detach().clone()
        dtensor = distribute_tensor(local, mesh, [Replicate()])

        # The DCP planner reads a DTensor state value via its local shard.
        collected = _collect_cuda_tensors_from_value(dtensor)
        self.assertEqual(len(collected), 1)
        captured_local = dtensor.to_local()

        MemoryStashingManager._stash_tensors(collected, use_case="activation")

        cpu_src = MemoryStashingManager.staged_cpu_view_for(captured_local)
        self.assertIsNotNone(
            cpu_src,
            "DCP redirect missed the stashed DTensor local shard; the checkpoint "
            "would read freed CUDA memory -> corrupt optimizer state on resume.",
        )
        assert cpu_src is not None
        torch.testing.assert_close(cpu_src, original.cpu())

    def test_dcp_redirect_noncontiguous_tensor(self) -> None:
        """A non-contiguous stashed tensor must round-trip through the redirect.

        ``chunked_copy_`` fills the pinned buffer, but ``staged_cpu_view_for``
        reconstructs the view with the ORIGINAL (non-contiguous) stride over that
        buffer. If the buffer is laid out contiguously while the view is rebuilt
        with the transposed stride, the checkpoint reads transposed/garbage values.
        """
        base = torch.randn(512, 1024, device=self.device)  # 2 MiB
        noncontig = base.t()  # transposed view: non-contiguous, shares storage
        self.assertFalse(noncontig.is_contiguous())
        original = noncontig.detach().clone()  # logical values, contiguous copy
        captured = noncontig.detach()  # separate view sharing the GPU storage

        MemoryStashingManager._stash_tensors([noncontig], use_case="activation")

        cpu_src = MemoryStashingManager.staged_cpu_view_for(captured)
        self.assertIsNotNone(cpu_src)
        assert cpu_src is not None
        torch.testing.assert_close(cpu_src, original.cpu())

    def test_stash_restore_noncontiguous_tensor(self) -> None:
        """Full stash->restore round-trip must preserve a non-contiguous tensor's
        logical values."""
        base = torch.randn(512, 1024, device=self.device)  # 2 MiB
        noncontig = base.t()
        self.assertFalse(noncontig.is_contiguous())
        original = noncontig.detach().clone()

        await_restore, restore, _ = MemoryStashingManager._stash_tensors(
            [noncontig], use_case="activation"
        )
        restore(None)
        await_restore(None)

        self.assertTrue(noncontig.is_cuda)
        torch.testing.assert_close(noncontig, original, rtol=1e-05, atol=1e-08)

    def test_dcp_redirect_shampoo_like_noncontiguous_state(self) -> None:
        """End-to-end via the real collect path: a Shampoo-style non-contiguous
        state tensor (a strided view, as produced by DistributedShampoo's
        ``torch.split(...).view(...)`` blocked buffers) stored in ``optimizer.state``,
        collected by ``_collect_cuda_tensors_from_value`` and stashed, must survive
        a checkpoint read via the DCP redirect.
        """
        backing = torch.randn(512, 1024, device=self.device)
        state_tensor = backing.t()  # non-contiguous 1024x512 view, 2 MiB > 1 MiB
        self.assertFalse(state_tensor.is_contiguous())
        state_value = {"exp_avg": state_tensor, "step": torch.tensor(1)}

        collected = _collect_cuda_tensors_from_value(state_value)
        self.assertEqual(len(collected), 1)
        original = collected[0].detach().clone()
        captured = collected[0].detach()  # separate view for the DCP stager

        MemoryStashingManager._stash_tensors(collected, use_case="activation")

        cpu_src = MemoryStashingManager.staged_cpu_view_for(captured)
        self.assertIsNotNone(
            cpu_src,
            "DCP redirect missed the stashed non-contiguous Shampoo-like state.",
        )
        assert cpu_src is not None
        torch.testing.assert_close(cpu_src, original.cpu())


class TestResolveStashWeights(unittest.TestCase):
    """The runtime seam that decides which tables stash: resolve_stash_weights and
    the planner-selection set/get. This is the code path that keeps every rank's
    stashed set identical, so it needs direct coverage."""

    def setUp(self) -> None:
        MemoryStashingManager.reset()

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _config(self, stash_weights: bool) -> Mock:
        cfg = Mock()
        cfg.stash_weights = stash_weights
        return cfg

    def test_default_falls_back_to_config_flag(self) -> None:
        # No planner selection -> resolve from the per-table config flag.
        self.assertIsNone(MemoryStashingManager.get_stashed_tables())
        self.assertTrue(
            MemoryStashingManager.resolve_stash_weights("t", self._config(True))
        )
        self.assertFalse(
            MemoryStashingManager.resolve_stash_weights("t", self._config(False))
        )

    def test_config_missing_flag_defaults_false(self) -> None:
        cfg = Mock(spec=[])  # no stash_weights attribute
        self.assertFalse(MemoryStashingManager.resolve_stash_weights("t", cfg))

    def test_selection_overrides_config_by_membership(self) -> None:
        MemoryStashingManager.set_stashed_tables({"a", "b"})
        self.assertEqual(MemoryStashingManager.get_stashed_tables(), {"a", "b"})
        # Membership decides, regardless of the config flag.
        self.assertTrue(
            MemoryStashingManager.resolve_stash_weights("a", self._config(False))
        )
        self.assertFalse(
            MemoryStashingManager.resolve_stash_weights("c", self._config(True))
        )

    def test_empty_selection_stashes_nothing(self) -> None:
        # An empty (non-None) set means "stash no tables", overriding the config.
        MemoryStashingManager.set_stashed_tables(set())
        self.assertFalse(
            MemoryStashingManager.resolve_stash_weights("a", self._config(True))
        )

    def test_reset_clears_selection(self) -> None:
        MemoryStashingManager.set_stashed_tables({"a"})
        MemoryStashingManager.reset()
        self.assertIsNone(MemoryStashingManager.get_stashed_tables())
        # Back to config fallback after reset.
        self.assertTrue(
            MemoryStashingManager.resolve_stash_weights("a", self._config(True))
        )


class TestNoPerIterationLogging(unittest.TestCase):
    """Steady-state stash/restore cycles must not log.

    Every call here runs once per iteration (per lookup, per slice) on the
    training thread, mostly inside forward/backward hooks. Logging from them
    on every iteration stalls the CPU that launches the next kernels: an
    uncapped ``logger.info`` on the stash path once added 30+ ms per
    iteration. Events are allowed only while warming up or when a value
    changes, through the bounded helpers.
    """

    _NUM_STEADY_CYCLES = 5

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        MemoryStashingManager.set_streams(torch.cuda.Stream(device=self.device))
        patcher = patch("torchrec.distributed.memory_stashing.log_ems_event")
        self.log_ems_event: Mock = patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self) -> None:
        MemoryStashingManager.reset()

    def _lookup(self, weights: torch.Tensor) -> Mock:
        inner = Mock()
        inner.weights_dev = weights
        emb_module = Mock()
        emb_module._emb_module = inner
        lookup = Mock(spec=["_emb_modules"])
        lookup._emb_modules = [emb_module]
        return lookup

    def _optimizer(self, optimizer_cls: type) -> torch.optim.Optimizer:
        model = nn.Linear(512, 512).to(self.device)
        optimizer = optimizer_cls(model.parameters(), lr=0.001)
        model(torch.randn(8, 512, device=self.device)).sum().backward()
        optimizer.step()
        return optimizer

    def _assert_steady_state_is_silent(self, cycle: Any) -> None:
        cycle()  # warm-up: first-cycle events are expected.
        self.log_ems_event.reset_mock()
        with self.assertNoLogs("torchrec.distributed.memory_stashing", level="INFO"):
            for _ in range(self._NUM_STEADY_CYCLES):
                cycle()
        self.assertEqual(self.log_ems_event.call_args_list, [])

    def test_embedding_stash_restore(self) -> None:
        lookups = [
            self._lookup(torch.ones((100, 64), device=self.device)),
            self._lookup(torch.ones((50, 32), device=self.device)),
        ]

        def cycle() -> None:
            for lookup in lookups:
                MemoryStashingManager.stash_embedding_weights(lookup, caller="EBC")
            MemoryStashingManager.restore_embedding_weights()

        self._assert_steady_state_is_silent(cycle)

    def test_delayed_embedding_stash_restore(self) -> None:
        MemoryStashingManager.set_delay_stash(True)
        lookup = self._lookup(torch.ones((100, 64), device=self.device))

        def cycle() -> None:
            MemoryStashingManager.stash_embedding_weights(lookup)
            MemoryStashingManager.execute_pending_stashes()
            MemoryStashingManager.restore_embedding_weights()

        self._assert_steady_state_is_silent(cycle)

    def test_optimizer_stash_restore(self) -> None:
        optimizer = self._optimizer(torch.optim.Adam)

        def cycle() -> None:
            MemoryStashingManager.stash_optimizer_state(optimizer)
            MemoryStashingManager.restore_optimizer_state()

        self._assert_steady_state_is_silent(cycle)

    def test_sliced_optimizer_stash_restore(self) -> None:
        optimizer = self._optimizer(torch.optim.Adam)

        def cycle() -> None:
            MemoryStashingManager.stash_optimizer_state(optimizer, num_slices=2)
            MemoryStashingManager.restore_optimizer_state_next()
            MemoryStashingManager.restore_optimizer_state_next()

        self._assert_steady_state_is_silent(cycle)


# Functions in memory_stashing.py that run once per process, not per iteration.
_SETUP_FUNCTIONS: frozenset[str] = frozenset(
    {"set_streams", "reset", "log_memory_stashing_config", "_log_stashing_config"}
)
# The only functions allowed to emit events; each bounds how often it logs.
_BOUNDED_EMITTERS: frozenset[str] = frozenset({"_log_once", "_log_cycle_summary"})
_EAGER_LOGGER_METHODS: frozenset[str] = frozenset(
    {"info", "warning", "warn", "error", "exception", "critical", "log"}
)


def _hot_path_logging_violations(source: str) -> List[str]:
    """Return logging calls in ``source`` that could run on every iteration.

    Every function and method counts as hot path unless it is listed in
    ``_SETUP_FUNCTIONS`` or ``_BOUNDED_EMITTERS``, so a newly added method is
    checked by default. Flags stdlib logger calls at INFO and above,
    ``capped_logger`` calls, ``print``, direct ``log_*`` event helpers, and
    ``logger.debug`` with an f-string (formatted even when DEBUG is off).
    """
    tree = ast.parse(source)
    functions: List[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions.append(node)
        elif isinstance(node, ast.ClassDef):
            functions.extend(n for n in node.body if isinstance(n, ast.FunctionDef))

    violations: List[str] = []
    for function in functions:
        if function.name in _SETUP_FUNCTIONS | _BOUNDED_EMITTERS:
            continue
        for call in ast.walk(function):
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                owner, method = func.value.id, func.attr
                eager = owner == "capped_logger" or (
                    owner in ("logger", "logging") and method in _EAGER_LOGGER_METHODS
                )
                eager_debug = method == "debug" and any(
                    isinstance(arg, ast.JoinedStr) for arg in call.args
                )
                if eager or eager_debug:
                    violations.append(f"{function.name}:{call.lineno} {owner}.{method}")
            elif isinstance(func, ast.Name) and (
                func.id == "print" or func.id.startswith("log_")
            ):
                violations.append(f"{function.name}:{call.lineno} {func.id}")
    return violations


class TestHotPathLoggingGuard(unittest.TestCase):
    """Statically keep per-iteration logging out of memory_stashing.py."""

    def test_memory_stashing_has_no_hot_path_logging(self) -> None:
        source = inspect.getsource(memory_stashing)
        self.assertEqual(
            _hot_path_logging_violations(source),
            [],
            "Stash/restore code runs every iteration. Emit events through "
            "_log_once / _log_cycle_summary, or use logger.debug with lazy "
            "%-style arguments.",
        )

    def test_guard_flags_the_per_call_logger_pattern(self) -> None:
        source = """
class MemoryStashingManager:
    def stash_embedding_weights(cls, lookup):
        logger.info(f"collected {len(lookup)} tensors")
        capped_logger.info("collected")
        log_ems_event("ems_collected", {})
        logger.debug(f"cheap? {lookup}")
        logger.debug("lazy %s", lookup)

    def set_streams(cls):
        logger.info("streams initialized")
"""
        self.assertEqual(
            [v.split(" ")[1] for v in _hot_path_logging_violations(source)],
            ["logger.info", "capped_logger.info", "log_ems_event", "logger.debug"],
        )


if __name__ == "__main__":
    unittest.main()
