#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import socket
import unittest
from typing import Callable, cast
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchrec.optim.clipping as clipping_mod
from torch import nn
from torch.autograd import Variable
from torch.distributed._tensor.api import DTensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard
from torchrec.optim.clipping import (
    _batch_cal_norm,
    _coalesce_contiguous_base_tensors,
    _compute_total_norm,
    _get_grads,
    GradientClipping,
    GradientClippingOptimizer,
)
from torchrec.optim.test_utils import DummyKeyedOptimizer


class TestGradientClippingOptimizer(unittest.TestCase):
    def test_clip_all_gradients_norm(self) -> None:
        # Clip all gradients to zero
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=0.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([1.0, 2.0])
        gradient_clipping_optimizer.step()

        torch.testing.assert_close(
            param_1.grad, torch.tensor([0.0, 0.0]), rtol=0, atol=0
        )

    def test_clip_no_gradients_norm(self) -> None:
        # gradients are too small to be clipped
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=1.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([0.5, 0.5])
        gradient_clipping_optimizer.step()

        torch.testing.assert_close(
            param_1.grad, torch.tensor([0.5, 0.5]), rtol=0, atol=0
        )

    def test_clip_partial_gradients_norm(self) -> None:
        # test partial clipping
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=1.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()

        param_1.grad = torch.tensor([2.0, 4.0])
        gradient_clipping_optimizer.step()

        norm = 2.0**2 + 4.0**2
        expected_grad = torch.tensor([2.0, 4.0]) * norm ** (-0.5)
        torch.testing.assert_close(param_1.grad, expected_grad, rtol=1e-05, atol=1e-08)

    def test_clip_partial_gradients_norm_multi_params(self) -> None:
        # test partial clipping
        max_gradient = 2.0
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([2.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1]}, {"params": [param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()

        param_1.grad = torch.tensor([2.0, 4.0])
        param_2.grad = torch.tensor([4.0, 8.0])

        gradient_clipping_optimizer.step()

        print(param_1.grad, param_2.grad)

        norm = (2.0**2 + 4.0**2 + 4.0**2 + 8.0**2) ** (-0.5)
        expected_grad_1 = torch.tensor([2.0, 4.0]) * norm * max_gradient
        expected_grad_2 = torch.tensor([4.0, 8.0]) * norm * max_gradient

        print(param_1.grad, param_2.grad, expected_grad_1, expected_grad_2)

        torch.testing.assert_close(
            param_1.grad, expected_grad_1, rtol=1e-05, atol=1e-08
        )
        torch.testing.assert_close(
            param_2.grad, expected_grad_2, rtol=1e-05, atol=1e-08
        )

    def test_clip_all_gradients_value(self) -> None:
        # Clip all gradients to zero
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=0, clipping=GradientClipping.VALUE
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([1.0, 2.0])
        gradient_clipping_optimizer.step()

        torch.testing.assert_close(
            param_1.grad, torch.tensor([0.0, 0.0]), rtol=0, atol=0
        )

    def test_clip_no_gradients_value(self) -> None:
        # gradients are too small to be clipped
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=1.0, clipping=GradientClipping.VALUE
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([0.5, 0.5])
        gradient_clipping_optimizer.step()

        torch.testing.assert_close(
            param_1.grad, torch.tensor([0.5, 0.5]), rtol=0, atol=0
        )

    def test_clip_gradients_value(self) -> None:
        # test partial clipping
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=1, clipping=GradientClipping.VALUE
        )

        gradient_clipping_optimizer.zero_grad()

        param_1.grad = torch.tensor([2.0, 4.0])
        gradient_clipping_optimizer.step()

        expected_grad = torch.tensor([1.0, 1.0])

        torch.testing.assert_close(param_1.grad, expected_grad, rtol=1e-05, atol=1e-08)

    def test_clip_partial_gradients_value_multi_params(self) -> None:
        # test partial clipping
        max_gradient = 2.0
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([2.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1]}, {"params": [param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.VALUE,
        )

        gradient_clipping_optimizer.zero_grad()

        param_1.grad = torch.tensor([2.0, 4.0])
        param_2.grad = torch.tensor([4.0, 8.0])

        gradient_clipping_optimizer.step()

        expected_grad_1 = torch.tensor([2.0, 2.0])
        expected_grad_2 = torch.tensor([2.0, 2.0])

        torch.testing.assert_close(
            param_1.grad, expected_grad_1, rtol=1e-05, atol=1e-08
        )
        torch.testing.assert_close(
            param_2.grad, expected_grad_2, rtol=1e-05, atol=1e-08
        )

    def test_last_total_grad_norm_none_before_step(self) -> None:
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=1.0, clipping=GradientClipping.NORM
        )

        self.assertIsNone(gradient_clipping_optimizer.last_total_grad_norm)

    def test_last_total_grad_norm_stored_after_step(self) -> None:
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=10.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        gradient_clipping_optimizer.step()

        expected_norm = (3.0**2 + 4.0**2) ** 0.5
        self.assertIsNotNone(gradient_clipping_optimizer.last_total_grad_norm)
        torch.testing.assert_close(
            gradient_clipping_optimizer.last_total_grad_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    def test_last_total_grad_norm_updated_each_step(self) -> None:
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=10.0, clipping=GradientClipping.NORM
        )

        # Step 1
        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        gradient_clipping_optimizer.step()
        norm_1 = gradient_clipping_optimizer.last_total_grad_norm

        # Step 2 with different gradients
        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([6.0, 8.0])
        gradient_clipping_optimizer.step()
        norm_2 = gradient_clipping_optimizer.last_total_grad_norm

        expected_norm_2 = (6.0**2 + 8.0**2) ** 0.5
        self.assertIsNotNone(norm_2)
        torch.testing.assert_close(
            norm_2,
            torch.tensor(expected_norm_2),
            rtol=1e-05,
            atol=1e-08,
        )
        # Verify it changed from step 1
        assert norm_1 is not None
        assert norm_2 is not None
        self.assertNotEqual(norm_1.item(), norm_2.item())

    def test_last_total_grad_norm_stored_for_value_clipping(self) -> None:
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=1.0,
            clipping=GradientClipping.VALUE,
            track_grad_norm=True,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        gradient_clipping_optimizer.step()

        expected_norm = (3.0**2 + 4.0**2) ** 0.5
        self.assertIsNotNone(gradient_clipping_optimizer.last_total_grad_norm)
        torch.testing.assert_close(
            gradient_clipping_optimizer.last_total_grad_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    def test_last_total_grad_norm_stored_for_no_clipping(self) -> None:
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=1.0,
            clipping=GradientClipping.NONE,
            track_grad_norm=True,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        gradient_clipping_optimizer.step()

        expected_norm = (3.0**2 + 4.0**2) ** 0.5
        self.assertIsNotNone(gradient_clipping_optimizer.last_total_grad_norm)
        torch.testing.assert_close(
            gradient_clipping_optimizer.last_total_grad_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    def test_last_total_grad_norm_value_clipping_multi_params(self) -> None:
        # VALUE + track_grad_norm aggregates the pre-clip norm across params via
        # the on-device get_total_norm path (not the racy _compute_total_norm).
        param_1 = Variable(torch.tensor([1.0, 2.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1]}, {"params": [param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=1.0,
            clipping=GradientClipping.VALUE,
            track_grad_norm=True,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        param_2.grad = torch.tensor([0.0, 12.0])
        gradient_clipping_optimizer.step()

        # norm is computed pre-clip over both params: sqrt(3^2+4^2+12^2) = 13
        expected_norm = (3.0**2 + 4.0**2 + 12.0**2) ** 0.5
        self.assertIsNotNone(gradient_clipping_optimizer.last_total_grad_norm)
        torch.testing.assert_close(
            gradient_clipping_optimizer.last_total_grad_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    def test_last_total_grad_norm_multi_params(self) -> None:
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([6.0, 8.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1]}, {"params": [param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=10.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        param_2.grad = torch.tensor([6.0, 8.0])
        gradient_clipping_optimizer.step()

        expected_norm = (3.0**2 + 4.0**2 + 6.0**2 + 8.0**2) ** 0.5
        torch.testing.assert_close(
            gradient_clipping_optimizer.last_total_grad_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    @patch("torch.nn.utils.clip_grad_norm_")
    def test_clip_no_gradients_norm_meta_device(
        self, mock_clip_grad_norm: MagicMock
    ) -> None:
        # Clip all gradients to zero
        param_1 = Variable(
            torch.tensor([1.0, 2.0], device=torch.device("meta")), requires_grad=True
        )

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1}, {}, [{"params": [param_1]}]
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer, max_gradient=0.0, clipping=GradientClipping.NORM
        )

        gradient_clipping_optimizer.zero_grad()
        gradient_clipping_optimizer.step()

        mock_clip_grad_norm.assert_not_called()

    def test_clip_inf_norm_with_empty_grad_no_sharded_params(self) -> None:
        """Test that infinity norm gradient clipping handles empty gradients
        when there are no sharded parameters (uses torch.nn.utils.clip_grad_norm_ path).

        This is a regression test for T256567466 / T260346508 where
        torch._foreach_norm raises an error on empty tensors with infinity norm
        during optimizer init_state().
        """
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1, param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=1.0,
            clipping=GradientClipping.NORM,
            norm_type=float("inf"),
        )

        # Simulate empty gradient (as happens during init_state)
        param_1.grad = torch.tensor([1.0, 2.0])
        param_2.grad = torch.tensor([])

        # This should not raise RuntimeError about empty tensor infinity norm
        gradient_clipping_optimizer.step()

    def test_clip_inf_norm_all_empty_grads_no_sharded_params(self) -> None:
        """Test that infinity norm gradient clipping handles the case where
        all parameters have empty gradients and there are no sharded params."""
        param_1 = Variable(torch.tensor([]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1},
            {},
            [{"params": [param_1]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=1.0,
            clipping=GradientClipping.NORM,
            norm_type=float("inf"),
        )

        param_1.grad = torch.tensor([])

        # This should not raise - should gracefully handle empty params
        gradient_clipping_optimizer.step()


class TestGetGrads(unittest.TestCase):
    def test_get_grads_returns_gradients(self) -> None:
        param_1 = torch.tensor([1.0, 2.0], requires_grad=True)
        param_2 = torch.tensor([3.0, 4.0], requires_grad=True)
        param_1.grad = torch.tensor([0.1, 0.2])
        param_2.grad = torch.tensor([0.3, 0.4])

        grads = _get_grads([param_1, param_2])

        self.assertEqual(len(grads), 2)
        torch.testing.assert_close(grads[0], torch.tensor([0.1, 0.2]), rtol=0, atol=0)
        torch.testing.assert_close(grads[1], torch.tensor([0.3, 0.4]), rtol=0, atol=0)

    def test_get_grads_skips_none_gradients(self) -> None:
        param_1 = torch.tensor([1.0, 2.0], requires_grad=True)
        param_2 = torch.tensor([3.0, 4.0], requires_grad=True)
        param_1.grad = torch.tensor([0.1, 0.2])
        param_2.grad = None

        grads = _get_grads([param_1, param_2])

        self.assertEqual(len(grads), 1)
        torch.testing.assert_close(grads[0], torch.tensor([0.1, 0.2]), rtol=0, atol=0)

    def test_get_grads_skips_empty_gradients(self) -> None:
        param_1 = torch.tensor([1.0, 2.0], requires_grad=True)
        param_2 = torch.tensor([], requires_grad=True)
        param_1.grad = torch.tensor([0.1, 0.2])
        param_2.grad = torch.tensor([])

        grads = _get_grads([param_1, param_2])

        self.assertEqual(len(grads), 1)
        torch.testing.assert_close(grads[0], torch.tensor([0.1, 0.2]), rtol=0, atol=0)

    def test_get_grads_empty_list(self) -> None:
        grads = _get_grads([])

        self.assertEqual(len(grads), 0)


class TestBatchCalNorm(unittest.TestCase):
    def test_batch_cal_norm_l2(self) -> None:
        grad_1 = torch.tensor([3.0, 4.0])
        grad_2 = torch.tensor([6.0, 8.0])

        result = _batch_cal_norm(
            grad_list=[grad_1, grad_2],
            max_norm=1.0,
            norm_type=2.0,
        )

        expected_norm_1 = (3.0**2 + 4.0**2) ** 0.5
        expected_norm_2 = (6.0**2 + 8.0**2) ** 0.5
        expected_total = (expected_norm_1**2 + expected_norm_2**2) ** 0.5
        expected_result = expected_total**2.0

        torch.testing.assert_close(
            result, torch.tensor(expected_result), rtol=1e-05, atol=1e-08
        )

    def test_batch_cal_norm_l1(self) -> None:
        grad_1 = torch.tensor([1.0, 2.0])
        grad_2 = torch.tensor([3.0, 4.0])

        result = _batch_cal_norm(
            grad_list=[grad_1, grad_2],
            max_norm=1.0,
            norm_type=1.0,
        )

        expected_norm_1 = 1.0 + 2.0
        expected_norm_2 = 3.0 + 4.0
        expected_total = expected_norm_1 + expected_norm_2
        expected_result = expected_total**1.0

        torch.testing.assert_close(
            result, torch.tensor(expected_result), rtol=1e-05, atol=1e-08
        )

    def test_batch_cal_norm_inf(self) -> None:
        grad_1 = torch.tensor([1.0, 5.0])
        grad_2 = torch.tensor([3.0, 2.0])

        result = _batch_cal_norm(
            grad_list=[grad_1, grad_2],
            max_norm=1.0,
            norm_type=torch.inf,
        )

        expected_result = 5.0

        torch.testing.assert_close(
            result, torch.tensor(expected_result), rtol=1e-05, atol=1e-08
        )

    def test_batch_cal_norm_inf_with_empty_tensor(self) -> None:
        """Test that infinity norm handles empty tensors without erroring."""
        grad_1 = torch.tensor([1.0, 5.0])
        grad_2 = torch.tensor([])  # empty tensor

        result = _batch_cal_norm(
            grad_list=[grad_1, grad_2],
            max_norm=1.0,
            norm_type=torch.inf,
        )

        # The empty tensor should be filtered out, so the result should be max of grad_1
        expected_result = 5.0

        torch.testing.assert_close(
            result, torch.tensor(expected_result), rtol=1e-05, atol=1e-08
        )

    def test_batch_cal_norm_inf_all_empty_tensors(self) -> None:
        """Test that infinity norm returns -inf when all tensors are empty."""
        grad_1 = torch.tensor([])
        grad_2 = torch.tensor([])

        result = _batch_cal_norm(
            grad_list=[grad_1, grad_2],
            max_norm=1.0,
            norm_type=torch.inf,
        )

        # When all tensors are empty, return -inf (identity for max operation)
        self.assertEqual(result.item(), float("-inf"))


class TestComputeTotalNorm(unittest.TestCase):
    def test_compute_total_norm_replicate_only_l2(self) -> None:
        grad_1 = torch.tensor([3.0, 4.0])
        grad_2 = torch.tensor([6.0, 8.0])

        result = _compute_total_norm(
            replicate_grads=[grad_1, grad_2],
            sharded_grads={},
            norm_type=2.0,
            max_grad_norm=1.0,
        )

        expected_norm_1 = (3.0**2 + 4.0**2) ** 0.5
        expected_norm_2 = (6.0**2 + 8.0**2) ** 0.5
        expected_total = (expected_norm_1**2 + expected_norm_2**2) ** 0.5

        torch.testing.assert_close(
            result, torch.tensor(expected_total), rtol=1e-05, atol=1e-08
        )

    def test_compute_total_norm_replicate_only_inf(self) -> None:
        grad_1 = torch.tensor([1.0, 5.0])
        grad_2 = torch.tensor([3.0, 2.0])

        result = _compute_total_norm(
            replicate_grads=[grad_1, grad_2],
            sharded_grads={},
            norm_type=torch.inf,
            max_grad_norm=1.0,
        )

        expected_result = 5.0

        torch.testing.assert_close(
            result, torch.tensor(expected_result), rtol=1e-05, atol=1e-08
        )

    def test_compute_total_norm_empty_grads(self) -> None:
        result = _compute_total_norm(
            replicate_grads=[],
            sharded_grads={},
            norm_type=2.0,
            max_grad_norm=1.0,
        )

        torch.testing.assert_close(result, torch.tensor(0.0), rtol=1e-05, atol=1e-08)

    def test_compute_total_norm_single_grad(self) -> None:
        grad_1 = torch.tensor([3.0, 4.0])

        result = _compute_total_norm(
            replicate_grads=[grad_1],
            sharded_grads={},
            norm_type=2.0,
            max_grad_norm=1.0,
        )

        expected_norm = (3.0**2 + 4.0**2) ** 0.5

        torch.testing.assert_close(
            result, torch.tensor(expected_norm), rtol=1e-05, atol=1e-08
        )


class TestClipGradNorm(unittest.TestCase):
    def test_clip_grad_norm_clips_gradients(self) -> None:
        max_gradient = 1.0
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([6.0, 8.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1, param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        param_2.grad = torch.tensor([6.0, 8.0])

        mock_pg = MagicMock()
        gradient_clipping_optimizer._sharded_params = {(mock_pg,): [param_1]}
        gradient_clipping_optimizer._replicate_params = [param_2]

        with patch("torch.distributed.all_reduce"):
            total_norm = gradient_clipping_optimizer.clip_grad_norm_()

        self.assertIsNotNone(total_norm)
        self.assertTrue(isinstance(total_norm, torch.Tensor))

    def test_clip_grad_norm_returns_total_norm(self) -> None:
        max_gradient = 100.0
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1},
            {},
            [{"params": [param_1]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])

        mock_pg = MagicMock()
        gradient_clipping_optimizer._sharded_params = {(mock_pg,): [param_1]}
        gradient_clipping_optimizer._replicate_params = []

        with patch("torch.distributed.all_reduce"):
            total_norm = gradient_clipping_optimizer.clip_grad_norm_()

        expected_norm = (3.0**2 + 4.0**2) ** 0.5
        torch.testing.assert_close(
            # pyrefly: ignore[bad-argument-type]
            total_norm,
            torch.tensor(expected_norm),
            rtol=1e-05,
            atol=1e-08,
        )

    def test_clip_grad_norm_no_clipping_when_below_threshold(self) -> None:
        max_gradient = 100.0
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1},
            {},
            [{"params": [param_1]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()
        original_grad = torch.tensor([3.0, 4.0])
        param_1.grad = original_grad.clone()

        mock_pg = MagicMock()
        gradient_clipping_optimizer._sharded_params = {(mock_pg,): [param_1]}
        gradient_clipping_optimizer._replicate_params = []

        with patch("torch.distributed.all_reduce"):
            gradient_clipping_optimizer.clip_grad_norm_()

        torch.testing.assert_close(param_1.grad, original_grad, rtol=1e-05, atol=1e-08)

    def test_clip_grad_norm_applies_clipping_when_above_threshold(self) -> None:
        max_gradient = 1.0
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1},
            {},
            [{"params": [param_1]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()
        original_grad = torch.tensor([3.0, 4.0])
        param_1.grad = original_grad.clone()

        mock_pg = MagicMock()
        gradient_clipping_optimizer._sharded_params = {(mock_pg,): [param_1]}
        gradient_clipping_optimizer._replicate_params = []

        with patch("torch.distributed.all_reduce"):
            gradient_clipping_optimizer.clip_grad_norm_()

        grad_norm = torch.linalg.vector_norm(original_grad)
        clip_coef = max_gradient / (grad_norm + 1e-6)
        clip_coef_clamped = min(clip_coef.item(), 1.0)
        expected_grad = original_grad * clip_coef_clamped

        torch.testing.assert_close(param_1.grad, expected_grad, rtol=1e-05, atol=1e-08)

    def test_clip_grad_norm_with_replicate_and_sharded_params(self) -> None:
        max_gradient = 1.0
        param_1 = Variable(torch.tensor([3.0, 4.0]), requires_grad=True)
        param_2 = Variable(torch.tensor([6.0, 8.0]), requires_grad=True)

        keyed_optimizer = DummyKeyedOptimizer(
            {"param_1": param_1, "param_2": param_2},
            {},
            [{"params": [param_1, param_2]}],
        )

        gradient_clipping_optimizer = GradientClippingOptimizer(
            optimizer=keyed_optimizer,
            max_gradient=max_gradient,
            clipping=GradientClipping.NORM,
        )

        gradient_clipping_optimizer.zero_grad()
        param_1.grad = torch.tensor([3.0, 4.0])
        param_2.grad = torch.tensor([6.0, 8.0])

        mock_pg = MagicMock()
        gradient_clipping_optimizer._sharded_params = {(mock_pg,): [param_1]}
        gradient_clipping_optimizer._replicate_params = [param_2]

        with patch("torch.distributed.all_reduce"):
            total_norm = gradient_clipping_optimizer.clip_grad_norm_()

        self.assertIsNotNone(total_norm)
        # pyrefly: ignore[missing-attribute]
        self.assertGreater(total_norm.item(), 0)

    def test_fast_grad_clip_coalesces_adjacent_views_and_matches_baseline(
        self,
    ) -> None:
        # Simulate an FSDP2 flat gradient buffer with:
        #   [0..4) view a, [4..10) view b (adjacent -> merged into 1 slice [0..10)),
        #   [10..12) foreign-optimizer / padding gap (MUST stay untouched!),
        #   [12..16) view c (separate non-adjacent slice [12..16)).
        base_ref = torch.arange(1, 17, dtype=torch.float32)
        base_fast = base_ref.clone()
        foreign_before = base_fast[10:12].clone()

        def _make_views(base: torch.Tensor) -> list[torch.Tensor]:
            return [base[0:4].view(2, 2), base[4:10].view(3, 2), base[12:16]]

        coalesced = _coalesce_contiguous_base_tensors(_make_views(base_fast))
        self.assertEqual(len(coalesced), 2)
        self.assertEqual(coalesced[0].numel(), 10)
        self.assertEqual(coalesced[1].numel(), 4)

        # Overlapping views must bail out safely without merging or double-scaling.
        overlap_base = torch.ones(8, dtype=torch.float32)
        overlapped = _coalesce_contiguous_base_tensors(
            [overlap_base[0:6], overlap_base[4:8]]
        )
        self.assertEqual(len(overlapped), 2)

        def _run_clip(
            base: torch.Tensor, fast_grad_clip: bool
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            views = _make_views(base)
            p_s1 = Variable(torch.zeros_like(views[0]), requires_grad=True)
            p_s2 = Variable(torch.zeros_like(views[1]), requires_grad=True)
            p_s3 = Variable(torch.zeros_like(views[2]), requires_grad=True)
            p_rep = Variable(torch.zeros(4), requires_grad=True)
            p_s1.grad, p_s2.grad, p_s3.grad = views
            p_rep.grad = torch.tensor([1.5, -2.5, 3.5, -4.5])
            keyed_opt = DummyKeyedOptimizer(
                {"s1": p_s1, "s2": p_s2, "s3": p_s3, "r": p_rep},
                {},
                [{"params": [p_s1, p_s2, p_s3, p_rep]}],
            )
            opt = GradientClippingOptimizer(
                optimizer=keyed_opt,
                max_gradient=2.0,
                clipping=GradientClipping.NORM,
                fast_grad_clip=fast_grad_clip,
            )
            pg1, pg2 = MagicMock(), MagicMock()
            opt._sharded_params = {(pg1,): [p_s1, p_s2], (pg2,): [p_s3]}
            opt._replicate_params = [p_rep]
            fake_work = MagicMock()
            with patch("torch.distributed.all_reduce", return_value=fake_work):
                norm = opt.clip_grad_norm_()
            assert isinstance(norm, torch.Tensor)
            assert p_rep.grad is not None
            return norm, [base.clone(), p_rep.grad.clone()]

        ref_norm, [ref_base, ref_rep] = _run_clip(base_ref, False)
        fast_norm, [fast_base, fast_rep] = _run_clip(base_fast, True)
        torch.testing.assert_close(fast_norm, ref_norm, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fast_base, ref_base, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(fast_rep, ref_rep, rtol=1e-6, atol=1e-6)
        # Foreign/padding gap [10:12] must be bitwise untouched.
        torch.testing.assert_close(fast_base[10:12], foreign_before, rtol=0.0, atol=0.0)

    def test_fast_grad_clip_participates_in_all_reduce_with_empty_local_dtensor_shard(
        self,
    ) -> None:
        class _FakeEmptyLocalDTensor(DTensor):
            def __new__(cls) -> "_FakeEmptyLocalDTensor":
                t = torch.Tensor._make_subclass(
                    cls, torch.empty(4, dtype=torch.float32)
                )
                return t

            def __init__(self) -> None:
                self._local_tensor = torch.empty(0, dtype=torch.float32)

        for norm_type in (2.0, torch.inf):
            p = Variable(torch.zeros(4), requires_grad=True)
            p.grad = _FakeEmptyLocalDTensor()
            keyed_opt = DummyKeyedOptimizer({"p": p}, {}, [{"params": [p]}])
            opt = GradientClippingOptimizer(
                optimizer=keyed_opt,
                max_gradient=1.0,
                clipping=GradientClipping.NORM,
                norm_type=norm_type,
                fast_grad_clip=True,
            )
            pg = MagicMock()
            opt._sharded_params = {(pg,): [p]}
            opt._replicate_params = []
            fake_work = MagicMock()
            with patch("torch.distributed.all_reduce", return_value=fake_work) as ar:
                opt.compute_total_grad_norm()
            ar.assert_called_once()
            fake_work.wait.assert_called_once()


def _clipper(
    params: list[torch.Tensor],
    clipping: GradientClipping = GradientClipping.NORM,
    max_gradient: float = 1.0,
    norm_type: float | str = 2.0,
) -> GradientClippingOptimizer:
    keyed_optimizer = DummyKeyedOptimizer(
        {f"param_{i}": p for i, p in enumerate(params)}, {}, [{"params": params}]
    )
    return GradientClippingOptimizer(
        optimizer=keyed_optimizer,
        clipping=clipping,
        max_gradient=max_gradient,
        norm_type=norm_type,
    )


class StepGradScaleFoldTest(unittest.TestCase):
    """Tests the gradient scale a NORM clipper applies inside its clip multiply."""

    def _grads(self, seed: int = 0) -> list[torch.Tensor]:
        generator = torch.Generator().manual_seed(seed)
        return [
            torch.randn(5, generator=generator) * 3,
            torch.randn(3, 2, generator=generator) * 3,
        ]

    def _run(
        self,
        scale: float,
        fold: bool,
        max_gradient: float,
        norm_type: float | str,
        sharded: bool,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        grads = self._grads()
        params: list[torch.Tensor] = [
            Variable(torch.zeros_like(g), requires_grad=True) for g in grads
        ]
        clipper = _clipper(params, max_gradient=max_gradient, norm_type=norm_type)
        if sharded:
            clipper._sharded_params = {(MagicMock(),): [params[0]]}
            clipper._replicate_params = [params[1]]
        for param, grad in zip(params, grads):
            param.grad = grad.clone()
        if fold:
            clipper.set_step_grad_scale(scale)
        else:
            torch._foreach_mul_([cast(torch.Tensor, p.grad) for p in params], scale)
        with patch("torch.distributed.all_reduce"):
            clipper.step()
        norm = clipper.last_total_grad_norm
        assert norm is not None
        return [cast(torch.Tensor, p.grad) for p in params], norm

    def test_power_of_two_scale_folded_equals_separate_multiply_bitwise(self) -> None:
        """A power-of-two scale folded into the clip matches a separate multiply bitwise."""
        for scale in (0.5, 0.25):
            for norm_type in (2.0, "inf"):
                for max_gradient in (0.1, 1e6):
                    for sharded in (False, True):
                        with self.subTest(
                            scale=scale,
                            norm_type=norm_type,
                            max_gradient=max_gradient,
                            sharded=sharded,
                        ):
                            folded, folded_norm = self._run(
                                scale, True, max_gradient, norm_type, sharded
                            )
                            separate, separate_norm = self._run(
                                scale, False, max_gradient, norm_type, sharded
                            )
                            for got, want in zip(folded, separate):
                                self.assertTrue(torch.equal(got, want))
                            self.assertTrue(torch.equal(folded_norm, separate_norm))

    def test_other_scale_folded_matches_separate_multiply(self) -> None:
        """A scale that is not a power of two matches a separate multiply to rounding."""
        for norm_type in (2.0, "inf"):
            for sharded in (False, True):
                with self.subTest(norm_type=norm_type, sharded=sharded):
                    folded, folded_norm = self._run(
                        1 / 3, True, 0.1, norm_type, sharded
                    )
                    separate, separate_norm = self._run(
                        1 / 3, False, 0.1, norm_type, sharded
                    )
                    for got, want in zip(folded, separate):
                        torch.testing.assert_close(got, want)
                    torch.testing.assert_close(folded_norm, separate_norm)

    def test_scale_of_one_is_a_plain_step(self) -> None:
        """A scale of 1 leaves the step bitwise unchanged."""
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                with_scale, with_scale_norm = self._run(1.0, True, 0.1, 2.0, sharded)
                plain, plain_norm = self._run(1.0, False, 0.1, 2.0, sharded)
                for got, want in zip(with_scale, plain):
                    self.assertTrue(torch.equal(got, want))
                self.assertTrue(torch.equal(with_scale_norm, plain_norm))

    def test_scale_applies_to_one_step(self) -> None:
        """The scale is used by the next step only, and a new scale replaces it."""
        param = Variable(torch.zeros(2), requires_grad=True)
        clipper = _clipper([param], max_gradient=1e6)
        clipper.set_step_grad_scale(0.5)
        param.grad = torch.tensor([2.0, 4.0])
        clipper.step()
        torch.testing.assert_close(param.grad, torch.tensor([1.0, 2.0]), rtol=0, atol=0)
        param.grad = torch.tensor([2.0, 4.0])
        clipper.step()
        torch.testing.assert_close(param.grad, torch.tensor([2.0, 4.0]), rtol=0, atol=0)
        clipper.set_step_grad_scale(0.25)
        clipper.step()
        torch.testing.assert_close(param.grad, torch.tensor([0.5, 1.0]), rtol=0, atol=0)

    def test_an_optimizer_built_without_init_steps_unscaled(self) -> None:
        """An optimizer built without ``__init__``, as by a pickle restore, steps unscaled."""
        param = Variable(torch.zeros(2), requires_grad=True)
        clipper = _clipper([param], max_gradient=1e6)
        vars(clipper).pop("_step_grad_scale")
        param.grad = torch.tensor([2.0, 4.0])
        clipper.step()
        torch.testing.assert_close(param.grad, torch.tensor([2.0, 4.0]), rtol=0, atol=0)

    def test_logged_norm_is_the_scaled_norm(self) -> None:
        """The logged norm is the norm of the scaled gradients."""
        param = Variable(torch.zeros(2), requires_grad=True)
        clipper = _clipper([param], max_gradient=1e6)
        clipper.set_step_grad_scale(0.5)
        param.grad = torch.tensor([3.0, 4.0])
        clipper.step()
        torch.testing.assert_close(
            clipper.last_total_grad_norm, torch.tensor(2.5), rtol=0, atol=0
        )

    def test_only_norm_clipping_takes_a_scale(self) -> None:
        """Only NORM clipping folds a scale; VALUE and NONE reject one."""
        param = Variable(torch.zeros(2), requires_grad=True)
        self.assertTrue(_clipper([param]).can_fold_step_grad_scale)
        for mode in (GradientClipping.VALUE, GradientClipping.NONE):
            with self.subTest(clipping=mode):
                clipper = _clipper([param], clipping=mode)
                self.assertFalse(clipper.can_fold_step_grad_scale)
                clipper.set_step_grad_scale(0.5)
                param.grad = torch.ones(2)
                with self.assertRaisesRegex(ValueError, "needs NORM clipping"):
                    clipper.step()

    def test_dtensor_params_on_the_replicate_path_do_not_fold(self) -> None:
        """The replicate-only path cannot scale DTensor gradients, so it does not fold."""
        param = Variable(torch.zeros(2), requires_grad=True)
        clipper = _clipper([param])
        clipper._replicate_params = [MagicMock(spec=DTensor)]
        self.assertFalse(clipper.can_fold_step_grad_scale)
        clipper._sharded_params = {(MagicMock(),): [param]}
        self.assertTrue(clipper.can_fold_step_grad_scale)

    def test_meta_params_do_not_fold(self) -> None:
        """Meta parameters skip clipping, so a non-unit scale is rejected and reset."""
        for layout in ("replicate", "sharded", "mixed"):
            with self.subTest(layout=layout):
                meta_param = Variable(
                    torch.empty(2, device=torch.device("meta")), requires_grad=True
                )
                real_param = Variable(torch.zeros(2), requires_grad=True)
                real_param.grad = torch.tensor([2.0, 4.0])
                params = [real_param, meta_param] if layout == "mixed" else [meta_param]
                inner = DummyKeyedOptimizer(
                    {f"param_{i}": p for i, p in enumerate(params)},
                    {},
                    [{"params": params}],
                )
                clipper = GradientClippingOptimizer(
                    optimizer=inner, clipping=GradientClipping.NORM, max_gradient=1.0
                )
                if layout == "sharded":
                    clipper._replicate_params = []
                    clipper._sharded_params = {(MagicMock(),): [meta_param]}
                self.assertFalse(clipper.can_fold_step_grad_scale)
                with patch.object(inner, "step", wraps=inner.step) as inner_step:
                    clipper.set_step_grad_scale(0.5)
                    with self.assertRaisesRegex(ValueError, "needs NORM clipping"):
                        clipper.step()
                    inner_step.assert_not_called()
                    # Scale was reset to 1.0, so a plain step keeps the meta bypass.
                    clipper.step()
                    inner_step.assert_called_once()
                if layout == "mixed":
                    torch.testing.assert_close(
                        real_param.grad, torch.tensor([2.0, 4.0]), rtol=0, atol=0
                    )


def _run_sharded_clip_case(
    rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    pg_all: dist.ProcessGroup,
    pg_sub: dist.ProcessGroup,
    norm_type: float,
    fast_clip: bool,
    empty_rank1_shard: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base = torch.tensor(
        [1.0 + rank, -2.0 - rank, 3.0 + rank, -4.0 - rank, 0.5, -1.5],
        dtype=torch.float32,
    )
    p1 = nn.Parameter(torch.zeros(2))
    p2 = nn.Parameter(torch.zeros(4))
    sub_global = (
        torch.tensor([7.5], dtype=torch.float32)
        if empty_rank1_shard
        else torch.tensor([2.5, -3.5, 3.5, -4.5], dtype=torch.float32)
    )
    p_sub = nn.Parameter(
        distribute_tensor(torch.zeros_like(sub_global), mesh, [Shard(0)])
    )
    p_rep = nn.Parameter(torch.zeros(3))
    p1.grad = base[0:2]
    p2.grad = base[2:6]
    p_sub.grad = distribute_tensor(sub_global, mesh, [Shard(0)])
    p_rep.grad = torch.tensor([0.75, -1.25, 2.0], dtype=torch.float32)
    keyed = DummyKeyedOptimizer(
        {"p1": p1, "p2": p2, "ps": p_sub, "r": p_rep},
        {},
        [{"params": [p1, p2, p_sub, p_rep]}],
    )
    opt = GradientClippingOptimizer(
        optimizer=keyed,
        max_gradient=1.5,
        clipping=GradientClipping.NORM,
        norm_type=norm_type,
        enable_global_grad_clip=True,
        param_to_pgs={p1: [pg_all], p2: [pg_all], p_sub: [pg_sub]},
        fast_grad_clip=fast_clip,
    )
    norm = opt.clip_grad_norm_()
    assert isinstance(norm, torch.Tensor)
    assert isinstance(p_sub.grad, DTensor)
    assert p_rep.grad is not None
    return (
        norm.clone(),
        base.clone(),
        p_sub.grad.to_local().clone(),
        p_rep.grad.clone(),
    )


def _gloo_worker_parity(
    rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    pg_all: dist.ProcessGroup,
    pg_sub: dist.ProcessGroup,
) -> None:
    for norm_type, empty_r1 in ((2.0, True), (2.0, False), (torch.inf, False)):
        ref_n, ref_b, ref_s, ref_r = _run_sharded_clip_case(
            rank, mesh, pg_all, pg_sub, norm_type, False, empty_r1
        )
        fast_n, fast_b, fast_s, fast_r = _run_sharded_clip_case(
            rank, mesh, pg_all, pg_sub, norm_type, True, empty_r1
        )
        torch.testing.assert_close(fast_n, ref_n, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(fast_b, ref_b, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(fast_s, ref_s, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(fast_r, ref_r, rtol=1e-5, atol=1e-5)


def _gloo_worker_inf_empty_shard(
    rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    pg_all: dist.ProcessGroup,
    pg_sub: dist.ProcessGroup,
) -> None:
    inf_n, _, _, _ = _run_sharded_clip_case(
        rank, mesh, pg_all, pg_sub, torch.inf, True, empty_rank1_shard=True
    )
    # Unique global max 7.5 comes from the pg_sub bucket (non-empty on rank 0, empty on rank 1).
    torch.testing.assert_close(inf_n, torch.tensor(7.5), rtol=1e-5, atol=1e-5)


def _record_all_reduce_dtypes(
    fn: Callable[[], torch.Tensor | float | None],
) -> tuple[torch.Tensor, list[torch.dtype]]:
    dtypes: list[torch.dtype] = []
    orig_all_reduce = dist.all_reduce

    def _recording_all_reduce(
        tensor: torch.Tensor,
        op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
        group: dist.ProcessGroup | None = None,
        async_op: bool = False,
    ) -> dist.Work | None:
        dtypes.append(tensor.dtype)
        return orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

    with patch.object(dist, "all_reduce", new=_recording_all_reduce):
        norm = fn()
    assert isinstance(norm, torch.Tensor)
    return norm, dtypes


def _gloo_worker_inf_bfloat16_empty_shard(
    _rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    p_bf16 = nn.Parameter(
        distribute_tensor(torch.zeros(1, dtype=torch.bfloat16), mesh, [Shard(0)])
    )
    p_bf16.grad = distribute_tensor(
        torch.tensor([-6.5], dtype=torch.bfloat16), mesh, [Shard(0)]
    )
    opt_bf16 = GradientClippingOptimizer(
        optimizer=DummyKeyedOptimizer({"p": p_bf16}, {}, [{"params": [p_bf16]}]),
        max_gradient=10.0,
        clipping=GradientClipping.NORM,
        norm_type=torch.inf,
        enable_global_grad_clip=True,
        param_to_pgs={p_bf16: [mesh.get_group()]},
        fast_grad_clip=True,
    )
    bf16_norm, reduced_dtypes = _record_all_reduce_dtypes(opt_bf16.clip_grad_norm_)
    expected_buf_dtype = (
        torch.float64 if clipping_mod.use_64bit_grad_norm else torch.float32
    )
    assert reduced_dtypes == [expected_buf_dtype]
    assert bf16_norm.dtype == torch.float32
    torch.testing.assert_close(
        bf16_norm, torch.tensor(6.5, dtype=torch.float32), rtol=0, atol=0
    )


def _gloo_worker_complex_grads_inf_and_l2(
    _rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    for norm_type in (torch.inf, 2.0):
        p_cplx = nn.Parameter(
            distribute_tensor(torch.zeros(2, dtype=torch.complex64), mesh, [Shard(0)])
        )
        p_cplx.grad = distribute_tensor(
            torch.tensor([3.0 + 4.0j, 0.0 + 0.0j], dtype=torch.complex64),
            mesh,
            [Shard(0)],
        )
        opt = GradientClippingOptimizer(
            optimizer=DummyKeyedOptimizer({"c": p_cplx}, {}, [{"params": [p_cplx]}]),
            max_gradient=10.0,
            clipping=GradientClipping.NORM,
            norm_type=norm_type,
            enable_global_grad_clip=True,
            param_to_pgs={p_cplx: [mesh.get_group()]},
            fast_grad_clip=True,
        )
        norm = opt.clip_grad_norm_()
        assert isinstance(norm, torch.Tensor)
        assert norm.dtype == torch.float32
        torch.testing.assert_close(
            norm, torch.tensor(5.0, dtype=torch.float32), rtol=1e-5, atol=1e-5
        )


def _gloo_worker_asymmetric_none_grad(
    rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    for norm_type, expected in (
        (torch.inf, 6.0),
        (2.0, (6.0**2 + 3.0**2 + 4.0**2) ** 0.5),
    ):
        p_f32 = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        p_bf16 = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        p_f32.grad = (
            torch.tensor([6.0, 0.0], dtype=torch.float32) if rank == 0 else None
        )
        p_bf16.grad = (
            torch.tensor([3.0, 0.0], dtype=torch.bfloat16)
            if rank == 0
            else torch.tensor([0.0, -4.0], dtype=torch.bfloat16)
        )
        opt = GradientClippingOptimizer(
            optimizer=DummyKeyedOptimizer(
                {"f32": p_f32, "bf16": p_bf16},
                {},
                [{"params": [p_f32, p_bf16]}],
            ),
            max_gradient=10.0,
            clipping=GradientClipping.NORM,
            norm_type=norm_type,
            enable_global_grad_clip=True,
            param_to_pgs={p_f32: [mesh.get_group()], p_bf16: [mesh.get_group()]},
            fast_grad_clip=True,
        )
        norm = opt.clip_grad_norm_()
        assert isinstance(norm, torch.Tensor)
        assert norm.dtype == torch.float32
        torch.testing.assert_close(
            norm, torch.tensor(expected, dtype=torch.float32), rtol=1e-4, atol=1e-4
        )


def _gloo_worker_all_none_grad_bucket(
    rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    for norm_type, expected in ((torch.inf, 4.0), (2.0, 5.0)):
        p = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        p.grad = torch.tensor([3.0, -4.0], dtype=torch.bfloat16) if rank == 0 else None
        opt = GradientClippingOptimizer(
            optimizer=DummyKeyedOptimizer({"p": p}, {}, [{"params": [p]}]),
            max_gradient=10.0,
            clipping=GradientClipping.NORM,
            norm_type=norm_type,
            enable_global_grad_clip=True,
            param_to_pgs={p: [mesh.get_group()]},
            fast_grad_clip=True,
        )
        norm = opt.clip_grad_norm_()
        assert isinstance(norm, torch.Tensor)
        assert norm.dtype == torch.float32
        torch.testing.assert_close(
            norm, torch.tensor(expected, dtype=torch.float32), rtol=1e-4, atol=1e-4
        )


def _gloo_worker_fp64_empty_shard_precision(
    _rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    expected_val = 3.0 + 2.0**-40
    p_f64 = nn.Parameter(
        distribute_tensor(torch.zeros(1, dtype=torch.float64), mesh, [Shard(0)])
    )
    p_f64.grad = distribute_tensor(
        torch.tensor([-expected_val], dtype=torch.float64), mesh, [Shard(0)]
    )
    opt = GradientClippingOptimizer(
        optimizer=DummyKeyedOptimizer({"f64": p_f64}, {}, [{"params": [p_f64]}]),
        max_gradient=10.0,
        clipping=GradientClipping.NORM,
        norm_type=torch.inf,
        enable_global_grad_clip=True,
        param_to_pgs={p_f64: [mesh.get_group()]},
        fast_grad_clip=True,
    )
    norm, reduced_dtypes = _record_all_reduce_dtypes(opt.clip_grad_norm_)
    assert reduced_dtypes == [torch.float64]
    if clipping_mod.use_64bit_grad_norm:
        assert norm.dtype == torch.float32
        torch.testing.assert_close(
            norm, torch.tensor(3.0, dtype=torch.float32), rtol=0, atol=0
        )
    else:
        assert norm.dtype == torch.float64
        torch.testing.assert_close(
            norm, torch.tensor(expected_val, dtype=torch.float64), rtol=0, atol=0
        )


def _gloo_worker_inf_mixed_dtype_empty_shard(
    _rank: int,
    mesh: dist.device_mesh.DeviceMesh,
    _pg_all: dist.ProcessGroup,
    _pg_sub: dist.ProcessGroup,
) -> None:
    p_mix_f32 = nn.Parameter(
        distribute_tensor(torch.zeros(1, dtype=torch.float32), mesh, [Shard(0)])
    )
    p_mix_bf16 = nn.Parameter(
        distribute_tensor(torch.zeros(4, dtype=torch.bfloat16), mesh, [Shard(0)])
    )
    p_mix_f32.grad = distribute_tensor(
        torch.tensor([7.25], dtype=torch.float32), mesh, [Shard(0)]
    )
    p_mix_bf16.grad = distribute_tensor(
        torch.tensor([2.0, -3.0, 3.0, -4.0], dtype=torch.bfloat16), mesh, [Shard(0)]
    )
    opt_mix = GradientClippingOptimizer(
        optimizer=DummyKeyedOptimizer(
            {"f32": p_mix_f32, "bf16": p_mix_bf16},
            {},
            [{"params": [p_mix_f32, p_mix_bf16]}],
        ),
        max_gradient=10.0,
        clipping=GradientClipping.NORM,
        norm_type=torch.inf,
        enable_global_grad_clip=True,
        param_to_pgs={
            p_mix_f32: [mesh.get_group()],
            p_mix_bf16: [mesh.get_group()],
        },
        fast_grad_clip=True,
    )
    mix_norm = opt_mix.clip_grad_norm_()
    assert isinstance(mix_norm, torch.Tensor)
    assert mix_norm.dtype == torch.float32
    torch.testing.assert_close(mix_norm, torch.tensor(7.25), rtol=1e-5, atol=1e-5)


def _gloo_worker_multi_pg_ordering(
    rank: int,
    _mesh: dist.device_mesh.DeviceMesh,
    pg_all: dist.ProcessGroup,
    pg_sub: dist.ProcessGroup,
) -> None:
    def _run_multi_pg(
        fast_clip: bool,
    ) -> tuple[torch.Tensor, list[tuple[object, torch.Tensor]]]:
        p_a = nn.Parameter(torch.zeros(2))
        p_b = nn.Parameter(torch.zeros(2))
        p_a.grad = torch.tensor([1.0 + rank, -2.0], dtype=torch.float32)
        p_b.grad = torch.tensor([3.0, -4.0 - rank], dtype=torch.float32)
        opt_m = GradientClippingOptimizer(
            optimizer=DummyKeyedOptimizer(
                {"a": p_a, "b": p_b}, {}, [{"params": [p_a, p_b]}]
            ),
            max_gradient=2.0,
            clipping=GradientClipping.NORM,
            norm_type=2.0,
            enable_global_grad_clip=True,
            param_to_pgs={p_a: [pg_all, pg_sub], p_b: [pg_sub]},
            fast_grad_clip=fast_clip,
        )
        calls: list[tuple[object, torch.Tensor]] = []
        orig_all_reduce = dist.all_reduce

        # Record (group, tensor) to verify _flush_pending preserves baseline per-PG
        # enqueue order on pg_sub: bucket A's pg_sub must reuse the tensor from
        # bucket A's pg_all before bucket B's pg_sub runs (a uniformly reversed order
        # across ranks would still agree under TORCH_DISTRIBUTED_DEBUG=DETAIL).
        def _recording_all_reduce(
            tensor: torch.Tensor,
            op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
            group: dist.ProcessGroup | None = None,
            async_op: bool = False,
        ) -> dist.Work | None:
            calls.append((group, tensor))
            return orig_all_reduce(tensor, op=op, group=group, async_op=async_op)

        with patch.object(dist, "all_reduce", new=_recording_all_reduce):
            norm_m = opt_m.clip_grad_norm_()
        assert isinstance(norm_m, torch.Tensor)
        return norm_m.clone(), calls

    ref_m_norm, ref_calls = _run_multi_pg(False)
    fast_m_norm, fast_calls = _run_multi_pg(True)
    torch.testing.assert_close(fast_m_norm, ref_m_norm, rtol=1e-5, atol=1e-5)
    for calls in (ref_calls, fast_calls):
        assert [g for g, _ in calls] == [pg_all, pg_sub, pg_sub]
        assert calls[1][1] is calls[0][1]
        assert calls[2][1] is not calls[0][1]


def _gloo_fast_grad_clip_dispatch(
    rank: int,
    world_size: int,
    port: int,
    case_fn: Callable[
        [int, dist.device_mesh.DeviceMesh, dist.ProcessGroup, dist.ProcessGroup], None
    ],
    use_64bit_grad_norm: bool,
) -> None:
    clipping_mod.use_64bit_grad_norm = use_64bit_grad_norm
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        pg_all = dist.new_group(ranks=[0, 1])
        pg_sub = dist.new_group(ranks=[0, 1])
        assert isinstance(pg_all, dist.ProcessGroup)
        assert isinstance(pg_sub, dist.ProcessGroup)
        case_fn(rank, mesh, pg_all, pg_sub)
    finally:
        dist.destroy_process_group()


class FastGradClipDistributedTest(unittest.TestCase):
    def _spawn_two_rank_gloo(
        self,
        case_fn: Callable[
            [int, dist.device_mesh.DeviceMesh, dist.ProcessGroup, dist.ProcessGroup],
            None,
        ],
        use_64bit_grad_norm: bool = False,
    ) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        with patch.dict(os.environ, {"TORCH_DISTRIBUTED_DEBUG": "DETAIL"}):
            mp.spawn(
                _gloo_fast_grad_clip_dispatch,
                args=(2, port, case_fn, use_64bit_grad_norm),
                nprocs=2,
                join=True,
            )

    def test_fast_grad_clip_matches_baseline_real_gloo_all_reduce(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_parity)

    def test_fast_grad_clip_inf_norm_empty_local_shard(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_inf_empty_shard)

    def test_fast_grad_clip_inf_norm_bfloat16_empty_local_shard(self) -> None:
        for use_64bit in (False, True):
            with self.subTest(use_64bit_grad_norm=use_64bit):
                self._spawn_two_rank_gloo(
                    _gloo_worker_inf_bfloat16_empty_shard,
                    use_64bit_grad_norm=use_64bit,
                )

    def test_fast_grad_clip_inf_norm_mixed_dtype_empty_local_shard(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_inf_mixed_dtype_empty_shard)

    def test_fast_grad_clip_complex_grads_inf_and_l2(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_complex_grads_inf_and_l2)

    def test_fast_grad_clip_asymmetric_none_grad_dtype(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_asymmetric_none_grad)

    def test_fast_grad_clip_all_none_grad_bucket_on_one_rank(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_all_none_grad_bucket)

    def test_fast_grad_clip_fp64_empty_shard_preserves_precision(self) -> None:
        for use_64bit in (False, True):
            with self.subTest(use_64bit_grad_norm=use_64bit):
                self._spawn_two_rank_gloo(
                    _gloo_worker_fp64_empty_shard_precision,
                    use_64bit_grad_norm=use_64bit,
                )

    def test_fast_grad_clip_multi_pg_collective_ordering(self) -> None:
        self._spawn_two_rank_gloo(_gloo_worker_multi_pg_ordering)
