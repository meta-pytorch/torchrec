#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from concurrent.futures import Future
from typing import Any
from unittest.mock import patch

import torch
from torchrec.metrics.deferrable_metrics import (
    _get_metric_dtoh_stream,
    DeferrableMetrics,
    transfer_tensors_to_cpu,
)
from torchrec.test_utils.gpu import require_cuda_devices


class DeferrableMetricsGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        require_cuda_devices(1)
        DeferrableMetrics._warned = False

    def test_update_resolved_cuda_tensors_moved_to_cpu(self) -> None:
        # Use fp32-exact values (powers of 2) to avoid precision-based assertion noise.
        dm = DeferrableMetrics({"a": torch.tensor(1.0)})
        dm.update({"loss": torch.tensor(0.5, device="cuda")})
        resolved = dm.resolve()
        self.assertEqual(resolved["loss"].device.type, "cpu")
        self.assertEqual(resolved["loss"].item(), 0.5)

    def test_update_future_backed_cuda_tensors_moved_to_cpu(self) -> None:
        f: Future[dict[str, Any]] = Future()
        dm = DeferrableMetrics(f)
        dm.update({"loss": torch.tensor(0.25, device="cuda")})
        f.set_result({"window_ne": torch.tensor(0.5)})
        resolved = dm.resolve()
        self.assertEqual(resolved["loss"].device.type, "cpu")
        self.assertEqual(resolved["loss"].item(), 0.25)
        self.assertEqual(resolved["window_ne"].item(), 0.5)

    def test_update_bit_identical_to_per_tensor_cpu_extraction(self) -> None:
        # Reference: per-tensor .cpu() (what publish would do today).
        torch.manual_seed(0)
        gpu_dict: dict[str, torch.Tensor] = {
            f"task_{i}:loss": torch.rand((), device="cuda") for i in range(30)
        }
        expected = {k: v.cpu().item() for k, v in gpu_dict.items()}

        f: Future[dict[str, Any]] = Future()
        dm = DeferrableMetrics(f)
        dm.update(gpu_dict)
        f.set_result({})
        actual = {k: v.item() for k, v in dm.resolve().items()}

        for k in expected:
            self.assertEqual(expected[k], actual[k])

    def test_update_does_not_mutate_caller_dict(self) -> None:
        caller_dict: dict[str, Any] = {"loss": torch.tensor(1.0, device="cuda")}
        dm = DeferrableMetrics({"a": 1})
        dm.update(caller_dict)
        # Caller's dict still has the GPU tensor — we made a defensive copy.
        self.assertEqual(caller_dict["loss"].device.type, "cuda")


class TransferTensorsToCpuGpuTest(unittest.TestCase):
    def setUp(self) -> None:
        require_cuda_devices(1)

    def test_cuda_transfer_uses_dedicated_stream(self) -> None:
        device = torch.device("cuda:0")
        default_stream = torch.cuda.current_stream(device)
        dtoh_stream = _get_metric_dtoh_stream(device)
        self.assertNotEqual(default_stream, dtoh_stream)
        tensors = {"x": torch.randn(128, device=device)}
        copy_streams: list[torch.cuda.Stream] = []
        event_streams: list[tuple[torch.cuda.Event, torch.cuda.Stream]] = []
        original_copy = torch.Tensor.copy_
        original_record = torch.cuda.Event.record

        def copy_tensor(
            destination: torch.Tensor,
            source: torch.Tensor,
            non_blocking: bool = False,
        ) -> torch.Tensor:
            copy_streams.append(torch.cuda.current_stream(device))
            self.assertTrue(non_blocking)
            return original_copy(destination, source, non_blocking=non_blocking)

        def record_event(
            event: torch.cuda.Event, stream: torch.cuda.Stream | None = None
        ) -> None:
            event_streams.append((event, stream or torch.cuda.current_stream(device)))
            original_record(event, stream)

        # Observe real CUDA work without racing host initialization against a delay.
        with patch.object(torch.Tensor, "copy_", copy_tensor), patch.object(
            torch.cuda.Event, "record", record_event
        ):
            cpu_tensors, event = transfer_tensors_to_cpu(tensors)

        self.assertEqual(copy_streams, [dtoh_stream])
        self.assertIsNotNone(event)
        assert event is not None
        self.assertIn((event, dtoh_stream), event_streams)
        event.synchronize()
        self.assertTrue(event.query())
        self.assertTrue(cpu_tensors["x"].is_pinned())
        torch.testing.assert_close(cpu_tensors["x"], tensors["x"].cpu())

    def test_mixed_cpu_and_cuda_tensors(self) -> None:
        """Regression: a dict mixing CPU and CUDA tensors must not crash.
        Previously the copy loop guarded only on isinstance(v, Tensor) and
        called v.record_stream (CUDA-only) on the CPU tensors too, raising
        NotImplementedError. CPU tensors must pass through untouched while the
        CUDA tensor is transferred to CPU."""
        cpu_tensor = torch.tensor([1.0, 2.0])
        tensors: dict[str, Any] = {
            "cuda_val": torch.tensor([0.5], device="cuda"),
            "cpu_val": cpu_tensor,
            "name": "task1",
        }
        cpu_tensors, event = transfer_tensors_to_cpu(tensors)
        self.assertIsNotNone(event)
        # CUDA tensor transferred to CPU.
        self.assertEqual(cpu_tensors["cuda_val"].device.type, "cpu")
        # CPU tensor passed through as the same object (not copied/pinned).
        self.assertIs(cpu_tensors["cpu_val"], cpu_tensor)
        # Non-tensor preserved.
        self.assertEqual(cpu_tensors["name"], "task1")
        if event is not None:
            event.synchronize()
        torch.testing.assert_close(cpu_tensors["cuda_val"], torch.tensor([0.5]))

    def test_cuda_transfer_destination_is_pinned(self) -> None:
        """The CPU destination must be pinned so cudaMemcpyAsync is truly
        non-blocking on the host. Without pinning, the driver stages
        through an internal pinned buffer and the host call blocks."""
        device = torch.device("cuda:0")
        tensors: dict[str, Any] = {"x": torch.randn(128, device=device)}
        cpu_tensors, _event = transfer_tensors_to_cpu(tensors)
        self.assertTrue(cpu_tensors["x"].is_pinned())
