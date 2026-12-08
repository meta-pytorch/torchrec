#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import unittest
from enum import Enum
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torchrec.experimental.torch_tpu.tpu_utils import (
    bucket_capacity,
    pad_1d_tpu,
    pad_2d_rows_tpu,
    tpu_defer_never,
    tpu_sync_boundary,
)


class TpuUtilsTest(unittest.TestCase):
    def test_bucket_capacity(self) -> None:
        self.assertEqual(bucket_capacity(0, min_capacity=16), 16)
        self.assertEqual(bucket_capacity(16, min_capacity=16), 16)
        self.assertEqual(bucket_capacity(17, min_capacity=16), 32)
        self.assertEqual(bucket_capacity(1024, min_capacity=1024), 1024)
        self.assertEqual(bucket_capacity(1025, min_capacity=1024), 2048)
        for size in (17, 100, 1025, 10_000, 1_000_001):
            b2 = bucket_capacity(size, min_capacity=16, steps_per_pow2=2)
            self.assertGreaterEqual(b2, size)
            self.assertLessEqual(b2 - size, size // 2 + 16)
            b4 = bucket_capacity(size, min_capacity=16, steps_per_pow2=4)
            self.assertGreaterEqual(b4, size)
            self.assertLessEqual(b4 - size, size // 4 + 16)

    def test_pad_1d_tpu_cpu(self) -> None:
        x = torch.tensor([1, 2, 3], dtype=torch.int32)
        self.assertIs(pad_1d_tpu(x, 3), x)
        self.assertTrue(
            torch.equal(
                pad_1d_tpu(x, 5), torch.tensor([1, 2, 3, 0, 0], dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                pad_1d_tpu(x, 5, fill_last=True),
                torch.tensor([1, 2, 3, 3, 3], dtype=torch.int32),
            )
        )
        with self.assertRaises(ValueError):
            pad_1d_tpu(x, 2)

    def test_pad_2d_rows_tpu_autograd(self) -> None:
        x = torch.randn(3, 4, requires_grad=True)
        self.assertIs(pad_2d_rows_tpu(x, 3), x)
        with self.assertRaises(ValueError):
            pad_2d_rows_tpu(x, 2)
        padded = pad_2d_rows_tpu(x, 6)
        self.assertEqual(tuple(padded.shape), (6, 4))
        self.assertTrue(torch.equal(padded[:3], x))
        self.assertTrue(torch.equal(padded[3:], torch.zeros(3, 4)))
        padded[:3].sum().backward()
        self.assertIsNotNone(x.grad)
        assert x.grad is not None
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))

    def test_tpu_sync_boundary_cpu_noop(self) -> None:
        x = torch.randn(2, 3, requires_grad=True)
        y = tpu_sync_boundary(x)
        self.assertIs(y, x)

    def test_tpu_defer_never_cpu_noop_and_tpu_mock(self) -> None:
        events: list[str] = []

        @tpu_defer_never
        def fn(a: torch.Tensor, scale: int = 1) -> torch.Tensor:
            events.append("body")
            return a * scale

        # CPU tensor: bypasses TPU hooks completely.
        cpu_x = torch.tensor([1, 2])
        out = fn(cpu_x, scale=3)
        self.assertTrue(torch.equal(out, torch.tensor([3, 6])))
        self.assertEqual(events, ["body"])

        # Mocked TPU path: verifies entry sync runs before set_eager_mode(DEFER_NEVER).
        events.clear()

        class _FakeMode(Enum):
            DEFER_NEVER = "DEFER_NEVER"

        @contextlib.contextmanager
        def _fake_set_eager_mode(mode: _FakeMode):
            events.append(f"enter:{mode.value}")
            try:
                yield
            finally:
                events.append("exit")

        fake_tpu = SimpleNamespace(
            EagerMode=_FakeMode, set_eager_mode=_fake_set_eager_mode
        )
        with (
            patch(
                "torchrec.experimental.torch_tpu.tpu_utils._collect_tpu_tensors",
                return_value=[cpu_x],
            ),
            patch(
                "torchrec.experimental.torch_tpu.tpu_utils.sync_tpu_tensors",
                side_effect=lambda ts: events.append(f"sync:{len(ts)}"),
            ),
            patch.object(torch, "tpu", fake_tpu, create=True),
        ):
            res = fn(cpu_x, scale=2)
        self.assertTrue(torch.equal(res, torch.tensor([2, 4])))
        self.assertEqual(events, ["sync:1", "enter:DEFER_NEVER", "body", "exit"])
