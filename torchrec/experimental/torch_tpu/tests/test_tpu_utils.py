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
    _pad_1d_tpu_from_base,
    bucket_capacity,
    mark_tpu_bucketed_base,
    mark_tpu_bucketed_cumsum,
    pad_1d_tpu,
    pad_2d_rows_tpu,
    slice_bucketed_rows_tpu,
    tpu_bucket_floor,
    tpu_defer_never,
    tpu_sync_boundary,
    TpuBucketConfig,
)


class _FakeTpuTensor(torch.Tensor):
    """CPU-backed Tensor subclass that reports ``device.type == 'tpu'`` for fast-path tests."""

    @property
    def device(self) -> torch.device:  # pyrefly: ignore[bad-override]
        return SimpleNamespace(type="tpu")  # pyrefly: ignore[bad-return]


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

    def test_pad_1d_and_2d_zero_tail_and_zero_padded_base(self) -> None:
        sync_calls: list[int] = []

        with patch(
            "torchrec.experimental.torch_tpu.tpu_utils.sync_tpu_tensors",
            side_effect=lambda ts: sync_calls.append(len(ts)),
        ):
            # 1. pad_1d_tpu with _tpu_zero_padded_base: zero-copy exact identity reuse (0 syncs).
            zp_base = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0], dtype=torch.int32)
            zp_view = zp_base[:3].as_subclass(_FakeTpuTensor)
            setattr(zp_view, "_tpu_zero_padded_base", zp_base)  # noqa: B010
            out_zp = pad_1d_tpu(zp_view, 8)
            self.assertIs(out_zp, zp_base)
            self.assertEqual(sync_calls, [])

            # 2. pad_1d_tpu with zero_tail=False (exact cap): returns x._base directly (0 syncs).
            base_1d = torch.tensor([1, 2, 3, 9, 9, 9, 9, 9], dtype=torch.int32)
            view_1d = base_1d[:3].as_subclass(_FakeTpuTensor)
            out_zt = pad_1d_tpu(view_1d, 8, zero_tail=False)
            self.assertIs(out_zt, base_1d)
            self.assertEqual(sync_calls, [])

            # 3. pad_1d_tpu with zero_tail=False (widening): copies entire base (including tail 9s).
            out_wide = pad_1d_tpu(view_1d, 12, zero_tail=False)
            self.assertEqual(tuple(out_wide.shape), (12,))
            self.assertTrue(torch.equal(out_wide[:8], base_1d))
            self.assertTrue(
                torch.equal(out_wide[8:], torch.zeros(4, dtype=torch.int32))
            )
            self.assertEqual(sync_calls, [1, 1])

            # 4. pad_1d_tpu with fill_last=True & mark_tpu_bucketed_cumsum: zero-copy reuse (0 syncs).
            sync_calls.clear()
            cumsum_base = torch.tensor([0, 2, 5, 5, 5, 5, 5, 5], dtype=torch.int32)
            cumsum_view = mark_tpu_bucketed_cumsum(
                cumsum_base[:3].as_subclass(_FakeTpuTensor), cumsum_base
            )
            out_cs = pad_1d_tpu(cumsum_view, 8, fill_last=True)
            self.assertIs(out_cs, cumsum_base)
            self.assertEqual(sync_calls, [])

            # 5. pad_2d_rows_tpu with zero_tail=False: copies static base (preserves rows 2:4)
            # into a fresh synced buffer both when widening (4 -> 8) and when b_rows == cap (4 == 4).
            base_2d = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4).clone()
            view_2d = base_2d[:2].as_subclass(_FakeTpuTensor)
            out_2d_wide = pad_2d_rows_tpu(view_2d, 8, zero_tail=False)
            self.assertIsNot(out_2d_wide, base_2d)
            self.assertEqual(tuple(out_2d_wide.shape), (8, 4))
            self.assertTrue(torch.equal(out_2d_wide[:4], base_2d))
            self.assertTrue(torch.equal(out_2d_wide[4:], torch.zeros(4, 4)))
            self.assertEqual(sync_calls, [1, 1])

            sync_calls.clear()
            out_2d_eq = pad_2d_rows_tpu(view_2d, 4, zero_tail=False)
            self.assertIsNot(out_2d_eq, base_2d)
            self.assertTrue(torch.equal(out_2d_eq, base_2d))
            self.assertEqual(sync_calls, [1, 1])

            # 6. slice_bucketed_rows_tpu backward decouples grad_out._base[:cap_rows] on TPU.
            sync_calls.clear()
            fwd_in = torch.zeros(4, 4, requires_grad=True)
            sliced = slice_bucketed_rows_tpu(fwd_in, 2)
            self.assertEqual(tuple(sliced.shape), (2, 4))
            grad_base = torch.arange(1, 25, dtype=torch.float32).reshape(6, 4).clone()
            grad_view = grad_base[:2].as_subclass(_FakeTpuTensor)
            sliced.backward(grad_view)
            self.assertIsNotNone(fwd_in.grad)
            assert fwd_in.grad is not None
            self.assertTrue(torch.equal(fwd_in.grad, grad_base[:4]))
            self.assertEqual(sync_calls, [1])

            # 7. Dtype-reinterpreting view must NOT reuse mismatched-dtype _base.
            sync_calls.clear()
            f32_base = torch.ones(8, dtype=torch.float32)
            i32_view = f32_base.view(torch.int32).as_subclass(_FakeTpuTensor)
            out_i32 = pad_1d_tpu(i32_view, 16, zero_tail=False)
            self.assertEqual(out_i32.dtype, torch.int32)
            self.assertIsNot(out_i32, f32_base)
            self.assertTrue(torch.equal(out_i32[:8], i32_view))
            self.assertTrue(torch.equal(out_i32[8:], torch.zeros(8, dtype=torch.int32)))
            self.assertEqual(sync_calls, [1, 1])

    def test_pad_1d_tpu_from_base_widens_zero_padded_base(self) -> None:
        base_1d = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0], dtype=torch.int32)
        view_1d = base_1d[:3]
        setattr(view_1d, "_tpu_zero_padded_base", base_1d)  # noqa: B010
        exact = _pad_1d_tpu_from_base(view_1d, 8, zero_tail=True)
        self.assertIs(exact, base_1d)
        widened = _pad_1d_tpu_from_base(view_1d, 16, zero_tail=True)
        self.assertIsNotNone(widened)
        assert widened is not None
        self.assertEqual(widened.numel(), 16)
        self.assertTrue(torch.equal(widened[:8], base_1d))
        self.assertTrue(torch.equal(widened[8:], torch.zeros(8, dtype=torch.int32)))

    def test_tpu_bucket_config_values(self) -> None:
        for floor in (
            TpuBucketConfig.INDEX,
            TpuBucketConfig.BAG,
            TpuBucketConfig.KJT_CHUNK,
        ):
            self.assertGreater(floor, 0)
            self.assertEqual(floor & (floor - 1), 0)
        self.assertGreaterEqual(TpuBucketConfig.INDEX, TpuBucketConfig.BAG)

    def test_pad_1d_tpu_dynamic_slice_bucketed_base(self) -> None:
        calls: list[tuple[int, int, int]] = []

        def fake_dynamic_slice(
            inp: torch.Tensor,
            start_indices: list[torch.Tensor],
            slice_sizes: list[int],
        ) -> torch.Tensor:
            start = int(start_indices[0].item())
            size = slice_sizes[0]
            # Simulate XLA's start clamping to verify F.pad prevents truncation.
            clamped = min(max(start, 0), inp.size(0) - size)
            calls.append((inp.size(0), clamped, size))
            return inp[clamped : clamped + size]

        fake_tpu_ns = type(
            "_FakeTpuNs", (), {"_dynamic_slice": staticmethod(fake_dynamic_slice)}
        )()
        with (
            patch.object(torch.ops, "tpu", fake_tpu_ns, create=True),
            patch(
                "torchrec.experimental.torch_tpu.tpu_utils.sync_tpu_tensors",
                return_value=None,
            ),
        ):
            # Tagged 1D bucketed bases (incl. non-power-of-2 bucket 192 & clamping cases)
            for b_len, start, n, cap, zt in (
                (128, 0, 5, 256, True),
                (128, 100, 28, 128, True),
                (192, 150, 42, 128, True),
                (256, 200, 50, 128, True),
                (256, 200, 50, 128, False),
            ):
                base = mark_tpu_bucketed_base(
                    torch.arange(1, b_len + 1, dtype=torch.int32)
                )
                view = base[start : start + n].as_subclass(_FakeTpuTensor)
                out = _pad_1d_tpu_from_base(view, cap, zero_tail=zt)
                self.assertIsNotNone(out)
                assert out is not None
                self.assertEqual(out.numel(), cap)
                self.assertTrue(torch.equal(out[:n], base[start : start + n]))
                if zt:
                    self.assertTrue(
                        torch.equal(out[n:], torch.zeros(cap - n, dtype=torch.int32))
                    )

            # Tagged 2D bucketed base (e.g. from permute_2D_sparse_data -> view(-1))
            base_2d = mark_tpu_bucketed_base(
                torch.arange(1, 257, dtype=torch.int32).reshape(128, 2)
            )
            view_2d = base_2d.view(-1)[150:200].as_subclass(_FakeTpuTensor)
            out_2d = _pad_1d_tpu_from_base(view_2d, 128, zero_tail=True)
            self.assertIsNotNone(out_2d)
            assert out_2d is not None
            self.assertEqual(out_2d.numel(), 128)
            self.assertTrue(torch.equal(out_2d[:50], base_2d.view(-1)[150:200]))
            self.assertTrue(
                torch.equal(out_2d[50:], torch.zeros(78, dtype=torch.int32))
            )

            # Untagged power-of-2 base must NOT trigger _dynamic_slice (no false positives)
            untagged_base = torch.arange(1, 129, dtype=torch.int32)
            untagged_view = untagged_base[10:30].as_subclass(_FakeTpuTensor)
            self.assertIsNone(_pad_1d_tpu_from_base(untagged_view, 128, zero_tail=True))
            self.assertEqual(len(calls), 6)

    def test_tpu_bucket_floor_restores(self) -> None:
        orig_idx, orig_chunk = TpuBucketConfig.INDEX, TpuBucketConfig.KJT_CHUNK
        with tpu_bucket_floor(2**26):
            self.assertEqual(TpuBucketConfig.INDEX, 2**26)
            self.assertEqual(TpuBucketConfig.KJT_CHUNK, 2**19)
        self.assertEqual(TpuBucketConfig.INDEX, orig_idx)
        self.assertEqual(TpuBucketConfig.KJT_CHUNK, orig_chunk)
        with self.assertRaises(RuntimeError):
            with tpu_bucket_floor(2**25):
                raise RuntimeError("boom")
        self.assertEqual(TpuBucketConfig.INDEX, orig_idx)
        self.assertEqual(TpuBucketConfig.KJT_CHUNK, orig_chunk)
