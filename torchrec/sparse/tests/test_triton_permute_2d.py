#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("triton_permute_2d needs Triton")

from torchrec.distributed.comm_ops import (
    get_use_triton_permute_2d,
    set_use_triton_permute_2d,
)
from torchrec.sparse import triton_permute_2d


def _ref_permute_2d(
    permute: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    in_off = torch.zeros(lengths.numel() + 1, dtype=torch.int64)
    in_off[1:] = lengths.reshape(-1).cumsum(0)
    b = lengths.shape[1]
    out_vals = []
    out_weights = []
    for p_idx in permute.tolist():
        for bi in range(b):
            seg = p_idx * b + bi
            s = int(in_off[seg].item())
            e = int(in_off[seg + 1].item())
            out_vals.append(values[s:e])
            if weights is not None:
                out_weights.append(weights[s:e])
    vals = torch.cat(out_vals) if out_vals else values.new_empty(0)
    w_out = (
        (torch.cat(out_weights) if out_weights else weights.new_empty(0))
        if weights is not None
        else None
    )
    return lengths[permute], vals, w_out


class TritonPermute2dRoutingTest(unittest.TestCase):
    def tearDown(self) -> None:
        set_use_triton_permute_2d(False)

    def test_should_use_triton_gfx950_routing_thresholds(self) -> None:
        permute = torch.arange(16, dtype=torch.int32)
        lengths = torch.ones((16, 1024), dtype=torch.int32)  # n_seg = 16,384
        fake_dev = torch.device("cuda:0")

        # Default (gfx950_long_segments=False): defers below MIN_SEGMENTS (700k).
        set_use_triton_permute_2d(True)
        self.assertTrue(get_use_triton_permute_2d())
        self.assertFalse(triton_permute_2d.get_use_gfx950_long_segments())
        with (
            patch.object(torch.version, "hip", "6.4"),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
            ),
            patch.object(
                triton_permute_2d,
                "_is_gfx950_long_segments_enabled",
                wraps=triton_permute_2d._is_gfx950_long_segments_enabled,
            ),
        ):
            self.assertFalse(
                triton_permute_2d.should_use_triton(
                    permute, lengths, permuted_lengths_sum=16_384 * 512
                )
            )

        # Enabled on gfx950: routes when n_seg >= 16,384 and mean >= 512, not below.
        set_use_triton_permute_2d(True, gfx950_long_segments=True)
        self.assertTrue(triton_permute_2d.get_use_gfx950_long_segments())
        with (
            patch.object(torch.version, "hip", "6.4"),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-"),
            ),
        ):
            self.assertTrue(
                triton_permute_2d._is_gfx950_long_segments_enabled(fake_dev)
            )
            with patch.object(
                triton_permute_2d, "_is_gfx950_long_segments_enabled", return_value=True
            ):
                self.assertTrue(
                    triton_permute_2d.should_use_triton(
                        permute, lengths, permuted_lengths_sum=16_384 * 512
                    )
                )
                self.assertFalse(
                    triton_permute_2d.should_use_triton(
                        permute, lengths, permuted_lengths_sum=16_384 * 511
                    )
                )
                self.assertFalse(
                    triton_permute_2d.should_use_triton(
                        permute[:8], lengths, permuted_lengths_sum=8 * 1024 * 1024
                    )
                )

        # Non-gfx950 GPU never enables the gfx950 long-segment path.
        with (
            patch.object(torch.version, "hip", "6.4"),
            patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(gcnArchName="gfx942:sramecc+"),
            ),
        ):
            self.assertFalse(
                triton_permute_2d._is_gfx950_long_segments_enabled(fake_dev)
            )

    def test_gfx950_non_contiguous_falls_back_to_fbgemm(self) -> None:
        permute = torch.tensor([1, 0], dtype=torch.int32)
        lengths = torch.tensor([[2, 1], [1, 2]], dtype=torch.int32)
        # Non-contiguous slice forces fbgemm fallback when gfx950 long path is active.
        values = torch.arange(12, dtype=torch.int64)[::2]
        self.assertFalse(values.is_contiguous())
        sentinel = (lengths[permute], values.contiguous(), None)
        with (
            patch.object(
                triton_permute_2d, "_is_gfx950_long_segments_enabled", return_value=True
            ),
            patch.object(
                torch.ops.fbgemm, "permute_2D_sparse_data", return_value=sentinel
            ) as mock_fbgemm,
        ):
            got = triton_permute_2d.triton_permute_2d_sparse_data(
                permute, lengths, values, None, permuted_lengths_sum=6
            )
        mock_fbgemm.assert_called_once()
        self.assertIs(got, sentinel)

    def test_blocked_kernel_single_segment_fast_path_matches_reference_bitwise(
        self,
    ) -> None:
        use_interpret = os.environ.get("TRITON_INTERPRET") == "1"
        if not use_interpret and not torch.cuda.is_available():
            self.skipTest("requires TRITON_INTERPRET=1 or CUDA")
        dev = torch.device("cpu" if use_interpret else "cuda")

        kernel = triton_permute_2d._permute_2d_blocked_kernel
        # Mix a very long segment (triggers lo == hi SINGLE_SEGMENT_FAST_PATH blocks)
        # with short and zero-length segments (triggers lo < hi binary-search blocks).
        lengths = torch.tensor([[25, 0, 3], [2, 19, 1]], dtype=torch.int64)
        permute = torch.tensor([1, 0], dtype=torch.int64)
        n_total = int(lengths.sum().item())
        values = torch.arange(100, 100 + n_total, dtype=torch.int64)
        weights = torch.linspace(0.1, 5.0, n_total, dtype=torch.float32)

        for use_weights in (False, True):
            _, expected_v, expected_w = _ref_permute_2d(
                permute, lengths, values, weights if use_weights else None
            )
            flat_in = lengths.reshape(-1)
            in_off = torch.zeros(flat_in.numel() + 1, dtype=torch.int64)
            in_off[1:] = flat_in.cumsum(0)
            permuted_lengths = lengths[permute]
            flat_out = permuted_lengths.reshape(-1)
            out_off = torch.zeros(flat_out.numel() + 1, dtype=torch.int64)
            out_off[1:] = flat_out.cumsum(0)
            block = 8
            nb = (n_total + block - 1) // block
            starts = torch.arange(nb, dtype=torch.int64) * block
            ends = torch.clamp(starts + block - 1, max=n_total - 1)
            seg_lo = torch.searchsorted(out_off, starts, right=True) - 1
            seg_hi = torch.searchsorted(out_off, ends, right=True) - 1
            # Confirm both single-segment (lo == hi) and multi-segment (lo < hi) blocks exist.
            self.assertTrue(bool((seg_lo == seg_hi).any()))
            self.assertTrue(bool((seg_lo < seg_hi).any()))

            v_dev = values.to(dev)
            w_dev = weights.to(dev) if use_weights else v_dev
            out = torch.empty_like(v_dev)
            w_out = torch.empty_like(w_dev) if use_weights else v_dev
            kernel[(nb,)](
                v_dev,
                out,
                w_dev,
                w_out,
                in_off.to(dev),
                out_off.to(dev),
                permute.to(dev),
                seg_lo.to(dev),
                seg_hi.to(dev),
                lengths.shape[1],
                n_total,
                HAS_W=use_weights,
                BLOCK=block,
                SINGLE_SEGMENT_FAST_PATH=True,
            )
            self.assertTrue(torch.equal(out.cpu(), expected_v))
            if use_weights:
                assert expected_w is not None
                self.assertTrue(torch.equal(w_out.cpu(), expected_w))
