#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("sorted_index_select needs Triton")

from torchrec.modules.sorted_index_select import sorted_index_select


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class SortedIndexSelectGfx950Test(unittest.TestCase):
    def test_direct_rows_and_batch_short_rows_match_baseline(self) -> None:
        if torch.version.hip is None or not torch.cuda.get_device_properties(
            0
        ).gcnArchName.startswith("gfx950"):
            self.skipTest("requires gfx950")
        for counts_list in ([0, 1, 2, 3, 4, 5, 511, 512, 513], [1, 2, 4, 6, 515]):
            counts = torch.tensor(counts_list, device="cuda")
            idx = torch.repeat_interleave(counts)
            emb = torch.randn(len(counts_list), 96, device="cuda", requires_grad=True)
            grad = torch.randn(96, idx.numel(), dtype=torch.bfloat16, device="cuda").t()
            grads = []
            for direct_rows, batch_segment_rows in (
                (False, False),
                (True, False),
                (True, True),
            ):
                out = sorted_index_select(
                    emb,
                    idx,
                    output_dtype=grad.dtype,
                    atomic_free=True,
                    direct_rows=direct_rows,
                    batch_segment_rows=batch_segment_rows,
                )
                (actual,) = torch.autograd.grad(out, emb, grad)
                grads.append(actual)
            torch.testing.assert_close(grads[1], grads[0], rtol=0, atol=0)
            torch.testing.assert_close(grads[2], grads[0], rtol=0, atol=0)
