#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from unittest.mock import patch

import torch
import torchrec.modules.sorted_index_select as sorted_index_select_module
import triton
from torchrec.modules.sorted_index_select import sorted_index_select
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def _grads(
    num_rows: int, n: int, d: int, hot_frac: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    idx = torch.randint(0, num_rows, (n,), device="cuda", generator=g)
    # Row 0 plays the padding row: hot, so its segment spans many chunks.
    idx[torch.rand(n, device="cuda", generator=g) < hot_frac] = 0
    emb = torch.randn(num_rows, d, device="cuda", generator=g, requires_grad=True)
    w = torch.randn(n, d, device="cuda", generator=g)
    (got,) = torch.autograd.grad((sorted_index_select(emb, idx) * w).sum(), emb)
    ref = torch.zeros(num_rows, d, dtype=torch.float64, device="cuda")
    ref.index_add_(0, idx, w.double())
    return got.double(), ref


class SegChunkIsaTest(unittest.TestCase):
    def test_hot_row_atomics_have_no_l2_writeback_or_invalidate_on_gfx950(
        self,
    ) -> None:
        signature = {
            "g_ptr": "*bf16",
            "perm_ptr": "*i64",
            "off_ptr": "*i64",
            "nchoff_ptr": "*i64",
            "out_ptr": "*fp32",
            "num_rows": "i32",
            "D": "i32",
            "CHUNK": "constexpr",
            "BLOCK_D": "constexpr",
            "BUF": "constexpr",
        }
        source = ASTSource(
            fn=sorted_index_select_module._seg_chunk,
            signature=signature,
            constexprs={"CHUNK": 512, "BLOCK_D": 128, "BUF": 16},
        )
        asm = triton.compile(
            source,
            target=GPUTarget("hip", "gfx950", 64),
            options={"num_warps": 1, "num_stages": 2},
        ).asm["amdgcn"]
        self.assertIn("atomic_add_f32", asm)
        self.assertNotIn("buffer_wbl2", asm)
        self.assertNotIn("buffer_inv", asm)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class SortedIndexSelectBackwardTest(unittest.TestCase):
    def test_matches_fp64_reference(self) -> None:
        cases = (
            (1_000, 300_000, 128, 0.4, 0),  # few rows, sentinel-hot (extras-like)
            # ~12x duplication plus a hot padding row (expand-back-like)
            (50_000, 600_000, 128, 0.45, 1),
            (2_000, 100_000, 96, 0.0, 2),  # D not a power of two
            (500, 1_000, 64, 0.0, 3),  # num_rows * 2 >= N: native fallback path
        )
        for num_rows, n, d, hot, seed in cases:
            with self.subTest(num_rows=num_rows, n=n, d=d):
                got, ref = _grads(num_rows, n, d, hot, seed)
                scale = ref.abs().max().clamp(min=1.0)
                torch.testing.assert_close(got / scale, ref / scale, rtol=0, atol=1e-5)

    def test_transposed_grad(self) -> None:
        # The kernel reads grad_out rows in place, so a strided grad_out must be handled.
        g = torch.Generator(device="cuda").manual_seed(4)
        idx = torch.randint(0, 1_000, (100_000,), device="cuda", generator=g)
        emb = torch.randn(1_000, 64, device="cuda", generator=g, requires_grad=True)
        w = torch.randn(64, 100_000, device="cuda", generator=g)
        (got,) = torch.autograd.grad((sorted_index_select(emb, idx).t() * w).sum(), emb)
        ref = torch.zeros(1_000, 64, dtype=torch.float64, device="cuda")
        ref.index_add_(0, idx, w.t().double())
        scale = ref.abs().max().clamp(min=1.0)
        torch.testing.assert_close(got.double() / scale, ref / scale, rtol=0, atol=1e-5)

    def test_force_sorted_accumulates_bf16_in_fp32(self) -> None:
        # Few repeats overall (num_rows * 2 >= N, the native fallback's regime) but one
        # row hit 1,000 times: a bf16 accumulator stalls at 256 (257 rounds back to
        # 256), an fp32 one reaches 1,000, which bf16 represents exactly.
        idx = torch.cat(
            [
                torch.full((1_000,), 7, device="cuda"),
                torch.arange(100, 600, device="cuda"),
            ]
        )
        emb = torch.zeros(1_000, 8, device="cuda", dtype=torch.bfloat16)
        emb.requires_grad_(True)
        grad = torch.ones(idx.numel(), 8, device="cuda", dtype=torch.bfloat16)
        (got,) = torch.autograd.grad(
            sorted_index_select(emb, idx, force_sorted=True), emb, grad
        )
        ref = torch.zeros(1_000, 8, dtype=torch.float64, device="cuda")
        ref.index_add_(0, idx, grad.double())
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(got, ref.to(torch.bfloat16), rtol=0, atol=0)

    def test_force_sorted_with_far_fewer_indices_than_rows(self) -> None:
        # N << num_rows (a small group gathering from a large buffer), with a hot row
        # spanning several chunks, all-distinct rows, and an empty gather: the launch is
        # sized from N, not num_rows, and must still cover every work item.
        g = torch.Generator(device="cuda").manual_seed(6)
        for n, hot in ((4_000, 0.75), (4_000, 0.0), (0, 0.0)):
            with self.subTest(n=n, hot=hot):
                idx = torch.randint(0, 300_000, (n,), device="cuda", generator=g)
                idx[torch.rand(n, device="cuda", generator=g) < hot] = 7
                emb = torch.zeros(300_000, 16, device="cuda", requires_grad=True)
                out = sorted_index_select(
                    emb, idx, force_sorted=True, output_dtype=torch.bfloat16
                )
                grad = torch.randn(n, 16, device="cuda", generator=g).bfloat16()
                (got,) = torch.autograd.grad(out, emb, grad)
                ref = torch.zeros(300_000, 16, dtype=torch.float64, device="cuda")
                ref.index_add_(0, idx, grad.double())
                scale = ref.abs().max().clamp(min=1.0)
                torch.testing.assert_close(
                    got.double() / scale, ref / scale, rtol=0, atol=1e-5
                )

    def test_output_dtype_forward_is_the_gather_then_cast(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(5)
        emb = torch.randn(1_000, 64, device="cuda", generator=g)
        idx = torch.randint(0, 1_000, (10_000,), device="cuda", generator=g)
        ref = emb.index_select(0, idx).to(torch.bfloat16)
        # A chunk smaller than the gather, so the loop and its tail both run.
        with patch.object(
            sorted_index_select_module, "_GATHER_CHUNK_ELEMS", 64 * 3_000
        ):
            got = sorted_index_select(emb, idx, output_dtype=torch.bfloat16)
        self.assertEqual(got.dtype, torch.bfloat16)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_output_dtype_backward_returns_the_fp32_sums(self) -> None:
        # bf16 gradients, one row hit 1,000 times with 1.0 and once with 2**-7: the fp32
        # sum 1000.0078125 is exact, while bf16 (spacing 4 near 1,000) would return
        # 1000. Autograd casts a returned gradient to the input's dtype, so only the
        # value can tell an fp32 result from a bf16 one.
        idx = torch.cat(
            [
                torch.full((1_001,), 7, device="cuda"),
                torch.arange(100, 600, device="cuda"),
            ]
        )
        emb = torch.zeros(1_000, 8, device="cuda", requires_grad=True)
        out = sorted_index_select(
            emb, idx, force_sorted=True, output_dtype=torch.bfloat16
        )
        grad = torch.ones_like(out)
        grad[1_000] = 2**-7
        (got,) = torch.autograd.grad(out, emb, grad)
        ref = torch.zeros(1_000, 8, dtype=torch.float64, device="cuda")
        ref.index_add_(0, idx, grad.double())
        self.assertEqual(ref[7, 0].item(), 1000.0078125)
        torch.testing.assert_close(got.double(), ref, rtol=0, atol=0)

    def test_cpu_backward_uses_the_native_reduce(self) -> None:
        # The sorted reduce is a Triton kernel; on CPU even force_sorted, and a gather
        # that repeats enough to pick the sorted path, must take the native reduce.
        idx = torch.randint(0, 50, (2_000,))
        emb = torch.zeros(50, 4, requires_grad=True)
        out = sorted_index_select(
            emb, idx, force_sorted=True, output_dtype=torch.bfloat16
        )
        (got,) = torch.autograd.grad(out, emb, torch.ones_like(out))
        ref = torch.zeros(50, 4, dtype=torch.float64)
        ref.index_add_(0, idx, torch.ones(idx.numel(), 4, dtype=torch.float64))
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got.double(), ref, rtol=0, atol=0)

    def test_forward_is_index_select(self) -> None:
        emb = torch.randn(10, 4, device="cuda")
        idx = torch.tensor([3, 3, 0, 9], device="cuda")
        torch.testing.assert_close(
            sorted_index_select(emb, idx), emb.index_select(0, idx), rtol=0, atol=0
        )

    def test_stage_hook_names_each_stage_in_queue_order(self) -> None:
        def stages(device: str, compiling: bool = False) -> list[str]:
            names: list[str] = []
            # 3,000 indices into 1,000 rows: enough repeats for the sorted reduce.
            idx = torch.full((3_000,), 7, device=device)
            emb = torch.zeros(1_000, 8, device=device, requires_grad=True)
            with (
                patch.object(sorted_index_select_module, "stage_hook", names.append),
                patch.object(torch.compiler, "is_compiling", return_value=compiling),
            ):
                sorted_index_select(emb, idx).sum().backward()
            return [name.removesuffix(" n=3000") for name in names]

        fwd = ["sis_fwd", "sis_fwd_done"]
        self.assertEqual(
            stages("cuda"),
            fwd
            + [
                "sis_bwd_sort",
                "sis_bwd_searchsorted",
                "sis_bwd_cumsum",
                "sis_bwd_zero",
                "sis_bwd_seg_chunk",
                "sis_bwd_cast",
                "sis_bwd_done",
            ],
        )
        self.assertEqual(stages("cpu"), fwd + ["sis_bwd_native", "sis_bwd_done"])
        self.assertEqual(stages("cpu", compiling=True), [])
