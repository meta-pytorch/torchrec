#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import re
import unittest
from unittest.mock import patch

import torch

try:
    import triton
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("sorted_index_select needs Triton")

import torchrec.modules.sorted_index_select as sorted_index_select_module
from torchrec.modules.sorted_index_select import sorted_index_select
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def _gfx950_asm(
    fn: object, signature: dict[str, str], constexprs: dict[str, object]
) -> str:
    source = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return triton.compile(
        source,
        target=GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 1, "num_stages": 2},
    ).asm["amdgcn"]


_ATOMIC_OP = re.compile(r"\b(buffer|global|flat)_atomic")


class SegChunkIsaTest(unittest.TestCase):
    def test_hot_row_paths_have_no_l2_writeback_or_invalidate_on_gfx950(
        self,
    ) -> None:
        signature = {
            "g_ptr": "*bf16",
            "perm_ptr": "*i64",
            "off_ptr": "*i64",
            "nchoff_ptr": "*i64",
            "out_ptr": "*fp32",
            "hoff_ptr": "*i64",
            "part_ptr": "*fp32",
            "num_rows": "i32",
            "D": "i32",
            "CHUNK": "constexpr",
            "grad_row_stride": "i64",
            "grad_col_stride": "i64",
            "BLOCK_D": "constexpr",
            "BUF": "constexpr",
            "ATOMIC_FREE": "constexpr",
            "DIRECT_ROWS": "constexpr",
        }
        # The BUF the reduce launches 128-wide rows with.
        buf = sorted_index_select_module._BUF_WIDE
        constexprs = {
            "CHUNK": 512,
            "BLOCK_D": 128,
            "BUF": buf,
            "DIRECT_ROWS": False,
        }
        relaxed = _gfx950_asm(
            sorted_index_select_module._seg_chunk,
            signature,
            {**constexprs, "ATOMIC_FREE": False},
        )
        atomic_free = _gfx950_asm(
            sorted_index_select_module._seg_chunk,
            signature,
            {**constexprs, "ATOMIC_FREE": True},
        )
        hot_sum = _gfx950_asm(
            sorted_index_select_module._hot_rows_sum,
            {
                "part_ptr": "*fp32",
                "hoff_ptr": "*i64",
                "hcnt_ptr": "*i64",
                "out_ptr": "*fp32",
                "num_rows": "i32",
                "D": "i32",
                "BLOCK_D": "constexpr",
                "BUF": "constexpr",
            },
            {"BLOCK_D": 128, "BUF": buf},
        )
        self.assertIn("atomic_add_f32", relaxed)
        self.assertIsNone(_ATOMIC_OP.search(atomic_free))
        self.assertIsNone(_ATOMIC_OP.search(hot_sum))
        for asm in (relaxed, atomic_free, hot_sum):
            self.assertNotIn("buffer_wbl2", asm)
            self.assertNotIn("buffer_inv", asm)

    def test_short_rows_compile_for_gfx950(self) -> None:
        asm = _gfx950_asm(
            sorted_index_select_module._seg_short_rows,
            {
                "grad_ptr": "*bf16",
                "perm_ptr": "*i64",
                "off_ptr": "*i64",
                "out_ptr": "*fp32",
                "num_rows": "i32",
                "D": "i32",
                "grad_row_stride": "i64",
                "grad_col_stride": "i64",
                "BLOCK_ROWS": "constexpr",
                "BLOCK_D": "constexpr",
                "MAX_COUNT": "constexpr",
            },
            {
                "BLOCK_ROWS": 8,
                "BLOCK_D": 256,
                "MAX_COUNT": 4,
            },
        )
        self.assertRegex(asm, r"\b(buffer|global|flat)_store")
        self.assertIsNone(_ATOMIC_OP.search(asm))

    def test_batch_short_rows_flag_keeps_cpu_backward(self) -> None:
        idx = torch.tensor([0, 1, 0, 3])
        emb = torch.arange(16, dtype=torch.float32).reshape(4, 4).requires_grad_()
        grad = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4).t()
        out = sorted_index_select(
            emb,
            idx,
            output_dtype=grad.dtype,
            atomic_free=True,
            direct_rows=True,
            batch_segment_rows=True,
        )
        (actual,) = torch.autograd.grad(out, emb, grad)
        expected = torch.zeros_like(emb).index_add_(0, idx, grad.float())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_embedding_collection_sorted_select_config_plumbing(self) -> None:
        from torchrec.modules.embedding_configs import EmbeddingConfig
        from torchrec.modules.embedding_modules import EmbeddingCollection
        from torchrec.modules.utils import construct_jagged_tensors
        from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

        ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="t0", embedding_dim=4, num_embeddings=8, feature_names=["f0"]
                )
            ]
        )
        self.assertFalse(ec.use_sorted_select())
        self.assertFalse(ec.sorted_select_direct_rows())
        self.assertFalse(ec.sorted_select_batch_segment_rows())
        ec.set_use_sorted_select(True, direct_rows=True, batch_segment_rows=True)
        self.assertTrue(ec.use_sorted_select())
        self.assertTrue(ec.sorted_select_direct_rows())
        self.assertTrue(ec.sorted_select_batch_segment_rows())
        ec.set_use_sorted_select(False, direct_rows=True, batch_segment_rows=True)
        self.assertFalse(ec.sorted_select_direct_rows())
        self.assertFalse(ec.sorted_select_batch_segment_rows())

        emb = torch.randn(2, 4, requires_grad=True)
        rev = torch.tensor([0, 1, 0, 1, 0])
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["f0"], values=torch.arange(5), lengths=torch.tensor([3, 2])
        )
        with (
            patch.object(torch.version, "hip", "6.4"),
            patch(
                "torchrec.modules.sorted_index_select.sorted_index_select",
                wraps=sorted_index_select,
            ) as spy,
        ):
            construct_jagged_tensors(
                embeddings=emb,
                features=kjt,
                embedding_names=["f0"],
                reverse_indices=rev,
                use_sorted_select=True,
                sorted_select_direct_rows=True,
                sorted_select_batch_segment_rows=True,
            )
        spy.assert_called_once()
        self.assertTrue(spy.call_args.kwargs["direct_rows"])
        self.assertTrue(spy.call_args.kwargs["atomic_free"])
        self.assertTrue(spy.call_args.kwargs["batch_segment_rows"])

    def test_sorted_index_select_fp32_reload_and_low_dup_fallback(self) -> None:
        reloaded = importlib.reload(sorted_index_select_module)
        self.assertTrue(
            hasattr(torch.ops.torchrec, "sorted_index_select_fp32_backward")
        )
        # Low-duplication (rows * 2 >= n) uses native FP32 fallback without sorting.
        emb = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
        idx = torch.tensor([0, 2, 4, 2, 5])
        grad = torch.randn(idx.numel(), 8, dtype=torch.bfloat16)
        with patch.object(
            reloaded,
            "_sorted_segment_reduce_backward",
            side_effect=AssertionError("should take low-dup native FP32 fallback"),
        ):
            out = reloaded.sorted_index_select_fp32(emb, idx)
            (actual,) = torch.autograd.grad(out, emb, grad)
        expected = torch.zeros_like(emb, dtype=torch.float32).index_add_(
            0, idx, grad.float()
        )
        torch.testing.assert_close(actual, expected.to(emb.dtype), rtol=0, atol=0)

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
