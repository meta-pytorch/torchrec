#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import itertools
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


def _atomic_free_grad(
    emb: torch.Tensor, idx: torch.Tensor, grad: torch.Tensor
) -> torch.Tensor:
    out = sorted_index_select(emb, idx, output_dtype=grad.dtype, atomic_free=True)
    (got,) = torch.autograd.grad(out, emb, grad)
    return got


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


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class SortedIndexSelectBackwardTest(unittest.TestCase):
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
        def stages(
            device: str, compiling: bool = False, atomic_free: bool = False
        ) -> list[str]:
            names: list[str] = []
            # 3,000 indices into 1,000 rows: enough repeats for the sorted reduce.
            idx = torch.full((3_000,), 7, device=device)
            emb = torch.zeros(1_000, 8, device=device, requires_grad=True)
            with (
                patch.object(sorted_index_select_module, "stage_hook", names.append),
                patch.object(torch.compiler, "is_compiling", return_value=compiling),
            ):
                sorted_index_select(emb, idx, atomic_free=atomic_free).sum().backward()
            return [name.removesuffix(" n=3000") for name in names]

        fwd = ["sis_fwd", "sis_fwd_done"]
        sorted_bwd = [
            "sis_bwd_sort",
            "sis_bwd_searchsorted",
            "sis_bwd_cumsum",
            "sis_bwd_zero",
            "sis_bwd_seg_chunk",
        ]
        tail = ["sis_bwd_cast", "sis_bwd_done"]
        self.assertEqual(stages("cuda"), fwd + sorted_bwd + tail)
        self.assertEqual(
            stages("cuda", atomic_free=True),
            fwd
            + sorted_bwd[:-1]
            + ["sis_bwd_hot_meta", "sis_bwd_seg_chunk", "sis_bwd_hot_sum"]
            + tail,
        )
        self.assertEqual(stages("cpu"), fwd + ["sis_bwd_native", "sis_bwd_done"])
        self.assertEqual(stages("cpu", compiling=True), [])

    def test_atomic_free_reduce_is_exact_deterministic_and_matches_fp64(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(8)
        # Row 2k gets the k-th count (around the 512-entry chunk boundaries); odd rows
        # stay empty.
        counts = (1, 511, 512, 513, 1023, 1024, 1025, 4097)
        boundary = torch.cat(
            [
                torch.full((c,), 2 * k, device="cuda", dtype=torch.long)
                for k, c in enumerate(counts)
            ]
        )
        hot = torch.randint(0, 2_000, (300_000,), device="cuda", generator=g)
        hot[torch.rand(300_000, device="cuda", generator=g) < 0.4] = 7
        cases = (
            (
                2 * len(counts),
                boundary[torch.randperm(boundary.numel(), device="cuda")],
            ),
            (2_000, hot),
            # Few repeats: atomic_free keeps the sorted reduce instead of index_add.
            (5_000, torch.randint(0, 5_000, (6_000,), device="cuda", generator=g)),
            (300, torch.empty(0, device="cuda", dtype=torch.long)),
            # One row, hot.
            (1, torch.zeros(1_500, device="cuda", dtype=torch.long)),
            # Every row at 513 indices: 2 work items each, 200 of the 201 scratch slots.
            (100, torch.arange(100, device="cuda").repeat_interleave(513)),
        )
        reduce = sorted_index_select_module._sorted_segment_reduce_backward
        for num_rows, idx in cases:
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(num_rows=num_rows, n=idx.numel(), dtype=dtype):
                    n = idx.numel()
                    ones = torch.ones(n, 96, device="cuda", dtype=dtype)
                    got = reduce(ones, idx, num_rows, False, torch.float32, True)
                    want = torch.bincount(idx, minlength=num_rows).float()
                    self.assertTrue(torch.equal(got, want[:, None].expand_as(got)))
                    grad = torch.randn(n, 96, device="cuda", generator=g).to(dtype)
                    a = reduce(grad, idx, num_rows, False, torch.float32, True)
                    b = reduce(grad, idx, num_rows, False, torch.float32, True)
                    # Bit for bit (an int view also tells -0.0 from 0.0).
                    self.assertTrue(
                        torch.equal(a.view(torch.int32), b.view(torch.int32))
                    )
                    ref = torch.zeros(num_rows, 96, dtype=torch.float64, device="cuda")
                    ref.index_add_(0, idx, grad.double())
                    scale = ref.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
                    err = ((a.double() - ref).abs() / scale).max().item()
                    self.assertLess(err, 1e-5)

    def _check_atomic_free_chunk(self, chunk: int) -> None:
        # Gathers of 2**21 or more indices take chunks of 1,024 to 8,192 entries.
        # Pinning _chunk_size's bounds gives small gathers those chunks, through the
        # same scratch and grid sizing and the same kernels. Rows at chunk - 1, chunk,
        # chunk + 1 and 2 * chunk + 1 indices: short rows just under and at a full
        # chunk, then hot rows of two and three partials. 16 and 96 wide: 64 and 32
        # BUF lanes.
        g = torch.Generator(device="cuda").manual_seed(9)
        counts = (chunk - 1, chunk, chunk + 1, 2 * chunk + 1)
        boundary = torch.cat(
            [
                torch.full((c,), 2 * k, device="cuda", dtype=torch.long)
                for k, c in enumerate(counts)
            ]
        )
        order = torch.randperm(boundary.numel(), device="cuda", generator=g)
        cases = (
            (2 * len(counts), boundary[order]),
            # Every row at chunk + 1 indices: 2 work items each, 16 of the 17 scratch
            # slots.
            (8, torch.arange(8, device="cuda").repeat_interleave(chunk + 1)),
            # One row, hot: four partials.
            (1, torch.zeros(3 * chunk + 5, device="cuda", dtype=torch.long)),
            (300, torch.empty(0, device="cuda", dtype=torch.long)),
        )
        for (num_rows, idx), d in itertools.product(cases, (16, 96)):
            n = idx.numel()
            with (
                self.subTest(num_rows=num_rows, n=n, d=d),
                patch.multiple(
                    sorted_index_select_module, _CHUNK_MIN=chunk, _CHUNK_MAX=chunk
                ),
            ):
                emb = torch.zeros(num_rows, d, device="cuda", requires_grad=True)
                ones = torch.ones(n, d, device="cuda", dtype=torch.bfloat16)
                got = _atomic_free_grad(emb, idx, ones)
                want = torch.bincount(idx, minlength=num_rows).float()
                self.assertTrue(torch.equal(got, want[:, None].expand_as(got)))
                grad = torch.randn(n, d, device="cuda", generator=g).bfloat16()
                a = _atomic_free_grad(emb, idx, grad)
                b = _atomic_free_grad(emb, idx, grad)
                # Bit for bit (an int view also tells -0.0 from 0.0).
                self.assertTrue(torch.equal(a.view(torch.int32), b.view(torch.int32)))
                ref = torch.zeros(num_rows, d, dtype=torch.float64, device="cuda")
                ref.index_add_(0, idx, grad.double())
                scale = ref.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
                torch.testing.assert_close(
                    a.double() / scale, ref / scale, rtol=0, atol=1e-5
                )

    def test_atomic_free_reduce_is_exact_at_1024_entry_chunks(self) -> None:
        self._check_atomic_free_chunk(1_024)

    def test_atomic_free_reduce_is_exact_at_8192_entry_chunks(self) -> None:
        self._check_atomic_free_chunk(8_192)
