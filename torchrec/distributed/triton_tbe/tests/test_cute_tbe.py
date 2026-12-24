#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from itertools import product
from typing import TYPE_CHECKING
from unittest import mock

import torch

# The CuTe kernels need a Blackwell GPU. Elsewhere (OSS CI) skip without importing
# the Triton TBE, whose dependencies (triton_kernels) may not be installed.
_BLACKWELL: bool = (
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
)

if TYPE_CHECKING or _BLACKWELL:
    import torchrec.distributed.triton_tbe.triton_table_batched_embeddings as ttbe
    from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType
    from fbgemm_gpu.tbe.utils import generate_requests_for_grouped_tables
    from torchrec.distributed.triton_tbe import cute_tbe_launchers


def _forward(Es, Ds, Ls, B, weighted, cute, bad_index=False, vbe=False):
    """Pooled output and bounds-check warning count of one Triton TBE forward,
    with or without the CuTe kernels."""
    torch.manual_seed(0)
    dev = torch.device("cuda")
    ftm = list(range(len(Es)))
    # VBE: a different batch size per feature.
    Bs = [B - 97 * t for t in range(len(Es))] if vbe else B
    req = generate_requests_for_grouped_tables(
        1,
        Bs,
        len(Es),
        max(Ls),
        max(Es),
        Ls=Ls,
        feature_table_map=ftm,
        Es=Es,
        weighted=weighted,
    )[0]
    m = ttbe.TritonTableBatchedEmbeddingBags(
        list(zip(Es, Ds)),
        feature_table_map=ftm,
        weights_precision=torch.float16,
        output_dtype=torch.float32,
        stochastic_rounding=False,
        learning_rate=0.01,
        eps=0.1,
        optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
        device=dev,
        fused_bounds_check=True,
        enable_triton_tbe_optimizations=True,
        cute_kernels=cute,
    )
    torch.manual_seed(1)
    m.weight.data.uniform_(-1.0, 1.0)
    indices = req.indices.clone()
    if bad_index:
        indices[0] = Es[0] + 7  # out of range: repaired to 0 and counted
    out = m(
        indices,
        req.offsets.clone(),
        req.per_sample_weights,
        batch_size_per_feature_per_rank=req.Bs_per_feature_per_rank,
    )
    torch.cuda.synchronize()
    warnings = m.bounds_check_warning.item()
    return out.detach(), indices, warnings


def _train_step(
    Es,
    Ds,
    ftm,
    Ls,
    B,
    cute,
    weighted=False,
    vbe=False,
    optimizer=None,
    stochastic_rounding=False,
):
    """Weights and momentum after one Triton TBE forward + backward, with or
    without the CuTe kernels (rowwise Adagrad unless optimizer is given)."""
    if optimizer is None:
        optimizer = OptimType.EXACT_ROWWISE_ADAGRAD
    torch.manual_seed(0)
    dev = torch.device("cuda")
    req = generate_requests_for_grouped_tables(
        1,
        [B - 97 * t for t in range(len(ftm))] if vbe else B,  # VBE: B per feature
        len(Es),
        max(Ls),
        max(Es),
        Ls=Ls,
        feature_table_map=ftm,
        Es=Es,
        weighted=weighted,
    )[0]
    m = ttbe.TritonTableBatchedEmbeddingBags(
        list(zip(Es, Ds)),
        feature_table_map=ftm,
        weights_precision=torch.float16,
        output_dtype=torch.float32,
        stochastic_rounding=stochastic_rounding,
        learning_rate=0.01,
        eps=0.1,
        optimizer=optimizer,
        device=dev,
        enable_triton_tbe_optimizations=True,
        cute_kernels=cute,
    )
    torch.manual_seed(1)
    m.weight.data.uniform_(-1.0, 1.0)
    out = m(
        req.indices.clone(),
        req.offsets.clone(),
        req.per_sample_weights,
        batch_size_per_feature_per_rank=req.Bs_per_feature_per_rank,
    )
    torch.manual_seed(2)
    out.backward(torch.randn_like(out) * 0.01)
    torch.cuda.synchronize()
    return m.weight.detach().clone(), m.momentum.detach().clone()


def _per_sample_weight_grad_step(specs, bag_lens, batch_sizes, cute, hot_row=None):
    """Output, weights, momentum and per-sample-weight gradient of one weighted
    forward + backward, with or without the CuTe kernels. batch_sizes: one batch
    size for every feature, or a [feature][rank] list (VBE). hot_row: the row the
    last feature's last 600 lookups all read (a long run)."""
    dev = torch.device("cuda")
    vbe = not isinstance(batch_sizes, int)
    bags = [sum(b) for b in batch_sizes] if vbe else [batch_sizes] * len(specs)
    gen = torch.Generator(device=dev).manual_seed(23)
    lengths = torch.cat(
        [
            torch.randint(0, 2 * n + 1, (b,), device=dev, generator=gen)
            for b, n in zip(bags, bag_lens)
        ]
    )
    offsets = torch.zeros(lengths.numel() + 1, dtype=torch.int64, device=dev)
    offsets[1:] = lengths.cumsum(0)
    bounds = offsets[torch.tensor([0, *bags], device=dev).cumsum(0)].tolist()
    indices = torch.cat(
        [
            torch.randint(0, rows, (e - s,), device=dev, generator=gen)
            for (rows, _), s, e in zip(specs, bounds, bounds[1:])
        ]
    )
    if hot_row is not None:
        indices[-600:] = hot_row
    psw = torch.rand(indices.numel(), device=dev, generator=gen).requires_grad_(True)
    m = ttbe.TritonTableBatchedEmbeddingBags(
        embedding_specs=specs,
        weights_precision=torch.float16,
        output_dtype=torch.float32,
        stochastic_rounding=False,
        learning_rate=0.05,
        eps=0.1,
        optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
        fused_bounds_check=True,
        enable_triton_tbe_optimizations=True,
        device=dev,
        cute_kernels=cute,
    )
    m.weight.data.normal_(0.0, 0.1, generator=gen)
    out = m(
        indices,
        offsets,
        psw,
        batch_size_per_feature_per_rank=batch_sizes if vbe else None,
    )
    out.backward(torch.randn(out.shape, device=dev, generator=gen))
    torch.cuda.synchronize()
    return (
        out.detach(),
        m.weight.detach().clone(),
        m.momentum.detach().clone(),
        psw.grad,
    )


@unittest.skipIf(not _BLACKWELL, "needs a Blackwell GPU")
class CuteTbeBackwardTest(unittest.TestCase):
    def test_matches_triton(self):
        # Table 0: ~33 lookups per row (with 1024-sample tiles: rows split over
        # 8 tiles, finalize). Table 1: hot rows (Triton's long-run tier).
        # Table 2: D=128 (second dimension bucket), ~1 lookup per row. Table 3:
        # shared by features 3 and 4, so runs span two features. Table 4: D=112,
        # in the same bucket as D=128 (mixed widths in one launch). Tables 5-6
        # (not with tiling, which needs D % 8 == 0): hot D=8 / D=4 rows, whose
        # long runs read the compact narrow copy.
        Es, Ds = [2000, 50, 30000, 1000, 2500], [256, 256, 128, 256, 112]
        ftm, Ls = [0, 1, 2, 3, 3, 4], [8, 3, 4, 5, 2, 6]
        tiled = (Es, Ds, ftm, Ls, 8192)
        args = (Es + [40, 2], Ds + [8, 4], ftm + [5, 6], Ls + [5, 2], 8192)
        # tile_b 0: run-packed row-order kernel; 1024: batch-tiled kernel
        # (unweighted, non-VBE only: weighted and VBE take the packed kernel).
        cases = [(False, False, "0"), (False, False, "1024"), (True, False, "0")]
        cases += [(False, True, "0"), (True, True, "0")]
        for weighted, vbe, tile_b in cases:
            a = tiled if tile_b != "0" else args
            ref_w, ref_m = _train_step(*a, False, weighted, vbe)
            with (
                self.subTest(weighted=weighted, vbe=vbe, tile_b=tile_b),
                mock.patch.dict(os.environ, {"CUTE_TBE_BWD_TILE_B": tile_b}),
            ):
                got_w, got_m = _train_step(*a, True, weighted, vbe)
                # fp32 sums in another order: weights within 1 fp16 ulp (|w| <= 1).
                torch.testing.assert_close(got_w, ref_w, rtol=0, atol=1e-3)
                torch.testing.assert_close(got_m, ref_m, rtol=1e-4, atol=1e-9)

    def test_stochastic_rounding_matches_triton(self):
        # Same seed (drawn from torch's RNG), different random bits: each
        # updated weight rounds to the same or the adjacent fp16 value as
        # Triton's, and at least some differ (the CuTe kernels ran rather than
        # falling back to Triton). Packed short runs, long runs, narrow copy.
        args = ([2000, 50, 40], [256, 128, 8], [0, 1, 2], [8, 3, 5], 8192)
        ref_w, ref_m = _train_step(*args, False, stochastic_rounding=True)
        got_w, got_m = _train_step(*args, True, stochastic_rounding=True)
        torch.testing.assert_close(got_w, ref_w, rtol=0, atol=1e-3)
        torch.testing.assert_close(got_m, ref_m, rtol=1e-4, atol=1e-9)
        self.assertGreater((got_w != ref_w).sum().item(), 0)

    def test_narrow_and_skewed_vbe_matches_triton(self):
        # Covers G=1 (D=8), vec=4 (D=12, 20), and heavily skewed VBE batch sizes
        # across narrow (TbeForwardNarrow) and wide (TbeForward) features.
        for weighted in (False, True):
            for vbe in (False, True):
                with self.subTest(weighted=weighted, vbe=vbe):
                    torch.manual_seed(7)
                    dev = torch.device("cuda")
                    Es = [4000, 40, 2000, 3000, 50]
                    Ds = [8, 8, 12, 20, 128]
                    ftm = [0, 1, 2, 3, 4]
                    Ls = [1, 6, 3, 2, 10]
                    Bs = [8192, 256, 4096, 128, 6144] if vbe else 4096
                    req = generate_requests_for_grouped_tables(
                        1,
                        Bs,
                        len(Es),
                        max(Ls),
                        max(Es),
                        Ls=Ls,
                        feature_table_map=ftm,
                        Es=Es,
                        weighted=weighted,
                    )[0]
                    outs = []
                    for cute in (False, True):
                        m = ttbe.TritonTableBatchedEmbeddingBags(
                            list(zip(Es, Ds)),
                            feature_table_map=ftm,
                            weights_precision=torch.float16,
                            output_dtype=torch.float32,
                            stochastic_rounding=False,
                            learning_rate=0.01,
                            eps=0.1,
                            optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                            device=dev,
                            fused_bounds_check=True,
                            enable_triton_tbe_optimizations=True,
                            cute_kernels=cute,
                        )
                        torch.manual_seed(11)
                        m.weight.data.uniform_(-1.0, 1.0)
                        out = m(
                            req.indices.clone(),
                            req.offsets.clone(),
                            req.per_sample_weights,
                            batch_size_per_feature_per_rank=req.Bs_per_feature_per_rank,
                        )
                        torch.manual_seed(13)
                        out.backward(torch.randn_like(out) * 0.01)
                        torch.cuda.synchronize()
                        outs.append(
                            (
                                out.detach().clone(),
                                m.weight.detach().clone(),
                                m.momentum.detach().clone(),
                            )
                        )
                    torch.testing.assert_close(
                        outs[1][0], outs[0][0], rtol=1e-5, atol=1e-4
                    )
                    torch.testing.assert_close(
                        outs[1][1], outs[0][1], rtol=0, atol=1e-3
                    )
                    torch.testing.assert_close(
                        outs[1][2], outs[0][2], rtol=1e-4, atol=1e-9
                    )

    def test_short_bag_vbe_transpose_matches_cooperative(self):
        device = torch.device("cuda")
        # Include an empty bag, the short-path cutoff, and a multi-warp-length bag.
        lengths = [0, 1, 4, 37] + [1] * 29
        offsets = torch.tensor([0, *lengths], device=device, dtype=torch.int64).cumsum(
            0
        )
        indices = torch.arange(sum(lengths), device=device) % 11
        hash_sizes = torch.tensor([0, 11, 22], device=device)
        features = torch.tensor([0] * 17 + [1] * 16, device=device, dtype=torch.int32)
        bags = torch.tensor(
            list(range(17)) + list(range(16)), device=device, dtype=torch.int32
        )
        bag_map = (features << 26) | bags
        args = (hash_sizes, 5, indices, offsets)
        kwargs = {
            "vbe_b_t_map": bag_map,
            "info_B_num_bits": 26,
            "info_B_mask": (1 << 26) - 1,
        }
        with mock.patch.dict(os.environ, {"TBE_CUDA_VBE_SHORT_BAGS": "0"}):
            base = torch.ops.fbgemm.transpose_embedding_input(*args, **kwargs)
        with mock.patch.dict(os.environ, {"TBE_CUDA_VBE_SHORT_BAGS": "1"}):
            actual = torch.ops.fbgemm.transpose_embedding_input(*args, **kwargs)
        n = int(base[5].item())
        for expected, result in zip(base[:3], actual[:3]):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
        for idx, end in ((3, n), (4, n), (5, 1), (6, n + 1)):
            torch.testing.assert_close(
                actual[idx][:end], base[idx][:end], rtol=0, atol=0
            )

    def test_short_backward_on_unaligned_narrow_table(self):
        # The D=8 table starts at 37 * 36 = 1332 FP16 elements, so the
        # table base is 8-byte aligned but not 16-byte aligned.
        args = ([37, 1024], [36, 8], [0, 1], [1, 1], 2048)
        ref_w, ref_m = _train_step(*args, False)
        got_w, got_m = _train_step(*args, True)
        torch.testing.assert_close(got_w, ref_w, rtol=0, atol=1e-3)
        torch.testing.assert_close(got_m, ref_m, rtol=1e-5, atol=1e-8)

    def test_long_backward_shared_table_uses_original_gradient(self):
        from torchrec.distributed.triton_tbe import cute_tbe

        dev = torch.device("cuda")
        dout = torch.ones((128, 16), device=dev)
        dout[:, 8:] = 2
        # One hot row spans two features. Only the first meets the compact
        # copy threshold; the second contributes 64 times its value of 2.
        infos = torch.tensor([0] * 192 + [256] * 64, device=dev, dtype=torch.int32)
        starts = torch.zeros(1, device=dev, dtype=torch.int32)
        ends = torch.full_like(starts, 256)
        count = torch.ones_like(starts)
        dims = torch.full((2,), 8, device=dev, dtype=torch.int32)
        columns = torch.tensor([0, 8], device=dev, dtype=torch.int32)
        for weighted in (False, True):
            with self.subTest(weighted=weighted):
                grad = torch.zeros((1, 8), device=dev)
                sample_weights = torch.ones(256, device=dev) if weighted else None
                cute_tbe.tbe_long_run(
                    dout,
                    infos,
                    starts,
                    ends,
                    starts,
                    grad,
                    dims,
                    columns,
                    count,
                    16,
                    8,
                    255,
                    per_sample_weights=sample_weights,
                )
                torch.testing.assert_close(grad, torch.full_like(grad, 320))

    def test_long_backward_on_unaligned_table_falls_back(self):
        args = ([3, 3], [5, 16], [0, 1], [8, 8], 1024)
        for weighted in (False, True):
            with self.subTest(weighted=weighted):
                ref_w, ref_m = _train_step(*args, False, weighted=weighted)
                got_w, got_m = _train_step(*args, True, weighted=weighted)
                torch.testing.assert_close(got_w, ref_w, rtol=0, atol=1e-3)
                torch.testing.assert_close(got_m, ref_m, rtol=1e-4, atol=1e-8)

    def _check_per_sample_weight_grad(
        self, specs, bag_lens, batch_sizes, hot_row, triton_grad
    ):
        args = (specs, bag_lens, batch_sizes)
        ref = _per_sample_weight_grad_step(*args, False, hot_row)
        # triton_grad: whether the gradient is expected to fall back to Triton.
        name = "table_batched_embedding_bag_grad_per_sample_weights_kernel"
        kernel = getattr(ttbe, name) if triton_grad else None
        with mock.patch.object(ttbe, name, kernel):
            got = _per_sample_weight_grad_step(*args, True, hot_row)
        torch.testing.assert_close(got[0], ref[0], rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(got[1], ref[1], rtol=0, atol=2e-3)
        torch.testing.assert_close(got[2], ref[2], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(got[3], ref[3], rtol=1e-5, atol=1e-5)

    def test_per_sample_weight_grad_matches_triton(self):
        specs = [(2000, 8), (3000, 32), (500, 128)]
        batches = {"dense": 200}
        for ranks in (1, 4):
            batches[f"vbe{ranks}"] = [
                [64 + 13 * ((t + r) % 3) for r in range(ranks)] for t in range(3)
            ]
        for name, batch in batches.items():
            with self.subTest(batch=name):
                self._check_per_sample_weight_grad(specs, [3, 3, 9], batch, 7, False)

    def test_vbe_per_sample_weight_grad_falls_back(self):
        # D = 12 and 256 together: the CuTe gradient kernel would need 64 lanes per
        # row, so Triton's runs, on tables the forward did not build.
        self._check_per_sample_weight_grad(
            [(2, 12), (900, 256)], [1, 4], [[70, 50], [90, 40]], None, True
        )

    def _launch_psw_grad(self, n, rows=10, brpf=True, oofr=True):
        """cute_tbe_launchers.psw_grad on n indices, the first four in two VBE bags
        of one feature, D = 8, all weights and dout 1: (served, gradient)."""
        dev = torch.device("cuda")
        zero = torch.zeros(1, dtype=torch.int64, device=dev)
        grad = torch.full((n,), 7.0, device=dev)
        served = cute_tbe_launchers.psw_grad(
            grad,
            torch.ones(16, device=dev),
            torch.arange(n, device=dev) % 10,
            torch.tensor([0, 2, 4], device=dev),
            torch.ones(10 * 8, dtype=torch.float16, device=dev),
            zero,
            torch.tensor([8], dtype=torch.int32, device=dev),
            zero.int(),
            zero.int(),
            torch.tensor([0, rows], device=dev),
            8,
            2,
            torch.tensor([0, 2], dtype=torch.int32, device=dev),
            torch.tensor([[0, 2]], dtype=torch.int32, device=dev) if brpf else None,
            torch.tensor([0, 16], device=dev) if oofr else None,
        )
        return served, grad.tolist()

    def test_psw_grad_declines_unsupported_calls(self):
        # A VBE call without both per-rank tables, or a table with row IDs past
        # int32: the launcher declines, so that the backward falls back to Triton,
        # and leaves the gradient alone.
        for kw in ({"brpf": False}, {"oofr": False}, {"rows": (1 << 31) + 1}):
            with self.subTest(**kw):
                self.assertEqual(self._launch_psw_grad(4, **kw), (False, [7.0] * 4))

    def test_psw_grad_indices_past_the_last_bag(self):
        # They get 0, in the last bag's chunk and in chunks of their own.
        for extra in (0, 1, 300):
            with self.subTest(extra=extra):
                self.assertEqual(
                    self._launch_psw_grad(4 + extra),
                    (True, [8.0] * 4 + [0.0] * extra),
                )

    def test_per_sample_weight_grad_matches_fp64(self):
        # Lane groups of 1 to 32 lanes of 8 or 4 elements, windows inside one bag
        # and across many (empty features included), pruned lookups.
        cases = {  # name: (specs, mean bag length per feature)
            "wide": ([(3000, 8), (900, 24), (900, 64), (500, 256)], [2, 0, 40, 3]),
            "wide_long": ([(900, 128), (900, 128)], [90, 70]),
            "d144": ([(900, 144)], [1]),
            "vec4": ([(3000, 4), (2000, 12), (900, 124)], [1, 9, 3]),
            "one_lookup": ([(3000, 128)], [0]),
        }
        dtypes = (torch.float16, torch.bfloat16)
        for (name, (specs, means)), ranks, dtype in product(
            cases.items(), (0, 1, 3), dtypes
        ):
            with self.subTest(case=name, ranks=ranks, dtype=dtype):
                self._check_psw_grad_fp64(specs, means, ranks, dtype)

    def _check_psw_grad_fp64(self, specs, means, ranks, dtype):
        dev = torch.device("cuda")
        gen = torch.Generator(device=dev).manual_seed(3)
        bags = [600 + 40 * t if ranks else 600 for t in range(len(specs))]
        lengths = torch.cat(
            [
                torch.randint(0, 2 * mean + 1, (b,), device=dev, generator=gen)
                for b, mean in zip(bags, means)
            ]
        )
        lengths[-1] += 1
        offsets = torch.zeros(lengths.numel() + 1, dtype=torch.int64, device=dev)
        offsets[1:] = lengths.cumsum(0)
        feature = torch.repeat_interleave(
            torch.arange(len(specs), device=dev), torch.tensor(bags, device=dev)
        ).repeat_interleave(lengths)
        rows = torch.tensor([r for r, _ in specs], device=dev)[feature]
        n = int(offsets[-1])
        indices = (torch.rand(n, device=dev, generator=gen) * rows).long()
        indices[::7] = -1
        psw = torch.rand(n, device=dev, generator=gen).requires_grad_(True)
        m = ttbe.TritonTableBatchedEmbeddingBags(
            embedding_specs=specs,
            weights_precision=dtype,
            output_dtype=torch.float32,
            stochastic_rounding=False,
            optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
            fused_bounds_check=True,
            enable_triton_tbe_optimizations=True,
            device=dev,
            cute_kernels=True,
        )
        m.weight.data.normal_(0.0, 0.1, generator=gen)
        tables = [w.double().clone() for w in m.split_embedding_weights()]
        per_rank = [[b // ranks] * (ranks - 1) for b in bags] if ranks else None
        for b, split in zip(bags, per_rank or []):
            split.append(b - sum(split))
        out = m(indices, offsets, psw, batch_size_per_feature_per_rank=per_rank)
        dout = torch.randn(out.shape, device=dev, generator=gen)
        grad = torch.zeros(n, device=dev)
        # Only the gradient kernel: the row updates do not take pruned lookups.
        served = ttbe._cute_psw_grad(
            out.grad_fn,
            grad,
            dout,
            indices,
            offsets,
            (m.weight.detach(),),
            m.table_offsets,
            m.embedding_dims,
            m.embedding_offsets,
            torch.tensor([0, *bags], device=dev).cumsum(0).int(),
        )
        self.assertTrue(served)
        # Each bag's dout row, from the output layout: samples x features, or
        # rank-major features (VBE).
        if per_rank is None:
            columns = dout.split([d for _, d in specs], dim=1)
        else:
            shapes = [
                (per_rank[t][r], t) for r in range(ranks) for t in range(len(bags))
            ]
            pieces = dout.split([b * specs[t][1] for b, t in shapes])
            columns = [
                torch.cat(
                    [p.view(b, -1) for p, (b, u) in zip(pieces, shapes) if u == t]
                )
                for t in range(len(bags))
            ]
        bag = torch.repeat_interleave(
            torch.cat([torch.arange(b, device=dev) for b in bags]), lengths
        )
        expected = torch.zeros(n, device=dev, dtype=torch.float64)
        for t, (table, column) in enumerate(zip(tables, columns)):
            mine = ((feature == t) & (indices >= 0)).nonzero().squeeze(1)
            expected[mine] = (table[indices[mine]] * column[bag[mine]].double()).sum(1)
        torch.testing.assert_close(grad.double(), expected, rtol=1e-5, atol=2e-6)

    def test_vbe_wide_table_off_8_elements_matches_triton(self):
        # A table of D > 128 at an offset of 36 elements: the short-run backward
        # takes Triton's kernel, which reads the per-bag VBE tables.
        self._check_per_sample_weight_grad(
            [(3, 12), (2000, 256)], [1, 4], [[70, 50], [90, 40]], None, True
        )

    def test_launch_scratch_does_not_alias_across_streams(self):
        from torchrec.distributed.triton_tbe import cute_tbe

        dev = torch.device("cuda")
        streams = (torch.cuda.Stream(), torch.cuda.Stream())
        with torch.cuda.stream(streams[0]):
            first = cute_tbe._zero_ctr(dev).fill_(17)
            first_tile = cute_tbe._workspace(dev, 64, 64)["zero"].fill_(17)
        with torch.cuda.stream(streams[1]):
            second = cute_tbe._zero_ctr(dev)
            second_tile = cute_tbe._workspace(dev, 64, 64)["zero"].zero_()
        for stream in streams:
            stream.synchronize()
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertEqual(first.item(), 17)
        self.assertEqual(second.item(), 0)
        self.assertNotEqual(first_tile.data_ptr(), second_tile.data_ptr())
        torch.testing.assert_close(first_tile, torch.full_like(first_tile, 17))
        torch.testing.assert_close(second_tile, torch.zeros_like(second_tile))

    def test_pooled_transpose_narrows_only_supported_keys(self):
        if not hasattr(torch.ops.fbgemm, "transpose_embedding_input_pooled"):
            self.skipTest("Native pooled transpose is not available in this build")

        dev = torch.device("cuda")
        # A physical table shared by two features, with repeated rows and a
        # pruned lookup. Sorted bag info and weights must keep the same ties.
        indices = torch.tensor([2, 0, -1, 2, 0, 2, 0, 2, 2], device=dev)
        offsets = torch.tensor([0, 3, 4, 6, 9], device=dev)
        bag_map = torch.tensor([0, 1, 16, 17], device=dev, dtype=torch.int32)
        weights = torch.arange(9, device=dev, dtype=torch.float32) + 1
        op = torch.ops.fbgemm.transpose_embedding_input_pooled
        for key_bits in (31, 32):
            base = 0 if key_bits == 31 else 1 << 31
            hash_sizes = torch.tensor([base, base, base + 8], device=dev)
            for sample_weights in (weights, None):
                with self.subTest(
                    key_bits=key_bits, weighted=sample_weights is not None
                ):
                    args = (
                        hash_sizes,
                        key_bits,
                        indices,
                        offsets,
                        sample_weights,
                        bag_map,
                        4,
                        15,
                    )
                    wide = op(*args, False)
                    narrow = op(*args, True)
                    n = int(wide[2].item())
                    self.assertEqual(
                        narrow[1].dtype, torch.int32 if key_bits == 31 else torch.int64
                    )
                    for i, end in (
                        (0, indices.numel()),
                        (1, n),
                        (2, 1),
                        (3, n + 1),
                        (4, indices.numel()),
                    ):
                        torch.testing.assert_close(
                            narrow[i][:end],
                            wide[i][:end],
                            rtol=0,
                            atol=0,
                            check_dtype=False,
                        )
                    if sample_weights is not None:
                        with mock.patch.object(
                            ttbe, "hasattr", return_value=False, create=True
                        ):
                            legacy = ttbe._transpose_pooled_inputs(
                                hash_sizes,
                                key_bits,
                                indices,
                                offsets,
                                bag_map,
                                4,
                                15,
                                sample_weights,
                            )
                        torch.testing.assert_close(legacy[0], wide[0], rtol=0, atol=0)
                        torch.testing.assert_close(legacy[4], wide[4], rtol=0, atol=0)

    def test_pooled_transpose_radix_bit_widths_and_extract_tiles(self):
        if not hasattr(torch.ops.fbgemm, "transpose_embedding_input_pooled"):
            self.skipTest("transpose_embedding_input_pooled not built")
        dev = torch.device("cuda")
        op = torch.ops.fbgemm.transpose_embedding_input_pooled
        gen = torch.Generator(device=dev)
        gen.manual_seed(17)
        # Exercise 1/2/3/4-pass 7-bit and 4-pass 8-bit radix paths, pruned -1
        # keys, and run-extraction tile boundaries (kExtractTile = 5120).
        cases = [
            (7, 0),
            (7, 1),
            (12, 5119),
            (18, 5120),
            (26, 5121),
            (29, 10243),
        ]
        for key_bits, n in cases:
            e = min(1 << (key_bits - 1), 1 << 20)
            hash_sizes = torch.tensor([0, e, 2 * e], device=dev, dtype=torch.int64)
            if n == 0:
                indices = torch.empty(0, device=dev, dtype=torch.int64)
                offsets = torch.tensor([0, 0, 0], device=dev, dtype=torch.int64)
                weights = torch.empty(0, device=dev, dtype=torch.float32)
            else:
                indices = torch.randint(
                    0, e, (n,), generator=gen, device=dev, dtype=torch.int64
                )
                indices[0] = -1
                if n > 3:
                    indices[n // 2] = indices[1]
                    indices[-1] = -1
                split = n // 2
                offsets = torch.tensor(
                    [0, split // 2, split, split + (n - split) // 2, n],
                    device=dev,
                    dtype=torch.int64,
                )
                weights = torch.rand((n,), generator=gen, device=dev) + 0.25
            for sample_weights in (None, weights):
                with self.subTest(
                    key_bits=key_bits, n=n, weighted=sample_weights is not None
                ):
                    wide = op(
                        hash_sizes,
                        key_bits,
                        indices,
                        offsets,
                        sample_weights,
                        None,
                        20,
                        (1 << 20) - 1,
                        False,
                    )
                    narrow = op(
                        hash_sizes,
                        key_bits,
                        indices,
                        offsets,
                        sample_weights,
                        None,
                        20,
                        (1 << 20) - 1,
                        True,
                    )
                    n_runs = int(wide[2].item())
                    self.assertEqual(int(narrow[2].item()), n_runs)
                    for i, end in (
                        (0, n),
                        (1, n_runs),
                        (3, n_runs + 1),
                        (4, n if sample_weights is not None else 0),
                    ):
                        torch.testing.assert_close(
                            narrow[i][:end],
                            wide[i][:end],
                            rtol=0,
                            atol=0,
                            check_dtype=False,
                        )

    def test_pooled_transpose_cuda_graph_capture_and_replay(self):
        if not hasattr(torch.ops.fbgemm, "transpose_embedding_input_pooled"):
            self.skipTest("transpose_embedding_input_pooled not built")
        dev = torch.device("cuda")
        op = torch.ops.fbgemm.transpose_embedding_input_pooled
        gen = torch.Generator(device=dev)
        gen.manual_seed(29)
        n = 12345
        for key_bits in (27, 30):
            hash_sizes = torch.tensor([0, 4096, 8192], device=dev, dtype=torch.int64)
            offsets = torch.tensor(
                [0, 3000, 6172, 9200, n], device=dev, dtype=torch.int64
            )
            bag_map = torch.tensor([0, 1, 16, 17], device=dev, dtype=torch.int32)
            for weighted in (False, True):
                with self.subTest(key_bits=key_bits, weighted=weighted):
                    idx_buf = torch.randint(
                        0, 4096, (n,), generator=gen, device=dev, dtype=torch.int64
                    )
                    w_buf = (
                        torch.rand((n,), generator=gen, device=dev)
                        if weighted
                        else None
                    )
                    # Warm up allocator on a side stream, then capture the
                    # pooled transpose directly into a CUDA graph and replay
                    # with refreshed inputs.
                    s = torch.cuda.Stream(device=dev)
                    s.wait_stream(torch.cuda.current_stream(dev))
                    with torch.cuda.stream(s):
                        op(
                            hash_sizes,
                            key_bits,
                            idx_buf,
                            offsets,
                            w_buf,
                            bag_map,
                            4,
                            15,
                            True,
                        )
                    torch.cuda.current_stream(dev).wait_stream(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        g_out = op(
                            hash_sizes,
                            key_bits,
                            idx_buf,
                            offsets,
                            w_buf,
                            bag_map,
                            4,
                            15,
                            True,
                        )
                    # Mutate inputs in-place and verify replay matches eager.
                    idx_buf.copy_(
                        torch.randint(
                            0, 4096, (n,), generator=gen, device=dev, dtype=torch.int64
                        )
                    )
                    idx_buf[7] = -1
                    if w_buf is not None:
                        w_buf.copy_(torch.rand((n,), generator=gen, device=dev))
                    graph.replay()
                    ref = op(
                        hash_sizes,
                        key_bits,
                        idx_buf,
                        offsets,
                        w_buf,
                        bag_map,
                        4,
                        15,
                        False,
                    )
                    n_runs = int(ref[2].item())
                    self.assertEqual(int(g_out[2].item()), n_runs)
                    for i, end in (
                        (0, n),
                        (1, n_runs),
                        (3, n_runs + 1),
                        (4, n if weighted else 0),
                    ):
                        torch.testing.assert_close(
                            g_out[i][:end],
                            ref[i][:end],
                            rtol=0,
                            atol=0,
                            check_dtype=False,
                        )

    def test_weighted_transpose_keeps_tied_rows_in_order(self):
        device = torch.device("cuda")
        indices = torch.arange(32, dtype=torch.int32, device=device) % 4
        offsets = torch.arange(33, dtype=torch.int32, device=device)
        sample_weights = torch.arange(1, 33, dtype=torch.float32, device=device) / 32
        grad = sample_weights[:, None].expand(-1, 8).contiguous()
        expected = (sample_weights.square().view(-1, 4).sum(dim=0)).square()
        for cute, hoist in ((False, False), (True, False), (True, True)):
            with self.subTest(cute=cute, hoist=hoist):
                module = ttbe.TritonTableBatchedEmbeddingBags(
                    [(4, 8)],
                    weights_precision=torch.float16,
                    output_dtype=torch.float32,
                    optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                    device=device,
                    stochastic_rounding=False,
                    cute_kernels=cute,
                    hoist_transpose_to_forward=hoist,
                    enable_triton_tbe_optimizations=True,
                )
                module(indices, offsets, sample_weights).backward(grad)
                torch.testing.assert_close(module.momentum, expected)

    def test_unsupported_optimizer_falls_back_to_triton(self):
        # SGD: the CuTe backward launchers hand every launch back to Triton.
        args = ([2000, 50], [256, 8], [0, 1], [8, 5], 8192)
        sgd = OptimType.EXACT_SGD
        ref_w, _ = _train_step(*args, False, optimizer=sgd)
        got_w, _ = _train_step(*args, True, optimizer=sgd)
        torch.testing.assert_close(got_w, ref_w, rtol=0, atol=1e-3)


def _round_stochastically(x: float, n: int) -> torch.Tensor:
    """n draws of cute_tbe._f16_sr(x) (as fp32), with independent random bits."""
    import cutlass
    import cutlass.cute as cute
    from torchrec.distributed.triton_tbe import cute_tbe

    @cute.kernel
    def kernel(x: cutlass.Float32, out_ptr: cute.Pointer, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * 256 + tidx
        if i < n:
            noise = cute_tbe._fmix32(cutlass.Uint32(i) * cutlass.Uint32(0x9E3779B9))
            out = cute.make_tensor(out_ptr, cute.make_layout(1 << 30))
            out[i] = cutlass.Float32(cute_tbe._f16_sr(x, noise))

    @cute.jit
    def launch(x: cutlass.Float32, out_ptr: cute.Pointer, n: cutlass.Int32, stream):
        kernel(x, out_ptr, n).launch(
            grid=[(n + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )

    out = torch.empty(n, device="cuda")
    args = (cutlass.Float32(x), cute_tbe._ptr(out), cutlass.Int32(n))
    cute.compile(launch, *args, cute_tbe._stream())(*args, cute_tbe._stream())
    torch.cuda.synchronize()
    return out


def _round_stochastically_pair(x0: float, x1: float, n: int):
    """n draws of cute_tbe._f16x2_sr(x0, x1, noise), returned as two fp32 tensors."""
    import cutlass
    import cutlass.cute as cute
    from torchrec.distributed.triton_tbe import cute_tbe

    @cute.kernel
    def kernel(
        x0: cutlass.Float32,
        x1: cutlass.Float32,
        out_ptr: cute.Pointer,
        n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * 256 + tidx
        if i < n:
            noise = cute_tbe._fmix32(cutlass.Uint32(i) * cutlass.Uint32(0x9E3779B9))
            out = cute.make_tensor(out_ptr, cute.make_layout(1 << 30))
            out[i] = cute_tbe._f16x2_sr(x0, x1, noise)

    @cute.jit
    def launch(
        x0: cutlass.Float32,
        x1: cutlass.Float32,
        out_ptr: cute.Pointer,
        n: cutlass.Int32,
        stream,
    ):
        kernel(x0, x1, out_ptr, n).launch(
            grid=[(n + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )

    raw = torch.empty(n, dtype=torch.int32, device="cuda")
    args = (
        cutlass.Float32(x0),
        cutlass.Float32(x1),
        cute_tbe._ptr(raw, 4),
        cutlass.Int32(n),
    )
    cute.compile(launch, *args, cute_tbe._stream())(*args, cute_tbe._stream())
    torch.cuda.synchronize()
    h = raw.view(torch.float16).view(n, 2)
    return h[:, 0].float(), h[:, 1].float()


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    "needs a Blackwell GPU",
)
class CuteTbeStochasticRoundingTest(unittest.TestCase):
    def test_unbiased(self):
        n = 1 << 22
        for x in (
            1.0 + 0.3 * 2**-10,
            -(0.5 + 0.7 * 2**-11),
            3e-3 + 0.25 * 2**-18,
            0.75,
        ):
            with self.subTest(x=x):
                got = _round_stochastically(x, n)
                lo = torch.tensor(x).half()
                inf = float("inf") if x > lo.item() else float("-inf")
                hi = torch.nextafter(lo, torch.tensor(inf).half())
                # Every draw is one of the two fp16 neighbours of x.
                self.assertTrue(((got == lo.float()) | (got == hi.float())).all())
                # Mean within 6 standard errors of x (exact fp16 values: no noise).
                ulp = abs(hi.float() - lo.float()).item()
                p = abs(x - lo.item()) / ulp if ulp else 0.0
                tol = 6 * ulp * (p * (1 - p) / n) ** 0.5 + 1e-12
                self.assertLess(abs(got.double().mean().item() - x), tol)

    def test_unbiased_packed(self):
        n = 1 << 22
        x0 = 1.0 + 0.3 * 2**-10
        x1 = -(0.5 + 0.7 * 2**-11)
        g0, g1 = _round_stochastically_pair(x0, x1, n)
        for label, x, got in (("lo", x0, g0), ("hi", x1, g1)):
            with self.subTest(half=label, x=x):
                lo = torch.tensor(x).half()
                inf = float("inf") if x > lo.item() else float("-inf")
                hi = torch.nextafter(lo, torch.tensor(inf).half())
                self.assertTrue(((got == lo.float()) | (got == hi.float())).all())
                ulp = abs(hi.float() - lo.float()).item()
                p = abs(x - lo.item()) / ulp if ulp else 0.0
                tol = 6 * ulp * (p * (1 - p) / n) ** 0.5 + 1e-12
                self.assertLess(abs(got.double().mean().item() - x), tol)


@unittest.skipIf(not _BLACKWELL, "needs a Blackwell GPU")
class CuteTbeForwardTest(unittest.TestCase):
    def test_matches_triton(self):
        cases = {
            # Mixed widths: D=4 (8B lanes), 8 (32 rows/instr), 112/128 (lane groups
            # or packed), 256 (whole-warp flat stream); one empty-bag feature.
            "mixed": (
                [1000, 5000, 20000, 20000, 20000],
                [4, 8, 112, 128, 256],
                [1, 5, 9, 0, 3],
            ),
            "long_bags": ([3000, 70000], [112, 256], [130, 40]),
        }
        for name, (Es, Ds, Ls) in cases.items():
            for weighted in (False, True):
                for vbe in (False, True):
                    with self.subTest(case=name, weighted=weighted, vbe=vbe):
                        ref, _, _ = _forward(Es, Ds, Ls, 4096, weighted, False, vbe=vbe)
                        got, _, _ = _forward(Es, Ds, Ls, 4096, weighted, True, vbe=vbe)
                        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-4)

    def test_bounds_check_repairs_like_triton(self):
        args = ([1000, 20000], [8, 256], [5, 3], 4096, False)
        ref, ref_idx, ref_warn = _forward(*args, cute=False, bad_index=True)
        got, got_idx, got_warn = _forward(*args, cute=True, bad_index=True)
        self.assertEqual(int(got_idx[0]), 0)
        self.assertTrue(torch.equal(got_idx, ref_idx))
        self.assertEqual(got_warn, ref_warn)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-4)

    def test_pooled_transpose_adaptive_direct_low_and_cuda_graph(self):
        if not hasattr(torch.ops.fbgemm, "transpose_embedding_input_pooled"):
            self.skipTest("transpose_embedding_input_pooled not built")
        dev = torch.device("cuda")
        n = 1_050_000
        off = torch.arange(0, n + 1, dtype=torch.int32, device=dev)
        bits_b, mask_b = 21, (1 << 21) - 1
        # Exercise both odd (3 passes: 18 bits) and even (4 passes: 27 bits)
        # under skewed (<128) and uniform distributions, plus cross-regime
        # CUDA graph capture (uniform) -> replay (skewed) with zero re-capture.
        for total_bits in (18, 27):
            high_max = (1 << (total_bits - 1)) - 1
            hsc = torch.tensor([0, high_max], dtype=torch.int64, device=dev)
            gen = torch.Generator(device=dev).manual_seed(100 + total_bits)
            unif = torch.randint(
                0, high_max, (n,), dtype=torch.int32, device=dev, generator=gen
            )
            skew = torch.empty(n, dtype=torch.int32, device=dev)
            split = int(n * 0.85)
            skew[:split] = torch.randint(
                0, 64, (split,), dtype=torch.int32, device=dev, generator=gen
            )
            skew[split:] = torch.randint(
                128,
                high_max,
                (n - split,),
                dtype=torch.int32,
                device=dev,
                generator=gen,
            )

            buf = unif.clone()
            # Warmup + capture graph on uniform regime
            for _ in range(2):
                torch.ops.fbgemm.transpose_embedding_input_pooled(
                    hsc, total_bits, buf, off, None, None, bits_b, mask_b, False
                )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_inf, g_run, g_nruns, g_cum, _ = (
                    torch.ops.fbgemm.transpose_embedding_input_pooled(
                        hsc, total_bits, buf, off, None, None, bits_b, mask_b, False
                    )
                )

            for label, inp in (("unif", unif), ("skew", skew)):
                with self.subTest(bits=total_bits, regime=label):
                    buf.copy_(inp)
                    g.replay()
                    ref = torch.ops.fbgemm.transpose_embedding_input(
                        hsc, total_bits, inp, off, False, None, bits_b, mask_b
                    )
                    nr = int(ref[5].item())
                    self.assertEqual(int(g_nruns.item()), nr)
                    self.assertTrue(torch.equal(g_inf, ref[2]))
                    self.assertTrue(torch.equal(g_run[:nr], ref[3][:nr]))
                    self.assertTrue(torch.equal(g_cum[: nr + 1], ref[6][: nr + 1]))

    def test_vbe_zero_metadata_and_bofs_transpose_parity(self):
        if not hasattr(torch.ops.fbgemm, "transpose_embedding_input_pooled"):
            self.skipTest("transpose_embedding_input_pooled not built")
        dev = torch.device("cuda")
        # Verify vbe_B_offsets path in transpose_embedding_input_pooled matches vbe_b_t_map bitwise.
        bs_per_feat = [[64, 32, 48, 16], [20, 80, 12, 44], [55, 25, 35, 65]]
        T = len(bs_per_feat)
        B_per_feat = [sum(r) for r in bs_per_feat]
        B_offsets = torch.tensor(
            [0] + [sum(B_per_feat[: i + 1]) for i in range(T)],
            dtype=torch.int32,
            device=dev,
        )
        total_B = sum(B_per_feat)
        bits_b, mask_b = 12, (1 << 12) - 1
        b_t_map = torch.cat(
            [
                (torch.full((bf,), t, dtype=torch.int32, device=dev) << bits_b)
                | torch.arange(bf, dtype=torch.int32, device=dev)
                for t, bf in enumerate(B_per_feat)
            ]
        )
        gen = torch.Generator(device=dev).manual_seed(77)
        lens = torch.randint(
            0, 8, (total_B,), dtype=torch.int64, device=dev, generator=gen
        )
        offsets = torch.zeros(total_B + 1, dtype=torch.int64, device=dev)
        offsets[1:] = lens.cumsum(0)
        n = int(offsets[-1].item())
        indices = torch.randint(
            0, 5000, (n,), dtype=torch.int64, device=dev, generator=gen
        )
        hsc = torch.tensor([0, 5000, 10000, 15000], dtype=torch.int64, device=dev)

        ref = torch.ops.fbgemm.transpose_embedding_input_pooled(
            hsc, 15, indices, offsets, None, b_t_map, bits_b, mask_b, True, None
        )
        got = torch.ops.fbgemm.transpose_embedding_input_pooled(
            hsc, 15, indices, offsets, None, None, bits_b, mask_b, True, B_offsets
        )
        nr = int(ref[2].item())
        self.assertEqual(int(got[2].item()), nr)
        self.assertTrue(torch.equal(got[0], ref[0]))
        self.assertTrue(torch.equal(got[1][:nr], ref[1][:nr]))
        self.assertTrue(torch.equal(got[3][: nr + 1], ref[3][: nr + 1]))

        # Verify full TritonTableBatchedEmbeddingBags VBE forward+backward skips
        # generate_vbe_metadata when cute_kernels=True and matches Triton across
        # narrow D=8 + wide D=128, R=1 and R=4, short and long runs.
        for ranks in (1, 4):
            for weighted in (False, True):
                with self.subTest(ranks=ranks, weighted=weighted):
                    specs = [(2000, 8), (3000, 32), (500, 128)]
                    bs = [
                        [64 + 13 * ((t + r) % 3) for r in range(ranks)]
                        for t in range(3)
                    ]
                    tot_b = sum(sum(x) for x in bs)
                    g = torch.Generator(device=dev).manual_seed(
                        17 + ranks + int(weighted)
                    )
                    bag_lens = torch.randint(
                        0, 6, (tot_b,), dtype=torch.int64, device=dev, generator=g
                    )
                    offs = torch.zeros(tot_b + 1, dtype=torch.int64, device=dev)
                    offs[1:] = bag_lens.cumsum(0)
                    idxs = torch.randint(
                        0,
                        400,
                        (int(offs[-1].item()),),
                        dtype=torch.int32,
                        device=dev,
                        generator=g,
                    )
                    # Force a long run (>256) in feature 2 (D=128)
                    idxs[-min(320, idxs.numel()) :] = 7
                    psw = (
                        torch.rand(
                            idxs.numel(), dtype=torch.float32, device=dev, generator=g
                        )
                        if weighted
                        else None
                    )
                    m_ref = ttbe.TritonTableBatchedEmbeddingBags(
                        embedding_specs=specs,
                        weights_precision=torch.float16,
                        output_dtype=torch.float32,
                        stochastic_rounding=False,
                        learning_rate=0.05,
                        eps=0.1,
                        optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                        fused_bounds_check=True,
                        device=dev,
                        cute_kernels=False,
                    )
                    m_got = ttbe.TritonTableBatchedEmbeddingBags(
                        embedding_specs=specs,
                        weights_precision=torch.float16,
                        output_dtype=torch.float32,
                        stochastic_rounding=False,
                        learning_rate=0.05,
                        eps=0.1,
                        optimizer=OptimType.EXACT_ROWWISE_ADAGRAD,
                        fused_bounds_check=True,
                        device=dev,
                        cute_kernels=True,
                    )
                    m_ref.weight.data.normal_(0.0, 0.1, generator=g)
                    m_got.weight.data.copy_(m_ref.weight.data)
                    m_got.momentum.data.copy_(m_ref.momentum.data)

                    out_ref = m_ref(idxs, offs, psw, batch_size_per_feature_per_rank=bs)
                    dout = torch.randn_like(out_ref)
                    out_ref.backward(dout)

                    meta_t = m_got._generate_vbe_metadata_for_bounds_check(offs, bs)
                    self.assertEqual(meta_t[1].numel(), 0)
                    self.assertEqual(meta_t[2].numel(), 0)
                    out_got = m_got(idxs, offs, psw, batch_size_per_feature_per_rank=bs)
                    out_got.backward(dout)

                    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-4)
                    torch.testing.assert_close(
                        m_got.weight, m_ref.weight, rtol=1e-3, atol=2e-3
                    )
                    torch.testing.assert_close(
                        m_got.momentum, m_ref.momentum, rtol=1e-4, atol=1e-4
                    )


if __name__ == "__main__":
    unittest.main()
