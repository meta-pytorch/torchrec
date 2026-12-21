#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import importlib.util
import os
import sys
import types
import unittest
from unittest.mock import patch

import torch

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("sorted_index_select needs Triton")

from torchrec.modules import sorted_index_select as sis
from torchrec.modules.utils import construct_jagged_tensors
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

# The row-direct backward is an AMD (MI350) performance optimization; what these
# tests check (gradients, plans, fallbacks) does not depend on the GPU backend.


def _device() -> torch.device:
    """CPU under TRITON_INTERPRET=1 (the CPU target runs the Triton kernels in the
    interpreter), else CUDA (the GPU target)."""
    return torch.device("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda")


class _DeviceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.device: torch.device = _device()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.skipTest("needs CUDA, or TRITON_INTERPRET=1 to run on CPU")
        if self.device.type == "cpu":
            # The interpreter runs the kernels on CPU tensors, which the backward
            # otherwise sends to native index_add_.
            on_gpu = patch.object(sis, "_on_gpu", return_value=True)
            on_gpu.start()
            self.addCleanup(on_gpu.stop)

    def assert_rows_equal(
        self, a: torch.Tensor, b: torch.Tensor, idx: torch.Tensor
    ) -> None:
        """Bitwise on rows of at most one 512-entry chunk. A longer row adds its
        fp32 chunk sums atomically, in an order a GPU does not fix, so it only
        matches to within an ulp of the gradient dtype."""
        a, b = a.cpu(), b.cpu()
        counts = torch.bincount(idx.cpu(), minlength=a.size(0))
        hot = counts > 512
        self.assertTrue(torch.equal(a[~hot], b[~hot]))
        eps = torch.finfo(a.dtype).eps
        torch.testing.assert_close(
            a[hot].double(), b[hot].double(), rtol=2 * eps, atol=1e-5
        )


def _grad(
    table: torch.Tensor,
    idx: torch.Tensor,
    upstream: torch.Tensor,
    row_direct: bool,
) -> torch.Tensor:
    leaf = table.detach().clone().requires_grad_()
    out = sis.sorted_index_select(leaf, idx, row_direct_backward=row_direct)
    (grad,) = torch.autograd.grad(out, leaf, upstream)
    return grad


def _reference(
    idx: torch.Tensor, upstream: torch.Tensor, num_rows: int
) -> torch.Tensor:
    """fp64 index_add of the gradient rows on CPU, rounded once to the gradient
    dtype."""
    ref = torch.zeros(num_rows, upstream.size(1), dtype=torch.float64)
    ref.index_add_(0, idx.cpu(), upstream.double().cpu())
    return ref.to(upstream.dtype)


def _skewed_indices(n: int, num_rows: int, seed: int) -> torch.Tensor:
    """n indices into num_rows rows: half of them on row 0 (a hot row once n is
    large), the rest uniform, with some rows left empty."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, num_rows, (n,), generator=g)
    idx[torch.rand(n, generator=g) < 0.5] = 0
    if num_rows > 3:
        idx[idx == num_rows - 1] = 1
    return idx


class SortedIndexSelectRowDirectTest(_DeviceTestCase):
    def _check(
        self,
        idx: torch.Tensor,
        num_rows: int,
        dim: int,
        dtype: torch.dtype,
        integer_values: bool = False,
    ) -> torch.Tensor:
        g = torch.Generator().manual_seed(0)
        table = torch.randn(num_rows, dim, generator=g).to(dtype)
        if integer_values:
            # Small integers: every summation order is exact.
            upstream = torch.randint(-4, 5, (idx.numel(), dim), generator=g).to(dtype)
        else:
            upstream = torch.randn(idx.numel(), dim, generator=g).to(dtype)
        ref = _reference(idx, upstream, num_rows)
        dev = self.device
        grad = _grad(table.to(dev), idx.to(dev), upstream.to(dev), row_direct=True)
        self.assertEqual(grad.device.type, dev.type)
        grad = grad.cpu()
        self.assertEqual(grad.dtype, dtype)
        self.assertEqual(grad.shape, (num_rows, dim))
        if integer_values:
            self.assertTrue(torch.equal(grad, ref))
        elif dtype == torch.float32:
            torch.testing.assert_close(grad, ref, rtol=1e-5, atol=1e-4)
        else:
            # The rows accumulate in fp32 and round once, so they are within one
            # ulp of the fp64 sum rounded to the gradient dtype.
            eps = torch.finfo(dtype).eps
            torch.testing.assert_close(grad.double(), ref.double(), rtol=eps, atol=1e-3)
        return grad

    def test_matches_reference_with_hot_and_empty_rows(self) -> None:
        # 3000 indices into 12 rows: row 0 spans several 512-entry chunks (atomic
        # fp32 hot-row buffer), the last row is empty.
        idx = _skewed_indices(3000, 12, seed=1)
        for dtype in [torch.float32, torch.bfloat16]:
            for dim in [8, 13]:
                with self.subTest(dtype=dtype, dim=dim):
                    grad = self._check(idx, 12, dim, dtype)
                    self.assertTrue(torch.equal(grad[-1], torch.zeros_like(grad[-1])))

    def test_integer_values_bitwise(self) -> None:
        idx = _skewed_indices(2000, 10, seed=2)
        for dtype in [torch.float32, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                self._check(idx, 10, 16, dtype, integer_values=True)

    def test_single_row_all_duplicates(self) -> None:
        idx = torch.zeros(1500, dtype=torch.int64)
        self._check(idx, 1, 8, torch.bfloat16, integer_values=True)
        self._check(idx, 1, 8, torch.float32)

    def test_agrees_with_default_backward(self) -> None:
        # Both backwards accumulate each row in fp32 and round once to bf16.
        idx = _skewed_indices(3000, 12, seed=9)
        g = torch.Generator().manual_seed(9)
        table = torch.randn(12, 8, generator=g).to(torch.bfloat16)
        upstream = torch.randn(3000, 8, generator=g).to(torch.bfloat16)
        table, idx, upstream = (t.to(self.device) for t in (table, idx, upstream))
        default = _grad(table, idx, upstream, row_direct=False)
        row_direct = _grad(table, idx, upstream, row_direct=True)
        eps = torch.finfo(torch.bfloat16).eps
        torch.testing.assert_close(
            row_direct.double(), default.double(), rtol=2 * eps, atol=1e-3
        )

    def test_empty(self) -> None:
        idx = torch.zeros(0, dtype=torch.int64)
        grad = self._check(idx, 5, 4, torch.float32)
        self.assertTrue(torch.equal(grad, torch.zeros(5, 4)))
        grad = self._check(idx, 0, 4, torch.float32)
        self.assertEqual(grad.shape, (0, 4))

    def test_low_duplication_uses_index_add(self) -> None:
        # Native index_add_ while num_rows * 2 >= N; sorted below that.
        idx = torch.randint(0, 64, (100,), generator=torch.Generator().manual_seed(3))
        for num_rows, expect_sorted in [(64, False), (50, False), (49, True)]:
            with self.subTest(num_rows=num_rows):
                with patch.object(
                    sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                ) as plan:
                    self._check(idx % num_rows, num_rows, 8, torch.float32)
                self.assertEqual(plan.call_count, int(expect_sorted))

    def test_low_duplication_above_32bit_index_math_is_sorted(self) -> None:
        # Both operands below the threshold keep index_add_; at or above it the
        # low-duplication case also takes the sorted path. fp32: a native bf16
        # index_add_ rounds every atomic add, so it is not within one bf16 ulp.
        idx = torch.randint(0, 64, (100,), generator=torch.Generator().manual_seed(4))
        dim = 8
        threshold = 100 * dim
        for limit, expect_sorted in [(threshold + 1, False), (threshold, True)]:
            with self.subTest(limit=limit):
                with (
                    patch.object(sis, "_INDEX_ADD_32BIT_NUMEL", limit),
                    patch.object(
                        sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                    ) as plan,
                ):
                    self._check(idx, 64, dim, torch.float32)
                self.assertEqual(plan.call_count, int(expect_sorted))

    def test_grid_past_the_launch_limits_uses_index_add(self) -> None:
        # A launch past its int32 program and row ids, or on ROCm past HIP's
        # per-dimension thread limit, runs native index_add_ instead, and so has
        # no plan.
        n, num_rows, dim = 100, 8, 8
        idx = torch.randint(
            0, num_rows, (n,), generator=torch.Generator().manual_seed(5)
        )
        grid = sis._row_direct_grid(n, num_rows)
        threads = grid * sis._NUM_WARPS * sis._HIP_WARP_SIZE
        for hip, thread_limit, max_grid, expect_sorted in [
            (True, threads, grid, True),
            (True, threads - 1, grid, False),
            (False, threads - 1, grid, True),
            (False, threads, grid - 1, False),
        ]:
            with self.subTest(hip=hip, thread_limit=thread_limit, max_grid=max_grid):
                with (
                    patch.object(sis, "_on_hip", return_value=hip),
                    patch.object(sis, "_HIP_MAX_THREADS_PER_DIM", thread_limit),
                    patch.object(sis, "_MAX_GRID", max_grid),
                    patch.object(
                        sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                    ) as plan,
                ):
                    self._check(idx, num_rows, dim, torch.float32)
                    self.assertEqual(plan.call_count, int(expect_sorted))
                    seg_plan = sis.build_sorted_plan(idx.to(self.device), num_rows, dim)
                self.assertEqual(seg_plan is not None, expect_sorted)

    def test_narrow_keys(self) -> None:
        idx = torch.tensor([3, 0, 2], dtype=torch.int64)
        self.assertEqual(sis._narrow_keys(idx, 32766).dtype, torch.int16)
        self.assertEqual(sis._narrow_keys(idx, 32767).dtype, torch.int32)
        self.assertEqual(sis._narrow_keys(idx, 2**31 - 2).dtype, torch.int32)
        self.assertEqual(sis._narrow_keys(idx, 2**31 - 1).dtype, torch.int64)

    def test_item_row_map(self) -> None:
        # Program pid works on the row r with nchoff[r] <= pid < nchoff[r + 1];
        # every later program exits (num_rows).
        idx = _skewed_indices(3000, 12, seed=5)
        plan = sis._build_row_direct_plan(idx.to(self.device), 12)
        nchoff = plan.nchoff.tolist()
        expected = []
        for pid in range(plan.g_max):
            row = 12
            for r in range(12):
                if nchoff[r] <= pid < nchoff[r + 1]:
                    row = r
            expected.append(row)
        self.assertEqual(plan.item_row.dtype, torch.int32)
        self.assertEqual(plan.item_row.tolist(), expected)
        self.assertEqual(int(plan.hcum[-1]), 1)  # only row 0 is hot

    def test_default_backward_unchanged(self) -> None:
        idx = _skewed_indices(3000, 12, seed=6).to(self.device)
        table = torch.randn(12, 8, device=self.device)
        upstream = torch.randn(3000, 8, device=self.device)
        with patch.object(
            sis, "_row_direct_backward", side_effect=AssertionError
        ) as row_direct:
            grad = _grad(table, idx, upstream, row_direct=False)
            maybe = sis.maybe_sorted_index_select(
                table.clone().requires_grad_(), idx, use_sorted=True
            )
            maybe.backward(upstream)
        self.assertEqual(row_direct.call_count, 0)
        expected = sis._sorted_segment_reduce_backward(upstream, idx, 12)
        self.assert_rows_equal(grad, expected, idx)

    def test_rejects_unsupported_combinations(self) -> None:
        table = torch.randn(4, 8, device=self.device)
        idx = torch.tensor([0, 1, 1], device=self.device)
        with self.assertRaises(ValueError):
            sis.sorted_index_select(
                table, idx, force_sorted=True, row_direct_backward=True
            )
        with self.assertRaises(ValueError):
            sis.sorted_index_select(
                table, idx, atomic_free=True, row_direct_backward=True
            )
        with self.assertRaises(ValueError):
            sis.sorted_index_select(
                table, idx, output_dtype=torch.bfloat16, row_direct_backward=True
            )
        for direct_rows, batch_segment_rows in [(True, False), (False, True)]:
            with (
                self.subTest(direct_rows=direct_rows),
                self.assertRaises(ValueError),
            ):
                sis.sorted_index_select(
                    table,
                    idx,
                    direct_rows=direct_rows,
                    batch_segment_rows=batch_segment_rows,
                    row_direct_backward=True,
                )
        out = sis.sorted_index_select(
            table, idx, output_dtype=table.dtype, row_direct_backward=True
        )
        self.assertTrue(torch.equal(out, table.index_select(0, idx)))

    def test_maybe_sorted_index_select_forwards_option(self) -> None:
        idx = _skewed_indices(3000, 12, seed=7).to(self.device)
        table = torch.randn(12, 8, device=self.device, requires_grad=True)
        with patch.object(
            sis, "_row_direct_backward", wraps=sis._row_direct_backward
        ) as row_direct:
            out = sis.maybe_sorted_index_select(
                table, idx, use_sorted=True, row_direct_backward=True
            )
            out.sum().backward()
        self.assertEqual(row_direct.call_count, 1)
        self.assertTrue(torch.equal(out, table.detach().index_select(0, idx)))

    def test_construct_jagged_tensors_forwards_option(self) -> None:
        dev = self.device
        idx = _skewed_indices(3000, 12, seed=8).to(dev)
        features = KeyedJaggedTensor.from_lengths_sync(
            keys=["f"],
            values=torch.arange(3000, device=dev),
            lengths=torch.tensor([3000], device=dev),
        )
        for enabled in [False, True]:
            with self.subTest(enabled=enabled):
                plan = sis.build_sorted_plan(idx, 12, 8) if enabled else None
                with patch.object(
                    sis, "sorted_index_select", wraps=sis.sorted_index_select
                ) as sorted_select:
                    construct_jagged_tensors(
                        embeddings=torch.randn(12, 8, device=dev),
                        features=features,
                        embedding_names=["f"],
                        reverse_indices=idx,
                        use_sorted_select=True,
                        use_row_direct_sorted_backward=enabled,
                        seg_plan=plan,
                    )
                kwargs = sorted_select.call_args.kwargs
                self.assertEqual(kwargs.get("row_direct_backward", False), enabled)
                self.assertIs(kwargs.get("seg_plan"), plan)

    def test_construct_jagged_tensors_rejects_direct_rows_options(self) -> None:
        features = KeyedJaggedTensor.from_lengths_sync(
            keys=["f"], values=torch.arange(3), lengths=torch.tensor([3])
        )
        for direct_rows, batch_segment_rows in [(True, False), (False, True)]:
            with (
                self.subTest(direct_rows=direct_rows),
                self.assertRaises(ValueError),
            ):
                construct_jagged_tensors(
                    embeddings=torch.randn(2, 8),
                    features=features,
                    embedding_names=["f"],
                    reverse_indices=torch.tensor([0, 1, 1]),
                    use_sorted_select=True,
                    use_row_direct_sorted_backward=True,
                    sorted_select_direct_rows=direct_rows,
                    sorted_select_batch_segment_rows=batch_segment_rows,
                )


class SortedSegPlanTest(_DeviceTestCase):
    def _backward(
        self,
        table: torch.Tensor,
        idx: torch.Tensor,
        upstream: torch.Tensor,
        plan: sis.SortedSegPlan | None,
        row_direct: bool = True,
    ) -> torch.Tensor:
        leaf = table.detach().clone().requires_grad_()
        out = sis.sorted_index_select(
            leaf, idx, row_direct_backward=row_direct, seg_plan=plan
        )
        (grad,) = torch.autograd.grad(out, leaf, upstream)
        return grad

    def _inputs(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = _skewed_indices(3000, 12, seed=11)
        g = torch.Generator().manual_seed(11)
        table = torch.randn(12, 8, generator=g).to(dtype)
        upstream = torch.randn(3000, 8, generator=g).to(dtype)
        return table.to(self.device), idx.to(self.device), upstream.to(self.device)

    def test_planned_backward_is_bitwise_plan_free(self) -> None:
        for dtype in [torch.float32, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                table, idx, upstream = self._inputs(dtype)
                plan = sis.build_sorted_plan(idx, 12, 8)
                assert plan is not None
                with patch.object(
                    sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                ) as build:
                    planned = self._backward(table, idx, upstream, plan)
                self.assertEqual(build.call_count, 0)
                self.assertIsNone(plan.hot)  # taken by the backward
                plan_free = self._backward(table, idx, upstream, None)
                self.assert_rows_equal(planned, plan_free, idx)

    def test_low_duplication_has_no_plan(self) -> None:
        idx = torch.arange(10, device=self.device)
        self.assertIsNone(sis.build_sorted_plan(idx, 10, 8))

    def test_misfit_plan_is_ignored(self) -> None:
        table, idx, upstream = self._inputs(torch.bfloat16)
        plan_free = self._backward(table, idx, upstream, None)
        other_rows = sis.build_sorted_plan(idx, 13, 8)
        other_dim = sis.build_sorted_plan(idx, 12, 4)
        other_tensor = sis.build_sorted_plan(idx.clone(), 12, 8)
        modified = idx.clone()
        stale = sis.build_sorted_plan(modified, 12, 8)
        modified.add_(0)  # bumps the version
        cases = [
            ("num_rows", other_rows, idx),
            ("dim", other_dim, idx),
            ("index tensor", other_tensor, idx),
            ("index version", stale, modified),
        ]
        for name, plan, used_idx in cases:
            with self.subTest(case=name):
                with patch.object(
                    sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                ) as build:
                    grad = self._backward(table, used_idx, upstream, plan)
                self.assertEqual(build.call_count, 1)
                self.assert_rows_equal(grad, plan_free, used_idx)

    def test_plan_of_a_repointed_index_tensor_is_ignored(self) -> None:
        # After `built_from.set_(other)`, `other` has the pointer and layout that
        # `built_from` now has, but not the indices the plan was built from.
        table, idx, upstream = self._inputs(torch.bfloat16)
        other = _skewed_indices(3000, 12, seed=12).to(self.device)
        for name, used in [("other tensor", other), ("repointed tensor", None)]:
            with self.subTest(case=name):
                built_from = idx.clone()
                plan = sis.build_sorted_plan(built_from, 12, 8)
                assert plan is not None
                built_from.set_(
                    other.untyped_storage(),
                    other.storage_offset(),
                    other.shape,
                    other.stride(),
                )
                used_idx = built_from if used is None else used
                with patch.object(
                    sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                ) as build:
                    grad = self._backward(table, used_idx, upstream, plan)
                self.assertEqual(build.call_count, 1)
                self.assertIsNotNone(plan.hot)
                plan_free = self._backward(table, other, upstream, None)
                self.assert_rows_equal(grad, plan_free, other)

    def test_fp64_and_deterministic_backward_is_index_add(self) -> None:
        # Both stay on native index_add_, with or without a plan: fp32 sums would
        # lose fp64 precision, and hot rows add atomically.
        table, idx, upstream = self._inputs(torch.float32)
        cases = [("fp64", torch.float64, False), ("deterministic", torch.float32, True)]
        for name, dtype, deterministic in cases:
            with self.subTest(case=name):
                plan = sis.build_sorted_plan(idx, 12, 8)
                assert plan is not None
                was_deterministic = torch.are_deterministic_algorithms_enabled()
                torch.use_deterministic_algorithms(deterministic)
                try:
                    if deterministic:
                        self.assertIsNone(sis.build_sorted_plan(idx, 12, 8))
                    up = upstream.to(dtype)
                    expected = torch.zeros(12, 8, dtype=dtype, device=self.device)
                    expected.index_add_(0, idx, up)
                    with patch.object(
                        sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                    ) as build:
                        for seg_plan in (plan, None):
                            grad = self._backward(table.to(dtype), idx, up, seg_plan)
                            self.assertTrue(torch.equal(grad, expected))
                finally:
                    torch.use_deterministic_algorithms(was_deterministic)
                self.assertEqual(build.call_count, 0)
                self.assertIsNotNone(plan.hot)

    def test_plan_is_ignored_under_graph_capture(self) -> None:
        # A plan's hot-row buffer was zeroed before capture; replays that added
        # into it would carry the hot rows' sums over from earlier replays.
        if self.device.type != "cuda":
            self.skipTest("CUDA graphs")
        table, idx, upstream = self._inputs(torch.float32)
        plan_free = self._backward(table, idx, upstream, None)
        leaf = table.detach().clone().requires_grad_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Compiles the kernels before the capture.
            self._backward(table, idx, upstream, None)
            plan = sis.build_sorted_plan(idx, 12, 8)
            assert plan is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = sis.sorted_index_select(
                leaf, idx, row_direct_backward=True, seg_plan=plan
            )
            (grad,) = torch.autograd.grad(out, leaf, upstream)
        self.assertIsNotNone(plan.hot)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            self.assert_rows_equal(grad, plan_free, idx)

    def test_default_backward_ignores_plan(self) -> None:
        table, idx, upstream = self._inputs(torch.float32)
        plan = sis.build_sorted_plan(idx, 12, 8)
        assert plan is not None
        grad = self._backward(table, idx, upstream, plan, row_direct=False)
        self.assertIsNotNone(plan.hot)
        expected = sis._sorted_segment_reduce_backward(upstream, idx, 12)
        self.assert_rows_equal(grad, expected, idx)

    def test_plan_built_on_another_stream(self) -> None:
        if self.device.type != "cuda":
            self.skipTest("CUDA streams")
        table, idx, upstream = self._inputs(torch.bfloat16)
        plan_free = self._backward(table, idx, upstream, None)
        for record_event in [True, False]:
            with self.subTest(record_event=record_event):
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    plan = sis.build_sorted_plan(idx, 12, 8)
                    assert plan is not None
                    if record_event:
                        sis.record_sorted_plans_ready([plan])
                self.assertEqual(plan.stream, side)
                with patch.object(
                    sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
                ) as build:
                    grad = self._backward(table, idx, upstream, plan)
                # With the event the current stream waits for it and uses the
                # plan; without it the backward builds its own.
                self.assertEqual(build.call_count, int(not record_event))
                if record_event:
                    self.assertEqual(plan.stream, torch.cuda.current_stream())
                self.assert_rows_equal(grad, plan_free, idx)


class RowDirectOffGpuTest(unittest.TestCase):
    """CPU tensors, with nothing patched: the row-direct backward is GPU only."""

    def test_backward_is_index_add(self) -> None:
        idx = _skewed_indices(3000, 12, seed=11)
        upstream = torch.randn(3000, 8)
        expected = torch.zeros(12, 8).index_add_(0, idx, upstream)
        with patch.object(
            sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
        ) as build:
            grad = _grad(torch.randn(12, 8), idx, upstream, row_direct=True)
        self.assertEqual(build.call_count, 0)
        self.assertTrue(torch.equal(grad, expected))

    def test_no_plan(self) -> None:
        idx = _skewed_indices(3000, 12, seed=11)
        self.assertIsNone(sis.build_sorted_plan(idx, 12, 8))


class PackagedImportTest(unittest.TestCase):
    def test_loads_with_an_older_streamable(self) -> None:
        # torch.package models can carry a torchrec/streamable.py from before
        # _cuda_stream; the module must still load next to it.
        spec = importlib.util.find_spec(sis.__name__)
        assert spec is not None and spec.loader is not None
        old = types.ModuleType("torchrec.streamable")
        with patch.dict(sys.modules, {"torchrec.streamable": old}):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
