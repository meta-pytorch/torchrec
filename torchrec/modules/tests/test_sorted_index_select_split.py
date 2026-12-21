#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

import torch

try:
    import triton  # noqa: F401
except ImportError:
    raise unittest.SkipTest("sorted_index_select needs Triton")

from torch.utils._pytree import tree_map
from torchrec.modules import sorted_index_select as sis
from torchrec.modules.utils import construct_jagged_tensors
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_SPLIT = "TORCHREC_SORTED_INDEX_SELECT_SPLIT"


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({2: torch.int16, 4: torch.int32}[t.element_size()])


class _RowMapGrad(torch.Tensor):
    """A row-map gradient like a downstream concat-into row-map gradient: row j is
    source[rows[j]]; every op runs on the materialized rows."""

    _torchrec_row_map_grad = True
    _source: torch.Tensor
    _rows: torch.Tensor

    @staticmethod
    def __new__(cls, source: torch.Tensor, rows: torch.Tensor) -> "_RowMapGrad":
        carrier = source.new_full((1, 1), float("nan")).expand(
            rows.numel(), source.shape[1]
        )
        grad = torch.Tensor._make_subclass(cls, carrier, False)
        grad._source = source
        grad._rows = rows
        return grad

    __torch_function__: Any = torch._C._disabled_torch_function_impl

    @classmethod
    # pyre-ignore[3]
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # pyre-ignore[2]
        def dense(x):  # pyre-ignore[2, 3]
            return x.materialize() if isinstance(x, _RowMapGrad) else x

        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))

    def materialize(self) -> torch.Tensor:
        return self._source.index_select(0, self._rows)

    def row_map_source(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._source, self._rows


class _ScatterRows(torch.autograd.Function):
    """out[rows] = values for a column slice ``out`` of a wider buffer; the
    gradient of values is a _RowMapGrad of the buffer gradient."""

    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx: Any, values: torch.Tensor, rows: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        out.index_copy_(0, rows, values)
        ctx.save_for_backward(rows)
        ctx.mark_dirty(out)
        return out

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx: Any, d_out: torch.Tensor) -> Tuple[Any, None, None]:
        (rows,) = ctx.saved_tensors
        return _RowMapGrad(d_out, rows), None, None


def _indices(n: int, num_rows: int, seed: int, hot: int = 0) -> torch.Tensor:
    """n indices into num_rows rows, each row at most 512 times unless ``hot``
    entries go to row 0."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(1, num_rows, (n,), generator=g)
    idx[torch.randperm(n, generator=g)[:hot]] = 0
    return idx


GradFn = Callable[[int, torch.Tensor], Optional[torch.Tensor]]


def _expand(
    table: torch.Tensor,
    idx: torch.Tensor,
    lengths: List[int],
    split: bool,
    seg_plan: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
    gather: bool = True,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """construct_jagged_tensors on the row-direct sorted expansion of
    ``table`` (a leaf) by ``idx``, one key per length."""
    dev = table.device
    keys = [f"f{k}" for k in range(len(lengths))]
    n = sum(lengths)
    features = KeyedJaggedTensor(
        keys=keys,
        values=torch.arange(n, device=dev),
        lengths=torch.tensor(lengths, device=dev),
    )
    plan = (
        sis.build_sorted_plan(idx, table.shape[0], table.shape[1]) if seg_plan else None
    )
    env = {_SPLIT: "1" if split else "0", **(extra_env or {})}
    with patch.dict(os.environ, env):
        out = construct_jagged_tensors(
            embeddings=table,
            features=features,
            embedding_names=keys,
            reverse_indices=idx,
            use_sorted_select=True,
            use_gather_select=gather,
            use_row_direct_sorted_backward=True,
            seg_plan=plan,
        )
    return {k: jt.values() for k, jt in out.items()}, table


def _run(
    dtype: torch.dtype,
    dim: int,
    lengths: List[int],
    idx: torch.Tensor,
    num_rows: int,
    split: bool,
    grad_fn: GradFn,
    seg_plan: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
    gather: bool = True,
) -> Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(1)
    table = torch.randn(num_rows, dim, generator=g).to(dtype).to(dev)
    table.requires_grad_()
    values, _ = _expand(table, idx.to(dev), lengths, split, seg_plan, extra_env, gather)
    outs = list(values.values())
    used, grads = [], []
    for k, v in enumerate(outs):
        gk = grad_fn(k, v)
        if gk is not None:
            used.append(v)
            grads.append(gk)
    with patch.dict(os.environ, {_SPLIT: "1" if split else "0", **(extra_env or {})}):
        torch.autograd.backward(used, grads)
    assert table.grad is not None
    return [o.detach() for o in outs], table.grad, outs


def _random_grads(seed: int, integer: bool = False) -> GradFn:
    """Per key: a contiguous gradient, none, a row-strided view of a wider
    tensor, a broadcast (row stride 0) or a column-strided view. ``integer``:
    small integers, which every summation order adds exactly."""
    g = torch.Generator().manual_seed(seed)

    def rand(shape: Tuple[int, int], v: torch.Tensor) -> torch.Tensor:
        t = (
            torch.randint(-4, 5, shape, generator=g)
            if integer
            else torch.randn(shape, generator=g)
        )
        return t.to(v.dtype).to(v.device)

    def fn(k: int, v: torch.Tensor) -> Optional[torch.Tensor]:
        n, d = v.shape
        kind = k % 5
        if kind == 1:
            return None
        if kind == 2:
            return rand((n, 3 * d), v)[:, d : 2 * d]
        if kind == 3:
            return rand((1, d), v).expand(n, d)
        if kind == 4:
            return rand((d, n), v).t()
        return rand((n, d), v)

    return fn


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class SortedIndexSelectSplitTest(unittest.TestCase):
    def _compare(
        self,
        dtype: torch.dtype,
        dim: int,
        lengths: List[int],
        idx: torch.Tensor,
        num_rows: int,
        seg_plan: bool = False,
        grad_seed: int = 7,
        hot_close: bool = False,
        gather: bool = True,
        inplace: bool = True,
        integer: bool = False,
    ) -> None:
        ref_out, ref_grad, _ = _run(
            dtype,
            dim,
            lengths,
            idx,
            num_rows,
            False,
            _random_grads(grad_seed, integer),
            gather=gather,
        )
        with patch.object(
            sis, "_row_direct_reduce_addr", wraps=sis._row_direct_reduce_addr
        ) as reduce_addr:
            out, grad, raw = _run(
                dtype,
                dim,
                lengths,
                idx,
                num_rows,
                True,
                _random_grads(grad_seed, integer),
                seg_plan,
                gather=gather,
            )
        self.assertEqual(reduce_addr.call_count, 1 if inplace else 0)
        node = raw[0].grad_fn
        self.assertEqual(
            getattr(node, "_forward_cls", type(None)).__name__,
            "_SortedIndexSelectSplit",
        )
        for a, b in zip(out, ref_out):
            self.assertTrue(torch.equal(_bits(a), _bits(b)))
        if not hot_close:
            self.assertTrue(torch.equal(_bits(grad), _bits(ref_grad)))
            return
        counts = torch.bincount(idx, minlength=num_rows).to(grad.device)
        hot = counts > 512
        self.assertTrue(torch.equal(_bits(grad[~hot]), _bits(ref_grad[~hot])))
        torch.testing.assert_close(
            grad[hot].double(), ref_grad[hot].double(), rtol=0.02, atol=1e-2
        )

    def test_bitwise_dims_dtypes(self) -> None:
        lengths = [300, 0, 41, 1, 800, 77, 5]
        idx = _indices(sum(lengths), 300, seed=3)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for dim in (16, 64, 128, 512):
                with self.subTest(dtype=dtype, dim=dim):
                    self._compare(dtype, dim, lengths, idx, 300)

    def test_bitwise_many_keys_with_plan(self) -> None:
        g = torch.Generator().manual_seed(5)
        lengths = torch.randint(0, 200, (26,), generator=g).tolist()
        idx = _indices(sum(lengths), 700, seed=4)
        self._compare(torch.bfloat16, 128, lengths, idx, 700, seg_plan=True)

    def test_hot_rows(self) -> None:
        lengths = [900, 1300, 400]
        # Row 0 has 1000 entries (two chunks): two atomic adds commute, bitwise.
        idx = _indices(sum(lengths), 600, seed=6, hot=1000)
        self._compare(torch.bfloat16, 64, lengths, idx, 600, seg_plan=True)
        # Row 0 has 2000 entries (four chunks): the atomic order is not fixed.
        idx = _indices(sum(lengths), 600, seed=6, hot=2000)
        self._compare(torch.bfloat16, 64, lengths, idx, 600, hot_close=True)

    def test_row_map_gradients(self) -> None:
        dev = torch.device("cuda")
        lengths = [500, 37, 900]
        num_rows, dim = 400, 64
        idx = _indices(sum(lengths), num_rows, seed=8).to(dev)
        g = torch.Generator().manual_seed(9)
        upstream = torch.randn(1200, 3 * dim, generator=g).to(torch.bfloat16).to(dev)
        rows = [
            torch.randperm(1200, generator=g)[:n].to(dev)
            for n in (lengths[0], lengths[2])
        ]

        def run(split: bool) -> torch.Tensor:
            table = torch.randn(
                num_rows, dim, generator=torch.Generator().manual_seed(1)
            )
            table = table.to(torch.bfloat16).to(dev).requires_grad_()
            values, _ = _expand(table, idx, lengths, split)
            outs = list(values.values())
            bufs = [
                torch.zeros(1200, 3 * dim, dtype=torch.bfloat16, device=dev)
                for _ in range(2)
            ]
            a = _ScatterRows.apply(outs[0], rows[0], bufs[0].narrow(1, 0, dim))
            b = _ScatterRows.apply(outs[2], rows[1], bufs[1].narrow(1, 2 * dim, dim))
            # Row-strided column slices of one buffer, as a concat gradient.
            grads = [
                upstream[:, :dim],
                upstream[:, 2 * dim :],
                torch.ones_like(outs[1]),
            ]
            with patch.dict(os.environ, {_SPLIT: "1" if split else "0"}):
                torch.autograd.backward([a, b, outs[1]], grads)
            assert table.grad is not None
            return table.grad

        with patch.object(_RowMapGrad, "materialize", autospec=True) as materialize:
            materialize.side_effect = lambda g: g._source.index_select(0, g._rows)
            split_grad = run(True)
            self.assertEqual(materialize.call_count, 0)
        self.assertTrue(torch.equal(_bits(split_grad), _bits(run(False))))

    def test_fallbacks_are_bitwise(self) -> None:
        lengths = [100, 50, 3]
        idx = _indices(sum(lengths), 60, seed=10)
        # Width not a multiple of 16: the split backward concatenates.
        self._compare(torch.bfloat16, 24, lengths, idx, 60, inplace=False)
        # Low duplication (sorted without the gather route): native index_add_
        # on the concatenation, whose atomic order is not fixed (integer grads).
        idx = _indices(sum(lengths), 140, seed=11)
        self._compare(
            torch.float32,
            32,
            lengths,
            idx,
            140,
            gather=False,
            inplace=False,
            integer=True,
        )

    def test_self_check(self) -> None:
        lengths = [300, 20, 500]
        idx = _indices(sum(lengths), 200, seed=12)
        with self.assertLogs(sis.logger, "WARNING") as logs:
            _run(
                torch.bfloat16,
                64,
                lengths,
                idx,
                200,
                True,
                _random_grads(1),
                extra_env={_SPLIT + "_CHECK": "1"},
            )
        self.assertTrue(any("bad_rows=0" in m for m in logs.output), logs.output)

    def test_flag_off_or_no_grad_keeps_torch_split(self) -> None:
        dev = torch.device("cuda")
        idx = _indices(30, 10, seed=13).to(dev)
        table = torch.randn(10, 16, device=dev, requires_grad=True)
        values, _ = _expand(table, idx, [10, 20], split=False)
        node = next(iter(values.values())).grad_fn
        self.assertNotEqual(
            getattr(node, "_forward_cls", type(None)).__name__,
            "_SortedIndexSelectSplit",
        )
        with torch.no_grad():
            values, _ = _expand(table, idx, [10, 20], split=True)
        ref = table.detach().index_select(0, idx)
        self.assertTrue(torch.equal(torch.cat(list(values.values())), ref))


def _g2c_expand(
    env: Dict[str, str],
    armed: Optional[List[str]],
    names: List[str],
    lengths: Tuple[int, int, int] = (40, 0, 90),
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """construct_jagged_tensors of three keys with TORCHREC_DEFERRED_GATHER armed for
    ``armed``; returns the outputs (as returned) and the leaf table."""
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(2)
    table = torch.randn(30, 64, generator=g).to(torch.bfloat16).to(dev)
    table.requires_grad_()
    idx = _indices(sum(lengths), 30, seed=14).to(dev)
    features = KeyedJaggedTensor(
        keys=["f0", "f1", "f2"],
        values=torch.arange(sum(lengths), device=dev),
        lengths=torch.tensor(list(lengths), device=dev),
    )
    with patch.dict(os.environ, {_SPLIT: "0", "TORCHREC_DEFERRED_GATHER": "0", **env}):
        sis.g2c_arm(armed)
        try:
            out = construct_jagged_tensors(
                embeddings=table,
                features=features,
                embedding_names=names,
                reverse_indices=idx,
                use_sorted_select=True,
                use_gather_select=True,
                use_row_direct_sorted_backward=True,
            )
        finally:
            sis.g2c_arm(None)
    return {k: jt.values() for k, jt in out.items()}, table


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class G2CSplitTest(unittest.TestCase):
    def _grads(
        self, values: Dict[str, torch.Tensor], table: torch.Tensor
    ) -> torch.Tensor:
        g = torch.Generator(device=table.device).manual_seed(3)
        outs = [sis.g2c_materialize(v) for v in values.values()]
        # Citrine C3: generate gradients directly on the output device.
        grads = [
            torch.randn(o.shape, generator=g, device=o.device).to(o.dtype) for o in outs
        ]
        torch.autograd.backward(outs, grads)
        assert table.grad is not None
        return table.grad

    def test_deferred_split_materializes_bitwise(self) -> None:
        names = ["f0", "f1", "f2"]
        ref, ref_table = _g2c_expand({}, None, names)
        out, table = _g2c_expand({"TORCHREC_DEFERRED_GATHER": "1"}, ["f2"], names)
        self.assertTrue(sis._is_g2c_rows(out["f2"]))
        self.assertFalse(sis._is_g2c_rows(out["f0"]))
        self.assertEqual(out["f2"].shape, ref["f2"].shape)
        for k in names:
            self.assertTrue(
                torch.equal(_bits(sis.g2c_materialize(out[k])), _bits(ref[k])), k
            )
        self.assertTrue(
            torch.equal(
                _bits(self._grads(out, table)), _bits(self._grads(ref, ref_table))
            )
        )

    def test_concat_into_matches_jagged_concat(self) -> None:
        dev = torch.device("cuda")
        out, _ = _g2c_expand(
            {"TORCHREC_DEFERRED_GATHER": "1"}, ["f2"], ["f0", "f1", "f2"]
        )
        rows_a: Any = out["f2"]
        dense_a = rows_a.dense()
        len_a = [30, 0, 45, 15]
        len_b = [3, 5, 0, 7]
        g = torch.Generator().manual_seed(4)
        values_b = torch.randn(sum(len_b), 64, generator=g).to(torch.bfloat16).to(dev)
        off_a = torch.tensor([0] + len_a, device=dev).cumsum(0)
        off_b = torch.tensor([0] + len_b, device=dev).cumsum(0)
        buf = torch.full((90 + 15, 128), float("nan"), device=dev).to(torch.bfloat16)
        target = buf.narrow(1, 64, 64)
        rows_a.concat_into(values_b, off_a, off_b, target, max(len_a) + max(len_b))
        expected = []
        for b in range(4):
            expected.append(dense_a[off_a[b] : off_a[b + 1]])
            expected.append(values_b[off_b[b] : off_b[b + 1]])
        self.assertTrue(torch.equal(_bits(target), _bits(torch.cat(expected))))
        self.assertTrue(torch.isnan(buf[:, :64]).all())
        self.assertFalse(rows_a.g2c_use_dense())

    def test_not_deferred(self) -> None:
        names = ["f0", "f1", "f2"]
        # Not armed (or TORCHREC_DEFERRED_GATHER off): the expansion keeps torch.split.
        for env, armed in (({"TORCHREC_DEFERRED_GATHER": "1"}, None), ({}, ["f2"])):
            out, _ = _g2c_expand(env, armed, names)
            node = out["f2"].grad_fn
            self.assertNotEqual(
                getattr(node, "_forward_cls", type(None)).__name__,
                "_SortedIndexSelectSplit",
            )
        # A name that occurs twice (column-wise shards) is never deferred.
        out, _ = _g2c_expand(
            {"TORCHREC_DEFERRED_GATHER": "1"},
            ["f0"],
            ["f0", "f1", "f0"],
            lengths=(40, 0, 40),
        )
        self.assertFalse(sis._is_g2c_rows(out["f0"]))


def _split_grads_vs_concat(
    grads: List[Optional[torch.Tensor]],
    sizes: List[int],
    idx: torch.Tensor,
    num_rows: int,
    dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The in-place split backward and the row-direct backward on the
    concatenated (materialized) split gradients."""
    dev, dtype = idx.device, torch.bfloat16
    with patch.object(
        sis, "_row_direct_reduce_addr", wraps=sis._row_direct_reduce_addr
    ) as reduce_addr:
        out = sis._sorted_split_backward(grads, sizes, idx, num_rows, dim, dtype, None)
    assert reduce_addr.call_count == 1
    cat = torch.cat(sis._split_parts(grads, sizes, dim, dtype, dev))
    return out, sis._row_direct_backward(cat, idx, num_rows)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class RowMapLayoutTest(unittest.TestCase):
    def test_row_map_below_the_reference_map(self) -> None:
        # Regression: the second row map's rows lie below the first's, so its
        # offset from the first is negative; it was read as a plain split.
        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator().manual_seed(0)
        sizes, num_rows, dim = [500, 37, 900], 400, 64
        idx = _indices(sum(sizes), num_rows, seed=8).to(dev)
        src = torch.randn(1200, 3 * dim, generator=g).to(torch.bfloat16).to(dev)
        maps = [torch.randperm(1200, generator=g)[:n] for n in (sizes[0], sizes[2])]
        storage = torch.cat([maps[1], maps[0]]).to(dev)
        grads: List[Optional[torch.Tensor]] = [
            _RowMapGrad(src[:, :dim], storage[sizes[2] :]),
            torch.randn(37, dim, generator=g).to(torch.bfloat16).to(dev),
            _RowMapGrad(src[:, 2 * dim :], storage[: sizes[2]]),
        ]
        out, ref = _split_grads_vs_concat(grads, sizes, idx, num_rows, dim)
        self.assertTrue(torch.equal(_bits(out), _bits(ref)))

    def test_job_shapes(self) -> None:
        # Two calls per step as in the H100 ranker: a ~150-row and a large
        # 26-key expansion (D=512 bf16) whose two content splits come as row
        # maps of column slices of one buffer gradient, maps in either order,
        # plus missing and plain splits.
        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator().manual_seed(1)
        dim = 512
        for n_keys, total, num_rows in ((13, 600, 150), (26, 300_000, 90_000)):
            sizes = torch.randint(0, 2 * total // n_keys, (n_keys,), generator=g)
            sizes[3] = 0
            sizes = sizes.tolist()
            n = sum(sizes)
            idx = _indices(n, num_rows, seed=n_keys, hot=1500).to(dev)
            map_keys = (5, 9)
            buf_rows = max(sizes[k] for k in map_keys) + 77
            buf_grad = torch.randn(buf_rows, 3 * dim, generator=g)
            buf_grad = buf_grad.to(torch.bfloat16).to(dev)
            for reverse in (False, True):
                maps = [
                    torch.randperm(buf_rows, generator=g)[: sizes[k]] for k in map_keys
                ]
                order = [1, 0] if reverse else [0, 1]
                storage = torch.cat([maps[o] for o in order]).to(dev)
                first = maps[order[0]].numel()
                views = [storage[:first], storage[first:]]
                grads: List[Optional[torch.Tensor]] = []
                for k, s in enumerate(sizes):
                    if k in map_keys:
                        m = map_keys.index(k)
                        col = buf_grad[:, m * dim : (m + 1) * dim]
                        grads.append(_RowMapGrad(col, views[order.index(m)]))
                    elif k % 4 == 1:
                        grads.append(None)
                    else:
                        grads.append(
                            torch.randn(s, dim, generator=g).to(dev).bfloat16()
                        )
                with self.subTest(n_keys=n_keys, reverse=reverse):
                    out, ref = _split_grads_vs_concat(grads, sizes, idx, num_rows, dim)
                    counts = torch.bincount(idx, minlength=num_rows)
                    hot = counts > 1024
                    self.assertTrue(torch.equal(_bits(out[~hot]), _bits(ref[~hot])))
                    torch.testing.assert_close(
                        out[hot].float(), ref[hot].float(), rtol=0.02, atol=0.05
                    )
