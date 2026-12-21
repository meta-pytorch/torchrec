#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import torch
import torch.distributed as dist
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._python_dispatch import TorchDispatchMode
from torchrec.optim import clipping
from torchrec.optim.clipping import (
    _split_flat_grads,
    GradientClipping,
    GradientClippingOptimizer,
)
from torchrec.optim.test_utils import DummyKeyedOptimizer


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _grad(p: torch.Tensor) -> torch.Tensor:
    assert p.grad is not None
    return p.grad


def _params(
    seed: int, nonfinite: Optional[float] = None, scale: float = 1.0
) -> Tuple[List[torch.nn.Parameter], List[torch.Tensor]]:
    """Params whose grads mimic DDP ``gradient_as_bucket_view``: the grads of
    buffers A and B tile them exactly (listed out of storage order), buffer C
    has a hole no grad covers, plus a non-view FP32 grad and a BF16 grad."""
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(35 + 11 + 24, generator=gen)
    b = torch.randn(13 + 18, generator=gen)
    c = torch.randn(30, generator=gen)
    if nonfinite is not None:
        a[40] = nonfinite
    for buf in (a, b, c):
        buf.mul_(scale)
    grads = [
        a[35:46].view(11),
        b[13:31].view(2, 9),
        torch.randn(6, generator=gen) * scale,
        a[0:35].view(7, 5),
        c[0:10].view(10),
        (torch.randn(4, generator=gen) * scale).bfloat16(),
        b[0:13].view(13),
        a[46:70].view(3, 4, 2),
        c[15:30].view(3, 5),
    ]
    params = []
    for g in grads:
        p = torch.nn.Parameter(torch.zeros(g.shape, dtype=g.dtype))
        p.grad = g
        params.append(p)
    return params, [a, b, c]


def _optimizer(
    params: List[torch.nn.Parameter],
    norm_type: float = 2.0,
    clip_flat_grad_buffers: bool = False,
    clip_flat_grad_segments: bool = False,
    clip_coef_in_grad_dtype: bool = False,
) -> GradientClippingOptimizer:
    keyed_optimizer = DummyKeyedOptimizer(
        {f"param_{i}": p for i, p in enumerate(params)}, {}, [{"params": params}]
    )
    return GradientClippingOptimizer(
        optimizer=keyed_optimizer,
        max_gradient=1.0,
        clipping=GradientClipping.NORM,
        norm_type=norm_type,
        clip_flat_grad_buffers=clip_flat_grad_buffers,
        clip_flat_grad_segments=clip_flat_grad_segments,
        clip_coef_in_grad_dtype=clip_coef_in_grad_dtype,
    )


def _step(
    params: List[torch.nn.Parameter],
    norm_type: float = 2.0,
    clip_flat_grad_buffers: bool = False,
    clip_flat_grad_segments: bool = False,
    clip_coef_in_grad_dtype: bool = False,
) -> torch.Tensor:
    optimizer = _optimizer(
        params,
        norm_type,
        clip_flat_grad_buffers,
        clip_flat_grad_segments,
        clip_coef_in_grad_dtype,
    )
    optimizer.step()
    norm = optimizer.last_total_grad_norm
    assert norm is not None
    return norm


def _clipped_with(grads: List[torch.Tensor], norm: torch.Tensor) -> List[torch.Tensor]:
    """Copies of ``grads`` after ``torch.nn.utils.clip_grads_with_norm_``."""
    expected = []
    for g in grads:
        q = torch.nn.Parameter(torch.zeros_like(g))
        q.grad = g.clone()
        expected.append(q)
    torch.nn.utils.clip_grads_with_norm_(expected, 1.0, norm.clone())
    return [_grad(q) for q in expected]


class _OpLog(TorchDispatchMode):
    """Records (op name, numels of its first tensor argument or list)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: List[Tuple[str, List[int]]] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: Any = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        first = args[0] if args else None
        tensors = first if isinstance(first, (list, tuple)) else [first]
        numels = [t.numel() for t in tensors if isinstance(t, torch.Tensor)]
        self.calls.append((func.overloadpacket.__name__, numels))
        return func(*args, **(kwargs or {}))

    def numels(self, op: str) -> List[List[int]]:
        return [n for name, n in self.calls if name == op]


def _ddp_model(dims: List[int], **ddp_kwargs: Any) -> torch.nn.Module:
    layers: List[torch.nn.Module] = []
    for i, (d_in, d_out) in enumerate(zip(dims, dims[1:])):
        if i > 0:
            layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(d_in, d_out))
    model = torch.nn.parallel.DistributedDataParallel(
        torch.nn.Sequential(*layers), gradient_as_bucket_view=True, **ddp_kwargs
    )
    # DDP rebuilds its buckets after the first backward.
    for _ in range(2):
        model(torch.randn(16, dims[0])).square().sum().backward()
    return model


class SplitFlatGradsTest(unittest.TestCase):
    def test_finds_tiled_buffers(self) -> None:
        params, (a, b, _) = _params(0)
        flat, rest = _split_flat_grads([_grad(p) for p in params])
        self.assertEqual([id(t) for t, _ in flat], [id(a), id(b)])
        self.assertEqual(sorted(len(m) for _, m in flat), [2, 3])
        self.assertEqual(len(rest), 4)
        self.assertTrue(all(g._base is not a and g._base is not b for g in rest))

    def test_not_tiled(self) -> None:
        g0 = _params(0)[0][3].grad
        assert g0 is not None
        self.assertEqual(_split_flat_grads([g0, g0])[0], [])
        x = torch.zeros(20)
        y = torch.zeros(30)
        for views in (
            [x[0:10], x[5:15]],  # sizes add up, but overlap and a gap
            [x[0:20:2], x[10:20]],  # a strided view
            [z.view(4) for z in torch.zeros(8, dtype=torch.bfloat16).split(4)],
            [y[0:10], y[10:30], y[20:30]],  # overlap in the last slot
            [y[0:10], y[10:30], y[10:30]],  # duplicate of the last view
            [y[0:10], y[10:20]],  # the tail of the buffer is not covered
            [y[0:10].view(2, 5).t()],  # a non-contiguous view
            [torch.zeros(4, 5)[:, 0:5].reshape(20)],  # a 2-D base
        ):
            flat, rest = _split_flat_grads(views)
            self.assertEqual(flat, [])
            self.assertEqual(len(rest), len(views))

    def test_segments(self) -> None:
        d = torch.zeros(100)
        ours = [d[60:100], d[0:30], d[30:50]]  # d[50:60] is another optimizer's
        flat, rest = _split_flat_grads(ours, 1)
        self.assertEqual(
            sorted((t.storage_offset(), t.numel(), len(m)) for t, m in flat),
            [(0, 50, 2), (60, 40, 1)],
        )
        self.assertTrue(all(t._base is d for t, _ in flat))
        self.assertEqual(rest, [])
        flat, rest = _split_flat_grads(ours, 45)
        self.assertEqual([(t.storage_offset(), t.numel()) for t, _ in flat], [(0, 50)])
        self.assertEqual([g.numel() for g in rest], [40])
        flat, _ = _split_flat_grads(ours, 50)
        self.assertEqual([(t.storage_offset(), t.numel()) for t, _ in flat], [(0, 50)])
        flat, rest = _split_flat_grads(ours, None)
        self.assertEqual(flat, [])
        self.assertEqual(len(rest), 3)
        # A tiled buffer is still the buffer itself, however short.
        flat, _ = _split_flat_grads([d[50:100], d[0:50]], 1000)
        self.assertEqual(len(flat), 1)
        self.assertIs(flat[0][0], d)
        # Overlapping or duplicated grads: the whole buffer stays per-tensor.
        for views in (
            [d[0:30], d[20:40], d[60:100]],
            [d[0:30], d[0:30], d[60:100]],
        ):
            flat, rest = _split_flat_grads(views, 1)
            self.assertEqual(flat, [])
            self.assertEqual(len(rest), 3)

    def test_base_rebound_to_another_storage(self) -> None:
        # The views keep the old storage, and their _base is still the buffer.
        for views_of in (
            lambda d: [d.view(-1)],
            lambda d: [d[0:10], d[10:20]],
            lambda d: [d[0:10]],
        ):
            d = torch.zeros(20)
            views = views_of(d)
            d.set_(torch.ones(20).untyped_storage(), 0, (20,), (1,))
            flat, rest = _split_flat_grads(views, 1)
            self.assertEqual(flat, [])
            self.assertEqual(len(rest), len(views))

    def test_segment_past_the_size_of_its_base(self) -> None:
        # resize_ shrinks the size but keeps the storage, so d[20:40] stays valid.
        d = torch.zeros(40)
        head, tail = d[0:10], d[20:40]
        d.resize_(20)
        flat, rest = _split_flat_grads([head, tail], 1)
        self.assertEqual([(t.storage_offset(), t.numel()) for t, _ in flat], [(0, 10)])
        self.assertEqual([g.storage_offset() for g in rest], [20])


class FlatClippingTest(unittest.TestCase):
    def test_default_is_per_tensor_path(self) -> None:
        params, _ = _params(0)
        ref, _ = _params(0)
        with mock.patch.object(
            torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
        ) as stock:
            norm = _step(params)
        stock.assert_called_once()
        ref_norm = torch.nn.utils.clip_grad_norm_(ref, 1.0)
        self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
        for p, q in zip(params, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))

    def test_instance_from_before_the_flat_options_steps_per_tensor(self) -> None:
        # An optimizer unpickled from before these options lacks their instance
        # attributes and steps as with the options off.
        params, _ = _params(0)
        ref, _ = _params(0)
        optimizer = _optimizer(params)
        for name in (
            "_clip_flat_grad_buffers",
            "_clip_flat_grad_segments",
            "_clip_coef_in_grad_dtype",
            "_flat_grads_logged",
        ):
            del optimizer.__dict__[name]
        optimizer.step()
        norm = optimizer.last_total_grad_norm
        assert norm is not None
        ref_norm = _step(ref)
        self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
        for p, q in zip(params, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))

    def test_requires_flat_buffers(self) -> None:
        params, _ = _params(0)
        with self.assertRaises(ValueError):
            _optimizer(params, clip_flat_grad_segments=True)
        with self.assertRaises(ValueError):
            _optimizer(params, clip_coef_in_grad_dtype=True)

    def test_matches_per_tensor(self) -> None:
        params, (_, _, c) = _params(0)
        hole = c[10:15].clone()
        originals = [_grad(p).clone() for p in params]
        ref, _ = _params(0)
        norm = _step(params, clip_flat_grad_buffers=True)
        ref_norm = _step(ref)
        self.assertGreater(float(ref_norm), 2.0)  # clipping is active
        # Only the summation order differs.
        torch.testing.assert_close(norm, ref_norm, rtol=1e-6, atol=0)
        # Given the same total norm, the multiply is bitwise the same.
        for p, want in zip(params, _clipped_with(originals, norm)):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(want)))
        self.assertTrue(torch.equal(c[10:15], hole))

    def test_step_grad_scale_takes_the_scaled_path(self) -> None:
        params, _ = _params(0)
        ref, _ = _params(0)
        optimizer = _optimizer(params, clip_flat_grad_buffers=True)
        ref_optimizer = _optimizer(ref)
        optimizer.set_step_grad_scale(0.5)
        ref_optimizer.set_step_grad_scale(0.5)
        with mock.patch.object(
            optimizer, "_clip_flat_grads", wraps=optimizer._clip_flat_grads
        ) as flat_clip:
            optimizer.step()
            flat_clip.assert_not_called()
            ref_optimizer.step()
            norm = optimizer.last_total_grad_norm
            ref_norm = ref_optimizer.last_total_grad_norm
            assert norm is not None and ref_norm is not None
            self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
            for p, q in zip(params, ref):
                self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))
            # The scale applies to one step; the next one is flat again.
            optimizer.step()
            flat_clip.assert_called_once()

    def test_below_max_norm_keeps_grads(self) -> None:
        params, _ = _params(0, scale=0.01)
        norm = _step(params, clip_flat_grad_buffers=True)
        self.assertLess(float(norm), 1.0)
        expected, _ = _params(0, scale=0.01)
        for p, q in zip(params, expected):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))

    def test_one_norm_and_mul_per_buffer(self) -> None:
        params, (a, b, _) = _params(0)
        log = _OpLog()
        with log:
            _step(params, clip_flat_grad_buffers=True)
        self.assertIn([a.numel()], log.numels("linalg_vector_norm"))
        self.assertIn([b.numel()], log.numels("linalg_vector_norm"))
        self.assertIn([a.numel()], log.numels("mul_"))
        self.assertIn([b.numel()], log.numels("mul_"))
        rest = sorted([6, 10, 15, 4])
        self.assertEqual(
            sorted(n for c in log.numels("_foreach_norm") for n in c), rest
        )
        self.assertEqual(
            sorted(n for c in log.numels("_foreach_mul_") for n in c), rest
        )

    def test_falls_back_to_per_tensor_path(self) -> None:
        for norm_type, make in (
            # Only the L2 norm.
            (float("inf"), lambda: _params(0)[0]),
            # No grad is a view of a buffer.
            (
                2.0,
                lambda: [torch.nn.Parameter(_grad(p).clone()) for p in _params(0)[0]],
            ),
            # The grads promote to FP64.
            (
                2.0,
                lambda: _params(0)[0]
                + [torch.nn.Parameter(torch.ones(3, dtype=torch.float64))],
            ),
        ):
            ref = make()
            got = make()
            for p in ref + got:
                p.grad = p.detach().clone() if p.grad is None else p.grad
            ref_norm = _step(ref, norm_type)
            with mock.patch.object(
                torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
            ) as stock:
                got_norm = _step(got, norm_type, clip_flat_grad_buffers=True)
            stock.assert_called_once()
            self.assertTrue(torch.equal(_bits(got_norm), _bits(ref_norm)))
            for p, q in zip(got, ref):
                self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))

    def test_tensor_subclass_grads_take_the_stock_path(self) -> None:
        # Views of a wrapper subclass buffer: their storage has no data pointer.
        def make() -> List[torch.nn.Parameter]:
            d = TwoTensor(torch.arange(1.0, 21.0), torch.arange(1.0, 21.0))
            params = []
            for g in (d[0:12], d[12:20]):
                p = torch.nn.Parameter(torch.zeros(g.shape))
                p.grad = g
                params.append(p)
            return params

        ref = make()
        got = make()
        ref_norm = _step(ref)
        with mock.patch.object(
            torch.nn.utils, "clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_
        ) as stock:
            got_norm = _step(
                got, clip_flat_grad_buffers=True, clip_flat_grad_segments=True
            )
        stock.assert_called_once()
        torch.testing.assert_close(got_norm, ref_norm, rtol=0, atol=0)
        for p, q in zip(got, ref):
            torch.testing.assert_close(_grad(p), _grad(q), rtol=0, atol=0)

    def test_grads_of_a_rebound_base_are_clipped(self) -> None:
        def make() -> Tuple[List[torch.nn.Parameter], torch.Tensor]:
            d = torch.arange(1.0, 21.0)
            params = []
            for g in (d[0:12], d[12:20]):
                p = torch.nn.Parameter(torch.zeros(g.shape))
                p.grad = g
                params.append(p)
            d.set_(torch.full((20,), 100.0).untyped_storage(), 0, (20,), (1,))
            return params, d

        ref, _ = make()
        for p in ref:
            p.grad = _grad(p).clone()
        ref_norm = _step(ref)
        got, d = make()
        got_norm = _step(got, clip_flat_grad_buffers=True, clip_flat_grad_segments=True)
        self.assertTrue(torch.equal(_bits(got_norm), _bits(ref_norm)))
        for p, q in zip(got, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))
        self.assertTrue(torch.equal(d, torch.full((20,), 100.0)))

    def test_logs_layout_changes(self) -> None:
        params, _ = _params(0)
        optimizer = _optimizer(params, clip_flat_grad_buffers=True)
        with self.assertLogs(level="INFO") as logs:
            optimizer.step()
            optimizer.step()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("2 flat grad tensors (101 elements, 5 grads)", logs.output[0])

    def test_nonfinite(self) -> None:
        for bad in (float("nan"), float("inf")):
            params, _ = _params(0, nonfinite=bad)
            ref, _ = _params(0, nonfinite=bad)
            norm = _step(params, clip_flat_grad_buffers=True)
            ref_norm = _step(ref)
            self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
            for p, q in zip(params, ref):
                self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))

    def test_sharded_params_keep_their_path(self) -> None:
        params, _ = _params(0)
        optimizer = _optimizer(params, clip_flat_grad_buffers=True)
        with mock.patch.object(clipping, "_split_flat_grads") as split:
            optimizer._sharded_params = {(mock.MagicMock(),): []}
            with mock.patch.object(
                GradientClippingOptimizer, "clip_grad_norm_", return_value=1.0
            ):
                optimizer.step()
        split.assert_not_called()

    def test_coef_in_grad_dtype_is_a_no_op_on_cpu(self) -> None:
        params, _ = _params(0)
        ref, _ = _params(0)
        norm = _step(params, clip_flat_grad_buffers=True, clip_coef_in_grad_dtype=True)
        ref_norm = _step(ref, clip_flat_grad_buffers=True)
        self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
        for p, q in zip(params, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))


class FlatSegmentsTest(unittest.TestCase):
    def test_matches_per_tensor(self) -> None:
        params, (_, _, c) = _params(0)
        hole = c[10:15].clone()
        originals = [_grad(p).clone() for p in params]
        log = _OpLog()
        with mock.patch.object(clipping, "_FLAT_GRAD_MIN_SEGMENT_NUMEL", 8), log:
            norm = _step(
                params, clip_flat_grad_buffers=True, clip_flat_grad_segments=True
            )
        ref, _ = _params(0)
        torch.testing.assert_close(norm, _step(ref), rtol=1e-6, atol=0)
        for p, want in zip(params, _clipped_with(originals, norm)):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(want)))
        self.assertTrue(torch.equal(c[10:15], hole))
        self.assertIn([10], log.numels("linalg_vector_norm"))
        self.assertIn([15], log.numels("linalg_vector_norm"))
        foreach_norms = log.numels("_foreach_norm")
        self.assertEqual(sorted(n for c_ in foreach_norms for n in c_), [4, 6])

    def test_default_threshold(self) -> None:
        n = 1 << 21
        d = torch.randn(2 * n)
        params = []
        # A run of n elements, a gap of one, a run of n - 1 elements.
        for g in (d[0:n], d[n + 1 : 2 * n], torch.randn(5)):
            p = torch.nn.Parameter(torch.zeros(g.shape))
            p.grad = g
            params.append(p)
        log = _OpLog()
        with log:
            _step(params, clip_flat_grad_buffers=True, clip_flat_grad_segments=True)
        self.assertIn([n], log.numels("linalg_vector_norm"))
        self.assertNotIn([n - 1], log.numels("linalg_vector_norm"))
        foreach = log.numels("_foreach_norm")
        self.assertEqual(sorted(x for c in foreach for x in c), [5, n - 1])


class RealDdpBucketsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        store = os.path.join(self._dir.name, "store")
        dist.init_process_group(
            "gloo", init_method=f"file://{store}", rank=0, world_size=1
        )

    def tearDown(self) -> None:
        dist.destroy_process_group()
        self._dir.cleanup()

    def _check(
        self,
        params: List[torch.nn.Parameter],
        originals: List[torch.Tensor],
        norm: torch.Tensor,
    ) -> None:
        # The CPU vector_norm of a whole bucket accumulates long runs
        # sequentially (about 1e-5 relative here); on GPU it is a tree.
        torch.testing.assert_close(
            norm, torch.nn.utils.get_total_norm(originals), rtol=3e-5, atol=0
        )
        for p, want in zip(params, _clipped_with(originals, norm)):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(want)))

    def test_tiled_buckets(self) -> None:
        torch.manual_seed(0)
        model = _ddp_model([64, 512, 512, 8], bucket_cap_mb=0.5)
        params = list(model.parameters())
        flat, rest = _split_flat_grads([_grad(p) for p in params])
        self.assertGreaterEqual(len(flat), 2)
        self.assertEqual(rest, [])
        originals = [_grad(p).clone() for p in params]
        norm = _step(params, clip_flat_grad_buffers=True)
        self._check(params, originals, norm)

    def test_segments_of_shared_buckets(self) -> None:
        torch.manual_seed(0)
        model = _ddp_model([64, 256, 256, 8])
        params = list(model.parameters())
        # Weights in one optimizer, biases in another, as with a separate
        # no-weight-decay group: neither tiles a bucket.
        for group in (params[0::2], params[1::2]):
            originals = [_grad(p).clone() for p in group]
            self.assertEqual(_split_flat_grads([_grad(p) for p in group])[0], [])
            with mock.patch.object(clipping, "_FLAT_GRAD_MIN_SEGMENT_NUMEL", 1000):
                norm = _step(
                    group, clip_flat_grad_buffers=True, clip_flat_grad_segments=True
                )
            self._check(group, originals, norm)
        segments, _ = _split_flat_grads([_grad(p) for p in params[0::2]], 1000)
        # Each weight is its own segment, between two biases.
        self.assertEqual(
            sorted(m[0].numel() for _, m in segments), [8 * 256, 64 * 256, 256 * 256]
        )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class FlatTotalNormDevicesGpuTest(unittest.TestCase):
    def test_flat_tensors_on_several_devices(self) -> None:
        gen = torch.Generator().manual_seed(0)
        flat = [
            torch.randn(100, generator=gen).cuda(),
            torch.randn(50, generator=gen),
            torch.randn(30, generator=gen).cuda(),
        ]
        rest = [torch.randn(7, generator=gen), torch.randn(9, generator=gen).cuda()]
        norm = clipping._flat_total_norm(flat, rest, 2.0)
        self.assertEqual(norm.device, flat[0].device)
        ref = torch.nn.utils.get_total_norm(flat + rest, 2.0)
        torch.testing.assert_close(norm, ref.to(norm.device), rtol=1e-6, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class CoefInGradDtypeGpuTest(unittest.TestCase):
    def _params(self, seed: int) -> List[torch.nn.Parameter]:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        buf = torch.randn(1000, generator=gen, device="cuda")
        grads = [
            buf[0:600],
            buf[600:1000],
            torch.randn(300, generator=gen, device="cuda").half(),
            torch.randn(7, 9, generator=gen, device="cuda").half(),
            torch.randn(50, generator=gen, device="cuda").bfloat16(),
        ]
        params = []
        for g in grads:
            p = torch.nn.Parameter(torch.zeros_like(g))
            p.grad = g
            params.append(p)
        return params

    def test_bitwise_equal_to_per_grad_multiply(self) -> None:
        params = self._params(0)
        ref = self._params(0)
        log = _OpLog()
        with log:
            norm = _step(
                params, clip_flat_grad_buffers=True, clip_coef_in_grad_dtype=True
            )
        ref_norm = _step(ref, clip_flat_grad_buffers=True)
        self.assertTrue(torch.equal(_bits(norm), _bits(ref_norm)))
        # max_gradient is 1.0, so the step really clips.
        self.assertGreater(float(norm), 1.0)
        for p, q in zip(params, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))
        # One multi-tensor multiply per half dtype, no per-grad multiply.
        self.assertIn([300, 63], log.numels("_foreach_mul_"))
        self.assertNotIn([300], log.numels("mul_"))

    def test_scalar_half_grad_keeps_float_coefficient(self) -> None:
        params = self._params(1)
        ref = self._params(1)
        for ps in (params, ref):
            p = torch.nn.Parameter(torch.zeros((), device="cuda", dtype=torch.half))
            p.grad = torch.tensor(3.0, device="cuda", dtype=torch.half)
            ps.append(p)
        _step(params, clip_flat_grad_buffers=True, clip_coef_in_grad_dtype=True)
        _step(ref, clip_flat_grad_buffers=True)
        for p, q in zip(params, ref):
            self.assertTrue(torch.equal(_bits(_grad(p)), _bits(_grad(q))))
