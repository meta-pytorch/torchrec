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
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import torch

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("sorted_index_select needs Triton")

from torchrec.distributed import dist_data
from torchrec.distributed.dist_data import SequenceEmbeddingsAwaitable
from torchrec.distributed.embedding import (
    _ComposedReverseIndices,
    EmbeddingCollectionAwaitable,
    EmbeddingCollectionContext,
    ShardedEmbeddingCollection,
)
from torchrec.distributed.sharding.rw_sequence_sharding import RwSequenceEmbeddingDist
from torchrec.distributed.types import Awaitable
from torchrec.modules import sorted_index_select as sis, utils
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def _device() -> torch.device:
    """CPU under TRITON_INTERPRET=1 (the CPU target runs the sorted-select Triton
    kernels in the interpreter), else CUDA (the GPU target)."""
    return torch.device("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda")


class _FakeShardedEC(types.SimpleNamespace):
    """Stand-in for a ShardedEmbeddingCollection: the attributes it sets are the
    sharded collection's state, its missing methods are ShardedEmbeddingCollection's
    bound to it, so compute_and_output_dist runs its real helpers."""

    def __getattr__(self, name: str) -> object:
        attr = getattr(ShardedEmbeddingCollection, name)
        return types.MethodType(attr, self) if callable(attr) else attr


class _TensorWait(Awaitable[torch.Tensor]):
    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self.value = value

    def _wait_impl(self) -> torch.Tensor:
        return self.value


class _RwDist(RwSequenceEmbeddingDist):
    """A row-wise sequence output dist that returns ``output``."""

    def __init__(self, output: Awaitable[torch.Tensor]) -> None:
        torch.nn.Module.__init__(self)
        self.output = output

    # pyrefly: ignore[bad-override]
    def forward(self, *args: object) -> Awaitable[torch.Tensor]:
        return self.output


def _wrap_callback(w: SequenceEmbeddingsAwaitable) -> None:
    """Replaces the only callback with a wrapper of it, as a caller adding
    per-row processing would."""
    unbucketize = w.callbacks[0]
    w.callbacks[0] = lambda t: unbucketize(t)


class SequenceEmbeddingsAwaitableComposeHooksTest(unittest.TestCase):
    def test_default_wait_unbucketizes(self) -> None:
        rows = torch.arange(12.0).view(3, 4)
        permute = torch.tensor([2, 0, 1])
        w = SequenceEmbeddingsAwaitable(_TensorWait(rows.view(-1)), permute, 4)
        self.assertIs(w.unbucketize_permute_for_compose(), permute)
        self.assertTrue(torch.equal(w.wait(), rows.index_select(0, permute)))

    def test_unbucketize_skipped_only_inside_the_context(self) -> None:
        rows = torch.arange(12.0).view(3, 4)
        permute = torch.tensor([2, 0, 1])
        w = SequenceEmbeddingsAwaitable(_TensorWait(rows.view(-1)), permute, 4)
        with w.unbucketize_skipped():
            self.assertTrue(torch.equal(w.wait(), rows))
        self.assertTrue(torch.equal(w.wait(), rows.index_select(0, permute)))

    def test_no_permute_to_compose(self) -> None:
        rows = torch.arange(12.0).view(3, 4)
        permute = torch.tensor([2, 0, 1])
        cases = {
            "no permute": SequenceEmbeddingsAwaitable(_TensorWait(rows), None, 4),
            "other callback": SequenceEmbeddingsAwaitable(
                _TensorWait(rows), permute, 4
            ),
        }
        cases["other callback"].callbacks.append(lambda t: t)
        cases["wrapped callback"] = SequenceEmbeddingsAwaitable(
            _TensorWait(rows), permute, 4
        )
        _wrap_callback(cases["wrapped callback"])
        with mock.patch.object(
            dist_data, "fold_row_permute_into_seq_decode", return_value=True
        ):
            cases["folded into decode"] = SequenceEmbeddingsAwaitable(
                _TensorWait(rows), permute, 4
            )
        for name, w in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(w.unbucketize_permute_for_compose())


class PackagedImportTest(unittest.TestCase):
    def test_loads_with_an_older_streamable(self) -> None:
        # torch.package models can carry a torchrec/streamable.py from before
        # _cuda_stream; the module must still load next to it.
        spec = importlib.util.find_spec("torchrec.distributed.embedding")
        assert spec is not None and spec.loader is not None
        old = types.ModuleType("torchrec.streamable")
        with mock.patch.dict(sys.modules, {"torchrec.streamable": old}):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))


class SeqUnbucketizeComposeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device: torch.device = _device()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.skipTest("needs CUDA, or TRITON_INTERPRET=1 to run on CPU")
        if self.device.type == "cpu":
            # The interpreter runs the kernels on CPU tensors, which the row-direct
            # backward otherwise sends to native index_add_ without a plan.
            on_gpu = mock.patch.object(sis, "_on_gpu", return_value=True)
            on_gpu.start()
            self.addCleanup(on_gpu.stop)

    def _run(
        self,
        compose: bool,
        dtype: torch.dtype = torch.float32,
        num_ids: int = 600,
        permute_values: Optional[List[int]] = None,
        training: bool = True,
        sorted_select: bool = False,
        row_direct: bool = False,
        per_sharding_gather: bool = False,
        extra_callback: bool = False,
        rw_dist: bool = True,
        side_stream: bool = False,
        drop_ready_event: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        dev = self.device
        g = torch.Generator().manual_seed(0)
        ids = torch.randint(0, 5, (num_ids,), generator=g)
        unique, reverse = torch.unique(ids, return_inverse=True)
        n, width = unique.numel(), 8
        permute = (
            torch.randperm(n, generator=g)
            if permute_values is None
            else torch.tensor(permute_values, dtype=torch.int64)
        ).to(dev)
        # Small integers: every summation order is exact, so compose on and off
        # agree bitwise for any permute, also with GPU atomics.
        rows = torch.randint(-4, 5, (n, width), generator=g).to(dtype).to(dev)
        rows.requires_grad_()
        ids, unique, reverse = ids.to(dev), unique.to(dev), reverse.to(dev)
        half = num_ids // 2
        original = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b"],
            values=ids,
            lengths=torch.tensor([half, num_ids - half], device=dev),
        )
        dedup = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b"], values=unique, lengths=torch.tensor([n, 0], device=dev)
        )
        ctx = EmbeddingCollectionContext()
        ctx.input_features = [original]
        ctx.reverse_indices = [reverse]
        # pyrefly: ignore[bad-assignment]
        ctx.sharding_contexts = [
            types.SimpleNamespace(features_before_input_dist=dedup)
        ]
        output_wait = SequenceEmbeddingsAwaitable(
            tensor_awaitable=_TensorWait(rows),
            unbucketize_permute_tensor=permute,
            embedding_dim=width,
        )
        if extra_callback:
            output_wait.callbacks.append(lambda t: t)
        module = _FakeShardedEC(
            _lookups=[lambda _: rows],
            _output_dists=[_RwDist(output_wait) if rw_dist else lambda *_: output_wait],
            _sharding_type_to_sharding={"row_wise": None},
            _sharding_types=["row_wise"],
            _dp_index=None,
            _module_fqn=None,
            _embedding_dim_for_sharding_type=lambda _: width,
            post_lookup_tracker_fn=None,
            post_odist_tracker_fn=None,
            _embedding_names_per_sharding=[["a", "b"]],
            _need_indices=False,
            _features_to_permute_indices={},
            _use_gather_select=False,
            _use_gather_select_per_sharding=(
                {"row_wise": True} if per_sharding_gather else None
            ),
            _use_sorted_select=sorted_select,
            _use_lean_gather_backward=False,
            _sorted_select_direct_rows=False,
            _sorted_select_batch_segment_rows=False,
            _use_packed_jagged_tensor=False,
            _use_index_dedup=True,
            _use_row_direct_sorted_backward=row_direct,
            _use_seq_unbucketize_compose=compose,
            training=training,
        )
        with mock.patch(
            "torchrec.distributed.embedding.construct_jagged_tensors",
            wraps=utils.construct_jagged_tensors,
        ) as construct:
            if side_stream:
                # The forward runs on a side stream and the wait on the current
                # one, which then has to wait for the build event.
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    awaitable = ShardedEmbeddingCollection.compute_and_output_dist(
                        # pyrefly: ignore[bad-argument-type]
                        module,
                        ctx,
                        # pyrefly: ignore[bad-argument-type]
                        [dedup],
                    )
            else:
                awaitable = ShardedEmbeddingCollection.compute_and_output_dist(
                    # pyrefly: ignore[bad-argument-type]
                    module,
                    ctx,
                    # pyrefly: ignore[bad-argument-type]
                    [dedup],
                )
            composed = bool(
                ctx.composed_reverse_indices
                and ctx.composed_reverse_indices[0] is not None
            )
            planned = bool(ctx.seg_plans and ctx.seg_plans[0] is not None)
            if drop_ready_event:
                entry = ctx.composed_reverse_indices[0]
                assert entry is not None
                entry.ready = None
            result = awaitable.wait()
        values = torch.cat([result[k].values() for k in ["a", "b"]])
        upstream = torch.randint(-4, 5, values.shape, generator=g).to(dtype).to(dev)
        (grad,) = torch.autograd.grad(values, rows, upstream)

        reference_rows = rows.detach().clone().requires_grad_()
        expected = reference_rows.index_select(0, permute).index_select(0, reverse)
        (expected_grad,) = torch.autograd.grad(expected, reference_rows, upstream)
        self.assertTrue(torch.equal(values, expected))
        self.assertTrue(torch.equal(grad, expected_grad))
        # A later wait unbucketizes again, also after a composed wait.
        self.assertTrue(
            torch.equal(output_wait.wait(), rows.detach().index_select(0, permute))
        )
        info = {
            "composed": composed,
            "planned": planned,
            "use_gather_select": construct.call_args.kwargs["use_gather_select"],
            # The expansion got the composed indices, and the wait skipped the
            # unbucketize permute.
            "skipped_unbucketize": (
                construct.call_args.kwargs["reverse_indices"] is not reverse
            ),
        }
        return values.detach(), grad, info

    def test_compose_matches_unbucketize_path(self) -> None:
        for dtype in [torch.float32, torch.bfloat16]:
            for sorted_select in [False, True]:
                with self.subTest(dtype=dtype, sorted_select=sorted_select):
                    off = self._run(False, dtype=dtype, sorted_select=sorted_select)
                    on = self._run(True, dtype=dtype, sorted_select=sorted_select)
                    self.assertFalse(off[2]["composed"])
                    self.assertTrue(on[2]["composed"])
                    self.assertTrue(on[2]["skipped_unbucketize"])
                    self.assertTrue(torch.equal(on[0], off[0]))
                    self.assertTrue(torch.equal(on[1], off[1]))

    def test_compose_with_row_direct_backward(self) -> None:
        off = self._run(False, dtype=torch.bfloat16, sorted_select=True)
        with mock.patch.object(
            sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
        ) as build:
            on = self._run(
                True,
                dtype=torch.bfloat16,
                sorted_select=True,
                row_direct=True,
            )
        self.assertTrue(on[2]["composed"])
        self.assertTrue(on[2]["planned"])
        # Built once, in the forward, from the composed indices: the backward
        # used the plan.
        self.assertEqual(build.call_count, 1)
        self.assertTrue(torch.equal(on[1], off[1]))

    def test_fallback_at_the_wait_ignores_the_composed_plan(self) -> None:
        # The forward composed the indices and built the plan from them; the
        # wait then takes the unbucketize path with the original indices. The
        # backward must not use that plan.
        with (
            mock.patch.object(
                EmbeddingCollectionAwaitable, "_take_composed", return_value=None
            ),
            mock.patch.object(
                sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
            ) as build,
        ):
            _, _, info = self._run(
                True, dtype=torch.bfloat16, sorted_select=True, row_direct=True
            )
        self.assertTrue(info["composed"])
        self.assertTrue(info["planned"])
        self.assertFalse(info["skipped_unbucketize"])
        # Once in the forward, from the composed indices, and once in the
        # backward, from the original ones.
        self.assertEqual(build.call_count, 2)

    def test_not_composed(self) -> None:
        cases: Dict[str, Dict[str, Any]] = {
            "eval": {"training": False},
            "extra callback": {"extra_callback": True},
            # Only the row-wise dist's permute is known to be a bijection.
            "other output dist": {"rw_dist": False},
        }
        for name, kwargs in cases.items():
            with self.subTest(case=name):
                _, _, info = self._run(True, **kwargs)
                self.assertFalse(info["composed"])

    def test_empty(self) -> None:
        values, grad, _ = self._run(True, num_ids=0, permute_values=[])
        self.assertEqual(values.shape, (0, 8))
        self.assertEqual(grad.shape, (0, 8))

    def test_per_sharding_gather_flag_is_kept(self) -> None:
        _, _, info = self._run(True, per_sharding_gather=True)
        self.assertTrue(info["composed"])
        self.assertTrue(info["use_gather_select"])

    def test_wait_on_another_stream(self) -> None:
        if self.device.type != "cuda":
            self.skipTest("CUDA streams")
        for sorted_select in [False, True]:
            with self.subTest(sorted_select=sorted_select):
                # The wait stream waits for the build event and composes.
                _, _, info = self._run(
                    True,
                    sorted_select=sorted_select,
                    row_direct=sorted_select,
                    side_stream=True,
                )
                self.assertTrue(info["composed"])
                self.assertTrue(info["skipped_unbucketize"])
                # Without the event it may not read the indices: unbucketize path.
                _, _, info = self._run(
                    True,
                    sorted_select=sorted_select,
                    side_stream=True,
                    drop_ready_event=True,
                )
                self.assertTrue(info["composed"])
                self.assertFalse(info["skipped_unbucketize"])

    def test_wait_on_other_awaitable_takes_unbucketize_path(self) -> None:
        ctx = EmbeddingCollectionContext()
        w = SequenceEmbeddingsAwaitable(
            _TensorWait(torch.zeros(3, 4)), torch.tensor([2, 0, 1]), 4
        )
        other = SequenceEmbeddingsAwaitable(
            _TensorWait(torch.zeros(3, 4)), torch.tensor([2, 0, 1]), 4
        )
        ctx.composed_reverse_indices = [
            _ComposedReverseIndices(torch.tensor([0, 1, 2]), other)
        ]
        awaitable = EmbeddingCollectionAwaitable(
            awaitables_per_sharding=[w],
            features_per_sharding=[mock.MagicMock()],
            embedding_names_per_sharding=[[]],
            ctx=ctx,
        )
        self.assertIsNone(awaitable._take_composed(0, w))
        self.assertEqual(ctx.composed_reverse_indices, [None])

    def test_wait_with_a_wrapped_callback_takes_unbucketize_path(self) -> None:
        ctx = EmbeddingCollectionContext()
        w = SequenceEmbeddingsAwaitable(
            _TensorWait(torch.zeros(3, 4)), torch.tensor([2, 0, 1]), 4
        )
        ctx.composed_reverse_indices = [
            _ComposedReverseIndices(torch.tensor([0, 1, 2]), w)
        ]
        # Wrapped after the composed indices were built.
        _wrap_callback(w)
        awaitable = EmbeddingCollectionAwaitable(
            awaitables_per_sharding=[w],
            features_per_sharding=[mock.MagicMock()],
            embedding_names_per_sharding=[[]],
            ctx=ctx,
        )
        self.assertIsNone(awaitable._take_composed(0, w))
        self.assertEqual(ctx.composed_reverse_indices, [None])
