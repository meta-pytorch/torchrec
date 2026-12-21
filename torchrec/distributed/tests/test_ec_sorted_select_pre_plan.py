#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import types
import unittest
from contextlib import ExitStack
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import torch

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("sorted_index_select needs Triton")

from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
    ShardedEmbeddingCollection,
)
from torchrec.distributed.types import Awaitable
from torchrec.modules import sorted_index_select as sis
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def _device() -> torch.device:
    """CPU under TRITON_INTERPRET=1 (the CPU target runs the Triton kernels in the
    interpreter), else CUDA (the GPU target)."""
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


class SortedSelectPrePlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device: torch.device = _device()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.skipTest("needs CUDA, or TRITON_INTERPRET=1 to run on CPU")
        if self.device.type == "cpu":
            # The interpreter runs the kernels on CPU tensors, which the row-direct
            # backward otherwise sends to native index_add_ without a plan.
            on_gpu = patch.object(sis, "_on_gpu", return_value=True)
            on_gpu.start()
            self.addCleanup(on_gpu.stop)

    def _run(
        self,
        pre_plan: bool,
        row_direct: bool = True,
        requires_grad: bool = True,
        side_stream: bool = False,
        low_duplication: bool = False,
        use_gather_select: bool = False,
        use_gather_select_per_sharding: Optional[Dict[str, bool]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], EmbeddingCollectionContext]:
        dev = self.device
        g = torch.Generator().manual_seed(0)
        # 600 ids over 4 unique values: high duplication, so the expansion sorts,
        # and one id spans two 512-entry chunks (two fp32 atomic adds into zero,
        # which commute).
        ids = torch.randint(0, 4, (600,), generator=g)
        ids[:520] = 2
        if low_duplication:
            # 600 ids over 400 unique values: at most twice the rows, where
            # construct_jagged_tensors gathers when use_gather_select is set.
            ids = torch.arange(600) % 400
        unique, reverse = torch.unique(ids, return_inverse=True)
        n, width = unique.numel(), 8
        rows = torch.randn(n, width, generator=g).to(torch.bfloat16).to(dev)
        rows.requires_grad_(requires_grad)
        ids, unique, reverse = ids.to(dev), unique.to(dev), reverse.to(dev)
        original = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b"], values=ids, lengths=torch.tensor([300, 300], device=dev)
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
        module = _FakeShardedEC(
            _lookups=[lambda _: rows],
            _output_dists=[lambda *_: _TensorWait(rows)],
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
            _use_gather_select=use_gather_select,
            _use_gather_select_per_sharding=use_gather_select_per_sharding,
            _use_sorted_select=True,
            _use_lean_gather_backward=False,
            _sorted_select_direct_rows=False,
            _sorted_select_batch_segment_rows=False,
            _use_packed_jagged_tensor=False,
            _use_index_dedup=True,
            _use_row_direct_sorted_backward=row_direct,
            # Without the plan, the backward builds its own (the reference).
            **({} if pre_plan else {"_seg_pre_plan_wanted": lambda: False}),
            _use_seq_unbucketize_compose=False,
        )
        stream = torch.cuda.Stream() if side_stream else None
        if stream is not None:
            # The forward runs on a side stream and the wait (and the backward)
            # on the current one, which then has to wait for the build event.
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            awaitable = ShardedEmbeddingCollection.compute_and_output_dist(
                # pyrefly: ignore[bad-argument-type]
                module,
                ctx,
                # pyrefly: ignore[bad-argument-type]
                [dedup],
            )
        result = awaitable.wait()
        values = torch.cat([result[k].values() for k in ["a", "b"]])
        self.assertTrue(torch.equal(values, rows.detach().index_select(0, reverse)))
        if not requires_grad:
            return values, None, ctx
        upstream = torch.randn(values.shape, generator=g).to(values.dtype).to(dev)
        (grad,) = torch.autograd.grad(values, rows, upstream)
        return values, grad, ctx

    def test_plan_built_in_forward_and_gradient_unchanged(self) -> None:
        with patch.object(
            sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
        ) as build:
            _, grad_off, ctx_off = self._run(pre_plan=False)
            self.assertEqual(ctx_off.seg_plans, [])
            self.assertEqual(build.call_count, 1)  # in the backward
            _, grad_on, ctx_on = self._run(pre_plan=True)
            self.assertEqual(build.call_count, 2)  # in the forward only
        self.assertEqual(len(ctx_on.seg_plans), 1)
        self.assertIsNone(ctx_on.seg_plans[0])  # handed to the expansion
        assert grad_off is not None and grad_on is not None
        self.assertTrue(torch.equal(grad_on, grad_off))

    def test_plan_inputs_keep_no_lookup_outputs(self) -> None:
        # Until the plans are built, only whether each lookup output needs a
        # gradient and its width are kept, not the lookup outputs.
        seen = []
        build_seg_plans = ShardedEmbeddingCollection._build_seg_plans

        def recording(
            module: ShardedEmbeddingCollection,
            ctx: EmbeddingCollectionContext,
            seg_plan_inputs: List[Optional[Tuple[bool, int]]],
        ) -> List[Optional[sis.SortedSegPlan]]:
            seen.append(list(seg_plan_inputs))
            return build_seg_plans(module, ctx, seg_plan_inputs)

        with patch.object(ShardedEmbeddingCollection, "_build_seg_plans", recording):
            self._run(pre_plan=True)
        self.assertEqual(seen, [[(True, 8)]])

    def test_plan_built_on_another_stream(self) -> None:
        if self.device.type != "cuda":
            self.skipTest("CUDA streams")
        _, grad_off, _ = self._run(pre_plan=False)
        with patch.object(
            sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
        ) as build:
            _, grad_on, ctx = self._run(pre_plan=True, side_stream=True)
        self.assertEqual(build.call_count, 1)  # the backward used the plan
        self.assertEqual(ctx.seg_plans, [None])
        assert grad_off is not None and grad_on is not None
        self.assertTrue(torch.equal(grad_on, grad_off))

    def test_needs_row_direct_backward(self) -> None:
        _, _, ctx = self._run(pre_plan=True, row_direct=False)
        self.assertEqual(ctx.seg_plans, [])

    def test_no_plan_under_graph_capture(self) -> None:
        with ExitStack() as stack:
            if torch.cuda.is_available():
                torch.cuda.init()
            else:
                stack.enter_context(
                    patch.object(torch.cuda, "is_initialized", return_value=True)
                )
            stack.enter_context(
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                )
            )
            build = stack.enter_context(patch.object(sis, "build_sorted_plan"))
            _, _, ctx = self._run(pre_plan=True)
        self.assertEqual(ctx.seg_plans, [])
        self.assertEqual(build.call_count, 0)

    def test_no_plan_without_gradient(self) -> None:
        with patch.object(sis, "build_sorted_plan") as build:
            self._run(pre_plan=True, requires_grad=False)
            with torch.no_grad():
                self._run(pre_plan=True, requires_grad=False)
        self.assertEqual(build.call_count, 0)

    def test_no_plan_where_the_expansion_gathers(self) -> None:
        for gather, per_sharding in ((True, None), (False, {"row_wise": True})):
            with patch.object(sis, "build_sorted_plan") as build:
                _, _, ctx = self._run(
                    pre_plan=True,
                    low_duplication=True,
                    use_gather_select=gather,
                    use_gather_select_per_sharding=per_sharding,
                )
            self.assertEqual(build.call_count, 0)
            self.assertEqual(ctx.seg_plans, [None])

    def test_plan_where_the_expansion_sorts_despite_gather_select(self) -> None:
        # 600 ids over 4 rows is more than twice the rows: the expansion sorts.
        with patch.object(
            sis, "_build_row_direct_plan", wraps=sis._build_row_direct_plan
        ) as build:
            self._run(pre_plan=True, use_gather_select=True)
        self.assertEqual(build.call_count, 1)  # in the forward only
