#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP32 weight gradient for DATA_PARALLEL + DENSE embedding tables.

A DENSE table keeps its weights in a ``DenseTableBatchedEmbeddingBagsCodegen.weights``
parameter, usually FP16, so autograd makes its gradient FP16 too. Under DATA_PARALLEL each
rank's local gradient is about ``1 / world_size`` of the global one, so small values round
to zero in FP16 before the cross-rank reduce and rarely seen rows stop training. A sharded
(FUSED) table computes the same gradient in FP32 inside FBGEMM.

A DATA_PARALLEL table whose fused params set ``FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD``
keeps its FP16 weights and forward, but ``BatchedDenseEmbeddingBag`` routes the lookup through
``DpFp32GradDenseLookup``, whose backward produces an FP32 gradient. The weight gradient of
a pooled lookup is a scatter-add of the output gradient and does not depend on the weight
values, so it reruns the FP32 dense lookup on a transient FP32 buffer and differentiates it.

DDP's reducer requires ``grad.dtype == param.dtype``, so a lookup holding such a table is
not wrapped in ``DistributedDataParallel``. ``register_dp_fp32_grad_allreduce`` reduces it
instead: divide by ``world_size``, then ``all_reduce(SUM)``, the order DDP's default hook uses.
"""

import logging
from typing import Any, List, Optional

import torch
import torch.distributed as dist

logger: logging.Logger = logging.getLogger(__name__)

# Besides the first call, log every Nth reduce() to show the reducer keeps running.
_REDUCE_LOG_INTERVAL: int = 1000


class DpFp32GradDenseLookup(torch.autograd.Function):
    """Pooled dense embedding lookup whose weight gradient is FP32.

    ``apply(weights, indices, offsets, per_sample_weights, emb_module,
    batch_size_per_feature_per_rank)``. ``emb_module`` is the
    ``DenseTableBatchedEmbeddingBagsCodegen`` that owns ``weights``.
    """

    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx: Any,
        weights: torch.Tensor,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        per_sample_weights: Optional[torch.Tensor],
        emb_module: Any,
        batch_size_per_feature_per_rank: Optional[List[List[int]]],
    ) -> torch.Tensor:
        if per_sample_weights is not None and per_sample_weights.requires_grad:
            raise ValueError(
                "FP32 DP gradients do not support per-sample weights that require grad "
                "(position-weighted tables)."
            )
        vbe = emb_module._generate_vbe_metadata(
            offsets, batch_size_per_feature_per_rank
        )
        # Same input preparation as DenseTableBatchedEmbeddingBagsCodegen.forward.
        offsets = offsets.to(dtype=indices.dtype)
        psw = per_sample_weights.float() if per_sample_weights is not None else None
        ctx.emb_module = emb_module
        ctx.vbe = vbe
        ctx.save_for_backward(indices, offsets, psw)
        with torch.no_grad():
            return _dense_lookup(weights, emb_module, indices, offsets, psw, vbe)

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[Optional[torch.Tensor], None, None, None, None, None]:
        indices, offsets, psw = ctx.saved_tensors
        emb_module = ctx.emb_module
        scratch = torch.zeros_like(emb_module.weights, dtype=torch.float32)
        scratch.requires_grad_(True)
        with torch.enable_grad():
            out = _dense_lookup(scratch, emb_module, indices, offsets, psw, ctx.vbe)
        (grad,) = torch.autograd.grad(out, scratch, grad_outputs=grad_out)
        return grad, None, None, None, None, None


def _dense_lookup(
    dev_weights: torch.Tensor,
    emb_module: Any,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    per_sample_weights: Optional[torch.Tensor],
    vbe: Any,
) -> torch.Tensor:
    """The FBGEMM dense lookup with the arguments of
    ``DenseTableBatchedEmbeddingBagsCodegen.forward``, on the given weights."""
    return torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
        dev_weights=dev_weights,
        weights_offsets=emb_module.weights_offsets,
        D_offsets=emb_module.D_offsets,
        total_D=emb_module.total_D,
        max_D=emb_module.max_D,
        hash_size_cumsum=emb_module.hash_size_cumsum,
        total_hash_size_bits=emb_module.total_hash_size_bits,
        indices=indices,
        offsets=offsets,
        pooling_mode=emb_module.pooling_mode,
        indice_weights=per_sample_weights,
        feature_requires_grad=None,
        output_dtype=emb_module.output_dtype,
        B_offsets=vbe.B_offsets,
        vbe_output_offsets_feature_rank=vbe.output_offsets_feature_rank,
        vbe_B_offsets_rank_per_feature=vbe.B_offsets_rank_per_feature,
        max_B=vbe.max_B,
        max_B_feature_rank=vbe.max_B_feature_rank,
        vbe_output_size=vbe.output_size,
    )


def lookup_uses_dp_fp32_grad(lookup: torch.nn.Module) -> bool:
    """Whether a DATA_PARALLEL lookup holds a dense kernel with FP32 gradients."""
    # Duck-typed: the kernel module imports this one.
    return any(getattr(m, "_dp_fp32_grad", False) for m in lookup.modules())


class _BackwardReducer:
    """Reduces a module's parameter gradients once per backward, in a fixed order.

    Per-parameter grad hooks fire in an order that can differ across ranks, so they only
    record which parameters got a gradient. One end-of-backward callback then reduces every
    parameter in ``params`` order, which is the same on every rank.
    """

    def __init__(
        self,
        params: List[torch.Tensor],
        process_group: dist.ProcessGroup,
        world_size: int,
    ) -> None:
        self._params = params
        self._process_group = process_group
        self._world_size = world_size
        self._index: dict[int, int] = {id(p): i for i, p in enumerate(params)}
        self._received_gradient: List[bool] = [False] * len(params)
        self._queued: bool = False
        self._logged_first_backward: bool = False
        self._num_reduces: int = 0

    def on_backward_start(self, _module: torch.nn.Module, _grad_output: Any) -> None:
        if not self._logged_first_backward:
            self._logged_first_backward = True
            if dist.get_rank() == 0:
                logger.info(
                    "FP32 DP gradient backward pre-hook fired for the first time: "
                    "reduce() over %d params is queued for the end of this backward",
                    len(self._params),
                )
        if not self._queued:
            self._received_gradient = [False] * len(self._params)
        self._queue()

    def mark_gradient_received(self, param: torch.Tensor) -> None:
        idx = self._index.get(id(param))
        if idx is not None:
            self._received_gradient[idx] = True

    def _queue(self) -> None:
        if not self._queued:
            self._queued = True
            torch.autograd.Variable._execution_engine.queue_callback(self.reduce)

    def reduce(self) -> None:
        self._queued = False
        self._num_reduces += 1
        if (
            self._num_reduces == 1 or self._num_reduces % _REDUCE_LOG_INTERVAL == 0
        ) and dist.get_rank() == 0:
            logger.info(
                "FP32 DP gradient reduce() ran at the end of backward (call #%d): "
                "%d of %d params had received a gradient",
                self._num_reduces,
                sum(self._received_gradient),
                len(self._params),
            )
        for p, received in zip(self._params, self._received_gradient):
            if not received:
                # No gradient on this rank this step (or a stale one): contribute zeros so
                # the mean still divides by world_size, as DDP does.
                p.grad = torch.zeros_like(p, dtype=_grad_dtype(p))
            grad = p.grad
            assert grad is not None
            grad.div_(self._world_size)
            dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=self._process_group)


def _grad_dtype(param: torch.Tensor) -> torch.dtype:
    return getattr(param, "grad_dtype", None) or param.dtype


def register_dp_fp32_grad_allreduce(
    module: torch.nn.Module,
    process_group: Optional[dist.ProcessGroup],
) -> None:
    """Average ``module``'s parameter gradients across ``process_group`` after each
    backward, in place of ``DistributedDataParallel``.

    Each gradient is reduced in its own dtype: FP32 for FP16 tables with
    ``FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD``, the weight dtype for other dense tables
    in the same lookup (what DDP would do for them). The reduce is triggered when the module's output takes part
    in backward, so, as with DDP, every rank must run the module each step and use its output.

    The hooks stay registered on ``module`` and its parameters for their lifetime.
    """
    if process_group is None:
        return
    world_size = dist.get_world_size(process_group)
    if world_size != dist.get_world_size():
        raise ValueError(
            "FP32 DP gradients need the DATA_PARALLEL process group to span every rank "
            f"(group size {world_size}, world size {dist.get_world_size()}); a smaller "
            "group, e.g. under 2D sparse parallelism, would leave replicas out of sync."
        )
    params: List[torch.Tensor] = [p for p in module.parameters() if p.requires_grad]
    if world_size <= 1 or not params:
        return
    reducer = _BackwardReducer(params, process_group, world_size)
    module.register_full_backward_pre_hook(reducer.on_backward_start)
    for p in params:
        p.register_post_accumulate_grad_hook(reducer.mark_gradient_received)
