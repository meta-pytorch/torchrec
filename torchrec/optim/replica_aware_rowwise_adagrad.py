#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row-wise Adagrad that aggregates gradients across parameter replicas."""

from enum import Enum
from typing import Any, cast, Iterable, Mapping

import torch
import torch.distributed as dist
from torch import nn, Tensor
from torchrec.optim.keyed import KeyedOptimizerWrapper, OptimizerWrapper
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

# Weight dtypes the replica RowWise Adagrad update has been validated with.
_SUPPORTED_TBE_WEIGHT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.float32, torch.float16}
)


class ReplicaGradientReduction(str, Enum):
    """How replica gradients are combined before optimizer processing."""

    SUM = "sum"
    MEAN = "mean"


class ReplicaAwareRowWiseAdagrad(RowWiseAdagrad):
    """Synchronize replica gradients before applying row-wise Adagrad.

    This preserves the optimizer ordering of a single authoritative embedding
    shard: gradients are combined first, then squared into one accumulator and
    applied to one logical weight. Sparse embedding gradients are densified and
    summed with one all-reduce over the full parameter shape. Parameters must be
    two-dimensional embedding tables, such as FBGEMM TBE with ``OptimType.NONE``.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        process_group: dist.ProcessGroup,
        gradient_reduction: ReplicaGradientReduction | str = (
            ReplicaGradientReduction.SUM
        ),
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
        *,
        maximize: bool = False,
    ) -> None:
        if weight_decay != 0:
            # The dense update would decay rows that no replica touched, while
            # the fused row-wise Adagrad decays only the touched rows.
            raise ValueError("ReplicaAwareRowWiseAdagrad supports weight_decay=0 only")
        super().__init__(
            params,
            lr=lr,
            lr_decay=lr_decay,
            weight_decay=weight_decay,
            initial_accumulator_value=initial_accumulator_value,
            eps=eps,
            maximize=maximize,
        )
        self.process_group = process_group
        self.gradient_reduction = ReplicaGradientReduction(gradient_reduction)

    @torch.no_grad()
    def step(self, closure=None) -> Tensor:
        with torch.profiler.record_function("## 2d_dense_gradient_all_reduce ##"):
            for group in self.param_groups:
                for param in group["params"]:
                    if param.dim() != 2:
                        raise RuntimeError(
                            "ReplicaAwareRowWiseAdagrad requires two-dimensional "
                            "embedding parameters"
                        )
                    param.grad = _all_reduce_gradient(
                        param,
                        param.grad,
                        self.process_group,
                        self.gradient_reduction,
                    )
        return super().step(closure)


def _all_reduce_gradient(
    param: Tensor,
    grad: Tensor | None,
    process_group: dist.ProcessGroup,
    reduction: ReplicaGradientReduction,
    dtype: torch.dtype | None = None,
) -> Tensor | None:
    """Return the replica-reduced dense gradient, in ``dtype`` when given."""
    world_size = dist.get_world_size(process_group)
    if grad is None:
        if world_size == 1:
            return None
        dense_grad = torch.zeros_like(param, dtype=dtype)
    elif grad.is_sparse:
        if grad.sparse_dim() != 1:
            raise RuntimeError(
                "ReplicaAwareRowWiseAdagrad requires one-dimensional COO indices"
            )
        dense_grad = grad.to_dense()
    elif grad.layout == torch.strided:
        dense_grad = grad
    else:
        raise RuntimeError(
            "ReplicaAwareRowWiseAdagrad requires strided or sparse COO gradients"
        )
    if dense_grad.shape != param.shape:
        raise RuntimeError(
            "ReplicaAwareRowWiseAdagrad requires gradients matching the parameter shape"
        )
    if dtype is not None:
        dense_grad = dense_grad.to(dtype)

    if world_size > 1:
        dist.all_reduce(dense_grad, op=dist.ReduceOp.SUM, group=process_group)
    if reduction is ReplicaGradientReduction.MEAN:
        dense_grad.div_(world_size)
    return dense_grad


class ReplicaAwareTBEOptimizer(OptimizerWrapper):
    """Adapt one flat FBGEMM TBE gradient to table-shaped RowWise Adagrad.

    ``OptimType.NONE`` exposes a sparse gradient on the TBE's flat physical
    weight buffer. This optimizer densifies and all-reduces that buffer once,
    then gives each table view its corresponding dense gradient before applying
    ordinary RowWise Adagrad. The table tensors must share storage with
    ``flat_weight``; updates therefore write directly into the TBE weights.
    Gradients are reduced in FP32 and the accumulators are FP32, as in FBGEMM's
    fused optimizers; TBE weights must be FP32 or FP16.
    """

    def __init__(
        self,
        params: Mapping[str, Tensor],
        gradient_offsets: Mapping[str, int],
        flat_weight: Tensor,
        process_group: dist.ProcessGroup,
        gradient_reduction: ReplicaGradientReduction | str = (
            ReplicaGradientReduction.SUM
        ),
        lr: float = 1e-2,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        initial_accumulator_value: float = 0.0,
        eps: float = 1e-10,
        *,
        maximize: bool = False,
    ) -> None:
        if flat_weight.dtype not in _SUPPORTED_TBE_WEIGHT_DTYPES:
            raise ValueError(
                "replica gradient sync supports only FP32 and FP16 TBE weights, "
                f"got {flat_weight.dtype} for tables {sorted(params)}"
            )
        if set(params) != set(gradient_offsets):
            raise ValueError("TBE parameters and gradient offsets must have equal keys")
        for name, param in params.items():
            # Half-precision tables receive FP32 gradients.
            param.grad_dtype = None
            if param.dim() != 2 or not param.is_contiguous():
                raise ValueError(
                    f"TBE parameter '{name}' must be a contiguous 2-D table"
                )
            if flat_weight.dim() == 2 and param.shape[1] != flat_weight.shape[1]:
                # Tables are sliced from the flat gradient by element offset,
                # which requires rows as wide as the flat weight's rows.
                raise ValueError(
                    f"TBE parameter '{name}' has dim {param.shape[1]}, but the "
                    f"flat TBE weight has rows of width {flat_weight.shape[1]}"
                )
            offset = gradient_offsets[name]
            if offset < 0 or offset + param.numel() > flat_weight.numel():
                raise ValueError(
                    f"TBE parameter '{name}' has an invalid gradient slice"
                )

        optimizer = KeyedOptimizerWrapper(
            params,
            lambda tensors: RowWiseAdagrad(
                cast(Iterable[nn.Parameter], tensors),
                lr=lr,
                lr_decay=lr_decay,
                weight_decay=weight_decay,
                initial_accumulator_value=initial_accumulator_value,
                eps=eps,
                maximize=maximize,
            ),
        )
        super().__init__(optimizer)
        # Like FBGEMM's fused optimizers, keep the accumulators in FP32 for
        # half-precision tables: FP16 squared gradients underflow.
        for param in self.params.values():
            self.state[param]["sum"] = self.state[param]["sum"].float()
        self._gradient_offsets = dict(gradient_offsets)
        self._flat_weight = flat_weight
        self._process_group = process_group
        self._gradient_reduction = ReplicaGradientReduction(gradient_reduction)

    def zero_grad(self, set_to_none: bool = False) -> None:
        self._flat_weight.grad = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        with torch.profiler.record_function("## 2d_tbe_gradient_all_reduce ##"):
            dense_grad = _all_reduce_gradient(
                self._flat_weight,
                self._flat_weight.grad,
                self._process_group,
                self._gradient_reduction,
                dtype=torch.float32,
            )
        if dense_grad is None:
            return
        # OptimType.NONE reshapes the flat buffer to (-1, max_D); offsets are flat.
        dense_grad = dense_grad.reshape(-1)
        for name, param in self.params.items():
            offset = self._gradient_offsets[name]
            param.grad = dense_grad.narrow(0, offset, param.numel()).view_as(param)
        self._flat_weight.grad = None
        super().step(closure=closure)
