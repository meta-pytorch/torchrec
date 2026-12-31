#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row-wise Adagrad that aggregates gradients across parameter replicas."""

from enum import Enum
from typing import Iterable

import torch
import torch.distributed as dist
from torch import nn, Tensor
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad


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
