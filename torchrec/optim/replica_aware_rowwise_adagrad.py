#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row-wise Adagrad that aggregates gradients across parameter replicas."""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast, Dict, Iterable, Mapping, Protocol

import torch
import torch.distributed as dist
from torch import nn, Tensor
from torchrec.optim.keyed import KeyedOptimizerWrapper, OptimizerWrapper
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad

logger: logging.Logger = logging.getLogger(__name__)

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


class DeferredUniqueCountSource(Protocol):
    """A TBE that trims its over-allocated ``OptimType.NONE`` gradient."""

    def discard_none_unique_counts(self) -> None: ...


@dataclass(frozen=True)
class SparseRowExchange:
    """Settings for exchanging only touched gradient rows between 2 replicas.

    ``count_source`` is the TBE whose deferred unique-row count trims each
    backward's sparse gradient to its touched rows; ``size_group`` is a CPU
    process group over the same replica ranks used to agree on message sizes
    without a device sync.
    """

    count_source: DeferredUniqueCountSource
    size_group: dist.ProcessGroup
    peer_rank: int
    num_rows: int
    dim: int
    log_every_n: int = 120
    # Dedicated NCCL group for this TBE's rows; defaults to the replica group.
    process_group: dist.ProcessGroup | None = None
    # Start sending when backward accumulates this TBE's gradient. With
    # gradient accumulation, each later backward re-sends the accumulated rows.
    early_launch: bool = False
    # Apply the update right before this TBE's next forward instead of in step().
    apply_before_next_lookup: bool = False
    # All-gather the rows (padded to the larger count) instead of P2P send/recv.
    use_all_gather: bool = False
    # With early_launch: apply each update with the learning rate that was set
    # when its backward ran, as a fused in-backward optimizer does, instead of
    # the learning rate at step().
    use_backward_lr: bool = False

    def __post_init__(self) -> None:
        if self.use_backward_lr and not self.early_launch:
            raise ValueError("use_backward_lr requires early_launch")


@dataclass
class _PendingRows:
    """``[rows, values]`` per replica in rank order, in flight until ``works``
    complete."""

    lists: list[list[Tensor]]
    works: list[Any]
    # Tensors the in-flight collectives read (the gradient and any send
    # buffers), owned here until ``works`` complete.
    keepalive: list[Tensor]


class ReplicaAwareTBEOptimizer(OptimizerWrapper):
    """Adapt one flat FBGEMM TBE gradient to table-shaped RowWise Adagrad.

    ``OptimType.NONE`` exposes a sparse gradient on the TBE's flat physical
    weight buffer. By default this optimizer densifies and all-reduces that
    buffer once, then gives each table view its corresponding dense gradient
    before applying ordinary RowWise Adagrad. The table tensors must share
    storage with ``flat_weight``; updates therefore write directly into the TBE
    weights. Gradients are reduced in FP32 and the accumulators are FP32, as in
    FBGEMM's fused optimizers; TBE weights must be FP32 or FP16.

    With ``row_exchange``, two replicas instead exchange only the rows their
    backward touched and apply RowWise Adagrad to the union of those rows in one
    kernel; see ``SparseRowExchange``.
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
        row_exchange: SparseRowExchange | None = None,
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
        self._row_exchange = row_exchange
        self._num_steps = 0
        self._backward_lr: float | None = None
        self._flat_state: Tensor | None = None
        self._table_row_offsets: dict[str, int] = {}
        self._pending: _PendingRows | None = None
        self._ready: tuple[_PendingRows, float] | None = None
        if row_exchange is not None:
            self._validate_row_exchange(row_exchange)
            if row_exchange.early_launch:
                flat_weight.register_post_accumulate_grad_hook(self._on_grad_ready)
            if row_exchange.apply_before_next_lookup:
                module = row_exchange.count_source
                if not isinstance(module, nn.Module):
                    raise ValueError("apply_before_next_lookup needs the TBE module")
                module.register_forward_pre_hook(self._apply_ready)
                # Checkpoints read the TBE weights through the module.
                module.register_state_dict_pre_hook(self._apply_ready)

    def zero_grad(self, set_to_none: bool = False) -> None:
        # A backward that ran without a step (e.g. a model-stats pass) leaves an
        # exchange in flight and a deferred count; its gradient is dropped here.
        if self._pending is not None:
            for work in self._pending.works:
                work.wait()
            self._pending = None
        self._backward_lr = None
        if self._row_exchange is not None:
            self._row_exchange.count_source.discard_none_unique_counts()
        self._flat_weight.grad = None
        super().zero_grad(set_to_none=set_to_none)

    def _param_group(self) -> Mapping[str, Any]:
        return next(iter(self.param_groups))

    def _validate_row_exchange(self, row_exchange: SparseRowExchange) -> None:
        if dist.get_world_size(self._process_group) != 2:
            raise ValueError("sparse row exchange supports exactly two replicas")
        if self._flat_weight.numel() < row_exchange.num_rows * row_exchange.dim:
            raise ValueError("flat TBE weight is smaller than num_rows * dim")
        covered = 0
        for name, offset in sorted(
            self._gradient_offsets.items(), key=lambda item: item[1]
        ):
            param = self.params[name]
            if param.shape[1] != row_exchange.dim or offset % row_exchange.dim:
                raise ValueError(
                    f"table '{name}' does not use the TBE's uniform row width"
                )
            row_offset = offset // row_exchange.dim
            if row_offset != covered:
                raise ValueError(f"table '{name}' rows are not contiguous")
            self._table_row_offsets[name] = row_offset
            covered += param.shape[0]
        if covered != row_exchange.num_rows:
            raise ValueError("TBE tables do not cover the linearized row space")

    def _row_state(self, num_rows: int) -> Tensor:
        """Return one FP32 accumulator whose slices back every table's state."""
        flat = self._flat_state
        if flat is not None and all(
            self.state[self.params[name]]["sum"].data_ptr() == flat[offset:].data_ptr()
            for name, offset in self._table_row_offsets.items()
        ):
            return flat
        flat = torch.empty(
            (num_rows,), dtype=torch.float32, device=self._flat_weight.device
        )
        for name, offset in self._table_row_offsets.items():
            param = self.params[name]
            state = self.state[param]
            rows = param.shape[0]
            flat[offset : offset + rows].copy_(state["sum"].reshape(-1))
            state["sum"] = flat[offset : offset + rows].view(rows, 1)
        self._flat_state = flat
        return flat

    def _launch_row_exchange(self, row_exchange: SparseRowExchange) -> _PendingRows:
        """Slice this backward's touched rows and start sending them to the peer."""
        # Imported on use so that installs without Triton can import this module.
        from torchrec.optim.replica_row_exchange import (
            all_gather_rows,
            start_row_exchange_with_peer,
        )

        grad = self._flat_weight.grad
        if grad is None or not grad.is_sparse:
            raise RuntimeError("sparse row exchange expects a sparse TBE gradient")
        if not grad.is_coalesced():
            # Several backwards accumulated before this step.
            grad = grad.coalesce()
        rows = grad._indices()[0]
        # FP32 rows, also when the TBE emits half-precision gradients.
        values = grad._values().float()
        unique_rows = rows.numel()
        group = row_exchange.process_group or self._process_group
        keepalive = [grad, rows, values]
        with torch.profiler.record_function("## 2d_tbe_sparse_row_exchange ##"):
            sizes = [torch.zeros(1, dtype=torch.int64) for _ in range(2)]
            dist.all_gather(
                sizes,
                torch.tensor([unique_rows], dtype=torch.int64),
                group=row_exchange.size_group,
            )
            counts = [int(size.item()) for size in sizes]
            if row_exchange.use_all_gather:
                capacity = max(counts)
                send_rows, send_values = rows, values
                if capacity > unique_rows:
                    send_rows = torch.zeros(
                        (capacity,), dtype=rows.dtype, device=rows.device
                    )
                    send_rows[:unique_rows].copy_(rows)
                    send_values = torch.zeros(
                        (capacity, values.shape[1]),
                        dtype=values.dtype,
                        device=values.device,
                    )
                    send_values[:unique_rows].copy_(values)
                send_rows = send_rows.contiguous()
                send_values = send_values.contiguous()
                keepalive += [send_rows, send_values]
                gathered, works = all_gather_rows([send_rows, send_values], group)
                lists = [
                    [tensor[index].narrow(0, 0, counts[index]) for tensor in gathered]
                    for index in range(2)
                ]
            else:
                peer_rows, peer_values, works = start_row_exchange_with_peer(
                    rows,
                    values,
                    sum(counts) - unique_rows,
                    row_exchange.peer_rank,
                    group,
                )
                own = [rows, values]
                peer = [peer_rows, peer_values]
                lists = (
                    [own, peer]
                    if dist.get_rank() < row_exchange.peer_rank
                    else [peer, own]
                )
        if self._num_steps % row_exchange.log_every_n == 0:
            logger.info(
                "2D sparse row exchange step %d: lr=%.6g rows=%d counts=%s "
                "all_gather=%s early=%s deferred_apply=%s backward_lr=%s",
                self._num_steps,
                self._param_group()["lr"],
                row_exchange.num_rows,
                counts,
                row_exchange.use_all_gather,
                row_exchange.early_launch,
                row_exchange.apply_before_next_lookup,
                row_exchange.use_backward_lr,
            )
        return _PendingRows(lists=lists, works=works, keepalive=keepalive)

    def _apply_rows(self, pending: _PendingRows, lr: float) -> None:
        from torchrec.optim.replica_row_exchange import (
            apply_two_replica_rowwise_adagrad,
        )

        row_exchange = self._row_exchange
        assert row_exchange is not None
        for work in pending.works:
            work.wait()
        self._num_steps += 1
        num_rows = row_exchange.num_rows
        (first_rows, first_values), (second_rows, second_values) = pending.lists
        with torch.profiler.record_function("## 2d_tbe_sparse_rowwise_adagrad ##"):
            apply_two_replica_rowwise_adagrad(
                first_rows=first_rows,
                first_values=first_values,
                second_rows=second_rows,
                second_values=second_values,
                weight=self._flat_weight.view(-1)
                .narrow(0, 0, num_rows * row_exchange.dim)
                .view(num_rows, row_exchange.dim),
                state=self._row_state(num_rows),
                lr=lr,
                eps=self._param_group()["eps"],
                grad_scale=(
                    0.5
                    if self._gradient_reduction is ReplicaGradientReduction.MEAN
                    else 1.0
                ),
            )

    def _on_grad_ready(self, param: Tensor) -> None:
        row_exchange = self._row_exchange
        if row_exchange is None or not row_exchange.early_launch:
            return
        pending = self._pending
        if pending is not None:
            # Another backward accumulated into the gradient before a step:
            # finish the earlier exchange and send the accumulated rows again.
            for work in pending.works:
                work.wait()
            self._pending = None
        with torch.no_grad():
            self._pending = self._launch_row_exchange(row_exchange)
        if row_exchange.use_backward_lr:
            self._backward_lr = float(self._param_group()["lr"])

    def _apply_ready(self, *unused: Any) -> None:
        ready = self._ready
        if ready is None:
            return
        self._ready = None
        with torch.no_grad():
            self._apply_rows(*ready)

    def _sparse_row_step(self, row_exchange: SparseRowExchange) -> None:
        group = self._param_group()
        if group["weight_decay"] != 0 or group["maximize"]:
            raise RuntimeError(
                "sparse row exchange supports weight_decay=0 and maximize=False"
            )
        pending = self._pending
        if pending is None and self._flat_weight.grad is None:
            # No backward since the last step (e.g. KeyedOptimizer.init_state).
            # Like the dense path with zero gradients, only the step counters
            # advance; a deferred update stays queued for the next lookup.
            for param in self.params.values():
                self.state[param]["step"] += 1
            return
        self._apply_ready()
        self._pending = None
        if pending is None:
            pending = self._launch_row_exchange(row_exchange)
        step = 0.0
        for param in self.params.values():
            step_t = self.state[param]["step"]
            step_t += 1
            step = float(step_t.item())
        base_lr = group["lr"]
        if row_exchange.use_backward_lr and self._backward_lr is not None:
            base_lr = self._backward_lr
            self._backward_lr = None
        lr = base_lr / (1 + (step - 1) * group["lr_decay"])
        self._flat_weight.grad = None
        row_exchange.count_source.discard_none_unique_counts()
        if row_exchange.apply_before_next_lookup:
            self._ready = (pending, lr)
        else:
            self._apply_rows(pending, lr)

    def state_dict(self) -> Dict[str, Any]:
        self._apply_ready()
        return super().state_dict()

    @torch.no_grad()
    def broadcast_weights(self) -> None:
        """Copy the TBE weights of the lowest replica rank to every replica.

        Gradient sync keeps replicas identical only if they start identical.
        """
        dist.broadcast(
            self._flat_weight.detach(),
            src=min(dist.get_process_group_ranks(self._process_group)),
            group=self._process_group,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        if self._row_exchange is not None:
            self._sparse_row_step(self._row_exchange)
            return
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
