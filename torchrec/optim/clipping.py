#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import logging
from collections import defaultdict
from enum import Enum, unique
from functools import reduce
from typing import Any, cast, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.distributed as dist
from torch.distributed._tensor.api import DTensor
from torch.utils._foreach_utils import (
    _group_tensors_by_device_and_dtype,
    _has_foreach_support,
)
from torchrec.optim.keyed import KeyedOptimizer, OptimizerWrapper

logger: logging.Logger = logging.getLogger()

log_grad_norm: bool = False
use_64bit_grad_norm: bool = False

# With ``clip_flat_grad_segments``, a run of adjacent grads in a grad buffer
# is normed and clipped as one tensor if it has at least this many elements.
_FLAT_GRAD_MIN_SEGMENT_NUMEL: int = 1 << 21

# (flat tensor, the grads that tile it) for each flat tensor clipped as one.
_FlatGrads = List[Tuple[torch.Tensor, List[torch.Tensor]]]


@unique
class GradientClipping(Enum):
    NORM = "norm"
    VALUE = "value"
    NONE = "none"


class GradientClippingOptimizer(OptimizerWrapper):
    """
    Clips gradients before doing optimization step.

    Args:
        optimizer (KeyedOptimizer): optimizer to wrap
        clipping (GradientClipping): how to clip gradients
        max_gradient (float): max value for clipping
        norm_type (float or str): type of the used p-norm. Can be ``'inf'`` for infinity norm.
        enable_global_grad_clip (bool): whether to enable global gradient clipping.
        param_to_pgs (Dict[torch.nn.Parameter, List[dist.ProcessGroup]], optional): Mapping of parameters
            to process groups. Used for global gradient clipping in n-D model parallelism case.
            Defaults to None, local gradient clipping is used.
        track_grad_norm (bool): track_grad_norm (bool): If set to True, the optimizer will also track the
            total gradient norm from the most recent step, which can be retrieved
            using the `last_total_grad_norm` property.
        clip_flat_grad_buffers (bool): for L2-norm clipping without sharded params,
            norm and multiply each flat FP32 buffer that the gradients are views of
            and exactly tile (e.g. DDP buckets with ``gradient_as_bucket_view=True``)
            with one kernel each instead of per gradient. Gradients are found to be
            views of a buffer through ``Tensor._base``; the other gradients, and all
            gradients when no buffer qualifies, take the per-tensor path. The total
            norm differs from the per-tensor one only by summation order, and every
            gradient element is multiplied by the same coefficient expression as in
            ``torch.nn.utils.clip_grads_with_norm_``. A step with a
            ``set_step_grad_scale`` other than 1 takes the per-tensor scaled path.
            Defaults to False.
        clip_flat_grad_segments (bool): with ``clip_flat_grad_buffers``, also treat
            each run of adjacent gradients of at least 2**21 elements in a buffer
            that the gradients do not tile (e.g. a DDP bucket shared with another
            optimizer's params) as one flat tensor. Defaults to False.
        clip_coef_in_grad_dtype (bool): with ``clip_flat_grad_buffers``, multiply
            CUDA gradients of a floating dtype other than the coefficient's (e.g.
            FP16) by the coefficient cast to their dtype, so that
            ``torch._foreach_mul_`` takes its multi-tensor path instead of one
            ``mul_`` per gradient. Bitwise equal on CUDA, where the per-gradient
            ``mul_`` casts the coefficient to the gradient dtype as well.
            Defaults to False.
    """

    # The defaults for an instance built without __init__ (a pickle restore, a test double).
    _step_grad_scale: float = 1.0
    _clip_flat_grad_buffers: bool = False
    _clip_flat_grad_segments: bool = False
    _clip_coef_in_grad_dtype: bool = False
    _flat_grads_logged: Optional[Tuple[int, int, int, int]] = None

    def __init__(
        self,
        optimizer: KeyedOptimizer,
        clipping: GradientClipping = GradientClipping.NONE,
        max_gradient: float = 0.1,
        norm_type: Union[float, str] = 2.0,
        enable_global_grad_clip: bool = False,
        param_to_pgs: Optional[
            Dict[torch.nn.Parameter, List[dist.ProcessGroup]]
        ] = None,
        track_grad_norm: bool = False,
        fast_grad_clip: bool = False,
        clip_flat_grad_buffers: bool = False,
        clip_flat_grad_segments: bool = False,
        clip_coef_in_grad_dtype: bool = False,
    ) -> None:
        super().__init__(optimizer)
        if (clip_flat_grad_segments or clip_coef_in_grad_dtype) and (
            not clip_flat_grad_buffers
        ):
            raise ValueError(
                "clip_flat_grad_segments and clip_coef_in_grad_dtype require "
                "clip_flat_grad_buffers"
            )
        self._clipping = clipping
        self._max_gradient = max_gradient
        self._norm_type = float(norm_type)
        self._check_meta: bool = True
        self._enable_global_grad_clip = enable_global_grad_clip
        self._step_num = 0
        self._track_grad_norm = track_grad_norm
        self._fast_grad_clip: bool = fast_grad_clip
        self._last_total_grad_norm: Optional[torch.Tensor] = None
        self._step_grad_scale = 1.0
        self._clip_flat_grad_buffers = clip_flat_grad_buffers
        self._clip_flat_grad_segments = clip_flat_grad_segments
        self._clip_coef_in_grad_dtype = clip_coef_in_grad_dtype
        self._flat_grads_logged = None

        # Group parameters by model parallelism process group if global clipping is enabled.
        # Otherwise, all parameters are treated as replicated and will be clipped locally.
        sharded_param_cnt = 0
        self._replicate_params: List[torch.Tensor] = []
        self._sharded_params: Dict[
            Tuple[dist.ProcessGroup, ...], List[torch.Tensor]
        ] = defaultdict(list)

        for param_group in self.param_groups:
            for param in param_group["params"]:
                if not self._enable_global_grad_clip:
                    self._replicate_params.append(param)
                    continue
                if param_to_pgs is None or len(param_to_pgs) == 0:
                    self._replicate_params.append(param)
                    continue

                # Group parameters by model parallelism process group.
                if param in param_to_pgs and len(param_to_pgs[param]) != 0:
                    self._sharded_params[tuple(param_to_pgs[param])].append(param)
                    sharded_param_cnt += 1
                else:
                    self._replicate_params.append(param)
        logger.info(
            f"Optimizer found {sharded_param_cnt} dist params and {len(self._replicate_params)} replicate params."
        )

        # Sanity check: this path is currently not used in any production.
        if self._clipping == GradientClipping.VALUE:
            if sharded_param_cnt > 0:
                raise NotImplementedError(
                    "clip_grad_value_ for sharded parameters is not supported yet"
                )

    def set_fast_grad_clip(self, enabled: bool) -> None:
        """Opt into (or out of) base-buffer coalescing and async multi-PG norm reduction."""
        self._fast_grad_clip = enabled

    def set_step_grad_scale(self, scale: float) -> None:
        """Scale the gradients by ``scale`` in the next ``step()``, inside the clip multiply.

        The norm is computed on the unscaled gradients, and the clip decision and the
        logged norm use ``scale`` times it. The scale applies to that one step.
        """
        self._step_grad_scale = scale

    def _has_meta_params(self) -> bool:
        return any(t.device.type == "meta" for t in self._replicate_params) or any(
            t.device.type == "meta"
            for params in self._sharded_params.values()
            for t in params
        )

    @property
    def can_fold_step_grad_scale(self) -> bool:
        """Whether ``set_step_grad_scale`` scales every gradient this optimizer clips."""
        if self._clipping != GradientClipping.NORM:
            return False
        if self._check_meta and self._has_meta_params():
            return False
        # The replicate-only path clips DTensor parameters through their local tensors,
        # which do not hold gradients stored on the DTensor.
        return len(self._sharded_params) > 0 or not any(
            isinstance(p, DTensor) for p in self._replicate_params
        )

    def step(self, closure: Any = None) -> None:
        scale = self._step_grad_scale
        self._step_grad_scale = 1.0
        if scale != 1.0 and not self.can_fold_step_grad_scale:
            raise ValueError(
                f"set_step_grad_scale({scale}) needs NORM clipping on gradients this "
                f"optimizer can scale; clipping is {self._clipping.value}"
            )
        if self._check_meta:
            if self._has_meta_params():
                # skip gradient clipping and early return
                self._last_total_grad_norm = None
                super().step(closure)
                return
            self._check_meta = False

        if self._clipping == GradientClipping.NORM:
            # No sharded parameters, local gradient clipping == global gradient clipping
            if len(self._sharded_params) == 0:
                replicate_params = [
                    p._local_tensor if isinstance(p, DTensor) else p
                    for p in self._replicate_params
                ]
                # Filter out parameters with empty gradients to avoid
                # torch._foreach_norm failing on empty tensors with infinity
                # norm. This matches the filtering in _get_grads().
                replicate_params = [
                    p
                    for p in replicate_params
                    if p.grad is not None and p.grad.numel() > 0
                ]
                flat = (
                    self._flat_grads_plan(replicate_params)
                    if replicate_params
                    and scale == 1.0
                    and self._clip_flat_grad_buffers
                    else None
                )
                if replicate_params and scale != 1.0:
                    self._last_total_grad_norm = self._clip_and_scale_replicate(
                        replicate_params, scale
                    )
                elif flat is not None:
                    self._last_total_grad_norm = self._clip_flat_grads(*flat)
                elif replicate_params:
                    self._last_total_grad_norm = torch.nn.utils.clip_grad_norm_(
                        parameters=replicate_params,
                        max_norm=self._max_gradient,
                        norm_type=self._norm_type,
                    )
                else:
                    self._last_total_grad_norm = None
            else:
                result = self.clip_grad_norm_(scale=scale)
                self._last_total_grad_norm = (
                    torch.tensor(result) if isinstance(result, float) else result
                )

        elif self._clipping == GradientClipping.VALUE:
            if self._track_grad_norm:
                self._last_total_grad_norm = self._compute_grad_norm_for_logging()
            torch.nn.utils.clip_grad_value_(
                parameters=self._replicate_params, clip_value=self._max_gradient
            )

        elif self._clipping == GradientClipping.NONE:
            if self._track_grad_norm:
                self._last_total_grad_norm = self._compute_grad_norm_for_logging()

        super().step(closure)
        self._step_num += 1

    def _side_stream_blocker(self) -> Optional[str]:
        # Without sharded params, the step only adds device ops on the current
        # stream; with them it runs collectives.
        if self._sharded_params:
            return "clipping sharded params runs collectives"
        return None

    @property
    def last_total_grad_norm(self) -> Optional[torch.Tensor]:
        """Returns the total gradient norm from the most recent step, or None
        if no step has run yet."""
        return self._last_total_grad_norm

    def _flat_grads_plan(
        self, replicate_params: List[torch.Tensor]
    ) -> Optional[Tuple[_FlatGrads, List[torch.Tensor]]]:
        """``_split_flat_grads`` of the grads of ``replicate_params``, or None
        if the flat path does not apply and the per-tensor path runs: also for
        tensor subclass grads (e.g. DTensor), whose storage may have no data
        pointer to compare."""
        if self._norm_type != 2.0:
            return None
        grads = [cast(torch.Tensor, p.grad) for p in replicate_params]
        if any(type(g) is not torch.Tensor for g in grads):
            return None
        if reduce(torch.promote_types, (g.dtype for g in grads)) != torch.float32:
            return None
        flat, rest = _split_flat_grads(
            grads,
            _FLAT_GRAD_MIN_SEGMENT_NUMEL if self._clip_flat_grad_segments else None,
        )
        layout = (
            len(flat),
            sum(t.numel() for t, _ in flat),
            len(rest),
            sum(g.numel() for g in rest),
        )
        if layout != self._flat_grads_logged:
            # DDP allocates its buckets in the first backward, so the layout
            # usually changes once after the first step.
            self._flat_grads_logged = layout
            logger.info(
                f"Gradient clipping: {layout[0]} flat grad tensors ({layout[1]} "
                f"elements, {sum(len(m) for _, m in flat)} grads), {layout[2]} other "
                f"grads ({layout[3]} elements)"
            )
        return (flat, rest) if flat else None

    @torch.no_grad()
    def _clip_flat_grads(
        self, flat: _FlatGrads, rest: List[torch.Tensor]
    ) -> torch.Tensor:
        """Clips like ``torch.nn.utils.clip_grad_norm_``, with one
        ``vector_norm`` and one ``mul_`` per flat tensor. Returns the total
        norm."""
        tensors = [t for t, _ in flat]
        total_norm = _flat_total_norm(tensors, rest, self._norm_type)
        # The expression of ``torch.nn.utils.clip_grads_with_norm_``.
        clip_coef = float(self._max_gradient) / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
        for t in tensors:
            t.mul_(clip_coef_clamped.to(t.device))
        _foreach_mul_by_coef_(rest, clip_coef_clamped, self._clip_coef_in_grad_dtype)
        return total_norm

    def _compute_grad_norm_for_logging(self) -> Optional[torch.Tensor]:
        """Compute the total gradient norm for monitoring only (no clipping).

        Uses torch's ``get_total_norm`` - the same on-device primitive the
        non-sharded NORM clip path uses - instead of ``compute_total_grad_norm``.
        The latter routes through ``_compute_total_norm``, which does a
        ``non_blocking=True`` GPU->CPU copy of the norm and then reads it
        immediately; that race intermittently yields a stale/near-zero value in
        the logged metric. Keeping the reduction on-device avoids it.

        Falls back to ``compute_total_grad_norm`` when sharded params require a
        cross-rank reduction (VALUE clipping already forbids sharded params).
        """
        if len(self._sharded_params) != 0:
            total_norm, _ = self.compute_total_grad_norm()
            return total_norm
        replicate_params = [
            p._local_tensor if isinstance(p, DTensor) else p
            for p in self._replicate_params
        ]
        grads = [
            p.grad
            for p in replicate_params
            if p.grad is not None and p.grad.numel() > 0
        ]
        if not grads:
            return None
        return torch.nn.utils.get_total_norm(grads, norm_type=self._norm_type)

    def compute_total_grad_norm(
        self,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Computes the total gradient norm across all parameters without clipping.

        Returns the total norm and the flat list of gradient tensors."""
        fast_clip = getattr(self, "_fast_grad_clip", False)
        if fast_clip:
            sharded_grads = {
                pgs: _coalesce_contiguous_base_tensors(_get_grads_fast(dist_params))
                for pgs, dist_params in self._sharded_params.items()
            }
            replicate_grads = _coalesce_contiguous_base_tensors(
                _get_grads_fast(self._replicate_params)
            )
        else:
            sharded_grads = {
                pgs: _get_grads(dist_params)
                for pgs, dist_params in self._sharded_params.items()
            }
            replicate_grads = _get_grads(self._replicate_params)

        all_grads = []
        for grads in sharded_grads.values():
            all_grads.extend(grads)
        all_grads.extend(replicate_grads)

        if fast_clip:
            bucket_reduce_specs = {
                pgs: (_bucket_reduce_dtype(dist_params), dist_params[0].device)
                for pgs, dist_params in self._sharded_params.items()
                if dist_params
            }
            total_norm = _compute_total_norm_fast(
                replicate_grads=replicate_grads,
                sharded_grads=sharded_grads,
                bucket_reduce_specs=bucket_reduce_specs,
                norm_type=self._norm_type,
            )
        else:
            total_norm = _compute_total_norm(
                replicate_grads=replicate_grads,
                sharded_grads=sharded_grads,
                norm_type=self._norm_type,
                max_grad_norm=self._max_gradient,
            )
        return total_norm, all_grads

    def _clip_and_scale_replicate(
        self, params: List[torch.Tensor], scale: float
    ) -> torch.Tensor:
        """Clip ``scale`` times the gradients of ``params`` in one multiply.

        Returns the norm of the scaled gradients.
        """
        grads = [cast(torch.Tensor, p.grad) for p in params]
        norm = torch.nn.utils.get_total_norm(grads, norm_type=self._norm_type)
        scaled_norm = norm * scale
        clip_coef = torch.clamp(self._max_gradient / (scaled_norm + 1e-6), max=1.0)
        coef = clip_coef * scale
        grouped = torch.utils._foreach_utils._group_tensors_by_device_and_dtype(
            [grads]  # pyrefly: ignore[bad-argument-type]
        )
        for (device, _), ([device_grads], _) in grouped.items():
            torch._foreach_mul_(cast(List[torch.Tensor], device_grads), coef.to(device))
        return scaled_norm

    def clip_grad_norm_(
        self, scale: float = 1.0
    ) -> Optional[Union[float, torch.Tensor]]:
        """Clip the gradient norm of all parameters.

        A ``scale`` other than 1 also multiplies the gradients by it, in the same
        multiply, and the clip and the returned norm apply to the scaled gradients.
        """

        total_grad_norm, all_grads = self.compute_total_grad_norm()
        if scale != 1.0:
            total_grad_norm = total_grad_norm * scale

        # pyrefly: ignore[redundant-cast]
        clip_coef = cast(torch.Tensor, self._max_gradient / (total_grad_norm + 1e-6))
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
        if scale != 1.0:
            clip_coef_clamped = clip_coef_clamped * scale
        if all_grads:
            torch._foreach_mul_(all_grads, clip_coef_clamped)
        return total_grad_norm


def _split_flat_grads(
    grads: List[torch.Tensor],
    min_segment_numel: Optional[int] = None,
) -> Tuple[_FlatGrads, List[torch.Tensor]]:
    """
    Splits ``grads`` into flat tensors that hold exactly the elements of some
    of them, and the other grads.

    A flat tensor is a 1-D contiguous FP32 buffer (``Tensor._base``) that some
    contiguous FP32 grads are views of, in its current storage, and tile
    exactly: their storage ranges are disjoint and cover the whole buffer. DDP's ``gradient_as_bucket_view``
    buckets are such buffers when one optimizer owns all their params. With
    ``min_segment_numel``, each run of adjacent grads with at least that many
    elements in a buffer that is not tiled is a flat tensor too (a ``narrow``
    of the buffer) if it lies within the buffer's size. If any grads of a
    buffer overlap, they all stay per-tensor.

    Args:
        grads: the gradients to clip.
        min_segment_numel: the smallest run of adjacent grads to treat as a flat
            tensor, or None to only use buffers that the grads tile.

    Returns:
        The flat tensors with the grads in each, and the remaining grads.
    """
    by_base: Dict[int, Tuple[torch.Tensor, List[torch.Tensor]]] = {}
    rest: List[torch.Tensor] = []
    for g in grads:
        base = g._base
        if (
            base is None
            or g.dtype != torch.float32
            or base.dtype != torch.float32
            or base.dim() != 1
            or not base.is_contiguous()
            or not g.is_contiguous()
            # ``base.set_(...)`` rebinds the base but not the views' storage.
            or g.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
        ):
            rest.append(g)
        else:
            by_base.setdefault(id(base), (base, []))[1].append(g)
    flat: _FlatGrads = []
    for base, members in by_base.values():
        runs = _adjacent_runs(members)
        if runs is None:
            rest.extend(members)
            continue
        base_start = base.storage_offset()
        first = runs[0][0].storage_offset()
        last = runs[-1][-1].storage_offset() + runs[-1][-1].numel()
        if len(runs) == 1 and first == base_start and last == base_start + base.numel():
            flat.append((base, members))
            continue
        for run in runs:
            numel = sum(g.numel() for g in run)
            start = run[0].storage_offset() - base_start
            # A base shrunk by ``resize_`` keeps its storage, so views can lie
            # past ``base.numel()``, where ``narrow`` cannot reach.
            if (
                min_segment_numel is not None
                and numel >= min_segment_numel
                and 0 <= start
                and start + numel <= base.numel()
            ):
                flat.append((base.narrow(0, start, numel), run))
            else:
                rest.extend(run)
    return flat, rest


def _adjacent_runs(
    members: List[torch.Tensor],
) -> Optional[List[List[torch.Tensor]]]:
    """``members`` in storage order, grouped into maximal runs that are
    adjacent in storage; None if any two overlap."""
    runs: List[List[torch.Tensor]] = []
    end = -1
    for g in sorted(members, key=lambda g: g.storage_offset()):
        start = g.storage_offset()
        if start < end:
            return None
        if start == end:
            runs[-1].append(g)
        else:
            runs.append([g])
        end = start + g.numel()
    return runs


def _flat_total_norm(
    flat: List[torch.Tensor],
    rest: List[torch.Tensor],
    norm_type: float,
) -> torch.Tensor:
    """The total norm of ``torch.nn.utils.get_total_norm`` over the elements
    of ``flat`` and ``rest``, with one ``vector_norm`` per flat tensor, moved to
    the first flat tensor's device. The per-tensor norms of each (device, dtype)
    group of ``rest`` are stacked separately and cast to the promoted dtype, so
    that no per-tensor copy is needed to stack norms of mixed dtypes."""
    first_device = flat[0].device
    norms: List[torch.Tensor] = [
        torch.stack(
            [torch.linalg.vector_norm(t, norm_type).to(first_device) for t in flat]
        )
    ]
    if rest:
        grouped = _group_tensors_by_device_and_dtype(
            [cast(List[Optional[torch.Tensor]], rest)]
        )
        for (device, _), ([device_tensors], _) in grouped.items():
            group = cast(List[torch.Tensor], device_tensors)
            if _has_foreach_support(group, device):
                group_norms = torch._foreach_norm(group, norm_type)
            else:
                group_norms = [torch.linalg.vector_norm(g, norm_type) for g in group]
            norms.append(torch.stack(list(group_norms)).to(first_device))
    dtype = reduce(torch.promote_types, (n.dtype for n in norms))
    return torch.linalg.vector_norm(torch.cat([n.to(dtype) for n in norms]), norm_type)


def _foreach_mul_by_coef_(
    grads: List[torch.Tensor], clip_coef: torch.Tensor, coef_in_grad_dtype: bool
) -> None:
    """The multiply of ``torch.nn.utils.clip_grads_with_norm_``.

    With ``coef_in_grad_dtype``, CUDA groups of another floating dtype (e.g.
    FP16) are multiplied by the coefficient cast to their dtype, so that
    ``torch._foreach_mul_`` takes its multi-tensor path rather than one
    ``mul_`` per grad on the dtype mismatch. Both compute
    ``dtype(float(g) * float(dtype(coef)))``: the per-grad CUDA ``mul_``
    casts the 0-dim coefficient to the grads' dtype on load, and the
    multi-tensor path multiplies by the cast coefficient, with the same
    float-to-dtype conversion. Not on CPU, whose ``mul_`` uses the coefficient
    without rounding it, nor for groups with a 0-dim grad, for which the
    coefficient is not cast in ``mul_`` either."""
    if not grads:
        return
    grouped = _group_tensors_by_device_and_dtype(
        [cast(List[Optional[torch.Tensor]], grads)]
    )
    for (device, dtype), ([device_grads], _) in grouped.items():
        group = cast(List[torch.Tensor], device_grads)
        if not _has_foreach_support(group, device):
            clip_coef_device = clip_coef.to(device)
            for g in group:
                g.mul_(clip_coef_device)
        elif (
            coef_in_grad_dtype
            and device.type == "cuda"
            and dtype.is_floating_point
            and dtype != clip_coef.dtype
            and all(g.dim() > 0 for g in group)
        ):
            torch._foreach_mul_(group, clip_coef.to(device=device, dtype=dtype))
        else:
            torch._foreach_mul_(group, clip_coef.to(device))


def _get_grads(
    param_list: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Get the gradients of a list of parameters. Converts DTensors to local tensors if needed."""
    grads = [
        p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad
        for p in param_list
        if p.grad is not None and p.grad.numel() > 0
    ]
    return grads


def _compute_total_norm(
    replicate_grads: List[torch.Tensor],
    sharded_grads: Dict[Tuple[dist.ProcessGroup, ...], List[torch.Tensor]],
    norm_type: float = 2.0,  # can be a normal float, or torch.inf
    max_grad_norm: float = 1.0,
) -> torch.Tensor:
    """
    Given both replicate grads and sharded grads, compute the total norm of the gradients of the full replicate params and the
    full sharded param (parameters with a process group).

    Args:
        replicate_grads (List[torch.Tensor]): list of gradients for replicate params
        sharded_grads (Dict[Tuple[dist.ProcessGroup], List[torch.Tensor]]): dict that maps each process group to a list of gradients for sharded params
        norm_type (float): type of the used p-norm. Can be torch.inf for infinity norm.
        max_grad_norm (float): max gradient norm.
    """

    ## compute the norm |W|^p corresponding to all sharded params W

    combine_norm_operator = torch.maximum if norm_type == torch.inf else torch.add
    initial_value = float("-inf") if norm_type == torch.inf else 0.0
    sharded_grad_norm: torch.Tensor = torch.tensor(initial_value)

    # We need to move sharded_grad_norm to the same device as the first shard so that we can do addition (or take max)
    # this is specifically for the case where sharded_grad_norm is 0, and replicate_grad_norm is not,
    # because by default torch.tensor(0.0) is on cpu, and replicate_grad_norm is on GPU. For MTIA
    # specifically, adding a tensor on cpu and a tensor on GPU will result in an error.
    for pgs, dist_params in sharded_grads.items():
        current_shard_norm = _batch_cal_norm(
            grad_list=dist_params,
            max_norm=max_grad_norm,
            norm_type=norm_type,
            process_groups=pgs,
        )
        sharded_grad_norm = combine_norm_operator(
            sharded_grad_norm.to(current_shard_norm.device, non_blocking=True),
            current_shard_norm,
        )
    # compute |W|^p corresponding to all replicate params W
    # Similar to the case above, we move replicate_grad_norm to the same device as sharded_grad_norm so that we can do addition.
    replicate_grad_norm: torch.Tensor = (
        _batch_cal_norm(
            grad_list=replicate_grads, max_norm=max_grad_norm, norm_type=norm_type
        )
        if replicate_grads
        else torch.tensor(initial_value)
    ).to(sharded_grad_norm.device, non_blocking=True)

    # In the p-norm case, we are given norms |W_sharded|^p and |W_replicate|^p. To compute the total norm, we need to
    # sum them and take the p-th root. In the inf-norm case, we are given max(|W_sharded|) and max(|W_replicate|).
    # To compute the total norm, we need to take max(max(|W_sharded|), max(|W_replicate|).
    combined_norm = combine_norm_operator(replicate_grad_norm, sharded_grad_norm)
    total_grad_norm = (
        combined_norm.pow(1.0 / norm_type) if norm_type != torch.inf else combined_norm
    )

    return total_grad_norm


def _local_norm_power(
    grad_list: List[torch.Tensor],
    norm_type: float,
) -> Optional[torch.Tensor]:
    """Compute local p-th power (or max for inf-norm) of a gradient list."""
    if norm_type == torch.inf:
        grad_list = [g for g in grad_list if g.numel() > 0]
        if len(grad_list) == 0:
            return None
    global use_64bit_grad_norm
    if use_64bit_grad_norm:
        grad_norms = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(grad_list, norm_type, dtype=torch.float64)),
            norm_type,
        )
    else:
        grad_norms = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(grad_list, norm_type)),
            norm_type,
        )
    if norm_type != torch.inf:
        grad_norms = grad_norms**norm_type
    return grad_norms


def _batch_cal_norm(
    grad_list: List[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    process_groups: Optional[Tuple[dist.ProcessGroup, ...]] = None,
) -> torch.Tensor:
    """Helper function that calculates the p-th power of the norm of a list of gradients in batches.
    If process_groups are passed in, the norm will be aggregated across all ranks in the process group.
    """
    grad_norms = _local_norm_power(grad_list, norm_type)
    if grad_norms is None:
        return torch.tensor(float("-inf"))

    reduce_op = dist.ReduceOp.MAX if norm_type == torch.inf else dist.ReduceOp.SUM
    if process_groups is not None:
        for pg in process_groups:
            dist.all_reduce(grad_norms, op=reduce_op, group=pg)

    if use_64bit_grad_norm:
        grad_norms = grad_norms.to(torch.float32)

    return grad_norms


def _get_grads_fast(
    param_list: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Single-lookup fast path for _get_grads preserving global numel filtering.

    Filters on global g.numel() > 0 (matching _get_grads) rather than local shard
    numel so ranks with empty local shards still participate in every PG all_reduce.
    """
    grads: List[torch.Tensor] = []
    for p in param_list:
        g = p.grad
        if g is None or g.numel() <= 0:
            continue
        if type(g) is DTensor or isinstance(g, DTensor):
            grads.append(g._local_tensor)
        else:
            grads.append(g)
    return grads


def _merge_contiguous_runs(
    base: torch.Tensor,
    spans: List[Tuple[int, int, torch.Tensor]],
) -> List[torch.Tensor]:
    if len(spans) == 1:
        return [spans[0][2]]
    spans.sort(key=lambda item: (item[0], item[1]))
    # Bail out without merging if any two views overlap in storage.
    if any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans))):
        return [orig for _, _, orig in spans]
    base_flat = base.view(-1)
    merged: List[torch.Tensor] = []
    run_start, run_end, run_first = spans[0]
    run_count = 1
    for start, end, orig in spans[1:]:
        if start == run_end:
            run_end = end
            run_count += 1
        else:
            merged.append(run_first if run_count == 1 else base_flat[run_start:run_end])
            run_start, run_end, run_first = start, end, orig
            run_count = 1
    merged.append(run_first if run_count == 1 else base_flat[run_start:run_end])
    return merged


def _coalesce_contiguous_base_tensors(
    tensors: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Merge strictly adjacent, non-overlapping contiguous views sharing a base tensor.

    FSDP2 gradient views of a unit share one flat contiguous base buffer; merging
    exact adjacent storage spans preserves every element identically (touching no
    padding gaps or foreign-optimizer slices) while collapsing hundreds of
    multi-tensor kernel launches to one slice per contiguous run.
    """
    if len(tensors) <= 1:
        return tensors
    out: List[torch.Tensor] = []
    by_base: Dict[int, Tuple[torch.Tensor, List[Tuple[int, int, torch.Tensor]]]] = {}
    for t in tensors:
        base = t._base
        if (
            base is None
            or t.numel() == 0
            or t.dtype != base.dtype
            or not t.is_contiguous()
            or not base.is_contiguous()
            or base.storage_offset() != 0
        ):
            out.append(t)
            continue
        start = int(t.storage_offset())
        end = start + int(t.numel())
        key = id(base)
        entry = by_base.get(key)
        if entry is None:
            by_base[key] = (base, [(start, end, t)])
        else:
            entry[1].append((start, end, t))

    for base, spans in by_base.values():
        out.extend(_merge_contiguous_runs(base, spans))
    return out


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    """Return the real floating dtype corresponding to a real or complex dtype."""
    if dtype == torch.complex128:
        return torch.float64
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex32:
        return torch.float16
    return dtype


def _bucket_reduce_dtype(tensors: List[torch.Tensor]) -> torch.dtype:
    """Compute a rank-consistent real reduction dtype with an FP32 minimum floor."""
    reduce_dtype = torch.float64 if use_64bit_grad_norm else torch.float32
    for t in tensors:
        reduce_dtype = torch.promote_types(reduce_dtype, _real_dtype(t.dtype))
    return reduce_dtype


def _bucket_local_norm_power(
    dist_params: List[torch.Tensor],
    norm_type: float,
    reduce_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Compute local norm power in a rank-consistent real reduction dtype."""
    initial_value = float("-inf") if norm_type == torch.inf else 0.0
    local_norm = _local_norm_power(dist_params, norm_type) if dist_params else None
    if local_norm is None:
        return torch.tensor(initial_value, dtype=reduce_dtype, device=device)
    return local_norm.to(reduce_dtype)


def _compute_total_norm_fast(
    replicate_grads: List[torch.Tensor],
    sharded_grads: Dict[Tuple[dist.ProcessGroup, ...], List[torch.Tensor]],
    bucket_reduce_specs: Dict[
        Tuple[dist.ProcessGroup, ...], Tuple[torch.dtype, torch.device]
    ],
    norm_type: float = 2.0,
) -> torch.Tensor:
    """Overlap async all_reduce across sharded PG buckets with replicate norm compute."""
    combine_norm_operator = torch.maximum if norm_type == torch.inf else torch.add
    initial_value = float("-inf") if norm_type == torch.inf else 0.0
    reduce_op = dist.ReduceOp.MAX if norm_type == torch.inf else dist.ReduceOp.SUM

    # Launch first PG all_reduce asynchronously for every sharded bucket before
    # computing replicate_grad_norm so collectives overlap each other and overlap
    # replicate norm compute. When a multi-PG bucket defers pgs[1:], flush before
    # any later bucket touches one of those deferred PGs so per-PG collective
    # enqueue order stays identical to _compute_total_norm.
    pending: List[
        Tuple[torch.Tensor, Tuple[dist.ProcessGroup, ...], Optional[dist.Work]]
    ] = []
    deferred_pgs: Set[dist.ProcessGroup] = set()
    sharded_grad_norm: Optional[torch.Tensor] = None

    def _flush_pending() -> None:
        nonlocal sharded_grad_norm
        for local_norm, pgs, work in pending:
            if work is not None:
                work.wait()
            for pg in pgs[1:]:
                dist.all_reduce(local_norm, op=reduce_op, group=pg)
            if use_64bit_grad_norm:
                local_norm = local_norm.to(torch.float32)
            sharded_grad_norm = (
                local_norm
                if sharded_grad_norm is None
                else combine_norm_operator(
                    sharded_grad_norm.to(local_norm.device, non_blocking=True),
                    local_norm,
                )
            )
        pending.clear()
        deferred_pgs.clear()

    for pgs, (reduce_dtype, device) in bucket_reduce_specs.items():
        if any(pg in deferred_pgs for pg in pgs):
            _flush_pending()
        dist_params = sharded_grads[pgs]
        local_norm = _bucket_local_norm_power(
            dist_params, norm_type, reduce_dtype, device
        )
        work = (
            dist.all_reduce(local_norm, op=reduce_op, group=pgs[0], async_op=True)
            if pgs
            else None
        )
        pending.append((local_norm, pgs, work))
        if len(pgs) > 1:
            deferred_pgs.update(pgs[1:])

    replicate_grad_norm: Optional[torch.Tensor] = (
        _batch_cal_norm(grad_list=replicate_grads, max_norm=0.0, norm_type=norm_type)
        if replicate_grads
        else None
    )

    _flush_pending()

    if sharded_grad_norm is None:
        combined_norm = (
            torch.tensor(initial_value)
            if replicate_grad_norm is None
            else replicate_grad_norm
        )
    elif replicate_grad_norm is None:
        combined_norm = sharded_grad_norm
    else:
        combined_norm = combine_norm_operator(
            replicate_grad_norm.to(sharded_grad_norm.device, non_blocking=True),
            sharded_grad_norm,
        )
    return (
        combined_norm.pow(1.0 / norm_type) if norm_type != torch.inf else combined_norm
    )


def _dedup_to_base_tensors(tensors: List[torch.Tensor]) -> List[torch.Tensor]:
    """
    This is a performance optimization specific to FSDP2. Each gradient tensor
    of the same FSDP module share the same base tensor, so for the total norm
    computation, we can directly use the base tensor to reduce the number of
    tensors to compute norm over.
    """
    seen_base_tensors = set()
    base_tensors = []
    for tensor in tensors:
        base_tensor = tensor._base if tensor._base is not None else tensor
        if base_tensor not in seen_base_tensors:
            seen_base_tensors.add(base_tensor)
            base_tensors.append(base_tensor)
    return base_tensors
