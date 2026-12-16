#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from importlib import import_module
from typing import Any, cast, ParamSpec, TypeVar

import torch
import torch.nn.functional as F
from torchrec.pt2.checks import is_torchdynamo_compiling

_P = ParamSpec("_P")
_R = TypeVar("_R")


class TpuBucketConfig:
    """Fixed minimum TPU streaming bucket floors."""

    INDEX: int = 2**24
    BAG: int = 2**21
    KJT_CHUNK: int = 2**17
    PREWARM_INDEX_BUCKETS: tuple[int, ...] = (2**24, 2**25, 2**26)


@contextmanager
def tpu_bucket_floor(index_cap: int) -> Iterator[None]:
    """Temporarily set ``TpuBucketConfig`` index/KJT floors for startup pre-warming."""
    prev_idx, prev_chunk = TpuBucketConfig.INDEX, TpuBucketConfig.KJT_CHUNK
    TpuBucketConfig.INDEX = index_cap
    TpuBucketConfig.KJT_CHUNK = max(prev_chunk, index_cap // 128)
    try:
        yield
    finally:
        TpuBucketConfig.INDEX = prev_idx
        TpuBucketConfig.KJT_CHUNK = prev_chunk


def bucket_capacity(
    size: int, min_capacity: int = 1024, steps_per_pow2: int = 1
) -> int:
    """Round ``size`` up to a power-of-2 bucket (at least ``min_capacity``).

    With ``steps_per_pow2=1`` (default), snaps straight to powers of 2 (fewest compiles).
    Setting ``steps_per_pow2=2`` or ``4`` adds evenly spaced steps between powers of 2
    (e.g., 1024 -> 1536 -> 2048) to cap HBM padding waste on large buffers at <=50% or <=25%.
    """
    if size <= min_capacity:
        return min_capacity
    pow2 = 1 << (size - 1).bit_length()
    if steps_per_pow2 <= 1:
        return pow2
    step = max(1, pow2 // (2 * steps_per_pow2))
    return ((size + step - 1) // step) * step


def sync_tpu_tensors(tensors: Sequence[torch.Tensor]) -> None:
    """Cut the TPU ``DEFER_AND_FUSE`` graph non-blockingly for ``tensors``."""
    tpu_tensors = [t for t in tensors if t.device.type == "tpu"]
    if not tpu_tensors:
        return
    import_module("torch_tpu._internal.sync.sync").synchronize(tpu_tensors, wait=False)


class _TpuSyncBoundary(torch.autograd.Function):
    """Autograd identity that cuts TPU ``DEFER_AND_FUSE`` in both forward and backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        sync_tpu_tensors([x])
        return x

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:  # type: ignore[override]
        (grad,) = grad_outputs
        sync_tpu_tensors([grad])
        return grad


def tpu_sync_boundary(x: torch.Tensor) -> torch.Tensor:
    """Isolate ``x`` across TPU ``DEFER_AND_FUSE`` boundaries in forward and backward."""
    if x.device.type != "tpu":
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        return _TpuSyncBoundary.apply(x)
    sync_tpu_tensors([x])
    return x


def _collect_tpu_tensors(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> list[torch.Tensor]:
    found: list[torch.Tensor] = []
    for val in (*args, *kwargs.values()):
        if isinstance(val, torch.Tensor):
            if val.device.type == "tpu":
                found.append(val)
        elif isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, torch.Tensor) and item.device.type == "tpu":
                    found.append(item)
    return found


def tpu_defer_never(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``fn`` one op at a time on TPU so variable-sized ops don't trigger recompiles.

    Normally, TPU combines nearby ops into one compiled program (`DEFER_AND_FUSE`).
    If a small op whose size changes every step gets combined with a heavy kernel we
    padded to a fixed size, the whole kernel has to be recompiled every step. This
    decorator finishes pending work on the inputs first, then runs each op inside
    ``fn`` on its own (`DEFER_NEVER`). Does nothing on CPU/GPU or during compile/tracing.
    """

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if is_torchdynamo_compiling() or torch.fx._symbolic_trace.is_fx_tracing():
            return fn(*args, **kwargs)
        tpu_tensors = _collect_tpu_tensors(args, kwargs)
        if not tpu_tensors:
            return fn(*args, **kwargs)
        tpu_mod = getattr(torch, "tpu", None)
        set_eager_mode = getattr(tpu_mod, "set_eager_mode", None)
        eager_mode_enum = getattr(tpu_mod, "EagerMode", None)
        if set_eager_mode is None or eager_mode_enum is None:
            return fn(*args, **kwargs)
        sync_tpu_tensors(tpu_tensors)
        with set_eager_mode(eager_mode_enum.DEFER_NEVER):
            return fn(*args, **kwargs)

    return wrapper


def mark_tpu_bucketed_base(tensor: torch.Tensor) -> torch.Tensor:
    """Tag a bucketed backing tensor so sliced views can safely use `_dynamic_slice`."""
    setattr(tensor, "_tpu_bucketed_base", True)  # noqa: B010
    if tensor._base is not None and tensor._base.numel() == tensor.numel():
        setattr(tensor._base, "_tpu_bucketed_base", True)  # noqa: B010
    return tensor


def _dynamic_slice_pad_1d_from_base(
    x: torch.Tensor, base: torch.Tensor, capacity: int, zero_tail: bool
) -> torch.Tensor | None:
    """Slice and pad a bucketed-base view with static XLA shape via `_dynamic_slice`."""
    if (
        not getattr(base, "_tpu_bucketed_base", False)
        or x.device.type != "tpu"
        or not hasattr(torch.ops, "tpu")
        or not hasattr(torch.ops.tpu, "_dynamic_slice")
    ):
        return None
    flat_base = base.reshape(-1) if base.ndim != 1 else base
    padded = F.pad(flat_base, (0, capacity))
    # Citrine C3: allocate scalar index directly on device.
    start_t = torch.tensor(x.storage_offset(), dtype=torch.int32, device=base.device)
    out = torch.ops.tpu._dynamic_slice(padded, [start_t], [capacity])
    if zero_tail:
        # Citrine C3: allocate runtime length and iota directly on device.
        n_t = torch.tensor(x.numel(), dtype=torch.int32, device=base.device)
        idx = torch.arange(capacity, dtype=torch.int32, device=base.device)
        out = torch.where(idx < n_t, out, out.new_zeros(()))
    sync_tpu_tensors([out])
    return mark_tpu_bucketed_base(out)


def _pad_1d_tpu_from_base(
    x: torch.Tensor, capacity: int, zero_tail: bool
) -> torch.Tensor | None:
    zp_base = getattr(x, "_tpu_zero_padded_base", None)
    if (
        isinstance(zp_base, torch.Tensor)
        and zp_base.ndim == 1
        and zp_base.dtype == x.dtype
        and zp_base.is_contiguous()
        and x.storage_offset() == 0
        and zp_base.numel() <= capacity
    ):
        if zp_base.numel() == capacity:
            return zp_base
        out = zp_base.new_zeros((capacity,))
        sync_tpu_tensors([out])
        out[: zp_base.numel()] = zp_base
        sync_tpu_tensors([out])
        return mark_tpu_bucketed_base(out)
    base = x._base
    if (
        base is None
        or base.dtype != x.dtype
        or not base.is_contiguous()
        or not x.is_contiguous()
        or x.storage_offset() + x.numel() > base.numel()
    ):
        return None
    b_len = base.numel()
    if (
        not zero_tail
        and base.ndim == 1
        and x.storage_offset() == 0
        and x.numel() <= b_len <= capacity
    ):
        if b_len == capacity:
            return base
        out = base.new_zeros((capacity,))
        sync_tpu_tensors([out])
        out[:b_len] = base
        sync_tpu_tensors([out])
        return mark_tpu_bucketed_base(out)
    return _dynamic_slice_pad_1d_from_base(x, base, capacity, zero_tail)


def mark_tpu_bucketed_cumsum(view: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Attach a bucketed cumsum backing tensor to a sliced view for zero-copy reuse."""
    setattr(view, "_tpu_bucketed_cumsum", base)  # noqa: B010
    return view


def pad_1d_tpu(
    x: torch.Tensor,
    capacity: int,
    *,
    fill_last: bool = False,
    zero_tail: bool = True,
) -> torch.Tensor:
    """Pad a 1-D tensor to ``capacity`` while avoiding XLA bool-mask fusion on TPU.

    Also materializes a ``storage_offset() == 0`` buffer on TPU so view offsets from
    upstream slices/splits are not baked into downstream compiled binaries. Mostly
    used to pad globally (after being locally padded on CPU).
    """
    n = x.numel()
    if capacity == n and (x.device.type != "tpu" or x.storage_offset() == 0):
        return x
    if capacity < n:
        raise ValueError(f"pad_1d_tpu: capacity ({capacity}) < numel ({n})")
    if x.device.type == "tpu":
        if not fill_last and n > 0:
            reused = _pad_1d_tpu_from_base(x, capacity, zero_tail)
            if reused is not None:
                return reused
        if fill_last and n > 0:
            bucketed_off: torch.Tensor | None = getattr(x, "_tpu_bucketed_cumsum", None)
            if (
                bucketed_off is not None
                and bucketed_off.numel() == capacity
                and bucketed_off.dtype == x.dtype
                and bucketed_off.storage_offset() == 0
            ):
                return bucketed_off
            out = x[-1:].expand(capacity).clone()
        else:
            out = x.new_zeros((capacity,))
        sync_tpu_tensors([out])
        if n > 0:
            out[:n] = x
        sync_tpu_tensors([out])
        return mark_tpu_bucketed_base(out)
    if fill_last and n > 0:
        return torch.cat([x, x[-1:].expand(capacity - n)])
    out = x.new_zeros((capacity,))
    if n > 0:
        out[:n] = x
    return out


def pad_2d_rows_tpu(
    x: torch.Tensor, capacity: int, *, zero_tail: bool = True
) -> torch.Tensor:
    """
    Pad dim 0 of a 2-D tensor to ``capacity`` rows, avoiding XLA bool-mask fusion.

    Mostly utilized for embedding outputs for the comms.
    """
    n_rows, cols = x.shape
    if capacity == n_rows and (x.device.type != "tpu" or x.storage_offset() == 0):
        return x
    if capacity < n_rows:
        raise ValueError(f"pad_2d_rows_tpu: capacity ({capacity}) < n_rows ({n_rows})")
    if x.device.type == "tpu" and not zero_tail and n_rows > 0:
        base = x._base
        if (
            base is not None
            and base.ndim == 2
            and base.dtype == x.dtype
            and base.shape[1] == cols
            and base.is_contiguous()
            and x.is_contiguous()
            and x.storage_offset() == 0
            and n_rows <= base.shape[0] <= capacity
        ):
            b_rows = base.shape[0]
            out = base.new_zeros((capacity, cols))
            sync_tpu_tensors([out])
            out[:b_rows] = base
            sync_tpu_tensors([out])
            return out
    out = x.new_zeros((capacity, cols))
    if x.device.type == "tpu":
        sync_tpu_tensors([out])
        if n_rows > 0:
            out[:n_rows] = x
        sync_tpu_tensors([out])
        return out
    if n_rows > 0:
        out[:n_rows] = x
    return out


class _ZeroCopyBucketSlice(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, num_rows: int) -> torch.Tensor:
        ctx.cap_rows = x.shape[0]
        return x[:num_rows]

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[torch.Tensor, None]:
        (grad_out,) = grad_outputs
        cap = ctx.cap_rows
        base = grad_out._base
        if (
            grad_out.device.type == "tpu"
            and base is not None
            and base.ndim == 2
            and base.dtype == grad_out.dtype
            and base.shape[1] == grad_out.shape[1]
            and base.is_contiguous()
            and grad_out.is_contiguous()
            and grad_out.storage_offset() == 0
            and base.shape[0] >= cap
        ):
            if base.shape[0] == cap:
                return base, None
            out = base[:cap].clone()
            sync_tpu_tensors([out])
            return out, None
        return pad_2d_rows_tpu(grad_out, cap), None


def slice_bucketed_rows_tpu(x: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Slice dim 0 of a bucket-padded 2-D tensor without dynamic ``slice_backward`` compiles."""
    if num_rows == x.shape[0]:
        return x
    if x.requires_grad and torch.is_grad_enabled():
        return cast(torch.Tensor, _ZeroCopyBucketSlice.apply(x, num_rows))
    return x[:num_rows]
