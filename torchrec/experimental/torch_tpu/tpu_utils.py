#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any, ParamSpec, TypeVar

import torch
from torchrec.pt2.checks import is_torchdynamo_compiling

_P = ParamSpec("_P")
_R = TypeVar("_R")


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


def pad_1d_tpu(
    x: torch.Tensor, capacity: int, *, fill_last: bool = False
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
        if fill_last and n > 0:
            out = x[-1:].expand(capacity).clone()
        else:
            out = x.new_zeros((capacity,))
        sync_tpu_tensors([out])
        if n > 0:
            out[:n] = x
        sync_tpu_tensors([out])
        return out
    if fill_last and n > 0:
        return torch.cat([x, x[-1:].expand(capacity - n)])
    out = x.new_zeros((capacity,))
    if n > 0:
        out[:n] = x
    return out


def pad_2d_rows_tpu(x: torch.Tensor, capacity: int) -> torch.Tensor:
    """
    Pad dim 0 of a 2-D tensor to ``capacity`` rows, avoiding XLA bool-mask fusion.

    Mostly utilized for embedding outputs for the comms.
    """
    n_rows, cols = x.shape
    if capacity == n_rows and (x.device.type != "tpu" or x.storage_offset() == 0):
        return x
    if capacity < n_rows:
        raise ValueError(f"pad_2d_rows_tpu: capacity ({capacity}) < n_rows ({n_rows})")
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
