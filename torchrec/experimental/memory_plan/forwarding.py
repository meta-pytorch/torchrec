#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Installs the forwarding wrapper around the native CUDA caching allocator.

Its native bindings aren't part of the TorchRec wheel build yet: for this first
rollout the runtime is fbcode-only, and ``ops()`` says so where they are missing.
"""

import functools
import os
from enum import IntEnum
from typing import Any

import torch

COUNTER_NAMES: tuple[str, ...] = (
    "allocate",
    "raw_alloc",
    "raw_delete",
    "record_stream",
    "empty_cache",
    "begin_allocate_to_pool",
)


# A build that packages the bindings next to this module (e.g. a wheel).
_PACKAGED_LIBRARY = "_memory_plan_ops.so"
# Inside fbcode, the Buck target of the bindings.
_BUCK_LIBRARY = "//torchrec/experimental/memory_plan/csrc:ops"  # @dep=//torchrec/experimental/memory_plan/csrc:ops
# Selects the planned allocator, shaped like PYTORCH_CUDA_ALLOC_CONF's backend.
BACKEND_ENV = "TORCHREC_CUDA_ALLOC_BACKEND"


@functools.cache
def ops() -> Any:  # torch.ops namespaces are untyped
    """The native bindings. The TorchRec wheel doesn't build them yet, so the
    planned allocator runtime is fbcode-only for this first rollout; the
    pure-Python planner needs no extension."""
    packaged = os.path.join(os.path.dirname(__file__), _PACKAGED_LIBRARY)
    try:
        torch.ops.load_library(packaged if os.path.exists(packaged) else _BUCK_LIBRARY)
    except OSError as e:
        raise RuntimeError(
            f"TorchRec's native memory plan extension ({_PACKAGED_LIBRARY}) is "
            "not built in this install, so the forwarding and planned allocators "
            "are unavailable; for now they run only in builds that package it. "
            "Planning from snapshots (memory_plan.planner) needs no extension."
        ) from e
    return torch.ops.torchrec_memory_plan_fwd


def available() -> bool:
    """Whether the native extension loads. TorchRec's open-source build doesn't
    compile it yet, so outside fbcode the forwarding allocator is unavailable."""
    try:
        ops()
    except RuntimeError:
        return False
    return True


class InstallResult(IntEnum):
    INSTALLED = 0
    ALREADY_INSTALLED = 1
    REFUSED_INITIALIZED = 2
    REFUSED_BACKEND = 3
    NOT_REQUESTED = 4


def install(allow_after_init: bool = False) -> InstallResult:
    """Make the forwarding wrapper the process CUDA allocator.

    Only the native caching allocator is wrapped (another selected backend is
    refused). Call during single-threaded startup, before anything touches
    CUDA; once the allocator has initialized it is refused unless
    ``allow_after_init`` is set.
    A late install leaves the c10 allocator registry alone (it is not safe to
    write while other threads read it), so ``c10::GetAllocator`` callers keep
    the wrapped allocator.
    """
    return InstallResult(ops().install(allow_after_init))


def install_from_env() -> InstallResult:
    """Install the forwarding wrapper if ``TORCHREC_CUDA_ALLOC_BACKEND=planned``
    (after initialization too, as ``install(allow_after_init=True)``);
    ``NOT_REQUESTED`` otherwise."""
    return InstallResult(ops().install_from_env())


def is_installed() -> bool:
    return ops().is_installed()


def registry_is_wrapper() -> bool:
    return ops().registry_is_wrapper()


def counters() -> dict[str, int]:
    values = ops().counters()
    return dict(zip(COUNTER_NAMES, values))


def bench_alloc_free(nbytes: int, iters: int, use_data_ptr: bool) -> float:
    """Mean ns per alloc+free through the current CUDA allocator."""
    return ops().bench_alloc_free(nbytes, iters, use_data_ptr)
