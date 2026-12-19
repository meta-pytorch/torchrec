#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Installs the forwarding wrapper around the native CUDA caching allocator."""

import functools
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


@functools.cache
def _ops() -> Any:  # torch.ops namespaces are untyped
    torch.ops.load_library(
        "//torchrec/experimental/memory_plan/csrc:forwarding_allocator"
    )
    return torch.ops.torchrec_memory_plan_fwd


def available() -> bool:
    """Whether the native extension loads. TorchRec's open-source build doesn't
    compile it yet, so outside fbcode the forwarding allocator is unavailable."""
    try:
        _ops()
    except OSError:
        return False
    return True


class InstallResult(IntEnum):
    INSTALLED = 0
    ALREADY_INSTALLED = 1
    REFUSED_INITIALIZED = 2
    REFUSED_BACKEND = 3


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
    return InstallResult(_ops().install(allow_after_init))


def is_installed() -> bool:
    return _ops().is_installed()


def registry_is_wrapper() -> bool:
    return _ops().registry_is_wrapper()


def counters() -> dict[str, int]:
    values = _ops().counters()
    return dict(zip(COUNTER_NAMES, values))


def bench_alloc_free(nbytes: int, iters: int, use_data_ptr: bool) -> float:
    """Mean ns per alloc+free through the current CUDA allocator."""
    return _ops().bench_alloc_free(nbytes, iters, use_data_ptr)
