#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from collections.abc import Callable
from functools import cache
from inspect import signature

import torch
from parameterized import param, parameterized


@cache
def _tpu_is_available() -> bool:
    try:
        import torch_tpu  # pyrefly: ignore[missing-import]  # noqa: F401
    except ImportError:
        return False
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and callable(getattr(accelerator, "is_available", None)):
        if not accelerator.is_available():
            return False
        cur = accelerator.current_accelerator()
        return cur is not None and cur.type == "tpu"
    tpu = getattr(torch, "tpu", None)
    if tpu is None:
        return False
    is_available = getattr(tpu, "is_available", None)
    if callable(is_available):
        return bool(is_available())
    return bool(getattr(tpu, "available", False))


class parameterized_device(parameterized):
    """Apply the TPU skip to generated tests without changing their names."""

    @classmethod
    def param_as_standalone_func(
        cls, p: param, func: Callable[..., None], name: str
    ) -> Callable[..., None]:
        test = super().param_as_standalone_func(p, func, name)
        device = signature(func).bind(None, *p.args, **p.kwargs).arguments["device"]
        if device == "tpu":
            return unittest.skipIf(not _tpu_is_available(), "requires an attached TPU")(
                test
            )
        return test
