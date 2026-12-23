#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Module-scoped work at forward entry in eager and compiled training."""

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
from torch.utils._pytree import tree_leaves
from torch.utils.hooks import RemovableHandle
from torchrec.distributed.train_pipeline.injection_utils import InjectionRegistry

_FORWARD_MARKERS: InjectionRegistry[Callable[[], None]] = InjectionRegistry(
    "_torchrec_forward_injection_callbacks"
)


def _dispatch(key: int) -> None:
    for callback in _FORWARD_MARKERS.callbacks(key):
        callback()


@torch.library.custom_op("torchrec_sdd::forward_trigger", mutates_args=())
def _forward_trigger(anchor: torch.Tensor, key: int) -> None:
    _dispatch(key)


@_forward_trigger.register_fake
def _fake_forward_trigger(anchor: torch.Tensor, key: int) -> None:
    return None


# The op has no result. Keep it in the graph and after the anchor's producer.
_register_effectful_op(
    torch.ops.torchrec_sdd.forward_trigger.default, _EffectType.ORDERED
)


def _install_trigger(
    target: nn.Module,
    fqn: str,
    key: int,
    callbacks: OrderedDict[int, Callable[[], None]],
) -> None:
    @torch._dynamo.dont_skip_tracing
    def trigger(
        module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        if not torch.compiler.is_compiling():
            if callbacks:
                _dispatch(key)
            return
        for arg in tree_leaves((args, kwargs)):
            if isinstance(arg, torch.Tensor):
                torch.ops.torchrec_sdd.forward_trigger(arg, key)
                return
        raise RuntimeError(
            f"Compiled forward injection at '{fqn}' needs a tensor input"
        )

    target.register_forward_pre_hook(trigger, with_kwargs=True)


def register_forward_injection_hook(
    model: nn.Module, fqn: str, callback: Callable[[], None]
) -> RemovableHandle:
    """Run ``callback`` before each call to the named module, in registration order.

    The FQN resolves relative to ``model`` at registration. The module keeps one
    marker across removal and re-registration so cached graphs see the current
    callbacks. Removing a handle removes only its callback. Register before
    compilation; the first tensor input anchors the compiled op. It is not a
    barrier for independent work. Callers own training, replay and step guards.

    If multiple instances share a forward implementation with different hooks,
    set ``torch._dynamo.config.skip_nnmodule_hook_guards=False`` before the
    first compilation, including unhooked instances. Otherwise a cached graph
    without the marker can be reused. CUDA graph replay does not rerun Python.
    """
    try:
        target = model.get_submodule(fqn)
    except AttributeError as exc:
        raise ValueError(f"Forward injection module '{fqn}' not found") from exc
    return _FORWARD_MARKERS.register(
        target,
        callback,
        lambda key, callbacks: _install_trigger(target, fqn, key, callbacks),
    )
