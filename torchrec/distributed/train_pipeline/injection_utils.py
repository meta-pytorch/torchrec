#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Module-local callback tables for injection markers in compiled graphs."""

import itertools
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

from torch import nn
from torch.utils.hooks import RemovableHandle

_Callback = TypeVar("_Callback", bound=Callable[..., None])
_next_key: Iterator[int] = itertools.count()


class InjectionRegistry(Generic[_Callback]):
    """Keep a stable graph key per module and one removable handle per callback.

    The module owns the callbacks, not the registry: even a callback that holds
    its pipeline alive leaves a collectible cycle. Each direction uses a
    separate registry and module attribute.
    """

    def __init__(self, attribute: str) -> None:
        self._attribute = attribute
        self._owners: weakref.WeakValueDictionary[int, nn.Module] = (
            weakref.WeakValueDictionary()
        )

    def register(
        self,
        owner: nn.Module,
        callback: _Callback,
        install: Callable[[int, OrderedDict[int, _Callback]], None],
    ) -> RemovableHandle:
        """Install the marker once, even across detach and reattach."""
        callbacks: OrderedDict[int, _Callback] | None = owner.__dict__.get(
            self._attribute
        )
        if callbacks is None:
            callbacks = OrderedDict()
            key = next(_next_key)
            install(key, callbacks)
            setattr(owner, self._attribute, callbacks)
            self._owners[key] = owner
        handle = RemovableHandle(callbacks)
        callbacks[handle.id] = callback
        return handle

    def callbacks(self, key: int) -> list[_Callback]:
        """Snapshot in registration order; a hook can remove itself during dispatch."""
        owner = self._owners.get(key)
        if owner is None:
            return []
        callbacks: OrderedDict[int, _Callback] = owner.__dict__[self._attribute]
        return list(callbacks.values())
