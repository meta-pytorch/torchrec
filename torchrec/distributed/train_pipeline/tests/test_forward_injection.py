#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import gc
import unittest
import weakref

import torch
from torch import nn
from torchrec.distributed.train_pipeline.forward_injection import (
    register_forward_injection_hook,
)


class _Twice(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 2)

    @torch._dynamo.dont_skip_tracing
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(self.layer(input=x))


class ForwardInjectionTest(unittest.TestCase):
    def test_same_fqn_on_independent_models_and_self_removal(self) -> None:
        left, right = _Twice(), _Twice()
        events: list[str] = []

        def once() -> None:
            events.append("once")
            first.remove()

        first = register_forward_injection_hook(left, "layer", once)
        second = register_forward_injection_hook(
            left, "layer", lambda: events.append("left")
        )
        register_forward_injection_hook(right, "layer", lambda: events.append("right"))
        left.layer.register_forward_hook(lambda *_: events.append("body"))
        x = torch.ones(2)
        left(x)
        right(x)
        self.assertEqual(
            events, ["once", "left", "body", "left", "body", "right", "right"]
        )
        second.remove()
        events.clear()
        left(x)
        self.assertEqual(events, ["body", "body"])

    def test_compiled_reregistration_and_parameter_swap(self) -> None:
        model = _Twice()
        x = torch.ones(2, requires_grad=True)
        expected = model(x)
        grad = torch.autograd.grad(expected.sum(), x)[0]
        calls: list[str] = []
        old = register_forward_injection_hook(model, "layer", lambda: calls.append("a"))
        other = register_forward_injection_hook(
            model, "layer", lambda: calls.append("b")
        )
        model.layer.weight = nn.Parameter(model.layer.weight.detach().clone())
        compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
        y = compiled(x)
        self.assertEqual(calls, ["a", "b", "a", "b"])
        calls.clear()
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], grad)
        self.assertEqual(calls, [])
        old.remove()
        compiled(x)
        self.assertEqual(calls, ["b", "b"])
        other.remove()
        calls.clear()
        compiled(x)
        self.assertEqual(calls, [])
        register_forward_injection_hook(model, "layer", lambda: calls.append("new"))
        old.remove()
        compiled(x)
        self.assertEqual(calls, ["new", "new"])

    def test_compiled_same_fqn_isolated_across_models(self) -> None:
        # An unguarded graph from the first instance may omit the marker entirely.
        with torch._dynamo.config.patch(skip_nnmodule_hook_guards=False):
            x = torch.ones(2)
            left, right = _Twice(), _Twice()
            calls: list[str] = []
            baseline = torch.compile(_Twice(), backend="aot_eager", fullgraph=True)
            baseline(x)
            register_forward_injection_hook(left, "layer", lambda: calls.append("a"))
            register_forward_injection_hook(right, "layer", lambda: calls.append("b"))
            run_left = torch.compile(left, backend="aot_eager", fullgraph=True)
            run_right = torch.compile(right, backend="aot_eager", fullgraph=True)
            run_left(x)
            run_right(x)
            baseline(x)
            run_left(x)
            self.assertEqual(calls, ["a", "a", "b", "b", "a", "a"])

    def test_unknown_module(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            register_forward_injection_hook(_Twice(), "missing", lambda: None)

    def test_module_with_callback_cycle_is_collectible(self) -> None:
        def install() -> weakref.ReferenceType[nn.Module]:
            model = _Twice()
            register_forward_injection_hook(model, "layer", lambda: model.zero_grad())
            return weakref.ref(model.layer)

        ref = install()
        gc.collect()
        self.assertIsNone(ref())
