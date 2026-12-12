#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# The CPU cases allow the side-stream path on CPU, whose streams are no-ops,
# to check the plan and the step order; the GPU cases check real streams.

import unittest
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from unittest import mock

import torch
from torchrec.optim import keyed
from torchrec.optim.clipping import GradientClipping, GradientClippingOptimizer
from torchrec.optim.keyed import (
    CombinedOptimizer,
    KeyedOptimizer,
    KeyedOptimizerWrapper,
)
from torchrec.optim.warmup import WarmupOptimizer, WarmupPolicy, WarmupStage


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _adamw(
    prefix: str,
    shapes: List[Tuple[int, ...]],
    device: torch.device,
    seed: int,
    fused: bool = True,
) -> KeyedOptimizerWrapper:
    gen = torch.Generator().manual_seed(seed)
    params = {
        f"{prefix}{i}": torch.nn.Parameter(torch.randn(shape, generator=gen).to(device))
        for i, shape in enumerate(shapes)
    }
    return KeyedOptimizerWrapper(
        params,
        lambda ps: torch.optim.AdamW(ps, lr=0.01, weight_decay=0.1, fused=fused),
    )


def _clipped(opt: KeyedOptimizer) -> GradientClippingOptimizer:
    return GradientClippingOptimizer(
        opt, clipping=GradientClipping.NORM, max_gradient=0.5
    )


def _warmup(opt: KeyedOptimizer) -> WarmupOptimizer:
    return WarmupOptimizer(
        opt,
        [WarmupStage(policy=WarmupPolicy.LINEAR, max_iters=3, value=0.5)],
        lr=0.01,
    )


def _model(device: torch.device, seed: int) -> List[Tuple[str, KeyedOptimizer]]:
    """Two small optimizers, one big one (above a patched threshold of 1000
    elements) and one non-fused one."""
    return [
        ("small_a", _clipped(_adamw("a", [(10, 7), (13,)], device, seed))),
        ("big", _clipped(_adamw("b", [(40, 30), (7,)], device, seed + 1))),
        ("small_b", _warmup(_clipped(_adamw("c", [(5,), (3, 3)], device, seed + 2)))),
        ("plain", _adamw("d", [(6,)], device, seed + 3, fused=False)),
    ]


def _set_grads(optims: List[Tuple[str, KeyedOptimizer]], seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    for _, opt in optims:
        for p in opt.params.values():
            if p.requires_grad and p.numel() > 0:
                p.grad = torch.randn(p.shape, generator=gen).to(p.device) * 3


def _state(optims: List[Tuple[str, KeyedOptimizer]]) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []
    for _, opt in optims:
        inner = keyed._unwrap(opt)
        for group in inner.param_groups:
            for p in group["params"]:
                tensors.append(p.detach())
                if p.grad is not None:
                    tensors.append(p.grad)
                tensors += [t for t in inner.state[p].values() if torch.is_tensor(t)]
        if isinstance(opt, GradientClippingOptimizer):
            norm = opt.last_total_grad_norm
            if norm is not None:
                tensors.append(norm)
    return tensors


def _combined(
    optims: List[Tuple[str, KeyedOptimizer]], side_stream: bool = False
) -> CombinedOptimizer:
    items: List[Union[KeyedOptimizer, Tuple[str, KeyedOptimizer]]] = list(optims)
    return CombinedOptimizer(items, side_stream_small_optimizers=side_stream)


def _run(
    device: torch.device, side_stream: bool, steps: int = 4
) -> Tuple[List[torch.Tensor], CombinedOptimizer]:
    optims = _model(device, seed=0)
    combined = _combined(optims, side_stream)
    for step in range(steps):
        _set_grads(optims, seed=step)
        combined.step()
    return _state(optims), combined


def _recorder(
    key: str, step: Callable[..., None], on_step: Callable[[str], None]
) -> Callable[..., None]:
    def record(*args: Any, **kwargs: Any) -> None:
        on_step(key)
        step(*args, **kwargs)

    return record


def _record_steps(
    stack: ExitStack,
    optims: List[Tuple[str, KeyedOptimizer]],
    on_step: Callable[[str], None],
) -> None:
    """Calls ``on_step(key)`` at the start of each optimizer's step."""
    for key, opt in optims:
        stack.enter_context(
            mock.patch.object(opt, "step", _recorder(key, opt.step, on_step))
        )


class _CpuSideStreamTest(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(keyed, "_SIDE_STREAM_DEVICE_TYPES", ("cuda", "cpu")),
            mock.patch.object(keyed, "_SIDE_STREAM_MAX_NUMEL", 1000),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class DefaultTest(unittest.TestCase):
    def test_default_steps_serially(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims)
        _set_grads(optims, seed=0)
        with mock.patch.object(CombinedOptimizer, "_side_stream_plan") as plan:
            combined.step()
        plan.assert_not_called()

    def test_instance_from_before_the_option_steps_serially(self) -> None:
        # An optimizer unpickled from before the option lacks its attributes.
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims)
        for name in ("_side_stream_small_optimizers", "_side_stream_logged"):
            del combined.__dict__[name]
        _set_grads(optims, seed=0)
        with mock.patch.object(CombinedOptimizer, "_side_stream_plan") as plan:
            combined.step()
        plan.assert_not_called()

    def test_cpu_is_not_a_supported_device_type(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        _set_grads(optims, seed=0)
        combined.step()
        _set_grads(optims, seed=1)
        with mock.patch.object(
            CombinedOptimizer, "_step_with_side_stream"
        ) as side, self.assertLogs(keyed.logger, level="INFO") as logs:
            combined.step()
        side.assert_not_called()
        self.assertIn("small_a (cpu is not a supported device type)", logs.output[0])


class PlanTest(_CpuSideStreamTest):
    def _plan(
        self, optims: List[Tuple[str, KeyedOptimizer]], initialized: bool = True
    ) -> Tuple[List[str], str]:
        combined = _combined(optims, side_stream=True)
        if initialized:
            _set_grads(optims, seed=0)
            for _, opt in optims:
                opt.step()
        _set_grads(optims, seed=1)
        with self.assertLogs(keyed.logger, level="INFO") as logs:
            side, _ = combined._side_stream_plan()
        keys = [key for key, opt in optims if id(opt) in side]
        return keys, logs.output[0]

    def test_eligible_and_kept(self) -> None:
        keys, log = self._plan(_model(torch.device("cpu"), seed=0))
        self.assertEqual(keys, ["small_a", "small_b"])
        self.assertIn("2 optimizers (small_a, small_b; 97 elements)", log)
        self.assertIn("big (at least 1000 elements)", log)
        self.assertIn("plain (AdamW is not a fused torch Adam(W))", log)

    def test_state_not_initialized(self) -> None:
        keys, log = self._plan(_model(torch.device("cpu"), seed=0), initialized=False)
        self.assertEqual(keys, [])
        self.assertIn("small_a (its state is not initialized yet)", log)

    def test_wrappers(self) -> None:
        cpu = torch.device("cpu")

        class Subclass(GradientClippingOptimizer):
            pass

        nested = CombinedOptimizer([("x", _adamw("x", [(3,)], cpu, 0))])
        # No clipping, so that the step does not reduce over the fake group.
        sharded = GradientClippingOptimizer(_adamw("s", [(3,)], cpu, 1))
        sharded._sharded_params = {(mock.MagicMock(),): []}
        keys, log = self._plan(
            [
                ("subclass", Subclass(_adamw("u", [(3,)], cpu, 2))),
                ("nested", nested),
                ("sharded", sharded),
                ("bare", _adamw("e", [(3,)], cpu, 3)),
            ],
        )
        self.assertEqual(keys, ["bare"])
        self.assertIn("subclass (Subclass is not a known stream-safe wrapper)", log)
        self.assertIn("nested (CombinedOptimizer is not a known stream-safe", log)
        self.assertIn("sharded (clipping sharded params runs collectives)", log)

    def test_inner_optimizers(self) -> None:
        cpu = torch.device("cpu")
        sgd = KeyedOptimizerWrapper(
            {"g": torch.nn.Parameter(torch.ones(3))},
            lambda ps: torch.optim.SGD(ps, lr=0.1),
        )
        hooked = _adamw("h", [(3,)], cpu, 0)
        keyed._unwrap(hooked).register_step_post_hook(lambda *args: None)
        sparse = _adamw("p", [(3,)], cpu, 1)
        keys, log = self._plan(
            [("sgd", sgd), ("hooked", hooked), ("sparse", sparse)],
        )
        self.assertEqual(keys, ["sparse"])
        self.assertIn("sgd (SGD is not a fused torch Adam(W))", log)
        self.assertIn("hooked (it has step hooks)", log)
        sparse_param = next(iter(sparse.params.values()))
        sparse_param.grad = torch.ones(3).to_sparse()
        with self.assertLogs(keyed.logger, level="INFO") as logs:
            CombinedOptimizer(
                [("sparse", sparse)], side_stream_small_optimizers=True
            )._side_stream_plan()
        self.assertIn("a param or grad is not a plain dense tensor", logs.output[0])

    def test_shared_params_step_on_the_current_stream(self) -> None:
        p = torch.nn.Parameter(torch.randn(3))
        q = torch.nn.Parameter(torch.randn(4))

        def adamw(params: Dict[str, torch.Tensor], fused: bool) -> KeyedOptimizer:
            return KeyedOptimizerWrapper(
                params, lambda ps: torch.optim.AdamW(ps, lr=0.01, fused=fused)
            )

        # "kept" steps on the current stream and shares p with small_a, which
        # then steps there too, and so does small_c, which shares q with it.
        keys, log = self._plan(
            [
                ("small_a", adamw({"p": p, "q": q}, fused=True)),
                ("kept", adamw({"p": p}, fused=False)),
                ("small_c", adamw({"q": q}, fused=True)),
                ("bare", _adamw("e", [(3,)], torch.device("cpu"), 3)),
            ],
        )
        self.assertEqual(keys, ["bare"])
        for key in ("small_a", "small_c"):
            self.assertIn(
                f"{key} (shares a param with an optimizer on the current stream)",
                log,
            )

    def test_logs_only_changes(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        with self.assertLogs(keyed.logger, level="INFO") as logs:
            for step in range(4):
                _set_grads(optims, seed=step)
                combined.step()
        # The first step initializes the state, then the plan stays.
        self.assertEqual(len(logs.output), 2)


class StepTest(_CpuSideStreamTest):
    def test_bitwise_equal_to_serial_step(self) -> None:
        cpu = torch.device("cpu")
        got, combined = _run(cpu, side_stream=True)
        want, _ = _run(cpu, side_stream=False)
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(_bits(g), _bits(w)))
        self.assertEqual(
            combined._side_stream_logged, (("small_a", "small_b"), mock.ANY)
        )

    def test_keeps_step_order(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        order: List[str] = []
        _set_grads(optims, seed=0)
        combined.step()
        _set_grads(optims, seed=1)
        with ExitStack() as stack:
            _record_steps(stack, optims, order.append)
            side = stack.enter_context(
                mock.patch.object(
                    CombinedOptimizer,
                    "_step_with_side_stream",
                    wraps=combined._step_with_side_stream,
                )
            )
            combined.step()
        side.assert_called_once()
        self.assertEqual(order, ["small_a", "big", "small_b", "plain"])

    def test_closure_steps_serially(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        for step in range(2):
            _set_grads(optims, seed=step)
            with mock.patch.object(CombinedOptimizer, "_side_stream_plan") as plan:
                combined.step(closure=lambda: None)
            plan.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class GpuStepTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(keyed, "_SIDE_STREAM_MAX_NUMEL", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_bitwise_equal_to_serial_step(self) -> None:
        gpu = torch.device("cuda")
        got, _ = _run(gpu, side_stream=True, steps=6)
        want, _ = _run(gpu, side_stream=False, steps=6)
        torch.cuda.synchronize()
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(_bits(g), _bits(w)))

    def test_small_optimizers_run_on_the_side_stream(self) -> None:
        gpu = torch.device("cuda")
        optims = _model(gpu, seed=0)
        combined = _combined(optims, side_stream=True)
        _set_grads(optims, seed=0)
        combined.step()
        streams: Dict[str, Optional[int]] = {}

        def on_step(key: str) -> None:
            streams[key] = torch.cuda.current_stream().stream_id

        _set_grads(optims, seed=1)
        current = torch.cuda.current_stream().stream_id
        with ExitStack() as stack:
            _record_steps(stack, optims, on_step)
            combined.step()
        self.assertEqual(torch.cuda.current_stream().stream_id, current)
        side = keyed._SIDE_STREAMS[
            torch.device("cuda", torch.cuda.current_device())
        ].stream_id
        self.assertEqual(streams["small_a"], side)
        self.assertEqual(streams["small_b"], side)
        self.assertEqual(streams["big"], current)
        self.assertEqual(streams["plain"], current)
