#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# The CPU cases allow the side-stream path on CPU, whose streams are no-ops,
# to check the plan and the step order; the GPU cases check real streams.

import copy
import unittest
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from unittest import mock

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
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
    gen = torch.Generator(device=device).manual_seed(seed)
    params = {
        f"{prefix}{i}": torch.nn.Parameter(
            torch.randn(shape, generator=gen, device=device)
        )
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
    generators: dict[torch.device, torch.Generator] = {}
    for _, opt in optims:
        for p in opt.params.values():
            if not p.requires_grad or p.numel() == 0:
                continue
            device = p.device
            gen = generators.get(device)
            if gen is None:
                gen = torch.Generator(device=device).manual_seed(seed)
                generators[device] = gen
            p.grad = torch.randn(p.shape, generator=gen, device=device) * 3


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
            lambda ps: torch.optim.SGD(ps, lr=0.1, foreach=True),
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
                f"{key} (shares a param or grad memory with an optimizer on the "
                "current stream)",
                log,
            )

    def test_shared_grad_memory_steps_on_the_current_stream(self) -> None:
        # Distinct params whose grads share memory; checked at every step.
        p = torch.nn.Parameter(torch.randn(4))
        q = torch.nn.Parameter(torch.randn(4))
        small = KeyedOptimizerWrapper(
            {"p": p}, lambda ps: torch.optim.AdamW(ps, lr=0.01, fused=True)
        )
        kept = KeyedOptimizerWrapper(
            {"q": q}, lambda ps: torch.optim.AdamW(ps, lr=0.01, fused=False)
        )
        combined = _combined([("small", small), ("kept", kept)], side_stream=True)
        p.grad, q.grad = torch.ones(4), torch.ones(4)
        small.step()
        kept.step()
        buf = torch.zeros(12)
        for p_grad, q_grad, on_side in [
            (buf[0:4], buf[2:6], False),  # overlap
            (buf[0:4], buf[4:8], True),  # adjacent, disjoint
            (buf[0:4], buf[0:8:2], False),  # a strided view that reaches into p's
        ]:
            with self.subTest(p_grad=p_grad.storage_offset(), q_grad=q_grad.stride()):
                p.grad, q.grad = p_grad, q_grad
                side, _ = combined._side_stream_plan()
                self.assertEqual(id(small) in side, on_side)

    def test_global_step_hooks_step_serially(self) -> None:
        handle = register_optimizer_step_post_hook(lambda *args: None)
        self.addCleanup(handle.remove)
        keys, log = self._plan(_model(torch.device("cpu"), seed=0))
        self.assertEqual(keys, [])
        self.assertIn("small_a (global step hooks are set)", log)

    def test_hooks_of_a_nested_combined_optimizer(self) -> None:
        inner = _adamw("n", [(3,)], torch.device("cpu"), 0)
        nested = CombinedOptimizer([("inner", inner)])
        self.assertFalse(keyed._has_step_hooks_at_any_level(nested))
        keyed._unwrap(inner).register_step_post_hook(lambda *args: None)
        self.assertTrue(keyed._has_step_hooks_at_any_level(nested))

    def test_logs_only_changes(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        with self.assertLogs(keyed.logger, level="INFO") as logs:
            for step in range(4):
                _set_grads(optims, seed=step)
                combined.step()
        # The first step initializes the state, then the plan stays.
        self.assertEqual(len(logs.output), 2)

    def test_logs_each_plan_once_when_grads_toggle(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        small_b = dict(optims)["small_b"]
        with self.assertLogs(keyed.logger, level="INFO") as logs:
            for step in range(8):
                _set_grads(optims, seed=step)
                if step % 2:
                    # A head that gets grads only on alternate batches.
                    for p in small_b.params.values():
                        p.grad = None
                combined.step()
        # State init, then two plans that alternate: each logged once.
        self.assertEqual(len(logs.output), 3)


class StepTest(_CpuSideStreamTest):
    def test_bitwise_equal_to_serial_step(self) -> None:
        cpu = torch.device("cpu")
        got, combined = _run(cpu, side_stream=True)
        want, _ = _run(cpu, side_stream=False)
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(_bits(g), _bits(w)))
        logged = combined._side_stream_logged
        assert logged is not None
        self.assertIn(("small_a", "small_b"), [side for side, _ in logged])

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

    def test_copy_plans_with_its_own_optimizers(self) -> None:
        optims = _model(torch.device("cpu"), seed=0)
        combined = _combined(optims, side_stream=True)
        for step in range(2):
            _set_grads(optims, seed=step)
            combined.step()
        copied = copy.deepcopy(combined)
        _set_grads(copied.optimizers, seed=2)
        side, _ = copied._side_stream_plan()
        keys = [key for key, opt in copied.optimizers if id(opt) in side]
        self.assertEqual(keys, ["small_a", "small_b"])
        copied.step()
        # Deepcopy must also leave the original wrappers able to step.
        _set_grads(optims, seed=2)
        combined.step()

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

    def test_hooked_step_is_ordered_with_side_steps(self) -> None:
        """A post-step hook of an optimizer on the current stream sees the
        update of an earlier side-stream optimizer, and a later side-stream
        optimizer updates only after the hook ran, as when stepping serially;
        here both streams are kept busy so that a missing wait shows. The
        hooked optimizer is also nested in a ``CombinedOptimizer``."""
        for nested in (False, True):
            with self.subTest(nested=nested):
                self._check_hooked_step_order(nested)

    def _check_hooked_step_order(self, nested: bool) -> None:
        gpu = torch.device("cuda")
        a = _adamw("a", [(7,)], gpu, 0)
        hooked = _adamw("h", [(5,)], gpu, 1)
        c = _adamw("c", [(6,)], gpu, 2)
        optims: List[Tuple[str, KeyedOptimizer]] = [
            ("a", a),
            ("hooked", CombinedOptimizer([("h", hooked)]) if nested else hooked),
            ("c", c),
        ]
        combined = _combined(optims, side_stream=True)
        _set_grads(optims, seed=0)
        combined.step()
        a_param = next(iter(a.params.values()))
        c_param = next(iter(c.params.values()))
        seen_a = torch.empty_like(a_param)
        seen_c = torch.empty_like(c_param)

        def hook(*args: Any) -> None:
            torch.cuda._sleep(50_000_000)
            seen_a.copy_(a_param)
            seen_c.copy_(c_param)

        keyed._unwrap(hooked).register_step_post_hook(hook)
        a_step = a.step

        def slow_a_step(*args: Any, **kwargs: Any) -> None:
            torch.cuda._sleep(50_000_000)
            a_step(*args, **kwargs)

        _set_grads(optims, seed=1)
        c_before = c_param.detach().clone()
        with mock.patch.object(a, "step", slow_a_step):
            plan, _ = combined._side_stream_plan()
            self.assertEqual(plan, {id(a), id(c)})
            combined.step()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(seen_a, a_param))
        self.assertTrue(torch.equal(seen_c, c_before))
        self.assertFalse(torch.equal(c_param, c_before))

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
