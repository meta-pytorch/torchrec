#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Maglev1F1B's input stream on a real single-rank stage and input driver.

Ordering is checked with host-released stream gates, not sleeps: work queued
behind a closed gate cannot run until the test opens it, so a read that is not
ordered after that work always sees the value from before it.
"""

import ctypes
import os
import threading
import unittest
from collections.abc import Callable, Iterator, Sequence
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn as nn
from torchrec.distributed.maglev.module import (
    Activations,
    ActivationSpec,
    MaglevLayer,
    MaglevModuleList,
)
from torchrec.distributed.maglev.pipeline import Maglev1F1B
from torchrec.distributed.maglev.stage import StageWrapper
from torchrec.test_utils.gpu import require_cuda_devices

WIDTH: int = 4
ROWS: int = 8
MICROBATCHES: int = 4
PASSES: int = 5
# Lazy kernel loading and first allocations can wait for the whole device,
# which never drains while a gate is closed, so the first passes run ungated.
WARMUP_PASSES: int = 2
MAX_GATES: int = 16
# Opens every gate if the host blocks behind one, so a broken case fails
# instead of hanging.
WATCHDOG_S: float = 60.0
_CU_STREAM_WAIT_VALUE_GEQ: int = 0


class _Gates:
    """Stream gates the host opens: ``cuStreamWaitValue32`` on device flags,
    released by ``cuStreamWriteValue32`` on a stream of their own."""

    def __init__(self, device: torch.device) -> None:
        lib = ctypes.CDLL("libcuda.so.1")
        self._wait = lib.cuStreamWaitValue32_v2
        self._write = lib.cuStreamWriteValue32_v2
        for fn in (self._wait, self._write):
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_uint32,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int
        self._device = device
        self._flags = torch.zeros(MAX_GATES, dtype=torch.int32, device=device)
        self._opener = torch.cuda.Stream(device=device)
        # The flags are zeroed on the current stream.
        self._opener.wait_stream(torch.cuda.current_stream(device))
        self._lock = threading.Lock()
        self._count = 0
        self._opened: set[int] = set()
        self.timed_out = False
        self._watchdog = threading.Timer(WATCHDOG_S, self._rescue)
        self._watchdog.daemon = True
        self._watchdog.start()

    def _ptr(self, index: int) -> int:
        return self._flags.data_ptr() + index * self._flags.element_size()

    def close(self) -> int:
        """Gate the current stream until :meth:`open`; return the gate."""
        with self._lock:
            index = self._count
            self._count += 1
            # After a rescue nothing is left to open later gates, so they stay open.
            if self.timed_out:
                self._opened.add(index)
                return index
        stream = torch.cuda.current_stream(self._device).cuda_stream
        result = self._wait(stream, self._ptr(index), 1, _CU_STREAM_WAIT_VALUE_GEQ)
        if result:
            raise RuntimeError(f"cuStreamWaitValue32 failed: CUresult {result}")
        return index

    def open(self, index: int) -> None:
        with self._lock:
            if index in self._opened:
                return
            self._opened.add(index)
        result = self._write(self._opener.cuda_stream, self._ptr(index), 1, 0)
        if result:
            raise RuntimeError(f"cuStreamWriteValue32 failed: CUresult {result}")

    def open_all(self) -> None:
        for index in range(self._count):
            self.open(index)

    def _rescue(self) -> None:
        with self._lock:
            self.timed_out = True
        self.open_all()

    def shut(self) -> None:
        self._watchdog.cancel()
        self.open_all()
        torch.cuda.synchronize(self._device)


class _Dense(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(WIDTH, WIDTH)

    def forward(
        self, pooled: torch.Tensor, value: torch.Tensor, incoming: Activations
    ) -> Activations:
        return (torch.tanh(self.linear(pooled)),)


class _Layer(MaglevLayer):
    def __init__(self) -> None:
        super().__init__(sparse=nn.Linear(WIDTH, WIDTH), dense=_Dense())

    def in_activation_specs(self) -> tuple[ActivationSpec, ...]:
        return ()

    def out_activation_specs(self) -> tuple[ActivationSpec, ...]:
        return (ActivationSpec(torch.Size([-1, WIDTH])),)

    def split_dense_input(
        self, layer_input: torch.Tensor, batch_size: int, num_microbatches: int
    ) -> list[torch.Tensor]:
        return list(layer_input.chunk(num_microbatches))


class _Model(MaglevModuleList):
    def get_batch_size(self, layer_inputs: Sequence[Any]) -> int:
        return layer_inputs[0].shape[0]

    def postproc(
        self, activations: Activations, layer_input: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (activations[0] - layer_input).square().sum(), activations[0]


def _batches() -> Iterator[list[torch.Tensor]]:
    """CPU microbatches, one per input-distribution round."""
    generator = torch.Generator().manual_seed(1)
    for _ in range(PASSES * MICROBATCHES):
        yield [torch.randn(ROWS // MICROBATCHES, WIDTH, generator=generator)]


class _MarkerReader(Maglev1F1B):
    """Reads a marker on the input stream each time it takes inputs.

    ``update_in_finish`` bumps the marker in ``_finish_sparse_pass``, the
    documented place; otherwise it bumps it after the optimizer step. Once
    ``gate_updates`` is set, each bump waits behind a closed gate.
    """

    def __init__(
        self, *args: Any, gates: _Gates, update_in_finish: bool, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.gates = gates
        self.update_in_finish = update_in_finish
        self.gate_updates = False
        self.update_gates: list[int] = []
        self.marker = torch.zeros((), device=self.stage.device)
        self.seen: list[torch.Tensor] = []

    def _bump(self) -> None:
        if self.gate_updates:
            self.update_gates.append(self.gates.close())
        self.marker.add_(1)

    def _take_inputs(self, dataloader_iter: Any, n: int) -> list[list[Any]]:
        inputs = super()._take_inputs(dataloader_iter, n)
        self.seen.append(self.marker.clone())
        return inputs

    def _finish_sparse_pass(self) -> None:
        if self.update_in_finish:
            self._bump()

    def progress(self, dataloader_iter: Iterator[Any]) -> torch.Tensor | None:
        result = super().progress(dataloader_iter)
        if not self.update_in_finish:
            self._bump()
        return result


class _OverlapProbe(Maglev1F1B):
    """Once ``gate_steps`` is set, each optimizer step waits behind a closed
    gate, and the next pass opens it only after its inputs are ready."""

    def __init__(self, *args: Any, gates: _Gates, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.gates = gates
        self.gate_steps = False
        self.step_gates: list[int] = []
        self.ready_while_step_gated: list[bool] = []
        self.optimizer.register_step_pre_hook(self._gate_step)

    def _gate_step(self, optimizer: torch.optim.Optimizer, *_: Any) -> None:
        if self.gate_steps:
            self.step_gates.append(self.gates.close())

    def _take_inputs(self, dataloader_iter: Any, n: int) -> list[list[Any]]:
        inputs = super()._take_inputs(dataloader_iter, n)
        if self.step_gates:
            ready = torch.cuda.Event()
            ready.record()
            # Returns only once the inputs are ready. If they wait for the
            # gated step, only the watchdog's opening returns it.
            ready.synchronize()
            self.ready_while_step_gated.append(not self.gates.timed_out)
            self.gates.open(self.step_gates[-1])
        return inputs


class _BumpInBackward(torch.autograd.Function):
    """Bumps a marker in its backward, as a TBE fused optimizer updates its
    tables in the lookup's backward."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, marker: torch.Tensor) -> torch.Tensor:
        ctx.marker = marker
        return weight * 1

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None]:
        ctx.marker.add_(1)
        return grad_outputs[0], None


class _FusedLookup(Maglev1F1B):
    """The APS ``FusedSparsePass`` shape: a lookup with autograd while taking
    inputs, and the update applied by entering the lookup's backward once,
    after the step (``backward_in_finish=False``) or in
    ``_finish_sparse_pass``. Once ``gate_steps`` is set, the step waits behind
    a gate."""

    def __init__(
        self, *args: Any, gates: _Gates, backward_in_finish: bool, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.gates = gates
        self.backward_in_finish = backward_in_finish
        self.gate_steps = False
        self.step_gates: list[int] = []
        device = self.stage.device
        self.marker = torch.zeros((), device=device)
        self.weight = torch.ones((), device=device, requires_grad=True)
        self.root: torch.Tensor | None = None
        self.seen: list[torch.Tensor] = []
        self.inputs_ready: list[torch.cuda.Event] = []
        self.optimizer.register_step_pre_hook(self._gate_step)

    def _gate_step(self, optimizer: torch.optim.Optimizer, *_: Any) -> None:
        if self.gate_steps:
            self.step_gates.append(self.gates.close())

    def _take_inputs(self, dataloader_iter: Any, n: int) -> list[list[Any]]:
        inputs = super()._take_inputs(dataloader_iter, n)
        self.seen.append(self.marker.clone())
        self.root = _BumpInBackward.apply(self.weight, self.marker)
        ready = torch.cuda.Event()
        ready.record()
        self.inputs_ready.append(ready)
        return inputs

    def _enter_backward(self) -> None:
        root = self.root
        assert root is not None
        torch.autograd.backward([root], [torch.ones_like(root)])
        self.root = None

    def _finish_sparse_pass(self) -> None:
        if self.backward_in_finish:
            self._enter_backward()

    def progress(self, dataloader_iter: Iterator[Any]) -> torch.Tensor | None:
        result = super().progress(dataloader_iter)
        if not self.backward_in_finish:
            self._enter_backward()
        return result


class _ConsumerLog(Maglev1F1B):
    """Copies each microbatch input as the dense stream reads it, without
    holding the input itself, so the pass frees its receive buffers."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: list[torch.Tensor] = []

    def _forward_micro(self, stage_input: Sequence[Any], fwd_idx: int) -> None:
        self.read.append(stage_input[0].clone())
        super()._forward_micro(stage_input, fwd_idx)


class _Serial(Maglev1F1B):
    """The same schedule with its inputs taken on the current stream."""

    def _input_stream_for_pass(self) -> torch.cuda.Stream | None:
        return None


class InputStreamRealStageTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        require_cuda_devices(1)
        # Both serialize the gate opener behind the closed gate.
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            raise unittest.SkipTest("deadlocks with CUDA_LAUNCH_BLOCKING=1")
        if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS") == "1":
            raise unittest.SkipTest("deadlocks with CUDA_DEVICE_MAX_CONNECTIONS=1")
        self.device = torch.device("cuda", 0)
        torch.cuda.set_device(self.device)
        dist.init_process_group(
            backend="cpu:gloo,cuda:nccl",
            rank=0,
            world_size=1,
            store=dist.HashStore(),
        )
        self.addCleanup(dist.destroy_process_group)
        self.gates = _Gates(self.device)
        self.addCleanup(self.gates.shut)

    def _schedule(self, cls: type[Maglev1F1B], **kwargs: Any) -> Maglev1F1B:
        torch.manual_seed(0)
        model = _Model([_Layer()]).to(self.device)
        stage = StageWrapper(model, [1], 1).to(self.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
        return cls(stage, optimizer, MICROBATCHES, **kwargs)

    def _warm_up(self, schedule: Maglev1F1B, batches: Iterator[Any]) -> None:
        for _ in range(WARMUP_PASSES):
            schedule.progress(batches)
        torch.cuda.synchronize(self.device)

    def _marker_reads(self, update_in_finish: bool) -> list[int]:
        schedule = self._schedule(
            _MarkerReader, gates=self.gates, update_in_finish=update_in_finish
        )
        assert isinstance(schedule, _MarkerReader)
        batches = _batches()
        self._warm_up(schedule, batches)
        schedule.gate_updates = True
        for _ in range(PASSES - WARMUP_PASSES):
            schedule.progress(batches)
            # The newest update stays gated while the next pass takes inputs.
            for index in schedule.update_gates[:-1]:
                self.gates.open(index)
        self.gates.open_all()
        torch.cuda.synchronize(self.device)
        self.assertFalse(self.gates.timed_out, "the host blocked behind a gate")
        return [int(value.item()) for value in schedule.seen]

    def test_inputs_see_the_update_made_in_finish_sparse_pass(self) -> None:
        self.assertEqual(self._marker_reads(update_in_finish=True), [0, 1, 2, 3, 4])

    def test_inputs_are_ready_while_the_previous_step_is_gated(self) -> None:
        schedule = self._schedule(_OverlapProbe, gates=self.gates)
        assert isinstance(schedule, _OverlapProbe)
        batches = _batches()
        self._warm_up(schedule, batches)
        schedule.gate_steps = True
        for _ in range(PASSES - WARMUP_PASSES):
            schedule.progress(batches)

        self.assertEqual(schedule.ready_while_step_gated, [True, True])

    def test_an_update_in_finish_sparse_pass_lets_the_next_lookups_overlap_the_step(
        self,
    ) -> None:
        # The APS shape: the lookup's backward runs in
        # _finish_sparse_pass, so the next lookups wait for it but not the step.
        schedule = self._schedule(
            _FusedLookup, gates=self.gates, backward_in_finish=True
        )
        assert isinstance(schedule, _FusedLookup)
        batches = _batches()
        self._warm_up(schedule, batches)
        schedule.gate_steps = True
        ready_while_step_gated: list[bool] = []
        for _ in range(PASSES - WARMUP_PASSES):
            schedule.progress(batches)
            if len(schedule.step_gates) > 1:
                # Returns only once the inputs are ready; if they wait for the
                # gated step, only the watchdog's opening returns it.
                schedule.inputs_ready[-1].synchronize()
                ready_while_step_gated.append(not self.gates.timed_out)
            for index in schedule.step_gates[:-1]:
                self.gates.open(index)
        self.gates.open_all()
        torch.cuda.synchronize(self.device)

        self.assertEqual([int(v.item()) for v in schedule.seen], [0, 1, 2, 3, 4])
        self.assertEqual(ready_while_step_gated, [True, True])

    def _reads_after_switching_dense_stream(self, switch: bool) -> list[bool]:
        schedule = self._schedule(_ConsumerLog)
        assert isinstance(schedule, _ConsumerLog)
        sent = [batch[0] for batch in _batches()]
        batches = iter([[value] for value in sent])
        self._warm_up(schedule, batches)
        first = torch.cuda.current_stream(self.device)
        later = torch.cuda.Stream(device=self.device) if switch else first
        later.wait_stream(first)
        with torch.cuda.stream(later):
            # The pass reads its inputs behind the gate, after the next pass's
            # input distribution has run.
            gate = self.gates.close()
            schedule.progress(batches)
            schedule.progress(batches)
        self.gates.open(gate)
        torch.cuda.synchronize(self.device)

        self.assertFalse(self.gates.timed_out, "the host blocked behind a gate")
        start = WARMUP_PASSES * MICROBATCHES
        return [
            torch.equal(schedule.read[index].cpu(), sent[index])
            for index in range(start, start + MICROBATCHES)
        ]

    def test_receive_buffers_outlive_reads_on_the_first_dense_stream(self) -> None:
        self.assertEqual(
            self._reads_after_switching_dense_stream(switch=False),
            [True] * MICROBATCHES,
        )

    def test_receive_buffers_outlive_reads_on_a_later_dense_stream(self) -> None:
        self.assertEqual(
            self._reads_after_switching_dense_stream(switch=True),
            [True] * MICROBATCHES,
        )

    def test_trains_like_the_same_schedule_on_the_current_stream(self) -> None:
        serial = self._schedule(_Serial)
        overlapped = self._schedule(Maglev1F1B)

        for schedule in (serial, overlapped):
            batches = _batches()
            for _ in range(PASSES):
                schedule.progress(batches)
        torch.cuda.synchronize(self.device)

        for (name, actual), expected in zip(
            overlapped.stage.module.named_parameters(),
            serial.stage.module.parameters(),
        ):
            torch.testing.assert_close(actual, expected, msg=name)

    def test_the_next_inputs_are_staged_and_launched_on_the_input_stream(
        self,
    ) -> None:
        schedule = self._schedule(Maglev1F1B)
        driver = schedule.stage._input_driver
        used: list[tuple[str, torch.cuda.Stream]] = []

        def recorded(name: str, step: Callable[..., None]) -> Callable[..., None]:
            def record(*args: Any) -> None:
                used.append((name, torch.cuda.current_stream(self.device)))
                step(*args)

            return record

        batches = _batches()
        with (
            patch.object(driver, "prepare", recorded("prepare", driver.prepare)),
            patch.object(driver, "launch", recorded("launch", driver.launch)),
        ):
            for _ in range(2):
                schedule.progress(batches)
        torch.cuda.synchronize(self.device)

        input_stream = schedule._input_stream
        self.assertIsNotNone(input_stream)
        self.assertNotEqual(input_stream, torch.cuda.current_stream(self.device))
        self.assertEqual(
            used, [("prepare", input_stream), ("launch", input_stream)] * 2
        )
