#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import unittest
from typing import Any, cast, List, Optional, Tuple, Type
from unittest.mock import MagicMock, patch

import torch
from torchrec.distributed.dist_data import _PrefetchedKJT, KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding_sharding import KJTListAwaitable
from torchrec.distributed.train_pipeline.pipeline_context import TrainPipelineContext
from torchrec.distributed.train_pipeline.runtime_forwards import (
    _dist_wait_is_launch_free,
    DistEventReusePipelinedForward,
    PipelinedForward,
)
from torchrec.distributed.train_pipeline.types import CallArgs
from torchrec.distributed.types import Awaitable, NoWait, NullShardingContext
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class _FakeEvent:
    pass


class _FakeStream:
    """Records the stream operations PipelinedForward issues."""

    def __init__(self, name: str, log: List[Tuple[str, str, Any]]) -> None:
        self.name = name
        self.device = torch.device("cuda")
        self._log = log

    def record_event(self) -> _FakeEvent:
        event = _FakeEvent()
        self._log.append(("record_event", self.name, event))
        return event

    def wait_event(self, event: _FakeEvent) -> None:
        self._log.append(("wait_event", self.name, event))

    def wait_stream(self, stream: "_FakeStream") -> None:
        self._log.append(("wait_stream", self.name, stream))


class _FakeDeviceModule:
    def __init__(self, current: _FakeStream) -> None:
        self._current = current

    def current_stream(self) -> _FakeStream:
        return self._current

    def stream(
        self, stream: Optional[_FakeStream]
    ) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()


def _kjt() -> KeyedJaggedTensor:
    return KeyedJaggedTensor(
        keys=["f0"], values=torch.arange(2), lengths=torch.tensor([1, 1])
    )


def _launch_free_request() -> KJTListAwaitable:
    return KJTListAwaitable([NoWait(_kjt())], NullShardingContext())


def _launching_request() -> KJTListAwaitable:
    # A wait that is not known to be launch-free.
    return KJTListAwaitable([MagicMock(spec=Awaitable)], NullShardingContext())


def _prefetched_a2a(stream: object, workers: int = 2) -> KJTAllToAllTensorsAwaitable:
    awaitable = KJTAllToAllTensorsAwaitable.__new__(KJTAllToAllTensorsAwaitable)
    Awaitable.__init__(awaitable)
    awaitable._workers = workers
    awaitable._prefetched = _PrefetchedKJT(
        lengths=torch.tensor([1]),
        values=torch.tensor([1]),
        weights=None,
        stride=1,
        length_per_key=torch.tensor([1]),
        stream=stream,  # pyrefly: ignore[bad-argument-type]
        ready=_FakeEvent(),  # pyrefly: ignore[bad-argument-type]
    )
    return awaitable


class DistWaitIsLaunchFreeTest(unittest.TestCase):
    def test_no_wait_kjts(self) -> None:
        self.assertTrue(_dist_wait_is_launch_free(_launch_free_request(), MagicMock()))

    def test_prefetched_kjt_all_to_all_on_the_dist_stream(self) -> None:
        stream, other = cast(torch.Stream, object()), cast(torch.Stream, object())
        ctx = NullShardingContext()
        for awaitable, expected in (
            (_prefetched_a2a(stream), True),
            (_prefetched_a2a(other), False),
            (_prefetched_a2a(stream, workers=1), False),
        ):
            request = KJTListAwaitable([awaitable], ctx)
            self.assertEqual(
                _dist_wait_is_launch_free(request, stream),
                expected,
            )
        not_prefetched = _prefetched_a2a(stream)
        not_prefetched._prefetched = None
        self.assertFalse(
            _dist_wait_is_launch_free(KJTListAwaitable([not_prefetched], ctx), stream)
        )

    def test_rejects_callbacks_and_unknown_awaitables(self) -> None:
        stream = MagicMock()
        request = _launch_free_request()
        request.callbacks.append(lambda kjts: kjts)
        self.assertFalse(_dist_wait_is_launch_free(request, stream))

        member = NoWait(_kjt())
        member.callbacks.append(lambda kjt: kjt)
        request = KJTListAwaitable([member], NullShardingContext())
        self.assertFalse(_dist_wait_is_launch_free(request, stream))

        self.assertFalse(_dist_wait_is_launch_free(_launching_request(), stream))
        self.assertFalse(_dist_wait_is_launch_free(NoWait(_kjt()), stream))
        not_a_kjt = cast(Awaitable[KeyedJaggedTensor], NoWait(torch.tensor([1])))
        request = KJTListAwaitable([not_a_kjt], NullShardingContext())
        self.assertFalse(_dist_wait_is_launch_free(request, stream))

    def test_rejects_variable_stride_kjts(self) -> None:
        # Rejected even with the stride metadata on the CPU: the sharding context
        # update in `KJTListAwaitable.wait()` may enqueue work.
        kjt = KeyedJaggedTensor(
            keys=["f0", "f1"],
            values=torch.arange(3),
            lengths=torch.tensor([1, 1, 1]),
            stride_per_key_per_rank=[[1], [2]],
        )
        self.assertEqual(kjt._stride_per_key_per_rank.device.type, "cpu")
        request = KJTListAwaitable([NoWait(kjt)], NullShardingContext())
        self.assertFalse(_dist_wait_is_launch_free(request, MagicMock()))


class DistEventReusePipelinedForwardTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.log: List[Tuple[str, str, Any]] = []
        self.dist_stream = _FakeStream("dist", self.log)
        self.cur_stream = _FakeStream("cur", self.log)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(
                torch,
                "get_device_module",
                return_value=_FakeDeviceModule(self.cur_stream),
            )
        )
        stack.enter_context(
            patch.object(KeyedJaggedTensor, "record_stream", autospec=True)
        )

    def _run_batch(
        self,
        forward_type: Type[PipelinedForward],
        requests: List[Awaitable[Any]],
        context: Optional[TrainPipelineContext] = None,
    ) -> List[Tuple[str, str, Any]]:
        """Runs the pipelined forwards of one batch in order, returns the stream ops."""
        context = context or TrainPipelineContext(index=0, version=1)
        names = [f"m{i}" for i in range(len(requests))]
        context.input_dist_tensors_requests.update(zip(names, requests))
        context.module_contexts.update((name, MagicMock()) for name in names)
        forwards = [
            forward_type(
                name=name,
                args=CallArgs(args=[], kwargs={}),
                module=MagicMock(),
                context=context,
                stream=self.dist_stream,  # pyrefly: ignore[bad-argument-type]
            )
            for name in names
        ]
        self.log.clear()
        for forward in forwards:
            forward()
        return list(self.log)

    def test_pipelined_forward_waits_on_the_whole_stream(self) -> None:
        log = self._run_batch(
            PipelinedForward, [_launch_free_request() for _ in range(3)]
        )
        self.assertEqual(log, [("wait_stream", "cur", self.dist_stream)] * 3)

    def test_reuses_event_for_launch_free_pending_requests(self) -> None:
        log = self._run_batch(
            DistEventReusePipelinedForward,
            [
                _launch_free_request(),
                _launch_free_request(),
                _launching_request(),
                _launch_free_request(),
            ],
        )
        ops = [(op, stream) for op, stream, _ in log]
        self.assertEqual(
            ops,
            [
                ("record_event", "dist"),
                ("wait_event", "cur"),
                # m1 reuses m0's event.
                ("wait_event", "cur"),
                # m2's wait is not launch-free: it waits on the whole stream.
                ("wait_stream", "cur"),
                # m3 was pending at m0's record, so it reuses that event.
                ("wait_event", "cur"),
            ],
        )
        first = log[0][2]
        self.assertIs(log[1][2], first)
        self.assertIs(log[2][2], first)
        self.assertIs(log[3][2], self.dist_stream)
        self.assertIs(log[4][2], first)

    def test_snapshots_pending_requests_once_per_batch(self) -> None:
        # None of these waits is launch-free: after the first record, each waits
        # on the whole stream without recording or rescanning the requests.
        context = TrainPipelineContext(index=0, version=1)
        requests: List[Awaitable[Any]] = [_launching_request() for _ in range(4)]
        log = self._run_batch(DistEventReusePipelinedForward, requests, context)
        self.assertEqual(
            [(op, stream) for op, stream, _ in log],
            [("record_event", "dist"), ("wait_event", "cur")]
            + [("wait_stream", "cur")] * 3,
        )
        event, pending = context.dist_ready_events[cast(torch.Stream, self.dist_stream)]
        self.assertIs(event, log[0][2])
        # Only m0's record took a snapshot: the requests still pending then.
        self.assertEqual(set(pending), set(requests[1:]))

    def test_does_not_reuse_for_requests_added_after_the_record(self) -> None:
        context = TrainPipelineContext(index=0, version=1)
        self._run_batch(
            DistEventReusePipelinedForward, [_launch_free_request()], context
        )
        log = self._run_batch(
            DistEventReusePipelinedForward, [_launch_free_request()], context
        )
        self.assertEqual(log, [("wait_stream", "cur", self.dist_stream)])

    def test_new_batch_context_records_a_new_event(self) -> None:
        for _ in range(2):
            log = self._run_batch(
                DistEventReusePipelinedForward, [_launch_free_request()]
            )
            self.assertEqual([op for op, _, _ in log], ["record_event", "wait_event"])

    def test_main_stream_dist_init_waits_on_the_whole_stream(self) -> None:
        with patch.object(PipelinedForward, "_use_main_stream_for_dist_init", True):
            log = self._run_batch(
                DistEventReusePipelinedForward,
                [_launch_free_request() for _ in range(2)],
            )
        self.assertEqual(log, [("wait_stream", "cur", self.dist_stream)] * 2)

    def test_compiling_waits_on_the_whole_stream(self) -> None:
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            log = self._run_batch(
                DistEventReusePipelinedForward,
                [_launch_free_request() for _ in range(2)],
            )
        self.assertEqual(log, [("wait_stream", "cur", self.dist_stream)] * 2)
