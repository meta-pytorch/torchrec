#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import os
import unittest
from typing import cast, List, Tuple
from unittest.mock import patch

import torch
import torch.distributed as dist
from parameterized import parameterized
from pyre_extensions import none_throws
from torchrec.distributed.dist_data import KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding_sharding import (
    FusedKJTListSplitsAwaitable,
    KJTListSplitsAwaitable,
)
from torchrec.distributed.test_utils.kjt_utils import assert_kjt_equal, make_kjt
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.train_pipeline.runtime_forwards import KJTAllToAllForward
from torchrec.distributed.types import Awaitable, NullShardingContext
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_FLAG = "TORCHREC_KJT_ASYNC_LENGTH_PER_KEY"


def _fused_tensors_awaitables(
    rank: int,
    device: torch.device,
    splits: List[int],
    weighted: bool,
    variable_batch: bool,
    flag: str,
) -> List[KJTAllToAllTensorsAwaitable]:
    """Runs the pipelined (fused) input dist up to the KJT tensors awaitables."""
    pg = none_throws(dist.group.WORLD)
    stride = 2 + rank if variable_batch else 3
    kjt = make_kjt(
        num_keys=sum(splits), stride=stride, seed=rank, weighted=weighted
    ).to(device)
    metas = [KJTAllToAllForward(pg=pg, splits=splits)(kjt) for _ in range(2)]
    fused = FusedKJTListSplitsAwaitable(
        requests=[
            KJTListSplitsAwaitable(
                awaitables=cast(List[Awaitable[Awaitable[KeyedJaggedTensor]]], metas),
                ctx=NullShardingContext(),
            )
        ],
        contexts=[NullShardingContext()],
        pg=pg,
    )
    with patch.dict(os.environ, {_FLAG: flag}):
        kjt_list_awaitable = fused.wait()[0]
    return cast(List[KJTAllToAllTensorsAwaitable], kjt_list_awaitable.awaitables)


def _run_cpu_is_noop(rank: int, world_size: int) -> None:
    dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
    try:
        for flag in ("0", "1"):
            awaitables = _fused_tensors_awaitables(
                rank, torch.device("cpu"), [2, 2], False, False, flag
            )
            for awaitable in awaitables:
                assert awaitable._prefetched is None
                assert len(awaitable._output_tensors) == 2
                assert len(awaitable._awaitables) == 2
                awaitable.wait()
    finally:
        dist.destroy_process_group()


def _run_gpu_matches_flag_off(rank: int, world_size: int, splits: List[int]) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    try:
        for weighted, variable_batch, wait_on_other_stream in itertools.product(
            (False, True), repeat=3
        ):
            expected = _fused_tensors_awaitables(
                rank, device, splits, weighted, variable_batch, "0"
            )
            actual = _fused_tensors_awaitables(
                rank, device, splits, weighted, variable_batch, "1"
            )
            for a, e in zip(actual, expected):
                assert e._prefetched is None
                if splits[rank] == 0:
                    # No local features, so no recat to prefetch.
                    assert a._prefetched is None
                else:
                    assert a._prefetched is not None
                    # The prefetch releases the received buffers.
                    assert a._output_tensors == []
                    assert a._awaitables == []
                stream = (
                    torch.cuda.Stream(device)
                    if wait_on_other_stream
                    else torch.cuda.current_stream(device)
                )
                # Compared on the waiting stream, which reads the prefetched
                # tensors.
                with torch.cuda.stream(stream):
                    assert_kjt_equal(a.wait(), e.wait())
                assert a._prefetched is None
    finally:
        dist.destroy_process_group()


def _run_gpu_wait_while_the_prefetch_runs(rank: int, world_size: int) -> None:
    # Delay the copy so `wait()` must wait on the host for the prefetch event
    # before reading length_per_key, regardless of the calling stream.
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    try:
        for wait_on_other_stream in (False, True):
            actual = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
            expected = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
            expected_kjts = [e.wait() for e in expected]
            torch.cuda.synchronize(device)
            wait_stream = (
                torch.cuda.Stream(device)
                if wait_on_other_stream
                else torch.cuda.current_stream(device)
            )
            for a, expected_kjt in zip(actual, expected_kjts):
                torch.cuda._sleep(200_000_000)
                a.prefetch_length_per_key()
                assert a._prefetched is not None
                with torch.cuda.stream(wait_stream):
                    assert_kjt_equal(a.wait(), expected_kjt)
    finally:
        dist.destroy_process_group()


def _run_gpu_compiled_wait(rank: int, world_size: int) -> None:
    def consume(
        awaitable: KJTAllToAllTensorsAwaitable,
    ) -> Tuple[KeyedJaggedTensor, torch.Tensor]:
        kjt = awaitable.wait()
        return kjt, kjt.lengths().clone()

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    try:
        expected = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
        reference = [a.wait() for a in expected]
        with torch._dynamo.config.patch(
            skip_torchrec=False, capture_scalar_outputs=False
        ):
            compiled = torch.compile(consume, backend="eager", fullgraph=True)
            for stream in (
                torch.cuda.current_stream(device),
                torch.cuda.Stream(device),
            ):
                actual = _fused_tensors_awaitables(
                    rank, device, [2, 2], True, False, "0"
                )
                # Warm up, then replay with the recat still queued on the producer.
                for i, (a, ref) in enumerate(zip(actual, reference)):
                    if i:
                        torch.cuda._sleep(200_000_000)
                    a.prefetch_length_per_key()
                    assert a._prefetched is not None and not a._output_tensors
                    with torch.cuda.stream(stream):
                        kjt, lengths = compiled(a)
                        # Like dist_init under Dynamo, wait leaves per-key sizes lazy.
                        assert kjt.length_per_key_or_none() is None
                        assert torch.equal(lengths, ref.lengths())
                        assert_kjt_equal(kjt, ref)
                    assert a._prefetched is None
    finally:
        dist.destroy_process_group()


def _run_gpu_kjt_off_the_current_device(rank: int, world_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    other = torch.device(f"cuda:{1 - rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    try:
        expected = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
        actual = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
        # The KJT stays on `device` while another GPU is current.
        with torch.cuda.device(other):
            for a, e in zip(actual, expected):
                a.prefetch_length_per_key()
                prefetched = none_throws(a._prefetched)
                assert prefetched.stream.device == device, prefetched.stream.device
                assert_kjt_equal(a.wait(), e.wait())
    finally:
        dist.destroy_process_group()


def _run_gpu_cuda_default_device(rank: int, world_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    try:
        expected = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
        actual = _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")
        with torch.device(device):
            for a, e in zip(actual, expected):
                a.prefetch_length_per_key()
                prefetched = none_throws(a._prefetched)
                assert prefetched.length_per_key.is_pinned()
                assert_kjt_equal(a.wait(), e.wait())
    finally:
        dist.destroy_process_group()


def _run_gpu_prefetch_keeps_inputs_for_its_stream(rank: int, world_size: int) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(rank=rank, world_size=world_size, backend="nccl")
    real_record_stream = torch.Tensor.record_stream
    recorded: List[Tuple[int, torch.Stream]] = []

    def recording(tensor: torch.Tensor, stream: torch.Stream) -> None:
        recorded.append((tensor.data_ptr(), stream))
        real_record_stream(tensor, stream)

    try:
        prefetch_stream = torch.cuda.Stream(device)
        for a in _fused_tensors_awaitables(rank, device, [2, 2], True, False, "0")[:1]:
            inputs = [t.data_ptr() for t in a._input_tensors]
            prefetch_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(prefetch_stream), patch.object(
                torch.Tensor, "record_stream", recording
            ):
                a.prefetch_length_per_key()
            assert a._prefetched is not None
            assert a._awaitables == []
            # With the handles gone, `clear_inputs()` on the allocation stream
            # frees the send buffers; recording them on the prefetch stream, which
            # waits for the AlltoAll, keeps them from reuse until it is past it.
            for ptr in inputs:
                assert (ptr, prefetch_stream) in recorded, (ptr, recorded)
            a.clear_inputs()
            torch.cuda.synchronize(device)
            a.wait()
    finally:
        dist.destroy_process_group()


def _run_counts_prefetch(rank: int, world_size: int) -> None:
    dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
    prefetched: List[KJTAllToAllTensorsAwaitable] = []
    prefetch = KJTAllToAllTensorsAwaitable.prefetch_length_per_key

    def recording(awaitable: KJTAllToAllTensorsAwaitable) -> None:
        prefetched.append(awaitable)
        prefetch(awaitable)

    try:
        for flag, expected_calls in (("0", 0), ("1", 2)):
            prefetched.clear()
            with patch.object(
                KJTAllToAllTensorsAwaitable, "prefetch_length_per_key", recording
            ):
                awaitables = _fused_tensors_awaitables(
                    rank, torch.device("cpu"), [2, 2], False, False, flag
                )
            assert len(prefetched) == expected_calls, len(prefetched)
            if expected_calls:
                assert prefetched == awaitables
            for awaitable in awaitables:
                awaitable.wait()
    finally:
        dist.destroy_process_group()


class KJTAsyncLengthPerKeyTest(MultiProcessTestBase):
    def __init__(self, methodName: str = "runTest") -> None:
        # A forkserver (the default from Python 3.14) keeps the environment it
        # started with, so env flags patched in a test would not reach the ranks.
        super().__init__(methodName, mp_init_mode="spawn")

    def test_cpu_is_noop(self) -> None:
        self._run_multi_process_test(callable=_run_cpu_is_noop, world_size=2)

    def test_fused_wait_prefetches_each_kjt_all_to_all_with_flag(self) -> None:
        self._run_multi_process_test(callable=_run_counts_prefetch, world_size=2)

    @parameterized.expand(
        [("even", [2, 2]), ("uneven", [1, 3]), ("zero_local", [0, 4])]
    )
    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_matches_flag_off(self, _name: str, splits: List[int]) -> None:
        self._run_multi_process_test(
            callable=_run_gpu_matches_flag_off, world_size=2, splits=splits
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_wait_while_the_prefetch_runs(self) -> None:
        self._run_multi_process_test(
            callable=_run_gpu_wait_while_the_prefetch_runs, world_size=2
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_compiled_wait(self) -> None:
        self._run_multi_process_test(callable=_run_gpu_compiled_wait, world_size=2)

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_kjt_off_the_current_device(self) -> None:
        self._run_multi_process_test(
            callable=_run_gpu_kjt_off_the_current_device, world_size=2
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_cuda_default_device(self) -> None:
        self._run_multi_process_test(
            callable=_run_gpu_cuda_default_device, world_size=2
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_gpu_prefetch_keeps_inputs_for_its_stream(self) -> None:
        self._run_multi_process_test(
            callable=_run_gpu_prefetch_keeps_inputs_for_its_stream, world_size=2
        )
