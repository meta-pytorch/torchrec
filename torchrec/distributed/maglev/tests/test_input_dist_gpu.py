#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from torchrec.distributed.maglev.input_dist import (
    flatten_to_tensors,
    input_data_dist,
    input_dist,
    input_size_dist,
    InputDistDriver,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.test_utils.gpu import require_cuda_devices

_DENSE_DIM: int = 4
_NUM_FEATURES: int = 2


@dataclass
class _Batch:
    dense: torch.Tensor
    features: KeyedJaggedTensor
    label: torch.Tensor
    extras: list[torch.Tensor]
    meta: dict[str, torch.Tensor]
    ids: torch.Tensor
    tag: str


def _make_kjt(src: int, dst: int, batch_size: int) -> KeyedJaggedTensor:
    g = torch.Generator().manual_seed(1009 * src + dst + 1)
    lengths = torch.randint(
        0, 3, (_NUM_FEATURES * batch_size,), generator=g, dtype=torch.int64
    )
    values = torch.randint(
        0, 100, (int(lengths.sum()),), generator=g, dtype=torch.int64
    )
    return KeyedJaggedTensor(keys=["f1", "f2"], values=values, lengths=lengths)


def _make_carrier(src: int, dst: int) -> _Batch:
    batch_size = 1 + src + dst
    dense = torch.full((batch_size, _DENSE_DIM), float(10 * src + dst))
    label = torch.arange(batch_size, dtype=torch.float32) + src
    extras = [
        torch.full((batch_size,), float(src)),
        torch.full((batch_size + 1,), float(dst)),
    ]
    meta = {"m": torch.full((batch_size, 2), float(src - dst))}
    ids = (torch.arange(batch_size * 3, dtype=torch.int32) + (10 * src + dst)).reshape(
        batch_size, 3
    )
    return _Batch(
        dense=dense,
        features=_make_kjt(src, dst, batch_size),
        label=label,
        extras=extras,
        meta=meta,
        ids=ids,
        tag="batch",
    )


class InputDistInProcessTest(unittest.TestCase):
    """Single-rank coverage for size exchange and CUDA data distribution."""

    def setUp(self) -> None:
        super().setUp()
        require_cuda_devices(1)
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )
        self.addCleanup(dist.destroy_process_group)

    def test_input_size_dist_copies_into_fused_gpu_buffers(self) -> None:
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda")
        memcpy_stream = torch.cuda.Stream(device=device)
        send = [_make_carrier(src=0, dst=0)]
        example = _make_carrier(src=0, dst=0)
        source_tensors = flatten_to_tensors(send[0])

        (
            in_bufs,
            in_splits_by_bucket,
            size_awaitable,
            example_flat,
            bucket_dtypes,
            copy_done_event,
        ) = input_size_dist(send, example, pg, device, memcpy_stream)
        recv_sizes, recv_kjt_metadata = size_awaitable.wait()
        copy_done_event.synchronize()

        self.assertEqual(recv_sizes[0], [tensor.shape[0] for tensor in source_tensors])
        self.assertEqual(
            recv_kjt_metadata[0],
            [
                *send[0].features.stride_per_key(),
                *send[0].features.length_per_key(),
            ],
        )
        self.assertEqual(len(example_flat), len(source_tensors))
        expected_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for tensor in source_tensors:
            expected_by_dtype.setdefault(tensor.dtype, []).append(tensor.reshape(-1))
        self.assertEqual(len(in_bufs), len(expected_by_dtype))
        self.assertCountEqual(bucket_dtypes, expected_by_dtype)
        for in_buf, in_splits, parts in zip(
            in_bufs,
            in_splits_by_bucket,
            [expected_by_dtype[dtype] for dtype in bucket_dtypes],
        ):
            self.assertEqual(in_buf.device.type, "cuda")
            self.assertEqual(in_splits, [sum(part.numel() for part in parts)])
            torch.testing.assert_close(in_buf.cpu(), torch.cat(parts))

    @patch("torchrec.distributed.maglev.input_dist.dist.all_to_all_single")
    def test_input_data_dist_uses_pp_stream(self, all_to_all_single: Mock) -> None:
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda")
        pp_data_dist_stream = torch.cuda.Stream(device=device)
        source = _make_carrier(src=0, dst=0)
        source_tensors = flatten_to_tensors(source)
        tensors_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for tensor in source_tensors:
            tensors_by_dtype.setdefault(tensor.dtype, []).append(tensor.reshape(-1))
        in_bufs = [torch.cat(parts).to(device) for parts in tensors_by_dtype.values()]
        in_splits_by_bucket = [[in_buf.numel()] for in_buf in in_bufs]
        recv_sizes = [[tensor.shape[0] for tensor in source_tensors]]

        copy_done_event = torch.cuda.Event()
        copy_done_event.record(torch.cuda.current_stream(device))

        def _all_to_all(
            out_buf: torch.Tensor,
            in_buf: torch.Tensor,
            out_splits: list[int],
            in_splits: list[int],
            group: dist.ProcessGroup,
            async_op: bool,
        ) -> None:
            self.assertFalse(async_op)
            self.assertEqual(torch.cuda.current_stream(device), pp_data_dist_stream)
            self.assertEqual(out_splits, in_splits)
            out_buf.copy_(in_buf)

        all_to_all_single.side_effect = _all_to_all

        (received,) = input_data_dist(
            in_bufs,
            in_splits_by_bucket,
            recv_sizes,
            source,
            source_tensors,
            list(tensors_by_dtype),
            pg,
            pp_data_dist_stream=pp_data_dist_stream,
            copy_done_event=copy_done_event,
        ).wait()

        for expected, actual in zip(source_tensors, flatten_to_tensors(received)):
            torch.testing.assert_close(actual.cpu(), expected)
        self.assertEqual(
            received.features.length_per_key_or_none(),
            source.features.length_per_key(),
        )


def _loopback_all_to_all(
    out_buf: torch.Tensor,
    in_buf: torch.Tensor,
    out_splits: list[int],
    in_splits: list[int],
    group: dist.ProcessGroup,
    async_op: bool,
) -> None:
    out_buf.copy_(in_buf)


class InputDistStreamOwnershipTest(unittest.TestCase):
    """Single-rank coverage for stream-owned copy and receive buffers."""

    def setUp(self) -> None:
        super().setUp()
        require_cuda_devices(1)
        dist.init_process_group(
            backend="gloo", rank=0, world_size=1, store=dist.HashStore()
        )
        self.addCleanup(dist.destroy_process_group)

    def _input_dist(self, send: list[Any], example: Any) -> Any:
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda")
        with patch(
            "torchrec.distributed.maglev.input_dist.dist.all_to_all_single",
            side_effect=_loopback_all_to_all,
        ):
            (received,) = input_dist(
                send,
                example,
                pg_gloo=pg,
                pg_nccl=pg,
                device=device,
                memcpy_stream=torch.cuda.Stream(device=device),
                pp_data_dist_stream=torch.cuda.Stream(device=device),
            ).wait()
        torch.cuda.synchronize(device)
        return received

    def test_input_dist_receives_the_expected_carrier(self) -> None:
        source = _make_carrier(src=0, dst=0)

        received = self._input_dist([source], _make_carrier(src=0, dst=0))

        for want, got in zip(flatten_to_tensors(source), flatten_to_tensors(received)):
            torch.testing.assert_close(got.cpu(), want)
        self.assertEqual(
            received.features.length_per_key_or_none(),
            source.features.length_per_key(),
        )

    def test_copy_never_reuses_a_block_the_current_stream_still_reads(self) -> None:
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda")
        numel = 1 << 20
        source = torch.full((numel,), 3.0).pin_memory()
        victim = torch.full((numel,), 7.0, device=device)
        victim_ptr = victim.data_ptr()
        torch.cuda._sleep(100_000_000)
        snapshot = victim.clone()
        del victim

        in_bufs, _, size_awaitable, _, _, copy_done_event = input_size_dist(
            [source],
            torch.zeros(numel),
            pg,
            device,
            torch.cuda.Stream(device=device),
        )
        size_awaitable.wait()
        copy_done_event.synchronize()
        torch.cuda.synchronize(device)

        self.assertNotEqual(in_bufs[0].data_ptr(), victim_ptr)
        torch.testing.assert_close(snapshot.cpu(), torch.full((numel,), 7.0))
        torch.testing.assert_close(in_bufs[0].cpu(), torch.full((numel,), 3.0))

    def test_input_streams_never_wait_for_the_current_stream(self) -> None:
        device = torch.device("cuda")
        current = torch.cuda.current_stream(device)
        original_wait_stream = torch.cuda.Stream.wait_stream
        waited_on: list[torch.cuda.Stream] = []

        def _spy(stream: torch.cuda.Stream, other: torch.cuda.Stream) -> None:
            waited_on.append(other)
            original_wait_stream(stream, other)

        source = _make_carrier(src=0, dst=0)
        with patch.object(torch.cuda.Stream, "wait_stream", _spy):
            self._input_dist([source], source)

        self.assertNotIn(current, waited_on)

    def test_copy_waits_for_inputs_already_on_the_device(self) -> None:
        device = torch.device("cuda")
        current = torch.cuda.current_stream(device)
        host = _make_carrier(src=0, dst=0)
        source = _Batch(
            dense=host.dense.to(device, non_blocking=True),
            features=host.features.to(device, non_blocking=True),
            label=host.label.to(device, non_blocking=True),
            extras=[extra.to(device, non_blocking=True) for extra in host.extras],
            meta={k: v.to(device, non_blocking=True) for k, v in host.meta.items()},
            ids=host.ids.to(device, non_blocking=True),
            tag=host.tag,
        )
        source_ptrs = {tensor.data_ptr() for tensor in flatten_to_tensors(source)}
        original_wait_stream = torch.cuda.Stream.wait_stream
        original_record_stream = torch.Tensor.record_stream
        waited_on: list[torch.cuda.Stream] = []
        recorded_sources: dict[int, torch.cuda.Stream] = {}

        def _wait(stream: torch.cuda.Stream, other: torch.cuda.Stream) -> None:
            waited_on.append(other)
            original_wait_stream(stream, other)

        def _record(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
            if tensor.data_ptr() in source_ptrs:
                recorded_sources[tensor.data_ptr()] = stream
            original_record_stream(tensor, stream)

        with (
            patch.object(torch.cuda.Stream, "wait_stream", _wait),
            patch.object(torch.Tensor, "record_stream", _record),
        ):
            received = self._input_dist([source], source)

        self.assertIn(current, waited_on)
        self.assertEqual(set(recorded_sources), source_ptrs)
        self.assertNotIn(current, recorded_sources.values())
        for want, got in zip(flatten_to_tensors(host), flatten_to_tensors(received)):
            torch.testing.assert_close(got.cpu(), want)

    def test_prepared_rounds_receive_what_a_plain_take_does(self) -> None:
        pg = dist.group.WORLD
        assert pg is not None
        device = torch.device("cuda")
        sources = [_make_carrier(src=i, dst=0) for i in range(4)]
        sends = iter([[source] for source in sources])
        driver: InputDistDriver[_Batch] = InputDistDriver(pg, pg, self_index=0)
        driver.set_device(device)

        with patch(
            "torchrec.distributed.maglev.input_dist.dist.all_to_all_single",
            side_effect=_loopback_all_to_all,
        ) as all_to_all:

            def data_collectives() -> int:
                return sum(c.args[0].is_cuda for c in all_to_all.call_args_list)

            received = driver.take(lambda: next(sends), 1)
            for _ in range(2):
                before = data_collectives()
                driver.prepare(lambda: next(sends), 1)
                self.assertEqual(data_collectives(), before)
                driver.launch()
                self.assertGreater(data_collectives(), before)
                received += driver.take(lambda: next(sends), 1)
        torch.cuda.synchronize(device)

        self.assertEqual(len(received), 3)
        for source, got in zip(sources, received):
            for want, tensor in zip(
                flatten_to_tensors(source), flatten_to_tensors(got)
            ):
                torch.testing.assert_close(tensor.cpu(), want)
