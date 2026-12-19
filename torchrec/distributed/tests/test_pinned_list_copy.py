#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from typing import Any, List, Tuple
from unittest.mock import patch

import torch
import torchrec.distributed.dist_data as dist_data
import torchrec.distributed.tests.test_dist_data as test_dist_data
from torchrec.distributed.dist_data import _list_to_device
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase

_FLAG_ON = {"TORCHREC_PINNED_LIST_COPY": "1"}
_FLAG_OFF = {"TORCHREC_PINNED_LIST_COPY": "0"}
# Enough GPU cycles to keep the stream busy while the host checks it.
_SLEEP_CYCLES = 1_000_000_000


def _assert_same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.device == expected.device, (actual.device, expected.device)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert torch.equal(actual, expected), (actual, expected)


class _RecordingPinAndMove:
    """Stands in for `_pin_and_move`: records each call and returns the staged
    tensor, so the CUDA request stays on the CPU."""

    def __init__(self) -> None:
        self.calls: List[Tuple[torch.Tensor, torch.device]] = []

    def __call__(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.calls.append((tensor, device))
        return tensor


def _pt2_compiling() -> bool:
    return True


class ListToDeviceTest(unittest.TestCase):
    def test_non_cuda_devices_use_torch_tensor(self) -> None:
        for env in (_FLAG_OFF, _FLAG_ON):
            for device in (None, torch.device("cpu")):
                for dtype in (None, torch.int32):
                    pin_and_move = _RecordingPinAndMove()
                    with patch.dict(os.environ, env), patch.object(
                        dist_data, "_pin_and_move", pin_and_move
                    ):
                        result = _list_to_device([3, 0, 7], device, dtype)
                    self.assertEqual(pin_and_move.calls, [])
                    _assert_same(
                        result, torch.tensor([3, 0, 7], device=device, dtype=dtype)
                    )

    def test_flag_on_stages_cuda_copy_through_pin_and_move(self) -> None:
        cuda = torch.device("cuda", 0)
        pin_and_move = _RecordingPinAndMove()
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "_pin_and_move", pin_and_move
        ):
            result = _list_to_device((3, 0, 7), cuda, torch.int32)
        self.assertEqual(len(pin_and_move.calls), 1)
        staged, device = pin_and_move.calls[0]
        self.assertEqual(device, cuda)
        _assert_same(staged, torch.tensor([3, 0, 7], dtype=torch.int32))
        self.assertIs(result, staged)

    def test_flag_on_stages_on_cpu_under_another_default_device(self) -> None:
        pin_and_move = _RecordingPinAndMove()
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "_pin_and_move", pin_and_move
        ), torch.device("meta"):
            _list_to_device([3, 0, 7], torch.device("cuda", 0), torch.int32)
        staged, _ = pin_and_move.calls[0]
        _assert_same(staged, torch.tensor([3, 0, 7], dtype=torch.int32))

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_flag_on_matches_flag_off(self) -> None:
        for dtype in (None, torch.int32, torch.int64):
            with patch.dict(os.environ, _FLAG_OFF):
                expected = _list_to_device([5, 1, 2], torch.device("cuda"), dtype)
            with patch.dict(os.environ, _FLAG_ON):
                result = _list_to_device([5, 1, 2], torch.device("cuda"), dtype)
            _assert_same(result, expected)

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_flag_on_with_another_default_device(self) -> None:
        expected = torch.tensor([5, 1, 2], device="cuda", dtype=torch.int32)
        for default_device in ("meta", "cuda"):
            with patch.dict(os.environ, _FLAG_ON), torch.device(default_device):
                result = _list_to_device([5, 1, 2], torch.device("cuda"), torch.int32)
            _assert_same(result, expected)

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_flag_on_copy_does_not_wait_for_the_stream(self) -> None:
        device = torch.device("cuda")
        stream = torch.cuda.current_stream()
        expected = torch.tensor([5, 1, 2], device=device, dtype=torch.int32)
        for env, host_waits in ((_FLAG_OFF, True), (_FLAG_ON, False)):
            with self.subTest(env=env), patch.dict(os.environ, env):
                # Warm up so a first pinned-memory allocation cannot synchronize.
                _list_to_device([5, 1, 2], device, torch.int32)
                torch.cuda.synchronize()
                torch.cuda._sleep(_SLEEP_CYCLES)
                result = _list_to_device([5, 1, 2], device, torch.int32)
                # A blocking copy returns only after the sleep drains the stream.
                self.assertEqual(stream.query(), host_waits)
                torch.cuda.synchronize()
                _assert_same(result, expected)

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_pt2_compiling_uses_torch_tensor(self) -> None:
        pin_and_move = _RecordingPinAndMove()
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "is_pt2_compiling", _pt2_compiling
        ), patch.object(dist_data, "_pin_and_move", pin_and_move):
            result = _list_to_device([5, 1, 2], torch.device("cuda"), torch.int32)
        self.assertEqual(pin_and_move.calls, [])
        _assert_same(result, torch.tensor([5, 1, 2], device="cuda", dtype=torch.int32))


def _run_kjt_all_to_all_rank(rank: int, world_size: int, **kwargs: Any) -> None:
    # Each rank on its own GPU, as in training. Some NCCL backends pick the GPU
    # from LOCAL_RANK rather than the current device, and a LOCAL_RANK inherited
    # from the parent would put both ranks on one GPU.
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    test_dist_data.KJTAllToAllTest._run_test_dist(
        rank=rank, world_size=world_size, **kwargs
    )


class KJTAllToAllPinnedListCopyTest(MultiProcessTestBase):
    def __init__(self, methodName: str = "runTest") -> None:
        # A forkserver (the default from Python 3.14) keeps the environment it
        # started with, so env flags patched in a test would not reach the ranks.
        super().__init__(methodName, mp_init_mode="spawn")

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_kjt_all_to_all_flag_on(self) -> None:
        keys = ["F0", "F1", "F2"]
        splits = [1, 2]
        world_size = 2
        for batch_size_per_rank in ([2, 2], [2, 5]):
            for is_weighted in (False, True):
                _input, output = test_dist_data._generate_sparse_features_batch(
                    keys=keys,
                    splits=splits,
                    batch_size_per_rank=batch_size_per_rank,
                    is_weighted=is_weighted,
                )
                with patch.dict(
                    os.environ, {**_FLAG_ON, "TORCHREC_VALIDATE_COLLECTIVES": "1"}
                ):
                    self._run_multi_process_test_per_rank(
                        callable=_run_kjt_all_to_all_rank,
                        world_size=world_size,
                        kwargs_per_rank=[
                            {
                                "_input": _input[rank],
                                "output": output[rank],
                                "backend": "nccl",
                                "splits": splits,
                            }
                            for rank in range(world_size)
                        ],
                    )
