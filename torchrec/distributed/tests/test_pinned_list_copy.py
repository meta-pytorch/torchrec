#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from typing import List
from unittest.mock import MagicMock, patch

import torch
import torchrec.distributed.dist_data as dist_data
import torchrec.distributed.tests.test_dist_data as test_dist_data
from pyre_extensions import none_throws
from torchrec.distributed.dist_data import _get_recat, _list_to_device
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase

_FLAG_ON = {"TORCHREC_PINNED_LIST_COPY": "1"}
_FLAG_OFF = {"TORCHREC_PINNED_LIST_COPY": "0"}
_BATCH_SIZES_PER_RANK = ([32, 32, 32, 32], [32, 64, 32, 64], [0, 3, 0, 5])


def _assert_same(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.device == expected.device, (actual.device, expected.device)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert torch.equal(actual, expected), (actual, expected)


class ListToDeviceTest(unittest.TestCase):
    def test_non_cuda_devices_use_torch_tensor(self) -> None:
        for env in (_FLAG_OFF, _FLAG_ON):
            for device in (None, torch.device("cpu")):
                for dtype in (None, torch.int32):
                    with patch.dict(os.environ, env), patch.object(
                        dist_data, "_pin_and_move"
                    ) as pin_and_move:
                        result = _list_to_device([3, 0, 7], device, dtype)
                    pin_and_move.assert_not_called()
                    _assert_same(
                        result, torch.tensor([3, 0, 7], device=device, dtype=dtype)
                    )

    def test_flag_on_stages_cuda_copy_through_pin_and_move(self) -> None:
        cuda = torch.device("cuda", 0)
        pin_and_move = MagicMock(side_effect=lambda tensor, device: tensor)
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "_pin_and_move", pin_and_move
        ):
            result = _list_to_device((3, 0, 7), cuda, torch.int32)
        pin_and_move.assert_called_once()
        staged, device = pin_and_move.call_args.args
        self.assertEqual(device, cuda)
        _assert_same(staged, torch.tensor([3, 0, 7], dtype=torch.int32))
        self.assertIs(result, staged)

    def test_flag_on_stages_on_cpu_under_another_default_device(self) -> None:
        pin_and_move = MagicMock(side_effect=lambda tensor, device: tensor)
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "_pin_and_move", pin_and_move
        ), torch.device("meta"):
            _list_to_device([3, 0, 7], torch.device("cuda", 0), torch.int32)
        staged, _ = pin_and_move.call_args.args
        _assert_same(staged, torch.tensor([3, 0, 7], dtype=torch.int32))

    def test_flag_on_get_recat_matches_flag_off(self) -> None:
        # `_pin_and_move` is replaced by an identity, so the CUDA request stays on
        # the CPU and the result can be compared without a GPU.
        for batch_size_per_rank in _BATCH_SIZES_PER_RANK:
            expected = none_throws(
                _get_recat(
                    local_split=2,
                    num_splits=4,
                    stagger=2,
                    device=torch.device("cpu"),
                    batch_size_per_rank=batch_size_per_rank,
                )
            )
            pin_and_move = MagicMock(side_effect=lambda tensor, device: tensor)
            with patch.dict(os.environ, _FLAG_ON), patch.object(
                dist_data, "_pin_and_move", pin_and_move
            ):
                result = none_throws(
                    _get_recat(
                        local_split=2,
                        num_splits=4,
                        stagger=2,
                        device=torch.device("cuda", 0),
                        batch_size_per_rank=batch_size_per_rank,
                    )
                )
            self.assertEqual(pin_and_move.call_count, 1)
            _assert_same(result, expected)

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
    def test_cuda_pt2_compiling_uses_torch_tensor(self) -> None:
        with patch.dict(os.environ, _FLAG_ON), patch.object(
            dist_data, "is_pt2_compiling", return_value=True
        ), patch.object(dist_data, "_pin_and_move") as pin_and_move:
            result = _list_to_device([5, 1, 2], torch.device("cuda"), torch.int32)
        pin_and_move.assert_not_called()
        _assert_same(result, torch.tensor([5, 1, 2], device="cuda", dtype=torch.int32))

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_get_recat_flag_on_matches_flag_off(self) -> None:
        for cached in (False, True):
            for batch_size_per_rank in _BATCH_SIZES_PER_RANK:
                results: List[torch.Tensor] = []
                for env in (_FLAG_OFF, _FLAG_ON):
                    with patch.dict(os.environ, env):
                        results.append(
                            none_throws(
                                _get_recat(
                                    local_split=2,
                                    num_splits=4,
                                    stagger=2,
                                    device=torch.device("cuda"),
                                    batch_size_per_rank=batch_size_per_rank,
                                    cached=cached,
                                )
                            )
                        )
                _assert_same(results[1], results[0])


class KJTAllToAllPinnedListCopyTest(MultiProcessTestBase):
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
                        callable=test_dist_data.KJTAllToAllTest._run_test_dist,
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
