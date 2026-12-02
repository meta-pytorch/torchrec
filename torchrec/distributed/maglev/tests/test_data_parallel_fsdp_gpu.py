#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from torchrec.distributed.maglev.tests.test_data_parallel_fsdp import (
    _run_reduction_case,
)
from torchrec.distributed.test_utils.process_runner import run_local_multi_process_func
from torchrec.test_utils.gpu import require_cuda_devices


class PassFSDPTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        require_cuda_devices(4)

    def _run(self, dp_mode: str, schedule: str = "1f1b") -> None:
        run_local_multi_process_func(
            _run_reduction_case,
            world_size=4,
            backend="nccl",
            dp_mode=dp_mode,
            schedule=schedule,
        )

    def test_1f1b_zero2_sharded_sparse_frontend_and_dense(self) -> None:
        self._run("zero2")

    def test_1f1b_zero3_resharded_sparse_frontend_and_dense(self) -> None:
        self._run("zero3")

    def test_rail_1f1b_zero2_sharded_sparse_frontend_and_dense(self) -> None:
        self._run("zero2", "rail_1f1b")

    def test_rail_1f1b_zero3_resharded_sparse_frontend_and_dense(self) -> None:
        self._run("zero3", "rail_1f1b")

    def test_rail_zero_bubble_zero2_sharded_sparse_frontend_and_dense(self) -> None:
        self._run("zero2", "rail_zero_bubble")

    def test_rail_zero_bubble_zero3_is_refused(self) -> None:
        self._run("zero3", "rail_zero_bubble")
