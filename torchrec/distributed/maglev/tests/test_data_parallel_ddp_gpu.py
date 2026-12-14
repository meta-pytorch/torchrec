#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from torchrec.distributed.maglev.tests.test_data_parallel_ddp import (
    _run_ddp_case,
    _run_unreduced_case,
)
from torchrec.distributed.test_utils.process_runner import run_local_multi_process_func
from torchrec.test_utils.gpu import require_cuda_devices


class PassDDPTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        require_cuda_devices(4)

    def _run(self, gradient_as_bucket_view: bool, schedule: str = "1f1b") -> None:
        run_local_multi_process_func(
            _run_ddp_case,
            world_size=4,
            backend="nccl",
            gradient_as_bucket_view=gradient_as_bucket_view,
            schedule=schedule,
        )

    def test_1f1b_reduces_once_per_pass_with_bucket_views(self) -> None:
        self._run(gradient_as_bucket_view=True)

    def test_1f1b_reduces_once_per_pass_without_bucket_views(self) -> None:
        self._run(gradient_as_bucket_view=False)

    def test_rail_1f1b_ddp_reduces_both_nets_with_bucket_views(self) -> None:
        self._run(gradient_as_bucket_view=True, schedule="rail_1f1b")

    def test_rail_1f1b_ddp_reduces_both_nets_without_bucket_views(self) -> None:
        self._run(gradient_as_bucket_view=False, schedule="rail_1f1b")

    def test_rail_zero_bubble_ddp_reduces_both_nets_with_bucket_views(
        self,
    ) -> None:
        self._run(gradient_as_bucket_view=True, schedule="rail_zero_bubble")

    def test_rail_zero_bubble_ddp_reduces_both_nets_without_bucket_views(
        self,
    ) -> None:
        self._run(gradient_as_bucket_view=False, schedule="rail_zero_bubble")

    def test_rail_zero_bubble_ddp_without_weight_accumulation_is_unreduced(
        self,
    ) -> None:
        run_local_multi_process_func(_run_unreduced_case, world_size=4, backend="nccl")
