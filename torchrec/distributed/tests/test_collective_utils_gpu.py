#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from torchrec.distributed.tests import test_collective_utils
from torchrec.test_utils.gpu import require_cuda_devices


class CollectiveUtilsTest(unittest.TestCase):
    def setUp(self) -> None:
        require_cuda_devices(2)
        self.case = test_collective_utils.CollectiveUtilsTest()
        self.case.setUp()
        self.addCleanup(self.case.tearDown)

    def test_is_leader_nccl(self) -> None:
        self.case._check_is_leader_nccl()

    def test_invoke_on_rank_and_broadcast_result_nccl(self) -> None:
        self.case._check_invoke_on_rank_and_broadcast_result_nccl()

    def test_run_on_leader_decorator_nccl(self) -> None:
        self.case._check_run_on_leader_decorator_nccl()
