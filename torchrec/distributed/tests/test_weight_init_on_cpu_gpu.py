#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from torchrec.distributed.tests import test_weight_init_on_cpu
from torchrec.test_utils.gpu import require_cuda_devices


class GlobalMetadataMultiRankTest(unittest.TestCase):
    def setUp(self) -> None:
        require_cuda_devices(2)
        self.case = test_weight_init_on_cpu.GlobalMetadataMultiRankTest()
        self.case.setUp()
        self.addCleanup(self.case.tearDown)

    def test_sharding_does_not_misdescribe_remote_shards(self) -> None:
        self.case._check_sharding_does_not_misdescribe_remote_shards()
