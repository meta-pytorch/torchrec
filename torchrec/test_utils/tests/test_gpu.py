#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from unittest.mock import patch

from torchrec.test_utils.gpu import require_cuda_devices


class RequireCudaDevicesTest(unittest.TestCase):
    @patch("torchrec.test_utils.gpu.torch.cuda.device_count", return_value=0)
    @patch("torchrec.test_utils.gpu.torch.cuda.is_available", return_value=False)
    def test_missing_cuda_fails_instead_of_skipping(
        self, available: unittest.mock.Mock, count: unittest.mock.Mock
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "requires 1 allocated CUDA devices"):
            require_cuda_devices(1)
        available.assert_called_once()
        count.assert_called_once()

    @patch("torchrec.test_utils.gpu.torch.cuda.device_count", return_value=2)
    @patch("torchrec.test_utils.gpu.torch.cuda.is_available", return_value=True)
    def test_insufficient_devices_fail(
        self, available: unittest.mock.Mock, count: unittest.mock.Mock
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "requires 4 allocated CUDA devices"):
            require_cuda_devices(4)
        available.assert_called_once()
        count.assert_called_once()

    @patch(
        "torchrec.test_utils.gpu.torch.cuda.get_device_capability", return_value=(8, 0)
    )
    @patch("torchrec.test_utils.gpu.torch.cuda.get_device_name", return_value="A100")
    @patch(
        "torchrec.test_utils.gpu.torch.distributed.is_nccl_available",
        return_value=False,
    )
    @patch("torchrec.test_utils.gpu.torch.backends.cudnn.version", return_value=90000)
    @patch("torchrec.test_utils.gpu.torch.cuda.device_count", return_value=2)
    @patch("torchrec.test_utils.gpu.torch.cuda.is_available", return_value=True)
    def test_sufficient_devices_record_runtime(
        self,
        available: unittest.mock.Mock,
        count: unittest.mock.Mock,
        cudnn: unittest.mock.Mock,
        nccl: unittest.mock.Mock,
        name: unittest.mock.Mock,
        capability: unittest.mock.Mock,
    ) -> None:
        with self.assertLogs("torchrec.test_utils.gpu", level="WARNING") as logs:
            self.assertIsNone(require_cuda_devices(2))
        self.assertIn('"required_devices": 2', logs.output[0])
        self.assertIn('"visible_devices": 2', logs.output[0])
        self.assertIn('"cuda":', logs.output[0])
        self.assertIn('"name": "A100"', logs.output[1])
        self.assertEqual(name.call_count, 2)
        self.assertEqual(capability.call_count, 2)
