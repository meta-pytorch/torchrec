#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import torch
from torchrec.distributed.benchmark.benchmark_triton_tbe import (
    run_batch_size_sweep,
    TritonTBEBatchSizeSweepConfig,
)


class BatchSizeSweepTest(unittest.TestCase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "CUDA is required for Triton TBE benchmarks",
    )
    def test_batch_size_sweep(self) -> None:
        config = TritonTBEBatchSizeSweepConfig()
        result = run_batch_size_sweep(config)
        summary = result.summary()
        print(summary)

        self.assertEqual(len(result.first_pass_ms), config.num_sweep_batches)
        self.assertEqual(len(result.second_pass_ms), config.num_sweep_batches)
        self.assertLess(summary["second_pass_total_s"], summary["first_pass_total_s"])
