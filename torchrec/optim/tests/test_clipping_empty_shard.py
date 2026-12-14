#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import tempfile
import unittest
from datetime import timedelta
from itertools import product

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchrec.optim.clipping import GradientClipping, GradientClippingOptimizer
from torchrec.optim.keyed import KeyedOptimizerWrapper


def _run_empty_shard(
    rank: int, rendezvous: str, norm_type: float, all_empty: bool
) -> None:
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method="file://" + rendezvous,
        timeout=timedelta(seconds=20),
    )
    try:
        process_group = dist.group.WORLD
        assert process_group is not None
        for fast_clip, scale in product((False, True), (1.0, 0.5)):
            parameter = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
            optimizer = GradientClippingOptimizer(
                KeyedOptimizerWrapper(
                    {"embedding": parameter},
                    lambda params: torch.optim.SGD(params, lr=1.0),
                ),
                clipping=GradientClipping.NORM,
                max_gradient=1.0,
                norm_type=norm_type,
                enable_global_grad_clip=True,
                param_to_pgs={parameter: [process_group]},
                fast_grad_clip=fast_clip,
            )
            active = rank == 1 and not all_empty
            if active:
                parameter.grad = torch.tensor([3.0, 4.0], dtype=torch.float64)
            optimizer.set_step_grad_scale(scale)
            optimizer.step()
            expected_norm = (
                0.0 if all_empty else {1.0: 7.0, 2.0: 5.0, float("inf"): 4.0}[norm_type]
            )
            expected_norm *= scale
            total_norm = optimizer.last_total_grad_norm
            assert total_norm is not None
            torch.testing.assert_close(
                total_norm,
                torch.tensor(expected_norm, dtype=torch.float64),
            )
            expected_parameter = torch.ones_like(parameter)
            if active:
                expected_parameter -= (
                    scale
                    * torch.tensor([3.0, 4.0], dtype=torch.float64)
                    / (expected_norm + 1e-6)
                )
            else:
                assert parameter.grad is None
            torch.testing.assert_close(parameter, expected_parameter)
    finally:
        dist.destroy_process_group()


class TestEmptyLocalShard(unittest.TestCase):
    def test_global_clipping_with_inactive_shards(self) -> None:
        for norm_type in (1.0, 2.0, float("inf")):
            for all_empty in (False, True):
                with self.subTest(norm_type=norm_type, all_empty=all_empty):
                    with tempfile.TemporaryDirectory() as directory:
                        mp.spawn(
                            _run_empty_shard,
                            args=(
                                os.path.join(directory, "rendezvous"),
                                norm_type,
                                all_empty,
                            ),
                            nprocs=2,
                            join=True,
                        )


if __name__ == "__main__":
    unittest.main()
