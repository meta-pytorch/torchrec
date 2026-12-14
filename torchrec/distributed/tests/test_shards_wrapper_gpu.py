#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, List, Optional

import torch
import torch.distributed._functional_collectives as funcol
from torch import distributed as dist
from torchrec.distributed.shards_wrapper import LocalShardsWrapper
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.test_utils import skip_if_asan_class
from torchrec.test_utils.gpu import require_cuda_devices


def all_gather_into_tensor(
    rank: int,
    world_size: int,
    backend: str,
    expected_result: torch.Tensor,
    shards_wrapper: List[LocalShardsWrapper],
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        assert ctx.pg is not None
        local_shards_wrapper = shards_wrapper[ctx.rank]
        output_tensor = funcol.all_gather_tensor(
            local_shards_wrapper, gather_dim=0, group=ctx.pg
        )
        torch.testing.assert_close(output_tensor.cpu(), expected_result)


def all_gather_object(
    rank: int,
    world_size: int,
    backend: str,
    expected_result: List[torch.Tensor],
    shards_wrapper: List[LocalShardsWrapper],
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        local_shards_wrapper = shards_wrapper[ctx.rank]
        output: List[Any] = [None] * world_size
        dist.distributed_c10d.all_gather_object(
            output,
            local_shards_wrapper,
        )
        for i in range(world_size):
            torch.testing.assert_close(
                # pyrefly: ignore[missing-attribute]
                output[i]._local_shards[0],
                shards_wrapper[i]._local_shards[0],
            )


@skip_if_asan_class
class LocalShardsWrapperDistributedTest(MultiProcessTestBase):
    def setUp(self) -> None:
        require_cuda_devices(2)
        super().setUp()

    def test_shards_wrapper_all_gather_into_tensor(self) -> None:
        world_size = 2
        backend = "nccl"
        values = torch.arange(40, dtype=torch.float32).view(8, 5)
        shards_0 = [values[:4].to("cuda:0")]
        shards_1 = [values[4:].to("cuda:1")]
        expected_result = torch.cat(
            [torch.cat(shards_0, dim=0).cpu(), torch.cat(shards_1, dim=0).cpu()], dim=0
        )
        offsets = [(0, 0)]

        # shards wrapper for rank 0 and rank 1, offsets don't matter
        # pyrefly: ignore[bad-argument-type]
        ls_0 = LocalShardsWrapper(local_shards=shards_0, local_offsets=offsets)
        # pyrefly: ignore[bad-argument-type]
        ls_1 = LocalShardsWrapper(local_shards=shards_1, local_offsets=offsets)

        self._run_multi_process_test(
            callable=all_gather_into_tensor,
            shards_wrapper=[
                ls_0,
                ls_1,
            ],
            expected_result=expected_result,
            world_size=world_size,
            backend=backend,
        )

    def test_shards_wrapper_all_gather_object(self) -> None:
        world_size = 2
        backend = "nccl"
        shards_0 = [torch.rand((4, 5), device=torch.device("cuda:0"))]
        shards_1 = [torch.zeros((4, 5), device=torch.device("cuda:1"))]
        expected_result = [shards_0[0], shards_1[0]]
        offsets = [(0, 0)]

        # shards wrapper for rank 0 and rank 1, offsets don't matter
        # pyrefly: ignore[bad-argument-type]
        ls_0 = LocalShardsWrapper(local_shards=shards_0, local_offsets=offsets)
        # pyrefly: ignore[bad-argument-type]
        ls_1 = LocalShardsWrapper(local_shards=shards_1, local_offsets=offsets)

        self._run_multi_process_test(
            callable=all_gather_object,
            shards_wrapper=[
                ls_0,
                ls_1,
            ],
            expected_result=expected_result,
            world_size=world_size,
            backend=backend,
        )
