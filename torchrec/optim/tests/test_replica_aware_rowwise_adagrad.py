#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from typing import cast
from unittest.mock import MagicMock

import torch
import torch.distributed as dist
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.optim.replica_aware_rowwise_adagrad import ReplicaAwareRowWiseAdagrad
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad


def _run_optimizer_parity(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        torch.manual_seed(0)
        replica = torch.nn.EmbeddingBag(8, 4, mode="sum", sparse=True)
        reference = torch.nn.EmbeddingBag(8, 4, mode="sum", sparse=True)
        reference.load_state_dict(replica.state_dict())
        reference_opt = RowWiseAdagrad(
            reference.parameters(), lr=0.2, eps=1e-8, sparse_gradients=True
        )

        pre_2d_ids = torch.tensor([0, 2, 2, 5])
        reference_opt.zero_grad()
        reference(pre_2d_ids, torch.tensor([0])).square().sum().backward()
        reference_opt.step()
        replica.load_state_dict(reference.state_dict())
        distributed_opt = ReplicaAwareRowWiseAdagrad(
            replica.parameters(), process_group=ctx.pg, lr=0.2, eps=1e-8
        )
        distributed_opt.load_state_dict(copy.deepcopy(reference_opt.state_dict()))

        batches = (
            (torch.tensor([0, 0, 2]), torch.tensor([1, 3, 3])),
            (torch.tensor([2, 4, 6]), torch.tensor([0, 4, 7])),
            (torch.tensor([1, 2, 7]), None),
        )
        for rank_zero_ids, rank_one_ids in batches:
            local_ids = rank_zero_ids if rank == 0 else rank_one_ids
            distributed_opt.zero_grad()
            if local_ids is not None:
                replica(local_ids, torch.tensor([0])).square().sum().backward()
            distributed_opt.step()
            assert replica.weight.grad is not None
            assert not replica.weight.grad.is_sparse

            reference_opt.zero_grad()
            reference(rank_zero_ids, torch.tensor([0])).square().sum().backward()
            if rank_one_ids is not None:
                reference(rank_one_ids, torch.tensor([0])).square().sum().backward()
            reference_opt.step()

            torch.testing.assert_close(replica.weight, reference.weight)
            torch.testing.assert_close(
                distributed_opt.state[replica.weight]["sum"],
                reference_opt.state[reference.weight]["sum"],
            )


class ReplicaAwareRowWiseAdagradTest(MultiProcessTestBase):
    def test_matches_single_authoritative_optimizer(self) -> None:
        self._run_multi_process_test(callable=_run_optimizer_parity, world_size=2)

    def test_rejects_weight_decay(self) -> None:
        embedding = torch.nn.EmbeddingBag(8, 4, mode="sum", sparse=True)
        with self.assertRaisesRegex(ValueError, "weight_decay=0"):
            ReplicaAwareRowWiseAdagrad(
                embedding.parameters(),
                process_group=cast(
                    dist.ProcessGroup, MagicMock(spec=dist.ProcessGroup)
                ),
                weight_decay=0.01,
            )
