#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import torch
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.optim.replica_aware_rowwise_adagrad import (
    ReplicaAwareRowWiseAdagrad,
    ReplicaAwareTBEOptimizer,
)
from torchrec.optim.rowwise_adagrad import RowWiseAdagrad


def _run_optimizer_parity(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        torch.manual_seed(0)
        replica = torch.nn.EmbeddingBag(8, 4, mode="sum", sparse=True)
        reference = torch.nn.EmbeddingBag(8, 4, mode="sum", sparse=True)
        reference.load_state_dict(replica.state_dict())
        reference_opt = RowWiseAdagrad(reference.parameters(), lr=0.2, eps=1e-8)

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


def _run_tbe_optimizer_parity(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        torch.manual_seed(0)
        flat_weight = torch.nn.Parameter(torch.randn(12))
        table_params = {
            "table_0": flat_weight[:8].view(4, 2).detach().requires_grad_(True),
            "table_1": flat_weight[8:].view(2, 2).detach().requires_grad_(True),
        }
        reference_params = {
            name: torch.nn.Parameter(param.detach().clone())
            for name, param in table_params.items()
        }
        optimizer = ReplicaAwareTBEOptimizer(
            params=table_params,
            gradient_offsets={"table_0": 0, "table_1": 8},
            flat_weight=flat_weight,
            process_group=ctx.pg,
            lr=0.2,
            eps=1e-8,
        )
        reference_opt = RowWiseAdagrad(reference_params.values(), lr=0.2, eps=1e-8)

        local_indices = (
            torch.tensor([0, 1, 8, 9]) if rank == 0 else torch.tensor([2, 3, 8, 9])
        )
        local_values = (
            torch.tensor([1.0, 2.0, 3.0, 4.0])
            if rank == 0
            else torch.tensor([5.0, 6.0, 7.0, 8.0])
        )
        flat_weight.grad = torch.sparse_coo_tensor(
            local_indices.unsqueeze(0), local_values, flat_weight.shape
        )
        optimizer.step()

        reference_params["table_0"].grad = torch.tensor(
            [[1.0, 2.0], [5.0, 6.0], [0.0, 0.0], [0.0, 0.0]]
        )
        reference_params["table_1"].grad = torch.tensor([[10.0, 12.0], [0.0, 0.0]])
        reference_opt.step()

        for name, param in table_params.items():
            reference_param = reference_params[name]
            torch.testing.assert_close(param, reference_param)
            torch.testing.assert_close(
                optimizer.state[param]["sum"],
                reference_opt.state[reference_param]["sum"],
            )


class ReplicaAwareRowWiseAdagradTest(MultiProcessTestBase):
    def test_matches_single_authoritative_optimizer(self) -> None:
        self._run_multi_process_test(callable=_run_optimizer_parity, world_size=2)

    def test_tbe_flat_gradient_adapter_matches_authoritative_optimizer(self) -> None:
        self._run_multi_process_test(callable=_run_tbe_optimizer_parity, world_size=2)
