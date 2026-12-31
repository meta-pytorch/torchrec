#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from typing import cast
from unittest.mock import MagicMock

import torch
import torch.distributed as dist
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


def _run_half_precision_tables_keep_fp32_state(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank=rank, world_size=world_size, backend="gloo") as ctx:
        assert ctx.pg is not None
        torch.manual_seed(0)
        flat_weight = torch.nn.Parameter(torch.randn(6, 2).half())
        # FBGEMM OptimType.NONE with enable_none_fp32_gradients().
        flat_weight.grad_dtype = None
        table_params = {
            "table_0": flat_weight[:4].detach().requires_grad_(True),
            "table_1": flat_weight[4:].detach().requires_grad_(True),
        }
        reference_params = {
            name: torch.nn.Parameter(param.detach().float())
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
        for param in table_params.values():
            assert optimizer.state[param]["sum"].dtype == torch.float32

        # Squares of these gradients underflow in FP16.
        flat_weight.grad = torch.sparse_coo_tensor(
            torch.tensor([[0, 5]]), torch.full((2, 2), 1e-4), flat_weight.shape
        )
        optimizer.step()
        reference_grads = {
            "table_0": torch.zeros(4, 2),
            "table_1": torch.zeros(2, 2),
        }
        reference_grads["table_0"][0] = 2e-4
        reference_grads["table_1"][1] = 2e-4
        for name, param in reference_params.items():
            param.grad = reference_grads[name]
        reference_opt.step()

        for name, param in table_params.items():
            reference_param = reference_params[name]
            torch.testing.assert_close(
                optimizer.state[param]["sum"],
                reference_opt.state[reference_param]["sum"],
            )
            torch.testing.assert_close(param, reference_param.detach().half())


def _tbe_optimizer_with_weight_dtype(dtype: torch.dtype) -> ReplicaAwareTBEOptimizer:
    flat_weight = torch.nn.Parameter(torch.randn(6, 2).to(dtype))
    return ReplicaAwareTBEOptimizer(
        params={
            "table_0": flat_weight[:4].detach().requires_grad_(True),
            "table_1": flat_weight[4:].detach().requires_grad_(True),
        },
        gradient_offsets={"table_0": 0, "table_1": 8},
        flat_weight=flat_weight,
        process_group=cast(dist.ProcessGroup, MagicMock(spec=dist.ProcessGroup)),
        lr=0.2,
        eps=1e-8,
    )


class ReplicaAwareTBEOptimizerWeightDtypeTest(unittest.TestCase):
    def test_rejects_bf16_tables(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            r"supports only FP32 and FP16 TBE weights, got torch\.bfloat16 for "
            r"tables \['table_0', 'table_1'\]",
        ):
            _tbe_optimizer_with_weight_dtype(torch.bfloat16)

    def test_rejects_table_narrower_than_flat_weight_rows(self) -> None:
        flat_weight = torch.nn.Parameter(torch.randn(6, 4))
        with self.assertRaisesRegex(ValueError, "has dim 2, but the flat TBE"):
            ReplicaAwareTBEOptimizer(
                params={
                    "table_0": torch.zeros(4, 2, requires_grad=True),
                },
                gradient_offsets={"table_0": 0},
                flat_weight=flat_weight,
                process_group=cast(
                    dist.ProcessGroup, MagicMock(spec=dist.ProcessGroup)
                ),
                lr=0.2,
                eps=1e-8,
            )

    def test_accepts_fp32_and_fp16_tables(self) -> None:
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                optimizer = _tbe_optimizer_with_weight_dtype(dtype)
                self.assertEqual(len(optimizer.params), 2)


class ReplicaAwareRowWiseAdagradTest(MultiProcessTestBase):
    def test_matches_single_authoritative_optimizer(self) -> None:
        self._run_multi_process_test(callable=_run_optimizer_parity, world_size=2)

    def test_tbe_flat_gradient_adapter_matches_authoritative_optimizer(self) -> None:
        self._run_multi_process_test(callable=_run_tbe_optimizer_parity, world_size=2)

    def test_tbe_adapter_keeps_fp32_state_for_half_precision_tables(self) -> None:
        self._run_multi_process_test(
            callable=_run_half_precision_tables_keep_fp32_state, world_size=2
        )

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
