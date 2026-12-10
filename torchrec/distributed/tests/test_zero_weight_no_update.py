#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import cast, List
from unittest import mock

import torch
import torch.distributed as dist
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    EmbeddingLocation,
    PoolingMode,
    SplitTableBatchedEmbeddingBagsCodegen,
    WeightDecayMode,
)
from torch import nn
from torchrec.distributed.batched_embedding_kernel import (
    BaseBatchedEmbedding,
    BatchedFusedEmbedding,
    BatchedTPUEmbedding,
    ZeroCollisionKeyValueEmbedding,
)
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.sharding_plan import construct_module_sharding_plan, row_wise
from torchrec.distributed.types import ModuleSharder, ShardingEnv
from torchrec.distributed.utils import zero_weight_no_update
from torchrec.modules.embedding_configs import EmbeddingConfig
from torchrec.modules.embedding_modules import EmbeddingCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class _RecordingTable(torch.nn.Module):
    """A nobag lookup that records each call's ids and whether it was recorded
    by autograd."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(10, 3))
        self.calls: List[tuple[List[int], bool]] = []

    def forward(self, indices: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        self.calls.append((indices.tolist(), torch.is_grad_enabled()))
        return self.weight.index_select(0, indices)


class _Kernel(BaseBatchedEmbedding[torch.Tensor]):
    """The kernel's forward over a given table, skipping the kernel's own TBE
    construction."""

    def __init__(self, table: nn.Module) -> None:
        torch.nn.Module.__init__(self)
        self.table = table
        self.hash_zch: tuple[torch.Tensor, None] | None = None
        self._embedding_table_index_type = torch.int64
        self._embedding_table_offset_type = torch.int64

    @property
    def emb_module(self) -> SplitTableBatchedEmbeddingBagsCodegen:
        return cast(SplitTableBatchedEmbeddingBagsCodegen, self.table)

    def _get_hash_zch_identities_and_metadata(
        self, features: object
    ) -> tuple[torch.Tensor, None] | None:
        return self.hash_zch


def _kernel(table: nn.Module) -> _Kernel:
    return _Kernel(table)


class ZeroWeightNoUpdateTest(unittest.TestCase):
    def setUp(self) -> None:
        # Two features, two rows; ids 7 and 8 are read only at weight 0.
        self.features = KeyedJaggedTensor(
            keys=["a", "b"],
            values=torch.tensor([1, 2, 7, 3, 4, 8, 5]),
            lengths=torch.tensor([2, 2, 2, 1]),
            weights=torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]),
        )

    def test_weight_zero_rows_get_no_gradient(self) -> None:
        table = _RecordingTable()
        kernel = _kernel(table)

        with zero_weight_no_update():
            output = kernel.forward(self.features)
        output.sum().backward()

        torch.testing.assert_close(
            output, table.weight[self.features.values()].detach()
        )
        self.assertEqual(table.calls, [([7, 8], False), ([1, 2, 3, 4, 5], True)])
        grad = table.weight.grad
        assert grad is not None
        touched = set(torch.nonzero(grad.abs().sum(1)).flatten().tolist())
        self.assertEqual(touched, {1, 2, 3, 4, 5})

    def test_weights_are_ignored_outside_the_scope(self) -> None:
        table = _RecordingTable()
        kernel = _kernel(table)
        with zero_weight_no_update():
            pass

        kernel.forward(self.features)

        self.assertEqual(table.calls, [([1, 2, 7, 3, 4, 8, 5], True)])

    def test_hash_zch_tables_are_rejected_inside_the_scope(self) -> None:
        kernel = _kernel(_RecordingTable())
        kernel.hash_zch = (torch.zeros(1), None)

        with zero_weight_no_update():
            with self.assertRaisesRegex(NotImplementedError, "hash-ZCH"):
                kernel.forward(self.features)

    def test_all_positive_weights_take_one_lookup(self) -> None:
        table = _RecordingTable()
        features = KeyedJaggedTensor(
            keys=["a"],
            values=torch.tensor([1, 2, 3]),
            lengths=torch.tensor([3]),
            weights=torch.tensor([1.0, 0.5, 2.0]),
        )

        with zero_weight_no_update():
            output = _kernel(table).forward(features)

        self.assertEqual(table.calls, [([1, 2, 3], True)])
        torch.testing.assert_close(output, table.weight[[1, 2, 3]])

    def test_negative_and_nan_weights_are_rejected_inside_the_scope(self) -> None:
        for bad in (-1.0, float("nan")):
            features = KeyedJaggedTensor(
                keys=["a"],
                values=torch.tensor([1, 2]),
                lengths=torch.tensor([2]),
                weights=torch.tensor([1.0, bad]),
            )
            with self.subTest(weight=bad), zero_weight_no_update():
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    _kernel(_RecordingTable()).forward(features)

    def test_kernels_without_the_split_lookup_are_rejected_inside_the_scope(
        self,
    ) -> None:
        for kernel, tables in (
            (ZeroCollisionKeyValueEmbedding, "KV-ZCH"),
            (BatchedTPUEmbedding, "TPU"),
        ):
            with self.subTest(tables=tables), zero_weight_no_update():
                with self.assertRaisesRegex(NotImplementedError, tables):
                    kernel.forward(mock.MagicMock(), self.features)


class RealTbeSplitLookupTest(unittest.TestCase):
    def test_split_lookup_matches_an_unsplit_lookup(self) -> None:
        # Three features over two tables; weight-0 positions are interleaved,
        # one bag is all weight 0, one id is read at both weights, two bags
        # are empty.
        tbe = SplitTableBatchedEmbeddingBagsCodegen(
            embedding_specs=[
                (10, 4, EmbeddingLocation.HOST, ComputeDevice.CPU),
                (6, 4, EmbeddingLocation.HOST, ComputeDevice.CPU),
            ],
            feature_table_map=[0, 0, 1],
            pooling_mode=PoolingMode.NONE,
            optimizer=EmbOptimType.EXACT_ROWWISE_ADAGRAD,
            device=torch.device("cpu"),
        )
        features = KeyedJaggedTensor(
            keys=["a", "b", "c"],
            values=torch.tensor([1, 2, 7, 3, 4, 4, 5, 8, 9, 6, 0, 5, 2, 3]),
            lengths=torch.tensor([3, 1, 0, 2, 3, 1, 2, 0, 2]),
            weights=torch.tensor(
                [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]
                + [0.0, 1.0]
            ),
        )
        with torch.no_grad():
            unsplit = tbe(indices=features.values(), offsets=features.offsets())

        with zero_weight_no_update():
            split = _kernel(tbe).forward(features)

        torch.testing.assert_close(split, unsplit, rtol=0, atol=0)


def _cpu_jagged_unique_indices(
    hash_size_cumsum: torch.Tensor,
    hash_size_offsets: torch.Tensor,
    offsets: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU stand-in for fbgemm.jagged_unique_indices, which has no CPU kernel,
    for one table: the raw ids are the dedup keys, and the unique count is
    spread over the bags as the op does."""
    unique, reverse = torch.unique(indices, return_inverse=True)
    bags = offsets.numel() - 1
    lengths = (
        unique.numel() // bags + (torch.arange(bags) < unique.numel() % bags).long()
    )
    out_offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    return lengths, out_offsets, unique, reverse


class ShardedFusedOptimizerTest(unittest.TestCase):
    """One fused-optimizer step of a sharded EmbeddingCollection with index
    dedup. CPU TBE has no Adam, so the optimizer is row-wise Adagrad with L2
    weight decay, which, like Adam, moves a row looked up with zero gradient."""

    def setUp(self) -> None:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        self.env: ShardingEnv = ShardingEnv.from_process_group(
            # pyrefly: ignore[bad-argument-type]
            dist.group.WORLD
        )

    def _sharded(self) -> tuple[nn.Module, SplitTableBatchedEmbeddingBagsCodegen]:
        ec = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="t",
                    embedding_dim=4,
                    num_embeddings=12,
                    feature_names=["ntp", "rollout"],
                )
            ],
            device=torch.device("cpu"),
        )
        sharder = EmbeddingCollectionSharder(
            fused_params={
                "optimizer": EmbOptimType.EXACT_ROWWISE_ADAGRAD,
                "learning_rate": 0.5,
                "weight_decay": 0.1,
                "weight_decay_mode": WeightDecayMode.L2,
            },
            use_index_dedup=True,
        )
        plan = construct_module_sharding_plan(
            ec,
            per_param_sharding={
                "t": row_wise(compute_kernel=EmbeddingComputeKernel.FUSED.value)
            },
            local_size=1,
            world_size=1,
            device_type="cpu",
            sharder=cast(ModuleSharder[nn.Module], sharder),
        )
        sharded = sharder.shard(ec, plan, self.env, torch.device("cpu"))
        sharded.train()
        kernels = [
            m
            for lookup in sharded._lookups
            for m in lookup.modules()
            if isinstance(m, BatchedFusedEmbedding)
        ]
        self.assertEqual(len(kernels), 1)
        return sharded, cast(
            SplitTableBatchedEmbeddingBagsCodegen, kernels[0].emb_module
        )

    def _step(self, sharded: nn.Module, features: KeyedJaggedTensor) -> None:
        with mock.patch.object(
            torch.ops.fbgemm,
            "jagged_unique_indices",
            wraps=_cpu_jagged_unique_indices,
        ):
            ntp = sharded(features).wait()["ntp"].values()
        coef = torch.arange(ntp.numel(), dtype=torch.float32).view_as(ntp) / 10 + 0.1
        (ntp * coef).sum().backward()

    def test_weight_zero_only_rows_keep_weights_and_optimizer_state(self) -> None:
        baseline, baseline_tbe = self._sharded()
        shared, shared_tbe = self._sharded()
        unscoped, unscoped_tbe = self._sharded()
        initial = baseline_tbe.split_embedding_weights()[0].clone()
        with torch.no_grad():
            shared_tbe.split_embedding_weights()[0].copy_(initial)
            unscoped_tbe.split_embedding_weights()[0].copy_(initial)
        # NTP reads rows 1-4; the rollout reads 5-7 and row 3 at weight 0.
        combined = KeyedJaggedTensor.from_lengths_sync(
            keys=["ntp", "rollout"],
            values=torch.tensor([1, 2, 3, 4, 3, 5, 6, 3, 7]),
            lengths=torch.tensor([3, 2, 3, 1]),
            weights=torch.tensor([1.0] * 5 + [0.0] * 4),
        )

        self._step(
            baseline,
            KeyedJaggedTensor.from_lengths_sync(
                keys=["ntp", "rollout"],
                values=torch.tensor([1, 2, 3, 4, 3]),
                lengths=torch.tensor([3, 2, 0, 0]),
            ),
        )
        with zero_weight_no_update():
            self._step(shared, combined)
        self._step(unscoped, combined)

        weights = shared_tbe.split_embedding_weights()[0]
        state = shared_tbe.split_optimizer_states()[0][0]
        baseline_state = baseline_tbe.split_optimizer_states()[0][0]
        torch.testing.assert_close(weights[5:8], initial[5:8], rtol=0, atol=0)
        torch.testing.assert_close(
            state[5:8], torch.zeros_like(state[5:8]), rtol=0, atol=0
        )
        torch.testing.assert_close(weights, baseline_tbe.split_embedding_weights()[0])
        torch.testing.assert_close(state, baseline_state)
        self.assertFalse(torch.equal(weights[1:5], initial[1:5]))
        # Without the scope the same lookup moves the weight-0-only rows.
        self.assertFalse(
            torch.equal(unscoped_tbe.split_embedding_weights()[0][5:8], initial[5:8])
        )

    def test_negative_weights_are_rejected_before_dedup_sums_them(self) -> None:
        sharded, _ = self._sharded()
        # Row 1 read at +1 and -1 would sum to weight 0 and be frozen.
        features = KeyedJaggedTensor.from_lengths_sync(
            keys=["ntp", "rollout"],
            values=torch.tensor([1, 1]),
            lengths=torch.tensor([1, 0, 1, 0]),
            weights=torch.tensor([1.0, -1.0]),
        )

        with zero_weight_no_update():
            with self.assertRaisesRegex(RuntimeError, "non-negative"):
                self._step(sharded, features)
