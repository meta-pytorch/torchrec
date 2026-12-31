#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from collections.abc import MutableMapping
from typing import Any, cast

import torch
import torch.distributed as dist
from fbgemm_gpu.split_embedding_configs import EmbOptimType, SparseType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
    EmbeddingLocation,
    PoolingMode,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    ComputeDevice,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.optim.replica_aware_rowwise_adagrad import (
    ReplicaAwareTBEOptimizer,
    ReplicaGradientReduction,
    SparseRowExchange,
)

_ROWS: list[int] = [2000, 500, 1200]
_DIM: int = 32
_VBE_BATCH_SIZES: list[list[int]] = [[30, 21], [51, 10], [25, 25]]
_LR: float = 0.05
_EPS: float = 1e-8


def _weights(tbe: SplitTableBatchedEmbeddingBagsCodegen) -> torch.Tensor:
    return cast(torch.Tensor, tbe.weights_dev)


def _make_tbe(device: torch.device) -> SplitTableBatchedEmbeddingBagsCodegen:
    tbe = SplitTableBatchedEmbeddingBagsCodegen(
        [(rows, _DIM, EmbeddingLocation.DEVICE, ComputeDevice.CUDA) for rows in _ROWS],
        optimizer=EmbOptimType.NONE,
        pooling_mode=PoolingMode.SUM,
        weights_precision=SparseType.FP16,
        device=device,
    )
    tbe.enable_none_fp32_gradients()
    with torch.no_grad():
        generator = torch.Generator().manual_seed(1)
        weights = _weights(tbe)
        initial = torch.rand(weights.shape, generator=generator) * 0.02 - 0.01
        weights.copy_(initial.to(weights.dtype))
    return tbe


def _make_optimizer(
    tbe: SplitTableBatchedEmbeddingBagsCodegen,
    process_group: dist.ProcessGroup,
    reduction: ReplicaGradientReduction,
    row_exchange: SparseRowExchange | None = None,
) -> ReplicaAwareTBEOptimizer:
    weights = list(tbe.split_embedding_weights())
    return ReplicaAwareTBEOptimizer(
        params={
            f"t{index}": weight.detach().requires_grad_(True)
            for index, weight in enumerate(weights)
        },
        gradient_offsets={
            f"t{index}": int(offset)
            for index, offset in enumerate(
                cast(list[int], tbe.weights_physical_offsets)
            )
        },
        flat_weight=_weights(tbe),
        process_group=process_group,
        gradient_reduction=reduction,
        lr=_LR,
        eps=_EPS,
        row_exchange=row_exchange,
    )


def _batch(
    vbe: bool, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, dict[str, list[list[int]]]]:
    """Skewed ids so that the two replicas touch many of the same rows."""
    batch_sizes = [sum(per_rank) for per_rank in _VBE_BATCH_SIZES] if vbe else None
    generator = torch.Generator().manual_seed(seed)
    lengths, values = [], []
    for table, rows in enumerate(_ROWS):
        num_bags = batch_sizes[table] if batch_sizes is not None else 64
        bag_lengths = torch.randint(0, 12, (num_bags,), generator=generator)
        lengths.append(bag_lengths)
        uniform = torch.rand(int(bag_lengths.sum()), generator=generator)
        values.append((rows * uniform.pow(3)).long().clamp_max(rows - 1))
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long), torch.cat(lengths).cumsum(0)]
    )
    kwargs = {"batch_size_per_feature_per_rank": _VBE_BATCH_SIZES} if vbe else {}
    return torch.cat(values).to(device), offsets.to(device), kwargs


def _backward(
    tbe: SplitTableBatchedEmbeddingBagsCodegen,
    batch: tuple[torch.Tensor, torch.Tensor, dict[str, list[list[int]]]],
    seed: int,
) -> None:
    indices, offsets, kwargs = batch
    output = tbe(indices, offsets, **kwargs)
    generator = torch.Generator().manual_seed(seed)
    output.backward(torch.randn(output.shape, generator=generator).to(output))


def _set_lr(optimizer: ReplicaAwareTBEOptimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        cast(MutableMapping[str, Any], group)["lr"] = lr


def _row_state(optimizer: ReplicaAwareTBEOptimizer) -> torch.Tensor:
    return torch.cat(
        [
            optimizer.state[param]["sum"].reshape(-1)
            for param in optimizer.params.values()
        ]
    )


def _run_sparse_row_exchange(
    rank: int,
    world_size: int,
    early_launch: bool,
    apply_before_next_lookup: bool,
    use_all_gather: bool,
    use_backward_lr: bool,
    reduction: ReplicaGradientReduction,
    vbe: bool,
    backwards_per_step: int,
) -> None:
    """Compare the row exchange with the dense all-reduce reference.

    Each step sets one learning rate before backward and another before
    ``step()``, as a trainer that advances its schedule between the two does.
    The reference keeps the learning rate the candidate should use.
    """
    with MultiProcessContext(rank=rank, world_size=world_size, backend="nccl") as ctx:
        assert ctx.pg is not None
        device = ctx.device
        reference = _make_tbe(device)
        candidate = _make_tbe(device)
        candidate.enable_none_deferred_unique_count()
        size_group = dist.new_group(backend="gloo")
        exchange_group = dist.new_group(backend="nccl")
        assert isinstance(size_group, dist.ProcessGroup)
        assert isinstance(exchange_group, dist.ProcessGroup)
        reference_opt = _make_optimizer(reference, ctx.pg, reduction)
        candidate_opt = _make_optimizer(
            candidate,
            ctx.pg,
            reduction,
            SparseRowExchange(
                count_source=candidate,
                size_group=size_group,
                process_group=exchange_group,
                peer_rank=1 - rank,
                num_rows=candidate.total_hash_size,
                dim=candidate.max_D,
                early_launch=early_launch,
                apply_before_next_lookup=apply_before_next_lookup,
                use_all_gather=use_all_gather,
                use_backward_lr=use_backward_lr,
            ),
        )
        reference_opt.init_state()
        candidate_opt.init_state()

        # A backward that no step follows (e.g. a model-stats pass) is dropped.
        stray = _batch(vbe, seed=99 + rank, device=device)
        for tbe, optimizer in ((reference, reference_opt), (candidate, candidate_opt)):
            _backward(tbe, stray, seed=98)
            optimizer.zero_grad()

        for step in range(4):
            backward_lr = _LR * (1.0 + 0.5 * step)
            step_lr = 3.0 * backward_lr
            batches = [
                _batch(vbe, seed=1000 * step + 10 * micro + rank, device=device)
                for micro in range(backwards_per_step)
            ]
            for tbe, optimizer in (
                (reference, reference_opt),
                (candidate, candidate_opt),
            ):
                _set_lr(optimizer, backward_lr)
                for micro, batch in enumerate(batches):
                    _backward(tbe, batch, seed=7 + step + 100 * rank + 1000 * micro)
            _set_lr(reference_opt, backward_lr if use_backward_lr else step_lr)
            _set_lr(candidate_opt, step_lr)
            reference_opt.step()
            candidate_opt.step()
            reference_opt.zero_grad()
            candidate_opt.zero_grad()

        # A deferred update is flushed by the module state_dict.
        candidate.state_dict()
        torch.cuda.synchronize()

        weights = _weights(candidate).detach()
        state = _row_state(candidate_opt)
        # The kernel and the dense RowWise Adagrad round FP16 weights
        # independently; a wrong row, scale or learning rate moves a weight by
        # about the update size (~lr).
        torch.testing.assert_close(
            weights.float(), _weights(reference).detach().float(), rtol=0, atol=2e-3
        )
        torch.testing.assert_close(state, _row_state(reference_opt), rtol=1e-5, atol=0)
        assert not torch.equal(weights, _weights(_make_tbe(device)).detach())

        # Both replicas apply bitwise-identical updates.
        gathered_weights = [torch.empty_like(weights) for _ in range(world_size)]
        gathered_states = [torch.empty_like(state) for _ in range(world_size)]
        dist.all_gather(gathered_weights, weights.contiguous(), group=ctx.pg)
        dist.all_gather(gathered_states, state, group=ctx.pg)
        assert torch.equal(gathered_weights[0], gathered_weights[1])
        assert torch.equal(gathered_states[0], gathered_states[1])


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.device_count() >= 2,
    "needs two GPUs",
)
@unittest.skipIf(
    not hasattr(
        SplitTableBatchedEmbeddingBagsCodegen, "enable_none_deferred_unique_count"
    ),
    "needs an fbgemm_gpu with OptimType.NONE training support",
)
class SparseRowExchangeGPUTest(MultiProcessTestBase):
    def _run(
        self,
        *,
        early_launch: bool = False,
        apply_before_next_lookup: bool = False,
        use_all_gather: bool = False,
        use_backward_lr: bool = False,
        reduction: ReplicaGradientReduction = ReplicaGradientReduction.SUM,
        vbe: bool = False,
        backwards_per_step: int = 1,
    ) -> None:
        self._run_multi_process_test(
            callable=_run_sparse_row_exchange,
            world_size=2,
            early_launch=early_launch,
            apply_before_next_lookup=apply_before_next_lookup,
            use_all_gather=use_all_gather,
            use_backward_lr=use_backward_lr,
            reduction=reduction,
            vbe=vbe,
            backwards_per_step=backwards_per_step,
        )

    def test_p2p_exchange_in_step(self) -> None:
        self._run()

    def test_accumulated_backwards(self) -> None:
        self._run(backwards_per_step=2, reduction=ReplicaGradientReduction.MEAN)

    def test_early_launch_with_vbe(self) -> None:
        self._run(early_launch=True, vbe=True)

    def test_early_launch_accumulated_backwards(self) -> None:
        self._run(
            early_launch=True,
            apply_before_next_lookup=True,
            backwards_per_step=2,
            reduction=ReplicaGradientReduction.MEAN,
        )

    def test_all_gather_applied_before_next_lookup(self) -> None:
        self._run(
            use_all_gather=True,
            apply_before_next_lookup=True,
            reduction=ReplicaGradientReduction.MEAN,
        )

    def test_early_deferred_all_gather_with_backward_lr(self) -> None:
        self._run(
            early_launch=True,
            apply_before_next_lookup=True,
            use_all_gather=True,
            use_backward_lr=True,
            reduction=ReplicaGradientReduction.MEAN,
            vbe=True,
        )
