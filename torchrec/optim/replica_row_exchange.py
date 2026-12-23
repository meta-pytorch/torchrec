#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exchange touched embedding-row gradients between two replicas, then apply
row-wise Adagrad to the union of touched rows in one pass.

Each replica sends only the coalesced FP32 rows its own backward produced. The
receiver adds the peer rows to its own rows (a two-term FP32 sum is
order-independent, so both replicas compute bitwise-identical updates) and
updates every row touched by either replica exactly once.
"""

import torch
import torch.distributed as dist
import triton  # @manual
import triton.language as tl  # @manual
from torch import Tensor

_ROWS_PER_PROGRAM = 4


@triton.jit
def _apply_rowwise_adagrad(
    weight_ptr,
    state_ptr,
    table_rows,
    g,
    row_mask,
    cols,
    clr,
    eps,
    D: tl.constexpr,
):
    mask = row_mask[:, None] & (cols[None, :] < D)
    offsets = table_rows[:, None] * D + cols[None, :]
    w = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    state = tl.load(state_ptr + table_rows, mask=row_mask, other=0.0)
    state = state + tl.sum(g * g, axis=1) * (1.0 / D)
    std = tl.sqrt_rn(state) + eps
    w = w + (-clr) * tl.div_rn(g, std[:, None])
    tl.store(weight_ptr + offsets, w.to(weight_ptr.dtype.element_ty), mask=mask)
    tl.store(state_ptr + table_rows, state, mask=row_mask)


@triton.jit
def _load_rows(values_ptr, j, mask, cols, D):
    g = tl.load(values_ptr + j[:, None] * D + cols[None, :], mask=mask, other=0.0)
    return g.to(tl.float32)


@triton.jit
def _two_replica_update_kernel(
    first_rows_ptr,
    first_values_ptr,
    second_rows_ptr,
    second_values_ptr,
    first_slot_ptr,
    second_slot_ptr,
    weight_ptr,
    state_ptr,
    num_first,
    num_second,
    num_first_programs,
    clr,
    eps,
    grad_scale,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROWS: tl.constexpr,
):
    # "first" is the lower replica rank. Its rows (plus the second replica's
    # contribution where both touched a row) run in the first program range;
    # rows only the second replica touched run in the second range. Every row
    # takes the same branch and summation order on both replicas.
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols[None, :] < D
    if pid < num_first_programs:
        j = pid.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        row_mask = j < num_first
        mask = row_mask[:, None] & col_mask
        table_rows = tl.load(first_rows_ptr + j, mask=row_mask, other=0)
        g = _load_rows(first_values_ptr, j, mask, cols, D)
        other = tl.load(second_slot_ptr + table_rows, mask=row_mask, other=-1)
        has_other = row_mask & (other >= 0)
        other_j = tl.where(has_other, other, 0).to(tl.int64)
        g_other = _load_rows(
            second_values_ptr, other_j, has_other[:, None] & col_mask, cols, D
        )
        g = tl.where(has_other[:, None], g + g_other, g)
    else:
        j = (pid - num_first_programs).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        in_range = j < num_second
        table_rows = tl.load(second_rows_ptr + j, mask=in_range, other=0)
        covered = tl.load(first_slot_ptr + table_rows, mask=in_range, other=0)
        row_mask = in_range & (covered < 0)
        mask = row_mask[:, None] & col_mask
        g = _load_rows(second_values_ptr, j, mask, cols, D)
    _apply_rowwise_adagrad(
        weight_ptr,
        state_ptr,
        table_rows,
        g * grad_scale,
        row_mask,
        cols,
        clr,
        eps,
        D,
    )


def start_row_exchange_with_peer(
    own_rows: Tensor,
    own_values: Tensor,
    peer_num_rows: int,
    peer_rank: int,
    process_group: dist.ProcessGroup,
) -> tuple[Tensor, Tensor, list[dist.Work]]:
    """Start sending this replica's rows to its peer and receiving the peer's.

    Wait on the returned works before reading the received tensors.
    """
    peer_rows = torch.empty(
        (peer_num_rows,), dtype=own_rows.dtype, device=own_rows.device
    )
    peer_values = torch.empty(
        (peer_num_rows, *own_values.shape[1:]),
        dtype=own_values.dtype,
        device=own_values.device,
    )
    ops = []
    for send, recv in ((own_rows, peer_rows), (own_values, peer_values)):
        ops.append(dist.P2POp(dist.isend, send, peer_rank, process_group))
        ops.append(dist.P2POp(dist.irecv, recv, peer_rank, process_group))
    return peer_rows, peer_values, list(dist.batch_isend_irecv(ops))


def all_gather_rows(
    tensors: list[Tensor], process_group: dist.ProcessGroup
) -> tuple[list[Tensor], list[dist.Work]]:
    """All-gather equally sized row tensors; output index = group rank."""
    world = dist.get_world_size(process_group)
    gathered, works = [], []
    for tensor in tensors:
        out = torch.empty(
            (world, *tensor.shape), dtype=tensor.dtype, device=tensor.device
        )
        work = dist.all_gather_into_tensor(
            out, tensor.contiguous(), group=process_group, async_op=True
        )
        assert work is not None
        gathered.append(out)
        works.append(work)
    return gathered, works


def _row_slots(rows: Tensor, num_rows: int) -> Tensor:
    slots = torch.full((num_rows,), -1, dtype=torch.int32, device=rows.device)
    slots.index_copy_(
        0, rows, torch.arange(rows.numel(), dtype=torch.int32, device=rows.device)
    )
    return slots


def apply_two_replica_rowwise_adagrad(
    *,
    first_rows: Tensor,
    first_values: Tensor,
    second_rows: Tensor,
    second_values: Tensor,
    weight: Tensor,
    state: Tensor,
    lr: float,
    eps: float,
    grad_scale: float,
) -> None:
    """Apply row-wise Adagrad to every row touched by either replica.

    ``first_*`` belong to the lower replica rank and ``second_*`` to the
    higher one, on every replica. ``*_values`` are FP32 ``(rows, D)`` gradient
    rows, scaled by ``grad_scale`` after the replica sum. ``weight`` is
    ``(num_rows, D)``; ``state`` is the FP32 ``(num_rows,)`` accumulator. Row
    ids within each list are unique.
    """
    num_rows, dim = weight.shape
    num_first, num_second = first_rows.numel(), second_rows.numel()
    if num_first + num_second == 0:
        return
    first_programs = triton.cdiv(num_first, _ROWS_PER_PROGRAM)
    second_programs = triton.cdiv(num_second, _ROWS_PER_PROGRAM)
    _two_replica_update_kernel[(first_programs + second_programs,)](
        first_rows,
        first_values,
        second_rows,
        second_values,
        _row_slots(first_rows, num_rows),
        _row_slots(second_rows, num_rows),
        weight,
        state,
        num_first,
        num_second,
        first_programs,
        lr,
        eps,
        grad_scale,
        D=dim,
        BLOCK_D=triton.next_power_of_2(dim),
        ROWS=_ROWS_PER_PROGRAM,
    )
