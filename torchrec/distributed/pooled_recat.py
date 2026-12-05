#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Rank-major to batch-major copy of a fixed-batch pooled all-to-all output in one
kernel launch.

The wait of `alltoall_pooled` turns the received buffer (rank ``r``'s chunk is a
row-major ``[batch_size, padded_dims[r]]`` block) into the ``[batch_size,
sum(dims)]`` output with a split, per-rank views and slices and a cat: about
three host ops per rank and one copy kernel. `rank_major_to_batch_major` is the
same copy from a per-tile table cached per layout, with a few host operations
per call instead of about three per rank. Pure data movement: the result is
bitwise equal.
"""

from typing import Dict, List, Sequence, Tuple

import torch
import triton
import triton.language as tl

# Columns and rows per program.
_BLOCK_D = 512
_BLOCK_B = 8
# Rows per launch: the row blocks are grid axis 1, at most 65535 programs.
_MAX_ROWS_PER_LAUNCH: int = 65535 * _BLOCK_B

# Per tile: the padded columns of the ranks before the tile's rank (its chunk
# starts at batch_size times that), its first column in the chunk, the chunk's row
# stride, its output column and its number of columns; and the number of tiles.
# Independent of the batch size, so one table per layout and device.
_TileTables = Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int
]
_TABLES: Dict[Tuple[Tuple[int, ...], Tuple[int, ...], torch.device], _TileTables] = {}


@triton.jit
def _rank_major_to_batch_major_kernel(
    src_ptr,
    out_ptr,
    tile_prefix_ptr,
    tile_col_ptr,
    tile_stride_ptr,
    tile_out_col_ptr,
    tile_ncols_ptr,
    B,
    D,
    b_start,
    BLOCK_D: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    t = tl.program_id(0)
    src0 = B * tl.load(tile_prefix_ptr + t) + tl.load(tile_col_ptr + t)
    stride = tl.load(tile_stride_ptr + t)
    out_col = tl.load(tile_out_col_ptr + t)
    ncols = tl.load(tile_ncols_ptr + t)
    c = tl.arange(0, BLOCK_D)
    col_ok = c < ncols
    for i in tl.static_range(BLOCK_B):
        b = b_start + (tl.program_id(1) * BLOCK_B + i).to(tl.int64)
        mask = col_ok & (b < B)
        v = tl.load(src_ptr + src0 + b * stride + c, mask=mask)
        tl.store(out_ptr + b * D + out_col + c, v, mask=mask)


def _tile_tables(
    padded_dims: Sequence[int],
    dims: Sequence[int],
    device: torch.device,
) -> _TileTables:
    key = (tuple(padded_dims), tuple(dims), device)
    tables = _TABLES.get(key)
    if tables is None:
        prefix: List[int] = []
        col: List[int] = []
        stride: List[int] = []
        out_col: List[int] = []
        ncols: List[int] = []
        padded_before = 0
        out_rank = 0
        for p, d in zip(padded_dims, dims):
            for c0 in range(0, d, _BLOCK_D):
                prefix.append(padded_before)
                col.append(c0)
                stride.append(p)
                out_col.append(out_rank + c0)
                ncols.append(min(_BLOCK_D, d - c0))
            padded_before += p
            out_rank += d
        cols = torch.tensor(
            [prefix, col, stride, out_col, ncols], dtype=torch.int64, device=device
        )
        tables = (cols[0], cols[1], cols[2], cols[3], cols[4], len(prefix))
        _TABLES[key] = tables
    return tables


def rank_major_to_batch_major(
    flat: torch.Tensor,
    batch_size: int,
    padded_dims: Sequence[int],
    dims: Sequence[int],
) -> torch.Tensor:
    """
    Returns the contiguous ``(batch_size, sum(dims))`` tensor
    ``torch.cat([chunk_r.view(batch_size, padded_dims[r])[:, :dims[r]]], dim=1)``,
    where ``chunk_r`` are consecutive ``batch_size * padded_dims[r]`` pieces of
    ``flat``.

    Args:
        flat (torch.Tensor): 1-D contiguous CUDA all-to-all output, rank-major.
        batch_size (int): local batch size.
        padded_dims (Sequence[int]): columns of each rank's chunk in ``flat``
            (with codec padding).
        dims (Sequence[int]): columns of each rank's chunk kept in the result.

    Returns:
        torch.Tensor: the batch-major output.
    """
    assert flat.is_cuda and flat.dim() == 1 and flat.is_contiguous()
    assert len(padded_dims) == len(dims)
    assert all(p >= d for p, d in zip(padded_dims, dims))
    assert flat.numel() == batch_size * sum(padded_dims)
    total = sum(dims)
    out = torch.empty((batch_size, total), dtype=flat.dtype, device=flat.device)
    if batch_size == 0 or total == 0:
        return out
    prefix, col, stride, out_col, ncols, n_tiles = _tile_tables(
        padded_dims, dims, flat.device
    )
    with torch.cuda.device(flat.device):
        for b_start in range(0, batch_size, _MAX_ROWS_PER_LAUNCH):
            rows = min(_MAX_ROWS_PER_LAUNCH, batch_size - b_start)
            _rank_major_to_batch_major_kernel[(n_tiles, triton.cdiv(rows, _BLOCK_B))](
                flat,
                out,
                prefix,
                col,
                stride,
                out_col,
                ncols,
                batch_size,
                total,
                b_start,
                BLOCK_D=_BLOCK_D,
                BLOCK_B=_BLOCK_B,
            )
    return out
