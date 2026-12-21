#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""
sorted_index_select: drop-in for ``embeddings.index_select(0, reverse_indices)``
whose BACKWARD uses a sorted segment-reduce instead of the native index_add
(``indexFuncLargeIndex`` bf16 atomic scatter). Forward is identical (a gather);
only the backward differs, so this is a training-only optimization.

Design (chunk-split, sync-free):
- Sort reverse_indices on GPU (radix sort; output shape == input shape, no D2H).
- Per-row offsets via searchsorted on the sorted indices (off[r] = #(idx < r)),
  which is atomic-free (NOT counts.scatter_add_, whose hot/sentinel row serializes
  ~N/2 atomicAdds onto one counter) and NOT bincount/unique_consecutive (which read
  a data-dependent size back to the host and stall). nch/nchoff are GPU cumsums.
- Each work item = (row, chunk) covering a CHUNK-sized slice of one row's sorted
  segment. A short row (1 chunk) does a single store (no atomic). A HOT row is
  split across ceil(count/CHUNK) programs, each reducing its slice in fp32
  registers then one atomic_add into the row's fp32 accumulator -> bounded
  atomics per hot row AND parallel (avoids the per-row serial long tail that
  regressed under skewed/zipf data).
- Sync-free launch: grid is a host-known static upper bound on the work-item
  count; the real total is read on-device (nchoff[num_rows]) and excess programs
  early-exit. Each program binary-searches nchoff to find its row. No .item().

Row-direct backward (opt-in, ``row_direct_backward=True``): the same sorted
segment-reduce, restructured so that its index-only part is a separate step.
- The sort, the segment and chunk offsets and an int32 item->row map (one
  searchsorted over the chunk offsets, instead of a binary search in every
  program) depend only on reverse_indices.
- Each row is reduced in 512-entry chunks and written once, in the gradient
  dtype: a row of one chunk stores its fp32 sum (an empty row stores zeros), and
  the chunk sums of a longer (hot) row are added atomically into a small fp32
  buffer that a second kernel casts into place. There is no [num_rows, D] fp32
  buffer and no cast pass.
- Native index_add_ is kept for low duplication only while both operands stay
  below 2**31 elements, where ATen switches to 64-bit index math (about 2x slower
  per row on MI350). It is also kept for gradient dtypes other than fp32, bf16
  and fp16, and under torch.use_deterministic_algorithms.
- build_sorted_plan runs the index-only part ahead of time (e.g. in the forward,
  while the embeddings are still in flight); given that plan, the backward only
  launches the kernels that read the gradient.
- GPU only: off GPU the backward is native index_add_ and there is no plan.

The row-direct backward is an AMD (MI350) optimization. The native index_add_ it
replaces is slow there in two ways: its bf16 atomic scatter serializes on
repeated rows, and from 2**31 elements on its 64-bit index math (int64 divide and
modulo, emulated on AMD) runs about 2x slower per row. Its thresholds (the
low-duplication fallback, the 2**31 routing, 512-entry chunks) were tuned on
MI350; their performance on NVIDIA GPUs is unmeasured. Correctness does not
depend on the backend.
"""

import logging
import os
import traceback
from typing import (
    Any,
    Callable,
    cast,
    FrozenSet,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import torch
import triton  # @manual
import triton.language as tl  # @manual
from torch.utils._pytree import tree_map

logger: logging.Logger = logging.getLogger(__name__)


# Sorted entries reduced per work item, picked per call from N (see _chunk_size).
_CHUNK_MIN = 512
_CHUNK_MAX = 8192
# Rows per vectorized load, which is also the number of fp32 partial-sum lanes.
# Narrow rows get more lanes; wide rows keep 32 so the [BUF, D] tile fits in VGPRs.
_BUF_NARROW = 64
_BUF_WIDE = 32
_NUM_WARPS = 1
_NUM_STAGES = 2
_SHORT_ROWS_PER_PROGRAM = 8
_SHORT_ROW_MAX = 4
_GATHER_CHUNK_ELEMS = 1 << 27  # elements per chunk of a casting gather (512 MB fp32)

# Set by a caller diagnosing GPU hangs: called with a stage name before each stage's
# kernels are queued (outside torch.compile). None, the default, does nothing.
stage_hook: Optional[Callable[[str], None]] = None


def _stage(name: str, n: int) -> None:
    # is_compiling first, so a compiled caller never reads (or guards on) the hook.
    if not torch.compiler.is_compiling() and stage_hook is not None:
        stage_hook(f"sis_{name} n={n}")


# Triton TR001: Each fixed tile covers several complete destination rows.
@triton.jit
def _seg_short_rows(  # triton-lint: disable=TR001
    grad_ptr,
    perm_ptr,
    off_ptr,
    out_ptr,
    num_rows,
    D,
    grad_row_stride,
    grad_col_stride,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_COUNT: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    start = tl.load(off_ptr + row, mask=row < num_rows, other=0)
    end = tl.load(off_ptr + row + 1, mask=row < num_rows, other=0)
    count = end - start
    short = (row < num_rows) & (count <= MAX_COUNT)
    col = tl.arange(0, BLOCK_D).to(tl.int64)
    acc = tl.zeros((BLOCK_ROWS, BLOCK_D), dtype=tl.float32)
    for i in tl.static_range(MAX_COUNT):
        active = short & (i < count)
        src = tl.load(perm_ptr + start + i, mask=active, other=0).to(tl.int64)
        grad = tl.load(
            grad_ptr + src[:, None] * grad_row_stride + col[None, :] * grad_col_stride,
            mask=active[:, None] & (col[None, :] < D),
            other=0,
        ).to(tl.float32)
        acc = tl.where(active[:, None], acc + grad, acc)
    # These rows are shorter than BUF, so _seg_chunk adds a zero lane sum.
    acc += 0.0
    tl.store(
        out_ptr + row[:, None].to(tl.int64) * D + col[None, :],
        acc,
        mask=short[:, None] & (col[None, :] < D),
    )


# Triton TR001: one program covers the full embedding width, rounded up.
@triton.jit
def _seg_chunk(  # triton-lint: disable=TR001
    g_ptr,  # grad_out in its original (unsorted) order, [N, D]
    perm_ptr,  # [N] sort permutation: sorted position i reads grad row perm[i]
    off_ptr,  # [num_rows + 1] segment offsets in the sorted array
    nchoff_ptr,  # [num_rows + 1] cumsum of chunks-per-row; nchoff[num_rows] = total
    out_ptr,  # [num_rows, D] fp32
    hoff_ptr,  # ATOMIC_FREE: [num_rows + 1] first partial of each hot row in part
    part_ptr,  # ATOMIC_FREE: [hot work items, D] fp32 partial sums, by row then chunk
    num_rows,
    D,
    grad_row_stride,
    grad_col_stride,
    CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUF: tl.constexpr,
    ATOMIC_FREE: tl.constexpr,
    DIRECT_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    if DIRECT_ROWS and pid < num_rows:
        row = pid
        rs = tl.load(off_ptr + row)
        re = tl.load(off_ptr + row + 1)
        if re == rs or re - rs > CHUNK:
            return
        nch_row = tl.full((), 1, tl.int64)
        chunk = tl.full((), 0, tl.int64)
    else:
        item = pid - num_rows if DIRECT_ROWS else pid
        total = tl.load(nchoff_ptr + num_rows)
        if item >= total:
            return
        # Binary search is only needed for overflow chunks in direct-row mode.
        lo = 0
        hi = num_rows
        while hi - lo > 1:
            mid = (lo + hi) // 2
            v = tl.load(nchoff_ptr + mid)
            if v <= item:
                lo = mid
            else:
                hi = mid
        row = lo
        base = tl.load(nchoff_ptr + row)
        nch_row = tl.load(nchoff_ptr + row + 1) - base
        chunk = item - base
        rs = tl.load(off_ptr + row)
        re = tl.load(off_ptr + row + 1)
    seg_s = rs + chunk * CHUNK
    seg_e = tl.minimum(seg_s + CHUNK, re)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    grad_col = col.to(tl.int64) * grad_col_stride
    bo = tl.arange(0, BUF)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    # BUF independent fp32 lanes, folded once at the end: each lane sums only
    # ~CHUNK/BUF rows, which keeps rounding error below a single serial accumulator.
    lanes = tl.zeros((BUF, BLOCK_D), dtype=tl.float32)
    nfull = seg_s + ((seg_e - seg_s) // BUF) * BUF
    i = seg_s
    while i < nfull:
        # Triton TR003: the loop covers only complete BUF-sized tiles.
        ridx = tl.load(perm_ptr + i + bo).to(tl.int64)  # triton-lint: disable=TR003
        blk = tl.load(
            g_ptr + ridx[:, None] * grad_row_stride + grad_col[None, :],
            mask=mask[None, :],
            other=0.0,
        ).to(tl.float32)
        lanes += blk
        i += BUF
    # The tail starts at nfull (the counter's final value), not at i: triton 3.8
    # can read a `while i < n` counter after the loop as its initial value.
    j = nfull
    while j < seg_e:
        ridx1 = tl.load(perm_ptr + j).to(tl.int64)
        acc += tl.load(
            g_ptr + ridx1 * grad_row_stride + grad_col, mask=mask, other=0.0
        ).to(tl.float32)
        j += 1
    acc += tl.sum(lanes, axis=0)
    oo = out_ptr + tl.cast(row, tl.int64) * D + col
    if nch_row == 1:
        tl.store(oo, acc, mask=mask)  # short row: single writer, no atomic
    else:
        if ATOMIC_FREE:
            # hot row: this chunk's partial goes to its own slot; _hot_rows_sum adds
            # the slots up, so no atomics and a fixed summation order.
            hp = (tl.load(hoff_ptr + row) + chunk).to(tl.int64)
            tl.store(part_ptr + hp * D + col, acc, mask=mask)
        else:
            # hot row: few bounded atomics, parallel. Relaxed: nothing here is ordered
            # around them, and the default acq_rel brackets each with an L2 writeback
            # and invalidate on MI300-class GPUs (one L2 per XCC).
            tl.atomic_add(oo, acc, mask=mask, sem="relaxed")


# Triton TR001: one program covers the full embedding width, rounded up.
@triton.jit
def _hot_rows_sum(  # triton-lint: disable=TR001
    part_ptr,  # [hot work items, D] fp32 partial sums written by _seg_chunk
    hoff_ptr,  # [num_rows + 1] first partial of each row; hoff[r + 1] - hoff[r] = its count
    hcnt_ptr,  # [num_rows + 1] hot rows before each row; hcnt[num_rows] = hot rows
    out_ptr,  # [num_rows, D] fp32
    num_rows,
    D,
    BLOCK_D: tl.constexpr,
    BUF: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= tl.load(hcnt_ptr + num_rows):
        return
    # The pid-th hot row: the largest r with hcnt[r] <= pid.
    lo = 0
    hi = num_rows
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tl.load(hcnt_ptr + mid) <= pid:
            lo = mid
        else:
            hi = mid
    row = lo
    base = tl.load(hoff_ptr + row)
    n = tl.load(hoff_ptr + row + 1) - base
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    bo = tl.arange(0, BUF)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    i = 0
    while i < n:
        slot = (base + i + bo).to(tl.int64)
        acc += tl.sum(
            tl.load(
                part_ptr + slot[:, None] * D + col[None, :],
                mask=(i + bo < n)[:, None] & mask[None, :],
                other=0.0,
            ),
            axis=0,
        )
        i += BUF
    tl.store(out_ptr + tl.cast(row, tl.int64) * D + col, acc, mask=mask)


def _chunk_size(n: int) -> int:
    # Aim for ~N/2048 chunk programs: small N keeps short chunks so a hot row is
    # split across enough programs; large N uses long chunks to cut per-program
    # overhead and hot-row atomics. Host-side ints only (no device sync).
    chunk = 1 << max(0, (n // 2048).bit_length() - 1)
    return min(max(chunk, _CHUNK_MIN), _CHUNK_MAX)


def _sorted_segment_reduce_backward(
    grad_out,
    reverse_indices,
    num_rows,
    force_sorted=False,
    result_dtype=None,
    atomic_free=False,
    direct_rows=False,
    batch_segment_rows=False,
):
    """grad wrt embeddings for out = embeddings.index_select(0, reverse_indices).
    Fully on-device: no host scalar reads, no unique_consecutive/bincount/.item().
    force_sorted skips the native fallback, which accumulates in grad_out's dtype.
    atomic_free also skips it, and has hot rows' chunks write partial sums that a
    second kernel adds up instead of accumulating them with atomics: no atomics in
    the reduce kernels (the sort and scans keep their own), and the same bits on
    every run. The result is result_dtype (default grad_out's dtype)."""
    _, D = grad_out.shape
    dev = grad_out.device
    if result_dtype is None:
        result_dtype = grad_out.dtype

    # Duplication-aware route. The chunk path only pays off when many gradient rows
    # collide into few destination rows (hot-row atomic contention). For the concat
    # backward the two operands are very different: the LEFT (small values_left) is
    # ~1.17M indices into ~1.9K rows (dup ~600x, sentinel hot) = 18ms native -> chunk
    # wins; the RIGHT (large values_right) is ~1.17M into ~1.17M rows (dup ~1) = 3ms
    # native, where the sort overhead makes the chunk path a LOSS. So when dup is low
    # (dest is at least half the index count) fall straight back to native index_add.
    N = reverse_indices.numel()
    direct_rows = direct_rows and grad_out.is_cuda and 0 < num_rows <= N
    batch_short_rows = (
        batch_segment_rows
        and direct_rows
        and atomic_free
        and 0 < D <= 256
        and torch.version.hip is not None
        and getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "").split(
            ":"
        )[0]
        == "gfx950"
    )
    if not direct_rows:
        grad_out = grad_out.contiguous()
    # The sorted reduce is a Triton kernel: off-GPU the native one runs regardless.
    if not grad_out.is_cuda or (
        num_rows * 2 >= N and not (force_sorted or atomic_free)
    ):
        _stage("bwd_native", N)
        out = torch.zeros(num_rows, D, dtype=result_dtype, device=dev)
        out.index_add_(0, reverse_indices, grad_out.to(result_dtype))
        _stage("bwd_done", N)
        return out

    # Radix sort cost scales with key width; row ids fit in fewer bits than int64.
    # num_rows is a host int, so picking the key dtype adds no device sync.
    _stage("bwd_sort", N)
    if num_rows <= torch.iinfo(torch.int16).max:
        key_dtype = torch.int16
    elif num_rows <= torch.iinfo(torch.int32).max:
        key_dtype = torch.int32
    else:
        key_dtype = reverse_indices.dtype
    sorted_idx, perm = torch.sort(reverse_indices.to(key_dtype))
    _stage("bwd_searchsorted", N)
    # _seg_chunk reads grad_out rows through perm, so the [N, D] gradient is never
    # materialized in sorted order (that would be a full extra read + write of it).
    # Offsets straight from the SORTED indices: off[r] = #(idx < r). This is
    # atomic-free. The earlier counts.scatter_add_(0, sorted_idx, 1) version was a
    # HOT-ROW ATOMIC -- the sentinel/padding row appears in ~half the indices, so
    # ~N/2 atomicAdds land on counts[sentinel]. Atomic contention is latency-bound,
    # so the 1-wide long payload does not help: it was just as serialized as the
    # 128-wide index_add this kernel replaces (showed up slow in the MI350 trace).
    # searchsorted exploits the sortedness to avoid all atomics, and is still
    # sync-free (output size num_rows+1 is host-known, no data-dependent read-back).
    off = torch.searchsorted(
        sorted_idx, torch.arange(num_rows + 1, device=dev, dtype=key_dtype)
    ).to(torch.int64)
    _stage("bwd_cumsum", N)
    counts = off[1:] - off[:-1]
    chunk = _chunk_size(N)
    nch = (counts + chunk - 1) // chunk  # chunks per row
    hot = nch > 1 if direct_rows or atomic_free else None
    if batch_short_rows:
        work_counts = nch * (counts > _SHORT_ROW_MAX)
    else:
        work_counts = nch * hot if direct_rows else nch
    nchoff = torch.cat([nch.new_zeros(1), work_counts.cumsum(0)])

    _stage("bwd_zero", N)
    allocate = torch.empty if batch_short_rows else torch.zeros
    out = allocate((num_rows, D), dtype=torch.float32, device=dev)
    # Static host-known upper bound on total work items: sum(ceil(c_i/CHUNK))
    # <= (rows with any index) + N/CHUNK <= min(num_rows, N) + N/CHUNK. Excess
    # programs early-exit in the kernel; with N << num_rows the bound keeps the
    # grid near N instead of num_rows.
    hot_bound = N // chunk
    g_max = (
        num_rows + 2 * hot_bound + 1
        if direct_rows
        else min(num_rows, N) + hot_bound + 1
    )
    block_d = triton.next_power_of_2(D)
    buf = _BUF_NARROW if block_d <= 32 else _BUF_WIDE
    if batch_short_rows:
        _seg_short_rows[(triton.cdiv(num_rows, _SHORT_ROWS_PER_PROGRAM),)](
            grad_out,
            perm,
            off,
            out,
            num_rows,
            D,
            grad_out.stride(0),
            grad_out.stride(1),
            BLOCK_ROWS=_SHORT_ROWS_PER_PROGRAM,
            BLOCK_D=block_d,
            MAX_COUNT=_SHORT_ROW_MAX,
            num_warps=_NUM_WARPS,
        )
        g_max = min(num_rows, N // (_SHORT_ROW_MAX + 1)) + hot_bound + 1
    hoff = hcnt = part = out  # read only when atomic_free
    if atomic_free:
        _stage("bwd_hot_meta", N)
        assert hot is not None
        hoff = (
            nchoff
            if direct_rows and not batch_short_rows
            else torch.cat([nch.new_zeros(1), (nch * hot).cumsum(0)])
        )
        hcnt = torch.cat([nch.new_zeros(1), hot.cumsum(0)])
        # A hot row holds more than chunk indices, so there are at most N // chunk of
        # them and at most 2 * (N // chunk) + 1 hot work items: host-known bounds.
        part = torch.empty(2 * (N // chunk) + 1, D, dtype=torch.float32, device=dev)
    _stage("bwd_seg_chunk", N)
    _seg_chunk[(g_max,)](
        grad_out,
        perm,
        off,
        nchoff,
        out,
        hoff,
        part,
        num_rows,
        D,
        grad_out.stride(0) if direct_rows else D,
        grad_out.stride(1) if direct_rows else 1,
        CHUNK=chunk,
        BLOCK_D=block_d,
        BUF=buf,
        ATOMIC_FREE=atomic_free,
        DIRECT_ROWS=direct_rows and not batch_short_rows,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    if atomic_free:
        _stage("bwd_hot_sum", N)
        _hot_rows_sum[(N // chunk + 1,)](
            part,
            hoff,
            hcnt,
            out,
            num_rows,
            D,
            BLOCK_D=block_d,
            BUF=buf,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
    _stage("bwd_cast", N)
    out = out.to(result_dtype)
    _stage("bwd_done", N)
    return out


def _gather_cast(embeddings, reverse_indices, output_dtype):
    """embeddings.index_select(0, reverse_indices).to(output_dtype), in row chunks so
    the full-size gather never exists in embeddings' dtype."""
    n, d = reverse_indices.numel(), embeddings.shape[1]
    out = torch.empty(n, d, dtype=output_dtype, device=embeddings.device)
    step = max(1, _GATHER_CHUNK_ELEMS // max(d, 1))
    for start in range(0, n, step):
        out[start : start + step] = embeddings.index_select(
            0, reverse_indices[start : start + step]
        )
    return out


# Row-direct backward: sorted entries per work item, and rows per vectorized load.
_RD_CHUNK = 512
_RD_BUF = 16
# ATen's index_add_ switches to 64-bit index math once an operand reaches 2**31
# elements, which is about 2x slower per row on MI350 (int64 divide and modulo are
# emulated on AMD); the sorted path has no such cliff. Not measured on NVIDIA.
_INDEX_ADD_32BIT_NUMEL = 1 << 31
# HIP launches at most 2**32 - 1 threads per grid dimension, and a Triton warp on
# ROCm (CDNA wave64) has 64 lanes.
_HIP_MAX_THREADS_PER_DIM = (1 << 32) - 1
_HIP_WARP_SIZE = 64
# The row-direct program ids and item-to-row map are int32 (also CUDA's grid.x
# limit), so the grid, which bounds the row ids too, stays below 2**31.
_MAX_GRID = (1 << 31) - 1


@triton.jit
def _seg_chunk_row_direct(
    g_ptr,  # grad_out in its original (unsorted) order, [N, D]
    perm_ptr,  # [N] int64 sort permutation: sorted position i reads grad row perm[i]
    off_ptr,  # [num_rows + 1] segment offsets in the sorted array
    nchoff_ptr,  # [num_rows + 1] cumsum of max(chunks, 1) per row
    item_row_ptr,  # [grid] int32 row of each program; num_rows means exit
    out_ptr,  # [num_rows, D] in the grad_out dtype
    hcum_ptr,  # [num_rows + 1] exclusive cumsum of the hot-row (> 1 chunk) flags
    hot_ptr,  # [>= #hot rows, D] fp32 zeros for the hot rows' chunk sums
    num_rows,
    D,
    CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUF: tl.constexpr,
):
    pid = tl.program_id(0)
    row = tl.load(item_row_ptr + pid)
    if row >= num_rows:  # exactly the programs with pid >= total
        return
    base = tl.load(nchoff_ptr + row)
    nch_row = tl.load(nchoff_ptr + row + 1) - base
    chunk = pid - base
    rs = tl.load(off_ptr + row)
    re = tl.load(off_ptr + row + 1)
    seg_s = rs + chunk * CHUNK
    seg_e = tl.minimum(seg_s + CHUNK, re)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    bo = tl.arange(0, BUF)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    nfull = seg_s + ((seg_e - seg_s) // BUF) * BUF
    i = seg_s
    # perm is read one block ahead so its load overlaps the row load it feeds.
    pnext = tl.load(
        perm_ptr + (seg_s + bo).to(tl.int64), mask=(seg_s + bo) < nfull, other=0
    )
    while i < nfull:
        ridx = pnext.to(tl.int64)
        pnext = tl.load(
            perm_ptr + (i + BUF + bo).to(tl.int64),
            mask=(i + BUF + bo) < nfull,
            other=0,
        )
        blk = tl.load(
            g_ptr + ridx[:, None] * D + col[None, :], mask=mask[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.sum(blk, axis=0)
        i += BUF
    # seg_e - nfull < BUF: the whole tail is one masked block, from nfull (see
    # _seg_chunk).
    r = nfull + bo
    rm = r < seg_e
    p = tl.load(perm_ptr + r.to(tl.int64), mask=rm, other=0).to(tl.int64)
    tail = tl.load(
        g_ptr + p[:, None] * D + col[None, :],
        mask=rm[:, None] & mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(tail, axis=0)
    oo = out_ptr + tl.cast(row, tl.int64) * D + col
    if nch_row == 1:
        # one chunk (or an empty row): single writer, no atomic
        tl.store(oo, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        slot = tl.load(hcum_ptr + row)
        tl.atomic_add(hot_ptr + slot * D + col, acc, mask=mask)


@triton.jit
def _seg_hot_rows(
    hot_ptr,  # [>= #hot rows, D] fp32 hot-row sums from _seg_chunk_row_direct
    hcum_ptr,  # [num_rows + 1] exclusive cumsum of hot-row flags
    out_ptr,  # [num_rows, D] grad_out dtype
    num_rows,
    D,
    BLOCK_D: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= tl.load(hcum_ptr + num_rows):
        return
    # binary search: the hot row of this slot is the largest r with hcum[r] <= slot
    lo = 0
    hi = num_rows
    while hi - lo > 1:
        mid = (lo + hi) // 2
        v = tl.load(hcum_ptr + mid)
        if v <= slot:
            lo = mid
        else:
            hi = mid
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    acc = tl.load(hot_ptr + slot.to(tl.int64) * D + col, mask=mask, other=0.0)
    tl.store(
        out_ptr + tl.cast(lo, tl.int64) * D + col,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


class _RowDirectPlan(NamedTuple):
    """The index-only tensors of the row-direct backward for one reverse_indices."""

    perm: torch.Tensor
    off: torch.Tensor
    nchoff: torch.Tensor
    item_row: torch.Tensor
    hcum: torch.Tensor
    g_max: int
    max_hot: int


def _narrow_keys(idx: torch.Tensor, num_rows: int) -> torch.Tensor:
    # Radix sort cost scales with key width. Narrowing keeps the key order, and the
    # radix sort is stable, so the permutation (and the summation order it fixes)
    # is that of the int64 keys.
    if num_rows < 32767:
        return idx.to(torch.int16)
    if num_rows < 2**31 - 1:
        return idx.to(torch.int32)
    return idx


def _on_gpu(t: torch.Tensor) -> bool:
    """Whether the row-direct Triton kernels run on ``t``'s device."""
    return t.is_cuda


def _native_index_add_preferred(n: int, num_rows: int, dim: int) -> bool:
    """Low duplication (dest is at least half the index count) and both operands
    within ATen's 32-bit index math. Both limits were tuned on MI350."""
    return num_rows * 2 >= n and max(n, num_rows) * dim < _INDEX_ADD_32BIT_NUMEL


# The gradient dtypes that the row-direct kernels accumulate exactly enough in fp32.
_ROW_DIRECT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _row_direct_grid(n: int, num_rows: int) -> int:
    """Static bound on the work items: sum(max(nch, 1)) <= num_rows + n // CHUNK."""
    return num_rows + n // _RD_CHUNK + 1


def _on_hip() -> bool:
    return torch.version.hip is not None


def _row_direct_grid_too_large(n: int, num_rows: int) -> bool:
    """Whether the row-direct launch is past its int32 program and row ids, or,
    on ROCm, past HIP's per-dimension thread limit."""
    grid = _row_direct_grid(n, num_rows)
    threads = grid * _NUM_WARPS * _HIP_WARP_SIZE
    return grid > _MAX_GRID or (_on_hip() and threads > _HIP_MAX_THREADS_PER_DIM)


def _row_direct_skipped(grad_out: torch.Tensor, n: int, num_rows: int) -> bool:
    """Whether the row-direct backward runs native index_add_ instead: off GPU,
    for other gradient dtypes (fp32 sums would lose fp64 precision and range),
    under torch.use_deterministic_algorithms (hot rows add atomically), when
    native index_add_ is preferred, or when the launch is too large."""
    return _row_direct_skipped_for(
        grad_out, grad_out.dtype, grad_out.shape[1], n, num_rows
    )


def _row_direct_skipped_for(
    t: torch.Tensor, dtype: torch.dtype, dim: int, n: int, num_rows: int
) -> bool:
    """_row_direct_skipped for a gradient of ``dtype`` and width ``dim`` on the
    device of ``t``."""
    return (
        not _on_gpu(t)
        or dtype not in _ROW_DIRECT_DTYPES
        or torch.are_deterministic_algorithms_enabled()
        or _native_index_add_preferred(n, num_rows, dim)
        or _row_direct_grid_too_large(n, num_rows)
    )


def _build_row_direct_plan(
    reverse_indices: torch.Tensor, num_rows: int
) -> _RowDirectPlan:
    """The index-only part of the row-direct backward; host-known sizes only."""
    dev = reverse_indices.device
    n = reverse_indices.numel()
    sorted_idx, perm = torch.sort(_narrow_keys(reverse_indices, num_rows))
    off = torch.searchsorted(
        sorted_idx, torch.arange(num_rows + 1, device=dev, dtype=sorted_idx.dtype)
    ).to(torch.int64)
    del sorted_idx
    counts = off[1:] - off[:-1]
    nch = (counts + _RD_CHUNK - 1) // _RD_CHUNK
    # An empty row also gets one work item, which stores its zeros.
    nch_rd = nch.clamp(min=1)
    hcum = torch.cat([nch.new_zeros(1), (nch_rd > 1).cumsum(0)])
    nchoff = torch.cat([nch.new_zeros(1), nch_rd.cumsum(0)])
    g_max = _row_direct_grid(n, num_rows)
    # nchoff[0] == 0 <= pid, so the count of nchoff[1:] entries <= pid is the row
    # r with nchoff[r] <= pid < nchoff[r + 1], and num_rows for every pid >= total.
    pids = torch.arange(g_max, device=dev, dtype=nchoff.dtype)
    item_row = torch.searchsorted(nchoff[1:], pids, right=True, out_int32=True)
    return _RowDirectPlan(
        perm=perm,
        off=off,
        nchoff=nchoff,
        item_row=item_row,
        hcum=hcum,
        g_max=g_max,
        # A hot row has more than CHUNK entries.
        max_hot=min(num_rows, n // (_RD_CHUNK + 1)),
    )


def _row_direct_reduce(
    grad_out: torch.Tensor,
    plan: _RowDirectPlan,
    num_rows: int,
    hot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The gradient-reading launches of the row-direct backward on ``plan``.
    ``hot`` is a zeroed [max(max_hot, 1), D] fp32 buffer, or None to allocate it."""
    D = grad_out.shape[1]
    dev = grad_out.device
    if hot is None:
        hot = torch.zeros(max(plan.max_hot, 1), D, dtype=torch.float32, device=dev)
    out = torch.empty(num_rows, D, dtype=grad_out.dtype, device=dev)
    block_d = triton.next_power_of_2(D)
    _seg_chunk_row_direct[(plan.g_max,)](
        grad_out,
        plan.perm,
        plan.off,
        plan.nchoff,
        plan.item_row,
        out,
        plan.hcum,
        hot,
        num_rows,
        D,
        CHUNK=_RD_CHUNK,
        BLOCK_D=block_d,
        BUF=_RD_BUF,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    if plan.max_hot > 0:
        _seg_hot_rows[(plan.max_hot,)](
            hot,
            plan.hcum,
            out,
            num_rows,
            D,
            BLOCK_D=block_d,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
    return out


def _layout(t: torch.Tensor) -> tuple[Any, ...]:
    return (t.dtype, t.device, t.shape, t.stride(), t.data_ptr())


class SortedSegPlan:
    """The index-only part of the row-direct backward of
    ``sorted_index_select(embeddings, idx, row_direct_backward=True)`` for
    ``num_rows`` embedding rows of width ``dim``, from build_sorted_plan.

    ``hot`` is the zeroed fp32 hot-row buffer; the first backward takes it and
    any later one allocates its own. ``stream`` is the CUDA stream that may read
    the tensors (None off CUDA): the one that built them, until
    for_current_stream orders another one after the build. ``ready`` is the
    event record_sorted_plans_ready recorded after the build, or None.
    """

    def __init__(
        self,
        idx: torch.Tensor,
        num_rows: int,
        dim: int,
        plan: _RowDirectPlan,
        hot: torch.Tensor,
    ) -> None:
        self.idx = idx
        self.idx_version: int = idx._version
        self.idx_layout: tuple[Any, ...] = _layout(idx)
        self.num_rows = num_rows
        self.dim = dim
        self.plan = plan
        self.hot: Optional[torch.Tensor] = hot
        # Not at module scope: torch.package models can carry an older
        # torchrec/streamable.py without it.
        from torchrec.streamable import _cuda_stream

        self.stream: Optional[torch.cuda.Stream] = _cuda_stream(idx.device)
        self.ready: Optional[torch.cuda.Event] = None

    def take_hot(self) -> Optional[torch.Tensor]:
        hot, self.hot = self.hot, None
        return hot

    def fits(self, idx: torch.Tensor, grad_rows: int, num_rows: int, dim: int) -> bool:
        """Whether this plan was built from ``idx`` itself, with its version and
        layout unchanged since (an in-place op or ``set_`` changes them), for a
        backward with these sizes."""
        return (
            idx is self.idx
            and idx._version == self.idx_version
            and _layout(idx) == self.idx_layout
            and self.num_rows == num_rows
            and self.dim == dim
            and grad_rows == idx.numel()
        )

    def for_current_stream(self) -> Optional["SortedSegPlan"]:
        """This plan if the current stream may read it, else None.

        It may if it is ``stream``, or once it waits for ``ready`` (a stream
        wait, no host sync); it then also holds the tensors for the caching
        allocator and becomes ``stream``.
        """
        # Not at module scope: torch.package models can carry an older
        # torchrec/streamable.py without it.
        from torchrec.streamable import _cuda_stream

        cur = _cuda_stream(self.idx.device)
        if cur is None or cur == self.stream:
            return self
        if self.ready is None:
            return None
        cur.wait_event(self.ready)
        plan = self.plan
        for t in (plan.perm, plan.off, plan.nchoff, plan.item_row, plan.hcum, self.hot):
            if t is not None:
                t.record_stream(cur)
        self.stream = cur
        return self


def build_sorted_plan(
    reverse_indices: torch.Tensor, num_rows: int, dim: int
) -> Optional[SortedSegPlan]:
    """The SortedSegPlan of the row-direct backward for 1-D ``reverse_indices``
    into ``num_rows`` embedding rows of width ``dim``: the same tensors that
    backward computes from these indices, so the gradient is unchanged. None
    where that backward does not sort (it uses native index_add_)."""
    if (
        not _on_gpu(reverse_indices)
        or torch.are_deterministic_algorithms_enabled()
        or _native_index_add_preferred(reverse_indices.numel(), num_rows, dim)
        or _row_direct_grid_too_large(reverse_indices.numel(), num_rows)
    ):
        return None
    plan = _build_row_direct_plan(reverse_indices, num_rows)
    hot = torch.zeros(
        max(plan.max_hot, 1), dim, dtype=torch.float32, device=reverse_indices.device
    )
    return SortedSegPlan(reverse_indices, num_rows, dim, plan, hot)


def record_sorted_plans_ready(plans: List[Optional[SortedSegPlan]]) -> None:
    """Records one event on the current stream, which built ``plans``, for
    for_current_stream on another stream to wait for. Not under graph capture:
    such plans are only used on their build stream."""
    built = [p for p in plans if p is not None and p.stream is not None]
    if not built or torch.cuda.is_current_stream_capturing():
        return
    # Not at module scope: torch.package models can carry an older
    # torchrec/streamable.py without it.
    from torchrec.streamable import _cuda_stream

    stream = _cuda_stream(built[0].idx.device)
    assert stream is not None
    ready = cast(torch.cuda.Event, stream.record_event())
    for p in built:
        p.ready = ready


def _attach_seg_plan(out: torch.Tensor, plan: SortedSegPlan) -> None:
    """Gives ``plan`` to the backward of the _SortedIndexSelect call that
    returned ``out``: a custom autograd Function's ctx is its output's grad_fn.
    Dropped when ``out`` was not recorded for backward."""
    if torch.compiler.is_compiling():
        return
    node: Any = out.grad_fn
    if getattr(node, "_forward_cls", None) in (
        _SortedIndexSelect,
        _SortedIndexSelectSplit,
    ):
        node.seg_plan = plan


def _take_seg_plan(ctx: Any) -> Optional[SortedSegPlan]:
    """The plan _attach_seg_plan gave this backward, once."""
    plan = getattr(ctx, "seg_plan", None)
    if plan is not None:
        ctx.seg_plan = None
    return plan


def _row_direct_backward(
    grad_out: torch.Tensor,
    reverse_indices: torch.Tensor,
    num_rows: int,
    seg_plan: Optional[SortedSegPlan] = None,
) -> torch.Tensor:
    """grad wrt embeddings for out = embeddings.index_select(0, reverse_indices),
    in the grad_out dtype; see the module docstring. Sync-free. A ``seg_plan``
    that does not fit these indices or this stream is ignored, and so is any
    ``seg_plan`` under CUDA graph capture: its hot-row buffer was zeroed outside
    the graph, so replays would keep adding into it."""
    grad_out = grad_out.contiguous()
    N, D = grad_out.shape
    if _row_direct_skipped(grad_out, reverse_indices.numel(), num_rows):
        out = torch.zeros(num_rows, D, dtype=grad_out.dtype, device=grad_out.device)
        out.index_add_(0, reverse_indices, grad_out)
        return out
    if (
        seg_plan is not None
        and not (grad_out.is_cuda and torch.cuda.is_current_stream_capturing())
        and seg_plan.fits(reverse_indices, N, num_rows, D)
    ):
        seg_plan = seg_plan.for_current_stream()
        if seg_plan is not None:
            return _row_direct_reduce(
                grad_out, seg_plan.plan, num_rows, seg_plan.take_hot()
            )
    plan = _build_row_direct_plan(reverse_indices, num_rows)
    return _row_direct_reduce(grad_out, plan, num_rows)


class _SortedIndexSelect(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        embeddings,
        reverse_indices,
        force_sorted,
        output_dtype,
        atomic_free,
        direct_rows,
        batch_segment_rows,
        row_direct_backward,
    ):
        ctx.save_for_backward(reverse_indices)
        ctx.num_rows = embeddings.shape[0]
        ctx.force_sorted = force_sorted
        ctx.atomic_free = atomic_free
        ctx.direct_rows = direct_rows
        ctx.batch_segment_rows = batch_segment_rows
        ctx.row_direct_backward = row_direct_backward
        ctx.embeddings_dtype = embeddings.dtype
        _stage("fwd", reverse_indices.numel())
        if output_dtype is None or output_dtype == embeddings.dtype:
            out = embeddings.index_select(0, reverse_indices)
        else:
            out = _gather_cast(embeddings, reverse_indices, output_dtype)
        _stage("fwd_done", reverse_indices.numel())
        return out

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_out):
        (reverse_indices,) = ctx.saved_tensors
        if ctx.row_direct_backward:
            grad_emb = _row_direct_backward(
                grad_out, reverse_indices, ctx.num_rows, _take_seg_plan(ctx)
            )
        else:
            grad_emb = _sorted_segment_reduce_backward(
                grad_out,
                reverse_indices,
                ctx.num_rows,
                ctx.force_sorted,
                ctx.embeddings_dtype,
                ctx.atomic_free,
                ctx.direct_rows,
                ctx.batch_segment_rows,
            )
        return grad_emb, None, None, None, None, None, None, None


def sorted_index_select(
    embeddings,
    reverse_indices,
    force_sorted=False,
    output_dtype=None,
    atomic_free=False,
    direct_rows=False,
    batch_segment_rows=False,
    row_direct_backward: bool = False,
    seg_plan: Optional[SortedSegPlan] = None,
):
    """Drop-in for ``embeddings.index_select(0, reverse_indices)`` with a fast,
    fp32, sync-free sorted (chunk-split) backward. Training only.

    When the indices barely repeat (``num_rows * 2 >= N``) the backward falls back
    to the native ``index_add``, which accumulates in the gradient's dtype;
    ``force_sorted`` keeps the sorted reduce, which accumulates in fp32, for callers
    with low-precision gradients and rows that still repeat many times.

    ``output_dtype`` casts the gathered rows (in chunks, so no full-size copy in
    ``embeddings``' dtype exists); the backward then reads the gradient in that
    dtype and returns ``embeddings``' dtype. Only the sorted reduce reads it in
    place; the native fallback (CPU, or few repeats without ``force_sorted``) first
    casts the whole gradient to ``embeddings``' dtype.

    ``atomic_free`` (GPU) always takes the sorted reduce and sums hot rows' chunks in
    a second kernel instead of with atomics: no atomics in the reduce kernels,
    deterministic sums. ``direct_rows`` maps the common short segments directly
    to program IDs and reads strided gradient rows without copying.

    ``row_direct_backward`` selects the row-direct backward (see the module
    docstring) instead of the default one: an AMD (MI350) optimization, GPU only
    (off GPU, for gradient dtypes other than fp32/bf16/fp16 and under
    deterministic algorithms it is native index_add_). It cannot be combined with
    ``force_sorted``, ``atomic_free``, ``direct_rows``, ``batch_segment_rows`` or
    an ``output_dtype`` other than ``embeddings``' dtype. ``seg_plan``, from
    build_sorted_plan on these reverse_indices, gives that backward its
    index-only part; the default backward does not use it."""
    if row_direct_backward and (
        force_sorted
        or atomic_free
        or direct_rows
        or batch_segment_rows
        or (output_dtype is not None and output_dtype != embeddings.dtype)
    ):
        raise ValueError(
            "row_direct_backward cannot be combined with force_sorted, atomic_free, "
            "direct_rows, batch_segment_rows or a different output_dtype"
        )
    out = _SortedIndexSelect.apply(
        embeddings,
        reverse_indices,
        force_sorted,
        output_dtype,
        atomic_free,
        direct_rows,
        batch_segment_rows,
        row_direct_backward,
    )
    if seg_plan is not None and row_direct_backward:
        _attach_seg_plan(out, seg_plan)
    return out


def _sorted_index_select_fp32_backward_impl(
    grad: torch.Tensor,
    indices: torch.Tensor,
    rows: int,
    batch_segment_rows: bool = False,
) -> torch.Tensor:
    n = indices.numel()
    if n == 0:
        return grad.new_zeros((rows, grad.size(1)))
    # Preserve the low-duplication native FP32 fallback when sorting does not pay off.
    if rows * 2 >= n:
        out = torch.zeros((rows, grad.size(1)), dtype=torch.float32, device=grad.device)
        out.index_add_(0, indices, grad.float())
        return out.to(grad.dtype)
    return _sorted_segment_reduce_backward(
        grad,
        indices,
        rows,
        result_dtype=torch.float32,
        atomic_free=True,
        direct_rows=True,
        batch_segment_rows=batch_segment_rows,
    ).to(grad.dtype)


def _sorted_index_select_fp32_backward_fake(
    grad: torch.Tensor,
    indices: torch.Tensor,
    rows: int,
    batch_segment_rows: bool = False,
) -> torch.Tensor:
    return grad.new_empty((rows, grad.size(1)))


if not hasattr(torch.ops.torchrec, "sorted_index_select_fp32_backward"):
    _sorted_index_select_fp32_backward_op = torch.library.custom_op(
        "torchrec::sorted_index_select_fp32_backward", mutates_args=()
    )(_sorted_index_select_fp32_backward_impl)
    _sorted_index_select_fp32_backward_op.register_fake(
        _sorted_index_select_fp32_backward_fake
    )


def _sorted_index_select_fp32_backward(
    grad: torch.Tensor,
    indices: torch.Tensor,
    rows: int,
    batch_segment_rows: bool = False,
) -> torch.Tensor:
    return torch.ops.torchrec.sorted_index_select_fp32_backward.default(
        grad, indices, rows, batch_segment_rows
    )


class _SortedIndexSelectFP32(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        embeddings: torch.Tensor,
        indices: torch.Tensor,
        batch_segment_rows: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(indices)
        ctx.rows = embeddings.size(0)
        ctx.batch_segment_rows = batch_segment_rows
        return embeddings.index_select(0, indices)

    @staticmethod
    def backward(ctx, *grad_outputs):
        (indices,) = ctx.saved_tensors
        return (
            _sorted_index_select_fp32_backward(
                grad_outputs[0], indices, ctx.rows, ctx.batch_segment_rows
            ),
            None,
            None,
        )


def sorted_index_select_fp32(
    embeddings: torch.Tensor,
    indices: torch.Tensor,
    *,
    batch_segment_rows: bool = False,
) -> torch.Tensor:
    """Gather rows with an opaque, FP32-accumulating backward for compiled callers."""
    return _SortedIndexSelectFP32.apply(embeddings, indices, batch_segment_rows)


def maybe_sorted_index_select(
    embeddings, indices, use_sorted: bool, row_direct_backward: bool = False
):
    """sorted_index_select when ``use_sorted`` is True, else the plain
    index_select(0) fallback. The caller decides (e.g. from its own config or
    env); this function reads no global/env state itself. ``row_direct_backward``
    is passed to sorted_index_select.

    Bypassed under torch.jit.script (publish/inference lowering): the custom
    autograd.Function and its triton kernel are not TorchScript-compilable, and
    this is a training-only (backward) optimization -- the forward gather is
    identical -- so scripted inference just uses the native index_select."""
    if torch.jit.is_scripting():
        return embeddings.index_select(0, indices)
    if use_sorted:
        return sorted_index_select(
            embeddings, indices, row_direct_backward=row_direct_backward
        )
    return embeddings.index_select(0, indices)


# Env TORCHREC_SORTED_INDEX_SELECT_SPLIT=1 (read per call by
# maybe_sorted_index_select_split, which construct_jagged_tensors calls for the
# row-direct sorted expansion; default off): the expansion returns the per-key
# splits from one autograd node, _SortedIndexSelectSplit, instead of
# sorted_index_select followed by torch.split. The forward is the same
# index_select and the same split views. Without it the backward of torch.split
# (SplitWithSizesBackward0) concatenates every split's gradient into one
# [N, D] tensor (one device copy per key) before the row-direct reduce reads it;
# with it the reduce reads every split's gradient where it is
# (_seg_chunk_row_direct_addr): _rowaddr_compose first writes, for each sorted
# entry, the element offset of its gradient row, from a table of the splits'
# addresses and row strides, and the reduce loads the rows through those
# offsets. A split without a gradient reads one zero row, as the concatenation
# holds zeros for it. A row-map gradient (a downstream concat-into row-map gradient, whose
# row j is row rows[j] of a concat gradient; see row_map_grads_accepted) is
# read through its map, so that concat backward need not split its gradient
# either. The rows read, their order and the fp32 reduction are those of the
# row-direct backward on the concatenation, so the gradient is bitwise the
# same, except that a hot row (more than 512 entries) adds its fp32 chunk sums
# atomically, in an order the GPU does not fix on either path. The split falls
# back to the concatenation (the old backward, bitwise) where the reduce does
# not run (native index_add_), under graph capture, for a width that is not a
# multiple of 16 or a gradient it cannot read in place.
# TORCHREC_SORTED_INDEX_SELECT_SPLIT_CHECK=1 also runs the first few in-place
# backwards on the concatenation and compares them; a mismatch logs an ERROR,
# returns the concatenation's gradient and turns the in-place read off for the
# rest of the process.
_SPLIT_ENV = "TORCHREC_SORTED_INDEX_SELECT_SPLIT"
_SPLIT_CHECK_CALLS = 3
_COMPOSE_BLOCK = 1024
_split_checks = 0
_split_inplace_disabled = False
_split_logged: List[str] = []


def sorted_index_select_split_enabled() -> bool:
    """TORCHREC_SORTED_INDEX_SELECT_SPLIT=1 (read per call)."""
    return os.environ.get(_SPLIT_ENV, "0") == "1"


def row_map_grads_accepted() -> bool:
    """Whether the _SortedIndexSelectSplit backward reads row-map gradients in
    place now. a downstream concat-into backward asks before handing one over;
    otherwise it splits its gradient."""
    return not _split_inplace_disabled


def _split_log(message: str) -> None:
    """Logs ``message`` at WARNING once per process."""
    if message in _split_logged:
        return
    _split_logged.append(message)
    logger.warning("%s: %s", _SPLIT_ENV, message)


def _is_row_map_grad(t: object) -> bool:
    return getattr(type(t), "_torchrec_row_map_grad", False) is True


# rows_ptr and g_ptr below are reached through offsets that cross allocations
# (and can be negative), so on ROCm they must not get AMD's within-2GB pointer
# specialization (tt.pointer_range=32 with AMDGCN_USE_BUFFER_OPS=1), which lets
# the compiler narrow those offsets to 32 bits. On CUDA, keep pointer alignment
# specialization so vector loads and fp32 reduction order stay bitwise with
# _seg_chunk_row_direct.
@triton.jit(do_not_specialize=["rows_ptr"] if torch.version.hip is not None else [])
def _rowaddr_compose(  # triton-lint: disable=TR001
    perm_ptr,  # [n] int64: sorted entry i reads concatenated gradient row perm[i]
    table_ptr,  # int64 [5 * nsrc + 1]: offs[0..nsrc], base, stride, mapoff, mapped
    rows_ptr,  # int64 row maps, entry k's at element mapoff[k] (may be negative)
    addr_ptr,  # [n] int64 out: element offset of entry i's row from the reduce's g_ptr
    n,
    nsrc,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,  # ceil(log2(nsrc)), at least 1
):
    # Split k holds concatenated rows offs[k] .. offs[k + 1] - 1 (offs[0] = 0,
    # offs[nsrc] = n). Its row j is at element base[k] + j * stride[k], or for a
    # row map (mapped[k] != 0) at base[k] + rows[mapoff[k] + j] * stride[k].
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    p = tl.load(perm_ptr + i, mask=valid, other=0).to(tl.int64)
    # The split of row p: the largest k < nsrc with offs[k] <= p, kept as
    # offs[lo] <= p < offs[hi] (empty splits are skipped since offs[k + 1] <= p).
    lo = tl.zeros([BLOCK], dtype=tl.int64)
    hi = tl.zeros([BLOCK], dtype=tl.int64) + nsrc
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        go = tl.load(table_ptr + mid, mask=valid, other=0) <= p
        lo = tl.where(go, mid, lo)
        hi = tl.where(go, hi, mid)
    start = tl.load(table_ptr + lo, mask=valid, other=0)
    base = tl.load(table_ptr + nsrc + 1 + lo, mask=valid, other=0)
    stride = tl.load(table_ptr + 2 * nsrc + 1 + lo, mask=valid, other=0)
    mapoff = tl.load(table_ptr + 3 * nsrc + 1 + lo, mask=valid, other=0)
    is_map = tl.load(table_ptr + 4 * nsrc + 1 + lo, mask=valid, other=0) != 0
    j = p - start
    r = tl.load(rows_ptr + mapoff + j, mask=valid & is_map, other=0)
    tl.store(addr_ptr + i, base + tl.where(is_map, r, j) * stride, mask=valid)


@triton.jit(do_not_specialize=["g_ptr"] if torch.version.hip is not None else [])
def _seg_chunk_row_direct_addr(  # triton-lint: disable=TR001
    g_ptr,  # the reference gradient: every row is at an element offset from it
    addr_ptr,  # [N] int64 element offset of sorted entry i's row (multiple of 16)
    off_ptr,
    nchoff_ptr,
    item_row_ptr,
    out_ptr,
    hcum_ptr,
    hot_ptr,
    num_rows,
    D,
    CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BUF: tl.constexpr,
):
    # _seg_chunk_row_direct with sorted entry i's row at g_ptr + addr[i] instead
    # of g_ptr + perm[i] * D: the same programs, chunks, loads and reduction.
    pid = tl.program_id(0)
    row = tl.load(item_row_ptr + pid)
    if row >= num_rows:
        return
    base = tl.load(nchoff_ptr + row)
    nch_row = tl.load(nchoff_ptr + row + 1) - base
    chunk = pid - base
    rs = tl.load(off_ptr + row)
    re = tl.load(off_ptr + row + 1)
    seg_s = rs + chunk * CHUNK
    seg_e = tl.minimum(seg_s + CHUNK, re)
    col = tl.arange(0, BLOCK_D)
    mask = col < D
    bo = tl.arange(0, BUF)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    nfull = seg_s + ((seg_e - seg_s) // BUF) * BUF
    i = seg_s
    anext = tl.load(
        addr_ptr + (seg_s + bo).to(tl.int64), mask=(seg_s + bo) < nfull, other=0
    )
    while i < nfull:
        a = tl.multiple_of(anext, 16)
        anext = tl.load(
            addr_ptr + (i + BUF + bo).to(tl.int64),
            mask=(i + BUF + bo) < nfull,
            other=0,
        )
        blk = tl.load(
            g_ptr + a[:, None] + col[None, :], mask=mask[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.sum(blk, axis=0)
        i += BUF
    r = nfull + bo  # tail from nfull (see _seg_chunk)
    rm = r < seg_e
    a = tl.multiple_of(tl.load(addr_ptr + r.to(tl.int64), mask=rm, other=0), 16)
    tail = tl.load(
        g_ptr + a[:, None] + col[None, :],
        mask=rm[:, None] & mask[None, :],
        other=0.0,
    ).to(tl.float32)
    acc += tl.sum(tail, axis=0)
    oo = out_ptr + tl.cast(row, tl.int64) * D + col
    if nch_row == 1:
        tl.store(oo, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        slot = tl.load(hcum_ptr + row)
        tl.atomic_add(hot_ptr + slot * D + col, acc, mask=mask)


class _AddrSources(NamedTuple):
    """Where _rowaddr_compose finds the split gradients: ``table`` (see the
    kernel) with offsets from ``ref`` and, for row maps, from ``rows_ref``;
    ``keep`` holds the tensors behind the addresses until the reduce is
    enqueued."""

    ref: torch.Tensor
    rows_ref: Optional[torch.Tensor]
    table: List[int]
    keep: List[torch.Tensor]


def _plain_grad(
    g: object, n: int, dim: int, dtype: torch.dtype, dev: torch.device
) -> bool:
    return (
        type(g) is torch.Tensor
        and g.dtype == dtype
        and g.device == dev
        and tuple(g.shape) == (n, dim)
        and not g.is_neg()
        and not g.is_conj()
    )


def _aligned(t: torch.Tensor, stride: int, esz: int) -> bool:
    """Rows at a multiple of 16 elements from 16-element aligned storage, as
    the reduce's loads assume (those of a fresh [N, D] gradient, D % 16 == 0)."""
    return stride % 16 == 0 and t.data_ptr() % (16 * esz) == 0


def _row_map_entry(
    g: Any, n: int, dim: int, dtype: torch.dtype, dev: torch.device, esz: int
) -> Optional[Tuple[torch.Tensor, int, torch.Tensor]]:
    """(source, row stride, rows) of a row-map gradient that the reduce reads
    in place, else None."""
    source, rows = g.row_map_source()
    if (
        type(source) is not torch.Tensor
        or source.dim() != 2
        or source.dtype != dtype
        or source.device != dev
        or source.shape[1] != dim
        or source.stride(1) != 1
        or not _aligned(source, source.stride(0), esz)
        or type(rows) is not torch.Tensor
        or rows.dtype != torch.int64
        or tuple(rows.shape) != (n,)
        or not rows.is_contiguous()
        or rows.device != dev
    ):
        return None
    return source, source.stride(0), rows


def _addr_sources(  # noqa: C901
    grads: Sequence[Optional[torch.Tensor]],
    split_sizes: Sequence[int],
    dim: int,
    dtype: torch.dtype,
    dev: torch.device,
) -> Any:
    """_AddrSources for the split gradients ``grads``, or why the backward
    concatenates them. A part that is not aligned, or has a column stride, is
    copied alone; a row map the reduce cannot read is materialized. Host-only
    checks, no sync."""
    if dim % 16 != 0:
        return f"width {dim} is not a multiple of 16"
    esz = torch.finfo(dtype).bits // 8
    entries: List[Optional[Tuple[torch.Tensor, int, Optional[torch.Tensor]]]] = []
    zero: Optional[torch.Tensor] = None
    for g, n in zip(grads, split_sizes):
        if n == 0:
            entries.append(None)
            continue
        if g is None or (type(g) is torch.Tensor and g._is_zerotensor()):
            if zero is None:
                zero = torch.zeros(1, dim, dtype=dtype, device=dev)
            entries.append((zero, 0, None))
            continue
        if _is_row_map_grad(g):
            entry = _row_map_entry(g, n, dim, dtype, dev, esz)
            if entry is not None:
                entries.append(entry)
                continue
            _split_log("a row-map gradient is materialized: its layout does not fit")
            g = cast(Any, g).materialize()
        if not _plain_grad(g, n, dim, dtype, dev):
            return f"a split gradient is a {type(g).__name__}"
        assert g is not None
        stride = g.stride(0) if n > 1 else 0
        if g.stride(1) != 1 or not _aligned(g, stride, esz):
            g = g.clone(memory_format=torch.contiguous_format)
            stride = dim if n > 1 else 0
        entries.append((g, stride, None))
    present = [e for e in entries if e is not None]
    if not present:
        return "no split has rows"
    ref = present[0][0]
    maps = [e[2] for e in present if e[2] is not None]
    rows_ref = maps[0] if maps else None
    offs = [0]
    for n in split_sizes:
        offs.append(offs[-1] + n)
    bases: List[int] = []
    strides: List[int] = []
    # A row map's offset from rows_ref is negative when its rows lie below
    # rows_ref's, so whether a split is a row map is a separate flag.
    mapoffs: List[int] = []
    mapped: List[int] = []
    keep: List[torch.Tensor] = []
    for e in entries:
        mapped.append(int(e is not None and e[2] is not None))
        if e is None:
            bases.append(0)
            strides.append(0)
            mapoffs.append(0)
            continue
        t, stride, rows = e
        bases.append((t.data_ptr() - ref.data_ptr()) // esz)
        strides.append(stride)
        keep.append(t)
        if rows is None:
            mapoffs.append(0)
        else:
            assert rows_ref is not None
            mapoffs.append((rows.data_ptr() - rows_ref.data_ptr()) // 8)
            keep.append(rows)
    table = offs + bases + strides + mapoffs + mapped
    return _AddrSources(ref, rows_ref, table, keep)


def _table_on(table: List[int], dev: torch.device) -> torch.Tensor:
    """``table`` as an int64 tensor on ``dev``, copied without a sync."""
    host = torch.tensor(table, dtype=torch.int64)
    if dev.type != "cuda":
        return host.to(dev)
    return host.pin_memory().to(dev, non_blocking=True)


def _split_parts(
    grads: Sequence[Optional[torch.Tensor]],
    split_sizes: Sequence[int],
    dim: int,
    dtype: torch.dtype,
    dev: torch.device,
) -> List[torch.Tensor]:
    """The split gradients as SplitWithSizesBackward0 concatenates them: zeros
    for a missing one, row maps materialized."""
    parts: List[torch.Tensor] = []
    for g, n in zip(grads, split_sizes):
        if g is None:
            g = torch.zeros(n, dim, dtype=dtype, device=dev)
        elif _is_row_map_grad(g):
            g = cast(Any, g).materialize()
        parts.append(g)
    return parts


def _row_direct_reduce_addr(
    src: _AddrSources,
    plan: _RowDirectPlan,
    num_rows: int,
    dim: int,
    dtype: torch.dtype,
    hot: Optional[torch.Tensor],
) -> torch.Tensor:
    """_row_direct_reduce on the gradient rows that ``src`` addresses."""
    perm = plan.perm
    dev = perm.device
    n = perm.numel()
    nsrc = (len(src.table) - 1) // 5
    addr = torch.empty(n, dtype=torch.int64, device=dev)
    if n > 0:
        _rowaddr_compose[(triton.cdiv(n, _COMPOSE_BLOCK),)](
            perm,
            _table_on(src.table, dev),
            src.rows_ref if src.rows_ref is not None else perm,
            addr,
            n,
            nsrc,
            BLOCK=_COMPOSE_BLOCK,
            STEPS=max(1, (nsrc - 1).bit_length()),
            num_warps=4,
        )
    if hot is None:
        hot = torch.zeros(max(plan.max_hot, 1), dim, dtype=torch.float32, device=dev)
    out = torch.empty(num_rows, dim, dtype=dtype, device=dev)
    block_d = triton.next_power_of_2(dim)
    _seg_chunk_row_direct_addr[(plan.g_max,)](
        src.ref,
        addr,
        plan.off,
        plan.nchoff,
        plan.item_row,
        out,
        plan.hcum,
        hot,
        num_rows,
        dim,
        CHUNK=_RD_CHUNK,
        BLOCK_D=block_d,
        BUF=_RD_BUF,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    if plan.max_hot > 0:
        _seg_hot_rows[(plan.max_hot,)](
            hot,
            plan.hcum,
            out,
            num_rows,
            dim,
            BLOCK_D=block_d,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
    return out


def _split_check_due() -> bool:
    return (
        _split_checks < _SPLIT_CHECK_CALLS
        and os.environ.get(_SPLIT_ENV + "_CHECK", "0") == "1"
    )


def _split_self_check(
    out: torch.Tensor, ref: torch.Tensor, nchoff: torch.Tensor
) -> torch.Tensor:
    """``out`` if it is bitwise ``ref`` on every row of one chunk, and on hot
    rows (atomic fp32 chunk sums) within an ulp of the dtype plus 1e-4 of the
    row's max |ref|; else ``ref`` (and the in-place read turns off). Syncs."""
    global _split_checks, _split_inplace_disabled
    _split_checks += 1
    hot = (nchoff[1:] - nchoff[:-1]) > 1
    bits = {2: torch.int16, 4: torch.int32}[out.element_size()]
    same = (out.view(bits) == ref.view(bits)).all(1)
    o, r = out.float(), ref.float()
    r_abs = r.abs()
    tol = r_abs * torch.finfo(out.dtype).eps + r_abs.amax(1, keepdim=True) * 1e-4
    close = ((o - r).abs() <= tol).all(1)
    n_bad, n_hot = torch.stack([(~same & ~(hot & close)).sum(), hot.sum()]).tolist()
    logger.warning(
        "%s self-check %d/%d: grad %s %s hot_rows=%d bad_rows=%d",
        _SPLIT_ENV,
        _split_checks,
        _SPLIT_CHECK_CALLS,
        tuple(out.shape),
        out.dtype,
        n_hot,
        n_bad,
    )
    if n_bad == 0:
        return out
    logger.error(
        "%s self-check FAILED; returning the concatenated-gradient result and "
        "concatenating the split gradients for the rest of the process",
        _SPLIT_ENV,
    )
    _split_inplace_disabled = True
    return ref


def _split_backward_inplace(
    grads: Sequence[Optional[torch.Tensor]],
    split_sizes: Sequence[int],
    reverse_indices: torch.Tensor,
    num_rows: int,
    dim: int,
    dtype: torch.dtype,
    seg_plan: Optional[SortedSegPlan],
) -> Optional[torch.Tensor]:
    """The row-direct backward reading the split gradients in place, or None
    where the caller concatenates them (see TORCHREC_SORTED_INDEX_SELECT_SPLIT)."""
    dev = reverse_indices.device
    n = reverse_indices.numel()
    if (
        _split_inplace_disabled
        or _row_direct_skipped_for(reverse_indices, dtype, dim, n, num_rows)
        or (dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ):
        return None
    src = _addr_sources(grads, split_sizes, dim, dtype, dev)
    if isinstance(src, str):
        _split_log(f"the split backward concatenates: {src}")
        return None
    plan: Optional[_RowDirectPlan] = None
    hot: Optional[torch.Tensor] = None
    if seg_plan is not None and seg_plan.fits(reverse_indices, n, num_rows, dim):
        current = seg_plan.for_current_stream()
        if current is not None:
            plan, hot = current.plan, current.take_hot()
    if plan is None:
        plan = _build_row_direct_plan(reverse_indices, num_rows)
    out = _row_direct_reduce_addr(src, plan, num_rows, dim, dtype, hot)
    _split_log(
        f"active: the backward of a {len(split_sizes)}-way split reads the "
        "split gradients in place"
    )
    if _split_check_due():
        cat = torch.cat(_split_parts(grads, split_sizes, dim, dtype, dev))
        ref = _row_direct_backward(cat, reverse_indices, num_rows)
        out = _split_self_check(out, ref, plan.nchoff)
    return out


def _sorted_split_backward(
    grads: Sequence[Optional[torch.Tensor]],
    split_sizes: Sequence[int],
    reverse_indices: torch.Tensor,
    num_rows: int,
    dim: int,
    dtype: torch.dtype,
    seg_plan: Optional[SortedSegPlan],
) -> torch.Tensor:
    """grad wrt embeddings of
    ``embeddings.index_select(0, reverse_indices).split(split_sizes)`` with the
    row-direct backward; grads[k] is None for a split without a gradient."""
    out = _split_backward_inplace(
        grads, split_sizes, reverse_indices, num_rows, dim, dtype, seg_plan
    )
    if out is not None:
        return out
    dev = reverse_indices.device
    cat = torch.cat(_split_parts(grads, split_sizes, dim, dtype, dev))
    return _row_direct_backward(cat, reverse_indices, num_rows, seg_plan)


class _SortedIndexSelectSplit(torch.autograd.Function):
    """``embeddings.index_select(0, reverse_indices).split(split_sizes)`` with
    the row-direct backward reading the split gradients in place (see
    TORCHREC_SORTED_INDEX_SELECT_SPLIT). a downstream concat-into backward
    recognizes this class by name when it hands over row-map gradients.
    ``g2c_deferred`` (TORCHREC_DEFERRED_GATHER, from _g2c_deferred): the splits returned as
    _G2CRows."""

    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(ctx, embeddings, reverse_indices, split_sizes, g2c_deferred):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(reverse_indices)
        ctx.num_rows = embeddings.shape[0]
        ctx.dim = embeddings.shape[1]
        ctx.dtype = embeddings.dtype
        ctx.split_sizes = tuple(split_sizes)
        if g2c_deferred is not None:
            return _g2c_split_forward(
                embeddings, reverse_indices, ctx.split_sizes, g2c_deferred
            )
        return embeddings.index_select(0, reverse_indices).split(ctx.split_sizes)

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, *grads):
        (reverse_indices,) = ctx.saved_tensors
        grad = _sorted_split_backward(
            grads,
            ctx.split_sizes,
            reverse_indices,
            ctx.num_rows,
            ctx.dim,
            ctx.dtype,
            _take_seg_plan(ctx),
        )
        return grad, None, None, None


def sorted_index_select_split(
    embeddings: torch.Tensor,
    reverse_indices: torch.Tensor,
    split_sizes: Sequence[int],
    seg_plan: Optional[SortedSegPlan] = None,
    g2c_deferred: Optional[Tuple[int, ...]] = None,
) -> Tuple[torch.Tensor, ...]:
    """``sorted_index_select(embeddings, reverse_indices,
    row_direct_backward=True, seg_plan=seg_plan).split(split_sizes)`` for 2-D
    ``embeddings``, whose backward reads the split gradients in place instead
    of their concatenation (bitwise the same gradient; see
    TORCHREC_SORTED_INDEX_SELECT_SPLIT). ``g2c_deferred``: the splits returned
    as _G2CRows (TORCHREC_DEFERRED_GATHER). Training only."""
    outs = _SortedIndexSelectSplit.apply(
        embeddings, reverse_indices, split_sizes, g2c_deferred
    )
    if seg_plan is not None and len(outs) > 0:
        _attach_seg_plan(outs[0], seg_plan)
    return outs


def maybe_sorted_index_select_split(
    embeddings: torch.Tensor,
    reverse_indices: torch.Tensor,
    features: Any,
    seg_plan: Optional[SortedSegPlan] = None,
    names: Optional[Sequence[str]] = None,
) -> Optional[Tuple[torch.Tensor, ...]]:
    """sorted_index_select_split(embeddings, reverse_indices,
    features.length_per_key(), seg_plan) when TORCHREC_SORTED_INDEX_SELECT_SPLIT=1
    or TORCHREC_DEFERRED_GATHER is armed, in eager training (grad mode on, ``embeddings``
    requires grad, no TorchScript, FX tracing or torch.compile) for 2-D
    ``embeddings`` and 1-D indices; else None and the caller runs the
    row-direct sorted_index_select and torch.split itself. ``names``: the
    output name of each split, which TORCHREC_DEFERRED_GATHER matches against its armed
    features."""
    if (
        torch.jit.is_scripting()
        or torch.compiler.is_compiling()
        or not (sorted_index_select_split_enabled() or _g2c_active())
        or torch.fx._symbolic_trace.is_fx_tracing()
        or not torch.is_grad_enabled()
        or not embeddings.requires_grad
        or embeddings.dim() != 2
        or reverse_indices.dim() != 1
    ):
        return None
    split_sizes = list(features.length_per_key())
    if not split_sizes:
        return None
    return sorted_index_select_split(
        embeddings,
        reverse_indices,
        split_sizes,
        seg_plan=seg_plan,
        g2c_deferred=_g2c_deferred(names, split_sizes, embeddings, reverse_indices),
    )


# Env TORCHREC_DEFERRED_GATHER=1 (read per call; default off; the caller arms it
# with g2c_arm around the first access of the EC output, for the content
# features that downstream concat-into merges into the content buffer):
# maybe_sorted_index_select_split then takes the split path for that call and
# does not gather the rows of an armed feature's split. It returns a _G2CRows
# for that split instead, and the _Concat2DJaggedIntoFunction forward of
# a downstream jagged concat-into op that takes it as values_a gathers its rows straight
# into their concat output rows (_g2c_concat_kernel, which also copies
# values_b) instead of copying them from a gathered split. the downstream caller's
# _DenseEmbeddingBf16Lookup returns one for the surface lookups the same way
# (downstream surface gather-concat). Every other use of a _G2CRows runs on its
# materialize(), the rows the split would have held, and logs the op once
# (WARNING). The values are copies either way, so the concat output is the
# same bits; the backward is unchanged. Once any op has read a _G2CRows
# (materialize()), the concat copies those materialized rows instead, so an
# in-place op on them, or on a view of them, reaches the concat output as
# without the flag.
# TORCHREC_DEFERRED_GATHER_CHECK=1 also runs the concat of the first few gather-concats on
# the materialized rows into a scratch tensor and compares the bits (a
# rank-local verdict, no collective; syncs; done by the caller). On
# a mismatch, or when the kernel raises, it logs an ERROR with the rank, writes
# the old concat's rows and turns the path off for the rest of the process.
_G2C_CHECK_CALLS = 3
_G2C_LOG_KEEP = 64
_g2c_checks = 0
_g2c_disabled = False
_g2c_armed: Optional[FrozenSet[str]] = None
_g2c_logged: List[str] = []


def g2c_enabled() -> bool:
    """TORCHREC_DEFERRED_GATHER=1 (read per call) and the path was not turned off."""
    return not _g2c_disabled and os.environ.get("TORCHREC_DEFERRED_GATHER", "0") == "1"


def g2c_arm(keys: Optional[Iterable[str]]) -> None:
    """Arms TORCHREC_DEFERRED_GATHER for the splits of the features ``keys`` (None or
    empty: disarms). The caller disarms once the EC output was waited."""
    global _g2c_armed
    armed = frozenset(keys) if keys is not None else frozenset()
    _g2c_armed = armed if armed else None


def _g2c_active() -> bool:
    return _g2c_armed is not None and g2c_enabled()


def _g2c_rank() -> str:
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized():
        return f"rank {dist.get_rank()}"
    return "rank -"


def _g2c_log(message: str) -> None:
    """Logs ``message`` at WARNING once (the last _G2C_LOG_KEEP kept)."""
    if message in _g2c_logged:
        return
    _g2c_logged.append(message)
    del _g2c_logged[:-_G2C_LOG_KEEP]
    logger.warning("TORCHREC_DEFERRED_GATHER (%s): %s", _g2c_rank(), message)


_g2c_materialized_ops: set[str] = set()


def _g2c_log_materialized(op: object) -> None:
    """Log the first materialization by ``op``, deferring stack inspection."""
    key = str(op)
    if key in _g2c_materialized_ops:
        return
    _g2c_materialized_ops.add(key)
    _g2c_log(f"a deferred split was materialized by {key} at {_g2c_caller()}")


def _g2c_caller() -> str:
    """file:line (function) of the innermost caller outside torch, triton and
    this module, for the materialization logs."""
    for frame in reversed(traceback.extract_stack()):
        name = frame.filename
        if (
            "/torch/" not in name
            and "/triton/" not in name
            and not name.endswith("sorted_index_select.py")
        ):
            return f"{name.rsplit('/', 1)[-1]}:{frame.lineno} ({frame.name})"
    return "unknown caller"


def _g2c_deferred(
    names: Optional[Sequence[str]],
    split_sizes: Sequence[int],
    embeddings: torch.Tensor,
    reverse_indices: torch.Tensor,
) -> Optional[Tuple[int, ...]]:
    """The splits (of ``names``, one name per split) whose gather TORCHREC_DEFERRED_GATHER
    defers: armed, enabled, a name that occurs once, a non-empty split, plain
    CUDA embeddings rows with a unit column stride and contiguous 1-D
    int32/int64 indices. None when there are none. Host-only checks."""
    armed = _g2c_armed
    if (
        armed is None
        or not g2c_enabled()
        or names is None
        or len(names) != len(split_sizes)
        or type(embeddings) is not torch.Tensor
        or not embeddings.is_cuda
        or embeddings.stride(1) != 1
        or type(reverse_indices) is not torch.Tensor
        or reverse_indices.dim() != 1
        or reverse_indices.stride(0) != 1
        or reverse_indices.dtype not in (torch.int32, torch.int64)
    ):
        return None
    deferred = tuple(
        k
        for k, (name, n) in enumerate(zip(names, split_sizes))
        if name in armed and names.count(name) == 1 and n > 0
    )
    return deferred if deferred else None


@triton.jit
def _g2c_concat_kernel(  # triton-lint: disable=TR001
    OffsetsA,
    Emb,  # [*, D] embedding rows: values_a row i is Emb[Idx[i]]
    Idx,  # [len(values_a)] int32/int64
    OffsetsB,
    ValuesB,
    Out,
    D,
    stride_e,
    stride_bd,
    stride_od,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # The jagged-jagged concat of a downstream jagged concat-into op (the
    # multirow kernel without prefix, dense or replace parts): output row
    # OffsetsA[z] + OffsetsB[z] + n of sequence z is values_a row OffsetsA[z] + n
    # for n < its length, read from Emb through Idx, and then values_b.
    off_z = tl.program_id(1)
    start_n = tl.program_id(0) * BLOCK_N
    seq_start_a = tl.load(OffsetsA + off_z)
    seq_len_a = tl.load(OffsetsA + off_z + 1) - seq_start_a
    seq_start_b = tl.load(OffsetsB + off_z)
    seq_len_b = tl.load(OffsetsB + off_z + 1) - seq_start_b
    seq_len = seq_len_a + seq_len_b
    if start_n >= seq_len:
        return
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d[None, :] < D
    valid = offs_n < seq_len
    to_a = valid & (offs_n < seq_len_a)
    to_b = valid & (offs_n >= seq_len_a)
    out_ptrs = (
        Out
        + (seq_start_a + seq_start_b + offs_n[:, None]).to(tl.int64) * stride_od
        + offs_d[None, :]
    )
    rows = tl.load(Idx + (seq_start_a + offs_n).to(tl.int64), mask=to_a, other=0)
    a_mask = to_a[:, None] & d_mask
    v_a = tl.load(
        Emb + rows[:, None].to(tl.int64) * stride_e + offs_d[None, :],
        mask=a_mask,
        other=0.0,
    )
    tl.store(out_ptrs, v_a, mask=a_mask)
    b_mask = to_b[:, None] & d_mask
    v_b = tl.load(
        ValuesB
        + (seq_start_b + offs_n[:, None] - seq_len_a).to(tl.int64) * stride_bd
        + offs_d[None, :],
        mask=b_mask,
        other=0.0,
    )
    tl.store(out_ptrs, v_b, mask=b_mask)


def _g2c_config(D: int, element_size: int) -> Tuple[int, int, int]:
    """(BLOCK_D, BLOCK_N, num_warps) of _g2c_concat_kernel for rows of D
    elements: up to 8 rows of at most 4096 elements per program, and one
    16-byte vector per thread where the tile allows (at most 4 warps)."""
    block_d = triton.next_power_of_2(D)
    block_n = max(1, min(8, 4096 // block_d))
    num_warps = max(1, min(4, block_n * block_d * element_size // (16 * 64)))
    return block_d, block_n, num_warps


class _G2CRows(torch.Tensor):
    """A split whose gather TORCHREC_DEFERRED_GATHER deferred: row i is row ``indices[i]``
    of ``embeddings``. It has the split's size, contiguous strides, dtype and
    device, but no storage of its own: every op on it (and data_ptr()) runs on
    materialize(), the gathered rows, so its values are the split's.
    a downstream jagged concat-into op recognizes it by ``_torchrec_deferred_gather_rows`` and calls
    concat_into instead."""

    _torchrec_deferred_gather_rows = True
    _emb: torch.Tensor
    _idx: torch.Tensor
    _dense: Optional[torch.Tensor]

    @staticmethod
    def __new__(cls, embeddings: torch.Tensor, indices: torch.Tensor) -> "_G2CRows":
        rows = torch.Tensor._make_wrapper_subclass(
            cls,
            (indices.numel(), embeddings.shape[1]),
            dtype=embeddings.dtype,
            device=embeddings.device,
            requires_grad=False,
        )
        rows._emb = embeddings.detach()
        rows._idx = indices
        rows._dense = None
        return rows

    __torch_function__: Any = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(  # pyrefly: ignore[bad-override]
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: Optional[dict[str, Any]] = None,
    ) -> Any:
        def dense(x: Any) -> Any:
            return x.materialize() if isinstance(x, _G2CRows) else x

        _g2c_log_materialized(func)
        return func(*tree_map(dense, args), **tree_map(dense, kwargs or {}))

    def data_ptr(self) -> int:  # pyrefly: ignore[bad-override]
        _g2c_log_materialized("data_ptr()")
        return self.materialize().data_ptr()

    def dense(self) -> torch.Tensor:
        """The rows the split would have held, as a new tensor."""
        return self._emb.index_select(0, self._idx)

    def materialize(self) -> torch.Tensor:
        """dense(), computed once."""
        if self._dense is None:
            self._dense = self.dense()
        return self._dense

    def g2c_materialize(self) -> torch.Tensor:
        """dense() as a tensor whose gradient flows to these rows, for a
        consumer other than the gather-concat (logged once)."""
        _g2c_log("a deferred split was materialized for a consumer besides the concat")
        return _G2CMaterialize.apply(self)

    def concat_into(
        self,
        values_b: torch.Tensor,
        offsets_a: torch.Tensor,
        offsets_b: torch.Tensor,
        out: torch.Tensor,
        max_seq_len: int,
    ) -> None:
        """Writes the rows of the jagged concat of these rows (values_a) and
        values_b (unit column stride) into ``out``, as
        _Concat2DJaggedIntoFunction does, gathering these rows in place."""
        B = offsets_a.numel() - 1
        D = self.shape[1]
        # no rows to write: the old concat grid (cdiv(max_seq_len, BLOCK_N), B) is empty
        if B <= 0 or max_seq_len <= 0:
            return
        block_d, block_n, num_warps = _g2c_config(D, self.element_size())
        cast(Any, _g2c_concat_kernel)[(triton.cdiv(max_seq_len, block_n), B)](
            offsets_a,
            self._emb,
            self._idx,
            offsets_b,
            values_b,
            out,
            D,
            self._emb.stride(0),
            values_b.stride(0),
            out.stride(0),
            BLOCK_D=block_d,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

    def g2c_use_dense(self) -> bool:
        """Whether the concat copies materialize() instead of gathering: a
        failure turned TORCHREC_DEFERRED_GATHER off since these rows were deferred, or an
        op already read them (and may have changed them in place)."""
        return _g2c_disabled or self._dense is not None

    def g2c_check_due(self) -> bool:
        """True (and counted) for the first _G2C_CHECK_CALLS gather-concats
        with TORCHREC_DEFERRED_GATHER_CHECK=1."""
        global _g2c_checks
        if (
            _g2c_checks >= _G2C_CHECK_CALLS
            or os.environ.get("TORCHREC_DEFERRED_GATHER_CHECK", "0") != "1"
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
        ):
            return False
        _g2c_checks += 1
        return True

    def g2c_check_result(self, equal: bool, shape: Tuple[int, ...]) -> None:
        """Logs a self-check verdict; a mismatch turns the path off."""
        global _g2c_disabled
        logger.warning(
            "TORCHREC_DEFERRED_GATHER self-check %d/%d (%s): concat of %s rows into %s equal=%s",
            _g2c_checks,
            _G2C_CHECK_CALLS,
            _g2c_rank(),
            self.shape[0],
            shape,
            equal,
        )
        if not equal:
            logger.error(
                "TORCHREC_DEFERRED_GATHER self-check FAILED (%s); using the old concat and "
                "turning TORCHREC_DEFERRED_GATHER off for the rest of the process",
                _g2c_rank(),
            )
            _g2c_disabled = True

    def g2c_failed(self) -> None:
        """In an exception handler: logs the error and turns the path off."""
        global _g2c_disabled
        logger.exception(
            "TORCHREC_DEFERRED_GATHER gather-concat failed (%s); using the old concat and "
            "turning TORCHREC_DEFERRED_GATHER off for the rest of the process",
            _g2c_rank(),
        )
        _g2c_disabled = True


class _G2CMaterialize(torch.autograd.Function):
    """The rows of a _G2CRows as a new tensor, with an identity backward."""

    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(ctx, rows):
        return rows.dense()

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad):
        return grad


def g2c_materialize(t: torch.Tensor) -> torch.Tensor:
    """``t``, or for a _G2CRows its rows as a new tensor whose gradient flows
    to it (TORCHREC_DEFERRED_GATHER: for a consumer other than the gather-concat)."""
    return cast(Any, t).g2c_materialize() if _is_g2c_rows(t) else t


def _is_g2c_rows(t: object) -> bool:
    return getattr(type(t), "_torchrec_deferred_gather_rows", False) is True


def _g2c_split_forward(
    embeddings: torch.Tensor,
    reverse_indices: torch.Tensor,
    split_sizes: Tuple[int, ...],
    deferred: Tuple[int, ...],
) -> Tuple[torch.Tensor, ...]:
    """embeddings.index_select(0, reverse_indices).split(split_sizes) with a
    _G2CRows for each split in ``deferred``: each run of other splits is one
    gather of its indices, split."""
    starts = [0]
    for n in split_sizes:
        starts.append(starts[-1] + n)
    outs: List[torch.Tensor] = []
    k = 0
    while k < len(split_sizes):
        if k in deferred:
            outs.append(
                _G2CRows(
                    embeddings, reverse_indices.narrow(0, starts[k], split_sizes[k])
                )
            )
            k += 1
            continue
        j = k
        while j < len(split_sizes) and j not in deferred:
            j += 1
        rows = embeddings.index_select(
            0, reverse_indices.narrow(0, starts[k], starts[j] - starts[k])
        )
        outs.extend(rows.split(split_sizes[k:j]))
        k = j
    return tuple(outs)
