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

from typing import Any, Callable, cast, List, NamedTuple, Optional

import torch
import triton  # @manual
import triton.language as tl  # @manual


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
    while i < seg_e:
        ridx1 = tl.load(perm_ptr + i).to(tl.int64)
        acc += tl.load(
            g_ptr + ridx1 * grad_row_stride + grad_col, mask=mask, other=0.0
        ).to(tl.float32)
        i += 1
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
    # seg_e - nfull < BUF: the whole tail is one masked block.
    r = i + bo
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
    return (
        not _on_gpu(grad_out)
        or grad_out.dtype not in _ROW_DIRECT_DTYPES
        or torch.are_deterministic_algorithms_enabled()
        or _native_index_add_preferred(n, num_rows, grad_out.shape[1])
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
    if getattr(node, "_forward_cls", None) is _SortedIndexSelect:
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
    env); this module reads no global/env state itself. ``row_direct_backward``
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
