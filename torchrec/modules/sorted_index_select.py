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
"""

from typing import Callable, Optional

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
    ):
        ctx.save_for_backward(reverse_indices)
        ctx.num_rows = embeddings.shape[0]
        ctx.force_sorted = force_sorted
        ctx.atomic_free = atomic_free
        ctx.direct_rows = direct_rows
        ctx.batch_segment_rows = batch_segment_rows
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
        return grad_emb, None, None, None, None, None, None


def sorted_index_select(
    embeddings,
    reverse_indices,
    force_sorted=False,
    output_dtype=None,
    atomic_free=False,
    direct_rows=False,
    batch_segment_rows=False,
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
    to program IDs and reads strided gradient rows without copying."""
    return _SortedIndexSelect.apply(
        embeddings,
        reverse_indices,
        force_sorted,
        output_dtype,
        atomic_free,
        direct_rows,
        batch_segment_rows,
    )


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


def maybe_sorted_index_select(embeddings, indices, use_sorted: bool):
    """sorted_index_select when ``use_sorted`` is True, else the plain
    index_select(0) fallback. The caller decides (e.g. from its own config or
    env); this module reads no global/env state itself.

    Bypassed under torch.jit.script (publish/inference lowering): the custom
    autograd.Function and its triton kernel are not TorchScript-compilable, and
    this is a training-only (backward) optimization -- the forward gather is
    identical -- so scripted inference just uses the native index_select."""
    if torch.jit.is_scripting():
        return embeddings.index_select(0, indices)
    if use_sorted:
        return sorted_index_select(embeddings, indices)
    return embeddings.index_select(0, indices)
