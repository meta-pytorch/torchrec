#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pad uneven TPU all-to-all inputs for KJT and pooled embedding distribution.

Callers keep TPU availability checks at their existing integration points. KJT and
variable-batch embedding split sizes are data-dependent, so this module uses a small
metadata reduction to find padding sizes shared by every rank. Earlier TorchRec split
exchanges provide each rank with its local send and receive splits, but not the full split
matrix or its global maxima.
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

import torch
import torch.distributed as dist
from torchrec.experimental.torch_tpu.tpu_utils import (
    bucket_capacity,
    mark_tpu_bucketed_base,
    pad_1d_tpu,
    pad_2d_rows_tpu,
    sync_tpu_tensors,
    tpu_defer_never,
    TpuBucketConfig,
)
from torchrec.pt2.checks import is_torchdynamo_compiling

logger: logging.Logger = logging.getLogger(__name__)
_PALLAS_PERMUTE_WARNED: bool = False


_RAGGED_ROW_WIDTH = 128
_RAGGED_SUPPORTED_DTYPES = (torch.float32, torch.int32, torch.int64)


def _bucket_capacity(size: int, min_capacity: int = 1024) -> int:
    return bucket_capacity(size, min_capacity=min_capacity, steps_per_pow2=2)


def _pick_aligned_row_width(alignment: int) -> int:
    if alignment <= 0:
        return _RAGGED_ROW_WIDTH
    for width in (128, 64, 32, 16, 8, 4, 2):
        if alignment % width == 0:
            return width
    return 1


def _ragged_operator() -> Any | None:
    tpu_ops = getattr(torch.ops, "tpu", None)
    if tpu_ops is None:
        return None
    op = getattr(tpu_ops, "_ragged_all_to_all", None)
    if op is not None:
        return op
    return getattr(tpu_ops, "ragged_all_to_all", None)


def _can_use_ragged(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "tpu"
        and dtype in _RAGGED_SUPPORTED_DTYPES
        and _ragged_operator() is not None
    )


def _get_gradient_division() -> bool:
    comm_ops = sys.modules.get("torchrec.distributed.comm_ops")
    getter = getattr(comm_ops, "get_gradient_division", None) if comm_ops else None
    return bool(getter()) if callable(getter) else False


@tpu_defer_never
def _ragged_execute(
    operand: torch.Tensor,
    out_buf: torch.Tensor,
    input_offsets: torch.Tensor,
    send_sizes: torch.Tensor,
    output_offsets: torch.Tensor,
    recv_sizes: torch.Tensor,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    op = _ragged_operator()
    if op is None:
        raise RuntimeError("TPU ragged_all_to_all operator is unavailable")
    return op(
        operand,
        out_buf,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        group.group_name,
    )


class _RaggedAlignedAllToAll(torch.autograd.Function):
    @staticmethod
    @tpu_defer_never
    def forward(  # type: ignore[override]
        ctx: Any,
        x_rows: torch.Tensor,
        group: dist.ProcessGroup,
        in_off: torch.Tensor,
        send: torch.Tensor,
        out_off: torch.Tensor,
        recv: torch.Tensor,
        bwd_in_off: torch.Tensor,
        bwd_send: torch.Tensor,
        bwd_out_off: torch.Tensor,
        bwd_recv: torch.Tensor,
        cap_in_rows: int,
        cap_out_rows: int,
        n_out_rows: int,
        gradient_division: bool,
        keep_bucketed_out: bool = False,
    ) -> torch.Tensor:
        n_in_rows, row_w = x_rows.shape
        x_contig = x_rows.contiguous()
        operand = pad_2d_rows_tpu(x_contig, cap_in_rows, zero_tail=False)
        out_buf = x_contig.new_zeros((cap_out_rows, row_w))
        received = _ragged_execute(operand, out_buf, in_off, send, out_off, recv, group)
        ctx.save_for_backward(bwd_in_off, bwd_send, bwd_out_off, bwd_recv)
        ctx.group = group
        ctx.cap_in_rows = cap_in_rows
        ctx.cap_out_rows = cap_out_rows
        ctx.n_in_rows = n_in_rows
        ctx.gradient_division = gradient_division
        return received if keep_bucketed_out else received[:n_out_rows]

    @staticmethod
    @tpu_defer_never
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: Any
    ) -> tuple[torch.Tensor | None, ...]:
        (grad_out,) = grad_outputs
        bwd_in_off, bwd_send, bwd_out_off, bwd_recv = ctx.saved_tensors
        _, row_w = grad_out.shape
        grad_contig = grad_out.contiguous()
        grad_operand = pad_2d_rows_tpu(grad_contig, ctx.cap_out_rows)
        grad_in_buf = grad_contig.new_zeros((ctx.cap_in_rows, row_w))
        received = _ragged_execute(
            grad_operand,
            grad_in_buf,
            bwd_in_off,
            bwd_send,
            bwd_out_off,
            bwd_recv,
            ctx.group,
        )
        if ctx.gradient_division:
            received = received / ctx.group.size()
        grad_in = received[: ctx.n_in_rows]
        return (grad_in,) + (None,) * 14


def _ragged_exchange_aligned_rows(
    flat_tensor: torch.Tensor,
    group: dist.ProcessGroup,
    all_sends_rows: torch.Tensor,
    row_w: int,
    cap_in_rows: int,
    cap_out_rows: int,
    n_out_rows: int,
    *,
    use_autograd: bool = False,
    gradient_division: bool = False,
    keep_bucketed_out: bool = False,
) -> torch.Tensor:
    rank = group.rank()
    row_prefix = torch.cumsum(all_sends_rows, dim=1, dtype=torch.int32) - all_sends_rows
    col_prefix = torch.cumsum(all_sends_rows, dim=0, dtype=torch.int32) - all_sends_rows
    in_off = row_prefix[rank].contiguous()
    send = all_sends_rows[rank].contiguous()
    out_off = col_prefix[rank].contiguous()
    recv = all_sends_rows[:, rank].contiguous()

    n_in_rows = flat_tensor.numel() // row_w
    x_rows = flat_tensor.contiguous().reshape(n_in_rows, row_w)
    if use_autograd and torch.is_grad_enabled():
        # Every rank must enter autograd (even empty senders with requires_grad=False)
        # so all ranks participate in the reverse backward collective.
        if not x_rows.requires_grad:
            x_rows = x_rows.detach().requires_grad_(True)
        bwd_in_off = col_prefix[:, rank].contiguous()
        bwd_out_off = row_prefix[:, rank].contiguous()
        res_rows = _RaggedAlignedAllToAll.apply(
            x_rows,
            group,
            in_off,
            send,
            out_off,
            recv,
            bwd_in_off,
            recv,
            bwd_out_off,
            send,
            cap_in_rows,
            cap_out_rows,
            n_out_rows,
            gradient_division,
            keep_bucketed_out,
        )
    else:
        operand = pad_2d_rows_tpu(x_rows, cap_in_rows)
        out_buf = x_rows.new_zeros((cap_out_rows, row_w))
        rec = _ragged_execute(operand, out_buf, in_off, send, out_off, recv, group)
        res_rows = rec if keep_bucketed_out else rec[:n_out_rows]
    return (
        res_rows.reshape(-1)
        if keep_bucketed_out
        else res_rows.reshape(n_out_rows * row_w)
    )


def _pallas_permute_1d() -> Any | None:
    global _PALLAS_PERMUTE_WARNED
    try:
        return getattr(
            import_module("torchrec.experimental.torch_tpu.pallas.dispatcher"),
            "_permute_1d_sparse_data",
            None,
        )
    except (ImportError, AttributeError) as exc:
        if not _PALLAS_PERMUTE_WARNED:
            logger.warning(
                "Falling back from Pallas permute_1d_sparse_data in KJT ragged unpack: %s",
                exc,
            )
            _PALLAS_PERMUTE_WARNED = True
        return None


def _unpack_kjt_chunks(
    rec_flat: torch.Tensor,
    recv_e: torch.Tensor,
    recv_c: torch.Tensor,
    recv_ld: torch.Tensor,
    recv_c_off: torch.Tensor,
    world: int,
    cap_out_chunks: int,
    n_out_words: int,
    *,
    keep_bucketed: bool = False,
) -> torch.Tensor:
    """Compact chunk-128 received KJT segments into ``[n_out_words]`` without Python slices."""
    device = rec_flat.device
    min_out = (
        (TpuBucketConfig.INDEX if keep_bucketed else TpuBucketConfig.BAG)
        if device.type == "tpu"
        else 16384
    )
    cap_out_words = bucket_capacity(n_out_words, min_capacity=min_out)
    pallas_perm = _pallas_permute_1d() if device.type == "tpu" else None
    if pallas_perm is not None:
        # Each source's chunk span is [lead, real_data, trail] (3 * world segments total);
        # select only segment 3*src + 1 via SparseCore DMA with zero 50M-element index temporaries.
        recv_trail = (recv_c * _RAGGED_ROW_WIDTH - recv_ld - recv_e).clamp(min=0)
        seg_lengths = torch.stack([recv_ld, recv_e, recv_trail], dim=1).reshape(-1)
        # Citrine C3: build segment selection directly on device.
        keep_permute = torch.arange(1, 3 * world, 3, dtype=torch.int32, device=device)
        seg_lengths_i32 = seg_lengths.to(torch.int32)
        sync_tpu_tensors([keep_permute, seg_lengths_i32, rec_flat])
        _, unpacked = pallas_perm(
            permute=keep_permute,
            lengths=seg_lengths_i32,
            indices=rec_flat,
            weights=None,
            permuted_lengths_sum=cap_out_words,
        )
        sync_tpu_tensors([unpacked])
        mark_tpu_bucketed_base(unpacked)
        if keep_bucketed:
            return unpacked
        res_u = unpacked[:n_out_words]
        if n_out_words < unpacked.numel():
            setattr(res_u, "_tpu_zero_padded_base", unpacked)  # noqa: B010
        return res_u

    # CPU/mock fallback: explicit ceil(log2(world)) binary search + single gather.
    recv_end = torch.cumsum(recv_e, dim=0, dtype=torch.int32)
    recv_start = recv_end - recv_e
    base_shift = recv_c_off * _RAGGED_ROW_WIDTH + recv_ld - recv_start
    # Citrine C3: construct unpack indices directly on device.
    k = torch.arange(cap_out_words, dtype=torch.int32, device=device)
    lo = torch.zeros_like(k)
    hi = torch.full_like(k, world - 1)
    for _ in range((world - 1).bit_length()):
        mid = torch.bitwise_right_shift(lo + hi, 1)
        go_right = k >= recv_end[mid]
        lo = torch.where(go_right, mid + 1, lo)
        hi = torch.where(go_right, hi, mid)
    src = lo.clamp(max=world - 1)
    src_pos = (k + base_shift[src]).clamp(
        min=0, max=cap_out_chunks * _RAGGED_ROW_WIDTH - 1
    )
    unpacked = rec_flat[src_pos]
    sync_tpu_tensors([unpacked])
    return unpacked[:n_out_words]


def _ragged_exchange_kjt_tensor(
    input_tensor: torch.Tensor,
    group: dist.ProcessGroup,
    all_sends_elems: torch.Tensor,
    aligned_128: bool,
    cap_in_chunks: int,
    cap_out_chunks: int,
    n_out_logical: int,
    *,
    keep_bucketed: bool = False,
) -> torch.Tensor:
    """Exchange one KJT tensor (1-D or 2-D, int32/int64/float32) via chunk-128 ragged A2A."""
    world, rank = group.size(), group.rank()
    orig_dtype = input_tensor.dtype
    orig_trailing = tuple(input_tensor.shape[1:])
    word_scale = orig_dtype.itemsize // 4 if orig_dtype.itemsize > 4 else 1
    elem_scale = math.prod(orig_trailing) * word_scale
    n_out_words = n_out_logical * elem_scale

    if elem_scale == 0:
        return input_tensor.new_empty((n_out_logical, *orig_trailing))

    x_flat = input_tensor.contiguous()
    if word_scale > 1:
        x_flat = x_flat.view(torch.int32)
    x_flat = x_flat.reshape(-1)
    target_words = cap_in_chunks * _RAGGED_ROW_WIDTH
    if x_flat.numel() > target_words:
        # Trim excess upstream KJT tail-padding beyond this collective's bucket.
        x_flat = x_flat[:target_words]

    if aligned_128:
        all_rows = torch.div(
            all_sends_elems, _RAGGED_ROW_WIDTH, rounding_mode="floor"
        ).to(torch.int32)
        res_words = _ragged_exchange_aligned_rows(
            x_flat,
            group,
            all_rows,
            _RAGGED_ROW_WIDTH,
            cap_in_chunks,
            cap_out_chunks,
            n_out_words // _RAGGED_ROW_WIDTH,
        )
    else:
        all_in_start = (
            torch.cumsum(all_sends_elems, dim=1, dtype=torch.int32) - all_sends_elems
        )
        all_in_end = all_in_start + all_sends_elems
        all_cs = torch.div(all_in_start, _RAGGED_ROW_WIDTH, rounding_mode="floor").to(
            torch.int32
        )
        all_ce = torch.where(
            all_sends_elems > 0,
            torch.div(
                all_in_end + (_RAGGED_ROW_WIDTH - 1),
                _RAGGED_ROW_WIDTH,
                rounding_mode="floor",
            ).to(torch.int32),
            all_cs,
        )
        all_sc = (all_ce - all_cs).to(torch.int32)
        all_ld = torch.where(
            all_sends_elems > 0,
            all_in_start - all_cs * _RAGGED_ROW_WIDTH,
            0,
        ).to(torch.int32)
        col_c = torch.cumsum(all_sc, dim=0, dtype=torch.int32) - all_sc

        in_off_c = all_cs[rank].contiguous()
        send_c = all_sc[rank].contiguous()
        out_off_c = col_c[rank].contiguous()
        recv_c = all_sc[:, rank].contiguous()

        op_in = pad_1d_tpu(x_flat, target_words, zero_tail=False).reshape(
            cap_in_chunks, _RAGGED_ROW_WIDTH
        )
        out_buf = x_flat.new_zeros((cap_out_chunks, _RAGGED_ROW_WIDTH))
        rec = _ragged_execute(
            op_in, out_buf, in_off_c, send_c, out_off_c, recv_c, group
        )
        if n_out_words == 0:
            res_words = x_flat.new_empty((0,))
        else:
            recv_e = all_sends_elems[:, rank].contiguous()
            recv_ld = all_ld[:, rank].contiguous()
            recv_c_off = col_c[:, rank].contiguous()
            res_words = _unpack_kjt_chunks(
                rec.reshape(-1),
                recv_e,
                recv_c,
                recv_ld,
                recv_c_off,
                world,
                cap_out_chunks,
                n_out_words,
                keep_bucketed=keep_bucketed and not orig_trailing,
            )

    if word_scale > 1:
        res_words = res_words.contiguous().view(orig_dtype)
    if not orig_trailing:
        return res_words
    return res_words.reshape(n_out_logical, *orig_trailing)


def _maybe_kjt_a2a_ragged_tpu(
    group: dist.ProcessGroup,
    input_tensors: Sequence[torch.Tensor],
    input_splits: Sequence[Sequence[int]],
    output_splits: Sequence[Sequence[int]],
    device: torch.device,
) -> tuple[bool, list[torch.Tensor] | None]:
    world = group.size()
    num_tensors = len(input_tensors)
    scaled_splits: list[list[int]] = []
    for tensor, splits in zip(input_tensors, input_splits):
        word_scale = tensor.dtype.itemsize // 4 if tensor.dtype.itemsize > 4 else 1
        scale = math.prod(tensor.shape[1:]) * word_scale
        scaled_splits.append([s * scale for s in splits])

    # Gather split sizes in int64 so overflow checks are identical across all ranks
    # (preventing rank-local divergence before collectives and receive-side int32 wrap).
    # Citrine C3: build local splits tensor directly on device.
    local_splits = torch.tensor(scaled_splits, dtype=torch.int64, device=device)
    all_splits = torch.empty(
        (world, num_tensors, world), dtype=torch.int64, device=device
    )
    dist.all_gather_into_tensor(
        all_splits.view(-1), local_splits.reshape(-1), group=group
    )

    globally_uneven = (all_splits != all_splits[:1, :, :1]).any().to(torch.int64)
    summary_parts: list[torch.Tensor] = [globally_uneven.reshape(1)]
    for i in range(num_tensors):
        s_i = all_splits[:, i, :]
        aligned = ((s_i & (_RAGGED_ROW_WIDTH - 1)) == 0).all().to(torch.int64)
        in_start = torch.cumsum(s_i, dim=1, dtype=torch.int64) - s_i
        in_end = in_start + s_i
        cs = torch.div(in_start, _RAGGED_ROW_WIDTH, rounding_mode="floor")
        ce = torch.where(
            s_i > 0,
            torch.div(
                in_end + (_RAGGED_ROW_WIDTH - 1),
                _RAGGED_ROW_WIDTH,
                rounding_mode="floor",
            ),
            cs,
        )
        sc = ce - cs
        max_in_c = sc.sum(dim=1, dtype=torch.int64).amax()
        max_out_c = sc.sum(dim=0, dtype=torch.int64).amax()
        summary_parts.append(torch.stack([aligned, max_in_c, max_out_c]))

    summary = torch.cat(summary_parts).tolist()
    if not summary[0]:
        return True, None
    if any(
        max(int(summary[2 + 3 * i]), int(summary[3 + 3 * i])) * _RAGGED_ROW_WIDTH
        >= 2**31
        for i in range(num_tensors)
    ):
        return False, None

    all_splits_i32 = all_splits.to(torch.int32)
    outputs: list[torch.Tensor] = []
    min_kjt_chunks = TpuBucketConfig.KJT_CHUNK if device.type == "tpu" else 16
    for i, (tensor, out_split) in enumerate(zip(input_tensors, output_splits)):
        aligned_128 = bool(summary[1 + 3 * i])
        cap_in_c = bucket_capacity(int(summary[2 + 3 * i]), min_capacity=min_kjt_chunks)
        cap_out_c = bucket_capacity(
            int(summary[3 + 3 * i]), min_capacity=min_kjt_chunks
        )
        outputs.append(
            _ragged_exchange_kjt_tensor(
                tensor.to(device),
                group,
                all_splits_i32[:, i, :],
                aligned_128,
                cap_in_c,
                cap_out_c,
                sum(out_split),
                keep_bucketed=(i == 1 and device.type == "tpu"),
            )
        )
    return True, outputs


def _padded_rows(
    split_sizes: Sequence[int], padded_split_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each row of the padded ``[world, padded_split_size]`` layout to its packed row.

    Returns the packed row index and whether the padded row holds real data. Shapes
    depend only on the world size and padded size, not on the individual splits.
    """
    sizes = torch.tensor(split_sizes, dtype=torch.int64, device=device)
    starts = torch.cumsum(sizes, dim=0) - sizes
    position = torch.arange(padded_split_size, dtype=torch.int64, device=device)
    rows = (starts[:, None] + position[None, :]).reshape(-1)
    valid = (position[None, :] < sizes[:, None]).reshape(-1)
    return rows, valid


def _pad_segments(
    packed: torch.Tensor, split_sizes: Sequence[int], padded_split_size: int
) -> torch.Tensor:
    pieces: list[torch.Tensor] = []
    for segment, size in zip(packed.split(list(split_sizes), dim=0), split_sizes):
        pieces.append(segment)
        if size < padded_split_size:
            pieces.append(
                packed.new_zeros((padded_split_size - size, *packed.shape[1:]))
            )
    return torch.cat(pieces, dim=0)


def _unpad_segments(
    padded: torch.Tensor, split_sizes: Sequence[int], padded_split_size: int
) -> torch.Tensor:
    source_blocks = padded.split(padded_split_size, dim=0)
    return torch.cat(
        [source_block[:size] for source_block, size in zip(source_blocks, split_sizes)],
        dim=0,
    )


def _pad_dim0(tensor: torch.Tensor, size: int) -> torch.Tensor:
    rows = tensor.shape[0]
    if rows == size:
        return tensor
    padding = torch.zeros(
        (size - rows, *tensor.shape[1:]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat([tensor, padding], dim=0)


def padded_all_to_all_single(
    group: dist.ProcessGroup,
    input_tensor: torch.Tensor,
    input_split_sizes: Sequence[int],
    output_split_sizes: Sequence[int],
    padded_split_size: int,
    *,
    even_all_to_all: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    vectorized: bool = False,
) -> torch.Tensor:
    """Implement uneven dim-0 all-to-all using an even padded collective.

    KJT uses the default raw collective. Pooled embeddings inject TorchRec's existing
    autograd-aware even collective to preserve backward behavior.

    ``vectorized`` assembles input segments and padding in one concatenation.
    """
    world_size = group.size()
    if input_tensor.ndim == 0:
        raise ValueError("all-to-all input must have at least one dimension")
    if len(input_split_sizes) != world_size or len(output_split_sizes) != world_size:
        raise ValueError("split-size lists must match the process-group size")
    if any(size < 0 for size in (*input_split_sizes, *output_split_sizes)):
        raise ValueError("split sizes must be nonnegative")
    if sum(input_split_sizes) != input_tensor.shape[0]:
        raise ValueError("input split sizes must sum to the input's dim-0 size")
    if padded_split_size < max(1, *input_split_sizes, *output_split_sizes):
        raise ValueError("padded split size is smaller than a real segment")

    if vectorized:
        padded_input = _pad_segments(input_tensor, input_split_sizes, padded_split_size)
    else:
        padded_input = torch.cat(
            [
                _pad_dim0(segment, padded_split_size)
                for segment in input_tensor.split(list(input_split_sizes), dim=0)
            ],
            dim=0,
        )
    if even_all_to_all is None:
        padded_output = torch.empty_like(padded_input)
        dist.all_to_all_single(
            padded_output,
            padded_input.contiguous(),
            group=group,
        )
    else:
        padded_output = even_all_to_all(padded_input, padded_split_size)

    expected_shape = (padded_split_size * world_size, *input_tensor.shape[1:])
    if padded_output.shape != expected_shape:
        raise ValueError(
            f"even all-to-all returned shape {tuple(padded_output.shape)}, "
            f"expected {expected_shape}"
        )

    return _unpad_segments(padded_output, output_split_sizes, padded_split_size)


def _global_padding_metadata(
    group: dist.ProcessGroup,
    local_maxima: Sequence[int],
    locally_uneven: bool,
    device: torch.device,
) -> tuple[list[int], bool]:
    local_metadata = torch.tensor(
        [*local_maxima, int(locally_uneven)],
        dtype=torch.int64,
        device=device,
    )
    metadata_size = local_metadata.numel()
    gathered = torch.empty(
        metadata_size * group.size(),
        dtype=local_metadata.dtype,
        device=local_metadata.device,
    )
    dist.all_gather_into_tensor(gathered, local_metadata, group=group)
    gathered = gathered.view(group.size(), metadata_size)
    global_maxima = gathered[:, :-1].amax(dim=0).tolist()
    globally_uneven = bool(gathered[:, -1].amax().item())
    return global_maxima, globally_uneven


def maybe_kjt_a2a_uneven_tpu(
    group: dist.ProcessGroup,
    input_tensors: Sequence[torch.Tensor],
    input_splits: Sequence[Sequence[int]],
    output_splits: Sequence[Sequence[int]],
    device: torch.device,
) -> list[torch.Tensor] | None:
    """Return padded uneven KJT A2A outputs, or ``None`` for the native path."""
    if is_torchdynamo_compiling() or group.size() <= 1 or not input_tensors:
        return None
    if not (len(input_tensors) == len(input_splits) == len(output_splits)):
        raise ValueError("KJT tensors and split lists must have matching lengths")

    if all(_can_use_ragged(device, tensor.dtype) for tensor in input_tensors):
        handled, ragged_outputs = _maybe_kjt_a2a_ragged_tpu(
            group, input_tensors, input_splits, output_splits, device
        )
        if handled:
            return ragged_outputs

    local_maxima = [
        max(1, *input_split, *output_split)
        for input_split, output_split in zip(input_splits, output_splits)
    ]
    locally_uneven = any(
        len({*input_split, *output_split}) > 1
        for input_split, output_split in zip(input_splits, output_splits)
    )
    padded_split_sizes, globally_uneven = _global_padding_metadata(
        group, local_maxima, locally_uneven, device
    )
    if not globally_uneven:
        return None

    return [
        padded_all_to_all_single(
            group,
            input_tensor.to(device),
            input_split,
            output_split,
            padded_split_size,
        )
        for input_tensor, input_split, output_split, padded_split_size in zip(
            input_tensors,
            input_splits,
            output_splits,
            padded_split_sizes,
        )
    ]


def maybe_all2all_pooled_uneven_tpu(
    group: dist.ProcessGroup,
    input_embeddings: torch.Tensor,
    batch_size_per_rank: Sequence[int],
    dim_sum_per_rank: Sequence[int],
    *,
    has_codecs: bool,
    even_all_to_all: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor | None:
    """Return padded uneven pooled A2A output, or ``None`` for the native path."""
    if has_codecs or is_torchdynamo_compiling() or group.size() <= 1:
        return None
    if (
        len(batch_size_per_rank) != group.size()
        or len(dim_sum_per_rank) != group.size()
    ):
        raise ValueError("pooled metadata must match the process-group size")
    if any(size < 0 for size in (*batch_size_per_rank, *dim_sum_per_rank)):
        raise ValueError("pooled metadata must be nonnegative")
    if len(set(batch_size_per_rank)) == 1 and len(set(dim_sum_per_rank)) == 1:
        return None

    rank = group.rank()
    batch_size = batch_size_per_rank[rank]
    local_dim = dim_sum_per_rank[rank]
    if input_embeddings.shape != (sum(batch_size_per_rank), local_dim):
        raise ValueError("input embedding shape does not match pooled A2A metadata")

    input_split_sizes = [local_dim * size for size in batch_size_per_rank]
    output_split_sizes = [batch_size * dim for dim in dim_sum_per_rank]
    if _can_use_ragged(input_embeddings.device, input_embeddings.dtype):
        dims_gcd = math.gcd(*dim_sum_per_rank)
        bs_gcd = math.gcd(*batch_size_per_rank)
        row_w = _pick_aligned_row_width(dims_gcd * bs_gcd)
        max_in_rows = (max(dim_sum_per_rank) * sum(batch_size_per_rank)) // row_w
        max_out_rows = (max(batch_size_per_rank) * sum(dim_sum_per_rank)) // row_w
        if max(max_in_rows, max_out_rows) < 2**31:
            device = input_embeddings.device
            row_w_d = math.gcd(row_w, dims_gcd)
            row_w_b = row_w // row_w_d
            # Citrine C3: build pooled split matrix directly on device (zero all_gather).
            dims_t = torch.tensor(
                [dim // row_w_d for dim in dim_sum_per_rank],
                dtype=torch.int32,
                device=device,
            )
            bs_t = torch.tensor(
                [size // row_w_b for size in batch_size_per_rank],
                dtype=torch.int32,
                device=device,
            )
            all_sends_rows = dims_t[:, None] * bs_t[None, :]
            cap_in_rows = _bucket_capacity(max_in_rows, min_capacity=16)
            cap_out_rows = _bucket_capacity(max_out_rows, min_capacity=16)
            sharded_output = _ragged_exchange_aligned_rows(
                input_embeddings.reshape(-1),
                group,
                all_sends_rows,
                row_w,
                cap_in_rows,
                cap_out_rows,
                sum(output_split_sizes) // row_w,
                use_autograd=True,
                gradient_division=_get_gradient_division(),
            )
            outputs_by_rank = sharded_output.split(output_split_sizes)
            return torch.cat(
                [
                    output.view(batch_size, dim)
                    for output, dim in zip(outputs_by_rank, dim_sum_per_rank)
                ],
                dim=1,
            )

    padded_split_size = max(batch_size_per_rank) * max(dim_sum_per_rank)
    sharded_output = padded_all_to_all_single(
        group,
        input_embeddings.reshape(-1),
        input_split_sizes,
        output_split_sizes,
        max(1, padded_split_size),
        even_all_to_all=even_all_to_all,
        vectorized=False,
    )
    outputs_by_rank = sharded_output.split(output_split_sizes)
    return torch.cat(
        [
            output.view(batch_size, dim)
            for output, dim in zip(outputs_by_rank, dim_sum_per_rank)
        ],
        dim=1,
    )


def maybe_variable_batch_all2all_pooled_uneven_tpu(
    group: dist.ProcessGroup,
    input_embeddings: torch.Tensor,
    batch_size_per_rank_per_feature: Sequence[Sequence[int]],
    batch_size_per_feature_pre_a2a: Sequence[int],
    emb_dim_per_rank_per_feature: Sequence[Sequence[int]],
    *,
    has_codecs: bool,
    even_all_to_all: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor | None:
    """Return padded uneven VBE A2A output, or None for the native path."""
    world_size = group.size()
    if has_codecs or is_torchdynamo_compiling() or world_size <= 1:
        return None

    rank = group.rank()
    if not batch_size_per_rank_per_feature and not emb_dim_per_rank_per_feature[rank]:
        batch_size_per_rank_per_feature = [[] for _ in range(world_size)]
    # TODO: Check if this condition is really needed and would not fail anyways
    if (
        len(batch_size_per_rank_per_feature) != world_size
        or len(emb_dim_per_rank_per_feature) != world_size
    ):
        raise ValueError("VBE metadata must match the process-group size")

    input_split_sizes = [
        sum(
            batch_size * embedding_dim
            for batch_size, embedding_dim in zip(
                batch_size_per_rank_per_feature[destination_rank],
                emb_dim_per_rank_per_feature[rank],
            )
        )
        for destination_rank in range(world_size)
    ]

    feature_index = 0
    output_split_sizes: list[int] = []
    for embedding_dims in emb_dim_per_rank_per_feature:
        output_split_size = 0
        for embedding_dim in embedding_dims:
            output_split_size += (
                batch_size_per_feature_pre_a2a[feature_index] * embedding_dim
            )
            feature_index += 1
        output_split_sizes.append(output_split_size)

    if sum(input_split_sizes) != input_embeddings.numel():
        raise ValueError("VBE input splits must sum to the input size")

    if _can_use_ragged(input_embeddings.device, input_embeddings.dtype):
        all_dims = [dim for dims in emb_dim_per_rank_per_feature for dim in dims]
        row_w = _pick_aligned_row_width(math.gcd(*all_dims) if all_dims else 0)
        device = input_embeddings.device
        # Gather row counts in int64 so all ranks agree on the int32 overflow gate.
        # Citrine C3: build local row splits directly on device.
        send_rows = torch.tensor(
            [size // row_w for size in input_split_sizes],
            dtype=torch.int64,
            device=device,
        )
        all_sends_rows = torch.empty(
            (world_size, world_size), dtype=torch.int64, device=device
        )
        dist.all_gather_into_tensor(all_sends_rows.view(-1), send_rows, group=group)
        globally_uneven = (
            (all_sends_rows != all_sends_rows[:1, :1]).any().to(torch.int64)
        )
        max_in_rows = all_sends_rows.sum(dim=1, dtype=torch.int64).amax()
        max_out_rows = all_sends_rows.sum(dim=0, dtype=torch.int64).amax()
        uneven_flag, max_in_val, max_out_val = torch.stack(
            [globally_uneven, max_in_rows, max_out_rows]
        ).tolist()
        if not uneven_flag:
            return None
        if int(max_in_val) < 2**31 and int(max_out_val) < 2**31:
            cap_in_rows = bucket_capacity(int(max_in_val), min_capacity=16)
            cap_out_rows = bucket_capacity(int(max_out_val) + 1, min_capacity=16)
            return _ragged_exchange_aligned_rows(
                input_embeddings.reshape(-1),
                group,
                all_sends_rows.to(torch.int32),
                row_w,
                cap_in_rows,
                cap_out_rows,
                sum(output_split_sizes) // row_w,
                use_autograd=True,
                gradient_division=_get_gradient_division(),
                keep_bucketed_out=(device.type == "tpu"),
            )

    local_maximum = max(1, *input_split_sizes, *output_split_sizes)
    locally_uneven = len({*input_split_sizes, *output_split_sizes}) > 1
    (padded_split_size,), globally_uneven = _global_padding_metadata(
        group,
        [local_maximum],
        locally_uneven,
        input_embeddings.device,
    )
    if not globally_uneven:
        return None

    return padded_all_to_all_single(
        group,
        input_embeddings.reshape(-1),
        input_split_sizes,
        output_split_sizes,
        padded_split_size,
        even_all_to_all=even_all_to_all,
    )
