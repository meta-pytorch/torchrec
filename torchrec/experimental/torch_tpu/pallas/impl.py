#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import weakref

import torch
from torch_tpu._internal import pallas  # pyrefly: ignore[missing-import]
from torchrec.experimental.torch_tpu.pallas import (
    batch_index,
    generate_vbe_metadata,
    lookup,
    ops,
    permute_embs,
    pooled_lookup_offset,
    pooled_lookup_offset_bwd,
    pooled_lookup_padded,
    segment_csr,
)
from torchrec.experimental.torch_tpu.tpu_utils import tpu_defer_never

_fwd = pallas.jax_op("torchrec_pallas::embedding_lookup", lookup.embedding_lookup_jax)
_bwd_tc = pallas.jax_op(
    "torchrec_pallas::embedding_lookup_bwd_tc", lookup.embedding_lookup_bwd_jax
)
_pooled_padded_fwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_lookup_padded",
    pooled_lookup_padded.embedding_pooled_lookup_jax,
)
_pooled_padded_bwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_lookup_padded_bwd",
    pooled_lookup_padded.embedding_pooled_gather_bwd_jax,
)
_pooled_offset_fwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_lookup_offset",
    pooled_lookup_offset.embedding_pooled_lookup_jax,
)
_pooled_offset_bwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_lookup_offset_bwd",
    pooled_lookup_offset.embedding_pooled_lookup_bwd_jax,
)
_pooled_batched_offset_fwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_batched_lookup_offset",
    pooled_lookup_offset.embedding_pooled_batched_lookup_jax,
)
_pooled_batched_offset_zipf_fwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_batched_lookup_offset_zipf",
    pooled_lookup_offset.embedding_pooled_batched_lookup_zipf_jax,
)
_pooled_batched_offset_bwd = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_batched_lookup_offset_bwd",
    pooled_lookup_offset.embedding_pooled_batched_lookup_bwd_jax,
)
_pooled_batched_offset_adagrad_update = pallas.jax_op(
    "torchrec_pallas::embedding_pooled_batched_lookup_adagrad_update",
    pooled_lookup_offset_bwd.embedding_pooled_batched_lookup_fused_adagrad_bwd_jax,
    donate_argnums=(4, 5),
)
_permute_pooled_embs_sc_fwd = pallas.jax_op(
    "torchrec_pallas::permute_pooled_embs_auto_grad_split",
    permute_embs.permute_pooled_embs_auto_grad_split_kernel,
)
_permute_pooled_embs_tc_fwd = pallas.jax_op(
    "torchrec_pallas::permute_pooled_embs",
    permute_embs.permute_pooled_embs_tc,
)
_permute_pooled_embs_tc_bwd = pallas.jax_op(
    "torchrec_pallas::permute_pooled_embs_backward",
    permute_embs.permute_pooled_embs_tc_bwd,
)
_take_axis1_tc = pallas.jax_op(
    "torchrec_pallas::take_axis1_tc",
    permute_embs.take_axis1_tc,
)

_MAX_PERMUTE_COL_CACHE = 64
_PERMUTE_COL_CACHE: dict[
    tuple[int, int, int, int, int, str],
    tuple[
        weakref.ReferenceType[torch.Tensor],
        weakref.ReferenceType[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ],
] = {}


def _get_cached_col_perms(
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (
        offset_dim_list.data_ptr(),
        permute_list.data_ptr(),
        offset_dim_list._version,
        permute_list._version,
        width,
        str(device),
    )
    hit = _PERMUTE_COL_CACHE.get(key)
    if hit is not None:
        ref_off, ref_perm, col_t, inv_t = hit
        if ref_off() is offset_dim_list and ref_perm() is permute_list:
            return col_t, inv_t
        _PERMUTE_COL_CACHE.pop(key, None)

    in_off = offset_dim_list.detach().to("cpu", dtype=torch.int64).tolist()
    perm = permute_list.detach().to("cpu", dtype=torch.int64).tolist()
    if len(perm) != len(in_off) - 1:
        raise NotImplementedError("Subset permutations are not supported")
    col_perm: list[int] = []
    for p_idx in perm:
        col_perm.extend(range(in_off[p_idx], in_off[p_idx + 1]))
    if len(col_perm) != width:
        raise ValueError(
            f"Permuted column count {len(col_perm)} does not match width {width}"
        )
    inv_perm = [0] * width
    for out_c, in_c in enumerate(col_perm):
        inv_perm[in_c] = out_c
    col_t = torch.tensor(col_perm, dtype=torch.int32, device=device)
    inv_t = torch.tensor(inv_perm, dtype=torch.int32, device=device)
    if len(_PERMUTE_COL_CACHE) >= _MAX_PERMUTE_COL_CACHE:
        _PERMUTE_COL_CACHE.clear()
    _PERMUTE_COL_CACHE[key] = (
        weakref.ref(offset_dim_list),
        weakref.ref(permute_list),
        col_t,
        inv_t,
    )
    return col_t, inv_t


_batch_index_select_sc = pallas.jax_op(
    "torchrec_pallas::batch_index_select_dim0",
    batch_index.batch_index_select_sc,
)
_batch_index_select_sc_bwd = pallas.jax_op(
    "torchrec_pallas::batch_index_select_dim0_backward",
    batch_index.batch_index_select_bwd_sc,
)
_generate_vbe_metadata = pallas.jax_op(
    "torchrec_pallas::generate_vbe_row_output_offsets",
    generate_vbe_metadata.generate_vbe_metadata_sc,
)
_build_vbe_row_offsets_op = pallas.jax_op(
    "torchrec_pallas::build_vbe_row_offsets",
    generate_vbe_metadata.build_vbe_row_offsets_jax,
)


@tpu_defer_never
def build_vbe_row_offsets_tpu(
    cap_bags: int, b_offsets: torch.Tensor, deltas: torch.Tensor
) -> torch.Tensor:
    return _build_vbe_row_offsets_op(cap_bags, b_offsets, deltas)


@tpu_defer_never
def generate_vbe_row_output_offsets_tpu(
    B_offsets,
    B_offsets_rank_per_feature,
    output_offsets_feature_rank,
    num_bags,
    emb_dim,
    max_B_feature_rank,
):
    # TODO: Enable int64 once reaching model parity
    if (num_bags - 1) * emb_dim > torch.iinfo(torch.int32).max:
        raise ValueError("SparseCore VBE row output offsets must fit in int32")
    output = _generate_vbe_metadata(
        B_offsets=B_offsets.to(torch.int32),
        B_offsets_rank_per_feature=B_offsets_rank_per_feature.to(torch.int32),
        output_offsets_feature_rank=output_offsets_feature_rank.to(torch.int32),
        num_bags=num_bags,
        emb_dim=emb_dim,
        max_B_feature_rank=max_B_feature_rank,
    )
    # TODO: Avoid the int32 -> int64 -> int32 round trip by using a consistent
    # VBE offset dtype throughout metadata generation and lookup.
    return output.to(output_offsets_feature_rank.dtype)


def _batch_index_select_setup_context(ctx, inputs, output) -> None:
    _ = output
    input_tensor, indices, input_rows, input_columns, _total_columns = inputs
    ctx.save_for_backward(indices, input_rows, input_columns)
    ctx.input_numel = input_tensor.numel()


def _batch_index_select_backward(ctx, grad_output: torch.Tensor):
    indices, input_rows, input_columns = ctx.saved_tensors
    grad_inputs = _batch_index_select_sc_bwd(
        grad_output=grad_output.contiguous(),
        indices=indices,
        input_rows=input_rows,
        input_columns=input_columns,
        permute_output_dim_0_1=True,
        output_size=ctx.input_numel,
    )
    return grad_inputs, None, None, None, None


_batch_index_select_sc.register_autograd(
    _batch_index_select_backward, setup_context=_batch_index_select_setup_context
)

_segment_sum_csr_sc = pallas.jax_op(
    "torchrec_pallas::segment_sum_csr",
    segment_csr.segment_sum_csr_sc,
)


def segment_sum_csr_tpu(
    batch_size: int, csr_seg: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    output_dtype = values.dtype
    # TODO: Re-evaluate the int32
    csr_seg = csr_seg.to(torch.int32)
    if values.dtype == torch.int64:
        values = values.to(torch.int32)
    return _segment_sum_csr_sc(batch_size, csr_seg, values).to(output_dtype)


def embedding_lookup_tpu(indices, weights, emb_dim):
    return _fwd(indices=indices, dev_weights=weights, emb_dim=emb_dim)


def embedding_lookup_backward_tpu(grad_out, indices, num_rows, emb_dim):
    return _bwd_tc(
        grad_out=grad_out, indices=indices, num_rows=num_rows, emb_dim=emb_dim
    )


def embedding_pooled_lookup_tpu(idx, table, pool):
    return _pooled_padded_fwd(idx=idx, table=table, pool=pool)


def embedding_pooled_lookup_backward_tpu(grad_out, idx, pool, num_rows, emb_dim):
    return _pooled_padded_bwd(
        grad_out=grad_out,
        idx=idx,
        pool=pool,
        num_rows=num_rows,
        emb_dim=emb_dim,
    )


def embedding_pooled_lookup_offset_tpu(indices, offsets, weights, emb_dim):
    return _pooled_offset_fwd(
        indices=indices,
        offsets=offsets,
        dev_weights=weights,
        emb_dim=emb_dim,
    )


def embedding_pooled_lookup_offset_backward_tpu(
    grad_out, indices, offsets, num_rows, emb_dim
):
    return _pooled_offset_bwd(
        grad_out=grad_out,
        indices=indices,
        offsets=offsets,
        num_rows=num_rows,
        emb_dim=emb_dim,
    )


def _vbe_options(
    row_output_offsets: torch.Tensor | None, emb_dim: int
) -> dict[str, torch.Tensor]:
    if row_output_offsets is None:
        return {}
    if (row_output_offsets.numel() - 1) * emb_dim > torch.iinfo(torch.int32).max:
        raise ValueError("VBE row output offsets must fit in int32")
    # TODO: Enable int64 once model parity is reached
    return {"row_output_offsets": row_output_offsets.to(torch.int32)}


def embedding_pooled_batched_lookup_offset_tpu(
    indices,
    offsets,
    weights,
    row_offsets,
    emb_dim,
    row_output_offsets=None,
):
    vbe_options = _vbe_options(row_output_offsets, emb_dim)
    # These parameters would need to be optimized for different scenario
    if (
        weights.dtype == torch.float32
        and row_output_offsets is None
        and (weights.numel() // emb_dim) <= 250_000
        and indices.numel() >= 1_048_576
    ):
        return _pooled_batched_offset_zipf_fwd(
            indices=indices,
            offsets=offsets,
            dev_weights=weights,
            row_offsets=row_offsets,
            emb_dim=emb_dim,
        )
    return _pooled_batched_offset_fwd(
        indices=indices,
        offsets=offsets,
        dev_weights=weights,
        row_offsets=row_offsets,
        emb_dim=emb_dim,
        **vbe_options,
    )


def embedding_pooled_batched_lookup_offset_fused_adagrad_tpu(
    indices,
    offsets,
    weights,
    row_offsets,
    momentum,
    lr,
    eps,
    emb_dim,
    row_output_offsets=None,
):
    return embedding_pooled_batched_lookup_offset_tpu(
        indices,
        offsets,
        weights,
        row_offsets,
        emb_dim,
        row_output_offsets=row_output_offsets,
    )


@tpu_defer_never
def embedding_pooled_batched_lookup_offset_adagrad_update_tpu(
    grad_out,
    indices,
    offsets,
    row_offsets,
    weights,
    momentum,
    lr,
    eps,
    row_output_offsets=None,
):
    if grad_out.dtype != torch.float32:
        raise NotImplementedError(
            "Fused TPU rowwise Adagrad requires float32 gradients; "
            f"got {grad_out.dtype}. Ask TorchRec for feature request."
        )
    vbe_options = _vbe_options(row_output_offsets, grad_out.shape[1])
    lr = torch.tensor(lr, dtype=grad_out.dtype, device=weights.device)
    new_weights, new_momentum = _pooled_batched_offset_adagrad_update(
        grad_out=grad_out,
        indices=indices,
        offsets=offsets,
        row_offsets=row_offsets,
        emb_tables=weights,
        momentum=momentum,
        lr=lr,
        eps=eps,
        emb_dim=grad_out.shape[1],
        **vbe_options,
    )
    weights.set_(new_weights)
    momentum.set_(new_momentum)


def embedding_pooled_batched_lookup_offset_backward_tpu(
    grad_out,
    indices,
    offsets,
    row_offsets,
    num_rows,
    emb_dim,
    flat_weights=False,
    row_output_offsets=None,
):
    vbe_options = _vbe_options(row_output_offsets, emb_dim)
    return _pooled_batched_offset_bwd(
        grad_out=grad_out,
        indices=indices,
        offsets=offsets,
        row_offsets=row_offsets,
        num_rows=num_rows,
        emb_dim=emb_dim,
        flat_weights=flat_weights,
        **vbe_options,
    )


def permute_pooled_embs_tpu(
    pooled_embs: torch.Tensor,
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
) -> torch.Tensor:
    col_t, _ = _get_cached_col_perms(
        offset_dim_list, permute_list, pooled_embs.shape[1], pooled_embs.device
    )
    return _take_axis1_tc(x=pooled_embs, col_idx=col_t)


def permute_pooled_embs_backward_tpu(
    grad_out: torch.Tensor,
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
) -> torch.Tensor:
    _, inv_t = _get_cached_col_perms(
        offset_dim_list, permute_list, grad_out.shape[1], grad_out.device
    )
    return _take_axis1_tc(x=grad_out, col_idx=inv_t)


def permute_pooled_embs_sparse_core_tpu(
    pooled_embs,
    offset_dim_list,
    permute_list,
    output_offset_dim_list,
    col_block_size,
):
    return _permute_pooled_embs_sc_fwd(
        pooled_embs=pooled_embs,
        offset_dim_list=offset_dim_list,
        permute_list=permute_list,
        inv_offset_dim_list=output_offset_dim_list,
        col_block_size=col_block_size,
    )


def batch_index_select_dim0_tpu(inputs, indices, input_rows, input_columns):
    return _batch_index_select_sc(
        inputs=inputs,
        indices=indices.to(torch.int32),
        input_rows=torch.tensor(input_rows, dtype=torch.int32, device=inputs.device),
        input_columns=torch.tensor(
            input_columns, dtype=torch.int32, device=inputs.device
        ),
        total_columns=sum(input_columns),
    )


def batch_index_select_dim0_backward_tpu_impl(
    grad_output, indices, input_rows, input_columns, input_numel
):
    if any(columns % 16 != 0 for columns in input_columns):
        raise NotImplementedError(
            f"embedding dimensions must be divisible by 16, got {input_columns}"
        )
    # TODO: re-evaluate the int32 conversion here
    return _batch_index_select_sc_bwd(
        grad_output=grad_output,
        indices=indices.to(torch.int32),
        input_rows=torch.tensor(
            input_rows, dtype=torch.int32, device=grad_output.device
        ),
        input_columns=torch.tensor(
            input_columns, dtype=torch.int32, device=grad_output.device
        ),
        permute_output_dim_0_1=True,
        output_size=input_numel,
    )


lib: torch.library.Library = torch.library.Library("torchrec", "IMPL")
lib.impl("generate_vbe_row_output_offsets", generate_vbe_row_output_offsets_tpu, "TPU")
lib.impl("build_vbe_row_offsets", build_vbe_row_offsets_tpu, "TPU")
lib.impl("embedding_lookup", embedding_lookup_tpu, "TPU")
lib.impl("embedding_lookup_backward", embedding_lookup_backward_tpu, "TPU")
lib.impl("embedding_pooled_lookup", embedding_pooled_lookup_tpu, "TPU")
lib.impl(
    "embedding_pooled_lookup_backward", embedding_pooled_lookup_backward_tpu, "TPU"
)
lib.impl("embedding_pooled_lookup_offset", embedding_pooled_lookup_offset_tpu, "TPU")
lib.impl(
    "embedding_pooled_lookup_offset_backward",
    embedding_pooled_lookup_offset_backward_tpu,
    "TPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset",
    embedding_pooled_batched_lookup_offset_tpu,
    "TPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_backward",
    embedding_pooled_batched_lookup_offset_backward_tpu,
    "TPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_fused_adagrad",
    embedding_pooled_batched_lookup_offset_fused_adagrad_tpu,
    "TPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_adagrad_update",
    embedding_pooled_batched_lookup_offset_adagrad_update_tpu,
    "TPU",
)
lib.impl("permute_pooled_embs", permute_pooled_embs_tpu, "TPU")
lib.impl("permute_pooled_embs_backward", permute_pooled_embs_backward_tpu, "TPU")
_ = ops
