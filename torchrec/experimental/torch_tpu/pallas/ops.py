#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch


def _validate_vbe_metadata_shapes(
    B_shape: Sequence[int],
    B_rank_shape: Sequence[int],
    output_shape: Sequence[int],
) -> None:
    assert len(B_shape) == 1, "B_offsets must be 1D"
    assert len(B_rank_shape) == 2, "B_offsets_rank_per_feature must be 2D"
    assert len(output_shape) == 1, "output_offsets_feature_rank must be 1D"
    num_features = B_shape[0] - 1
    num_ranks = B_rank_shape[1] - 1
    assert num_features > 0, "VBE requires at least one feature"
    assert num_ranks > 0, "VBE requires at least one rank"
    assert B_rank_shape[0] == num_features, "VBE feature counts must match"
    assert (
        output_shape[0] == num_ranks * num_features + 1
    ), "VBE output offsets must have num_ranks * num_features + 1 entries"


def generate_vbe_row_output_offsets(
    B_offsets: torch.Tensor | None,
    B_offsets_rank_per_feature: torch.Tensor | None,
    output_offsets_feature_rank: torch.Tensor | None,
    num_bags: int,
    emb_dim: int,
    max_B_feature_rank: int | None = None,
) -> torch.Tensor | None:
    """Generate element offsets once for forward, backward and MEAN pooling."""
    if B_offsets is None:
        assert (
            B_offsets_rank_per_feature is None and output_offsets_feature_rank is None
        ), "VBE metadata must be all None or all provided"
        return None
    assert (
        B_offsets_rank_per_feature is not None
    ), "B_offsets_rank_per_feature is required for VBE"
    assert (
        output_offsets_feature_rank is not None
    ), "output_offsets_feature_rank is required for VBE"
    _validate_vbe_metadata_shapes(
        B_offsets.shape,
        B_offsets_rank_per_feature.shape,
        output_offsets_feature_rank.shape,
    )
    return torch.ops.torchrec.generate_vbe_row_output_offsets(
        B_offsets,
        B_offsets_rank_per_feature,
        output_offsets_feature_rank,
        num_bags,
        emb_dim,
        num_bags if max_B_feature_rank is None else max_B_feature_rank,
    )


lib: torch.library.Library = torch.library.Library("torchrec", "FRAGMENT")

lib.define(
    "generate_vbe_row_output_offsets("
    "Tensor B_offsets, Tensor B_offsets_rank_per_feature, "
    "Tensor output_offsets_feature_rank, int num_bags, int emb_dim, "
    "int max_B_feature_rank) -> Tensor"
)
lib.define(
    "build_vbe_row_offsets(int cap_bags, Tensor b_offsets, Tensor deltas) -> Tensor"
)

lib.define("embedding_lookup(Tensor indices, Tensor weights, int emb_dim) -> Tensor")
lib.define(
    "embedding_lookup_backward("
    "Tensor grad_out, Tensor indices, int num_rows, int emb_dim) -> Tensor"
)
lib.define("embedding_pooled_lookup(Tensor idx, Tensor table, int pool) -> Tensor")
lib.define(
    "embedding_pooled_lookup_backward("
    "Tensor grad_out, Tensor idx, int pool, int num_rows, int emb_dim) -> Tensor"
)
lib.define(
    "embedding_pooled_lookup_offset("
    "Tensor indices, Tensor offsets, Tensor weights, int emb_dim) -> Tensor"
)
lib.define(
    "embedding_pooled_lookup_offset_backward("
    "Tensor grad_out, Tensor indices, Tensor offsets, "
    "int num_rows, int emb_dim) -> Tensor"
)
lib.define(
    "embedding_pooled_batched_lookup_offset("
    "Tensor indices, Tensor offsets, Tensor weights, Tensor row_offsets, "
    "int emb_dim, Tensor? row_output_offsets=None) -> Tensor"
)
lib.define(
    "embedding_pooled_batched_lookup_offset_backward("
    "Tensor grad_out, Tensor indices, Tensor offsets, Tensor row_offsets, "
    "int num_rows, int emb_dim, bool flat_weights=False, "
    "Tensor? row_output_offsets=None) -> Tensor"
)
lib.define(
    "embedding_pooled_batched_lookup_offset_fused_adagrad("
    "Tensor indices, Tensor offsets, Tensor weights, Tensor row_offsets, "
    "Tensor momentum, float lr, float eps, int emb_dim, "
    "Tensor? row_output_offsets=None) -> Tensor"
)
lib.define(
    "embedding_pooled_batched_lookup_offset_adagrad_update("
    "Tensor grad_out, Tensor indices, Tensor offsets, Tensor row_offsets, "
    "Tensor(a!) weights, Tensor(b!) momentum, float lr, float eps, "
    "Tensor? row_output_offsets=None) -> ()"
)
lib.define(
    "permute_pooled_embs("
    "Tensor pooled_embs, Tensor offset_dim_list, Tensor permute_list"
    ") -> Tensor"
)
lib.define(
    "permute_pooled_embs_backward("
    "Tensor grad_out, Tensor offset_dim_list, Tensor permute_list"
    ") -> Tensor"
)


################
# META KERNELS #
################
@torch.library.register_fake("torchrec::generate_vbe_row_output_offsets")
def _generate_vbe_row_output_offsets_meta(
    B_offsets,
    B_offsets_rank_per_feature,
    output_offsets_feature_rank,
    num_bags,
    emb_dim,
    max_B_feature_rank,
):
    return output_offsets_feature_rank.new_empty((num_bags,))


@torch.library.register_fake("torchrec::embedding_lookup")
def _embedding_lookup_meta(indices, weights, emb_dim):
    return weights.new_empty((indices.numel(), emb_dim))


@torch.library.register_fake("torchrec::embedding_lookup_backward")
def _embedding_lookup_backward_meta(grad_out, indices, num_rows, emb_dim):
    return grad_out.new_empty((num_rows, emb_dim))


@torch.library.register_fake("torchrec::embedding_pooled_lookup")
def _embedding_pooled_lookup_meta(
    idx: torch.Tensor, table: torch.Tensor, pool: int
) -> torch.Tensor:
    return table.new_empty((idx.numel() // pool, table.shape[1]))


@torch.library.register_fake("torchrec::embedding_pooled_lookup_backward")
def _embedding_pooled_lookup_backward_meta(
    grad_out: torch.Tensor,
    idx: torch.Tensor,
    pool: int,
    num_rows: int,
    emb_dim: int,
) -> torch.Tensor:
    return grad_out.new_empty((num_rows, emb_dim))


@torch.library.register_fake("torchrec::embedding_pooled_lookup_offset")
def _embedding_pooled_lookup_offset_meta(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weights: torch.Tensor,
    emb_dim: int,
) -> torch.Tensor:
    return weights.new_empty((offsets.numel() - 1, emb_dim))


@torch.library.register_fake("torchrec::embedding_pooled_batched_lookup_offset")
def _embedding_pooled_batched_lookup_offset_meta(
    indices,
    offsets,
    weights,
    row_offsets,
    emb_dim,
    row_output_offsets=None,
):
    return weights.new_empty((offsets.numel() - 1, emb_dim))


@torch.library.register_fake("torchrec::embedding_pooled_lookup_offset_backward")
def _embedding_pooled_lookup_offset_backward_meta(
    grad_out, indices, offsets, num_rows, emb_dim
):
    return grad_out.new_empty((num_rows, emb_dim))


@torch.library.register_fake(
    "torchrec::embedding_pooled_batched_lookup_offset_backward"
)
def _embedding_pooled_batched_lookup_offset_backward_meta(
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    row_offsets: torch.Tensor,
    num_rows: int,
    emb_dim: int,
    flat_weights: bool = False,
    row_output_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    shape = (num_rows * emb_dim,) if flat_weights else (num_rows, emb_dim)
    return grad_out.new_empty(shape)


@torch.library.register_fake(
    "torchrec::embedding_pooled_batched_lookup_offset_fused_adagrad"
)
def _embedding_pooled_batched_lookup_offset_fused_adagrad_meta(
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
    return weights.new_empty((offsets.numel() - 1, emb_dim))


@torch.library.register_fake(
    "torchrec::embedding_pooled_batched_lookup_offset_adagrad_update"
)
def _embedding_pooled_batched_lookup_offset_adagrad_update_meta(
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
    return None  # In-place update


@torch.library.register_fake("torchrec::permute_pooled_embs")
def _permute_pooled_fake(pooled_embs, offset_dim_list, permute_list):
    return pooled_embs.new_empty(pooled_embs.shape)


@torch.library.register_fake("torchrec::permute_pooled_embs_backward")
def _permute_pooled_backward_fake(grad_out, offset_dim_list, permute_list):
    return grad_out.new_empty(grad_out.shape)


###############
# CPU KERNELS #
###############
def generate_vbe_row_output_offsets_cpu(
    B_offsets,
    B_offsets_rank_per_feature,
    output_offsets_feature_rank,
    num_bags,
    emb_dim,
    max_B_feature_rank,
):
    num_features = B_offsets.shape[0] - 1
    num_ranks = B_offsets_rank_per_feature.shape[1] - 1
    chunk_counts = torch.diff(B_offsets_rank_per_feature, dim=1).flatten()
    # Global bag boundaries are indexed by feature and rank, with shape [F, W + 1].
    # e.g. F=2, W=2, [[0, 2, 5], [5, 6, 8]]: f0/rank0 uses [0, 2).
    chunk_starts = (B_offsets[:-1, None] + B_offsets_rank_per_feature[:, :-1]).to(
        output_offsets_feature_rank.dtype
    )
    # Output metadata is indexed in rank-major order.
    output_starts = (
        output_offsets_feature_rank[:-1]
        .reshape(num_ranks, num_features)
        .transpose(0, 1)
    )
    # Bag index within its feature/rank chunk is bag_id - chunk_start.
    chunk_bias = output_starts - chunk_starts * emb_dim
    bag_bias = torch.repeat_interleave(
        chunk_bias.flatten(),
        chunk_counts,
        output_size=num_bags,
    )
    bag_ids = torch.arange(
        num_bags,
        dtype=output_offsets_feature_rank.dtype,
        device=B_offsets.device,
    )
    return bag_ids * emb_dim + bag_bias


lib.impl("generate_vbe_row_output_offsets", generate_vbe_row_output_offsets_cpu, "CPU")


def embedding_lookup_cpu(
    indices: torch.Tensor, weights: torch.Tensor, emb_dim: int
) -> torch.Tensor:
    _ = emb_dim
    return weights[indices.long()]


def embedding_lookup_backward_cpu(
    grad_out: torch.Tensor, indices: torch.Tensor, num_rows: int, emb_dim: int
) -> torch.Tensor:
    return grad_out.new_zeros((num_rows, emb_dim)).index_add_(
        0, indices.long(), grad_out
    )


def embedding_pooled_lookup_cpu(
    idx: torch.Tensor, table: torch.Tensor, pool: int
) -> torch.Tensor:
    return table[idx.long()].reshape(-1, pool, table.shape[1]).sum(dim=1)


def embedding_pooled_lookup_backward_cpu(
    grad_out: torch.Tensor,
    idx: torch.Tensor,
    pool: int,
    num_rows: int,
    emb_dim: int,
) -> torch.Tensor:
    return grad_out.new_zeros((num_rows, emb_dim)).index_add_(
        0,
        idx.long(),
        grad_out.repeat_interleave(pool, dim=0),
    )


def _bag_indices(offsets: torch.Tensor) -> torch.Tensor:
    lengths = offsets[1:] - offsets[:-1]
    return torch.repeat_interleave(
        torch.arange(offsets.numel() - 1, device=offsets.device),
        lengths.long(),
    )


def embedding_pooled_lookup_offset_cpu(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weights: torch.Tensor,
    emb_dim: int,
) -> torch.Tensor:
    bag_indices = _bag_indices(offsets)
    return weights.new_zeros((offsets.numel() - 1, emb_dim)).index_add_(
        0,
        bag_indices,
        weights[indices.long()],
    )


def embedding_pooled_lookup_offset_backward_cpu(
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    emb_dim: int,
) -> torch.Tensor:
    return grad_out.new_zeros((num_rows, emb_dim)).index_add_(
        0,
        indices.long(),
        grad_out[_bag_indices(offsets)],
    )


def embedding_pooled_batched_lookup_offset_cpu(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weights: torch.Tensor,
    row_offsets: torch.Tensor,
    emb_dim: int,
    row_output_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    if row_output_offsets is not None:
        raise NotImplementedError("VBE output layout requires the Pallas backend")
    bag_indices = _bag_indices(offsets)
    active_indices = indices[: bag_indices.numel()]
    weight_indices = active_indices.long() + row_offsets[bag_indices].long()
    if weights.ndim == 1:
        columns = torch.arange(emb_dim, device=weights.device)
        gathered = weights[weight_indices[:, None] * emb_dim + columns]
    else:
        gathered = weights[weight_indices]
    return weights.new_zeros((offsets.numel() - 1, emb_dim)).index_add_(
        0,
        bag_indices,
        gathered,
    )


def embedding_pooled_batched_lookup_offset_backward_cpu(
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    row_offsets: torch.Tensor,
    num_rows: int,
    emb_dim: int,
    flat_weights: bool = False,
    row_output_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    bag_indices = _bag_indices(offsets)
    gradient_rows = bag_indices
    if row_output_offsets is not None:
        gradient_rows = (row_output_offsets[bag_indices] // emb_dim).long()
    active_indices = indices[: bag_indices.numel()]
    weight_indices = active_indices.long() + row_offsets[bag_indices].long()
    if flat_weights:
        columns = torch.arange(emb_dim, device=grad_out.device)
        linear_indices = weight_indices[:, None] * emb_dim + columns
        return grad_out.new_zeros((num_rows * emb_dim,)).index_put_(
            (linear_indices,), grad_out[gradient_rows], accumulate=True
        )
    return grad_out.new_zeros((num_rows, emb_dim)).index_add_(
        0,
        weight_indices,
        grad_out[gradient_rows],
    )


def embedding_pooled_batched_lookup_offset_fused_adagrad_cpu(
    indices: torch.Tensor,
    offsets: torch.Tensor,
    weights: torch.Tensor,
    row_offsets: torch.Tensor,
    momentum: torch.Tensor,
    lr: float,
    eps: float,
    emb_dim: int,
    row_output_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    return embedding_pooled_batched_lookup_offset_cpu(
        indices,
        offsets,
        weights,
        row_offsets,
        emb_dim,
        row_output_offsets=row_output_offsets,
    )


def embedding_pooled_batched_lookup_offset_adagrad_update_cpu(
    grad_out: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    row_offsets: torch.Tensor,
    weights: torch.Tensor,
    momentum: torch.Tensor,
    lr: float,
    eps: float,
    row_output_offsets: torch.Tensor | None = None,
) -> None:
    bag_indices = _bag_indices(offsets)
    gradient_rows = bag_indices
    if row_output_offsets is not None:
        gradient_rows = (row_output_offsets[bag_indices] // grad_out.shape[1]).long()
    rows = indices[: bag_indices.numel()].long() + row_offsets[bag_indices].long()
    unique_rows, inverse = torch.unique(rows, return_inverse=True)
    grad_per_row = grad_out.new_zeros((unique_rows.numel(), grad_out.shape[1]))
    grad_per_row.index_add_(0, inverse, grad_out[gradient_rows])
    updated_momentum = momentum[unique_rows] + grad_per_row.square().mean(dim=1)
    if weights.ndim == 1:
        columns = torch.arange(grad_out.shape[1], device=weights.device)
        linear_indices = unique_rows[:, None] * grad_out.shape[1] + columns
        weights[linear_indices] -= (
            lr * grad_per_row / (updated_momentum.sqrt().unsqueeze(1) + eps)
        )
    else:
        weights.index_copy_(
            0,
            unique_rows,
            weights[unique_rows]
            - lr * grad_per_row / (updated_momentum.sqrt().unsqueeze(1) + eps),
        )
    momentum.index_copy_(0, unique_rows, updated_momentum)


def _permute_col_indices(
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
    output_size: int,
) -> torch.Tensor:
    input_dims = offset_dim_list[1:] - offset_dim_list[:-1]
    output_offsets = torch.cat(
        [
            offset_dim_list.new_zeros(1),
            input_dims[permute_list.long()].cumsum(dim=0),
        ]
    )
    output_columns = torch.arange(
        output_size,
        dtype=offset_dim_list.dtype,
        device=offset_dim_list.device,
    )
    output_blocks = torch.searchsorted(output_offsets[1:], output_columns, right=True)
    return (
        offset_dim_list[permute_list.long()[output_blocks]]
        + output_columns
        - output_offsets[output_blocks]
    )


def permute_pooled_embs_cpu(
    pooled_embs: torch.Tensor,
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
) -> torch.Tensor:
    col_indices = _permute_col_indices(
        offset_dim_list, permute_list, pooled_embs.shape[1]
    )
    return pooled_embs.index_select(1, col_indices.long())


def permute_pooled_embs_backward_cpu(
    grad_out: torch.Tensor,
    offset_dim_list: torch.Tensor,
    permute_list: torch.Tensor,
) -> torch.Tensor:
    col_indices = _permute_col_indices(offset_dim_list, permute_list, grad_out.shape[1])
    return grad_out.new_zeros(grad_out.shape).index_add_(
        1, col_indices.long(), grad_out
    )


def build_vbe_row_offsets_cpu(
    cap_bags: int, b_offsets: torch.Tensor, deltas: torch.Tensor
) -> torch.Tensor:
    buf = deltas.new_zeros((cap_bags + 1,), dtype=torch.int32)
    buf.index_add_(0, b_offsets.long(), deltas.to(torch.int32))
    return buf[:-1].cumsum(0, dtype=torch.int32)


def build_vbe_row_offsets_meta(
    cap_bags: int, b_offsets: torch.Tensor, deltas: torch.Tensor
) -> torch.Tensor:
    return torch.empty((cap_bags,), dtype=torch.int32, device=b_offsets.device)


lib.impl("build_vbe_row_offsets", build_vbe_row_offsets_cpu, "CPU")
lib.impl("build_vbe_row_offsets", build_vbe_row_offsets_meta, "Meta")
lib.impl("embedding_pooled_lookup", embedding_pooled_lookup_cpu, "CPU")
lib.impl(
    "embedding_pooled_lookup_backward", embedding_pooled_lookup_backward_cpu, "CPU"
)
lib.impl("embedding_pooled_lookup_offset", embedding_pooled_lookup_offset_cpu, "CPU")
lib.impl(
    "embedding_pooled_lookup_offset_backward",
    embedding_pooled_lookup_offset_backward_cpu,
    "CPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset",
    embedding_pooled_batched_lookup_offset_cpu,
    "CPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_backward",
    embedding_pooled_batched_lookup_offset_backward_cpu,
    "CPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_fused_adagrad",
    embedding_pooled_batched_lookup_offset_fused_adagrad_cpu,
    "CPU",
)
lib.impl(
    "embedding_pooled_batched_lookup_offset_adagrad_update",
    embedding_pooled_batched_lookup_offset_adagrad_update_cpu,
    "CPU",
)
lib.impl("embedding_lookup", embedding_lookup_cpu, "CPU")
lib.impl("embedding_lookup_backward", embedding_lookup_backward_cpu, "CPU")
lib.impl("permute_pooled_embs", permute_pooled_embs_cpu, "CPU")
lib.impl("permute_pooled_embs_backward", permute_pooled_embs_backward_cpu, "CPU")


################
## BWD KERNELS #
################
def _setup_context(ctx, inputs, output) -> None:
    _ = output
    indices, weights, emb_dim = inputs
    ctx.save_for_backward(indices)
    ctx.num_rows = weights.shape[0]
    ctx.emb_dim = emb_dim


def _backward(ctx, grad_out: torch.Tensor):
    (indices,) = ctx.saved_tensors
    grad_weights = torch.ops.torchrec.embedding_lookup_backward(
        grad_out.contiguous(), indices, ctx.num_rows, ctx.emb_dim
    )
    return None, grad_weights, None


def _setup_pooled_context(ctx, inputs, output) -> None:
    _ = output
    idx, table, pool = inputs
    ctx.save_for_backward(idx)
    ctx.pool = pool
    ctx.num_rows = table.shape[0]
    ctx.emb_dim = table.shape[1]


def _pooled_backward(ctx, grad_out: torch.Tensor):
    (idx,) = ctx.saved_tensors
    grad_table = torch.ops.torchrec.embedding_pooled_lookup_backward(
        grad_out.contiguous(), idx, ctx.pool, ctx.num_rows, ctx.emb_dim
    )
    return None, grad_table, None


def _setup_pooled_offset_context(ctx, inputs, output) -> None:
    _ = output
    indices, offsets, weights, emb_dim = inputs
    ctx.save_for_backward(indices, offsets)
    ctx.num_rows = weights.shape[0]
    ctx.emb_dim = emb_dim


def _pooled_offset_backward(ctx, grad_out: torch.Tensor):
    indices, offsets = ctx.saved_tensors
    grad_weights = torch.ops.torchrec.embedding_pooled_lookup_offset_backward(
        grad_out.contiguous(), indices, offsets, ctx.num_rows, ctx.emb_dim
    )
    return None, None, grad_weights, None


def _setup_pooled_batched_offset_context(ctx, inputs, output) -> None:
    _ = output
    indices, offsets, weights, row_offsets, emb_dim, row_output_offsets = inputs
    ctx.num_inputs = len(inputs)
    ctx.save_for_backward(indices, offsets, row_offsets, row_output_offsets)
    ctx.num_rows = weights.numel() // emb_dim
    ctx.emb_dim = emb_dim
    ctx.flat_weights = weights.ndim == 1


def _pooled_batched_offset_backward(ctx, grad_out: torch.Tensor):
    indices, offsets, row_offsets, row_output_offsets = ctx.saved_tensors
    grad_weights = torch.ops.torchrec.embedding_pooled_batched_lookup_offset_backward(
        grad_out.contiguous(),
        indices,
        offsets,
        row_offsets,
        ctx.num_rows,
        ctx.emb_dim,
        ctx.flat_weights,
        row_output_offsets=row_output_offsets,
    )
    return (None, None, grad_weights) + (None,) * (ctx.num_inputs - 3)


def _setup_fused_adagrad_context(ctx, inputs, output) -> None:
    _ = output
    (
        indices,
        offsets,
        weights,
        row_offsets,
        momentum,
        lr,
        eps,
        emb_dim,
        row_output_offsets,
    ) = inputs
    ctx.num_inputs = len(inputs)
    ctx.save_for_backward(
        indices, offsets, row_offsets, weights, momentum, row_output_offsets
    )
    ctx.lr = lr
    ctx.eps = eps


def _fused_adagrad_backward(ctx, grad_out: torch.Tensor):
    indices, offsets, row_offsets, weights, momentum, row_output_offsets = (
        ctx.saved_tensors
    )
    with torch.no_grad():
        torch.ops.torchrec.embedding_pooled_batched_lookup_offset_adagrad_update(
            grad_out.contiguous(),
            indices,
            offsets,
            row_offsets,
            weights,
            momentum,
            ctx.lr,
            ctx.eps,
            row_output_offsets=row_output_offsets,
        )
    return (None,) * ctx.num_inputs


def _permute_setup_context(ctx, inputs, output) -> None:
    _ = output
    _, offset_dim_list, permute_list = inputs
    ctx.save_for_backward(offset_dim_list, permute_list)


def _permute_backward(ctx, grad_out: torch.Tensor):
    offset_dim_list, permute_list = ctx.saved_tensors
    grad_input = torch.ops.torchrec.permute_pooled_embs_backward(
        grad_out.contiguous(),
        offset_dim_list,
        permute_list,
    )
    return grad_input, None, None


torch.library.register_autograd(
    "torchrec::embedding_lookup", _backward, setup_context=_setup_context
)
torch.library.register_autograd(
    "torchrec::embedding_pooled_lookup",
    _pooled_backward,
    setup_context=_setup_pooled_context,
)
torch.library.register_autograd(
    "torchrec::embedding_pooled_lookup_offset",
    _pooled_offset_backward,
    setup_context=_setup_pooled_offset_context,
)
torch.library.register_autograd(
    "torchrec::embedding_pooled_batched_lookup_offset",
    _pooled_batched_offset_backward,
    setup_context=_setup_pooled_batched_offset_context,
)
torch.library.register_autograd(
    "torchrec::embedding_pooled_batched_lookup_offset_fused_adagrad",
    _fused_adagrad_backward,
    setup_context=_setup_fused_adagrad_context,
)
torch.library.register_autograd(
    "torchrec::permute_pooled_embs",
    _permute_backward,
    setup_context=_permute_setup_context,
)
