#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple, TYPE_CHECKING, Union

import torch
from torch import Tensor
from torch.profiler import record_function
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor
from torchrec.streamable import Multistreamable
from torchrec.types import CacheMixin

if TYPE_CHECKING:
    from torchrec.modules.sorted_index_select import SortedSegPlan

torch.fx.wrap("len")


@torch.fx.wrap
def _maybe_quint4x2_to_int8(
    embedding: torch.Tensor,
) -> torch.Tensor:
    """
    Reinterpret a quint4x2 tensor as packed uint8.

    Why this is needed: quint4x2 is a sub-byte quantized dtype that most tensor
    ops reject -- e.g. torch.split()/torch.cat() and the downstream host-to-device
    copy and dequant kernels cannot operate on a quint4x2 tensor directly.
    Reinterpreting the packed 4-bit payload as uint8 (which all of those ops do
    support) lets the INT4 embedding output flow through the rest of the graph.

    This OSS variant uses int_repr(), a core aten op that is available and
    TorchScript-compatible in every build (it copies the packed bytes). The
    Meta-internal torchrec.fb.modules.utils._maybe_quint4x2_to_int8 is a zero-copy
    variant used on the TGIF inference path.

    NOTE: despite the name, the returned dtype is torch.uint8, not int8. The
    function name is load-bearing -- downstream fx graph passes detect this op
    by name in the traced graph to enable the on-device INT4 dequant dispatch
    shape. Do not rename it without updating those detectors.

    quint4x2 is a tensor of uint8 values in the range [0, 15], interpreted as
    two 4-bit values packed into each byte. The first 4-bit value is in the
    lower 4 bits of the byte, and the second is in the upper 4 bits.
    """
    if embedding.dtype == torch.quint4x2:
        assert embedding.dim() == 2, (
            "_maybe_quint4x2_to_int8 expects a 2-D quint4x2 tensor, "
            f"got a {embedding.dim()}-D tensor"
        )
        return embedding.int_repr().reshape(
            [embedding.shape[0], int((embedding.shape[1] + 1) // 2)]
        )
    return embedding


@dataclass
class SequenceVBEContext(Multistreamable):
    recat: torch.Tensor
    unpadded_lengths: torch.Tensor
    reindexed_lengths: torch.Tensor
    reindexed_length_per_key: List[int]
    reindexed_values: Optional[torch.Tensor] = None

    def record_stream(self, stream: torch.Stream) -> None:
        self.recat.record_stream(stream)
        self.unpadded_lengths.record_stream(stream)
        self.reindexed_lengths.record_stream(stream)
        if self.reindexed_values is not None:
            self.reindexed_values.record_stream(stream)


@torch.fx.wrap
def _fx_to_list(tensor: torch.Tensor) -> List[int]:
    return tensor.long().tolist()


@torch.fx.wrap
def _slice_1d_tensor(tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """
    Slice tensor.
    """
    return tensor[start:end]


@torch.fx.wrap
def _slice_1d_tensor_by_lengths(
    tensor: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    return tensor[: int(lengths.sum().item())]


def extract_module_or_tensor_callable(
    module_or_callable: Union[
        Callable[[], torch.nn.Module],
        torch.nn.Module,
        Callable[[torch.Tensor], torch.Tensor],
    ],
) -> Union[torch.nn.Module, Callable[[torch.Tensor], torch.Tensor]]:
    try:
        # pyrefly: ignore[bad-argument-count]
        module = module_or_callable()
        if isinstance(module, torch.nn.Module):
            return module
        else:
            raise ValueError(
                "Expected callable that takes no input to return "
                "a torch.nn.Module, but got: {}".format(type(module))
            )
    except TypeError as e:
        if "required positional argument" in str(e):
            # pyrefly: ignore[bad-return]
            return module_or_callable
        raise


def get_module_output_dimension(
    module: Union[Callable[[torch.Tensor], torch.Tensor], torch.nn.Module],
    in_features: int,
) -> int:
    input = torch.zeros(1, in_features)
    output = module(input)
    return output.size(-1)


def check_module_output_dimension(
    module: Union[Iterable[torch.nn.Module], torch.nn.Module],
    in_features: int,
    out_features: int,
) -> bool:
    """
    Verify that the out_features of a given module or a list of modules matches the
    specified number. If a list of modules or a ModuleList is given, recursively check
    all the submodules.
    """
    if isinstance(module, list) or isinstance(module, torch.nn.ModuleList):
        return all(
            check_module_output_dimension(submodule, in_features, out_features)
            for submodule in module
        )
    else:
        #  torch.Tensor], torch.nn.Module]` for 1st param but got
        #  `Union[Iterable[torch.nn.Module], torch.nn.Module]`.
        # pyrefly: ignore[bad-argument-type]
        return get_module_output_dimension(module, in_features) == out_features


def init_mlp_weights_xavier_uniform(m: torch.nn.Module) -> None:
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.0)


def construct_modulelist_from_single_module(
    module: torch.nn.Module, sizes: Tuple[int, ...]
) -> torch.nn.Module:
    """
    Given a single module, construct a (nested) ModuleList of size of sizes by making
    copies of the provided module and reinitializing the Linear layers.
    """
    if len(sizes) == 1:
        return torch.nn.ModuleList(
            [
                copy.deepcopy(module).apply(init_mlp_weights_xavier_uniform)
                for _ in range(sizes[0])
            ]
        )
    else:
        # recursively create nested ModuleList
        return torch.nn.ModuleList(
            [
                construct_modulelist_from_single_module(module, sizes[1:])
                for _ in range(sizes[0])
            ]
        )


def convert_list_of_modules_to_modulelist(
    modules: Iterable[torch.nn.Module], sizes: Tuple[int, ...]
) -> torch.nn.Module:
    assert (
        #  `Iterable[torch.nn.Module]`.
        # pyrefly: ignore[bad-argument-type]
        len(modules)
        == sizes[0]
        #  but got `Iterable[Module]`.
        # pyrefly: ignore[bad-argument-type]
    ), f"the counts of modules ({len(modules)}) do not match with the required counts {sizes}"
    if len(sizes) == 1:
        return torch.nn.ModuleList(modules)
    else:
        # recursively create nested list
        return torch.nn.ModuleList(
            #  `Module`.
            # pyrefly: ignore[bad-argument-type]
            convert_list_of_modules_to_modulelist(m, sizes[1:])
            for m in modules
        )


def _permute_tensor_by_segments(
    tensor: torch.Tensor,
    segment_sizes: torch.Tensor,
    recat: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    output_size: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    TODO: remove and import from `jagged_tensor.py` once packaging issue is resolved

    Permutes a tensor by segments according to recat tensor.

    For variable stride tensors we permute across length per key, which reduces the
    number of permute indices and lengthens each sequence.
    `keyed_jagged_index_select_dim1` more efficiently parallelizes work for each permute
    index and sequence across multiple thread blocks.

    NOTE:
        `keyed_jagged_index_select_dim1` is only supported for CUDA.
    """
    if tensor.device.type == "cuda":
        output = torch.ops.fbgemm.keyed_jagged_index_select_dim1(
            values=tensor,
            lengths=segment_sizes,
            offsets=torch.ops.fbgemm.asynchronous_complete_cumsum(segment_sizes),
            indices=recat,
            batch_size=segment_sizes.numel(),
            weights=weights,
            selected_lengths_sum=output_size,
        )
        permuted_tensor = output[0]
        permuted_weights = None if weights is None else output[2]
    else:
        (
            _,
            permuted_tensor,
            permuted_weights,
        ) = torch.ops.fbgemm.permute_1D_sparse_data(
            recat,
            segment_sizes,
            tensor,
            weights,
            output_size,
        )
    return permuted_tensor, permuted_weights


def _vbe_reindex(
    embeddings: torch.Tensor,
    seq_vbe_ctx: SequenceVBEContext,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], Optional[torch.Tensor]]:
    """
    Reindexes embeddings for variable batch size per feature scenarios.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, List[int], torch.Tensor]: the reindexed
            embeddings, lengths, length_per_key, and values
    """
    dim = embeddings.shape[1]
    output_size = sum(seq_vbe_ctx.reindexed_length_per_key) * dim
    reindexed_embeddings, _ = _permute_tensor_by_segments(
        tensor=embeddings.flatten(),
        segment_sizes=seq_vbe_ctx.unpadded_lengths * dim,
        recat=seq_vbe_ctx.recat,
        weights=None,
        output_size=output_size,
    )
    reindexed_embeddings = reindexed_embeddings.view(-1, dim)
    assert len(seq_vbe_ctx.reindexed_lengths.shape) == 2
    return (
        reindexed_embeddings,
        seq_vbe_ctx.reindexed_lengths,
        seq_vbe_ctx.reindexed_length_per_key,
        seq_vbe_ctx.reindexed_values,
    )


class _GatherRowsSaveShape(torch.autograd.Function):
    """``torch.gather`` along dim 0 whose backward keeps only the index and shape.

    aten's gather backward saves the whole source tensor, although its dense
    path only reads the source shape. Forward and backward run the same kernels
    as ``torch.gather`` (``new_zeros`` + ``scatter_add_`` in backward).
    """

    @staticmethod
    # pyrefly: ignore[bad-override]: autograd.Function base uses a *args signature
    def forward(ctx, src: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.src_shape = src.shape
        return torch.gather(src, 0, index)

    @staticmethod
    # pyrefly: ignore[bad-override]: autograd.Function base uses a *args signature
    def backward(ctx, grad: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (index,) = ctx.saved_tensors
        return grad.new_zeros(ctx.src_shape).scatter_add_(0, index, grad), None


def _gather_select_no_save(embeddings: torch.Tensor) -> bool:
    """Env TORCHREC_GATHER_SELECT_NO_SAVE=1 (read per call): the gather select of
    construct_jagged_tensors runs as with ``use_lean_gather_backward``, keeping
    only the index and shape for its backward instead of the whole source. Eager
    training only."""
    return (
        embeddings.requires_grad
        and torch.is_grad_enabled()
        and not torch.jit.is_scripting()
        and not torch.compiler.is_compiling()
        and os.environ.get("TORCHREC_GATHER_SELECT_NO_SAVE", "0") == "1"
    )


def construct_jagged_tensors(  # noqa: C901
    embeddings: torch.Tensor,
    features: KeyedJaggedTensor,
    embedding_names: List[str],
    need_indices: bool = False,
    features_to_permute_indices: Optional[Dict[str, List[int]]] = None,
    original_features: Optional[KeyedJaggedTensor] = None,
    reverse_indices: Optional[torch.Tensor] = None,
    seq_vbe_ctx: Optional[SequenceVBEContext] = None,
    use_gather_select: bool = False,
    use_sorted_select: bool = False,
    use_lean_gather_backward: bool = False,
    sorted_select_direct_rows: bool = False,
    sorted_select_batch_segment_rows: bool = False,
    use_row_direct_sorted_backward: bool = False,
    seg_plan: Optional["SortedSegPlan"] = None,
) -> Dict[str, JaggedTensor]:
    """Construct feature tensors, optionally expanding deduplicated embeddings.

    When both selection flags are enabled, gather handles index counts up to
    twice the input row count; larger expansions use sorted selection.
    ``use_row_direct_sorted_backward`` gives the sorted selection its row-direct
    backward (``sorted_index_select(..., row_direct_backward=True)``), and
    ``seg_plan`` (from ``build_sorted_plan`` on ``reverse_indices``) its index-only
    part; it cannot be combined with ``sorted_select_direct_rows`` or
    ``sorted_select_batch_segment_rows``.
    """
    if use_row_direct_sorted_backward and (
        sorted_select_direct_rows or sorted_select_batch_segment_rows
    ):
        raise ValueError(
            "use_row_direct_sorted_backward cannot be combined with "
            "sorted_select_direct_rows or sorted_select_batch_segment_rows"
        )
    with record_function("## construct_jagged_tensors ##"):
        if original_features is not None:
            features = original_features

        # The per-key splits of the row-direct sorted expansion when it returns
        # them itself (TORCHREC_SORTED_INDEX_SELECT_SPLIT or an armed
        # TORCHREC_DEFERRED_GATHER), else None.
        sorted_split: Optional[Tuple[torch.Tensor, ...]] = None
        if reverse_indices is not None:
            if use_sorted_select and (
                not use_gather_select
                or reverse_indices.numel() > 2 * embeddings.size(0)
            ):
                # sorted segment-reduce backward (fp32, atomic-light): faster and
                # more accurate than index_add on AMD. Forward is the same gather.
                # The EmbeddingCollection config opts into the sorted path.
                from torchrec.modules.sorted_index_select import (
                    maybe_sorted_index_select_split,
                    sorted_index_select,
                )

                if use_row_direct_sorted_backward:
                    if seq_vbe_ctx is None:
                        sorted_split = maybe_sorted_index_select_split(
                            embeddings,
                            reverse_indices,
                            features,
                            seg_plan=seg_plan,
                            names=embedding_names,
                        )
                    if sorted_split is None:
                        embeddings = sorted_index_select(
                            embeddings,
                            reverse_indices,
                            row_direct_backward=True,
                            seg_plan=seg_plan,
                        )
                else:
                    direct_rows = (
                        sorted_select_direct_rows
                        and torch.version.hip is not None
                        and reverse_indices.numel() > 2 * embeddings.size(0)
                    )
                    embeddings = sorted_index_select(
                        embeddings,
                        reverse_indices,
                        direct_rows=direct_rows,
                        atomic_free=direct_rows,
                        batch_segment_rows=sorted_select_batch_segment_rows,
                    )
            elif use_gather_select:
                # gather has better backward performance than index_select in many cases
                expanded_indices = reverse_indices.unsqueeze(1).expand(
                    -1, embeddings.size(-1)
                )
                if use_lean_gather_backward or _gather_select_no_save(embeddings):
                    embeddings = _GatherRowsSaveShape.apply(
                        embeddings, expanded_indices
                    )
                else:
                    embeddings = torch.gather(embeddings, 0, expanded_indices)
            else:
                embeddings = torch.index_select(embeddings, 0, reverse_indices)

        if seq_vbe_ctx is not None:
            embeddings, lengths, length_per_key, values = _vbe_reindex(
                embeddings=embeddings, seq_vbe_ctx=seq_vbe_ctx
            )
        else:
            lengths = features.lengths().view(-1, features.stride())
            length_per_key = features.length_per_key()
            values = features.values()

        lengths_tuple = torch.unbind(lengths, dim=0)
        embeddings_list = (
            torch.split(embeddings, length_per_key, dim=0)
            if sorted_split is None
            else sorted_split
        )
        values_list = (
            list(torch.split(values, length_per_key))
            if need_indices and values is not None
            else None
        )
        ret: Dict[str, JaggedTensor] = {}
        key_indices = defaultdict(list)
        for i, key in enumerate(embedding_names):
            key_indices[key].append(i)
        for key, indices in key_indices.items():
            # combines outputs in correct order for CW sharding
            indices = (
                _permute_indices(indices, features_to_permute_indices[key])
                if features_to_permute_indices and key in features_to_permute_indices
                else indices
            )
            ret[key] = JaggedTensor(
                lengths=lengths_tuple[indices[0]],
                values=(
                    embeddings_list[indices[0]]
                    if len(indices) == 1
                    else torch.cat([embeddings_list[i] for i in indices], dim=1)
                ),
                weights=(
                    values_list[indices[0]]
                    if need_indices and values_list is not None
                    else None
                ),
            )
        return ret


def construct_packed_jagged_tensors(
    embeddings: torch.Tensor,
    features: KeyedJaggedTensor,
    embedding_names: List[str],
    need_indices: bool = False,
    original_features: Optional[KeyedJaggedTensor] = None,
    reverse_indices: Optional[torch.Tensor] = None,
    seq_vbe_ctx: Optional[SequenceVBEContext] = None,
) -> Dict[str, JaggedTensor]:
    with record_function("## construct_packed_jagged_tensors ##"):
        if original_features is not None:
            features = original_features

        # Duplicate names represent column-wise shards. The regular path splits
        # them by logical length before concatenating columns, but those lengths
        # do not define boundaries in the deduplicated embedding buffer.
        if len(set(embedding_names)) != len(embedding_names):
            raise ValueError(
                "Packed JaggedTensor output does not support column-wise sharding"
            )
        if reverse_indices is None:
            raise ValueError("Packed JaggedTensor output requires reverse indices")

        if seq_vbe_ctx is not None:
            lengths = seq_vbe_ctx.reindexed_lengths
            length_per_key = seq_vbe_ctx.reindexed_length_per_key
            values = seq_vbe_ctx.reindexed_values
        else:
            lengths = features.lengths().view(-1, features.stride())
            length_per_key = features.length_per_key()
            values = features.values()

        values_list = (
            list(torch.split(values, length_per_key))
            if need_indices and values is not None
            else None
        )
        packed_values, packed_indices = _packed_values_and_indices(
            embeddings, length_per_key, reverse_indices, seq_vbe_ctx
        )
        lengths_tuple = torch.unbind(lengths, dim=0)
        return {
            name: JaggedTensor.from_packed_values(
                packed_values=packed_values[i],
                reverse_indices=packed_indices[i],
                lengths=lengths_tuple[i],
                weights=values_list[i] if values_list is not None else None,
            )
            for i, name in enumerate(embedding_names)
        }


def _packed_values_and_indices(
    embeddings: torch.Tensor,
    length_per_key: List[int],
    reverse_indices: torch.Tensor,
    seq_vbe_ctx: Optional[SequenceVBEContext],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    if seq_vbe_ctx is not None:
        reverse_indices, _ = _permute_tensor_by_segments(
            tensor=reverse_indices,
            segment_sizes=seq_vbe_ctx.unpadded_lengths,
            recat=seq_vbe_ctx.recat,
            output_size=sum(length_per_key),
        )

    return (
        [embeddings] * len(length_per_key),
        list(torch.split(reverse_indices, length_per_key)),
    )


def construct_jagged_tensors_inference(
    embeddings: torch.Tensor,
    lengths: torch.Tensor,
    values: torch.Tensor,
    embedding_names: List[str],
    need_indices: bool = False,
    features_to_permute_indices: Optional[Dict[str, List[int]]] = None,
    reverse_indices: Optional[torch.Tensor] = None,
    remove_padding: bool = False,
) -> Dict[str, JaggedTensor]:
    with record_function("## construct_jagged_tensors_inference ##"):
        if reverse_indices is not None:
            embeddings = torch.index_select(
                embeddings, 0, reverse_indices.to(torch.int32)
            )
        elif remove_padding:
            embeddings = _slice_1d_tensor_by_lengths(embeddings, lengths)

        ret: Dict[str, JaggedTensor] = {}

        length_per_key: List[int] = _fx_to_list(torch.sum(lengths, dim=1))

        lengths_tuple = torch.unbind(lengths, dim=0)

        embeddings_list = torch.split(embeddings, length_per_key, dim=0)
        values_list = torch.split(values, length_per_key) if need_indices else None

        key_indices = defaultdict(list)
        for i, key in enumerate(embedding_names):
            key_indices[key].append(i)
        for key, indices in key_indices.items():
            # combines outputs in correct order for CW sharding
            indices = (
                _permute_indices(indices, features_to_permute_indices[key])
                if features_to_permute_indices and key in features_to_permute_indices
                else indices
            )
            ret[key] = JaggedTensor(
                lengths=lengths_tuple[indices[0]],
                values=(
                    embeddings_list[indices[0]]
                    if len(indices) == 1
                    else torch.cat([embeddings_list[i] for i in indices], dim=1)
                ),
                # pyrefly: ignore[unsupported-operation]
                weights=values_list[indices[0]] if need_indices else None,
            )
        return ret


def _permute_indices(indices: List[int], permute: List[int]) -> List[int]:
    permuted_indices = [0] * len(indices)
    for i, permuted_index in enumerate(permute):
        permuted_indices[i] = indices[permuted_index]
    return permuted_indices


@torch.fx.wrap
def jagged_index_select_with_empty(
    values: torch.Tensor,
    ids: torch.Tensor,
    offsets: torch.Tensor,
    output_offsets: torch.Tensor,
) -> torch.Tensor:
    if ids.size()[0] == 0:
        return torch.empty(0, device=values.device, dtype=values.dtype)
    output_values = torch.ops.fbgemm.jagged_index_select_2d_forward_v2(
        values.flatten().unsqueeze(-1),
        ids,
        offsets.long(),
        output_offsets.long(),
    )
    return output_values


def deterministic_dedup(ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    To remove race condition in conflict update, remove duplicated IDs. Only the last existence of duplicated ID will be kept.
    Return sorted unique ids and the position of the last existence
    """
    sorted_id_values, sorted_id_indices = ids.sort()
    sorted_unique_ids, sorted_unique_inverses = sorted_id_values.unique_consecutive(
        return_counts=False,
        return_inverse=True,
    )
    last_existence_index = torch.scatter_reduce(
        input=torch.zeros_like(sorted_unique_ids, dtype=torch.int64),
        dim=0,
        index=sorted_unique_inverses,
        src=sorted_id_indices,
        reduce="amax",
    )

    return sorted_unique_ids.view(-1), last_existence_index.flatten()


def reset_module_states_post_sharding(
    module: torch.nn.Module,
) -> None:
    """
    Reset the module states post sharding.
    Involves clearing cached tensors if they exist
    from unsharded version.
    """

    # Clear Cache for TorchRec modules that have cache. Normally would happen in sharding
    # but cached modules might not be part of the TorchRec modules being sharded.
    # For example, necessary for KTRegroupAsDict correctness,
    for submod in module.modules():
        if isinstance(submod, CacheMixin):
            submod.clear_cache()


@torch.fx.wrap
def _get_batching_hinted_output(lengths: Tensor, output: Tensor) -> Tensor:
    # this is a fx rule to help with batching hinting jagged sequence tensor coalescing.
    return output


@torch.fx.wrap
def _fx_trec_get_feature_length(
    features: KeyedJaggedTensor, embedding_names: List[str]
) -> torch.Tensor:
    torch._assert(
        len(embedding_names) == len(features.keys()),
        "embedding output and features mismatch",
    )
    return features.lengths()


@torch.fx.wrap
def _get_unbucketize_tensor_via_length_alignment(
    lengths: torch.Tensor,
    bucketize_length: torch.Tensor,
    bucketize_permute_tensor: torch.Tensor,
    bucket_mapping_tensor: torch.Tensor,
) -> torch.Tensor:
    return bucketize_permute_tensor


def make_hash_zch_buckets_non_persistent(module: torch.nn.Module) -> int:
    """
    Mark the bucket-count buffer non-persistent on every
    ``HashZchManagedCollisionModule`` reachable from ``module``.

    The bucket-count buffer (``_hash_zch_bucket``) is derived deterministically
    from config at construction time, so excluding it from ``state_dict`` is
    safe. This is useful for warm-loading checkpoints that were saved before the
    buffer existed, which would otherwise fail on the missing key.

    Args:
        module: root module to walk (e.g. a sharded model parallel wrapper).

    Returns:
        The number of modules whose bucket buffer was made non-persistent.
    """
    # Name registered via HashZchManagedCollisionModule.BUCKET_BUFFER; referenced
    # by literal here to avoid importing the module (and a potential import cycle).
    bucket_buffer = "_hash_zch_bucket"
    count = 0
    for submodule in module.modules():
        if (
            bucket_buffer in submodule._buffers
            and bucket_buffer not in submodule._non_persistent_buffers_set
        ):
            submodule._non_persistent_buffers_set.add(bucket_buffer)
            count += 1
    return count
