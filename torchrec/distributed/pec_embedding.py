#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


# NOTE: Do NOT add `from __future__ import annotations` here.
# This module is loaded inside a torch.package at model-publish time. Combining
# PEP 563 (string annotations) with @dataclass on Python 3.12 hits
# https://github.com/python/cpython/issues/115258 — `dataclass._is_type` does
# `sys.modules.get(cls.__module__).__dict__`, which returns None for
# torch.package-synthetic module names ("<torch_package_N>.…") and crashes with
# AttributeError. Keeping annotations as runtime objects avoids that path.
# For the same reason, do not use string forward references in dataclass fields.

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, Dict, Iterator, List, Sequence, Tuple, Type

import torch
import torch.nn as nn
from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
    EmbeddingCollectionSharder,
    ShardedEmbeddingCollection,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingSharder,
    KJTList,
    ShardedEmbeddingModule,
)
from torchrec.distributed.pec_collision_handlers import (
    create_overlap_handler,
    MaskDistAwaitable,
    OverlapHandler,
    OverlapMasks,
    OverlapSplits,
    split_kjt_by_values_mask,
)
from torchrec.distributed.pec_comm_ops import (
    PECAll2AllSeqInfo,
    PECAll2AllSeqWait,
    PECGradUpdateAwaitable,
)
from torchrec.distributed.sharding.sequence_sharding import SequenceShardingContext
from torchrec.distributed.types import (
    Awaitable,
    CommOp,
    LazyAwaitable,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardingEnv,
    ShardingType,
)
from torchrec.modules.pec_embedding_modules import PECEmbeddingCollection
from torchrec.modules.utils import construct_jagged_tensors
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor


def _prepare_grad_recat(
    features: KeyedJaggedTensor,
    sharding_ctx: SequenceShardingContext,
    embedding_dim: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Returns the gradient permutation and rank-ordered partition lengths.

    Both tensors are None when the rank has no local features. An empty
    OL/NOL partition keeps its feature/batch slots and has zero lengths.
    """
    grad_recat = sharding_ctx.sparse_features_recat
    if grad_recat is None:
        return None, None

    # The recat is shared with ordinary EC. Only the lengths change
    # when the previous batch is split into OL and NOL partitions.
    lengths = features.lengths() * embedding_dim
    batch_sizes = sharding_ctx.batch_size_per_rank
    if not batch_sizes or len(set(batch_sizes)) == 1:
        lengths = lengths.view(grad_recat.numel(), -1)

    forward_recat = torch.ops.fbgemm.invert_permute(grad_recat)
    grad_recat_lengths = lengths.index_select(0, forward_recat.long())
    return grad_recat, grad_recat_lengths


def _mask_dist(
    handler: OverlapHandler,
    features: KeyedJaggedTensor | None,
    sharding_ctx: SequenceShardingContext | None,
    prev_features: KeyedJaggedTensor | None,
    prev_sharding_ctx: SequenceShardingContext | None,
    masks: OverlapMasks,
) -> Tuple[MaskDistAwaitable | None, MaskDistAwaitable | None]:
    """Starts forward and backward mask AllToAlls for one sharding type.

    Kicks off both AllToAlls (non-blocking) before any local work, so
    they overlap with the subsequent _split_kjt computation. Returns
    None for a direction whose mask is None (first/last batch).

    Args:
        handler: sharding-specific overlap handler.
        features: current batch features after input_dist. None for last batch.
        sharding_ctx: current batch sharding context. None for last batch.
        prev_features: previous batch features after input_dist. None for first batch.
        prev_sharding_ctx: previous batch sharding context. None for first batch.
        masks: overlap masks from detect_overlap.

    Returns:
        (forward_mask_awaitable, backward_mask_awaitable). Either may be None.
    """
    fwd_aw = None
    if masks.forward_overlap_mask is not None:
        assert features is not None and sharding_ctx is not None
        fwd_aw = handler.mask_dist(
            features,
            sharding_ctx,
            masks.forward_overlap_mask,
        )

    bwd_aw = None
    if masks.backward_overlap_mask is not None:
        assert prev_features is not None and prev_sharding_ctx is not None
        bwd_aw = handler.mask_dist(
            prev_features,
            prev_sharding_ctx,
            masks.backward_overlap_mask,
        )

    return fwd_aw, bwd_aw


def _split_kjt(
    features: KeyedJaggedTensor | None,
    prev_features: KeyedJaggedTensor | None,
    masks: OverlapMasks,
) -> Tuple[
    KeyedJaggedTensor | None,
    KeyedJaggedTensor | None,
    KeyedJaggedTensor | None,
    KeyedJaggedTensor | None,
]:
    """Splits current and prev features into OL/NOL partitions for one group.

    Args:
        features: current batch features. None for last batch.
        prev_features: previous batch features. None for first batch.
        masks: overlap masks from detect_overlap.

    Returns:
        (ol_kjt, nol_kjt, bwd_ol_kjt, bwd_nol_kjt). Any pair may be
        (None, None) if the corresponding mask is None.
    """
    ol_kjt, nol_kjt = None, None
    if masks.forward_overlap_mask is not None:
        assert features is not None
        ol_kjt, nol_kjt = split_kjt_by_values_mask(
            features,
            masks.forward_overlap_mask,
        )

    bwd_ol_kjt, bwd_nol_kjt = None, None
    if masks.backward_overlap_mask is not None:
        assert prev_features is not None
        bwd_ol_kjt, bwd_nol_kjt = split_kjt_by_values_mask(
            prev_features,
            masks.backward_overlap_mask,
        )

    return ol_kjt, nol_kjt, bwd_ol_kjt, bwd_nol_kjt


@dataclass
class ForwardPartitionContext:
    """Forward partition result for one sharding type.

    Attributes:
        splits: per-rank OL/NOL split sizes for the embedding AllToAll.
        permute: permutation tensor that merges [ol, nol] embeddings
            back to the original (pre-split) order.
        ol_features: overlapped partition KJT (values present in prev batch).
        nol_features: nonoverlapped partition KJT (values not in prev batch).
    """

    splits: OverlapSplits
    permute: torch.Tensor
    ol_features: KeyedJaggedTensor
    nol_features: KeyedJaggedTensor


@dataclass
class BackwardPartitionContext:
    """Backward partition result for one sharding type.

    Contains the previous batch's features re-split by overlap with the
    current batch for gradient re-routing during backward. Installed on
    PECAll2AllSeqInfo before loss.backward().

    Attributes:
        splits: per-rank OL/NOL split sizes for gradient AllToAll.
        ol_permute: indices into the gradient tensor for OL values,
            pre-composed with recat for rank-major AllToAll alignment.
        nol_permute: indices into the gradient tensor for NOL values,
            pre-composed with recat for rank-major AllToAll alignment.
        ol_features: overlapped partition KJT of the previous batch.
        nol_features: nonoverlapped partition KJT of the previous batch.
            Empty (zero values) when backward mask is all-True (last batch).
    """

    splits: OverlapSplits
    ol_permute: torch.Tensor
    nol_permute: torch.Tensor
    ol_features: KeyedJaggedTensor
    nol_features: KeyedJaggedTensor


class ForwardOverlapDistAwaitable(LazyAwaitable[ForwardPartitionContext]):
    """Resolves a forward mask AllToAll into a partition context."""

    def __init__(
        self,
        handler: OverlapHandler,
        ol_features: KeyedJaggedTensor,
        nol_features: KeyedJaggedTensor,
        mask_dist: MaskDistAwaitable,
        sharding_ctx: SequenceShardingContext,
    ) -> None:
        super().__init__()
        self._handler = handler
        self._ol_features = ol_features
        self._nol_features = nol_features
        self._mask_dist = mask_dist
        self._sharding_ctx = sharding_ctx

    def _wait_impl(self) -> ForwardPartitionContext:
        post_dist_mask, pre_dist_mask = self._mask_dist.wait()
        return ForwardPartitionContext(
            ol_features=self._ol_features,
            nol_features=self._nol_features,
            splits=self._handler.compute_splits(
                post_dist_mask,
                pre_dist_mask,
                self._sharding_ctx,
            ),
            permute=self._handler.compute_forward_permute(
                post_dist_mask,
                self._sharding_ctx,
            ),
        )


class BackwardOverlapDistAwaitable(LazyAwaitable[BackwardPartitionContext]):
    """Resolves a backward mask AllToAll into a partition context."""

    def __init__(
        self,
        handler: OverlapHandler,
        ol_features: KeyedJaggedTensor,
        nol_features: KeyedJaggedTensor,
        mask_dist: MaskDistAwaitable,
        sharding_ctx: SequenceShardingContext,
    ) -> None:
        super().__init__()
        self._handler = handler
        self._ol_features = ol_features
        self._nol_features = nol_features
        self._mask_dist = mask_dist
        self._sharding_ctx = sharding_ctx

    def _wait_impl(self) -> BackwardPartitionContext:
        post_dist_mask, pre_dist_mask = self._mask_dist.wait()
        ol_permute, nol_permute = self._handler.compute_backward_permutes(
            post_dist_mask,
            self._sharding_ctx,
        )
        return BackwardPartitionContext(
            splits=self._handler.compute_splits(
                post_dist_mask,
                pre_dist_mask,
                self._sharding_ctx,
            ),
            ol_permute=ol_permute,
            nol_permute=nol_permute,
            ol_features=self._ol_features,
            nol_features=self._nol_features,
        )


@dataclass
class PECEmbeddingCollectionContext(EmbeddingCollectionContext):
    """Per-batch context for ShardedPECEmbeddingCollection.

    Extends EmbeddingCollectionContext with PEC-specific state. Passed
    to all pipeline stages for a single batch.

    Attributes:
        remapped_kjt_values: Cached remapped values per sharding type,
            set by overlap_dist. Used by the next batch's overlap_dist
            to detect overlap without re-remapping.
        autograd_ctx_per_sharding: PECAll2AllSeqInfo per sharding type,
            created by merge_partitioned_embeddings. Backward fields are
            populated by set_backward_partition_contexts and read by
            PECAll2AllSeqWait during loss.backward().
        learning_rates: Fused optimizer rates captured in this batch's forward,
            used by both backward partitions across optimizer steps.
    """

    remapped_kjt_values: List[torch.Tensor] | None = None
    autograd_ctx_per_sharding: List[PECAll2AllSeqInfo] | None = None
    # Both backward partitions use this batch's rates, even when NOL is
    # applied after the next batch's optimizer.zero_grad().
    learning_rates: list[float] | None = None


def set_backward_partition_contexts(
    ctx: PECEmbeddingCollectionContext,
    backward_ctxs: list[BackwardPartitionContext],
) -> None:
    """Sets gradient re-split metadata before loss.backward()."""
    assert ctx.autograd_ctx_per_sharding is not None
    assert len(ctx.autograd_ctx_per_sharding) == len(backward_ctxs)
    for info, backward_ctx in zip(ctx.autograd_ctx_per_sharding, backward_ctxs):
        info.backward_splits = backward_ctx.splits
        info.backward_ol_permute = backward_ctx.ol_permute
        info.backward_nol_permute = backward_ctx.nol_permute


class PECEmbeddingCollectionAwaitable(LazyAwaitable[Dict[str, JaggedTensor]]):
    """Merges overlapped and nonoverlapped embedding partitions.

    On wait, passes OL/NOL embeddings through PECAll2AllSeqWait (which merges
    via forward_permute and sets up the autograd graph for gradient re-split),
    then constructs Dict[str, JaggedTensor] output via construct_jagged_tensors.
    """

    def __init__(
        self,
        overlapped_awaitables: List[Awaitable[torch.Tensor]],
        nonoverlapped_awaitables: List[Awaitable[torch.Tensor]],
        autograd_ctxs: List[PECAll2AllSeqInfo],
        features_per_sharding: List[KeyedJaggedTensor],
        embedding_names_per_sharding: List[List[str]],
        need_indices: bool,
        features_to_permute_indices: Dict[str, List[int]],
        original_features_per_sharding: List[KeyedJaggedTensor],
        reverse_indices_per_sharding: List[torch.Tensor],
        use_gather_select_per_sharding: List[bool],
        use_sorted_select: bool,
    ) -> None:
        super().__init__()
        # PEC-specific: partition awaitables and gradient intercept (per group)
        self._overlapped_awaitables = overlapped_awaitables
        self._nonoverlapped_awaitables = nonoverlapped_awaitables
        self._autograd_ctxs = autograd_ctxs

        # From EC: used by construct_jagged_tensors to build output
        self._features_per_sharding = features_per_sharding
        self._embedding_names_per_sharding = embedding_names_per_sharding
        self._need_indices = need_indices

        # CW-only: reorders column shards from rank-grouped to original order.
        # Empty dict for RW sharding (PEC currently only supports RW).
        self._features_to_permute_indices = features_to_permute_indices

        self._original_features_per_sharding = original_features_per_sharding
        self._reverse_indices_per_sharding = reverse_indices_per_sharding
        self._use_gather_select_per_sharding = use_gather_select_per_sharding
        self._use_sorted_select = use_sorted_select

    def _wait_impl(self) -> Dict[str, JaggedTensor]:
        jt_dict: Dict[str, JaggedTensor] = {}

        groups = zip(
            self._overlapped_awaitables,
            self._nonoverlapped_awaitables,
            self._autograd_ctxs,
            self._features_per_sharding,
            self._embedding_names_per_sharding,
            self._use_gather_select_per_sharding,
        )
        for index, (
            ol_aw,
            nol_aw,
            autograd_ctx,
            features,
            embedding_names,
            use_gather_select,
        ) in enumerate(groups):
            original_features = (
                None
                if index >= len(self._original_features_per_sharding)
                else self._original_features_per_sharding[index]
            )
            reverse_indices = (
                None
                if index >= len(self._reverse_indices_per_sharding)
                else self._reverse_indices_per_sharding[index]
            )
            ol_embs = ol_aw.wait()
            nol_embs = nol_aw.wait()

            # grad_anchor is a dummy tensor that ensures autograd tracks this
            # node even though OL/NOL embeddings are computed under no_grad.
            grad_anchor = torch.empty(
                0,
                device=ol_embs.device,
                requires_grad=True,
            )
            embeddings = PECAll2AllSeqWait.apply(
                autograd_ctx,
                ol_embs,
                nol_embs,
                grad_anchor,
            )

            jt_dict.update(
                construct_jagged_tensors(
                    embeddings=embeddings,
                    features=features,
                    embedding_names=embedding_names,
                    need_indices=self._need_indices,
                    features_to_permute_indices=self._features_to_permute_indices,
                    original_features=original_features,
                    reverse_indices=reverse_indices,
                    use_gather_select=use_gather_select,
                    use_sorted_select=self._use_sorted_select,
                )
            )

        return jt_dict


class ShardedPECEmbeddingCollection(
    ShardedEmbeddingModule[
        KJTList,  # CompIn
        List[torch.Tensor],  # DistOut
        Dict[str, JaggedTensor],  # Out
        PECEmbeddingCollectionContext,  # ShrdCtx
    ],
):
    """Sharded PEC Embedding Collection. Wraps ShardedEmbeddingCollection via composition."""

    def __init__(
        self,
        module: PECEmbeddingCollection,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        ec_sharder: EmbeddingCollectionSharder,
        env: ShardingEnv,
        device: torch.device,
        qcomm_codecs_registry: Dict[str, QuantizedCommCodecs] | None = None,
        module_fqn: str | None = None,
    ) -> None:
        super().__init__(qcomm_codecs_registry=qcomm_codecs_registry)

        self._embedding_collection: ShardedEmbeddingCollection = ec_sharder.shard(
            module._embedding_collection,
            table_name_to_parameter_sharding,
            env=env,
            device=device,
            module_fqn=module_fqn,
        )
        if self._embedding_collection._use_packed_jagged_tensor:
            raise ValueError(
                "PECEmbeddingCollection does not support use_packed_jagged_tensor."
            )
        self._env: ShardingEnv = env

        assert env.process_group is not None
        self._overlap_handlers: List[OverlapHandler] = []
        for (
            sharding_type,
            sharding,
        ) in self._embedding_collection._sharding_type_to_sharding.items():
            self._overlap_handlers.append(
                create_overlap_handler(
                    sharding_type=sharding_type,
                    device=device,
                    grouped_emb_configs=sharding._grouped_embedding_configs,  # pyre-ignore[16]
                    table_name_to_config=self._embedding_collection._table_name_to_config,
                    process_group=env.process_group,
                    checker_type=module._checker_type,
                )
            )

    def create_context(self) -> PECEmbeddingCollectionContext:
        return PECEmbeddingCollectionContext()

    def input_dist(
        self,
        ctx: PECEmbeddingCollectionContext,
        features: KeyedJaggedTensor,
    ) -> Awaitable[Awaitable[KJTList]]:
        # The OL/NOL partitioning and merge do not apply the inner EC's
        # variable-batch (VBE) re-padding and recat.
        if features.variable_stride_per_key():
            raise ValueError(
                "PECEmbeddingCollection does not support variable-batch (VBE) inputs."
            )
        return self._embedding_collection.input_dist(ctx, features)

    def compute(
        self,
        ctx: PECEmbeddingCollectionContext,
        dist_input: KJTList,
    ) -> List[torch.Tensor]:
        return self._embedding_collection.compute(ctx, dist_input)

    def output_dist(
        self,
        ctx: PECEmbeddingCollectionContext,
        output: List[torch.Tensor],
    ) -> LazyAwaitable[Dict[str, JaggedTensor]]:
        return self._embedding_collection.output_dist(ctx, output)

    def compute_and_output_dist(
        self,
        ctx: PECEmbeddingCollectionContext,
        input: KJTList,
    ) -> LazyAwaitable[Dict[str, JaggedTensor]]:
        return self._embedding_collection.compute_and_output_dist(ctx, input)

    def overlap_dist(
        self,
        ctx: PECEmbeddingCollectionContext | None = None,
        dist_input: KJTList | None = None,
        prev_ctx: PECEmbeddingCollectionContext | None = None,
        prev_dist_input: KJTList | None = None,
    ) -> Tuple[
        List[LazyAwaitable[ForwardPartitionContext]],
        List[LazyAwaitable[BackwardPartitionContext]],
    ]:
        """Detects and distributes overlap between batches.

        For each sharding type: remaps current values, detects overlap
        with the previous batch, starts mask AllToAlls (non-blocking),
        and splits features into OL/NOL partitions while AllToAlls are
        in flight. Forward and backward LazyAwaitables are returned separately
        because their results are consumed at different pipeline stages.

        Handles three batch positions based on which args are None:
        - First batch (ctx set, prev_ctx None): forward only, no backward
        - Normal batch (both set): forward + backward
        - Last batch finalization (ctx None, prev_ctx set): backward only

        The pipeline calls this during prefetch, then unpacks
        ForwardPartitionContext for compute_and_output_dist_in_partition
        and BackwardPartitionContext for gradient re-routing.

        Args:
            ctx: PEC context for current batch. None for last-batch
                finalization.
            dist_input: KJTList from input_dist (one KJT per sharding
                group). None for last-batch finalization.
            prev_ctx: Previous batch's PEC context (has remapped_kjt_values
                and sharding_contexts). None for first batch.
            prev_dist_input: Previous batch's features after input_dist.
                None for first batch.

        Returns:
            A tuple of forward and backward awaitable lists. Each list is in
            sharding-type order. The backward list is empty for the first batch;
            the forward list is empty during last-batch finalization.
        """
        assert ctx is not None or prev_ctx is not None

        remapped_values = []
        forward_awaitables: List[LazyAwaitable[ForwardPartitionContext]] = []
        backward_awaitables: List[LazyAwaitable[BackwardPartitionContext]] = []

        for i, handler in enumerate(self._overlap_handlers):
            current_remapped, sharding_ctx, features = None, None, None
            if ctx is not None:
                assert dist_input is not None
                current_remapped = handler.remap_kjt_values(dist_input[i])
                sharding_ctx = ctx.sharding_contexts[i]
                features = dist_input[i]
                remapped_values.append(current_remapped)

            prev_remapped, prev_sharding_ctx, prev_features = None, None, None
            if prev_ctx is not None:
                assert prev_ctx.remapped_kjt_values is not None
                assert prev_dist_input is not None
                prev_remapped = prev_ctx.remapped_kjt_values[i]
                prev_sharding_ctx = prev_ctx.sharding_contexts[i]
                prev_features = prev_dist_input[i]

            masks = handler.detect_overlap(current_remapped, prev_remapped)

            fwd_aw, bwd_aw = _mask_dist(
                handler=handler,
                features=features,
                sharding_ctx=sharding_ctx,
                prev_features=prev_features,
                prev_sharding_ctx=prev_sharding_ctx,
                masks=masks,
            )

            ol_kjt, nol_kjt, bwd_ol_kjt, bwd_nol_kjt = _split_kjt(
                features=features,
                prev_features=prev_features,
                masks=masks,
            )

            if fwd_aw is not None:
                assert ol_kjt is not None
                assert nol_kjt is not None
                assert sharding_ctx is not None
                forward_awaitables.append(
                    ForwardOverlapDistAwaitable(
                        handler=handler,
                        ol_features=ol_kjt,
                        nol_features=nol_kjt,
                        mask_dist=fwd_aw,
                        sharding_ctx=sharding_ctx,
                    )
                )

            if bwd_aw is not None:
                assert bwd_ol_kjt is not None
                assert bwd_nol_kjt is not None
                assert prev_sharding_ctx is not None
                backward_awaitables.append(
                    BackwardOverlapDistAwaitable(
                        handler=handler,
                        ol_features=bwd_ol_kjt,
                        nol_features=bwd_nol_kjt,
                        mask_dist=bwd_aw,
                        sharding_ctx=prev_sharding_ctx,
                    )
                )

        if ctx is not None:
            ctx.remapped_kjt_values = remapped_values

        return forward_awaitables, backward_awaitables

    def compute_and_output_dist_in_partition(
        self,
        ctx: PECEmbeddingCollectionContext,
        features: List[KeyedJaggedTensor],
        overlap_splits: List[OverlapSplits],
        is_overlapped: bool,
    ) -> List[Awaitable[torch.Tensor]]:
        """Performs embedding lookup and output AllToAll for one partition.

        Looks up embeddings for the partition's features using the inner
        EC's lookup modules, then AllToAll's the results back using
        partition-specific splits from ForwardPartitionContext.splits.
        Iterates over sharding types, zipping their features and splits with
        the inner EC's corresponding lookups.

        Called twice per batch: once for OL (is_overlapped=True) and
        once for NOL (is_overlapped=False). A partition may be empty
        (e.g., first batch OL when no overlap exists) — empty lookups
        and zero-length AllToAll segments are handled correctly.

        Args:
            ctx: PEC context (sharding_contexts must be set from
                input_dist).
            features: partition features from ForwardPartitionContext, one KJT
                per sharding type.
            overlap_splits: per-rank OL/NOL split sizes from
                ForwardPartitionContext.splits, one per sharding type.
            is_overlapped: True for overlapped partition (index 0 in
                splits), False for nonoverlapped (index 1).

        Returns:
            List of Awaitable[torch.Tensor], one per sharding type.
        """
        partition_idx = 0 if is_overlapped else 1
        ec = self._embedding_collection
        awaitables: List[Awaitable[torch.Tensor]] = []

        with torch.no_grad():
            for feature, splits, lookup, odist, sharding_ctx, sharding_type in zip(
                features,
                overlap_splits,
                ec._lookups,
                ec._output_dists,
                ctx.sharding_contexts,
                ec._sharding_type_to_sharding,
            ):
                partition_ctx = copy(sharding_ctx)

                # Replace full-batch lengths with this partition's lengths.
                partition_ctx.lengths_after_input_dist = feature.lengths().view(
                    -1, feature.stride()
                )

                # Map overlap splits to embedding AllToAll context
                partition_ctx.input_splits = splits.input_splits[partition_idx]
                partition_ctx.output_splits = splits.output_splits[partition_idx]

                # In RW sharding, upt maps positions in the full (pre-split)
                # batch — wrong size for a partition. Reordering is handled by
                # RW handler if needed.
                partition_ctx.unbucketize_permute_tensor = None

                embedding_dim = ec._embedding_dim_for_sharding_type(sharding_type)
                embs = lookup(feature)
                awaitables.append(odist(embs.view(-1, embedding_dim), partition_ctx))

        return awaitables

    def merge_partitioned_embeddings(
        self,
        ctx: PECEmbeddingCollectionContext,
        overlapped_awaitables: List[Awaitable[torch.Tensor]],
        nonoverlapped_awaitables: List[Awaitable[torch.Tensor]],
        forward_ctxs: List[ForwardPartitionContext],
    ) -> LazyAwaitable[Dict[str, JaggedTensor]]:
        """Creates a LazyAwaitable that merges OL/NOL embeddings on wait.

        On wait: passes OL/NOL embedding awaitables through
        PECAll2AllSeqWait (which merges via ForwardPartitionContext.permute
        and sets up the autograd graph for gradient re-split in backward),
        then constructs the final Dict[str, JaggedTensor] output.

        Creates one PECAll2AllSeqInfo per sharding type and stores them
        on the PEC context. Backward fields are populated separately by
        set_backward_partition_contexts before loss.backward().

        Args:
            ctx: PEC context (sharding_contexts must be set from
                input_dist).
            overlapped_awaitables: from
                compute_and_output_dist_in_partition(is_overlapped=True).
            nonoverlapped_awaitables: from
                compute_and_output_dist_in_partition(is_overlapped=False).
            forward_ctxs: ForwardPartitionContexts from overlap_dist,
                one per sharding type.

        Returns:
            LazyAwaitable resolving to Dict[str, JaggedTensor].
        """
        ec = self._embedding_collection

        autograd_ctx_per_sharding = [
            PECAll2AllSeqInfo(
                forward_permute=fc.permute,
                pg=self._env.process_group,
                codecs=(
                    sharding.qcomm_codecs_registry.get(
                        CommOp.SEQUENCE_EMBEDDINGS_ALL_TO_ALL.name
                    )
                    if sharding.qcomm_codecs_registry is not None
                    else None
                ),
            )
            for fc, sharding in zip(
                forward_ctxs, ec._sharding_type_to_sharding.values()
            )
        ]

        ctx.autograd_ctx_per_sharding = autograd_ctx_per_sharding
        # Merge runs in forward for this batch, after the outer zero_grad and
        # before its optimizer.step can install the next scheduled rate.
        ctx.learning_rates = [group["lr"] for group in ec.fused_optimizer.param_groups]

        features_per_sharding = [
            sharding_ctx.features_before_input_dist
            for sharding_ctx in ctx.sharding_contexts
        ]
        gather_select_overrides = ec._use_gather_select_per_sharding or {}
        return PECEmbeddingCollectionAwaitable(
            overlapped_awaitables=overlapped_awaitables,
            nonoverlapped_awaitables=nonoverlapped_awaitables,
            autograd_ctxs=autograd_ctx_per_sharding,
            features_per_sharding=features_per_sharding,
            embedding_names_per_sharding=ec._embedding_names_per_sharding,
            need_indices=ec._need_indices,
            features_to_permute_indices=ec._features_to_permute_indices,
            original_features_per_sharding=ctx.input_features,
            reverse_indices_per_sharding=ctx.reverse_indices,
            use_gather_select_per_sharding=[
                gather_select_overrides.get(sharding_type, ec._use_gather_select)
                for sharding_type in ec._sharding_type_to_sharding
            ],
            use_sorted_select=ec._use_sorted_select,
        )

    def _set_learning_rates(self, learning_rates: Sequence[float]) -> None:
        """Synchronizes EC learning rates to the fused backward kernels."""
        optimizer = self._embedding_collection.fused_optimizer
        groups = optimizer.param_groups
        assert len(groups) == len(learning_rates)

        for group, rate in zip(groups, learning_rates):
            cast(dict[str, Any], group)["lr"] = rate

        # Fused zero_grad copies rates to TBE without advancing optimizer state.
        optimizer.zero_grad()

    @contextmanager
    def _with_batch_learning_rates(
        self, learning_rates: Sequence[float]
    ) -> Iterator[None]:
        """Uses the originating batch's rates while applying its gradients."""
        current_rates = [
            group["lr"]
            for group in self._embedding_collection.fused_optimizer.param_groups
        ]

        try:
            self._set_learning_rates(learning_rates)
            yield
        finally:
            self._set_learning_rates(current_rates)

    def grad_dist(
        self,
        ctx: PECEmbeddingCollectionContext,
        backward_features: KJTList,
        is_overlapped: bool,
    ) -> List[Awaitable[None]]:
        """Kicks off gradient AllToAll for one partition and returns awaitables.

        This is the only place either partition's AllToAll is started —
        backward creates the appliers but does not fire them. dist() is
        idempotent, so a repeated call is a no-op.

        When the returned awaitables are waited, they complete the AllToAll
        and apply the gradient to TBE via re-lookup.

        Args:
            ctx: PEC context with autograd_ctx_per_sharding populated by
                backward.
            backward_features: previous batch's OL or NOL features for
                gradient re-lookup (one per sharding type).
            is_overlapped: True for OL partition, False for NOL.

        Returns:
            List of awaitables, one per sharding type.
        """
        assert ctx.autograd_ctx_per_sharding is not None
        assert ctx.learning_rates is not None
        ec = self._embedding_collection

        awaitables: List[Awaitable[None]] = []
        for autograd_ctx, feature, lookup, sharding_type, sharding_ctx in zip(
            ctx.autograd_ctx_per_sharding,
            backward_features,
            ec._lookups,
            ec._sharding_type_to_sharding,
            ctx.sharding_contexts,
        ):
            embedding_dim = ec._embedding_dim_for_sharding_type(sharding_type)
            grad_apply = (
                autograd_ctx.ol_grad_apply
                if is_overlapped
                else autograd_ctx.nol_grad_apply
            )
            assert grad_apply is not None

            grad_recat, grad_recat_lengths = _prepare_grad_recat(
                feature, sharding_ctx, embedding_dim
            )

            grad_apply.dist()
            awaitables.append(
                PECGradUpdateAwaitable(
                    grad_apply,
                    feature,
                    lookup,
                    embedding_dim,
                    learning_rate_context=partial(
                        self._with_batch_learning_rates, ctx.learning_rates
                    ),
                    grad_recat=grad_recat,
                    grad_recat_lengths=grad_recat_lengths,
                )
            )

        return awaitables


class PECEmbeddingCollectionSharder(BaseEmbeddingSharder[PECEmbeddingCollection]):
    """Sharder for PECEmbeddingCollection. Enforces RW-only sharding."""

    def __init__(
        self,
        ec_sharder: EmbeddingCollectionSharder | None = None,
        fused_params: Dict[str, Any] | None = None,
        qcomm_codecs_registry: Dict[str, QuantizedCommCodecs] | None = None,
    ) -> None:
        super().__init__(fused_params, qcomm_codecs_registry)
        self._embedding_collection_sharder: EmbeddingCollectionSharder = (
            ec_sharder
            or EmbeddingCollectionSharder(
                fused_params=fused_params,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        )

    def sharding_types(self, compute_device_type: str) -> List[str]:
        return [ShardingType.ROW_WISE.value]

    @property
    def module_type(self) -> Type[PECEmbeddingCollection]:
        return PECEmbeddingCollection

    def shardable_parameters(
        self, module: PECEmbeddingCollection
    ) -> Dict[str, nn.Parameter]:
        return self._embedding_collection_sharder.shardable_parameters(
            module._embedding_collection
        )

    # pyrefly: ignore [bad-override]
    def shard(
        self,
        module: PECEmbeddingCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: torch.device | None = None,
        module_fqn: str | None = None,
    ) -> "ShardedPECEmbeddingCollection":
        if device is None:
            device = torch.device("cuda")

        return ShardedPECEmbeddingCollection(
            module,
            params,
            ec_sharder=self._embedding_collection_sharder,
            env=env,
            device=device,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            module_fqn=module_fqn,
        )
