#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from enum import Enum
from itertools import accumulate
from typing import cast, List, Optional, Tuple

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import PoolingMode
from fbgemm_gpu.split_table_batched_embeddings_ops_training_common import (
    generate_vbe_metadata,
)
from torch import nn

# Imported is needed: defines torchrec::embedding_lookup
from torchrec.experimental.torch_tpu.pallas import ops  # noqa: F401
from torchrec.experimental.torch_tpu.tpu_utils import (
    bucket_capacity,
    pad_1d_tpu,
    slice_bucketed_rows_tpu,
    tpu_defer_never,
    TpuBucketConfig,
)


class PooledLookupKernel(Enum):
    PADDED = "padded"
    OFFSET = "offset"
    BATCHED_OFFSET = "batched_offset"
    BATCHED_OFFSET_FUSED_ADAGRAD = "batched_offset_fused_adagrad"


class TPUEmbeddingUnfused(torch.nn.Module):
    """Single-table TPU embedding lookup backed by a Pallas kernel.

    Drop-in replacement for ``nn.Embedding``so that ``torchrec``'s
    ``EmbeddingCollection`` can use it for the ``"tpu"`` device.
    Performs an unfused gather (no pooling); the backward/optimizer
    is not fused.

    Args:
        num_embeddings (int): number of rows in the embedding table.
        embedding_dim (int): width of each embedding row.
        device: device the table lives on (e.g. ``"tpu"``).
        dtype (torch.dtype): dtype of the embedding table.

    Example::

        emb_module = TPUEmbeddingUnfused(
            num_embeddings=10,
            embedding_dim=8,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: Optional[torch.device],
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim
        self._device = device
        self._dtype = dtype
        # Just use a zero tensor
        self._weight = torch.nn.Parameter(
            torch.zeros((num_embeddings, embedding_dim), dtype=dtype, device=device)
        )
        self.output_dtype = dtype

    @property
    def weight(self) -> torch.nn.Parameter:
        return self._weight

    def split_embedding_weights(self) -> List[torch.Tensor]:
        """Single-table weight list, matching the FBGEMM emb_module interface.

        Lets ``BatchedTPUEmbedding`` (a ``BaseBatchedEmbedding``) use this module as
        its ``emb_module`` and inherit ``split_embedding_weights``/state handling.
        """
        return [self._weight]

    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        """Gather embedding rows for ``input`` indices via the Pallas kernel.

        Args:
            input (torch.Tensor): 1-D int32 tensor of row indices on the TPU.

        Returns:
            torch.Tensor: gathered rows, shape ``[input.numel(), embedding_dim]``.
        """
        return torch.ops.torchrec.embedding_lookup(
            input, self._weight, self._embedding_dim
        )


class TPUEmbeddingBagUnfused(torch.nn.Module):
    """Single-table TPU pooled embedding lookup backed by a Pallas kernel.

    Performs a pooled gather; the backward/optimizer is not fused.

    Args:
        num_embeddings (int): number of rows in the embedding table.
        embedding_dim (int): width of each embedding row; must be a multiple of 16.
        device: device the table lives on (e.g. ``"tpu"``).
        dtype (torch.dtype): dtype of the embedding table.
        mode (str): Either `mean` or `sum`. Default is `mean`.
        kernel (PooledLookupKernel): Pallas implementation used for pooled lookup.

    Example::

        emb_module = TPUEmbeddingBagUnfused(
            num_embeddings=10,
            embedding_dim=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    """

    _PADDING_SENTINEL: int = 0

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: Optional[torch.device],
        dtype: torch.dtype,
        mode: str = "mean",
        *,
        kernel: PooledLookupKernel = PooledLookupKernel.OFFSET,
    ) -> None:
        super().__init__()
        if embedding_dim % 16 != 0:
            raise ValueError(
                "TPUEmbeddingBagUnfused requires embedding_dim to be a multiple of 16"
            )
        self._num_embeddings = num_embeddings
        self._embedding_dim = embedding_dim
        self._device = device
        self._dtype = dtype
        self._weight = torch.nn.Parameter(
            torch.zeros((num_embeddings, embedding_dim), dtype=dtype, device=device)
        )
        self.output_dtype = dtype
        self.mode = mode
        self._kernel = kernel

    @property
    def weight(self) -> torch.nn.Parameter:
        return self._weight

    def split_embedding_weights(self) -> List[torch.Tensor]:
        """Single-table weight list, matching the FBGEMM emb_module interface.

        Lets ``BatchedTPUEmbedding`` (a ``BaseBatchedEmbedding``) use this module as
        its ``emb_module`` and inherit ``split_embedding_weights``/state handling.
        """
        return [self._weight]

    def _build_pooled_idx(
        self,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        B: int,
        K: int,
        sentinel: int,
    ) -> torch.Tensor:
        start = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=lengths.device),
                lengths.cumsum(0)[:-1],
            ]
        )
        col = torch.arange(K, dtype=torch.int32, device=lengths.device)
        gather = start[:, None] + col[None, :]  # [B,K]
        valid = col[None, :] < lengths[:, None]
        gathered = indices[torch.clamp(gather, 0, B * K - 1)]
        return torch.where(
            valid,
            gathered,
            torch.tensor(sentinel, dtype=torch.int32, device=indices.device),
        ).reshape(-1)

    def _padded_lookup(
        self,
        input: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        """Pooled embedding rows for ``input`` indices via the Pallas kernel.

        Args:
            input (torch.Tensor): 1-D row indices on the embedding table's device.
            offsets (torch.Tensor): 1-D bag boundaries on the embedding table's device.

        Returns:
            torch.Tensor: pooled rows, shape ``[offsets.numel() - 1, embedding_dim]``.
        """
        B = offsets.numel() - 1
        if B == 0:
            return self._weight[:0]
        # NACC: Number of accumulators to shorten the reduction within the kernel
        # The pooled embeddings are accumulated round-robin into `NACC`
        # vectors, then reduced into one pooled embedding.
        # Keep this value in sync with pallas.pooled_lookup.NACC.
        NACC = 16
        device = self._weight.device
        if input.device != device or offsets.device != device:
            raise ValueError(
                "input and offsets must already be on the embedding table's device"
            )

        # Repack on-device (no host round trip): only the pool size K needs a host value.
        off = offsets.to(dtype=torch.int64)
        lengths = off[1:] - off[:-1]
        max_len = (
            int(lengths.max().item()) if B > 0 else 0
        )  # scalar sync (only host value K needs)
        # K rounded up to the SparseCore id tile (8) so RBLK*K stays tile-aligned
        K = max(((max_len + 7) // 8) * 8, NACC)

        # Build the [B, K] pad-to-max index matrix
        # This replaces an eager `repeat_interleave` + advanced-index scatter
        indices_d = input.to(dtype=torch.int32)
        pad = B * K - int(indices_d.numel())  # a shape read, no device sync
        if pad > 0:
            indices_d = torch.nn.functional.pad(indices_d, (0, pad))
        elif pad < 0:
            indices_d = indices_d[: B * K]
        idx_flat = self._build_pooled_idx(
            indices=indices_d,
            lengths=lengths.to(torch.int32),
            B=B,
            K=K,
            sentinel=self._PADDING_SENTINEL,
        )

        out = torch.ops.torchrec.embedding_pooled_lookup(
            idx=idx_flat, table=self._weight, pool=K
        )

        # Remove the embedding contributions from padded IDs.
        padding_count = (K - lengths).unsqueeze(1).to(out.dtype)
        out = out - padding_count * self._weight[self._PADDING_SENTINEL].unsqueeze(0)
        if self.mode == "mean":
            denom = lengths.clamp(min=1).unsqueeze(1).to(out.dtype)
            out = out / denom
        return out

    def _offset_lookup(
        self,
        input: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.ops.torchrec.embedding_pooled_lookup_offset(
            input.to(dtype=torch.int32),
            offsets.to(dtype=torch.int32),
            self._weight,
            self._embedding_dim,
        )
        if self.mode == "mean":
            lengths = offsets[1:] - offsets[:-1]
            denominator = lengths.clamp(min=1).unsqueeze(1).to(out.dtype)
            out = out / denominator
        return out

    def forward(
        self,
        input: torch.Tensor,
        offsets: torch.Tensor,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
    ) -> torch.Tensor:
        """Pool embedding rows using the configured Pallas kernel.

        Args:
            input (torch.Tensor): Row indices on the embedding table's device.
            offsets (torch.Tensor): Bag boundaries on the embedding table's device.
            batch_size_per_feature_per_rank (Optional(list[list[int]])): Needed for backward compatibility

        Returns:
            torch.Tensor: Pooled rows with shape
                ``[offsets.numel() - 1, embedding_dim]``.
        """
        device = self._weight.device
        if input.device != device or offsets.device != device:
            raise ValueError(
                "input and offsets must already be on the embedding table's device"
            )
        if offsets.numel() == 1:
            return self._weight[:0]
        if self._kernel is PooledLookupKernel.OFFSET:
            return self._offset_lookup(input, offsets)
        return self._padded_lookup(input, offsets)


def _construct_weight_offsets(
    embedding_specs: List[Tuple[int, int]],
) -> Tuple[int, List[int]]:
    """Converts global information about embedding table to local information

    Equivalent to "construct_split_state"

    Returns
    - tpu_size: total size
    - offsets: global offsets of flattened table

    """
    tpu_size = 0
    offsets = []
    for row, dim in embedding_specs:
        offsets.append(tpu_size)
        tpu_size += row * dim
    return (tpu_size, offsets)


class PallasTableBatchedEmbeddingBags(nn.Module):
    """Batched pooled lookup over a row-stacked collection of embedding tables.

    Args:
        embedding_specs: Local row count and dimension for each table.
        feature_table_map: Table index used by each feature.
        weights_precision: Weight dtype; currently only torch.float32.
        mode: PoolingMode.SUM or PoolingMode.MEAN.
        device: Device on which weights and lookup buffers are allocated.
        optimizer: NONE (external optimizer) or EXACT_ROWWISE_ADAGRAD.
        learning_rate: Learning rate for the fused optimizer.
        eps: Epsilon for the fused optimizer.

    Example::

        module = PallasTableBatchedEmbeddingBags(
            embedding_specs=[(8, 16), (4, 16)],
            device=torch.device("cpu"),
        )
    """

    def __init__(
        self,
        embedding_specs: List[Tuple[int, int]],
        feature_table_map: Optional[List[int]] = None,
        weights_precision: torch.dtype = torch.float32,
        mode: PoolingMode = PoolingMode.SUM,
        device: Optional[torch.device] = None,
        optimizer: OptimType = OptimType.NONE,
        learning_rate: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.device = device if device is not None else torch.device("tpu")
        self.BUCKET_CAPACITY: int = TpuBucketConfig.INDEX
        self.BAG_BUCKET_CAPACITY: int = TpuBucketConfig.BAG
        if mode not in {PoolingMode.SUM, PoolingMode.MEAN}:
            raise ValueError(
                f"mode must be PoolingMode.SUM or PoolingMode.MEAN, got {mode}"
            )
        if optimizer not in (OptimType.NONE, OptimType.EXACT_ROWWISE_ADAGRAD):
            raise ValueError(
                f"TPU batched lookup supports only NONE or EXACT_ROWWISE_ADAGRAD, got {optimizer}"
            )
        self.mode = mode
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.eps = eps
        self.weights_precision = weights_precision
        assert (
            self.weights_precision == torch.float32
        ), "TPU lookup only supports float32 for now."

        self.embedding_specs = embedding_specs
        rows, dims = zip(*embedding_specs)
        if len(set(dims)) != 1:
            raise ValueError(
                "All TPU-batched tables must have the same local dimension."
            )

        T_ = len(self.embedding_specs)
        assert T_ > 0

        self.size, self.offsets = _construct_weight_offsets(embedding_specs)
        self.feature_table_map: list[int] = (
            feature_table_map if feature_table_map is not None else list(range(T_))
        )
        table_row_offsets = [0] + list(accumulate(rows))
        feature_row_offsets = [
            table_row_offsets[table] for table in self.feature_table_map
        ]
        self.register_buffer(
            "weights_offsets",
            torch.tensor(
                feature_row_offsets,
                dtype=torch.int32,
                device=self.device,
            ),
        )
        feature_row_deltas = [
            feature_row_offsets[0],
            *(b - a for a, b in zip(feature_row_offsets, feature_row_offsets[1:])),
            -feature_row_offsets[-1],
        ]
        # Citrine C3: build feature row-offset deltas directly on device.
        self.register_buffer(
            "_feature_row_deltas",
            torch.tensor(feature_row_deltas, dtype=torch.int32, device=self.device),
        )
        self._single_zero_feature: bool = (
            len(feature_row_offsets) == 1 and feature_row_offsets[0] == 0
        )
        self._cached_row_offsets: Optional[torch.Tensor]
        self.register_buffer("_cached_row_offsets", None, persistent=False)
        self._cached_row_offsets_batch_size: int | tuple[int, ...] = -1
        feature_weight_offsets = [
            self.offsets[table_idx] for table_idx in self.feature_table_map
        ]

        feature_dims = [dims[t] for t in self.feature_table_map]  # Needed for VBE
        self.feature_dims = torch.tensor(feature_dims, dtype=torch.int64, device="cpu")
        D_offsets = [0] + list(accumulate(feature_dims))
        self.total_D: int = D_offsets[-1]
        self.max_D: int = max(dims)
        # TODO ADD ASSERT TO MAKE SURE ALL DIMENSIONS SAME
        hash_size_cumsum = [0] + list(accumulate(rows))
        self.total_hash_size: int = int(hash_size_cumsum[-1])

        # Construct the weights
        self.weights = self.construct_weights()
        self.momentum: Optional[torch.Tensor]
        # Citrine C3: allocate the optimizer state directly on the target device.
        self.register_buffer(
            "momentum",
            (
                torch.zeros(
                    self.total_hash_size, dtype=torch.float32, device=self.device
                )
                if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD
                else None
            ),
        )

        # Register the buffers needed
        self.register_buffer(
            "D_offsets",
            torch.tensor(D_offsets, dtype=torch.int32, device=self.device),
        )
        # Note feature_weight_offsets need ot be int64, but isn't used within the TPU lookup kernel.
        self.register_buffer(
            "feature_weight_offsets",
            torch.tensor(feature_weight_offsets, dtype=torch.int64, device=self.device),
        )

    def construct_weights(self) -> nn.Parameter:
        # TODO: make this similar to how BatchedFused is doing with normal initialization
        return nn.Parameter(
            torch.zeros(
                size=(self.size,),
                dtype=self.weights_precision,
                device=self.device,
            )
        )

    def split_embedding_weights(self) -> list[torch.Tensor]:
        splits = []
        for t, (rows, dim) in enumerate(self.embedding_specs):
            offset = self.offsets[t]

            weights = self.weights
            if weights.dim() == 2:
                weights = weights.flatten()
            split_weight = weights.detach()[offset : offset + rows * dim].view(
                rows, dim
            )
            if self.weights.grad is not None:
                split_weight.grad = (
                    self.weights.grad.detach()
                    .flatten()[offset : offset + rows * dim]
                    .view(rows, dim)
                )
            splits.append(split_weight)
        return splits

    @tpu_defer_never
    def forward(  # noqa: C901
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        # per_sample_weights: Tensor | None = None,
        # feature_requires_grad: Tensor | None = None,
        batch_size_per_feature_per_rank: list[list[int]] | None = None,
        # total_unique_indices: int | None = None,
        # hash_zch_identities: Tensor | None = None,
        # hash_zch_runtime_meta: Tensor | None = None,
        # vbe_output: Tensor | None = None,
        # vbe_output_offsets: Tensor | None = None,
    ) -> torch.Tensor:
        """Pool feature-major jagged IDs into fixed or VBE output layouts.

        Args:
            indices: Flattened local row IDs for all feature bags.
            offsets: Boundaries for feature-major bags.
            batch_size_per_feature_per_rank: Features then rank of the batch_size

        Returns:
            Fixed batch: [batch, features * dimension]. VBE: flat, rank-major.
        """
        num_features = len(self.feature_table_map)
        num_bags = offsets.numel() - 1
        batch_sizes_per_feature = (
            tuple(sum(ranks) for ranks in batch_size_per_feature_per_rank)
            if batch_size_per_feature_per_rank
            else None
        )
        if batch_sizes_per_feature is not None:
            vbe_num_bags = sum(batch_sizes_per_feature)
            if vbe_num_bags != num_bags:
                raise ValueError(
                    f"VBE batch sizes sum to {vbe_num_bags} bags, but offsets describe {num_bags}"
                )
        fixed_batch_size = num_bags // num_features

        # TODO: Re-evaluate int32 on TPUs
        indices = indices.to(dtype=torch.int32)
        offsets = offsets.to(dtype=torch.int32)

        # Instead of having an offset per feature, repeat it to have one per bag.
        # Also Cache the result because fixed-batch workloads otherwise rebuild the same
        # device tensor on every forward. VBE case would have repeat, as well

        orig_offsets = offsets
        # Bucket VBE bags on TPU only; the CPU op/unit-test path expects exact num_bags.
        cap_bags = (
            bucket_capacity(num_bags, min_capacity=self.BAG_BUCKET_CAPACITY)
            if offsets.device.type == "tpu"
            and batch_sizes_per_feature is not None
            and num_bags > 0
            else num_bags
        )
        pad_bags = cap_bags - num_bags

        cache_key: int | tuple[int, ...] = (
            cap_bags
            if (batch_sizes_per_feature is not None and self._single_zero_feature)
            else (
                (*batch_sizes_per_feature, cap_bags)
                if batch_sizes_per_feature is not None
                else fixed_batch_size
            )
        )
        row_offsets = self._cached_row_offsets
        if row_offsets is None or self._cached_row_offsets_batch_size != cache_key:
            if batch_sizes_per_feature is not None:
                if self._single_zero_feature:
                    # Single-feature VBE table has row_offset == 0 for every bag -> cache by cap_bags only.
                    # Citrine C3: allocate zeros directly on device.
                    row_offsets = torch.zeros(
                        cap_bags, dtype=torch.int32, device=self.weights.device
                    )
                else:
                    # Build bucketed VBE row_offsets on TPU via 1-op JAX scatter-add + cumsum.
                    b_off_list = [0, *accumulate(batch_sizes_per_feature)]
                    # Citrine C3: build tiny boundary index list directly on device.
                    b_off_t = torch.tensor(
                        b_off_list, dtype=torch.int32, device=self.weights.device
                    )
                    row_offsets = torch.ops.torchrec.build_vbe_row_offsets(
                        cap_bags,
                        b_off_t,
                        cast(torch.Tensor, self._feature_row_deltas),
                    )
            else:
                row_offsets = torch.repeat_interleave(
                    cast(torch.Tensor, self.weights_offsets), fixed_batch_size
                )

            self._cached_row_offsets = row_offsets
            self._cached_row_offsets_batch_size = cache_key

        if pad_bags > 0 or offsets.storage_offset() != 0:
            offsets = pad_1d_tpu(offsets, cap_bags + 1, fill_last=True)

        bucket = bucket_capacity(
            indices.numel(),
            min_capacity=max(self.BUCKET_CAPACITY, TpuBucketConfig.INDEX),
        )
        indices = pad_1d_tpu(indices, bucket, zero_tail=False)

        # Need VBE metadata (on device) to re-order from feature-major order to rank-major order
        vbe_metadata = generate_vbe_metadata(
            orig_offsets,
            batch_size_per_feature_per_rank or None,
            pooling_mode=self.mode,
            feature_dims_cpu=self.feature_dims,
            device=offsets.device,
        )

        max_b_arg = (
            bucket_capacity(vbe_metadata.max_B_feature_rank, min_capacity=65536)
            if offsets.device.type == "tpu"
            and batch_sizes_per_feature is not None
            and vbe_metadata.max_B_feature_rank is not None
            and vbe_metadata.max_B_feature_rank > 0
            else vbe_metadata.max_B_feature_rank
        )
        row_output_offsets = (
            None
            if self._single_zero_feature
            else ops.generate_vbe_row_output_offsets(
                vbe_metadata.B_offsets,
                vbe_metadata.B_offsets_rank_per_feature,
                vbe_metadata.output_offsets_feature_rank,
                num_bags=cap_bags,
                emb_dim=self.max_D,
                max_B_feature_rank=max_b_arg,
            )
        )
        if row_output_offsets is not None and pad_bags > 0:
            # Point empty pad bags to distinct tail rows [num_bags..cap_bags-1] to avoid
            # colliding with real rows [0..num_bags-1] in forward or backward.
            # Citrine C3: build bag indices and runtime threshold directly on device so
            # Python-int num_bags is not baked as a compile-time constant into where().
            bag_ids = torch.arange(
                cap_bags, dtype=row_output_offsets.dtype, device=offsets.device
            )
            num_bags_t = torch.tensor(
                num_bags, dtype=row_output_offsets.dtype, device=offsets.device
            )
            row_output_offsets = torch.where(
                bag_ids < num_bags_t, row_output_offsets, bag_ids * self.max_D
            )

        if self.optimizer == OptimType.EXACT_ROWWISE_ADAGRAD:
            pooled_embs = (
                torch.ops.torchrec.embedding_pooled_batched_lookup_offset_fused_adagrad(
                    indices,
                    offsets,
                    self.weights,
                    row_offsets,
                    cast(torch.Tensor, self.momentum),
                    self.learning_rate,
                    self.eps,
                    self.max_D,
                    row_output_offsets=row_output_offsets,
                )
            )
        else:
            pooled_embs = torch.ops.torchrec.embedding_pooled_batched_lookup_offset(
                indices,
                offsets,
                self.weights,
                row_offsets,
                self.max_D,
                row_output_offsets=row_output_offsets,
            )
        if pad_bags > 0:
            pooled_embs = slice_bucketed_rows_tpu(pooled_embs, num_bags)
        if self.mode == PoolingMode.MEAN:
            lengths = orig_offsets[1:] - orig_offsets[:-1]
            if row_output_offsets is not None:
                output_rows = torch.div(
                    row_output_offsets[:num_bags], self.max_D, rounding_mode="floor"
                ).long()
                lengths = torch.zeros_like(lengths).index_copy(0, output_rows, lengths)
            pooled_embs = pooled_embs / lengths.clamp(min=1).unsqueeze(1).to(
                pooled_embs.dtype
            )

        if batch_size_per_feature_per_rank:
            return pooled_embs.flatten()

        # TODO: Make the kernel return in the correct order, to remove extra permute/reshape
        return (
            pooled_embs.view(num_features, fixed_batch_size, self.max_D)
            .permute(1, 0, 2)
            .reshape(fixed_batch_size, num_features * self.max_D)
        )
