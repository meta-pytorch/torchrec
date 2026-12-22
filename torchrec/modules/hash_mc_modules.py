#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import logging
import math
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import fbgemm_gpu  # @manual = "//deeplearning/fbgemm/fbgemm_gpu:fbgemm_gpu"
import torch
import torch.distributed as dist
from torchrec.modules.hash_mc_evictions import (
    get_kernel_from_policy,
    HashZchEvictionConfig,
    HashZchEvictionModule,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_metrics import ScalarLogger
from torchrec.modules.mc_modules import ManagedCollisionModule
from torchrec.sparse.jagged_tensor import JaggedTensor

try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:faster_hash_ops")
except (OSError, RuntimeError):
    pass

logger: logging.Logger = logging.getLogger(__name__)


@torch.fx.wrap
def _tensor_may_to_device(
    src: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.device]:
    src_device: torch.device = src.device
    if device is None:
        return (src, src_device)

    if device.type != "meta" and src_device != device:
        return (src.to(device), src_device)
    return (src, src_device)


@torch.fx.wrap
def _deduplicate_lru_inputs(
    values: torch.Tensor,
    input_metadata: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    unique_values, reverse_indices = torch.unique(
        values,
        sorted=False,
        return_inverse=True,
    )
    unique_metadata: Optional[torch.Tensor] = None
    if input_metadata is not None:
        unique_metadata = torch.zeros_like(
            unique_values,
            dtype=input_metadata.dtype,
        )
        unique_metadata.scatter_reduce_(
            0,
            reverse_indices,
            input_metadata,
            reduce="amax",
            include_self=False,
        )
    return unique_values, reverse_indices, unique_metadata


def _compute_lengths_from_hits(
    lengths: torch.Tensor,
    hit_indices: torch.Tensor,
) -> torch.Tensor:
    """
    Compute new lengths by counting hits within each sample's ID range.

    In distributed (Row-Wise sharded) execution, `lengths` has one entry per sample
    in the global batch (most are 0 for samples on other ranks), while `hit_indices`
    has one entry per ID value (local to this rank). This function correctly computes
    the new lengths by counting how many IDs per sample are hits.

    Args:
        lengths: Original lengths tensor with shape [num_samples]. Each entry is the
            number of IDs for that sample. Most entries are 0 in distributed execution.
        hit_indices: Boolean tensor with shape [num_ids] indicating which IDs are hits.

    Returns:
        New lengths tensor with shape [num_samples] where each entry is the count of
        hits for that sample.
    """
    # Compute offsets from lengths
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)

    # Use segment_sum_csr to count hits per sample
    # segment_sum_csr expects: (scale, offsets, values) and sums values within each segment
    new_lengths = torch.ops.fbgemm.segment_sum_csr(
        1,  # scale factor
        offsets,
        hit_indices.to(lengths.dtype),
    )
    return new_lengths


class TrainInputMapper(torch.nn.Module):
    """
    Module used to generate sizes and offsets information corresponding to
    the train ranks for inference inputs. This is due to we currently merge
    all identity tensors that are row-wise sharded across training ranks at
    inference time. So we need to map the inputs to the chunk of identities
    that the input would go at training time to generate appropriate indices.

    Args:
        input_hash_size: the max size of input IDs
        total_num_buckets: the total number of buckets across all ranks at training time
        size_per_rank: the size of the identity tensor/embedding size per rank
        train_rank_offsets: the offset of the embedding table indices per rank
        inference_dispatch_div_train_world_size: the flag to control whether to divide input by
            world_size https://fburl.com/code/c9x98073
        name: the name of the embedding table

    Example::
        mapper = TrainInputMapper(...)
        mapper(values, output_offset)
    """

    _zch_size_per_training_rank: torch.Tensor
    _train_rank_offsets: torch.Tensor

    def __init__(
        self,
        input_hash_size: int,
        total_num_buckets: int,
        size_per_rank: torch.Tensor,
        train_rank_offsets: torch.Tensor,
        inference_dispatch_div_train_world_size: bool = False,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()

        self._input_hash_size = input_hash_size
        assert total_num_buckets > 0, f"{total_num_buckets=} must be positive"
        self._buckets = total_num_buckets
        self._inference_dispatch_div_train_world_size = (
            inference_dispatch_div_train_world_size
        )
        self._name = name
        self.register_buffer(
            "_zch_size_per_training_rank", size_per_rank, persistent=False
        )
        self.register_buffer(
            "_train_rank_offsets", train_rank_offsets, persistent=False
        )
        logger.info(
            f"TrainInputMapper: {self._name=}, {self._input_hash_size=}, {self._zch_size_per_training_rank=}, "
            f"{self._train_rank_offsets=}, {self._inference_dispatch_div_train_world_size=}"
        )

    # TODO: make a kernel
    def _get_values_sizes_offsets(
        self, x: torch.Tensor, output_offset: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        zch_size_per_training_rank, _ = _tensor_may_to_device(
            self._zch_size_per_training_rank, x.device
        )
        train_rank_offsets, _ = _tensor_may_to_device(
            self._train_rank_offsets, x.device
        )

        # NOTE: This assumption has to be the same as TorchRec input_dist logic
        # https://fburl.com/code/c9x98073. Do not use torch.where() for performance.
        if self._input_hash_size == 0:
            train_ranks = x % self._buckets
            if self._inference_dispatch_div_train_world_size:
                x = x // self._buckets
        else:
            blk_size = (self._input_hash_size // self._buckets) + (
                0 if self._input_hash_size % self._buckets == 0 else 1
            )
            train_ranks = x // blk_size
            if self._inference_dispatch_div_train_world_size:
                x = x % blk_size

        local_sizes = zch_size_per_training_rank.index_select(dim=0, index=train_ranks)
        offsets = train_rank_offsets.index_select(dim=0, index=train_ranks)
        if output_offset is not None:
            offsets -= output_offset

        return (x, local_sizes, offsets)

    def forward(
        self,
        values: torch.Tensor,
        output_offset: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            values: ID values to compute bucket assignment and offset.
            output_offset: global offset of the start bucket per rank, used to compute bucket offset within the rank.

        Returns:
            A tuple of three tensors:
                - values: transformed ID values, different from input value only if inference_dispatch_div_train_world_size is True.
                - local_sizes: bucket sizes of the input values.
                - offsets: in-rank bucket offsets of the input values.
        """

        values, local_sizes, offsets = self._get_values_sizes_offsets(
            values, output_offset
        )
        return (values, local_sizes, offsets)


@torch.fx.wrap
def _get_device(hash_zch_identities: torch.Tensor) -> torch.device:
    return hash_zch_identities.device


@torch.fx.wrap
def _wall_clock_minute(values: torch.Tensor) -> torch.Tensor:
    """Read the epoch minute on the input device at each FX graph execution."""
    # Citrine C3: create the scalar on the device that consumes the scores.
    return torch.full(
        (), int(time.time()) // 60, dtype=torch.int64, device=values.device
    )


@torch.fx.wrap
def _fresh_region_scores(
    identities: torch.Tensor,
    fresh_metadata: torch.Tensor,
    main_size: int,
    fresh_size: int,
    write_minute: torch.Tensor,
) -> torch.Tensor:
    """Returns ``fresh_metadata``, the last write minute of each slot, sized
    to the identity table on first use.

    The kernel never evicts an occupied slot without a score (-1), so on first
    use every occupied Fresh slot, e.g. restored from a checkpoint, is scored
    ``write_minute - 2``: older than any write in the current minute. Later
    writes score their own slots. Fresh identities changed by anything other
    than ``fresh_region_write`` after first use keep their slots' scores; to
    rescore, empty ``fresh_metadata``.
    """
    if fresh_metadata.size(0) != identities.size(0):
        bucket_size = main_size + fresh_size
        scores = torch.full(
            (identities.size(0), 1),
            -1,
            dtype=torch.int32,
            device=fresh_metadata.device,
        )
        scores.view(-1, bucket_size)[:, main_size:].masked_fill_(
            identities.view(-1, bucket_size)[:, main_size:] != -1,
            (write_minute - 2).to(torch.int32),
        )
        # Rebind the existing buffer: storage loaded from TorchScript is not
        # resizable. ATen accepts a source tensor even when the Python stub
        # for Tensor.set_ only exposes the storage overload.
        torch.ops.aten.set_(fresh_metadata, scores)
    return fresh_metadata


class HashZchManagedCollisionModule(ManagedCollisionModule):
    """
    Module to manage multi-probe ZCH (MPZCH), including lookup (remapping), eviction, metrics collection, and required auxiliary tensors.

    Args:
        zch_size: local size of the embedding table
        device: the compute device
        total_num_buckets: logical shard within each rank for resharding purpose, note that
            1) zch_size must be a multiple of total_num_buckets, and 2) total_num_buckets must be a multiple of world size
        max_probe: the number of times MPZCH kernel attempts to run linear search for lookup or insertion
        input_hash_size: the max size of input IDs (default to 0)
        output_segments: the index range of each bucket, which is computed before sharding and typically not provided by user
        is_inference: the flag to indicate if the module is used in inference as opposed to train or eval
        name: the name of the embedding table
        tb_logging_frequency: the frequency of emitting metrics to TensorBoard, measured by the number of batches
        eviction_policy_name: the specific policy to be used for eviction operations
        eviction_config: the config associated with the selected eviction policy
        inference_dispatch_div_train_world_size: the flag to control whether to divide input by
            world_size https://fburl.com/code/c9x98073
        start_bucket: start bucket of the current rank, typically not provided by user
        end_bucket: end bucket of the current rank, typically not provided by user
        opt_in_prob: the probability of an ID to be opted in from a statistical aspect
        percent_reserved_slots: percentage of slots to be reserved when opt-in is enabled, the value must be in [0, 100)
        persist_hash_zch_bucket: when False, exclude the bucket-count buffer from state_dict. Useful for warm-loading checkpoints saved before this buffer existed.
        long_dtype: The dtype of the identites/metadata. If true, then dtype is int64, else int32. Default True.
        deduplicate_input_ids: when True, remap each unique ID once per mutating
            LRU call and expand the result back to every original occurrence.
        fresh_eviction_policy_name: By default, a full Fresh probe rejects new
            IDs. LRU_EVICTION lets writes replace older Fresh rows only.
        detach_fallback: when True, the sharded lookup, while gradients are
            enabled, detaches the embedding of an ID that does not own its slot:
            a fallback onto another ID's slot, or with disable_fallback a miss
            read from row 0. The ID sends that row a zero gradient; a stateful
            optimizer, e.g. one with momentum or weight decay, may still step the
            row. Requires no_bag and no opt-in. With the TBE writeback prehook,
            which keeps one of the lookups that hit a row, a detached lookup kept
            instead of the owner's drops the owner's update that step.

    Example::
        module = HashZchManagedCollisionModule(...)
        module(features)
    """

    _evicted_indices: List[torch.Tensor]

    IDENTITY_BUFFER: str = "_hash_zch_identities"
    METADATA_BUFFER: str = "_hash_zch_metadata"
    BUCKET_BUFFER: str = "_hash_zch_bucket"
    RUNTIME_META_BUFFER: str = "_hash_zch_runtime_meta"

    def __init__(
        self,
        zch_size: int,
        device: torch.device,
        total_num_buckets: int,
        max_probe: int = 128,
        input_hash_size: int = 0,
        output_segments: Optional[List[int]] = None,
        is_inference: bool = False,
        name: Optional[str] = None,
        tb_logging_frequency: int = 0,
        eviction_policy_name: Optional[HashZchEvictionPolicyName] = None,
        eviction_config: Optional[HashZchEvictionConfig] = None,
        inference_dispatch_div_train_world_size: bool = False,
        start_bucket: int = 0,
        end_bucket: Optional[int] = None,
        opt_in_prob: int = -1,
        percent_reserved_slots: float = 0,
        disable_fallback: bool = False,
        track_id_freq: bool = False,
        read_only_suffix: str = "_readonly",
        enable_per_feature_lookups: bool = False,
        no_bag: bool = False,
        write_runtime_meta_dim: int = 0,
        persist_hash_zch_bucket: bool = True,
        long_dtype: bool = True,
        deduplicate_input_ids: bool = False,
        percent_fresh_region: float = 0,
        fresh_eviction_policy_name: Optional[HashZchEvictionPolicyName] = None,
        detach_fallback: bool = False,
    ) -> None:
        assert (
            not detach_fallback or no_bag
        ), "detach_fallback requires no_bag: a pooled lookup has no row per ID to detach"
        # With opt-in, opted-out IDs and fallbacks both go to the reserved slots,
        # which no ID owns: detaching them would leave those rows untrained.
        assert (
            not detach_fallback or opt_in_prob == -1
        ), "detach_fallback is incompatible with opt-in; opt_in_prob must be -1"
        if output_segments is None:
            assert (
                zch_size % total_num_buckets == 0
            ), f"please pass output segments if not uniform buckets {zch_size=}, {total_num_buckets=}"
            output_segments = [
                (zch_size // total_num_buckets) * bucket
                for bucket in range(total_num_buckets + 1)
            ]

        super().__init__(
            device=device,
            output_segments=output_segments,
            skip_state_validation=True,  # avoid peristent buffers for TGIF Puslishing
        )

        self._zch_size: int = zch_size
        self._output_segments: List[int] = output_segments
        self._start_bucket: int = start_bucket
        self._end_bucket: int = (
            end_bucket if end_bucket is not None else total_num_buckets
        )
        self._output_global_offset_tensor: Optional[torch.Tensor] = None
        if output_segments[start_bucket] > 0:
            self._output_global_offset_tensor = torch.tensor(
                [output_segments[start_bucket]],
                dtype=torch.int64,
                device=device if device.type != "meta" else torch.device("cpu"),
            )

        self._device: torch.device = device
        self._input_hash_size: int = input_hash_size
        self._is_inference: bool = is_inference
        self._is_intrainer_bulk_eval: bool = False
        self._name: Optional[str] = name
        self._tb_logging_frequency: int = tb_logging_frequency
        self._scalar_logger: Optional[ScalarLogger] = None
        self._eviction_policy_name_copy: Optional[HashZchEvictionPolicyName] = (
            eviction_policy_name
        )
        self._eviction_policy_name: Optional[HashZchEvictionPolicyName] = (
            self._eviction_policy_name_copy
        )
        self._eviction_config: Optional[HashZchEvictionConfig] = eviction_config
        self._eviction_module: Optional[HashZchEvictionModule] = (
            HashZchEvictionModule(
                policy_name=self._eviction_policy_name,
                device=self._device,
                config=self._eviction_config,
            )
            if self._eviction_policy_name is not None and self.training
            else None
        )
        self._opt_in_prob: int = opt_in_prob
        self._write_runtime_meta_dim: int = write_runtime_meta_dim
        assert (
            percent_reserved_slots >= 0 and percent_reserved_slots < 100
        ), "percent_reserved_slots must be in [0, 100)"
        self._percent_reserved_slots: float = percent_reserved_slots
        if self._opt_in_prob > 0:
            assert (
                self._percent_reserved_slots > 0
            ), "percent_reserved_slots must be positive when opt_in_prob is positive"
        self._disable_fallback: bool = disable_fallback
        self._track_id_freq: bool = track_id_freq
        assert not (
            self._track_id_freq and self._write_runtime_meta_dim > 0
        ), f"_hash_zch_runtime_meta is used for either tracking id frequency or saving custom metadata, but not both. Got {self._track_id_freq=} and {self._write_runtime_meta_dim=}."
        self._deduplicate_input_ids: bool = deduplicate_input_ids
        if self._deduplicate_input_ids:
            assert (
                self._eviction_policy_name_copy
                == HashZchEvictionPolicyName.LRU_EVICTION
            ), "deduplicate_input_ids currently supports only LRU eviction"
            assert (
                self._opt_in_prob == -1
            ), "deduplicate_input_ids does not support probabilistic opt-in"
            assert not self._track_id_freq, (
                "deduplicate_input_ids cannot preserve per-occurrence ID frequency "
                "tracking"
            )
            assert (
                self._write_runtime_meta_dim == 0
            ), "deduplicate_input_ids does not support custom runtime metadata"
        if torch.jit.is_scripting() or self._is_inference or self._name is None:
            self._tb_logging_frequency = 0

        if self._tb_logging_frequency > 0 and self._device.type != "meta":
            assert self._name is not None
            self._scalar_logger = self._create_scalar_logger()
        else:
            logger.info(
                f"ScalarLogger is disabled because {self._tb_logging_frequency=} and {self._device.type=}"
            )

        self._long_dtype = long_dtype
        identities, metadata = self._create_zch_buffer(
            size=self._zch_size,
            support_evict=self._eviction_module is not None,
            device=self._device,
            long_type=self._long_dtype,
        )

        self._hash_zch_identities = torch.nn.Parameter(identities, requires_grad=False)
        self.register_buffer(HashZchManagedCollisionModule.METADATA_BUFFER, metadata)
        self._hash_zch_runtime_meta: Optional[torch.Tensor] = None
        if self._track_id_freq:
            self._hash_zch_runtime_meta = torch.nn.Parameter(
                torch.zeros(
                    (self._zch_size, 1), dtype=torch.int64, device=self._device
                ),
                requires_grad=False,
            )

        if self._write_runtime_meta_dim > 0:
            # Used to save custom metadata for each ID. For example, we can save the another paired ID of each ID in this tensor. If self._write_runtime_meta_dim is 2, it means we save two additional features for a given ID in idenitiy tensor.
            # Only support int64 dtype for now, but we can extend to float features by torch.view().
            self._hash_zch_runtime_meta = torch.nn.Parameter(
                torch.zeros(
                    (self._zch_size, self._write_runtime_meta_dim),
                    dtype=torch.int64,
                    device=self._device,
                ),
                requires_grad=False,
            )
        self._max_probe = max_probe
        self._buckets = total_num_buckets
        self._persist_hash_zch_bucket: bool = persist_hash_zch_bucket
        self.register_buffer(
            HashZchManagedCollisionModule.BUCKET_BUFFER,
            torch.tensor([[total_num_buckets]]),
            persistent=persist_hash_zch_bucket,
        )
        # Do not need to store in buffer since this is created and consumed
        # at each step https://fburl.com/code/axzimmbx
        self._evicted_indices = []

        # do not pass device, so its initialized on default physical device ('meta' will result in silent failure)
        size_per_rank = torch.diff(
            torch.tensor(self._output_segments, dtype=torch.int64)
        )

        self.input_mapper: torch.nn.Module = TrainInputMapper(
            input_hash_size=self._input_hash_size,
            total_num_buckets=total_num_buckets,
            size_per_rank=size_per_rank,
            train_rank_offsets=torch.tensor(
                torch.ops.fbgemm.asynchronous_exclusive_cumsum(size_per_rank)
            ),
            # be consistent with https://fburl.com/code/p4mj4mc1
            inference_dispatch_div_train_world_size=inference_dispatch_div_train_world_size,
            name=self._name,
        )

        if self._is_inference is True:
            self.reset_inference_mode()

        self._read_only_suffix: str = read_only_suffix
        self._enable_per_feature_lookups: bool = enable_per_feature_lookups
        self._no_bag = no_bag
        self._detach_fallback: bool = bool(detach_fallback)

        self._percent_fresh_region: float = percent_fresh_region
        self._main_size: Optional[int] = None
        self._fresh_size: Optional[int] = None
        if self._percent_fresh_region != 0:
            self._main_size, self._fresh_size = self._compute_region_split(
                size_per_rank
            )
        assert fresh_eviction_policy_name in (
            None,
            HashZchEvictionPolicyName.LRU_EVICTION,
        ), f"fresh_eviction_policy_name must be None or LRU_EVICTION, got {fresh_eviction_policy_name}"
        assert (
            fresh_eviction_policy_name is None or self._percent_fresh_region > 0
        ), "fresh_eviction_policy_name needs a Region Split (percent_fresh_region > 0)"
        # Kept by inference mode, which clears _eviction_policy_name. The
        # kernel flag is what fresh_region_write passes to the kernel.
        self._fresh_eviction_policy_name: Optional[HashZchEvictionPolicyName] = (
            fresh_eviction_policy_name
        )
        self._fresh_eviction_policy: int = get_kernel_from_policy(
            fresh_eviction_policy_name
        )
        # Fresh LRU score of each slot, sized on first use (see _fresh_region_scores).
        # Kept off meta: a published model has no weight to load a meta buffer from.
        self.register_buffer(
            "_hash_zch_fresh_metadata",
            torch.empty(
                (0, 1),
                dtype=torch.int32,
                device=(
                    self._device if self._device.type != "meta" else torch.device("cpu")
                ),
            ),
            persistent=False,
        )
        if fresh_eviction_policy_name is not None:
            self._register_load_state_dict_pre_hook(
                self._reset_fresh_scores_load_state_dict_pre_hook, with_module=True
            )

        logger.info(
            f"HashZchManagedCollisionModule: {self._name=}, {self.device=}, "
            f"{self._zch_size=}, {self._input_hash_size=}, {self._max_probe=}, "
            f"{self._is_inference=}, {self._tb_logging_frequency=}, "
            f"{self._eviction_policy_name=}, {self._eviction_config=}, "
            f"{self._buckets=}, {self._start_bucket=}, {self._end_bucket=}, "
            f"{self._output_global_offset_tensor=}, {self._output_segments=}, "
            f"{inference_dispatch_div_train_world_size=}, "
            f"{self._opt_in_prob=}, {self._percent_reserved_slots=}, {self._disable_fallback=}, "
            f"{self._track_id_freq=}, {self._read_only_suffix=}, {self._enable_per_feature_lookups=}, "
            f"{self._no_bag=}, {self._write_runtime_meta_dim=}, "
            f"{self._persist_hash_zch_bucket=}, {self._deduplicate_input_ids=}, "
            f"{self._long_dtype=}, {self._percent_fresh_region=}, "
            f"{self._main_size=}, {self._fresh_size=}, {self._detach_fallback=}"
        )

    def _create_zch_buffer(
        self,
        size: int,
        support_evict: bool,
        device: torch.device,
        long_type: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.fbgemm.create_zch_buffer(
            size=size,
            support_evict=support_evict,
            device=device,
            long_type=long_type,
        )

    def _zero_collision_hash(
        self,
        input: torch.Tensor,
        identities: torch.Tensor,
        max_probe: int,
        circular_probe: bool,
        exp_hours: int,
        readonly: bool,
        local_sizes: Optional[torch.Tensor],
        offsets: Optional[torch.Tensor],
        metadata: Optional[torch.Tensor],
        output_on_uvm: bool,
        disable_fallback: bool,
        _modulo_identity_DPRECATED: bool,
        input_metadata: Optional[torch.Tensor],
        eviction_threshold: int,
        eviction_policy: int,
        opt_in_prob: int,
        num_reserved_slots: int,
        opt_in_rands: Optional[torch.Tensor],
        runtime_meta: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return torch.ops.fbgemm.zero_collision_hash(
            input=input,
            identities=identities,
            max_probe=max_probe,
            circular_probe=circular_probe,
            exp_hours=exp_hours,
            readonly=readonly,
            local_sizes=local_sizes,
            offsets=offsets,
            metadata=metadata,
            output_on_uvm=output_on_uvm,
            disable_fallback=disable_fallback,
            _modulo_identity_DPRECATED=_modulo_identity_DPRECATED,
            input_metadata=input_metadata,
            eviction_threshold=eviction_threshold,
            eviction_policy=eviction_policy,
            opt_in_prob=opt_in_prob,
            num_reserved_slots=num_reserved_slots,
            opt_in_rands=opt_in_rands,
            runtime_meta=runtime_meta,
        )

    def _create_scalar_logger(self) -> ScalarLogger:
        assert self._name is not None
        return ScalarLogger(
            name=self._name,
            zch_size=self._zch_size,
            frequency=self._tb_logging_frequency,
            start_bucket=self._start_bucket,
            num_buckets_per_rank=self._end_bucket - self._start_bucket,
            num_reserved_slots_per_bucket=self.get_reserved_slots_per_bucket(),
            device=self._device,
            disable_fallback=self._disable_fallback,
        )

    @property
    def device(self) -> torch.device:
        return _get_device(self._hash_zch_identities)

    @property
    def max_probe(self) -> int:
        return self._max_probe

    @property
    def disable_fallback(self) -> bool:
        return self._disable_fallback

    @property
    def detach_fallback(self) -> bool:
        return self._detach_fallback

    def owned_mask(
        self, values: torch.Tensor, remapped_ids: torch.Tensor
    ) -> torch.Tensor:
        """True where an ID owns its slot, False where it missed or fell back onto a
        slot another ID owns. Call it after remap(), which inserts.

        Args:
            values: the IDs passed to remap().
            remapped_ids: their slots in this module's local table, every one a
                valid index: remap()'s output less the output offset, as the
                sharded compute() returns them.
        """
        mapped_values, _, _ = self.input_mapper(values=values)
        return self._owns_slot(mapped_ids=mapped_values, remapped_ids=remapped_ids)

    def _owns_slot(
        self, mapped_ids: torch.Tensor, remapped_ids: torch.Tensor
    ) -> torch.Tensor:
        return torch.flatten(self._hash_zch_identities).data[remapped_ids] == mapped_ids

    @property
    def eviction_flag(self) -> int:
        return get_kernel_from_policy(self._eviction_policy_name)

    def buckets(self) -> int:
        return self._buckets

    @property
    def is_sharded(self) -> bool:
        # For sharded hash mc module, the buckets are split across multiple ranks.
        return (self._end_bucket - self._start_bucket) < self._buckets

    def _compute_region_split(self, size_per_rank: torch.Tensor) -> Tuple[int, int]:
        assert (
            0 < self._percent_fresh_region < 100
        ), f"percent_fresh_region must be in (0, 100), got {self._percent_fresh_region}"
        assert (
            self._disable_fallback
        ), "percent_fresh_region requires disable_fallback=True; otherwise a full Main region falls back into the Fresh tail"
        assert (
            self._opt_in_prob == -1
        ), "percent_fresh_region is incompatible with opt-in; opt_in_prob must be -1"
        unique = torch.unique(size_per_rank[self._start_bucket : self._end_bucket])
        assert (
            unique.numel() == 1
        ), "cannot split non-uniform buckets into main/fresh regions"
        bucket_size = int(unique.item())
        fresh_size = math.floor(bucket_size * self._percent_fresh_region / 100)
        main_size = bucket_size - fresh_size
        assert fresh_size > 0 and main_size > 0, (
            f"percent_fresh_region={self._percent_fresh_region} with bucket_size={bucket_size} "
            f"yields ({main_size}, {fresh_size}); both regions must be non-empty"
        )
        return main_size, fresh_size

    def _region_window(
        self,
        local_sizes: Optional[torch.Tensor],
        offsets: Optional[torch.Tensor],
        is_fresh: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Restrict placement to the target Main or Fresh region within each bucket.
        main_size = self._main_size
        fresh_size = self._fresh_size
        assert main_size is not None and fresh_size is not None
        assert local_sizes is not None and offsets is not None
        region_size = fresh_size if is_fresh else main_size
        region_offsets = offsets + main_size if is_fresh else offsets
        return torch.full_like(local_sizes, region_size), region_offsets

    def _region_read(
        self,
        values: torch.Tensor,
        local_sizes: torch.Tensor,
        offsets: torch.Tensor,
        is_fresh: bool,
    ) -> torch.Tensor:
        # Read-only probe confined to one (Main or Fresh) region window via
        # local_sizes/offsets; write-side kernel args are unused, passed as
        # neutral values.
        region_sizes, region_offsets = self._region_window(
            local_sizes, offsets, is_fresh=is_fresh
        )
        # The hash meta kernel returns its input object as the slot tensor.
        # Give each probe a distinct view so export cannot substitute its slots
        # for the original IDs or conflate the two outputs. No data is copied.
        remapped_ids, _ = self._zero_collision_hash(
            input=values.view_as(values),
            identities=self._hash_zch_identities,
            max_probe=self._max_probe,
            circular_probe=True,
            exp_hours=-1,  # deprecated, always -1
            readonly=True,
            local_sizes=region_sizes,
            offsets=region_offsets,
            metadata=None,
            output_on_uvm=False,
            disable_fallback=True,  # A miss must return -1, not a fallback slot.
            _modulo_identity_DPRECATED=False,  # deprecated, always False
            input_metadata=None,
            eviction_threshold=-1,
            eviction_policy=0,
            opt_in_prob=-1,
            num_reserved_slots=-1,
            opt_in_rands=None,
            runtime_meta=None,
        )
        return remapped_ids

    def _fresh_wins_read(
        self,
        values: torch.Tensor,
        local_sizes: Optional[torch.Tensor],
        offsets: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # With Fresh empty every id misses, so this reduces to a Main-only read.
        assert local_sizes is not None and offsets is not None
        fresh_ids = self._region_read(values, local_sizes, offsets, is_fresh=True)
        # Keep the probe shapes independent of the hit pattern. Boolean indexing
        # would compact the misses and synchronize with the host on CUDA.
        main_ids = self._region_read(values, local_sizes, offsets, is_fresh=False)
        return torch.where(fresh_ids == -1, main_ids, fresh_ids)

    def _current_minute(self, values: torch.Tensor) -> torch.Tensor:
        """The clock of Fresh LRU eviction: the current epoch minute, a 0-dim
        int64 tensor. The default reads ``time.time()``, which eager mode and
        FX graphs run but TorchScript cannot compile; to script the module,
        override this with a scriptable clock wrapped by ``torch.fx.wrap`` that
        takes ``values``."""
        return _wall_clock_minute(values)

    def fresh_region_write(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Insert ``values`` into the Fresh region of their buckets, in training
        or inference mode.

        This is the only way to write the Fresh region, and it never writes or
        evicts Main. Main-region inserts go through ``remap`` in training mode,
        which confines them to Main.

        A value already in Fresh keeps its slot; otherwise it takes a free Fresh
        slot within ``max_probe`` of its hash. When there is none:

        - without ``fresh_eviction_policy_name``, the value gets -1;
        - with ``LRU_EVICTION``, it evicts the slot in that window written in
          the earliest minute, per ``_current_minute``. Slots written in the
          current minute are not evicted, so a value whose window holds only
          those gets -1. Callers must handle -1.

        Recency is per minute and counts writes only; lookups do not refresh
        it. If the clock goes back, slots written at the later time are not
        evicted until it catches up. Callers must not run writes concurrently.
        A concurrent lookup may read a reused slot's old row until the caller
        rewrites it.

        Args:
            values: Ids to insert.

        Returns:
            The identity-table slot of each value (-1 for a value that found
            no slot), and the distinct evicted slots.
        """
        assert (
            self._percent_fresh_region > 0
        ), "fresh_region_write needs a Region Split (percent_fresh_region > 0)"
        fresh_size = self._fresh_size
        assert fresh_size is not None
        output_offset = self._output_global_offset_tensor
        if output_offset is not None:
            output_offset, _ = _tensor_may_to_device(output_offset, self.device)
        values, _ = _tensor_may_to_device(values, self.device)
        values, local_sizes, offsets = self.input_mapper(
            values=values,
            output_offset=output_offset,
        )
        fresh_sizes, fresh_offsets = self._region_window(
            local_sizes, offsets, is_fresh=True
        )
        fresh_metadata: Optional[torch.Tensor] = None
        input_metadata: Optional[torch.Tensor] = None
        eviction_threshold = -1
        with torch.no_grad():
            if self._fresh_eviction_policy == 1:
                write_minute = self._current_minute(values)
                main_size = self._main_size
                assert main_size is not None
                fresh_metadata = _fresh_region_scores(
                    self._hash_zch_identities,
                    self._hash_zch_fresh_metadata,
                    main_size,
                    fresh_size,
                    write_minute,
                )
                input_metadata = torch.zeros_like(values, dtype=torch.int32) + (
                    write_minute - 1
                )
                eviction_threshold = 2**31 - 1
            slots, evictions = self._zero_collision_hash(
                input=values,
                identities=self._hash_zch_identities,
                max_probe=self._max_probe,
                circular_probe=True,
                exp_hours=-1,  # deprecated, always -1
                # In inference mode the identity table is normally readonly:
                # remap only looks ids up and never inserts. Fresh is the
                # exception: it lets a deployed model take in new ids between
                # checkpoint loads, so this call writes in both training and
                # inference mode.
                readonly=False,
                local_sizes=fresh_sizes,
                offsets=fresh_offsets,
                metadata=fresh_metadata,
                output_on_uvm=False,
                disable_fallback=True,  # Never write a new row to a colliding slot.
                _modulo_identity_DPRECATED=False,  # deprecated, always False
                input_metadata=input_metadata,
                eviction_threshold=eviction_threshold,
                eviction_policy=self._fresh_eviction_policy,
                opt_in_prob=-1,
                num_reserved_slots=self.get_reserved_slots_per_bucket(),
                opt_in_rands=None,
                runtime_meta=None,
            )
            # As in remap: custom runtime metadata follows its identity, so a
            # reused slot starts with none.
            runtime_meta = self._hash_zch_runtime_meta
            if (
                self._write_runtime_meta_dim > 0
                and runtime_meta is not None
                and evictions is not None
            ):
                runtime_meta.data.index_fill_(0, evictions, 0)
            return slots, evictions

    @staticmethod
    def _reset_fresh_scores_load_state_dict_pre_hook(
        module: "HashZchManagedCollisionModule",
        state_dict: Dict[str, Any],
        prefix: str,
        *args: Any,
    ) -> None:
        # The loaded identities may differ from those the scores belong to.
        metadata = module._hash_zch_fresh_metadata
        torch.ops.aten.set_(metadata, metadata.new_empty((0, 1)))

    # TODO: This is hacky as we are using parameters to go through publishing.
    # Can remove once working out buffer solution.
    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        yield from super().named_buffers(prefix, recurse, remove_duplicate)
        identity_key: str = HashZchManagedCollisionModule.IDENTITY_BUFFER
        runtime_buffer_key: str = HashZchManagedCollisionModule.RUNTIME_META_BUFFER
        if prefix:
            identity_key = f"{prefix}.{identity_key}"
            runtime_buffer_key = f"{prefix}.{runtime_buffer_key}"
        yield (identity_key, self._hash_zch_identities.data)
        if self._track_id_freq:
            # pyrefly: ignore[missing-attribute]
            yield (runtime_buffer_key, self._hash_zch_runtime_meta.data)

    def validate_state(self) -> None:
        raise NotImplementedError()

    def _set_eval_mode_impl(self) -> None:
        # self.eval() sets self.training = false
        self.eval()
        self._is_inference = True
        self._evicted_indices = []
        # disable eviction
        self._eviction_policy_name = None
        self._eviction_module = None

    @staticmethod
    def _reset_inference_mode_load_state_dict_pre_hook(
        module: "HashZchManagedCollisionModule",
        state_dict: Dict[str, Any],
        prefix: str,
        *args: Any,
    ) -> None:
        logger.info("HashZchManagedCollisionModule loading state dict")
        # We store the full identity in checkpoint and predictor, cut it at inference loading
        if not module._is_inference or module._is_intrainer_bulk_eval:
            return
        if "_hash_zch_metadata" in state_dict:
            del state_dict["_hash_zch_metadata"]

    def reset_inference_mode(
        self,
    ) -> None:
        """Enter publishing inference mode and discard training-only metadata."""
        logger.info("HashZchManagedCollisionModule resetting inference mode")
        self._is_intrainer_bulk_eval = False
        self._set_eval_mode_impl()
        self._hash_zch_metadata = None
        self._register_load_state_dict_pre_hook(
            self._reset_inference_mode_load_state_dict_pre_hook, with_module=True
        )

    def reset_intrainer_bulk_eval_mode(self) -> None:
        """Enter reversible read-only evaluation without discarding metadata."""
        logger.info(
            "HashZchManagedCollisionModule resetting to intrainer bulk eval mode"
        )
        if (
            self._eviction_policy_name_copy is not None
            and self._hash_zch_metadata is None
        ):
            raise RuntimeError(
                "Cannot enter reversible in-trainer bulk evaluation after "
                "reset_inference_mode() discarded the eviction metadata."
            )
        self._is_intrainer_bulk_eval = True
        self._set_eval_mode_impl()

    def _restore_eviction_metadata_buffer(self) -> None:
        if (
            self._eviction_policy_name_copy is None
            or self._hash_zch_metadata is not None
        ):
            return
        self._hash_zch_metadata = torch.full(
            (self._zch_size, 1),
            -1,
            dtype=torch.int32,
            device=self.device,
        )

    def reset_training_mode(
        self,
    ) -> None:
        logger.info("HashZchManagedCollisionModule resetting to training mode")
        if (
            self._eviction_policy_name_copy is not None
            and self._hash_zch_metadata is None
        ):
            raise RuntimeError(
                "Cannot restore eviction-enabled training after "
                "reset_inference_mode() discarded the eviction metadata. Use "
                "reset_intrainer_bulk_eval_mode() for reversible evaluation."
            )
        self._is_intrainer_bulk_eval = False
        self._is_inference = False
        self.train()
        self._device = self.device
        self._eviction_policy_name = self._eviction_policy_name_copy
        self._eviction_module = (
            HashZchEvictionModule(
                policy_name=self._eviction_policy_name,
                device=self.device,
                config=self._eviction_config,
            )
            if self._eviction_policy_name is not None
            else None
        )

    def preprocess(
        self,
        features: Dict[str, JaggedTensor],
    ) -> Dict[str, JaggedTensor]:
        return features

    def evict(self) -> Optional[torch.Tensor]:
        if len(self._evicted_indices) == 0:
            return None
        out = torch.unique(torch.cat(self._evicted_indices))
        self._evicted_indices = []
        return (
            out + self._output_global_offset_tensor
            if self._output_global_offset_tensor
            else out
        )

    def profile(
        self,
        features: Dict[str, JaggedTensor],
    ) -> Dict[str, JaggedTensor]:
        return features

    def get_reserved_slots_per_bucket(self) -> int:
        if self._opt_in_prob == -1:
            return -1

        return math.floor(
            self._zch_size
            * self._percent_reserved_slots
            / 100
            / (self._end_bucket - self._start_bucket)
        )

    def _assert_identity_dtype_matches_input(
        self,
        feature_name: str,
        values: torch.Tensor,
    ) -> None:
        """Reject a KJT whose dtype disagrees with the identity buffer."""
        if torch.jit.is_scripting() or not isinstance(values, torch.Tensor):
            # Skip under torchscript or fx tracing
            return
        # Note that FBGEMM kernel accepts that int64 input with int32 identities,
        # but not the reverse. In the former scenario, it folds the inputs to
        # be `% MAX_INT32``. To avoid this silent property, we throw
        # an explicit error, and tell the user to set flag explicitly.
        if values.dtype == self._hash_zch_identities.dtype:
            return
        raise ValueError(
            f"HashZchManagedCollisionModule[{self._name}]: feature "
            f"'{feature_name}' has values of dtype {values.dtype}, but the identity "
            f"buffer is {self._hash_zch_identities.dtype}. These must match. Set "
            f"long_dtype={values.dtype == torch.int64} to match the input, or cast "
            f"the input to {self._hash_zch_identities.dtype}, or reach out to "
            f"TorchRec oncall"
        )

    def remap(
        self,
        features: Dict[str, JaggedTensor],
        mutate_miss_lengths: bool = True,
        write_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, JaggedTensor]:
        readonly: bool = False
        if self._output_global_offset_tensor is not None:
            self._output_global_offset_tensor, _ = _tensor_may_to_device(
                self._output_global_offset_tensor, self.device
            )

        metadata: Optional[torch.Tensor] = None
        if self.training:
            metadata = self._hash_zch_metadata
        else:
            readonly = True

        # _evicted_indices will be reset in evict(): https://fburl.com/code/r3fxcs1y
        assert len(self._evicted_indices) == 0

        # `torch.no_grad()` Annotatin prevents torchscripting `JaggedTensor` for some reason...
        with torch.no_grad():
            remapped_features: Dict[str, JaggedTensor] = {}
            identities_0 = (
                self._hash_zch_identities.data.clone()
                if self._tb_logging_frequency > 0
                else None
            )
            metadata_0 = (
                self._hash_zch_metadata.data.clone()
                if self._tb_logging_frequency > 0
                and self._hash_zch_metadata is not None
                else None
            )
            for name, feature in features.items():
                if name.lower().endswith(self._read_only_suffix):
                    overwrite_readonly = True
                    overwrite_metadata = None
                else:
                    overwrite_readonly = readonly
                    overwrite_metadata = metadata
                values = feature.values()
                self._assert_identity_dtype_matches_input(name, values)

                input_metadata: Optional[torch.Tensor] = None
                eviction_threshold: int = -1
                if self._eviction_module is not None:
                    input_metadata, eviction_threshold = self._eviction_module(feature)
                    if input_metadata is not None:
                        input_metadata, _ = _tensor_may_to_device(
                            input_metadata, self.device
                        )

                values, orig_device = _tensor_may_to_device(values, self.device)
                reverse_indices: Optional[torch.Tensor] = None
                if self._deduplicate_input_ids and not overwrite_readonly:
                    # LRU scores use one TTL and are identical within a remap call.
                    values, reverse_indices, input_metadata = _deduplicate_lru_inputs(
                        values, input_metadata
                    )

                values, local_sizes, offsets = self.input_mapper(
                    values=values,
                    output_offset=self._output_global_offset_tensor,
                )

                # self._opt_in_prob == 100 means reserved slots are used as always-on table
                # we do not need to generate opt_in_rands, and assign it to None
                opt_in_rands = (
                    (torch.rand_like(values, dtype=torch.float) * 100).to(torch.int32)
                    if self._opt_in_prob > 0
                    and self._opt_in_prob < 100
                    and self.training
                    else None
                )

                num_reserved_slots: int = self.get_reserved_slots_per_bucket()
                if overwrite_readonly and self._percent_fresh_region > 0:
                    remapped_ids = self._fresh_wins_read(values, local_sizes, offsets)
                    evictions = None
                else:
                    # A mutating lookup owns Main even when Fresh shadows the ID.
                    if self._percent_fresh_region > 0:
                        local_sizes, offsets = self._region_window(
                            local_sizes, offsets, is_fresh=False
                        )
                    remapped_ids, evictions = self._zero_collision_hash(
                        input=values,
                        identities=self._hash_zch_identities,
                        max_probe=self._max_probe,
                        circular_probe=True,
                        exp_hours=-1,  # deprecated, always -1
                        readonly=overwrite_readonly,
                        local_sizes=local_sizes,
                        offsets=offsets,
                        metadata=overwrite_metadata,
                        # Use self._is_inference to turn on writing to pinned
                        # CPU memory directly. But may not have perf benefit.
                        output_on_uvm=False,  # self._is_inference,
                        disable_fallback=self._disable_fallback,
                        _modulo_identity_DPRECATED=False,  # deprecated, always False
                        input_metadata=input_metadata,
                        eviction_threshold=eviction_threshold,
                        eviction_policy=self.eviction_flag,
                        opt_in_prob=self._opt_in_prob,
                        num_reserved_slots=num_reserved_slots,
                        opt_in_rands=opt_in_rands,
                        # When we use _hash_zch_runtime_meta to save custom metadata, don't pass _hash_zch_runtime_meta to the kernel.
                        # runtime_meta is managed externally via update_runtime_meta()
                        # and should not be incremented by the kernel.
                        runtime_meta=(
                            None
                            if self._write_runtime_meta_dim > 0
                            else self._hash_zch_runtime_meta
                        ),
                    )
                if reverse_indices is not None:
                    values = torch.index_select(values, 0, reverse_indices)
                    remapped_ids = torch.index_select(remapped_ids, 0, reverse_indices)
                # Evictions name physical slots, so they must remain deduplicated.
                # Zero out runtime_meta at evicted slots so it follows
                # the same eviction behavior as the identity tensor.
                if (
                    self._write_runtime_meta_dim > 0
                    and self._hash_zch_runtime_meta is not None
                    and evictions is not None
                    and evictions.numel() > 0
                ):
                    self._hash_zch_runtime_meta.data[evictions] = 0
                # Update runtime_meta with write weights after remap.
                # remapped_ids are local here (before global offset is added).
                # Only works without enabling per feature look-up.
                if write_weights is not None:
                    self.update_runtime_meta(values, remapped_ids, write_weights)
                lengths: torch.Tensor = feature.lengths()
                offsets: Optional[torch.Tensor] = feature.offsets()
                hit_indices: torch.Tensor = remapped_ids != -1
                if self._disable_fallback:
                    # Only works on GPU when read only is true.
                    if self._no_bag:
                        remapped_ids = torch.where(
                            hit_indices,
                            remapped_ids,
                            0,
                        )
                    else:
                        remapped_ids = remapped_ids[hit_indices]
                    if mutate_miss_lengths:
                        if self.is_sharded:
                            # Re-compute lengths by counting hits per sample using vectorized segment_sum, as we need to skip lengths that are mapped in other ranks in this sharded module.
                            # This is necessary because in distributed (Row-Wise sharded) execution,
                            # lengths has shape [global_batch_size] while hit_indices has shape [local_num_ids]
                            lengths = _compute_lengths_from_hits(lengths, hit_indices)
                        else:
                            lengths = torch.masked_fill(lengths, ~hit_indices, 0)
                        # Set offsets to None such that it can be re-calculated in KJT when needed.
                        offsets = None
                if self._scalar_logger is not None:
                    assert identities_0 is not None
                    self._scalar_logger.update(
                        identities_0=identities_0,
                        identities_1=self._hash_zch_identities,
                        values=values,
                        # With disable_fallback the logger expects the hits only,
                        # which no_bag keeps in place among the misses mapped to 0.
                        remapped_ids=(
                            remapped_ids[hit_indices]
                            if self._disable_fallback and self._no_bag
                            else remapped_ids
                        ),
                        hit_indices=hit_indices,
                        evicted_emb_indices=evictions,
                        metadata=metadata_0,
                        eviction_config=self._eviction_config,
                    )

                output_global_offset_tensor = self._output_global_offset_tensor
                if output_global_offset_tensor is not None:
                    remapped_ids = remapped_ids + output_global_offset_tensor

                _append_eviction_indice(self._evicted_indices, evictions)
                remapped_ids, _ = _tensor_may_to_device(remapped_ids, orig_device)

                remapped_features[name] = JaggedTensor(
                    values=remapped_ids,
                    lengths=lengths,
                    offsets=offsets,
                    weights=feature.weights_or_none(),
                )

            if self._scalar_logger is not None:
                self._scalar_logger(
                    run_type="train" if self.training else "eval",
                    identities=self._hash_zch_identities.data,
                )

            return remapped_features

    def forward(
        self,
        features: Dict[str, JaggedTensor],
        mutate_miss_lengths: bool = True,
    ) -> Dict[str, JaggedTensor]:
        return self.remap(
            features,
            mutate_miss_lengths=mutate_miss_lengths,
        )

    def output_size(self) -> int:
        return self._zch_size

    def input_size(self) -> int:
        return self._input_hash_size

    def open_slots(self) -> torch.Tensor:
        return torch.tensor([0])

    def rebuild_with_output_id_range(
        self,
        output_id_range: Tuple[int, int],
        output_segments: Optional[List[int]] = None,
        device: Optional[torch.device] = None,
    ) -> "HashZchManagedCollisionModule":
        # rebuild should use existing output_segments instead of the input one and should not
        # recalculate since the output segments are calculated based on the original embedding
        # table size, total bucket number, which might not be available for the rebuild caller
        try:
            start_idx = self._output_segments.index(output_id_range[0])
            end_idx = self._output_segments.index(output_id_range[1])
        except ValueError:
            raise RuntimeError(
                f"Attempting to shard HashZchManagedCollisionModule, but rank {device} does not align with bucket boundaries;"
                + " please check if planner is aware of the bucket sizes per rank, and whether there is uneven buckets per rank. "
            )
        new_zch_size = output_id_range[1] - output_id_range[0]

        rebuilt_module = self.__class__(
            zch_size=new_zch_size,
            device=device or self.device,
            max_probe=self._max_probe,
            total_num_buckets=self._buckets,
            input_hash_size=self._input_hash_size,
            is_inference=self._is_inference,
            start_bucket=start_idx,
            end_bucket=end_idx,
            output_segments=self._output_segments,
            name=self._name,
            tb_logging_frequency=self._tb_logging_frequency,
            eviction_policy_name=self._eviction_policy_name_copy,
            eviction_config=self._eviction_config,
            opt_in_prob=self._opt_in_prob,
            percent_reserved_slots=self._percent_reserved_slots,
            disable_fallback=self._disable_fallback,
            track_id_freq=self._track_id_freq,
            read_only_suffix=self._read_only_suffix,
            enable_per_feature_lookups=self._enable_per_feature_lookups,
            no_bag=self._no_bag,
            write_runtime_meta_dim=self._write_runtime_meta_dim,
            persist_hash_zch_bucket=self._persist_hash_zch_bucket,
            deduplicate_input_ids=self._deduplicate_input_ids,
            long_dtype=self._long_dtype,
            percent_fresh_region=self._percent_fresh_region,
            fresh_eviction_policy_name=self._fresh_eviction_policy_name,
            detach_fallback=self._detach_fallback,
        )
        if self._is_intrainer_bulk_eval:
            rebuilt_module._restore_eviction_metadata_buffer()
            rebuilt_module.reset_intrainer_bulk_eval_mode()
        return rebuilt_module

    def lookup_runtime_meta(
        self,
        features: torch.Tensor,
        remapped_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert features.numel() == remapped_ids.numel()
        if self._hash_zch_runtime_meta is None:
            return torch.full_like(remapped_ids, -1)
        else:
            not_hit_indices_mask = self._hash_zch_identities[remapped_ids] != features
            metadata = torch.index_select(self._hash_zch_runtime_meta, 0, remapped_ids)
            # force the counter to be 0 for the ids not found in emb table.
            metadata[not_hit_indices_mask] = 0
            return metadata.reshape(-1)

    def lookup_custom_runtime_meta(
        self,
        remapped_ids: torch.Tensor,
    ) -> torch.Tensor:
        assert self._hash_zch_runtime_meta is not None
        return torch.index_select(self._hash_zch_runtime_meta, 0, remapped_ids)

    def update_runtime_meta(
        self,
        raw_ids: torch.Tensor,
        remapped_ids: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        """
        Update _hash_zch_runtime_meta at the remapped slot indices with the
        provided weights, but only for IDs that were actually inserted into
        the identity tensor.

        With disable_fallback=False, the kernel always returns a valid slot
        index, but the ID may not have been inserted (collision fallback).
        This method verifies insertion by checking that the identity tensor
        at the remapped slot matches the input ID (after input_mapper
        transformation). Only matching slots are updated.

        Eviction consistency: _hash_zch_runtime_meta is NOT passed to the
        FBGEMM zero_collision_hash kernel (to prevent the kernel from
        incrementing it as a frequency counter). Instead, eviction is handled
        explicitly in remap(): when the kernel evicts a slot, we zero out
        _hash_zch_runtime_meta at that slot. This ensures identity tensor
        and runtime_meta follow the same eviction behavior.

        Args:
            raw_ids: 1D tensor of input IDs (post input_mapper).
            remapped_ids: 1D tensor of remapped slot indices. Shape [N].
            weights: tensor of per-ID metadata. Shape [N] or [N, D].
                If 1D, reshaped to [N, 1].
        """
        if weights.dim() == 1:
            weights = weights.unsqueeze(1)

        if not self._disable_fallback:
            # With disable_fallback=False, the kernel always returns a valid
            # slot index, but the ID may not have been inserted (collision
            # fallback). Verify by checking that the identity tensor at the
            # remapped slot matches the input ID (after input_mapper).
            inserted_mask = self._owns_slot(
                mapped_ids=raw_ids, remapped_ids=remapped_ids
            )
        else:
            # A miss or a failed insert is -1, which would index the last slot.
            inserted_mask = remapped_ids >= 0
        # Filter to only successfully inserted IDs.
        remapped_ids = remapped_ids[inserted_mask]
        weights = weights[inserted_mask]

        assert self._hash_zch_runtime_meta is not None, (
            "_hash_zch_runtime_meta must be initialized before update. "
            "Shape should be set to [N, embedding_dim] during sharding."
        )
        # weights may be float if they are passed from training forward. Convert it to int64 via torch.view() without precision loss.
        self._hash_zch_runtime_meta.data[remapped_ids] = weights.view(
            self._hash_zch_runtime_meta.dtype
        )

    def get_indices_of_reserved_slots_per_bucket(self) -> Optional[torch.Tensor]:
        """Get the range of indices of reserved slots per bucket of identities."""
        num_slots = self.get_reserved_slots_per_bucket()

        if num_slots == -1:
            # If reserved slots isn't used.
            return None

        size = self.input_mapper._zch_size_per_training_rank  # length of buckets
        off = self.input_mapper._train_rank_offsets  # offsets of buckets
        indices = torch.cat(
            [
                # pyre-ignore[6]: ignore[no-matching-overload]
                torch.arange(
                    off[i] + size[i] - num_slots,  # pyre-ignore[26]
                    off[i] + size[i],  # pyre-ignore[26]
                    device=self.device,
                )
                for i in range(self._start_bucket, self._end_bucket)
            ]
        )
        if self._output_global_offset_tensor is not None:
            indices -= self._output_global_offset_tensor
        return indices

    def sync_identities(
        self,
        is_root_node: bool,
        num_replica_gp: int,
        replica_ranks: List[int],
        replica_pg: dist.ProcessGroup,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Syncs identities/metadata for 2D-sharding from all other replica nodes to root node.
        The root node then finds the best top K global indices for each rank and
        broadcasts them back to all other replica nodes. The local identities are then
        updated to be global identities.

        Args:
            is_root_node (bool): whether the current node is the root replica node
            num_replica_gp (int): number of replica groups
            replica_ranks (List[int]): list of global ranks in the replica group
            replica_pg (ProcessGroup): process group for the replica group

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                survived: Which local identities survived the sync/merging
                rank_to_global: Mapping from identities in rank i to the best identites_global
        """
        # Get all necessary tensors for ZCH
        identity_table = self._hash_zch_identities
        meta_table = self._hash_zch_metadata
        assert meta_table is not None

        # Gather all identities/metadata from all other replicas
        gathered_identities = None
        gathered_metadata = None
        if is_root_node:
            # If root-node, then gather all of the identities and metadata from all other replica nodes.
            gathered_identities = [
                torch.full_like(identity_table, -1) for _ in range(num_replica_gp)
            ]
            gathered_metadata = [
                torch.full_like(meta_table, -1) for _ in range(num_replica_gp)
            ]

        dist.gather(
            identity_table,
            gather_list=gathered_identities,
            dst=replica_ranks[0],
            group=replica_pg,
        )
        dist.gather(
            meta_table,
            gather_list=gathered_metadata,
            dst=replica_ranks[0],
            group=replica_pg,
        )

        # X_global are the 'final' identities/metadata after merging.
        identity_global = torch.full_like(identity_table, -1)
        metadata_global = torch.full_like(meta_table, -1)
        # num_reserved_slots needed to get correct hash positions.
        num_reserved_slots: int = self.get_reserved_slots_per_bucket()

        # The root node should grab the best top items from all other replica nodes
        if is_root_node:
            identity_global = identity_table.clone()
            metadata_global = meta_table.clone()
            for i in range(1, num_replica_gp):
                # Remove -1 due to potential insertion
                identities = gathered_identities[i].squeeze()  # pyre-ignore[58]
                indices = torch.where(identities != -1)[0]
                identities = identities[indices]
                metadata = gathered_metadata[i].squeeze()[indices]  # pyre-ignore[58]

                # Compute the local sizes and offsets for correct hash position!
                inds, local_sizes, offsets = self.input_mapper(
                    values=identities,
                    output_offset=self._output_global_offset_tensor,
                )

                # Grab the best top items by running `process_item_zch` onto root node identites
                _ = torch.ops.fbgemm.zero_collision_hash(
                    input=inds,
                    input_metadata=metadata,
                    identities=identity_global,
                    metadata=metadata_global,
                    max_probe=self.max_probe,
                    local_sizes=local_sizes,
                    offsets=offsets,
                    circular_probe=True,
                    output_on_uvm=False,
                    _modulo_identity_DPRECATED=False,
                    exp_hours=-1,
                    disable_fallback=True,
                    eviction_threshold=2**31 - 1,  # Always ensures eviction
                    eviction_policy=self.eviction_flag,
                    opt_in_prob=self._opt_in_prob,
                    num_reserved_slots=num_reserved_slots,  # Needed to get correct hash position
                )

        # All ranks waits until their corresponding root node finshes the syncing
        dist.barrier(group=replica_pg)

        # Perform broadcast from root node to all other replica nodes
        dist.broadcast(
            tensor=identity_global,
            src=replica_ranks[0],
            group=replica_pg,
        )
        dist.broadcast(
            tensor=metadata_global,
            src=replica_ranks[0],
            group=replica_pg,
        )

        # Remove -1
        inds = identity_table.squeeze()
        nonzero_ids = inds != -1
        inds = inds[nonzero_ids]

        # Compute local sizes and offsets for correct hash position
        inds, local_sizes, offsets = self.input_mapper(
            values=inds,
            output_offset=self._output_global_offset_tensor,
        )

        # Find mapping from rank i to the best top K global indices
        rank_to_global_exist, _ = torch.ops.fbgemm.zero_collision_hash(
            input=inds,
            identities=identity_global,
            max_probe=self.max_probe,
            local_sizes=local_sizes,
            offsets=offsets,
            circular_probe=True,
            output_on_uvm=False,
            _modulo_identity_DPRECATED=False,
            readonly=True,
            exp_hours=-1,
            disable_fallback=True,  # must be True here
            opt_in_prob=self._opt_in_prob,  # Needed to get correct hash position
            num_reserved_slots=num_reserved_slots,
        )
        rank_to_global = torch.full_like(identity_table.squeeze(), -1)
        rank_to_global[nonzero_ids] = rank_to_global_exist

        # If both identity_table and identity_global have -1, then
        #   rank_to_global will map all -1 to the same slot in identity_global
        #   that has -1. We ignore these by masking with `nonzero_ids` below,
        #   as they represent empty rows with no embedding data to move.
        found_in_global = rank_to_global != -1
        survived = nonzero_ids & found_in_global

        # Update the local table and its metadata
        identity_table.copy_(identity_global)
        meta_table.copy_(metadata_global)

        return survived, rank_to_global


@torch.fx.wrap
def _append_eviction_indice(
    evicted_indices: List[torch.Tensor],
    evictions: Optional[torch.Tensor],
) -> None:
    if evictions is not None and evictions.numel() > 0:
        evicted_indices.append(evictions)
