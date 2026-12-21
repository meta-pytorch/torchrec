#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import abc
import copy
import inspect
import itertools
import json
import logging
import os
import tempfile
import threading
import time
import types
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    FrozenSet,
    Generic,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
    TypeVar,
    Union,
)

import torch
import torch.distributed as dist
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_common import BoundsCheckMode
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    _next_copy_done_token,
    ComputeDevice,
    DenseTableBatchedEmbeddingBagsCodegen,
    EmbeddingLocation,
    PoolingMode,
    RESParams,
    SparseType,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from fbgemm_gpu.tbe.config import (  # @manual=//deeplearning/fbgemm/fbgemm_gpu:ssd_split_table_batched_embeddings_ops
    EmbeddingLocation as SSDEmbeddingLocation,
    PoolingMode as SSDPoolingMode,
)
from fbgemm_gpu.tbe.ssd import SSDTableBatchedEmbeddingBags

try:
    from fbgemm_gpu.tbe.ssd import get_cache_assoc
except ImportError:
    from fbgemm_gpu.tbe.ssd import ASSOC

    def get_cache_assoc(device: torch.device | int | None = None) -> int:
        del device
        return ASSOC


try:
    from fbgemm_gpu.tbe.ssd import BackendType, EvictionPolicy, KVZCHParams
except ImportError:
    # Track via _log_api_usage_once so we can quantify the callers still on
    # a pre-D103282820 fbgemm_gpu and remove this fallback once those base
    # layers roll forward.
    torch._C._log_api_usage_once(
        "torchrec.distributed.batched_embedding_kernel.import_failure.tbe_ssd_kvzch_types"
    )
    # Fallback for fbgemm_gpu < D103282820 (BackendType, EvictionPolicy,
    # KVZCHParams moved from split_table_batched_embeddings_ops_common
    # to tbe/ssd).
    from fbgemm_gpu.split_table_batched_embeddings_ops_common import (
        BackendType,
        EvictionPolicy,
        KVZCHParams,
    )
from fbgemm_gpu.tbe.ssd.utils.partially_materialized_tensor import (
    PartiallyMaterializedTensor,
)
from torch import nn
from torch.autograd.profiler import record_function
from torch.distributed._tensor import DTensor, Replicate, Shard as DTensorShard
from torchrec.distributed import utils as distributed_utils
from torchrec.distributed.comm import get_local_rank
from torchrec.distributed.composable.table_batched_embedding_slice import (
    TableBatchedEmbeddingSlice,
)
from torchrec.distributed.dp_fp32_grad import DpFp32GradDenseLookup
from torchrec.distributed.embedding_kernel import (
    _weight_init_on_cpu_from_config,
    _weights_may_be_off_plan_device,
    BaseEmbedding,
    create_virtual_sharded_tensors,
    create_virtual_table_local_metadata,
    get_state_dict,
)
from torchrec.distributed.embedding_types import (
    compute_kernel_to_embedding_location,
    DTensorMetadata,
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.fused_params import (
    FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER,
    fused_param_enable_fs_2d_async_allgather,
    get_embedding_table_index_type,
    get_embedding_table_offset_type,
    should_use_dp_fp32_grad,
)
from torchrec.distributed.shards_wrapper import LocalShardsWrapper
from torchrec.distributed.types import (
    LazyAwaitable,
    Shard,
    ShardedTensor,
    ShardedTensorMetadata,
    ShardingEnv,
    ShardingEnv2D,
    ShardingType,
    ShardMetadata,
    TensorProperties,
)
from torchrec.distributed.utils import (
    align_shard_metadata_to_device,
    append_prefix,
    infer_weight_chunk_sizes,
    none_throws,
)
from torchrec.modules.embedding_configs import (
    CountBasedEvictionPolicy,
    CountTimestampMixedEvictionPolicy,
    data_type_to_sparse_type,
    FeatureL2NormBasedEvictionPolicy,
    FeatureScoreBasedEvictionPolicy,
    NoEvictionPolicy,
    pooling_type_to_pooling_mode,
    TimestampBasedEvictionPolicy,
)
from torchrec.optim.fused import (
    EmptyFusedOptimizer,
    FusedOptimizer,
    FusedOptimizerModule,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

if TYPE_CHECKING:
    from torchrec.distributed.triton_tbe.triton_table_batched_embeddings import (
        ChunkedTritonTableBatchedEmbeddingBags,
        TritonTableBatchedEmbeddingBags,
    )
    from torchrec.experimental.torch_tpu.modules.embedding_modules import (
        PallasTableBatchedEmbeddingBags,
        PooledLookupKernel,
        TPUEmbeddingBagUnfused,
        TPUEmbeddingUnfused,
    )


logger: logging.Logger = logging.getLogger(__name__)

RES_ENABLED_TABLES_STR = "res_enabled_tables"
RES_STORE_SHARDS_STR = "res_store_shards"
RES_CHUNK_SIZE_STR = "res_chunk_size"
RES_NUM_CONSUMERS_STR = "res_num_consumers"
RES_NUM_UVM_HIT_COPY_THREADS_STR = "res_num_uvm_hit_copy_threads"
RES_NUM_HBM_COPY_THREADS_STR = "res_num_hbm_copy_threads"
ENABLE_RAW_EMBEDDING_STREAMING_STR = "enable_raw_embedding_streaming"
ENABLE_HBM_STREAMING_STR = "enable_hbm_streaming"
RES_HBM_DRAIN_INTERVAL_STR = "res_hbm_drain_interval"
RES_HBM_DRAIN_INTERVAL_PER_TABLE_STR = "res_hbm_drain_interval_per_table"
RES_USE_COPY_DONE_TOKEN_STR = "res_use_copy_done_token"
ENABLE_RES_HBM_GRID_ASSEMBLY_STR = "enable_res_hbm_grid_assembly"
_DEFAULT_TBE_CHUNK_SIZE_LIMIT: int = 1024**3


# Env TORCHREC_ROCM_TBE_SEG_WARP=<n> (read per call; unset or 0 = off, fbgemm's
# own autograd): on ROCm, a pooled, unweighted, non-VBE dense (DATA_PARALLEL)
# TBE lookup in training runs through _DenseTBESegWarpLookup. Its forward is
# the same fbgemm lookup op; its backward calls the same fbgemm dense backward
# op with max_segment_length_per_warp=n. fbgemm's V1 host template
# (embedding_backward_split_host_template.cpp) hardcodes 16384 on ROCm, so the
# warp_per_row kernel sums every segment of up to 16384 lookups serially in one
# wavefront. The PT2 template uses the warp size (64), which sends longer
# segments to the cta_per_row kernel. Only the fp32 summation order of the
# table gradient changes.
_dense_tbe_lookup_mixed_d_default: Optional[bool] = None


def _dense_tbe_seg_warp() -> int:
    v = os.environ.get("TORCHREC_ROCM_TBE_SEG_WARP", "")
    return int(v) if v else 0


def _dense_tbe_lookup_mixed_d() -> bool:
    """The mixed_D that fbgemm's dense lookup op hands its backward: the schema
    default, since DenseTableBatchedEmbeddingBagsCodegen does not pass it."""
    global _dense_tbe_lookup_mixed_d_default
    if _dense_tbe_lookup_mixed_d_default is None:
        mixed_d = True
        schema = (
            torch.ops.fbgemm.dense_embedding_codegen_lookup_function.default._schema
        )
        for arg in schema.arguments:
            if arg.name == "mixed_D" and arg.default_value is not None:
                mixed_d = bool(arg.default_value)
        _dense_tbe_lookup_mixed_d_default = mixed_d
    return _dense_tbe_lookup_mixed_d_default


class _DenseTBESegWarpLookup(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,  # pyre-ignore[2]
        weights: torch.Tensor,
        emb: DenseTableBatchedEmbeddingBagsCodegen,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        seg_warp: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(weights, indices, offsets)
        ctx.emb = emb
        ctx.seg_warp = seg_warp
        return torch.ops.fbgemm.dense_embedding_codegen_lookup_function(
            dev_weights=weights,
            weights_offsets=emb.weights_offsets,
            D_offsets=emb.D_offsets,
            total_D=emb.total_D,
            max_D=emb.max_D,
            hash_size_cumsum=emb.hash_size_cumsum,
            total_hash_size_bits=emb.total_hash_size_bits,
            indices=indices,
            offsets=offsets,
            pooling_mode=emb.pooling_mode,
            indice_weights=None,
            feature_requires_grad=None,
            output_dtype=emb.output_dtype,
        )

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None, None, None]:
        (grad,) = grad_outputs
        weights, indices, offsets = ctx.saved_tensors
        emb = ctx.emb
        grad_weights = torch.ops.fbgemm.split_embedding_backward_codegen_dense_unweighted_exact_cuda(
            grad.contiguous(),
            weights,
            emb.weights_offsets,
            emb.D_offsets,
            emb.max_D,
            _dense_tbe_lookup_mixed_d(),
            emb.hash_size_cumsum,
            emb.total_hash_size_bits,
            indices,
            offsets,
            int(emb.pooling_mode),
            ctx.seg_warp,
            ctx.seg_warp,
        )
        return grad_weights, None, None, None, None


def _dense_tbe_lookup(
    emb: DenseTableBatchedEmbeddingBagsCodegen,
    indices: torch.Tensor,
    offsets: torch.Tensor,
) -> Optional[torch.Tensor]:
    """The TORCHREC_ROCM_TBE_SEG_WARP lookup, or None when it does not apply."""
    if torch.fx._symbolic_trace.is_fx_tracing() or torch.compiler.is_compiling():
        return None
    seg_warp = _dense_tbe_seg_warp()
    if (
        seg_warp <= 0
        or torch.version.hip is None
        or not torch.is_grad_enabled()
        or emb.pooling_mode == PoolingMode.NONE
        or not emb.weights.requires_grad
        or not emb.weights.is_cuda
    ):
        return None
    return _DenseTBESegWarpLookup.apply(
        emb.weights, emb, indices, offsets.to(dtype=indices.dtype), seg_warp
    )


class ReduceScatterResizeAwaitable(LazyAwaitable[torch.Tensor]):
    """
    Awaitable that packages async reduce scatter work with a deferred resize operation.
    The resize happens only when wait() is called, allowing maximum overlap with computation.

    This enables allows us to ensure we're 1) calling wait() on the async operation until the last
    possible moment and 2) avoid race conditions with tensor memory with the collecitve and resize op.
    """

    def __init__(
        self,
        async_work: Optional[dist.Work],
        async_event: Optional[torch.cuda.Event],
        shard_buf: torch.Tensor,
        resize_callback: Callable[[], None],
    ) -> None:
        """
        Args:
            async_work: The async reduce scatter work handle
            async_event: CUDA event to synchronize streams
            shard_buf: The buffer containing the sharded result
            resize_callback: Callback to perform resize operation (called on wait())
        """
        super().__init__()
        self._async_work = async_work
        self._async_event = async_event
        self._shard_buf = shard_buf
        self._resize_callback = resize_callback
        self._completed = False

    def _wait_impl(self) -> torch.Tensor:
        """
        Wait for the async reduce scatter to complete, then perform the resize operation.
        This is where the deferred resize actually happens.
        """
        if self._completed:
            return self._shard_buf

        if self._async_event is not None:
            torch.cuda.current_stream().wait_event(self._async_event)
        if self._async_work is not None:
            self._async_work.wait()

        self._resize_callback()

        self._completed = True
        return self._shard_buf


class ChunkedReduceScatterResizeAwaitable(ReduceScatterResizeAwaitable):
    """Waits for a group of reduce-scatters before releasing full chunks."""

    def __init__(
        self,
        async_works: List[dist.Work],
        async_event: torch.cuda.Event,
        shard_bufs: List[torch.Tensor],
        resize_callback: Callable[[], None],
    ) -> None:
        assert shard_bufs
        super().__init__(
            async_work=None,
            async_event=None,
            shard_buf=shard_bufs[0],
            resize_callback=resize_callback,
        )
        self._async_works = async_works
        self._async_event = async_event
        self._shard_bufs = shard_bufs
        self._resize_callback = resize_callback
        self._completed = False

    def _wait_impl(self) -> torch.Tensor:
        if self._completed:
            return self._shard_bufs[0]

        async_event = self._async_event
        assert async_event is not None
        torch.cuda.current_stream().wait_event(async_event)
        for async_work in self._async_works:
            async_work.wait()
        self._resize_callback()
        self._completed = True
        return self._shard_bufs[0]


class AllGatherResizeAwaitable(LazyAwaitable[torch.Tensor]):
    """Waits for asynchronous all-gathers before restoring full weights."""

    def __init__(
        self,
        async_works: List[dist.Work],
        output_tensors: List[torch.Tensor],
        result_tensor: torch.Tensor,
        resize_callback: Callable[[], None],
    ) -> None:
        super().__init__()
        assert async_works
        assert output_tensors
        self._async_works = async_works
        # Output aliases must outlive their in-flight NCCL work.
        self._output_tensors = output_tensors
        self._result_tensor = result_tensor
        self._resize_callback = resize_callback
        self._completed = False

    def _wait_impl(self) -> torch.Tensor:
        if self._completed:
            return self._result_tensor

        for async_work in self._async_works:
            async_work.wait()
        self._resize_callback()
        self._completed = True
        return self._result_tensor


def _decode_res_enabled_tables(encoded: Optional[str]) -> Optional[List[str]]:
    """Decode the ``res_enabled_tables`` fused param.

    Two encodings are accepted, because the producer opts in to the second one
    per model and this has to stay backward compatible with the first:

    - Comma-joined, e.g. ``'a,b'`` -- the original encoding, still the default.
    - JSON list, e.g. ``'["a", "b"]'`` -- needed because some table names are
      feature-store derived and contain a comma, which comma-joining splits
      into two names that match nothing.

    A JSON list always starts with ``[``. Table names are feature-store
    identifiers and never do, so the prefix discriminates the two without a
    second fused param -- an unrecognised key would survive into the TBE
    constructor and raise TypeError there.
    """
    if encoded is None:
        return None
    if not encoded.startswith("["):
        return encoded.split(",")
    decoded = json.loads(encoded)
    # Fail loudly on a malformed list. Non-string elements would compare unequal
    # to every table name and disable streaming silently, which is the failure
    # this decoding exists to remove.
    if not isinstance(decoded, list) or not all(
        isinstance(name, str) for name in decoded
    ):
        raise ValueError(
            f"{RES_ENABLED_TABLES_STR} must be a JSON list of strings, got {encoded!r}"
        )
    return decoded


def _populate_res_params(config: GroupedEmbeddingConfig) -> Tuple[bool, RESParams]:
    # populate res_params, which is used for raw embedding streaming
    # here only populates the params available in fused_params and TBE configs
    res_params: RESParams = RESParams()
    fused_params = config.fused_params or {}
    # read and clean up the fused_params that are not in the constructor
    if RES_STORE_SHARDS_STR in fused_params:
        res_store_shards_value = fused_params.get(RES_STORE_SHARDS_STR)
        if res_store_shards_value is not None:
            res_params.res_store_shards = res_store_shards_value
        del fused_params[RES_STORE_SHARDS_STR]
    if RES_CHUNK_SIZE_STR in fused_params:
        res_chunk_size_value = fused_params.get(RES_CHUNK_SIZE_STR)
        if res_chunk_size_value is not None:
            res_params.res_chunk_size = res_chunk_size_value
        del fused_params[RES_CHUNK_SIZE_STR]
    if RES_NUM_CONSUMERS_STR in fused_params:
        res_num_consumers_value = fused_params.get(RES_NUM_CONSUMERS_STR)
        if res_num_consumers_value is not None:
            res_params.res_num_consumers = res_num_consumers_value
        del fused_params[RES_NUM_CONSUMERS_STR]
    if RES_NUM_UVM_HIT_COPY_THREADS_STR in fused_params:
        res_num_uvm_hit_copy_threads_value = fused_params.get(
            RES_NUM_UVM_HIT_COPY_THREADS_STR
        )
        if res_num_uvm_hit_copy_threads_value is not None:
            res_params.res_num_uvm_hit_copy_threads = res_num_uvm_hit_copy_threads_value
        del fused_params[RES_NUM_UVM_HIT_COPY_THREADS_STR]
    if RES_NUM_HBM_COPY_THREADS_STR in fused_params:
        res_num_hbm_copy_threads_value = fused_params.get(RES_NUM_HBM_COPY_THREADS_STR)
        if res_num_hbm_copy_threads_value is not None:
            res_params.res_num_hbm_copy_threads = res_num_hbm_copy_threads_value
        del fused_params[RES_NUM_HBM_COPY_THREADS_STR]
    res_enabled_tables: Optional[List[str]] = None
    if RES_ENABLED_TABLES_STR in fused_params:
        res_enabled_tables = _decode_res_enabled_tables(
            fused_params.get(RES_ENABLED_TABLES_STR)
        )
        del fused_params[RES_ENABLED_TABLES_STR]
    enable_raw_embedding_streaming: Optional[bool] = None
    if ENABLE_RAW_EMBEDDING_STREAMING_STR in fused_params:
        enable_raw_embedding_streaming = fused_params.get(
            ENABLE_RAW_EMBEDDING_STREAMING_STR
        )

    enable_hbm_streaming = fused_params.pop(ENABLE_HBM_STREAMING_STR, None)
    if enable_hbm_streaming is not None:
        res_params.enable_hbm_streaming = enable_hbm_streaming
    res_hbm_drain_interval = fused_params.pop(RES_HBM_DRAIN_INTERVAL_STR, None)
    if res_hbm_drain_interval is not None:
        res_params.res_hbm_drain_interval = res_hbm_drain_interval
    # A JSON string, since fused_params is hashed into the TBE grouping key.
    res_hbm_drain_interval_per_table_json = fused_params.pop(
        RES_HBM_DRAIN_INTERVAL_PER_TABLE_STR, None
    )
    if res_hbm_drain_interval_per_table_json is not None:
        res_params.res_hbm_drain_interval_per_table = json.loads(
            res_hbm_drain_interval_per_table_json
        )
    res_use_copy_done_token = fused_params.pop(RES_USE_COPY_DONE_TOKEN_STR, None)
    if res_use_copy_done_token is not None:
        res_params.res_use_copy_done_token = res_use_copy_done_token
    if (
        enable_raw_embedding_streaming is None
        or enable_raw_embedding_streaming is False
    ):
        return (False, res_params)
    res_params.table_names = [table.name for table in config.embedding_tables]
    res_params.res_enabled_tables = res_enabled_tables or []
    if res_enabled_tables is not None and len(res_enabled_tables) != 0:
        if len(set(res_enabled_tables) & set(res_params.table_names)) == 0:
            logger.info(
                f"No table is enabled for raw embedding streaming, "
                f"raw embedding streaming is disabled, {res_enabled_tables=} {res_params.table_names=}"
            )
            return (False, res_params)
    res_params.table_offsets = []
    for emb_tbl in config.embedding_tables:
        local_metadata = emb_tbl.local_metadata
        if (
            local_metadata is not None
            and local_metadata.shard_offsets is not None
            and len(local_metadata.shard_offsets) >= 1
        ):
            res_params.table_offsets.append(local_metadata.shard_offsets[0])
    return (enable_raw_embedding_streaming, res_params)


# Stop-gap patch to fix RES for GRID_SHARD tables, gated by the fused param
# `enable_res_hbm_grid_assembly`. Only IG Reels ESR sets it; enable with care.
_RES_GRID_CHUNK_ROWS: int = 262144


@dataclass
class _ResGridTable:
    """A grid-sharded table in one TBE, as seen from this rank."""

    name: str
    # Any feature of this table, to read the TBE's per-feature weight layout.
    feature_idx: int
    # First row of this table in the TBE's linear row space.
    linear_start: int
    local_rows: int
    local_dim: int
    full_dim: int
    col_offset: int
    is_owner: bool
    owner_rank: int
    # Owner only: (col_offset, local_dim, rank) of every other column block of
    # this row block, in column order.
    peers: List[Tuple[int, int, int]]


def _shard_rank(shard: ShardMetadata) -> int:
    rank = none_throws(shard.placement).rank()
    return none_throws(rank)


def _res_grid_tables(
    config: GroupedEmbeddingConfig,
    emb_module: SplitTableBatchedEmbeddingBagsCodegen,
) -> List[_ResGridTable]:
    grid_tables: List[_ResGridTable] = []
    linear_start = 0
    for table_idx, table in enumerate(config.embedding_tables):
        local_metadata, global_metadata = table.local_metadata, table.global_metadata
        is_grid_sharded = (
            table.local_cols != table.embedding_dim
            and table.local_rows != table.num_embeddings
            and local_metadata is not None
            and global_metadata is not None
        )
        if (
            is_grid_sharded
            and emb_module.embedding_specs[table_idx][2] != EmbeddingLocation.DEVICE
        ):
            # The HBM drain only selects DEVICE rows.
            logger.warning(
                f"[RES grid] TBE {emb_module.uuid}: {table.name} is grid sharded but "
                "not DEVICE placed; it streams partial rows"
            )
        elif is_grid_sharded:
            local_metadata = none_throws(local_metadata)
            global_metadata = none_throws(global_metadata)
            row_offset = local_metadata.shard_offsets[0]
            col_offset = local_metadata.shard_offsets[1]
            col_blocks = sorted(
                (shard.shard_offsets[1], shard.shard_sizes[1], _shard_rank(shard))
                for shard in global_metadata.shards_metadata
                if shard.shard_offsets[0] == row_offset
            )
            assert sum(block[1] for block in col_blocks) == table.embedding_dim, (
                f"[RES grid] {table.name}: column blocks {col_blocks} do not add up "
                f"to embedding_dim {table.embedding_dim}"
            )
            row_block_offsets = sorted(
                {shard.shard_offsets[0] for shard in global_metadata.shards_metadata}
            )
            # Rotate the owner across row blocks so each column block ships full
            # rows for an equal share of them.
            owner_col_offset, _, owner_rank = col_blocks[
                row_block_offsets.index(row_offset) % len(col_blocks)
            ]
            is_owner = owner_col_offset == col_offset
            grid_tables.append(
                _ResGridTable(
                    name=table.name,
                    feature_idx=emb_module.feature_table_map.index(table_idx),
                    linear_start=linear_start,
                    local_rows=table.local_rows,
                    local_dim=table.local_cols,
                    full_dim=table.embedding_dim,
                    col_offset=col_offset,
                    is_owner=is_owner,
                    owner_rank=owner_rank,
                    peers=(
                        [block for block in col_blocks if block[0] != col_offset]
                        if is_owner
                        else []
                    ),
                )
            )
        linear_start += table.local_rows
    # Every rank walks its tables in this order, so the P2P ops between any two
    # ranks are issued in the same order on both.
    return sorted(grid_tables, key=lambda grid_table: grid_table.name)


def _maybe_install_res_grid_assembly(
    emb_module: SplitTableBatchedEmbeddingBagsCodegen,
    config: GroupedEmbeddingConfig,
    enable_res_hbm_grid_assembly: bool,
) -> None:
    """Make the TBE's HBM drain ship full-width rows for grid-sharded tables."""
    if not enable_res_hbm_grid_assembly:
        return
    # RES_HBM_STREAMING must read the same on every rank at startup: flip it whole
    # (0% or 100%), no ramp, no host rules; ranks that disagree hang at the first drain.
    if not getattr(emb_module, "_res_hbm_streaming", False):
        if emb_module.enable_raw_embedding_streaming:
            logger.warning(
                f"[RES grid] TBE {emb_module.uuid}: enable_res_hbm_grid_assembly is "
                "set, but the RES HBM lane is off on this rank (RES_HBM_STREAMING JK "
                "or enable_hbm_streaming); ranks with it on will block in the grid ship"
            )
        return
    grid_tables = _res_grid_tables(config, emb_module)
    if not grid_tables:
        return
    # Same read as BaseGridEmbeddingSharding: without plan row routing, the column
    # blocks of a row block can hold different rows, and the ship would hang.
    if not distributed_utils.is_grid_shard_plan_row_routing_enabled():
        logger.warning(
            f"[RES grid] TBE {emb_module.uuid}: GRID_SHARD plan row routing is off "
            "(JK pytorch/torchrec:enable_grid_shard_plan_row_routing); grid-sharded "
            "tables ship partial rows"
        )
        return
    if not dist.is_initialized():
        logger.warning(
            f"[RES grid] TBE {emb_module.uuid}: torch.distributed is not initialized; "
            "grid-sharded tables ship partial rows"
        )
        return
    setattr(emb_module, "_res_grid_tables", grid_tables)  # noqa: B010
    setattr(  # noqa: B010
        emb_module,
        "_ship_hbm_rows",
        types.MethodType(_res_grid_ship_hbm_rows, emb_module),
    )
    for table in grid_tables:
        if table.is_owner:
            peer_ranks = [peer_rank for _, _, peer_rank in table.peers]
            logger.info(
                f"[RES grid] TBE {emb_module.uuid} ships full-width rows for "
                f"{table.name} (owns cols {table.col_offset}+{table.local_dim} of "
                f"{table.full_dim}; receives from ranks {peer_ranks})"
            )
        else:
            logger.info(
                f"[RES grid] TBE {emb_module.uuid} sends cols "
                f"{table.col_offset}+{table.local_dim} of {table.name} "
                f"({table.full_dim} wide) to owner rank {table.owner_rank}"
            )


def _res_grid_table_view(
    emb_module: SplitTableBatchedEmbeddingBagsCodegen,
    table: _ResGridTable,
    weights_flat: torch.Tensor,
) -> torch.Tensor:
    feature_idx = table.feature_idx
    tbe_dim = int(
        emb_module._res_D_offsets_cpu[feature_idx + 1]
        - emb_module._res_D_offsets_cpu[feature_idx]
    )
    weights_start = int(emb_module._res_weights_offsets_cpu[feature_idx])
    tbe_rows = int(emb_module._res_rows_per_table_cpu[feature_idx])
    assert (tbe_dim, tbe_rows) == (table.local_dim, table.local_rows), (
        f"[RES grid] {table.name}: TBE layout {tbe_rows}x{tbe_dim} != shard "
        f"{table.local_rows}x{table.local_dim}"
    )
    return weights_flat[weights_start : weights_start + tbe_rows * tbe_dim].view(
        tbe_rows, tbe_dim
    )


def _res_grid_ship_hbm_rows(  # noqa: C901
    self: SplitTableBatchedEmbeddingBagsCodegen,
    prefetched_info: Any,
) -> None:
    """Grid-aware replacement for the TBE's `_ship_hbm_rows`."""
    drained_rows = prefetched_info.res_hbm_indices
    if drained_rows is None:
        return
    if self._res_hbm_row_identities is not None:
        raise RuntimeError("[RES grid] cannot ship MPZCH identities or runtime_meta")
    grid_tables = cast(List[_ResGridTable], self._res_grid_tables)

    # no_grad: `weights_dev` can be an nn.Parameter, and nothing here is part of
    # the training graph.
    with record_function(
        f"## res_grid_ship {self.timestep} {self.uuid} ##"
    ), torch.no_grad():
        # The staging buffers are reused, so the previous drain's copy pool must be
        # done reading them.
        self._raw_embedding_streamer.join_hbm_dispatch_and_workers()

        # Local row ids per grid table, ascending (the drain compacts a bitmap).
        non_grid_mask = torch.ones_like(drained_rows, dtype=torch.bool)
        local_row_ids: Dict[str, torch.Tensor] = {}
        for table in grid_tables:
            in_table_mask = (drained_rows >= table.linear_start) & (
                drained_rows < table.linear_start + table.local_rows
            )
            non_grid_mask &= ~in_table_mask
            local_row_ids[table.name] = drained_rows[in_table_mask] - table.linear_start
        non_grid_rows = drained_rows[non_grid_mask]

        num_non_grid_rows = non_grid_rows.numel()
        num_rows = num_non_grid_rows + sum(
            local_row_ids[table.name].numel() for table in grid_tables if table.is_owner
        )
        width = max(
            [self.max_D] + [table.full_dim for table in grid_tables if table.is_owner]
        )
        weights = cast(torch.Tensor, self.weights_dev)

        indices_buf = self._grown_res_host_buf_if_needed(
            getattr(self, "_res_grid_indices_buf", None), num_rows, (), torch.long
        )
        weights_buf = self._grown_res_host_buf_if_needed(
            getattr(self, "_res_grid_weights_buf", None),
            num_rows,
            (width,),
            weights.dtype,
        )
        setattr(self, "_res_grid_indices_buf", indices_buf)  # noqa: B010
        setattr(self, "_res_grid_weights_buf", weights_buf)  # noqa: B010

        # Non-grid rows are zero-padded to `width`; the PS slices each table back to
        # its own width.
        if num_non_grid_rows:
            indices_buf[:num_non_grid_rows].copy_(non_grid_rows)
            self._gather_res_rows(
                non_grid_rows, weights_buf[:num_non_grid_rows], weights
            )

        weights_flat = weights.flatten() if weights.dim() == 2 else weights
        buf_offset = num_non_grid_rows
        for table in grid_tables:
            table_view = _res_grid_table_view(self, table, weights_flat)
            # Every column block of this row block drained these rows, in this
            # order, so each peer sends exactly `num_row_ids` rows.
            row_ids = local_row_ids[table.name]
            num_row_ids = row_ids.numel()
            if not table.is_owner:
                for chunk_start in range(0, num_row_ids, _RES_GRID_CHUNK_ROWS):
                    chunk = table_view.index_select(
                        0, row_ids[chunk_start : chunk_start + _RES_GRID_CHUNK_ROWS]
                    )
                    dist.send(chunk, dst=table.owner_rank)
                continue
            indices_buf[buf_offset : buf_offset + num_row_ids].copy_(
                row_ids + table.linear_start
            )
            full_rows = weights_buf[buf_offset : buf_offset + num_row_ids]
            for chunk_start in range(0, num_row_ids, _RES_GRID_CHUNK_ROWS):
                chunk_end = min(chunk_start + _RES_GRID_CHUNK_ROWS, num_row_ids)
                full_rows[
                    chunk_start:chunk_end,
                    table.col_offset : table.col_offset + table.local_dim,
                ].copy_(table_view.index_select(0, row_ids[chunk_start:chunk_end]))
            for peer_col_offset, peer_dim, peer_rank in table.peers:
                recv_buf = torch.empty(
                    (min(_RES_GRID_CHUNK_ROWS, num_row_ids), peer_dim),
                    dtype=weights.dtype,
                    device=self.current_device,
                )
                for chunk_start in range(0, num_row_ids, _RES_GRID_CHUNK_ROWS):
                    chunk_end = min(chunk_start + _RES_GRID_CHUNK_ROWS, num_row_ids)
                    chunk = recv_buf[: chunk_end - chunk_start]
                    dist.recv(chunk, src=peer_rank)
                    full_rows[
                        chunk_start:chunk_end,
                        peer_col_offset : peer_col_offset + peer_dim,
                    ].copy_(chunk)
            self.log(f"[RES grid] {table.name}: shipping {num_row_ids} full-width rows")
            buf_offset += num_row_ids

        if num_rows == 0:
            return
        hbm_count_buf = cast(torch.Tensor, self._res_hbm_count_buf)
        hbm_copy_done = cast(torch.Tensor, self._res_hbm_copy_done)
        hbm_count_buf[:1].fill_(num_rows)
        if self.res_params.res_use_copy_done_token:
            self._res_hbm_copy_done_token = _next_copy_done_token(
                self._res_hbm_copy_done_token
            )
            expected_flag = self._res_hbm_copy_done_token
            hbm_copy_done.fill_(expected_flag)
        else:
            expected_flag = None
            hbm_copy_done.fill_(1)
        self._raw_embedding_streamer.stream(
            indices=indices_buf[:num_rows],
            weights=weights_buf[:num_rows],
            identities=None,
            runtime_meta=None,
            count=hbm_count_buf[:1],
            require_tensor_copy=self._res_require_copy,
            blocking_tensor_copy=False,
            copy_done_flag=hbm_copy_done,
            use_hbm=True,
            expected_flag_value=expected_flag,
        )


def _ssd_tbe_weights_precision(config: GroupedEmbeddingConfig) -> SparseType:
    fused_params = config.fused_params or {}
    if "weights_precision" in fused_params:
        return fused_params["weights_precision"]
    return data_type_to_sparse_type(config.data_type)


def _ssd_tbe_cache_sets(
    config: GroupedEmbeddingConfig, device: torch.device | None
) -> Tuple[int, int, float | None]:
    """
    The L1 cache sets an SSD TBE built for ``config`` gets: before and after the
    ``max_l1_cache_size`` cap that ``_populate_ssd_tbe_params`` applies, and the
    unrounded set count that cap allows (None without a cap).
    """
    fused_params = config.fused_params or {}
    if "cache_sets" in fused_params:
        cache_sets: int = fused_params["cache_sets"]
    else:
        cache_load_factor = fused_params.get("cache_load_factor") or 0.2
        local_rows_sum: int = sum(table.local_rows for table in config.embedding_tables)
        cache_sets = max(
            int(cache_load_factor * local_rows_sum / get_cache_assoc(device)), 1
        )
    if "max_l1_cache_size" not in fused_params:
        return cache_sets, cache_sets, None
    l1_cache_size = fused_params["max_l1_cache_size"] * 1024 * 1024
    max_dim: int = max(table.local_cols for table in config.embedding_tables)
    weight_precision_bytes = _ssd_tbe_weights_precision(config).bit_rate() / 8
    max_cache_sets: float = (
        l1_cache_size / get_cache_assoc(device) / weight_precision_bytes / max_dim
    )
    return cache_sets, min(cache_sets, int(max_cache_sets)), max_cache_sets


def key_value_l1_device_bytes(
    config: GroupedEmbeddingConfig, device: torch.device | None = None
) -> int:
    """
    Device bytes of the L1 cache an SSD TBE (``EmbeddingComputeKernel.KEY_VALUE``)
    built for ``config`` allocates: ``cache_sets * associativity`` slots, each one
    row of ``max(local_cols)`` weights plus its slot state (``lxu_cache_state`` and
    ``lru_state``, int64 each, and the int32 ``lxu_cache_locking_counter`` under a
    prefetch pipeline). ``max_l1_cache_size`` caps the weights only, so this can
    exceed it.

    Not counted: the TBE's two eviction buffers. They are unified (managed)
    memory of the L1's shape, so how much of them is resident on the device is up
    to the driver's migration, not the allocation. Virtual tables, whose cache rows
    also hold optimizer state, are not supported.

    ``max_physical_l1_cache_size_mb``, when set, is passed through to the SSD TBE,
    which caps ``cache_sets`` at ``MB * 2**20 // (assoc * element size *
    cache_row_dim)`` and raises when that is below one set; it is applied here the
    same way.

    ``device`` is the one the TBE will use; ``None`` reads the associativity of the
    current CUDA device, or fbgemm's default when there is none.
    """
    if config.is_using_virtual_table():
        raise ValueError(
            f"key_value_l1_device_bytes does not support virtual tables: {config.table_names()}"
        )
    fused_params = config.fused_params or {}
    assoc = get_cache_assoc(device)
    element_size = _ssd_tbe_weights_precision(config).bit_rate() // 8
    row_dim = max(table.local_cols for table in config.embedding_tables)
    _, cache_sets, _ = _ssd_tbe_cache_sets(config, device)
    physical_mb = fused_params.get("max_physical_l1_cache_size_mb")
    if physical_mb is not None:
        max_physical_sets = (physical_mb * 1024 * 1024) // (
            assoc * element_size * row_dim
        )
        if max_physical_sets < 1:
            raise ValueError(
                "max_physical_l1_cache_size_mb must fit at least one physical cache set"
            )
        cache_sets = min(cache_sets, max_physical_sets)
    slot_state_bytes = 8 + 8 + (4 if fused_params.get("prefetch_pipeline") else 0)
    return cache_sets * assoc * (element_size * row_dim + slot_state_bytes)


def _populate_ssd_tbe_params(  # noqa: C901
    config: GroupedEmbeddingConfig,
    device: torch.device | None = None,
) -> Tuple[Dict[str, Any], torch.device | None]:
    """
    Construct SSD TBE params dict from config and fused params dict.
    """
    fused_params = config.fused_params or {}
    configured_device = device if device is not None else fused_params.get("device")
    if isinstance(configured_device, int):
        device = torch.device("cuda", configured_device)
    elif configured_device is not None:
        device = torch.device(configured_device)
    logger.info(f"Populate_ssd_tbe_params with {fused_params=}")

    ssd_tbe_params: Dict[str, Any] = {}

    # drop the non-ssd tbe fused params
    ssd_tbe_signature = inspect.signature(
        SSDTableBatchedEmbeddingBags.__init__
    ).parameters.keys()
    invalid_keys: List[str] = []

    for key, value in fused_params.items():
        if key not in ssd_tbe_signature:
            invalid_keys.append(key)
        elif key == "device":
            continue
        else:
            ssd_tbe_params[key] = value
    if len(invalid_keys) > 0:
        logger.warning(
            f"Dropping {invalid_keys} since they are not valid SSD TBE params."
        )

    # populate number cache sets, aka number of rows of the cache space, capped by
    # max_l1_cache_size (key_value_l1_device_bytes sizes the L1 from the same helper)
    if "cache_sets" not in ssd_tbe_params and fused_params.get("cache_load_factor"):
        logger.info(
            f"Using cache load factor from fused params dict: {fused_params.get('cache_load_factor')}"
        )
    cache_sets, capped_cache_sets, max_cache_sets = _ssd_tbe_cache_sets(config, device)
    if capped_cache_sets < cache_sets:
        logger.warning(
            f"cache_sets {cache_sets} is larger than max_cache_sets {max_cache_sets} calculated "
            "by max_l1_cache_size, cap at max_cache_sets instead"
        )
    ssd_tbe_params["cache_sets"] = capped_cache_sets

    # populate init min and max
    if config.is_using_virtual_table():
        _generate_init_range_for_virtual_tables(ssd_tbe_params, config)

    if (
        "ssd_uniform_init_lower" not in ssd_tbe_params
        or "ssd_uniform_init_upper" not in ssd_tbe_params
    ):
        # Right now we do not support a per table init max and min. To use
        # per table init max and min, either we allow it in SSD TBE, or we
        # create one SSD TBE per table.
        # TODO: Solve the init problem
        mins = [table.get_weight_init_min() for table in config.embedding_tables]
        maxs = [table.get_weight_init_max() for table in config.embedding_tables]
        ssd_tbe_params["ssd_uniform_init_lower"] = sum(mins) / len(
            config.embedding_tables
        )
        ssd_tbe_params["ssd_uniform_init_upper"] = sum(maxs) / len(
            config.embedding_tables
        )

    if "ssd_storage_directory" not in ssd_tbe_params:
        ssd_tbe_params["ssd_storage_directory"] = tempfile.mkdtemp()
    else:
        if "@local_rank" in ssd_tbe_params["ssd_storage_directory"]:
            # assume we have initialized a process group already
            ssd_tbe_params["ssd_storage_directory"] = ssd_tbe_params[
                "ssd_storage_directory"
            ].replace("@local_rank", str(get_local_rank()))

    if "weights_precision" not in ssd_tbe_params:
        weights_precision = data_type_to_sparse_type(config.data_type)
        ssd_tbe_params["weights_precision"] = weights_precision

    if "kvzch_tbe_config" in fused_params and config.is_using_virtual_table():
        ssd_tbe_params["kvzch_tbe_config"] = fused_params.get("kvzch_tbe_config")

    ssd_tbe_params["table_names"] = [table.name for table in config.embedding_tables]

    enable_res, res_params = _populate_res_params(config)
    ssd_tbe_params["res_params"] = res_params
    ssd_tbe_params[ENABLE_RAW_EMBEDDING_STREAMING_STR] = enable_res

    return ssd_tbe_params, device


def _generate_init_range_for_virtual_tables(
    tbe_params: Dict[str, Any],
    config: GroupedEmbeddingConfig,
) -> None:
    """
    Generate uniform init range for zero collision TBE based
    """
    # populate init min and max
    if (
        "ssd_uniform_init_lower" not in tbe_params
        or "ssd_uniform_init_upper" not in tbe_params
    ):
        # Right now we do not support a per table init max and min. To use
        # per table init max and min, either we allow it in SSD TBE, or we
        # create one SSD TBE per table.
        weights_precision = data_type_to_sparse_type(config.data_type)

        # For Float32: use mathematically correct values, for Half: use safe range
        max_size = 4_000_000_000  # 4B virtual embeddings
        default_init_range = (
            (-sqrt(1 / max_size), sqrt(1 / max_size))
            if weights_precision.as_dtype() == torch.float32
            else (-0.001, 0.001)
        )

        def get_init_value(
            table_init_val: Optional[float], default_value: float
        ) -> float:
            return table_init_val if table_init_val is not None else default_value

        init_mins = [
            get_init_value(table.weight_init_min, default_init_range[0])
            for table in config.embedding_tables
        ]
        init_maxs = [
            get_init_value(table.weight_init_max, default_init_range[1])
            for table in config.embedding_tables
        ]

        num_tables = len(config.embedding_tables)
        tbe_params["ssd_uniform_init_lower"] = sum(init_mins) / num_tables
        tbe_params["ssd_uniform_init_upper"] = sum(init_maxs) / num_tables


def _resolve_eviction_check_interval_batch(
    # KVZCHTBEConfig, left as Any because the fbgemm_gpu KVZCH types are behind
    # the optional import above.
    kvzch_tbe_config: Any,
) -> Optional[int]:
    """
    Batches between eviction checks. The deprecated
    `eviction_free_mem_check_interval_batch` is honoured only for free_mem (5),
    the only mode that ever read it; other modes get the per-mode default.
    """
    explicit = getattr(kvzch_tbe_config, "eviction_check_interval_batch", None)
    if explicit is not None:
        return explicit
    deprecated = kvzch_tbe_config.eviction_free_mem_check_interval_batch
    if deprecated is None:
        return None
    if kvzch_tbe_config.kvzch_eviction_trigger_mode == 5:
        return deprecated
    logger.warning(
        "eviction_free_mem_check_interval_batch is set to "
        f"{kvzch_tbe_config.eviction_free_mem_check_interval_batch} but trigger "
        f"mode is {kvzch_tbe_config.kvzch_eviction_trigger_mode}, not free_mem "
        "(5). That field only ever applied to free_mem, so it is ignored here "
        "and the per-mode default cadence applies. Set "
        "eviction_check_interval_batch to pin a cadence for this mode."
    )
    return None


def _eviction_coordination_kwargs(
    # KVZCHTBEConfig, as above.
    kvzch_tbe_config: Any,
    eviction_policy_fields: Sequence[str],
) -> Dict[str, Any]:
    """
    `EvictionPolicy` kwargs for the eviction timing set on `kvzch_tbe_config`.
    OSS TorchRec can run against an older fbgemm_gpu whose config and
    `EvictionPolicy` lack these fields, so unset ones are left out, and an
    `EvictionPolicy` without `eviction_check_interval_batch` gets the
    deprecated free_mem cadence field it still reads.
    """
    if "eviction_check_interval_batch" not in eviction_policy_fields:
        kwargs = {
            "eviction_free_mem_check_interval_batch": (
                kvzch_tbe_config.eviction_free_mem_check_interval_batch
            ),
        }
    else:
        kwargs = {
            "eviction_check_interval_batch": _resolve_eviction_check_interval_batch(
                kvzch_tbe_config
            ),
            "eviction_insufficient_backoff_batch": getattr(
                kvzch_tbe_config, "eviction_insufficient_backoff_batch", None
            ),
            "eviction_free_mem_floor_gb": getattr(
                kvzch_tbe_config, "eviction_free_mem_floor_gb", None
            ),
        }
    return {name: value for name, value in kwargs.items() if value is not None}


def _populate_zero_collision_tbe_params(
    tbe_params: Dict[str, Any],
    sharded_local_buckets: List[Tuple[int, int, int]],
    config: GroupedEmbeddingConfig,
    backend_type: BackendType,
    embedding_cache_mode: bool = False,
) -> None:
    """
    Construct Zero Collision TBE params from config and fused params dict.
    """
    bucket_offsets: List[Tuple[int, int]] = [
        (offset_start, offset_end)
        for offset_start, offset_end, _ in sharded_local_buckets
    ]
    bucket_sizes: List[int] = [size for _, _, size in sharded_local_buckets]

    enabled = False
    meta_header_lens = [0] * len(config.embedding_tables)
    for i, table in enumerate(config.embedding_tables):
        # virtual_table_eviction_policy won't be None in reality: https://fburl.com/code/864a0w0f
        assert (
            table.virtual_table_eviction_policy is not None
        ), "virtual_table_eviction_policy for kvzch table should not be None"
        meta_header_lens[i] = table.virtual_table_eviction_policy.get_meta_header_len()
        if not isinstance(table.virtual_table_eviction_policy, NoEvictionPolicy):
            enabled = True
    kvzch_tbe_config = None
    fs_eviction_enabled: bool = False
    if enabled:
        counter_thresholds = [0] * len(config.embedding_tables)
        ttls_in_mins = [0] * len(config.embedding_tables)
        counter_decay_rates = [0.0] * len(config.embedding_tables)
        feature_score_counter_decay_rates = [0.0] * len(config.embedding_tables)
        training_id_eviction_trigger_count = [0] * len(config.embedding_tables)
        training_id_keep_count = [0] * len(config.embedding_tables)
        l2_weight_thresholds = [0.0] * len(config.embedding_tables)
        enable_eviction_for_feature_score_eviction_policy = [True] * len(
            config.embedding_tables
        )
        eviction_strategy = -1
        table_names = [table.name for table in config.embedding_tables]
        l2_cache_size = tbe_params["l2_cache_size"]

        assert (
            "kvzch_tbe_config" in tbe_params
        ), "kvzch_tbe_config should be in tbe_params"
        kvzch_tbe_config = tbe_params["kvzch_tbe_config"]
        tbe_params.pop("kvzch_tbe_config")
        eviction_trigger_mode = kvzch_tbe_config.kvzch_eviction_trigger_mode
        eviction_free_mem_threshold_gb = kvzch_tbe_config.eviction_free_mem_threshold_gb
        # Older fbgemm_gpu configs predate these two fields.
        eviction_step_intervals = getattr(
            kvzch_tbe_config, "eviction_step_intervals", None
        )
        eviction_mem_threshold_gb = getattr(
            kvzch_tbe_config, "eviction_mem_threshold_gb", None
        )
        if eviction_mem_threshold_gb is None:
            # l2_cache_size is what mem_util has always used.
            eviction_mem_threshold_gb = l2_cache_size
        threshold_calculation_bucket_stride = (
            kvzch_tbe_config.threshold_calculation_bucket_stride
        )
        threshold_calculation_bucket_num = (
            kvzch_tbe_config.threshold_calculation_bucket_num
        )
        for i, table in enumerate(config.embedding_tables):
            policy_t = table.virtual_table_eviction_policy
            if policy_t is not None:
                if isinstance(policy_t, CountBasedEvictionPolicy):
                    training_id_eviction_trigger_count[i] = (
                        policy_t.training_id_eviction_trigger_count
                    )
                    counter_thresholds[i] = policy_t.eviction_threshold
                    counter_decay_rates[i] = policy_t.decay_rate
                    if eviction_strategy == -1 or eviction_strategy == 1:
                        eviction_strategy = 1
                    else:
                        raise ValueError(
                            f"Do not support multiple eviction strategy in one tbe {eviction_strategy} and 1 for tables {table_names}"
                        )
                elif isinstance(policy_t, FeatureScoreBasedEvictionPolicy):
                    feature_score_counter_decay_rates[i] = policy_t.decay_rate
                    training_id_eviction_trigger_count[i] = (
                        policy_t.training_id_eviction_trigger_count
                    )
                    training_id_keep_count[i] = policy_t.training_id_keep_count
                    ttls_in_mins[i] = policy_t.eviction_ttl_mins
                    enable_eviction_for_feature_score_eviction_policy[i] = (
                        policy_t.enable_eviction
                    )
                    if eviction_strategy == -1 or eviction_strategy == 5:
                        eviction_strategy = 5
                    else:
                        raise ValueError(
                            f"Do not support multiple eviction strategy in one tbe {eviction_strategy} and 5 for tables {table_names}"
                        )
                    fs_eviction_enabled = True
                elif isinstance(policy_t, TimestampBasedEvictionPolicy):
                    training_id_eviction_trigger_count[i] = (
                        policy_t.training_id_eviction_trigger_count
                    )
                    training_id_keep_count[i] = policy_t.training_id_keep_count
                    ttls_in_mins[i] = policy_t.eviction_ttl_mins
                    if eviction_strategy == -1 or eviction_strategy == 0:
                        eviction_strategy = 0
                    else:
                        raise ValueError(
                            f"Do not support multiple eviction strategy in one tbe {eviction_strategy} and 0 for tables {table_names}"
                        )
                elif isinstance(policy_t, FeatureL2NormBasedEvictionPolicy):
                    training_id_eviction_trigger_count[i] = (
                        policy_t.training_id_eviction_trigger_count
                    )
                    l2_weight_thresholds[i] = policy_t.eviction_threshold
                    if eviction_strategy == -1 or eviction_strategy == 3:
                        eviction_strategy = 3
                    else:
                        raise ValueError(
                            f"Do not support multiple eviction strategy in one tbe {eviction_strategy} and 3 for tables {table_names}"
                        )
                elif isinstance(policy_t, CountTimestampMixedEvictionPolicy):
                    training_id_eviction_trigger_count[i] = (
                        policy_t.training_id_eviction_trigger_count
                    )
                    counter_thresholds[i] = policy_t.eviction_threshold
                    counter_decay_rates[i] = policy_t.decay_rate
                    ttls_in_mins[i] = policy_t.eviction_ttl_mins
                    if eviction_strategy == -1 or eviction_strategy == 2:
                        eviction_strategy = 2
                    else:
                        raise ValueError(
                            f"Do not support multiple eviction strategy in one tbe {eviction_strategy} and 2 for tables {table_names}"
                        )
                else:
                    raise ValueError(
                        f"Unsupported eviction policy {policy_t} for table {table.name}"
                    )
        eviction_policy = EvictionPolicy(
            eviction_trigger_mode=eviction_trigger_mode,
            eviction_mem_threshold_gb=eviction_mem_threshold_gb,
            eviction_step_intervals=eviction_step_intervals,
            eviction_strategy=eviction_strategy,
            counter_thresholds=counter_thresholds,
            ttls_in_mins=ttls_in_mins,
            counter_decay_rates=counter_decay_rates,
            feature_score_counter_decay_rates=feature_score_counter_decay_rates,
            training_id_eviction_trigger_count=training_id_eviction_trigger_count,
            training_id_keep_count=training_id_keep_count,
            l2_weight_thresholds=l2_weight_thresholds,
            meta_header_lens=meta_header_lens,
            eviction_free_mem_threshold_gb=eviction_free_mem_threshold_gb,
            **_eviction_coordination_kwargs(kvzch_tbe_config, EvictionPolicy._fields),
            threshold_calculation_bucket_stride=threshold_calculation_bucket_stride,
            threshold_calculation_bucket_num=threshold_calculation_bucket_num,
            enable_eviction_for_feature_score_eviction_policy=enable_eviction_for_feature_score_eviction_policy,
        )
    else:
        eviction_policy = EvictionPolicy(meta_header_lens=meta_header_lens)

    embedding_cache_mode_ = (
        embedding_cache_mode
        if embedding_cache_mode
        else (
            config.fused_params.get("embedding_cache_mode", False)
            if config.fused_params
            else False
        )
    )

    if embedding_cache_mode_:
        tbe_params["optimizer"] = OptimType.EXACT_ROWWISE_ADAGRAD

    optimizer_type_for_st: Optional[str] = None
    optimizer_state_dtypes_for_st: Optional[FrozenSet[Tuple[str, int]]] = None
    load_ckpt_without_opt = False
    if kvzch_tbe_config and kvzch_tbe_config.load_ckpt_without_opt:
        optimizer_type_for_st = kvzch_tbe_config.optimizer_type_for_st
        optimizer_state_dtypes_for_st = kvzch_tbe_config.optimizer_state_dtypes_for_st
        load_ckpt_without_opt = True

    enrichment_policy = kvzch_tbe_config.enrichment_policy if kvzch_tbe_config else None
    # Only the cache-mode TBEs of the DRAM backend take
    # KVZCHTBEConfig.row_storage_policy and externally_written (fbgemm rejects
    # them elsewhere), though every virtual table's TBE gets the config: one
    # shared by several cache-mode tables sets them for each, while a table's
    # own KeyValueParams.kvzch_tbe_config scopes them to it. Both are read with
    # getattr, as an older fbgemm_gpu's KVZCHTBEConfig lacks them, and passed
    # only when set, as its KVZCHParams rejects the kwargs.
    cache_mode_kwargs: dict[str, Any] = {}
    row_storage_policy = getattr(kvzch_tbe_config, "row_storage_policy", None)
    if row_storage_policy is not None:
        cache_mode_kwargs["row_storage_policy"] = row_storage_policy
    if getattr(kvzch_tbe_config, "externally_written", False):
        cache_mode_kwargs["externally_written"] = True
    if cache_mode_kwargs:
        table_names = [table.name for table in config.embedding_tables]
        if embedding_cache_mode_ and backend_type == BackendType.DRAM:
            logger.info(f"The TBE of {table_names=} takes {cache_mode_kwargs}")
        else:
            # Expected for the other tables of a shared config, but a table
            # meant to take them would keep rows at the TBE's weights
            # precision, and the TBE's flushes would write its L1 rows back.
            logger.warning(
                f"The TBE of {table_names=} ({embedding_cache_mode_=}, "
                f"{backend_type=}) leaves out {sorted(cache_mode_kwargs)} of its "
                "KVZCHTBEConfig, which only an embedding cache of the DRAM "
                "backend takes"
            )
            cache_mode_kwargs = {}

    tbe_params["kv_zch_params"] = KVZCHParams(
        bucket_offsets=bucket_offsets,
        bucket_sizes=bucket_sizes,
        enable_optimizer_offloading=True,
        backend_return_whole_row=(
            backend_type in (BackendType.DRAM, BackendType.DRAM_SSD)
        ),
        eviction_policy=eviction_policy,
        embedding_cache_mode=embedding_cache_mode_,
        load_ckpt_without_opt=load_ckpt_without_opt,
        optimizer_type_for_st=optimizer_type_for_st,
        optimizer_state_dtypes_for_st=optimizer_state_dtypes_for_st,
        enrichment_policy=enrichment_policy,
        feature_score_collection_enabled=fs_eviction_enabled,
        **cache_mode_kwargs,
    )


def _get_sharded_local_buckets_for_zero_collision(
    embedding_tables: List[ShardedEmbeddingTable],
    pg: Optional[dist.ProcessGroup] = None,
) -> List[Tuple[int, int, int]]:
    """
    utils to get bucket offset start, bucket offset end, bucket size based on embedding sharding spec
    """
    sharded_local_buckets: List[Tuple[int, int, int]] = []
    world_size = dist.get_world_size(pg)
    local_rank = dist.get_rank(pg)

    for table in embedding_tables:
        total_num_buckets = none_throws(table.total_num_buckets)
        assert (
            table.total_num_buckets
            and table.num_embeddings % table.total_num_buckets == 0
        ), f"Table size '{table.num_embeddings}' must be divisible by num_buckets '{table.total_num_buckets}'"
        extra_local_buckets = int(local_rank < (total_num_buckets % world_size))
        extra_bucket_padding = (
            (total_num_buckets % world_size)
            if local_rank >= (total_num_buckets % world_size)
            else 0
        )
        bucket_offset_start = (
            total_num_buckets // world_size + extra_local_buckets
        ) * local_rank + extra_bucket_padding
        bucket_offset_end = min(
            total_num_buckets,
            (total_num_buckets // world_size + extra_local_buckets) * (local_rank + 1)
            + extra_bucket_padding,
        )
        bucket_size = (
            table.num_embeddings + total_num_buckets - 1
        ) // total_num_buckets
        sharded_local_buckets.append(
            (bucket_offset_start, bucket_offset_end, bucket_size)
        )
        logger.info(
            f"bucket_offset: {bucket_offset_start}:{bucket_offset_end}, bucket_size: {bucket_size} for table {table.name}"
        )
    return sharded_local_buckets


def _get_grid_shard_cw_count(shards_metadata: List[ShardMetadata]) -> int:
    """
    Number of column-wise blocks a grid-sharded table is split into.

    Must come from shard metadata, not process topology: a pod can span several hosts.
    """
    return len({shard.shard_offsets[1] for shard in shards_metadata})


@dataclass
class ShardParams:
    optimizer_states: List[Optional[Tuple[torch.Tensor]]]
    optimizer_states_keys: List[str]
    local_metadata: List[ShardMetadata]
    global_metadata: ShardedTensorMetadata
    embedding_weights: List[torch.Tensor]
    dtensor_metadata: List[DTensorMetadata]


class KeyValueEmbeddingFusedOptimizer(FusedOptimizer):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        emb_module: SSDTableBatchedEmbeddingBags,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> None:
        """
        Fused optimizer for SSD TBE. Right now it only supports tuning learning
        rate.
        """
        self._emb_module: SSDTableBatchedEmbeddingBags = emb_module
        self._pg = pg

        # Initializing all required variables

        state: Dict[Any, Any] = {}
        param_group: Dict[str, Any] = {
            "params": [],
            "lr": emb_module.get_learning_rate(),
        }
        params: Dict[str, Union[torch.Tensor, ShardedTensor]] = {}
        all_optimizer_states = emb_module.get_optimizer_state(None)
        table_to_shard_params: Dict[str, ShardParams] = {}

        # Changing weights location to CPU
        embedding_weights_by_table, _, _, _ = emb_module.split_embedding_weights()
        emb_tables_copy = copy.deepcopy(config.embedding_tables)
        for emb_table in emb_tables_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")

        # [Step 1] Create ShardParams for every embedding table
        for (
            table_config,
            optimizer_states,
            weight,
        ) in itertools.zip_longest(
            emb_tables_copy,
            all_optimizer_states,
            embedding_weights_by_table,
        ):
            # Creating a placeholder shardParam for every embedding table
            if table_config.name not in table_to_shard_params:
                table_to_shard_params[table_config.name] = ShardParams(
                    optimizer_states=[],
                    local_metadata=[],
                    embedding_weights=[],
                    dtensor_metadata=[],
                    global_metadata=ShardedTensorMetadata(),
                    optimizer_states_keys=[],
                )

            optimizer_state_values = None
            if optimizer_states:
                optimizer_state_values = tuple(optimizer_states.values())
                for optimizer_state_value in optimizer_state_values:
                    assert (
                        table_config.local_rows == optimizer_state_value.size(0)
                        or optimizer_state_value.nelement() == 1  # single value state
                    )
                # Saving the optimizer keys for every table
                table_to_shard_params[table_config.name].optimizer_states_keys.extend(
                    list(optimizer_states.keys())
                )

            # Adding data to the shard params for every table
            table_to_shard_params[table_config.name].optimizer_states.append(
                # pyrefly: ignore [bad-argument-type]
                optimizer_state_values
            )
            table_to_shard_params[table_config.name].local_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                table_config.local_metadata
            )
            table_to_shard_params[table_config.name].dtensor_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                table_config.dtensor_metadata
            )
            # pyrefly: ignore [bad-argument-type]
            table_to_shard_params[table_config.name].embedding_weights.append(weight)
            table_to_shard_params[table_config.name].global_metadata = (
                # pyrefly: ignore [bad-assignment]
                table_config.global_metadata
            )

        # Loop through every table
        seen_tables = set()
        for table_config in emb_tables_copy:
            if table_config.name in seen_tables:
                continue
            seen_tables.add(table_config.name)
            shard_params: ShardParams = table_to_shard_params[table_config.name]

            local_weight_shards = []
            for local_weight, local_metadata in zip(
                shard_params.embedding_weights, shard_params.local_metadata
            ):
                # Creating a shard for every tensor -> this will have the tensor and its metadata
                local_weight_shards.append(Shard(local_weight, local_metadata))
                shard_params.global_metadata.tensor_properties.dtype = (
                    local_weight.dtype
                )
                shard_params.global_metadata.tensor_properties.requires_grad = (
                    local_weight.requires_grad
                )
            # Creating a Shard Tensor using all the above created shards
            weight = ShardedTensor._init_from_local_shards_and_global_metadata(
                local_shards=local_weight_shards,
                sharded_tensor_metadata=shard_params.global_metadata,
                process_group=self._pg,
            )
            param_key = table_config.name + ".weight"

            # Saving the shard tensor
            state[weight] = {}
            param_group["params"].append(weight)
            params[param_key] = weight

            # Update sharding dimension and grid sharding for every embedding table
            self.sharding_dim: int = (
                1 if table_config.local_cols != table_config.embedding_dim else 0
            )

            self.is_grid_sharded: bool = (
                True
                if table_config.local_cols != table_config.embedding_dim
                and table_config.local_rows != table_config.num_embeddings
                else False
            )

            # Going through Optimizers
            if all(
                opt_state is not None for opt_state in shard_params.optimizer_states
            ):
                # Number of optimizers for the table
                num_states: int = min(
                    # pyrefly: ignore [bad-argument-type]
                    [len(opt_state) for opt_state in shard_params.optimizer_states]
                )
                optimizer_state_keys = []
                if num_states > 0:
                    optimizer_state_keys = table_to_shard_params[
                        table_config.name
                    ].optimizer_states_keys

                for cur_state_idx in range(0, num_states):
                    if cur_state_idx == 0:
                        # for backward compatibility
                        # If only one optimizer state is present, we assume it is the momentum1 state
                        cur_state_key = "momentum1"
                    else:
                        cur_state_key = optimizer_state_keys[cur_state_idx]

                    # Creating the ShardedTensor for the optimizer weights for the table
                    state[weight][f"{table_config.name}.{cur_state_key}"] = (
                        self.get_sharded_optim_state(
                            cur_state_idx + 1,
                            cur_state_key,
                            shard_params,
                            table_config,
                        )
                    )

        logger.info("Completed initializing keyvalueembeddingfusedOptimizer")
        super().__init__(params, state, [param_group])

    def get_sharded_optim_state(
        self,
        momentum_idx: int,
        state_key: str,
        shard_params: ShardParams,
        table_config: ShardedEmbeddingTable,
    ) -> Union[ShardedTensor, DTensor]:

        momentum_local_shards: List[Shard] = []
        optimizer_sharded_tensor_metadata: ShardedTensorMetadata

        # Momentum idx is minimum 1
        # pyrefly: ignore [unsupported-operation]
        optim_state = shard_params.optimizer_states[0][momentum_idx - 1]
        if (
            optim_state.nelement() == 1 and state_key != "momentum1"
        ):  # special handling for backward compatibility, momentum1 is rowwise state for rowwise_adagrad
            # single value state: one value per table
            (
                table_shard_metadata_to_optimizer_shard_metadata,
                optimizer_sharded_tensor_metadata,
            ) = self.get_optimizer_single_value_shard_metadata_and_global_metadata(
                shard_params.global_metadata,
                optim_state,
            )
        elif optim_state.dim() == 1:
            # rowwise state: param.shape[0] == state.shape[0], state.shape[1] == 1
            (
                table_shard_metadata_to_optimizer_shard_metadata,
                optimizer_sharded_tensor_metadata,
            ) = self.get_optimizer_rowwise_shard_metadata_and_global_metadata(
                shard_params.global_metadata,
                optim_state,
                self.sharding_dim,
                self.is_grid_sharded,
            )
        else:
            # pointwise state: param.shape == state.shape
            (
                table_shard_metadata_to_optimizer_shard_metadata,
                optimizer_sharded_tensor_metadata,
            ) = self.get_optimizer_pointwise_shard_metadata_and_global_metadata(
                shard_params.global_metadata,
                optim_state,
            )

        for optimizer_state, table_shard_local_metadata in zip(
            shard_params.optimizer_states, shard_params.local_metadata
        ):
            local_optimizer_shard_metadata = (
                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_local_metadata
                ]
            )
            momentum_local_shards.append(
                Shard(
                    # pyrefly: ignore [unsupported-operation]
                    optimizer_state[momentum_idx - 1],
                    local_optimizer_shard_metadata,
                )
            )

        # Convert optimizer state to DTensor if enabled
        if (
            table_config.dtensor_metadata is not None
            and table_config.dtensor_metadata.mesh
        ):
            dtensor_metadata = table_config.dtensor_metadata
            # if rowwise state we do Shard(0), regardless of how the table is sharded
            if optim_state.dim() == 1:
                stride = (1,)
                placements = (
                    (Replicate(), DTensorShard(0))
                    if dtensor_metadata.mesh is not None
                    and dtensor_metadata.mesh.ndim == 2
                    else (DTensorShard(0),)
                )
            else:
                stride = dtensor_metadata.stride
                placements = dtensor_metadata.placements

            return DTensor.from_local(
                local_tensor=LocalShardsWrapper(
                    local_shards=[x.tensor for x in momentum_local_shards],
                    # pyrefly: ignore [bad-argument-type]
                    local_offsets=[
                        x.metadata.shard_offsets for x in momentum_local_shards
                    ],
                ),
                device_mesh=dtensor_metadata.mesh,
                placements=placements,
                shape=optimizer_sharded_tensor_metadata.size,
                stride=stride,
                run_check=False,
            )
        else:
            # TODO we should be creating this in SPMD fashion (e.g. init_from_local_shards), and let it derive global metadata.
            return ShardedTensor._init_from_local_shards_and_global_metadata(
                local_shards=momentum_local_shards,
                sharded_tensor_metadata=optimizer_sharded_tensor_metadata,
                process_group=self._pg,
            )

    def get_optimizer_single_value_shard_metadata_and_global_metadata(
        self,
        table_global_metadata: ShardedTensorMetadata,
        optimizer_state: torch.Tensor,
    ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
        table_global_shards_metadata: List[ShardMetadata] = (
            table_global_metadata.shards_metadata
        )

        table_shard_metadata_to_optimizer_shard_metadata = {}
        for offset, table_shard_metadata in enumerate(table_global_shards_metadata):

            # pyrefly: ignore [missing-attribute]
            table_shard_metadata.placement._device = optimizer_state.device
            # Creating shardMetaData
            table_shard_metadata_to_optimizer_shard_metadata[table_shard_metadata] = (
                ShardMetadata(
                    shard_sizes=[1],  # single value optimizer state
                    shard_offsets=[offset],  # offset increases by 1 for each shard
                    placement=table_shard_metadata.placement,
                )
            )

        tensor_properties = TensorProperties(
            dtype=optimizer_state.dtype,
            layout=optimizer_state.layout,
            requires_grad=False,
        )
        # Creating ShardedTensorMetaData
        single_value_optimizer_st_metadata = ShardedTensorMetadata(
            shards_metadata=list(
                table_shard_metadata_to_optimizer_shard_metadata.values()
            ),
            size=torch.Size([len(table_global_shards_metadata)]),
            tensor_properties=tensor_properties,
        )

        return (
            table_shard_metadata_to_optimizer_shard_metadata,
            single_value_optimizer_st_metadata,
        )

    def get_optimizer_rowwise_shard_metadata_and_global_metadata(
        self,
        table_global_metadata: ShardedTensorMetadata,
        optimizer_state: torch.Tensor,
        sharding_dim: int,
        is_grid_sharded: bool = False,
    ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
        table_global_shards_metadata: List[ShardMetadata] = (
            table_global_metadata.shards_metadata
        )

        if sharding_dim == 1:
            # column-wise sharding
            # sort the metadata based on column offset and
            # we construct the momentum tensor in row-wise sharded way
            table_global_shards_metadata = sorted(
                table_global_shards_metadata,
                key=lambda shard: shard.shard_offsets[1],
            )

        table_shard_metadata_to_optimizer_shard_metadata = {}
        rolling_offset = 0
        for idx, table_shard_metadata in enumerate(table_global_shards_metadata):
            offset = table_shard_metadata.shard_offsets[0]

            if is_grid_sharded:
                # we use a rolling offset to calculate the current offset for shard to account for uneven row wise case for our shards
                offset = rolling_offset
                rolling_offset += table_shard_metadata.shard_sizes[0]
            elif sharding_dim == 1:
                # for column-wise sharding, we still create row-wise sharded metadata for optimizer
                # manually create a row-wise offset
                offset = idx * table_shard_metadata.shard_sizes[0]

            # pyrefly: ignore [missing-attribute]
            table_shard_metadata.placement._device = optimizer_state.device
            table_shard_metadata_to_optimizer_shard_metadata[table_shard_metadata] = (
                ShardMetadata(
                    shard_sizes=[table_shard_metadata.shard_sizes[0]],
                    shard_offsets=[offset],
                    placement=table_shard_metadata.placement,
                )
            )

        tensor_properties = TensorProperties(
            dtype=optimizer_state.dtype,
            layout=optimizer_state.layout,
            requires_grad=False,
        )
        len_rw_shards = (
            len(table_shard_metadata_to_optimizer_shard_metadata)
            if sharding_dim == 1 and not is_grid_sharded
            else 1
        )
        # for grid sharding, the row dimension is replicated CW shard times
        grid_shard_cw_count = (
            _get_grid_shard_cw_count(table_global_shards_metadata)
            if is_grid_sharded
            else 1
        )
        rowwise_optimizer_st_metadata = ShardedTensorMetadata(
            shards_metadata=list(
                table_shard_metadata_to_optimizer_shard_metadata.values()
            ),
            size=torch.Size(
                [table_global_metadata.size[0] * len_rw_shards * grid_shard_cw_count]
            ),
            tensor_properties=tensor_properties,
        )

        return (
            table_shard_metadata_to_optimizer_shard_metadata,
            rowwise_optimizer_st_metadata,
        )

    def get_optimizer_pointwise_shard_metadata_and_global_metadata(
        self,
        table_global_metadata: ShardedTensorMetadata,
        optimizer_state: torch.Tensor,
    ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
        table_global_shards_metadata: List[ShardMetadata] = (
            table_global_metadata.shards_metadata
        )

        table_shard_metadata_to_optimizer_shard_metadata = {}

        for table_shard_metadata in table_global_shards_metadata:
            # pyrefly: ignore [missing-attribute]
            table_shard_metadata.placement._device = optimizer_state.device
            table_shard_metadata_to_optimizer_shard_metadata[table_shard_metadata] = (
                ShardMetadata(
                    shard_sizes=table_shard_metadata.shard_sizes,
                    shard_offsets=table_shard_metadata.shard_offsets,
                    placement=table_shard_metadata.placement,
                )
            )
        tensor_properties = TensorProperties(
            dtype=optimizer_state.dtype,
            layout=optimizer_state.layout,
            requires_grad=False,
        )
        pointwise_optimizer_st_metadata = ShardedTensorMetadata(
            shards_metadata=list(
                table_shard_metadata_to_optimizer_shard_metadata.values()
            ),
            size=table_global_metadata.size,
            tensor_properties=tensor_properties,
        )

        return (
            table_shard_metadata_to_optimizer_shard_metadata,
            pointwise_optimizer_st_metadata,
        )

    def zero_grad(self, set_to_none: bool = False) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

    def step(self, closure: Any = None) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])


class ZeroCollisionKeyValueEmbeddingFusedOptimizer(FusedOptimizer):
    def __init__(  # noqa C901
        self,
        config: GroupedEmbeddingConfig,
        emb_module: SSDTableBatchedEmbeddingBags,
        sharded_embedding_weights_by_table: List[ShardedTensor],
        table_name_to_weight_count_per_rank: Dict[str, List[int]],
        sharded_embedding_weight_ids: Optional[List[ShardedTensor]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> None:
        """
        Implementation of a FusedOptimizer for KV ZCH computation kernel.
        The difference between this and KeyValueEmbeddingFusedOptimizer is that this optimizer
        support dynamic trained embedding weights and weights, instead of relying on fixed
        embedding table sizes.

        Args:
            config (GroupedEmbeddingConfig): the embedding config
            emb_module (SSDTableBatchedEmbeddingBags): the embedding module
            sharded_embedding_weights_by_table (List[ShardedTensor]): the sharded embedding weights
            table_name_to_weight_count_per_rank (Dict[str, List[int]]): the table name to weight count per rank
            sharded_embedding_weight_ids (Optional[List[ShardedTensor]]): the sharded embedding weight ids
            pg (Optional[dist.ProcessGroup]): the process group
        """
        self._emb_module: SSDTableBatchedEmbeddingBags = emb_module
        self._pg = pg
        self._my_rank: int = dist.get_rank(self._pg)
        self._config = config
        self._sharded_embedding_weight_ids: Optional[List[ShardedTensor]] = (
            sharded_embedding_weight_ids
        )
        self._table_name_to_weight_count_per_rank: Dict[str, List[int]] = (
            table_name_to_weight_count_per_rank
        )

        state: Dict[Any, Any] = {}
        param_group: Dict[str, Any] = {
            "params": [],
            "lr": emb_module.get_learning_rate(),
        }

        params: Dict[str, Union[torch.Tensor, ShardedTensor]] = {}

        sorted_id_tensors = (
            [
                sharded_t._local_shards[0].tensor
                for sharded_t in self._sharded_embedding_weight_ids
            ]
            if self._sharded_embedding_weight_ids
            else None
        )

        all_optimizer_states = emb_module.get_optimizer_state(
            sorted_id_tensor=sorted_id_tensors,
        )

        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")

        for emb_config, sharded_weight, opt_state in zip(
            emb_table_config_copy,
            sharded_embedding_weights_by_table,
            all_optimizer_states,
        ):
            param_key = emb_config.name + ".weight"
            state[sharded_weight] = {}
            param_group["params"].append(sharded_weight)
            params[param_key] = sharded_weight
            for key, value in opt_state.items():
                opt_sharded_t = create_virtual_sharded_tensors(
                    [emb_config], [value], self._pg
                )[0]
                state[sharded_weight][f"{emb_config.name}.{key}"] = opt_sharded_t

        super().__init__(params, state, [param_group])

    def zero_grad(self, set_to_none: bool = False) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

    def step(self, closure: Any = None) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

    def set_sharded_embedding_weight_ids(
        self, sharded_embedding_weight_ids: Optional[List[ShardedTensor]]
    ) -> None:
        self._sharded_embedding_weight_ids = sharded_embedding_weight_ids

    def _post_state_dict_hook(self, curr_state: Dict[str, Any]) -> None:
        logger.info("update optimizer state dict in state_dict_post_hook")
        embedding_weight_ids = (
            [
                sharded_t._local_shards[0].tensor
                for sharded_t in self._sharded_embedding_weight_ids
            ]
            if self._sharded_embedding_weight_ids is not None
            else None
        )
        all_optimizer_states = self._emb_module.get_optimizer_state(
            embedding_weight_ids,
            no_snapshot=False,
            should_flush=False,  # get embedding weights already flushed, no need to flush again here
        )
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")

        # The order of table_config is determined so put it as outer-loop for consistent traverse order across ranks
        for table_config, opt_states in zip(
            emb_table_config_copy,
            all_optimizer_states,
        ):
            for key, sharded_t_dict in curr_state.items():
                # update zero collision table's optimizer state
                if f".{table_config.name}.weight" in key:
                    for (_, opt_state_t), (sharded_t_k, sharded_t) in zip(
                        opt_states.items(), sharded_t_dict.items()
                    ):
                        logger.info(
                            f"update optimizer state for table {table_config.name} with state shape {opt_state_t.shape}, rank={self._my_rank}, weight_count_per_rank={self._table_name_to_weight_count_per_rank.get(table_config.name, None)}"
                        )
                        sharded_t.local_shards()[0].tensor = opt_state_t
                        create_virtual_table_local_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.local_metadata,
                            opt_state_t,
                            self._my_rank,
                        )
                        for shard in sharded_t.local_shards():
                            shard.metadata = table_config.local_metadata
                        new_sharded_t = ShardedTensor._init_from_local_shards(
                            sharded_t.local_shards(),
                            None,
                            None,
                            process_group=self._pg,
                        )
                        sharded_t_dict[sharded_t_k] = new_sharded_t


class EmbeddingFusedOptimizer(FusedOptimizer):
    def __init__(  # noqa C901
        self,
        config: GroupedEmbeddingConfig,
        emb_module: SplitTableBatchedEmbeddingBagsCodegen,
        pg: Optional[dist.ProcessGroup] = None,
        create_for_table: Optional[str] = None,
        param_weight_for_table: Optional[nn.Parameter] = None,
        embedding_weights_by_table: Optional[List[torch.Tensor]] = None,
        all_optimizer_states: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> None:
        """
        Implementation of a FusedOptimizer. Designed as a base class Embedding kernels

        create_for_table is an optional flag, which if passed in only creates the optimizer for a single table.
        This optimizer shares data with the broader optimizer (one per embedding kernel)
        and is used to share step and LR changes
        """
        self._emb_module: SplitTableBatchedEmbeddingBagsCodegen = emb_module
        self._pg = pg
        realign_shard_devices: bool = _weight_init_on_cpu_from_config(config)

        @dataclass
        class ShardParams:
            optimizer_states: List[Optional[Tuple[torch.Tensor]]]
            local_metadata: List[ShardMetadata]
            embedding_weights: List[torch.Tensor]
            dtensor_metadata: List[DTensorMetadata]

        def get_optimizer_single_value_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            table_shard_metadata_to_optimizer_shard_metadata = {}
            for offset, table_shard_metadata in enumerate(table_global_shards_metadata):
                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=[1],  # single value optimizer state
                    shard_offsets=[offset],  # offset increases by 1 for each shard
                    placement=table_shard_metadata.placement,
                )

            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            single_value_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=torch.Size([len(table_global_shards_metadata)]),
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                single_value_optimizer_st_metadata,
            )

        def get_optimizer_rowwise_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
            sharding_dim: int,
            is_grid_sharded: bool = False,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            if sharding_dim == 1:
                # column-wise sharding
                # sort the metadata based on column offset and
                # we construct the momentum tensor in row-wise sharded way
                table_global_shards_metadata = sorted(
                    table_global_shards_metadata,
                    key=lambda shard: shard.shard_offsets[1],
                )

            table_shard_metadata_to_optimizer_shard_metadata = {}
            rolling_offset = 0
            for idx, table_shard_metadata in enumerate(table_global_shards_metadata):
                offset = table_shard_metadata.shard_offsets[0]

                if is_grid_sharded:
                    # we use a rolling offset to calculate the current offset for shard to account for uneven row wise case for our shards
                    offset = rolling_offset
                    rolling_offset += table_shard_metadata.shard_sizes[0]
                elif sharding_dim == 1:
                    # for column-wise sharding, we still create row-wise sharded metadata for optimizer
                    # manually create a row-wise offset
                    offset = idx * table_shard_metadata.shard_sizes[0]

                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=[table_shard_metadata.shard_sizes[0]],
                    shard_offsets=[offset],
                    placement=table_shard_metadata.placement,
                )

            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            len_rw_shards = (
                len(table_shard_metadata_to_optimizer_shard_metadata)
                if sharding_dim == 1 and not is_grid_sharded
                else 1
            )
            # for grid sharding, the row dimension is replicated CW shard times
            grid_shard_cw_count = (
                _get_grid_shard_cw_count(table_global_shards_metadata)
                if is_grid_sharded
                else 1
            )
            rowwise_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=torch.Size(
                    [
                        table_global_metadata.size[0]
                        * len_rw_shards
                        * grid_shard_cw_count
                    ]
                ),
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                rowwise_optimizer_st_metadata,
            )

        def get_optimizer_pointwise_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            table_shard_metadata_to_optimizer_shard_metadata = {}

            for table_shard_metadata in table_global_shards_metadata:
                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=table_shard_metadata.shard_sizes,
                    shard_offsets=table_shard_metadata.shard_offsets,
                    placement=table_shard_metadata.placement,
                )
            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            pointwise_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=table_global_metadata.size,
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                pointwise_optimizer_st_metadata,
            )

        state: Dict[Any, Any] = {}
        param_group: Dict[str, Any] = {
            "params": [],
            "lr": emb_module.get_learning_rate(),
        }

        params: Dict[str, Union[torch.Tensor, ShardedTensor]] = {}

        # Fused optimizers use buffers (they don't use autograd) and we want to make sure
        # that state_dict look identical to no-fused version.
        table_to_shard_params: Dict[str, ShardParams] = {}

        embedding_weights_by_table = (
            embedding_weights_by_table or emb_module.split_embedding_weights()
        )

        all_optimizer_states = all_optimizer_states or emb_module.get_optimizer_state()
        optimizer_states_keys_by_table: Dict[str, List[str]] = {}
        for (
            table_config,
            optimizer_states,
            weight,
        ) in itertools.zip_longest(
            config.embedding_tables,
            all_optimizer_states,
            embedding_weights_by_table,
        ):
            # When EmbeddingFusedOptimizer is created for composability, only create state
            if create_for_table is not None and create_for_table != table_config.name:
                continue
            if table_config.name not in table_to_shard_params:
                table_to_shard_params[table_config.name] = ShardParams(
                    optimizer_states=[],
                    local_metadata=[],
                    embedding_weights=[],
                    dtensor_metadata=[],
                )
            optimizer_state_values = None
            if optimizer_states:
                optimizer_state_values = tuple(optimizer_states.values())
                for optimizer_state_value in optimizer_state_values:
                    assert (
                        table_config.local_rows == optimizer_state_value.size(0)
                        or optimizer_state_value.nelement() == 1  # single value state
                    )
                optimizer_states_keys_by_table[table_config.name] = list(
                    optimizer_states.keys()
                )
            local_metadata = table_config.local_metadata

            table_to_shard_params[table_config.name].optimizer_states.append(
                # pyrefly: ignore [bad-argument-type]
                optimizer_state_values
            )
            table_to_shard_params[table_config.name].local_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                local_metadata
            )
            table_to_shard_params[table_config.name].dtensor_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                table_config.dtensor_metadata
            )
            table_to_shard_params[table_config.name].embedding_weights.append(weight)

        seen_tables = set()
        for table_config in config.embedding_tables:
            if create_for_table is not None and create_for_table != table_config.name:
                continue
            if table_config.name in seen_tables:
                continue
            seen_tables.add(table_config.name)
            table_config_global_metadata: Optional[ShardedTensorMetadata] = (
                copy.deepcopy(table_config.global_metadata)
            )

            shard_params: ShardParams = table_to_shard_params[table_config.name]

            assert table_config_global_metadata is not None
            if create_for_table is None:
                local_weight_shards = []
                for local_weight, local_metadata in zip(
                    shard_params.embedding_weights, shard_params.local_metadata
                ):
                    # Under `weight_init_on_cpu` the weights are not on the device
                    # the plan recorded, so the metadata has to follow them. Gated
                    # so that for every other kernel a device mismatch still trips
                    # ShardedTensor's assertion instead of being papered over.
                    if realign_shard_devices:
                        local_metadata = align_shard_metadata_to_device(
                            local_metadata, local_weight.device
                        )
                    local_weight_shards.append(Shard(local_weight, local_metadata))
                    table_config_global_metadata.tensor_properties.dtype = (
                        local_weight.dtype
                    )
                    table_config_global_metadata.tensor_properties.requires_grad = (
                        local_weight.requires_grad
                    )
                # TODO share this logic to create the same TableBatchedEmbeddingSlice in FusedModules below
                weight = ShardedTensor._init_from_local_shards_and_global_metadata(
                    local_shards=local_weight_shards,
                    sharded_tensor_metadata=table_config_global_metadata,
                    process_group=self._pg,
                )
                param_key = table_config.name + ".weight"
            else:
                assert (
                    param_weight_for_table is not None
                ), "param_weight_for_table cannot be None when using create_for_table"
                weight = param_weight_for_table
                param_key = ""

            state[weight] = {}
            param_group["params"].append(weight)
            params[param_key] = weight

            sharding_dim: int = (
                1 if table_config.local_cols != table_config.embedding_dim else 0
            )

            is_grid_sharded: bool = (
                True
                if table_config.local_cols != table_config.embedding_dim
                and table_config.local_rows != table_config.num_embeddings
                else False
            )

            if all(
                opt_state is not None for opt_state in shard_params.optimizer_states
            ):

                def get_sharded_optim_state(
                    momentum_idx: int, state_key: str
                ) -> Union[ShardedTensor, DTensor]:
                    assert momentum_idx > 0
                    momentum_local_shards: List[Shard] = []
                    optimizer_sharded_tensor_metadata: ShardedTensorMetadata

                    # pyrefly: ignore [unsupported-operation]
                    optim_state = shard_params.optimizer_states[0][momentum_idx - 1]
                    if (
                        optim_state.nelement() == 1 and state_key != "momentum1"
                    ):  # special handling for backward compatibility, momentum1 is rowwise state for rowwise_adagrad
                        # single value state: one value per table
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_single_value_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                        )
                    elif optim_state.dim() == 1:
                        # rowwise state: param.shape[0] == state.shape[0], state.shape[1] == 1
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_rowwise_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                            sharding_dim,
                            is_grid_sharded,
                        )
                    else:
                        # pointwise state: param.shape == state.shape
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_pointwise_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                        )

                    for optimizer_state, table_shard_local_metadata in zip(
                        shard_params.optimizer_states, shard_params.local_metadata
                    ):
                        local_optimizer_shard_metadata = (
                            table_shard_metadata_to_optimizer_shard_metadata[
                                table_shard_local_metadata
                            ]
                        )
                        momentum_local_shards.append(
                            Shard(
                                # pyrefly: ignore [unsupported-operation]
                                optimizer_state[momentum_idx - 1],
                                local_optimizer_shard_metadata,
                            )
                        )

                    # Convert optimizer state to DTensor if enabled
                    if table_config.dtensor_metadata:
                        # if rowwise state we do Shard(0), regardless of how the table is sharded
                        if optim_state.dim() == 1:
                            stride = (1,)
                            placements = (
                                (Replicate(), DTensorShard(0))
                                # pyrefly: ignore [missing-attribute]
                                if table_config.dtensor_metadata.mesh.ndim == 2
                                else (DTensorShard(0),)
                            )
                        else:
                            stride = table_config.dtensor_metadata.stride
                            placements = table_config.dtensor_metadata.placements

                        return DTensor.from_local(
                            local_tensor=LocalShardsWrapper(
                                local_shards=[x.tensor for x in momentum_local_shards],
                                # pyrefly: ignore [bad-argument-type]
                                local_offsets=[
                                    x.metadata.shard_offsets
                                    for x in momentum_local_shards
                                ],
                            ),
                            device_mesh=table_config.dtensor_metadata.mesh,
                            placements=placements,
                            shape=optimizer_sharded_tensor_metadata.size,
                            stride=stride,
                            run_check=False,
                        )
                    else:
                        # TODO we should be creating this in SPMD fashion (e.g. init_from_local_shards), and let it derive global metadata.
                        return ShardedTensor._init_from_local_shards_and_global_metadata(
                            local_shards=momentum_local_shards,
                            sharded_tensor_metadata=optimizer_sharded_tensor_metadata,
                            process_group=self._pg,
                        )

                num_states: int = min(
                    # pyrefly: ignore [bad-argument-type]
                    [len(opt_state) for opt_state in shard_params.optimizer_states]
                )
                optimizer_state_keys = []
                if num_states > 0:
                    optimizer_state_keys = optimizer_states_keys_by_table[
                        table_config.name
                    ]
                for cur_state_idx in range(0, num_states):
                    if cur_state_idx == 0:
                        # for backward compatibility
                        cur_state_key = "momentum1"
                    else:
                        cur_state_key = optimizer_state_keys[cur_state_idx]

                    state[weight][f"{table_config.name}.{cur_state_key}"] = (
                        get_sharded_optim_state(cur_state_idx + 1, cur_state_key)
                    )

        super().__init__(params, state, [param_group])

    def zero_grad(self, set_to_none: bool = False) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

    def step(self, closure: Any = None) -> None:
        # pyrefly: ignore [bad-index]
        self._emb_module.set_learning_rate(self.param_groups[0]["lr"])

    def set_optimizer_step(self, step: int) -> None:
        self._emb_module.set_optimizer_step(step)

    def update_hyper_parameters(self, params_dict: Dict[str, Any]) -> None:
        self._emb_module.update_hyper_parameters(params_dict)


def _gen_named_parameters_by_table_ssd_pmt(
    emb_module: SSDTableBatchedEmbeddingBags,
    table_name_to_count: Dict[str, int],
    config: GroupedEmbeddingConfig,
    pg: Optional[dist.ProcessGroup] = None,
) -> Iterator[Tuple[str, nn.Parameter]]:
    """
    Return an iterator over module parameters that are embedding tables, yielding both the table
    name as well as the parameter itself. The embedding table is in the form of
    PartiallyMaterializedTensor to support windowed access.
    """
    pmts, _, _, _ = emb_module.split_embedding_weights()
    for table_config, pmt in zip(config.embedding_tables, pmts):
        table_name = table_config.name
        emb_table = pmt
        # pyrefly: ignore [bad-argument-type]
        weight: nn.Parameter = nn.Parameter(emb_table)
        # pyrefly: ignore [missing-attribute]
        weight._in_backward_optimizers = [EmptyFusedOptimizer()]
        yield (table_name, weight)


def _gen_named_parameters_by_table_fused(
    emb_module: SplitTableBatchedEmbeddingBagsCodegen,
    table_name_to_count: Dict[str, int],
    config: GroupedEmbeddingConfig,
    pg: Optional[dist.ProcessGroup] = None,
) -> Iterator[Tuple[str, TableBatchedEmbeddingSlice]]:
    # TODO: move logic to FBGEMM to avoid accessing fbgemm internals
    # Cache embedding_weights_by_table
    embedding_weights_by_table = emb_module.split_embedding_weights()
    # Cache all_optimizer_states
    all_optimizer_states = emb_module.get_optimizer_state()
    for t_idx, (_, dim, location, _) in enumerate(emb_module.embedding_specs):
        table_name = config.embedding_tables[t_idx].name
        if table_name not in table_name_to_count:
            continue
        table_count = table_name_to_count.pop(table_name)
        # Same-table shards are contiguous, but the final row shard may be shorter.
        if torch._utils_internal.justknobs_check(
            "torchrec/checkpoint:enable_local_shard_row_slicing"
        ):
            table_rows = sum(
                spec[0]
                for spec in emb_module.embedding_specs[t_idx : t_idx + table_count]
            )
        else:
            table_rows = table_count * emb_module.embedding_specs[t_idx][0]
        if emb_module.weights_precision == SparseType.INT8:
            dim += emb_module.int8_emb_row_dim_offset
        # pyrefly: ignore [bad-index]
        offset = emb_module.weights_physical_offsets[t_idx]
        weights: torch.Tensor
        if location == EmbeddingLocation.DEVICE.value:
            # pyrefly: ignore [bad-assignment]
            weights = emb_module.weights_dev
        elif location == EmbeddingLocation.HOST.value:
            # pyrefly: ignore [bad-assignment]
            weights = emb_module.weights_host
        else:
            # pyrefly: ignore [bad-assignment]
            weights = emb_module.weights_uvm
        weight = TableBatchedEmbeddingSlice(
            data=weights,
            # pyrefly: ignore [bad-argument-type]
            start_offset=offset,
            # pyrefly: ignore [bad-argument-type]
            end_offset=offset + table_rows * dim,
            num_embeddings=-1,
            embedding_dim=dim,
        )
        # this reuses logic in EmbeddingFusedOptimizer but is per table
        # pyrefly: ignore [missing-attribute]
        weight._in_backward_optimizers = [
            EmbeddingFusedOptimizer(
                config=config,
                emb_module=emb_module,
                pg=pg,
                create_for_table=table_name,
                param_weight_for_table=weight,
                embedding_weights_by_table=embedding_weights_by_table,
                all_optimizer_states=all_optimizer_states,
            )
        ]
        yield (table_name, weight)


def _gen_named_parameters_by_table_dense(
    emb_module: DenseTableBatchedEmbeddingBagsCodegen,
    table_name_to_count: Dict[str, int],
    config: GroupedEmbeddingConfig,
) -> Iterator[Tuple[str, TableBatchedEmbeddingSlice]]:
    # TODO: move logic to FBGEMM to avoid accessing fbgemm internals
    for t_idx, (_, dim) in enumerate(emb_module.embedding_specs):
        table_name = config.embedding_tables[t_idx].name
        if table_name not in table_name_to_count:
            continue
        table_count = table_name_to_count.pop(table_name)
        # Same-table shards are contiguous, but the final row shard may be shorter.
        if torch._utils_internal.justknobs_check(
            "torchrec/checkpoint:enable_local_shard_row_slicing"
        ):
            table_rows = sum(
                spec[0]
                for spec in emb_module.embedding_specs[t_idx : t_idx + table_count]
            )
        else:
            table_rows = table_count * emb_module.embedding_specs[t_idx][0]
        offset = emb_module.weights_physical_offsets[t_idx]
        weight = TableBatchedEmbeddingSlice(
            data=emb_module.weights,
            start_offset=offset,
            end_offset=offset + table_rows * dim,
            num_embeddings=-1,
            embedding_dim=dim,
        )
        yield (table_name, weight)


SplitWeightType = TypeVar("SplitWeightType")


class BaseBatchedEmbedding(BaseEmbedding, Generic[SplitWeightType]):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        torch._C._log_api_usage_once(f"torchrec.distributed.{self.__class__.__name__}")
        self._config = config
        self._pg = pg

        self._local_rows: List[int] = []
        self._weight_init_mins: List[float] = []
        self._weight_init_maxs: List[float] = []
        self._num_embeddings: List[int] = []
        self._embedding_dims: List[int] = []
        self._local_cols: List[int] = []
        self._row_offset: List[int] = []
        self._col_offset: List[int] = []
        self._feature_table_map: List[int] = []
        self.table_name_to_count: Dict[str, int] = {}
        self._param_per_table: Dict[str, TableBatchedEmbeddingSlice] = {}
        self._embedding_table_index_type: torch.dtype = get_embedding_table_index_type(
            config.fused_params
        )
        self._embedding_table_offset_type: torch.dtype = (
            get_embedding_table_offset_type(config.fused_params)
        )

        for idx, table_config in enumerate(self._config.embedding_tables):
            self._local_rows.append(table_config.local_rows)
            self._weight_init_mins.append(table_config.get_weight_init_min())
            self._weight_init_maxs.append(table_config.get_weight_init_max())
            self._num_embeddings.append(table_config.num_embeddings)
            self._embedding_dims.append(table_config.embedding_dim)
            self._row_offset.append(
                table_config.local_metadata.shard_offsets[0]
                if table_config.local_metadata
                and len(table_config.local_metadata.shard_offsets) > 0
                else 0
            )
            self._col_offset.append(
                table_config.local_metadata.shard_offsets[1]
                if table_config.local_metadata
                and len(table_config.local_metadata.shard_offsets) > 1
                else 0
            )
            self._local_cols.append(table_config.local_cols)
            self._feature_table_map.extend([idx] * table_config.num_features())
            if table_config.name not in self.table_name_to_count:
                self.table_name_to_count[table_config.name] = 0
            self.table_name_to_count[table_config.name] += 1

    def init_parameters(self) -> None:
        # initialize embedding weights
        assert len(self._num_embeddings) == len(self.split_embedding_weights())
        for rows, emb_dim, weight_init_min, weight_init_max, param in zip(
            self._local_rows,
            self._local_cols,
            self._weight_init_mins,
            self._weight_init_maxs,
            self.split_embedding_weights(),
        ):
            # pyrefly: ignore [missing-attribute]
            assert param.shape == (rows, emb_dim)
            # pyrefly: ignore [missing-attribute]
            if param.data.dtype in [
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ]:
                # pyrefly: ignore [missing-attribute]
                tmp_param = torch.zeros(param.shape, device=param.device)
                tmp_param.uniform_(weight_init_min, weight_init_max).to(
                    # pyrefly: ignore [missing-attribute]
                    param.data.dtype
                )
                # pyrefly: ignore [missing-attribute]
                param.data.copy_(tmp_param)
            else:
                # pyrefly: ignore [missing-attribute]
                param.data.uniform_(
                    weight_init_min,
                    weight_init_max,
                )

    def forward(
        self,
        features: KeyedJaggedTensor,
    ) -> torch.Tensor:
        forward_args: Dict[str, Any] = {}
        identities_and_metadata = self._get_hash_zch_identities_and_metadata(features)
        if identities_and_metadata is not None:
            hash_zch_identities, hash_zch_runtime_meta = identities_and_metadata
            forward_args["hash_zch_identities"] = hash_zch_identities
            if hash_zch_runtime_meta is not None:
                forward_args["hash_zch_runtime_meta"] = hash_zch_runtime_meta

        if len(forward_args) == 0:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_offset_type),
            )
        else:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_offset_type),
                **forward_args,
            )

    # pyrefly: ignore [bad-override]
    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> Dict[str, Any]:
        self.flush()
        return get_state_dict(
            self._config.embedding_tables,
            # pyrefly: ignore [bad-argument-type]
            self.split_embedding_weights(),
            self._pg,
            destination,
            prefix,
            realign_shard_devices=_weights_may_be_off_plan_device(self),
        )

    def split_embedding_weights(self) -> List[SplitWeightType]:
        # pyrefly: ignore [bad-return]
        return self.emb_module.split_embedding_weights()

    @property
    @abc.abstractmethod
    def emb_module(
        self,
    ) -> Union[
        DenseTableBatchedEmbeddingBagsCodegen,
        SplitTableBatchedEmbeddingBagsCodegen,
        IntNBitTableBatchedEmbeddingBagsCodegen,
    ]: ...

    @property
    def config(self) -> GroupedEmbeddingConfig:
        return self._config

    def flush(self) -> None:
        pass

    def purge(self) -> None:
        pass

    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, param in zip(
            self._config.embedding_tables,
            self.emb_module.split_embedding_weights(),
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            # pyrefly: ignore [invalid-yield]
            yield key, param

    def named_parameters_by_table(
        self,
    ) -> Iterator[Tuple[str, TableBatchedEmbeddingSlice]]:
        """
        Like named_parameters(), but yields table_name and embedding_weights which are wrapped in TableBatchedEmbeddingSlice.
        For a single table with multiple shards (i.e CW) these are combined into one table/weight.
        Used in composability.
        """
        for name, param in self._param_per_table.items():
            yield name, param


def _assert_local_cols_divisible_by_4(config: GroupedEmbeddingConfig) -> None:
    for table in config.embedding_tables:
        assert table.local_cols % 4 == 0, (
            f"table {table.name} has local_cols={table.local_cols} "
            "not divisible by 4. "
            "This is required by FBGEMM CUDA operations. "
            "Consider adjusting min_partition or column shard dimensions "
            "in your planner constraints so that local_cols is divisible by 4."
        )


class KeyValueEmbedding(BaseBatchedEmbedding[torch.Tensor], FusedOptimizerModule):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config, pg, device)

        assert (
            len(config.embedding_tables) > 0
        ), "Expected to see at least one table in SSD TBE, but found 0."
        assert (
            len({table.embedding_dim for table in config.embedding_tables}) == 1
        ), "Currently we expect all tables in SSD TBE to have the same embedding dimension."
        _assert_local_cols_divisible_by_4(config)

        ssd_tbe_params, device = _populate_ssd_tbe_params(config, device)
        compute_kernel = config.embedding_tables[0].compute_kernel
        embedding_location = compute_kernel_to_embedding_location(compute_kernel)

        self._emb_module: SSDTableBatchedEmbeddingBags = SSDTableBatchedEmbeddingBags(
            embedding_specs=list(zip(self._local_rows, self._local_cols)),
            feature_table_map=self._feature_table_map,
            ssd_cache_location=SSDEmbeddingLocation(embedding_location.value),
            pooling_mode=SSDPoolingMode.NONE,
            pg=pg,
            device=device,
            **ssd_tbe_params,
        )

        logger.info(
            f"tbe_unique_id:{self._emb_module.tbe_unique_id} => table name to count dict:{self.table_name_to_count}"
        )

        self._optim: KeyValueEmbeddingFusedOptimizer = KeyValueEmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
        )
        # pyrefly: ignore [bad-override]
        self._param_per_table: Dict[str, nn.Parameter] = dict(
            _gen_named_parameters_by_table_ssd_pmt(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=pg,
            )
        )
        self.init_parameters()

    def init_parameters(self) -> None:
        """
        An advantage of SSD TBE is that we don't need to init weights. Hence skipping.
        """
        pass

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> SSDTableBatchedEmbeddingBags:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        """
        SSD Embedding fuses backward with backward.
        """
        return self._optim

    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
        no_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Args:
            no_snapshot (bool): the tensors in the returned dict are
                PartiallyMaterializedTensors. this argument controls wether the
                PartiallyMaterializedTensor owns a RocksDB snapshot handle. True means the
                PartiallyMaterializedTensor doesn't have a RocksDB snapshot handle.  False means the
                PartiallyMaterializedTensor has a RocksDB snapshot handle
        """
        # in the case no_snapshot=False, a flush is required. we rely on the flush operation in
        # ShardedEmbeddingBagCollection._pre_state_dict_hook()

        emb_tables, _, _, _ = self.split_embedding_weights(no_snapshot=no_snapshot)
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")
        ret = get_state_dict(
            emb_table_config_copy,
            emb_tables,
            self._pg,
            destination,
            prefix,
        )
        return ret

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        """
        Only allowed ways to get state_dict.
        """
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after PEA deprecation
            # pyrefly: ignore [bad-argument-type]
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    # pyrefly: ignore [bad-override]
    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, PartiallyMaterializedTensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights()[0],
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            yield key, tensor

    def get_named_split_embedding_weights_snapshot(self, prefix: str = "") -> Iterator[
        Tuple[
            str,
            Union[ShardedTensor, PartiallyMaterializedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
        ]
    ]:
        """
        Return an iterator over embedding tables, yielding both the table name as well as the embedding
        table itself. The embedding table is in the form of PartiallyMaterializedTensor with a valid
        RocksDB snapshot to support windowed access.
        optional ShardedTensor for weight_id, this won't be used here as this is non-kvzch
        optional ShardedTensor for bucket_cnt, this won't be used here as this is non-kvzch
        optional ShardedTensor for metadata, this won't be used here as this is non-kvzch
        """
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights(no_snapshot=False)[0],
        ):
            key = append_prefix(prefix, f"{config.name}")
            yield key, tensor, None, None, None

    def flush(self) -> None:
        """
        Flush the embeddings in cache back to SSD. Should be pretty expensive.
        """
        self.emb_module.flush()

    def purge(self) -> None:
        """
        Reset the cache space. This is needed when we load state dict.
        """
        # TODO: move the following to SSD TBE.
        self.emb_module.lxu_cache_weights.zero_()
        self.emb_module.lxu_cache_state.fill_(-1)

    # Todo: [Raahul46]: Add a intermediate parent class between embedding and kv to support these functions
    def create_rocksdb_hard_link_snapshot(self) -> None:
        """
        Create a RocksDB checkpoint. This is needed before we call state_dict() for publish.
        """
        self.emb_module.create_rocksdb_hard_link_snapshot()

    # pyrefly: ignore [bad-override]
    def split_embedding_weights(self, no_snapshot: bool = True) -> Tuple[
        List[PartiallyMaterializedTensor],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
    ]:
        # pyrefly: ignore [bad-return]
        return self.emb_module.split_embedding_weights(no_snapshot)


def _drop_last_split_ids(emb_module: SSDTableBatchedEmbeddingBags) -> None:
    """Has the TBE's next export scan the table rather than reuse the ids kept
    from a raw-row checkpoint, as after its forward. An older fbgemm_gpu lacks
    the call, as it lacks the externally written tables, whose writes no
    forward need follow."""
    if hasattr(emb_module, "drop_last_split_ids"):
        emb_module.drop_last_split_ids()


class ZeroCollisionKeyValueEmbedding(
    BaseBatchedEmbedding[torch.Tensor], FusedOptimizerModule
):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        backend_type: BackendType = BackendType.SSD,
        embedding_cache_mode: bool = False,
    ) -> None:
        super().__init__(config, pg, device)

        assert (
            len(config.embedding_tables) > 0
        ), "Expected to see at least one table in SSD TBE, but found 0."
        assert (
            len({table.embedding_dim for table in config.embedding_tables}) == 1
        ), "Currently we expect all tables in SSD TBE to have the same embedding dimension."
        assert (
            config.is_using_virtual_table()
        ), "Try to create ZeroCollisionKeyValueEmbedding for non virtual tables"
        assert embedding_cache_mode == config.enable_embedding_update, (
            f"Embedding_cache kernel is {embedding_cache_mode} "
            f"but embedding config has enable_embedding_update {config.enable_embedding_update}"
        )
        _assert_local_cols_divisible_by_4(config)

        ssd_tbe_params, device = _populate_ssd_tbe_params(config, device)
        self._bucket_spec: List[Tuple[int, int, int]] = (
            _get_sharded_local_buckets_for_zero_collision(
                self._config.embedding_tables, self._pg
            )
        )
        _populate_zero_collision_tbe_params(
            ssd_tbe_params,
            self._bucket_spec,
            config,
            backend_type,
            embedding_cache_mode,
        )
        self.embedding_cache_mode = embedding_cache_mode
        if ssd_tbe_params.get("kv_zch_params", None) is not None:
            self.embedding_cache_mode = ssd_tbe_params[
                "kv_zch_params"
            ].embedding_cache_mode
        compute_kernel = config.embedding_tables[0].compute_kernel
        embedding_location = compute_kernel_to_embedding_location(compute_kernel)

        # every split_embeding_weights call is expensive, since it iterates over all the elements in the backend kv db
        # use split weights result cache so that multiple calls in the same train iteration will only trigger once
        self._split_weights_res: Optional[
            Tuple[
                List[ShardedTensor],
                List[ShardedTensor],
                List[ShardedTensor],
                Optional[List[ShardedTensor]],
            ]
        ] = None

        self._emb_module: SSDTableBatchedEmbeddingBags = SSDTableBatchedEmbeddingBags(
            embedding_specs=list(zip(self._num_embeddings, self._local_cols)),
            feature_table_map=self._feature_table_map,
            ssd_cache_location=SSDEmbeddingLocation(embedding_location.value),
            pooling_mode=SSDPoolingMode.NONE,
            backend_type=backend_type,
            pg=pg,
            device=device,
            **ssd_tbe_params,
        )

        logger.info(
            f"tbe_unique_id:{self._emb_module.tbe_unique_id} => table name to count dict:{self.table_name_to_count}"
        )
        self._table_name_to_weight_count_per_rank: Dict[str, List[int]] = {}
        self._init_sharded_split_embedding_weights()  # this will populate self._split_weights_res
        self._optim: ZeroCollisionKeyValueEmbeddingFusedOptimizer = (
            ZeroCollisionKeyValueEmbeddingFusedOptimizer(
                config,
                self._emb_module,
                # pyrefly: ignore [unsupported-operation]
                sharded_embedding_weights_by_table=self._split_weights_res[0],
                table_name_to_weight_count_per_rank=self._table_name_to_weight_count_per_rank,
                # pyrefly: ignore [unsupported-operation]
                sharded_embedding_weight_ids=self._split_weights_res[1],
                pg=pg,
            )
        )
        # pyrefly: ignore [bad-override]
        self._param_per_table: Dict[str, nn.Parameter] = dict(
            _gen_named_parameters_by_table_ssd_pmt(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=pg,
            )
        )
        self.init_parameters()

    def init_parameters(self) -> None:
        """
        An advantage of KV TBE is that we don't need to init weights. Hence skipping.
        """
        pass

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> SSDTableBatchedEmbeddingBags:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        """
        SSD Embedding fuses backward with backward.
        """
        return self._optim

    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
        no_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Args:
            no_snapshot (bool): the tensors in the returned dict are
                PartiallyMaterializedTensors. this argument controls wether the
                PartiallyMaterializedTensor owns a RocksDB snapshot handle. True means the
                PartiallyMaterializedTensor doesn't have a RocksDB snapshot handle.  False means the
                PartiallyMaterializedTensor has a RocksDB snapshot handle
        """
        # in the case no_snapshot=False, a flush is required. we rely on the flush operation in
        # ShardedEmbeddingBagCollection._pre_state_dict_hook()

        emb_tables, _, _, _ = self.split_embedding_weights(no_snapshot=no_snapshot)
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")
        ret = get_state_dict(
            emb_table_config_copy,
            emb_tables,
            self._pg,
            destination,
            prefix,
        )
        return ret

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        """
        Only allowed ways to get state_dict.
        """
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after PEA deprecation
            # pyrefly: ignore [bad-argument-type]
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    # pyrefly: ignore [bad-override]
    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, Union[PartiallyMaterializedTensor, torch.Tensor]]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights()[0],
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            yield key, tensor

    # initialize sharded _split_weights_res if it's None
    # this method is used to generate sharded embedding weights once for all following state_dict
    # calls in checkpointing and publishing.
    # When training is resumed, the cached value will be reset to None and the value needs to be
    # rebuilt for next checkpointing and publishing, as the weight id, weight embedding will be updated
    # during training in backend k/v store.
    def _init_sharded_split_embedding_weights(
        self, prefix: str = "", force_regenerate: bool = False
    ) -> None:
        if not force_regenerate and self._split_weights_res is not None:
            return

        pmt_list, weight_ids_list, bucket_cnt_list, metadata_list = (
            self.split_embedding_weights(
                no_snapshot=False,
            )
        )
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            none_throws(
                none_throws(
                    emb_table.local_metadata,
                    f"local_metadata is None for emb_table: {emb_table.name}",
                ).placement,
                f"placement is None for local_metadata of emb table: {emb_table.name}",
            )._device = torch.device("cpu")

        pmt_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            pmt_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
        )
        weight_id_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            # pyrefly: ignore [bad-argument-type]
            weight_ids_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
        )
        bucket_cnt_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            # pyrefly: ignore [bad-argument-type]
            bucket_cnt_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
            use_param_size_as_rows=True,
        )
        metadata_sharded_t_list = None
        if metadata_list is not None:
            metadata_sharded_t_list = create_virtual_sharded_tensors(
                emb_table_config_copy,
                metadata_list,
                self._pg,
                prefix,
                self._table_name_to_weight_count_per_rank,
            )

        # pyrefly: ignore [bad-argument-type]
        assert len(pmt_list) == len(weight_ids_list) == len(bucket_cnt_list)
        assert (
            len(pmt_sharded_t_list)
            == len(weight_id_sharded_t_list)
            == len(bucket_cnt_sharded_t_list)
        )
        if metadata_list is not None:
            assert metadata_sharded_t_list is not None
            assert len(pmt_list) == len(metadata_list)
            assert len(pmt_sharded_t_list) == len(metadata_sharded_t_list)

        self._split_weights_res = (
            pmt_sharded_t_list,
            weight_id_sharded_t_list,
            bucket_cnt_sharded_t_list,
            metadata_sharded_t_list,
        )

    def get_named_split_embedding_weights_snapshot(self, prefix: str = "") -> Iterator[
        Tuple[
            str,
            Union[ShardedTensor, PartiallyMaterializedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
        ]
    ]:
        """
        Return an iterator over embedding tables, for each table yielding
        table name,
        PMT for embedding table with a valid RocksDB snapshot to support tensor IO
        optional ShardedTensor for weight_id
        optional ShardedTensor for bucket_cnt
        optional ShardedTensor for metadata
        """
        self._init_sharded_split_embedding_weights()
        # pyrefly: ignore [unsupported-operation]
        self._optim.set_sharded_embedding_weight_ids(self._split_weights_res[1])

        # pyrefly: ignore [unsupported-operation]
        pmt_sharded_t_list = self._split_weights_res[0]
        # pyrefly: ignore [unsupported-operation]
        weight_id_sharded_t_list = self._split_weights_res[1]
        # pyrefly: ignore [unsupported-operation]
        bucket_cnt_sharded_t_list = self._split_weights_res[2]
        # pyrefly: ignore [unsupported-operation]
        metadata_sharded_t_list = self._split_weights_res[3]
        for table_idx, pmt_sharded_t in enumerate(pmt_sharded_t_list):
            table_config = self._config.embedding_tables[table_idx]
            key = append_prefix(prefix, f"{table_config.name}")
            metadata_sharded_t = None
            if metadata_sharded_t_list is not None:
                metadata_sharded_t = metadata_sharded_t_list[table_idx]

            yield key, pmt_sharded_t, weight_id_sharded_t_list[
                table_idx
            ], bucket_cnt_sharded_t_list[table_idx], metadata_sharded_t

    def flush(self) -> None:
        """
        Flush the embeddings in cache back to SSD. Should be pretty expensive.
        """
        self.emb_module.flush()

    def purge(self) -> None:
        """
        Reset the cache space. This is needed when we load state dict.
        """
        # TODO: move the following to SSD TBE.
        self.emb_module.lxu_cache_weights.zero_()
        self.emb_module.lxu_cache_state.fill_(-1)

    def create_rocksdb_hard_link_snapshot(self) -> None:
        """
        Create a RocksDB checkpoint. This is needed before we call state_dict() for publish.
        """
        self.emb_module.create_rocksdb_hard_link_snapshot()

    # pyrefly: ignore [bad-override]
    def split_embedding_weights(
        self, no_snapshot: bool = True, should_flush: bool = False
    ) -> Tuple[
        Union[List[PartiallyMaterializedTensor], List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
    ]:
        return self.emb_module.split_embedding_weights(no_snapshot, should_flush)

    def invalidate_split_weights(self, *, keep_last_split_ids: bool = False) -> None:
        """Drops the split weights and ids that checkpoints and publishes export,
        and the ids that the TBE keeps from a raw-row checkpoint, so that the next
        export reads the table anew: forward and the cache kernels' updates call
        it, and a writer outside the kernel calls it once its writes may have
        changed the rows, before the next export. An export keeps what it read
        until the next call, so it must wait for the writes in flight.
        keep_last_split_ids drops only the kernel's cached split, keeping the ids
        that the optimizer and the TBE hold from the last export:
        reuse_last_split_ids() then has the next split reuse the TBE's, e.g. a
        publish's after a raw-row checkpoint save."""
        self._split_weights_res = None
        if keep_last_split_ids:
            return
        self._optim.set_sharded_embedding_weight_ids(sharded_embedding_weight_ids=None)
        _drop_last_split_ids(self.emb_module)

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        # reset split weights during training
        self.invalidate_split_weights()

        return self.emb_module(
            indices=features.values().long(),
            offsets=features.offsets().long(),
            weights=features.weights_or_none(),
        )


class ZeroCollisionEmbeddingCache(ZeroCollisionKeyValueEmbedding):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        backend_type: BackendType = BackendType.SSD,
    ) -> None:
        super().__init__(
            config,
            pg,
            device,
            backend_type,
            True,  # embedding_cache_mode
        )

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        # in the case of embedding_cache_mode, we don't need backward pass, so call forward in no_grad mode
        with torch.no_grad():
            return super().forward(features)

    def update(self, embeddings: KeyedJaggedTensor) -> None:
        """
        Update the embedding table with the new embeddings.
        """
        self.invalidate_split_weights()
        self.emb_module.direct_write_embedding(
            embeddings.values(), embeddings.offsets(), embeddings.weights()
        )


_HOST_MEM_LOG_SECS_ENV = "TORCHREC_KVZCH_HOST_MEM_LOG_SECS"
_HOST_MEM_VMSTAT_KEYS = (
    "numa_miss",
    "numa_foreign",
    "numa_other",
    "pgscan_kswapd",
    "pgscan_direct",
    "pgsteal_kswapd",
    "pgsteal_direct",
    "allocstall_normal",
    "allocstall_movable",
    "compact_stall",
    "pgmajfault",
)
_host_mem_logger_started: bool = False


def _read_host_mem_stats() -> str:
    parts = []
    node_root = "/sys/devices/system/node"
    for node in sorted(d for d in os.listdir(node_root) if d.startswith("node")):
        fields = {}
        with open(os.path.join(node_root, node, "meminfo")) as f:
            for line in f:
                # "Node 0 MemFree:  123 kB"
                tokens = line.split()
                if len(tokens) >= 4:
                    fields[tokens[2].rstrip(":")] = int(tokens[3]) // (1024 * 1024)
        if not any(fields.get(k) for k in ("MemFree", "FilePages", "AnonPages")):
            continue
        parts.append(
            f"{node} free={fields.get('MemFree')}G file={fields.get('FilePages')}G"
            f" anon={fields.get('AnonPages')}G"
        )
    with open("/proc/vmstat") as f:
        vm = dict(line.split() for line in f)
    parts.append(" ".join(f"{k}={vm.get(k)}" for k in _HOST_MEM_VMSTAT_KEYS))
    rss_kb = 0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
    # Pinned host memory held by the PyTorch caching host allocator in this rank.
    host_memory_stats = getattr(torch.cuda, "host_memory_stats", None)
    pinned = (
        host_memory_stats()
        if torch.cuda.is_available() and host_memory_stats is not None
        else {}
    )
    parts.append(
        f"rank_rss={rss_kb // (1024 * 1024)}G"
        f" pinned_held={pinned.get('allocated_bytes.current', 0) // 2**30}G"
        f" pinned_active={pinned.get('active_bytes.current', 0) // 2**30}G"
        f" pinned_blocks={pinned.get('allocations.current', 0)}"
        f" pinned_active_blocks={pinned.get('active_requests.current', 0)}"
        f" pinned_peak={pinned.get('allocated_bytes.peak', 0) // 2**30}G"
        f" pinned_host_allocs={pinned.get('num_host_alloc', 0)}"
        f" pinned_host_alloc_s={pinned.get('host_alloc_time.total', 0) / 1e6:.1f}"
    )
    return " | ".join(parts)


_PINNED_TRIM_MIN_IDLE_GB_ENV = "TORCHREC_KVZCH_PINNED_TRIM_MIN_IDLE_GB"
_PINNED_TRIM_EVERY_N_CALLS_ENV = "TORCHREC_KVZCH_PINNED_TRIM_EVERY_N_CALLS"
_PINNED_TRIM_MIN_INTERVAL_SECS_ENV = "TORCHREC_KVZCH_PINNED_TRIM_MIN_INTERVAL_SECS"


class _PinnedHostCacheTrimmer:
    """Returns idle cached pinned host blocks to the OS once they pile up.

    PyTorch's caching host allocator never releases a freed pinned block on its
    own, so a producer queue that deepens while training stalls (e.g. the
    pinned DPP batch queue during a checkpoint) leaves its high-water mark
    pinned and resident for the rest of the job. Every ``every_n_calls`` calls,
    and at most once per ``min_interval_s``, this releases all cached blocks if
    ``held - active`` is at least ``min_idle_gb``. Only blocks that are free
    and whose stream events completed are released, so results do not change;
    the cost is the cudaFreeHost time now and a cudaHostAlloc if the queue
    deepens again.
    """

    def __init__(
        self, min_idle_gb: float, every_n_calls: int, min_interval_s: float
    ) -> None:
        self._min_idle_bytes = int(min_idle_gb * 2**30)
        self._every_n_calls: int = max(1, every_n_calls)
        self._min_interval_s = min_interval_s
        self._calls = 0
        self._last_trim_s: Optional[float] = None
        self._host_allocs_after_last_trim = 0
        self._host_alloc_us_after_last_trim = 0.0
        self.num_trims = 0

    @classmethod
    def from_env(cls) -> Optional["_PinnedHostCacheTrimmer"]:
        min_idle_gb = float(os.environ.get(_PINNED_TRIM_MIN_IDLE_GB_ENV, "0"))
        if (
            min_idle_gb <= 0
            or not hasattr(torch._C, "_host_emptyCache")
            or not hasattr(torch.cuda, "host_memory_stats")
        ):
            return None
        return cls(
            min_idle_gb=min_idle_gb,
            every_n_calls=int(os.environ.get(_PINNED_TRIM_EVERY_N_CALLS_ENV, "100")),
            min_interval_s=float(
                os.environ.get(_PINNED_TRIM_MIN_INTERVAL_SECS_ENV, "900")
            ),
        )

    def maybe_trim(self) -> bool:
        self._calls += 1
        if self._calls % self._every_n_calls != 0:
            return False
        now = time.monotonic()
        if (
            self._last_trim_s is not None
            and now - self._last_trim_s < self._min_interval_s
        ):
            return False
        before = torch.cuda.host_memory_stats()
        held = before.get("allocated_bytes.current", 0)
        idle = held - before.get("active_bytes.current", 0)
        if idle < self._min_idle_bytes:
            return False
        torch._C._host_emptyCache()
        after = torch.cuda.host_memory_stats()
        elapsed_s = time.monotonic() - now
        # Allocations since the previous trim are what that trim cost later.
        realloc_count = (
            before.get("num_host_alloc", 0) - self._host_allocs_after_last_trim
        )
        realloc_s = (
            before.get("host_alloc_time.total", 0) - self._host_alloc_us_after_last_trim
        ) / 1e6
        self._host_allocs_after_last_trim = after.get("num_host_alloc", 0)
        self._host_alloc_us_after_last_trim = after.get("host_alloc_time.total", 0)
        self._last_trim_s = time.monotonic()
        self.num_trims += 1
        logger.info(
            f"[kvzch-pinned-trim] #{self.num_trims} held {held / 2**30:.1f}G"
            f" -> {after.get('allocated_bytes.current', 0) / 2**30:.1f}G"
            f" (idle {idle / 2**30:.1f}G, blocks"
            f" {before.get('allocations.current', 0)}"
            f" -> {after.get('allocations.current', 0)}) in {elapsed_s:.2f}s;"
            f" host allocs since previous trim: {realloc_count}"
            f" ({realloc_s:.1f}s)"
        )
        return True


_pinned_trimmer: Optional[_PinnedHostCacheTrimmer] = None
_pinned_trimmer_initialized: bool = False


def maybe_trim_pinned_host_cache() -> None:
    """Counts a call, if TORCHREC_KVZCH_PINNED_TRIM_MIN_IDLE_GB is set, of a trimmer
    of PyTorch's caching host allocator shared by the process: every
    TORCHREC_KVZCH_PINNED_TRIM_EVERY_N_CALLS calls (default 100), and at most once per
    TORCHREC_KVZCH_PINNED_TRIM_MIN_INTERVAL_SECS (default 900), it releases the idle
    cached pinned blocks if at least that many GiB of them are idle. The KVZCH
    enrichment cache calls it from its forward."""
    global _pinned_trimmer, _pinned_trimmer_initialized
    if float(os.environ.get(_PINNED_TRIM_MIN_IDLE_GB_ENV, "0")) <= 0:
        return
    if not _pinned_trimmer_initialized:
        _pinned_trimmer_initialized = True
        _pinned_trimmer = _PinnedHostCacheTrimmer.from_env()
        if _pinned_trimmer is not None:
            logger.info(
                f"{_PINNED_TRIM_MIN_IDLE_GB_ENV} set: trimming idle cached pinned"
                " host memory"
            )
    if _pinned_trimmer is not None and not torch.compiler.is_compiling():
        _pinned_trimmer.maybe_trim()


def maybe_start_host_mem_logger() -> None:
    """Log per-NUMA-node memory and /proc/vmstat reclaim/NUMA counters every
    TORCHREC_KVZCH_HOST_MEM_LOG_SECS seconds from local rank 0 (host-wide view)."""
    global _host_mem_logger_started
    interval_s = float(os.environ.get(_HOST_MEM_LOG_SECS_ENV, "0"))
    if _host_mem_logger_started or interval_s <= 0 or get_local_rank() != 0:
        return
    _host_mem_logger_started = True

    def _run() -> None:
        while True:
            try:
                logger.info(f"[kvzch-host-mem] {_read_host_mem_stats()}")
            except (OSError, ValueError, IndexError) as e:
                logger.warning(f"[kvzch-host-mem] read failed: {e}")
            time.sleep(interval_s)

    threading.Thread(target=_run, name="kvzch_host_mem_logger", daemon=True).start()


class ZeroCollisionEmbeddingEnrichmentCache(ZeroCollisionKeyValueEmbedding):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        backend_type: BackendType = BackendType.SSD,
    ) -> None:
        super().__init__(
            config,
            pg,
            device,
            backend_type,
            True,  # embedding_cache_mode
        )
        maybe_start_host_mem_logger()

    @property
    def direct_backend_gather_enabled(self) -> bool:
        return self.emb_module.direct_backend_gather_enabled

    def prefetch_direct_backend_gather(
        self, features: KeyedJaggedTensor
    ) -> torch.Tensor:
        """Prefetch direct-gather rows on the current stream for a later forward."""
        if not self.direct_backend_gather_enabled:
            raise ValueError("Direct backend gather must be enabled for prefetch")
        self.emb_module.prefetch(
            indices=features.values().long(),
            offsets=features.offsets().long(),
            weights=features.weights_or_none(),
        )
        output = self.get_prefetched_direct_backend_output()
        if output is None:
            raise RuntimeError("Direct backend prefetch did not produce rows")
        return output

    def get_prefetched_direct_backend_output(self) -> Optional[torch.Tensor]:
        """Return the SSD-owned pending rows without consuming them."""
        return self.emb_module.get_prefetched_direct_backend_output()

    def clear_prefetched_direct_backend_output(self) -> None:
        """Drop pending rows without resetting the owner-local cache."""
        self.emb_module.clear_prefetched_direct_backend_output()

    def owner_local_cache_last_hit_counts(self) -> Optional[Tuple[int, int]]:
        return self.emb_module.owner_local_cache_last_hit_counts()

    def purge(self) -> None:
        super().purge()
        self.emb_module.reset_enrichment_cache()

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        maybe_trim_pinned_host_cache()
        # in the case of embedding_cache_mode, we don't need backward pass, so call forward in no_grad mode
        with torch.no_grad():
            return super().forward(features)

    def update(self, embeddings: KeyedJaggedTensor) -> None:
        """
        Update the embedding table with the new embeddings.

        An enrichment write carries each raw id as two float32 lanes; weights as
        wide as the table are rows, and go to update_rows.
        """
        weights = embeddings.weights_or_none()
        if (
            weights is not None
            and weights.dim() == 2
            and weights.size(1) == self._local_cols[0]
        ):
            self.update_rows(embeddings)
            return
        self.invalidate_split_weights()
        self.emb_module.enrichment_query_id(
            embeddings.values(), embeddings.offsets(), embeddings.weights()
        )

    def update_rows(self, embeddings: KeyedJaggedTensor) -> None:
        """
        Write rows of the table's width that the trainer already has (e.g. an
        item embedding feature) through the enrichment write path, into keys
        whose rows are absent or all-zero.
        """
        if not self.emb_module.ssd_db._has_method("set_embedding_cache_rows_cuda"):
            raise RuntimeError(
                "KVZCH row writes need an fbgemm_gpu build with "
                "set_embedding_cache_rows_cuda; rebuild light_cli"
            )
        self.invalidate_split_weights()
        self.emb_module.enrichment_write_rows(
            embeddings.values(), embeddings.offsets(), embeddings.weights()
        )


class BatchedFusedEmbedding(BaseBatchedEmbedding[torch.Tensor], FusedOptimizerModule):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config, pg, device)

        managed: List[EmbeddingLocation] = []
        compute_devices: List[ComputeDevice] = []
        for table in config.embedding_tables:
            if device is not None and device.type == "cuda":
                compute_devices.append(ComputeDevice.CUDA)
                managed.append(
                    compute_kernel_to_embedding_location(table.compute_kernel)
                )
            elif device is not None and device.type == "mtia":
                compute_devices.append(ComputeDevice.MTIA)
                # Set EmbeddingLocation.HOST to make embedding op in FBGEMM choose CPU path.
                # But the tensor will still be created on MTIA with device type "mtia".
                managed.append(EmbeddingLocation.HOST)
            else:
                compute_devices.append(ComputeDevice.CPU)
                managed.append(EmbeddingLocation.HOST)

        weights_precision = data_type_to_sparse_type(config.data_type)

        enable_res, res_params = _populate_res_params(config)
        fused_params = config.fused_params or {}
        enable_res_hbm_grid_assembly = fused_params.pop(
            ENABLE_RES_HBM_GRID_ASSEMBLY_STR, False
        )
        if FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER in fused_params:
            fused_params = dict(fused_params)
            fused_params.pop(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER)
        if "cache_precision" not in fused_params:
            fused_params["cache_precision"] = weights_precision

        fused_params[ENABLE_RAW_EMBEDDING_STREAMING_STR] = enable_res
        logger.info(
            f"BatchedFusedEmbedding: uvm_host_mapped={fused_params.get('uvm_host_mapped', False)}"
        )

        self._weight_init_on_cpu: bool = _weight_init_on_cpu_from_config(
            config, type(self).__name__
        )

        self._emb_module: SplitTableBatchedEmbeddingBagsCodegen = (
            SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=list(
                    zip(self._local_rows, self._local_cols, managed, compute_devices)
                ),
                feature_table_map=self._feature_table_map,
                pooling_mode=PoolingMode.NONE,
                weights_precision=weights_precision,
                device=device,
                table_names=[t.name for t in config.embedding_tables],
                embedding_shard_info=list(
                    zip(
                        self._num_embeddings,
                        self._embedding_dims,
                        self._row_offset,
                        self._col_offset,
                    )
                ),
                res_params=res_params,
                **fused_params,
            )
        )
        _maybe_install_res_grid_assembly(
            self._emb_module, config, enable_res_hbm_grid_assembly
        )
        self._optim: EmbeddingFusedOptimizer = EmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
        )
        self.init_parameters()

    @property
    def _param_per_table(self) -> Dict[str, TableBatchedEmbeddingSlice]:
        return dict(
            _gen_named_parameters_by_table_fused(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=self._pg,
            )
        )

    @_param_per_table.setter
    def _param_per_table(self, v: Dict[str, TableBatchedEmbeddingSlice]) -> None:
        self.__dict__["_param_per_table"] = v

    @property
    def emb_module(
        self,
    ) -> SplitTableBatchedEmbeddingBagsCodegen:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        return self._optim

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """
        By convention, fused parameters are designated as buffers because they no longer
        have gradients available to external optimizers.
        """
        # TODO can delete this override once SEA is removed
        yield from ()

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after SEA deprecation
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    def flush(self) -> None:
        self._emb_module.flush()

    def purge(self) -> None:
        self._emb_module.reset_cache_states()

    def wait_for_forward(self) -> None:
        """
        Wait for any pending Triton forward kernel to complete.

        This should be called before collective operations (e.g., ALLTOALL for
        output distribution) to ensure the forward kernel has completed on all
        ranks. Without this synchronization, NCCL collectives may time out
        because different ranks reach the collective at different times (since
        Triton kernels run asynchronously).

        The underlying TritonTableBatchedEmbeddingBags records a CUDA event after
        the forward kernel completes, and this method waits on that event.
        """
        if hasattr(self._emb_module, "wait_for_forward"):
            # pyrefly: ignore [not-callable]
            self._emb_module.wait_for_forward()


class ShardedBatchedFusedEmbedding(BatchedFusedEmbedding):
    """
    Fully Sharded Version of BatchedFusedEmbedding.

    This is used with DMPCollection when ShardingStrategy.FULLY_SHARDED is enabled.

    Collective Communications:
        - Forward pass: Launches async reduce_scatter on weights via replica_pg
          to average weights across sharding groups.
        - Backward pass: Performs all_gather on weights via replica_pg to restore
          full weights before gradient computation.
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        env: Optional[ShardingEnv] = None,
    ) -> None:
        super().__init__(config, pg, device)

        assert isinstance(
            env, ShardingEnv2D
        ), "env is required for ShardedBatchedFusedEmbeddingBag"
        self._env: ShardingEnv2D = env

        self.weights_sharded = False
        self._input_tensor = None
        # pyrefly: ignore [not-callable]
        self._element_size = self._emb_module.weights_dev.element_size()
        # pyrefly: ignore [bad-assignment]
        self._original_shape: torch.Size = self._emb_module.weights_dev.shape
        # pyrefly: ignore [bad-assignment]
        self._unsharded_param: torch.Tensor = self._emb_module.weights_dev
        self._shard_buf_nbytes: int = 0
        self._shard_buf: Optional[torch.Tensor] = None

        self._async_stream: torch.cuda.Stream = torch.cuda.Stream(
            device=self._emb_module.weights_dev.device
        )
        self._async_work: Optional[dist.Work] = None
        self._async_event: Optional[torch.cuda.Event] = None
        self._rs_awaitable: Optional[ReduceScatterResizeAwaitable] = None

        self.register_full_backward_pre_hook(
            # pyrefly: ignore [bad-argument-type]
            self._hybird_sharded_backward_hook,
        )

    def _all_gather_table_weights(self) -> None:
        """
        All-gather embedding weights from sharded state back to full weights.

        Collective Communication:
            - all_gather_into_tensor on replica_pg (synchronous)

        This is called during the backward pass (via backward hook) to restore
        full embedding weights before gradient computation.
        """
        if not self.weights_sharded:
            return
        self.ensure_reduce_scatter_complete()
        shard_buf = none_throws(self._shard_buf)
        shard_size = shard_buf.numel()
        padded_total_size = shard_size * self._env.num_sharding_groups()

        self._unsharded_param.untyped_storage().resize_(
            padded_total_size * self._element_size
        )
        output_tensor = self._unsharded_param

        # the original tensor that is tied to autograd is resized to padding num elements
        # however, numel() will return the original size, which can cause collective mismatch
        # we create an empty tensor that shares the same storage with the original tensor to the
        # full padded amount. this allows us to use the tensor in all_gather without error
        if padded_total_size != self._unsharded_param.numel():
            output_tensor = torch.empty(
                0,
                dtype=self._unsharded_param.dtype,
                device=self._unsharded_param.device,
            )
            # pyrefly: ignore [no-matching-overload]
            output_tensor.set_(
                self._unsharded_param.untyped_storage(),
                0,  # storage_offset
                (padded_total_size,),  # size
            )

        with record_function("## 2d_allgather_fully_sharded ##"):
            dist.all_gather_into_tensor(
                output_tensor=output_tensor,
                input_tensor=shard_buf,
                group=self._env.replica_pg,
                async_op=False,
            )
        self._emb_module.weights_dev = self._unsharded_param[
            : self._original_shape.numel()
        ]
        shard_buf.untyped_storage().resize_(0)
        self.weights_sharded = False

    def _hybird_sharded_backward_hook(
        self, module: nn.Module, grad_input: List[torch.Tensor]
    ) -> None:
        self._all_gather_table_weights()

    def get_rs_awaitable(self) -> Optional[ReduceScatterResizeAwaitable]:
        """
        Get the current reduce scatter awaitable.
        This can be used by higher-level modules to compose awaitables.
        """
        return self._rs_awaitable

    def ensure_reduce_scatter_complete(self) -> None:
        """
        Ensure the reduce scatter and resize operation is complete.

        This is a no-op if the reduce scatter is already complete or if
        no reduce scatter is pending.

        Users can call this during training to ensure the async reduce scatter
        is finished before proceeding with other operations.
        """
        if self._rs_awaitable is not None:
            self._rs_awaitable.wait()
            self._rs_awaitable = None

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        embs = super().forward(features)
        if self.training:
            self._async_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._async_stream):
                self._rs_awaitable = self._reduce_scatter_weights_async()
        return embs

    def _reduce_scatter_weights_async(self) -> ReduceScatterResizeAwaitable:
        """
        Launch async reduce scatter but defer the resize operation.
        Returns an awaitable that will perform resize on wait().

        Collective Communication:
            - reduce_scatter_tensor with ReduceOp.AVG on replica_pg (async)

        This allows the resize operation to be deferred until the result is actually needed,
        maximizing overlap between async communication and computation.
        """
        with torch.no_grad():
            self.weights_sharded = True

            # pyrefly: ignore [not-callable]
            total_size = self._emb_module.weights_dev.numel()

            num_groups = self._env.num_sharding_groups()
            shard_size = (total_size + num_groups - 1) // num_groups  # ceil division
            padded_total_size = shard_size * num_groups
            padding_size = padded_total_size - total_size

            # pyrefly: ignore [not-callable]
            self._input_tensor = self._emb_module.weights_dev.contiguous()
            if padding_size > 0:
                # ideally, we want to avoid padding as this has will cause a short 2x emb memory spike
                self._input_tensor = torch.nn.functional.pad(
                    # pyrefly: ignore [not-callable]
                    self._emb_module.weights_dev.contiguous(),
                    (0, padding_size),
                    value=0.0,
                )

            if self._shard_buf is None:
                # pyrefly: ignore [no-matching-overload]
                self._shard_buf = torch.empty(
                    shard_size,
                    dtype=self._emb_module.weights_dev.dtype,
                    device=self._emb_module.weights_dev.device,
                )
                self._shard_buf_nbytes = self._shard_buf.untyped_storage().nbytes()
            else:
                self._shard_buf.untyped_storage().resize_(self._shard_buf_nbytes)

            with record_function("## 2d_reduce_scatter_fully_sharded ##"):
                self._async_work = dist.reduce_scatter_tensor(
                    output=self._shard_buf,
                    input=self._input_tensor,
                    op=dist.ReduceOp.AVG,
                    group=self._env.replica_pg,
                    async_op=True,
                )

            self._async_event = torch.cuda.Event(enable_timing=False, blocking=False)
            self._async_event.record(self._async_stream)

            def resize_callback() -> None:
                # pyrefly: ignore [not-callable]
                self._emb_module.weights_dev.untyped_storage().resize_(0)
                # pyrefly: ignore [bad-argument-type]
                self._emb_module.weights_dev = self._shard_buf
                # padding tensor we resize to 0 and set pointer to None, no op if no padding
                # pyrefly: ignore [missing-attribute]
                self._input_tensor.untyped_storage().resize_(0)
                self._input_tensor = None

            return ReduceScatterResizeAwaitable(
                async_work=self._async_work,
                async_event=self._async_event,
                shard_buf=self._shard_buf,
                resize_callback=resize_callback,
            )


class BatchedDenseEmbedding(BaseBatchedEmbedding[torch.Tensor]):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config, pg, device)

        weights_precision = data_type_to_sparse_type(config.data_type)
        fused_params = config.fused_params or {}
        output_dtype = fused_params.get("output_dtype", SparseType.FP32)
        use_cpu: bool = (
            device is None
            or device.type == "cpu"
            or (not (torch.cuda.is_available() or torch.mtia.is_available()))
        )
        self._emb_module: DenseTableBatchedEmbeddingBagsCodegen = (
            DenseTableBatchedEmbeddingBagsCodegen(
                list(zip(self._local_rows, self._local_cols)),
                feature_table_map=self._feature_table_map,
                pooling_mode=PoolingMode.NONE,
                use_cpu=use_cpu,
                weights_precision=weights_precision,
                output_dtype=output_dtype,
                use_mtia=device is not None and device.type == "mtia",
            )
        )
        self._param_per_table: Dict[str, TableBatchedEmbeddingSlice] = dict(
            _gen_named_parameters_by_table_dense(
                self._emb_module, self.table_name_to_count.copy(), self._config
            )
        )
        self.init_parameters()

    @property
    def emb_module(
        self,
    ) -> DenseTableBatchedEmbeddingBagsCodegen:
        return self._emb_module

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        yield from ()

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        combined_key = "/".join(
            [config.name for config in self._config.embedding_tables]
        )
        yield append_prefix(prefix, f"{combined_key}.weight"), cast(
            nn.Parameter, self._emb_module.weights
        )


class BaseBatchedEmbeddingBag(BaseEmbedding, Generic[SplitWeightType]):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
    ) -> None:
        super().__init__()
        torch._C._log_api_usage_once(f"torchrec.distributed.{self.__class__.__name__}")
        self._config = config
        self._pg = pg

        self._pooling: PoolingMode = pooling_type_to_pooling_mode(
            config.pooling,
            # pyrefly: ignore [bad-argument-type]
            sharding_type,
        )

        self._local_rows: List[int] = []
        self._weight_init_mins: List[float] = []
        self._weight_init_maxs: List[float] = []
        self._num_embeddings: List[int] = []
        self._embedding_dims: List[int] = []
        self._local_cols: List[int] = []
        self._row_offset: List[int] = []
        self._col_offset: List[int] = []
        self._feature_table_map: List[int] = []
        self._emb_names: List[str] = []
        self._lengths_per_emb: List[int] = []
        self.table_name_to_count: Dict[str, int] = {}
        self._param_per_table: Dict[str, TableBatchedEmbeddingSlice] = {}
        self._embedding_table_index_type: torch.dtype = get_embedding_table_index_type(
            config.fused_params
        )
        self._embedding_table_offset_type: torch.dtype = (
            get_embedding_table_offset_type(config.fused_params)
        )

        for idx, table_config in enumerate(self._config.embedding_tables):
            self._local_rows.append(table_config.local_rows)
            self._weight_init_mins.append(table_config.get_weight_init_min())
            self._weight_init_maxs.append(table_config.get_weight_init_max())
            self._num_embeddings.append(table_config.num_embeddings)
            self._embedding_dims.append(table_config.embedding_dim)
            self._row_offset.append(
                table_config.local_metadata.shard_offsets[0]
                if table_config.local_metadata
                and len(table_config.local_metadata.shard_offsets) > 0
                else 0
            )
            self._col_offset.append(
                table_config.local_metadata.shard_offsets[1]
                if table_config.local_metadata
                and len(table_config.local_metadata.shard_offsets) > 1
                else 0
            )
            self._local_cols.append(table_config.local_cols)
            self._feature_table_map.extend([idx] * table_config.num_features())
            if table_config.name not in self.table_name_to_count:
                self.table_name_to_count[table_config.name] = 0
            self.table_name_to_count[table_config.name] += 1

    def init_parameters(self) -> None:
        # initialize embedding weights
        assert len(self._num_embeddings) == len(self.split_embedding_weights())
        for rows, emb_dim, weight_init_min, weight_init_max, param in zip(
            self._local_rows,
            self._local_cols,
            self._weight_init_mins,
            self._weight_init_maxs,
            self.split_embedding_weights(),
        ):
            # pyrefly: ignore [missing-attribute]
            assert param.shape == (rows, emb_dim)
            # pyrefly: ignore [missing-attribute]
            if param.data.dtype in [
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ]:
                # pyrefly: ignore [missing-attribute]
                tmp_param = torch.zeros(param.shape, device=param.device)
                tmp_param.uniform_(weight_init_min, weight_init_max).to(
                    # pyrefly: ignore [missing-attribute]
                    param.data.dtype
                )
                # pyrefly: ignore [missing-attribute]
                param.data.copy_(tmp_param)
            else:
                # pyrefly: ignore [missing-attribute]
                param.data.uniform_(
                    weight_init_min,
                    weight_init_max,
                )

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        forward_args: Dict[str, Any] = {}
        identities_and_metadata = self._get_hash_zch_identities_and_metadata(features)
        if identities_and_metadata is not None:
            hash_zch_identities, hash_zch_runtime_meta = identities_and_metadata
            forward_args["hash_zch_identities"] = hash_zch_identities
            if hash_zch_runtime_meta is not None:
                forward_args["hash_zch_runtime_meta"] = hash_zch_runtime_meta

        weights = features.weights_or_none()
        if weights is not None and not torch.is_floating_point(weights):
            weights = None
        if features.variable_stride_per_key():
            if isinstance(self.emb_module, DenseTableBatchedEmbeddingBagsCodegen):
                forward_args.update(
                    {
                        "batch_size_per_feature_per_rank": features.stride_per_key_per_rank()
                    }
                )
            if isinstance(
                self.emb_module,
                (SplitTableBatchedEmbeddingBagsCodegen, SSDTableBatchedEmbeddingBags),
            ):
                forward_args.update(
                    {
                        "batch_size_per_feature_per_rank": features.stride_per_key_per_rank(),
                        "vbe_output": vbe_output,
                        "vbe_output_offsets": vbe_output_offsets,
                    }
                )

        if (
            len(forward_args) == 0
            and weights is None
            and isinstance(self.emb_module, DenseTableBatchedEmbeddingBagsCodegen)
        ):
            out = _dense_tbe_lookup(
                self.emb_module,
                features.values().to(self._embedding_table_index_type),
                features.offsets().to(self._embedding_table_offset_type),
            )
            if out is not None:
                return out
        if len(forward_args) == 0:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_offset_type),
                per_sample_weights=weights,
            )
        else:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_offset_type),
                per_sample_weights=weights,
                **forward_args,
            )

    # pyrefly: ignore [bad-override]
    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> Dict[str, Any]:
        self.flush()
        return get_state_dict(
            self._config.embedding_tables,
            # pyrefly: ignore [bad-argument-type]
            self.split_embedding_weights(),
            self._pg,
            destination,
            prefix,
            realign_shard_devices=_weights_may_be_off_plan_device(self),
        )

    def split_embedding_weights(self) -> List[SplitWeightType]:
        # pyrefly: ignore [bad-return]
        return self.emb_module.split_embedding_weights()

    @property
    @abc.abstractmethod
    def emb_module(
        self,
    ) -> Union[
        DenseTableBatchedEmbeddingBagsCodegen,
        SplitTableBatchedEmbeddingBagsCodegen,
        IntNBitTableBatchedEmbeddingBagsCodegen,
    ]: ...

    @property
    def config(self) -> GroupedEmbeddingConfig:
        return self._config

    def flush(self) -> None:
        pass

    def purge(self) -> None:
        pass

    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, tensor in zip(
            self._config.embedding_tables,
            self.emb_module.split_embedding_weights(),
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            # pyrefly: ignore [invalid-yield]
            yield key, tensor

    def named_parameters_by_table(
        self,
    ) -> Iterator[Tuple[str, TableBatchedEmbeddingSlice]]:
        """
        Like named_parameters(), but yields table_name and embedding_weights which are wrapped in TableBatchedEmbeddingSlice.
        For a single table with multiple shards (i.e CW) these are combined into one table/weight.
        Used in composability.
        """
        for name, param in self._param_per_table.items():
            yield name, param


class KeyValueEmbeddingBag(BaseBatchedEmbeddingBag[torch.Tensor], FusedOptimizerModule):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
    ) -> None:
        super().__init__(config, pg, device, sharding_type)

        assert (
            len(config.embedding_tables) > 0
        ), "Expected to see at least one table in SSD TBE, but found 0."
        _assert_local_cols_divisible_by_4(config)

        ssd_tbe_params, device = _populate_ssd_tbe_params(config, device)
        compute_kernel = config.embedding_tables[0].compute_kernel
        embedding_location = compute_kernel_to_embedding_location(compute_kernel)

        self._emb_module: SSDTableBatchedEmbeddingBags = SSDTableBatchedEmbeddingBags(
            embedding_specs=list(zip(self._local_rows, self._local_cols)),
            feature_table_map=self._feature_table_map,
            ssd_cache_location=SSDEmbeddingLocation(embedding_location.value),
            pooling_mode=SSDPoolingMode(self._pooling.value),
            pg=pg,
            device=device,
            **ssd_tbe_params,
        )

        logger.info(
            f"tbe_unique_id:{self._emb_module.tbe_unique_id} => table name to count dict:{self.table_name_to_count}"
        )

        self._optim: KeyValueEmbeddingFusedOptimizer = KeyValueEmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
        )
        # pyrefly: ignore [bad-override]
        self._param_per_table: Dict[str, nn.Parameter] = dict(
            _gen_named_parameters_by_table_ssd_pmt(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=pg,
            )
        )
        self.init_parameters()

    def init_parameters(self) -> None:
        """
        An advantage of SSD TBE is that we don't need to init weights. Hence
        skipping.
        """
        pass

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> SSDTableBatchedEmbeddingBags:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        """
        SSD Embedding fuses backward with backward.
        """
        return self._optim

    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
        no_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Args:
            no_snapshot (bool): the tensors in the returned dict are
                PartiallyMaterializedTensors. this argument controls wether the
                PartiallyMaterializedTensor owns a RocksDB snapshot handle. True means the
                PartiallyMaterializedTensor doesn't have a RocksDB snapshot handle.  False means the
                PartiallyMaterializedTensor has a RocksDB snapshot handle
        """
        # in the case no_snapshot=False, a flush is required. we rely on the flush operation in
        # ShardedEmbeddingBagCollection._pre_state_dict_hook()

        emb_tables, _, _, _ = self.split_embedding_weights(no_snapshot=no_snapshot)
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")
        ret = get_state_dict(
            emb_table_config_copy,
            emb_tables,
            self._pg,
            destination,
            prefix,
        )
        return ret

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        """
        Only allowed ways to get state_dict.
        """
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after PEA deprecation
            # pyrefly: ignore [bad-argument-type]
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    # pyrefly: ignore [bad-override]
    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, PartiallyMaterializedTensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights()[0],
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            yield key, tensor

    def get_named_split_embedding_weights_snapshot(self, prefix: str = "") -> Iterator[
        Tuple[
            str,
            Union[ShardedTensor, PartiallyMaterializedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
        ]
    ]:
        """
        Return an iterator over embedding tables, yielding both the table name as well as the embedding
        table itself. The embedding table is in the form of PartiallyMaterializedTensor with a valid
        RocksDB snapshot to support windowed access.
        optional ShardedTensor for weight_id, this won't be used here as this is non-kvzch
        optional ShardedTensor for bucket_cnt, this won't be used here as this is non-kvzch
        optional ShardedTensor for metadata, this won't be used here as this is non-kvzch
        """
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights(no_snapshot=False)[0],
        ):
            key = append_prefix(prefix, f"{config.name}")
            yield key, tensor, None, None, None

    def flush(self) -> None:
        """
        Flush the embeddings in cache back to SSD. Should be pretty expensive.
        """
        self.emb_module.flush()

    def purge(self) -> None:
        """
        Reset the cache space. This is needed when we load state dict.
        """
        # TODO: move the following to SSD TBE.
        self.emb_module.lxu_cache_weights.zero_()
        self.emb_module.lxu_cache_state.fill_(-1)

    def create_rocksdb_hard_link_snapshot(self) -> None:
        """
        Create a RocksDB checkpoint. This is needed before we call state_dict() for publish.
        """
        self.emb_module.create_rocksdb_hard_link_snapshot()

    # pyrefly: ignore [bad-override]
    def split_embedding_weights(self, no_snapshot: bool = True) -> Tuple[
        List[PartiallyMaterializedTensor],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
    ]:
        # pyrefly: ignore [bad-return]
        return self.emb_module.split_embedding_weights(no_snapshot)


class ZeroCollisionKeyValueEmbeddingBag(
    BaseBatchedEmbeddingBag[torch.Tensor], FusedOptimizerModule
):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        backend_type: BackendType = BackendType.SSD,
    ) -> None:
        super().__init__(config, pg, device, sharding_type)

        assert (
            len(config.embedding_tables) > 0
        ), "Expected to see at least one table in SSD TBE, but found 0."
        assert (
            len({table.embedding_dim for table in config.embedding_tables}) == 1
        ), "Currently we expect all tables in SSD TBE to have the same embedding dimension."
        assert (
            config.is_using_virtual_table()
        ), "Try to create ZeroCollisionKeyValueEmbeddingBag for non virtual tables"

        _assert_local_cols_divisible_by_4(config)

        ssd_tbe_params, device = _populate_ssd_tbe_params(config, device)
        self._bucket_spec: List[Tuple[int, int, int]] = (
            _get_sharded_local_buckets_for_zero_collision(
                self._config.embedding_tables, self._pg
            )
        )
        _populate_zero_collision_tbe_params(
            ssd_tbe_params, self._bucket_spec, config, backend_type
        )
        self._kv_zch_params: KVZCHParams = ssd_tbe_params["kv_zch_params"]
        compute_kernel = config.embedding_tables[0].compute_kernel
        embedding_location = compute_kernel_to_embedding_location(compute_kernel)

        # every split_embeding_weights call is expensive, since it iterates over all the elements in the backend kv db
        # use split weights result cache so that multiple calls in the same train iteration will only trigger once
        self._split_weights_res: Optional[
            Tuple[
                List[ShardedTensor],
                List[ShardedTensor],
                List[ShardedTensor],
                Optional[List[ShardedTensor]],
            ]
        ] = None

        self._emb_module: SSDTableBatchedEmbeddingBags = SSDTableBatchedEmbeddingBags(
            embedding_specs=list(zip(self._num_embeddings, self._local_cols)),
            feature_table_map=self._feature_table_map,
            ssd_cache_location=SSDEmbeddingLocation(embedding_location.value),
            pooling_mode=SSDPoolingMode(self._pooling.value),
            backend_type=backend_type,
            pg=pg,
            device=device,
            **ssd_tbe_params,
        )

        logger.info(
            f"tbe_unique_id:{self._emb_module.tbe_unique_id} => table name to count dict:{self.table_name_to_count}"
        )
        self._table_name_to_weight_count_per_rank: Dict[str, List[int]] = {}
        self._init_sharded_split_embedding_weights()  # this will populate self._split_weights_res
        self._optim: ZeroCollisionKeyValueEmbeddingFusedOptimizer = (
            ZeroCollisionKeyValueEmbeddingFusedOptimizer(
                config,
                self._emb_module,
                # pyrefly: ignore [unsupported-operation]
                sharded_embedding_weights_by_table=self._split_weights_res[0],
                table_name_to_weight_count_per_rank=self._table_name_to_weight_count_per_rank,
                # pyrefly: ignore [unsupported-operation]
                sharded_embedding_weight_ids=self._split_weights_res[1],
                pg=pg,
            )
        )
        # pyrefly: ignore [bad-override]
        self._param_per_table: Dict[str, nn.Parameter] = dict(
            _gen_named_parameters_by_table_ssd_pmt(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=pg,
            )
        )
        self.init_parameters()

    def init_parameters(self) -> None:
        """
        An advantage of KV TBE is that we don't need to init weights. Hence skipping.
        """
        pass

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> SSDTableBatchedEmbeddingBags:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        """
        SSD Embedding fuses backward with backward.
        """
        return self._optim

    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
        no_snapshot: bool = True,
    ) -> Dict[str, Any]:
        """
        Args:
            no_snapshot (bool): the tensors in the returned dict are
                PartiallyMaterializedTensors. this argument controls wether the
                PartiallyMaterializedTensor owns a RocksDB snapshot handle. True means the
                PartiallyMaterializedTensor doesn't have a RocksDB snapshot handle.  False means the
                PartiallyMaterializedTensor has a RocksDB snapshot handle
        """
        # in the case no_snapshot=False, a flush is required. we rely on the flush operation in
        # ShardedEmbeddingBagCollection._pre_state_dict_hook()

        emb_tables, _, _, _ = self.split_embedding_weights(no_snapshot=no_snapshot)
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            # pyrefly: ignore [missing-attribute]
            emb_table.local_metadata.placement._device = torch.device("cpu")
        ret = get_state_dict(
            emb_table_config_copy,
            emb_tables,
            self._pg,
            destination,
            prefix,
        )
        return ret

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        """
        Only allowed ways to get state_dict.
        """
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after PEA deprecation
            # pyrefly: ignore [bad-argument-type]
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    # pyrefly: ignore [bad-override]
    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, Union[PartiallyMaterializedTensor, torch.Tensor]]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in BaseBatchedEmbedding.named_split_embedding_weights"
        for config, tensor in zip(
            self._config.embedding_tables,
            self.split_embedding_weights()[0],
        ):
            key = append_prefix(prefix, f"{config.name}.weight")
            yield key, tensor

    # initialize sharded _split_weights_res if it's None
    # this method is used to generate sharded embedding weights once for all following state_dict
    # calls in checkpointing and publishing.
    # When training is resumed, the cached value will be reset to None and the value needs to be
    # rebuilt for next checkpointing and publishing, as the weight id, weight embedding will be updated
    # during training in backend k/v store.
    def _init_sharded_split_embedding_weights(
        self, prefix: str = "", force_regenerate: bool = False
    ) -> None:
        if not force_regenerate and self._split_weights_res is not None:
            return

        pmt_list, weight_ids_list, bucket_cnt_list, metadata_list = (
            self.split_embedding_weights(
                no_snapshot=False,
            )
        )
        emb_table_config_copy = copy.deepcopy(self._config.embedding_tables)
        for emb_table in emb_table_config_copy:
            none_throws(
                none_throws(
                    emb_table.local_metadata,
                    f"local_metadata is None for emb_table: {emb_table.name}",
                ).placement,
                f"placement is None for local_metadata of emb table: {emb_table.name}",
            )._device = torch.device("cpu")

        pmt_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            pmt_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
        )
        weight_id_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            # pyrefly: ignore [bad-argument-type]
            weight_ids_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
        )
        bucket_cnt_sharded_t_list = create_virtual_sharded_tensors(
            emb_table_config_copy,
            # pyrefly: ignore [bad-argument-type]
            bucket_cnt_list,
            self._pg,
            prefix,
            self._table_name_to_weight_count_per_rank,
            use_param_size_as_rows=True,
        )
        metadata_sharded_t_list = None
        if metadata_list is not None:
            metadata_sharded_t_list = create_virtual_sharded_tensors(
                emb_table_config_copy,
                metadata_list,
                self._pg,
                prefix,
                self._table_name_to_weight_count_per_rank,
            )

        # pyrefly: ignore [bad-argument-type]
        assert len(pmt_list) == len(weight_ids_list) == len(bucket_cnt_list)
        assert (
            len(pmt_sharded_t_list)
            == len(weight_id_sharded_t_list)
            == len(bucket_cnt_sharded_t_list)
        )
        if metadata_list is not None:
            assert metadata_sharded_t_list is not None
            assert len(pmt_list) == len(metadata_list)
            assert len(pmt_sharded_t_list) == len(metadata_sharded_t_list)

        self._split_weights_res = (
            pmt_sharded_t_list,
            weight_id_sharded_t_list,
            bucket_cnt_sharded_t_list,
            metadata_sharded_t_list,
        )

    def get_named_split_embedding_weights_snapshot(self, prefix: str = "") -> Iterator[
        Tuple[
            str,
            Union[ShardedTensor, PartiallyMaterializedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
            Optional[ShardedTensor],
        ]
    ]:
        """
        Return an iterator over embedding tables, for each table yielding
        table name,
        PMT for embedding table with a valid RocksDB snapshot to support tensor IO
        optional ShardedTensor for weight_id
        optional ShardedTensor for bucket_cnt
        optional ShardedTensor for metadata
        """
        self._init_sharded_split_embedding_weights()
        # pyrefly: ignore [unsupported-operation]
        self._optim.set_sharded_embedding_weight_ids(self._split_weights_res[1])

        # pyrefly: ignore [unsupported-operation]
        pmt_sharded_t_list = self._split_weights_res[0]
        # pyrefly: ignore [unsupported-operation]
        weight_id_sharded_t_list = self._split_weights_res[1]
        # pyrefly: ignore [unsupported-operation]
        bucket_cnt_sharded_t_list = self._split_weights_res[2]
        # pyrefly: ignore [unsupported-operation]
        metadata_sharded_t_list = self._split_weights_res[3]
        for table_idx, pmt_sharded_t in enumerate(pmt_sharded_t_list):
            table_config = self._config.embedding_tables[table_idx]
            key = append_prefix(prefix, f"{table_config.name}")
            metadata_sharded_t = None
            if metadata_sharded_t_list is not None:
                metadata_sharded_t = metadata_sharded_t_list[table_idx]

            yield key, pmt_sharded_t, weight_id_sharded_t_list[
                table_idx
            ], bucket_cnt_sharded_t_list[table_idx], metadata_sharded_t

    def flush(self) -> None:
        """
        Flush the embeddings in cache back to SSD. Should be pretty expensive.
        """
        self.emb_module.flush()

    def purge(self) -> None:
        """
        Reset the cache space. This is needed when we load state dict.
        """
        # TODO: move the following to SSD TBE.
        self.emb_module.lxu_cache_weights.zero_()
        self.emb_module.lxu_cache_state.fill_(-1)

    def create_rocksdb_hard_link_snapshot(self) -> None:
        """
        Create a RocksDB checkpoint. This is needed before we call state_dict() for publish.
        """
        self.emb_module.create_rocksdb_hard_link_snapshot()

    # pyrefly: ignore [bad-override]
    def split_embedding_weights(
        self, no_snapshot: bool = True, should_flush: bool = False
    ) -> Tuple[
        Union[List[PartiallyMaterializedTensor], List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
        Optional[List[torch.Tensor]],
    ]:
        return self.emb_module.split_embedding_weights(no_snapshot, should_flush)

    def invalidate_split_weights(self, *, keep_last_split_ids: bool = False) -> None:
        """Drops the split weights and ids that checkpoints and publishes export,
        and the ids that the TBE keeps from a raw-row checkpoint, so that the next
        export reads the table anew: forward calls it, and a writer outside the
        kernel calls it once its writes may have changed the rows, before the
        next export. An export keeps what it read until the next call, so it
        must wait for the writes in flight. keep_last_split_ids drops only the
        kernel's cached split, keeping the ids that the optimizer and the TBE
        hold from the last export: reuse_last_split_ids() then has the next split
        reuse the TBE's, e.g. a publish's after a raw-row checkpoint save."""
        self._split_weights_res = None
        if keep_last_split_ids:
            return
        self._optim.set_sharded_embedding_weight_ids(sharded_embedding_weight_ids=None)
        _drop_last_split_ids(self.emb_module)

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # reset split weights during training
        self.invalidate_split_weights()

        forward_args: Dict[str, Any] = {}
        identities_and_metadata = self._get_hash_zch_identities_and_metadata(features)
        if identities_and_metadata is not None:
            hash_zch_identities, hash_zch_runtime_meta = identities_and_metadata
            forward_args["hash_zch_identities"] = hash_zch_identities
            if hash_zch_runtime_meta is not None:
                forward_args["hash_zch_runtime_meta"] = hash_zch_runtime_meta

        weights = features.weights_or_none()
        if weights is not None and not torch.is_floating_point(weights):
            weights = None
        per_sample_weights = None
        score_weights = None
        if weights is not None and weights.dtype == torch.float64:
            fp32_weights = weights.view(torch.float32)
            per_sample_weights = fp32_weights[:, 0]
            score_weights = fp32_weights[:, 1]
        elif weights is not None and weights.dtype == torch.float32:
            if self._kv_zch_params.feature_score_collection_enabled:
                score_weights = weights.view(-1)
            else:
                per_sample_weights = weights.view(-1)
        if features.variable_stride_per_key():
            if isinstance(self.emb_module, DenseTableBatchedEmbeddingBagsCodegen):
                forward_args.update(
                    {
                        "batch_size_per_feature_per_rank": features.stride_per_key_per_rank(),
                    }
                )
            if isinstance(
                self.emb_module,
                (SplitTableBatchedEmbeddingBagsCodegen, SSDTableBatchedEmbeddingBags),
            ):
                forward_args.update(
                    {
                        "batch_size_per_feature_per_rank": features.stride_per_key_per_rank(),
                        "vbe_output": vbe_output,
                        "vbe_output_offsets": vbe_output_offsets,
                    }
                )

        if len(forward_args) == 0:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_index_type),
                weights=score_weights,
                per_sample_weights=per_sample_weights,
            )
        else:
            return self.emb_module(
                indices=features.values().to(self._embedding_table_index_type),
                offsets=features.offsets().to(self._embedding_table_index_type),
                weights=score_weights,
                per_sample_weights=per_sample_weights,
                **forward_args,
            )


class BatchedFusedEmbeddingBag(
    BaseBatchedEmbeddingBag[torch.Tensor], FusedOptimizerModule
):
    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        env: Optional[ShardingEnv] = None,
    ) -> None:
        enable_fs_2d_async_allgather = fused_param_enable_fs_2d_async_allgather(
            config.fused_params
        )
        super().__init__(config, pg, device, sharding_type)
        self._enable_fs_2d_async_allgather = enable_fs_2d_async_allgather

        managed: List[EmbeddingLocation] = []
        compute_devices: List[ComputeDevice] = []
        _assert_local_cols_divisible_by_4(config)
        for table in config.embedding_tables:
            if device is not None and device.type == "cuda":
                compute_devices.append(ComputeDevice.CUDA)
                managed.append(
                    compute_kernel_to_embedding_location(table.compute_kernel)
                )
            elif device is not None and device.type == "mtia":
                compute_devices.append(ComputeDevice.MTIA)
                # Set EmbeddingLocation.HOST to make embedding op in FBGEMM choose CPU path.
                # But the tensor will still be created on MTIA with device type "mtia".
                managed.append(EmbeddingLocation.HOST)
            else:
                compute_devices.append(ComputeDevice.CPU)
                managed.append(EmbeddingLocation.HOST)

        weights_precision = data_type_to_sparse_type(config.data_type)
        enable_res, res_params = _populate_res_params(config)
        fused_params = config.fused_params or {}
        enable_res_hbm_grid_assembly = fused_params.pop(
            ENABLE_RES_HBM_GRID_ASSEMBLY_STR, False
        )
        if FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER in fused_params:
            fused_params = dict(fused_params)
            fused_params.pop(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER)
        if "cache_precision" not in fused_params:
            fused_params["cache_precision"] = weights_precision
            if weights_precision == SparseType.NFP8:
                fused_params["cache_precision"] = SparseType.FP16

        fused_params[ENABLE_RAW_EMBEDDING_STREAMING_STR] = enable_res
        logger.info(
            f"BatchedFusedEmbeddingBag: uvm_host_mapped={fused_params.get('uvm_host_mapped', False)}"
        )

        self._weight_init_on_cpu: bool = _weight_init_on_cpu_from_config(
            config, type(self).__name__
        )

        self._emb_module: SplitTableBatchedEmbeddingBagsCodegen = (
            SplitTableBatchedEmbeddingBagsCodegen(
                embedding_specs=list(
                    zip(self._local_rows, self._local_cols, managed, compute_devices)
                ),
                feature_table_map=self._feature_table_map,
                pooling_mode=self._pooling,
                weights_precision=weights_precision,
                device=device,
                table_names=[t.name for t in config.embedding_tables],
                embedding_shard_info=list(
                    zip(
                        self._num_embeddings,
                        self._embedding_dims,
                        self._row_offset,
                        self._col_offset,
                    )
                ),
                res_params=res_params,
                **fused_params,
            )
        )
        _maybe_install_res_grid_assembly(
            self._emb_module, config, enable_res_hbm_grid_assembly
        )
        self._optim: EmbeddingFusedOptimizer = EmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
        )
        self.init_parameters()

    @property
    def _param_per_table(self) -> Dict[str, TableBatchedEmbeddingSlice]:
        return dict(
            _gen_named_parameters_by_table_fused(
                emb_module=self._emb_module,
                table_name_to_count=self.table_name_to_count.copy(),
                config=self._config,
                pg=self._pg,
            )
        )

    @_param_per_table.setter
    def _param_per_table(self, v: Dict[str, TableBatchedEmbeddingSlice]) -> None:
        self.__dict__["_param_per_table"] = v

    @property
    def emb_module(
        self,
    ) -> SplitTableBatchedEmbeddingBagsCodegen:
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        return self._optim

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """
        By convention, fused parameters are designated as buffers because they no longer
        have gradients available to external optimizers.
        """
        # TODO can delete this override once SEA is removed
        yield from ()

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            # hack before we support optimizer on sharded parameter level
            # can delete after PEA deprecation
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    def flush(self) -> None:
        self._emb_module.flush()

    def purge(self) -> None:
        self._emb_module.reset_cache_states()


class TritonBatchedFusedEmbeddingBag(
    BaseBatchedEmbeddingBag[torch.Tensor], FusedOptimizerModule
):
    """
    Triton-based implementation of BatchedFusedEmbeddingBag.

    Uses TritonTableBatchedEmbeddingBags instead of SplitTableBatchedEmbeddingBagsCodegen
    for the embedding lookup. This provides a portable alternative to the CUDA-based
    implementation while maintaining compatible interfaces.
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        env: Optional[ShardingEnv] = None,
    ) -> None:
        super().__init__(config, pg, device, sharding_type)

        # Lazy import to avoid pulling in triton dependencies at module load time
        # This is necessary for forward compatibility with prod backends
        from torchrec.distributed.triton_tbe.triton_table_batched_embeddings import (
            TritonTableBatchedEmbeddingBags,
        )
        from torchrec.distributed.triton_tbe.triton_uvm_caching_table_batched_embeddings import (
            TritonUVMCachingTableBatchedEmbeddingBags,
        )
        from torchrec.distributed.triton_tbe.triton_uvm_table_batched_embeddings import (
            TritonUVMCappedTableBatchedEmbeddingBags,
            TritonUVMTableBatchedEmbeddingBags,
        )

        # Only support CUDA for Triton TBE
        assert (
            device is not None and device.type == "cuda"
        ), "TritonBatchedFusedEmbeddingBag only supports CUDA devices"

        _assert_local_cols_divisible_by_4(config)

        weights_precision = data_type_to_sparse_type(config.data_type)
        fused_params = config.fused_params or {}

        # Get optimizer type from fused_params, default to SGD
        optimizer = fused_params.get("optimizer", OptimType.EXACT_SGD)
        learning_rate = fused_params.get("learning_rate", 0.01)
        eps = fused_params.get("eps", 0.1)
        output_dtype_sparse: SparseType = fused_params.get(
            "output_dtype", SparseType.FP32
        )
        output_dtype = output_dtype_sparse.as_dtype()
        stochastic_rounding = fused_params.get("stochastic_rounding", True)
        bag_size_hints: Optional[List[int]] = fused_params.get("bag_size_hints")
        fused_bounds_check: bool = fused_params.get("fused_bounds_check", False)
        enable_triton_tbe_optimizations: bool = fused_params.get(
            "enable_triton_tbe_optimizations", False
        )
        cute_kernels: bool = fused_params.get("cute_kernels", False)
        forward_block_limit: int = fused_params.get("forward_block_limit", 0)
        vbe_forward_block_limit: int = fused_params.get("vbe_forward_block_limit", 0)
        cache_load_factor: Optional[float] = fused_params.get("cache_load_factor")
        cache_sets_configured = "cache_sets" in fused_params
        cache_sets: int = fused_params.get("cache_sets", 0)
        cache_reserved_memory: float = fused_params.get("cache_reserved_memory", 0.0)
        cache_algorithm = fused_params.get("cache_algorithm", "lru")
        uvm_cache_lookup_block_limit: int = fused_params.get(
            "uvm_cache_lookup_block_limit", 0
        )
        uvm_cache_populate_block_limit: int = fused_params.get(
            "uvm_cache_populate_block_limit", 0
        )
        uvm_cache_materialize_block_limit: int = fused_params.get(
            "uvm_cache_materialize_block_limit", 0
        )
        uses_uvm = config.compute_kernel == EmbeddingComputeKernel.TRITON_UVM
        capped_uvm = uses_uvm and (
            forward_block_limit != 0 or vbe_forward_block_limit != 0
        )
        cached_uvm = uses_uvm and cache_sets_configured
        if capped_uvm and cached_uvm:
            raise ValueError(
                "Triton UVM caching and forward block limits cannot be combined"
            )
        triton_tbe_kwargs: Dict[str, Any]
        if cached_uvm:
            triton_tbe_class = TritonUVMCachingTableBatchedEmbeddingBags
            triton_tbe_kwargs = {
                "cache_load_factor": (
                    cache_load_factor if cache_load_factor is not None else 0.2
                ),
                "cache_sets": cache_sets,
                "cache_reserved_memory": cache_reserved_memory,
                "cache_algorithm": cache_algorithm,
                "uvm_cache_lookup_block_limit": uvm_cache_lookup_block_limit,
                "uvm_cache_populate_block_limit": uvm_cache_populate_block_limit,
                "uvm_cache_materialize_block_limit": (
                    uvm_cache_materialize_block_limit
                ),
            }
        elif capped_uvm:
            triton_tbe_class = TritonUVMCappedTableBatchedEmbeddingBags
            triton_tbe_kwargs = {
                "forward_block_limit": forward_block_limit,
                "vbe_forward_block_limit": vbe_forward_block_limit,
            }
        else:
            triton_tbe_class = (
                TritonUVMTableBatchedEmbeddingBags
                if uses_uvm
                else TritonTableBatchedEmbeddingBags
            )
            triton_tbe_kwargs = {}
        if cute_kernels:
            # CuTe DSL kernels (Blackwell): HBM weights only.
            if uses_uvm:
                raise ValueError("cute_kernels requires compute kernel FUSED_TRITON")
            triton_tbe_kwargs["cute_kernels"] = True

        # Create Triton TBE module with feature_table_map for correct batch size handling
        self._emb_module: TritonTableBatchedEmbeddingBags = triton_tbe_class(
            embedding_specs=list(zip(self._local_rows, self._local_cols)),
            feature_table_map=self._feature_table_map,
            weights_precision=weights_precision.as_dtype(),
            output_dtype=output_dtype,
            stochastic_rounding=stochastic_rounding,
            learning_rate=learning_rate,
            eps=eps,
            optimizer=optimizer,
            device=device,
            bag_size_hints=bag_size_hints,
            fused_bounds_check=fused_bounds_check,
            enable_triton_tbe_optimizations=enable_triton_tbe_optimizations,
            **triton_tbe_kwargs,
        )
        if "bounds_check_mode" in fused_params:
            bounds_check_mode = fused_params["bounds_check_mode"]
            if (
                enable_triton_tbe_optimizations
                and bounds_check_mode == BoundsCheckMode.WARNING
            ):
                bounds_check_mode = BoundsCheckMode.V2_WARNING
            self._emb_module.bounds_check_mode = bounds_check_mode

        # Create a simple fused optimizer that delegates to the Triton TBE
        self._optim: TritonEmbeddingFusedOptimizer = TritonEmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
        )
        self.init_parameters()

    @property
    def _param_per_table(self) -> Dict[str, TableBatchedEmbeddingSlice]:
        # For Triton TBE, combine multiple shards of the same table (e.g. CW)
        # into a single TableBatchedEmbeddingSlice to match fused TBE behavior.
        result: Dict[str, TableBatchedEmbeddingSlice] = {}
        table_name_to_count = self.table_name_to_count.copy()
        embedding_weights_by_table = self._emb_module.split_embedding_weights()
        all_optimizer_states = self._emb_module.get_optimizer_state()
        for t_idx, config in enumerate(self._config.embedding_tables):
            table_name = config.name
            if table_name not in table_name_to_count:
                continue
            table_count = table_name_to_count.pop(table_name)
            offset = self._emb_module.table_offsets[t_idx].item()
            rows = config.local_rows
            dim = config.local_cols
            weight = TableBatchedEmbeddingSlice(
                data=self._emb_module.weight,
                # pyrefly: ignore [bad-argument-type]
                start_offset=offset,
                # pyrefly: ignore [bad-argument-type]
                end_offset=offset + table_count * rows * dim,
                num_embeddings=-1,
                embedding_dim=dim,
            )
            # pyrefly: ignore [missing-attribute]
            weight._in_backward_optimizers = [
                TritonEmbeddingFusedOptimizer(
                    config=self._config,
                    emb_module=self._emb_module,
                    pg=self._pg,
                    create_for_table=table_name,
                    param_weight_for_table=weight,
                    embedding_weights_by_table=embedding_weights_by_table,
                    all_optimizer_states=all_optimizer_states,
                )
            ]
            result[table_name] = weight
        return result

    @_param_per_table.setter
    def _param_per_table(self, v: Dict[str, TableBatchedEmbeddingSlice]) -> None:
        self.__dict__["_param_per_table"] = v

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> "TritonTableBatchedEmbeddingBags":
        return self._emb_module

    @property
    def fused_optimizer(self) -> FusedOptimizer:
        return self._optim

    def wait_for_forward(self) -> None:
        """
        Wait for any pending Triton forward kernel to complete on the current stream.

        This is called before NCCL collectives (e.g., AllToAll in output_dist) to ensure
        the embedding lookup has fully completed. While Triton kernels run on the same
        stream as PyTorch operations, NCCL collectives may run on a separate NCCL stream.
        This method ensures proper synchronization via CUDA events.
        """
        if hasattr(self._emb_module, "wait_for_forward"):
            self._emb_module.wait_for_forward()

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weights = features.weights_or_none()
        if weights is not None and not torch.is_floating_point(weights):
            weights = None
        forward_kwargs: Dict[str, Any] = {}
        if features.variable_stride_per_key():
            forward_kwargs["batch_size_per_feature_per_rank"] = (
                features.stride_per_key_per_rank()
            )
        return self._emb_module(
            indices=features.values().long(),
            offsets=features.offsets().long(),
            per_sample_weights=weights,
            **forward_kwargs,
        )

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        yield from ()

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            param = nn.Parameter(tensor)
            # pyrefly: ignore [missing-attribute]
            param._in_backward_optimizers = [EmptyFusedOptimizer()]
            yield name, param

    def split_embedding_weights(self) -> List[torch.Tensor]:
        return self._emb_module.split_embedding_weights()

    def flush(self) -> None:
        self._emb_module.flush()

    def purge(self) -> None:
        self._emb_module.reset_cache_states()


class TritonEmbeddingFusedOptimizer(FusedOptimizer):
    """
    Fused optimizer for Triton TBE. The optimizer is built into the Triton TBE backward pass.

    For sharded embeddings (e.g., column-wise sharding), this optimizer combines
    multiple shards of the same table into a single entry to match fused TBE behavior
    and ensure proper checkpoint loading.
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        emb_module: "TritonTableBatchedEmbeddingBags",
        pg: Optional[dist.ProcessGroup] = None,
        create_for_table: Optional[str] = None,
        param_weight_for_table: Optional[nn.Parameter] = None,
        embedding_weights_by_table: Optional[List[torch.Tensor]] = None,
        all_optimizer_states: Optional[List[Dict[str, torch.Tensor]]] = None,
    ) -> None:
        """
        Implementation of a FusedOptimizer for Triton TBE.

        create_for_table is an optional flag, which if passed in only creates the optimizer for a single table.
        This optimizer shares data with the broader optimizer (one per embedding kernel)
        and is used to share step and LR changes
        """
        self._emb_module = emb_module
        self._pg = pg
        realign_shard_devices: bool = _weight_init_on_cpu_from_config(config)

        @dataclass
        class ShardParams:
            optimizer_states: List[Optional[Tuple[torch.Tensor, ...]]]
            local_metadata: List[ShardMetadata]
            embedding_weights: List[torch.Tensor]
            dtensor_metadata: List[DTensorMetadata]

        def get_optimizer_single_value_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            table_shard_metadata_to_optimizer_shard_metadata = {}
            for offset, table_shard_metadata in enumerate(table_global_shards_metadata):
                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=[1],  # single value optimizer state
                    shard_offsets=[offset],  # offset increases by 1 for each shard
                    placement=table_shard_metadata.placement,
                )

            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            single_value_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=torch.Size([len(table_global_shards_metadata)]),
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                single_value_optimizer_st_metadata,
            )

        def get_optimizer_rowwise_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
            sharding_dim: int,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            if sharding_dim == 1:
                # column-wise sharding
                # sort the metadata based on column offset and
                # we construct the momentum tensor in row-wise sharded way
                table_global_shards_metadata = sorted(
                    table_global_shards_metadata,
                    key=lambda shard: shard.shard_offsets[1],
                )

            table_shard_metadata_to_optimizer_shard_metadata = {}
            for idx, table_shard_metadata in enumerate(table_global_shards_metadata):
                offset = table_shard_metadata.shard_offsets[0]

                if sharding_dim == 1:
                    # for column-wise sharding, we still create row-wise sharded metadata for optimizer
                    # manually create a row-wise offset
                    offset = idx * table_shard_metadata.shard_sizes[0]

                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=[table_shard_metadata.shard_sizes[0]],
                    shard_offsets=[offset],
                    placement=table_shard_metadata.placement,
                )

            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            len_rw_shards = (
                len(table_shard_metadata_to_optimizer_shard_metadata)
                if sharding_dim == 1
                else 1
            )
            rowwise_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=torch.Size([table_global_metadata.size[0] * len_rw_shards]),
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                rowwise_optimizer_st_metadata,
            )

        def get_optimizer_pointwise_shard_metadata_and_global_metadata(
            table_global_metadata: ShardedTensorMetadata,
            optimizer_state: torch.Tensor,
        ) -> Tuple[Dict[ShardMetadata, ShardMetadata], ShardedTensorMetadata]:
            table_global_shards_metadata: List[ShardMetadata] = (
                table_global_metadata.shards_metadata
            )

            table_shard_metadata_to_optimizer_shard_metadata = {}

            for table_shard_metadata in table_global_shards_metadata:
                table_shard_metadata_to_optimizer_shard_metadata[
                    table_shard_metadata
                ] = ShardMetadata(
                    shard_sizes=table_shard_metadata.shard_sizes,
                    shard_offsets=table_shard_metadata.shard_offsets,
                    placement=table_shard_metadata.placement,
                )
            tensor_properties = TensorProperties(
                dtype=optimizer_state.dtype,
                layout=optimizer_state.layout,
                requires_grad=False,
            )
            pointwise_optimizer_st_metadata = ShardedTensorMetadata(
                shards_metadata=list(
                    table_shard_metadata_to_optimizer_shard_metadata.values()
                ),
                size=table_global_metadata.size,
                tensor_properties=tensor_properties,
            )

            return (
                table_shard_metadata_to_optimizer_shard_metadata,
                pointwise_optimizer_st_metadata,
            )

        state: Dict[Any, Any] = {}
        param_group: Dict[str, Any] = {
            "params": [],
            "lr": emb_module.learning_rate,
        }
        params: Dict[str, Union[torch.Tensor, ShardedTensor]] = {}

        # Fused optimizers use buffers (they don't use autograd) and we want to make sure
        # that state_dict look identical to no-fused version.
        table_to_shard_params: Dict[str, ShardParams] = {}

        embedding_weights_by_table = (
            embedding_weights_by_table or emb_module.split_embedding_weights()
        )
        all_optimizer_states = all_optimizer_states or emb_module.get_optimizer_state()
        optimizer_states_keys_by_table: Dict[str, List[str]] = {}
        for (
            table_config,
            optimizer_states,
            weight,
        ) in itertools.zip_longest(
            config.embedding_tables,
            all_optimizer_states,
            embedding_weights_by_table,
        ):
            # When created for composability, only create state
            if create_for_table is not None and create_for_table != table_config.name:
                continue
            if table_config.name not in table_to_shard_params:
                table_to_shard_params[table_config.name] = ShardParams(
                    optimizer_states=[],
                    local_metadata=[],
                    embedding_weights=[],
                    dtensor_metadata=[],
                )
            optimizer_state_values = None
            if optimizer_states:
                optimizer_state_values = tuple(optimizer_states.values())
                for optimizer_state_value in optimizer_state_values:
                    assert (
                        table_config.local_rows == optimizer_state_value.size(0)
                        or optimizer_state_value.nelement() == 1  # single value state
                    )
                optimizer_states_keys_by_table[table_config.name] = list(
                    optimizer_states.keys()
                )
            local_metadata = table_config.local_metadata

            table_to_shard_params[table_config.name].optimizer_states.append(
                optimizer_state_values
            )
            table_to_shard_params[table_config.name].local_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                local_metadata
            )
            table_to_shard_params[table_config.name].dtensor_metadata.append(
                # pyrefly: ignore [bad-argument-type]
                table_config.dtensor_metadata
            )
            table_to_shard_params[table_config.name].embedding_weights.append(weight)

        seen_tables: set[str] = set()
        for table_config in config.embedding_tables:
            if create_for_table is not None and create_for_table != table_config.name:
                continue
            if table_config.name in seen_tables:
                continue
            seen_tables.add(table_config.name)
            table_config_global_metadata: Optional[ShardedTensorMetadata] = (
                copy.deepcopy(table_config.global_metadata)
            )
            shard_params: ShardParams = table_to_shard_params[table_config.name]

            assert table_config_global_metadata is not None
            if create_for_table is None:
                local_weight_shards = []
                for local_weight, local_metadata in zip(
                    shard_params.embedding_weights, shard_params.local_metadata
                ):
                    # Under `weight_init_on_cpu` the weights are not on the device
                    # the plan recorded, so the metadata has to follow them. Gated
                    # so that for every other kernel a device mismatch still trips
                    # ShardedTensor's assertion instead of being papered over.
                    if realign_shard_devices:
                        local_metadata = align_shard_metadata_to_device(
                            local_metadata, local_weight.device
                        )
                    local_weight_shards.append(Shard(local_weight, local_metadata))
                    table_config_global_metadata.tensor_properties.dtype = (
                        local_weight.dtype
                    )
                    table_config_global_metadata.tensor_properties.requires_grad = (
                        local_weight.requires_grad
                    )

                weight = ShardedTensor._init_from_local_shards_and_global_metadata(
                    local_shards=local_weight_shards,
                    sharded_tensor_metadata=table_config_global_metadata,
                    process_group=self._pg,
                )
                param_key = table_config.name + ".weight"
            else:
                assert (
                    param_weight_for_table is not None
                ), "param_weight_for_table cannot be None when using create_for_table"
                weight = param_weight_for_table
                param_key = ""

            state[weight] = {}
            param_group["params"].append(weight)
            params[param_key] = weight

            sharding_dim: int = (
                1 if table_config.local_cols != table_config.embedding_dim else 0
            )

            if all(
                opt_state is not None for opt_state in shard_params.optimizer_states
            ):

                def get_sharded_optim_state(
                    momentum_idx: int,
                    state_key: str,
                    shard_params: ShardParams = shard_params,
                    table_config: ShardedEmbeddingTable = table_config,
                    sharding_dim: int = sharding_dim,
                ) -> Union[ShardedTensor, DTensor]:
                    assert momentum_idx > 0
                    momentum_local_shards: List[Shard] = []

                    # pyrefly: ignore [unsupported-operation]
                    optim_state = shard_params.optimizer_states[0][momentum_idx - 1]
                    if optim_state.nelement() == 1 and state_key != "momentum1":
                        # single value state: one value per table
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_single_value_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                        )
                    elif optim_state.dim() == 1:
                        # rowwise state: param.shape[0] == state.shape[0], state.shape[1] == 1
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_rowwise_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                            sharding_dim,
                        )
                    else:
                        # pointwise state: param.shape == state.shape
                        (
                            table_shard_metadata_to_optimizer_shard_metadata,
                            optimizer_sharded_tensor_metadata,
                        ) = get_optimizer_pointwise_shard_metadata_and_global_metadata(
                            # pyrefly: ignore [bad-argument-type]
                            table_config.global_metadata,
                            optim_state,
                        )

                    for optimizer_state, table_shard_local_metadata in zip(
                        shard_params.optimizer_states, shard_params.local_metadata
                    ):
                        local_optimizer_shard_metadata = (
                            table_shard_metadata_to_optimizer_shard_metadata[
                                table_shard_local_metadata
                            ]
                        )
                        momentum_local_shards.append(
                            Shard(
                                # pyrefly: ignore [unsupported-operation]
                                optimizer_state[momentum_idx - 1],
                                local_optimizer_shard_metadata,
                            )
                        )

                    # Convert optimizer state to DTensor if enabled
                    if table_config.dtensor_metadata:
                        # if rowwise state we do Shard(0), regardless of how the table is sharded
                        if optim_state.dim() == 1:
                            stride = (1,)
                            placements = (
                                (Replicate(), DTensorShard(0))
                                # pyrefly: ignore [missing-attribute]
                                if table_config.dtensor_metadata.mesh.ndim == 2
                                else (DTensorShard(0),)
                            )
                        else:
                            stride = table_config.dtensor_metadata.stride
                            placements = table_config.dtensor_metadata.placements

                        return DTensor.from_local(
                            local_tensor=LocalShardsWrapper(
                                local_shards=[x.tensor for x in momentum_local_shards],
                                # pyrefly: ignore [bad-argument-type]
                                local_offsets=[
                                    x.metadata.shard_offsets
                                    for x in momentum_local_shards
                                ],
                            ),
                            device_mesh=table_config.dtensor_metadata.mesh,
                            placements=placements,
                            shape=optimizer_sharded_tensor_metadata.size,
                            stride=stride,
                            run_check=False,
                        )
                    else:
                        # TODO we should be creating this in SPMD fashion (e.g. init_from_local_shards), and let it derive global metadata.
                        return ShardedTensor._init_from_local_shards_and_global_metadata(
                            local_shards=momentum_local_shards,
                            sharded_tensor_metadata=optimizer_sharded_tensor_metadata,
                            process_group=self._pg,
                        )

                num_states: int = min(
                    # pyrefly: ignore [bad-argument-type]
                    [len(opt_state) for opt_state in shard_params.optimizer_states]
                )
                optimizer_state_keys = []
                if num_states > 0:
                    optimizer_state_keys = optimizer_states_keys_by_table[
                        table_config.name
                    ]
                for cur_state_idx in range(0, num_states):
                    if cur_state_idx == 0:
                        # for backward compatibility (EXACT_ROWWISE_ADAGRAD uses "sum")
                        cur_state_key = "momentum1"
                    else:
                        cur_state_key = optimizer_state_keys[cur_state_idx]

                    state[weight][f"{table_config.name}.{cur_state_key}"] = (
                        get_sharded_optim_state(cur_state_idx + 1, cur_state_key)
                    )

        super().__init__(params, state, [param_group])

    def zero_grad(self, set_to_none: bool = False) -> None:
        # Learning rate is updated directly on the module
        # pyrefly: ignore [bad-index]
        self._emb_module.learning_rate = self.param_groups[0]["lr"]

    def step(self, closure: Any = None) -> None:
        # Learning rate is updated directly on the module
        # pyrefly: ignore [bad-index]
        self._emb_module.learning_rate = self.param_groups[0]["lr"]


def _logical_table_weight_wrappers(
    weight_chunks: Tuple[torch.Tensor, ...],
    weight_chunk_sizes: Tuple[int, ...],
    embedding_specs: List[Tuple[int, int]],
) -> List[LocalShardsWrapper]:
    chunk_starts: List[int] = []
    next_chunk_start = 0
    for chunk_size in weight_chunk_sizes:
        chunk_starts.append(next_chunk_start)
        next_chunk_start += chunk_size

    table_wrappers: List[LocalShardsWrapper] = []
    table_start = 0
    for rows, dim in embedding_specs:
        table_end = table_start + rows * dim
        fragments: List[torch.Tensor] = []
        fragment_offsets: List[Tuple[int, ...]] = []
        for chunk, chunk_start, chunk_size in zip(
            weight_chunks,
            chunk_starts,
            weight_chunk_sizes,
        ):
            overlap_start = max(table_start, chunk_start)
            overlap_end = min(table_end, chunk_start + chunk_size)
            if overlap_start >= overlap_end:
                continue
            table_relative_start = overlap_start - table_start
            table_relative_end = overlap_end - table_start
            assert table_relative_start % dim == 0
            assert table_relative_end % dim == 0
            fragment = chunk.narrow(
                0,
                overlap_start - chunk_start,
                overlap_end - overlap_start,
            ).view(-1, dim)
            fragments.append(fragment)
            fragment_offsets.append((table_relative_start // dim, 0))
        table_wrappers.append(
            LocalShardsWrapper(
                local_shards=fragments,
                local_offsets=fragment_offsets,
                logical_size=torch.Size([rows, dim]),
            )
        )
        table_start = table_end
    return table_wrappers


class ChunkedShardedTritonBatchedFusedEmbeddingBag(TritonBatchedFusedEmbeddingBag):
    """Fully sharded Triton TBE backed by persistent disjoint weight chunks."""

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        env: Optional[ShardingEnv] = None,
    ) -> None:
        BaseBatchedEmbeddingBag.__init__(self, config, pg, device, sharding_type)
        assert isinstance(
            env, ShardingEnv2D
        ), "env is required for ChunkedShardedTritonBatchedFusedEmbeddingBag"
        self._env = env
        assert (
            device is not None and device.type == "cuda"
        ), "ChunkedShardedTritonBatchedFusedEmbeddingBag only supports CUDA devices"

        from torchrec.distributed.triton_tbe.triton_table_batched_embeddings import (
            ChunkedTritonTableBatchedEmbeddingBags,
        )

        _assert_local_cols_divisible_by_4(config)
        weights_precision = data_type_to_sparse_type(config.data_type)
        fused_params = config.fused_params or {}
        self._enable_fs_2d_async_allgather = fused_param_enable_fs_2d_async_allgather(
            fused_params
        )
        optimizer = fused_params.get("optimizer", OptimType.EXACT_SGD)
        learning_rate = fused_params.get("learning_rate", 0.01)
        eps = fused_params.get("eps", 0.1)
        output_dtype_sparse: SparseType = fused_params.get(
            "output_dtype", SparseType.FP32
        )
        stochastic_rounding = fused_params.get("stochastic_rounding", True)
        fused_bounds_check: bool = fused_params.get("fused_bounds_check", False)
        tbe_chunk_size_limit = int(
            fused_params.get(
                "tbe_chunk_size_limit",
                _DEFAULT_TBE_CHUNK_SIZE_LIMIT,
            )
        )

        embedding_specs = list(zip(self._local_rows, self._local_cols))
        weight_chunk_sizes = infer_weight_chunk_sizes(
            embedding_specs,
            weights_precision,
            tbe_chunk_size_limit,
        )
        weight_element_size = weights_precision.bit_rate() // 8
        weight_chunk_nbytes = tuple(
            chunk_size * weight_element_size for chunk_size in weight_chunk_sizes
        )
        logger.info(
            "Inferred %d table-aware Triton TBE weight chunks for %d local tables "
            "with total size %d bytes, minimum chunk size %d bytes, average chunk "
            "size %d bytes, maximum chunk size %d bytes, "
            "tbe_chunk_size_limit=%d bytes, and weight precision %s",
            len(weight_chunk_sizes),
            len(embedding_specs),
            sum(weight_chunk_nbytes),
            min(weight_chunk_nbytes),
            sum(weight_chunk_nbytes) // len(weight_chunk_nbytes),
            max(weight_chunk_nbytes),
            tbe_chunk_size_limit,
            weights_precision,
        )
        self._emb_module = ChunkedTritonTableBatchedEmbeddingBags(
            embedding_specs=embedding_specs,
            feature_table_map=self._feature_table_map,
            weights_precision=weights_precision.as_dtype(),
            output_dtype=output_dtype_sparse.as_dtype(),
            stochastic_rounding=stochastic_rounding,
            learning_rate=learning_rate,
            eps=eps,
            optimizer=optimizer,
            device=device,
            bag_size_hints=None,
            fused_bounds_check=fused_bounds_check,
            weight_chunk_sizes=weight_chunk_sizes,
        )
        if "bounds_check_mode" in fused_params:
            bounds_check_mode = fused_params["bounds_check_mode"]
            if bounds_check_mode == BoundsCheckMode.WARNING:
                bounds_check_mode = BoundsCheckMode.V2_WARNING
            self._emb_module.bounds_check_mode = bounds_check_mode

        self._full_weight_chunks: Tuple[torch.Tensor, ...] = tuple(
            torch.empty(
                chunk_size,
                dtype=weights_precision.as_dtype(),
                device=device,
            )
            for chunk_size in weight_chunk_sizes
        )
        self._table_weight_wrappers: List[LocalShardsWrapper] = (
            _logical_table_weight_wrappers(
                self._full_weight_chunks,
                weight_chunk_sizes,
                embedding_specs,
            )
        )
        self.init_parameters()
        self._optim = TritonEmbeddingFusedOptimizer(
            config,
            self._emb_module,
            pg,
            embedding_weights_by_table=cast(
                List[torch.Tensor], self._table_weight_wrappers
            ),
            all_optimizer_states=self._emb_module.get_optimizer_state(),
        )

        self.weights_sharded = False
        self._element_size = self._full_weight_chunks[0].element_size()
        self._shard_bufs: List[Optional[torch.Tensor]] = [
            None for _ in weight_chunk_sizes
        ]
        self._shard_buf_nbytes: List[int] = [0 for _ in weight_chunk_sizes]
        self._async_stream = torch.cuda.Stream(device=device)
        self._rs_awaitable: Optional[ChunkedReduceScatterResizeAwaitable] = None
        self._ag_awaitable: Optional[AllGatherResizeAwaitable] = None
        self._training_forward_outstanding = False
        self.register_full_backward_pre_hook(
            # pyrefly: ignore [bad-argument-type]
            self._chunked_sharded_backward_hook,
        )
        self.register_full_backward_hook(
            # pyrefly: ignore [bad-argument-type]
            self._chunked_sharded_backward_complete_hook,
        )

    @property
    def weight_chunks(self) -> Tuple[torch.Tensor, ...]:
        return self._full_weight_chunks

    @property
    def enable_fs_2d_async_allgather(self) -> bool:
        return self._enable_fs_2d_async_allgather

    def initiate_all_gather(self) -> None:
        if not self._enable_fs_2d_async_allgather:
            raise RuntimeError("Asynchronous all-gather is not enabled")
        self._all_gather_table_weights()

    def get_sync_weight_tensors(self) -> List[torch.Tensor]:
        return list(self._full_weight_chunks)

    @property
    def emb_module(self) -> "ChunkedTritonTableBatchedEmbeddingBags":
        return cast("ChunkedTritonTableBatchedEmbeddingBags", self._emb_module)

    def init_parameters(self) -> None:
        with torch.no_grad():
            for table_config, table_weight in zip(
                self._config.embedding_tables,
                self._table_weight_wrappers,
            ):
                for fragment in table_weight.local_shards():
                    fragment.uniform_(
                        table_config.get_weight_init_min(),
                        table_config.get_weight_init_max(),
                    )

    @property
    # pyrefly: ignore [bad-override]
    def _param_per_table(self) -> Dict[str, TableBatchedEmbeddingSlice]:
        result: Dict[str, TableBatchedEmbeddingSlice] = {}
        table_indices: Dict[str, List[int]] = {}
        for table_index, table_config in enumerate(self._config.embedding_tables):
            table_indices.setdefault(table_config.name, []).append(table_index)

        all_optimizer_states = self._emb_module.get_optimizer_state()
        for table_name, indices in table_indices.items():
            first_config = self._config.embedding_tables[indices[0]]
            local_cols = first_config.local_cols
            fragments: List[torch.Tensor] = []
            fragment_offsets: List[Tuple[int, ...]] = []
            row_offset = 0
            for table_index in indices:
                table_config = self._config.embedding_tables[table_index]
                if table_config.local_cols != local_cols:
                    raise ValueError(
                        f"All local shards for {table_name} must have the same width"
                    )
                table_weight = self._table_weight_wrappers[table_index]
                fragments.extend(table_weight.local_shards())
                fragment_offsets.extend(
                    (row_offset + int(offset[0]), int(offset[1]))
                    for offset in table_weight.local_offsets()
                )
                row_offset += table_config.local_rows

            table_wrapper = LocalShardsWrapper(
                local_shards=fragments,
                local_offsets=fragment_offsets,
                logical_size=torch.Size([row_offset, local_cols]),
            )
            parameter = nn.Parameter(table_wrapper, requires_grad=False)
            # pyrefly: ignore [missing-attribute]
            parameter._in_backward_optimizers = [
                TritonEmbeddingFusedOptimizer(
                    config=self._config,
                    emb_module=self._emb_module,
                    pg=self._pg,
                    create_for_table=table_name,
                    param_weight_for_table=parameter,
                    embedding_weights_by_table=cast(
                        List[torch.Tensor], self._table_weight_wrappers
                    ),
                    all_optimizer_states=all_optimizer_states,
                )
            ]
            result[table_name] = cast(TableBatchedEmbeddingSlice, parameter)
        return result

    @_param_per_table.setter
    def _param_per_table(self, value: Dict[str, TableBatchedEmbeddingSlice]) -> None:
        self.__dict__["_param_per_table"] = value

    def split_embedding_weights(self) -> List[torch.Tensor]:
        self._all_gather_table_weights()
        self._wait_for_all_gather()
        return cast(List[torch.Tensor], self._table_weight_wrappers)

    def named_split_embedding_weights(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        assert remove_duplicate
        for table_config, table_weight in zip(
            self._config.embedding_tables,
            self.split_embedding_weights(),
        ):
            yield append_prefix(prefix, f"{table_config.name}.weight"), table_weight

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._training_forward_outstanding or self.weights_sharded:
            raise RuntimeError(
                "Chunked fully sharded Triton TBE does not support overlapping forwards"
            )

        weights = features.weights_or_none()
        if weights is not None and not torch.is_floating_point(weights):
            weights = None
        forward_kwargs: Dict[str, Any] = {}
        if features.variable_stride_per_key():
            forward_kwargs["batch_size_per_feature_per_rank"] = (
                features.stride_per_key_per_rank()
            )
        with record_function("## chunked_sharded_triton_tbe_lookup ##"):
            embeddings = self.emb_module(
                indices=features.values().long(),
                offsets=features.offsets().long(),
                per_sample_weights=weights,
                weight_chunks=self._full_weight_chunks,
                **forward_kwargs,
            )

        if self.training:
            self._training_forward_outstanding = embeddings.requires_grad
            self.emb_module.wait_for_forward(self._async_stream)
            with torch.cuda.stream(self._async_stream):
                self._rs_awaitable = self._reduce_scatter_weights_async()
        return embeddings

    def _reduce_scatter_weights_async(
        self,
    ) -> ChunkedReduceScatterResizeAwaitable:
        with torch.no_grad():
            self.weights_sharded = True
            num_groups = self._env.num_sharding_groups()
            async_works: List[dist.Work] = []
            shard_bufs: List[torch.Tensor] = []
            padded_inputs: List[Optional[torch.Tensor]] = []
            for chunk_index, full_chunk in enumerate(self._full_weight_chunks):
                shard_size = (full_chunk.numel() + num_groups - 1) // num_groups
                padded_total_size = shard_size * num_groups
                shard_buf = self._shard_bufs[chunk_index]
                if shard_buf is None:
                    shard_buf = torch.empty(
                        shard_size,
                        dtype=full_chunk.dtype,
                        device=full_chunk.device,
                    )
                    self._shard_bufs[chunk_index] = shard_buf
                    self._shard_buf_nbytes[chunk_index] = (
                        shard_buf.untyped_storage().nbytes()
                    )
                else:
                    shard_buf.untyped_storage().resize_(
                        self._shard_buf_nbytes[chunk_index]
                    )

                collective_input = full_chunk
                padded_input: Optional[torch.Tensor] = None
                if padded_total_size != full_chunk.numel():
                    padded_input = torch.empty(
                        padded_total_size,
                        dtype=full_chunk.dtype,
                        device=full_chunk.device,
                    )
                    padded_input[: full_chunk.numel()].copy_(full_chunk)
                    padded_input[full_chunk.numel() :].zero_()
                    collective_input = padded_input

                with record_function(
                    "## 2d_reduce_scatter_fully_sharded_chunk ##",
                    f"chunk={chunk_index}, logical={full_chunk.numel()}, padded={padded_total_size}",
                ):
                    async_work = dist.reduce_scatter_tensor(
                        output=shard_buf,
                        input=collective_input,
                        op=dist.ReduceOp.AVG,
                        group=self._env.replica_pg,
                        async_op=True,
                    )
                assert async_work is not None
                async_works.append(async_work)
                shard_bufs.append(shard_buf)
                padded_inputs.append(padded_input)

            async_event = torch.cuda.Event(enable_timing=False, blocking=False)
            async_event.record(self._async_stream)
            full_weight_chunks = self._full_weight_chunks

            def resize_callback() -> None:
                for chunk_index, (full_chunk, padded_input) in enumerate(
                    zip(
                        full_weight_chunks,
                        padded_inputs,
                    )
                ):
                    with record_function(
                        "## 2d_reduce_scatter_fully_sharded_chunk_free ##",
                        f"chunk={chunk_index}, logical={full_chunk.numel()}",
                    ):
                        full_chunk.untyped_storage().resize_(0)
                        if padded_input is not None:
                            padded_input.untyped_storage().resize_(0)

            return ChunkedReduceScatterResizeAwaitable(
                async_works=async_works,
                async_event=async_event,
                shard_bufs=shard_bufs,
                resize_callback=resize_callback,
            )

    def _all_gather_table_weights(self) -> None:
        if not self.weights_sharded:
            return
        if self._enable_fs_2d_async_allgather:
            self._start_all_gather_async()
            return
        self.ensure_reduce_scatter_complete()
        num_groups = self._env.num_sharding_groups()
        with torch.no_grad():
            for chunk_index, (full_chunk, shard_buf) in enumerate(
                zip(self._full_weight_chunks, self._shard_bufs)
            ):
                assert shard_buf is not None
                padded_total_size = shard_buf.numel() * num_groups
                with record_function(
                    "## 2d_allgather_fully_sharded_chunk ##",
                    f"chunk={chunk_index}, logical={full_chunk.numel()}, padded={padded_total_size}",
                ):
                    full_chunk.untyped_storage().resize_(
                        padded_total_size * self._element_size
                    )
                    output_alias = torch.empty(
                        0,
                        dtype=full_chunk.dtype,
                        device=full_chunk.device,
                    )
                    output_alias.set_(
                        full_chunk.untyped_storage(),
                        0,
                        (padded_total_size,),
                        (1,),
                    )
                    dist.all_gather_into_tensor(
                        output_tensor=output_alias,
                        input_tensor=shard_buf,
                        group=self._env.replica_pg,
                        async_op=False,
                    )
                    full_chunk.untyped_storage().resize_(
                        full_chunk.numel() * self._element_size
                    )
                    shard_buf.untyped_storage().resize_(0)
        self.weights_sharded = False

    def _start_all_gather_async(self) -> None:
        if self._ag_awaitable is not None:
            return

        self.ensure_reduce_scatter_complete()
        num_groups = self._env.num_sharding_groups()
        async_works: List[dist.Work] = []
        output_aliases: List[torch.Tensor] = []
        shard_bufs: List[torch.Tensor] = []
        with torch.no_grad():
            for chunk_index, (full_chunk, shard_buf) in enumerate(
                zip(self._full_weight_chunks, self._shard_bufs)
            ):
                assert shard_buf is not None
                padded_total_size = shard_buf.numel() * num_groups
                full_chunk.untyped_storage().resize_(
                    padded_total_size * self._element_size
                )
                output_alias = torch.empty(
                    0,
                    dtype=full_chunk.dtype,
                    device=full_chunk.device,
                )
                output_alias.set_(
                    full_chunk.untyped_storage(),
                    0,
                    (padded_total_size,),
                    (1,),
                )
                with record_function(
                    "## 2d_allgather_fully_sharded_chunk ##",
                    f"chunk={chunk_index}, logical={full_chunk.numel()}, padded={padded_total_size}",
                ):
                    async_work = dist.all_gather_into_tensor(
                        output_tensor=output_alias,
                        input_tensor=shard_buf,
                        group=self._env.replica_pg,
                        async_op=True,
                    )
                assert async_work is not None
                async_works.append(async_work)
                output_aliases.append(output_alias)
                shard_bufs.append(shard_buf)

        full_weight_chunks = self._full_weight_chunks

        def resize_callback() -> None:
            for full_chunk, shard_buf in zip(full_weight_chunks, shard_bufs):
                full_chunk.untyped_storage().resize_(
                    full_chunk.numel() * self._element_size
                )
                shard_buf.untyped_storage().resize_(0)
            self.weights_sharded = False

        self._ag_awaitable = AllGatherResizeAwaitable(
            async_works=async_works,
            output_tensors=output_aliases,
            result_tensor=full_weight_chunks[0],
            resize_callback=resize_callback,
        )

    def _wait_for_all_gather(self) -> None:
        if self._ag_awaitable is None:
            if self.weights_sharded:
                raise RuntimeError(
                    "Asynchronous all-gather was not initiated before TBE backward"
                )
            return
        with record_function("## wait_fs_2d_allgather ##"):
            self._ag_awaitable.wait()
        self._ag_awaitable = None

    def _chunked_sharded_backward_hook(
        self,
        module: nn.Module,
        grad_input: List[torch.Tensor],
    ) -> None:
        if not self._enable_fs_2d_async_allgather:
            self._all_gather_table_weights()
        else:
            self._wait_for_all_gather()

    def _chunked_sharded_backward_complete_hook(
        self,
        module: nn.Module,
        grad_input: List[torch.Tensor],
        grad_output: List[torch.Tensor],
    ) -> None:
        self._training_forward_outstanding = False

    def get_rs_awaitable(
        self,
    ) -> Optional[ChunkedReduceScatterResizeAwaitable]:
        return self._rs_awaitable

    def ensure_reduce_scatter_complete(self) -> None:
        if self._rs_awaitable is not None:
            self._rs_awaitable.wait()
            self._rs_awaitable = None


class ShardedBatchedFusedEmbeddingBag(BatchedFusedEmbeddingBag):
    """
    Fully Sharded Version of BatchedFusedEmbeddingBag.

    This is used with DMPCollection when ShardingStrategy.FULLY_SHARDED is enabled.

    Collective Communications:
        - Forward pass: Launches async reduce_scatter on weights via replica_pg
          to average weights across sharding groups.
        - Backward pass: Performs all_gather on weights via replica_pg to restore
          full weights before gradient computation.
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        env: Optional[ShardingEnv] = None,
    ) -> None:
        super().__init__(config, pg, device, sharding_type)
        assert isinstance(
            env, ShardingEnv2D
        ), "env is required for ShardedBatchedFusedEmbeddingBag"
        self._env: ShardingEnv2D = env

        self.weights_sharded = False
        self._input_tensor = None
        # pyrefly: ignore [not-callable]
        self._element_size = self._emb_module.weights_dev.element_size()
        # pyrefly: ignore [bad-assignment]
        self._original_shape: torch.Size = self._emb_module.weights_dev.shape
        # pyrefly: ignore [bad-assignment]
        self._unsharded_param: torch.Tensor = self._emb_module.weights_dev
        self._shard_buf_nbytes: int = 0
        self._shard_buf: Optional[torch.Tensor] = None

        self._async_stream: torch.cuda.Stream = torch.cuda.Stream(
            device=self._emb_module.weights_dev.device
        )
        self._async_work: Optional[dist.Work] = None
        self._async_event: Optional[torch.cuda.Event] = None
        self._rs_awaitable: Optional[ReduceScatterResizeAwaitable] = None
        self._ag_awaitable: Optional[AllGatherResizeAwaitable] = None

        self.register_full_backward_pre_hook(
            # pyrefly: ignore [bad-argument-type]
            self._hybird_sharded_backward_hook,
        )

    @property
    def enable_fs_2d_async_allgather(self) -> bool:
        return self._enable_fs_2d_async_allgather

    def initiate_all_gather(self) -> None:
        if not self._enable_fs_2d_async_allgather:
            raise RuntimeError("Asynchronous all-gather is not enabled")
        self._all_gather_table_weights()

    def _all_gather_table_weights(self) -> None:
        """
        All-gather embedding weights from sharded state back to full weights.

        Collective Communication:
            - all_gather_into_tensor on replica_pg

        This is called during the backward pass (via backward hook) to restore
        full embedding weights before gradient computation.
        """
        if not self.weights_sharded:
            return
        if self._enable_fs_2d_async_allgather:
            self._start_all_gather_async()
            return
        self.ensure_reduce_scatter_complete()

        shard_buf = none_throws(self._shard_buf)
        shard_size = shard_buf.numel()
        padded_total_size = shard_size * self._env.num_sharding_groups()

        self._unsharded_param.untyped_storage().resize_(
            padded_total_size * self._element_size
        )
        output_tensor = self._unsharded_param

        # the original tensor that is tied to autograd is resized to padding num elements
        # however, numel() will return the original size, which can cause collective mismatch
        # we create an empty tensor that shares the same storage with the original tensor to the
        # full padded amount. this allows us to use the tensor in all_gather without error
        if padded_total_size != self._unsharded_param.numel():
            output_tensor = torch.empty(
                0,
                dtype=self._unsharded_param.dtype,
                device=self._unsharded_param.device,
            )
            # pyrefly: ignore [no-matching-overload]
            output_tensor.set_(
                self._unsharded_param.untyped_storage(),
                0,  # storage_offset
                (padded_total_size,),  # size
            )

        with record_function("## 2d_allgather_fully_sharded ##"):
            dist.all_gather_into_tensor(
                output_tensor=output_tensor,
                input_tensor=shard_buf,
                group=self._env.replica_pg,
                async_op=False,
            )
        self._emb_module.weights_dev = self._unsharded_param[
            : self._original_shape.numel()
        ]
        shard_buf.untyped_storage().resize_(0)
        self.weights_sharded = False

    def _start_all_gather_async(self) -> None:
        if self._ag_awaitable is not None:
            return

        self.ensure_reduce_scatter_complete()
        shard_buf = none_throws(self._shard_buf)
        padded_total_size = shard_buf.numel() * self._env.num_sharding_groups()
        self._unsharded_param.untyped_storage().resize_(
            padded_total_size * self._element_size
        )
        output_tensor = self._unsharded_param
        if padded_total_size != self._unsharded_param.numel():
            output_tensor = torch.empty(
                0,
                dtype=self._unsharded_param.dtype,
                device=self._unsharded_param.device,
            )
            # pyrefly: ignore [no-matching-overload]
            output_tensor.set_(
                self._unsharded_param.untyped_storage(),
                0,
                (padded_total_size,),
            )

        with record_function("## 2d_allgather_fully_sharded ##"):
            async_work = dist.all_gather_into_tensor(
                output_tensor=output_tensor,
                input_tensor=shard_buf,
                group=self._env.replica_pg,
                async_op=True,
            )
        assert async_work is not None

        def resize_callback() -> None:
            self._emb_module.weights_dev = self._unsharded_param[
                : self._original_shape.numel()
            ]
            shard_buf.untyped_storage().resize_(0)
            self.weights_sharded = False

        self._ag_awaitable = AllGatherResizeAwaitable(
            async_works=[async_work],
            output_tensors=[output_tensor],
            result_tensor=self._unsharded_param,
            resize_callback=resize_callback,
        )

    def _wait_for_all_gather(self) -> None:
        if self._ag_awaitable is None:
            if self.weights_sharded:
                raise RuntimeError(
                    "Asynchronous all-gather was not initiated before TBE backward"
                )
            return
        with record_function("## wait_fs_2d_allgather ##"):
            self._ag_awaitable.wait()
        self._ag_awaitable = None

    def _hybird_sharded_backward_hook(
        self, module: nn.Module, grad_input: List[torch.Tensor]
    ) -> None:
        if not self._enable_fs_2d_async_allgather:
            self._all_gather_table_weights()
        else:
            self._wait_for_all_gather()

    def get_rs_awaitable(self) -> Optional[ReduceScatterResizeAwaitable]:
        """
        Get the current reduce scatter awaitable.
        This can be used by higher-level modules to compose awaitables.
        """
        return self._rs_awaitable

    def ensure_reduce_scatter_complete(self) -> None:
        """
        Ensure the reduce scatter and resize operation is complete.

        This is a no-op if the reduce scatter is already complete or if
        no reduce scatter is pending.

        Users can call this during training to ensure the async reduce scatter
        is finished before proceeding with other operations.
        """
        if self._rs_awaitable is not None:
            self._rs_awaitable.wait()
            self._rs_awaitable = None

    # pyrefly: ignore [bad-override]
    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        embs = super().forward(features)
        if self.training:
            self._async_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._async_stream):
                self._rs_awaitable = self._reduce_scatter_weights_async()
        return embs

    def _reduce_scatter_weights_async(self) -> ReduceScatterResizeAwaitable:
        """
        Launch async reduce scatter but defer the resize operation.
        Returns an awaitable that will perform resize on wait().

        Collective Communication:
            - reduce_scatter_tensor with ReduceOp.AVG on replica_pg (async)

        This allows the resize operation to be deferred until the result is actually needed,
        maximizing overlap between async communication and computation.
        """
        with torch.no_grad():
            self.weights_sharded = True

            # pyrefly: ignore [not-callable]
            total_size = self._emb_module.weights_dev.numel()

            num_groups = self._env.num_sharding_groups()
            shard_size = (total_size + num_groups - 1) // num_groups  # ceil division
            padded_total_size = shard_size * num_groups
            padding_size = padded_total_size - total_size

            # pyrefly: ignore [not-callable]
            self._input_tensor = self._emb_module.weights_dev.contiguous()
            if padding_size > 0:
                # ideally, we want to avoid padding as this has will cause a short 2x emb memory spike
                self._input_tensor = torch.nn.functional.pad(
                    # pyrefly: ignore [not-callable]
                    self._emb_module.weights_dev.contiguous(),
                    (0, padding_size),
                    value=0.0,
                )

            if self._shard_buf is None:
                # pyrefly: ignore [no-matching-overload]
                self._shard_buf = torch.empty(
                    shard_size,
                    dtype=self._emb_module.weights_dev.dtype,
                    device=self._emb_module.weights_dev.device,
                )
                self._shard_buf_nbytes = self._shard_buf.untyped_storage().nbytes()
            else:
                self._shard_buf.untyped_storage().resize_(self._shard_buf_nbytes)

            with record_function("## 2d_reduce_scatter_fully_sharded ##"):
                self._async_work = dist.reduce_scatter_tensor(
                    output=self._shard_buf,
                    input=self._input_tensor,
                    op=dist.ReduceOp.AVG,
                    group=self._env.replica_pg,
                    async_op=True,
                )

            self._async_event = torch.cuda.Event(enable_timing=False, blocking=False)
            self._async_event.record(self._async_stream)

            def resize_callback() -> None:
                # pyrefly: ignore [not-callable]
                self._emb_module.weights_dev.untyped_storage().resize_(0)
                # pyrefly: ignore [bad-argument-type]
                self._emb_module.weights_dev = self._shard_buf
                # padding tensor we resize to 0 and set pointer to None
                # pyrefly: ignore [missing-attribute]
                self._input_tensor.untyped_storage().resize_(0)
                self._input_tensor = None

            return ReduceScatterResizeAwaitable(
                async_work=self._async_work,
                async_event=self._async_event,
                shard_buf=self._shard_buf,
                resize_callback=resize_callback,
            )


class BatchedDenseEmbeddingBag(BaseBatchedEmbeddingBag[torch.Tensor]):
    # Class-level default so instances restored without __init__ still have it.
    _dp_fp32_grad: bool = False

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
    ) -> None:
        super().__init__(config, pg, device, sharding_type)

        weights_precision = data_type_to_sparse_type(config.data_type)
        fused_params = config.fused_params or {}
        output_dtype = fused_params.get("output_dtype", SparseType.FP32)
        use_cpu: bool = (
            device is None
            or device.type == "cpu"
            or (not (torch.cuda.is_available() or torch.mtia.is_available()))
        )
        self._emb_module: DenseTableBatchedEmbeddingBagsCodegen = (
            DenseTableBatchedEmbeddingBagsCodegen(
                list(zip(self._local_rows, self._local_cols)),
                feature_table_map=self._feature_table_map,
                pooling_mode=self._pooling,
                use_cpu=use_cpu,
                weights_precision=weights_precision,
                output_dtype=output_dtype,
                use_mtia=device is not None and device.type == "mtia",
            )
        )
        self._param_per_table: Dict[str, TableBatchedEmbeddingSlice] = dict(
            _gen_named_parameters_by_table_dense(
                self._emb_module, self.table_name_to_count.copy(), self._config
            )
        )
        self.init_parameters()
        # DATA_PARALLEL tables only: the lookup is then reduced by
        # dp_fp32_grad.register_dp_fp32_grad_allreduce instead of DDP. FP32 weights
        # already get an FP32 gradient from plain autograd.
        self._dp_fp32_grad = (
            should_use_dp_fp32_grad(fused_params)
            and weights_precision != SparseType.FP32
        )
        if self._dp_fp32_grad:
            self._emb_module.weights.grad_dtype = torch.float32

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._dp_fp32_grad:
            return super().forward(features, vbe_output, vbe_output_offsets)
        weights = features.weights_or_none()
        if weights is not None and not torch.is_floating_point(weights):
            weights = None
        return DpFp32GradDenseLookup.apply(
            self._emb_module.weights,
            features.values().to(self._embedding_table_index_type),
            features.offsets().to(self._embedding_table_offset_type),
            weights,
            self._emb_module,
            (
                features.stride_per_key_per_rank()
                if features.variable_stride_per_key()
                else None
            ),
        )

    @property
    def emb_module(
        self,
    ) -> DenseTableBatchedEmbeddingBagsCodegen:
        return self._emb_module

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        yield from ()

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        combined_key = "/".join(
            [config.name for config in self._config.embedding_tables]
        )
        yield append_prefix(prefix, f"{combined_key}.weight"), cast(
            nn.Parameter, self._emb_module.weights
        )


class BatchedTPUEmbedding(BaseBatchedEmbedding[torch.Tensor]):
    """Non-pooled TPU compute kernel (`UNFUSED_TPU`).

    Modeled after the CPU `BatchedDenseEmbedding` class.

    Args:
        config (GroupedEmbeddingConfig): grouped table config (one or more tables).
        pg (Optional[dist.ProcessGroup]): process group (unused locally).
        device (Optional[torch.device]): compute device.
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config, pg, device)
        dtype = data_type_to_sparse_type(config.data_type).as_dtype()
        # Lazy import to avoid pulling in experimental TPU code at module load time.
        from torchrec.experimental.torch_tpu.modules.embedding_modules import (
            TPUEmbeddingUnfused,
        )

        # One TPUEmbeddingUnfused per table in the group, built by looping over the
        # base class's per-table _local_rows / _local_cols.
        self._emb_modules: nn.ModuleList = nn.ModuleList()
        for local_rows, local_cols in zip(self._local_rows, self._local_cols):
            self._emb_modules.append(
                TPUEmbeddingUnfused(
                    num_embeddings=local_rows,
                    embedding_dim=local_cols,
                    device=device,
                    dtype=dtype,
                )
            )
        self.init_parameters()

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(self) -> "TPUEmbeddingUnfused":
        # pyre-ignore[16]: ModuleList returns Module, pyre thinks Union
        return self._emb_modules[0]

    def split_embedding_weights(self) -> List[torch.Tensor]:
        # pyre-ignore[16]
        return [emb_module.weight for emb_module in self._emb_modules]

    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in named_split_embedding_weights"
        for table, emb_module in zip(self._config.embedding_tables, self._emb_modules):
            # pyre-ignore[16]
            yield append_prefix(prefix, f"{table.name}.weight"), emb_module.weight

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        for table, emb_module in zip(self._config.embedding_tables, self._emb_modules):
            # pyre-ignore[7]
            yield append_prefix(prefix, f"{table.name}.weight"), emb_module.weight

    def forward(self, features: KeyedJaggedTensor) -> torch.Tensor:
        length_per_key = features.length_per_key()
        values = features.values().to(torch.int32)
        per_feature_values = (
            torch.split(values, length_per_key) if len(length_per_key) > 1 else [values]
        )
        outputs: List[torch.Tensor] = []
        for feature_idx, feature_values in enumerate(per_feature_values):
            outputs.append(
                self._emb_modules[self._feature_table_map[feature_idx]](feature_values)
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


class BatchedTPUEmbeddingBag(BaseBatchedEmbeddingBag[torch.Tensor]):
    """Pooled TPU compute kernel (`UNFUSED_TPU`).

    TPU specific `BatchedDenseEmbeddingBag` in the pooled dispatch
    (`GroupedPooledEmbeddingsLookup._create_embedding_kernel`).


    If pooled_lookup_kernel is "offset" or "padded" then uses one
    `TPUEmbeddingUnfused` table per table in the group; `forward` routes
    each feature to its table, gathers its ids, and pools per sample (SUM or MEAN
    per `config.pooling`). Otherwise it is batched lookup across all tables/features.

    Args:
        config (GroupedEmbeddingConfig): grouped table config (one or more tables).
        pg (Optional[dist.ProcessGroup]): process group (unused locally).
        device (Optional[torch.device]): compute device (e.g. ``"tpu"``).
        sharding_type (Optional[ShardingType]): sharding type (for the pooling mode).
        pooled_lookup_kernel: Pallas pooled lookup implementation.

    Example::

        kernel = BatchedTPUEmbeddingBag(grouped_config, device="tpu")
        out = kernel(features)  # [batch, sum(embedding_dim over features)]
    """

    def __init__(
        self,
        config: GroupedEmbeddingConfig,
        pg: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        sharding_type: Optional[ShardingType] = None,
        pooled_lookup_kernel: Optional["PooledLookupKernel"] = None,
    ) -> None:
        # Lazy import to avoid pulling in experimental TPU code at module load time.
        from torchrec.experimental.torch_tpu.modules.embedding_modules import (
            PallasTableBatchedEmbeddingBags,
            PooledLookupKernel,
            TPUEmbeddingBagUnfused,
        )

        if pooled_lookup_kernel is None:
            pooled_lookup_kernel = PooledLookupKernel.OFFSET
        self.pooled_lookup_kernel = pooled_lookup_kernel
        self._use_batched_lookup = pooled_lookup_kernel in (
            PooledLookupKernel.BATCHED_OFFSET,
            PooledLookupKernel.BATCHED_OFFSET_FUSED_ADAGRAD,
        )
        fused_params = config.fused_params or {}
        optimizer = fused_params.get("optimizer", OptimType.NONE)
        if pooled_lookup_kernel == PooledLookupKernel.BATCHED_OFFSET_FUSED_ADAGRAD:
            if (
                "optimizer" in fused_params
                and optimizer != OptimType.EXACT_ROWWISE_ADAGRAD
            ):
                raise ValueError("Fused rowwise Adagrad requires EXACT_ROWWISE_ADAGRAD")
            if "learning_rate" not in fused_params and "lr" not in fused_params:
                raise ValueError("Fused rowwise Adagrad requires learning_rate or lr")
            optimizer = OptimType.EXACT_ROWWISE_ADAGRAD
        if optimizer != OptimType.NONE and not self._use_batched_lookup:
            raise ValueError("Fused optimizer requires batched offset lookup")
        learning_rate = fused_params.get("learning_rate", fused_params.get("lr", 0.01))
        if optimizer == OptimType.EXACT_ROWWISE_ADAGRAD and (
            learning_rate is None or not isfinite(learning_rate) or learning_rate <= 0
        ):
            raise ValueError(
                "Fused rowwise Adagrad requires a positive finite learning_rate"
            )
        if learning_rate is None:
            learning_rate = 0.01
        eps = fused_params.get("eps", 1e-8)

        super().__init__(config, pg, device, sharding_type)
        dtype = data_type_to_sparse_type(config.data_type).as_dtype()

        self._emb_modules: nn.ModuleList = nn.ModuleList()
        if self._use_batched_lookup:
            self._emb_module = PallasTableBatchedEmbeddingBags(
                embedding_specs=list(zip(self._local_rows, self._local_cols)),
                feature_table_map=self._feature_table_map,
                weights_precision=dtype,
                mode=self._pooling,
                device=device,
                optimizer=optimizer,
                learning_rate=learning_rate,
                eps=eps,
            )
        else:
            for local_rows, local_cols in zip(self._local_rows, self._local_cols):
                self._emb_modules.append(
                    TPUEmbeddingBagUnfused(
                        num_embeddings=local_rows,
                        embedding_dim=local_cols,
                        device=device,
                        dtype=dtype,
                        mode="mean" if self._pooling == PoolingMode.MEAN else "sum",
                        kernel=pooled_lookup_kernel,
                    )
                )
        self.init_parameters()

    def init_parameters(self) -> None:
        if not self._use_batched_lookup:
            super().init_parameters()
            return
        weights = self._emb_module.weights
        specs = self._emb_module.embedding_specs
        assert len(specs) == len(self._weight_init_mins) == len(self._weight_init_maxs)
        with torch.no_grad():
            initialized = [
                torch.empty((rows, dim), dtype=weights.dtype).uniform_(lo, hi)
                for (rows, dim), lo, hi in zip(
                    specs, self._weight_init_mins, self._weight_init_maxs
                )
            ]
            weights.copy_(torch.cat(initialized, dim=0).flatten().to(weights.device))

    @property
    # pyrefly: ignore [bad-override]
    def emb_module(
        self,
    ) -> Union["TPUEmbeddingBagUnfused", "PallasTableBatchedEmbeddingBags"]:
        if self._use_batched_lookup:
            return self._emb_module
        # pyre-ignore[16]: ModuleList returns Module, pyre thinks Union
        return self._emb_modules[0]

    def split_embedding_weights(self) -> List[torch.Tensor]:
        if self._use_batched_lookup:
            split_weights = self._emb_module.split_embedding_weights()
            for weight in split_weights:
                weight.requires_grad_(self._emb_module.weights.requires_grad)
            return split_weights
        # pyre-ignore[16]
        return [emb_module.weight for emb_module in self._emb_modules]

    def named_split_embedding_weights(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        assert (
            remove_duplicate
        ), "remove_duplicate=False not supported in named_split_embedding_weights"
        if self._use_batched_lookup:
            for table, weight in zip(
                self._config.embedding_tables,
                self._emb_module.split_embedding_weights(),
            ):
                yield append_prefix(prefix, f"{table.name}.weight"), weight
            return
        for table, emb_module in zip(self._config.embedding_tables, self._emb_modules):
            # pyre-ignore[16]
            yield append_prefix(prefix, f"{table.name}.weight"), emb_module.weight

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        if self._use_batched_lookup:
            combined_key = "/".join(
                table.name for table in self._config.embedding_tables
            )
            yield append_prefix(
                prefix, f"{combined_key}.weight"
            ), self._emb_module.weights
            return
        for name, tensor in self.named_split_embedding_weights(
            prefix, recurse, remove_duplicate
        ):
            yield name, cast(nn.Parameter, tensor)

    def forward(
        self,
        features: KeyedJaggedTensor,
        vbe_output: Optional[torch.Tensor] = None,
        vbe_output_offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._use_batched_lookup:
            batch_size_per_feature_per_rank = features.stride_per_key_per_rank()

            offsets = features.offsets_or_none()
            if offsets is None:
                lengths = features.lengths()
                offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(lengths)

            return self.emb_module(
                indices=features.values(),
                offsets=offsets,
                batch_size_per_feature_per_rank=batch_size_per_feature_per_rank,
            )

        jt_dict = features.to_dict()
        outputs = []
        for feature_idx, key in enumerate(features.keys()):
            jt = jt_dict[key]
            emb_module = self._emb_modules[self._feature_table_map[feature_idx]]
            outputs.append(
                emb_module(
                    input=jt.values(),
                    offsets=jt.offsets(),
                )
            )
        # Pooled features concatenate along the embedding dim -> [batch, sum(dim)].
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
