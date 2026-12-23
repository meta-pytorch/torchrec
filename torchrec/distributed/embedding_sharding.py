#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import abc
import copy
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import filterfalse
from typing import (
    Any,
    Dict,
    Generic,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import torch
import torchrec.distributed.dist_data as dist_data
from torch import distributed as dist, nn
from torchrec.distributed._collective_tag import (
    _collective_tag_from,
    _COLLECTIVE_TAG_MAX_BYTES,
)
from torchrec.distributed.collective_utils import validate_collectives_enabled
from torchrec.distributed.dist_data import (
    KJTAllToAllTensorsAwaitable,
    SplitsAllToAllAwaitable,
)

# _safe_tolist was added in D101235037.  Older torch package exports freeze
# jagged_tensor.py from before that diff, so the symbol may not exist during
# repackaging.  The fallback uses plain .tolist().
try:
    from torchrec.sparse.jagged_tensor import _safe_tolist
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.embedding_sharding.import_failure._safe_tolist"
    )

    def _safe_tolist(tensor: torch.Tensor) -> list[int]:  # type: ignore[misc]
        return tensor.tolist()


# This is required to support older torch package exports that do not contain
# _check_int_overflow. During repackaging the
# old PackageImporter resolves dist_data from the frozen snapshot which may
# predate this helper.  The check is a safety net for training, not needed
# during model serialization.
try:
    from torchrec.distributed.dist_data import _check_int_overflow
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.embedding_sharding.import_failure._check_int_overflow"
    )

    def _check_int_overflow(*args: object, **kwargs: object) -> bool:  # type: ignore[misc]
        return False


from torchrec.distributed.embedding_dim_bucketer import (
    EmbDimBucketer,
    EmbDimBucketerPolicy,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingLookup,
    BaseEmbeddingUpdate,
    BaseGroupedFeatureProcessor,
    EmbeddingComputeKernel,
    FeatureShardingMixIn,
    GroupedEmbeddingConfig,
    KJTList,
    ListOfKJTList,
    ShardedEmbeddingTable,
)
from torchrec.distributed.fused_params import FUSED_PARAM_SSD_TABLE_LIST
from torchrec.distributed.types import (
    Awaitable,
    EmbeddingEvent,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardMetadata,
)
from torchrec.distributed.utils import maybe_annotate_embedding_event, none_throws
from torchrec.fx.utils import assert_fx_safe
from torchrec.modules.embedding_configs import EmbeddingTableConfig
from torchrec.pt2.checks import is_torchdynamo_compiling
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Multistreamable

try:
    from torchrec.distributed.logging_handlers import (
        detect_technique,
        log_tbe_composition,
    )
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.embedding_sharding.import_failure.logging_handlers"
    )

    def detect_technique(*args, **kwargs):  # type: ignore[misc]
        return None

    def log_tbe_composition(*args, **kwargs) -> None:  # type: ignore[misc]
        pass


torch.fx.wrap("len")

CACHE_LOAD_FACTOR_STR: str = "cache_load_factor"
USE_ONE_TBE_PER_TABLE: str = "use_one_tbe_per_table"
TRITON_UVM_ONLY_FUSED_PARAMS: frozenset[str] = frozenset(
    {
        "forward_block_limit",
        "uvm_cache_lookup_block_limit",
        "uvm_cache_materialize_block_limit",
        "uvm_cache_populate_block_limit",
        "vbe_forward_block_limit",
    }
)

logger: logging.Logger = logging.getLogger(__name__)


# Cap on features (T) per TBE for grouping buckets that hold a marked feature.
#
# T fixes the (B, T) int32 split in FBGEMM's TBE at construction:
# bits_for_B = 32 - (floor(log2(T)) + 1). Under VBE, B for an event-based
# feature is a global row count rather than a batch size, so a small T is what
# keeps it in range. Capping T at 3 yields 30 bits (max_B = 1,073,741,823)
# instead of 29 at T in [4, 7] or 28 at T in [8, 15].
class _MaxFeaturesPerTBE(NamedTuple):
    cap: int
    marker: str


# `TORCHREC_MAX_FEATURES_PER_TBE` sets the cap, and
# `TORCHREC_MAX_FEATURES_PER_TBE_MARKER` sets the feature-name substring that
# selects the buckets it applies to; there is no default marker. Unset, empty or
# "0" disables the cap. Each `group_tables` call reads both variables once. Set
# them identically on every rank: each rank groups the tables of all ranks, and
# the input and output dists depend on that grouping.
MAX_FEATURES_PER_TBE_ENV: str = "TORCHREC_MAX_FEATURES_PER_TBE"
MAX_FEATURES_PER_TBE_MARKER_ENV: str = "TORCHREC_MAX_FEATURES_PER_TBE_MARKER"


# torch.Tensor.to can not be fx symbolic traced as it does not go through __torch_dispatch__ => fx.wrap it
@torch.fx.wrap
def _fx_wrap_tensor_to_device_dtype(
    t: torch.Tensor, tensor_device_dtype: torch.Tensor
) -> torch.Tensor:
    return t.to(device=tensor_device_dtype.device, dtype=tensor_device_dtype.dtype)


@torch.fx.wrap
def _fx_wrap_optional_tensor_to_device_dtype(
    t: Optional[torch.Tensor], tensor_device_dtype: torch.Tensor
) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.to(device=tensor_device_dtype.device, dtype=tensor_device_dtype.dtype)


@torch.fx.wrap
def _fx_wrap_batch_size_per_feature(kjt: KeyedJaggedTensor) -> Optional[torch.Tensor]:
    return (
        torch.tensor(
            kjt.stride_per_key(), device=kjt.device(), dtype=kjt.lengths().dtype
        )
        if kjt.variable_stride_per_key()
        else None
    )


@torch.fx.wrap
def _fx_wrap_max_B(kjt: KeyedJaggedTensor) -> int:
    return max(kjt.stride_per_key()) if kjt.variable_stride_per_key() else -1


@torch.fx.wrap
def _fx_wrap_stride(kjt: KeyedJaggedTensor) -> Optional[int]:
    return None if kjt.variable_stride_per_key() else kjt.stride()


@torch.fx.wrap
def _fx_wrap_stride_per_key_per_rank(
    kjt: KeyedJaggedTensor, num_buckets: int
) -> Optional[List[List[int]]]:
    return (
        kjt.stride_per_key_per_rank() * num_buckets
        if kjt.variable_stride_per_key()
        else None
    )


@torch.fx.wrap
def _fx_wrap_gen_list_n_times(ls: List[str], n: int) -> List[str]:
    # Syntax for dynamo (instead of generator kjt.keys() * num_buckets)
    ret: List[str] = []
    for _ in range(n):
        ret.extend(ls)
    return ret


@torch.fx.wrap
def _fx_wrap_gen_keys(ls: List[str], n: int) -> List[str]:
    # Syntax for dynamo (instead of generator kjt.keys() * num_buckets)
    return ls * n


@torch.fx.wrap
def _fx_wrap_opt_to_nonopt_tensor(optional: Optional[torch.Tensor]) -> torch.Tensor:
    assert optional is not None, "Expected optional to be non-None Tensor"
    return optional


@torch.fx.wrap
def _fx_wrap_seq_block_bucketize_sparse_features_inference(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    bucketize_pos: bool = False,
    block_bucketize_pos: Optional[List[torch.Tensor]] = None,
    total_num_blocks: Optional[torch.Tensor] = None,
    keep_original_indices: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        unbucketize_permute,
        bucket_mapping,
    ) = torch.ops.fbgemm.block_bucketize_sparse_features_inference(
        kjt.lengths().view(-1),
        kjt.values(),
        bucketize_pos=bucketize_pos,
        sequence=True,
        block_sizes=block_sizes,
        total_num_blocks=total_num_blocks,
        my_size=num_buckets,
        weights=kjt.weights_or_none(),
        max_B=_fx_wrap_max_B(kjt),
        block_bucketize_pos=block_bucketize_pos,
        return_bucket_mapping=True,
        keep_orig_idx=keep_original_indices,
    )

    return (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        _fx_wrap_opt_to_nonopt_tensor(unbucketize_permute),
        _fx_wrap_opt_to_nonopt_tensor(bucket_mapping),
    )


@torch.fx.wrap
def _fx_wrap_none_seq_block_bucketize_sparse_features_inference(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    bucketize_pos: bool = False,
    block_bucketize_pos: Optional[List[torch.Tensor]] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        _,
        _,
    ) = torch.ops.fbgemm.block_bucketize_sparse_features_inference(
        kjt.lengths().view(-1),
        kjt.values(),
        bucketize_pos=bucketize_pos,
        sequence=False,
        block_sizes=block_sizes,
        my_size=num_buckets,
        weights=kjt.weights_or_none(),
        max_B=_fx_wrap_max_B(kjt),
        block_bucketize_pos=block_bucketize_pos,
        return_bucket_mapping=False,
    )

    return (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
    )


def bucketize_kjt_before_all2all(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    total_num_blocks: Optional[torch.Tensor] = None,
    output_permute: bool = False,
    bucketize_pos: bool = False,
    block_bucketize_row_pos: Optional[List[torch.Tensor]] = None,
    keep_original_indices: bool = False,
) -> Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]:
    """
    Bucketizes the `values` in KeyedJaggedTensor into `num_buckets` buckets,
    `lengths` are readjusted based on the bucketization results.

    Note: This function should be used only for row-wise sharding before calling
    `KJTAllToAll`.

    Args:
        num_buckets (int): number of buckets to bucketize the values into.
        block_sizes: (torch.Tensor): bucket sizes for the keyed dimension.
        total_num_blocks: (Optional[torch.Tensor]): number of blocks per feature, useful for two-level bucketization
        output_permute (bool): output the memory location mapping from the unbucketized
            values to bucketized values or not.
        bucketize_pos (bool): output the changed position of the bucketized values or
            not.
        block_bucketize_row_pos (Optional[List[torch.Tensor]]): The offsets of shard size for each feature.
        keep_original_indices (bool): whether to keep the original indices or not.

    Returns:
        Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]: the bucketized `KeyedJaggedTensor` and the optional permute mapping from the unbucketized values to bucketized value.
    """

    num_features = len(kjt.keys())
    assert_fx_safe(
        block_sizes.numel() == num_features,
        f"Expecting block sizes for {num_features} features, but {block_sizes.numel()} received.",
    )

    (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        unbucketize_permute,
    ) = torch.ops.fbgemm.block_bucketize_sparse_features(
        kjt.lengths().view(-1),
        kjt.values(),
        bucketize_pos=bucketize_pos,
        sequence=output_permute,
        block_sizes=_fx_wrap_tensor_to_device_dtype(block_sizes, kjt.values()),
        total_num_blocks=(
            _fx_wrap_tensor_to_device_dtype(total_num_blocks, kjt.values())
            if total_num_blocks is not None
            else None
        ),
        my_size=num_buckets,
        weights=kjt.weights_or_none(),
        batch_size_per_feature=_fx_wrap_batch_size_per_feature(kjt),
        max_B=_fx_wrap_max_B(kjt),
        block_bucketize_pos=(
            [
                _fx_wrap_tensor_to_device_dtype(pos, kjt.values())
                for pos in block_bucketize_row_pos
            ]
            if block_bucketize_row_pos is not None
            else None
        ),
        keep_orig_idx=keep_original_indices,
    )

    return (
        KeyedJaggedTensor(
            # duplicate keys will be resolved by AllToAll
            keys=_fx_wrap_gen_list_n_times(kjt.keys(), num_buckets),
            values=bucketized_indices,
            weights=pos if bucketize_pos else bucketized_weights,
            lengths=bucketized_lengths.view(-1),
            offsets=None,
            stride=_fx_wrap_stride(kjt),
            stride_per_key_per_rank=_fx_wrap_stride_per_key_per_rank(kjt, num_buckets),
            length_per_key=None,
            offset_per_key=None,
            index_per_key=None,
        ),
        unbucketize_permute,
    )


def bucketize_kjt_inference(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    total_num_buckets: Optional[torch.Tensor] = None,
    bucketize_pos: bool = False,
    block_bucketize_row_pos: Optional[List[torch.Tensor]] = None,
    is_sequence: bool = False,
    keep_original_indices: bool = False,
) -> Tuple[KeyedJaggedTensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Bucketizes the `values` in KeyedJaggedTensor into `num_buckets` buckets,
    `lengths` are readjusted based on the bucketization results.

    Note: This function should be used only for row-wise sharding before calling
    `KJTAllToAll`.

    Args:
        num_buckets (int): number of buckets to bucketize the values into.
        block_sizes: (torch.Tensor): bucket sizes for the keyed dimension.
        total_num_blocks: (Optional[torch.Tensor]): number of blocks per feature, useful for two-level bucketization
        bucketize_pos (bool): output the changed position of the bucketized values or
            not.
        block_bucketize_row_pos (Optional[List[torch.Tensor]]): The offsets of shard size for each feature.
        is_sequence (bool): whether the input is a sequence feature or not.

    Returns:
        Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]: the bucketized `KeyedJaggedTensor` and the optional permute mapping from the unbucketized values to bucketized value.
    """

    num_features = len(kjt.keys())
    assert_fx_safe(
        block_sizes.numel() == num_features,
        f"Expecting block sizes for {num_features} features, but {block_sizes.numel()} received.",
    )
    block_sizes_new_type = _fx_wrap_tensor_to_device_dtype(block_sizes, kjt.values())
    total_num_buckets_new_type = _fx_wrap_optional_tensor_to_device_dtype(
        total_num_buckets, kjt.values()
    )
    unbucketize_permute = None
    bucket_mapping = None
    if is_sequence:
        (
            bucketized_lengths,
            bucketized_indices,
            bucketized_weights,
            pos,
            unbucketize_permute,
            bucket_mapping,
        ) = _fx_wrap_seq_block_bucketize_sparse_features_inference(
            kjt,
            num_buckets=num_buckets,
            block_sizes=block_sizes_new_type,
            total_num_blocks=total_num_buckets_new_type,
            bucketize_pos=bucketize_pos,
            block_bucketize_pos=block_bucketize_row_pos,
            keep_original_indices=keep_original_indices,
        )
    else:
        (
            bucketized_lengths,
            bucketized_indices,
            bucketized_weights,
            pos,
        ) = _fx_wrap_none_seq_block_bucketize_sparse_features_inference(
            kjt,
            num_buckets=num_buckets,
            block_sizes=block_sizes_new_type,
            bucketize_pos=bucketize_pos,
            block_bucketize_pos=block_bucketize_row_pos,
        )

    return (
        KeyedJaggedTensor(
            keys=_fx_wrap_gen_keys(kjt.keys(), num_buckets),
            values=bucketized_indices,
            weights=pos if bucketize_pos else bucketized_weights,
            lengths=bucketized_lengths.view(-1),
        ),
        unbucketize_permute,
        bucket_mapping,
    )


def _get_weighted_avg_cache_load_factor(
    embedding_tables: List[ShardedEmbeddingTable],
) -> Optional[float]:
    """
    Calculate the weighted average cache load factor of all tables. The cache
    load factors are weighted by the hash size of each table.
    """
    cache_load_factor_sum: float = 0.0
    weight: int = 0

    for table in embedding_tables:
        if (
            table.compute_kernel
            in {
                EmbeddingComputeKernel.FUSED_UVM_CACHING,
                EmbeddingComputeKernel.TRITON_UVM,
            }
            and table.fused_params
            and CACHE_LOAD_FACTOR_STR in table.fused_params
        ):
            cache_load_factor_sum += (
                table.fused_params[CACHE_LOAD_FACTOR_STR] * table.num_embeddings
            )
            weight += table.num_embeddings

    # if no fused_uvm_caching tables, return default cache load factor
    if weight == 0:
        return None

    return cache_load_factor_sum / weight


def _get_grouping_fused_params(
    fused_params: Optional[Dict[str, Any]],
    name: str,
) -> Optional[Dict[str, Any]]:
    """
    Only shallow copy the fused params we need for grouping tables into TBEs. In
    particular, we do not copy cache_load_factor or ssd embedding table list.
    """
    grouping_fused_params: Optional[Dict[str, Any]] = copy.copy(fused_params)

    if not grouping_fused_params:
        return grouping_fused_params

    if CACHE_LOAD_FACTOR_STR in grouping_fused_params:
        del grouping_fused_params[CACHE_LOAD_FACTOR_STR]

    if FUSED_PARAM_SSD_TABLE_LIST in grouping_fused_params:
        del grouping_fused_params[FUSED_PARAM_SSD_TABLE_LIST]

    grouping_fused_params.pop("bag_size_hints", None)

    if grouping_fused_params.get(USE_ONE_TBE_PER_TABLE, False):
        # Replace with unique value to force it into singleton group.
        # Name is used as unique value so we won't group multiple shard belonging
        # to the same embedding table separately.
        grouping_fused_params[USE_ONE_TBE_PER_TABLE] = name

    return grouping_fused_params


def _get_compute_kernel_type(
    compute_kernel: EmbeddingComputeKernel,
) -> EmbeddingComputeKernel:
    """
    Return the compute kernel type for the given compute kernel.
    """
    compute_kernel_type = compute_kernel
    if compute_kernel_type in [
        EmbeddingComputeKernel.FUSED_UVM,
        EmbeddingComputeKernel.FUSED_UVM_CACHING,
    ]:
        compute_kernel_type = EmbeddingComputeKernel.FUSED
    elif compute_kernel_type in [
        EmbeddingComputeKernel.QUANT_UVM,
        EmbeddingComputeKernel.QUANT_UVM_CACHING,
    ]:
        compute_kernel_type = EmbeddingComputeKernel.QUANT
    return compute_kernel_type


def _prefetch_and_cached(
    table: ShardedEmbeddingTable,
) -> bool:
    """
    Return if this embedding use hbm as cache. In this case we might want to use
    bucketizer to group by dimension for memory efficiency.
    """
    if table.compute_kernel in {
        EmbeddingComputeKernel.KEY_VALUE,
        EmbeddingComputeKernel.SSD_VIRTUAL_TABLE,
        EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE,
        EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE,
    }:
        return True

    return (
        table.compute_kernel
        in [
            EmbeddingComputeKernel.FUSED_UVM_CACHING,
            EmbeddingComputeKernel.QUANT_UVM_CACHING,
        ]
        and table.fused_params is not None
        and "prefetch_pipeline" in table.fused_params
        and table.fused_params["prefetch_pipeline"]
    )


def _all_tables_are_quant_kernel(
    tables: List[ShardedEmbeddingTable],
) -> bool:
    """
    Return if all tables have quant compute kernel.
    """
    return all(table.compute_kernel == EmbeddingComputeKernel.QUANT for table in tables)


def _get_grouped_bag_size_hints(
    grouped_tables: List[ShardedEmbeddingTable],
) -> Optional[List[int]]:
    grouped_bag_size_hints: List[int] = []
    # Grouping preserves table order. GroupedEmbeddingConfig.feature_names() uses
    # the same table and per-table feature order consumed by the TBE.
    for table in grouped_tables:
        table_bag_size_hints = (table.fused_params or {}).get("bag_size_hints")
        if table_bag_size_hints is None:
            return None
        if len(table_bag_size_hints) != table.num_features():
            raise ValueError(
                f"bag_size_hints for {table.name} must have "
                f"{table.num_features()} entries, got {len(table_bag_size_hints)}"
            )
        grouped_bag_size_hints.extend(table_bag_size_hints)
    return grouped_bag_size_hints


def _max_features_per_tbe_override() -> Optional[_MaxFeaturesPerTBE]:
    """
    Read the per-TBE feature cap and its feature-name marker from the environment.

    Returns None when the cap is disabled. Raises ValueError for a malformed or
    incomplete configuration rather than silently training without the cap.
    """
    raw = os.environ.get(MAX_FEATURES_PER_TBE_ENV, "")
    if raw in ("", "0"):
        return None
    try:
        cap = int(raw)
    except ValueError:
        cap = 0
    if cap < 1:
        raise ValueError(
            f"{MAX_FEATURES_PER_TBE_ENV}={raw!r} is not a positive integer. Unset "
            f"it, or set it to 0, to disable the per-TBE feature cap."
        )
    marker = os.environ.get(MAX_FEATURES_PER_TBE_MARKER_ENV, "")
    if not marker:
        raise ValueError(
            f"{MAX_FEATURES_PER_TBE_ENV}={cap} is set but "
            f"{MAX_FEATURES_PER_TBE_MARKER_ENV} is not. The cap applies only to "
            "TBE grouping buckets holding a feature whose name contains the "
            "marker, and there is no default marker. If you do not want to cap "
            f"features per TBE, unset {MAX_FEATURES_PER_TBE_ENV}. If you do, set "
            f"{MAX_FEATURES_PER_TBE_MARKER_ENV} to the feature-name substring that "
            "selects the tables to cap."
        )
    return _MaxFeaturesPerTBE(cap, marker)


def _local_shard_spans(
    tables: List[ShardedEmbeddingTable],
) -> Iterator[List[ShardedEmbeddingTable]]:
    """
    Split `tables` into the shortest contiguous runs that hold every local shard
    of each table they contain.

    Optimizer and checkpoint state expect all local shards of a table in one TBE.
    Column-wise sharding places a table's local shards next to each other, so a
    run is usually one table's shards.
    """
    last_index = {table.name: i for i, table in enumerate(tables)}
    start = end = 0
    for i, table in enumerate(tables):
        end = max(end, last_index[table.name])
        if i == end:
            yield tables[start : i + 1]
            start = i + 1


def _split_group_on_feature_cap(
    tables: List[ShardedEmbeddingTable],
    cap: int,
    marker: str,
    rank: int,
) -> Iterator[List[ShardedEmbeddingTable]]:
    """
    Split one grouping bucket into sub-groups of at most `cap` features.

    Buckets with no marked feature are yielded whole, so unrelated TBEs keep
    their current fusion. Table order is preserved, so the concatenated feature
    order — and hence the input dist permutation and `_feature_splits` — is
    identical to the unsplit case.

    All local shards of a table stay in one sub-group. A run of shards with more
    features than `cap` cannot be split further and is emitted on its own, above
    the cap.
    """
    if not any(marker in name for t in tables for name in t.feature_names):
        yield tables
        return

    # TODO: Look for a better assignment of tables to TBEs. Packing in order keeps
    # the feature order but can use more TBEs than needed: tables with 2, 2, 1 and
    # 1 features under a cap of 3 give three TBEs, where reordering would give two.
    chunk: List[ShardedEmbeddingTable] = []
    chunk_features = 0
    for span in _local_shard_spans(tables):
        num_features = sum(table.num_features() for table in span)
        if chunk and chunk_features + num_features > cap:
            yield chunk
            chunk, chunk_features = [], 0
        # Every process groups every rank's tables, so only rank 0 logs.
        if num_features > cap and (not dist.is_initialized() or dist.get_rank() == 0):
            logger.warning(
                "Rank %d: TBE group exceeds max features per TBE %d with T=%d; all "
                "local shards of a table must share a TBE. Tables: %s",
                rank,
                cap,
                num_features,
                [t.name for t in span],
            )
        chunk.extend(span)
        chunk_features += num_features
    if chunk:
        yield chunk


# group tables by `DataType`, `PoolingType`, and `EmbeddingComputeKernel`.
def group_tables(
    tables_per_rank: List[List[ShardedEmbeddingTable]],
) -> List[List[GroupedEmbeddingConfig]]:
    """
    Groups tables by `DataType`, `PoolingType`, and `EmbeddingComputeKernel`.

    Args:
        tables_per_rank (List[List[ShardedEmbeddingTable]]): list of sharded embedding
            tables per rank with consistent weightedness.

    Returns:
        List[List[GroupedEmbeddingConfig]]: per rank list of GroupedEmbeddingConfig for features.
    """

    feature_cap = _max_features_per_tbe_override()

    def _group_tables_per_rank(
        embedding_tables: List[ShardedEmbeddingTable],
        rank: int,
    ) -> List[GroupedEmbeddingConfig]:
        grouped_embedding_configs: List[GroupedEmbeddingConfig] = []

        # We use different dim-bucketing policy for different cases.
        # If prefetch is off, all table (regardless of cache status or dimension) will be grouped together (SINGLE_BUCKET)
        # If prefetch is on,
        #     Cached vs noncached tables will be separated, even if they have the same dimension
        #     For two cached tables, if they have different dimension they shall be separated, otherwise they'll be grouped (ALL_BUCKETS)
        #     For two noncached tables, they'll be grouped regardless of dimension (SINGLE_BUCKET)
        prefetch_cached_dim_bucketer = EmbDimBucketer(
            list(filter(_prefetch_and_cached, embedding_tables)),
            EmbDimBucketerPolicy.ALL_BUCKETS,
        )
        non_prefetch_cached_dim_bucketer = EmbDimBucketer(
            list(filterfalse(_prefetch_and_cached, embedding_tables)),
            EmbDimBucketerPolicy.SINGLE_BUCKET,
        )

        # all embedding tables have the same weight status
        is_weighted = (
            embedding_tables[0].is_weighted if len(embedding_tables) > 0 else False
        )

        # Collect groups
        groups = defaultdict(list)
        grouping_keys = []
        # Assumes all compute kernels within tables are the same
        is_inference = _all_tables_are_quant_kernel(embedding_tables)
        for table in embedding_tables:
            bucketer = (
                prefetch_cached_dim_bucketer
                if _prefetch_and_cached(table)
                else non_prefetch_cached_dim_bucketer
            )
            group_fused_params = (
                _get_grouping_fused_params(table.fused_params, table.name) or {}
            )
            grouping_key = (
                table.data_type if not is_inference else None,
                table.pooling,
                table.has_feature_processor,
                tuple(sorted(group_fused_params.items())),
                _get_compute_kernel_type(table.compute_kernel),
                # TODO: Unit test to check if table.data_type affects table grouping
                bucketer.get_bucket(
                    table.local_cols,
                    table.data_type,
                ),
                _prefetch_and_cached(table),
                table.use_virtual_table if is_inference else None,
                table.enable_embedding_update,
                table.stash_weights,
                # A served TBE decodes every table with one row format.
                table.grouped_int4_group_size if is_inference else None,
                table.kv_zch_gpu_bucket_wise if is_inference else None,
            )
            # micromanage the order of we traverse the groups to ensure backwards compatibility
            if grouping_key not in groups:
                grouping_keys.append(grouping_key)
            groups[grouping_key].append(table)

        for grouping_key in grouping_keys:
            (
                data_type,
                pooling,
                has_feature_processor,
                fused_params_tuple,
                compute_kernel_type,
                _,
                _,
                use_virtual_table,
                enable_embedding_update,
                _,
                _,
                _,
            ) = grouping_key
            grouped_tables = groups[grouping_key]
            # remove non-native fused params
            per_tbe_fused_params = {
                k: v
                for k, v in fused_params_tuple
                if k not in ["_batch_key", USE_ONE_TBE_PER_TABLE]
                and (
                    compute_kernel_type == EmbeddingComputeKernel.TRITON_UVM
                    or k not in TRITON_UVM_ONLY_FUSED_PARAMS
                )
            }
            table_chunks = (
                [grouped_tables]
                if feature_cap is None
                else _split_group_on_feature_cap(
                    grouped_tables, feature_cap.cap, feature_cap.marker, rank
                )
            )
            for tables_chunk in table_chunks:
                # Per-TBE params are derived from the tables that share the TBE.
                chunk_fused_params = dict(per_tbe_fused_params)
                cache_load_factor = _get_weighted_avg_cache_load_factor(tables_chunk)
                if cache_load_factor is not None:
                    chunk_fused_params[CACHE_LOAD_FACTOR_STR] = cache_load_factor

                if compute_kernel_type in {
                    EmbeddingComputeKernel.FUSED_TRITON,
                    EmbeddingComputeKernel.TRITON_UVM,
                }:
                    grouped_bag_size_hints = _get_grouped_bag_size_hints(tables_chunk)
                    if grouped_bag_size_hints is not None:
                        chunk_fused_params["bag_size_hints"] = grouped_bag_size_hints

                config = GroupedEmbeddingConfig(
                    # pyrefly: ignore[bad-argument-type]
                    data_type=data_type,
                    pooling=pooling,
                    is_weighted=is_weighted,
                    has_feature_processor=has_feature_processor,
                    compute_kernel=compute_kernel_type,
                    embedding_tables=tables_chunk,
                    fused_params=chunk_fused_params,
                    enable_embedding_update=enable_embedding_update,
                )
                grouped_embedding_configs.append(config)
        return grouped_embedding_configs

    table_weightedness = [
        table.is_weighted for tables in tables_per_rank for table in tables
    ]
    assert all(table_weightedness) or not any(table_weightedness)

    _tbe_technique = detect_technique([t for tables in tables_per_rank for t in tables])

    grouped_embedding_configs_by_rank: List[List[GroupedEmbeddingConfig]] = []
    for rank, tables in enumerate(tables_per_rank):
        grouped_embedding_configs = _group_tables_per_rank(tables, rank)
        grouped_embedding_configs_by_rank.append(grouped_embedding_configs)
        if grouped_embedding_configs:
            log_tbe_composition(
                grouped_embedding_configs,
                rank,
                technique=_tbe_technique,
            )

    return grouped_embedding_configs_by_rank


C = TypeVar("C", bound=Multistreamable)
T = TypeVar("T")


class KJTListAwaitable(Awaitable[KJTList]):
    """
    Awaitable of KJTList.

    Args:
        awaitables (List[Awaitable[KeyedJaggedTensor]]): list of `Awaitable` of sparse
            features.
        ctx (C): sharding context to save the batch size info from the KJT for the
            embedding AlltoAll.
    """

    def __init__(
        self,
        awaitables: List[Awaitable[KeyedJaggedTensor]],
        ctx: C,
    ) -> None:
        super().__init__()
        self.awaitables = awaitables
        # pyrefly: ignore[invalid-type-var]
        self.ctx = ctx

    def _wait_impl(self) -> KJTList:
        """
        Syncs KJTs in `KJTList`.

        Returns:
            KJTList: synced `KJTList`.
        """

        # Syntax: no list comprehension usage for dynamo
        kjts = []
        for w in self.awaitables:
            kjts.append(w.wait())

        _set_sharding_context_post_a2a(kjts, self.ctx)
        return KJTList(kjts)


def _set_sharding_context_post_a2a(
    kjts: List[KeyedJaggedTensor],
    ctx: C,
) -> None:
    for kjt, sharding_context in zip(kjts, getattr(ctx, "sharding_contexts", [])):
        if (
            hasattr(sharding_context, "batch_size_per_rank_per_feature")
            and kjt.variable_stride_per_key()
            and kjt.stride_per_key_per_rank()
        ):
            strides = kjt.stride_per_key_per_rank()
            sharding_context.batch_size_per_rank_per_feature = [
                [strides[i][j] for i in range(len(strides))]
                for j in range(len(strides[0]))
            ]


def _set_sharding_context_intra_a2a(
    tensors_awaitables: List[Awaitable[KeyedJaggedTensor]],
    ctx: C,
) -> None:
    for awaitable, sharding_context in zip(
        tensors_awaitables,
        getattr(ctx, "sharding_contexts", []),
    ):
        if isinstance(awaitable, KJTAllToAllTensorsAwaitable):
            if hasattr(sharding_context, "input_splits"):
                sharding_context.input_splits = awaitable._input_splits["values"]
            if hasattr(sharding_context, "output_splits"):
                sharding_context.output_splits = awaitable._output_splits["values"]
            if hasattr(sharding_context, "sparse_features_recat"):
                sharding_context.sparse_features_recat = awaitable._recat
            if (
                hasattr(sharding_context, "batch_size_per_rank")
                and awaitable._stride_per_rank is not None
            ):
                sharding_context.batch_size_per_rank = awaitable._stride_per_rank


def _split(flat_list: List[T], splits: List[int]) -> List[List[T]]:
    return [
        flat_list[sum(splits[:i]) : sum(splits[:i]) + n] for i, n in enumerate(splits)
    ]


def bucketize_embeddings_before_all2all_write(
    kjt: KeyedJaggedTensor,
    num_buckets: int,
    block_sizes: torch.Tensor,
    total_num_blocks: Optional[torch.Tensor] = None,
    output_permute: bool = False,
    bucketize_pos: bool = False,
    block_bucketize_row_pos: Optional[List[torch.Tensor]] = None,
    keep_original_indices: bool = False,
) -> Tuple[KeyedJaggedTensor, Optional[torch.Tensor]]:
    """
    Bucketize embeddings before writing to HBM/DRAM.

    Args:
    """
    num_features = len(kjt.keys())
    assert_fx_safe(
        block_sizes.numel() == num_features,
        f"Expecting block sizes for {num_features} features, but {block_sizes.numel()} received.",
    )

    (
        bucketized_lengths,
        bucketized_indices,
        bucketized_weights,
        pos,
        unbucketize_permute,
    ) = torch.ops.fbgemm.block_bucketize_sparse_features_2d_weights(
        lengths=kjt.lengths().view(-1),
        indices=kjt.values(),
        bucketize_pos=bucketize_pos,
        sequence=output_permute,
        block_sizes=_fx_wrap_tensor_to_device_dtype(block_sizes, kjt.values()),
        total_num_blocks=(
            _fx_wrap_tensor_to_device_dtype(total_num_blocks, kjt.values())
            if total_num_blocks is not None
            else None
        ),
        my_size=num_buckets,
        weights=kjt.weights_or_none(),
        weights_dim=(none_throws(kjt.weights_or_none()).size(1)),
        batch_size_per_feature=_fx_wrap_batch_size_per_feature(kjt),
        max_B=_fx_wrap_max_B(kjt),
        block_bucketize_pos=(
            [
                _fx_wrap_tensor_to_device_dtype(pos, kjt.values())
                for pos in block_bucketize_row_pos
            ]
            if block_bucketize_row_pos is not None
            else None
        ),
        keep_orig_idx=keep_original_indices,
    )
    return (
        KeyedJaggedTensor(
            # duplicate keys will be resolved by AllToAll
            keys=_fx_wrap_gen_list_n_times(kjt.keys(), num_buckets),
            values=bucketized_indices,
            weights=pos if bucketize_pos else bucketized_weights,
            lengths=bucketized_lengths.view(-1),
            offsets=None,
            stride=_fx_wrap_stride(kjt),
            stride_per_key_per_rank=_fx_wrap_stride_per_key_per_rank(kjt, num_buckets),
            length_per_key=None,
            offset_per_key=None,
            index_per_key=None,
        ),
        unbucketize_permute,
    )


class KJTListSplitsAwaitable(Awaitable[Awaitable[KJTList]], Generic[C]):
    """
    Awaitable of Awaitable of KJTList.

    Args:
        awaitables (List[Awaitable[Awaitable[KeyedJaggedTensor]]]): result from calling
            forward on `KJTAllToAll` with sparse features to redistribute.
        ctx (C): sharding context to save the metadata from the input dist to for the
            embedding AlltoAll.
    """

    def __init__(
        self,
        awaitables: List[Awaitable[Awaitable[KeyedJaggedTensor]]],
        ctx: C,
        module_fqn: Optional[str] = None,
        sharding_types: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.awaitables = awaitables
        self.ctx = ctx
        self._module_fqn = module_fqn
        self._sharding_types = sharding_types

    def _wait_impl(self) -> KJTListAwaitable:
        """
        Calls first wait on the awaitable of awaitable of sparse features and updates
        the context with metadata from the tensors awaitable.

        The first wait gets the result of splits AlltoAll and returns the tensors
        awaitable.

        Returns:
            KJTListAwaitable: awaitables for tensors of the sparse features.
        """
        tensors_awaitables = []

        for i, w in enumerate(self.awaitables):
            with maybe_annotate_embedding_event(
                EmbeddingEvent.OUTPUT_DIST_WAIT,
                self._module_fqn,
                self._sharding_types[i] if self._sharding_types else None,
            ):
                tensors_awaitables.append(w.wait())

        _set_sharding_context_intra_a2a(tensors_awaitables, self.ctx)
        return KJTListAwaitable(tensors_awaitables, self.ctx)


@dataclass
class KJTSplitsAllToAllMeta:
    pg: dist.ProcessGroup
    _input: KeyedJaggedTensor
    splits: List[int]
    splits_tensors: List[torch.Tensor]
    input_splits: List[List[int]]
    input_tensors: List[torch.Tensor]
    labels: List[str]
    keys: List[str]
    device: torch.device
    stagger: int


class FusedKJTListSplitsAwaitable(Awaitable[List[KJTListAwaitable]]):
    def __init__(
        self,
        requests: List[KJTListSplitsAwaitable[C]],
        contexts: List[C],
        pg: Optional[dist.ProcessGroup],
    ) -> None:
        super().__init__()
        # pyrefly: ignore[invalid-type-var]
        self._contexts = contexts
        self._awaitables: List[
            Union[KJTSplitsAllToAllMeta, Awaitable[Awaitable[KeyedJaggedTensor]]]
        ] = []
        self._output_lengths: List[int] = []
        self._annotation_labels: List[Tuple[Optional[str], Optional[str]]] = []
        for request in requests:
            self._output_lengths.append(len(request.awaitables))
            for i, awaitable in enumerate(request.awaitables):
                self._awaitables.append(awaitable)
                self._annotation_labels.append(
                    (
                        request._module_fqn,
                        request._sharding_types[i] if request._sharding_types else None,
                    )
                )
        self._lengths: List[int] = [
            (
                len(awaitable.splits_tensors)
                if isinstance(awaitable, KJTSplitsAllToAllMeta)
                else 0
            )
            for awaitable in self._awaitables
        ]
        splits_tensors = [
            splits_tensor
            for awaitable in self._awaitables
            for splits_tensor in (
                awaitable.splits_tensors
                if isinstance(awaitable, KJTSplitsAllToAllMeta)
                else []
            )
        ]

        # Log the stride tensors being sent into the fused AllToAll.
        # These are the input values — if they are already corrupted,
        # the bug is upstream of the collective. The flag is read through
        # `dist_data` so it can be toggled after import; older torch package
        # exports freeze a `dist_data` without it.
        if (
            splits_tensors
            and pg is not None
            and getattr(dist_data, "_TORCHREC_OVERFLOW_DEBUG", False)
        ):
            for idx, t in enumerate(splits_tensors):
                t_list = _safe_tolist(t)
                _check_int_overflow(
                    "FusedKJTListSplitsAwaitable",
                    t_list,
                    f"splits_tensor[{idx}] (BEFORE fused AllToAll)",
                    rank=pg.rank(),
                    world_size=pg.size(),
                    shape=list(t.shape),
                    dtype=t.dtype,
                )

        collective_tag: Optional[int] = None
        tag_parts: Optional[Tuple[object, ...]] = None
        # _collective_tag_from hashes with hashlib.blake2b, which Dynamo
        # cannot trace, so skip the tag while compiling.
        if validate_collectives_enabled() and not is_torchdynamo_compiling():
            # Walk the fused list. For each real splits request, add
            # its marker + splits + count + keys as parts. For each
            # placeholder, add just its marker. Splits get length_limit=None
            # so their full value is hashed and can't be truncated by a
            # wide keys list. The "has_splits"/"no_splits" marker lets
            # ranks detect when two ranks disagree on which slot is which.
            #
            # NOTE: parts_list and budgets_list must stay the same length.
            # If you change what a request contributes, update both.
            parts_list: List[object] = ["FusedKJTListSplits", len(self._awaitables)]
            budgets_list: List[Optional[int]] = [
                _COLLECTIVE_TAG_MAX_BYTES,  # "FusedKJTListSplits"
                _COLLECTIVE_TAG_MAX_BYTES,  # len(self._awaitables)
            ]
            for aw in self._awaitables:
                if isinstance(aw, KJTSplitsAllToAllMeta):
                    parts_list.extend(
                        (
                            "has_splits",
                            tuple(aw.splits),
                            len(aw.splits_tensors),
                            tuple(aw._input.keys()),
                        )
                    )
                    budgets_list.extend(
                        [
                            _COLLECTIVE_TAG_MAX_BYTES,  # "has_splits"
                            None,  # splits: uncapped
                            _COLLECTIVE_TAG_MAX_BYTES,  # tensor count
                            _COLLECTIVE_TAG_MAX_BYTES,  # keys
                        ]
                    )
                else:
                    parts_list.append("no_splits")
                    budgets_list.append(_COLLECTIVE_TAG_MAX_BYTES)
            tag_parts = tuple(parts_list)
            collective_tag = _collective_tag_from(
                *tag_parts, per_part_length_limits=budgets_list
            )
        self._splits_awaitable: Optional[SplitsAllToAllAwaitable] = (
            SplitsAllToAllAwaitable(
                input_tensors=splits_tensors,
                pg=pg,
                collective_tag=collective_tag,
                collective_tag_parts=tag_parts,
            )
            if splits_tensors and pg is not None
            else None
        )

    def _wait_impl(self) -> List[KJTListAwaitable]:
        if self._splits_awaitable:
            splits_list = self._splits_awaitable.wait()
            splits_per_awaitable = _split(splits_list, self._lengths)
        else:
            splits_per_awaitable = [[] for _ in range(len(self._lengths))]
        tensors_awaitables = []
        for idx, (splits, awaitable) in enumerate(
            zip(splits_per_awaitable, self._awaitables)
        ):
            if not splits:  # NoWait
                assert isinstance(awaitable, Awaitable)
                tensors_awaitables.append(awaitable.wait())
                continue
            assert isinstance(awaitable, KJTSplitsAllToAllMeta)
            if awaitable._input.variable_stride_per_key():
                output_splits = splits
                stride_per_rank = None
            else:
                output_splits = splits[:-1]
                stride_per_rank = splits[-1]

            # Log corrupted stride_per_rank at the point where splits
            # are unpacked.
            if stride_per_rank is not None:
                _check_int_overflow(
                    "ListOfKJTListSplitsAwaitable",
                    stride_per_rank,
                    "stride_per_rank",
                    awaitable_splits=awaitable.splits,
                    keys=awaitable.keys,
                )

            # The constructor issues the AlltoAll, so the annotation wraps it rather
            # than a later `.wait()`.
            module_fqn, sharding_type = self._annotation_labels[idx]
            with maybe_annotate_embedding_event(
                EmbeddingEvent.KJT_TENSORS_DIST, module_fqn, sharding_type
            ):
                tensors_awaitables.append(
                    KJTAllToAllTensorsAwaitable(
                        pg=awaitable.pg,
                        input=awaitable._input,
                        splits=awaitable.splits,
                        input_splits=awaitable.input_splits,
                        output_splits=output_splits,
                        input_tensors=awaitable.input_tensors,
                        labels=awaitable.labels,
                        keys=awaitable.keys,
                        device=awaitable.device,
                        stagger=awaitable.stagger,
                        stride_per_rank=stride_per_rank,
                    )
                )
        output = []
        awaitables_per_output = _split(tensors_awaitables, self._output_lengths)
        for awaitables, ctx in zip(awaitables_per_output, self._contexts):
            _set_sharding_context_intra_a2a(awaitables, ctx)
            output.append(KJTListAwaitable(awaitables, ctx))
        return output


class ListOfKJTListAwaitable(Awaitable[ListOfKJTList]):
    """
    This module handles the tables-wise sharding input features distribution for
    inference.

    Args:
        awaitables (List[Awaitable[KJTList]]): list of `Awaitable` of `KJTList`.
    """

    def __init__(
        self,
        awaitables: List[Awaitable[KJTList]],
    ) -> None:
        super().__init__()
        self.awaitables = awaitables

    def _wait_impl(self) -> ListOfKJTList:
        """
        Syncs sparse features in list of KJTList.

        Returns:
            ListOfKJTList: synced `ListOfKJTList`.

        """
        return ListOfKJTList([w.wait() for w in self.awaitables])


class ListOfKJTListSplitsAwaitable(Awaitable[Awaitable[ListOfKJTList]]):
    """
    Awaitable of Awaitable of ListOfKJTList.

    Args:
        awaitables (List[Awaitable[Awaitable[KJTList]]]): list of `Awaitable`
            of `Awaitable` of sparse features list.
    """

    def __init__(
        self,
        awaitables: List[Awaitable[Awaitable[KJTList]]],
    ) -> None:
        super().__init__()
        self.awaitables = awaitables

    def _wait_impl(self) -> Awaitable[ListOfKJTList]:
        """
        Calls first wait on the awaitable of awaitable of ListOfKJTList.

        Returns:
            Awaitable[ListOfKJTList]: awaitable of `ListOfKJTList`.

        """
        return ListOfKJTListAwaitable([w.wait() for w in self.awaitables])


F = TypeVar("F", bound=Multistreamable)
T = TypeVar("T")
W = TypeVar("W")


@dataclass
class EmbeddingShardingContext(Multistreamable):
    batch_size_per_rank: List[int] = field(default_factory=list)
    batch_size_per_rank_per_feature: List[List[int]] = field(default_factory=list)
    batch_size_per_feature_pre_a2a: List[int] = field(default_factory=list)
    variable_batch_per_feature: bool = False

    def record_stream(self, stream: torch.Stream) -> None:
        pass


class BaseSparseFeaturesDist(abc.ABC, nn.Module, Generic[F]):
    """
    Converts input from data-parallel to model-parallel.
    """

    @abc.abstractmethod
    def forward(
        self,
        sparse_features: KeyedJaggedTensor,
    ) -> Union[Awaitable[Awaitable[F]], F]:
        pass


class BaseSparseFeaturesWriteDist(abc.ABC, nn.Module, Generic[F]):
    """
    Converts input from data-parallel to model-parallel.
    """

    @abc.abstractmethod
    def forward(
        self,
        embeddings: F,
    ) -> Union[Awaitable[Awaitable[F]], F]:
        """
        Writes the input embeddings to the embedding table.
        Args:
            embeddings (F): KJT containing ID values and weights as embeddings to write into the embedding table.
        """
        pass


class BaseEmbeddingDist(abc.ABC, nn.Module, Generic[C, T, W]):
    """
    Converts output of EmbeddingLookup from model-parallel to data-parallel.
    """

    @abc.abstractmethod
    def forward(
        self,
        local_embs: T,
        sharding_ctx: Optional[C] = None,
    ) -> Union[Awaitable[W], W]:
        pass


class EmbeddingSharding(abc.ABC, Generic[C, F, T, W], FeatureShardingMixIn):
    """
    Used to implement different sharding types for `EmbeddingBagCollection`, e.g.
    table_wise.
    """

    def __init__(
        self,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> None:
        self._qcomm_codecs_registry = qcomm_codecs_registry
        self.enable_embedding_update: bool = False

    @property
    def qcomm_codecs_registry(self) -> Optional[Dict[str, QuantizedCommCodecs]]:
        return self._qcomm_codecs_registry

    @abc.abstractmethod
    def create_input_dist(
        self,
        device: Optional[torch.device] = None,
    ) -> BaseSparseFeaturesDist[F]:
        pass

    @abc.abstractmethod
    def create_output_dist(
        self,
        device: Optional[torch.device] = None,
    ) -> BaseEmbeddingDist[C, T, W]:
        pass

    @abc.abstractmethod
    def create_lookup(
        self,
        device: Optional[torch.device] = None,
        fused_params: Optional[Dict[str, Any]] = None,
        feature_processor: Optional[BaseGroupedFeatureProcessor] = None,
    ) -> BaseEmbeddingLookup[F, T]:
        pass

    def create_write_dist(
        self, device: Optional[torch.device] = None
    ) -> BaseSparseFeaturesWriteDist[F]:
        raise NotImplementedError()

    def create_update(
        self,
        grouped_embeddings_lookup: BaseEmbeddingLookup[F, T],
    ) -> BaseEmbeddingUpdate[F]:
        raise NotImplementedError()

    def _get_num_writable_features(self) -> int:
        raise NotImplementedError()

    @abc.abstractmethod
    def embedding_dims(self) -> List[int]:
        pass

    @abc.abstractmethod
    def embedding_shard_metadata(self) -> List[Optional[ShardMetadata]]:
        pass

    @abc.abstractmethod
    def embedding_names(self) -> List[str]:
        pass

    @abc.abstractmethod
    def embedding_names_per_rank(self) -> List[List[str]]:
        pass

    def embedding_tables(self) -> List[ShardedEmbeddingTable]:
        raise NotImplementedError

    def uncombined_embedding_dims(self) -> List[int]:
        return self.embedding_dims()

    def uncombined_embedding_names(self) -> List[str]:
        return self.embedding_names()


@dataclass
class EmbeddingShardingInfo:
    embedding_config: EmbeddingTableConfig
    param_sharding: ParameterSharding
    param: torch.Tensor
    fused_params: Optional[Dict[str, Any]] = None
