#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from typing import Any, Dict, Iterable, Optional

import torch
from fbgemm_gpu.split_table_batched_embeddings_ops_inference import (
    IntNBitTableBatchedEmbeddingBagsCodegen,
)
from torchrec.distributed.embedding_types import GroupedEmbeddingConfig
from torchrec.distributed.types import BoundsCheckMode

FUSED_PARAM_REGISTER_TBE_BOOL: str = "__register_tbes_in_named_modules"
FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS: str = (
    "__register_quant_state_dict_split_scale_bias"
)
FUSED_PARAM_TBE_ROW_ALIGNMENT: str = "__register_tbe_row_alignment"
FUSED_PARAM_BOUNDS_CHECK_MODE: str = "__register_tbe_bounds_check_mode"
FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER: str = (
    "__register_enable_fs_2d_async_allgather"
)

# Force lengths to offsets conversion before TBE lookup. Helps with performance
# with certain ways to split models.
FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP: str = "__register_lengths_to_offsets_lookup"
FUSED_PARAM_IS_DEVICE_RO: str = "__register_is_device_ro"
FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING: str = "__use_cpu_kjt_for_fx_tracing"
# Longest bag the quantized nobag lookup keeps before re-cutting it into more bags
# (see `_split_long_nobag_bags`). 0 or unset keeps the offsets as they are. This is
# consumed by QuantBatchedEmbedding and must not reach TBE kernels.
FUSED_PARAM_NOBAG_MAX_BAG_LEN: str = "__nobag_max_bag_len"

# Concatenate checkpoint shards into host memory during state-dict loading. This
# is consumed by ShardedEmbeddingBagCollection and must not reach TBE kernels.
FUSED_PARAM_CHECKPOINT_LOAD_CONCAT_ON_CPU: str = "checkpoint_load_concat_on_cpu"

# Fused param storing list of cpu embedding tables offloaded to ssd to scale
# the embedding table size
FUSED_PARAM_SSD_TABLE_LIST: str = "__register_ssd_table_list"
# Bool fused param per table to check if the table is offloaded to SSD
FUSED_PARAM_IS_SSD_TABLE: str = "__register_is_ssd_table"

# Embedding table index type for int32 support. Defaults to torch.int64 if not specified.
FUSED_PARAM_EMBEDDING_TABLE_INDEX_TYPE: str = "embedding_table_index_type"

# Embedding table offset type for int32 support. Defaults to torch.int64 if not specified.
FUSED_PARAM_EMBEDDING_TABLE_OFFSET_TYPE: str = "embedding_table_offset_type"

# Bool set by the trainer when it optimizes DATA_PARALLEL tables with rowwise Adagrad
# outside the kernel, as the fused kernel does for sharded tables. Kept only for
# DATA_PARALLEL tables (see add_params_from_parameter_sharding). Their DENSE kernel then
# computes the weight gradient in FP32, as the fused kernel does, while the weights keep
# their own dtype (see torchrec/distributed/dp_fp32_grad.py).
FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD: str = "__dp_tables_use_rowwise_adagrad"


class TBEToRegisterMixIn:
    def get_tbes_to_register(
        self,
    ) -> Dict[IntNBitTableBatchedEmbeddingBagsCodegen, GroupedEmbeddingConfig]:
        raise NotImplementedError


def get_tbes_to_register_from_iterable(
    iterable: Iterable[torch.nn.Module],
) -> Dict[IntNBitTableBatchedEmbeddingBagsCodegen, GroupedEmbeddingConfig]:
    tbes: Dict[IntNBitTableBatchedEmbeddingBagsCodegen, GroupedEmbeddingConfig] = {}
    for m in iterable:
        if isinstance(m, TBEToRegisterMixIn):
            tbes.update(m.get_tbes_to_register())
    return tbes


def is_fused_param_register_tbe(fused_params: Optional[Dict[str, Any]]) -> bool:
    return (
        # pyrefly: ignore[bad-return]
        fused_params
        and FUSED_PARAM_REGISTER_TBE_BOOL in fused_params
        and fused_params[FUSED_PARAM_REGISTER_TBE_BOOL]
    )


def get_fused_param_tbe_row_alignment(
    fused_params: Optional[Dict[str, Any]],
) -> Optional[int]:
    if fused_params is None or FUSED_PARAM_TBE_ROW_ALIGNMENT not in fused_params:
        return None
    else:
        return fused_params[FUSED_PARAM_TBE_ROW_ALIGNMENT]


def fused_param_enable_fs_2d_async_allgather(
    fused_params: Optional[Dict[str, Any]],
) -> bool:
    return (
        fused_params is not None
        and fused_params.get(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER) is True
    )


def fused_param_bounds_check_mode(
    fused_params: Optional[Dict[str, Any]],
) -> Optional[BoundsCheckMode]:
    if fused_params is None or FUSED_PARAM_BOUNDS_CHECK_MODE not in fused_params:
        return None
    else:
        return fused_params[FUSED_PARAM_BOUNDS_CHECK_MODE]


def fused_param_lengths_to_offsets_lookup(
    fused_params: Optional[Dict[str, Any]],
) -> bool:
    if (
        fused_params is None
        or FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP not in fused_params
    ):
        return False
    else:
        return fused_params[FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP]


def is_fused_param_device_ro(fused_params: Optional[Dict[str, Any]]) -> bool:
    return (
        # pyrefly: ignore[bad-return]
        fused_params
        and FUSED_PARAM_IS_DEVICE_RO in fused_params
        and fused_params[FUSED_PARAM_IS_DEVICE_RO]
    )


def is_fused_param_use_cpu_kjt_for_fx_tracing(
    fused_params: Optional[Dict[str, Any]],
) -> bool:
    return bool(
        fused_params and fused_params.get(FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING, False)
    )


def fused_param_nobag_max_bag_len(fused_params: Optional[Dict[str, Any]]) -> int:
    if not fused_params:
        return 0
    return int(fused_params.get(FUSED_PARAM_NOBAG_MAX_BAG_LEN, 0))


def is_fused_param_quant_state_dict_split_scale_bias(
    fused_params: Optional[Dict[str, Any]],
) -> bool:
    return (
        # pyrefly: ignore[bad-return]
        fused_params
        and FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS in fused_params
        and fused_params[FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS]
    )


def tbe_fused_params(
    fused_params: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not fused_params:
        return None

    fused_params_for_tbe = dict(fused_params)
    if FUSED_PARAM_REGISTER_TBE_BOOL in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_REGISTER_TBE_BOOL)
    if FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_QUANT_STATE_DICT_SPLIT_SCALE_BIAS)
    if FUSED_PARAM_TBE_ROW_ALIGNMENT in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_TBE_ROW_ALIGNMENT)
    if FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER)
    if FUSED_PARAM_BOUNDS_CHECK_MODE in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_BOUNDS_CHECK_MODE)
    if FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP)
    if FUSED_PARAM_IS_DEVICE_RO in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_IS_DEVICE_RO)
    if FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING)
    if FUSED_PARAM_NOBAG_MAX_BAG_LEN in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_NOBAG_MAX_BAG_LEN)
    if FUSED_PARAM_SSD_TABLE_LIST in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_SSD_TABLE_LIST)
    if FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD in fused_params_for_tbe:
        fused_params_for_tbe.pop(FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD)

    return fused_params_for_tbe


def should_use_dp_fp32_grad(fused_params: Optional[Dict[str, Any]]) -> bool:
    return bool(
        fused_params and fused_params.get(FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD)
    )


def get_embedding_table_index_type(
    fused_params: Optional[Dict[str, Any]],
) -> torch.dtype:
    """Get embedding table index type from fused_params.

    Defaults to torch.int64 if not specified.
    """
    if (
        fused_params is None
        or FUSED_PARAM_EMBEDDING_TABLE_INDEX_TYPE not in fused_params
    ):
        return torch.int64
    return fused_params[FUSED_PARAM_EMBEDDING_TABLE_INDEX_TYPE]


def get_embedding_table_offset_type(
    fused_params: Optional[Dict[str, Any]],
) -> torch.dtype:
    """Get embedding table offset type from fused_params.

    Defaults to torch.int64 if not specified.
    """
    if (
        fused_params is None
        or FUSED_PARAM_EMBEDDING_TABLE_OFFSET_TYPE not in fused_params
    ):
        return torch.int64
    return fused_params[FUSED_PARAM_EMBEDDING_TABLE_OFFSET_TYPE]
