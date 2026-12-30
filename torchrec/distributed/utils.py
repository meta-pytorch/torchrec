#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import logging
import pdb  # noqa
import sys
from collections import OrderedDict
from collections.abc import Collection, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Type, TypeVar, Union

import torch
import torch.distributed as dist
from fbgemm_gpu.split_embedding_configs import EmbOptimType
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    SparseType,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torch import nn
from torch.autograd.profiler import record_function
from torch.distributed import _remote_device
from torch.distributed.utils import (
    _sync_module_states,
    _verify_param_shape_across_processes,
)
from torchrec import optim as trec_optim
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    KeyedJaggedTensor,
)
from torchrec.distributed.fused_params import (
    FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD,
    FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER,
)
from torchrec.distributed.types import (
    DataType,
    EmbeddingEvent,
    ParameterSharding,
    ShardedModule,
    ShardedTensorMetadata,
    ShardingBucketMetadata,
    ShardingType,
    ShardMetadata,
)
from torchrec.modules.embedding_configs import data_type_to_sparse_type
from torchrec.modules.feature_processor_ import FeatureProcessorsCollection
from torchrec.types import CopyMixIn

logger: logging.Logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_MAX_WEIGHT_CHUNKS: int = 16
_DDP_BROADCAST_BUCKET_SIZE: int = 250 * 1024 * 1024
_TWRW_MULTI_GROUP_JK: str = "pytorch/torchrec:enable_twrw_multi_group"
_PLANNER_PER_SHARD_INPUT_DIST_ESTIMATE_JK: str = (
    "pytorch/torchrec:enable_planner_per_shard_input_dist_estimate"
)
_GRID_SHARD_PLAN_ROW_ROUTING_JK: str = (
    "pytorch/torchrec:enable_grid_shard_plan_row_routing"
)


def init_data_parallel_state(
    module: nn.Module,
    process_group: dist.ProcessGroup | None,
    *,
    params_to_ignore: Collection[str] = (),
    broadcast_buffers: bool = True,
) -> None:
    """Mirror DistributedDataParallel.__init__ startup sync without a reducer."""
    if process_group is None:
        return
    parameters: list[torch.Tensor] = [
        param
        for name, param in module.named_parameters()
        if name not in params_to_ignore
    ]
    if parameters:
        _verify_param_shape_across_processes(process_group, parameters)
    _sync_module_states(
        module,
        process_group=process_group,
        broadcast_bucket_size=_DDP_BROADCAST_BUCKET_SIZE,
        src=0,
        params_and_buffers_to_ignore=params_to_ignore,
        broadcast_buffers=broadcast_buffers,
    )


_ZERO_WEIGHT_NO_UPDATE: ContextVar[bool] = ContextVar(
    "torchrec_zero_weight_no_update", default=False
)


@contextmanager
def zero_weight_no_update() -> Iterator[None]:
    """Within this scope, a sequence EmbeddingCollection lookup whose KJT carries
    weights looks up weight-0 positions without autograd, so a row read only at
    weight 0 gets no optimizer step. Index dedup sums each row's weights, so the
    weights must be non-negative. The split happens in the lookup's forward, so
    the scope need not cover backward."""
    token = _ZERO_WEIGHT_NO_UPDATE.set(True)
    try:
        yield
    finally:
        _ZERO_WEIGHT_NO_UPDATE.reset(token)


def zero_weight_skips_update() -> bool:
    return _ZERO_WEIGHT_NO_UPDATE.get()


def is_twrw_multi_group_enabled() -> bool:
    return torch._utils_internal.justknobs_check(_TWRW_MULTI_GROUP_JK)


def is_planner_per_shard_input_dist_estimate_enabled() -> bool:
    return torch._utils_internal.justknobs_check(
        _PLANNER_PER_SHARD_INPUT_DIST_ESTIMATE_JK
    )


def is_grid_shard_plan_row_routing_enabled() -> bool:
    return torch._utils_internal.justknobs_check(_GRID_SHARD_PLAN_ROW_ROUTING_JK)


@dataclass(frozen=True)
class _WeightChunk:
    elements: int
    isolated_table_index: int | None


def _pack_complete_tables(
    table_element_sizes: Sequence[int],
    weight_element_size: int,
    tbe_chunk_size_limit: int,
    force_two_chunks: bool,
) -> list[_WeightChunk]:
    chunks = []
    current_chunk_size = 0
    for table_index, table_element_size in enumerate(table_element_sizes):
        is_final_table = table_index == len(table_element_sizes) - 1
        exceeds_limit = (
            current_chunk_size + table_element_size
        ) * weight_element_size > tbe_chunk_size_limit
        needs_second_chunk = force_two_chunks and is_final_table and not chunks
        if current_chunk_size > 0 and (exceeds_limit or needs_second_chunk):
            chunks.append(_WeightChunk(current_chunk_size, None))
            current_chunk_size = 0
        current_chunk_size += table_element_size

    if current_chunk_size > 0:
        chunks.append(_WeightChunk(current_chunk_size, None))
    return chunks


def _split_oversized_table(
    table_index: int,
    rows: int,
    dim: int,
    weight_element_size: int,
    tbe_chunk_size_limit: int,
) -> tuple[list[_WeightChunk], int, bool]:
    row_nbytes = dim * weight_element_size
    rows_per_chunk = max(tbe_chunk_size_limit // row_nbytes, 1)
    required_chunks = (rows + rows_per_chunk - 1) // rows_per_chunk
    actual_chunks = min(required_chunks, _MAX_WEIGHT_CHUNKS)

    if actual_chunks == required_chunks:
        chunk_rows = [
            min(rows_per_chunk, rows - row_start)
            for row_start in range(0, rows, rows_per_chunk)
        ]
    else:
        rows_per_balanced_chunk, larger_chunk_count = divmod(rows, actual_chunks)
        chunk_rows = [
            rows_per_balanced_chunk + (chunk_index < larger_chunk_count)
            for chunk_index in range(actual_chunks)
        ]

    return (
        [
            _WeightChunk(rows_in_chunk * dim, table_index)
            for rows_in_chunk in chunk_rows
        ],
        required_chunks,
        row_nbytes > tbe_chunk_size_limit,
    )


def _initial_weight_chunks(
    embedding_specs: Sequence[tuple[int, int]],
    weight_element_size: int,
    tbe_chunk_size_limit: int,
) -> tuple[list[_WeightChunk], int, int, int]:
    chunks: list[_WeightChunk] = []
    pending_complete_tables: list[int] = []
    required_chunk_count = 0
    oversized_row_count = 0
    largest_oversized_row_nbytes = 0

    for table_index, (rows, dim) in enumerate(embedding_specs):
        if rows <= 0 or dim <= 0:
            raise ValueError(
                "Chunked Triton TBE requires positive local table dimensions"
            )
        table_element_size = rows * dim
        if table_element_size * weight_element_size <= tbe_chunk_size_limit:
            pending_complete_tables.append(table_element_size)
            continue

        complete_table_chunks = _pack_complete_tables(
            pending_complete_tables,
            weight_element_size,
            tbe_chunk_size_limit,
            force_two_chunks=False,
        )
        chunks.extend(complete_table_chunks)
        required_chunk_count += len(complete_table_chunks)
        pending_complete_tables = []

        table_chunks, table_required_chunks, oversized_row = _split_oversized_table(
            table_index,
            rows,
            dim,
            weight_element_size,
            tbe_chunk_size_limit,
        )
        chunks.extend(table_chunks)
        required_chunk_count += table_required_chunks
        if oversized_row:
            oversized_row_count += 1
            largest_oversized_row_nbytes = max(
                largest_oversized_row_nbytes,
                dim * weight_element_size,
            )

    complete_table_chunks = _pack_complete_tables(
        pending_complete_tables,
        weight_element_size,
        tbe_chunk_size_limit,
        force_two_chunks=not chunks and len(pending_complete_tables) > 1,
    )
    chunks.extend(complete_table_chunks)
    required_chunk_count += len(complete_table_chunks)
    return (
        chunks,
        required_chunk_count,
        oversized_row_count,
        largest_oversized_row_nbytes,
    )


def _cap_weight_chunks(chunks: list[_WeightChunk]) -> list[_WeightChunk]:
    while len(chunks) > _MAX_WEIGHT_CHUNKS:
        merge_index = None
        merged_size = None
        for chunk_index, (left, right) in enumerate(zip(chunks, chunks[1:])):
            compatible = (
                left.isolated_table_index is None and right.isolated_table_index is None
            ) or (
                left.isolated_table_index is not None
                and left.isolated_table_index == right.isolated_table_index
            )
            candidate_size = left.elements + right.elements
            if compatible and (merged_size is None or candidate_size < merged_size):
                merge_index = chunk_index
                merged_size = candidate_size

        if merge_index is None:
            raise ValueError(
                "Chunked Triton TBE cannot satisfy the 16-chunk maximum without "
                "placing a split-table fragment in a chunk with another table"
            )
        left = chunks[merge_index]
        right = chunks[merge_index + 1]
        chunks[merge_index : merge_index + 2] = [
            _WeightChunk(
                left.elements + right.elements,
                left.isolated_table_index,
            )
        ]
    return chunks


def _log_partition_warnings(
    table_count: int,
    required_chunk_count: int,
    oversized_row_count: int,
    largest_oversized_row_nbytes: int,
    weight_chunk_sizes: Sequence[int],
    weight_element_size: int,
    tbe_chunk_size_limit: int,
) -> None:
    if table_count == 1 and len(weight_chunk_sizes) == 1:
        logger.warning(
            "ChunkedShardedTritonBatchedFusedEmbeddingBag has one local table "
            "that cannot be row-split into the minimum 2 weight chunks; "
            "proceeding with 1 chunk"
        )
    if oversized_row_count > 0:
        logger.warning(
            "ChunkedShardedTritonBatchedFusedEmbeddingBag has %d local table(s) "
            "whose row size exceeds tbe_chunk_size_limit=%d bytes; the largest "
            "row is %d bytes. Row-aligned chunks will exceed the limit",
            oversized_row_count,
            tbe_chunk_size_limit,
            largest_oversized_row_nbytes,
        )
    if required_chunk_count > _MAX_WEIGHT_CHUNKS:
        logger.warning(
            "ChunkedShardedTritonBatchedFusedEmbeddingBag requires %d isolated "
            "table-fragment or complete-table chunks to honor "
            "tbe_chunk_size_limit=%d bytes, exceeding the maximum supported 16; "
            "proceeding with 16 chunks whose largest size is %d bytes",
            required_chunk_count,
            tbe_chunk_size_limit,
            max(weight_chunk_sizes) * weight_element_size,
        )


def infer_weight_chunk_sizes(
    embedding_specs: Sequence[tuple[int, int]],
    weights_precision: SparseType,
    tbe_chunk_size_limit: int,
) -> tuple[int, ...]:
    """Partition weights without mixing split-table fragments with other tables."""
    if not embedding_specs:
        raise ValueError("Chunked Triton TBE requires at least one local table")
    if tbe_chunk_size_limit <= 0:
        raise ValueError("tbe_chunk_size_limit must be positive")

    weight_element_size = weights_precision.bit_rate() // 8
    if weight_element_size <= 0:
        raise ValueError(
            f"Unsupported sub-byte weight precision {weights_precision} for chunking"
        )

    chunks, required_chunk_count, oversized_row_count, largest_row_nbytes = (
        _initial_weight_chunks(
            embedding_specs,
            weight_element_size,
            tbe_chunk_size_limit,
        )
    )
    chunks = _cap_weight_chunks(chunks)
    weight_chunk_sizes = tuple(chunk.elements for chunk in chunks)
    _log_partition_warnings(
        len(embedding_specs),
        required_chunk_count,
        oversized_row_count,
        largest_row_nbytes,
        weight_chunk_sizes,
        weight_element_size,
        tbe_chunk_size_limit,
    )
    return weight_chunk_sizes


"""
torch.package safe functions from pyre_extensions. However, pyre_extensions is
not safe to use in code that will be torch.packaged, as it requires sys for
version checks
"""


def get_device_type() -> str:
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.mtia.is_available():
        device_type = "mtia"
    elif hasattr(torch, "tpu") and torch.accelerator.current_accelerator(
        check_available=True
    ) == torch.device("tpu"):
        device_type = "tpu"
    else:
        device_type = "cpu"
    return device_type


def get_class_name(obj: object) -> str:
    if obj is None:
        return "None"
    return obj.__class__.__name__


def assert_instance(obj: object, t: Type[_T]) -> _T:
    assert isinstance(obj, t), f"Got {get_class_name(obj)}"
    return obj


def none_throws(optional: Optional[_T], message: str = "Unexpected `None`") -> _T:
    """Convert an optional to its value. Raises an `AssertionError` if the
    value is `None`"""
    if optional is None:
        raise AssertionError(message)
    return optional


def append_prefix(prefix: str, name: str) -> str:
    """
    Appends provided prefix to provided name.
    """

    if prefix != "" and name != "":
        return prefix + "." + name
    else:
        return prefix + name


def filter_state_dict(
    state_dict: "OrderedDict[str, torch.Tensor]", name: str
) -> "OrderedDict[str, torch.Tensor]":
    """
    Filters state dict for keys that start with provided name.
    Strips provided name from beginning of key in the resulting state dict.

    Args:
        state_dict (OrderedDict[str, torch.Tensor]): input state dict to filter.
        name (str): name to filter from state dict keys.

    Returns:
        OrderedDict[str, torch.Tensor]: filtered state dict.
    """

    filtered_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith(name + "."):
            # + 1 to length is to remove the '.' after the key
            filtered_state_dict[key[len(name) + 1 :]] = value
    return filtered_state_dict


def add_prefix_to_state_dict(state_dict: Dict[str, Any], prefix: str) -> None:
    """
    Adds prefix to all keys in state dict, in place.

    Args:
        state_dict (Dict[str, Any]): input state dict to update.
        prefix (str): name to filter from state dict keys.

    Returns:
        None.
    """
    keys = sorted(state_dict.keys())
    for key in keys:
        state_dict[prefix + key] = state_dict.pop(key)

    if "_metadata" in state_dict:
        metadata = state_dict["_metadata"]
        for key in list(metadata.keys()):
            if len(key) == 0:
                continue
            metadata[prefix + key] = metadata.pop(key)


def _get_unsharded_module_names_helper(
    model: torch.nn.Module,
    path: str,
    unsharded_module_names: Set[str],
) -> bool:
    sharded_children = set()
    for name, child in model.named_children():
        curr_path = path + name
        if isinstance(child, ShardedModule):
            sharded_children.add(name)
        else:
            child_sharded = _get_unsharded_module_names_helper(
                child,
                curr_path + ".",
                unsharded_module_names,
            )
            if child_sharded:
                sharded_children.add(name)

    if len(sharded_children) > 0:
        for name, _ in model.named_children():
            if name not in sharded_children:
                unsharded_module_names.add(path + name)

    return len(sharded_children) > 0


def get_unsharded_module_names(model: torch.nn.Module) -> List[str]:
    """
    Retrieves names of top level modules that do not contain any sharded sub-modules.

    Args:
        model (torch.nn.Module): model to retrieve unsharded module names from.

    Returns:
        List[str]: list of names of modules that don't have sharded sub-modules.
    """

    unsharded_module_names: Set[str] = set()
    _get_unsharded_module_names_helper(
        model,
        "",
        unsharded_module_names,
    )
    return list(unsharded_module_names)


class sharded_model_copy:
    """
    Allows copying of DistributedModelParallel module to a target device.

    Example::

        # Copying model to CPU.

        m = DistributedModelParallel(m)
        with sharded_model_copy("cpu"):
            m_cpu = copy.deepcopy(m)
    """

    def __init__(self, device: Optional[Union[str, int, torch.device]]) -> None:
        self.device = device

    def __enter__(self) -> None:
        self.t_copy_save_ = torch.Tensor.__deepcopy__
        self.p_copy_save_ = torch.nn.Parameter.__deepcopy__

        device = self.device

        def _tensor_copy(tensor, memo):
            if tensor.device != device:
                return tensor.detach().to(device)
            else:
                return tensor.detach().clone()

        def _no_copy(obj, memo):
            return obj

        _copy_or_not = _tensor_copy if self.device is not None else _no_copy

        def _param_copy(param, memo):
            return torch.nn.Parameter(
                _copy_or_not(param, memo), requires_grad=param.requires_grad
            )

        # pyrefly: ignore[bad-assignment]
        torch.Tensor.__deepcopy__ = _copy_or_not
        # pyrefly: ignore[bad-assignment]
        torch.nn.Parameter.__deepcopy__ = _param_copy
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.ProcessGroupNCCL.__deepcopy__ = _no_copy
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.ProcessGroupGloo.__deepcopy__ = _no_copy
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.Work.__deepcopy__ = _no_copy
        torch.cuda.streams.Stream.__deepcopy__ = _no_copy

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        torch.Tensor.__deepcopy__ = self.t_copy_save_
        torch.nn.Parameter.__deepcopy__ = self.p_copy_save_
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.ProcessGroupNCCL.__deepcopy__ = None
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.ProcessGroupGloo.__deepcopy__ = None
        # pyrefly: ignore[implicit-import]
        torch._C._distributed_c10d.Work.__deepcopy__ = None
        torch.cuda.streams.Stream.__deepcopy__ = None


def copy_to_device(
    module: nn.Module,
    current_device: torch.device,
    to_device: torch.device,
) -> nn.Module:

    with sharded_model_copy(device=None):
        copy_module = copy.deepcopy(module)

    # Copy only weights with matching device.
    def _copy_if_device_match(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device == current_device:
            return tensor.to(to_device)
        return tensor

    # if this is a sharded module, customize the copy
    if isinstance(copy_module, CopyMixIn):
        return copy_module.copy(to_device)
    copied_param = {
        name: torch.nn.Parameter(
            _copy_if_device_match(param.data), requires_grad=param.requires_grad
        )
        for name, param in copy_module.named_parameters(recurse=False)
    }
    copied_buffer = {
        name: _copy_if_device_match(buffer)
        for name, buffer in copy_module.named_buffers(recurse=False)
    }
    for name, param in copied_param.items():
        m = copy_module
        if "." in name:
            continue
        m.register_parameter(name, param)
    for name, buffer in copied_buffer.items():
        m = copy_module
        if "." in name:
            continue
        m.register_buffer(name, buffer)
    for child_name, child in copy_module.named_children():
        if not any([isinstance(submodule, CopyMixIn) for submodule in child.modules()]):
            child_copy = child._apply(_copy_if_device_match)
        else:
            child_copy = copy_to_device(child, current_device, to_device)
        copy_module.register_module(child_name, child_copy)
    return copy_module


class CopyableMixin(nn.Module):
    """
    Allows copying of module to a target device.

    Example::

        class MyModule(CopyableMixin):
            ...

    Args:
        device : torch.device to copy to

    Returns
        nn.Module on new device
    """

    def copy(
        self,
        device: torch.device,
    ) -> nn.Module:
        return copy_to_device(
            self,
            current_device=torch.device("cpu"),
            to_device=device,
        )


# Canonical mapping from torchrec optimizer classes to EmbOptimType.
_OPTIMIZER_CLASS_TO_EMB_OPT_TYPE: Dict[Type[torch.optim.Optimizer], EmbOptimType] = {
    # torch optimizers
    torch.optim.SGD: EmbOptimType.EXACT_SGD,
    torch.optim.Adagrad: EmbOptimType.EXACT_ADAGRAD,
    torch.optim.Adam: EmbOptimType.ADAM,
    # torchrec wrappers over these optims.
    # they accept an **unused kwargs portion, that let us set FBGEMM specific args such as
    # max gradient, etc
    trec_optim.SGD: EmbOptimType.EXACT_SGD,
    trec_optim.LarsSGD: EmbOptimType.LARS_SGD,
    trec_optim.LAMB: EmbOptimType.LAMB,
    trec_optim.PartialRowWiseLAMB: EmbOptimType.PARTIAL_ROWWISE_LAMB,
    trec_optim.Adam: EmbOptimType.ADAM,
    trec_optim.PartialRowWiseAdam: EmbOptimType.PARTIAL_ROWWISE_ADAM,
    trec_optim.Adagrad: EmbOptimType.EXACT_ADAGRAD,
    trec_optim.RowWiseAdagrad: EmbOptimType.EXACT_ROWWISE_ADAGRAD,
}

# Inverse mapping from EmbOptimType to optimizer class.
# When multiple optimizer classes map to the same EmbOptimType, we prefer torchrec wrappers.
_EMB_OPT_TYPE_TO_OPTIMIZER_CLASS: Dict[EmbOptimType, Type[torch.optim.Optimizer]] = {
    EmbOptimType.EXACT_SGD: trec_optim.SGD,
    EmbOptimType.EXACT_ADAGRAD: trec_optim.Adagrad,
    EmbOptimType.ADAM: trec_optim.Adam,
    EmbOptimType.LARS_SGD: trec_optim.LarsSGD,
    EmbOptimType.LAMB: trec_optim.LAMB,
    EmbOptimType.PARTIAL_ROWWISE_LAMB: trec_optim.PartialRowWiseLAMB,
    EmbOptimType.PARTIAL_ROWWISE_ADAM: trec_optim.PartialRowWiseAdam,
    EmbOptimType.EXACT_ROWWISE_ADAGRAD: trec_optim.RowWiseAdagrad,
}


def optimizer_type_to_emb_opt_type(
    optimizer_class: Type[torch.optim.Optimizer],
) -> Optional[EmbOptimType]:
    """
    Convert a torch.optim.Optimizer class to its corresponding EmbOptimType.

    Args:
        optimizer_class: The optimizer class to convert.

    Returns:
        The corresponding EmbOptimType.

    Raises:
        ValueError: If the optimizer class is not in the mapping.
    """
    # TODO add more optimizers to be in parity with ones provided by FBGEMM
    # TODO kwargs accepted by fbgemm and and canonical optimizers are different
    # may need to add special handling for them
    if optimizer_class not in _OPTIMIZER_CLASS_TO_EMB_OPT_TYPE:
        raise ValueError(f"Cannot cast {optimizer_class} to an EmbOptimType")
    return _OPTIMIZER_CLASS_TO_EMB_OPT_TYPE[optimizer_class]


def emb_opt_type_to_optimizer_class(
    emb_opt_type: Optional[EmbOptimType],
) -> Optional[Type[torch.optim.Optimizer]]:
    """
    Convert EmbOptimType to torch.optim.Optimizer class for optimizer storage calculation.

    This is the inverse of optimizer_type_to_emb_opt_type. When multiple optimizer classes
    map to the same EmbOptimType, this function returns the torchrec wrapper class.

    Args:
        emb_opt_type: The EmbOptimType to convert, or None.

    Returns:
        The corresponding optimizer class, or None if emb_opt_type is None or not found.
    """
    if emb_opt_type is None:
        return None
    return _EMB_OPT_TYPE_TO_OPTIMIZER_CLASS.get(emb_opt_type)


def merge_fused_params(
    fused_params: Optional[Dict[str, Any]] = None,
    param_fused_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Configure the fused_params including cache_precision if the value is not preset.

    Values set in table_level_fused_params take precidence over the global fused_params

    Args:
        fused_params (Optional[Dict[str, Any]]): the original fused_params
        grouped_fused_params

    Returns:
        [Dict[str, Any]]: a non-null configured fused_params dictionary to be
        used to configure the embedding lookup kernel
    """

    if fused_params is None:
        fused_params = {}
    if param_fused_params is None:
        param_fused_params = {}
    if "lr" in param_fused_params:
        param_fused_params["learning_rate"] = param_fused_params.pop("lr")

    _fused_params = copy.deepcopy(fused_params)
    _fused_params.update(param_fused_params)
    return _fused_params


def add_params_from_parameter_sharding(
    fused_params: Optional[Dict[str, Any]],
    parameter_sharding: ParameterSharding,
) -> Dict[str, Any]:
    """
    Extract params from parameter sharding and then add them to fused_params.

    Params from parameter sharding will override the ones in fused_params if they
    exist already.

    Args:
        fused_params (Optional[Dict[str, Any]]): the existing fused_params
        parameter_sharding (ParameterSharding): the parameter sharding to use

    Returns:
        [Dict[str, Any]]: the fused_params dictionary with params from parameter
        sharding added.

    """
    if fused_params is None:
        fused_params = {}

    if parameter_sharding.compute_kernel not in {
        EmbeddingComputeKernel.FUSED.value,
        EmbeddingComputeKernel.FUSED_TRITON.value,
    }:
        fused_params.pop(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER, None)

    if parameter_sharding.compute_kernel not in {
        EmbeddingComputeKernel.FUSED_TRITON.value,
        EmbeddingComputeKernel.TRITON_UVM.value,
    }:
        fused_params.pop("fused_bounds_check", None)
        fused_params.pop("enable_triton_tbe_optimizations", None)
        fused_params.pop("cute_kernels", None)
        fused_params.pop("tbe_chunk_size_limit", None)

    if parameter_sharding.sharding_type != ShardingType.DATA_PARALLEL.value:
        fused_params.pop(FUSED_PARAM_DP_TABLES_USE_ROWWISE_ADAGRAD, None)

    # update fused_params using params from parameter_sharding
    # this will take precidence over the fused_params provided from sharders
    if parameter_sharding.cache_params is not None:
        cache_params = parameter_sharding.cache_params
        if cache_params.algorithm is not None:
            fused_params["cache_algorithm"] = cache_params.algorithm
        if cache_params.load_factor is not None:
            fused_params["cache_load_factor"] = cache_params.load_factor
        if cache_params.reserved_memory is not None:
            fused_params["cache_reserved_memory"] = cache_params.reserved_memory
        if cache_params.precision is not None:
            fused_params["cache_precision"] = cache_params.precision
        if cache_params.prefetch_pipeline is not None:
            fused_params["prefetch_pipeline"] = cache_params.prefetch_pipeline
        if cache_params.multipass_prefetch_config is not None:
            fused_params["multipass_prefetch_config"] = (
                cache_params.multipass_prefetch_config
            )

    if parameter_sharding.enforce_hbm is not None:
        fused_params["enforce_hbm"] = parameter_sharding.enforce_hbm

    if parameter_sharding.stochastic_rounding is not None:
        fused_params["stochastic_rounding"] = parameter_sharding.stochastic_rounding

    if parameter_sharding.bounds_check_mode is not None:
        fused_params["bounds_check_mode"] = parameter_sharding.bounds_check_mode

    if parameter_sharding.output_dtype is not None:
        fused_params["output_dtype"] = parameter_sharding.output_dtype

    if (
        parameter_sharding.compute_kernel
        in {
            EmbeddingComputeKernel.FUSED_TRITON.value,
            EmbeddingComputeKernel.TRITON_UVM.value,
        }
        and parameter_sharding.bag_size_hints is not None
    ):
        fused_params["bag_size_hints"] = parameter_sharding.bag_size_hints

    if (
        parameter_sharding.compute_kernel
        in {
            EmbeddingComputeKernel.KEY_VALUE.value,
            EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
            EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
            EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
        }
        and parameter_sharding.key_value_params is not None
    ):
        kv_params = parameter_sharding.key_value_params
        key_value_params_dict: Dict[str, Any] = asdict(kv_params)
        key_value_params_dict = {
            k: v for k, v in key_value_params_dict.items() if v is not None
        }
        if kv_params.stats_reporter_config:
            key_value_params_dict["stats_reporter_config"] = (
                kv_params.stats_reporter_config
            )
        fused_params.update(key_value_params_dict)

    # print warning if sharding_type is data_parallel or kernel is dense
    if parameter_sharding.sharding_type == ShardingType.DATA_PARALLEL.value:
        logger.warning(
            f"Sharding Type is {parameter_sharding.sharding_type}, "
            "caching params will be ignored"
        )
    elif parameter_sharding.compute_kernel == EmbeddingComputeKernel.DENSE.value:
        logger.warning(
            f"Compute Kernel is {parameter_sharding.compute_kernel}, "
            "caching params will be ignored"
        )

    # calling `get_additional_fused_params` for customized kernel
    # it will be updated to the `fused_params` dict
    if hasattr(
        parameter_sharding, "get_additional_fused_params"
    ) and parameter_sharding.compute_kernel in {
        EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
    }:
        # type: ignore[attr-defined]
        fused_params.update(parameter_sharding.get_additional_fused_params())

    return fused_params


def convert_to_fbgemm_types(fused_params: Dict[str, Any]) -> Dict[str, Any]:
    if "cache_precision" in fused_params:
        if isinstance(fused_params["cache_precision"], DataType):
            fused_params["cache_precision"] = data_type_to_sparse_type(
                fused_params["cache_precision"]
            )

    if "weights_precision" in fused_params:
        if isinstance(fused_params["weights_precision"], DataType):
            fused_params["weights_precision"] = data_type_to_sparse_type(
                fused_params["weights_precision"]
            )

    if "output_dtype" in fused_params:
        if isinstance(fused_params["output_dtype"], DataType):
            fused_params["output_dtype"] = data_type_to_sparse_type(
                fused_params["output_dtype"]
            )

    return fused_params


def init_parameters(module: nn.Module, device: torch.device) -> None:
    with torch.no_grad():
        has_meta_param = any(t.is_meta for t in module.parameters())
        not_on_target_device = any(t.device != device for t in module.parameters())
        if not_on_target_device:
            module.to_empty(device=device) if has_meta_param else module.to(device)

            def maybe_reset_parameters(m: nn.Module) -> None:
                if hasattr(m, "reset_parameters"):
                    # pyrefly: ignore[not-callable]
                    m.reset_parameters()

            module.apply(maybe_reset_parameters)


def maybe_annotate_embedding_event(
    event: EmbeddingEvent,
    module_fqn: Optional[str],
    sharding_type: Optional[str],
    #  received 1.
) -> AbstractContextManager[None]:
    if module_fqn and sharding_type:
        annotation = f"[{event.value}]_[{module_fqn}]_[{sharding_type}]"
        return record_function(annotation)
    else:
        return nullcontext()


class ForkedPdb(pdb.Pdb):
    """A Pdb subclass that may be used from a forked multiprocessing child.
    Useful in debugging multiprocessed code

    Example::

        from torchrec.multiprocessing_utils import ForkedPdb

        if dist.get_rank() == 0:
            ForkedPdb().set_trace()
        dist.barrier()
    """

    def interaction(self, *args, **kwargs) -> None:
        _stdin = sys.stdin
        try:
            sys.stdin = open("/dev/stdin")  # noqa
            pdb.Pdb.interaction(self, *args, **kwargs)
        finally:
            sys.stdin = _stdin


def create_global_tensor_shape_stride_from_metadata(
    parameter_sharding: ParameterSharding, devices_per_node: Optional[int] = None
) -> Tuple[torch.Size, Tuple[int, int]]:
    """
    Create a global tensor shape and stride from shard metadata.

    Returns:
        torch.Size: global tensor shape.
        tuple: global tensor stride.
    """
    size = None
    if parameter_sharding.sharding_type == ShardingType.COLUMN_WISE.value:
        # pyrefly: ignore[missing-attribute]
        row_dim = parameter_sharding.sharding_spec.shards[0].shard_sizes[0]
        col_dim = 0
        # pyrefly: ignore[missing-attribute]
        for shard in parameter_sharding.sharding_spec.shards:
            col_dim += shard.shard_sizes[1]
        size = torch.Size([row_dim, col_dim])
    elif (
        parameter_sharding.sharding_type == ShardingType.ROW_WISE.value
        or parameter_sharding.sharding_type == ShardingType.TABLE_ROW_WISE.value
    ):
        row_dim = 0
        # pyrefly: ignore[missing-attribute]
        col_dim = parameter_sharding.sharding_spec.shards[0].shard_sizes[1]
        # pyrefly: ignore[missing-attribute]
        for shard in parameter_sharding.sharding_spec.shards:
            row_dim += shard.shard_sizes[0]
        size = torch.Size([row_dim, col_dim])
    elif parameter_sharding.sharding_type == ShardingType.TABLE_WISE.value:
        # pyrefly: ignore[missing-attribute]
        size = torch.Size(parameter_sharding.sharding_spec.shards[0].shard_sizes)
    elif parameter_sharding.sharding_type == ShardingType.GRID_SHARD.value:
        # we need node group size to appropriately calculate global shape from shard
        assert devices_per_node is not None
        row_dim, col_dim = 0, 0
        # pyrefly: ignore[missing-attribute]
        num_cw_shards = len(parameter_sharding.sharding_spec.shards) // devices_per_node
        for _ in range(num_cw_shards):
            # pyrefly: ignore[missing-attribute]
            col_dim += parameter_sharding.sharding_spec.shards[0].shard_sizes[1]
        for _ in range(devices_per_node):
            # pyrefly: ignore[missing-attribute]
            row_dim += parameter_sharding.sharding_spec.shards[0].shard_sizes[0]
        size = torch.Size([row_dim, col_dim])
    # pyrefly: ignore[bad-return]
    return size, (size[1], 1) if size else (torch.Size([0, 0]), (0, 1))


def get_bucket_metadata_from_shard_metadata(
    shards: List[ShardMetadata],
    num_buckets: int,
) -> ShardingBucketMetadata:
    """
    Calculate the bucket metadata from shard metadata.

    This function assumes the table is to be row-wise sharded in equal sized buckets across bucket boundaries.
    It computes the number of buckets per shard and the bucket size.

    Args:
        shards (List[ShardMetadata]): Shard metadata for all shards of a table.
        num_buckets (int): The number of buckets to divide the table into.

    Returns:
        ShardingBucketMetadata: An object containing the number of buckets per shard and the bucket size.
    """
    assert len(shards) > 0, "Shards cannot be empty"
    table_size = shards[-1].shard_offsets[0] + shards[-1].shard_sizes[0]
    assert (
        table_size % num_buckets == 0
    ), f"Table size '{table_size}' must be divisible by num_buckets '{num_buckets}'"
    bucket_size = table_size // num_buckets
    bucket_metadata: ShardingBucketMetadata = ShardingBucketMetadata(
        num_buckets_per_shard=[], bucket_offsets_per_shard=[], bucket_size=bucket_size
    )
    current_bucket_offset = 0
    for shard in shards:
        assert (
            len(shard.shard_offsets) == 1 or shard.shard_offsets[1] == 0
        ), f"Shard shard_offsets[1] '{shard.shard_offsets[1]}' is not 0. Table should be only row-wise sharded for bucketization"
        assert (
            shard.shard_sizes[0] % bucket_size == 0
        ), f"Shard size[0] '{shard.shard_sizes[0]}' is not divisible by bucket size '{bucket_size}'"
        num_buckets_in_shard = shard.shard_sizes[0] // bucket_size
        bucket_metadata.num_buckets_per_shard.append(num_buckets_in_shard)
        bucket_metadata.bucket_offsets_per_shard.append(current_bucket_offset)
        current_bucket_offset += num_buckets_in_shard

    return bucket_metadata


def _group_sharded_modules(
    module: nn.Module,
) -> List[torch.nn.Module]:
    # Post init DMP, save the embedding kernels
    sharded_modules: List[torch.nn.Module] = []

    def _find_sharded_modules(
        module: torch.nn.Module,
    ) -> None:
        if isinstance(module, SplitTableBatchedEmbeddingBagsCodegen):
            sharded_modules.append(module)
        if hasattr(module, "_lookups"):
            #  not a function.
            # pyrefly: ignore[not-iterable]
            for lookup in module._lookups:
                _find_sharded_modules(lookup)
            return
        for _, child in module.named_children():
            _find_sharded_modules(child)

    _find_sharded_modules(module)
    return sharded_modules


def _placement_on_device(
    placement: _remote_device, device: torch.device
) -> _remote_device:
    """For a `placement`, change its device to `device`, preserving its rank."""
    rank = placement.rank()
    return _remote_device(str(device) if rank is None else f"rank:{rank}/{device}")


def align_shard_metadata_to_device(
    local_metadata: ShardMetadata,
    device: torch.device,
) -> ShardMetadata:
    """Make one shard's metadata match the tensor's actual device.

    For example::

        rank:3/cuda:1  ->  rank:3/cpu

    It:

    - preserves the owning rank, shard offsets, and shard sizes;
    - returns the original object if the device already matches;
    - otherwise returns a deep-copied `ShardMetadata` with the placement
      changed. The input is never mutated -- the same object is shared with the
      table config and the fused optimizer, and the sharding plan's metadata is
      reachable from it by reference.

    This is needed because `weight_init_on_cpu` creates the tensor on CPU while
    the plan still says CUDA, and `ShardedTensor` validates that the tensor and
    its local metadata agree.

    Callers must gate this on `weight_init_on_cpu`. Applied unconditionally it
    would paper over a genuine device mismatch in some other kernel, which is
    exactly the bug `ShardedTensor`'s assertion exists to catch.
    """
    placement = local_metadata.placement
    if placement is None or placement.device() == device:
        return local_metadata
    aligned = copy.deepcopy(local_metadata)
    # pyrefly: ignore[bad-assignment]
    aligned.placement = _placement_on_device(placement, device)
    return aligned


def align_shards_metadata_to_device(
    sharded_tensor_metadata: ShardedTensorMetadata,
    device: torch.device,
) -> None:
    """Point every shard placement in `sharded_tensor_metadata` at `device`.

    Check align_shard_metadata_to_device for more details
    """
    sharded_tensor_metadata.shards_metadata = [
        align_shard_metadata_to_device(shard_metadata, device)
        for shard_metadata in sharded_tensor_metadata.shards_metadata
    ]


def move_dense_to_device(module: nn.Module, device: torch.device) -> None:
    """Move everything except `ShardedModule` subtrees onto `device`.

    For use by `DataParallelWrapper` implementations under `weight_init_on_cpu`,
    where the usual unconditional `module.to(device)` would be wrong: the sharded
    embeddings' TBE weights are deliberately off the accelerator, and dragging
    them back here would undo the saving before quantization gets a chance to
    cast them straight onto it. Everything torchrec does not consider sharded --
    arch MLPs, norms, their buffers -- still moves.
    """
    if isinstance(module, ShardedModule):
        return
    for child in module.children():
        move_dense_to_device(child, device)
    # recurse=False: children are handled above, so the ShardedModule skip is
    # honored at every level rather than only at the root.
    module._apply(lambda t: t.to(device), recurse=False)


def _convert_weights(
    weights: torch.Tensor,
    converted_dtype: SparseType,
    use_cpu_turnaround_optimization: bool = False,
    target_device: Optional[torch.device] = None,
) -> torch.Tensor:
    torch_dtype = converted_dtype.as_dtype()

    # Only HBM tensors on GPUs benefit from CPU-roundtrip: we can
    # free the HBM allocation before copying quantized data back.
    # UVM tensors cannot be freed (resize_ fails).
    if torch.ops.fbgemm.is_uvm_tensor(weights):
        # free the reference for the UVM tensor
        return weights.to(dtype=torch_dtype)
    if (
        use_cpu_turnaround_optimization
        and weights.device.type == "cuda"
        and weights.numel() > 0
    ):
        device = weights.device
        cpu_weights = weights.cpu()
        weights.untyped_storage().resize_(0)
        new_weights = cpu_weights.to(dtype=torch_dtype).to(device)
        return new_weights

    new_weights = weights.to(
        dtype=torch_dtype,
        device=weights.device if target_device is None else target_device,
    )
    if new_weights is weights:
        # `.to()` is a no-op when dtype and device already match; resizing the
        # storage here would free the tensor we are about to return.
        return new_weights
    weights.untyped_storage().resize_(0)
    return new_weights


def weights_bytes_in_emb_kernel(emb: nn.Module) -> int:
    total_bytes = (
        # pyrefly: ignore[not-callable]
        emb.weights_dev.element_size() * emb.weights_dev.numel()
        # pyrefly: ignore[not-callable]
        + emb.weights_host.element_size() * emb.weights_host.numel()
        # pyrefly: ignore[not-callable]
        + emb.weights_uvm.element_size() * emb.weights_uvm.numel()
    )
    return total_bytes


class EmbeddingQuantizationUtils:
    def __init__(self) -> None:
        self._emb_kernel_to_sparse_dtype: Dict[
            SplitTableBatchedEmbeddingBagsCodegen, SparseType
        ] = {}

    def quantize_embedding_modules(
        self,
        module: nn.Module,
        converted_dtype: DataType,
        use_cpu_turnaround_optimization: bool = False,
        target_device: Optional[torch.device] = None,
    ) -> None:
        sharded_embs = _group_sharded_modules(module)
        sharded_embs.sort(key=weights_bytes_in_emb_kernel)
        logger.info(
            "[TorchRec] Converting embedding modules to converted_dtype=%s "
            "quantization, target_device=%s",
            converted_dtype.value,
            target_device,
        )
        converted_sparse_dtype = data_type_to_sparse_type(converted_dtype)

        for emb_kernel in sharded_embs:
            emb_kernel.weights_dev = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_dev,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
                target_device=target_device,
            )
            emb_kernel.weights_host = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_host,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
            )
            emb_kernel.weights_uvm = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_uvm,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
            )
            # pyrefly: ignore[no-matching-overload]
            self._emb_kernel_to_sparse_dtype.setdefault(
                emb_kernel, emb_kernel.weights_precision
            )

            # pyrefly: ignore[bad-argument-type]
            emb_kernel.weights_precision = converted_sparse_dtype

    def recreate_embedding_modules(
        self,
        module: nn.Module,
        use_cpu_turnaround_optimization: bool = False,
        target_device: Optional[torch.device] = None,
    ) -> None:
        sharded_embs = _group_sharded_modules(module)
        sharded_embs.sort(key=weights_bytes_in_emb_kernel)
        logger.info(
            "[TorchRec] Recreating embedding modules at original precision, "
            "target_device=%s",
            target_device,
        )

        for emb_kernel in sharded_embs:
            # pyrefly: ignore[bad-index]
            converted_sparse_dtype = self._emb_kernel_to_sparse_dtype[emb_kernel]

            emb_kernel.weights_dev = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_dev,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
                target_device=target_device,
            )
            emb_kernel.weights_host = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_host,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
            )
            emb_kernel.weights_uvm = _convert_weights(
                # pyrefly: ignore[bad-argument-type]
                emb_kernel.weights_uvm,
                converted_sparse_dtype,
                use_cpu_turnaround_optimization=use_cpu_turnaround_optimization,
            )
        self._recalculate_torch_state(module)

    def _recalculate_torch_state(self, module: nn.Module) -> None:
        def _recalculate_torch_state_helper(
            module: torch.nn.Module,
        ) -> None:
            if hasattr(module, "_lookups") or hasattr(module, "_lookup"):
                #  not a function.
                # pyrefly: ignore[not-callable]
                module._initialize_torch_state(skip_registering=True)
                return
            for _, child in module.named_children():
                _recalculate_torch_state_helper(child)

        _recalculate_torch_state_helper(module)


def modify_input_for_feature_processor(
    features: KeyedJaggedTensor,
    feature_processors: Union[nn.ModuleDict, FeatureProcessorsCollection],
    is_collection: bool,
) -> None:
    """
    This function applies the feature processor pre input dist. This way we
    can support row wise based sharding mechanisms.

    This is an inplace modifcation of the input KJT.
    """
    with torch.no_grad():
        if features.weights_or_none() is None:
            # force creation of weights, this way the feature jagged tensor weights are tied to the original KJT
            features._weights = torch.zeros_like(features.values(), dtype=torch.float32)

        if is_collection:
            if hasattr(feature_processors, "pre_process_input"):
                # pyrefly: ignore[not-callable]
                feature_processors.pre_process_input(features)
            else:
                logging.info(
                    f"[Feature Processor Pipeline] Skipping pre_process_input for feature processor {feature_processors=}"
                )
        else:
            # per feature process
            for feature in features.keys():
                # pyrefly: ignore[unsupported-operation]
                if feature in feature_processors:
                    # pyrefly: ignore[bad-index]
                    feature_processor = feature_processors[feature]
                    if hasattr(feature_processor, "pre_process_input"):
                        # pyrefly: ignore[not-callable]
                        feature_processor.pre_process_input(features[feature])
                    else:
                        logging.info(
                            f"[Feature Processor Pipeline] Skipping pre_process_input for feature processor {feature_processor=}"
                        )
                else:
                    features[feature].weights().copy_(
                        torch.ones(
                            features[feature].values().shape[0],
                            dtype=torch.float32,
                            device=features[feature].values().device,
                        )
                    )
