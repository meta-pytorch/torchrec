#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
import logging
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field
from functools import partial
from itertools import zip_longest
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)

import torch
from fbgemm_gpu.permute_pooled_embedding_modules import PermutePooledEmbeddings
from tensordict import TensorDict
from torch import distributed as dist, nn, Tensor
from torch.autograd.profiler import record_function
from torch.distributed._shard.sharded_tensor import TensorProperties
from torch.distributed._tensor import DTensor
from torch.nn.modules.module import _IncompatibleKeys
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.comm import get_local_size
from torchrec.distributed.embedding_kernel import _any_weights_off_plan_device
from torchrec.distributed.embedding_lookup import (
    GroupedPooledEmbeddingsLookup,
    PartiallyMaterializedTensor,
)
from torchrec.distributed.embedding_sharding import (
    EmbeddingSharding,
    EmbeddingShardingContext,
    EmbeddingShardingInfo,
    KJTListSplitsAwaitable,
    Multistreamable,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingSharder,
    DPLookupAwaitable,
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    KJTList,
    ShardedEmbeddingModule,
)
from torchrec.distributed.feature_score_utils import (
    create_sharding_type_to_feature_score_mapping,
    may_collect_feature_scores,
)
from torchrec.distributed.fused_params import (
    FUSED_PARAM_CHECKPOINT_LOAD_CONCAT_ON_CPU,
    FUSED_PARAM_IS_SSD_TABLE,
    FUSED_PARAM_SSD_TABLE_LIST,
)
from torchrec.distributed.logging_handlers import EventLoggingHandler, TorchrecComponent
from torchrec.distributed.logging_utils import EventType
from torchrec.distributed.memory_stashing import MemoryStashingManager
from torchrec.distributed.sharding.cw_sharding import (
    build_tpu_permute,
    CwPooledEmbeddingSharding,
)
from torchrec.distributed.sharding.dp_sharding import DpPooledEmbeddingSharding
from torchrec.distributed.sharding.dynamic_sharding import (
    CommP2PMetadata,
    CommStrategy,
    prepare_comm_ops,
    transfer_data,
    update_module_sharding_plan,
    update_state_dictionaries,
)
from torchrec.distributed.sharding.grid_sharding import GridPooledEmbeddingSharding
from torchrec.distributed.sharding.rw_sharding import RwPooledEmbeddingSharding
from torchrec.distributed.sharding.tw_sharding import (
    BaseTwEmbeddingSharding,
    TwPooledEmbeddingSharding,
)
from torchrec.distributed.sharding.twcw_sharding import TwCwPooledEmbeddingSharding
from torchrec.distributed.sharding.twrw_sharding import TwRwPooledEmbeddingSharding
from torchrec.distributed.shards_wrapper import (
    get_combined_local_size,
    LocalShardsWrapper,
    merging_cw_local_shards_by_view,
    view_cw_local_shards,
)
from torchrec.distributed.types import (
    Awaitable,
    EmbeddingEvent,
    EmbeddingModuleShardingPlan,
    EnumerableShardingSpec,
    LazyAwaitable,
    LazyGetItemMixin,
    NullShardedModuleContext,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardedTensor,
    ShardingEnv,
    ShardingEnv2D,
    ShardingType,
    ShardMetadata,
)
from torchrec.distributed.utils import (
    add_params_from_parameter_sharding,
    align_shards_metadata_to_device,
    append_prefix,
    convert_to_fbgemm_types,
    create_global_tensor_shape_stride_from_metadata,
    init_data_parallel_state,
    maybe_annotate_embedding_event,
    merge_fused_params,
    none_throws,
    optimizer_type_to_emb_opt_type,
)
from torchrec.modules.embedding_configs import (
    data_type_to_dtype,
    EmbeddingBagConfig,
    EmbeddingTableConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingBagCollectionInterface,
    get_embedding_names_by_table,
    should_skip_data_parallel_grad_sync,
)
from torchrec.optim.fused import EmptyFusedOptimizer, FusedOptimizerModule
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizer
from torchrec.sparse.jagged_tensor import _to_offsets, KeyedJaggedTensor, KeyedTensor
from torchrec.sparse.jagged_tensor_validator import validate_keyed_jagged_tensor
from torchrec.sparse.tensor_dict import maybe_td_to_kjt

try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu/codegen:index_select_ops")
except OSError:
    pass


logger: logging.Logger = logging.getLogger(__name__)

# Kernels whose tables carry no torch state (state dict / DTensor) in this module.
_NO_TORCH_STATE_COMPUTE_KERNELS: Set[str] = {
    EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value,
    EmbeddingComputeKernel.QUANT_UVM.value,
}


class QuantUvmServingGate:
    """
    Refuses to run a sharded module whose plan holds quant_uvm tables until their
    owner marks them filled.

    A quant_uvm table (the inference TBE in a training plan) has no state dict entry,
    so no checkpoint load fills it, and its rows start as zeros: its owner writes them
    after each load, then calls `set_quant_uvm_servable(True)` on every rank. Until
    then input_dist and compute raise, so nothing serves rows no load has filled. The
    gate is read from the GLOBAL plan, so a rank holding none of those shards refuses
    too, before any collective. Every `load_state_dict` that reaches this module closes
    it again (its own, an ancestor's, or torch.distributed.checkpoint loading it as a
    Stateful): a load changes the module's checkpoint, and the quant_uvm rows still
    hold the previous one until their owner refills them. A load that writes into its
    `state_dict()` tensors in place, or calls only a child's `load_state_dict`, is not
    seen, so such a loader closes the gate itself.

    A sharder whose module mixes this in sets `supports_quant_uvm = True`. The module
    must be an `nn.Module` initialized before `_init_quant_uvm_gate`.
    """

    def _init_quant_uvm_gate(
        self, module_sharding_plan: Dict[str, ParameterSharding]
    ) -> None:
        self._has_quant_uvm_tables: bool = any(
            parameter_sharding.compute_kernel == EmbeddingComputeKernel.QUANT_UVM.value
            for parameter_sharding in module_sharding_plan.values()
        )
        # Closed from construction whenever there is a table to fill.
        self._quant_uvm_servable: bool = not self._has_quant_uvm_tables
        if self._has_quant_uvm_tables:
            # Registered here, not with the module's other load hooks, so it holds
            # for every module that mixes this in, whatever hooks it skips.
            cast(nn.Module, self)._register_load_state_dict_pre_hook(
                QuantUvmServingGate._close_on_load, with_module=True
            )

    @staticmethod
    def _close_on_load(module: "QuantUvmServingGate", *args: Any) -> None:
        module._quant_uvm_servable = False

    def set_quant_uvm_servable(self, servable: bool) -> None:
        """Open (True) or close (False) the gate. Call it on every rank."""
        if not self._has_quant_uvm_tables:
            raise ValueError(
                f"{self._quant_uvm_gate_name()}: its sharding plan has no quant_uvm "
                "table."
            )
        self._quant_uvm_servable = servable

    def _check_quant_uvm_servable(self) -> None:
        if not self._quant_uvm_servable:
            raise RuntimeError(
                f"{self._quant_uvm_gate_name()}: its quant_uvm tables are not filled "
                "for the current checkpoint; refusing to run."
            )

    def _quant_uvm_gate_name(self) -> str:
        return getattr(self, "_module_fqn", None) or type(self).__name__


def _concatenate_tensors_on_cpu(
    tensors: Sequence[torch.Tensor], dim: int
) -> torch.Tensor:
    """Concatenate tensors into one CPU allocation without per-shard copies."""
    if not tensors:
        raise ValueError("Expected at least one tensor to concatenate")

    reference = tensors[0]
    rank = reference.dim()
    if rank == 0:
        raise RuntimeError(
            "zero-dimensional tensor (at position 0) cannot be concatenated"
        )
    if dim < -rank or dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    dim %= rank

    reference_size = reference.size()
    for tensor_index, tensor in enumerate(tensors[1:], 1):
        if tensor.dim() != rank:
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {rank} "
                f"and {tensor.dim()}"
            )
        for current_dim, (expected_size, actual_size) in enumerate(
            zip(reference_size, tensor.size())
        ):
            if current_dim != dim and expected_size != actual_size:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. "
                    f"Expected size {expected_size} but got size {actual_size} "
                    f"for tensor number {tensor_index} in the list."
                )

    output_size = list(reference_size)
    output_size[dim] = sum(tensor.size(dim) for tensor in tensors)
    output = torch.empty(output_size, dtype=reference.dtype, device="cpu")

    offset = 0
    with torch.no_grad():
        for tensor in tensors:
            length = tensor.size(dim)
            output.narrow(dim, offset, length).copy_(tensor)
            offset += length
    return output


def _pin_and_move(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return (
        tensor
        if device.type == "cpu"
        else tensor.pin_memory().to(device=device, non_blocking=True)
    )


def get_device_from_parameter_sharding(
    ps: ParameterSharding,
) -> Union[str, Tuple[str, ...]]:
    """
    Returns list of device type per shard if table is sharded across different
    device type, else reutrns single device type for the table parameter
    """
    if not isinstance(ps.sharding_spec, EnumerableShardingSpec):
        raise ValueError("Expected EnumerableShardingSpec as input to the function")

    device_type_list: Tuple[str, ...] = tuple(
        # pyrefly: ignore [missing-attribute]
        [shard.placement.device().type for shard in ps.sharding_spec.shards]
    )
    if len(set(device_type_list)) == 1:
        return device_type_list[0]
    else:
        assert (
            ps.sharding_type == "row_wise"
        ), "Only row_wise sharding supports sharding across multiple device types for a table"
        return device_type_list


def replace_placement_with_meta_device(
    sharding_infos: List[EmbeddingShardingInfo],
) -> None:
    """Placement device and tensor device could be unmatched in some
    scenarios, e.g. passing meta device to DMP and passing cuda
    to EmbeddingShardingPlanner. We need to make device consistent
    after getting sharding planner.
    """
    for info in sharding_infos:
        sharding_spec = info.param_sharding.sharding_spec
        if sharding_spec is None:
            continue
        if isinstance(sharding_spec, EnumerableShardingSpec):
            for shard_metadata in sharding_spec.shards:
                placement = shard_metadata.placement
                if isinstance(placement, str):
                    placement = torch.distributed._remote_device(placement)
                assert isinstance(placement, torch.distributed._remote_device)
                placement._device = torch.device("meta")
                shard_metadata.placement = placement
        else:
            # We only support EnumerableShardingSpec at present.
            raise RuntimeError(
                f"Unsupported ShardingSpec {type(sharding_spec)} with meta device"
            )


def create_sharding_infos_by_sharding_device_group(
    module: EmbeddingBagCollectionInterface,
    table_name_to_parameter_sharding: Dict[str, ParameterSharding],
    prefix: str,
    fused_params: Optional[Dict[str, Any]],
    suffix: Optional[str] = "weight",
) -> Dict[Tuple[str, Union[str, Tuple[str, ...]]], List[EmbeddingShardingInfo]]:

    if fused_params is None:
        fused_params = {}

    shared_feature: Dict[str, bool] = {}
    for embedding_config in module.embedding_bag_configs():
        if not embedding_config.feature_names:
            embedding_config.feature_names = [embedding_config.name]
        for feature_name in embedding_config.feature_names:
            if feature_name not in shared_feature:
                shared_feature[feature_name] = False
            else:
                shared_feature[feature_name] = True

    sharding_type_device_group_to_sharding_infos: Dict[
        Tuple[str, Union[str, Tuple[str, ...]]], List[EmbeddingShardingInfo]
    ] = {}

    # state_dict returns parameter.Tensor, which loses parameter level attributes
    parameter_by_name = dict(module.named_parameters())
    # QuantEBC registers weights as buffers (since they are INT8), and so we need to grab it there
    state_dict = module.state_dict()

    for config in module.embedding_bag_configs():
        table_name = config.name
        assert (
            table_name in table_name_to_parameter_sharding
        ), f"{table_name} not in table_name_to_parameter_sharding"
        parameter_sharding = table_name_to_parameter_sharding[table_name]
        if parameter_sharding.compute_kernel not in [
            kernel.value for kernel in EmbeddingComputeKernel
        ]:
            raise ValueError(
                f"Compute kernel not supported {parameter_sharding.compute_kernel}"
            )
        embedding_names: List[str] = []
        for feature_name in config.feature_names:
            if shared_feature[feature_name]:
                embedding_names.append(feature_name + "@" + config.name)
            else:
                embedding_names.append(feature_name)

        param_name = prefix + table_name
        if suffix is not None:
            param_name = f"{param_name}.{suffix}"

        assert param_name in parameter_by_name or param_name in state_dict
        param = parameter_by_name.get(param_name, state_dict[param_name])

        # if a table name is overridden to be offloaded to ssd storage for inference
        # update the device group accordingly
        if fused_params and table_name in fused_params.get(
            FUSED_PARAM_SSD_TABLE_LIST, {}
        ):
            device_group: Union[str, Tuple[str, ...]] = "ssd"
        else:
            device_group: Union[str, Tuple[str, ...]] = (
                get_device_from_parameter_sharding(parameter_sharding)
            )

        if (
            parameter_sharding.sharding_type,
            device_group,
        ) not in sharding_type_device_group_to_sharding_infos:
            sharding_type_device_group_to_sharding_infos[
                (parameter_sharding.sharding_type, device_group)
            ] = []

        optimizer_params = getattr(param, "_optimizer_kwargs", [{}])
        optimizer_classes = getattr(param, "_optimizer_classes", [None])

        assert (
            len(optimizer_classes) == 1 and len(optimizer_params) == 1
        ), f"Only support 1 optimizer, given {len(optimizer_classes)} optimizer classes \
        and {len(optimizer_params)} optimizer kwargs."

        optimizer_class = optimizer_classes[0]
        optimizer_params = optimizer_params[0]
        # Only derive optimizer type from class if not already explicitly set
        # (e.g., EmainplaceRowwiseAdagradConfig sets it explicitly in fused_params)
        if optimizer_class and "optimizer" not in optimizer_params:
            optimizer_params["optimizer"] = optimizer_type_to_emb_opt_type(
                optimizer_class
            )

        per_table_fused_params = merge_fused_params(fused_params, optimizer_params)
        per_table_fused_params = add_params_from_parameter_sharding(
            per_table_fused_params, parameter_sharding
        )
        per_table_fused_params = convert_to_fbgemm_types(per_table_fused_params)
        if device_group == "ssd":
            per_table_fused_params.update({FUSED_PARAM_IS_SSD_TABLE: True})

        sharding_type_device_group_to_sharding_infos[
            (parameter_sharding.sharding_type, device_group)
        ].append(
            EmbeddingShardingInfo(
                embedding_config=EmbeddingTableConfig(
                    num_embeddings=config.num_embeddings,
                    embedding_dim=config.embedding_dim,
                    name=config.name,
                    data_type=config.data_type,
                    feature_names=copy.deepcopy(config.feature_names),
                    pooling=config.pooling,
                    is_weighted=module.is_weighted(),
                    has_feature_processor=False,
                    embedding_names=embedding_names,
                    weight_init_max=config.weight_init_max,
                    weight_init_min=config.weight_init_min,
                    num_embeddings_post_pruning=(
                        getattr(config, "num_embeddings_post_pruning", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    total_num_buckets=(
                        getattr(config, "total_num_buckets", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    use_virtual_table=(
                        # pyrefly: ignore [bad-argument-type]
                        getattr(config, "use_virtual_table", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    virtual_table_eviction_policy=(
                        getattr(config, "virtual_table_eviction_policy", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    stash_weights=MemoryStashingManager.resolve_stash_weights(
                        table_name, config
                    ),
                    grouped_int4_group_size=getattr(
                        config, "grouped_int4_group_size", 0
                    ),
                    kv_zch_gpu_bucket_wise=getattr(
                        config, "kv_zch_gpu_bucket_wise", False
                    ),
                ),
                param_sharding=parameter_sharding,
                param=param,
                fused_params=per_table_fused_params,
            )
        )
    if any(
        info.embedding_config.stash_weights
        for infos in sharding_type_device_group_to_sharding_infos.values()
        for info in infos
    ):
        logger.info("EmbeddingMemoryStashing: stash_weights is enabled")

    return sharding_type_device_group_to_sharding_infos


def construct_output_kt(
    embeddings: List[torch.Tensor],
    embedding_names: List[str],
    embedding_dims: List[int],
) -> KeyedTensor:
    cat_embeddings: torch.Tensor
    if len(embeddings) == 1:
        cat_embeddings = embeddings[0]
    else:
        cat_embeddings = torch.cat(embeddings, dim=1)
    return KeyedTensor(
        keys=embedding_names,
        length_per_key=embedding_dims,
        values=cat_embeddings,
        key_dim=1,
    )


class VariableBatchEmbeddingBagCollectionAwaitable(
    LazyGetItemMixin[str, torch.Tensor], LazyAwaitable[KeyedTensor], Multistreamable
):
    def __init__(
        self,
        awaitables: List[Awaitable[torch.Tensor]],
        inverse_indices: Tuple[List[str], torch.Tensor],
        inverse_indices_permute_indices: Optional[torch.Tensor],
        batch_size_per_feature_pre_a2a: List[int],
        uncombined_embedding_dims: List[int],
        embedding_names: List[str],
        embedding_dims: List[int],
        permute_op: Callable[[torch.Tensor], torch.Tensor],
        module_fqn: Optional[str] = None,
        sharding_types: Optional[List[str]] = None,
        resize_awaitables: Optional[List[Awaitable[torch.Tensor]]] = None,
    ) -> None:
        super().__init__()
        self._awaitables = awaitables
        self._inverse_indices = inverse_indices
        self._inverse_indices_permute_indices = inverse_indices_permute_indices
        self._batch_size_per_feature_pre_a2a = batch_size_per_feature_pre_a2a
        self._uncombined_embedding_dims = uncombined_embedding_dims
        self._embedding_names = embedding_names
        self._embedding_dims = embedding_dims
        self._permute_op = permute_op
        self._module_fqn = module_fqn
        self._sharding_types = sharding_types
        self._resize_awaitables = resize_awaitables

    def record_stream(self, stream: torch.Stream) -> None:
        if self._result is not None:
            values = self._result.values()
            if values.device.type in ("cuda", "mtia"):
                values.record_stream(stream)
            return
        for awaitable in self._awaitables:
            if isinstance(awaitable, Multistreamable):
                awaitable.record_stream(stream)
        for tensor in (
            self._inverse_indices[1],
            self._inverse_indices_permute_indices,
        ):
            if tensor is not None and tensor.device.type in ("cuda", "mtia"):
                tensor.record_stream(stream)

    def _wait_impl(self) -> KeyedTensor:
        embeddings = []
        for i, w in enumerate(self._awaitables):
            with maybe_annotate_embedding_event(
                EmbeddingEvent.OUTPUT_DIST_WAIT,
                self._module_fqn,
                self._sharding_types[i] if self._sharding_types else None,
            ):
                embeddings.append(w.wait())
        batch_size = self._inverse_indices[1].numel() // len(self._inverse_indices[0])
        permute_indices = self._inverse_indices_permute_indices
        if permute_indices is not None:
            indices = torch.index_select(self._inverse_indices[1], 0, permute_indices)
        else:
            indices = self._inverse_indices[1]
        reindex_output = torch.ops.fbgemm.batch_index_select_dim0(
            inputs=embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings),
            indices=indices.view(-1),
            input_num_indices=[batch_size] * len(self._uncombined_embedding_dims),
            input_rows=self._batch_size_per_feature_pre_a2a,
            input_columns=self._uncombined_embedding_dims,
            permute_output_dim_0_1=True,
        ).view(batch_size, -1)

        # free memory and resize
        if self._resize_awaitables is not None:
            for awaitable in self._resize_awaitables:
                awaitable.wait()

        return construct_output_kt(
            embeddings=[self._permute_op(reindex_output)],
            embedding_names=self._embedding_names,
            embedding_dims=self._embedding_dims,
        )


class EmbeddingBagCollectionAwaitable(
    LazyGetItemMixin[str, Tensor], LazyAwaitable[KeyedTensor], Multistreamable
):
    def __init__(
        self,
        awaitables: List[Awaitable[torch.Tensor]],
        embedding_dims: List[int],
        embedding_names: List[str],
        module_fqn: Optional[str] = None,
        sharding_types: Optional[List[str]] = None,
        resize_awaitables: Optional[List[Awaitable[torch.Tensor]]] = None,
    ) -> None:
        super().__init__()
        self._awaitables = awaitables
        self._embedding_dims = embedding_dims
        self._embedding_names = embedding_names
        self._module_fqn = module_fqn
        self._sharding_types = sharding_types
        self._resize_awaitables = resize_awaitables

    def record_stream(self, stream: torch.Stream) -> None:
        if self._result is not None:
            values = self._result.values()
            if values.device.type in ("cuda", "mtia"):
                values.record_stream(stream)
            return
        for awaitable in self._awaitables:
            if isinstance(awaitable, Multistreamable):
                awaitable.record_stream(stream)

    def _wait_impl(self) -> KeyedTensor:
        embeddings = []
        for i, w in enumerate(self._awaitables):
            with maybe_annotate_embedding_event(
                EmbeddingEvent.OUTPUT_DIST_WAIT,
                self._module_fqn,
                self._sharding_types[i] if self._sharding_types else None,
            ):
                embeddings.append(w.wait())

        # free memory and resize
        if self._resize_awaitables is not None:
            for awaitable in self._resize_awaitables:
                awaitable.wait()

        return construct_output_kt(
            embeddings=embeddings,
            embedding_names=self._embedding_names,
            embedding_dims=self._embedding_dims,
        )


@dataclass
class EmbeddingBagCollectionContext(Multistreamable):
    sharding_contexts: List[Optional[EmbeddingShardingContext]] = field(
        default_factory=list
    )
    inverse_indices: Optional[Tuple[List[str], torch.Tensor]] = None
    variable_batch_per_feature: bool = False
    divisor: Optional[torch.Tensor] = None
    early_releasable_inputs: list[KeyedJaggedTensor] = field(default_factory=list)
    defer_dp_lookup: bool = False

    def record_stream(self, stream: torch.Stream) -> None:
        for ctx in self.sharding_contexts:
            if ctx:
                ctx.record_stream(stream)
        if self.inverse_indices is not None:
            self.inverse_indices[1].record_stream(stream)
        if self.divisor is not None:
            self.divisor.record_stream(stream)


class ShardedEmbeddingBagCollection(
    ShardedEmbeddingModule[
        KJTList,
        List[torch.Tensor],
        KeyedTensor,
        EmbeddingBagCollectionContext,
    ],
    # TODO remove after compute_kernel X sharding decoupling
    FusedOptimizerModule,
    QuantUvmServingGate,
):
    """
    Sharded implementation of EmbeddingBagCollection.
    This is part of the public API to allow for manual data dist pipelining.

    Core Attributes:
        _embedding_shardings (List[EmbeddingSharding[EmbeddingShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor]]):
            Holds sharding strategy instances, one per unique sharding type.
            Created via `create_embedding_bag_sharding()`. Each sharding encapsulates
            all logic for a specific sharding strategy (input dist, lookup, output dist).

        _input_dists (nn.ModuleList):
            Distributes input KeyedJaggedTensor to appropriate ranks before embeddings
            are computed. Created via `sharding.create_input_dist()` for each sharding.
            Handles all-to-all communication patterns specific to each sharding type.

        _lookups (nn.ModuleList):
            Embedding lookup engines, one per sharding type. Created via
            `sharding.create_lookup()`. The main implementation is
            `GroupedPooledEmbeddingsLookup` which processes KeyedJaggedTensor features
            and returns pooled embeddings. Each lookup wraps multiple embedding kernels
            (`_emb_modules`) in parallel for efficiency.

        _output_dists (nn.ModuleList):
            Gathers computed embeddings back to original ranks after lookup.
            Created via `sharding.create_output_dist()`. Handles inverse permutation
            and feature reordering based on the sharding type (e.g., AllToAll for
            TableWise/RowWise, ReduceScatter for ColumnWise).

    The forward pass follows a three-stage pipeline:
        1. **input_dist**: KeyedJaggedTensor → split by sharding type → per-sharding
           input_dist → KJTListSplitsAwaitable (async communication)
        2. **compute/lookup**: KJTList → for each lookup: lookup(features) → List[Tensor]
        3. **output_dist**: List[Tensor] → per-sharding output_dist + inverse indexing
           → EmbeddingBagCollectionAwaitable → KeyedTensor

        ┌─────────────────────────────────────────────────────────────────────┐
        │                    ShardedEmbeddingBagCollection                    │
        ├─────────────────────────────────────────────────────────────────────┤
        │                                                                     │
        │  Stage 1: input_dist                                                │
        │  ┌─────────────────────────────────────────────────────────────┐    │
        │  │ KeyedJaggedTensor → split by sharding type →                │    │
        │  │ per-sharding input_dist → KJTListSplitsAwaitable (async)    │    │
        │  └─────────────────────────────────────────────────────────────┘    │
        │                              ↓                                      │
        │  Stage 2: compute/lookup                                            │
        │  ┌─────────────────────────────────────────────────────────────┐    │
        │  │ KJTList (distributed features) →                            │    │
        │  │ for each lookup, shard: lookup(features) → List[Tensor]     │    │
        │  └─────────────────────────────────────────────────────────────┘    │
        │                              ↓                                      │
        │  Stage 3: output_dist                                               │
        │  ┌─────────────────────────────────────────────────────────────┐    │
        │  │ List[Tensor] → per-sharding output_dist + inverse indexing  │    │
        │  │ → EmbeddingBagCollectionAwaitable → KeyedTensor             │    │
        │  └─────────────────────────────────────────────────────────────┘    │
        │                                                                     │
        └─────────────────────────────────────────────────────────────────────┘

    Sharding Strategies
    Created via create_embedding_bag_sharding():
        Sharding Type	Class	Communication	Use Case
        TABLE_WISE	TwPooledEmbeddingSharding	All-to-All	Entire table on one rank
        ROW_WISE	RwPooledEmbeddingSharding	All-to-All	Partition rows across ranks
        COLUMN_WISE	CwPooledEmbeddingSharding	Reduce-Scatter	Partition columns across ranks
        TABLE_ROW_WISE	TwRwPooledEmbeddingSharding	2D All-to-All	2D grid partitioning
        TABLE_COLUMN_WISE	TwCwPooledEmbeddingSharding	2D Reduce-Scatter	2D grid with column partitioning
        DATA_PARALLEL	DpPooledEmbeddingSharding	Broadcast	Replicate all data
        GRID_SHARD	GridPooledEmbeddingSharding	Advanced collective	Complex 2D strategies

    Architecture Diagram
        ShardedEmbeddingBagCollection (main orchestrator)
        ├── _embedding_shardings (List[EmbeddingSharding])  ← one per sharding_type
        │   ├── TwPooledEmbeddingSharding (TableWise)
        │   ├── RwPooledEmbeddingSharding (RowWise)
        │   └── ... (other strategies)
        │
        ├── _input_dists (List[BaseSparseFeaturesDist])     ← created by each sharding
        │   ├── KJTAllToAll (for TW/RW/CW)
        │   └── KJTOneToAll (for DP)
        │
        ├── _lookups (List[GroupedPooledEmbeddingsLookup])  ← created by each sharding
        │   └── _emb_modules (nn.ModuleList)
        │       ├── BatchedFusedEmbeddingBag (FUSED kernel)
        │       ├── KeyValueEmbeddingBag (KV kernel)
        │       └── ... (other kernels)
        │
        └── _output_dists (List[BaseEmbeddingDist])         ← created by each sharding
            ├── PooledEmbeddingsAllToAll (for TW/RW)
            └── PooledEmbeddingsReduceScatter (for CW)

    Each Kernel's Internal Structure (e.g., BatchedFusedEmbeddingBag)
        BatchedFusedEmbeddingBag
        ├── _config: GroupedEmbeddingConfig          # Config with multiple tables
        ├── _emb_module: SplitTableBatchedEmbeddingBagsCodegen  # FBGEMM TBE kernel
        │   └── Contains ALL tables in this group fused into one TBE
        ├── _optim: EmbeddingFusedOptimizer          # Fused optimizer for this kernel
        ├── _local_rows: List[int]                   # Rows per table
        ├── _local_cols: List[int]                   # Columns per table
        ├── _feature_table_map: List[int]            # Maps features → table index
        └── _param_per_table: Dict[str, TableBatchedEmbeddingSlice]  # Named params


    How Tables are Grouped
        The GroupedEmbeddingConfig groups multiple embedding tables that share:
            1. Same compute kernel (FUSED, DENSE, KEY_VALUE, etc.)
            2. Same data type
            3. Same pooling type
            4. Same sharding type
        This allows the TBE to batch multiple tables together for efficiency.

    Visual Diagram
        GroupedPooledEmbeddingsLookup
        │
        ├── grouped_configs: [GroupedEmbeddingConfig_0, GroupedEmbeddingConfig_1, ...]
        │                     │                         │
        │                     │ tables: [T1, T2]        │ tables: [T3]
        │                     │ kernel: FUSED           │ kernel: KEY_VALUE
        │                     ▼                         ▼
        ├── _emb_modules: [BatchedFusedEmbeddingBag,   KeyValueEmbeddingBag, ...]
        │                  │                            │
        │                  └── _emb_module: TBE         └── _emb_module: KV-TBE
        │                      (fuses T1, T2)               (handles T3)
        │
        ├── _feature_splits: [2, 1, ...]  # num features per group
        │
        └── forward(KJT) → split by _feature_splits → each _emb_module → concat results

    """

    def __init__(
        self,
        module: EmbeddingBagCollectionInterface,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        env: ShardingEnv,
        fused_params: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        module_fqn: Optional[str] = None,
        sharded_module_order_overwrite: Optional[List[str]] = None,
    ) -> None:
        # pyrefly: ignore [missing-attribute]
        super().__init__(qcomm_codecs_registry=qcomm_codecs_registry)
        fused_params = dict(fused_params or {})
        self._checkpoint_load_concat_on_cpu: bool = bool(
            fused_params.pop(FUSED_PARAM_CHECKPOINT_LOAD_CONCAT_ON_CPU, False)
        )
        if self._checkpoint_load_concat_on_cpu:
            logger.info(
                "[TorchRec] Concatenating checkpoint shards on CPU during "
                "ShardedEmbeddingBagCollection state-dict loading"
            )
        self._module_fqn = module_fqn
        # Opt-out of the DATA_PARALLEL DDP gradient reducer (see embedding_modules).
        self._skip_data_parallel_grad_sync: bool = should_skip_data_parallel_grad_sync(
            module
        )
        # Normalize to lowercase for case-insensitive matching
        self._sharded_module_order_overwrite: Optional[List[str]] = (
            [s.lower() for s in sharded_module_order_overwrite]
            if sharded_module_order_overwrite is not None
            else None
        )
        self._embedding_bag_configs: List[EmbeddingBagConfig] = (
            module.embedding_bag_configs()
        )

        self._table_names: List[str] = []
        self._pooling_type_to_rs_features: Dict[str, List[str]] = defaultdict(list)
        self._rs_mean_table_names: Set[str] = set()
        self._table_name_to_config: Dict[str, EmbeddingBagConfig] = {}

        for config in self._embedding_bag_configs:
            self._table_names.append(config.name)
            self._table_name_to_config[config.name] = config

            # These lookups pool MEAN as SUM. The EBC divides by bag length later.
            if table_name_to_parameter_sharding[config.name].sharding_type in [
                ShardingType.TABLE_ROW_WISE.value,
                ShardingType.ROW_WISE.value,
                ShardingType.GRID_SHARD.value,
            ]:
                self._pooling_type_to_rs_features[config.pooling.value].extend(
                    config.feature_names
                )
                if config.pooling == PoolingType.MEAN:
                    self._rs_mean_table_names.add(config.name)

        EventLoggingHandler.log_event(
            component=TorchrecComponent.SHARDER.value,
            event_name="ShardedEmbeddingBagCollection.table_names",
            event_type=EventType.INFO,
            metadata={
                config.name: table_name_to_parameter_sharding[config.name].sharding_type
                for config in self._embedding_bag_configs
            },
        )

        self.module_sharding_plan: EmbeddingModuleShardingPlan = cast(
            EmbeddingModuleShardingPlan,
            {
                table_name: parameter_sharding
                for table_name, parameter_sharding in table_name_to_parameter_sharding.items()
                if table_name in self._table_names
            },
        )
        self._env = env
        # output parameters as DTensor in state dict
        self._output_dtensor: bool = env.output_dtensor
        self.sharding_type_to_sharding_infos: Dict[str, List[EmbeddingShardingInfo]] = (
            self.create_grouped_sharding_infos(
                module,
                table_name_to_parameter_sharding,
                "embedding_bags.",
                fused_params,
            )
        )

        ordered_sharding_items: List[Tuple[str, List[EmbeddingShardingInfo]]] = []
        if self._sharded_module_order_overwrite is not None:
            for sharding_type in self._sharded_module_order_overwrite:
                if sharding_type in self.sharding_type_to_sharding_infos:
                    ordered_sharding_items.append(
                        (
                            sharding_type,
                            self.sharding_type_to_sharding_infos[sharding_type],
                        )
                    )
            # capture any sharding types not in look up order config
            for (
                sharding_type,
                sharding_infos,
            ) in self.sharding_type_to_sharding_infos.items():
                if sharding_type not in self._sharded_module_order_overwrite:
                    ordered_sharding_items.append((sharding_type, sharding_infos))
        else:
            for (
                sharding_type,
                sharding_infos,
            ) in self.sharding_type_to_sharding_infos.items():
                ordered_sharding_items.append((sharding_type, sharding_infos))

        self._sharding_types: List[str] = [item[0] for item in ordered_sharding_items]
        self._dp_index = self._find_dp_index()

        self._embedding_shardings: List[
            EmbeddingSharding[
                EmbeddingShardingContext,
                KeyedJaggedTensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = [
            self.create_embedding_bag_sharding(
                embedding_configs,  # This is the whole List[EmbeddingShardingInfo]
                env,
                device,
                permute_embeddings=True,
                qcomm_codecs_registry=self.qcomm_codecs_registry,
            )
            for _, embedding_configs in ordered_sharding_items  # Iterating over tuples
        ]

        self._is_weighted: bool = module.is_weighted()
        self._device = device
        self._input_dists: List[nn.Module] = []
        self._lookups: List[nn.Module] = []
        self._create_lookups()
        self._output_dists: List[nn.Module] = []
        self._embedding_names: List[str] = []
        self._embedding_dims: List[int] = []
        self._feature_splits: List[int] = []
        self._features_order: List[int] = []
        self._uncombined_embedding_names: List[str] = []
        self._uncombined_embedding_dims: List[int] = []
        self._inverse_indices_permute_indices: Optional[torch.Tensor] = None
        # to support mean pooling callback hook
        self._has_mean_pooling_callback: bool = (
            PoolingType.MEAN.value in self._pooling_type_to_rs_features
        )
        self._dim_per_key: Optional[torch.Tensor] = None
        self._kjt_key_indices: Dict[str, int] = {}
        self._kjt_inverse_order: Optional[torch.Tensor] = None
        self._kt_key_ordering: Optional[torch.Tensor] = None
        self._rs_mean_embedding_mask: Optional[torch.Tensor] = None
        # to support the FP16 hook
        self._create_output_dist()

        # forward pass flow control
        self._has_uninitialized_input_dist: bool = True
        self._init_quant_uvm_gate(self.module_sharding_plan)
        self._has_features_permute: bool = True
        self._free_features_storage_early: bool = False
        self._enable_feature_score_weight_accumulation: bool = False
        self._enabled_feature_score_auto_collection: bool = False
        self._sharding_type_feature_score_mapping: Dict[str, Dict[str, float]] = {}
        (
            self._enable_feature_score_weight_accumulation,
            self._enabled_feature_score_auto_collection,
            self._sharding_type_feature_score_mapping,
        ) = create_sharding_type_to_feature_score_mapping(
            self._embedding_bag_configs, self.sharding_type_to_sharding_infos
        )

        logger.info(
            f"EBC feature score weight accumulation enabled: {self._enable_feature_score_weight_accumulation}, "
            f"auto collection enabled: {self._enabled_feature_score_auto_collection}, "
            f"sharding type to feature score mapping: {self._sharding_type_feature_score_mapping}"
        )

        # Get all fused optimizers and combine them.
        optims = []
        for lookup in self._lookups:
            for _, tbe_module in lookup.named_modules():
                if isinstance(tbe_module, FusedOptimizerModule):
                    # modify param keys to match EmbeddingBagCollection
                    params: Mapping[str, Union[torch.Tensor, ShardedTensor]] = {}
                    for param_key, weight in tbe_module.fused_optimizer.params.items():
                        # pyrefly: ignore [unsupported-operation]
                        params["embedding_bags." + param_key] = weight
                    tbe_module.fused_optimizer.params = params
                    optims.append(("", tbe_module.fused_optimizer))
        # pyrefly: ignore [bad-argument-type]
        self._optim: CombinedOptimizer = CombinedOptimizer(optims)
        self._skip_missing_weight_key: List[str] = []

        self.init_data_parallel()

        if env.process_group:
            self._initialize_torch_state()

        if module.device not in ["meta", "cpu"] and module.device.type not in [
            "meta",
            "cpu",
        ]:
            self.load_state_dict(module.state_dict(), strict=False)

    def _find_dp_index(self) -> Optional[int]:
        # Shardings are keyed by sharding type, so data-parallel is one entry at
        # most. Position, not identity: everything downstream indexes per sharding.
        return next(
            (
                index
                for index, sharding_type in enumerate(self._sharding_types)
                if sharding_type == ShardingType.DATA_PARALLEL.value
            ),
            None,
        )

    def init_data_parallel(self) -> None:
        """
        Initialize data parallel for the embedding bag collection.
        """
        for i, (sharding, lookup) in enumerate(
            zip(self._embedding_shardings, self._lookups)
        ):
            # TODO: can move this into DpPooledEmbeddingSharding once all modules are composable
            if isinstance(sharding, DpPooledEmbeddingSharding):
                if self._skip_data_parallel_grad_sync:
                    init_data_parallel_state(lookup, self._env.process_group)
                    continue
                self._lookups[i] = DistributedDataParallel(
                    module=lookup,
                    device_ids=(
                        [self._device]
                        if self._device is not None
                        and (self._device.type in {"cuda", "mtia", "tpu"})
                        else None
                    ),
                    process_group=self._env.process_group,
                    gradient_as_bucket_view=True,
                    broadcast_buffers=True,
                    static_graph=True,
                )

    @classmethod
    def create_grouped_sharding_infos(
        cls,
        module: EmbeddingBagCollectionInterface,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        prefix: str,
        fused_params: Optional[Dict[str, Any]],
        suffix: Optional[str] = "weight",
    ) -> Dict[str, List[EmbeddingShardingInfo]]:
        """
        convert ParameterSharding (table_name_to_parameter_sharding: Dict[str, ParameterSharding]) to
        EmbeddingShardingInfo that are grouped by sharding_type, and propagate the configs/parameters
        """

        if fused_params is None:
            fused_params = {}

        shared_feature: Dict[str, bool] = {}
        for embedding_config in module.embedding_bag_configs():
            if not embedding_config.feature_names:
                embedding_config.feature_names = [embedding_config.name]
            for feature_name in embedding_config.feature_names:
                if feature_name not in shared_feature:
                    shared_feature[feature_name] = False
                else:
                    shared_feature[feature_name] = True

        sharding_type_to_sharding_infos: Dict[str, List[EmbeddingShardingInfo]] = (
            defaultdict(list)
        )

        # state_dict returns parameter.Tensor, which loses parameter level attributes
        parameter_by_name = dict(module.named_parameters())
        # QuantEBC registers weights as buffers (since they are INT8), and so we need to grab it there
        state_dict = module.state_dict()

        for config in module.embedding_bag_configs():
            table_name = config.name
            assert (
                table_name in table_name_to_parameter_sharding
            ), f"{table_name} not in table_name_to_parameter_sharding"
            parameter_sharding = table_name_to_parameter_sharding[table_name]
            if parameter_sharding.compute_kernel not in [
                kernel.value for kernel in EmbeddingComputeKernel
            ]:
                raise ValueError(
                    f"Compute kernel not supported {parameter_sharding.compute_kernel}"
                )
            embedding_names: List[str] = []
            for feature_name in config.feature_names:
                if shared_feature[feature_name]:
                    embedding_names.append(feature_name + "@" + config.name)
                else:
                    embedding_names.append(feature_name)

            param_name = prefix + table_name
            if suffix is not None:
                param_name = f"{param_name}.{suffix}"

            assert param_name in parameter_by_name or param_name in state_dict
            param = parameter_by_name.get(param_name, state_dict[param_name])

            optimizer_params = getattr(param, "_optimizer_kwargs", [{}])
            optimizer_classes = getattr(param, "_optimizer_classes", [None])

            assert (
                len(optimizer_classes) == 1 and len(optimizer_params) == 1
            ), f"Only support 1 optimizer, given {len(optimizer_classes)} optimizer classes \
            and {len(optimizer_params)} optimizer kwargs."

            optimizer_class = optimizer_classes[0]
            optimizer_params = optimizer_params[0]
            # Only derive optimizer type from class if not already explicitly set
            # (e.g., EmainplaceRowwiseAdagradConfig sets it explicitly in fused_params)
            if optimizer_class and "optimizer" not in optimizer_params:
                optimizer_params["optimizer"] = optimizer_type_to_emb_opt_type(
                    optimizer_class
                )

            per_table_fused_params = merge_fused_params(fused_params, optimizer_params)
            per_table_fused_params = add_params_from_parameter_sharding(
                per_table_fused_params, parameter_sharding
            )
            per_table_fused_params = convert_to_fbgemm_types(per_table_fused_params)

            sharding_info = EmbeddingShardingInfo(
                embedding_config=EmbeddingTableConfig(
                    num_embeddings=config.num_embeddings,
                    embedding_dim=config.embedding_dim,
                    name=config.name,
                    data_type=config.data_type,
                    feature_names=copy.deepcopy(config.feature_names),
                    pooling=config.pooling,
                    is_weighted=module.is_weighted(),
                    has_feature_processor=False,
                    embedding_names=embedding_names,
                    weight_init_max=config.weight_init_max,
                    weight_init_min=config.weight_init_min,
                    num_embeddings_post_pruning=(
                        getattr(config, "num_embeddings_post_pruning", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    total_num_buckets=(
                        getattr(config, "total_num_buckets", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    use_virtual_table=(
                        # pyrefly: ignore [bad-argument-type]
                        getattr(config, "use_virtual_table", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    virtual_table_eviction_policy=(
                        getattr(config, "virtual_table_eviction_policy", None)
                        # TODO: Need to check if attribute exists for BC
                    ),
                    stash_weights=MemoryStashingManager.resolve_stash_weights(
                        table_name, config
                    ),
                    grouped_int4_group_size=getattr(
                        config, "grouped_int4_group_size", 0
                    ),
                    kv_zch_gpu_bucket_wise=getattr(
                        config, "kv_zch_gpu_bucket_wise", False
                    ),
                ),
                param_sharding=parameter_sharding,
                param=param,
                fused_params=per_table_fused_params,
            )
            sharding_type_to_sharding_infos[parameter_sharding.sharding_type].append(
                sharding_info
            )
        return sharding_type_to_sharding_infos

    @classmethod
    def create_embedding_bag_sharding(
        cls,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        permute_embeddings: bool = False,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> EmbeddingSharding[
        EmbeddingShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor
    ]:
        """
        This is the main function to generate `EmbeddingSharding` instances based on sharding_type
        so that the same sharding_type in one EBC would be fused.
        """
        sharding_type = sharding_infos[0].param_sharding.sharding_type

        if device is not None and device.type == "meta":
            replace_placement_with_meta_device(sharding_infos)
        if sharding_type == ShardingType.TABLE_WISE.value:
            return TwPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.ROW_WISE.value:
            return RwPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.DATA_PARALLEL.value:
            return DpPooledEmbeddingSharding(sharding_infos, env, device)
        elif sharding_type == ShardingType.TABLE_ROW_WISE.value:
            return TwRwPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.COLUMN_WISE.value:
            return CwPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                permute_embeddings=permute_embeddings,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.TABLE_COLUMN_WISE.value:
            return TwCwPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                permute_embeddings=permute_embeddings,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.GRID_SHARD.value:
            return GridPooledEmbeddingSharding(
                sharding_infos,
                env,
                device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        else:
            raise ValueError(f"Sharding type not supported {sharding_type}")

    @staticmethod
    def _pre_state_dict_hook(
        self: "ShardedEmbeddingBagCollection",
        prefix: str = "",
        keep_vars: bool = False,
    ) -> None:
        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            # pyrefly: ignore [not-callable]
            lookup.flush()

    @staticmethod
    def _pre_load_state_dict_hook(
        self: "ShardedEmbeddingBagCollection",
        state_dict: Dict[str, Any],
        prefix: str,
        *args: Any,
    ) -> None:
        """
        Modify the destination state_dict for model parallel
        to transform from ShardedTensors/DTensors into tensors
        """
        for table_name in self._model_parallel_name_to_local_shards.keys():
            if self._table_name_to_config[table_name].use_virtual_table:
                # weight_id and bucket are generated at the runtime of state_dict instead of registered class
                # so we need to erase them before passing into load_state_dict
                weight_key = f"{prefix}embedding_bags.{table_name}.weight"
                weight_id_key = f"{prefix}embedding_bags.{table_name}.weight_id"
                bucket_key = f"{prefix}embedding_bags.{table_name}.bucket"
                metadata_key = f"{prefix}embedding_bags.{table_name}.metadata"
                if weight_id_key in state_dict:
                    del state_dict[weight_id_key]
                if bucket_key in state_dict:
                    del state_dict[bucket_key]
                if metadata_key in state_dict:
                    del state_dict[metadata_key]
                assert weight_key in state_dict
                assert (
                    len(self._model_parallel_name_to_local_shards[table_name]) == 1
                ), "currently only support 1 shard per rank"

                # for loading state_dict into virtual table, we skip the weights assignment
                # if needed, for now this should be handled separately outside of load_state_dict call
                self._skip_missing_weight_key.append(weight_key)
                del state_dict[weight_key]
                continue

            key = f"{prefix}embedding_bags.{table_name}.weight"

            # If key not in state dict, continue
            if key not in state_dict:
                continue

            # gather model shards from both DTensor and ShardedTensor maps
            model_shards_sharded_tensor = self._model_parallel_name_to_local_shards[
                table_name
            ]
            model_shards_dtensor = self._model_parallel_name_to_shards_wrapper[
                table_name
            ]
            # If state_dict[key] is already a ShardedTensor, use its local shards
            if isinstance(state_dict[key], ShardedTensor):
                local_shards = state_dict[key].local_shards()
                if len(local_shards) == 0:
                    state_dict[key] = torch.empty(0)
                else:
                    dim = state_dict[key].metadata().shards_metadata[0].shard_sizes[1]
                    if merging_cw_local_shards_by_view() and len(local_shards) > 1:
                        merged = view_cw_local_shards(
                            [shard.tensor for shard in local_shards], dim
                        )
                        if merged is not None:
                            state_dict[key] = merged
                            continue
                    # CW multiple shards are merged
                    if len(local_shards) > 1:
                        flattened_shards = [
                            shard.tensor.view(-1) for shard in local_shards
                        ]
                        state_dict[key] = (
                            _concatenate_tensors_on_cpu(flattened_shards, dim=0)
                            if self._checkpoint_load_concat_on_cpu
                            else torch.cat(flattened_shards, dim=0)
                        ).view(-1, dim)
                    else:
                        state_dict[key] = local_shards[0].tensor.view(-1, dim)
            elif isinstance(state_dict[key], DTensor):
                shards_wrapper = state_dict[key].to_local()
                local_shards = shards_wrapper.local_shards()
                if len(local_shards) == 0:
                    state_dict[key] = torch.empty(0)
                else:
                    dim = shards_wrapper.local_sizes()[0][1]
                    if merging_cw_local_shards_by_view() and len(local_shards) > 1:
                        merged = view_cw_local_shards(local_shards, dim)
                        if merged is not None:
                            state_dict[key] = merged
                            continue
                    # CW multiple shards are merged
                    if len(local_shards) > 1:
                        flattened_shards = [shard.view(-1) for shard in local_shards]
                        state_dict[key] = (
                            _concatenate_tensors_on_cpu(flattened_shards, dim=0)
                            if self._checkpoint_load_concat_on_cpu
                            else torch.cat(flattened_shards, dim=0)
                        ).view(-1, dim)
                    else:
                        state_dict[key] = local_shards[0].view(-1, dim)
            elif isinstance(state_dict[key], torch.Tensor):
                local_shards = []
                if model_shards_sharded_tensor:
                    # splice according to sharded tensor metadata
                    for shard in model_shards_sharded_tensor:
                        # Extract shard size and offsets for splicing
                        shard_size = shard.metadata.shard_sizes
                        shard_offset = shard.metadata.shard_offsets

                        # Prepare tensor by splicing and placing on appropriate device
                        spliced_tensor = state_dict[key][
                            shard_offset[0] : shard_offset[0] + shard_size[0],
                            shard_offset[1] : shard_offset[1] + shard_size[1],
                        ]

                        # Append spliced tensor into local shards
                        local_shards.append(spliced_tensor)
                elif model_shards_dtensor:
                    # splice according to dtensor metadata
                    for tensor, shard_offset in zip(
                        model_shards_dtensor["local_tensors"],
                        model_shards_dtensor["local_offsets"],
                    ):
                        shard_size = tensor.size()
                        spliced_tensor = state_dict[key][
                            shard_offset[0] : shard_offset[0] + shard_size[0],
                            shard_offset[1] : shard_offset[1] + shard_size[1],
                        ]
                        local_shards.append(spliced_tensor)
                state_dict[key] = (
                    torch.empty(0)
                    if not local_shards
                    else (
                        _concatenate_tensors_on_cpu(local_shards, dim=0)
                        if self._checkpoint_load_concat_on_cpu and len(local_shards) > 1
                        else torch.cat(local_shards, dim=0)
                    )
                )
            else:
                raise RuntimeError(
                    f"Unexpected state_dict key type {type(state_dict[key])} found for {key}"
                )

        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            # pyrefly: ignore [not-callable]
            lookup.purge()

    def _initialize_torch_state(self, skip_registering: bool = False) -> None:  # noqa
        """
        This provides consistency between this class and the EmbeddingBagCollection's
        nn.Module API calls (state_dict, named_modules, etc)

        Args:
            skip_registering (bool): If True, skips registering state_dict hooks. This is useful
                for dynamic sharding where the state_dict hooks do not need to be
                reregistered when being resharded. Default is False.

        """
        self.embedding_bags: nn.ModuleDict = nn.ModuleDict()
        for table_name in self._table_names:
            self.embedding_bags[table_name] = nn.Module()

        self._model_parallel_name_to_local_shards = OrderedDict()
        self._model_parallel_name_to_shards_wrapper = OrderedDict()
        self._model_parallel_name_to_sharded_tensor = OrderedDict()
        self._model_parallel_name_to_dtensor = OrderedDict()

        _model_parallel_name_to_compute_kernel: Dict[str, str] = {}
        for (
            table_name,
            parameter_sharding,
        ) in self.module_sharding_plan.items():
            if parameter_sharding.sharding_type == ShardingType.DATA_PARALLEL.value:
                continue
            _model_parallel_name_to_compute_kernel[table_name] = (
                parameter_sharding.compute_kernel
            )
            if parameter_sharding.compute_kernel in _NO_TORCH_STATE_COMPUTE_KERNELS:
                # Skip state_dict handling for CUSTOMIZED_KERNEL, this should be implemented
                # in child class for the CUSTOMIZED_KERNEL. A quant_uvm table has no
                # state dict entry (see QuantUvmServingGate).
                continue
            self._model_parallel_name_to_local_shards[table_name] = []
            self._model_parallel_name_to_shards_wrapper[table_name] = OrderedDict(
                [("local_tensors", []), ("local_offsets", []), ("local_sizes", [])]
            )

        self._name_to_table_size = {}
        for table in self._embedding_bag_configs:
            self._name_to_table_size[table.name] = (
                table.num_embeddings,
                table.embedding_dim,
            )

        for lookup, sharding in zip(self._lookups, self._embedding_shardings):
            if isinstance(sharding, DpPooledEmbeddingSharding):
                # mark_data_parallel_skip_grad_sync modules are never wrapped.
                while isinstance(lookup, DistributedDataParallel):
                    lookup = lookup.module
            else:
                # save local_shards for transforming MP params to DTensor
                for key, v in lookup.state_dict().items():
                    table_name = key[: -len(".weight")]
                    if (
                        _model_parallel_name_to_compute_kernel[table_name]
                        in _NO_TORCH_STATE_COMPUTE_KERNELS
                    ):
                        continue
                    if isinstance(v, DTensor):
                        shards_wrapper = self._model_parallel_name_to_shards_wrapper[
                            table_name
                        ]
                        local_shards_wrapper = v._local_tensor
                        shards_wrapper["local_tensors"].extend(
                            # pyrefly: ignore [missing-attribute]
                            local_shards_wrapper.local_shards()
                        )
                        shards_wrapper["local_offsets"].extend(
                            # pyrefly: ignore [missing-attribute]
                            local_shards_wrapper.local_offsets()
                        )
                        shards_wrapper["local_sizes"].append(
                            local_shards_wrapper.size()
                        )
                        shards_wrapper["global_size"] = v.size()
                        shards_wrapper["global_stride"] = v.stride()
                        shards_wrapper["placements"] = v.placements
                    elif isinstance(v, ShardedTensor):
                        # for virtual table, we only populate the shardedTensor for Embedding Table during
                        # initial state_dict calls, skip weight id and bucket tensor
                        self._model_parallel_name_to_local_shards[table_name].extend(
                            v.local_shards()
                        )
            for table_name, tbe_slice in cast(
                GroupedPooledEmbeddingsLookup, lookup
            ).named_parameters_by_table():
                # for virtual table, currently we don't expose id tensor and bucket tensor
                # because they are not updated in real time, and they are created on the fly
                # whenever state_dict is called
                # reference: ƒbgs _gen_named_parameters_by_table_ssd_pmt
                self.embedding_bags[table_name].register_parameter("weight", tbe_slice)

        for table_name in self._model_parallel_name_to_local_shards.keys():
            local_shards = self._model_parallel_name_to_local_shards[table_name]
            shards_wrapper_map = self._model_parallel_name_to_shards_wrapper[table_name]
            # for shards that don't exist on this rank, register with empty tensor
            if not hasattr(self.embedding_bags[table_name], "weight"):
                self.embedding_bags[table_name].register_parameter(
                    "weight", nn.Parameter(torch.empty(0))
                )
                if (
                    _model_parallel_name_to_compute_kernel[table_name]
                    != EmbeddingComputeKernel.DENSE.value
                ):
                    #  `_in_backward_optimizers`.
                    #  `_in_backward_optimizers`.
                    # pyrefly: ignore [bad-argument-type, missing-attribute]
                    self.embedding_bags[table_name].weight._in_backward_optimizers = [
                        EmptyFusedOptimizer()
                    ]

            if self._output_dtensor:
                assert _model_parallel_name_to_compute_kernel[table_name] not in {
                    EmbeddingComputeKernel.KEY_VALUE.value
                }
                if shards_wrapper_map["local_tensors"]:
                    self._model_parallel_name_to_dtensor[table_name] = (
                        DTensor.from_local(
                            # pyrefly: ignore [no-matching-overload]
                            local_tensor=LocalShardsWrapper(
                                local_shards=shards_wrapper_map["local_tensors"],
                                local_offsets=shards_wrapper_map["local_offsets"],
                                logical_size=get_combined_local_size(
                                    shards_wrapper_map["local_sizes"]
                                ),
                            ),
                            device_mesh=self._env.device_mesh,
                            placements=shards_wrapper_map["placements"],
                            shape=shards_wrapper_map["global_size"],
                            stride=shards_wrapper_map["global_stride"],
                            run_check=False,
                        )
                    )
                else:
                    shape, stride = create_global_tensor_shape_stride_from_metadata(
                        none_throws(self.module_sharding_plan[table_name]),
                        (
                            self._env.node_group_size
                            if isinstance(self._env, ShardingEnv2D)
                            else get_local_size(self._env.world_size)
                        ),
                    )
                    # empty shard case
                    self._model_parallel_name_to_dtensor[table_name] = (
                        DTensor.from_local(
                            # pyrefly: ignore [no-matching-overload]
                            local_tensor=LocalShardsWrapper(
                                local_shards=[],
                                local_offsets=[],
                            ),
                            device_mesh=self._env.device_mesh,
                            run_check=False,
                            shape=shape,
                            stride=stride,
                        )
                    )
            else:
                # created ShardedTensors once in init, use in post_state_dict_hook
                # note: at this point kvstore backed tensors don't own valid snapshots, so no read
                # access is allowed on them.

                if self._table_name_to_config[table_name].use_virtual_table:
                    # virtual table size will be recalculated before checkpointing. Here we cannot
                    # use sharding spec to build tensor metadata which will exceed the checkpoint capacity limit
                    self._model_parallel_name_to_sharded_tensor[table_name] = (
                        ShardedTensor._init_from_local_shards(
                            local_shards,
                            (
                                [
                                    # assuming virtual table only supports rw sharding for now
                                    # When backend return whole row, need to respect dim(1)
                                    # otherwise will see shard dim exceeded tensor dim error
                                    (
                                        0
                                        if dim == 0
                                        else (
                                            local_shards[0].metadata.shard_sizes[1]
                                            if dim == 1
                                            else dim_size
                                        )
                                    )
                                    for dim, dim_size in enumerate(
                                        self._name_to_table_size[table_name]
                                    )
                                ]
                            ),
                            process_group=(
                                self._env.sharding_pg
                                if isinstance(self._env, ShardingEnv2D)
                                else self._env.process_group
                            ),
                        )
                    )
                else:
                    # create ShardedTensor from local shards and metadata avoding all_gather collective
                    sharding_spec = none_throws(
                        self.module_sharding_plan[table_name].sharding_spec
                    )

                    tensor_properties = TensorProperties(
                        dtype=(
                            data_type_to_dtype(
                                self._table_name_to_config[table_name].data_type
                            )
                        ),
                        # Set grad-ness so ShardedTensor init does not reject an
                        # unfused (autograd-trained) kernel whose shard is a
                        # grad-requiring nn.Parameter.
                        requires_grad=(
                            _model_parallel_name_to_compute_kernel[table_name]
                            in {
                                EmbeddingComputeKernel.UNFUSED_TPU.value,
                            }
                        ),
                    )

                    sharded_tensor_metadata = sharding_spec.build_metadata(
                        tensor_sizes=self._name_to_table_size[table_name],
                        tensor_properties=tensor_properties,
                    )
                    if local_shards and _any_weights_off_plan_device(self):
                        align_shards_metadata_to_device(
                            sharded_tensor_metadata, local_shards[0].tensor.device
                        )

                    # Use global_rank: torch core's assert in
                    # ShardedTensor._init_from_local_shards_and_global_metadata
                    # compares placement.rank() against dist.get_rank() (global).
                    if isinstance(self._env, ShardingEnv2D):
                        my_global_rank = self._env.global_rank
                        expected_for_this_rank = sum(
                            1
                            for sm in sharded_tensor_metadata.shards_metadata
                            if sm.placement is not None
                            and sm.placement.rank() == my_global_rank
                        )
                        if len(local_shards) != expected_for_this_rank:
                            logger.warning(
                                "[2d-sharding-diag] shard_count_mismatch table=%s global_rank=%d (see Scuba torchrec_event_logging)",
                                table_name,
                                my_global_rank,
                            )
                            EventLoggingHandler.log_event(
                                component=TorchrecComponent.SHARDER.value,
                                event_name="EmbeddingBagCollectionSharder.2d_diag.shard_count_mismatch",
                                event_type=EventType.INFO,
                                metadata={
                                    "table_name": table_name,
                                    "local_shards": str(len(local_shards)),
                                    "expected_for_this_rank": str(
                                        expected_for_this_rank
                                    ),
                                    "total_metadata_shards": str(
                                        len(sharded_tensor_metadata.shards_metadata)
                                    ),
                                    "global_rank": str(my_global_rank),
                                    "sharding_pg_rank": str(self._env.rank),
                                    "sharding_pg_size": str(self._env.world_size),
                                    "global_world_size": str(
                                        self._env.global_world_size
                                    ),
                                },
                            )

                    try:
                        self._model_parallel_name_to_sharded_tensor[table_name] = (
                            ShardedTensor._init_from_local_shards_and_global_metadata(
                                local_shards=local_shards,
                                sharded_tensor_metadata=sharded_tensor_metadata,
                                process_group=(
                                    self._env.sharding_pg
                                    if isinstance(self._env, ShardingEnv2D)
                                    else self._env.process_group
                                ),
                            )
                        )
                    except RuntimeError as e:
                        raise RuntimeError(
                            f"Failed to initialize sharded tensor for table '{table_name}': {e}"
                        ) from e

        def extract_sharded_kvtensors(
            module: ShardedEmbeddingBagCollection,
        ) -> OrderedDict[str, ShardedTensor]:
            # retrieve all kvstore backed tensors
            ret = OrderedDict()
            for (
                table_name,
                sharded_t,
            ) in module._model_parallel_name_to_sharded_tensor.items():
                if _model_parallel_name_to_compute_kernel[table_name] in {
                    EmbeddingComputeKernel.KEY_VALUE.value,
                    EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
                    EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                }:
                    ret[table_name] = sharded_t
            return ret

        def post_state_dict_hook(
            module: ShardedEmbeddingBagCollection,
            destination: Dict[str, torch.Tensor],
            prefix: str,
            _local_metadata: Dict[str, Any],
        ) -> None:
            # Adjust dense MP
            for (
                table_name,
                sharded_t,
            ) in module._model_parallel_name_to_sharded_tensor.items():
                destination_key = f"{prefix}embedding_bags.{table_name}.weight"
                destination[destination_key] = sharded_t
            for (
                table_name,
                d_tensor,
            ) in module._model_parallel_name_to_dtensor.items():
                destination_key = f"{prefix}embedding_bags.{table_name}.weight"
                destination[destination_key] = d_tensor

            # kvstore backed tensors do not have a valid backing snapshot at this point. Fill in a valid
            # snapshot for read access.
            sharded_kvtensors = extract_sharded_kvtensors(module)
            if len(sharded_kvtensors) == 0:
                return

            sharded_kvtensors_copy = copy.deepcopy(sharded_kvtensors)
            virtual_table_sharded_t_map: Optional[
                Dict[str, Tuple[ShardedTensor, ShardedTensor]]
            ] = None
            for lookup, sharding in zip(module._lookups, module._embedding_shardings):
                if not isinstance(sharding, DpPooledEmbeddingSharding):
                    for (
                        table_name,
                        weights_t,
                        weight_ids_sharded_t,
                        id_cnt_per_bucket_sharded_t,
                        metadata_sharded_t,
                        # pyrefly: ignore [not-callable]
                    ) in lookup.get_named_split_embedding_weights_snapshot():
                        assert table_name in sharded_kvtensors_copy
                        if self._table_name_to_config[table_name].use_virtual_table:
                            assert isinstance(weights_t, ShardedTensor)
                            if virtual_table_sharded_t_map is None:
                                virtual_table_sharded_t_map = {}
                            assert (
                                weight_ids_sharded_t is not None
                                and id_cnt_per_bucket_sharded_t is not None
                            )
                            # The logic here assumes there is only one shard per table on any particular rank
                            # if there are cases each rank has >1 shards, we need to update here accordingly
                            sharded_kvtensors_copy[table_name] = weights_t
                            # pyrefly: ignore [unsupported-operation]
                            virtual_table_sharded_t_map[table_name] = (
                                weight_ids_sharded_t,
                                id_cnt_per_bucket_sharded_t,
                                metadata_sharded_t,
                            )
                        else:
                            assert isinstance(weights_t, PartiallyMaterializedTensor)
                            assert (
                                weight_ids_sharded_t is None
                                and id_cnt_per_bucket_sharded_t is None
                                and metadata_sharded_t is None
                            )
                            # The logic here assumes there is only one shard per table on any particular rank
                            # if there are cases each rank has >1 shards, we need to update here accordingly
                            sharded_kvtensors_copy[table_name].local_shards()[
                                0
                                # pyrefly: ignore [bad-assignment]
                            ].tensor = weights_t

            def update_destination(
                table_name: str,
                tensor_name: str,
                destination: Dict[str, torch.Tensor],
                value: torch.Tensor,
            ) -> None:
                destination_key = f"{prefix}embedding_bags.{table_name}.{tensor_name}"
                destination[destination_key] = value

            for (
                table_name,
                sharded_kvtensor,
            ) in sharded_kvtensors_copy.items():
                update_destination(table_name, "weight", destination, sharded_kvtensor)
                if (
                    virtual_table_sharded_t_map
                    and table_name in virtual_table_sharded_t_map
                ):
                    update_destination(
                        table_name,
                        "weight_id",
                        destination,
                        virtual_table_sharded_t_map[table_name][0],
                    )
                    update_destination(
                        table_name,
                        "bucket",
                        destination,
                        virtual_table_sharded_t_map[table_name][1],
                    )
                    # pyrefly: ignore [bad-index]
                    if virtual_table_sharded_t_map[table_name][2] is not None:
                        update_destination(
                            table_name,
                            "metadata",
                            destination,
                            # pyrefly: ignore [bad-index]
                            virtual_table_sharded_t_map[table_name][2],
                        )

        def _post_load_state_dict_hook(
            module: "ShardedEmbeddingBagCollection",
            incompatible_keys: _IncompatibleKeys,
        ) -> None:
            if incompatible_keys.missing_keys:
                # has to remove the key inplace
                for skip_key in module._skip_missing_weight_key:
                    if skip_key in incompatible_keys.missing_keys:
                        incompatible_keys.missing_keys.remove(skip_key)

        if not skip_registering:
            self.register_state_dict_pre_hook(self._pre_state_dict_hook)
            self._register_state_dict_hook(post_state_dict_hook)
            self._register_load_state_dict_pre_hook(
                self._pre_load_state_dict_hook, with_module=True
            )
            self.register_load_state_dict_post_hook(_post_load_state_dict_hook)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self._device and self._device.type == "meta":
            return

        # Initialize embedding bags weights with init_fn
        for table_config in self._embedding_bag_configs:
            if self.module_sharding_plan[table_config.name].compute_kernel in {
                EmbeddingComputeKernel.KEY_VALUE.value,
                EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.QUANT_UVM.value,
            }:
                continue
            assert table_config.init_fn is not None
            param = self.embedding_bags[f"{table_config.name}"].weight
            if param.data.dtype in [torch.float8_e4m3fn, torch.float8_e5m2]:
                # pyrefly: ignore [no-matching-overload]
                tmp_param = torch.zeros(param.shape, device=param.device)
                # pyrefly: ignore [missing-attribute]
                table_config.init_fn(tmp_param).to(param.data.dtype)
                # pyrefly: ignore [not-callable]
                param.data.copy_(tmp_param)
            else:
                # pyrefly: ignore [bad-argument-type]
                table_config.init_fn(param)

            sharding_type = self.module_sharding_plan[table_config.name].sharding_type
            if sharding_type == ShardingType.DATA_PARALLEL.value:
                pg = self._env.process_group
                with torch.no_grad():
                    src = dist.get_global_rank(pg, 0) if pg is not None else 0
                    #  `Union[Module, Tensor]`.
                    # pyrefly: ignore [bad-argument-type]
                    dist.broadcast(param.data, src=src, group=pg)

    def _create_input_dist(
        self,
        input_feature_names: List[str],
    ) -> None:
        feature_names: List[str] = []
        for sharding in self._embedding_shardings:
            self._input_dists.append(sharding.create_input_dist())
            feature_names.extend(sharding.feature_names())
            self._feature_splits.append(len(sharding.feature_names()))

        if feature_names == input_feature_names:
            self._has_features_permute = False
        else:
            for f in feature_names:
                self._features_order.append(input_feature_names.index(f))
            self.register_buffer(
                "_features_order_tensor",
                torch.tensor(
                    self._features_order, device=self._device, dtype=torch.int32
                ),
                persistent=False,
            )

    def _init_mean_pooling_callback(
        self,
        input_feature_names: List[str],
        inverse_indices: Optional[Tuple[List[str], torch.Tensor]],
    ) -> None:
        # account for shared features
        feature_names: List[str] = [
            feature_name
            for sharding in self._embedding_shardings
            for feature_name in sharding.feature_names()
        ]

        for i, key in enumerate(feature_names):
            if key not in self._kjt_key_indices:  # index of first occurence
                self._kjt_key_indices[key] = i

        keyed_tensor_ordering = []
        for key in self._embedding_names:
            if "@" in key:
                key = key.split("@")[0]
            keyed_tensor_ordering.append(self._kjt_key_indices[key])
        self._kt_key_ordering = torch.tensor(keyed_tensor_ordering, device=self._device)

        # One entry per output embedding (KeyedTensor key): only RW / TWRW / GRID
        # MEAN embeddings are pooled as SUM by the lookup and need the divisor.
        embedding_name_to_table: Dict[str, str] = {}
        for config, names in zip(
            self._embedding_bag_configs,
            get_embedding_names_by_table(self._embedding_bag_configs),
        ):
            for name in names:
                embedding_name_to_table[name] = config.name
        self._rs_mean_embedding_mask = torch.tensor(
            [
                embedding_name_to_table[name] in self._rs_mean_table_names
                for name in self._embedding_names
            ],
            dtype=torch.bool,
            device=self._device,
        )

        if inverse_indices:
            key_to_inverse_index = {
                name: i for i, name in enumerate(inverse_indices[0])
            }
            self._kjt_inverse_order = torch.tensor(
                [key_to_inverse_index[key] for key in feature_names],
                device=self._device,
            )

    def _softcopy_lookups(self) -> List[nn.Module]:
        old_modules: List[nn.Module] = [lookup for lookup in self._lookups]
        self._lookups.clear()
        return old_modules

    def _create_lookups(
        self,
    ) -> None:
        for sharding in self._embedding_shardings:
            self._lookups.append(sharding.create_lookup())

    def _create_output_dist(self) -> None:
        embedding_shard_metadata: List[Optional[ShardMetadata]] = []
        for sharding in self._embedding_shardings:
            self._output_dists.append(sharding.create_output_dist(device=self._device))
            self._embedding_names.extend(sharding.embedding_names())
            self._embedding_dims.extend(sharding.embedding_dims())
            self._uncombined_embedding_names.extend(
                sharding.uncombined_embedding_names()
            )
            self._uncombined_embedding_dims.extend(sharding.uncombined_embedding_dims())
            embedding_shard_metadata.extend(sharding.embedding_shard_metadata())
        self._dim_per_key = torch.tensor(self._embedding_dims, device=self._device)

        embedding_shard_offsets: List[int] = [
            meta.shard_offsets[1] if meta is not None else 0
            for meta in embedding_shard_metadata
        ]
        embedding_name_order: Dict[str, int] = {}
        for i, name in enumerate(self._uncombined_embedding_names):
            embedding_name_order.setdefault(name, i)

        permute_indices = sorted(
            range(len(self._uncombined_embedding_names)),
            key=lambda i: (
                embedding_name_order[self._uncombined_embedding_names[i]],
                embedding_shard_offsets[i],
            ),
        )

        self._permute_op: Callable[[torch.Tensor], torch.Tensor]
        if self._device is not None and self._device.type == "tpu":
            self._permute_op = build_tpu_permute(
                self._uncombined_embedding_dims, permute_indices, self._device
            )
        else:
            self._permute_op = PermutePooledEmbeddings(
                self._uncombined_embedding_dims, permute_indices, self._device
            )

    def _update_output_dist(self) -> None:
        """
        This function is only used in update update_shards
        """
        embedding_shard_metadata: List[Optional[ShardMetadata]] = []
        # TODO: Optimize to only go through embedding shardings with new ranks
        self._output_dists: List[nn.Module] = []
        self._embedding_names: List[str] = []
        self._embedding_dims: List[int] = []
        self._uncombined_embedding_names: List[str] = []
        self._uncombined_embedding_dims: List[int] = []
        for sharding in self._embedding_shardings:
            # TODO: if sharding type of table completely changes, need to regenerate everything
            self._embedding_names.extend(sharding.embedding_names())
            self._output_dists.append(sharding.create_output_dist(device=self._device))
            embedding_shard_metadata.extend(sharding.embedding_shard_metadata())
            self._embedding_dims.extend(sharding.embedding_dims())
            self._uncombined_embedding_names.extend(
                sharding.uncombined_embedding_names()
            )
            self._uncombined_embedding_dims.extend(sharding.uncombined_embedding_dims())

        embedding_shard_offsets: List[int] = [
            meta.shard_offsets[1] if meta is not None else 0
            for meta in embedding_shard_metadata
        ]
        embedding_name_order: Dict[str, int] = {}
        for i, name in enumerate(self._uncombined_embedding_names):
            embedding_name_order.setdefault(name, i)

        permute_indices = sorted(
            range(len(self._uncombined_embedding_names)),
            key=lambda i: (
                embedding_name_order[self._uncombined_embedding_names[i]],
                embedding_shard_offsets[i],
            ),
        )

        self._permute_op: Callable[[torch.Tensor], torch.Tensor]
        if self._device is not None and self._device.type == "tpu":
            self._permute_op = build_tpu_permute(
                self._uncombined_embedding_dims, permute_indices, self._device
            )
        else:
            self._permute_op = PermutePooledEmbeddings(
                self._uncombined_embedding_dims, permute_indices, self._device
            )

    def _create_inverse_indices_permute_indices(
        self, inverse_indices: Optional[Tuple[List[str], torch.Tensor]]
    ) -> None:
        assert (
            inverse_indices is not None
        ), "inverse indices must be provided from KJT if using variable batch size per feature."
        index_per_name = {name: i for i, name in enumerate(inverse_indices[0])}
        permute_indices = [
            index_per_name[name.split("@")[0]]
            for name in self._uncombined_embedding_names
        ]
        if len(permute_indices) != len(index_per_name) or permute_indices != sorted(
            permute_indices
        ):
            self._inverse_indices_permute_indices = _pin_and_move(
                torch.tensor(permute_indices),
                inverse_indices[1].device,
            )

    def _is_optimizer_enabled(
        self,
        has_local_optimizer: bool,
        env: ShardingEnv,
        device: Optional[torch.device],
    ) -> bool:
        flag = torch.tensor(
            [has_local_optimizer], dtype=torch.uint8, device=device
        )  # example: True
        # Reduce with MAX to check if any process has True
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=env.process_group)
        return bool(flag.item())

    # pyrefly: ignore [bad-override]
    def input_dist(
        self,
        ctx: EmbeddingBagCollectionContext,
        features: Union[KeyedJaggedTensor, TensorDict],
    ) -> Awaitable[Awaitable[KJTList]]:
        """
        This is the main API called in train_pipeline where we want to do the input_dist
        in advance
        """
        if isinstance(features, TensorDict):
            # pyrefly: ignore
            feature_keys = list(features.keys())
            if len(self._features_order) > 0:
                feature_keys = [feature_keys[i] for i in self._features_order]
                self._has_features_permute = False  # feature_keys are in order
            # pyrefly: ignore [bad-argument-type]
            features = maybe_td_to_kjt(features, feature_keys)
        # On every rank, before any collective.
        self._check_quant_uvm_servable()
        ctx.variable_batch_per_feature = features.variable_stride_per_key()
        ctx.inverse_indices = features.inverse_indices_or_none()

        if self._has_uninitialized_input_dist:
            logger.info("Validating input features...")
            validate_keyed_jagged_tensor(features, self._embedding_bag_configs)

            self._create_input_dist(features.keys())
            self._has_uninitialized_input_dist = False
            if ctx.variable_batch_per_feature:
                self._create_inverse_indices_permute_indices(ctx.inverse_indices)
            if self._has_mean_pooling_callback:
                self._init_mean_pooling_callback(features.keys(), ctx.inverse_indices)

        with torch.no_grad():
            if self._has_features_permute:
                original_features = features
                features = features.permute(
                    self._features_order,
                    #  but got `Union[Module, Tensor]`.
                    # pyrefly: ignore [bad-argument-type]
                    self._features_order_tensor,
                )
                if self._free_features_storage_early:
                    # Defer clearing original KJT tensor storage until after
                    # all pipelined modules' input_dist calls complete, to
                    # avoid freeing shared features that other modules need.
                    ctx.early_releasable_inputs.append(original_features)
            if self._has_mean_pooling_callback:
                ctx.divisor = _create_mean_pooling_divisor(
                    lengths=features.lengths(),
                    stride=features.stride(),
                    keys=features.keys(),
                    offsets=features.offsets(),
                    pooling_type_to_rs_features=self._pooling_type_to_rs_features,
                    stride_per_key=features.stride_per_key(),
                    # pyrefly: ignore [bad-argument-type]
                    dim_per_key=self._dim_per_key,
                    embedding_names=self._embedding_names,
                    embedding_dims=self._embedding_dims,
                    variable_batch_per_feature=ctx.variable_batch_per_feature,
                    # pyrefly: ignore [bad-argument-type]
                    kjt_inverse_order=self._kjt_inverse_order,
                    kjt_key_indices=self._kjt_key_indices,
                    # pyrefly: ignore [bad-argument-type]
                    kt_key_ordering=self._kt_key_ordering,
                    inverse_indices=ctx.inverse_indices,
                    weights=features.weights_or_none(),
                    rs_mean_embedding_mask=self._rs_mean_embedding_mask,
                )

            features_by_shards = features.split(
                self._feature_splits,
            )
            features_by_shards = may_collect_feature_scores(
                features_by_shards,
                self._enabled_feature_score_auto_collection,
                self._sharding_type_feature_score_mapping,
            )
            awaitables = []
            for input_dist, features_by_shard, sharding_type in zip(
                self._input_dists,
                features_by_shards,
                self._sharding_types,
            ):
                with maybe_annotate_embedding_event(
                    EmbeddingEvent.KJT_SPLITS_DIST,
                    self._module_fqn,
                    sharding_type,
                ):
                    awaitables.append(input_dist(features_by_shard))

                ctx.sharding_contexts.append(
                    EmbeddingShardingContext(
                        batch_size_per_feature_pre_a2a=features_by_shard.stride_per_key(),
                        variable_batch_per_feature=features_by_shard.variable_stride_per_key(),
                    )
                )
            return KJTListSplitsAwaitable(
                awaitables, ctx, self._module_fqn, self._sharding_types
            )

    def compute(
        self,
        ctx: EmbeddingBagCollectionContext,
        dist_input: KJTList,
    ) -> List[torch.Tensor]:
        """
        this function is not used in general practice, it's only called by the base class
        ShardedModule.compute_and_output_dist to do the basic function
        """
        self._check_quant_uvm_servable()
        return [lookup(features) for lookup, features in zip(self._lookups, dist_input)]

    def output_dist(
        self,
        ctx: EmbeddingBagCollectionContext,
        output: List[torch.Tensor],
    ) -> LazyAwaitable[KeyedTensor]:
        batch_size_per_feature_pre_a2a = []
        awaitables = []
        for dist, sharding_context, embeddings in zip(
            self._output_dists,
            ctx.sharding_contexts,
            output,
        ):
            awaitables.append(dist(embeddings, sharding_context))
            if sharding_context:
                batch_size_per_feature_pre_a2a.extend(
                    sharding_context.batch_size_per_feature_pre_a2a
                )

        if ctx.variable_batch_per_feature:
            assert (
                ctx.inverse_indices is not None
            ), "inverse indices must be provided from KJT if using variable batch size per feature."
            awaitable = VariableBatchEmbeddingBagCollectionAwaitable(
                awaitables=awaitables,
                inverse_indices=ctx.inverse_indices,
                inverse_indices_permute_indices=self._inverse_indices_permute_indices,
                batch_size_per_feature_pre_a2a=batch_size_per_feature_pre_a2a,
                uncombined_embedding_dims=self._uncombined_embedding_dims,
                embedding_names=self._embedding_names,
                embedding_dims=self._embedding_dims,
                permute_op=self._permute_op,
            )
        else:
            awaitable = EmbeddingBagCollectionAwaitable(
                awaitables=awaitables,
                embedding_dims=self._embedding_dims,
                embedding_names=self._embedding_names,
            )

        # register callback if there are features that need mean pooling
        if self._has_mean_pooling_callback:
            awaitable.callbacks.append(
                # pyrefly: ignore [bad-argument-type]
                partial(_apply_mean_pooling, divisor=ctx.divisor)
            )

        return awaitable

    def _compute_and_output_dist_per_sharding(
        self,
        index: int,
        features: KeyedJaggedTensor,
        sharding_context: Optional[EmbeddingShardingContext],
        resize_awaitables: List[Awaitable[torch.Tensor]],
    ) -> Awaitable[torch.Tensor]:
        lookup = self._lookups[index]
        dist = self._output_dists[index]
        sharding_type = self._sharding_types[index]

        with maybe_annotate_embedding_event(
            EmbeddingEvent.LOOKUP,
            self._module_fqn,
            sharding_type,
        ):
            # with fully sharded 2D enabled, it returns an awaitable for the reduce scatter and resize operation
            embs = lookup(features)
            # Ensure Triton kernels complete before NCCL collectives.
            # This is needed because Triton kernels run asynchronously and NCCL may
            # use a separate stream. The wait_for_forward() method synchronizes via
            # CUDA events recorded after the Triton kernel completes.
            if hasattr(lookup, "wait_for_forward"):
                # pyrefly: ignore[not-callable]: `wait_for_forward` is dynamically checked
                lookup.wait_for_forward()
            if MemoryStashingManager.is_enabled():
                stash_result = MemoryStashingManager.stash_embedding_weights(
                    lookup, caller=self.__class__.__name__
                )
                if stash_result is not None:
                    await_restore, _, _execute_stash = stash_result
                    embs.register_hook(await_restore)
            if hasattr(lookup, "get_resize_awaitables"):
                # pyrefly: ignore [not-callable]
                resize_awaitables.extend(lookup.get_resize_awaitables())
            if self.post_lookup_tracker_fn is not None:
                self.post_lookup_tracker_fn(features, embs, self, None)

        with maybe_annotate_embedding_event(
            EmbeddingEvent.OUTPUT_DIST,
            self._module_fqn,
            sharding_type,
        ):
            awaitable = dist(embs, sharding_context)
            if self.post_odist_tracker_fn is not None:
                self.post_odist_tracker_fn()

        return awaitable

    def compute_and_output_dist(
        self, ctx: EmbeddingBagCollectionContext, input: KJTList
    ) -> LazyAwaitable[KeyedTensor]:
        """Run lookup and output distribution for every sharding.

        When `ctx.defer_dp_lookup` is set, the returned lazy awaitable holds the
        data-parallel lookup until it is consumed. All other sharding lookups and
        output distributions start immediately.
        """
        # A batch whose input_dist ran before the gate closed must not run either.
        self._check_quant_uvm_servable()
        defer_dp = ctx.defer_dp_lookup and self._dp_index is not None
        batch_size_per_feature_pre_a2a: List[int] = []
        awaitables: List[Awaitable[torch.Tensor]] = []
        resize_awaitables: List[Awaitable[torch.Tensor]] = []

        # No usage of zip for dynamo
        for index in range(len(self._lookups)):
            sharding_context = ctx.sharding_contexts[index]
            features = input[index]

            if defer_dp and index == self._dp_index:
                awaitables.append(
                    DPLookupAwaitable(
                        partial(
                            self._compute_and_output_dist_per_sharding,
                            index,
                            features,
                            sharding_context,
                            resize_awaitables,
                        )
                    )
                )
            else:
                awaitables.append(
                    self._compute_and_output_dist_per_sharding(
                        index,
                        features,
                        sharding_context,
                        resize_awaitables,
                    )
                )

            if sharding_context:
                batch_size_per_feature_pre_a2a.extend(
                    sharding_context.batch_size_per_feature_pre_a2a
                )

        if ctx.variable_batch_per_feature:
            assert (
                ctx.inverse_indices is not None
            ), "inverse indices must be provided from KJT if using variable batch size per feature."
            awaitable = VariableBatchEmbeddingBagCollectionAwaitable(
                awaitables=awaitables,
                inverse_indices=ctx.inverse_indices,
                inverse_indices_permute_indices=self._inverse_indices_permute_indices,
                batch_size_per_feature_pre_a2a=batch_size_per_feature_pre_a2a,
                uncombined_embedding_dims=self._uncombined_embedding_dims,
                embedding_names=self._embedding_names,
                embedding_dims=self._embedding_dims,
                permute_op=self._permute_op,
                module_fqn=self._module_fqn,
                sharding_types=self._sharding_types,
                resize_awaitables=resize_awaitables,
            )
        else:
            awaitable = EmbeddingBagCollectionAwaitable(
                awaitables=awaitables,
                embedding_dims=self._embedding_dims,
                embedding_names=self._embedding_names,
                module_fqn=self._module_fqn,
                sharding_types=self._sharding_types,
                resize_awaitables=resize_awaitables,
            )

        # register callback if there are features that need mean pooling
        if self._has_mean_pooling_callback:
            awaitable.callbacks.append(
                # pyrefly: ignore [bad-argument-type]
                partial(_apply_mean_pooling, divisor=ctx.divisor)
            )

        return awaitable

    def update_shards(
        self,
        changed_sharding_params: EmbeddingModuleShardingPlan,  # NOTE: only delta
        env: ShardingEnv,
        device: Optional[torch.device],
    ) -> None:
        """
        Updates the sharded embedding module in place based on the changed_sharding_params,
        which contains the new ParameterSharding with different shard placements.

        This method handles resharding of embedding tables, optimizer state transfer,
        and updates the internal lookup and distribution modules to reflect the new sharding.

        Args:
            changed_sharding_params (Dict[str, ParameterSharding]): A dictionary mapping
                table names to their new parameter sharding configs. This should only
                contain shards/table names that need to be moved.
            env (ShardingEnv): The sharding environment.
            device (Optional[torch.device]): The device to place the updated module on.

        Returns:
            None
        Raises:
            RuntimeError: If DTensor output is enabled, as resharding is not yet supported for DTensor.
        """
        if env.output_dtensor:
            raise RuntimeError("We do not yet support DTensor for resharding yet")
            # pyrefly: ignore [unreachable]
            return

        current_state = self.state_dict()

        # Check if local optimizer state exists and is non-empty for all optimizers.
        has_local_optimizer = len(self._optim._optims) > 0 and all(
            len(i) > 0 for i in self._optim.state_dict()["state"].values()
        )

        # Communicate optimizer state across all ranks to ensure consistency.
        has_optimizer = self._is_optimizer_enabled(has_local_optimizer, env, device)

        # Save old lookup modules for cleanup.
        old_lookups: List[nn.Module] = self._softcopy_lookups()

        # Save old optimizer state if present.
        old_optimizer_state = self._optim.state_dict() if has_local_optimizer else None

        assert hasattr(self, "module_sharding_plan")
        current_module_sharding_plan = copy.deepcopy(self.module_sharding_plan)

        # Update the module sharding plan with the changed sharding parameters.
        update_module_sharding_plan(
            self, changed_sharding_params, self.sharding_type_to_sharding_infos
        )

        self._sharding_types: List[str] = list(
            self.sharding_type_to_sharding_infos.keys()
        )
        self._dp_index = self._find_dp_index()
        # TODO: Optimize to update only the changed embedding shardings

        # Recreate embedding sharding modules based on the new sharding infos.
        self._embedding_shardings: List[
            EmbeddingSharding[
                EmbeddingShardingContext,
                KeyedJaggedTensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = [
            self.create_embedding_bag_sharding(
                embedding_configs,
                env,
                device,
                permute_embeddings=True,
                qcomm_codecs_registry=self.qcomm_codecs_registry,
            )
            for embedding_configs in self.sharding_type_to_sharding_infos.values()
        ]

        # Reset input distribution and feature ordering.
        self._has_uninitialized_input_dist = True
        self._input_dists: List[nn.Module] = []
        self._features_order: List[int] = []
        self._feature_splits: List[int] = []

        self._create_lookups()
        self._update_output_dist()

        # Re-initialize torch state if in a distributed environment.
        if env.process_group and dist.get_backend(env.process_group) != "fake":
            self._initialize_torch_state(skip_registering=True)

        # Update optimizer to reflect new parameters.
        optims = []
        for lookup in self._lookups:
            for _, tbe_module in lookup.named_modules():
                if isinstance(tbe_module, FusedOptimizerModule):
                    # Modify param keys to match EmbeddingBagCollection
                    params: Mapping[str, Union[torch.Tensor, ShardedTensor]] = {}
                    for (
                        param_key,
                        weight,
                    ) in tbe_module.fused_optimizer.params.items():
                        # pyrefly: ignore [unsupported-operation]
                        params["embedding_bags." + param_key] = weight
                    tbe_module.fused_optimizer.params = params
                    optims.append(("", tbe_module.fused_optimizer))

        # pyrefly: ignore [bad-argument-type]
        self._optim: CombinedOptimizer = CombinedOptimizer(optims)
        new_state = self.state_dict()

        optimizer_state: Dict[str, Dict[str, Dict[str, Any]]] = self._optim.state_dict()

        # Prepare and execute communication operations for state transfer.
        shard_keys = list(changed_sharding_params.keys())
        comms_op: Dict[CommStrategy, List[CommP2PMetadata]] = {}
        reqs: List[Tuple[dist.Work, CommP2PMetadata]] = []
        # Pipeline for communication and computation overlapping
        # move shards of current table while loading next table shards for communiucation
        for i, (shard_name, nxt_shard_name) in enumerate(
            zip_longest(shard_keys, shard_keys[1:])
        ):
            if i == 0:
                # Prepare communication P2P operations
                comms_op = prepare_comm_ops(
                    module_sharding_plan=current_module_sharding_plan,
                    current_state_dict=current_state,
                    new_state_dict=new_state,
                    changed_sharding_params=changed_sharding_params,
                    shard_name=shard_name,
                    env=env,
                    current_opt_state=old_optimizer_state,
                    new_opt_state=optimizer_state,
                    extend_shard_name=self.extend_shard_name,
                    has_optimizer=has_optimizer,
                )

            if comms_op:
                # call underlying batch_isend_irecv primitives
                reqs = transfer_data(comms_op=comms_op)

            if nxt_shard_name:
                comms_op = prepare_comm_ops(
                    module_sharding_plan=current_module_sharding_plan,
                    current_state_dict=current_state,
                    new_state_dict=new_state,
                    changed_sharding_params=changed_sharding_params,
                    shard_name=nxt_shard_name,
                    env=env,
                    current_opt_state=old_optimizer_state,
                    new_opt_state=optimizer_state,
                    extend_shard_name=self.extend_shard_name,
                    has_optimizer=has_optimizer,
                )
            else:
                break
            # Update state and optimizer states
            update_state_dictionaries(
                reqs=reqs,
                old_optimizer_state=old_optimizer_state,
                new_optimizer_state=optimizer_state,
                old_state=current_state,
                new_state=new_state,
                changed_sharding_params=changed_sharding_params,
                extend_shard_name=self.extend_shard_name,
            )

        update_state_dictionaries(
            reqs=reqs,
            old_optimizer_state=old_optimizer_state,
            new_optimizer_state=optimizer_state,
            old_state=current_state,
            new_state=new_state,
            changed_sharding_params=changed_sharding_params,
            extend_shard_name=self.extend_shard_name,
            update_local=True,
        )

        # Clean up old lookup modules.
        for lookup in old_lookups:
            del lookup
        old_lookups.clear()
        self.load_state_dict(new_state, assign=True)
        if has_optimizer:
            self._optim.load_state_dict(optimizer_state)
        return

    def create_rocksdb_hard_link_snapshot(self) -> None:
        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            if hasattr(lookup, "create_rocksdb_hard_link_snapshot") and callable(
                # pyrefly: ignore [not-callable]
                lookup.create_rocksdb_hard_link_snapshot()
            ):
                # pyrefly: ignore [not-callable]
                lookup.create_rocksdb_hard_link_snapshot()

    @property
    def fused_optimizer(self) -> KeyedOptimizer:
        return self._optim

    def create_context(self) -> EmbeddingBagCollectionContext:
        return EmbeddingBagCollectionContext()

    @staticmethod
    def extend_shard_name(shard_name: str) -> str:
        return f"embedding_bags.{shard_name}.weight"

    @property
    def unsharded_module_type(self) -> Type[EmbeddingBagCollection]:
        return EmbeddingBagCollection


class EmbeddingBagCollectionSharder(BaseEmbeddingSharder[EmbeddingBagCollection]):
    """
    This implementation uses non-fused `EmbeddingBagCollection`
    """

    supports_fused_triton: bool = True
    supports_quant_uvm: bool = True

    @EventLoggingHandler.event_logger(TorchrecComponent.SHARDER)
    # pyrefly: ignore [bad-override]
    def shard(
        self,
        module: EmbeddingBagCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> ShardedEmbeddingBagCollection:
        return ShardedEmbeddingBagCollection(
            module=module,
            table_name_to_parameter_sharding=params,
            env=env,
            fused_params=self.fused_params,
            device=device,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            module_fqn=module_fqn,
            sharded_module_order_overwrite=self._sharded_module_order_overwrite,
        )

    def shardable_parameters(
        self, module: EmbeddingBagCollection
    ) -> Dict[str, nn.Parameter]:
        return {
            name.split(".")[0]: param
            for name, param in module.embedding_bags.named_parameters()
        }

    def key_value_l1_grouping_sharding_types(
        self, module: EmbeddingBagCollection
    ) -> Set[str]:
        return {ShardingType.TABLE_WISE.value, ShardingType.COLUMN_WISE.value}

    def key_value_grouped_configs_per_rank(
        self,
        module: EmbeddingBagCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
    ) -> List[List[GroupedEmbeddingConfig]]:
        """
        Builds the groups with `ShardedEmbeddingBagCollection`'s own
        `create_grouped_sharding_infos` and `create_embedding_bag_sharding`, as its
        constructor does, without building lookups or touching any weight. Like
        the constructor, it fills empty `feature_names` and the `optimizer` key of
        the parameters' `_optimizer_kwargs` in place, to the same values.
        """
        declared = self.key_value_l1_grouping_sharding_types(module)
        configs_per_rank: List[List[GroupedEmbeddingConfig]] = [
            [] for _ in range(env.world_size)
        ]
        for (
            sharding_type,
            sharding_infos,
        ) in ShardedEmbeddingBagCollection.create_grouped_sharding_infos(
            module, params, "embedding_bags.", self.fused_params
        ).items():
            if sharding_type not in declared:
                continue
            sharding = ShardedEmbeddingBagCollection.create_embedding_bag_sharding(
                sharding_infos, env, permute_embeddings=True
            )
            if not isinstance(sharding, BaseTwEmbeddingSharding):
                raise TypeError(
                    f"{sharding_type} sharding {type(sharding).__name__} does not expose its TBE groups"
                )
            for rank, configs in enumerate(
                sharding.grouped_embedding_configs_per_rank()
            ):
                configs_per_rank[rank].extend(
                    config
                    for config in configs
                    if config.compute_kernel == EmbeddingComputeKernel.KEY_VALUE
                )
        return configs_per_rank

    def reshard(
        self,
        sharded_module: ShardedEmbeddingBagCollection,
        changed_shard_to_params: EmbeddingModuleShardingPlan,
        env: ShardingEnv,
        device: Optional[torch.device] = None,
    ) -> ShardedEmbeddingBagCollection:
        """
        Updates the sharded module in place based on the changed_shard_to_params
        which contains the new ParameterSharding with different shard placements.

        Args:
            sharded_module (ShardedEmbeddingBagCollection): The module to update
            changed_shard_to_params (Dict[str, ParameterSharding]): A dictionary mapping
                table names to their new parameter sharding configs. This should only
                contain shards/table names that need to be moved
            env (ShardingEnv): The sharding environment
            device (Optional[torch.device]): The device to place the updated module on

        Returns:
            ShardedEmbeddingBagCollection: The updated sharded module
        """

        if len(changed_shard_to_params) > 0:
            sharded_module.update_shards(changed_shard_to_params, env, device)
        return sharded_module

    @property
    def module_type(self) -> Type[EmbeddingBagCollection]:
        return EmbeddingBagCollection

    @property
    def sharded_module_type(self) -> Type[ShardedEmbeddingBagCollection]:
        return ShardedEmbeddingBagCollection


class EmbeddingAwaitable(LazyAwaitable[torch.Tensor]):
    def __init__(
        self,
        awaitable: Awaitable[torch.Tensor],
    ) -> None:
        super().__init__()
        self._awaitable = awaitable

    def _wait_impl(self) -> torch.Tensor:
        embedding = self._awaitable.wait()
        return embedding


class ShardedEmbeddingBag(
    ShardedEmbeddingModule[
        KeyedJaggedTensor, torch.Tensor, torch.Tensor, NullShardedModuleContext
    ],
    FusedOptimizerModule,
):
    """
    Sharded implementation of `nn.EmbeddingBag`.
    This is part of the public API to allow for manual data dist pipelining.
    """

    def __init__(
        self,
        module: nn.EmbeddingBag,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        env: ShardingEnv,
        fused_params: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        # pyrefly: ignore [missing-attribute]
        super().__init__()

        assert (
            len(table_name_to_parameter_sharding) == 1
        ), "expect 1 table, but got len(table_name_to_parameter_sharding)"
        assert module.mode == "sum", "ShardedEmbeddingBag only supports sum pooling"

        self._dummy_embedding_table_name = "dummy_embedding_table_name"
        self._dummy_feature_name = "dummy_feature_name"
        self.parameter_sharding: ParameterSharding = next(
            iter(table_name_to_parameter_sharding.values())
        )
        embedding_table_config = EmbeddingTableConfig(
            num_embeddings=module.num_embeddings,
            embedding_dim=module.embedding_dim,
            name=self._dummy_embedding_table_name,
            feature_names=[self._dummy_feature_name],
            pooling=PoolingType.SUM,
            # We set is_weighted to True for now,
            # if per_sample_weights is None in forward(),
            # we could assign a all-one vector to per_sample_weights
            is_weighted=True,
            embedding_names=[self._dummy_feature_name],
        )

        if self.parameter_sharding.sharding_type == ShardingType.TABLE_WISE.value:
            # TODO: enable it with correct semantics, see T104397332
            raise RuntimeError(
                "table-wise sharding on a single EmbeddingBag is not supported yet"
            )

        self._embedding_sharding: EmbeddingSharding[
            EmbeddingShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor
        ] = self.create_embedding_bag_sharding(
            sharding_infos=[
                EmbeddingShardingInfo(
                    embedding_config=embedding_table_config,
                    param_sharding=self.parameter_sharding,
                    param=next(iter(module.parameters())),
                    fused_params=fused_params,
                ),
            ],
            env=env,
            device=device,
            permute_embeddings=True,
        )
        self._input_dist: nn.Module = self._embedding_sharding.create_input_dist()
        self._lookup: nn.Module = self._embedding_sharding.create_lookup()
        self._output_dist: nn.Module = self._embedding_sharding.create_output_dist()

        # Get all fused optimizers and combine them.
        optims = []
        # pyrefly: ignore
        for _, module in self._lookup.named_modules():
            if isinstance(module, FusedOptimizerModule):
                # modify param keys to match EmbeddingBag
                params: Mapping[str, Union[torch.Tensor, ShardedTensor]] = {}
                for param_key, weight in module.fused_optimizer.params.items():
                    # pyrefly: ignore [unsupported-operation]
                    params[param_key.split(".")[-1]] = weight
                module.fused_optimizer.params = params
                optims.append(("", module.fused_optimizer))
        # pyrefly: ignore [bad-argument-type]
        self._optim: CombinedOptimizer = CombinedOptimizer(optims)

    @classmethod
    def create_embedding_bag_sharding(
        cls,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        permute_embeddings: bool = False,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> EmbeddingSharding[
        EmbeddingShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor
    ]:
        return ShardedEmbeddingBagCollection.create_embedding_bag_sharding(
            sharding_infos=sharding_infos,
            env=env,
            device=device,
            permute_embeddings=permute_embeddings,
            qcomm_codecs_registry=qcomm_codecs_registry,
        )

    # pyrefly: ignore [bad-override]
    def input_dist(
        self,
        ctx: NullShardedModuleContext,
        input: Tensor,
        offsets: Optional[Tensor] = None,
        per_sample_weights: Optional[Tensor] = None,
    ) -> Awaitable[Awaitable[KeyedJaggedTensor]]:
        if per_sample_weights is None:
            per_sample_weights = torch.ones_like(input, dtype=torch.float)
        features = KeyedJaggedTensor(
            keys=[self._dummy_feature_name],
            values=input,
            offsets=offsets,
            weights=per_sample_weights,
        )
        return self._input_dist(features)

    def compute(
        self, ctx: NullShardedModuleContext, dist_input: KeyedJaggedTensor
    ) -> torch.Tensor:
        return self._lookup(dist_input)

    def output_dist(
        self, ctx: NullShardedModuleContext, output: torch.Tensor
    ) -> LazyAwaitable[torch.Tensor]:
        return EmbeddingAwaitable(
            awaitable=self._output_dist(output),
        )

    # pyrefly: ignore [bad-override]
    def state_dict(
        self,
        destination: Optional[Dict[str, Any]] = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> Dict[str, Any]:
        if destination is None:
            destination = OrderedDict()
            # pyrefly: ignore [missing-attribute]
            destination._metadata = OrderedDict()
        # pyrefly: ignore [no-matching-overload]
        lookup_state_dict = self._lookup.state_dict(None, "", keep_vars)
        # update key to match embeddingBag state_dict key
        for key, item in lookup_state_dict.items():
            new_key = prefix + key.split(".")[-1]
            destination[new_key] = item
        return destination

    # pyrefly: ignore
    def named_modules(
        self,
        memo: Optional[Set[nn.Module]] = None,
        prefix: str = "",
        remove_duplicate: bool = True,
    ) -> Iterator[Tuple[str, nn.Module]]:
        yield from [(prefix, self)]

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, nn.Parameter]]:
        # TODO: add remove_duplicate
        for name, parameter in self._lookup.named_parameters("", recurse):
            # update name to match embeddingBag parameter name
            yield append_prefix(prefix, name.split(".")[-1]), parameter

    def sharded_parameter_names(self, prefix: str = "") -> Iterator[str]:
        if self.parameter_sharding.sharding_type == ShardingType.DATA_PARALLEL.value:
            yield from []
        else:
            for name, _ in self._lookup.named_parameters(""):
                yield append_prefix(prefix, name.split(".")[-1])

    def named_buffers(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        # TODO: add remove_duplicate
        for name, buffer in self._lookup.named_buffers("", recurse):
            yield append_prefix(prefix, name.split(".")[-1]), buffer

    #  inconsistently.
    # pyrefly: ignore [bad-override]
    def load_state_dict(
        self,
        state_dict: "OrderedDict[str, torch.Tensor]",
        strict: bool = True,
    ) -> _IncompatibleKeys:
        missing_keys = []
        unexpected_keys = []
        # update key to match  embeddingBag state_dict key
        for key, value in state_dict.items():
            new_key = ".".join([self._dummy_embedding_table_name, key])
            state_dict[new_key] = value
            state_dict.pop(key)
        missing, unexpected = self._lookup.load_state_dict(
            state_dict,
            strict,
        )
        missing_keys.extend(missing)
        unexpected_keys.extend(unexpected)

        return _IncompatibleKeys(
            missing_keys=missing_keys, unexpected_keys=unexpected_keys
        )

    @property
    def fused_optimizer(self) -> KeyedOptimizer:
        return self._optim

    def create_context(self) -> NullShardedModuleContext:
        return NullShardedModuleContext()

    @property
    def unsharded_module_type(self) -> Type[nn.EmbeddingBag]:
        return nn.EmbeddingBag


class EmbeddingBagSharder(BaseEmbeddingSharder[nn.EmbeddingBag]):
    """
    This implementation uses non-fused `nn.EmbeddingBag`
    """

    @EventLoggingHandler.event_logger(TorchrecComponent.SHARDER)
    # pyrefly: ignore [bad-override]
    def shard(
        self,
        module: nn.EmbeddingBag,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> ShardedEmbeddingBag:
        return ShardedEmbeddingBag(module, params, env, self.fused_params, device)

    def shardable_parameters(self, module: nn.EmbeddingBag) -> Dict[str, nn.Parameter]:
        return {name: param for name, param in module.named_parameters()}

    @property
    def module_type(self) -> Type[nn.EmbeddingBag]:
        return nn.EmbeddingBag


def _create_mean_pooling_divisor(
    lengths: torch.Tensor,
    keys: List[str],
    offsets: torch.Tensor,
    stride: int,
    stride_per_key: List[int],
    dim_per_key: torch.Tensor,
    pooling_type_to_rs_features: Dict[str, List[str]],
    embedding_names: List[str],
    embedding_dims: List[int],
    variable_batch_per_feature: bool,
    kjt_inverse_order: torch.Tensor,
    kjt_key_indices: Dict[str, int],
    kt_key_ordering: torch.Tensor,
    inverse_indices: Optional[Tuple[List[str], torch.Tensor]] = None,
    weights: Optional[torch.Tensor] = None,
    rs_mean_embedding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Builds the divisor that `_apply_mean_pooling` applies to the whole output
    KeyedTensor. Only RW / TWRW / GRID MEAN embeddings are pooled as SUM by the
    lookup and get their bag length (or summed weights); every other embedding
    gets 1.

    `rs_mean_embedding_mask` has one entry per output embedding, in
    `embedding_names` order, so a feature shared by tables of different sharding
    or pooling types gets the right divisor for each of its embeddings. Without
    it, the divisor falls back to one value per feature.
    """
    with record_function("## ebc create mean pooling callback ##"):
        batch_size = (
            none_throws(inverse_indices)[1].size(dim=1)
            if variable_batch_per_feature
            else stride
        )

        if weights is not None:
            # if we have weights, lengths is the sum of weights by offsets for feature
            lengths = torch.ops.fbgemm.segment_sum_csr(1, offsets.int(), weights)

        if variable_batch_per_feature:
            inverse_indices = none_throws(inverse_indices)
            # pyrefly: ignore [unsupported-operation]
            device = inverse_indices[1].device
            # pyrefly: ignore [unsupported-operation]
            inverse_indices_t = inverse_indices[1]
            # `keys` are in sharding order after the input dist permute, while
            # the inverse indices stay in the input KJT's key order.
            # pyrefly: ignore [unsupported-operation]
            if keys != inverse_indices[0]:
                inverse_indices_t = torch.index_select(
                    # pyrefly: ignore [unsupported-operation]
                    inverse_indices[1],
                    0,
                    kjt_inverse_order,
                )
            offsets = _to_offsets(torch.tensor(stride_per_key, device=device))[
                :-1
            ].unsqueeze(-1)
            indices = (inverse_indices_t + offsets).flatten()
            lengths = torch.index_select(input=lengths, dim=0, index=indices)

        if rs_mean_embedding_mask is not None:
            # [num_embeddings, batch_size]; a shared feature's rows are identical,
            # so its first occurrence stands in for every embedding it feeds.
            lengths = torch.index_select(
                lengths.reshape(-1, batch_size), 0, kt_key_ordering
            )
            lengths = torch.where(
                rs_mean_embedding_mask.unsqueeze(1), lengths, torch.ones_like(lengths)
            ).reshape(-1)
        else:
            lengths = lengths.clone()
            rs_mean_features = set(pooling_type_to_rs_features[PoolingType.MEAN.value])
            for feature, feature_index in kjt_key_indices.items():
                if feature not in rs_mean_features:
                    start = feature_index * batch_size
                    lengths[start : start + batch_size] = 1

            if len(embedding_names) != len(keys):
                lengths = torch.index_select(
                    lengths.reshape(-1, batch_size),
                    0,
                    kt_key_ordering,
                ).reshape(-1)

        # transpose to align features with keyed tensor dim_per_key
        lengths = lengths.reshape(-1, batch_size).T  # [batch_size, num_features]
        output_size = sum(embedding_dims)

        divisor = torch.repeat_interleave(
            input=lengths,
            repeats=dim_per_key,
            dim=1,
            output_size=output_size,
        )
        eps = 1e-6  # used to safe guard against 0 division
        divisor = divisor + eps
        return divisor.detach()


def _apply_mean_pooling(
    keyed_tensor: KeyedTensor, divisor: torch.Tensor
) -> KeyedTensor:
    """
    Apply mean pooling to pooled embeddings in RW/TWRW/GRID sharding schemes.
    This function is applied as a callback to the awaitable
    """
    with record_function("## ebc apply mean pooling ##"):
        mean_pooled_values = (
            keyed_tensor.values() / divisor
        )  # [batch size, num_features * embedding dim]
        return KeyedTensor(
            keys=keyed_tensor.keys(),
            values=mean_pooled_values,
            length_per_key=keyed_tensor.length_per_key(),
            key_dim=1,
        )
