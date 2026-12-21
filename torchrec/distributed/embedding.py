#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
import logging
import warnings
from collections import defaultdict, deque, OrderedDict
from dataclasses import dataclass, field
from functools import partial
from itertools import accumulate
from typing import (
    Any,
    cast,
    Dict,
    List,
    MutableMapping,
    Optional,
    Tuple,
    Type,
    TYPE_CHECKING,
    Union as TypeUnion,
)

import torch
from tensordict import TensorDict
from torch import distributed as dist, nn
from torch.autograd.profiler import record_function
from torch.distributed._shard.sharding_spec import EnumerableShardingSpec
from torch.distributed._tensor import DTensor
from torch.nn.modules.module import _IncompatibleKeys
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.comm import get_local_size
from torchrec.distributed.dist_data import SequenceEmbeddingsAwaitable
from torchrec.distributed.embedding_lookup import (
    GroupedEmbeddingsLookup,
    PartiallyMaterializedTensor,
)
from torchrec.distributed.embedding_sharding import (
    EmbeddingSharding,
    EmbeddingShardingInfo,
    KJTListSplitsAwaitable,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingSharder,
    DPLookupAwaitable,
    EmbeddingComputeKernel,
    KJTList,
    output_dtensor_for_table,
    ShardedEmbeddingModule,
    ShardingType,
)
from torchrec.distributed.feature_score_utils import (
    create_sharding_type_to_feature_score_mapping,
    may_collect_feature_scores,
)
from torchrec.distributed.fused_params import (
    FUSED_PARAM_IS_SSD_TABLE,
    FUSED_PARAM_SSD_TABLE_LIST,
)
from torchrec.distributed.logging_handlers import EventLoggingHandler, TorchrecComponent
from torchrec.distributed.logging_utils import EventType
from torchrec.distributed.memory_stashing import MemoryStashingManager
from torchrec.distributed.sharding.cw_sequence_sharding import (
    CwSequenceEmbeddingSharding,
)
from torchrec.distributed.sharding.dp_sequence_sharding import (
    DpSequenceEmbeddingSharding,
)
from torchrec.distributed.sharding.rw_sequence_sharding import (
    RwSequenceEmbeddingDist,
    RwSequenceEmbeddingSharding,
)
from torchrec.distributed.sharding.rw_sharding import RwSparseFeaturesDist
from torchrec.distributed.sharding.sequence_sharding import SequenceShardingContext
from torchrec.distributed.sharding.tw_sequence_sharding import (
    TwSequenceEmbeddingSharding,
)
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
    LazyAwaitable,
    Multistreamable,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardedTensor,
    ShardingEnv,
    ShardingEnv2D,
    ShardMetadata,
)
from torchrec.distributed.utils import (
    add_params_from_parameter_sharding,
    convert_to_fbgemm_types,
    create_global_tensor_shape_stride_from_metadata,
    init_data_parallel_state,
    maybe_annotate_embedding_event,
    merge_fused_params,
    none_throws,
    optimizer_type_to_emb_opt_type,
)
from torchrec.modules.embedding_configs import (
    EmbeddingConfig,
    EmbeddingTableConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingCollection,
    EmbeddingCollectionInterface,
    should_skip_data_parallel_grad_sync,
)
from torchrec.modules.utils import (
    construct_jagged_tensors,
    construct_packed_jagged_tensors,
    SequenceVBEContext,
)
from torchrec.optim.fused import EmptyFusedOptimizer, FusedOptimizerModule
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizer
from torchrec.sparse.jagged_tensor import _to_offsets, JaggedTensor, KeyedJaggedTensor

# _safe_tolist was added in D101235037.  Older torch package exports freeze
# jagged_tensor.py from before that diff, so the symbol may not exist during
# repackaging.  The fallback uses plain .tolist().
try:
    from torchrec.sparse.jagged_tensor import _safe_tolist
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.embedding.import_failure._safe_tolist"
    )

    def _safe_tolist(tensor: torch.Tensor) -> list[int]:  # type: ignore[misc]
        return tensor.tolist()


from torchrec.sparse.tensor_dict import maybe_td_to_kjt

try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
except OSError:
    pass


logger: logging.Logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from torchrec.modules.sorted_index_select import SortedSegPlan

EC_INDEX_DEDUP: bool = False


def get_device_from_parameter_sharding(
    ps: ParameterSharding,
) -> TypeUnion[str, Tuple[str, ...]]:
    """
    Returns list of device type per shard if table is sharded across different device type
    else reutrns single device type for the table parameter
    """
    if not isinstance(ps.sharding_spec, EnumerableShardingSpec):
        raise ValueError("Expected EnumerableShardingSpec as input to the function")

    device_type_list: Tuple[str, ...] = tuple(
        # pyrefly: ignore[missing-attribute]
        [shard.placement.device().type for shard in ps.sharding_spec.shards]
    )
    if len(set(device_type_list)) == 1:
        return device_type_list[0]
    else:
        assert ps.sharding_type in [
            ShardingType.ROW_WISE.value,
            ShardingType.COLUMN_WISE.value,
        ], "Only row_wise or column_wise sharding supports sharding across multiple device types for a table"
        return device_type_list


def set_ec_index_dedup(val: bool) -> None:
    warnings.warn(
        "Please set use_index_dedup in EmbeddingCollectionSharder during __init__ instead",
        DeprecationWarning,
        stacklevel=2,
    )
    global EC_INDEX_DEDUP
    EC_INDEX_DEDUP = val


def get_ec_index_dedup() -> bool:
    global EC_INDEX_DEDUP
    return EC_INDEX_DEDUP


def create_sharding_infos_by_sharding_device_group(
    module: EmbeddingCollectionInterface,
    table_name_to_parameter_sharding: Dict[str, ParameterSharding],
    fused_params: Optional[Dict[str, Any]],
) -> Dict[Tuple[str, TypeUnion[str, Tuple[str, ...]]], List[EmbeddingShardingInfo]]:

    if fused_params is None:
        fused_params = {}

    sharding_type_device_group_to_sharding_infos: Dict[
        Tuple[str, TypeUnion[str, Tuple[str, ...]]], List[EmbeddingShardingInfo]
    ] = {}
    # state_dict returns parameter.Tensor, which loses parameter level attributes
    parameter_by_name = dict(module.named_parameters())
    # QuantEBC registers weights as buffers (since they are INT8), and so we need to grab it there
    state_dict = module.state_dict()

    for (
        config,
        embedding_names,
    ) in zip(module.embedding_configs(), module.embedding_names_by_table()):
        table_name = config.name
        assert table_name in table_name_to_parameter_sharding

        parameter_sharding = table_name_to_parameter_sharding[table_name]
        if parameter_sharding.compute_kernel not in [
            kernel.value for kernel in EmbeddingComputeKernel
        ]:
            raise ValueError(
                f"Compute kernel not supported {parameter_sharding.compute_kernel}"
            )

        param_name = "embeddings." + config.name + ".weight"
        assert param_name in parameter_by_name or param_name in state_dict
        param = parameter_by_name.get(param_name, state_dict[param_name])

        # if a table name is overridden to be offloaded to ssd storage for inference
        # update the device group accordingly
        if fused_params and table_name in fused_params.get(
            FUSED_PARAM_SSD_TABLE_LIST, {}
        ):
            device_group: TypeUnion[str, Tuple[str, ...]] = "ssd"
        else:
            device_group: TypeUnion[str, Tuple[str, ...]] = (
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
        ), f"Only support 1 optimizer, given {len(optimizer_classes)}"

        optimizer_class = optimizer_classes[0]
        optimizer_params = optimizer_params[0]
        if optimizer_class:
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
            (
                EmbeddingShardingInfo(
                    embedding_config=EmbeddingTableConfig(
                        num_embeddings=config.num_embeddings,
                        embedding_dim=config.embedding_dim,
                        name=config.name,
                        data_type=config.data_type,
                        feature_names=copy.deepcopy(config.feature_names),
                        pooling=PoolingType.NONE,
                        is_weighted=False,
                        has_feature_processor=False,
                        embedding_names=embedding_names,
                        weight_init_max=config.weight_init_max,
                        weight_init_min=config.weight_init_min,
                        total_num_buckets=config.total_num_buckets,
                        use_virtual_table=config.use_virtual_table,
                        virtual_table_eviction_policy=config.virtual_table_eviction_policy,
                        stash_weights=MemoryStashingManager.resolve_stash_weights(
                            table_name, config
                        ),
                        enable_embedding_update=config.enable_embedding_update,
                        grouped_int4_group_size=config.grouped_int4_group_size,
                        kv_zch_gpu_bucket_wise=config.kv_zch_gpu_bucket_wise,
                    ),
                    param_sharding=parameter_sharding,
                    param=param,
                    fused_params=per_table_fused_params,
                )
            )
        )
    return sharding_type_device_group_to_sharding_infos


def pad_vbe_kjt_lengths(features: KeyedJaggedTensor) -> KeyedJaggedTensor:
    max_stride = max(features.stride_per_key())
    new_lengths = torch.zeros(
        max_stride * len(features.keys()),
        device=features.device(),
        dtype=features.lengths().dtype,
    )
    cum_stride = 0
    for i, stride in enumerate(features.stride_per_key()):
        new_lengths[i * max_stride : i * max_stride + stride] = features.lengths()[
            cum_stride : cum_stride + stride
        ]
        cum_stride += stride

    return KeyedJaggedTensor(
        keys=features.keys(),
        values=features.values(),
        lengths=new_lengths,
        stride=max_stride,
        length_per_key=features.length_per_key(),
        offset_per_key=features.offset_per_key(),
    )


def _pin_and_move(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    TODO: remove and import from `jagged_tensor.py` once packaging issue is resolved
    """
    return (
        tensor.pin_memory().to(device=device, non_blocking=True)
        if device.type == "cuda" and tensor.device.type == "cpu"
        else tensor.to(device=device, non_blocking=True)
    )


@dataclass
class EmbeddingCollectionContext(Multistreamable):
    sharding_contexts: List[SequenceShardingContext] = field(default_factory=list)
    input_features: List[KeyedJaggedTensor] = field(default_factory=list)
    reverse_indices: List[torch.Tensor] = field(default_factory=list)
    seq_vbe_ctx: List[SequenceVBEContext] = field(default_factory=list)
    table_name_to_unpruned_hash_sizes: Dict[str, int] = field(default_factory=dict)
    early_releasable_inputs: list[KeyedJaggedTensor] = field(default_factory=list)
    # A pipeline sets this per batch to defer DP lookup until output consumption.
    # `ShardedModule.forward` leaves it false, so eager execution never defers.
    defer_dp_lookup: bool = False
    # Per sharding, the plan for the backward of its dedup expansion built in
    # compute_and_output_dist (use_row_direct_sorted_backward), or None.
    seg_plans: List[Optional["SortedSegPlan"]] = field(default_factory=list)
    # Per sharding, the dedup reverse_indices composed with its unbucketize permute
    # in compute_and_output_dist (use_seq_unbucketize_compose), or None.
    composed_reverse_indices: List[Optional["_ComposedReverseIndices"]] = field(
        default_factory=list
    )

    def record_stream(self, stream: torch.Stream) -> None:
        for ctx in self.sharding_contexts:
            ctx.record_stream(stream)
        for f in self.input_features:
            # pyrefly: ignore[bad-argument-type]
            f.record_stream(stream)
        for r in self.reverse_indices:
            r.record_stream(stream)
        for s in self.seq_vbe_ctx:
            s.record_stream(stream)
        for composed in self.composed_reverse_indices:
            if composed is not None:
                composed.indices.record_stream(stream)


class _ComposedReverseIndices:
    """``indices`` is ``permute.index_select(0, reverse_indices)`` for one
    sharding: the dedup reverse_indices into the rows ``awaitable`` returns inside
    ``unbucketize_skipped`` (all-to-all order), where ``permute`` is its unbucketize
    permute. ``stream`` is the CUDA stream that built ``indices`` (None off CUDA)
    and ``ready`` an event recorded on it after the build (None under graph
    capture)."""

    def __init__(
        self, indices: torch.Tensor, awaitable: SequenceEmbeddingsAwaitable
    ) -> None:
        self.indices = indices
        self.awaitable = awaitable
        # Not at module scope: torch.package models can carry an older
        # torchrec/streamable.py without it.
        from torchrec.streamable import _cuda_stream

        self.stream: Optional[torch.cuda.Stream] = _cuda_stream(indices.device)
        self.ready: Optional[torch.cuda.Event] = None

    def for_current_stream(self) -> bool:
        """Whether the current stream may read ``indices``: it is ``stream``, or
        it now waits for ``ready`` (a stream wait, no host sync), holds
        ``indices`` for the caching allocator and becomes ``stream``."""
        # Not at module scope: torch.package models can carry an older
        # torchrec/streamable.py without it.
        from torchrec.streamable import _cuda_stream

        cur = _cuda_stream(self.indices.device)
        if cur is None or cur == self.stream:
            return True
        if self.ready is None:
            return False
        cur.wait_event(self.ready)
        self.indices.record_stream(cur)
        self.stream = cur
        return True


class EmbeddingCollectionAwaitable(LazyAwaitable[Dict[str, JaggedTensor]]):
    def __init__(
        self,
        awaitables_per_sharding: List[Awaitable[torch.Tensor]],
        features_per_sharding: List[KeyedJaggedTensor],
        embedding_names_per_sharding: List[List[str]],
        ctx: EmbeddingCollectionContext,
        need_indices: bool = False,
        features_to_permute_indices: Optional[Dict[str, List[int]]] = None,
        module_fqn: Optional[str] = None,
        sharding_types: Optional[List[str]] = None,
        use_gather_select: bool = False,
        use_gather_select_per_sharding: Optional[Dict[str, bool]] = None,
        use_sorted_select: bool = False,
        sorted_select_direct_rows: bool = False,
        sorted_select_batch_segment_rows: bool = False,
        resize_awaitables: Optional[List[Awaitable[torch.Tensor]]] = None,
        use_packed_jagged_tensor: bool = False,
        use_lean_gather_backward: bool = False,
        use_row_direct_sorted_backward: bool = False,
    ) -> None:
        super().__init__()
        self._awaitables_per_sharding = awaitables_per_sharding
        self._features_per_sharding = features_per_sharding
        self._need_indices = need_indices
        self._features_to_permute_indices = features_to_permute_indices
        self._embedding_names_per_sharding = embedding_names_per_sharding
        self._ctx = ctx
        self._module_fqn = module_fqn
        self._sharding_types = sharding_types
        self._use_gather_select = use_gather_select
        self._use_gather_select_per_sharding = use_gather_select_per_sharding
        self._use_sorted_select = use_sorted_select
        self._sorted_select_direct_rows = sorted_select_direct_rows
        self._sorted_select_batch_segment_rows = sorted_select_batch_segment_rows
        self._resize_awaitables = resize_awaitables
        self._use_packed_jagged_tensor = use_packed_jagged_tensor
        self._use_lean_gather_backward = use_lean_gather_backward
        self._use_row_direct_sorted_backward = use_row_direct_sorted_backward

    def _wait_impl(self) -> Dict[str, JaggedTensor]:
        jt_dict: Dict[str, JaggedTensor] = {}
        for i, (w, f, e) in enumerate(
            zip(
                self._awaitables_per_sharding,
                self._features_per_sharding,
                self._embedding_names_per_sharding,
            )
        ):
            original_features = (
                None
                if i >= len(self._ctx.input_features)
                else self._ctx.input_features[i]
            )
            reverse_indices = (
                None
                if i >= len(self._ctx.reverse_indices)
                else self._ctx.reverse_indices[i]
            )
            seq_vbe_ctx = (
                None if i >= len(self._ctx.seq_vbe_ctx) else self._ctx.seq_vbe_ctx[i]
            )
            seg_plan = None
            if i < len(self._ctx.seg_plans):
                # The autograd node that uses the plan holds it from here on, and
                # its backward runs on this stream.
                seg_plan, self._ctx.seg_plans[i] = self._ctx.seg_plans[i], None
                if seg_plan is not None:
                    seg_plan = seg_plan.for_current_stream()

            with maybe_annotate_embedding_event(
                EmbeddingEvent.OUTPUT_DIST_WAIT,
                self._module_fqn,
                self._sharding_types[i] if self._sharding_types else None,
            ):
                composed = self._take_composed(i, w)
                if composed is None:
                    embeddings = w.wait()
                else:
                    # The expansion applies the unbucketize permute.
                    reverse_indices = composed.indices
                    with composed.awaitable.unbucketize_skipped():
                        embeddings = w.wait()

            sharding_type = self._sharding_types[i] if self._sharding_types else None
            if (
                self._use_gather_select_per_sharding is not None
                and sharding_type is not None
                and sharding_type in self._use_gather_select_per_sharding
            ):
                use_gather_select = self._use_gather_select_per_sharding[sharding_type]
            else:
                use_gather_select = self._use_gather_select
            if self._use_packed_jagged_tensor:
                constructed_jagged_tensors = construct_packed_jagged_tensors(
                    embeddings=embeddings,
                    features=f,
                    embedding_names=e,
                    need_indices=self._need_indices,
                    original_features=original_features,
                    reverse_indices=reverse_indices,
                    seq_vbe_ctx=seq_vbe_ctx,
                )
            else:
                constructed_jagged_tensors = construct_jagged_tensors(
                    embeddings=embeddings,
                    features=f,
                    embedding_names=e,
                    need_indices=self._need_indices,
                    features_to_permute_indices=self._features_to_permute_indices,
                    original_features=original_features,
                    reverse_indices=reverse_indices,
                    seq_vbe_ctx=seq_vbe_ctx,
                    use_gather_select=use_gather_select,
                    use_sorted_select=self._use_sorted_select,
                    sorted_select_direct_rows=self._sorted_select_direct_rows,
                    sorted_select_batch_segment_rows=self._sorted_select_batch_segment_rows,
                    use_lean_gather_backward=self._use_lean_gather_backward,
                    use_row_direct_sorted_backward=self._use_row_direct_sorted_backward,
                    seg_plan=seg_plan,
                )
            jt_dict.update(constructed_jagged_tensors)

        # free memory and resize
        if self._resize_awaitables:
            for awaitable in self._resize_awaitables:
                awaitable.wait()

        return jt_dict

    def _take_composed(
        self, i: int, w: Awaitable[torch.Tensor]
    ) -> Optional[_ComposedReverseIndices]:
        """Sharding i's composed reverse_indices, once, if this wait may use them:
        they were built for ``w``, whose own unbucketize callback is still its
        only callback, and the current stream may read them. Otherwise None, and the wait takes
        the unbucketize path."""
        if i >= len(self._ctx.composed_reverse_indices):
            return None
        composed = self._ctx.composed_reverse_indices[i]
        self._ctx.composed_reverse_indices[i] = None
        if (
            composed is not None
            and composed.awaitable is w
            and composed.awaitable.unbucketize_permute_for_compose() is not None
            and composed.for_current_stream()
        ):
            return composed
        return None


class ShardedEmbeddingCollection(
    ShardedEmbeddingModule[
        KJTList,
        List[torch.Tensor],
        Dict[str, JaggedTensor],
        EmbeddingCollectionContext,
    ],
    # TODO remove after compute_kernel X sharding decoupling
    FusedOptimizerModule,
):
    """
    Sharded implementation of `EmbeddingCollection`.
    This is part of the public API to allow for manual data dist pipelining.
    """

    def __init__(
        self,
        module: EmbeddingCollection,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        env: ShardingEnv,
        fused_params: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        use_index_dedup: bool = False,
        module_fqn: Optional[str] = None,
        use_packed_jagged_tensor: bool = False,
        use_row_direct_sorted_backward: bool = False,
        use_seq_unbucketize_compose: bool = False,
    ) -> None:
        # pyrefly: ignore[missing-attribute]
        super().__init__(qcomm_codecs_registry=qcomm_codecs_registry)
        self._enable_feature_score_weight_accumulation: bool = False

        self._module_fqn = module_fqn
        # Opt-out of the DATA_PARALLEL DDP gradient reducer (see embedding_modules).
        self._skip_data_parallel_grad_sync: bool = should_skip_data_parallel_grad_sync(
            module
        )
        self._embedding_configs: List[EmbeddingConfig] = module.embedding_configs()
        self._table_names: List[str] = [
            config.name for config in self._embedding_configs
        ]
        self._table_name_to_config: Dict[str, EmbeddingConfig] = {
            config.name: config for config in self._embedding_configs
        }
        self.module_sharding_plan: EmbeddingModuleShardingPlan = cast(
            EmbeddingModuleShardingPlan,
            {
                table_name: parameter_sharding
                for table_name, parameter_sharding in table_name_to_parameter_sharding.items()
                if table_name in self._table_names
            },
        )
        EventLoggingHandler.log_event(
            component=TorchrecComponent.SHARDER.value,
            event_name="ShardedEmbeddingCollection.table_names",
            event_type=EventType.INFO,
            metadata={
                config.name: table_name_to_parameter_sharding[config.name].sharding_type
                for config in self._embedding_configs
            },
        )
        self._env = env
        # output parameters as DTensor in state dict
        self._output_dtensor: bool = env.output_dtensor
        # TODO get rid of get_ec_index_dedup global flag
        self._use_index_dedup: bool = module.use_index_dedup(
            use_index_dedup or get_ec_index_dedup()
        )
        if use_packed_jagged_tensor and not self._use_index_dedup:
            raise ValueError(
                "Packed JaggedTensor outputs require EmbeddingCollection index dedup"
            )
        self._use_packed_jagged_tensor: bool = use_packed_jagged_tensor
        sharding_type_to_sharding_infos = self.create_grouped_sharding_infos(
            module,
            table_name_to_parameter_sharding,
            fused_params,
        )
        if (
            use_packed_jagged_tensor
            and ShardingType.COLUMN_WISE.value in sharding_type_to_sharding_infos
        ):
            raise ValueError(
                "Packed JaggedTensor output does not support column-wise sharding"
            )

        self._sharding_types: List[str] = list(sharding_type_to_sharding_infos.keys())

        self._sharding_type_to_sharding: Dict[
            str,
            EmbeddingSharding[
                SequenceShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor
            ],
        ] = {
            sharding_type: self.create_embedding_sharding(
                sharding_type=sharding_type,
                sharding_infos=embedding_configs,
                env=env,
                device=device,
                qcomm_codecs_registry=self.qcomm_codecs_registry,
            )
            for sharding_type, embedding_configs in sharding_type_to_sharding_infos.items()
        }

        self.enable_embedding_update: bool = any(
            config.enable_embedding_update for config in self._embedding_configs
        )
        self._device = device
        self._input_dists: List[nn.Module] = []
        self._write_dists: List[nn.Module] = []
        self._lookups: List[nn.Module] = []
        self._updates: List[nn.Module] = []
        self._create_lookups()
        self._output_dists: List[nn.Module] = []
        self._create_output_dist()

        self._write_splits: List[int] = []
        self._feature_splits: List[int] = []
        self._features_order: List[int] = []
        self._writable_embedding_names: set[str] = set()

        self._has_uninitialized_input_dist: bool = True
        self._free_features_storage_early: bool = False
        logger.info(f"EC index dedup enabled: {self._use_index_dedup}.")

        self._enable_feature_score_weight_accumulation: bool = False
        self._enabled_feature_score_auto_collection: bool = False
        self._sharding_type_feature_score_mapping: Dict[str, Dict[str, float]] = {}
        (
            self._enable_feature_score_weight_accumulation,
            self._enabled_feature_score_auto_collection,
            self._sharding_type_feature_score_mapping,
        ) = create_sharding_type_to_feature_score_mapping(
            self._embedding_configs, sharding_type_to_sharding_infos
        )
        logger.info(
            f"EC feature score weight accumulation enabled: {self._enable_feature_score_weight_accumulation}, "
            f"auto collection enabled: {self._enabled_feature_score_auto_collection}, "
            f"sharding type to feature score mapping: {self._sharding_type_feature_score_mapping}"
        )

        # Get all fused optimizers and combine them.
        optims = []
        for lookup in self._lookups:
            for _, m in lookup.named_modules():
                if isinstance(m, FusedOptimizerModule):
                    # modify param keys to match EmbeddingCollection
                    params: MutableMapping[
                        str, TypeUnion[torch.Tensor, ShardedTensor]
                    ] = {}
                    for param_key, weight in m.fused_optimizer.params.items():
                        params["embeddings." + param_key] = weight
                    m.fused_optimizer.params = params
                    optims.append(("", m.fused_optimizer))
        # pyrefly: ignore[bad-argument-type]
        self._optim: CombinedOptimizer = CombinedOptimizer(optims)
        self._embedding_dim: int = module.embedding_dim()
        self._dp_index = self._find_dp_index()
        self._embedding_names_per_sharding: List[List[str]] = []
        for sharding in self._sharding_type_to_sharding.values():
            self._embedding_names_per_sharding.append(sharding.embedding_names())
        self._local_embedding_dim: int = self._embedding_dim
        self._features_to_permute_indices: Dict[str, List[int]] = {}
        if ShardingType.COLUMN_WISE.value in self._sharding_type_to_sharding:
            sharding = self._sharding_type_to_sharding[ShardingType.COLUMN_WISE.value]
            # CW partition must be same for all CW sharded parameters
            self._local_embedding_dim = cast(
                ShardMetadata, sharding.embedding_shard_metadata()[0]
            ).shard_sizes[1]
            self._generate_permute_indices_per_feature(
                module.embedding_configs(), table_name_to_parameter_sharding
            )
        self._need_indices: bool = module.need_indices()
        self._use_gather_select: bool = module.use_gather_select()
        self._use_gather_select_per_sharding: Optional[Dict[str, bool]] = (
            module.use_gather_select_per_sharding()
        )
        self._use_sorted_select: bool = module.use_sorted_select()
        self._sorted_select_direct_rows: bool = module.sorted_select_direct_rows()
        self._sorted_select_batch_segment_rows: bool = (
            module.sorted_select_batch_segment_rows()
        )
        self._use_lean_gather_backward: bool = module.use_lean_gather_backward()
        # Backward of the sorted reverse_indices expansion (module.use_sorted_select()):
        # see torchrec.modules.sorted_index_select.sorted_index_select. Its
        # index-only part is built in compute_and_output_dist, while the output
        # all-to-alls are in flight (see _seg_pre_plan_wanted).
        self._use_row_direct_sorted_backward: bool = use_row_direct_sorted_backward
        if use_row_direct_sorted_backward and (
            self._sorted_select_direct_rows or self._sorted_select_batch_segment_rows
        ):
            raise ValueError(
                "use_row_direct_sorted_backward cannot be combined with the module's "
                "sorted-select direct_rows or batch_segment_rows"
            )
        # Fold the row-wise unbucketize permute into the dedup expansion (see
        # _seq_unbucketize_compose_wanted).
        self._use_seq_unbucketize_compose: bool = use_seq_unbucketize_compose
        self._inverse_indices_permute_per_sharding: Optional[List[torch.Tensor]] = None
        self._skip_missing_weight_key: List[str] = []

        self.init_data_parallel()

        self._initialize_torch_state()

        if module.device != torch.device("meta"):
            self.load_state_dict(module.state_dict())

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

    def use_index_dedup(self) -> bool:
        """Return whether this sharded collection deduplicates input indices."""
        return self._use_index_dedup

    def init_data_parallel(self) -> None:
        """
        Initialize data parallel for the embedding collection.
        """
        for index, (sharding, lookup) in enumerate(
            zip(
                self._sharding_type_to_sharding.values(),
                self._lookups,
            )
        ):
            # TODO: can move this into DpPooledEmbeddingSharding once all modules are composable
            if isinstance(sharding, DpSequenceEmbeddingSharding):
                if self._skip_data_parallel_grad_sync:
                    init_data_parallel_state(lookup, self._env.process_group)
                    continue
                self._lookups[index] = DistributedDataParallel(
                    module=lookup,
                    device_ids=(
                        [self._device]
                        if self._device is not None and self._device.type == "cuda"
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
        module: EmbeddingCollectionInterface,
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        fused_params: Optional[Dict[str, Any]],
    ) -> Dict[str, List[EmbeddingShardingInfo]]:
        """
        convert ParameterSharding (table_name_to_parameter_sharding: Dict[str, ParameterSharding]) to
        EmbeddingShardingInfo that are grouped by sharding_type, and propagate the configs/parameters
        """
        if fused_params is None:
            fused_params = {}

        sharding_type_to_sharding_infos: Dict[str, List[EmbeddingShardingInfo]] = {}
        # state_dict returns parameter.Tensor, which loses parameter level attributes
        parameter_by_name = dict(module.named_parameters())
        # QuantEBC registers weights as buffers (since they are INT8), and so we need to grab it there
        state_dict = module.state_dict()

        for (
            config,
            embedding_names,
        ) in zip(module.embedding_configs(), module.embedding_names_by_table()):
            table_name = config.name
            assert table_name in table_name_to_parameter_sharding

            parameter_sharding = table_name_to_parameter_sharding[table_name]
            if parameter_sharding.compute_kernel not in [
                kernel.value for kernel in EmbeddingComputeKernel
            ]:
                raise ValueError(
                    f"Compute kernel not supported {parameter_sharding.compute_kernel}"
                )

            param_name = "embeddings." + config.name + ".weight"
            assert param_name in parameter_by_name or param_name in state_dict
            param = parameter_by_name.get(param_name, state_dict[param_name])

            if parameter_sharding.sharding_type not in sharding_type_to_sharding_infos:
                sharding_type_to_sharding_infos[parameter_sharding.sharding_type] = []

            optimizer_params = getattr(param, "_optimizer_kwargs", [{}])
            optimizer_classes = getattr(param, "_optimizer_classes", [None])

            assert (
                len(optimizer_classes) == 1 and len(optimizer_params) == 1
            ), f"Only support 1 optimizer, given {len(optimizer_classes)}"

            optimizer_class = optimizer_classes[0]
            optimizer_params = optimizer_params[0]
            if optimizer_class:
                optimizer_params["optimizer"] = optimizer_type_to_emb_opt_type(
                    optimizer_class
                )

            per_table_fused_params = merge_fused_params(fused_params, optimizer_params)
            per_table_fused_params = add_params_from_parameter_sharding(
                per_table_fused_params, parameter_sharding
            )
            per_table_fused_params = convert_to_fbgemm_types(per_table_fused_params)

            sharding_type_to_sharding_infos[parameter_sharding.sharding_type].append(
                (
                    EmbeddingShardingInfo(
                        embedding_config=EmbeddingTableConfig(
                            num_embeddings=config.num_embeddings,
                            embedding_dim=config.embedding_dim,
                            name=config.name,
                            data_type=config.data_type,
                            feature_names=copy.deepcopy(config.feature_names),
                            pooling=PoolingType.NONE,
                            is_weighted=False,
                            has_feature_processor=False,
                            embedding_names=embedding_names,
                            weight_init_max=config.weight_init_max,
                            weight_init_min=config.weight_init_min,
                            total_num_buckets=config.total_num_buckets,
                            use_virtual_table=config.use_virtual_table,
                            virtual_table_eviction_policy=config.virtual_table_eviction_policy,
                            enable_embedding_update=config.enable_embedding_update,
                            stash_weights=MemoryStashingManager.resolve_stash_weights(
                                table_name, config
                            ),
                            grouped_int4_group_size=config.grouped_int4_group_size,
                            kv_zch_gpu_bucket_wise=config.kv_zch_gpu_bucket_wise,
                        ),
                        param_sharding=parameter_sharding,
                        param=param,
                        fused_params=per_table_fused_params,
                    )
                )
            )
        return sharding_type_to_sharding_infos

    @classmethod
    def create_embedding_sharding(
        cls,
        sharding_type: str,
        sharding_infos: List[EmbeddingShardingInfo],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> EmbeddingSharding[
        SequenceShardingContext, KeyedJaggedTensor, torch.Tensor, torch.Tensor
    ]:
        """
        This is the main function to generate `EmbeddingSharding` instances based on sharding_type
        so that the same sharding_type in one EC would be fused.
        """
        if sharding_type == ShardingType.TABLE_WISE.value:
            return TwSequenceEmbeddingSharding(
                sharding_infos=sharding_infos,
                env=env,
                device=device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.ROW_WISE.value:
            return RwSequenceEmbeddingSharding(
                sharding_infos=sharding_infos,
                env=env,
                device=device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        elif sharding_type == ShardingType.DATA_PARALLEL.value:
            return DpSequenceEmbeddingSharding(
                sharding_infos=sharding_infos,
                env=env,
                device=device,
            )
        elif sharding_type == ShardingType.COLUMN_WISE.value:
            return CwSequenceEmbeddingSharding(
                sharding_infos=sharding_infos,
                env=env,
                device=device,
                qcomm_codecs_registry=qcomm_codecs_registry,
            )
        else:
            raise ValueError(f"Sharding not supported {sharding_type}")

    @staticmethod
    def _pre_state_dict_hook(
        self: "ShardedEmbeddingCollection",
        prefix: str = "",
        keep_vars: bool = False,
    ) -> None:
        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            # pyrefly: ignore[not-callable]
            lookup.flush()

    @staticmethod
    def _pre_load_state_dict_hook(
        self: "ShardedEmbeddingCollection",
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
                weight_key = f"{prefix}embeddings.{table_name}.weight"
                weight_id_key = f"{prefix}embeddings.{table_name}.weight_id"
                bucket_key = f"{prefix}embeddings.{table_name}.bucket"
                metadata_key = f"{prefix}embeddings.{table_name}.metadata"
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

            key = f"{prefix}embeddings.{table_name}.weight"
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
                            [s.tensor for s in local_shards], dim
                        )
                        if merged is not None:
                            state_dict[key] = merged
                            continue
                    # CW multiple shards are merged
                    if len(local_shards) > 1:
                        state_dict[key] = torch.cat(
                            [s.tensor.view(-1) for s in local_shards], dim=0
                        ).view(-1, dim)
                    else:
                        state_dict[key] = local_shards[0].tensor.view(-1, dim)
            elif isinstance(state_dict[key], DTensor):
                shards_wrapper = state_dict[key].to_local()
                local_shards = shards_wrapper.local_shards()
                dim = shards_wrapper.local_sizes()[0][1]
                if merging_cw_local_shards_by_view() and len(local_shards) > 1:
                    merged = view_cw_local_shards(local_shards, dim)
                    if merged is not None:
                        state_dict[key] = merged
                        continue
                if len(local_shards) == 0:
                    state_dict[key] = torch.empty(0)
                elif len(local_shards) > 1:
                    state_dict[key] = torch.cat(
                        [s.view(-1) for s in local_shards], dim=0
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
                    else torch.cat(local_shards, dim=0)
                )
            else:
                raise RuntimeError(
                    f"Unexpected state_dict key type {type(state_dict[key])} found for {key}"
                )

        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            # pyrefly: ignore[not-callable]
            lookup.purge()

    def _initialize_torch_state(self, skip_registering: bool = False) -> None:  # noqa
        """
        This provides consistency between this class and the EmbeddingCollection's
        nn.Module API calls (state_dict, named_modules, etc)

        Args:
            skip_registering (bool): If True, skips registering state_dict hooks. This is useful
                for dynamic sharding where the state_dict hooks do not need to be
                reregistered when being resharded. Default is False.
        """

        self.embeddings: nn.ModuleDict = nn.ModuleDict()
        for table_name in self._table_names:
            self.embeddings[table_name] = nn.Module()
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
                # Don't need to use sharded/distributed state tensor for DATA_PARALLEL
                # because each rank has a full copy of the table in DATA_PARALLEL
                continue
            _model_parallel_name_to_compute_kernel[table_name] = (
                parameter_sharding.compute_kernel
            )
            if (
                parameter_sharding.compute_kernel
                == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
            ):
                # Skip state_dict handling for CUSTOMIZED_KERNEL, this should be implemented
                # in child class for the CUSTOMIZED_KERNEL
                continue
            self._model_parallel_name_to_local_shards[table_name] = []
            self._model_parallel_name_to_shards_wrapper[table_name] = OrderedDict(
                [("local_tensors", []), ("local_offsets", []), ("local_sizes", [])]
            )

        self._name_to_table_size = {}
        for table in self._embedding_configs:
            self._name_to_table_size[table.name] = (
                table.num_embeddings,
                table.embedding_dim,
            )

        for sharding_type, lookup in zip(
            self._sharding_type_to_sharding.keys(), self._lookups
        ):
            if sharding_type == ShardingType.DATA_PARALLEL.value:
                # mark_data_parallel_skip_grad_sync modules are never wrapped.
                while isinstance(lookup, DistributedDataParallel):
                    lookup = lookup.module
            else:
                # save local_shards for transforming MP params to shardedTensor
                for key, v in lookup.state_dict().items():
                    table_name = key[: -len(".weight")]
                    if (
                        _model_parallel_name_to_compute_kernel[table_name]
                        == EmbeddingComputeKernel.CUSTOMIZED_KERNEL.value
                    ):
                        continue
                    if isinstance(v, DTensor):
                        shards_wrapper = self._model_parallel_name_to_shards_wrapper[
                            table_name
                        ]
                        local_shards_wrapper = v._local_tensor
                        shards_wrapper["local_tensors"].extend(
                            # pyrefly: ignore[missing-attribute]
                            local_shards_wrapper.local_shards()
                        )
                        shards_wrapper["local_offsets"].extend(
                            # pyrefly: ignore[missing-attribute]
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
                GroupedEmbeddingsLookup, lookup
            ).named_parameters_by_table():
                # for virtual table, currently we don't expose id tensor and bucket tensor
                # because they are not updated in real time, and they are created on the fly
                # whenever state_dict is called
                # reference: ƒbgs _gen_named_parameters_by_table_ssd_pmt
                self.embeddings[table_name].register_parameter("weight", tbe_slice)
        sharded_tensor_fallback_tables: List[str] = []
        for table_name in self._model_parallel_name_to_local_shards.keys():
            local_shards = self._model_parallel_name_to_local_shards[table_name]
            shards_wrapper_map = self._model_parallel_name_to_shards_wrapper[table_name]

            # for shards that don't exist on this rank, register with empty tensor
            if not hasattr(self.embeddings[table_name], "weight"):
                self.embeddings[table_name].register_parameter(
                    "weight", nn.Parameter(torch.empty(0))
                )
                if (
                    _model_parallel_name_to_compute_kernel[table_name]
                    != EmbeddingComputeKernel.DENSE.value
                ):
                    #  `_in_backward_optimizers`.
                    #  `_in_backward_optimizers`.
                    # pyrefly: ignore[bad-argument-type, missing-attribute]
                    self.embeddings[table_name].weight._in_backward_optimizers = [
                        EmptyFusedOptimizer()
                    ]

            compute_kernel = _model_parallel_name_to_compute_kernel[table_name]
            # must agree with the sharding's dtensor_metadata decision, which
            # determines whether lookup.state_dict() above yields DTensor or ST
            if output_dtensor_for_table(
                self._output_dtensor,
                isinstance(self._env, ShardingEnv2D),
                compute_kernel,
                none_throws(self.module_sharding_plan[table_name]).sharding_type,
                table_name,
            ):
                assert compute_kernel not in {
                    EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
                    EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                    EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
                }
                if shards_wrapper_map["local_tensors"]:
                    self._model_parallel_name_to_dtensor[table_name] = (
                        DTensor.from_local(
                            # pyrefly: ignore[no-matching-overload]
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
                            # pyrefly: ignore[no-matching-overload]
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
                if self._output_dtensor:
                    sharded_tensor_fallback_tables.append(table_name)
                # created ShardedTensors once in init, use in post_state_dict_hook
                # note: at this point kvstore backed tensors don't own valid snapshots, so no read
                # access is allowed on them.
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
                            if self._table_name_to_config[table_name].use_virtual_table
                            else self._name_to_table_size[table_name]
                        ),
                        process_group=(
                            self._env.sharding_pg
                            if isinstance(self._env, ShardingEnv2D)
                            else self._env.process_group
                        ),
                    )
                )

        if sharded_tensor_fallback_tables:
            logger.warning(
                f"ShardingEnv2D requests DTensor state, but row_wise KEY_VALUE "
                f"tables {sharded_tensor_fallback_tables} use ShardedTensor over the "
                "sharding process group. DMPCollection.sync() does not sync "
                "KEY_VALUE tables across replicas; their DMPCollection context "
                "must set excluded_from_sync=True and keep replicas consistent "
                "by other means."
            )

        def extract_sharded_kvtensors(
            module: ShardedEmbeddingCollection,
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
                    EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
                }:
                    ret[table_name] = sharded_t
            return ret

        def post_state_dict_hook(
            module: ShardedEmbeddingCollection,
            destination: Dict[str, torch.Tensor],
            prefix: str,
            _local_metadata: Dict[str, Any],
        ) -> None:
            # Adjust dense MP
            for (
                table_name,
                sharded_t,
            ) in module._model_parallel_name_to_sharded_tensor.items():
                destination_key = f"{prefix}embeddings.{table_name}.weight"
                destination[destination_key] = sharded_t
            for (
                table_name,
                d_tensor,
            ) in module._model_parallel_name_to_dtensor.items():
                destination_key = f"{prefix}embeddings.{table_name}.weight"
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
            for lookup, sharding_type in zip(
                module._lookups, module._sharding_type_to_sharding.keys()
            ):
                if sharding_type != ShardingType.DATA_PARALLEL.value:
                    for (
                        table_name,
                        weights_t,
                        weight_ids_sharded_t,
                        id_cnt_per_bucket_sharded_t,
                        metadata_sharded_t,
                        # pyrefly: ignore[not-callable]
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
                            # pyrefly: ignore[unsupported-operation]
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
                                # pyrefly: ignore[bad-assignment]
                            ].tensor = weights_t

            def update_destination(
                table_name: str,
                tensor_name: str,
                destination: Dict[str, torch.Tensor],
                value: torch.Tensor,
            ) -> None:
                destination_key = f"{prefix}embeddings.{table_name}.{tensor_name}"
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
                    # pyrefly: ignore[bad-index]
                    if virtual_table_sharded_t_map[table_name][2] is not None:
                        update_destination(
                            table_name,
                            "metadata",
                            destination,
                            # pyrefly: ignore[bad-index]
                            virtual_table_sharded_t_map[table_name][2],
                        )

        def _post_load_state_dict_hook(
            module: "ShardedEmbeddingCollection",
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
        # Initialize embedding weights with init_fn
        for table_config in self._embedding_configs:
            if self.module_sharding_plan[table_config.name].compute_kernel in {
                EmbeddingComputeKernel.KEY_VALUE.value,
                EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
            }:
                continue
            assert table_config.init_fn is not None
            param = self.embeddings[f"{table_config.name}"].weight
            # pyrefly: ignore[bad-argument-type]
            table_config.init_fn(param)

            sharding_type = self.module_sharding_plan[table_config.name].sharding_type
            if sharding_type == ShardingType.DATA_PARALLEL.value:
                pg = self._env.process_group
                with torch.no_grad():
                    src = dist.get_global_rank(pg, 0) if pg is not None else 0
                    #  `TypeUnion[Module, Tensor]`.
                    # pyrefly: ignore[bad-argument-type]
                    dist.broadcast(param.data, src=src, group=pg)

    def _generate_permute_indices_per_feature(
        self,
        embedding_configs: List[EmbeddingConfig],
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
    ) -> None:
        """
        Generates permute indices per feature for column-wise sharding.

        Since outputs are stored in order of rank, column-wise shards of a table on the
        same rank will be seen as adjacent, which may not be correct.

        The permute indices store the correct ordering of outputs relative to the
        provided ordering.

        Example::
            rank_0 = [f_0(shard_0), f_0(shard_2)]
            rank_1 = [f_0(shard_1)]
            output = [f_0(shard_0), f_0(shard_2), f_0(shard_1)]

            shard_ranks = [0, 1, 0]
            output_ranks = [0, 0, 1]

            # To get the correct order from output_ranks -> shard_ranks
            permute_indices = [0, 2, 1]
        """
        shared_feature: Dict[str, bool] = {}
        for table in embedding_configs:
            for feature_name in table.feature_names:
                if feature_name not in shared_feature:
                    shared_feature[feature_name] = False
                else:
                    shared_feature[feature_name] = True

        for table in embedding_configs:
            sharding = table_name_to_parameter_sharding[table.name]
            if sharding.sharding_type != ShardingType.COLUMN_WISE.value:
                continue
            ranks = cast(List[int], sharding.ranks)
            rank_to_indices = defaultdict(deque)
            for i, rank in enumerate(sorted(ranks)):
                rank_to_indices[rank].append(i)
            permute_indices = [rank_to_indices[rank].popleft() for rank in ranks]
            for feature_name in table.feature_names:
                if shared_feature[feature_name]:
                    self._features_to_permute_indices[
                        feature_name + "@" + table.name
                    ] = permute_indices
                else:
                    self._features_to_permute_indices[feature_name] = permute_indices

    def _create_hash_size_info(
        self,
        feature_names: List[str],
        ctx: Optional[EmbeddingCollectionContext] = None,
    ) -> None:
        feature_index = 0
        table_to_unpruned_size_mapping: Optional[Dict[str, int]] = None
        if (
            ctx is not None
            and getattr(ctx, "table_name_to_unpruned_hash_sizes", None)
            and len(ctx.table_name_to_unpruned_hash_sizes) > 0
        ):
            table_to_unpruned_size_mapping = ctx.table_name_to_unpruned_hash_sizes
        for i, sharding in enumerate(self._sharding_type_to_sharding.values()):
            feature_hash_size: List[int] = []
            feature_hash_size_lengths: List[int] = []
            for table in sharding.embedding_tables():
                table_hash_size = [0] * table.num_features()
                if table_to_unpruned_size_mapping and table.name:
                    table_hash_size[-1] = table_to_unpruned_size_mapping[table.name]
                else:
                    table_hash_size[-1] = table.num_embeddings
                feature_hash_size.extend(table_hash_size)

                table_hash_size = [0] * table.num_features()
                table_hash_size[0] = table.num_features()
                feature_hash_size_lengths.extend(table_hash_size)

                # Sanity check for feature orders
                for f in range(table.num_features()):
                    assert feature_names[feature_index + f] == table.feature_names[f]
                feature_index += table.num_features()

            feature_hash_size_cumsum: List[int] = [0] + list(
                accumulate(feature_hash_size)
            )
            feature_hash_size_offset: List[int] = [0] + list(
                accumulate(feature_hash_size_lengths)
            )

            # Register buffers for this shard
            self.register_buffer(
                f"_hash_size_cumsum_tensor_{i}",
                torch.tensor(
                    feature_hash_size_cumsum, device=self._device, dtype=torch.int64
                ),
                persistent=False,
            )
            self.register_buffer(
                f"_hash_size_offset_tensor_{i}",
                torch.tensor(
                    feature_hash_size_offset, device=self._device, dtype=torch.int64
                ),
                persistent=False,
            )

    def _create_input_dist(
        self,
        input_feature_names: List[str],
        ctx: Optional[EmbeddingCollectionContext] = None,
    ) -> None:
        feature_names: List[str] = []
        self._feature_splits: List[int] = []
        for sharding in self._sharding_type_to_sharding.values():
            self._input_dists.append(sharding.create_input_dist())
            feature_names.extend(sharding.feature_names())
            self._feature_splits.append(len(sharding.feature_names()))
        self._features_order: List[int] = []
        for f in feature_names:
            self._features_order.append(input_feature_names.index(f))
        self._features_order = (
            []
            if self._features_order == list(range(len(self._features_order)))
            else self._features_order
        )
        self.register_buffer(
            "_features_order_tensor",
            torch.tensor(self._features_order, device=self._device, dtype=torch.int32),
            persistent=False,
        )

        if self._use_index_dedup:
            self._create_hash_size_info(feature_names, ctx)

    def _create_lookups(self) -> None:
        for sharding in self._sharding_type_to_sharding.values():
            lookup = sharding.create_lookup()
            if self.enable_embedding_update and sharding.enable_embedding_update:
                self._updates.append(sharding.create_update(lookup))
            self._lookups.append(lookup)

    def _create_output_dist(
        self,
    ) -> None:
        for sharding in self._sharding_type_to_sharding.values():
            self._output_dists.append(sharding.create_output_dist())

    def _dedup_indices(
        self,
        ctx: EmbeddingCollectionContext,
        input_feature_splits: List[KeyedJaggedTensor],
    ) -> List[KeyedJaggedTensor]:
        with record_function("## dedup_ec_indices ##"):
            features_by_shards = []
            for i, input_feature in enumerate(input_feature_splits):
                hash_size_cumsum = self.get_buffer(f"_hash_size_cumsum_tensor_{i}")
                hash_size_offset = self.get_buffer(f"_hash_size_offset_tensor_{i}")
                (
                    lengths,
                    offsets,
                    unique_indices,
                    reverse_indices,
                ) = torch.ops.fbgemm.jagged_unique_indices(
                    hash_size_cumsum,
                    hash_size_offset,
                    input_feature.offsets().to(torch.int64),
                    input_feature.values().to(torch.int64),
                )
                acc_weights = None
                if (
                    self._enable_feature_score_weight_accumulation
                    and input_feature.weights_or_none() is not None
                ):
                    source_weights = input_feature.weights()
                    assert (
                        source_weights.dtype == torch.float32
                    ), "Only float32 weights are supported for feature score eviction weights."

                    # Accumulate weights using scatter_add
                    acc_weights = torch.zeros(
                        unique_indices.numel(),
                        dtype=torch.float32,
                        device=source_weights.device,
                    )

                    # Use PyTorch's scatter_add to accumulate weights
                    acc_weights.scatter_add_(0, reverse_indices, source_weights)

                dedup_features = KeyedJaggedTensor(
                    keys=input_feature.keys(),
                    lengths=lengths,
                    offsets=offsets,
                    values=unique_indices,
                    weights=(acc_weights.view(-1) if acc_weights is not None else None),
                )

                ctx.input_features.append(input_feature)
                ctx.reverse_indices.append(reverse_indices)
                features_by_shards.append(dedup_features)

        return features_by_shards

    def _create_inverse_indices_permute_per_sharding(
        self, inverse_indices: Tuple[List[str], torch.Tensor]
    ) -> None:
        if (
            len(self._embedding_names_per_sharding) == 1
            and self._embedding_names_per_sharding[0] == inverse_indices[0]
        ):
            return
        index_per_name = {name: i for i, name in enumerate(inverse_indices[0])}
        permute_per_sharding = []
        for emb_names in self._embedding_names_per_sharding:
            permute = _pin_and_move(
                torch.tensor(
                    [index_per_name[name.split("@")[0]] for name in emb_names]
                ),
                inverse_indices[1].device,
            )
            permute_per_sharding.append(permute)
        self._inverse_indices_permute_per_sharding = permute_per_sharding

    def _compute_sequence_vbe_context(
        self,
        ctx: EmbeddingCollectionContext,
        unpadded_features: KeyedJaggedTensor,
    ) -> None:
        assert (
            unpadded_features.inverse_indices_or_none() is not None
        ), "inverse indices must be provided from KJT if using variable batch size per feature."

        inverse_indices = unpadded_features.inverse_indices()
        stride = inverse_indices[1].numel() // len(inverse_indices[0])
        if self._inverse_indices_permute_per_sharding is None:
            self._create_inverse_indices_permute_per_sharding(inverse_indices)

        if self._features_order:
            unpadded_features = unpadded_features.permute(
                self._features_order,
                #  got `TypeUnion[Module, Tensor]`.
                # pyrefly: ignore[bad-argument-type]
                self._features_order_tensor,
            )

        features_by_sharding = unpadded_features.split(self._feature_splits)
        for i, feature in enumerate(features_by_sharding):
            if self._inverse_indices_permute_per_sharding is not None:
                permute = self._inverse_indices_permute_per_sharding[i]
                permuted_indices = torch.index_select(inverse_indices[1], 0, permute)
            else:
                permuted_indices = inverse_indices[1]
            stride_per_key = _pin_and_move(
                torch.tensor(feature.stride_per_key()), feature.device()
            )
            offsets = _to_offsets(stride_per_key)[:-1].unsqueeze(-1)
            recat = (permuted_indices + offsets).flatten().int()

            if self._need_indices:
                reindexed_lengths, reindexed_values, _ = (
                    torch.ops.fbgemm.permute_1D_sparse_data(
                        recat,
                        feature.lengths(),
                        feature.values(),
                    )
                )
            else:
                reindexed_lengths = torch.index_select(feature.lengths(), 0, recat)
                reindexed_values = None

            reindexed_lengths = reindexed_lengths.view(-1, stride)
            reindexed_length_per_key = _safe_tolist(torch.sum(reindexed_lengths, dim=1))

            ctx.seq_vbe_ctx.append(
                SequenceVBEContext(
                    recat=recat,
                    unpadded_lengths=feature.lengths(),
                    reindexed_lengths=reindexed_lengths,
                    reindexed_length_per_key=reindexed_length_per_key,
                    reindexed_values=reindexed_values,
                )
            )

    # pyrefly: ignore[bad-override]
    def input_dist(
        self,
        ctx: EmbeddingCollectionContext,
        features: TypeUnion[KeyedJaggedTensor, TensorDict],
    ) -> Awaitable[Awaitable[KJTList]]:
        need_permute: bool = True
        if isinstance(features, TensorDict):
            # pyrefly: ignore[bad-argument-type]
            feature_keys = list(features.keys())
            if self._features_order:
                feature_keys = [feature_keys[i] for i in self._features_order]
                need_permute = False
            # pyrefly: ignore[bad-argument-type]
            features = maybe_td_to_kjt(features, feature_keys)
        if self._has_uninitialized_input_dist:
            self._create_input_dist(input_feature_names=features.keys(), ctx=ctx)
            self._has_uninitialized_input_dist = False
        with torch.no_grad():
            unpadded_features = None
            original_features = features
            if features.variable_stride_per_key():
                unpadded_features = features
                features = pad_vbe_kjt_lengths(unpadded_features)

            if need_permute and self._features_order:
                features = features.permute(
                    self._features_order,
                    #  but got `TypeUnion[Module, Tensor]`.
                    # pyrefly: ignore[bad-argument-type]
                    self._features_order_tensor,
                )
                # For non-VBE: defer clearing original KJT tensor storage
                # until after all pipelined modules' input_dist calls
                # complete, to avoid freeing shared features.
                # For VBE: deferred until after _compute_sequence_vbe_context
                # which still needs the original (unpadded) features.
                if self._free_features_storage_early and unpadded_features is None:
                    ctx.early_releasable_inputs.append(original_features)
            features_by_shards = features.split(self._feature_splits)
            features_by_shards = may_collect_feature_scores(
                features_by_shards,
                self._enabled_feature_score_auto_collection,
                self._sharding_type_feature_score_mapping,
            )
            if self._use_index_dedup:
                features_by_shards = self._dedup_indices(ctx, features_by_shards)

            awaitables = []
            for input_dist, features, sharding_type in zip(
                self._input_dists, features_by_shards, self._sharding_type_to_sharding
            ):
                with maybe_annotate_embedding_event(
                    EmbeddingEvent.KJT_SPLITS_DIST, self._module_fqn, sharding_type
                ):
                    awaitables.append(input_dist(features))

                ctx.sharding_contexts.append(
                    SequenceShardingContext(
                        features_before_input_dist=features,
                        unbucketize_permute_tensor=(
                            input_dist.unbucketize_permute_tensor
                            if isinstance(input_dist, RwSparseFeaturesDist)
                            else None
                        ),
                    )
                )
            if unpadded_features is not None:
                self._compute_sequence_vbe_context(ctx, unpadded_features)
                # Defer clearing original KJT tensor storage now that VBE
                # context computation is done. permute() created independent
                # tensors for the main input_dist path.
                if (
                    self._free_features_storage_early
                    and need_permute
                    and self._features_order
                ):
                    ctx.early_releasable_inputs.append(original_features)

        return KJTListSplitsAwaitable(
            awaitables,
            ctx,
            self._module_fqn,
            list(self._sharding_type_to_sharding.keys()),
        )

    def compute(
        self, ctx: EmbeddingCollectionContext, dist_input: KJTList
    ) -> List[torch.Tensor]:
        ret: List[torch.Tensor] = []
        for lookup, features, sharding_ctx, sharding_type in zip(
            self._lookups,
            dist_input,
            ctx.sharding_contexts,
            self._sharding_type_to_sharding,
        ):
            sharding_ctx.lengths_after_input_dist = features.lengths().view(
                -1, features.stride()
            )
            embedding_dim = self._embedding_dim_for_sharding_type(sharding_type)
            ret.append(lookup(features).view(-1, embedding_dim))
        return ret

    def output_dist(
        self, ctx: EmbeddingCollectionContext, output: List[torch.Tensor]
    ) -> LazyAwaitable[Dict[str, JaggedTensor]]:
        awaitables_per_sharding: List[Awaitable[torch.Tensor]] = []
        features_before_all2all_per_sharding: List[KeyedJaggedTensor] = []
        for odist, embeddings, sharding_ctx in zip(
            self._output_dists,
            output,
            ctx.sharding_contexts,
        ):
            awaitables_per_sharding.append(odist(embeddings, sharding_ctx))
            features_before_all2all_per_sharding.append(
                #  got `Optional[KeyedJaggedTensor]`.
                # pyrefly: ignore[bad-argument-type]
                sharding_ctx.features_before_input_dist
            )
        return EmbeddingCollectionAwaitable(
            awaitables_per_sharding=awaitables_per_sharding,
            features_per_sharding=features_before_all2all_per_sharding,
            embedding_names_per_sharding=self._embedding_names_per_sharding,
            need_indices=self._need_indices,
            features_to_permute_indices=self._features_to_permute_indices,
            ctx=ctx,
            use_gather_select=self._use_gather_select,
            use_gather_select_per_sharding=self._use_gather_select_per_sharding,
            use_sorted_select=self._use_sorted_select,
            sorted_select_direct_rows=self._sorted_select_direct_rows,
            sorted_select_batch_segment_rows=self._sorted_select_batch_segment_rows,
            use_packed_jagged_tensor=self._use_packed_jagged_tensor,
            use_lean_gather_backward=self._use_lean_gather_backward,
            use_row_direct_sorted_backward=self._use_row_direct_sorted_backward,
        )

    def _compute_and_output_dist_per_sharding(
        self,
        index: int,
        features: KeyedJaggedTensor,
        sharding_ctx: SequenceShardingContext,
        resize_awaitables: List[Awaitable[torch.Tensor]],
        seg_plan_inputs: Optional[List[Optional[Tuple[bool, int]]]] = None,
    ) -> Awaitable[torch.Tensor]:
        """Local lookup plus output dist for a single sharding. Appends whether the
        lookup output requires grad and its width to ``seg_plan_inputs`` if given."""
        lookup = self._lookups[index]
        odist = self._output_dists[index]
        sharding_type = self._sharding_types[index]

        embedding_dim = self._embedding_dim_for_sharding_type(sharding_type)

        with maybe_annotate_embedding_event(
            EmbeddingEvent.LOOKUP, self._module_fqn, sharding_type
        ):
            embs = lookup(features)

            if MemoryStashingManager.is_enabled():
                stash_result = MemoryStashingManager.stash_embedding_weights(
                    lookup, caller=self.__class__.__name__
                )
                if stash_result is not None:
                    await_restore, *_ = stash_result
                    embs.register_hook(await_restore)

            if hasattr(lookup, "get_resize_awaitables"):
                # pyrefly: ignore[not-callable]
                resize_awaitables.extend(lookup.get_resize_awaitables())

            if self.post_lookup_tracker_fn is not None:
                self.post_lookup_tracker_fn(features, embs, self, None)

            if seg_plan_inputs is not None:
                seg_plan_inputs.append((embs.requires_grad, embedding_dim))

        with maybe_annotate_embedding_event(
            EmbeddingEvent.OUTPUT_DIST, self._module_fqn, sharding_type
        ):
            awaitable = odist(embs.view(-1, embedding_dim), sharding_ctx)

            if self.post_odist_tracker_fn is not None:
                self.post_odist_tracker_fn()

        return awaitable

    def compute_and_output_dist(
        self, ctx: EmbeddingCollectionContext, input: KJTList
    ) -> LazyAwaitable[Dict[str, JaggedTensor]]:
        """Lookup + output dist for every sharding.

        When `ctx.defer_dp_lookup` is set, the returned lazy awaitable holds the
        data-parallel lookup until it is consumed. All other sharding lookups and
        output distributions start immediately.
        """
        defer_dp = ctx.defer_dp_lookup and self._dp_index is not None
        seg_plan_inputs: Optional[List[Optional[Tuple[bool, int]]]] = (
            [] if self._seg_pre_plan_wanted() else None
        )
        awaitables_per_sharding: List[Awaitable[torch.Tensor]] = []
        features_before_all2all_per_sharding: List[KeyedJaggedTensor] = []
        resize_awaitables: List[Awaitable[torch.Tensor]] = []

        for index, (features, sharding_ctx) in enumerate(
            zip(input, ctx.sharding_contexts)
        ):
            sharding_ctx.lengths_after_input_dist = features.lengths().view(
                -1, features.stride()
            )
            if defer_dp and index == self._dp_index:
                awaitables_per_sharding.append(
                    DPLookupAwaitable(
                        partial(
                            self._compute_and_output_dist_per_sharding,
                            index,
                            features,
                            sharding_ctx,
                            # This accumulator is shared with the result awaitable,
                            # which waits for resize work after all shard outputs.
                            resize_awaitables,
                        )
                    )
                )
                if seg_plan_inputs is not None:
                    # The deferred lookup has not run; its sharding gets no plan.
                    seg_plan_inputs.append(None)
            else:
                awaitables_per_sharding.append(
                    self._compute_and_output_dist_per_sharding(
                        index,
                        features,
                        sharding_ctx,
                        resize_awaitables,
                        seg_plan_inputs,
                    )
                )

            features_before_all2all_per_sharding.append(
                # pyrefly: ignore[bad-argument-type]
                sharding_ctx.features_before_input_dist
            )

        if self._seq_unbucketize_compose_wanted():
            ctx.composed_reverse_indices = self._compose_reverse_indices(
                ctx, awaitables_per_sharding
            )
        if seg_plan_inputs is not None:
            ctx.seg_plans = self._build_seg_plans(ctx, seg_plan_inputs)

        return EmbeddingCollectionAwaitable(
            awaitables_per_sharding=awaitables_per_sharding,
            features_per_sharding=features_before_all2all_per_sharding,
            embedding_names_per_sharding=self._embedding_names_per_sharding,
            need_indices=self._need_indices,
            features_to_permute_indices=self._features_to_permute_indices,
            ctx=ctx,
            module_fqn=self._module_fqn,
            sharding_types=list(self._sharding_type_to_sharding.keys()),
            use_gather_select=self._use_gather_select,
            use_gather_select_per_sharding=self._use_gather_select_per_sharding,
            use_sorted_select=self._use_sorted_select,
            sorted_select_direct_rows=self._sorted_select_direct_rows,
            sorted_select_batch_segment_rows=self._sorted_select_batch_segment_rows,
            use_packed_jagged_tensor=self._use_packed_jagged_tensor,
            use_lean_gather_backward=self._use_lean_gather_backward,
            use_row_direct_sorted_backward=self._use_row_direct_sorted_backward,
            resize_awaitables=resize_awaitables,
        )

    def _seq_unbucketize_compose_wanted(self) -> bool:
        """use_seq_unbucketize_compose for a collection with index dedup, in eager
        training: compute_and_output_dist then folds each row-wise unbucketize
        permute into the dedup reverse_indices (see _compose_reverse_indices)."""
        return (
            self._use_seq_unbucketize_compose
            and self._use_index_dedup
            and not self._use_packed_jagged_tensor
            and self.training
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.jit.is_scripting()
            and not torch.fx._symbolic_trace.is_fx_tracing()
        )

    def _compose_reverse_indices(
        self,
        ctx: EmbeddingCollectionContext,
        awaitables_per_sharding: List[Awaitable[torch.Tensor]],
    ) -> List[Optional[_ComposedReverseIndices]]:
        """Per sharding, ``permute.index_select(0, reverse_indices)`` for a
        dedup'd, non-VBE sharding with distinct embedding names whose output dist
        is the row-wise sequence dist and whose awaitable offers its unbucketize
        ``permute`` over the sharding's dedup ids; else None. The expansion then
        gathers the all-to-all rows directly: row k is all-to-all row
        ``permute[reverse_indices[k]]`` either way. Only the row-wise dist is
        composed because its permute (from block bucketization) is a bijection:
        each all-to-all row is then one logical row, so the backward sums the
        same gradient rows of it in the same order and rounds once, as without
        composition. Records one event after the builds for a wait on another
        stream."""
        composed: List[Optional[_ComposedReverseIndices]] = []
        for i, (awaitable, sharding_ctx, names) in enumerate(
            zip(
                awaitables_per_sharding,
                ctx.sharding_contexts,
                self._embedding_names_per_sharding,
            )
        ):
            entry = None
            features = sharding_ctx.features_before_input_dist
            permute = (
                awaitable.unbucketize_permute_for_compose()
                if isinstance(awaitable, SequenceEmbeddingsAwaitable)
                and isinstance(self._output_dists[i], RwSequenceEmbeddingDist)
                and features is not None
                and i < len(ctx.reverse_indices)
                and i >= len(ctx.seq_vbe_ctx)
                and len(set(names)) == len(names)
                else None
            )
            if permute is not None and features is not None:
                reverse_indices = ctx.reverse_indices[i]
                if (
                    permute.dim() == 1
                    and reverse_indices.dim() == 1
                    and permute.device == reverse_indices.device
                    and permute.numel() == features.values().numel()
                ):
                    with record_function("## seq_unbucketize_compose ##"):
                        indices = permute.index_select(0, reverse_indices).to(
                            reverse_indices.dtype
                        )
                    entry = _ComposedReverseIndices(
                        indices, cast(SequenceEmbeddingsAwaitable, awaitable)
                    )
            composed.append(entry)
        built = [c for c in composed if c is not None and c.stream is not None]
        if built and not torch.cuda.is_current_stream_capturing():
            stream = built[0].stream
            assert stream is not None
            ready = cast(torch.cuda.Event, stream.record_event())
            for c in built:
                c.ready = ready
        return composed

    def _seg_pre_plan_wanted(self) -> bool:
        """For a collection whose dedup expansion runs the row-direct sorted
        backward, in eager training outside CUDA graph capture (where that
        backward builds its own plan): compute_and_output_dist then builds that
        backward's plans (see _build_seg_plans)."""
        return (
            self._use_row_direct_sorted_backward
            and self._use_sorted_select
            and self._use_index_dedup
            and not self._use_packed_jagged_tensor
            and torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not torch.jit.is_scripting()
            and not torch.fx._symbolic_trace.is_fx_tracing()
            and not (
                torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()
            )
        )

    def _build_seg_plans(
        self,
        ctx: EmbeddingCollectionContext,
        seg_plan_inputs: List[Optional[Tuple[bool, int]]],
    ) -> List[Optional["SortedSegPlan"]]:
        """Per sharding, the build_sorted_plan of the sorted expansion in
        construct_jagged_tensors: its dedup reverse_indices into the sharding's
        output rows (one per dedup id, a host-known count) of the lookup's width.
        None without a lookup output that needs a gradient or without
        reverse_indices, or where construct_jagged_tensors takes the gather path
        instead. A sharding with composed reverse_indices is planned for
        those. The backward ignores a plan that does not fit. Records an event
        after the builds for a wait on another stream."""
        from torchrec.modules.sorted_index_select import (
            build_sorted_plan,
            record_sorted_plans_ready,
        )

        sharding_types = list(self._sharding_type_to_sharding.keys())
        plans: List[Optional["SortedSegPlan"]] = []
        for i, (sharding_ctx, inputs) in enumerate(
            zip(ctx.sharding_contexts, seg_plan_inputs)
        ):
            features = sharding_ctx.features_before_input_dist
            plan = None
            if (
                inputs is not None
                and inputs[0]
                and features is not None
                and i < len(ctx.reverse_indices)
            ):
                composed = (
                    ctx.composed_reverse_indices[i]
                    if i < len(ctx.composed_reverse_indices)
                    else None
                )
                reverse_indices = (
                    ctx.reverse_indices[i] if composed is None else composed.indices
                )
                num_rows = features.values().numel()
                takes_gather = (
                    self._gather_select_for(
                        sharding_types[i] if i < len(sharding_types) else None
                    )
                    and reverse_indices.numel() <= 2 * num_rows
                )
                if not takes_gather:
                    plan = build_sorted_plan(reverse_indices, num_rows, inputs[1])
            plans.append(plan)
        record_sorted_plans_ready(plans)
        return plans

    def _gather_select_for(self, sharding_type: Optional[str]) -> bool:
        """The use_gather_select that EmbeddingCollectionAwaitable passes to
        construct_jagged_tensors for ``sharding_type``."""
        per_sharding = self._use_gather_select_per_sharding
        if (
            per_sharding is not None
            and sharding_type is not None
            and sharding_type in per_sharding
        ):
            return per_sharding[sharding_type]
        return self._use_gather_select

    def _embedding_dim_for_sharding_type(self, sharding_type: str) -> int:
        return (
            self._local_embedding_dim
            if sharding_type == ShardingType.COLUMN_WISE.value
            else self._embedding_dim
        )

    def create_rocksdb_hard_link_snapshot(self) -> None:
        for lookup in self._lookups:
            while isinstance(lookup, DistributedDataParallel):
                lookup = lookup.module
            if hasattr(lookup, "create_rocksdb_hard_link_snapshot") and callable(
                # pyrefly: ignore[not-callable]
                lookup.create_rocksdb_hard_link_snapshot()
            ):
                # pyrefly: ignore[not-callable]
                lookup.create_rocksdb_hard_link_snapshot()

    @property
    def fused_optimizer(self) -> KeyedOptimizer:
        return self._optim

    def create_context(self) -> EmbeddingCollectionContext:
        return EmbeddingCollectionContext(sharding_contexts=[])

    def _create_write_dist(self) -> None:
        for sharding in self._sharding_type_to_sharding.values():
            if sharding.enable_embedding_update:
                self._write_dists.append(sharding.create_write_dist())
                self._write_splits.append(sharding._get_num_writable_features())
                self._writable_embedding_names.update(sharding.embedding_names())

    # pyrefly: ignore[bad-override]
    def write_dist(
        self, ctx: EmbeddingCollectionContext, embeddings: KeyedJaggedTensor
    ) -> Awaitable[Awaitable[KJTList]]:
        if not self.enable_embedding_update:
            raise ValueError("enable_embedding_update is False for this collection")
        if not self._write_dists:
            self._create_write_dist()
        if set(embeddings.keys()) != self._writable_embedding_names:
            raise ValueError(
                f"write_dist feature names {embeddings.keys()} do not match expected {self._writable_embedding_names}"
            )
        with torch.no_grad():
            embeddings_by_shards = embeddings.split(self._write_splits)
            awaitables = []
            for write_dist, embeddings in zip(self._write_dists, embeddings_by_shards):
                awaitables.append(write_dist(embeddings))

        return KJTListSplitsAwaitable(
            awaitables,
            ctx,
            self._module_fqn,
            list(self._sharding_type_to_sharding.keys()),
        )

    def update(self, ctx: EmbeddingCollectionContext, dist_input: KJTList) -> None:
        for update, embeddings in zip(
            self._updates,
            dist_input,
        ):
            update(embeddings)


class EmbeddingCollectionSharder(BaseEmbeddingSharder[EmbeddingCollection]):
    def __init__(
        self,
        fused_params: Optional[Dict[str, Any]] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        use_index_dedup: bool = False,
        use_packed_jagged_tensor: bool = False,
        use_row_direct_sorted_backward: bool = False,
        use_seq_unbucketize_compose: bool = False,
    ) -> None:
        super().__init__(fused_params, qcomm_codecs_registry)
        self._use_index_dedup = use_index_dedup
        self._use_packed_jagged_tensor = use_packed_jagged_tensor
        self._use_row_direct_sorted_backward = use_row_direct_sorted_backward
        self._use_seq_unbucketize_compose = use_seq_unbucketize_compose

    @EventLoggingHandler.event_logger(TorchrecComponent.SHARDER)
    # pyrefly: ignore [bad-override]
    def shard(
        self,
        module: EmbeddingCollection,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
        device: Optional[torch.device] = None,
        module_fqn: Optional[str] = None,
    ) -> ShardedEmbeddingCollection:
        return ShardedEmbeddingCollection(
            module,
            params,
            env,
            self.fused_params,
            device,
            qcomm_codecs_registry=self.qcomm_codecs_registry,
            use_index_dedup=self._use_index_dedup,
            use_packed_jagged_tensor=self._use_packed_jagged_tensor,
            module_fqn=module_fqn,
            use_row_direct_sorted_backward=self._use_row_direct_sorted_backward,
            use_seq_unbucketize_compose=self._use_seq_unbucketize_compose,
        )

    def shardable_parameters(
        self, module: EmbeddingCollection
    ) -> Dict[str, nn.Parameter]:
        return {
            name.split(".")[0]: param
            for name, param in module.embeddings.named_parameters()
        }

    def sharding_types(self, compute_device_type: str) -> List[str]:
        types = [
            ShardingType.DATA_PARALLEL.value,
            ShardingType.TABLE_WISE.value,
            ShardingType.COLUMN_WISE.value,
            ShardingType.ROW_WISE.value,
        ]
        return types

    @property
    def module_type(self) -> Type[EmbeddingCollection]:
        return EmbeddingCollection

    @property
    def sharded_module_type(self) -> Type[ShardedEmbeddingCollection]:
        return ShardedEmbeddingCollection
