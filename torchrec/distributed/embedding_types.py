#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import abc
import copy
import logging as logger
from dataclasses import dataclass
from enum import Enum, unique
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
)

import torch

try:
    from fbgemm_gpu.tbe.config.embedding_config import EmbeddingLocation
except ImportError:
    # Fallback for a base-layer fbgemm_gpu that predates the tbe.config leaf module
    # (created 2026-05-06). Tracked via _log_api_usage_once so this can be removed
    # once base layers roll forward (cf. D105254047 for the SSD analogue).
    torch._C._log_api_usage_once(
        "torchrec.distributed.embedding_types.import_failure.tbe_config_types"
    )
    from fbgemm_gpu.split_table_batched_embeddings_ops_common import EmbeddingLocation
from torch import fx, nn
from torch.distributed._tensor import DeviceMesh
from torch.distributed._tensor.placement_types import Placement
from torch.nn.modules.module import _addindent
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.types import (
    Awaitable,
    compute_storage_usage,
    LazyAwaitable,
    ModuleSharder,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardedModule,
    ShardedTensorMetadata,
    ShardingEnv,
    ShardingType,
    ShardMetadata,
    StorageUsageType,
)
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingTableConfig,
    PoolingType,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Multistreamable


@unique
class OptimType(Enum):
    SGD = "SGD"
    LARS_SGD = "LARS_SGD"
    LAMB = "LAMB"
    PARTIAL_ROWWISE_LAMB = "PARTIAL_ROWWISE_LAMB"
    ADAM = "ADAM"
    PARTIAL_ROWWISE_ADAM = "PARTIAL_ROWWISE_ADAM"
    ADAGRAD = "ADAGRAD"
    ROWWISE_ADAGRAD = "ROWWISE_ADAGRAD"
    SHAMPOO = "SHAMPOO"
    SHAMPOO_V2 = "SHAMPOO_V2"
    LION = "LION"
    ADAMW = "ADAMW"
    SHAMPOO_V2_MRS = "SHAMPOO_V2_MRS"
    SHAMPOO_MRS = "SHAMPOO_MRS"
    MUON = "MUON"
    SHAMPOO_V3_MRS = "SHAMPOO_V3_MRS"


@unique
class EmbeddingComputeKernel(Enum):
    DENSE = "dense"
    FUSED = "fused"
    FUSED_UVM = "fused_uvm"
    FUSED_UVM_CACHING = "fused_uvm_caching"
    QUANT = "quant"
    QUANT_UVM = "quant_uvm"
    QUANT_UVM_CACHING = "quant_uvm_caching"
    KEY_VALUE = (
        "key_value"  # ssd as kv backend storage for fully materialized embedding table
    )
    CUSTOMIZED_KERNEL = "customized_kernel"
    SSD_VIRTUAL_TABLE = (
        "ssd_virtual_table"  # ssd as kv backend storage for virtual table
    )
    DRAM_VIRTUAL_TABLE = (
        "dram_virtual_table"  # dram as kv backend storage for virtual table
    )
    DRAM_SSD_VIRTUAL_TABLE = (
        "dram_ssd_virtual_table"  # dram + ssd composite kv backend for virtual table
    )
    FUSED_TRITON = "fused_triton"
    TRITON_UVM = "triton_uvm"
    UNFUSED_TPU = "unfused_tpu"


def output_dtensor_for_table(
    output_dtensor: bool,
    is_2d_parallel: bool,
    compute_kernel: Union[EmbeddingComputeKernel, str],
    sharding_type: Union[ShardingType, str],
    table_name: str,
) -> bool:
    """
    Single source of truth for whether a table's weight and optimizer state are
    exposed as DTensor or ShardedTensor. Shardings (for ``dtensor_metadata``) and
    ``ShardedEmbeddingCollection`` must both use it so they cannot disagree.

    KEY_VALUE tables have no DTensor support. Under 2D parallelism
    (``ShardingEnv2D``, i.e. ``DMPCollection``) ROW_WISE sharded KEY_VALUE tables
    fall back to ShardedTensor over the sharding process group. Every other
    KEY_VALUE combination with ``output_dtensor`` raises.

    Args:
        output_dtensor (bool): ``ShardingEnv.output_dtensor`` of the sharding env.
        is_2d_parallel (bool): whether the sharding env is a ``ShardingEnv2D``.
        compute_kernel (Union[EmbeddingComputeKernel, str]): the table's compute
            kernel, as enum or its string value.
        sharding_type (Union[ShardingType, str]): the table's sharding type, as
            enum or its string value.
        table_name (str): table name, used in the error message.

    Returns:
        bool: True if the table uses DTensor, False if it uses ShardedTensor.

    Raises:
        ValueError: if ``output_dtensor`` is set for a KEY_VALUE table that is
            not ROW_WISE sharded under 2D parallelism.
    """
    if not output_dtensor:
        return False
    kernel = (
        compute_kernel.value
        if isinstance(compute_kernel, EmbeddingComputeKernel)
        else compute_kernel
    )
    if kernel != EmbeddingComputeKernel.KEY_VALUE.value:
        return True
    sharding = (
        sharding_type.value
        if isinstance(sharding_type, ShardingType)
        else sharding_type
    )
    if is_2d_parallel and sharding == ShardingType.ROW_WISE.value:
        return False
    raise ValueError(
        f"KEY_VALUE table {table_name} with {sharding} sharding is not supported "
        f"with output_dtensor (is_2d_parallel={is_2d_parallel}); only row_wise "
        "sharding under ShardingEnv2D (DMPCollection) is supported, using "
        "ShardedTensor"
    )


def compute_kernel_to_embedding_location(
    compute_kernel: EmbeddingComputeKernel,
) -> EmbeddingLocation:
    if compute_kernel in [
        EmbeddingComputeKernel.DENSE,
        EmbeddingComputeKernel.FUSED,
        EmbeddingComputeKernel.QUANT,
        EmbeddingComputeKernel.KEY_VALUE,  # use hbm for cache
        EmbeddingComputeKernel.SSD_VIRTUAL_TABLE,  # use hbm for cache
        EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE,  # use hbm for cache
        EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE,  # use hbm for cache
        EmbeddingComputeKernel.FUSED_TRITON,
        EmbeddingComputeKernel.UNFUSED_TPU,
    ]:
        return EmbeddingLocation.DEVICE
    elif compute_kernel in [
        EmbeddingComputeKernel.FUSED_UVM,
        EmbeddingComputeKernel.QUANT_UVM,
        EmbeddingComputeKernel.TRITON_UVM,
    ]:
        return EmbeddingLocation.MANAGED
    elif compute_kernel in [
        EmbeddingComputeKernel.FUSED_UVM_CACHING,
        EmbeddingComputeKernel.QUANT_UVM_CACHING,
    ]:
        return EmbeddingLocation.MANAGED_CACHING
    else:
        raise ValueError(f"Invalid EmbeddingComputeKernel {compute_kernel}")


class KJTList(Multistreamable):
    def __init__(self, features: List[KeyedJaggedTensor]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __setitem__(self, key: int, item: KeyedJaggedTensor) -> None:
        self.features[key] = item

    def __getitem__(self, key: int) -> KeyedJaggedTensor:
        return self.features[key]

    @torch.jit._drop
    def __iter__(self) -> Iterator[KeyedJaggedTensor]:
        return iter(self.features)

    @torch.jit._drop
    #  inconsistently.
    # pyrefly: ignore[bad-override]
    def record_stream(self, stream: torch.cuda.streams.Stream) -> None:
        for feature in self.features:
            feature.record_stream(stream)

    @torch.jit._drop
    def __fx_create_arg__(self, tracer: torch.fx.Tracer) -> fx.node.Argument:
        return tracer.create_node(
            "call_function",
            KJTList,
            args=(tracer.create_arg(self.features),),
            kwargs={},
        )


@dataclass
class InputDistOutputs(Multistreamable):
    features: KJTList
    unbucketize_permute_tensor: Optional[torch.Tensor] = (
        None  # only used in RW sharding
    )
    bucket_mapping_tensor: Optional[torch.Tensor] = None  # only used in RW sharding
    bucketized_length: Optional[torch.Tensor] = None  # only used in RW sharding

    def record_stream(self, stream: torch.Stream) -> None:
        for feature in self.features:
            # pyrefly: ignore[bad-argument-type]
            feature.record_stream(stream)
        if self.unbucketize_permute_tensor is not None:
            self.unbucketize_permute_tensor.record_stream(stream)
        if self.bucket_mapping_tensor is not None:
            self.bucket_mapping_tensor.record_stream(stream)
        if self.bucketized_length is not None:
            self.bucketized_length.record_stream(stream)


class ListOfKJTList(Multistreamable):
    def __init__(self, features: List[KJTList]) -> None:
        self.features_list = features

    def __len__(self) -> int:
        return len(self.features_list)

    def __setitem__(self, key: int, item: KJTList) -> None:
        self.features_list[key] = item

    def __getitem__(self, key: int) -> KJTList:
        return self.features_list[key]

    @torch.jit._drop
    def __iter__(self) -> Iterator[KJTList]:
        return iter(self.features_list)

    @torch.jit._drop
    def record_stream(self, stream: torch.Stream) -> None:
        for feature in self.features_list:
            # pyrefly: ignore[bad-argument-type]
            feature.record_stream(stream)

    @torch.jit._drop
    def __fx_create_arg__(self, tracer: torch.fx.Tracer) -> fx.node.Argument:
        return tracer.create_node(
            "call_function",
            ListOfKJTList,
            args=(tracer.create_arg(self.features_list),),
            kwargs={},
        )


@dataclass
class ShardedConfig:
    local_rows: int = 0
    local_cols: int = 0


@dataclass
class DTensorMetadata:
    mesh: Optional[DeviceMesh] = None
    placements: Optional[Tuple[Placement, ...]] = None
    size: Optional[Tuple[int, ...]] = None
    stride: Optional[Tuple[int, ...]] = None


@dataclass
class ShardedMetaConfig(ShardedConfig):
    local_metadata: Optional[ShardMetadata] = None
    global_metadata: Optional[ShardedTensorMetadata] = None
    dtensor_metadata: Optional[DTensorMetadata] = None


@dataclass
class EmbeddingAttributes:
    compute_kernel: EmbeddingComputeKernel = EmbeddingComputeKernel.DENSE


@dataclass
class ShardedEmbeddingTable(
    ShardedMetaConfig,
    EmbeddingAttributes,
    EmbeddingTableConfig,
):
    fused_params: Optional[Dict[str, Any]] = None


@dataclass
class GroupedEmbeddingConfig:
    data_type: DataType
    pooling: PoolingType
    is_weighted: bool
    has_feature_processor: bool
    compute_kernel: EmbeddingComputeKernel
    embedding_tables: List[ShardedEmbeddingTable]
    fused_params: Optional[Dict[str, Any]] = None
    # Write-enabled Embedding Tables cannot be grouped with read-only Embedding Tables TBE needs to be separate.
    enable_embedding_update: bool = False

    def feature_hash_sizes(self) -> List[int]:
        feature_hash_sizes = []
        for table in self.embedding_tables:
            feature_hash_sizes.extend(table.num_features() * [table.num_embeddings])
        return feature_hash_sizes

    def num_features(self) -> int:
        num_features = 0
        for table in self.embedding_tables:
            num_features += table.num_features()
        return num_features

    def dim_sum(self) -> int:
        dim_sum = 0
        for table in self.embedding_tables:
            dim_sum += table.num_features() * table.local_cols
        return dim_sum

    def table_names(self) -> List[str]:
        table_names = []
        for table in self.embedding_tables:
            table_names.append(table.name)
        return table_names

    def feature_names(self) -> List[str]:
        feature_names = []
        for table in self.embedding_tables:
            feature_names.extend(table.feature_names)
        return feature_names

    def embedding_dims(self) -> List[int]:
        embedding_dims = []
        for table in self.embedding_tables:
            embedding_dims.extend([table.local_cols] * table.num_features())
        return embedding_dims

    def embedding_names(self) -> List[str]:
        embedding_names = []
        for table in self.embedding_tables:
            embedding_names.extend(table.embedding_names)
        return embedding_names

    def embedding_shard_metadata(self) -> List[Optional[ShardMetadata]]:
        embedding_shard_metadata: List[Optional[ShardMetadata]] = []
        for table in self.embedding_tables:
            for _ in table.feature_names:
                embedding_shard_metadata.append(table.local_metadata)
        return embedding_shard_metadata

    def is_using_virtual_table(self) -> bool:
        return any(table.use_virtual_table for table in self.embedding_tables)


F = TypeVar("F", bound=Multistreamable)
T = TypeVar("T")


class BaseEmbeddingLookup(abc.ABC, nn.Module, Generic[F, T]):
    """
    Interface implemented by different embedding implementations:
    e.g. one, which relies on `nn.EmbeddingBag` or table-batched one, etc.
    """

    @abc.abstractmethod
    def forward(
        self,
        sparse_features: F,
    ) -> T:
        pass


class BaseEmbeddingUpdate(abc.ABC, nn.Module, Generic[F]):
    """
    Interface implemented by different embedding implementations for updating the weights
    """

    @abc.abstractmethod
    def forward(
        self,
        embeddings: F,
    ) -> None:
        pass


class FeatureShardingMixIn:
    """
    Feature Sharding Interface to provide sharding-aware feature metadata.
    """

    def feature_names(self) -> List[str]:
        raise NotImplementedError

    def feature_names_per_rank(self) -> List[List[str]]:
        raise NotImplementedError

    def features_per_rank(self) -> List[int]:
        raise NotImplementedError


class ModuleShardingMixIn:
    """
    The interface to access a sharded module's sharding scheme.
    """

    @property
    def shardings(self) -> Dict[str, FeatureShardingMixIn]:
        raise NotImplementedError


Out = TypeVar("Out")
CompIn = TypeVar("CompIn", KJTList, ListOfKJTList, KeyedJaggedTensor)
DistOut = TypeVar("DistOut")
ShrdCtx = TypeVar("ShrdCtx", bound=Multistreamable)
DPLookupResult = TypeVar("DPLookupResult")


class DPLookupAwaitable(LazyAwaitable[DPLookupResult]):
    """Defers data-parallel lookup and output distribution until needed."""

    def __init__(self, lookup: Callable[[], Awaitable[DPLookupResult]]) -> None:
        super().__init__()
        self._lookup = lookup
        self._awaitable: Optional[Awaitable[DPLookupResult]] = None

    def _wait_impl(self) -> DPLookupResult:
        if self._awaitable is None:
            self._awaitable = self._lookup()
        return self._awaitable.wait()


class ShardedEmbeddingModule(
    ShardedModule[CompIn, DistOut, Out, ShrdCtx],
    ModuleShardingMixIn,
):
    """
    All model-parallel embedding modules implement this interface.
    Inputs and outputs are data-parallel.

    Args::
        qcomm_codecs_registry (Optional[Dict[str, QuantizedCommCodecs]]) : Mapping of CommOp name to QuantizedCommCodecs
    """

    @abc.abstractmethod
    def __init__(
        self, qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None
    ) -> None:
        # pyrefly: ignore[missing-attribute]
        super().__init__(qcomm_codecs_registry)

        self._input_dists: List[nn.Module] = []
        self._lookups: List[nn.Module] = []
        self._output_dists: List[nn.Module] = []
        self.post_lookup_tracker_fn: Optional[
            Callable[
                [
                    KeyedJaggedTensor,
                    torch.Tensor,
                    Optional[nn.Module],
                    Optional[torch.Tensor],
                ],
                None,
            ]
        ] = None
        self.post_odist_tracker_fn: Optional[Callable[..., None]] = None

    def prefetch(
        self,
        dist_input: CompIn,
        forward_stream: Optional[Union[torch.cuda.Stream, torch.mtia.Stream]] = None,
        ctx: Optional[ShrdCtx] = None,
    ) -> None:
        """
        Prefetch input features for each lookup module.
        """
        assert isinstance(dist_input, Iterable)
        for feature, emb_lookup in zip(dist_input, self._lookups):
            while isinstance(emb_lookup, DistributedDataParallel):
                emb_lookup = emb_lookup.module
            # pyrefly: ignore[not-callable]
            emb_lookup.prefetch(sparse_features=feature, forward_stream=forward_stream)

    def extra_repr(self) -> str:
        """
        Pretty prints representation of the module's lookup modules, input_dists and output_dists
        """

        def loop(key: str, modules: List[nn.Module]) -> List[str]:
            child_lines = []
            if len(modules) > 0:
                child_lines.append("(" + key + "): ")
            for module in modules:
                mod_str = repr(module)
                mod_str = _addindent(mod_str, 2)
                child_lines.append(mod_str)
            return child_lines

        rep = []
        rep.extend(loop("lookups", self._lookups))
        rep.extend(loop("_input_dists", self._input_dists))
        rep.extend(loop("_output_dists", self._output_dists))

        return "\n ".join(rep)

    def train(self, mode: bool = True):
        r"""Set the module in training mode."""
        super().train(mode)

        # adding additional handling for lookups
        for lookup in self._lookups:
            lookup.train(mode)

        return self

    def register_post_lookup_tracker_fn(
        self,
        record_fn: Callable[
            [
                KeyedJaggedTensor,
                torch.Tensor,
                Optional[nn.Module],
                Optional[torch.Tensor],
            ],
            None,
        ],
    ) -> None:
        """
        Register a function to be called after lookup is done. This is used for
        tracking the lookup results and optimizer states.

        Args:
            record_fn (Callable[[KeyedJaggedTensor, torch.Tensor,Optional[nn.Module]], None]): A custom record function to be called after lookup is done.

        """
        if self.post_lookup_tracker_fn is not None:
            logger.warning(
                "[ModelDeltaTracker] Custom record function already defined, overriding with new callable"
            )
        self.post_lookup_tracker_fn = record_fn

    def register_post_odist_tracker_fn(
        self,
        record_fn: Callable[..., None],
    ) -> None:
        """
        Register a function to be called after registering odist awaitable.

        Args:
            record_fn (Callable[Callable[..., None]):

        """
        if self.post_odist_tracker_fn is not None:
            logger.warning(
                "[ModelDeltaTracker] Compaction function already defined, overriding with new callable"
            )
        self.post_odist_tracker_fn = record_fn

    @property
    def unsharded_module_type(self) -> Type[nn.Module]:
        """
        As this is the generic ShardedEmbeddingModule class, simply
        return the generic nn.Module type. In the inherited classes of
        ShardedEmbeddingModule, the specific unsharded module type will
        be returned.
        """
        return nn.Module


M = TypeVar("M", bound=nn.Module)


class BaseEmbeddingSharder(ModuleSharder[M]):
    supports_fused_triton: bool = False
    # Whether this sharder's sharded module can build and serve a quant_uvm table (the
    # inference TBE in a training plan): it must skip the table's torch state and refuse
    # to run until the table is filled (QuantUvmServingGate). Opt in per sharder.
    supports_quant_uvm: bool = False

    def __init__(
        self,
        fused_params: Optional[Dict[str, Any]] = None,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
        sharded_module_order_overwrite: Optional[List[str]] = None,
    ) -> None:
        super().__init__(qcomm_codecs_registry=qcomm_codecs_registry)

        # TODO remove after decoupling
        self._fused_params = fused_params
        self._sharded_module_order_overwrite = sharded_module_order_overwrite

    def sharding_types(self, compute_device_type: str) -> List[str]:

        if compute_device_type in {"mtia"}:
            return [
                ShardingType.TABLE_WISE.value,
                ShardingType.COLUMN_WISE.value,
                ShardingType.TABLE_COLUMN_WISE.value,
                ShardingType.ROW_WISE.value,
                ShardingType.TABLE_ROW_WISE.value,
                ShardingType.GRID_SHARD.value,
            ]

        types = [
            ShardingType.DATA_PARALLEL.value,
            ShardingType.TABLE_WISE.value,
            ShardingType.COLUMN_WISE.value,
            ShardingType.TABLE_COLUMN_WISE.value,
        ]
        if compute_device_type in {"cuda", "tpu"}:
            types += [
                ShardingType.ROW_WISE.value,
                ShardingType.TABLE_ROW_WISE.value,
                ShardingType.GRID_SHARD.value,
            ]

        return types

    def compute_kernels(
        # TODO remove after decoupling
        self,
        sharding_type: str,
        compute_device_type: str,
    ) -> List[str]:
        ret: List[str] = []
        if sharding_type != ShardingType.DATA_PARALLEL.value:
            ret += [
                EmbeddingComputeKernel.FUSED.value,
            ]
            if compute_device_type in {"cuda"}:
                ret += [
                    EmbeddingComputeKernel.FUSED_UVM.value,
                    EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
                    EmbeddingComputeKernel.KEY_VALUE.value,
                    EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
                    EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
                    EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
                ]
                if self.supports_fused_triton:
                    ret.append(EmbeddingComputeKernel.FUSED_TRITON.value)
                    ret.append(EmbeddingComputeKernel.TRITON_UVM.value)
            if compute_device_type in {"tpu"}:
                ret += [EmbeddingComputeKernel.UNFUSED_TPU.value]
            if (
                self.supports_quant_uvm
                and compute_device_type in {"cuda", "cpu"}
                and sharding_type
                in {ShardingType.COLUMN_WISE.value, ShardingType.TABLE_WISE.value}
            ):
                # The inference TBE (IntNBit rows in host memory), e.g. for an eval
                # of tables too large for the training kernel, on the devices that TBE
                # is built and tested for. The planner offers it only to a table whose
                # constraints name it with an INT8/INT4 quantized_weight_dtype.
                ret += [EmbeddingComputeKernel.QUANT_UVM.value]
        else:
            # TODO re-enable model parallel and dense
            ret += [
                EmbeddingComputeKernel.DENSE.value,
            ]
        return ret

    @property
    def fused_params(self) -> Optional[Dict[str, Any]]:
        return self._fused_params

    def storage_usage(
        self, tensor: torch.Tensor, compute_device_type: str, compute_kernel: str
    ) -> Dict[str, int]:
        """
        List of system resources and corresponding usage given a compute device and
        compute kernel
        """
        return compute_storage_usage(
            tensor, compute_device_type, compute_kernel, StorageUsageType.BASE
        )

    def key_value_l1_grouping_sharding_types(self, module: M) -> Set[str]:
        """
        Sharding types for which `key_value_grouped_configs_per_rank` can build
        `module`'s key-value TBE groups before sharding. The planner books the L1
        of key-value tables sharded these ways from those groups under
        `KeyValueL1Booking.POST_PARTITION`. Default: none.
        """
        return set()

    def key_value_grouped_configs_per_rank(
        self,
        module: M,
        params: Dict[str, ParameterSharding],
        env: ShardingEnv,
    ) -> List[List[GroupedEmbeddingConfig]]:
        """
        For each rank of `env`, the key-value (`EmbeddingComputeKernel.KEY_VALUE`)
        `GroupedEmbeddingConfig`s the module sharded by `params` would build, for
        the tables of the sharding types `key_value_l1_grouping_sharding_types`
        declares. Implementations must use the functions sharding itself uses, so
        that the groups cannot drift from the runtime's.
        """
        raise NotImplementedError(
            f"{type(self).__name__} declares no key-value L1 grouping"
        )


class BaseGroupedFeatureProcessor(nn.Module):
    """
    Abstract base class for grouped feature processor
    """

    @abc.abstractmethod
    def forward(
        self,
        features: KeyedJaggedTensor,
    ) -> KeyedJaggedTensor:
        pass


class BaseQuantEmbeddingSharder(ModuleSharder[M]):
    def __init__(
        self,
        fused_params: Optional[Dict[str, Any]] = None,
        shardable_params: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self._fused_params: Optional[Dict[str, Any]] = (
            copy.deepcopy(fused_params) if fused_params is not None else fused_params
        )
        if not shardable_params:
            shardable_params = []
        self._shardable_params: List[str] = shardable_params

    def sharding_types(self, compute_device_type: str) -> List[str]:
        types = [
            ShardingType.TABLE_WISE.value,
            ShardingType.ROW_WISE.value,
            ShardingType.COLUMN_WISE.value,
        ]

        return types

    def shardable_parameters(self, module: M) -> Dict[str, nn.Parameter]:

        shardable_params: Dict[str, nn.Parameter] = {}
        for name, param in module.state_dict().items():
            if name.endswith(".weight"):
                table_name = name.split(".")[-2]
                shardable_params[table_name] = param

        if self._shardable_params:
            assert all(
                table_name in self._shardable_params
                for table_name in shardable_params.keys()
            ) or all(
                table_name not in self._shardable_params
                for table_name in shardable_params.keys()
            ), f"Cannot partially shard {type(module)}, please check sharder kwargs"
            shardable_params = {
                table_name: param
                for table_name, param in shardable_params.items()
                if table_name in self._shardable_params
            }

        return shardable_params

    def compute_kernels(
        self, sharding_type: str, compute_device_type: str
    ) -> List[str]:
        ret = [
            EmbeddingComputeKernel.QUANT.value,
        ]
        if compute_device_type in {"cuda"}:
            ret += [
                EmbeddingComputeKernel.QUANT_UVM.value,
                EmbeddingComputeKernel.QUANT_UVM_CACHING.value,
            ]
        return ret

    @property
    def fused_params(self) -> Optional[Dict[str, Any]]:
        return self._fused_params

    def storage_usage(
        self, tensor: torch.Tensor, compute_device_type: str, compute_kernel: str
    ) -> Dict[str, int]:
        """
        List of system resources and corresponding usage given a compute device and
        compute kernel
        """
        return compute_storage_usage(
            tensor, compute_device_type, compute_kernel, StorageUsageType.BASE_QUANT
        )
