#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
import logging
from typing import Any, cast, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
from torch import nn
from torchrec.distributed import utils as distributed_utils
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.planner.constants import (
    DEFAULT_PERF_ESTIMATOR,
    POOLING_FACTOR,
)

# Explicit import to ensure default estimator config is registered before factory use.
# This is required for spawned subprocesses where module-level registration
# decorators may not execute before EmbeddingPerfEstimatorFactory.create() is called.
from torchrec.distributed.planner.estimator import (  # noqa: F401
    config as _config_module,
    EmbeddingPerfEstimatorFactory,
)
from torchrec.distributed.planner.shard_estimators import EmbeddingStorageEstimator
from torchrec.distributed.planner.types import (
    Enumerator,
    ParameterConstraints,
    PartitionByType,
    PlannerError,
    PlannerErrorType,
    Shard,
    SharderDataMap,
    ShardEstimator,
    ShardingOption,
    Topology,
)
from torchrec.distributed.planner.utils import build_sharder_data_map, sharder_name
from torchrec.distributed.sharding_plan import calculate_shard_sizes_and_offsets
from torchrec.distributed.types import (
    BoundsCheckMode,
    CacheParams,
    KeyValueParams,
    ModuleSharder,
    ShardingType,
    StorageUsageType,
)
from torchrec.modules.embedding_configs import DataType
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.embedding_tower import EmbeddingTower, EmbeddingTowerCollection
from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection
from torchrec.modules.mc_embedding_modules import (
    BaseManagedCollisionEmbeddingCollection,
)


logger: logging.Logger = logging.getLogger(__name__)


# compute kernels that should only be used if users specified them
GUARDED_COMPUTE_KERNELS: Set[EmbeddingComputeKernel] = {
    EmbeddingComputeKernel.FUSED_TRITON,
    EmbeddingComputeKernel.TRITON_UVM,
    EmbeddingComputeKernel.KEY_VALUE,
    EmbeddingComputeKernel.SSD_VIRTUAL_TABLE,
    EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE,
    EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE,
}

# IntNBit dtypes a training sharder's QUANT_UVM table may be built and priced at
TRAINING_QUANT_UVM_WEIGHT_DTYPES: Set[DataType] = {DataType.INT8, DataType.INT4}

# sharding types that require explicit user specification for feature-processed modules
# row wise sharding uses a different pipelined configuration for feature processing
# to guard against areas that aren't well tested, user must specify row wise sharding
GUARDED_SHARDING_TYPES_FOR_FP_MODULES: Set[str] = {
    ShardingType.ROW_WISE.value,
    ShardingType.TABLE_ROW_WISE.value,
    ShardingType.GRID_SHARD.value,
}


class EmbeddingEnumerator(Enumerator):
    """
    Generates embedding sharding options for given `nn.Module`, considering user provided
    constraints.

    Args:
        topology (Topology): device topology.
        batch_size (int): batch size.
        constraints (Optional[Dict[str, ParameterConstraints]]): dict of parameter names
            to provided ParameterConstraints.
        estimator (Optional[Union[ShardEstimator, List[ShardEstimator]]]): shard performance estimators.
        use_exact_enumerate_order (bool): whether to enumerate shardable parameters in the exact name_children enumeration order
    """

    def __init__(
        self,
        topology: Topology,
        batch_size: int,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        estimator: Optional[Union[ShardEstimator, List[ShardEstimator]]] = None,
        use_exact_enumerate_order: Optional[bool] = False,
    ) -> None:
        self._compute_device: str = topology.compute_device
        self._world_size: int = topology.world_size
        self._local_world_size: int = topology.intra_group_size
        self._batch_size: int = batch_size
        self._constraints = constraints
        self._sharder_map: Dict[str, ModuleSharder[nn.Module]] = {}
        self._sharder_data_map: SharderDataMap = {}
        self._use_exact_enumerate_order: bool = (
            use_exact_enumerate_order if use_exact_enumerate_order else False
        )
        memory_type = (
            "hbm_cap"
            if topology.compute_device in {"cuda", "mtia", "tpu"}
            else "ddr_cap"
        )
        self._device_memory_sizes: Optional[
            List[int]
        ] = (  # only used with custom topology where memory is different within a topology
            topology._custom_topology_data.get_data(memory_type)
            if topology._custom_topology_data
            and topology._custom_topology_data.has_data(memory_type)
            else None
        )
        # Check if any device in the topology has SSD capacity.
        # If no device has ssd > 0, KEY_VALUE should be skipped during enumeration
        # even if it's not in GUARDED_COMPUTE_KERNELS, because fits_in() would
        # reject all KEY_VALUE shards anyway. Skipping early avoids expanding
        # the search space (and potentially exceeding GridSearchProposer's
        # max_proposals limit) with options that can never be selected.
        self._has_ssd: bool = any(device.storage.ssd > 0 for device in topology.devices)

        if estimator:
            self._estimators: List[ShardEstimator] = (
                [estimator] if not isinstance(estimator, list) else estimator
            )
        else:
            self._estimators: List[ShardEstimator] = [
                EmbeddingPerfEstimatorFactory.create(
                    DEFAULT_PERF_ESTIMATOR,
                    topology=topology,
                    constraints=constraints,
                ),
                EmbeddingStorageEstimator(topology=topology, constraints=constraints),
            ]

        # Initializing caching for enumerate
        self._last_stored_search_space: Optional[List[ShardingOption]] = None
        self._last_stored_module: Optional[nn.Module] = None
        self._last_stored_sharders: Optional[List[ModuleSharder[nn.Module]]] = None

    def enumerate(
        self,
        module: nn.Module,
        sharders: List[ModuleSharder[nn.Module]],
    ) -> List[ShardingOption]:
        """
        Generates relevant sharding options given module and sharders.

        Args:
            module (nn.Module): module to be sharded.
            sharders (List[ModuleSharder[nn.Module]]): provided sharders for module.

        Returns:
            List[ShardingOption]: valid sharding options with values populated.
        """

        if (
            self._last_stored_module == module
            and self._last_stored_sharders == sharders
        ):
            assert self._last_stored_search_space is not None
            return copy.deepcopy(self._last_stored_search_space)

        self._sharder_map = {
            sharder_name(sharder.module_type): sharder for sharder in sharders
        }
        self._sharder_data_map = build_sharder_data_map(self._sharder_map)
        sharding_options: List[ShardingOption] = []

        named_modules_queue = [("", module)]
        while named_modules_queue:
            if not self._use_exact_enumerate_order:
                child_path, child_module = named_modules_queue.pop()
            else:
                child_path, child_module = named_modules_queue.pop(0)
            sharder_key = sharder_name(type(child_module))
            sharder = self._sharder_map.get(sharder_key, None)
            if not sharder:
                for n, m in child_module.named_children():
                    if child_path != "":
                        named_modules_queue.append((child_path + "." + n, m))
                    else:
                        named_modules_queue.append((n, m))
                continue

            # Determine the pooling state for all sharding_options using this
            # (child_module, child_path). With this optimization, we change enumerate()
            # from being O(N^2) with respect to the number of tables to O(N). The
            # previous quadratic behavior is because in populate_estimates() invoked below, each
            # sharding_option needs to determine its pooling state, which is does via
            # an expensive O(N) walk through the list of embedding tables. With this
            # change sharding_option.is_pooled becomes O(1).
            is_pooled = ShardingOption.module_pooled(child_module, child_path)

            for name, param in sharder.shardable_parameters(child_module).items():
                (
                    input_lengths,
                    col_wise_shard_dim,
                    cache_params,
                    enforce_hbm,
                    stochastic_rounding,
                    bounds_check_mode,
                    feature_names,
                    output_dtype,
                    device_group,
                    key_value_params,
                ) = _extract_constraints_for_param(self._constraints, name)

                # skip for other device groups
                if device_group and device_group != self._compute_device:
                    continue
                num_buckets = self._get_num_buckets(name, child_module)
                sharding_options_per_table: List[ShardingOption] = []

                for sharding_type in self._filter_sharding_types(
                    name, sharder.sharding_types(self._compute_device), sharder_key
                ):
                    num_twrw_groups = self._extract_num_twrw_groups(name, sharding_type)
                    for compute_kernel in self._filter_compute_kernels(
                        name,
                        sharder.compute_kernels(sharding_type, self._compute_device),
                        sharding_type,
                    ):
                        quantized_weight_dtype: Optional[DataType] = None
                        if (
                            compute_kernel == EmbeddingComputeKernel.QUANT_UVM.value
                            and self._sharder_data_map[sharder_key].storage_usage_type
                            == StorageUsageType.BASE
                        ):
                            quantized_weight_dtype = (
                                self._training_quant_uvm_weight_dtype(name)
                            )
                            if quantized_weight_dtype is None:
                                logger.debug(
                                    f"Not enumerating {compute_kernel} for {name} in a "
                                    "training sharder: its ParameterConstraints do not "
                                    "name that compute kernel."
                                )
                                continue
                        try:
                            (
                                shard_sizes,
                                shard_offsets,
                            ) = calculate_shard_sizes_and_offsets(
                                tensor=param,
                                world_size=self._world_size,
                                local_world_size=self._local_world_size,
                                sharding_type=sharding_type,
                                col_wise_shard_dim=col_wise_shard_dim,
                                device_memory_sizes=self._device_memory_sizes,
                                num_buckets=num_buckets,
                                num_twrw_groups=num_twrw_groups,
                            )
                        except ZeroDivisionError as e:
                            # Re-raise with additional context about the table and module
                            raise ValueError(
                                f"Failed to calculate sharding plan: {str(e)} "
                                f"Context: table_name='{name}', module_path='{child_path}', "
                                f"module_type='{type(child_module).__name__}', "
                                f"sharder='{sharder.__class__.__name__}', "
                                f"tensor.shape={param.shape}, sharding_type='{sharding_type}', "
                                f"compute_kernel='{compute_kernel}', world_size={self._world_size}, "
                                f"local_world_size={self._local_world_size}, "
                                f"col_wise_shard_dim={col_wise_shard_dim}, "
                                f"compute_device='{self._compute_device}'"
                            ) from e
                        dependency = None
                        if isinstance(child_module, EmbeddingTower):
                            dependency = child_path
                        elif isinstance(child_module, EmbeddingTowerCollection):
                            tower_index = _get_tower_index(name, child_module)
                            dependency = child_path + ".tower_" + str(tower_index)
                        sharding_options_per_table.append(
                            ShardingOption(
                                name=name,
                                tensor=param,
                                module=(child_path, child_module),
                                input_lengths=input_lengths,
                                batch_size=self._batch_size,
                                compute_kernel=compute_kernel,
                                sharding_type=sharding_type,
                                partition_by=get_partition_by_type(
                                    sharding_type, num_twrw_groups
                                ),
                                shards=[
                                    Shard(size=size, offset=offset)
                                    for size, offset in zip(shard_sizes, shard_offsets)
                                ],
                                cache_params=cache_params,
                                enforce_hbm=enforce_hbm,
                                stochastic_rounding=stochastic_rounding,
                                bounds_check_mode=bounds_check_mode,
                                dependency=dependency,
                                is_pooled=is_pooled,
                                feature_names=feature_names,
                                output_dtype=output_dtype,
                                key_value_params=key_value_params,
                                stash_weights=self._get_stash_weights(
                                    name, child_module
                                ),
                                num_twrw_groups=num_twrw_groups,
                                quantized_weight_dtype=quantized_weight_dtype,
                            )
                        )
                if not sharding_options_per_table:
                    raise RuntimeError(
                        "No available sharding type and compute kernel combination "
                        f"after applying user provided constraints for {name}. "
                        f"Module: {sharder_key}, sharder: {sharder.__class__.__name__}, compute device: {self._compute_device}. "
                        f"To debug, search above for warning logs about no available sharding types/compute kernels for table: {name}"
                    )

                sharding_options.extend(sharding_options_per_table)

        self.populate_estimates(sharding_options)

        self._last_stored_module = module
        self._last_stored_sharders = sharders

        # Caching the search space with a copy of sharding options, to avoid unexpected modifications to list
        self._last_stored_search_space = copy.deepcopy(sharding_options)
        return sharding_options

    def _extract_num_twrw_groups(
        self, parameter: str, sharding_type: str
    ) -> Optional[int]:
        """
        Return the validated TABLE_ROW_WISE group span.

        `None` and 1 keep the legacy plan. Validate every sharding type because
        the constraint always contributes to the stored-plan fingerprint.
        """
        num_twrw_groups = (
            self._constraints[parameter].num_twrw_groups
            if self._constraints and self._constraints.get(parameter)
            else None
        )
        if num_twrw_groups is None:
            return None
        if num_twrw_groups < 1:
            raise PlannerError(
                error_type=PlannerErrorType.STRICT_CONSTRAINTS,
                message=(
                    f"'{parameter}': num_twrw_groups must be >= 1, "
                    f"got {num_twrw_groups}."
                ),
            )
        max_twrw_groups = self._world_size // self._local_world_size
        if num_twrw_groups > max_twrw_groups:
            raise PlannerError(
                error_type=PlannerErrorType.STRICT_CONSTRAINTS,
                message=(
                    f"'{parameter}': num_twrw_groups={num_twrw_groups} exceeds "
                    f"the {max_twrw_groups} TWRW group(s) available "
                    f"(world_size={self._world_size}, "
                    f"intra_group_size={self._local_world_size}). Each group can "
                    "hold at most one row block of a table."
                ),
            )
        if sharding_type != ShardingType.TABLE_ROW_WISE.value:
            return None
        if num_twrw_groups <= 1 or not distributed_utils.is_twrw_multi_group_enabled():
            return None
        return num_twrw_groups

    def _get_num_buckets(self, parameter: str, module: nn.Module) -> Optional[int]:
        """
        Get the number of buckets for each embedding table.

        Args:
            parameter (str): name of the embedding table.
            module (nn.Module): module to be sharded.

        Returns:
            Optional[int]: Number of buckets for the table, or None if module is not EmbeddingBagCollection or table not found.
        """
        if isinstance(module, EmbeddingBagCollection):
            embedding_configs = module.embedding_bag_configs()
        elif isinstance(module, EmbeddingCollection):
            embedding_configs = module.embedding_configs()
        elif isinstance(module, BaseManagedCollisionEmbeddingCollection):
            all_buckets = module._managed_collision_collection.table_to_number_buckets()
            num_buckets = all_buckets.get(parameter)
            if num_buckets is None:
                return None
            if num_buckets % self._world_size == 0:
                return None
            if not torch._utils_internal.justknobs_check(
                "pytorch/torchrec:enable_uneven_buckets_mpzch",
                default=False,
            ):
                raise ValueError(
                    f"Table '{parameter}' has uneven buckets per rank "
                    f"({num_buckets} buckets across {self._world_size} ranks), but "
                    "uneven-bucket planning is disabled. Enable JK "
                    "'pytorch/torchrec:enable_uneven_buckets_mpzch' to shard "
                    "tables with uneven buckets per rank."
                )
            return num_buckets
        else:
            # Module does not utilize buckets
            return None

        # Find the embedding config for the table with the same name as parameter input
        for config in embedding_configs:
            if config.name == parameter and config.use_virtual_table:
                return config.total_num_buckets

        # If table with matching name not found, return None
        return None

    def _get_stash_weights(self, parameter: str, module: nn.Module) -> bool:
        """Whether EMS (embedding memory stashing) stashes this table's weights.

        Reads the per-table ``stash_weights`` flag, which is set on the embedding
        config before planning by the training framework. The planner uses this to
        reflect the HBM that stashing frees in its storage estimates. Returns
        ``False`` when the module/table has no such config.

        Args:
            parameter (str): name of the embedding table.
            module (nn.Module): module to be sharded.

        Returns:
            bool: the table's ``stash_weights`` flag, or False if not found.
        """
        embedding_configs: Sequence[Any]
        if isinstance(module, EmbeddingBagCollection):
            embedding_configs = module.embedding_bag_configs()
        elif isinstance(module, FeatureProcessedEmbeddingBagCollection):
            # FP-EBC wraps an EmbeddingBagCollection; the enumerator hands the
            # outer FP-EBC here, so unwrap to the inner EBC's configs. The training
            # framework flags these tables for stashing by recursing into the inner
            # EBC, so the planner must read them the same way -- otherwise it
            # under-counts the HBM stashing frees for feature-processed tables.
            embedding_configs = module._embedding_bag_collection.embedding_bag_configs()
        elif isinstance(module, EmbeddingCollection):
            embedding_configs = module.embedding_configs()
        else:
            # Other pooled-embedding modules may expose their per-table
            # configs via a tables() accessor.
            tables_fn = getattr(module, "tables", None)
            if not callable(tables_fn):
                return False
            embedding_configs = cast(Sequence[Any], tables_fn())

        for config in embedding_configs:
            if config.name == parameter:
                return bool(getattr(config, "stash_weights", False))
        return False

    @property
    def sharder_map(self) -> Dict[str, ModuleSharder[nn.Module]]:
        return self._sharder_map

    @property
    def sharder_map(self) -> Dict[str, ModuleSharder[nn.Module]]:
        return self._sharder_map

    @property
    def last_stored_search_space(self) -> Optional[List[ShardingOption]]:
        # NOTE: This is the last search space stored by enumerate(...), do not use
        # this field in place of actually calling enumerate(...) as it will varie for each
        # module/sharders passed in.
        return self._last_stored_search_space

    def populate_estimates(self, sharding_options: List[ShardingOption]) -> None:
        for estimator in self._estimators:
            estimator.estimate(
                sharding_options,
                sharder_data_map=self._sharder_data_map,
            )

    def _filter_sharding_types(
        self, name: str, allowed_sharding_types: List[str], sharder_key: str = ""
    ) -> List[str]:
        # GRID_SHARD is only supported if specified by user in parameter constraints
        # ROW based shardings only supported for FP modules if specified by user in parameter constraints
        if not self._constraints or not self._constraints.get(name):
            filtered = [
                t for t in allowed_sharding_types if t != ShardingType.GRID_SHARD.value
            ]
            # For feature-processed modules, row-wise sharding types require explicit
            # user specification due to potential issues with position weighted FPs
            if "FeatureProcessedEmbeddingBagCollection" in sharder_key:
                filtered = [
                    t
                    for t in filtered
                    if t not in GUARDED_SHARDING_TYPES_FOR_FP_MODULES
                ]
            return filtered
        constraints: ParameterConstraints = self._constraints[name]
        if not constraints.sharding_types:
            filtered = [
                t for t in allowed_sharding_types if t != ShardingType.GRID_SHARD.value
            ]
            # For feature-processed modules, row-wise sharding types require explicit
            # user specification due to potential issues with position weighted FPs
            if "FeatureProcessedEmbeddingBagCollection" in sharder_key:
                filtered = [
                    t
                    for t in filtered
                    if t not in GUARDED_SHARDING_TYPES_FOR_FP_MODULES
                ]
            return filtered
        constrained_sharding_types: List[str] = constraints.sharding_types

        # Filter in ``allowed_sharding_types`` order rather than iterating a set:
        # set-of-str iteration order is PYTHONHASHSEED-dependent, which makes the
        # search space -- and the planner context hash keyed off it -- differ
        # between processes.
        constrained_sharding_type_set = set(constrained_sharding_types)
        filtered_sharding_types = [
            t for t in allowed_sharding_types if t in constrained_sharding_type_set
        ]
        if not filtered_sharding_types:
            logger.warning(
                "No available sharding types after applying user provided "
                f"constraints for {name}. Constrained sharding types: "
                f"{constrained_sharding_types}, allowed sharding types: "
                f"{allowed_sharding_types}, filtered sharding types: "
                f"{filtered_sharding_types}. Please check if the constrained "
                "sharding types are too restrictive, if the sharder allows the "
                "sharding types, or if non-strings are passed in."
            )
        return filtered_sharding_types

    def _training_quant_uvm_weight_dtype(self, name: str) -> Optional[DataType]:
        """
        The IntNBit dtype a training sharder's QUANT_UVM option for `name` is priced and
        built at, or None when that option must not be enumerated.

        A training sharder that offers QUANT_UVM (the inference TBE, IntNBit rows in host
        memory) offers it for every table it shards, so the option is guarded per table:
        only a table whose constraint names the kernel gets it, never one planned without
        constraints.
        Naming it without an INT8/INT4 `quantized_weight_dtype` is a configuration
        error.
        """
        constraints = self._constraints.get(name) if self._constraints else None
        if (
            constraints is None
            or not constraints.compute_kernels
            or EmbeddingComputeKernel.QUANT_UVM.value not in constraints.compute_kernels
        ):
            return None
        if constraints.quantized_weight_dtype not in TRAINING_QUANT_UVM_WEIGHT_DTYPES:
            raise ValueError(
                f"[TorchRec Planner] Table {name} names compute kernel "
                f"{EmbeddingComputeKernel.QUANT_UVM.value} in a training sharder, which "
                "needs ParameterConstraints.quantized_weight_dtype set to one of "
                f"{sorted(d.value for d in TRAINING_QUANT_UVM_WEIGHT_DTYPES)}, got "
                f"{constraints.quantized_weight_dtype}."
            )
        return constraints.quantized_weight_dtype

    def _filter_compute_kernels(
        self,
        name: str,
        allowed_compute_kernels: List[str],
        sharding_type: str,
    ) -> List[str]:
        # setup constrained_compute_kernels
        if (
            self._constraints
            and self._constraints.get(name)
            and self._constraints[name].compute_kernels
        ):
            # pyrefly: ignore[bad-assignment]
            constrained_compute_kernels: List[str] = self._constraints[
                name
            ].compute_kernels
        else:
            constrained_compute_kernels: List[str] = [
                compute_kernel.value
                for compute_kernel in EmbeddingComputeKernel
                if compute_kernel not in GUARDED_COMPUTE_KERNELS
            ]

        constrained_compute_kernel_set = set(constrained_compute_kernels)
        filtered_compute_kernels = [
            k for k in allowed_compute_kernels if k in constrained_compute_kernel_set
        ]
        if EmbeddingComputeKernel.FUSED_TRITON.value in filtered_compute_kernels:
            filtered_compute_kernels = [
                k
                for k in filtered_compute_kernels
                if k != EmbeddingComputeKernel.FUSED.value
            ]
        if EmbeddingComputeKernel.TRITON_UVM.value in filtered_compute_kernels:
            filtered_compute_kernels = [
                k
                for k in filtered_compute_kernels
                if k != EmbeddingComputeKernel.FUSED_UVM.value
            ]

        # Remove KEY_VALUE if no device has SSD capacity — avoids expanding
        # the search space with infeasible options that fits_in() would reject.
        if (
            not self._has_ssd
            and EmbeddingComputeKernel.KEY_VALUE.value in filtered_compute_kernels
        ):
            filtered_compute_kernels.remove(EmbeddingComputeKernel.KEY_VALUE.value)

        # special rules
        if EmbeddingComputeKernel.DENSE.value in filtered_compute_kernels:
            if (
                EmbeddingComputeKernel.FUSED.value in filtered_compute_kernels
            ):  # always false for data_parallel
                filtered_compute_kernels.remove(EmbeddingComputeKernel.DENSE.value)

        if not filtered_compute_kernels:
            logger.warning(
                "No available compute kernels after applying user provided "
                f"constraints for {name}. Constrained compute kernels: "
                f"{constrained_compute_kernels}, allowed compute kernels: "
                f"{allowed_compute_kernels}, filtered compute kernels: "
                f"{filtered_compute_kernels}, sharding type: {sharding_type}. Please check if the constrained "
                "compute kernels are too restrictive, if the sharder allows the "
                "compute kernels, or if non-strings are passed in."
            )
        return filtered_compute_kernels


def _extract_constraints_for_param(
    constraints: Optional[Dict[str, ParameterConstraints]], name: str
) -> Tuple[
    List[float],
    Optional[int],
    Optional[CacheParams],
    Optional[bool],
    Optional[bool],
    Optional[BoundsCheckMode],
    Optional[List[str]],
    Optional[DataType],
    Optional[str],
    Optional[KeyValueParams],
]:
    input_lengths = [POOLING_FACTOR]
    col_wise_shard_dim = None
    cache_params = None
    enforce_hbm = None
    stochastic_rounding = None
    bounds_check_mode = None
    feature_names = None
    output_dtype = None
    device_group = None
    key_value_params = None

    if constraints and constraints.get(name):
        # For nested fields return a deep copy instead
        input_lengths = constraints[name].pooling_factors
        col_wise_shard_dim = constraints[name].min_partition
        cache_params = copy.deepcopy(constraints[name].cache_params)
        enforce_hbm = constraints[name].enforce_hbm
        stochastic_rounding = constraints[name].stochastic_rounding
        bounds_check_mode = constraints[name].bounds_check_mode
        feature_names = constraints[name].feature_names
        output_dtype = constraints[name].output_dtype
        device_group = constraints[name].device_group
        key_value_params = copy.deepcopy(constraints[name].key_value_params)

    return (
        input_lengths,
        col_wise_shard_dim,
        cache_params,
        enforce_hbm,
        stochastic_rounding,
        bounds_check_mode,
        feature_names,
        output_dtype,
        device_group,
        key_value_params,
    )


def get_partition_by_type(
    sharding_type: str, num_twrw_groups: Optional[int] = None
) -> str:
    """
    Gets corresponding partition by type for provided sharding type.

    Args:
        sharding_type (str): sharding type string.
        num_twrw_groups (Optional[int]): TABLE_ROW_WISE group span; > 1 selects
            MULTI_HOST.

    Returns:
        str: the corresponding `PartitionByType` value.
    """

    device_sharding_types = {
        ShardingType.TABLE_WISE.value,
        ShardingType.COLUMN_WISE.value,
    }
    host_sharding_types = {
        ShardingType.TABLE_ROW_WISE.value,
        ShardingType.TABLE_COLUMN_WISE.value,
    }
    uniform_sharding_types = {
        ShardingType.ROW_WISE.value,
        ShardingType.DATA_PARALLEL.value,
    }
    multi_host_sharding_types = {ShardingType.GRID_SHARD.value}

    if sharding_type in device_sharding_types:
        return PartitionByType.DEVICE.value
    elif sharding_type in host_sharding_types:
        # MULTI_HOST already places uniformly across topology groups.
        if (
            sharding_type == ShardingType.TABLE_ROW_WISE.value
            and num_twrw_groups is not None
            and num_twrw_groups > 1
        ):
            return PartitionByType.MULTI_HOST.value
        return PartitionByType.HOST.value
    elif sharding_type in uniform_sharding_types:
        return PartitionByType.UNIFORM.value
    elif sharding_type in multi_host_sharding_types:
        return PartitionByType.MULTI_HOST.value

    raise ValueError(
        f"Unrecognized or unsupported sharding type provided: {sharding_type}"
    )


def _get_tower_index(name: str, child_module: EmbeddingTowerCollection) -> int:
    for i, tower in enumerate(child_module.towers):
        for n, m in tower.named_modules():
            if isinstance(m, nn.Embedding) or isinstance(m, nn.EmbeddingBag):
                table_name = n.split(".")[-1]
                if name == table_name:
                    return i
    raise RuntimeError(
        f"couldn't get the tower index for table {name}, tower collection: {child_module}"
    )
