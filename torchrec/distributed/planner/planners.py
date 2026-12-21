#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
import json
import logging
import time
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import reduce, wraps
from time import perf_counter
from typing import Callable, cast, Dict, Iterator, List, Optional, Tuple, TypeVar, Union

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.distributed_c10d import _get_object_coll_device
from torchrec.distributed.collective_utils import invoke_on_rank_and_broadcast_result
from torchrec.distributed.comm import get_local_size, get_topology_domain_multiple
from torchrec.distributed.embedding_types import (
    BaseEmbeddingSharder,
    EmbeddingComputeKernel,
)
from torchrec.distributed.logging_handlers import (
    EventLoggingHandler,
    OptimizationTechnique,
    TorchrecComponent,
)
from torchrec.distributed.planner.constants import BATCH_SIZE, HBM_CAP, MAX_SIZE
from torchrec.distributed.planner.enumerators import EmbeddingEnumerator
from torchrec.distributed.planner.partitioners import GreedyPerfPartitioner
from torchrec.distributed.planner.perf_models import NoopPerfModel
from torchrec.distributed.planner.proposers import (
    GreedyProposer,
    GridSearchProposer,
    UniformProposer,
)
from torchrec.distributed.planner.stats import EmbeddingStats
from torchrec.distributed.planner.storage_reservations import (
    FixedAbsoluteStorageReservation,
    HeuristicalStorageReservation,
    SKUAwareStorageReservation,
)
from torchrec.distributed.planner.types import (
    Enumerator,
    hash_planner_context_inputs,
    hash_planner_context_inputs_str,
    KeyValueL1Booking,
    ParameterConstraints,
    Partitioner,
    PerfModel,
    PlanDebugStats,
    PlanLoader,
    PlannerContextFingerprintError,
    PlannerError,
    PlannerErrorType,
    Proposer,
    Shard,
    ShardingOption,
    Stats,
    Storage,
    StorageReservation,
    Topology,
)
from torchrec.distributed.planner.utils import (
    bytes_to_gb,
    reset_shard_rank,
    sharder_name,
    storage_repr_in_gb,
)
from torchrec.distributed.sharding_plan import get_default_sharders, placement
from torchrec.distributed.types import (
    EmbeddingModuleShardingPlan,
    EnumerableShardingSpec,
    ModuleSharder,
    ParameterSharding,
    ShardingEnv,
    ShardingPlan,
    ShardingPlanner,
    ShardingType,
    ShardMetadata,
)
from torchrec.distributed.utils import get_device_hbm_cap, get_device_type, none_throws

try:
    # This is a safety measure against torch package issues for when
    # Torchrec is included in the inference side model code. We should
    # remove this once we are sure all model side packages have the required
    # dependencies
    from torchrec.distributed.logger import _torchrec_method_logger
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.planner.planners.import_failure._torchrec_method_logger"
    )

    def _torchrec_method_logger(*args, **kwargs):
        """A no-op decorator that accepts any arguments."""

        def decorator(func):
            return func

        return decorator


try:
    # This is a safety measure against torch package issues for when
    # Torchrec is included in the inference side model code. We should
    # remove this once we are sure all model side packages have the required
    # dependencies
    from torchrec.distributed.logging_handlers import (
        detect_technique,
        log_kvzch_summary,
        log_mpzch_summary,
        log_offloading_summary,
        log_planner_config,
        log_planning_result,
        log_proposer_result,
        log_search_space_summary,
        log_ssd_offloading_config,
        log_storage_reservation,
        log_table_assignment,
        log_table_constraints,
    )
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.planner.planners.import_failure.logging_handlers"
    )

    def detect_technique(*args, **kwargs):
        return None

    def log_offloading_summary(*args, **kwargs) -> None:
        pass

    def log_planner_config(*args, **kwargs) -> None:
        pass

    def log_planning_result(*args, **kwargs) -> None:
        pass

    def log_proposer_result(*args, **kwargs) -> None:
        pass

    def log_search_space_summary(*args, **kwargs) -> None:
        pass

    def log_storage_reservation(*args, **kwargs) -> None:
        pass

    def log_table_assignment(*args, **kwargs) -> None:
        pass

    def log_ssd_offloading_config(*args, **kwargs) -> None:
        pass

    def log_mpzch_summary(*args, **kwargs) -> None:
        pass

    def log_kvzch_summary(*args, **kwargs) -> None:
        pass

    def log_table_constraints(*args, **kwargs) -> None:
        pass


logger: logging.Logger = logging.getLogger(__name__)


def to_sharding_plan(
    sharding_options: List[ShardingOption],
    topology: Topology,
) -> ShardingPlan:

    compute_device = topology.compute_device
    local_size = topology.local_world_size

    plan = {}
    for sharding_option in sharding_options:
        shards = sharding_option.shards
        sharding_type = sharding_option.sharding_type

        module_plan = plan.get(sharding_option.path, EmbeddingModuleShardingPlan())
        module_plan[sharding_option.name] = ParameterSharding(
            sharding_spec=(
                None
                if sharding_type == ShardingType.DATA_PARALLEL.value
                else EnumerableShardingSpec(
                    [
                        ShardMetadata(
                            shard_sizes=shard.size,
                            shard_offsets=shard.offset,
                            placement=placement(
                                compute_device, cast(int, shard.rank), local_size
                            ),
                        )
                        for shard in shards
                    ]
                )
            ),
            sharding_type=sharding_type,
            compute_kernel=sharding_option.compute_kernel,
            ranks=[cast(int, shard.rank) for shard in shards],
            cache_params=sharding_option.cache_params,
            enforce_hbm=sharding_option.enforce_hbm,
            stochastic_rounding=sharding_option.stochastic_rounding,
            bounds_check_mode=sharding_option.bounds_check_mode,
            output_dtype=sharding_option.output_dtype,
            key_value_params=sharding_option.key_value_params,
            bag_size_hints=(
                [
                    max(0, round(input_length))
                    for input_length in sharding_option.input_lengths
                ]
                if sharding_option.compute_kernel
                in {
                    EmbeddingComputeKernel.FUSED_TRITON.value,
                    EmbeddingComputeKernel.TRITON_UVM.value,
                }
                else None
            ),
            num_twrw_groups=sharding_option.num_twrw_groups,
            quantized_weight_dtype=sharding_option.quantized_weight_dtype,
        )
        plan[sharding_option.path] = module_plan
    # pyrefly: ignore[bad-argument-type]
    return ShardingPlan(plan)


def _module_in_device_group(
    shardable_params: Dict[str, nn.Parameter],
    constraints: Dict[str, ParameterConstraints],
    device_group: str,
) -> bool:
    # Check if any parameter that will actually be sharded belongs to the device group.
    # We iterate over shardable_params (params that will be sharded) and check if
    # they have constraints matching the target device_group.
    for param_name in shardable_params:
        if (
            param_name in constraints
            and constraints[param_name].device_group == device_group
        ):
            return True
    return False


def validate_modules_inclusion_in_sharding_plan(
    sharding_plan: ShardingPlan,
    module: nn.Module,
    sharders: List[ModuleSharder[nn.Module]],
    constraints: Optional[Dict[str, ParameterConstraints]] = None,
    device_group: Optional[str] = None,
) -> None:
    """
    Validates that all shardable modules in the model are included in the sharding plan.

    This function traverses through the module hierarchy to identify all shardable
    modules (modules that have a corresponding sharder AND have shardable parameters)
    and validates that each one is present in the final sharding plan.

    A module is only expected to be in the sharding plan if:
    1. It has a corresponding sharder (by module type)
    2. The sharder's shardable_parameters() returns at least one parameter for it
    3. If device_group is specified, the module's constraint must match the device_group

    This handles cases where a sharder is configured to only shard specific tables
    (e.g., via shardable_params filter), leaving some modules with no parameters
    to shard. It also supports group-based validation for HeteroEmbeddingShardingPlanner
    where modules are partitioned across different device groups.

    Args:
        sharding_plan (ShardingPlan): The final sharding plan to validate.
        module (nn.Module): The root module to traverse and validate.
        sharders (List[ModuleSharder[nn.Module]]): The list of sharders used for
            sharding. These define which module types are considered shardable.
        constraints (Optional[Dict[str, ParameterConstraints]]): Per-table constraints
            for sharding. Required when device_group is specified.
        device_group (Optional[str]): If specified, only validate modules that belong
            to this device group. This is used by HeteroEmbeddingShardingPlanner to
            validate per-group sharding plans.

    Raises:
        PlannerError: If any shardable module with shardable parameters
            is not found in the sharding plan.
    """
    if device_group is not None and constraints is None:
        raise ValueError(
            "device_group is set but constraints is None; "
            "device_group filtering requires constraints to be provided"
        )

    sharder_map = {sharder_name(sharder.module_type): sharder for sharder in sharders}
    expected_modules: set[str] = set()

    named_modules_queue = deque([("", module)])
    while named_modules_queue:
        child_path, child_module = named_modules_queue.popleft()
        sharder_key = sharder_name(type(child_module))
        sharder = sharder_map.get(sharder_key, None)

        if not sharder:
            for n, m in child_module.named_children():
                if child_path != "":
                    named_modules_queue.append((child_path + "." + n, m))
                else:
                    named_modules_queue.append((n, m))
            continue

        shardable_params = sharder.shardable_parameters(child_module)
        if shardable_params:
            if device_group is not None and constraints is not None:
                if _module_in_device_group(shardable_params, constraints, device_group):
                    expected_modules.add(child_path)
            else:
                expected_modules.add(child_path)
            # Skip traversing children of a module that will be sharded.
            # The children are internal implementation details (e.g., _embedding_module
            # inside ManagedCollisionEmbeddingCollection) and should not be separately
            # validated or included in the sharding plan.
            continue

        # Continue traversing children only if this module doesn't have a sharder
        # or has no shardable parameters
        for n, m in child_module.named_children():
            if child_path != "":
                named_modules_queue.append((child_path + "." + n, m))
            else:
                named_modules_queue.append((n, m))

    plan_modules = set(sharding_plan.plan.keys())
    missing_modules = sorted(expected_modules - plan_modules)

    if missing_modules:
        group_info = f" for device group '{device_group}'" if device_group else ""
        msg = (
            f"The following shardable modules are not present in the "
            f"sharding plan{group_info}: {missing_modules}."
        )
        logging.error(msg)
        raise PlannerError(
            error_type=PlannerErrorType.MISSING_MODULE_IN_PLAN,
            message=msg,
        )


def validate_rank_assignment(sharding_plan: ShardingPlan, topology: Topology) -> None:
    """
    Validates that all shards in the given sharding plan have valid rank assignments.

    This function iterates through each module and parameter in the provided sharding plan,
    checking that each shard's placement has a valid rank (i.e., not None, not negative, and
    less than the topology's world size). If any shard fails these checks, a PlannerError is raised.

    Args:
        sharding_plan (ShardingPlan): The sharding plan to validate.
        topology (Topology): The topology containing world size information.

    Raises:
        PlannerError: If any shard has an invalid rank assignment or if a sharding spec is missing.
    """
    for module_name, module_plan in sharding_plan.plan.items():
        # pyrefly: ignore[missing-attribute]
        for param_name, param_plan in module_plan.items():
            if param_plan.sharding_spec is not None:
                for shard in param_plan.sharding_spec.shards:
                    if shard.placement.rank() is None or shard.placement.rank() < 0:
                        msg = f"Rank is not assigned for shard {shard}"
                        logging.error(msg)
                        raise PlannerError(
                            error_type=PlannerErrorType.INVALID_RANK_ASSIGNMENT,
                            message=msg,
                        )
                    if shard.placement.rank() >= topology.world_size:
                        msg = f"Shard {shard} has rank {shard.placement.rank()} which is greater than world size {dist.get_world_size()}."
                        logging.error(msg)
                        raise PlannerError(
                            error_type=PlannerErrorType.INVALID_RANK_ASSIGNMENT,
                            message=msg,
                        )
            else:
                msg = f"Sharding spec not found for {module_name}.{param_name}"
                logging.warning(msg)


_VALID_COMPUTE_KERNELS: set[str] = {k.value for k in EmbeddingComputeKernel}

_CACHING_KERNELS: set[str] = {
    EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
    EmbeddingComputeKernel.QUANT_UVM_CACHING.value,
}


def validate_compute_kernels(
    best_plan: List[ShardingOption],
) -> None:
    """
    Validates that compute kernel selections in the sharding plan are valid and
    consistent with other sharding option attributes.

    Args:
        best_plan: The selected sharding options comprising the plan.

    Raises:
        PlannerError: If any sharding option has an invalid or inconsistent
            compute kernel configuration.
    """
    violations: List[str] = []

    for so in best_plan:
        fqn = so.fqn
        kernel = so.compute_kernel

        if kernel not in _VALID_COMPUTE_KERNELS:
            violations.append(f"{fqn}: unknown compute kernel '{kernel}'")
            continue

        if (
            kernel == EmbeddingComputeKernel.DENSE.value
            and so.sharding_type != ShardingType.DATA_PARALLEL.value
        ):
            violations.append(
                f"{fqn}: DENSE kernel requires DATA_PARALLEL sharding, "
                f"got '{so.sharding_type}'"
            )

        if kernel in _CACHING_KERNELS:
            clf = so.cache_load_factor
            if clf is not None and (clf <= 0 or clf >= 1):
                violations.append(
                    f"{fqn}: {kernel} requires cache_load_factor strictly "
                    f"between 0 and 1, got {clf}"
                )

        # Validate storage for all kernels (negative storage is invalid for any kernel)
        storage = so.total_storage
        if storage.hbm < 0:
            violations.append(
                f"{fqn}: {kernel} has negative HBM storage ({storage.hbm})"
            )
        if storage.ddr < 0:
            violations.append(
                f"{fqn}: {kernel} has negative DDR storage ({storage.ddr})"
            )

    if violations:
        for v in violations:
            logging.warning(f"Compute kernel validation: {v}")
        msg = (
            "Compute kernel validation failed with "
            f"{len(violations)} violation(s):\n"
            + "\n".join(f"  - {v}" for v in violations)
        )
        raise PlannerError(
            error_type=PlannerErrorType.INVALID_COMPUTE_KERNEL,
            message=msg,
        )


def extract_plan(
    search_space: List[ShardingOption],
    loaded_sharding_options: Dict[int, ShardingOption],
) -> List[ShardingOption]:

    new_search_space: List[ShardingOption] = []
    seen_hash_set = set()

    for so in search_space:

        # Validate that the storage hash is unique and isn't mapped to multiple sharding options
        if so.storage_hash() in seen_hash_set:
            raise PlannerError(
                error_type=PlannerErrorType.PLAN_LOADING_FAILED,
                message=f"Found a duplicate storage hash {so.storage_hash()} for FQNs {[so.fqn for so in search_space]}\n",
            )
        else:
            seen_hash_set.add(so.storage_hash())

        loaded_so = loaded_sharding_options.get(so.storage_hash())
        if loaded_so is not None:
            new_search_space.append(
                ShardingOption(
                    name=so.name,
                    tensor=so.tensor,
                    module=so.module,
                    input_lengths=so.input_lengths,
                    batch_size=so.batch_size,
                    compute_kernel=so.compute_kernel,
                    sharding_type=so.sharding_type,
                    partition_by=so.partition_by,
                    # We only need to update the shards from the loaded plan
                    shards=loaded_so.shards,
                    cache_params=so.cache_params,
                    enforce_hbm=so.enforce_hbm,
                    stochastic_rounding=so.stochastic_rounding,
                    bounds_check_mode=so.bounds_check_mode,
                    dependency=so.dependency,
                    is_pooled=so.is_pooled,
                    feature_names=so.feature_names,
                    output_dtype=so.output_dtype,
                    key_value_params=so.key_value_params,
                    num_twrw_groups=so.num_twrw_groups,
                    quantized_weight_dtype=so.quantized_weight_dtype,
                )
            )

    # Validate that populated search space is the same size as the enumerated search space
    if len(loaded_sharding_options) != len(new_search_space):
        raise PlannerError(
            error_type=PlannerErrorType.PLAN_LOADING_FAILED,
            message=f"Loaded sharding options from Storage, but not all search space is covered. Merged search space len {len(new_search_space)} != loaded Sharding options len {len(loaded_sharding_options)}\n",
        )
    return new_search_space


@dataclass
class _SearchResult:
    best_plan: Optional[List[ShardingOption]] = None
    best_perf_rating: float = MAX_SIZE
    # Under KeyValueL1Booking.POST_PARTITION, for best_plan: each rank's checked L1,
    # and its checked HBM (placed, less the booked L1, plus the checked L1).
    best_key_value_l1: Optional[List[int]] = None
    best_checked_hbm: Optional[List[int]] = None
    lowest_storage: Storage = field(
        default_factory=lambda: Storage(MAX_SIZE, MAX_SIZE, MAX_SIZE)
    )
    last_planner_error: Optional[PlannerError] = None
    last_proposal: List[ShardingOption] = field(default_factory=list)
    # From after the proposers are loaded to the end of the search.
    seconds: float = 0.0


def _is_key_value_l1_eligible(
    option: ShardingOption, sharders_by_type: Dict[str, ModuleSharder[nn.Module]]
) -> bool:
    """Whether POST_PARTITION books this option's L1 from its sharder's TBE groups."""
    if option.compute_kernel != EmbeddingComputeKernel.KEY_VALUE.value:
        return False
    sharder = sharders_by_type.get(option.module_type_key)
    return isinstance(
        sharder, BaseEmbeddingSharder
    ) and option.sharding_type in sharder.key_value_l1_grouping_sharding_types(
        option.module[1]
    )


@contextmanager
def _key_value_l1_left_out(
    search_space: List[ShardingOption],
    sharders_by_type: Dict[str, ModuleSharder[nn.Module]],
    enabled: bool,
) -> Iterator[None]:
    """
    While enabled, every eligible key-value shard's storage books no L1 (its
    `key_value_l1_bytes` taken out of `hbm`); the storage objects are restored on
    exit, so nothing leaks into a later search or into the shards' estimates.
    """
    saved: List[Tuple[Shard, Storage]] = []
    try:
        if enabled:
            for option in search_space:
                if _is_key_value_l1_eligible(option, sharders_by_type):
                    for shard in option.shards:
                        storage = none_throws(shard.storage)
                        saved.append((shard, storage))
                        shard.storage = Storage(
                            hbm=storage.hbm - shard.key_value_l1_bytes,
                            ddr=storage.ddr,
                            ssd=storage.ssd,
                        )
        yield
    finally:
        for shard, storage in saved:
            shard.storage = storage


def _add_back_key_value_l1(
    plan: List[ShardingOption],
    sharders_by_type: Dict[str, ModuleSharder[nn.Module]],
) -> None:
    """Undoes `_key_value_l1_left_out` on a copy taken while it was in effect."""
    for option in plan:
        if _is_key_value_l1_eligible(option, sharders_by_type):
            for shard in option.shards:
                storage = none_throws(shard.storage)
                shard.storage = Storage(
                    hbm=storage.hbm + shard.key_value_l1_bytes,
                    ddr=storage.ddr,
                    ssd=storage.ssd,
                )


class _DefaultTopology(Topology):
    """A homogeneous topology inferred from this rank's selected device."""

    def __init__(self, device: torch.device, world_size: int) -> None:
        super().__init__(
            local_world_size=get_local_size(world_size),
            world_size=world_size,
            compute_device=device.type,
            hbm_cap=get_device_hbm_cap(device),
            pod_size=get_topology_domain_multiple(),
        )


_CollectivePlan = TypeVar("_CollectivePlan", bound=Callable[..., ShardingPlan])


def _with_collective_hbm(plan: _CollectivePlan) -> _CollectivePlan:
    """Limit a default CUDA topology to the smallest device while rank 0 plans."""

    @wraps(plan)
    def wrapped(
        self: "EmbeddingPlannerBase",
        module: nn.Module,
        sharders: Optional[List[ModuleSharder[nn.Module]]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> ShardingPlan:
        group = dist.group.WORLD if pg is None else pg
        if group is None or group.size() == 1:
            return plan(self, module, sharders, pg)

        # All ranks must participate even when only the leader has an
        # explicit topology. Use the same fallback as an offline CUDA plan.
        topology = self._topology
        inferred = (
            isinstance(topology, _DefaultTopology) and topology.compute_device == "cuda"
        )
        local_cap = topology.devices[0].storage.hbm if inferred else HBM_CAP
        capacity = torch.tensor(
            local_cap, dtype=torch.int64, device=_get_object_coll_device(group)
        )
        dist.reduce(capacity, op=dist.ReduceOp.MIN, group=group, group_dst=0)

        # Peers only receive the plan. They need neither a device-to-host
        # read of the capacity nor changes to their own topology.
        if group.rank() != 0 or not inferred:
            return plan(self, module, sharders, pg)

        shared_cap = int(capacity.item())
        try:
            for device in topology.devices:
                device.storage.hbm = shared_cap
            return plan(self, module, sharders, pg)
        finally:
            for device in topology.devices:
                device.storage.hbm = local_cap

    return cast(_CollectivePlan, wrapped)


class EmbeddingPlannerBase(ShardingPlanner):
    """
    Base class for embedding sharding planners that provides common initialization
    and shared functionality.

    Args:
        topology (Optional[Topology]): the topology of the current process group.
            By default CUDA planning uses local device memory, or the group
            minimum during collective planning. An explicit topology on the
            planning rank takes precedence.
        batch_size (Optional[int]): the batch size of the model.
        enumerator (Optional[Enumerator]): the enumerator to use
        storage_reservation (Optional[StorageReservation]): the storage reservation to use
        stats (Optional[Union[Stats, List[Stats]]]): the stats to use
        constraints (Optional[Dict[str, ParameterConstraints]]): per table constraints
            for sharding.
        debug (bool): whether to print debug information.
        callbacks (Optional[List[Callable[[List[ShardingOption]], List[ShardingOption]]]):
            callback functions to apply to plans.
        timeout_seconds (Optional[int]): timeout for planning in seconds.
        heuristical_storage_reservation_percentage (float): percentage of storage to reserve for sparse archs.
    """

    def __init__(
        self,
        topology: Optional[Topology] = None,
        batch_size: Optional[int] = None,
        enumerator: Optional[Enumerator] = None,
        storage_reservation: Optional[StorageReservation] = None,
        stats: Optional[Union[Stats, List[Stats]]] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        debug: bool = True,
        callbacks: Optional[
            List[Callable[[List[ShardingOption]], List[ShardingOption]]]
        ] = None,
        timeout_seconds: Optional[int] = None,
        heuristical_storage_reservation_percentage: float = 0.15,
    ) -> None:
        if topology is None:
            topology = _DefaultTopology(
                torch.device(get_device_type()), dist.get_world_size()
            )
        self._topology: Topology = topology
        self._batch_size: int = batch_size if batch_size else BATCH_SIZE
        self._constraints = constraints
        self._enumerator: Enumerator = (
            enumerator
            if enumerator
            else EmbeddingEnumerator(
                topology=topology,
                batch_size=self._batch_size,
                constraints=constraints,
            )
        )
        self._storage_reservation: StorageReservation = (
            storage_reservation
            if storage_reservation
            else HeuristicalStorageReservation(
                percentage=heuristical_storage_reservation_percentage
            )
        )

        if stats is not None:
            self._stats: List[Stats] = [stats] if not isinstance(stats, list) else stats
        else:
            self._stats = [EmbeddingStats()]

        self._debug = debug
        self._callbacks: List[
            Callable[[List[ShardingOption]], List[ShardingOption]]
        ] = ([] if callbacks is None else callbacks)
        if timeout_seconds is not None:
            assert timeout_seconds > 0, "Timeout must be positive"
        self._timeout_seconds = timeout_seconds
        # Part of the planner context fingerprint; EmbeddingShardingPlanner sets it.
        self._key_value_l1_booking: KeyValueL1Booking = KeyValueL1Booking.PER_SHARD

    @EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)
    @_with_collective_hbm
    def collective_plan(
        self,
        module: nn.Module,
        sharders: Optional[List[ModuleSharder[nn.Module]]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> ShardingPlan:
        """
        Call self.plan(...) on rank 0 and broadcast

        Args:
            module (nn.Module): the module to shard.
            sharders (Optional[List[ModuleSharder[nn.Module]]]): the sharders to use for sharding
            pg (Optional[dist.ProcessGroup]): the process group to use for collective operations

        Returns:
            ShardingPlan: the sharding plan for the module.
        """
        if pg is None:
            assert dist.is_initialized(), (
                "The default process group is not yet initialized. "
                "Please call torch.distributed.init_process_group() first before invoking this. "
                "If you are not within a distributed environment, use the single rank version plan() instead."
            )
            pg = none_throws(dist.GroupMember.WORLD)

        if sharders is None:
            sharders = get_default_sharders()
        return invoke_on_rank_and_broadcast_result(
            # pyrefly: ignore[bad-argument-type]
            pg,
            0,
            self.plan,
            module,
            sharders,
        )

    def hash_planner_context_inputs(self) -> int:
        """
        Generates a hash for all planner inputs except for partitioner, proposer, performance model, and stats.
        These are all the inputs needed to verify whether a previously generated sharding plan is still valid in a new context.

        Returns:
            Generates a hash capturing topology, batch size, enumerator, storage reservation, stats and constraints.
        """
        return hash_planner_context_inputs(
            self._topology,
            self._batch_size,
            self._enumerator,
            self._storage_reservation,
            self._constraints,
            key_value_l1_booking=self._key_value_l1_booking,
        )

    def hash_planner_context_inputs_str(self) -> str:
        """
        Generates a hash for all planner inputs except for partitioner, proposer, performance model, and stats.
        These are all the inputs needed to verify whether a previously generated sharding plan is still valid in a new context.

        Returns:
            Generates a hash capturing topology, batch size, enumerator, storage reservation, stats and constraints.
        """
        return hash_planner_context_inputs_str(
            self._topology,
            self._batch_size,
            self._enumerator,
            self._storage_reservation,
            self._constraints,
            key_value_l1_booking=self._key_value_l1_booking,
        )

    def get_selected_options(self) -> List[ShardingOption]:
        """The chosen per-shard ShardingOptions from the most recent ``plan()``.

        The unified PlannerExecutor reads this to build the per-table breakdown
        and the peak per-rank storage estimates on the ShardingPlanResult. Every
        planner run under that executor must override it to return the plan it
        selected. The base raises (rather than returning ``[]``) so a planner that
        forgets to expose its plan fails loudly instead of silently reporting
        empty options and zero-byte estimates on a successful plan.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement get_selected_options() to expose "
            "its selected ShardingOptions to the planner executor."
        )

    def get_search_space(self) -> Optional[List[ShardingOption]]:
        """The full enumerated candidate set from the most recent ``plan()``.

        Optional observability hook (unlike ``get_selected_options``): the unified
        executor reads it only when the request opts into capturing the search
        space. ``None`` means the planner did not enumerate -- either ``plan()``
        has not run, or the planner does not enumerate at all (e.g. a plan loaded
        from Manifold) -- and is deliberately distinct from ``[]`` (ran, but no
        candidates), mirroring ``get_selected_options``.
        """
        return None


class EmbeddingShardingPlanner(EmbeddingPlannerBase):
    """
    Provides an optimized sharding plan for a given module with shardable parameters
    according to the provided sharders, topology, and constraints.

    Args:
        topology (Optional[Topology]): the topology of the current process group.
            By default CUDA planning uses local device memory, or the group
            minimum during collective planning. An explicit topology on the
            planning rank takes precedence.
        batch_size (Optional[int]): the batch size of the model.
        enumerator (Optional[Enumerator]): the enumerator to use
        storage_reservation (Optional[StorageReservation]): the storage reservation to use
        proposer (Optional[Union[Proposer, List[Proposer]]]): the proposer(s) to use
        partitioner (Optional[Partitioner]): the partitioner to use
        performance_model (Optional[PerfModel]): the performance model to use
        stats (Optional[Union[Stats, List[Stats]]]): the stats to use
        constraints (Optional[Dict[str, ParameterConstraints]]): per table constraints
            for sharding.
        debug (bool): whether to print debug information.
        key_value_l1_booking (KeyValueL1Booking): how to book device memory for the
            L1 cache of key-value tables; PER_SHARD (the default) or POST_PARTITION.

    Example::

        ebc = EmbeddingBagCollection(tables=eb_configs, device=torch.device("meta"))
        planner = EmbeddingShardingPlanner()
        plan = planner.plan(
            module=ebc,
            sharders=[EmbeddingBagCollectionSharder()],
        )

    """

    @_torchrec_method_logger()
    def __init__(
        self,
        topology: Optional[Topology] = None,
        batch_size: Optional[int] = None,
        enumerator: Optional[Enumerator] = None,
        storage_reservation: Optional[StorageReservation] = None,
        proposer: Optional[Union[Proposer, List[Proposer]]] = None,
        partitioner: Optional[Partitioner] = None,
        performance_model: Optional[PerfModel] = None,
        stats: Optional[Union[Stats, List[Stats]]] = None,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        debug: bool = True,
        callbacks: Optional[
            List[Callable[[List[ShardingOption]], List[ShardingOption]]]
        ] = None,
        timeout_seconds: Optional[int] = None,
        plan_loader: Optional[PlanLoader] = None,
        key_value_l1_booking: KeyValueL1Booking = KeyValueL1Booking.PER_SHARD,
    ) -> None:
        super().__init__(
            topology=topology,
            batch_size=batch_size,
            enumerator=enumerator,
            storage_reservation=storage_reservation,
            stats=stats,
            constraints=constraints,
            debug=debug,
            callbacks=callbacks,
            timeout_seconds=timeout_seconds,
        )
        if not isinstance(key_value_l1_booking, KeyValueL1Booking):
            raise TypeError(
                f"key_value_l1_booking must be a KeyValueL1Booking, got {key_value_l1_booking!r}"
            )
        self._key_value_l1_booking = key_value_l1_booking
        # Under POST_PARTITION: each rank's key-value L1 (bytes) on the last plan().
        self._key_value_l1_per_rank: Optional[List[int]] = None
        self._partitioner: Partitioner = (
            partitioner if partitioner else GreedyPerfPartitioner()
        )
        if proposer:
            self._proposers: List[Proposer] = (
                [proposer] if not isinstance(proposer, list) else proposer
            )
        else:
            self._proposers = [
                GridSearchProposer(),
                GreedyProposer(),
                GreedyProposer(use_depth=False),
                UniformProposer(),
            ]
        self._perf_model: PerfModel = (
            performance_model
            if performance_model
            else NoopPerfModel(topology=self._topology)
        )

        self.plan_loader = plan_loader

        self._num_proposals: int = 0
        self._num_plans: int = 0
        self._best_plan: Optional[List[ShardingOption]] = None
        # None until plan() runs (distinct from [] = ran with no candidates), so
        # get_search_space consumers can tell "not run" from "empty".
        self._search_space: Optional[List[ShardingOption]] = None

    def get_selected_options(self) -> List[ShardingOption]:
        # The winning proposal from the last plan(); None until plan() runs (or
        # [] on a failed plan whose shards were reset to rank -1).
        return self._best_plan or []

    def get_search_space(self) -> Optional[List[ShardingOption]]:
        # The full enumerated candidate set from the last plan(); None until plan()
        # runs, then the (possibly empty) enumerated list.
        return self._search_space

    def get_key_value_l1_per_rank(self) -> Optional[List[int]]:
        """
        Under ``KeyValueL1Booking.POST_PARTITION``: the device bytes of key-value L1
        the last plan() checked on each rank for the plan its search chose (the
        eligible shards' runtime TBE groups; other key-value shards are in their
        storage). That is the plan before ``callbacks`` run: as under PER_SHARD, a
        callback's changes are not re-checked. None otherwise: under PER_SHARD, when
        no plan was found, when the plan was loaded (``plan_loader``) rather than
        searched, and on every rank but 0 under ``collective_plan``, which plans on
        rank 0 only.
        """
        return self._key_value_l1_per_rank

    @EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)
    @_with_collective_hbm
    def collective_plan(
        self,
        module: nn.Module,
        sharders: Optional[List[ModuleSharder[nn.Module]]] = None,
        pg: Optional[dist.ProcessGroup] = None,
    ) -> ShardingPlan:
        """
        Call self.plan(...) on rank 0 and broadcast

        Args:
            module (nn.Module): the module to shard.
            sharders (Optional[List[ModuleSharder[nn.Module]]]): the sharders to use for sharding
            pg (Optional[dist.ProcessGroup]): the process group to use for collective operations

        Returns:
            ShardingPlan: the sharding plan for the module.
        """
        if pg is None:
            assert dist.is_initialized(), (
                "The default process group is not yet initialized. "
                "Please call torch.distributed.init_process_group() first before invoking this. "
                "If you are not within a distributed environment, use the single rank version plan() instead."
            )
            pg = none_throws(dist.GroupMember.WORLD)

        if sharders is None:
            sharders = get_default_sharders()
        return invoke_on_rank_and_broadcast_result(
            # pyrefly: ignore[bad-argument-type]
            pg,
            0,
            self.plan,
            module,
            sharders,
        )

    @EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)
    @_torchrec_method_logger()
    def plan(
        self,
        module: nn.Module,
        sharders: List[ModuleSharder[nn.Module]],
    ) -> ShardingPlan:
        """
        Provides an optimized sharding plan for a given module with shardable parameters
        according to the provided sharders, topology, and constraints.

        Args:
            module (nn.Module): the module to shard.
            sharders (List[ModuleSharder[nn.Module]]): the sharders to use for sharding.

        Returns:
            ShardingPlan: the sharding plan for the module.
        """
        self._num_proposals = 0
        self._num_plans = 0
        self._key_value_l1_per_rank = None

        start_time = perf_counter()
        best_plan = None
        lowest_storage = Storage(MAX_SIZE, MAX_SIZE, MAX_SIZE)
        last_planner_error: Optional[PlannerError] = None
        last_proposal: List[ShardingOption] = []
        best_perf_rating = MAX_SIZE

        storage_constraint: Topology = self._storage_reservation.reserve(
            topology=self._topology,
            batch_size=self._batch_size,
            module=module,
            sharders=sharders,
            constraints=self._constraints,
        )
        global_storage_capacity = reduce(
            lambda x, y: x + y,
            [device.storage for device in self._topology.devices],
        )
        storage_policy = self._storage_reservation.__class__.__name__
        storage_percentage = getattr(self._storage_reservation, "_percentage", None)

        _technique = detect_technique(
            list(self._constraints.values()) if self._constraints else []
        )

        dense_storage = getattr(self._storage_reservation, "_dense_storage", None)
        kjt_storage = getattr(self._storage_reservation, "_kjt_storage", None)
        log_storage_reservation(
            reservation_type=storage_policy,
            percentage=storage_percentage,
            dense_hbm_bytes=dense_storage.hbm if dense_storage else None,
            kjt_hbm_bytes=kjt_storage.hbm if kjt_storage else None,
            original_hbm_per_rank=self._topology.devices[0].storage.hbm,
            available_hbm_per_rank=storage_constraint.devices[0].storage.hbm,
            planner_type=self.__class__.__name__,
            technique=_technique,
            hbm_reserved_bytes=getattr(
                self._storage_reservation, "_hbm_reserved_bytes", None
            ),
        )

        log_planner_config(
            {
                "planner_type": self.__class__.__name__,
                "proposers": ",".join(p.__class__.__name__ for p in self._proposers),
                "partitioner": self._partitioner.__class__.__name__,
                "perf_model": self._perf_model.__class__.__name__,
                "timeout_s": (
                    str(self._timeout_seconds) if self._timeout_seconds else "none"
                ),
                "num_table_constraints": (
                    str(len(self._constraints)) if self._constraints else "0"
                ),
            },
            technique=_technique,
        )
        if self._constraints:
            log_table_constraints(
                self._constraints, self.__class__.__name__, technique=_technique
            )

        search_space = self._enumerator.enumerate(
            module=module,
            sharders=sharders,
        )
        # Retain the full enumerated candidate set for optional observability
        # capture (see get_search_space); read by the executor only when the
        # request opts into capturing the search space.
        self._search_space = search_space
        if not search_space:
            # No shardable parameters
            return ShardingPlan({})

        log_search_space_summary(search_space, self.__class__.__name__)

        num_shardable_tables = len({so.name for so in search_space})

        proposals_per_proposer: Dict[str, Dict[str, object]] = {}
        planner_time_seconds = 0.0

        loaded_sharding_options = None
        loaded_best_plan: List[ShardingOption] = []

        if self.plan_loader is not None:
            try:
                current_planner_hash = self.hash_planner_context_inputs_str()
            except PlannerContextFingerprintError:
                logger.warning(
                    "Unable to validate the stored plan without a stable planner "
                    "context fingerprint; generating a fresh plan",
                    exc_info=True,
                )
            else:
                self._loader_plan_validation(
                    current_planner_hash=current_planner_hash,
                    loaded_plan_hash=self.plan_loader.plan_context_hash(),
                )
                loaded_sharding_options = self.plan_loader.load()
                if loaded_sharding_options is not None:
                    # Merging sharding options from loaded plan with enumerated search space
                    loaded_best_plan = extract_plan(
                        search_space=search_space,
                        loaded_sharding_options=loaded_sharding_options,
                    )

        # Loaded plan is validated successfully and can be used for generate the sharding plan, skipping new plan generation.
        if loaded_best_plan:
            logger.info(
                # pyrefly: ignore[missing-attribute]
                f"Loded sharding options from Storage with plan id: {self.plan_loader.get_plan_id()} skipping new plan generation"
            )
            best_plan = copy.deepcopy(loaded_best_plan)
        else:
            sharders_by_type = {
                sharder_name(sharder.module_type): sharder for sharder in sharders
            }
            post_partition = (
                self._key_value_l1_booking == KeyValueL1Booking.POST_PARTITION
            )
            # POST_PARTITION searches at most twice: first with the eligible key-value
            # shards' L1 left out of their storage, and only if no proposal passes the
            # exact L1 check, again with the PER_SHARD booking, still under the check.
            # When no eligible shard books any L1, the two searches would be the same,
            # so only the second runs. Each search gets the whole timeout; the
            # fallback's stats keys are prefixed.
            searches = [False]
            if post_partition and any(
                shard.key_value_l1_bytes
                for option in search_space
                if _is_key_value_l1_eligible(option, sharders_by_type)
                for shard in option.shards
            ):
                searches = [True, False]
            for l1_left_out in searches:
                with _key_value_l1_left_out(
                    search_space, sharders_by_type, enabled=l1_left_out
                ):
                    result = self._search(
                        search_space=search_space,
                        storage_constraint=storage_constraint,
                        sharders_by_type=sharders_by_type if post_partition else None,
                        l1_in_storage=not l1_left_out,
                        technique=_technique,
                        proposals_per_proposer=proposals_per_proposer,
                        stats_key_prefix=(
                            "per_shard_fallback:"
                            if len(searches) > 1 and not l1_left_out
                            else ""
                        ),
                    )
                planner_time_seconds += result.seconds
                # The last search's storage (the PER_SHARD booking when both ran) bounds
                # what the model needs; the first search's leaves the eligible L1 out.
                lowest_storage = result.lowest_storage
                # When both searches fail, report the first one's last error: the fallback's
                # can only come from the PER_SHARD over-booking the first one avoids.
                if result.last_planner_error is not None and last_planner_error is None:
                    last_planner_error = result.last_planner_error
                    last_proposal = result.last_proposal
                best_plan = result.best_plan
                best_perf_rating = result.best_perf_rating
                if best_plan:
                    if l1_left_out:
                        # best_plan is a copy taken while the L1 was left out: put the
                        # PER_SHARD booking back, so stats read the same storage as ever.
                        _add_back_key_value_l1(best_plan, sharders_by_type)
                    self._key_value_l1_per_rank = result.best_key_value_l1
                    if post_partition:
                        logger.info(
                            "KeyValueL1Booking.POST_PARTITION: checked HBM per rank "
                            f"(placed + runtime key-value L1): {result.best_checked_hbm} B, "
                            f"of which key-value L1: {result.best_key_value_l1} B. HBM "
                            "figures read from the plan's shard storages carry the "
                            "PER_SHARD booking instead, so they differ from this."
                        )
                    break

        if best_plan:
            for callback in self._callbacks:
                best_plan = callback(best_plan)

            self._best_plan = best_plan
            sharding_plan = to_sharding_plan(best_plan, self._topology)

            end_time = perf_counter()
            # Hashed only when the booking changes the fingerprint: under PER_SHARD a
            # sink's recompute is the same value, so those runs skip the hash.
            context_hash: Optional[str] = None
            if self._key_value_l1_booking != KeyValueL1Booking.PER_SHARD:
                try:
                    context_hash = self.hash_planner_context_inputs_str()
                except PlannerContextFingerprintError:
                    # The sink recomputes it from the same inputs and logs the failure.
                    context_hash = None
            for stats in self._stats:
                stats.log(
                    sharding_plan=sharding_plan,
                    topology=self._topology,
                    batch_size=self._batch_size,
                    storage_reservation=self._storage_reservation,
                    num_proposals=self._num_proposals,
                    num_plans=self._num_plans,
                    run_time=end_time - start_time,
                    best_plan=best_plan,
                    constraints=self._constraints,
                    enumerator=self._enumerator,
                    sharders=sharders,
                    debug=self._debug,
                    debug_stats=PlanDebugStats(
                        planner_type=self.__class__.__name__,
                        timeout_seconds=self._timeout_seconds,
                        planner_input_context_hash_str=context_hash,
                    ),
                )

            validate_modules_inclusion_in_sharding_plan(sharding_plan, module, sharders)
            validate_rank_assignment(sharding_plan, self._topology)
            validate_compute_kernels(best_plan)

            sharding_type_dist = dict(Counter(so.sharding_type for so in best_plan))
            plan_source = "loaded" if loaded_best_plan else "solved"
            extra_metadata: Dict[str, str] = {
                "num_proposals": str(self._num_proposals),
                "num_plans": str(self._num_plans),
                "planner_time_seconds": str(round(planner_time_seconds, 3)),
                "total_failed_proposals": str(self._num_proposals - self._num_plans),
                "num_proposers": str(len(self._proposers)),
                "proposer_classes": ",".join(
                    p.__class__.__name__ for p in self._proposers
                ),
                "proposals_per_proposer": json.dumps(proposals_per_proposer),
                "success": "True",
                "num_shardable_tables": str(num_shardable_tables),
                "sharding_type_distribution": json.dumps(sharding_type_dist),
                "plan_source": plan_source,
            }
            if not loaded_best_plan:
                extra_metadata["best_perf_rating"] = str(round(best_perf_rating, 6))
            log_planning_result(
                planner_type=self.__class__.__name__,
                technique=_technique,
                **extra_metadata,
            )

            log_offloading_summary(
                best_plan, self.__class__.__name__, technique=_technique
            )
            log_table_assignment(
                best_plan, self.__class__.__name__, technique=_technique
            )
            # Log SSD offloading config only if any tables use SSD kernels
            log_ssd_offloading_config(
                best_plan,
                technique=OptimizationTechnique.SSD_OFFLOADING,
            )
            log_mpzch_summary(
                best_plan,
                technique=OptimizationTechnique.MPZCH,
            )
            log_kvzch_summary(
                best_plan,
                technique=OptimizationTechnique.KVZCH,
            )

            return sharding_plan
        else:
            global_storage_capacity = reduce(
                lambda x, y: x + y,
                [device.storage for device in self._topology.devices],
            )
            global_storage_constraints = reduce(
                lambda x, y: x + y,
                [device.storage for device in storage_constraint.devices],
            )
            if isinstance(self._storage_reservation, HeuristicalStorageReservation):
                storage_reservation_solution = (
                    f"\n\t  Storage reservation percentage: {self._storage_reservation._percentage}, "
                    f"\n\t  Per rank reservation for dense storage: {storage_repr_in_gb(self._storage_reservation._dense_storage)}, "
                    f"\n\t  Per rank reservation for kjt storage: {storage_repr_in_gb(self._storage_reservation._kjt_storage)}, "
                )
            elif isinstance(self._storage_reservation, FixedAbsoluteStorageReservation):
                storage_reservation_solution = f"\n\t  Storage reservation: {round(bytes_to_gb(self._storage_reservation._hbm_reserved_bytes), 3)} GB per device, "
            elif isinstance(self._storage_reservation, SKUAwareStorageReservation):
                reservation = self._storage_reservation
                # No percentage is reported: the static base is anchored to a fixed
                # home SKU and does not scale with the device being planned, so a
                # fraction of THIS device would differ per SKU for one unchanged
                # config -- a plausible-looking value that no one configured.
                # model_base_bytes REPLACES margin and dense when set, so naming it
                # a margin would report a number the reservation never used.
                static_base = (
                    f"Measured model base: {round(bytes_to_gb(reservation._model_base_bytes), 3)} GB"
                    if reservation._model_base_bytes is not None
                    else f"Home-anchored margin: {round(bytes_to_gb(reservation._margin_bytes), 3)} GB"
                )
                storage_reservation_solution = (
                    f"\n\t  {static_base}, "
                    f"\n\t  Per rank reservation for dense storage: {storage_repr_in_gb(reservation._dense_storage)}, "
                    f"\n\t  Per rank reservation for kjt storage: {storage_repr_in_gb(reservation._kjt_storage)}, "
                    f"\n\t  Runtime overhead: {round(bytes_to_gb(reservation._runtime_overhead_bytes), 3)} GB"
                )
            else:
                # Not every reservation is percentage-based, and the no-plan path
                # must never fail: raising here replaces a real planner diagnostic
                # with an unrelated AttributeError and hides the actual error type.
                percentage = getattr(self._storage_reservation, "_percentage", None)
                storage_reservation_solution = (
                    f"\n\t  Storage reservation percentage: {percentage}, "
                    if percentage is not None
                    else f"\n\t  Storage reservation: {type(self._storage_reservation).__name__}, "
                )
            no_plan_solution = (
                f"Planner evaluated {self._num_proposals} proposals."
                "\nPossible solutions:"
                f"\n  1) Increase the number of devices ({self._topology.world_size})"
                f"\n  2) Reduce the model size ("
                f"\n\t  Global storage: {round(bytes_to_gb(global_storage_capacity.hbm), 3)} GB, "
                f"\n\t  Per rank hardware memory: {storage_repr_in_gb(self._topology.devices[0].storage)}, "
                f"{storage_reservation_solution}"
                f"\n\t  Global storage available for model parallel: {storage_repr_in_gb(global_storage_constraints)}, "
                f"\n\t  Global storage requirement for model parallel: {storage_repr_in_gb(lowest_storage)})"
                f"\n  3) Reduce local batch size ({self._batch_size})"
                "\n  4) Remove planner constraints that might be reducing search space or available storage\n"
            )
            last_planner_error_info = f"Last planner error: \n\t{last_planner_error}\n"

            # printout stats for no plan situation
            end_time = perf_counter()
            sharding_plan = ShardingPlan(plan={})
            # force all shards to have rank= -1
            for sharding_option in last_proposal:
                for shard in sharding_option.shards:
                    shard.rank = -1

            for stats in self._stats:
                stats.log(
                    sharding_plan=sharding_plan,
                    topology=self._topology,
                    batch_size=self._batch_size,
                    storage_reservation=self._storage_reservation,
                    num_proposals=self._num_proposals,
                    num_plans=self._num_plans,
                    run_time=end_time - start_time,
                    best_plan=last_proposal,
                    constraints=self._constraints,
                    sharders=sharders,
                    enumerator=self._enumerator,
                    debug=self._debug,
                )

            is_storage_failure = not lowest_storage.fits_in(global_storage_constraints)
            error_type = (
                "INSUFFICIENT_STORAGE" if is_storage_failure else "STRICT_CONSTRAINTS"
            )

            failure_metadata: Dict[str, str] = {
                "error_message": str(last_planner_error),
                "num_proposals": str(self._num_proposals),
                "num_plans": str(self._num_plans),
                "planner_time_seconds": str(round(planner_time_seconds, 3)),
                "total_failed_proposals": str(self._num_proposals - self._num_plans),
                "num_proposers": str(len(self._proposers)),
                "proposer_classes": ",".join(
                    p.__class__.__name__ for p in self._proposers
                ),
                "proposals_per_proposer": json.dumps(proposals_per_proposer),
                "success": "False",
                "num_shardable_tables": str(num_shardable_tables),
                "error_type": error_type,
            }
            if is_storage_failure:
                storage_gap: Dict[str, Dict[str, float]] = {}
                for tier in ("hbm", "ddr", "ssd"):
                    capacity = round(
                        bytes_to_gb(getattr(global_storage_capacity, tier)), 3
                    )
                    available = round(
                        bytes_to_gb(getattr(global_storage_constraints, tier)), 3
                    )
                    required = round(bytes_to_gb(getattr(lowest_storage, tier)), 3)
                    storage_gap[tier] = {
                        "capacity_gb": capacity,
                        "available_gb": available,
                        "required_gb": required,
                        "gap_gb": round(required - available, 3),
                    }
                failure_metadata["storage_gap"] = json.dumps(storage_gap)
                exceeded_tiers = [
                    tier
                    for tier in ("hbm", "ddr", "ssd")
                    if getattr(lowest_storage, tier)
                    > getattr(global_storage_constraints, tier)
                ]
                failure_metadata["exceeded_storage_tiers"] = ",".join(exceeded_tiers)
            log_planning_result(
                planner_type=self.__class__.__name__,
                technique=_technique,
                **failure_metadata,
            )

            if is_storage_failure:
                raise PlannerError(
                    error_type=PlannerErrorType.INSUFFICIENT_STORAGE,
                    message="Unable to find a plan for this model because of insufficient storage. \n"
                    + no_plan_solution
                    + last_planner_error_info,
                )
            else:
                raise PlannerError(
                    error_type=PlannerErrorType.STRICT_CONSTRAINTS,
                    message="Unable to find a plan for this model because of the strict constraints. \n"
                    + no_plan_solution
                    + last_planner_error_info,
                )

    def _search(
        self,
        search_space: List[ShardingOption],
        storage_constraint: Topology,
        sharders_by_type: Optional[Dict[str, ModuleSharder[nn.Module]]],
        l1_in_storage: bool,
        technique: OptimizationTechnique,
        proposals_per_proposer: Dict[str, Dict[str, object]],
        stats_key_prefix: str = "",
    ) -> _SearchResult:
        """
        Runs every proposer over `search_space` and keeps the best partitioned
        proposal. With `sharders_by_type`, a partitioned proposal must also pass
        `_check_key_value_l1`, or it counts as unpartitionable. The timeout runs
        from after the proposers are loaded, as `seconds` does. `stats_key_prefix`
        tells this search's proposer stats and logs apart from another search's.
        """
        result = _SearchResult()
        proposal_cache: Dict[
            Tuple[int, ...],
            Tuple[bool, Optional[List[ShardingOption]], Optional[float]],
        ] = {}
        for proposer in self._proposers:
            proposer.load(search_space=search_space, enumerator=self._enumerator)

        start = time.time()
        for proposer_idx, proposer in enumerate(self._proposers):
            proposer_num_proposals = 0
            proposer_num_plans = 0
            proposer_cache_hits = 0
            proposer_timed_out = False
            proposer_best_perf: Optional[float] = None
            proposal = proposer.propose()

            while proposal:
                end = time.time()
                elapsed = end - start
                if self._timeout_seconds:
                    if elapsed > self._timeout_seconds:
                        logger.info(
                            f"Exceeded time limit of {self._timeout_seconds}s. Took {elapsed}s"
                        )
                        proposer_timed_out = True
                        break
                proposal_key = tuple(sorted(map(hash, proposal)))
                if proposal_key in proposal_cache:
                    proposer_cache_hits += 1
                    partitionable, plan, perf_rating = proposal_cache[proposal_key]
                    proposer.feedback(
                        partitionable=partitionable,
                        plan=plan,
                        perf_rating=perf_rating,
                        storage_constraint=storage_constraint,
                    )
                    proposal = proposer.propose()
                    continue

                self._num_proposals += 1
                proposer_num_proposals += 1
                try:
                    # plan is just proposal where shard.rank is populated
                    plan = self._partitioner.partition(
                        proposal=proposal,
                        storage_constraint=storage_constraint,
                    )
                    key_value_l1, checked_hbm = (
                        self._check_key_value_l1(
                            plan, storage_constraint, sharders_by_type, l1_in_storage
                        )
                        if sharders_by_type is not None
                        else (None, None)
                    )
                    self._num_plans += 1
                    proposer_num_plans += 1
                    perf_rating = self._perf_model.rate(plan=plan)
                    if proposer_best_perf is None or perf_rating < proposer_best_perf:
                        proposer_best_perf = perf_rating
                    if perf_rating < result.best_perf_rating:
                        result.best_perf_rating = perf_rating
                        result.best_plan = copy.deepcopy(plan)
                        result.best_key_value_l1 = key_value_l1
                        result.best_checked_hbm = checked_hbm
                    proposal_cache[proposal_key] = (True, plan, perf_rating)
                    proposer.feedback(
                        partitionable=True,
                        plan=plan,
                        perf_rating=perf_rating,
                        storage_constraint=storage_constraint,
                    )
                except PlannerError as planner_error:
                    result.last_planner_error = planner_error
                    # shallow copy of the proposal
                    result.last_proposal = copy.copy(proposal)
                    current_storage = cast(
                        Storage,
                        reduce(
                            # pyrefly: ignore [unsupported-operation]
                            lambda x, y: x + y,
                            [
                                shard.storage
                                for option in proposal
                                for shard in option.shards
                            ],
                        ),
                    )
                    if current_storage < result.lowest_storage:
                        result.lowest_storage = current_storage
                    proposal_cache[proposal_key] = (False, proposal, None)
                    proposer.feedback(
                        partitionable=False,
                        plan=proposal,
                        storage_constraint=storage_constraint,
                    )

                # clear shard.rank for each sharding_option
                reset_shard_rank(proposal)
                proposal = proposer.propose()

            log_proposer_result(
                planner_type=self.__class__.__name__,
                proposer_name=f"{stats_key_prefix}{proposer.__class__.__name__}",
                proposer_index=proposer_idx,
                num_proposals=proposer_num_proposals,
                num_plans=proposer_num_plans,
                best_perf_rating=proposer_best_perf,
                is_winning_proposer=False,
                technique=technique,
            )
            proposer_key = (
                f"{stats_key_prefix}{proposer.__class__.__name__}_{proposer_idx}"
            )
            proposals_per_proposer[proposer_key] = {
                "proposals": proposer_num_proposals,
                "cache_hits": proposer_cache_hits,
                "timed_out": proposer_timed_out,
            }
        result.seconds = time.time() - start
        return result

    def _check_key_value_l1(
        self,
        plan: List[ShardingOption],
        storage_constraint: Topology,
        sharders_by_type: Dict[str, ModuleSharder[nn.Module]],
        l1_in_storage: bool,
    ) -> Tuple[List[int], List[int]]:
        """
        `KeyValueL1Booking.POST_PARTITION`'s exact check of a partitioned proposal:
        every rank's placed HBM, less the L1 booked for the eligible key-value
        shards, plus the L1 the runtime would allocate for their TBE groups on that
        rank (`key_value_l1_device_bytes`), must fit the rank's HBM. Returns each
        rank's L1 and that checked HBM; raises PlannerError(INSUFFICIENT_STORAGE)
        naming an overflowing rank, or PlannerError when the groups or their L1
        cannot be computed, so a proposal is never accepted without its L1 counted.
        """
        world_size = storage_constraint.world_size
        placed = [0] * world_size
        eligible_modules: Dict[str, Tuple[nn.Module, BaseEmbeddingSharder]] = {}
        for option in plan:
            eligible = _is_key_value_l1_eligible(option, sharders_by_type)
            if eligible:
                eligible_modules[option.path] = (
                    option.module[1],
                    cast(
                        BaseEmbeddingSharder, sharders_by_type[option.module_type_key]
                    ),
                )
            for shard in option.shards:
                placed[none_throws(shard.rank)] += none_throws(shard.storage).hbm - (
                    shard.key_value_l1_bytes if eligible and l1_in_storage else 0
                )
        l1 = [0] * world_size
        if eligible_modules:
            sharding_plan = to_sharding_plan(plan, self._topology)
            env = ShardingEnv(world_size=world_size, rank=0, pg=None)
            for path, (module, sharder) in eligible_modules.items():
                # Any failure fails this proposal only; the search goes on.
                try:
                    # Imported here, not at module level: a model repackaged at publish can pair
                    # this file with an older batched_embedding_kernel that lacks it.
                    from torchrec.distributed.batched_embedding_kernel import (
                        key_value_l1_device_bytes,
                    )

                    configs_per_rank = sharder.key_value_grouped_configs_per_rank(
                        module,
                        cast(EmbeddingModuleShardingPlan, sharding_plan.plan[path]),
                        env,
                    )
                    if len(configs_per_rank) != world_size:
                        raise ValueError(
                            f"returned {len(configs_per_rank)} ranks of TBE groups, "
                            f"not {world_size}"
                        )
                    for rank, configs in enumerate(configs_per_rank):
                        l1[rank] += sum(key_value_l1_device_bytes(c) for c in configs)
                except Exception as e:
                    raise PlannerError(
                        f"KeyValueL1Booking.POST_PARTITION: {type(sharder).__name__} could "
                        f"not size the key-value L1 of {path}: {e!r}"
                    ) from e
        checked_hbm = [placed[rank] + l1[rank] for rank in range(world_size)]
        for rank in range(world_size):
            budget = storage_constraint.devices[rank].storage.hbm
            if checked_hbm[rank] > budget:
                raise PlannerError(
                    f"KeyValueL1Booking.POST_PARTITION: rank {rank} needs "
                    f"{checked_hbm[rank]} B of HBM (placed {placed[rank]} + "
                    f"key-value L1 {l1[rank]}) > {budget} B",
                    PlannerErrorType.INSUFFICIENT_STORAGE,
                )
        return l1, checked_hbm

    def _loader_plan_validation(
        self, current_planner_hash: str, loaded_plan_hash: Optional[str]
    ) -> None:
        """
        Validates that the current planner context hash matches the loaded plan context hash.

        Args:
            current_planner_hash (str): Hash from current planner context
            loaded_plan_hash (Optional[str]): Hash from loaded plan context

        Raises:
            PlannerError: If hashes don't match
        """
        if loaded_plan_hash is not None and current_planner_hash != loaded_plan_hash:
            # pyrefly: ignore[missing-attribute]
            plan_id = self.plan_loader.get_plan_id() if self.plan_loader else None
            error_msg = (
                f"Planner input context mismatch detected for {plan_id} and current planner set up:"
                f"\nCurrent planner hash: {current_planner_hash}, Loaded plan hash: {loaded_plan_hash}"
            )
            raise PlannerError(
                error_type=PlannerErrorType.PLANNER_INPUT_CONTEXT_MISMATCH,
                message="Unable to load, because of planner input mismatch - cannot validate this plan is the best plan for current context.. \n"
                + error_msg,
            )
