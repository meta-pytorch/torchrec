#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import abc
import hashlib
import logging
import math
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Union

import torch
from torch import nn
from torchrec.distributed.logger import (
    one_time_logger,
    one_time_rank0_logger,
    static_logger,
)
from torchrec.distributed.planner.constants import (
    BATCH_SIZE,
    BWD_COMPUTE_MULTIPLIER,
    CROSS_NODE_BANDWIDTH,
    DDR_CAP,
    DDR_MEM_BW,
    HBM_CAP,
    HBM_MEM_BW,
    HBM_TO_DDR_MEM_BW,
    HUNDRED_GB,
    INTRA_NODE_BANDWIDTH,
    POOLING_FACTOR,
    SSD_CAP,
    SSD_MEM_BW,
    WEIGHTED_FEATURE_BWD_COMPUTE_MULTIPLIER,
)
from torchrec.distributed.types import (
    BoundsCheckMode,
    CacheParams,
    KeyValueParams,
    ModuleSharder,
    ShardingPlan,
    ShardingType,
    StorageUsageType,
)
from torchrec.modules.embedding_configs import DataType
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollectionInterface,
    EmbeddingCollectionInterface,
)
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingCollection


# Fractional gap above which a TrainerConfig capacity is treated as a deliberate
# override of the detected HardwareConfig value. Below this, the difference is
# attributable to expected noise -- rounding, or the per-rank vs per-host DDR
# basis (some callers divide the detected per-host DDR by local_world_size) --
# and is not worth flagging. Above it, the trainer value is almost certainly a
# static model config diverging from detected hardware, which is the common
# cause of planner OOMs when a job lands on a different SKU than assumed.
_CAP_OVERRIDE_THRESHOLD: float = 0.05


# ---- Perf ---- #
@dataclass(repr=True, eq=True)
class Perf:
    """
    Representation of the breakdown of the perf estimate a single shard of an
    embedding table.
    """

    fwd_compute: float
    fwd_comms: float
    bwd_compute: float
    bwd_comms: float
    input_dist_comms: float = 0.0
    prefetch_compute: float = 0.0

    @property
    def total(self) -> float:
        # When using embedding offload, there is a prefetch compute component. This
        # prefetch can overlap with fwd_compute + fwd_comm and dense fwd (some of it
        # overlaps with fwd_compute) and dense bwd. (fwd_compute and bwd_compute are
        # embedding fwd/bwd, nothing to do with dense). Only when prefetch is longer
        # than fwd_compute + dense_fwd + dense_bwd it will block bwd_compute. However,
        # we don't have an effective way to estimate dense fwd/bwd at this point, so our
        # cost model is too simplistic.  Instead prefetch is always considered blocking.
        #
        # Also note, measuring prefetch blocking can only be done after partitioning,
        # here are only have the per shard estimates.
        #
        # However adding a per-shard prefetch component to the cost model does have the
        # benefit that 1) it enables the ScaleupProposer to explore the trade off
        # between increasing cache sizes vs more difficult bin-packing constraints. 2)
        # it helps balance the prefetch compute across the ranks.
        return (
            self.fwd_compute
            + self.bwd_compute
            + self.fwd_comms
            + self.bwd_comms
            + self.prefetch_compute
        )

    def __add__(self, other: "Perf") -> "Perf":
        return Perf(
            fwd_compute=self.fwd_compute + other.fwd_compute,
            fwd_comms=self.fwd_comms + other.fwd_comms,
            bwd_compute=self.bwd_compute + other.bwd_compute,
            bwd_comms=self.bwd_comms + other.bwd_comms,
            input_dist_comms=self.input_dist_comms + other.input_dist_comms,
            prefetch_compute=self.prefetch_compute + other.prefetch_compute,
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.fwd_compute,
                self.fwd_comms,
                self.bwd_compute,
                self.bwd_comms,
                self.input_dist_comms,
                self.prefetch_compute,
            )
        )

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Perf":
        # Every field is a float, so the generic deepcopy walk (__reduce_ex__ ->
        # _reconstruct -> _deepcopy_dict) is pure overhead.  The partitioner copies
        # devices once per candidate host per proposal, which makes this one of the
        # hottest paths in planning.
        result = Perf(
            fwd_compute=self.fwd_compute,
            fwd_comms=self.fwd_comms,
            bwd_compute=self.bwd_compute,
            bwd_comms=self.bwd_comms,
            input_dist_comms=self.input_dist_comms,
            prefetch_compute=self.prefetch_compute,
        )
        memo[id(self)] = result
        return result


# ---- TOPOLOGY ---- #


@dataclass(repr=True, order=True, eq=True)
class Storage:
    """
    Representation of the storage capacities of a hardware used in training.
    """

    hbm: int
    ddr: int
    ssd: int = 0

    def __add__(self, other: "Storage") -> "Storage":
        return Storage(
            hbm=self.hbm + other.hbm,
            ddr=self.ddr + other.ddr,
            ssd=self.ssd + other.ssd,
        )

    def __sub__(self, other: "Storage") -> "Storage":
        return Storage(
            hbm=self.hbm - other.hbm,
            ddr=self.ddr - other.ddr,
            ssd=self.ssd - other.ssd,
        )

    def __hash__(self) -> int:
        return hash((self.hbm, self.ddr, self.ssd))

    def fits_in(self, other: "Storage") -> bool:
        return self.hbm <= other.hbm and self.ddr <= other.ddr and self.ssd <= other.ssd

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Storage":
        # See Perf.__deepcopy__: all-scalar fields, copied on the partitioner hot path.
        result = Storage(hbm=self.hbm, ddr=self.ddr, ssd=self.ssd)
        memo[id(self)] = result
        return result


@dataclass
class DeviceHardware:
    """
    Representation of a device in a process group. 'perf' is an estimation of network,
    CPU, and storage usages.
    """

    rank: int
    storage: Storage
    perf: Perf

    def __hash__(self) -> int:
        return hash((self.rank, self.storage, self.perf))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DeviceHardware):
            return False
        return (
            self.rank == other.rank
            and self.storage == other.storage
            and self.perf == other.perf
        )

    def __deepcopy__(self, memo: Dict[int, Any]) -> "DeviceHardware":
        # Children go through deepcopy() rather than being rebuilt directly so that
        # objects aliased across a single copy stay aliased in the result.
        result = DeviceHardware(
            rank=self.rank,
            storage=deepcopy(self.storage, memo),
            perf=deepcopy(self.perf, memo),
        )
        memo[id(self)] = result
        return result


class CustomTopologyData:
    """
    Custom device data for individual device in a topology.
    """

    supported_fields = ["ddr_cap", "hbm_cap", "ssd_cap"]

    def __init__(
        self,
        data: Dict[str, List[int]],
        world_size: int,
    ) -> None:
        assert all(
            key in self.supported_fields for key in data.keys()
        ), f"{data.keys()} not supported in CustomTopologyData"
        assert all(
            len(v) == world_size for v in data.values()
        ), f"{data.values()} must be positive"
        self._data = data
        self._world_size = world_size

    def get_data(self, key: str) -> List[int]:
        assert (
            key in self.supported_fields
        ), f"{key} not supported in CustomTopologyData"
        return self._data[key]

    def has_data(self, key: str) -> bool:
        return key in self._data


class CollectiveType(Enum):
    ALL_TO_ALL = "all_to_all"
    REDUCE_SCATTER = "reduce_scatter"
    ALL_GATHER = "all_gather"
    ALL_REDUCE = "all_reduce"


class GeneralizedCommsBandwidth(abc.ABC):
    @abc.abstractmethod
    def get_bw(
        self,
        local_world_size: int,
        world_size: int,
        collective_type: CollectiveType,
    ) -> float:
        """
        Get Bandwidth Corresponding to a collective communication where involving world_size ranks
            spread equally across world_size / local_world_size nodes
        """
        pass

    @property
    @abc.abstractmethod
    def intra_host_bw(self) -> float:
        """this must be implemented for backward compatibility"""
        pass

    @property
    @abc.abstractmethod
    def inter_host_bw(self) -> float:
        """this must be implemented for backward compatibility"""
        pass


class BasicCommsBandwidths(GeneralizedCommsBandwidth):
    def __init__(
        self,
        inter_host_bw: float = CROSS_NODE_BANDWIDTH,
        intra_host_bw: float = INTRA_NODE_BANDWIDTH,
    ) -> None:
        self.name = "BasicCommsBandwidths"
        self._inter_host_bw = inter_host_bw
        self._intra_host_bw = intra_host_bw

    def __str__(self) -> str:
        return (
            self.name
            + f": inter_host_bw={self.inter_host_bw}, intra_host_bw={self.intra_host_bw}"
        )

    @property
    def inter_host_bw(self) -> float:
        return self._inter_host_bw

    @property
    def intra_host_bw(self) -> float:
        return self._intra_host_bw

    def get_bw(
        self,
        local_world_size: int,
        world_size: int,
        collective_type: CollectiveType,
    ) -> float:
        if collective_type == CollectiveType.ALL_REDUCE:
            return self.inter_host_bw * local_world_size  # 1 NIC per GPU
        if world_size <= local_world_size:
            return self.intra_host_bw
        else:
            return self.inter_host_bw

    def __hash__(self) -> int:
        return hash((self._inter_host_bw, self._intra_host_bw))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BasicCommsBandwidths):
            return False
        return (
            self._inter_host_bw == other._inter_host_bw
            and self._intra_host_bw == other._intra_host_bw
        )


# ============================================================================
# Topology Configuration Classes
# ============================================================================
#
# These configuration classes provide a structured way to pass parameters
# to the Topology class. They support a precedence-based resolution:
#   1. TrainerConfig (explicit user overrides) - HIGHEST PRIORITY
#   2. HardwareConfig (detected/mapped values)
#   3. KernelConfig (compute kernel specific)
#   4. Default constants - LOWEST PRIORITY
#
# Usage:
#   hardware_config = HardwareConfig(...)
#   trainer_config = TrainerConfig(...)
#   kernel_config = KernelConfig(...)
#   topology = TopologyConfig.create_topology(
#       world_size=8,
#       hardware_config=hardware_config,
#       trainer_config=trainer_config,
#       kernel_config=kernel_config,
#   )
# ============================================================================


class TopologyConfigBase(abc.ABC):
    """
    Abstract base class for all topology configuration classes.

    Provides a common interface for configuration validation, serialization,
    and extensible key-value storage via additional_params.

    All topology-related configs should inherit from this class and include
    an `additional_params: Dict[str, Any]` field for extensibility.

    The `additional_params` field provides a generalized mechanism for passing
    custom data without modifying the schema. This can be used for:
    - Custom per-device topology data (e.g., CustomTopologyData for heterogeneous setups)
    - Framework-specific parameters
    - Hardware-specific metadata (e.g., training_hardware type, LLST info)
    - Experimental or deprecated parameters during migration

    Attributes:
        additional_params: Key-value store for framework-specific or extensible data.
            Allows passing custom configuration without modifying the schema.

    Example Usage:
        # Pass CustomTopologyData via additional_params
        trainer_config = TrainerConfig(
            hbm_cap_bytes=80 * 1024**3,
            additional_params={
                "custom_topology_data": CustomTopologyData(
                    data={"hbm_cap": [40*1024**3, 80*1024**3]},
                    world_size=2,
                ),
            }
        )

        # Access custom data using helper methods
        custom_data = trainer_config.get_param("custom_topology_data")
        if trainer_config.has_param("custom_topology_data"):
            # Use custom per-device capacities
            pass
    """

    # Subclasses must define: additional_params: Dict[str, Any] = field(default_factory=dict)
    # Note: We declare this as a class attribute rather than an abstract property
    # because frozen dataclasses define fields as class attributes, not properties.
    # Using @property @abstractmethod would make the dataclass remain abstract.
    additional_params: Dict[str, Any]

    def get_param(self, key: str, default: Any = None) -> Any:
        """
        Get a value from additional_params with optional default.

        Args:
            key: The parameter key to look up.
            default: Value to return if key is not found.

        Returns:
            The value associated with the key, or default if not found.
        """
        return self.additional_params.get(key, default)

    def has_param(self, key: str) -> bool:
        """
        Check if a key exists in additional_params.

        Args:
            key: The parameter key to check.

        Returns:
            True if the key exists, False otherwise.
        """
        return key in self.additional_params

    @abc.abstractmethod
    def validate(self) -> None:
        """
        Validate the configuration parameters.

        Raises:
            ValueError: If configuration parameters are invalid.
        """
        pass


@dataclass(frozen=True)
class HardwareConfig(TopologyConfigBase):
    """
    Hardware-related configuration for Topology creation.

    Contains parameters that are typically detected from the hardware environment
    or mapped from hardware type specifications. These values represent the
    physical capabilities of the training infrastructure.

    This is a base class that can be extended for specific hardware types
    (e.g., GrandTeton, ZionEX, MTIA) in framework-specific code to provide
    hardware-specific defaults and capabilities.

    Attributes:
        hbm_cap_bytes: HBM (High Bandwidth Memory) capacity per device in bytes.
            Typically detected via torch.cuda.get_device_properties() or
            torch.mtia.get_device_properties().
        ddr_cap_bytes: DDR (host memory) capacity per rank in bytes.
            Typically detected via psutil.virtual_memory() divided by local_world_size.
        ssd_cap_bytes: SSD storage capacity per rank in bytes.
        intra_host_bw: Intra-node communication bandwidth in bytes/ms.
            High bandwidth interconnect (e.g., NVLink, NVSwitch).
        inter_host_bw: Inter-node communication bandwidth in bytes/ms.
            Network bandwidth between nodes (e.g., InfiniBand, RoCE).
        hbm_mem_bw: HBM memory bandwidth in bytes/ms.
        ddr_mem_bw: DDR memory bandwidth in bytes/ms.
        hbm_to_ddr_mem_bw: HBM to DDR transfer bandwidth in bytes/ms (for UVM).
        ssd_mem_bw: SSD memory bandwidth in bytes/ms.
        additional_params: Inherited from TopologyConfigBase. Key-value store for
            framework-specific or extensible data.

    Example Extension (in FB code):
        @dataclass(frozen=True)
        class GrandTetonHardwareConfig(HardwareConfig):
            '''Hardware config with GrandTeton-specific defaults.'''
            hbm_cap_bytes: int = 80 * 1024**3  # 80GB HBM
            pod_size: int = 8  # Hardware-specific pod size
            intra_host_bw: float = 900 * 1024**3 / 1000  # NVSwitch bandwidth
    """

    # Memory Capacities (detected from hardware APIs)
    hbm_cap_bytes: Optional[int] = None
    ddr_cap_bytes: Optional[int] = None
    ssd_cap_bytes: Optional[int] = None

    # Communication Bandwidths (from hardware type mapping)
    intra_host_bw: Optional[float] = None
    inter_host_bw: Optional[float] = None

    # Memory Bandwidths (from hardware type mapping)
    hbm_mem_bw: Optional[float] = None
    ddr_mem_bw: Optional[float] = None
    hbm_to_ddr_mem_bw: Optional[float] = None
    ssd_mem_bw: Optional[float] = None

    # Extensible Key-Value Store (implements TopologyConfigBase.additional_params)
    # pyrefly: ignore[bad-override]
    additional_params: Dict[str, Any] = field(default_factory=dict)

    def get_validation_issues(self, compute_device: Optional[str] = None) -> List[str]:
        """Return human-readable validation issues (pure: no logging, no raise).

        Flags values that are definitively invalid -- detection failures
        (non-positive capacities/bandwidths) and physical-invariant violations. A
        detected HardwareConfig value may be legitimately overridden by TrainerConfig
        precedence, so callers treat these as warnings, not errors; the
        resolved/effective value is the one worth failing on, and is validated
        separately post-precedence.

        Exposed as a pure method (vs only logging) so a caller that evaluates
        many configs in one process (building one topology per candidate
        config) can report per-config without depending on logger
        rate-limiting.

        Args:
            compute_device: optional device hint. The HBM check runs only for
                HBM-bearing accelerators ("cuda"/"mtia"), where a non-positive
                HBM (incl. 0) is a detection failure. It is skipped for "cpu"
                (no HBM device), "meta", None, or any other device, where a
                0/None HBM is not a failure. (Using an allowlist rather than
                "!= cpu" avoids false positives on meta/unknown devices.)
        """
        issues: List[str] = []

        # HBM only exists on accelerators that have it (cuda/mtia), so a
        # non-positive value there is a detection failure. Skipped for cpu
        # (no HBM device), meta, None, or any other device.
        if (
            self.hbm_cap_bytes is not None
            and compute_device in ("cuda", "mtia")
            and self.hbm_cap_bytes <= 0
        ):
            issues.append(f"hbm_cap_bytes={self.hbm_cap_bytes} is non-positive")

        # DDR: every host has DDR, so a non-positive value is a detection or
        # per-rank-division failure.
        if self.ddr_cap_bytes is not None and self.ddr_cap_bytes <= 0:
            issues.append(f"ddr_cap_bytes={self.ddr_cap_bytes} is non-positive")

        # SSD: 0 is legitimate (a host may have no SSD tier); only a negative
        # value is invalid.
        if self.ssd_cap_bytes is not None and self.ssd_cap_bytes < 0:
            issues.append(f"ssd_cap_bytes={self.ssd_cap_bytes} is negative")

        # Bandwidths are divisors in perf estimation; a set non-positive value
        # is invalid (and is not replaced by a default downstream).
        for name, value in (
            ("intra_host_bw", self.intra_host_bw),
            ("inter_host_bw", self.inter_host_bw),
            ("hbm_mem_bw", self.hbm_mem_bw),
            ("ddr_mem_bw", self.ddr_mem_bw),
            ("hbm_to_ddr_mem_bw", self.hbm_to_ddr_mem_bw),
            ("ssd_mem_bw", self.ssd_mem_bw),
        ):
            if value is not None and value <= 0:
                issues.append(f"{name}={value} is non-positive")

        # Physical invariant: intra-node bandwidth should be >= inter-node.
        if (
            self.intra_host_bw is not None
            and self.inter_host_bw is not None
            and self.intra_host_bw < self.inter_host_bw
        ):
            issues.append(
                f"intra_host_bw ({self.intra_host_bw:.0f}) < "
                f"inter_host_bw ({self.inter_host_bw:.0f}); intra-node "
                f"bandwidth is typically much higher than inter-node"
            )

        return issues

    def validate(self, compute_device: Optional[str] = None) -> None:
        """Validate hardware configuration parameters (warning-only).

        Thin shell over get_validation_issues(): emits a single combined
        warning and never raises, to avoid breaking existing flows.

        Logs via static_logger (rank 0, uncapped) rather than a per-location
        rate-limited logger so that a caller building many topologies in one
        process (one validate() call per candidate config) surfaces a warning
        for every config instead of only the first.

        Args:
            compute_device: optional device hint forwarded to
                get_validation_issues(); see that method.
        """
        issues = self.get_validation_issues(compute_device)
        if issues:
            static_logger.warning("HardwareConfig validation: " + "; ".join(issues))


@dataclass(frozen=True)
class TrainerConfig(TopologyConfigBase):
    """
    Trainer-specified configuration overrides for Topology creation.

    Contains parameters that users explicitly configure through their training
    framework (e.g., planner_config, dry_run_config). These values have the
    highest precedence and override hardware-detected values.

    Attributes:
        world_size: Total number of devices (ranks) in distributed training.
            Required parameter for Topology creation.
        local_world_size: Number of devices (GPUs) per node.
            Typically from LOCAL_WORLD_SIZE environment variable or explicit config.
        hbm_cap_bytes: User-specified HBM capacity override in bytes.
        ddr_cap_bytes: User-specified DDR capacity override in bytes.
        ssd_cap_bytes: User-specified SSD capacity override in bytes.
        is_dry_run: Whether this is a dry-run/planning mode execution.
            When True, dry_run_* values take precedence over detected values.
        dry_run_hbm_bytes: HBM capacity to use during dry-run in bytes.
        dry_run_ddr_bytes: DDR capacity to use during dry-run in bytes.
        pod_size: User-specified pod size override. Number of nodes per
            NVLink domain, used to calculate intra_group_size.
        additional_params: Inherited from TopologyConfigBase. Key-value store for
            trainer-specific or extensible data. Can be used to pass
            CustomTopologyData for heterogeneous topologies via:
            `additional_params={"custom_topology_data": CustomTopologyData(...)}`
    """

    # Distributed Training Topology (required for Topology creation)
    world_size: Optional[int] = None
    local_world_size: Optional[int] = None

    # User-specified Memory Overrides (highest priority)
    hbm_cap_bytes: Optional[int] = None
    ddr_cap_bytes: Optional[int] = None
    ssd_cap_bytes: Optional[int] = None

    # Dry-run Mode Configuration
    is_dry_run: bool = False
    dry_run_hbm_bytes: Optional[int] = None
    dry_run_ddr_bytes: Optional[int] = None

    # Topology Overrides
    pod_size: Optional[int] = None

    # Extensible Key-Value Store (implements TopologyConfigBase.additional_params)
    # pyrefly: ignore[bad-override]
    additional_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate trainer configuration parameters."""
        # world_size is required for Topology creation
        if self.world_size is None:
            raise ValueError("world_size must be provided in TrainerConfig")

        # Match Topology class validation: pod_size cannot exceed world_size
        if self.pod_size is not None and self.pod_size > self.world_size:
            raise ValueError(
                f"pod_size ({self.pod_size}) cannot be greater than "
                f"world_size ({self.world_size})"
            )


@dataclass(frozen=True)
class KernelConfig(TopologyConfigBase):
    """
    Compute kernel-specific configuration for Topology creation.

    Contains parameters related to the compute device and kernel performance
    characteristics. These affect how the planner estimates performance for
    different sharding strategies.

    This is a base class that can be extended for specific kernel/device types
    (e.g., CUDAKernelConfig, MTIAKernelConfig) in framework-specific code to
    provide device-specific performance multipliers and communication patterns.

    Attributes:
        compute_device: The compute device type ("cuda", "mtia", or "cpu").
        bwd_compute_multiplier: Multiplier for backward compute estimation.
            Accounts for the additional compute in backward pass vs forward.
        weighted_feature_bwd_compute_multiplier: Multiplier for weighted feature
            backward compute estimation.
        uneven_sharding_perf_multiplier: Performance penalty multiplier for
            uneven sharding distributions.
        use_hardware_based_bandwidth: If True, TopologyFactory will compute
            generalized_comms_bandwidths from detected hardware capability.
            If False, uses TorchRec defaults (BasicCommsBandwidths).
        generalized_comms_bandwidths: Custom communication bandwidth model.
            If provided, overrides both use_hardware_based_bandwidth and
            intra_host_bw/inter_host_bw from HardwareConfig.
        additional_params: Inherited from TopologyConfigBase. Key-value store for
            kernel-specific or extensible data.

    Example Extension (in FB code):
        @dataclass(frozen=True)
        class MTIAKernelConfig(KernelConfig):
            '''Kernel config with MTIA-specific defaults.'''
            compute_device: str = "mtia"
            bwd_compute_multiplier: float = 2.5  # MTIA-specific
            custom_mtia_param: float = 1.0  # Device-specific parameter

        @dataclass(frozen=True)
        class CUDAFusedKernelConfig(KernelConfig):
            '''Kernel config optimized for CUDA fused kernels.'''
            compute_device: str = "cuda"
            fused_kernel_efficiency: float = 0.95
    """

    # Compute Device
    compute_device: str = "cuda"

    # Performance Multipliers
    bwd_compute_multiplier: float = BWD_COMPUTE_MULTIPLIER
    weighted_feature_bwd_compute_multiplier: float = (
        WEIGHTED_FEATURE_BWD_COMPUTE_MULTIPLIER
    )
    uneven_sharding_perf_multiplier: float = 1.0

    # Hardware-based Bandwidth Configuration
    # If True, TopologyFactory computes bandwidths from detected hardware
    use_hardware_based_bandwidth: bool = False

    # Custom Communication Bandwidth Model (overrides use_hardware_based_bandwidth)
    generalized_comms_bandwidths: Optional[GeneralizedCommsBandwidth] = None

    # Extensible Key-Value Store (implements TopologyConfigBase.additional_params)
    # pyrefly: ignore[bad-override]
    additional_params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate kernel configuration parameters."""
        # Match Topology class validation: compute_device must be valid
        valid_devices = {"cuda", "mtia", "cpu", "tpu"}
        if self.compute_device not in valid_devices:
            raise ValueError(
                f"compute_device must be one of {valid_devices}, got '{self.compute_device}'"
            )


class TopologyFactory:
    """
    Factory for creating Topology instances with precedence-based resolution.

    Resolves parameters in the following order (highest to lowest priority):
        1. TrainerConfig (explicit user overrides)
        2. HardwareConfig (detected/mapped values)
        3. Default constants

    Usage:
        hardware_config = HardwareConfig(hbm_cap_bytes=80 * 1024**3, ...)
        trainer_config = TrainerConfig(world_size=8, local_world_size=8, ...)
        kernel_config = KernelConfig(compute_device="cuda", ...)

        topology = TopologyFactory.create_topology(
            trainer_config=trainer_config,
            hardware_config=hardware_config,
            kernel_config=kernel_config,
        )
    """

    @staticmethod
    def create_topology(
        trainer_config: TrainerConfig,
        hardware_config: Optional[HardwareConfig] = None,
        kernel_config: Optional[KernelConfig] = None,
    ) -> "Topology":
        """
        Create a Topology instance using precedence-based parameter resolution.

        Args:
            trainer_config: User-specified overrides (required, must have world_size).
            hardware_config: Hardware-detected values.
            kernel_config: Compute kernel specific parameters.

        Returns:
            A configured Topology instance.

        Raises:
            ValueError: If validation fails on any config.
        """
        try:
            hardware = hardware_config or HardwareConfig()
            kernel = kernel_config or KernelConfig()

            # Validate configs
            trainer_config.validate()
            hardware.validate(compute_device=kernel.compute_device)
            kernel.validate()

            # Build topology kwargs with precedence resolution
            topology_kwargs: Dict[str, Any] = {
                "world_size": trainer_config.world_size,
                "compute_device": kernel.compute_device,
                "bwd_compute_multiplier": kernel.bwd_compute_multiplier,
                "weighted_feature_bwd_compute_multiplier": kernel.weighted_feature_bwd_compute_multiplier,
                "uneven_sharding_perf_multiplier": kernel.uneven_sharding_perf_multiplier,
            }

            # Add optional parameters from configs
            TopologyFactory._add_trainer_params(
                topology_kwargs, trainer_config, hardware
            )
            TopologyFactory._add_hardware_params(topology_kwargs, hardware, kernel)
            TopologyFactory._add_comms_params(topology_kwargs, hardware, kernel)

            one_time_rank0_logger.info("TopologyFactory.create_topology called.")
            topology_kwargs["created_by_factory"] = True
            return Topology(**topology_kwargs)
        except Exception as e:
            one_time_logger.error(f"TopologyFactory.create_topology failed: {e}")
            raise

    @staticmethod
    def _add_trainer_params(
        kwargs: Dict[str, Any],
        trainer: TrainerConfig,
        hardware: HardwareConfig,
    ) -> None:
        """Add trainer config parameters with precedence over hardware."""
        if trainer.local_world_size is not None:
            kwargs["local_world_size"] = trainer.local_world_size
        if trainer.pod_size is not None:
            kwargs["pod_size"] = trainer.pod_size

        # Memory capacities: trainer > hardware > defaults
        hbm_cap = (
            trainer.hbm_cap_bytes
            if trainer.hbm_cap_bytes is not None
            else hardware.hbm_cap_bytes
        )
        ddr_cap = (
            trainer.ddr_cap_bytes
            if trainer.ddr_cap_bytes is not None
            else hardware.ddr_cap_bytes
        )
        ssd_cap = (
            trainer.ssd_cap_bytes
            if trainer.ssd_cap_bytes is not None
            else hardware.ssd_cap_bytes
        )

        # Warn when a TrainerConfig capacity overrides the detected HardwareConfig
        # value by more than the noise threshold. Skipped in dry-run, where the
        # effective caps come from the dry_run_* overrides below, not the
        # trainer/hardware pair.
        if not trainer.is_dry_run:
            TopologyFactory._warn_if_cap_override(
                "hbm_cap",
                trainer.hbm_cap_bytes,
                hardware.hbm_cap_bytes,
                "This may indicate a static model config overriding detected "
                "hardware.",
            )
            # Assumes both ddr values share the same per-rank/per-host basis;
            # a mismatched basis (e.g. per-host trainer vs per-rank hardware)
            # can inflate the reported delta.
            # TODO: revisit once the per-rank/per-host DDR basis is unified so
            # this can't false-positive.
            TopologyFactory._warn_if_cap_override(
                "ddr_cap",
                trainer.ddr_cap_bytes,
                hardware.ddr_cap_bytes,
            )

        # Handle dry-run mode overrides
        if trainer.is_dry_run:
            if trainer.dry_run_hbm_bytes is not None:
                hbm_cap = trainer.dry_run_hbm_bytes
            if trainer.dry_run_ddr_bytes is not None:
                ddr_cap = trainer.dry_run_ddr_bytes

        if hbm_cap is not None:
            kwargs["hbm_cap"] = hbm_cap
        if ddr_cap is not None:
            kwargs["ddr_cap"] = ddr_cap
        if ssd_cap is not None:
            kwargs["ssd_cap"] = ssd_cap

        # Custom topology data from additional_params
        custom_topology_data = trainer.get_param("custom_topology_data")
        if custom_topology_data is not None:
            kwargs["custom_topology_data"] = custom_topology_data

    @staticmethod
    def _warn_if_cap_override(
        name: str,
        trainer_value: Optional[int],
        hardware_value: Optional[int],
        hint: str = "",
    ) -> None:
        """Warn when a trainer-supplied capacity deviates from the detected
        hardware value by more than _CAP_OVERRIDE_THRESHOLD.

        The trainer value takes precedence in topology construction; a large gap
        usually means a stale static model config overriding detected hardware.
        No-op when either value is missing or the hardware value is non-positive.

        Logs via static_logger (rank 0, uncapped) for the same reason as
        HardwareConfig.validate(): a caller building many topologies in one
        process would otherwise have a per-location rate-limited logger
        suppress every warning after the first.
        """
        if trainer_value is None or hardware_value is None or hardware_value <= 0:
            return
        ratio = abs(trainer_value - hardware_value) / hardware_value
        if ratio > _CAP_OVERRIDE_THRESHOLD:
            message = (
                f"TopologyFactory: TrainerConfig {name} "
                f"({trainer_value / 1024**3:.1f} GiB) differs from "
                f"HardwareConfig {name} "
                f"({hardware_value / 1024**3:.1f} GiB) by "
                f"{ratio:.0%}. Using TrainerConfig value."
            )
            if hint:
                message = f"{message} {hint}"
            static_logger.warning(message)

    @staticmethod
    def _add_hardware_params(
        kwargs: Dict[str, Any], hardware: HardwareConfig, kernel: KernelConfig
    ) -> None:
        """Add hardware config parameters (memory bandwidths).

        When use_hardware_based_bandwidth=True: use hardware-detected values
        (falls back to TorchRec defaults if hardware values are None)

        When use_hardware_based_bandwidth=False: use TorchRec defaults
        (matches old legacy path which doesn't set these, so Topology uses defaults)
        """
        if kernel.use_hardware_based_bandwidth:
            # Hardware-based path: use hardware values, fall back to TorchRec defaults
            kwargs["hbm_mem_bw"] = (
                hardware.hbm_mem_bw if hardware.hbm_mem_bw is not None else HBM_MEM_BW
            )
            kwargs["ddr_mem_bw"] = (
                hardware.ddr_mem_bw if hardware.ddr_mem_bw is not None else DDR_MEM_BW
            )
            kwargs["ssd_mem_bw"] = (
                hardware.ssd_mem_bw if hardware.ssd_mem_bw is not None else SSD_MEM_BW
            )
            kwargs["hbm_to_ddr_mem_bw"] = (
                hardware.hbm_to_ddr_mem_bw
                if hardware.hbm_to_ddr_mem_bw is not None
                else HBM_TO_DDR_MEM_BW
            )
        else:
            # Default path: match Topology defaults (old legacy path doesn't set these)
            kwargs["hbm_mem_bw"] = HBM_MEM_BW
            kwargs["ddr_mem_bw"] = DDR_MEM_BW
            kwargs["ssd_mem_bw"] = SSD_MEM_BW
            kwargs["hbm_to_ddr_mem_bw"] = HBM_TO_DDR_MEM_BW

    @staticmethod
    def _add_comms_params(
        kwargs: Dict[str, Any],
        hardware: HardwareConfig,
        kernel: KernelConfig,
    ) -> None:
        """Add communication bandwidth parameters.

        When generalized_comms_bandwidths is provided (from get_bw_info_for_curr_capability()
        when use_hardware_based_bandwidth=True): use it directly.

        When use_hardware_based_bandwidth=True but no generalized_comms_bandwidths:
        use hardware-detected intra/inter bandwidth values.

        When use_hardware_based_bandwidth=False: use TorchRec defaults
        (matches old legacy path which creates BasicCommsBandwidths() with defaults)
        """
        if kernel.generalized_comms_bandwidths is not None:
            # Hardware-based path with generalized bandwidths from
            # get_bw_info_for_curr_capability()
            kwargs["generalized_comms_bandwidths"] = kernel.generalized_comms_bandwidths
        elif kernel.use_hardware_based_bandwidth:
            # Hardware-based path: use hardware values, fall back to TorchRec defaults
            kwargs["intra_host_bw"] = (
                hardware.intra_host_bw
                if hardware.intra_host_bw is not None
                else INTRA_NODE_BANDWIDTH
            )
            kwargs["inter_host_bw"] = (
                hardware.inter_host_bw
                if hardware.inter_host_bw is not None
                else CROSS_NODE_BANDWIDTH
            )
        else:
            # Default path: match Topology defaults (old legacy path)
            kwargs["intra_host_bw"] = INTRA_NODE_BANDWIDTH
            kwargs["inter_host_bw"] = CROSS_NODE_BANDWIDTH


class Topology:
    """
    Representation of a network of devices in a cluster.
    """

    def __init__(
        self,
        world_size: int,
        compute_device: str,
        hbm_cap: Optional[int] = None,
        ddr_cap: Optional[int] = None,
        ssd_cap: Optional[int] = None,
        local_world_size: Optional[int] = None,
        pod_size: Optional[int] = None,
        hbm_mem_bw: float = HBM_MEM_BW,
        ddr_mem_bw: float = DDR_MEM_BW,
        ssd_mem_bw: float = SSD_MEM_BW,
        hbm_to_ddr_mem_bw: float = HBM_TO_DDR_MEM_BW,
        intra_host_bw: float = INTRA_NODE_BANDWIDTH,
        inter_host_bw: float = CROSS_NODE_BANDWIDTH,
        bwd_compute_multiplier: float = BWD_COMPUTE_MULTIPLIER,
        custom_topology_data: Optional[CustomTopologyData] = None,
        weighted_feature_bwd_compute_multiplier: float = WEIGHTED_FEATURE_BWD_COMPUTE_MULTIPLIER,
        uneven_sharding_perf_multiplier: float = 1.0,
        generalized_comms_bandwidths: Optional[GeneralizedCommsBandwidth] = None,
        created_by_factory: bool = False,
    ) -> None:
        """
        Representation of a network of devices in a cluster.

        If a GeneralizedCommsBandwidth is passed to generalized_comms_bandwidths, this object will
            take precedence over the formulation using only intra_host_bw and inter_host_bw.
            If it's not passed, we will create a BasicCommsBandwidths object with the provided bandwidths.
        """
        # validate input
        assert compute_device in [
            "cpu",
            "cuda",
            "mtia",
            "tpu",
        ], f"unsupported compute device {compute_device}"
        if pod_size and pod_size > world_size:
            raise ValueError(
                f"pod_size={pod_size} cannot be greater than world_size={world_size}"
            )

        self._compute_device = compute_device
        self._world_size = world_size

        hbm_per_device = [0] * world_size
        if self._compute_device in ["cuda", "mtia", "tpu"]:
            hbm_per_device = [hbm_cap if hbm_cap is not None else HBM_CAP] * world_size
        ddr_cap_per_rank = [ddr_cap if ddr_cap is not None else DDR_CAP] * world_size
        ssd_cap_per_rank = [ssd_cap if ssd_cap is not None else SSD_CAP] * world_size

        if custom_topology_data:
            if custom_topology_data.has_data("hbm_cap"):
                hbm_per_device = custom_topology_data.get_data("hbm_cap")
                assert (
                    len(hbm_per_device) == world_size
                ), "Must provide individual hbm_cap for each device"
            if custom_topology_data.has_data("ddr_cap"):
                ddr_cap_per_rank = custom_topology_data.get_data("ddr_cap")
                assert (
                    len(ddr_cap_per_rank) == world_size
                ), "Must provide individual ddr_cap for each device"
            if custom_topology_data.has_data("ssd_cap"):
                ssd_cap_per_rank = custom_topology_data.get_data("ssd_cap")
                assert (
                    len(ssd_cap_per_rank) == world_size
                ), "Must provide individual ssd_cap for each device"

        self._devices: List[DeviceHardware] = []
        for rank in range(world_size):
            self._devices.append(
                DeviceHardware(
                    rank=rank,
                    storage=Storage(
                        hbm=hbm_per_device[rank],
                        ddr=ddr_cap_per_rank[rank],
                        ssd=ssd_cap_per_rank[rank],
                    ),
                    perf=Perf(fwd_compute=0, fwd_comms=0, bwd_compute=0, bwd_comms=0),
                )
            )

        # Local world size is the number of devices (GPUs) in a single node
        self._local_world_size: int = (
            local_world_size if local_world_size else world_size
        )
        self._pod_size: Optional[int] = pod_size
        # Maximum numb of devices with high bandwidth interconnect (e.g. NVLink)
        #  if pod_size isn't given, then assumes local_world_size is maximum group size
        self._intra_group_size: int = (
            pod_size * self._local_world_size
            if pod_size is not None
            else self._local_world_size
        )

        self._hbm_mem_bw = hbm_mem_bw
        self._ddr_mem_bw = ddr_mem_bw
        self._ssd_mem_bw = ssd_mem_bw
        self._hbm_to_ddr_mem_bw = hbm_to_ddr_mem_bw

        self._comms_bandwidths: GeneralizedCommsBandwidth = (
            generalized_comms_bandwidths
            if generalized_comms_bandwidths is not None
            else BasicCommsBandwidths(
                intra_host_bw=intra_host_bw, inter_host_bw=inter_host_bw
            )
        )

        self._bwd_compute_multiplier = bwd_compute_multiplier
        self._custom_topology_data = custom_topology_data
        self._weighted_feature_bwd_compute_multiplier = (
            weighted_feature_bwd_compute_multiplier
        )
        self._uneven_sharding_perf_multiplier = uneven_sharding_perf_multiplier
        self._created_by_factory: bool = created_by_factory

        if not self._created_by_factory:
            logging.getLogger(__name__).warning(
                "The topology was constructed directly rather than via TopologyFactory.create_topology(). "
                "Please use TopologyFactory to ensure proper hardware configuration resolution and validation; "
                "otherwise, the job will fail."
            )

    @property
    def compute_device(self) -> str:
        return self._compute_device

    @property
    def devices(self) -> List[DeviceHardware]:
        return self._devices

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def local_world_size(self) -> int:
        return self._local_world_size

    @property
    def intra_group_size(self) -> int:
        # The largest set of nodes connected with high intra-node bandwidth (e.g. NVLink)
        return self._intra_group_size

    @property
    def hbm_mem_bw(self) -> float:
        return self._hbm_mem_bw

    @property
    def ddr_mem_bw(self) -> float:
        return self._ddr_mem_bw

    @property
    def ssd_mem_bw(self) -> float:
        return self._ssd_mem_bw

    @property
    def hbm_to_ddr_mem_bw(self) -> float:
        return self._hbm_to_ddr_mem_bw

    @property
    def intra_host_bw(self) -> float:
        return self._comms_bandwidths.intra_host_bw

    @property
    def inter_host_bw(self) -> float:
        return self._comms_bandwidths.inter_host_bw

    @property
    def comms_bandwidths(self) -> GeneralizedCommsBandwidth:
        return self._comms_bandwidths

    @property
    def bwd_compute_multiplier(self) -> float:
        return self._bwd_compute_multiplier

    @property
    def weighted_feature_bwd_compute_multiplier(self) -> float:
        return self._weighted_feature_bwd_compute_multiplier

    @property
    def uneven_sharding_perf_multiplier(self) -> float:
        return self._uneven_sharding_perf_multiplier

    def __repr__(self) -> str:
        topology_repr: str = f"world_size={self._world_size} \n"
        topology_repr += f"compute_device={self._compute_device}\n"
        topology_repr += "devices=\n"
        for idx, device in enumerate(self._devices):
            topology_repr += f"\tdevice {idx} {device}\n"
        topology_repr += f"local_world_size={self._local_world_size} \n"
        topology_repr += f"intra_group_size={self._intra_group_size} \n"
        topology_repr += str(self._comms_bandwidths) + "\n"
        return topology_repr

    def _hash(self) -> int:
        """
        Compute a consistent hash value for this Topology instance.

        Returns:
            str: A hash value for this Topology instance.

        NOTE: Not overriding the __hash__ method here to account for other
        potential variables that may be unchecked by the following list
        """

        # Compute hbms and ddrs from the decives
        hbms = [device.storage.hbm for device in self._devices]
        ddrs = [device.storage.ddr for device in self._devices]
        ssds = [device.storage.ssd for device in self._devices]

        # Combine all attributes into a hashable tuple
        hashable_list = [
            self._world_size,
            self._compute_device,
            hbms,
            ddrs,
            ssds,
            self._local_world_size,
            self._intra_group_size,
            self._hbm_mem_bw,
            self._ddr_mem_bw,
            self._ssd_mem_bw,
            self._hbm_to_ddr_mem_bw,
            self._comms_bandwidths.intra_host_bw,
            self._comms_bandwidths.inter_host_bw,
            self._bwd_compute_multiplier,
            self._weighted_feature_bwd_compute_multiplier,
            self._uneven_sharding_perf_multiplier,
        ]

        return hash_sha256_to_int(hashable_list)

    def to_reproduction_dict(self) -> Dict[str, object]:
        """The plan-affecting topology fields, for reproduction persistence.

        Mirrors the field set of ``_hash`` (everything that changes the plan):
        sizes, per-device caps, memory/comms bandwidths, and compute multipliers.
        Devices are homogeneous, so the per-device caps are recorded as a single
        value (``devices[0]``). The persistence layer stores this so a replay can
        rebuild the exact hardware model rather than re-deriving it from a
        since-changed hardware registry.
        """
        storage = self._devices[0].storage if self._devices else None
        return {
            "world_size": self._world_size,
            "local_world_size": self._local_world_size,
            "compute_device": self._compute_device,
            "intra_group_size": self._intra_group_size,
            "hbm_cap": storage.hbm if storage is not None else 0,
            "ddr_cap": storage.ddr if storage is not None else 0,
            "ssd_cap": storage.ssd if storage is not None else 0,
            "hbm_mem_bw": self._hbm_mem_bw,
            "ddr_mem_bw": self._ddr_mem_bw,
            "ssd_mem_bw": self._ssd_mem_bw,
            "hbm_to_ddr_mem_bw": self._hbm_to_ddr_mem_bw,
            "intra_host_bw": self._comms_bandwidths.intra_host_bw,
            "inter_host_bw": self._comms_bandwidths.inter_host_bw,
            "bwd_compute_multiplier": self._bwd_compute_multiplier,
            "weighted_feature_bwd_compute_multiplier": (
                self._weighted_feature_bwd_compute_multiplier
            ),
            "uneven_sharding_perf_multiplier": self._uneven_sharding_perf_multiplier,
        }

    def reproduction_hash(self) -> str:
        """Stable 16-char hex hash of the plan-affecting topology fields.

        Drift guard: a replay compares this against a freshly-built topology's hash
        and can fail loudly if the hardware model changed, instead of silently
        producing a different plan.
        """
        # Zero-pad before truncating so the width is always exactly 16 hex chars
        # (a small hash value would otherwise render shorter than the promised 16).
        return f"{self._hash():016x}"[:16]


# ---- INPUT / OUTPUT ----- #


@dataclass
class Shard:
    """
    Representation of a subset of an embedding table. 'size' and 'offset' fully
    determine the tensors in the shard. 'storage' is an estimation of how much it takes
    to store the shard with an estimation 'perf'.
    """

    size: List[int]
    offset: List[int]
    storage: Optional[Storage] = None
    perf: Optional[Perf] = None
    rank: Optional[int] = None
    # Populated only for FUSED_UVM_CACHING. For each table, estimated cache bytes
    # are round(num_rows * embedding_dim * element_size * cache_load_factor), or
    # cached row slots times row size. They are apportioned by shard size, except
    # that data-parallel shards each contain the full cache.
    cache_weight_bytes: int = 0
    # Populated only for key-value and virtual-table kernels: the part of
    # `storage.hbm` booked for the table's L1 cache (see `KeyValueL1Booking`).
    key_value_l1_bytes: int = 0

    def __hash__(self) -> int:
        return hash(
            (
                tuple(self.size),
                tuple(self.offset),
                self.storage,
                self.perf,
                self.rank,
                self.cache_weight_bytes,
                self.key_value_l1_bytes,
            )
        )

    def __str__(self) -> str:
        return f"Shard size: {tuple(self.size)}, offset: {tuple(self.offset)}, storage: {str(self.storage)}, perf: {str(self.perf)}, rank: {self.rank}"


# (module_fqn, table_name). Identifies a table globally: leaf table names are only
# unique within a module, so the same name can appear in several modules of a
# multi-tower model.
TableIdentity = Tuple[str, str]


class ShardingOption:
    """
    One way of sharding an embedding table. In the enumerator, we generate
    multiple sharding options per table, but in the planner output, there
    should only be one sharding option per table.

    Attributes:
        name (str): name of the sharding option.
        tensor (torch.Tensor): tensor of the sharding option. Usually on meta
            device.
        module (Tuple[str, nn.Module]): module and its fqn that contains the
            table.
        input_lengths (List[float]): list of pooling factors of the feature for
            the table.
        batch_size (int): batch size of training / eval job.
        sharding_type (str): sharding type of the table. Value of enum ShardingType.
        compute_kernel (str): compute kernel of the table. Value of enum
            EmbeddingComputeKernel.
        shards (List[Shard]): list of shards of the table.
        cache_params (Optional[CacheParams]): cache parameters to be used by this table.
            These are passed to FBGEMM's Split TBE kernel.
        enforce_hbm (Optional[bool]): whether to place all weights/momentums in HBM when
            using cache.
        stochastic_rounding (Optional[bool]): whether to do stochastic rounding. This is
            passed to FBGEMM's Split TBE kernel. Stochastic rounding is
            non-deterministic, but important to maintain accuracy in longer
            term with FP16 embedding tables.
        bounds_check_mode (Optional[BoundsCheckMode]): bounds check mode to be used by
            FBGEMM's Split TBE kernel. Bounds check means checking if values
            (i.e. row id) is within the table size. If row id exceeds table
            size, it will be set to 0.
        dependency (Optional[str]): dependency of the table. Related to
            Embedding tower.
        is_pooled (Optional[bool]): whether the table is pooled. Pooling can be
            sum pooling or mean pooling. Unpooled tables are also known as
            sequence embeddings.
        feature_names (Optional[List[str]]): list of feature names for this table.
        output_dtype (Optional[DataType]): output dtype to be used by this table.
            The default is FP32. If not None, the output dtype will also be used
            by the planner to produce a more balanced plan.
        key_value_params (Optional[KeyValueParams]): Params for SSD TBE, either
            for SSD or PS.
        stash_weights (bool): whether EMS (embedding memory stashing) stashes this
            table's weights GPU->CPU during the dense forward/backward. Set on the
            table config before planning; the planner reflects the HBM that stashing
            frees in its storage estimates.
        num_twrw_groups (Optional[int]): TWRW groups spanned by this table.
        quantized_weight_dtype (Optional[DataType]): IntNBit dtype (INT8 or INT4) of a
            training sharder's QUANT_UVM option, set by the enumerator from the
            table's constraint. The storage estimate prices it and the plan carries it
            to the kernel.
    """

    def __init__(
        self,
        name: str,
        tensor: torch.Tensor,
        module: Tuple[str, nn.Module],
        input_lengths: List[float],
        batch_size: int,
        sharding_type: str,
        partition_by: str,
        compute_kernel: str,
        shards: List[Shard],
        cache_params: Optional[CacheParams] = None,
        enforce_hbm: Optional[bool] = None,
        stochastic_rounding: Optional[bool] = None,
        bounds_check_mode: Optional[BoundsCheckMode] = None,
        dependency: Optional[str] = None,
        is_pooled: Optional[bool] = None,
        feature_names: Optional[List[str]] = None,
        output_dtype: Optional[DataType] = None,
        key_value_params: Optional[KeyValueParams] = None,
        num_poolings: Optional[List[float]] = None,
        stash_weights: bool = False,
        num_twrw_groups: Optional[int] = None,
        quantized_weight_dtype: Optional[DataType] = None,
    ) -> None:
        self.name = name
        self._tensor = tensor
        self._module = module
        self.input_lengths = input_lengths
        self.batch_size = batch_size
        self.sharding_type = sharding_type
        self.partition_by = partition_by
        self.compute_kernel = compute_kernel
        # relevant to planner output, must be populated if sharding option
        # part of final solution
        self.shards = shards
        self.cache_params = cache_params
        self.enforce_hbm = enforce_hbm
        self.stochastic_rounding = stochastic_rounding
        self.bounds_check_mode = bounds_check_mode
        self.dependency = dependency
        self._is_pooled: bool = (
            is_pooled
            if is_pooled is not None
            else ShardingOption.module_pooled(module[1], name)
        )
        self.is_weighted: Optional[bool] = None
        self.feature_names: Optional[List[str]] = feature_names
        self.output_dtype: Optional[DataType] = output_dtype
        self.key_value_params: Optional[KeyValueParams] = key_value_params
        self.num_poolings: Optional[List[float]] = num_poolings
        self.stash_weights: bool = stash_weights
        self.num_twrw_groups: Optional[int] = num_twrw_groups
        self.quantized_weight_dtype: Optional[DataType] = quantized_weight_dtype

        child_module = module[1]
        self._module_type_key: str = (
            type(child_module).__module__ + "." + type(child_module).__name__
        )
        _module_has_fp = (
            hasattr(child_module, "_feature_processor")
            and hasattr(
                child_module._feature_processor,
                "feature_processor_modules",
            )
            and isinstance(
                # pyrefly: ignore[missing-attribute]: `Module` has no attribute `_feature_processor`
                child_module._feature_processor.feature_processor_modules,
                nn.ModuleDict,
            )
        )
        self._has_feature_processor: bool = (
            _module_has_fp
            and name
            # pyrefly: ignore[missing-attribute]: `Module` has no attribute `_feature_processor`
            in child_module._feature_processor.feature_processor_modules.keys()
        )
        if hasattr(child_module, "is_weighted") and callable(child_module.is_weighted):
            if isinstance(child_module, EmbeddingBagCollectionInterface):
                # pyrefly: ignore[not-callable]: `Module` has no attribute `is_weighted`
                self.is_weighted = child_module.is_weighted()

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    @property
    def module(self) -> Tuple[str, nn.Module]:
        return self._module

    @property
    def fqn(self) -> str:
        return self.module[0] + "." + self.name

    @property
    def table_identity(self) -> TableIdentity:
        """This table's global identity, ``(module_fqn, table_name)``.

        ``name`` alone is only unique within a module, so a multi-tower model can
        carry the same leaf table name in several modules. Keying on ``name`` there
        merges distinct tables; use this instead wherever tables are grouped or
        counted.
        """
        return (self.module[0], self.name)

    @property
    def cache_load_factor(self) -> Optional[float]:
        if self.cache_params is not None:
            return self.cache_params.load_factor
        return None

    @property
    def path(self) -> str:
        return self.module[0]

    @property
    def num_shards(self) -> int:
        return len(self.shards)

    @property
    def num_inputs(self) -> int:
        return len(self.input_lengths)

    @property
    def total_storage(self) -> Storage:
        storage: Storage = Storage(hbm=0, ddr=0, ssd=0)
        for shard in self.shards:
            storage += cast(Storage, shard.storage)
        return storage

    @property
    def total_perf(self) -> float:
        perf: float = 0
        for shard in self.shards:
            # pyrefly: ignore[missing-attribute]
            perf += shard.perf.total
        return perf

    @property
    def is_pooled(self) -> bool:
        return self._is_pooled

    @staticmethod
    def module_pooled(module: nn.Module, sharding_option_name: str) -> bool:
        """Determine if module pools output (e.g. EmbeddingBag) or uses unpooled/sequential output."""
        if isinstance(module, EmbeddingCollectionInterface) or isinstance(
            module, ManagedCollisionEmbeddingCollection
        ):
            return False

        for submodule in module.modules():
            if isinstance(submodule, EmbeddingCollectionInterface) or isinstance(
                submodule, ManagedCollisionEmbeddingCollection
            ):
                for name, _ in submodule.named_parameters():
                    if sharding_option_name in name:
                        return False

        return True

    @property
    def module_type_key(self) -> str:
        return self._module_type_key

    @property
    def has_feature_processor(self) -> bool:
        return self._has_feature_processor

    def get_shards_assignment(self) -> List[Optional[int]]:
        return [shard.rank for shard in self.shards]

    def __hash__(self) -> int:
        return hash(
            (
                self.fqn,
                self.sharding_type,
                self.compute_kernel,
                tuple(self.shards),
                self.cache_params,
            )
        )

    def storage_hash(self) -> int:
        """
        Hash needed to preserve sharding option uniquely based on input before
        planning. This is needed to restore sharding option from the loaded plan.
        Hash is computed based on the following attributes:
            - fqn
            - sharding_type
            - compute_kernel
            - column_wise_shard_dim
        """
        # Use BLAKE2b for deterministic hashing, constrained to 64-bit signed int range
        hash_str = f"{self.fqn}|{self.sharding_type}|{self.compute_kernel}|{self.cache_load_factor}|{self.num_shards}"
        hash_bytes = hashlib.blake2b(hash_str.encode("utf-8"), digest_size=7).digest()
        hash_int = int.from_bytes(hash_bytes, byteorder="big")
        return hash_int

    def __deepcopy__(
        self, memo: Optional[Dict[int, "ShardingOption"]]
    ) -> "ShardingOption":
        cls = self.__class__
        result = cls.__new__(cls)
        for k, v in self.__dict__.items():
            if k in ["_tensor", "_module"]:
                setattr(result, k, v)
            else:
                setattr(result, k, deepcopy(v, memo))
        return result

    def __str__(self) -> str:
        str_obj: str = ""
        str_obj += f"name: {self.name}"
        str_obj += f"\nsharding type: {self.sharding_type}"
        str_obj += f"\ncompute kernel: {self.compute_kernel}"
        str_obj += f"\nnum shards: {len(self.shards)}"
        for shard in self.shards:
            str_obj += f"\n\t{str(shard)}"

        return str_obj


class PartitionByType(Enum):
    """
    Well-known partition types.
    """

    # Partitioning based on device
    DEVICE = "device"
    # Partitioning based on host
    HOST = "host"
    # Uniform, (ie. fixed layout)
    UNIFORM = "uniform"
    # Partitioning based on multiple hosts
    MULTI_HOST = "multi_host"


@dataclass
class SharderData:
    """Picklable snapshot of sharder data needed by estimators.

    Captures fused_params, quantized comm codec dtype sizes, and storage
    usage dispatch info so estimators can work without live sharder objects.
    """

    fused_params: Dict[str, Any]
    qcomm_dtype_sizes: Dict[str, Tuple[float, float]]
    storage_usage_type: StorageUsageType


SharderDataMap = Dict[str, SharderData]


class _CacheParamsFingerprintMemo:
    """Memoizes by identity and retains objects so their ids cannot be reused."""

    def __init__(self) -> None:
        self._fingerprints: Dict[int, Tuple[CacheParams, Tuple[object, ...]]] = {}

    def get(self, cache_params: Optional[CacheParams]) -> Optional[Tuple[object, ...]]:
        if cache_params is None:
            return None
        cache_params_id = id(cache_params)
        cached = self._fingerprints.get(cache_params_id)
        if cached is None:
            try:
                fingerprint = cache_params.stable_fingerprint()
            except Exception as error:
                raise PlannerContextFingerprintError(
                    "Unable to fingerprint cache parameters"
                ) from error
            self._fingerprints[cache_params_id] = (cache_params, fingerprint)
            return fingerprint
        return cached[1]


@dataclass
class ParameterConstraints:
    """
    Stores user provided constraints around the sharding plan.

    If provided, `pooling_factors`, `num_poolings`, and `batch_sizes` must match in
    length, as per sample.

    Attributes:
        sharding_types (Optional[List[str]]): sharding types allowed for the table.
            Values of enum ShardingType.
        compute_kernels (Optional[List[str]]): compute kernels allowed for the table.
            Values of enum EmbeddingComputeKernel.
        min_partition (Optional[int]): lower bound for dimension of column wise shards.
            Planner will search for the column wise shard dimension in the
            range of [min_partition, embedding_dim], as long as the column wise
            shard dimension divides embedding_dim and is divisible by 4. Used
            for column wise sharding only.
        pooling_factors (Optional[List[float]]): pooling factors for each feature of the
            table. This is the average number of values each sample has for
            the feature. Length of pooling_factors should match the number of
            features.
        num_poolings (OptionalList[float]]): number of poolings for each feature of the
            table. Length of num_poolings should match the number of features.
        batch_sizes (Optional[List[int]]): batch sizes for each feature of the table. Length
            of batch_sizes should match the number of features.
        is_weighted (Optional[bool]): whether the table is weighted.
        cache_params (Optional[CacheParams]): cache parameters to be used by this table.
            These are passed to FBGEMM's Split TBE kernel.
        enforce_hbm (Optional[bool]): whether to place all weights/momentums in HBM when
            using cache.
        stochastic_rounding (Optional[bool]): whether to do stochastic rounding. This is
            passed to FBGEMM's Split TBE kernel. Stochastic rounding is
            non-deterministic, but important to maintain accuracy in longer
            term with FP16 embedding tables.
        bounds_check_mode (Optional[BoundsCheckMode]): bounds check mode to be used by
            FBGEMM's Split TBE kernel. Bounds check means checking if values
            (i.e. row id) is within the table size. If row id exceeds table
            size, it will be set to 0.
        feature_names (Optional[List[str]]): list of feature names for this table.
        output_dtype (Optional[DataType]): output dtype to be used by this table.
            The default is FP32. If not None, the output dtype will also be used
            by the planner to produce a more balanced plan.
        device_group (Optional[str]): device group to be used by this table. It can be cpu
            or cuda. This specifies if the table should be placed on a cpu device
            or a gpu device.
        key_value_params (Optional[KeyValueParams]): key value params for SSD TBE, either for
            SSD or PS.
        use_virtual_table (bool): is virtual table enabled for this table.
        quantized_weight_dtype (Optional[DataType]): dtype the embedding weights are
            quantized to. Two uses:
            (1) With the sharder's ``weight_init_on_cpu`` fused param and the FUSED
            kernel: the weights are quantized before they are moved onto the compute
            device, so the full-precision weights are charged to DDR and the weights at
            this dtype are charged to HBM. When unset, the full-precision weights stay
            charged to HBM as well. Must be a float dtype no wider than the table's
            dtype.
            (2) With ``compute_kernels=["quant_uvm"]`` in a training (non-quant)
            sharder: the table is served by the inference TBE with IntNBit rows in
            host memory. Must be INT8 or INT4; the planner prices the IntNBit rows and
            the sharding plan carries the dtype to the kernel.
        num_twrw_groups (Optional[int]): number of TWRW groups N to spread this
            TABLE_ROW_WISE table over: `None` or 1 is one group, N > 1 is TWRW
            multi-group. A TWRW group is `intra_group_size` (R) ranks joined by
            fast links. The rows are split over N * R ranks. Each rank sums,
            per sample, the selected rows it holds; each group's reduce-scatter
            adds these sums into the group's partial, and an all-to-all sends
            each partial to the rank that trains the sample, which adds the N
            partials. Pooled tables (EmbeddingBagCollection) only; not
            supported with 2D parallelism; ignored while
            `is_twrw_multi_group_enabled()` is off.

            What decides between one group, TWRW multi-group and GRID_SHARD
            (GRID), with D the embedding dimension and P the pooling factor
            (ids per sample per feature, `pooling_factors`):

            - Communication: TWRW multi-group sends each pooled output as N
              partials (D values forward, D gradient values backward). GRID
              splits the D columns over the N groups: each pooled output
              arrives once, as N slices of D/N values, but each id must reach
              every group, so it is sent N times (with its weight, if
              weighted). TWRW multi-group sends less when
              P * id bytes > D * (forward + backward bytes per value), e.g.
              P > 256 for D = 256, 8-byte ids and 4-byte values.
            - Every rank: in input distribution, GRID copies each id N times
              before sending; TWRW multi-group adds bucketization work for each
              additional unique N in the module. In output distribution, TWRW
              multi-group adds the N partials of each sample and fans the
              gradients out to them; GRID at most reorders the slices. All of
              this is small next to communication and does not change the
              choice.
            - Shared pipeline: in an EmbeddingBagCollection, the tables of one
              sharding type share input distribution, batched lookups and
              output distribution. A TWRW multi-group table joins the TWRW
              tables'; GRID tables get their own, so the first one adds a whole
              pipeline to every step, whatever its size.
            - Per placement rank (a rank holding a shard of the table): TWRW
              multi-group gives it 1/N of the rows at full width, GRID as many
              rows as with one group at width D/N; both hold, look up and
              update 1/N of the embedding values. Work per id and per row
              (finding rows, row-wise optimizer updates and state) drops to 1/N
              only in TWRW multi-group; work per output value (the rank's
              pooled outputs and buffers) drops to 1/N only in GRID. So many
              ids per sample favor TWRW multi-group and wide outputs favor
              GRID.
            - Training: a row-wise optimizer keeps one state value per row,
              computed over all of the row's columns. TWRW multi-group keeps
              rows whole, so each row keeps its one value; GRID splits each
              row's columns over the N groups, each keeping its own value from
              its D/N columns, so the row's updates change and the model trains
              differently.
            - Planner gaps: TWRW multi-group's extra cost, N copies of each
              output, depends only on N, D and the batch size, which the
              planner always knows, and counts in `Perf.total`, the cost
              planners balance. GRID's, N copies of each id, depends on P,
              which is 1 when `pooling_factors` is unset, and goes to
              `Perf.input_dist_comms`, which `Perf.total` leaves out although
              input distribution is not always hidden behind compute. GRID's
              own pipeline and the training change are not priced either. So a
              plan can rank GRID cheaper than it is.

            Rule of thumb: spread a TWRW table when, on one group, its lookups
            hold back the step or it does not fit in memory. Many ids per
            sample favor TWRW multi-group and wide outputs GRID, in both
            traffic and per-rank work; for traffic, TWRW multi-group sends less
            when P * id bytes > D * (forward + backward bytes per value).
            Adding a TWRW multi-group table to a module with TWRW tables is
            cheaper than adding a GRID table: it joins their input
            distribution, lookups and output distribution, while the first GRID
            table adds its own. GRID is rarely used, so most modules have none,
            and a new GRID table usually adds a whole pipeline. With a row-wise
            optimizer, GRID changes training, so check model quality. Do not
            take the planner's choice between the two at face value: it does
            not count GRID's id traffic in `Perf.total` and, without
            `pooling_factors`, assumes P = 1.
    """

    sharding_types: Optional[List[str]] = None
    compute_kernels: Optional[List[str]] = None
    min_partition: Optional[int] = None  # CW sharding, min CW dim to shard
    pooling_factors: List[float] = field(
        default_factory=lambda: [POOLING_FACTOR]
    )  # average number of embedding lookups required per sample
    num_poolings: Optional[List[float]] = None  # number of poolings per sample in batch
    batch_sizes: Optional[List[int]] = None  # batch size per input feature
    is_weighted: bool = False
    cache_params: Optional[CacheParams] = None
    enforce_hbm: Optional[bool] = None
    stochastic_rounding: Optional[bool] = None
    bounds_check_mode: Optional[BoundsCheckMode] = None
    feature_names: Optional[List[str]] = None
    output_dtype: Optional[DataType] = None
    device_group: Optional[str] = None
    key_value_params: Optional[KeyValueParams] = None
    use_virtual_table: bool = False
    quantized_weight_dtype: Optional[DataType] = None
    num_twrw_groups: Optional[int] = None

    def _hashable_values(
        self, cache_params: object, key_value_params: object
    ) -> Tuple[Any, ...]:
        hashable_values = (
            tuple(self.sharding_types) if self.sharding_types else None,
            tuple(self.compute_kernels) if self.compute_kernels else None,
            self.min_partition,
            tuple(self.pooling_factors),
            tuple(self.num_poolings) if self.num_poolings else None,
            tuple(self.batch_sizes) if self.batch_sizes else None,
            self.is_weighted,
            cache_params,
            self.enforce_hbm,
            self.stochastic_rounding,
            self.bounds_check_mode,
            tuple(self.feature_names) if self.feature_names else None,
            self.output_dtype,
            self.device_group,
            key_value_params,
            self.use_virtual_table,
            self.num_twrw_groups,
        ) + (
            # Only contribute when set: the persistent hash validates stored plans,
            # so an unconditional new entry would invalidate every existing plan.
            (self.quantized_weight_dtype,)
            if self.quantized_weight_dtype is not None
            else ()
        )
        return hashable_values

    def _persistent_hash(
        self,
        cache_params_memo: _CacheParamsFingerprintMemo,
    ) -> int:
        return hash_sha256_to_int(
            list(
                self._hashable_values(
                    cache_params_memo.get(self.cache_params),
                    self.key_value_params,
                )
            )
        )

    def __hash__(self) -> int:
        return hash_sha256_to_int(
            list(
                self._hashable_values(
                    self.cache_params,
                    self.key_value_params,
                )
            )
        )


class PlannerErrorType(Enum):
    """
    Classify PlannerError based on the following cases.
    """

    INSUFFICIENT_STORAGE = "insufficient_storage"
    STRICT_CONSTRAINTS = "strict_constraints"
    PARTITION = "partition"
    OTHER = "other"
    PLANNER_INPUT_CONTEXT_MISMATCH = "planner_input_context_mismatch"
    PLAN_LOADING_FAILED = "plan_loading_failed"
    INVALID_RANK_ASSIGNMENT = "invalid_rank_assignment"
    INPUT_VALIDATION = "input_validation"
    MISSING_MODULE_IN_PLAN = "missing_module_in_plan"
    INVALID_COMPUTE_KERNEL = "invalid_compute_kernel"


class KeyValueL1Booking(Enum):
    """
    How ``EmbeddingShardingPlanner`` books device memory for the L1 cache of
    key-value (``EmbeddingComputeKernel.KEY_VALUE``) tables.

    PER_SHARD (default): every shard is charged the L1 of its WHOLE table, capped
        at ``max_l1_cache_size``. The runtime allocates L1 per TBE, and one TBE
        groups many tables (and every column-wise shard of a table on one rank),
        so this can book many times the L1 the runtime allocates.
    POST_PARTITION: for key-value shards whose sharder can build its per-rank TBE
        groups before sharding (``BaseEmbeddingSharder.
        key_value_l1_grouping_sharding_types``), every partitioned proposal is
        checked against the L1 the runtime would allocate for those groups, and a
        rank that overflows rejects the proposal. The search first books no L1
        for those shards; only if no proposal passes does it search again with
        the PER_SHARD booking, still under the check. Other key-value shards keep
        the PER_SHARD booking.

        The chosen plan's shard storages carry the PER_SHARD booking, not the
        checked L1, so every HBM figure read from them (stats, the executor's
        estimated_max_hbm_bytes, the planner registry and dry-run reports) is not
        the checked one: it overstates a key-value model's HBM where PER_SHARD
        over-books L1, and can exceed the device; with no ``max_l1_cache_size`` it
        understates it, since PER_SHARD books no L1. The checked per-rank L1 is
        ``EmbeddingShardingPlanner.get_key_value_l1_per_rank()``.

        Not a superset of PER_SHARD: the check also binds the second search, so
        POST_PARTITION can fail where PER_SHARD under-books and plans (with no
        ``max_l1_cache_size``, PER_SHARD books no L1 at all).
    """

    PER_SHARD = "per_shard"
    POST_PARTITION = "post_partition"


class PlannerError(Exception):
    def __init__(
        self,
        message: str,
        error_type: PlannerErrorType = PlannerErrorType.OTHER,
    ) -> None:
        self.error_type = error_type
        super().__init__(message)


# ---- PLANNER COMPONENTS ---- #


class StorageReservation(abc.ABC):
    """
    Reserves storage space for non-sharded parts of the model.
    """

    def request_hash_extension(self) -> Optional[Tuple[object, ...]]:
        """Return reservation inputs not captured by the rounded topology hash."""
        return None

    @abc.abstractmethod
    def reserve(
        self,
        topology: Topology,
        batch_size: int,
        module: nn.Module,
        sharders: List[ModuleSharder[nn.Module]],
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
    ) -> Topology: ...

    @property
    @abc.abstractmethod
    def last_reserved_topology(self) -> Optional[Topology]: ...


class PerfModel(abc.ABC):
    @abc.abstractmethod
    def rate(self, plan: List[ShardingOption]) -> float: ...


class ShardEstimator(abc.ABC):
    """
    Estimates shard perf or storage, requires fully specified sharding options.
    """

    @abc.abstractmethod
    def __init__(
        self,
        topology: Topology,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
    ) -> None: ...

    @abc.abstractmethod
    def estimate(
        self,
        sharding_options: List[ShardingOption],
        sharder_data_map: SharderDataMap,
    ) -> None:
        # update sharding_options with per shard estimate in-place
        ...


class Enumerator(abc.ABC):
    """
    Generates all relevant sharding options for given topology, constraints, nn.Module,
    and sharders.
    """

    @abc.abstractmethod
    def __init__(
        self,
        topology: Topology,
        batch_size: int = BATCH_SIZE,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        estimator: Optional[Union[ShardEstimator, List[ShardEstimator]]] = None,
    ) -> None: ...

    @abc.abstractmethod
    def enumerate(
        self,
        module: nn.Module,
        sharders: List[ModuleSharder[nn.Module]],
    ) -> List[ShardingOption]:
        """
        See class description.
        """
        ...

    @abc.abstractmethod
    def populate_estimates(self, sharding_options: List[ShardingOption]) -> None:
        """
        See class description.
        """
        ...


class Proposer(abc.ABC):
    """
    Prosposes complete lists of sharding options which can be parititioned to generate a
    plan.
    """

    @abc.abstractmethod
    def load(
        self,
        search_space: List[ShardingOption],
        enumerator: Optional[Enumerator] = None,
    ) -> None:
        """
        Load search space into proposer.

        Args:
            search_space (List[ShardingOption]): search space to load.
            enumerator (Enumerator): enumerator used to generate search space.
        """
        ...

    @abc.abstractmethod
    def feedback(
        self,
        partitionable: bool,
        plan: Optional[List[ShardingOption]] = None,
        perf_rating: Optional[float] = None,
        storage_constraint: Optional[Topology] = None,
    ) -> None:
        """
        Provide feedback to proposer.

        Args:
            partitionable (bool): whether the plan is partitionable.
            plan (Optional[List[ShardingOption]]): plan to provide feedback on.
            perf_rating (Optional[float]): performance rating of the plan.
            storage_constraint (Optional[Topology]): storage constraint of the plan.
        """
        ...

    @abc.abstractmethod
    def propose(self) -> Optional[List[ShardingOption]]:
        """
        Propose a sharding plan.

        Returns:
            Optional[List[ShardingOption]]: proposed plan.
        """
        ...


class Partitioner(abc.ABC):
    """
    Partitions shards.

    Today we have multiple strategies ie. (Greedy, BLDM, Linear).
    """

    @abc.abstractmethod
    def partition(
        self,
        proposal: List[ShardingOption],
        storage_constraint: Topology,
    ) -> List[ShardingOption]:
        # modifies sharding_options and topology in-place
        ...


@dataclass
class PlanDebugStats:
    """
    Representation of debug stats associated with a sharding plan, used for logging.

    ``planner_input_context_hash_str`` is the planner's own
    ``hash_planner_context_inputs_str()``, or None when the planner did not compute
    one. A stats sink that saves the plan for a later load should persist this value
    when it is set rather than recompute it: the planner's fingerprint covers inputs
    the sink cannot see, such as a ``KeyValueL1Booking`` other than ``PER_SHARD``,
    and the load validates against it. ``EmbeddingShardingPlanner`` sets it only
    under such a booking, since otherwise the sink's recompute is the same value.
    """

    planner_type: str
    timeout_seconds: Optional[int]
    # kw_only, so subclasses can still add fields without defaults.
    planner_input_context_hash_str: Optional[str] = field(default=None, kw_only=True)


class Stats(abc.ABC):
    """
    Logs statistics related to the sharding plan.
    """

    @abc.abstractmethod
    def log(
        self,
        sharding_plan: ShardingPlan,
        topology: Topology,
        batch_size: int,
        storage_reservation: StorageReservation,
        num_proposals: int,
        num_plans: int,
        run_time: float,
        best_plan: List[ShardingOption],
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        sharders: Optional[List[ModuleSharder[nn.Module]]] = None,
        enumerator: Optional[Enumerator] = None,
        debug: bool = False,
        debug_stats: Optional[PlanDebugStats] = None,
    ) -> None:
        """
        See class description
        """
        ...


class PlanLoader(abc.ABC):
    """
    Retrieves a pre-computed sharding plan from its stored location. This is useful in two scenarios:
        1. To utilize a specific sharding plan that was previously computed and stored, saving the cost of re-generating the plan
        2. To use a sharding plan from previous runs as a starting point for the next run, allowing for improvement over time.
    """

    @abc.abstractmethod
    def load(
        self,
    ) -> Optional[Dict[int, ShardingOption]]:
        """
        Load sharding plan from its stored location.

        Returns:
            Dict[int, ShardingOption]: loaded sharding plan. key is hash of sharding option to map to sharding option with enumerated sharding option.
        """
        ...

    @abc.abstractmethod
    def plan_context_hash(
        self,
    ) -> Optional[str]:
        """
        Input context hash of a sharding plan.

        Returns:
            str: hash of sharding plan context.
        """
        ...

    ...


@dataclass
class CriticalPathEstimate:
    comms_estimate: float
    comp_estimate: float

    def total(self) -> float:
        return self.comms_estimate + self.comp_estimate


class TrainingFramework(str, Enum):
    """Training framework that consumes the sharding plan.

    Selects framework-specific topology behavior (DDR division logic,
    JustKnob-gated detection, framework-specific adjustments) in downstream
    consumers. ``UNSET`` is the sentinel for "not set", which yields
    framework-agnostic defaults.

    Defined here (rather than imported) because this open-source module cannot
    import the equivalent framework enum that lives in internal code; the string
    values are the contract that bridges the two.

    Subclasses ``str`` so members behave as their string value: they JSON
    serialize to the bare string, compare equal to it, and ``UNSET`` ("") is
    falsy — keeping downstream string-based consumers (fingerprints, configs)
    working without special-casing the enum.
    """

    UNSET = ""
    APF = "apf"
    PYPER = "pyper"
    MVAI = "mvai"


class PlannerVariant(str, Enum):
    """Planner backend that produces the plan.

    Why an enum rather than a bare string: the frameworks (Pyper/MVAI/APF) pass
    the backend as a free-form config value today, but the set of backends is
    small, closed, and fully owned here in OSS. Normalizing that config string
    into an enum at the request boundary gives (1) a single source of truth for
    the valid backends, (2) typo-safety and autocomplete at call sites, and (3)
    exhaustive, checkable dispatch in the executor (which switches on this to
    pick the planner). Contrast launcher_hardware, kept a ``str`` because its
    value set is large, still growing, and resolved fb-side — the same rule that
    keeps TrainingFramework an enum but launcher_hardware a string.

    Where the string -> enum conversion (and validation) happens: at the framework
    request boundary, via the enum constructor — ``PlannerVariant(cfg_str)`` both
    converts and raises ``ValueError`` on an unknown value in one call. The field
    is typed as the enum and ``PlannerConfig`` does no coercion, so every reader
    sees a ``PlannerVariant`` without a redundant normalization step.

    Subclasses ``str`` so a member serializes/compares as its bare value, keeping
    it stable in the request content hash and in string-based configs.

    ``UNSET`` ("") is the "not specified" sentinel and the default: the executor
    treats it as the OSS backend, so callers that do not care get sensible
    behavior without naming a backend.
    """

    UNSET = ""
    OSS = "oss"
    LINEAR_PROGRAMMING = "linear_programming"
    MANIFOLD = "manifold"


class StorageReservationPolicy(str, Enum):
    """Policy for reserving non-sharded (dense/overhead) memory before planning.

    An enum for the same reasons as ``PlannerVariant``: a small, closed,
    OSS-owned set that the frameworks pass as config strings, normalized here for
    one source of truth, typo-safety, and an exhaustive switch in the
    storage-reservation resolver (which maps each value to a StorageReservation
    implementation). As with ``PlannerVariant``, the string -> enum conversion and
    validation happen at the framework boundary via the enum constructor
    (``StorageReservationPolicy(cfg_str)``); the field is typed as the enum and
    ``PlannerConfig`` does no coercion.

    Subclasses ``str`` for the same serialization reasons as ``PlannerVariant``.

    ``UNSET`` ("") is the "not specified" sentinel and the default: the
    storage-reservation resolver treats it as its default policy (heuristical).

    Only policies with a backing StorageReservation are listed. HEURISTICAL,
    FIXED_PERCENTAGE, and INFERENCE map to Heuristical/FixedPercentage/Inference
    StorageReservation respectively; SKU_AWARE is planned (SKUAwareStorageReservation
    is designed but not yet implemented). "memory_balanced" is intentionally absent
    — it is a partitioner strategy (MemoryBalancedPartitioner), not a reservation.
    """

    UNSET = ""
    HEURISTICAL = "heuristical"
    FIXED_PERCENTAGE = "fixed_percentage"
    INFERENCE = "inference"
    # Planned: SKUAwareStorageReservation (design done, not yet implemented).
    SKU_AWARE = "sku_aware"


@dataclass(frozen=True)
class TuneClfConfig:
    """OSS-safe scalar projection of the fb TuneClfConfig (LP CLF search space).

    Plain data so it stays serializable and hashable (part of ``request_hash``):
    two EMO configs that differ only in CLF tuning must fingerprint differently,
    or the plan cache would return one's plan for the other. None on a field keeps
    the LP planner's own default for that knob.
    """

    increment_size: Optional[float] = None
    max_clf: Optional[float] = None
    min_clf: Optional[float] = None
    min_prefetch_compute_decrease: Optional[float] = None
    enable_clf_reduction: Optional[bool] = None


@dataclass(frozen=True)
class EmoConfig:
    """OSS-safe scalar projection of the fb EMOConfig (embedding-managed offload).

    Carries the EMO knobs the LP planner consumes as plain data. ``integration_type``
    is the fb ``EMOIntegrationType`` by value; ``tune_clf_config`` projects the fb
    CLF-tuning search-space knobs (so they participate in ``request_hash``). None on
    a field keeps the LP planner's own default for that knob.
    """

    integration_type: Optional[str] = None
    prefetch_compute_limit_per_rank: Optional[float] = None
    tune_clf_config: Optional[TuneClfConfig] = None


@dataclass(frozen=True)
class ProposerGroup:
    """One regex group's DynamicColDim args for the grouped-DCD proposer.

    Mirrors a single entry of a framework's ``proposer_group_by_regex``: an fqn
    regex plus the DynamicColDim knobs applied to the tables it matches. Frozen so
    a tuple of these stays hashable inside ProposerConfig (part of request_hash).
    """

    # fqn regex selecting the tables this group's args apply to
    regex: str
    step_size: int = 10
    target: str = "perf"
    target_reshard_count: Optional[int] = None
    min_col_dim: int = 20
    max_inferior_proposals: int = 2
    max_proposals: int = 10


@dataclass(frozen=True)
class ProposerConfig:
    """OSS-safe scalar selector + args to reconstruct the planner's proposer(s).

    ``kind`` selects the proposer ("default" keeps the planner's own set); the
    Optional args mirror what the frameworks pass (DynamicColDim / embedding-offload
    cache-scaling / scaleup). None keeps that arg's default. Grouped-DCD projects
    its per-regex arg map into ``groups`` (one ProposerGroup per regex entry).
    """

    # default | greedy | grid_search | uniform | dynamic_col_dim |
    # embedding_offload_cache_scaling | embedding_offload_scaleup |
    # grouped_dynamic_col_dim
    kind: str = "default"
    # DynamicColDim / cache-scaling shared knobs
    step_size: Optional[int] = None
    target: Optional[str] = None
    target_reshard_count: Optional[int] = None
    min_col_dim: Optional[int] = None
    max_inferior_proposals: Optional[int] = None
    max_proposals: Optional[int] = None
    # Embedding-offload cache-scaling knobs
    allow_scale_down: Optional[bool] = None
    demote_clf_threshold: Optional[float] = None
    # Embedding-offload scaleup
    use_depth: Optional[bool] = None
    # Grouped-DCD per-regex args (kind="grouped_dynamic_col_dim"); empty otherwise
    groups: Tuple[ProposerGroup, ...] = ()


@dataclass(frozen=True)
class PlannerConfig:
    """Plan-affecting knobs the trainer expresses per request.

    These are *data* (serializable, hashable) that select how the planner runs;
    the concrete PlannerExecutor maps them to enumerator/estimator/proposer/
    partitioner/planner instances. Object-valued, framework-specific behavior
    (custom proposer instances, stats sinks) is injected into the API instance as
    a per-framework profile, not carried here — so this stays part of the
    request's content hash and cache key.
    """

    # Planner backend to run; UNSET (default) resolves to the OSS backend
    planner_variant: PlannerVariant = PlannerVariant.UNSET
    # How non-sharded memory is reserved; UNSET (default) resolves to heuristical
    storage_reservation_policy: StorageReservationPolicy = (
        StorageReservationPolicy.UNSET
    )
    # Fraction (0.0-1.0) to reserve for the chosen policy; None = policy default
    storage_reservation_percentage: Optional[float] = None
    # Proposer selector (e.g. "greedy", "grid_search", "dynamic_col_dim"); None =
    # executor default. Free-form: the proposer set is extensible and custom
    # proposer instances are injected via the API profile, so it isn't validated.
    proposer_type: Optional[str] = None
    # Partitioner selector (e.g. "greedy_perf", "memory_balanced"); None =
    # executor default. Free-form for the same reason as proposer_type.
    partitioner_type: Optional[str] = None
    # Use hardware-capability-based compute estimates instead of the default model
    use_hardware_based_compute: bool = False
    # Use hardware-capability-based bandwidths instead of default topology values
    use_hardware_based_bandwidth: bool = False
    # Backward-pass compute multiplier for the perf estimate; None = planner default
    bwd_compute_multiplier: Optional[float] = None
    # Manifold path to a pre-computed sharding plan, consumed only by the MANIFOLD
    # planner_variant (ManifoldPlanner loads the plan from here instead of solving).
    # Required when planner_variant is MANIFOLD; ignored by other variants.
    manifold_path: Optional[str] = None
    # Enable planner debug mode (extra logging/validation). Forwarded to the planner.
    debug: bool = False
    # Solver timeout in seconds; None = planner default. Forwarded to the planner.
    timeout_seconds: Optional[int] = None
    # Resolved PipelineType value for the storage estimator (e.g. "train_sparse_dist");
    # None = estimator default. Mirrors APF's pipeline-aware storage estimation.
    pipeline_type: Optional[str] = None
    # Estimated dense (non-embedding) per-rank tensor bytes; threaded into
    # HeuristicalStorageReservation so the reserved HBM matches the legacy
    # path. None (the base provider default) leaves the reservation unchanged.
    dense_tensor_estimate: Optional[int] = None
    # Hardware-based perf-estimator flags (apply when use_hardware_based_compute).
    use_batch_inputs_for_expected_cache_fetches: bool = False
    use_linear_regression_prefetch_estimate: bool = False
    # Partitioner knobs: balance shards across modules; GreedyPerf sort key
    # ("perf"/"storage"); MemoryBalanced search bounds (None = partitioner default).
    balance_modules: bool = False
    partitioner_sort_by: Optional[str] = None
    memory_balanced_max_search_count: Optional[int] = None
    memory_balanced_tolerance: Optional[float] = None
    # Noop performance-model selector ("storage"/"table_size"); None = no perf model.
    performance_model: Optional[str] = None
    # Proposer selection + scalar args; None = planner default proposer set. The
    # structured form; mutually exclusive with proposer_type (see __post_init__).
    proposer_config: Optional[ProposerConfig] = None
    # Explicit per-model non-sharded footprint in bytes for the SKU_AWARE policy;
    # when set it replaces the home-anchored margin + computed dense with this
    # measured static base. None (default) keeps the migration proxy. Consumed only
    # by the SKU_AWARE reservation (mirrors the legacy APF planner-config field);
    # ignored by every other policy. (Appended last to preserve positional
    # construction of the pre-existing fields.)
    model_base_bytes: Optional[int] = None
    # Dense-footprint multiplier for the Heuristical and SKU-aware reservations;
    # None = the reservation's own default (6.0). Plan-affecting (it sizes the
    # reserved dense HBM), so it is carried here to stay in request_hash -- a
    # framework that overrides it (e.g. MVAI) must not silently fall back to 6.0.
    # (Appended last, like model_base_bytes: this dataclass is not kw_only, so
    # inserting mid-list would silently rebind existing positional arguments.)
    parameter_multiplier: Optional[float] = None
    # Fixed home SKU the SKU_AWARE margin is anchored to, as a raw string
    # (e.g. "GRANDTETON", "GB200"). None (default) anchors to the fleet default
    # home SKU. Consumed only by the SKU_AWARE reservation (mirrors the legacy
    # APF planner-config field); ignored by every other policy. (Appended last
    # to preserve positional construction of the pre-existing fields.)
    home_sku: Optional[str] = None
    # Whether the SKU_AWARE reservation adds the module-derived dense and kjt terms
    # on top of its home margin. True (default) matches Heuristical. False matches
    # FixedPercentage, whose percentage is the whole reservation and already covers
    # dense and kjt -- adding them for such a model double-counts and, at a high
    # percentage, can exceed the device. Plan-affecting, so it is carried here to stay
    # in request_hash. Consumed only by the SKU_AWARE reservation. (Appended last to
    # preserve positional construction of the pre-existing fields.)
    reserve_module_terms: bool = True
    # 2D sparse-parallelism world count; None or 1 means 2D is off. This is a
    # property of the topology, not of any one solver: it divides each host's
    # ranks across parallel worlds when the topology is built, so every planner
    # variant needs it, not just the LP one. Deliberately absent from the
    # request_hash() field list -- the fb request_hash_extension() folds it in
    # instead, so requests that leave it unset keep their existing digest.
    # (Appended last to preserve positional construction of the pre-existing
    # fields.)
    num_parallel_worlds: Optional[int] = None
    # Grid-sharding row width; None means the model is not grid-sharded. Like
    # num_parallel_worlds this shapes the topology rather than any one solver: for a
    # grid-sharded model the planner's intra-host boundary is the row, not the
    # machine, so an offline topology that ignores it models a different host width
    # than the trainer and produces a plan neither reusable nor correctly priced.
    # Also absent from the request_hash() field list, folded in by
    # request_hash_extension() instead, so requests that leave it unset keep their
    # existing digest. (Appended last to preserve positional construction of the
    # pre-existing fields.)
    grid_rowwise_shards: Optional[int] = None

    # Per-rank bytes returned to the FIXED_PERCENTAGE, SKU_AWARE or HEURISTICAL HBM
    # reservation (HEURISTICAL is what SKU_AWARE resolves to while its ramp is off).
    # Keyword-only so subclass fields such as the fb lp_config keep their positions.
    hbm_reservation_credit_bytes: int = field(default=0, kw_only=True)

    def request_hash_extension(self) -> Optional[Tuple[object, ...]]:
        """Return package-specific planner config data for the request hash."""
        return None

    def __post_init__(self) -> None:
        if self.hbm_reservation_credit_bytes < 0:
            raise ValueError("hbm_reservation_credit_bytes must be non-negative")
        if (
            self.hbm_reservation_credit_bytes
            and self.storage_reservation_policy
            not in (
                StorageReservationPolicy.FIXED_PERCENTAGE,
                StorageReservationPolicy.SKU_AWARE,
                StorageReservationPolicy.HEURISTICAL,
            )
        ):
            raise ValueError(
                "hbm_reservation_credit_bytes requires FIXED_PERCENTAGE, SKU_AWARE or "
                "HEURISTICAL reservation"
            )
        # proposer_type (OSS scalar selector) and proposer_config (structured form)
        # are mutually exclusive: both set would hash distinctly for the same intent
        # (spurious cache miss) and let the OSS vs fb builders pick differently.
        if self.proposer_type is not None and self.proposer_config is not None:
            raise ValueError(
                "Set only one of proposer_type / proposer_config, not both: "
                "proposer_config is the structured proposer spec (kind + args); "
                "proposer_type is the simple OSS scalar-selector shortcut "
                "(greedy/uniform/grid_search)."
            )
        # planner_variant / storage_reservation_policy are typed as enums, so
        # callers pass a member (framework builders convert a config string with
        # PlannerVariant(cfg_str), which validates). No coercion is done here.
        if (
            self.storage_reservation_percentage is not None
            and not 0.0 <= self.storage_reservation_percentage <= 1.0
        ):
            raise ValueError(
                "storage_reservation_percentage must be between 0.0 and 1.0, got "
                f"{self.storage_reservation_percentage}"
            )
        if self.bwd_compute_multiplier is not None and self.bwd_compute_multiplier < 0:
            raise ValueError(
                "bwd_compute_multiplier must be non-negative, got "
                f"{self.bwd_compute_multiplier}"
            )
        # Validated here rather than in the provider: the provider resolves this
        # per-SKU, so a bad value would otherwise surface N times mid-sweep (or as
        # a nonsensical reservation) instead of once at config construction. NaN is
        # rejected explicitly -- every comparison against it is False, so a bare
        # "< 0" check would let it through and silently poison the reserved HBM.
        if self.parameter_multiplier is not None and (
            not math.isfinite(self.parameter_multiplier)
            or self.parameter_multiplier < 0
        ):
            raise ValueError(
                "parameter_multiplier must be a finite non-negative number, got "
                f"{self.parameter_multiplier}"
            )


@dataclass(frozen=True)
class ShardingPlanRequest:
    """Request for sharding plan generation.

    Encapsulates the model, sharders, cluster topology parameters, and
    optional overrides needed to produce a sharding plan. Base type for
    both runtime and dry-run planning flows.

    Immutability note: ``frozen=True`` only prevents rebinding the fields
    themselves; it does not deep-freeze their contents. The ``sharders``
    list and the ``constraints`` dict remain mutable in place (e.g.
    ``request.sharders.append(...)``). They are kept as ``List``/``Dict``
    because downstream planner APIs consume those concrete types; callers
    must treat them as read-only by convention rather than relying on an
    enforced guarantee.
    """

    # User-provided nn.Module or a factory for lazy construction;
    # consumers should use isinstance(model, nn.Module) to distinguish
    model: Union[nn.Module, Callable[[], nn.Module]]
    # Code-derived from model architecture + training config via get_default_sharders()
    sharders: List[ModuleSharder[nn.Module]]
    # Total number of devices in the cluster
    world_size: int
    # Devices per host — determines intra-host vs inter-host communication split
    local_world_size: int
    # Batch size affects per-device memory estimates from the perf model
    batch_size: int

    # Pod size for multi-pod topologies (None = single pod)
    pod_size: Optional[int] = None
    # Derived from planner.storage_reservation_policy config
    storage_reservation: Optional[StorageReservation] = None
    # Code-derived from embedding tables + fused params + UVM cache stats
    constraints: Optional[Dict[str, ParameterConstraints]] = None
    # Training framework that consumes the plan. TrainingFramework.UNSET (the
    # default) means "not set" and yields framework-agnostic defaults. Typed as
    # an enum so downstream gets a checked value; a plain string (e.g. from
    # config) is coerced to the enum in __post_init__ and an unknown value
    # raises ValueError.
    training_framework: TrainingFramework = TrainingFramework.UNSET
    # Override HBM capacity (GB); None = auto-detect from CUDA or hardware registry
    hbm_gb: Optional[float] = None
    # Override DDR capacity (GB); None = auto-detect
    ddr_gb: Optional[float] = None
    # Launcher hardware identifier for topology creation (e.g. "ZIONEX",
    # "TC_ANY"); None = auto-detect from the launch environment. Kept free-form:
    # the recognized values mirror the hardware-type identifiers resolved by
    # downstream consumers, and that set grows as new accelerators are onboarded,
    # so it is intentionally not validated here.
    launcher_hardware: Optional[str] = None
    # Runtime compute device for the plan's topology ("cuda"/"cpu"/"mtia"); None =
    # let the provider default (production mirrors the framework's real device so
    # the plan's shard placements match the model's device; dry-run models "cuda").
    # Plan-affecting (a cpu vs cuda topology changes placement), so it is hashed.
    compute_device: Optional[str] = None
    # Plan-affecting knobs (planner backend, reservation policy, proposer/
    # partitioner selection, hardware-based flags). Data-only so it participates
    # in request_hash; object-valued behavior is injected into the API instance.
    planner_config: PlannerConfig = field(default_factory=PlannerConfig)
    # Unique per-instance id for this request, used to correlate it with the
    # ShardingPlanResult(s) it produces (see ShardingPlanResult.request_id).
    # Complements request_hash: request_hash is a *content* hash shared by
    # identical requests (cache/dedup key), whereas request_id is unique per
    # request object — use it to tell two otherwise-identical requests apart.
    # Auto-generated; override to thread an externally-supplied id.
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Observability opt-in: when True the executor captures the full enumerated
    # search space onto ctx.search_space (per SKU) and the reproduction upload
    # persists it to Manifold (URL surfaced on the planner_runs Scuba row). Off by
    # default -- the search space is large and deterministically re-derivable from
    # the request_spec + model_arch blobs, so it is captured only on request. Not
    # plan-affecting, so excluded from request_hash.
    capture_search_space: bool = False

    def __post_init__(self) -> None:
        self._normalize_training_framework()
        self._validate()

    def _normalize_training_framework(self) -> None:
        # Accept either a TrainingFramework or its string value (e.g. read from
        # config) and normalize to the enum, so downstream always reads a
        # TrainingFramework. Unknown strings raise ValueError.
        if isinstance(self.training_framework, TrainingFramework):
            return
        try:
            object.__setattr__(
                self,
                "training_framework",
                TrainingFramework(self.training_framework),
            )
        except ValueError as e:
            valid = [f.value for f in TrainingFramework]
            raise ValueError(
                f"training_framework must be a TrainingFramework or one of "
                f"{valid}, got {self.training_framework!r}"
            ) from e

    def _validate(self) -> None:
        # Positive-required scalars.
        for name in ("world_size", "local_world_size", "batch_size"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.pod_size is not None and self.pod_size <= 0:
            raise ValueError(f"pod_size must be positive, got {self.pod_size}")
        # Non-negative-optional scalars.
        for name in ("hbm_gb", "ddr_gb"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        # Cross-field constraints.
        if self.local_world_size > self.world_size:
            raise ValueError(
                f"local_world_size ({self.local_world_size}) must not exceed "
                f"world_size ({self.world_size})"
            )
        if self.world_size % self.local_world_size != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"local_world_size ({self.local_world_size})"
            )
        if self.pod_size is not None and self.pod_size > self.world_size:
            raise ValueError(
                f"pod_size ({self.pod_size}) must not exceed "
                f"world_size ({self.world_size})"
            )

    @property
    def request_hash(self) -> str:
        """Stable content hash identifying this request.

        Deterministic over the planner-affecting parameters, so two requests
        with the same parameters share a hash. Used to correlate the request
        with its ShardingPlanResult(s) and PlannerSessionContext, and as a
        cache key.

        Excludes, by design: `model` and `sharders` (not stably hashable);
        `storage_reservation` (an injected behavior object, not plan-data); and
        `request_id` (unique per instance — hashing it would defeat the
        identical-params-share-a-hash guarantee). Callers needing model-level
        uniqueness should scope by the context's model — mirroring
        DryRunRequest.fingerprint().
        """
        extension = self.planner_config.request_hash_extension()
        credit = self.planner_config.hbm_reservation_credit_bytes
        return format(
            hash_sha256_to_int(
                [
                    self.world_size,
                    self.local_world_size,
                    self.batch_size,
                    self.pod_size,
                    self.hbm_gb,
                    self.ddr_gb,
                    self.training_framework.value,
                    self.launcher_hardware,
                    self.compute_device,
                    # Hash constraints order-independently: a dict's repr follows
                    # insertion order, so sort by key for a stable hash across
                    # semantically-equal requests built in different orders. Sort
                    # by key only (ParameterConstraints is not rich-comparable).
                    (
                        [(k, self.constraints[k]) for k in sorted(self.constraints)]
                        if self.constraints is not None
                        else None
                    ),
                    self.planner_config.planner_variant.value,
                    self.planner_config.storage_reservation_policy.value,
                    self.planner_config.storage_reservation_percentage,
                    self.planner_config.reserve_module_terms,
                    self.planner_config.parameter_multiplier,
                    self.planner_config.proposer_type,
                    self.planner_config.partitioner_type,
                    self.planner_config.use_hardware_based_compute,
                    self.planner_config.use_hardware_based_bandwidth,
                    self.planner_config.bwd_compute_multiplier,
                    self.planner_config.manifold_path,
                    self.planner_config.debug,
                    self.planner_config.timeout_seconds,
                    self.planner_config.pipeline_type,
                    self.planner_config.dense_tensor_estimate,
                    self.planner_config.use_batch_inputs_for_expected_cache_fetches,
                    self.planner_config.use_linear_regression_prefetch_estimate,
                    self.planner_config.balance_modules,
                    self.planner_config.partitioner_sort_by,
                    self.planner_config.memory_balanced_max_search_count,
                    self.planner_config.memory_balanced_tolerance,
                    self.planner_config.performance_model,
                    (
                        (
                            pc.kind,
                            pc.step_size,
                            pc.target,
                            pc.target_reshard_count,
                            pc.min_col_dim,
                            pc.max_inferior_proposals,
                            pc.max_proposals,
                            pc.allow_scale_down,
                            pc.demote_clf_threshold,
                            pc.use_depth,
                            # Order-sensitive: grouped-DCD matches first regex win,
                            # so group order is semantically meaningful (not sorted).
                            tuple(
                                (
                                    g.regex,
                                    g.step_size,
                                    g.target,
                                    g.target_reshard_count,
                                    g.min_col_dim,
                                    g.max_inferior_proposals,
                                    g.max_proposals,
                                )
                                for g in pc.groups
                            ),
                        )
                        if (pc := self.planner_config.proposer_config) is not None
                        else None
                    ),
                    # Credit 0 keeps the keys of uncredited requests unchanged.
                    (extension, credit) if credit else extension,
                ]
            ),
            "x",
        )[:16]


@dataclass(frozen=True)
class ShardDetail:
    """Per-shard placement and cost breakdown for one shard of a table.

    Serializable projection of a planner Shard: keeps the size/offset/rank and
    the storage/perf estimates that the deployment-facing ShardingPlan drops,
    without holding the live tensor/module references.
    """

    # Rank this shard is placed on; None if unassigned
    rank: Optional[int]
    # Shard tensor dimensions
    size: Tuple[int, ...]
    # Shard offset within the full table
    offset: Tuple[int, ...]
    # Estimated HBM for this shard (bytes)
    hbm_bytes: int
    # Estimated DDR for this shard (bytes)
    ddr_bytes: int
    # Estimated SSD for this shard (bytes)
    ssd_bytes: int
    # Total perf score for this shard; None if the perf model did not run
    perf_total: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("hbm_bytes", "ddr_bytes", "ssd_bytes"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if self.perf_total is not None and self.perf_total < 0:
            raise ValueError(f"perf_total must be non-negative, got {self.perf_total}")


@dataclass(frozen=True)
class ShardingOptionDetail:
    """Per-table row of the chosen sharding plan with full cost detail.

    Serializable projection of the ShardingOption selected for one embedding
    table. Unlike the deployment-facing ShardingPlan (which keeps only
    sharding_type/compute_kernel/ranks/shard geometry), this retains the
    per-shard storage/perf estimates for OOM debugging and plan explainability,
    while staying free of the live tensor/module references that make a raw
    ShardingOption unserializable.
    """

    # Fully qualified name of the embedding table (module fqn + table name)
    fqn: str
    # Sharding type selected (e.g. "table_wise", "row_wise")
    sharding_type: str
    # Compute kernel selected (e.g. "fused", "dense")
    compute_kernel: str
    # Per-shard placement and cost breakdown
    shards: Tuple[ShardDetail, ...] = ()
    # HBM summed across shards (bytes)
    total_hbm_bytes: int = 0
    # DDR summed across shards (bytes)
    total_ddr_bytes: int = 0
    # SSD summed across shards (bytes)
    total_ssd_bytes: int = 0
    # Perf summed across shards; None unless every shard has a perf estimate, so
    # the total is never a misleading partial sum
    total_perf: Optional[float] = None

    def __post_init__(self) -> None:
        for name in ("total_hbm_bytes", "total_ddr_bytes", "total_ssd_bytes"):
            value = getattr(self, name)
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    @classmethod
    def from_sharding_option(
        cls, sharding_option: "ShardingOption"
    ) -> "ShardingOptionDetail":
        """Build a serializable detail row from a selected ShardingOption."""
        shards = tuple(
            ShardDetail(
                rank=shard.rank,
                size=tuple(shard.size),
                offset=tuple(shard.offset),
                hbm_bytes=shard.storage.hbm if shard.storage is not None else 0,
                ddr_bytes=shard.storage.ddr if shard.storage is not None else 0,
                ssd_bytes=shard.storage.ssd if shard.storage is not None else 0,
                perf_total=shard.perf.total if shard.perf is not None else None,
            )
            for shard in sharding_option.shards
        )
        # Only aggregate perf when every shard has an estimate; otherwise a
        # partial sum would understate the true cost while looking complete.
        if shards and all(s.perf_total is not None for s in shards):
            total_perf: Optional[float] = sum(
                s.perf_total for s in shards if s.perf_total is not None
            )
        else:
            total_perf = None
        return cls(
            fqn=sharding_option.fqn,
            sharding_type=sharding_option.sharding_type,
            compute_kernel=sharding_option.compute_kernel,
            shards=shards,
            total_hbm_bytes=sum(s.hbm_bytes for s in shards),
            total_ddr_bytes=sum(s.ddr_bytes for s in shards),
            total_ssd_bytes=sum(s.ssd_bytes for s in shards),
            total_perf=total_perf,
        )


@dataclass(frozen=True)
class ShardingPlanResult:
    """Immutable result of sharding plan generation for a single topology.

    Captures the outcome of running the planner, including the sharding
    plan (when available), failure reason on error, and memory estimates.
    Base type for both runtime and dry-run result types.
    """

    # GPU-SKU identifier this result is for (e.g. "H100", "GB200"); also the key
    # in the API's per-target result map. Distinct from Request.launcher_hardware
    # (launcher-type vocabulary like "ZIONEX"/"TC_ANY"), which stays on the request.
    sku: str
    # Whether the planner found a valid sharding plan
    success: bool
    # The computed plan — how tables are distributed across devices. None on
    # failure, and may also be None on a successful result that carries only
    # metadata (e.g. cached-miss or estimate-only results).
    sharding_plan: Optional[ShardingPlan]
    # Why the plan failed — surfaces root cause (e.g. "OOM_HBM")
    planner_failure_reason: Optional[str]
    # Peak per-rank HBM of the sharded-embedding footprint (bytes): the max over
    # ranks of the summed embedding-shard HBM placed on that rank. This is the
    # embedding footprint only — it excludes the dense/optimizer/runtime overhead
    # that StorageReservation carves out of the budget before planning (the
    # reservation shrinks the HBM available for embeddings but is not added back
    # into this figure).
    estimated_max_hbm_bytes: int
    # Peak per-rank DDR of the sharded-embedding footprint (bytes); same
    # embedding-only semantics as estimated_max_hbm_bytes.
    estimated_max_ddr_bytes: int

    # Estimated throughput from perf model; None if perf model unavailable
    estimated_qps: Optional[float] = None
    # Latency of slowest path through sharded model (ms); None if unavailable
    critical_path_ms: Optional[float] = None
    # Comms / compute split of the critical path (ms) -- the two components that
    # sum to critical_path_ms. None if the breakdown was not computed. Populated
    # on the planning rank only: the split needs the per-shard Perf breakdown,
    # which is not carried in the broadcast plan.
    comms_critical_path_ms: Optional[float] = None
    comp_critical_path_ms: Optional[float] = None
    # Plan quality: peak and mean per-rank modeled perf, and their ratio
    # (max/mean; 1.0 == perfectly balanced). Derived from the per-shard Perf of
    # the chosen plan; None off the planning rank. perf_imbalance_ratio is the
    # headline balance metric for plan-quality dashboards.
    max_rank_perf: Optional[float] = None
    mean_rank_perf: Optional[float] = None
    perf_imbalance_ratio: Optional[float] = None
    # Structured failure taxonomy carried from PlannerError.error_type, so the
    # failure kind (INSUFFICIENT_STORAGE / STRICT_CONSTRAINTS / PARTITION / …)
    # survives for analytics instead of being flattened into the free-form
    # planner_failure_reason string. None on success (or when unavailable).
    planner_error_type: Optional[PlannerErrorType] = None
    # Non-fatal warnings even when plan succeeds
    validation_warnings: Tuple[str, ...] = ()
    # URL of the sharding plan persisted to Manifold (for sharing/debugging);
    # None if the plan was not uploaded
    sharding_plan_manifold_url: Optional[str] = None
    # Correlates this result with the ShardingPlanRequest.request_hash that
    # produced it (by content); "" if not set
    request_hash: str = ""
    # Correlates this result with the ShardingPlanRequest.request_id that
    # produced it (by instance); "" if not set. Use this to tie a result to a
    # specific request object; use request_hash to correlate by content.
    request_id: str = ""
    # Time spent in the planner's solver for this result (ms); None if unavailable
    solve_time_ms: Optional[float] = None
    # Per-table breakdown of the chosen sharding plan with per-shard storage/perf
    # detail (the "sharding option table"); empty if the planner did not surface
    # per-table detail. A serializable projection of the selected ShardingOptions
    # (see ShardingOptionDetail.from_sharding_option) that explains the aggregate
    # estimated_max_*_bytes at table/shard granularity.
    sharding_options: Tuple[ShardingOptionDetail, ...] = ()
    # Whether this result carries the authoritative plan breakdown/estimates.
    # On the collective path only the planning rank (rank 0) populates the
    # per-shard breakdown; other ranks return success=True with the broadcast
    # plan but empty sharding_options and zero estimates. This flag makes that
    # asymmetry explicit so an aggregator can filter to the trustworthy result
    # instead of reading corrupt estimates off a non-planning rank. Defaults to
    # True: the local path (pg=None) and dry-run always plan on the caller's rank.
    is_planning_rank: bool = True

    def __post_init__(self) -> None:
        if not self.sku:
            raise ValueError("sku must not be empty")
        if self.estimated_max_hbm_bytes < 0:
            raise ValueError(
                f"estimated_max_hbm_bytes must be non-negative, "
                f"got {self.estimated_max_hbm_bytes}"
            )
        if self.estimated_max_ddr_bytes < 0:
            raise ValueError(
                f"estimated_max_ddr_bytes must be non-negative, "
                f"got {self.estimated_max_ddr_bytes}"
            )
        if self.estimated_qps is not None and self.estimated_qps < 0:
            raise ValueError(
                f"estimated_qps must be non-negative, got {self.estimated_qps}"
            )
        if self.critical_path_ms is not None and self.critical_path_ms < 0:
            raise ValueError(
                f"critical_path_ms must be non-negative, got {self.critical_path_ms}"
            )
        if self.solve_time_ms is not None and self.solve_time_ms < 0:
            raise ValueError(
                f"solve_time_ms must be non-negative, got {self.solve_time_ms}"
            )
        if self.success and self.planner_failure_reason is not None:
            raise ValueError("planner_failure_reason must be None when success is True")
        if not self.success and self.planner_failure_reason is None:
            raise ValueError("planner_failure_reason is required when success is False")


@dataclass(frozen=True)
class PlanReportMetadata:
    """Observability provenance for plan reporting (Manifold/Scuba sinks).

    Carries the framework/model-known facts the reporter needs to build the stats
    sinks — data our layer cannot derive from the plan/topology/request. It is
    observability-only and does NOT affect the plan, so it is deliberately kept
    off ``PlannerConfig`` and excluded from ``request_hash``. Optional; absent ->
    the reporter falls back to console stats only. Framework-specific summary
    objects that the OSS layer cannot type (e.g. the feature-stats summary) are
    carried as pre-projected scalars (``feature_stats_summary_str``,
    ``resgen_config_json``) rather than as the objects themselves.

    One instance describes a single plan (one model), so model-specific fields
    such as ``proposer_types``, ``embedding_hash`` and the size fields vary across
    models by design — the caller populates them per request.
    """

    trainer: Optional[str] = None
    pipeline: Optional[str] = None
    total_model_param_size: Optional[int] = None
    total_sparse_param_size: Optional[int] = None
    embedding_hash: Optional[str] = None
    # Tuple (not List) so this frozen dataclass stays hashable: @dataclass(
    # frozen=True) auto-generates __hash__ over all fields, and a list field
    # would raise TypeError when an instance carrying proposer types is hashed.
    proposer_types: Optional[Tuple[str, ...]] = None
    num_parallel_worlds: Optional[int] = None
    # UVM/embedding stats source path, surfaced as the Scuba column of the same
    # name so downstream stats-attribution tooling sees it on this path too.
    embedding_stats_source: Optional[str] = None
    # str() projection of the framework's feature-stats summary. The OSS layer
    # cannot carry the framework-specific summary object, so the fb caller projects
    # it to a string; the reporter forwards it to the Scuba logger.
    feature_stats_summary_str: Optional[str] = None
    # JSON-encoded resgen config (``asdict`` of the tbe_input_multiplexer). Stored
    # as a string, not a dict, so this frozen dataclass stays hashable -- a dict
    # field would raise TypeError on hash, the same reason ``proposer_types`` is a
    # Tuple. The reporter decodes it before handing the dict to the Scuba logger.
    resgen_config_json: Optional[str] = None
    log_plan: bool = True
    # Optional override for the Manifold upload directory (relative to the
    # sharding_analysis bucket, e.g. "tree/sharding_plan/my_dry_run"). None ->
    # the reporter uses the default job-context path (or the local dry-run
    # fallback offline). Lets a dry-run pin a known location for later diffing.
    manifold_path: Optional[str] = None


@dataclass(frozen=True)
class TableArch:
    """Per-table sparse surface the planner consumes (the replay-minimal arch).

    Exactly the fields needed to rebuild a meta-device table and re-plan;
    excludes weights and any dense/non-shardable structure the planner never
    reads. Frozen + tuple-typed so ModelArch stays hashable.
    """

    name: str
    num_embeddings: int
    embedding_dim: int
    feature_names: Tuple[str, ...]
    pooling: Optional[str] = None
    data_type: Optional[str] = None
    # The sharder type that shards this table (e.g. EmbeddingBagCollectionSharder,
    # PooledEmbeddingArchSharder). Plan-affecting -- the sharder determines the
    # table's sharding types / kernels / storage -- so replay must place the table
    # under the same sharder. Defaulted for back-compat.
    sharder_type: Optional[str] = None


@dataclass(frozen=True)
class SharderArch:
    """Plan-affecting per-sharder config the planner reads off ``fused_params``.

    The sharder *type* alone is not enough to reproduce a plan: the sparse
    optimizer (and its scalar hyperparams) changes the storage multiplier
    (SGD 0x / Adam 2x / RowWiseAdagrad 1/dim), and unlike caching / prefetch /
    dtype it has no ``ParameterConstraints`` equivalent, so it must be captured
    here. Frozen + scalar-typed so ModelArch stays hashable. One record per
    distinct sharder type.
    """

    sharder_type: str
    optimizer: Optional[str] = None
    learning_rate: Optional[float] = None
    eps: Optional[float] = None
    weight_decay: Optional[float] = None
    weight_decay_mode: Optional[str] = None
    beta1: Optional[float] = None
    beta2: Optional[float] = None


@dataclass(frozen=True)
class ModelArch:
    """The model's sparse-architecture surface + sharder identities.

    The model axis of content-addressing (hashed to ``model_arch_hash``). Because
    the planner consumes only this surface (never model weights), persisting it is
    sufficient to reproduce the exact planner input for replay.
    """

    tables: Tuple[TableArch, ...]
    sharder_types: Tuple[str, ...]
    # Per-distinct-sharder plan-affecting config (optimizer + hyperparams). Kept
    # alongside sharder_types (a name-only summary) so replay/dedup discriminate by
    # optimizer. Defaulted for back-compat with existing callers/blobs.
    sharders: Tuple[SharderArch, ...] = ()


# Marker prefix on session warnings that record an external-dependency failure
# (see PlannerSessionContext.record_external_failure). Kept as a constant so
# consumers can separate "a dependency was down" from the ordinary planning
# diagnostics that share the warnings list.
_EXTERNAL_FAILURE_PREFIX = "external_failure"


@dataclass
class PlannerSessionContext:
    """Mutable context accumulating state during a planner session.

    Links the ShardingPlanRequest being planned and the per-SKU
    ShardingPlanResult(s) it produces, plus session-only scratch state
    (caches, timing, metadata). Fields that already live on the request or
    its results are intentionally not duplicated here — read them through
    ``request``/``results`` (e.g. ``request.request_id``, ``request.model``,
    ``results[sku].validation_warnings``). Unlike the frozen request/result
    types, this dataclass is mutable to allow incremental updates during
    execution.
    """

    # The request this session is planning for (required). Populated once by the
    # planner API when it constructs the context, before planning begins: it is
    # the input being planned and the source of truth for model, sharders,
    # request_id/request_hash, constraints, launcher_hardware, etc. — read those
    # through `request` rather than duplicating them on the context.
    request: ShardingPlanRequest
    # Per-SKU results produced this session, keyed by SKU (required; the planner
    # API passes an empty dict at session start). Populated incrementally: one
    # entry is added as each ShardingPlanResult is produced while iterating the
    # request's SKUs. Each result carries its sharding plan, memory estimates,
    # validation_warnings, manifold url, and request_id/request_hash back-reference.
    results: Dict[str, ShardingPlanResult]
    # Unique session identifier; defaults to a UUID4
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Topology modeled per SKU, keyed by (sku, world_size, local_world_size) — the
    # dims that make a topology reusable. Populated by the executor as it builds
    # each SKU's topology.
    topology_cache: Dict[Tuple[str, int, int], Topology] = field(default_factory=dict)
    # Wall-clock timing (milliseconds) for each planning phase. Populated by the
    # executor with per-SKU-qualified keys ("topology_build:<sku>",
    # "storage_reservation:<sku>", "planner_construction:<sku>",
    # "plan_call:<sku>") plus session-level keys the caller/API add
    # ("resolve_sku_list", "total_planner_time"). Per-SKU keys keep a multi-SKU
    # dry-run sweep comparable. "plan_call" is the whole planner.plan() block
    # (reserve+enumerate+propose+solve+stats); the intra-planner split is a
    # follow-up. Observability only (excluded from request_hash).
    timing: Dict[str, float] = field(default_factory=dict)
    # StorageReservation resolved and used per SKU. Populated by the executor.
    storage_reservations_used: Dict[str, StorageReservation] = field(
        default_factory=dict
    )
    # Effective HardwareConfig applied per SKU. Populated by the provider's
    # build_topology (OSS: the request-caps default; fb: the HUM-resolved config).
    hw_overrides_applied: Dict[str, HardwareConfig] = field(default_factory=dict)
    # Plans retrieved from cache, keyed by request fingerprint (per request+SKU).
    # Scaffolding: the current flow has no plan-level cache (the executor always
    # builds and runs the planner), so this stays empty until a request_hash-keyed
    # plan cache exists. Paired with ``cache_hit``.
    cached_plans: Dict[str, ShardingPlan] = field(default_factory=dict)
    # Caller-provided session metadata (e.g. training_framework, model_type,
    # entitlement). Populated by the caller/adapter at context construction.
    client_metadata: Dict[str, str] = field(default_factory=dict)
    # Framework-specific Stats sinks the adapter contributes (e.g. MVAI's
    # MVAISharderStats), appended to the reporter's sink list so per-framework
    # telemetry runs inside the planner with the real StorageReservation in hand.
    # Populated by the adapter at context construction; observability only.
    extra_stats: List[Stats] = field(default_factory=list)
    # Whether each SKU's result came from cache — per SKU (SKU -> hit). Set by the
    # planner when it consults its plan cache; left unset when that path did not
    # run, so "did not attempt" stays distinct from a miss. Note this tracks the
    # planner's own cache, not the request-keyed ``cached_plans`` scaffolding below,
    # which is still unused.
    cache_hit: Dict[str, bool] = field(default_factory=dict)
    # Source of resolved hardware-capability data per SKU (SKU -> source label).
    # Populated by the provider's build_topology: OSS records "request_caps"; fb
    # records "hardware_registry" (dry-run, static HUM registry) or
    # "live_detection" (production MAST/Serf). Kept a free-form string so it isn't
    # restricted to a fixed set of mechanisms (finer attribution is a follow-up).
    hw_source: Dict[str, str] = field(default_factory=dict)
    # Resolved perf-estimator selection per SKU (SKU -> capability name), captured
    # by the fb provider. With hardware-based compute estimation on, the estimator
    # is chosen from the capability *live-detected* on the plan host (SERF), which
    # can differ from the recorded SKU; persisting the resolved capability makes
    # the estimator selection recoverable for faithful replay. With it off, the
    # OSS/basic estimator runs (a pure function of the captured topology) and this
    # records the sentinel "OSS_DEFAULT" so the estimator used is always explicit
    # rather than a blank that reads as missing data.
    resolved_hw_config: Dict[str, str] = field(default_factory=dict)
    # Full enumerated search space per SKU (SKU -> the enumerator's candidate
    # ShardingOptions projected to ShardingOptionDetail), captured only when the
    # request sets capture_search_space. Empty otherwise -- it is large and
    # deterministically re-derivable from request_spec + model_arch, so it is
    # opt-in observability, not part of the default capture.
    search_space: Dict[str, Tuple[ShardingOptionDetail, ...]] = field(
        default_factory=dict
    )
    # Manifold URLs of the per-SKU search-space blobs uploaded when
    # capture_search_space is set (SKU -> url); surfaced as search_space_url on the
    # planner_runs Scuba row. Empty when capture is off.
    search_space_urls: Dict[str, str] = field(default_factory=dict)
    # Planner-input context hash per SKU (SKU -> hash as str), recorded by the
    # Manifold sink that computes it. This is the key the Manifold plan cache is
    # addressed by ({job_name}-planner_input_context_hash_{hash}/...), so persisting
    # it is what lets a later run find a reusable plan. Distinct from
    # request_hash: it is computed post reserve()+enumerate() and covers the
    # resolved topology + enumerated search space, not just the request params.
    # Empty when the sink could not compute it (missing enumerator/reservation).
    input_context_hash: Dict[str, str] = field(default_factory=dict)
    # External trace / job identifier (the MAST job name) this planning session
    # corresponds to. Links the request/session to the launching job for
    # cross-system correlation. Populated by the caller/adapter (None off-MAST,
    # e.g. an offline dry-run).
    external_trace_id: Optional[str] = None
    # Observability provenance for plan reporting (Manifold/Scuba); observability
    # only, not plan-affecting (excluded from request_hash). None -> console-only.
    report_metadata: Optional[PlanReportMetadata] = None
    # Stats sinks the planner logs to, built by the orchestrator's PlanReporter
    # from report_metadata and forwarded to the planner. None -> planner default.
    stats: Optional[List[Stats]] = None
    # Session-level, non-fatal diagnostics accumulated while planning this request
    # (e.g. a candidate SKU dropped from a dry-run sweep because it has no
    # TrainingHardware mapping). These are request/session-scoped facts with no
    # single result to attach to, so they live here rather than on a per-SKU
    # result; observability only (not plan-affecting, excluded from request_hash).
    # Surfaced by the caller/CLI (e.g. printed in the dry-run report).
    warnings: List[str] = field(default_factory=list)
    # Whether the observability/reproduction persistence layer is enabled for this
    # session. Resolved ONCE from the gating JustKnob by the entrypoint and shared
    # by every sink, so a flaky JK load can't enable some sinks and disable others
    # within one run. None until resolved; sinks treat None as disabled.
    persistence_enabled: Optional[bool] = None
    # The model's sparse-arch surface (tables + sharder identities), captured once
    # by the executor — the model axis of reproduction, hashed to model_arch_hash
    # by consumers. None until captured; observability/reproduction only (not
    # plan-affecting, excluded from request_hash).
    model_arch: Optional[ModelArch] = None
    # URLs of persisted reproduction artifacts, keyed by kind (e.g. "request_spec",
    # "model_arch"), populated by the persistence layer when it uploads a blob.
    # Empty when persistence is disabled or upload failed; observability only, so
    # the caller/CLI can surface where the run's artifacts live.
    content_urls: Dict[str, str] = field(default_factory=dict)
    # Plan-persistence failures recorded this session, keyed by operation (e.g.
    # "plan_upload:<sku>", "planner_debug:<key>") -> "<ExcType>: <message>".
    # Typed counterpart to the free-text `warnings` entries the same failures also
    # produce: a detector can key off the presence of an entry here instead of
    # substring-matching a warning string. Observability only.
    plan_persist_failures: Dict[str, str] = field(default_factory=dict)

    def record_plan_persist_failure(self, operation: str, exc: BaseException) -> None:
        """Note that persisting the sharding plan (or its debug bundle) failed.

        These uploads are best-effort, so their call sites swallow the exception
        and the run continues without the artifact. That makes an outage look
        exactly like "there was nothing to upload". This records the failure both
        as a session warning (via ``record_external_failure``, so anything already
        reading ``warnings`` keeps working) and as typed state, which is what the
        planner_runs row turns into a clean ``plan_persist_failed`` boolean.

        Observability only, and itself best-effort: never raises, so a failure to
        record a failure cannot escalate into a planning failure.
        """
        # Two independent guards, typed entry first. Independent so neither signal can
        # suppress the other; typed first because the alertable ``plan_persist_failed``
        # column is derived from ``plan_persist_failures``, so it must survive even if
        # ``record_external_failure`` raises (otherwise the flag would stay 0 despite a
        # real failure). Each uses ``except BaseException`` because ``exc`` is a
        # ``BaseException`` (e.g. a ``__str__`` that raises a non-``Exception``) and
        # recording a failure must never escalate into a planning failure.
        try:
            self.plan_persist_failures[operation] = f"{type(exc).__name__}: {exc}"
        except BaseException:  # noqa: B036 -- best-effort: must never propagate
            pass
        try:
            self.record_external_failure("manifold", operation, exc)
        except BaseException:  # noqa: B036 -- best-effort: must never propagate
            pass

    def record_external_failure(
        self, system: str, operation: str, exc: BaseException
    ) -> None:
        """Note that a best-effort call to an external system failed.

        Blob upload and run persistence must never fail a plan, so those call
        sites swallow their exceptions. Swallowing silently makes an outage
        indistinguishable from "there was nothing to do" -- the artifact URL is
        simply absent either way. Recording it here puts the failure on the
        session warnings, where the reporter surfaces it, so a dependency being
        down is a queryable fact rather than a log line.

        Observability only, and itself best-effort: never raises, so a failure to
        record a failure cannot escalate into a planning failure.
        """
        try:
            self.warnings.append(
                f"{_EXTERNAL_FAILURE_PREFIX} {system}:{operation}: "
                f"{type(exc).__name__}: {exc}"
            )
        except Exception:
            pass


# ---- Types Utils ---- #
def hash_sha256_to_int(hashable_list: List[Any]) -> int:
    """
    Hashes the given data using SHA256 and returns the hash as an integer
    """
    serialized_list = str(hashable_list).encode("utf-8")
    hash_object = hashlib.sha256(serialized_list)
    hash_digest = hash_object.hexdigest()
    return int(hash_digest, 16)


def hash_sha256_str(hashable_list: List[Any]) -> str:
    """
    Hashes the given data using SHA256 and returns the hash as an string
    """
    serialized_list = str(hashable_list).encode("utf-8")
    hash_object = hashlib.sha256(serialized_list)
    hash_digest = hash_object.hexdigest()
    return hash_digest


# Sharding types priced off ``Topology.intra_group_size``. ROW_WISE reads it only
# through the PGO-gated SM-pressure term, inert today; listed because that gate is
# not visible from here.
_INTRA_GROUP_SIZE_SENSITIVE_SHARDING_TYPES: Tuple[str, ...] = (
    ShardingType.TABLE_ROW_WISE.value,
    ShardingType.GRID_SHARD.value,
    ShardingType.ROW_WISE.value,
)


def _intra_group_size_affects_plan(search_space: List["ShardingOption"]) -> bool:
    """Whether any candidate in ``search_space`` is priced off ``intra_group_size``."""
    return any(
        so.sharding_type in _INTRA_GROUP_SIZE_SENSITIVE_SHARDING_TYPES
        for so in search_space
    )


def _topology_hash_components(
    topology: Topology,
    round_unit: int = HUNDRED_GB,
    intra_group_size_affects_plan: bool = True,
) -> List[Any]:
    """Extract hash-stable components from a Topology with storage rounding.

    Device memory (HBM/DDR/SSD) is rounded to the nearest ``round_unit``
    (default 100 GB) so that minor driver/OS differences across machines
    do not change the hash.  Every other field is included verbatim.

    ``intra_group_size`` is the exception: it carries ``pod_size``, which MAST
    resolves per placement on an NVL72 SKU, so hashing it makes the key vary run
    to run. With ``intra_group_size_affects_plan`` False it is canonicalised to
    the ``pod_size == 1`` value, which is ``local_world_size``.

    This helper is the *single* place where topology normalisation happens.
    Both ``hash_planner_context_inputs`` and ``hash_planner_context_inputs_str``
    must use it for every Topology they include in the hash (raw topology,
    ``_last_reserved_topology``, etc.).
    """
    rounded_devices = []
    for device in topology.devices:
        rounded_devices.append(
            (
                device.rank,
                round_to_nearest(device.storage.hbm, round_unit),
                round_to_nearest(device.storage.ddr, round_unit),
                round_to_nearest(device.storage.ssd, round_unit),
            )
        )
    return [
        topology.world_size,
        topology.compute_device,
        rounded_devices,
        topology.local_world_size,
        # Repeats local_world_size when False: that is the canonical pod_size == 1
        # value, so such topologies keep their existing digest.
        (
            topology.intra_group_size
            if intra_group_size_affects_plan
            else topology.local_world_size
        ),
        topology.hbm_mem_bw,
        topology.ddr_mem_bw,
        topology.ssd_mem_bw,
        topology.hbm_to_ddr_mem_bw,
        topology.comms_bandwidths.intra_host_bw,
        topology.comms_bandwidths.inter_host_bw,
        topology.bwd_compute_multiplier,
        topology.weighted_feature_bwd_compute_multiplier,
        topology.uneven_sharding_perf_multiplier,
    ]


def _shard_hash_components(shard: "Shard") -> tuple:
    """Extract hash-stable components from a Shard.

    Uses explicit field extraction rather than ``__repr__()`` so the hash
    is not affected by new fields added to ``Shard`` or by
    machine-specific values leaking through ``Storage``/``Perf`` reprs.
    """
    return (
        tuple(shard.size),
        tuple(shard.offset),
        shard.rank,
        (
            (shard.storage.hbm, shard.storage.ddr, shard.storage.ssd)
            if shard.storage
            else None
        ),
    )


def _build_hashable_list(
    topology: Topology,
    batch_size: int,
    enumerator: Enumerator,
    storage_reservation: StorageReservation,
    constraints: Optional[Dict[str, ParameterConstraints]],
    canonicalize_intra_group_size: bool = False,
    key_value_l1_booking: KeyValueL1Booking = KeyValueL1Booking.PER_SHARD,
) -> List[Any]:
    """Build the canonical hashable list for planner context inputs.

    Shared by both ``hash_planner_context_inputs`` (int hash) and
    ``hash_planner_context_inputs_str`` (str hash) so the two can never
    drift apart.
    """
    # Unhashable inputs raise PlannerContextFingerprintError, never an assert: every
    # caller (the plan loader, the planner's stats fingerprint, the stats sinks)
    # treats that error as "no fingerprint" and carries on.
    search_space = getattr(enumerator, "last_stored_search_space", None)
    if search_space is None:
        raise PlannerContextFingerprintError(
            "Unable to hash planner context without an enumerator that has a "
            "precomputed search space"
        )
    reserved_topology = storage_reservation.last_reserved_topology
    if reserved_topology is None:
        raise PlannerContextFingerprintError(
            "Unable to hash planner context without a storage reservation that has "
            "a precomputed topology"
        )

    storage_reservation_policy = type(storage_reservation).__name__
    cache_params_memo = _CacheParamsFingerprintMemo()

    # Hash topology components with storage rounding applied uniformly.
    # Previously _last_reserved_topology was included as a raw Topology
    # object, whose __repr__ embedded unrounded device DDR values that
    # vary across machines — causing cache misses on MAST job restarts.
    #
    # Both topologies describe one job, so they share the intra_group_size
    # decision. Ungated, the field is always hashed -- canonicalising is opt-in
    # so the fb planner can ramp it rather than re-keying the fleet on landing.
    intra_group_size_affects_plan = not canonicalize_intra_group_size or (
        _intra_group_size_affects_plan(search_space)
    )
    hashed_topology = hash_sha256_to_int(
        _topology_hash_components(
            topology, intra_group_size_affects_plan=intra_group_size_affects_plan
        )
    )
    hashed_reserved_topology = hash_sha256_to_int(
        _topology_hash_components(
            reserved_topology,
            intra_group_size_affects_plan=intra_group_size_affects_plan,
        )
    )

    hashable_list: List[Any] = [
        hashed_topology,
        batch_size,
        [
            [
                shard_option.fqn,
                shard_option.sharding_type,
                shard_option.compute_kernel,
                tuple(_shard_hash_components(shard) for shard in shard_option.shards),
                cache_params_memo.get(shard_option.cache_params),
            ]
            for shard_option in search_space
        ],
        storage_reservation_policy,
        hashed_reserved_topology,
        (
            tuple(
                (
                    k,
                    v._persistent_hash(cache_params_memo),
                )
                for k, v in sorted(constraints.items())
            )
            if constraints
            else None
        ),
    ]
    reservation_extension = storage_reservation.request_hash_extension()
    if reservation_extension is not None:
        hashable_list.append(reservation_extension)
    # The booking decides which plans are valid. PER_SHARD adds nothing, so the
    # keys of plans stored before the option existed stay the same.
    if key_value_l1_booking != KeyValueL1Booking.PER_SHARD:
        hashable_list.append(key_value_l1_booking.value)
    return hashable_list


class PlannerContextFingerprintError(RuntimeError):
    pass


def hash_planner_context_inputs(
    topology: Topology,
    batch_size: int,
    enumerator: Enumerator,
    storage_reservation: StorageReservation,
    constraints: Optional[Dict[str, ParameterConstraints]],
    canonicalize_intra_group_size: bool = False,
    hash_function: Callable[[List[Any]], int] = hash_sha256_to_int,
    key_value_l1_booking: KeyValueL1Booking = KeyValueL1Booking.PER_SHARD,
) -> int:
    hashable_list = _build_hashable_list(
        topology,
        batch_size,
        enumerator,
        storage_reservation,
        constraints,
        canonicalize_intra_group_size,
        key_value_l1_booking,
    )
    return hash_function(hashable_list)


def hash_planner_context_inputs_str(
    topology: Topology,
    batch_size: int,
    enumerator: Enumerator,
    storage_reservation: StorageReservation,
    constraints: Optional[Dict[str, ParameterConstraints]],
    canonicalize_intra_group_size: bool = False,
    hash_function: Callable[[List[Any]], str] = hash_sha256_str,
    key_value_l1_booking: KeyValueL1Booking = KeyValueL1Booking.PER_SHARD,
) -> str:
    hashable_list = _build_hashable_list(
        topology,
        batch_size,
        enumerator,
        storage_reservation,
        constraints,
        canonicalize_intra_group_size,
        key_value_l1_booking,
    )
    return hash_function(hashable_list)


def round_to_nearest(x: int, unit: int) -> int:
    """Round to nearest unit (e.g., 100GB)."""
    return round(x / unit) * unit
