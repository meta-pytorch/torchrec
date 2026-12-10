#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import hashlib
import logging
import math
import sys
from typing import cast, Dict, List, Optional, Sequence, Set, Tuple, Type

import torch
import torchrec.optim as trec_optim
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.logging_handlers import EventLoggingHandler, TorchrecComponent
from torchrec.distributed.planner.constants import (
    BIGINT_DTYPE,
    DEFAULT_PERF_ESTIMATOR,
    KV_CACHING_RATIO,
    NUM_POOLINGS,
    UVM_CACHING_RATIO,
)
from torchrec.distributed.planner.estimator.estimator import (
    EmbeddingPerfEstimatorFactory,
)
from torchrec.distributed.planner.types import (
    ParameterConstraints,
    Perf,
    Shard,
    SharderData,
    SharderDataMap,
    ShardEstimator,
    ShardingOption,
    Storage,
    Topology,
)
from torchrec.distributed.planner.utils import prod
from torchrec.distributed.types import (
    CacheStatistics,
    compute_storage_usage,
    KeyValueParams,
    PipelineType,
    ShardingType,
    StorageUsageType,
)
from torchrec.modules.embedding_configs import DATA_TYPE_NUM_BITS, DataType

try:
    # This is a safety measure against torch package issues for when
    # Torchrec is included in the inference side model code. We should
    # remove this once we are sure all model side packages have the required
    # dependencies
    from torchrec.distributed.logger import _torchrec_method_logger
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.planner.shard_estimators.import_failure._torchrec_method_logger"
    )

    def _torchrec_method_logger(*args, **kwargs):
        """A no-op decorator that accepts any arguments."""

        def decorator(func):
            return func

        return decorator


logger: logging.Logger = logging.getLogger(__name__)


class EmbeddingPerfEstimator(ShardEstimator):
    """
    Embedding Wall Time Perf Estimator. This estimator estimates the wall time
    of a given sharding option by delegating to EmbeddingPerfEstimatorFactory.

    Args:
        topology (Topology): device topology.
        constraints (Optional[Dict[str, ParameterConstraints]]): parameter constraints.
        is_inference (bool): whether or not the estimator is used for inference.
        split_triton_uvm_lookup_bw (bool): price Triton UVM embedding-row reads
            separately (see HardwarePerfConfig.split_triton_uvm_lookup_bw).
    """

    @_torchrec_method_logger()
    def __init__(
        self,
        topology: Topology,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        is_inference: bool = False,
        split_triton_uvm_lookup_bw: bool = False,
    ) -> None:
        self._topology = topology
        self._constraints = constraints
        self._is_inference = is_inference
        self._estimator = EmbeddingPerfEstimatorFactory.create(
            DEFAULT_PERF_ESTIMATOR,
            topology=topology,
            constraints=constraints,
            is_inference=is_inference,
            split_triton_uvm_lookup_bw=split_triton_uvm_lookup_bw,
        )

    @property
    def split_triton_uvm_lookup_bw(self) -> bool:
        return self._estimator.config.split_triton_uvm_lookup_bw

    @EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)
    def estimate(
        self,
        sharding_options: List[ShardingOption],
        sharder_data_map: SharderDataMap,
    ) -> None:
        """
        Estimates the wall time of a given sharding option.

        Args:
            sharding_options (List[ShardingOption]): list of sharding options.
            sharder_data_map (SharderDataMap): sharder data map.
        """
        self._estimator.estimate(
            sharding_options,
            sharder_data_map=sharder_data_map,
        )
        for sharding_option in sharding_options:
            for shard in sharding_option.shards:
                if shard.perf is not None:
                    _validate_perf(
                        shard.perf,
                        sharding_option.name,
                        sharding_option.sharding_type,
                    )


class EmbeddingStorageEstimator(ShardEstimator):
    """
    Embedding Storage Usage Estimator

    Args:
        topology (Topology): device topology.
        constraints (Optional[Dict[str, ParameterConstraints]]): parameter constraints.
        pipeline_type (PipelineType): The type of pipeline, if any. Will determine the
            input replication factor during memory estimation.
        run_embedding_at_peak_memory (bool): If the embedding fwd/bwd will be execute when HBM
            usage is at peak. When set to TRUE, any temporary memory allocation during
            embedding forward/backward, as long as output sizes before output_dist will
            be counted towards HBM storage cost. Otherwise they won't since they'll be
            "hidden" by the real memory peak.

            Only take effect if pipeline_type is set for backward compatibility (not affecting
            models using old pipeline-agnostic formula)

            Default to false because this is typically false for RecSys since memory
            peak happens at the end of dense forwrad / beginning of dense backward instead.
        is_inference (bool): If the model is inference model. Default to False.
    """

    @_torchrec_method_logger()
    def __init__(
        self,
        topology: Topology,
        constraints: Optional[Dict[str, ParameterConstraints]] = None,
        pipeline_type: PipelineType = PipelineType.NONE,
        run_embedding_at_peak_memory: bool = False,
        is_inference: bool = False,
    ) -> None:
        self._topology = topology
        self._constraints = constraints
        self._pipeline_type = pipeline_type
        self._run_embedding_at_peak_memory = run_embedding_at_peak_memory
        self._is_inference = is_inference

    @EventLoggingHandler.event_logger(TorchrecComponent.PLANNER)
    def estimate(
        self,
        sharding_options: List[ShardingOption],
        sharder_data_map: SharderDataMap,
    ) -> None:
        """
        Estimate the storage cost of each sharding option.

        Args:
            sharding_options (List[ShardingOption]): list of sharding options.
            sharder_data_map (SharderDataMap): sharder data map.
        """
        tables_warned_missing_quantized_dtype: Set[str] = set()
        for sharding_option in sharding_options:
            sharder_key = sharding_option.module_type_key

            sharder_data = sharder_data_map[sharder_key]

            caching_ratio = sharding_option.cache_load_factor
            # TODO: remove after deprecating fused_params in sharder
            if caching_ratio is None:
                caching_ratio = sharder_data.fused_params.get("cache_load_factor")
            constraints: Optional[ParameterConstraints] = (
                self._constraints.get(sharding_option.name, None)
                if self._constraints
                else None
            )
            num_poolings = get_num_poolings(self._constraints, sharding_option)
            assert len(num_poolings) == sharding_option.num_inputs
            batch_sizes = (
                constraints.batch_sizes
                if constraints and constraints.batch_sizes
                else [sharding_option.batch_size] * sharding_option.num_inputs
            )

            # Source key_value_params from the option first (like
            # cache_load_factor above): a planner-injected KEY_VALUE option may
            # carry its own SSD params, and the estimate must reflect them so the
            # costed HBM cache matches the emitted plan. Fall back to the
            # constraint, which the enumerator copies onto the option, so the
            # canonical path reads the same value either way.
            key_value_params: Optional[KeyValueParams] = None
            if sharding_option.key_value_params is not None:
                key_value_params = sharding_option.key_value_params
            elif constraints is not None:
                key_value_params = constraints.key_value_params
            kv_cache_load_factor: float = sharder_data.fused_params.get(
                "cache_load_factor", KV_CACHING_RATIO
            )
            use_virtual_table: bool = (
                constraints.use_virtual_table if constraints else False
            )

            # hardcoded as 8 bytes
            # input indices can be of int32, but in TBE they get converted to int64 anyway
            input_data_type_size = BIGINT_DTYPE

            output_data_type_size: float = (
                DATA_TYPE_NUM_BITS[sharding_option.output_dtype] / 8
                if sharding_option.output_dtype
                else sharding_option.tensor.element_size()
            )

            mpp_conf = (
                sharding_option.cache_params.multipass_prefetch_config
                if sharding_option.cache_params
                else None
            )
            # TODO: remove after deprecating fused_params in sharder
            if mpp_conf is None:
                mpp_conf = sharder_data.fused_params.get("multipass_prefetch_config")

            # Read off the same `fused_params` the kernel will be built with, so
            # the plan cannot disagree with where the weights actually land.
            weight_init_on_cpu: bool = bool(
                sharder_data.fused_params.get("weight_init_on_cpu", False)
            )
            # A QUANT_UVM option carries the dtype the enumerator validated, so the
            # price follows the option even when this estimator was built without the
            # enumerator's constraints.
            quantized_weight_dtype: Optional[DataType] = (
                sharding_option.quantized_weight_dtype
                if sharding_option.quantized_weight_dtype is not None
                else (constraints.quantized_weight_dtype if constraints else None)
            )
            if (
                weight_init_on_cpu
                and quantized_weight_dtype is None
                and sharding_option.name not in tables_warned_missing_quantized_dtype
            ):
                tables_warned_missing_quantized_dtype.add(sharding_option.name)
                logger.warning(
                    "[TorchRec Planner] weight_init_on_cpu is set for table %s but "
                    "ParameterConstraints.quantized_weight_dtype is not, so its "
                    "full-precision weights stay charged to HBM. Set it to the dtype "
                    "the weights are quantized to before reaching the device.",
                    sharding_option.name,
                )
            try:
                shard_storages, cache_weight_sizes, key_value_l1_sizes = (
                    _calculate_shard_storages_and_cache_sizes(
                        sharder_data=sharder_data,
                        sharding_type=sharding_option.sharding_type,
                        tensor=sharding_option.tensor,
                        compute_device=self._topology.compute_device,
                        compute_kernel=sharding_option.compute_kernel,
                        shard_sizes=[shard.size for shard in sharding_option.shards],
                        batch_sizes=batch_sizes,
                        world_size=self._topology.world_size,
                        local_world_size=self._topology.intra_group_size,
                        input_lengths=sharding_option.input_lengths,
                        num_poolings=num_poolings,
                        caching_ratio=(
                            caching_ratio if caching_ratio else UVM_CACHING_RATIO
                        ),
                        is_pooled=sharding_option.is_pooled,
                        input_data_type_size=input_data_type_size,
                        output_data_type_size=output_data_type_size,
                        pipeline_type=self._pipeline_type,
                        count_ephemeral_storage_cost=self._run_embedding_at_peak_memory,
                        is_inference=self._is_inference,
                        multipass_prefetch_max_pass=(
                            mpp_conf.num_passes if mpp_conf else None
                        ),
                        key_value_params=key_value_params,
                        kv_cache_load_factor=kv_cache_load_factor,
                        use_virtual_table=use_virtual_table,
                        weight_init_on_cpu=weight_init_on_cpu,
                        quantized_weight_dtype=quantized_weight_dtype,
                    )
                )
            except ZeroDivisionError as e:
                raise ValueError(
                    f"Failed to calculate sharding plan: {str(e)} "
                    f"Context: table_name='{sharding_option.name}', "
                    f"module_path='{sharding_option.path}', "
                    f"tensor.shape={sharding_option.tensor.shape}, "
                    f"sharding_type='{sharding_option.sharding_type}', "
                    f"compute_kernel='{sharding_option.compute_kernel}'"
                ) from e
            for shard, storage, cache_weight_size, key_value_l1_size in zip(
                sharding_option.shards,
                shard_storages,
                cache_weight_sizes,
                key_value_l1_sizes,
            ):
                shard.storage = storage
                shard.cache_weight_bytes = cache_weight_size
                shard.key_value_l1_bytes = key_value_l1_size


def calculate_pipeline_io_cost(
    input_size: int,
    output_size: int,
    prefetch_size: int,
    pipeline_type: PipelineType,
    multipass_prefetch_max_pass: Optional[int],
    count_ephemeral_storage_cost: bool = False,
    is_inference: bool = False,
) -> int:
    # These magical number comes from heuristical analysis of memory snapshot during
    # pipelining, and are subject to the actual implementation.
    #
    # Now it's static to make memory estimation more sane for UVM offloading,
    # we need to make this estimation more blackbox-based.
    if is_inference:
        return 0

    # Output size is considered ephemeral storage cost since they are temporarily
    # only during all2all and won't last long (e.g. from fwd to bwd)
    output_contribition_to_peak_memory = (
        output_size if count_ephemeral_storage_cost else 0
    )

    if pipeline_type == PipelineType.TRAIN_SPARSE_DIST:
        pipelining_hbm_input_factor = 2
        return (
            pipelining_hbm_input_factor * input_size
            + output_contribition_to_peak_memory
        )
    if pipeline_type == PipelineType.TRAIN_PREFETCH_SPARSE_DIST:
        multipass_prefetch_max_pass = multipass_prefetch_max_pass or 1
        pipelining_hbm_input_factor = 3
        prefetch_bursty_hbm_input_factor = 1 + 6 / multipass_prefetch_max_pass
        return (
            pipelining_hbm_input_factor * input_size
            + int(prefetch_bursty_hbm_input_factor * prefetch_size)
            + output_contribition_to_peak_memory
        )

    # Catch all case, for backward compatibility
    return input_size + output_size


def calculate_shard_storages(
    sharder_data: SharderData,
    sharding_type: str,
    tensor: torch.Tensor,
    compute_device: str,
    compute_kernel: str,
    shard_sizes: List[List[int]],
    batch_sizes: List[int],
    world_size: int,
    local_world_size: int,
    input_lengths: List[float],
    num_poolings: List[float],
    caching_ratio: float,
    is_pooled: bool,
    input_data_type_size: float,
    output_data_type_size: float,
    pipeline_type: PipelineType = PipelineType.NONE,
    count_ephemeral_storage_cost: bool = False,
    is_inference: bool = False,
    multipass_prefetch_max_pass: Optional[int] = None,
    key_value_params: Optional[KeyValueParams] = None,
    kv_cache_load_factor: float = KV_CACHING_RATIO,
    use_virtual_table: bool = False,
    weight_init_on_cpu: bool = False,
    quantized_weight_dtype: Optional[DataType] = None,
) -> List[Storage]:
    """
    Calculates estimated storage sizes for each sharded tensor using SharderData.

    Like calculate_shard_storages but takes a SharderData snapshot instead of a live
    ModuleSharder, enabling picklability.
    """
    storages, _, _ = _calculate_shard_storages_and_cache_sizes(
        sharder_data=sharder_data,
        sharding_type=sharding_type,
        tensor=tensor,
        compute_device=compute_device,
        compute_kernel=compute_kernel,
        shard_sizes=shard_sizes,
        batch_sizes=batch_sizes,
        world_size=world_size,
        local_world_size=local_world_size,
        input_lengths=input_lengths,
        num_poolings=num_poolings,
        caching_ratio=caching_ratio,
        is_pooled=is_pooled,
        input_data_type_size=input_data_type_size,
        output_data_type_size=output_data_type_size,
        pipeline_type=pipeline_type,
        count_ephemeral_storage_cost=count_ephemeral_storage_cost,
        is_inference=is_inference,
        multipass_prefetch_max_pass=multipass_prefetch_max_pass,
        key_value_params=key_value_params,
        kv_cache_load_factor=kv_cache_load_factor,
        use_virtual_table=use_virtual_table,
        weight_init_on_cpu=weight_init_on_cpu,
        quantized_weight_dtype=quantized_weight_dtype,
    )
    return storages


def _calculate_key_value_l1_cache_sizes(
    tensor: torch.Tensor,
    num_shards: int,
    key_value_params: Optional[KeyValueParams],
    kv_cache_load_factor: float,
) -> List[int]:
    """
    HBM bytes booked for each shard of a key-value (or virtual) table's L1 cache.

    Every shard is booked the same amount,
    ``min(max_l1_cache_size * 2**20, ceil(rows * kv_cache_load_factor * element_size * dim))``,
    where rows and dim are the WHOLE table's (``tensor.shape``), not the shard's.
    An unset ``key_value_params`` or ``max_l1_cache_size`` books 0.
    """
    max_l1_cache_bytes = (
        ((key_value_params.max_l1_cache_size or 0) if key_value_params else 0)
        * 1024
        * 1024
    )
    return [
        min(
            max_l1_cache_bytes,
            math.ceil(
                tensor.shape[0]
                * kv_cache_load_factor
                * tensor.element_size()
                * tensor.shape[1]
            ),
        )
        for _ in range(num_shards)
    ]


def _calculate_shard_storages_and_cache_sizes(
    sharder_data: SharderData,
    sharding_type: str,
    tensor: torch.Tensor,
    compute_device: str,
    compute_kernel: str,
    shard_sizes: List[List[int]],
    batch_sizes: List[int],
    world_size: int,
    local_world_size: int,
    input_lengths: List[float],
    num_poolings: List[float],
    caching_ratio: float,
    is_pooled: bool,
    input_data_type_size: float,
    output_data_type_size: float,
    pipeline_type: PipelineType = PipelineType.NONE,
    count_ephemeral_storage_cost: bool = False,
    is_inference: bool = False,
    multipass_prefetch_max_pass: Optional[int] = None,
    key_value_params: Optional[KeyValueParams] = None,
    kv_cache_load_factor: float = KV_CACHING_RATIO,
    use_virtual_table: bool = False,
    weight_init_on_cpu: bool = False,
    quantized_weight_dtype: Optional[DataType] = None,
) -> Tuple[List[Storage], List[int], List[int]]:
    """
    Per shard: its storage, its UVM-caching cache bytes, and the part of its HBM
    booked for a key-value (or virtual) table's L1 cache (0 for other kernels).
    """
    input_sizes, output_sizes = _calculate_shard_io_sizes(
        sharding_type=sharding_type,
        batch_sizes=batch_sizes,
        world_size=world_size,
        local_world_size=local_world_size,
        input_lengths=input_lengths,
        emb_dim=tensor.shape[1],
        shard_sizes=shard_sizes,
        input_data_type_size=input_data_type_size,
        output_data_type_size=output_data_type_size,
        num_poolings=num_poolings,
        is_pooled=is_pooled,
    )

    tensor_storage = compute_storage_usage(
        tensor, compute_device, compute_kernel, sharder_data.storage_usage_type
    )
    hbm_storage: int = tensor_storage.get("hbm", 0)
    ddr_storage: int = tensor_storage.get("ddr", 0)

    table_cached = _is_table_cached(compute_kernel)
    if table_cached:
        hbm_storage = round(ddr_storage * caching_ratio)

    cache_weight_sizes = [0] * len(shard_sizes)
    if compute_kernel == EmbeddingComputeKernel.FUSED_UVM_CACHING.value:
        # For cached tables, `hbm_storage` is only the HBM cache portion of the
        # weights, not the full HBM budget, i.e. round(ddr_storage * caching_ratio).
        cache_weight_sizes = _calculate_tensor_sizes(
            storage=hbm_storage,
            shape=tensor.shape,
            shard_sizes=shard_sizes,
            sharding_type=sharding_type,
        )

    optimizer_class = getattr(tensor, "_optimizer_classes", [None])[0]

    hbm_specific_sizes: List[int] = _calculate_storage_specific_sizes(
        storage=hbm_storage,
        shape=tensor.shape,
        shard_sizes=shard_sizes,
        sharding_type=sharding_type,
        optimizer_class=optimizer_class,
        is_inference=is_inference,
        clf=caching_ratio if table_cached else None,
    )
    ddr_specific_sizes: List[int] = _calculate_storage_specific_sizes(
        storage=ddr_storage,
        shape=tensor.shape,
        shard_sizes=shard_sizes,
        sharding_type=sharding_type,
        optimizer_class=optimizer_class,
        is_inference=is_inference,
    )
    hbm_specific_sizes, ddr_specific_sizes = _maybe_charge_weights_to_ddr(
        hbm_specific_sizes=hbm_specific_sizes,
        ddr_specific_sizes=ddr_specific_sizes,
        hbm_storage=hbm_storage,
        tensor=tensor,
        shard_sizes=shard_sizes,
        sharding_type=sharding_type,
        compute_device=compute_device,
        weight_init_on_cpu=weight_init_on_cpu,
        compute_kernel=compute_kernel,
        use_virtual_table=use_virtual_table,
        quantized_weight_dtype=quantized_weight_dtype,
    )
    training_quant_uvm: bool = (
        compute_kernel == EmbeddingComputeKernel.QUANT_UVM.value
        and sharder_data.storage_usage_type == StorageUsageType.BASE
    )
    if training_quant_uvm:
        # A training sharder's QUANT_UVM table is an inference TBE: IntNBit rows in
        # host memory, with no optimizer or cache state.
        hbm_specific_sizes = [0] * len(shard_sizes)
        ddr_specific_sizes = _calculate_intnbit_weight_sizes(
            shard_sizes=shard_sizes,
            quantized_weight_dtype=quantized_weight_dtype,
            compute_device=compute_device,
        )

    ssd_specific_sizes: List[int] = [
        hbm_specific_size + ddr_specific_size
        for hbm_specific_size, ddr_specific_size in zip(
            _calculate_storage_specific_sizes(
                storage=tensor_storage.get("hbm", 0),
                shape=tensor.shape,
                shard_sizes=shard_sizes,
                sharding_type=sharding_type,
                optimizer_class=optimizer_class,
                is_inference=is_inference,
                clf=caching_ratio if table_cached else None,
            ),
            _calculate_storage_specific_sizes(
                storage=tensor_storage.get("ddr", 0),
                shape=tensor.shape,
                shard_sizes=shard_sizes,
                sharding_type=sharding_type,
                optimizer_class=optimizer_class,
                is_inference=is_inference,
            ),
        )
    ]

    key_value_l1_sizes = [0] * len(shard_sizes)
    if (
        compute_kernel
        in {
            EmbeddingComputeKernel.KEY_VALUE.value,
            EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
            EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
            EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
        }
        or use_virtual_table
    ) and not training_quant_uvm:  # its IntNBit rows are not a key-value cache
        hbm_specific_sizes = _calculate_key_value_l1_cache_sizes(
            tensor=tensor,
            num_shards=len(hbm_specific_sizes),
            key_value_params=key_value_params,
            kv_cache_load_factor=kv_cache_load_factor,
        )
        if compute_device in {"cuda", "mtia", "tpu"}:  # the devices hbm_sizes books
            key_value_l1_sizes = list(hbm_specific_sizes)
        ddr_specific_sizes = [0 for _ in ddr_specific_sizes]

    hbm_sizes: List[int] = [
        (
            hbm_specific_size
            + calculate_pipeline_io_cost(
                input_size=input_size,
                output_size=output_size,
                prefetch_size=input_size if table_cached else 0,
                pipeline_type=pipeline_type,
                multipass_prefetch_max_pass=multipass_prefetch_max_pass,
                count_ephemeral_storage_cost=count_ephemeral_storage_cost,
                is_inference=is_inference,
            )
            if compute_device in {"cuda", "mtia", "tpu"}
            else 0
        )
        for input_size, output_size, hbm_specific_size in zip(
            input_sizes,
            output_sizes,
            hbm_specific_sizes,
        )
    ]
    ddr_sizes: List[int] = [
        (
            input_size + output_size + ddr_specific_size
            if compute_device == "cpu" and not is_inference
            else ddr_specific_size
        )
        for input_size, output_size, ddr_specific_size in zip(
            input_sizes,
            output_sizes,
            ddr_specific_sizes,
        )
    ]
    ssd_sizes: List[int] = [
        (
            ssd_specific_size
            if compute_kernel
            in {
                EmbeddingComputeKernel.KEY_VALUE.value,
            }
            else 0
        )
        for ssd_specific_size in ssd_specific_sizes
    ]

    storages = [
        Storage(
            hbm=hbm_size,
            ddr=ddr_size,
            ssd=ssd_size,
        )
        for hbm_size, ddr_size, ssd_size in zip(hbm_sizes, ddr_sizes, ssd_sizes)
    ]
    return storages, cache_weight_sizes, key_value_l1_sizes


def _is_table_cached(
    compute_kernel: str,
) -> bool:
    if compute_kernel in {
        EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
        EmbeddingComputeKernel.QUANT_UVM_CACHING.value,
        EmbeddingComputeKernel.KEY_VALUE.value,
        EmbeddingComputeKernel.SSD_VIRTUAL_TABLE.value,
        EmbeddingComputeKernel.DRAM_VIRTUAL_TABLE.value,
        EmbeddingComputeKernel.DRAM_SSD_VIRTUAL_TABLE.value,
    }:
        return True
    return False


def get_num_poolings(
    constraints: Optional[Dict[str, ParameterConstraints]], so: ShardingOption
) -> List[float]:
    # first priority is given for sharding_option.num_poolings,
    # otherwise Manifold planner configs will be overwritten by parameter constraints
    # default path will use constraints
    if so.num_poolings is not None:
        num_poolings = so.num_poolings
        if len(so.input_lengths) == len(num_poolings):
            return num_poolings

    # Second priority: use constraint-based num_poolings
    if constraints and constraints.get(so.name) and constraints[so.name].num_poolings:
        # pyrefly: ignore[bad-argument-type]
        return cast(List[float], constraints[so.name].num_poolings)

    # Fallback: use default NUM_POOLINGS constant
    return [NUM_POOLINGS] * len(so.input_lengths)


def _validate_io_sizes(
    input_sizes: Sequence[float],
    output_sizes: Sequence[float],
    sharding_type: str,
) -> None:
    for i, size in enumerate(input_sizes):
        assert not math.isnan(size), (
            f"[TorchRec Planner] NaN detected in input_sizes[{i}] "
            f"for sharding_type={sharding_type}. "
            f"input_sizes={input_sizes}, output_sizes={output_sizes}"
        )
        assert size >= 0, (
            f"[TorchRec Planner] Negative value detected in input_sizes[{i}]={size} "
            f"for sharding_type={sharding_type}. "
            f"input_sizes={input_sizes}, output_sizes={output_sizes}"
        )
    for i, size in enumerate(output_sizes):
        assert not math.isnan(size), (
            f"[TorchRec Planner] NaN detected in output_sizes[{i}] "
            f"for sharding_type={sharding_type}. "
            f"input_sizes={input_sizes}, output_sizes={output_sizes}"
        )
        assert size >= 0, (
            f"[TorchRec Planner] Negative value detected in output_sizes[{i}]={size} "
            f"for sharding_type={sharding_type}. "
            f"input_sizes={input_sizes}, output_sizes={output_sizes}"
        )


def _validate_perf(
    perf: Perf,
    table_name: str,
    sharding_type: str,
) -> None:
    for field_name in (
        "fwd_compute",
        "fwd_comms",
        "bwd_compute",
        "bwd_comms",
        "input_dist_comms",
        "prefetch_compute",
    ):
        value = getattr(perf, field_name)
        assert not math.isnan(value), (
            f"[TorchRec Planner] NaN detected in Perf.{field_name} "
            f"for table={table_name}, sharding_type={sharding_type}. "
            f"perf={perf}"
        )
        assert value >= 0, (
            f"[TorchRec Planner] Negative value detected in Perf.{field_name}={value} "
            f"for table={table_name}, sharding_type={sharding_type}. "
            f"perf={perf}"
        )


def _calculate_shard_io_sizes(
    sharding_type: str,
    batch_sizes: List[int],
    world_size: int,
    local_world_size: int,
    input_lengths: List[float],
    emb_dim: int,
    shard_sizes: List[List[int]],
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
) -> Tuple[List[int], List[int]]:
    if sharding_type == ShardingType.DATA_PARALLEL.value:
        input_sizes, output_sizes = _calculate_dp_shard_io_sizes(
            batch_sizes=batch_sizes,
            input_lengths=input_lengths,
            emb_dim=emb_dim,
            num_shards=len(shard_sizes),
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
        )
    elif sharding_type == ShardingType.TABLE_WISE.value:
        input_sizes, output_sizes = _calculate_tw_shard_io_sizes(
            batch_sizes=batch_sizes,
            world_size=world_size,
            input_lengths=input_lengths,
            emb_dim=emb_dim,
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
        )
    elif sharding_type in {
        ShardingType.COLUMN_WISE.value,
        ShardingType.TABLE_COLUMN_WISE.value,
    }:
        input_sizes, output_sizes = _calculate_cw_shard_io_sizes(
            batch_sizes=batch_sizes,
            world_size=world_size,
            input_lengths=input_lengths,
            shard_sizes=shard_sizes,
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
        )
    elif sharding_type == ShardingType.ROW_WISE.value:
        input_sizes, output_sizes = _calculate_rw_shard_io_sizes(
            batch_sizes=batch_sizes,
            world_size=world_size,
            input_lengths=input_lengths,
            shard_sizes=shard_sizes,
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
        )
    elif (
        sharding_type == ShardingType.TABLE_ROW_WISE.value
        or sharding_type == ShardingType.GRID_SHARD.value  # same as table row wise
    ):
        input_sizes, output_sizes = _calculate_twrw_shard_io_sizes(
            batch_sizes=batch_sizes,
            world_size=world_size,
            local_world_size=local_world_size,
            input_lengths=input_lengths,
            shard_sizes=shard_sizes,
            input_data_type_size=input_data_type_size,
            output_data_type_size=output_data_type_size,
            num_poolings=num_poolings,
            is_pooled=is_pooled,
            sharding_type=sharding_type,
        )
    else:
        raise ValueError(
            f"Unrecognized or unsupported sharding type provided: {sharding_type}"
        )

    _validate_io_sizes(input_sizes, output_sizes, sharding_type)
    return input_sizes, output_sizes


def _calculate_dp_shard_io_sizes(
    batch_sizes: List[int],
    input_lengths: List[float],
    emb_dim: int,
    num_shards: int,
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
) -> Tuple[List[int], List[int]]:
    batch_inputs = sum(
        [x * y * z for x, y, z in zip(input_lengths, num_poolings, batch_sizes)]
    )
    if is_pooled:
        batch_outputs = sum(
            [
                min(1.0, il) * x * y
                for il, x, y in zip(input_lengths, num_poolings, batch_sizes)
            ]
        )
    else:
        batch_outputs = batch_inputs

    input_sizes = [math.ceil(batch_inputs * input_data_type_size)] * num_shards
    output_sizes = [
        math.ceil(batch_outputs * emb_dim * output_data_type_size)
    ] * num_shards

    return input_sizes, output_sizes


def _calculate_tw_shard_io_sizes(
    batch_sizes: List[int],
    world_size: int,
    input_lengths: List[float],
    emb_dim: int,
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
) -> Tuple[List[int], List[int]]:
    batch_inputs = sum(
        [x * y * z for x, y, z in zip(input_lengths, num_poolings, batch_sizes)]
    )
    if is_pooled:
        batch_outputs = sum(
            [
                min(1.0, il) * x * y
                for il, x, y in zip(input_lengths, num_poolings, batch_sizes)
            ]
        )
    else:
        batch_outputs = batch_inputs

    input_sizes = [math.ceil(batch_inputs * world_size * input_data_type_size)]
    output_sizes = [
        math.ceil(batch_outputs * world_size * emb_dim * output_data_type_size)
    ]

    return input_sizes, output_sizes


def _calculate_cw_shard_io_sizes(
    batch_sizes: List[int],
    world_size: int,
    input_lengths: List[float],
    shard_sizes: List[List[int]],
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
) -> Tuple[List[int], List[int]]:
    batch_inputs = sum(
        [x * y * z for x, y, z in zip(input_lengths, num_poolings, batch_sizes)]
    )
    if is_pooled:
        batch_outputs = sum(
            [
                min(1.0, il) * x * y
                for il, x, y in zip(input_lengths, num_poolings, batch_sizes)
            ]
        )
    else:
        batch_outputs = batch_inputs

    input_sizes = [math.ceil(batch_inputs * world_size * input_data_type_size)] * len(
        shard_sizes
    )
    output_sizes = [
        math.ceil(
            batch_outputs * world_size * shard_sizes[i][1] * output_data_type_size
        )
        for i in range(len(shard_sizes))
    ]

    return input_sizes, output_sizes


def _calculate_rw_shard_io_sizes(
    batch_sizes: List[int],
    world_size: int,
    input_lengths: List[float],
    shard_sizes: List[List[int]],
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
) -> Tuple[List[int], List[int]]:
    batch_inputs = (
        sum([x * y * z for x, y, z in zip(input_lengths, num_poolings, batch_sizes)])
        / world_size
    )
    if is_pooled:
        batch_outputs = sum(
            [
                min(1.0, il) * x * y
                for il, x, y in zip(input_lengths, num_poolings, batch_sizes)
            ]
        )
    else:
        batch_outputs = batch_inputs

    input_sizes = [
        (
            math.ceil(batch_inputs * world_size * input_data_type_size)
            if prod(shard) != 0
            else 0
        )
        for shard in shard_sizes
    ]
    output_sizes = [
        (
            math.ceil(
                batch_outputs * world_size * shard_sizes[i][1] * output_data_type_size
            )
            if prod(shard) != 0
            else 0
        )
        for i, shard in enumerate(shard_sizes)
    ]

    return input_sizes, output_sizes


def _calculate_twrw_shard_io_sizes(
    batch_sizes: List[int],
    world_size: int,
    local_world_size: int,
    input_lengths: List[float],
    shard_sizes: List[List[int]],
    input_data_type_size: float,
    output_data_type_size: float,
    num_poolings: List[float],
    is_pooled: bool,
    # Required because TABLE_ROW_WISE and GRID_SHARD use different divisors.
    sharding_type: str,
) -> Tuple[List[int], List[int]]:
    # GRID's column shards replicate ids; TWRW's row shards partition them.
    batch_inputs_divisor = (
        len(shard_sizes)
        if sharding_type == ShardingType.TABLE_ROW_WISE.value
        else local_world_size
    )
    batch_inputs = (
        sum([x * y * z for x, y, z in zip(input_lengths, num_poolings, batch_sizes)])
        / batch_inputs_divisor
    )
    if is_pooled:
        batch_outputs = sum(
            [
                min(1.0, il) * x * y
                for il, x, y in zip(input_lengths, num_poolings, batch_sizes)
            ]
        )
    else:
        batch_outputs = batch_inputs

    input_sizes = [
        (
            math.ceil(batch_inputs * world_size * input_data_type_size)
            if prod(shard) != 0
            else 0
        )
        for shard in shard_sizes
    ]
    output_sizes = [
        (
            math.ceil(
                batch_outputs * world_size * shard_sizes[i][1] * output_data_type_size
            )
            if prod(shard) != 0
            else 0
        )
        for i, shard in enumerate(shard_sizes)
    ]

    return input_sizes, output_sizes


def _calculate_storage_specific_sizes(
    storage: int,
    shape: torch.Size,
    shard_sizes: List[List[int]],
    sharding_type: str,
    optimizer_class: Optional[Type[torch.optim.Optimizer]] = None,
    is_inference: bool = False,
    clf: Optional[float] = None,
) -> List[int]:
    tensor_sizes: List[int] = _calculate_tensor_sizes(
        storage,
        shape,
        shard_sizes,
        sharding_type,
    )
    optimizer_sizes = _calculate_optimizer_sizes(
        tensor_sizes,
        optimizer_class,
        shape,
    )
    cache_aux_state_sizes: List[int] = _calculate_cache_aux_state_sizes(
        shard_sizes,
        clf,
    )

    return [
        (
            cache_state_size + tensor_size + optimizer_size
            if not is_inference
            else tensor_size
        )
        for cache_state_size, tensor_size, optimizer_size in zip(
            cache_aux_state_sizes, tensor_sizes, optimizer_sizes
        )
    ]


# Targets `_convert_weights` produces with a plain element-wise cast, so the bytes
# on HBM are exactly numel * element size. Integer targets are rejected: the cast
# applies no per-row scale/bias, so it is not a real quantization of the weights.
_QUANTIZED_WEIGHT_DTYPES: Set[DataType] = {
    DataType.FP32,
    DataType.FP16,
    DataType.BF16,
    DataType.NFP8,
}


def _calculate_quantized_weight_bytes(
    tensor: torch.Tensor, quantized_weight_dtype: DataType
) -> int:
    """Bytes the full weight tensor occupies once cast to `quantized_weight_dtype`.

    Exact rather than an estimate: quantization casts element-wise (see
    `_convert_weights` in torchrec/distributed/utils.py) and FBGEMM lays the rows
    out without padding. Reads `DATA_TYPE_NUM_BITS` instead of
    `SparseType.as_dtype()`, which queries the device to resolve NFP8.
    """
    if quantized_weight_dtype not in _QUANTIZED_WEIGHT_DTYPES:
        raise ValueError(
            f"[TorchRec Planner] Unsupported quantized_weight_dtype={quantized_weight_dtype}. "
            f"Supported: {sorted(d.value for d in _QUANTIZED_WEIGHT_DTYPES)}"
        )
    num_bits = DATA_TYPE_NUM_BITS[quantized_weight_dtype]
    if num_bits > tensor.element_size() * 8:
        raise ValueError(
            f"[TorchRec Planner] quantized_weight_dtype={quantized_weight_dtype} is "
            f"wider than the table's weight dtype {tensor.dtype}."
        )
    return math.ceil(tensor.numel() * num_bits / 8)


_INTNBIT_SCALE_BIAS_BYTES: int = 4  # an FP16 scale and an FP16 shift per row
_INTNBIT_TABLE_ALIGNMENT_BYTES: int = 128  # FBGEMM's cache line


def _calculate_intnbit_weight_sizes(
    shard_sizes: List[List[int]],
    quantized_weight_dtype: Optional[DataType],
    compute_device: str,
) -> List[int]:
    """Bytes each shard occupies in an IntNBit inference TBE.

    A row is the packed payload plus its FP16 scale and shift, padded to the TBE's row
    alignment: 16 bytes on CUDA, 1 elsewhere, as `QuantBatchedEmbeddingBag` builds it.
    Each shard is one table of that TBE, and its rows together are padded to a 128-byte
    cache line, as `nbit_construct_split_state` does with its default
    `cacheline_alignment`. This is FBGEMM's arithmetic, kept here so the planner takes
    no FBGEMM dependency. Splitting the scale and bias out of the state dict views does
    not change this storage.
    """
    # The same set as enumerators.TRAINING_QUANT_UVM_WEIGHT_DTYPES, which the enumerator
    # validates first; importing it here would make the two modules import each other.
    if quantized_weight_dtype not in {DataType.INT8, DataType.INT4}:
        raise ValueError(
            "[TorchRec Planner] A training sharder's quant_uvm table needs "
            f"quantized_weight_dtype INT8 or INT4, got {quantized_weight_dtype}."
        )
    num_bits = DATA_TYPE_NUM_BITS[quantized_weight_dtype]
    row_alignment = 16 if compute_device == "cuda" else 1
    sizes: List[int] = []
    for rows, cols in shard_sizes:
        unpadded = cols * num_bits // 8 + _INTNBIT_SCALE_BIAS_BYTES
        row_bytes = -(-unpadded // row_alignment) * row_alignment
        table_bytes = rows * row_bytes
        sizes.append(
            -(-table_bytes // _INTNBIT_TABLE_ALIGNMENT_BYTES)
            * _INTNBIT_TABLE_ALIGNMENT_BYTES
        )
    return sizes


def _maybe_charge_weights_to_ddr(
    hbm_specific_sizes: List[int],
    ddr_specific_sizes: List[int],
    hbm_storage: int,
    tensor: torch.Tensor,
    shard_sizes: List[List[int]],
    sharding_type: str,
    compute_device: str,
    compute_kernel: str,
    weight_init_on_cpu: bool,
    use_virtual_table: bool,
    quantized_weight_dtype: Optional[DataType] = None,
) -> Tuple[List[int], List[int]]:
    """Charge the embedding weight bytes to DDR, and their quantized bytes to HBM.

    Under `weight_init_on_cpu` the weight buffer is allocated on the host and only
    reaches HBM after quantization. The full-precision weight bytes are charged to
    DDR, and HBM is charged the weight bytes at `quantized_weight_dtype` in place
    of full precision. Without `quantized_weight_dtype` the footprint after
    quantization is unknown, so HBM keeps the full-precision charge rather than
    under-reserving. Only the weight tensor is reassigned. `hbm_specific_sizes`
    also covers optimizer and cache-auxiliary state, which are left charged to HBM
    because they do stay on the compute device.

    Returns the sizes unchanged when the flag is off, or for anything but the
    fused kernel: it is the only one whose weights are on HBM, allocated by the TBE
    that honors the flag, and quantized onto the device. Dense kernels ignore the
    flag and are never quantized, UVM and cached kernels keep their weights in host
    memory already, and a non-accelerator compute device has no HBM to free.
    """
    if (
        not weight_init_on_cpu
        or compute_kernel != EmbeddingComputeKernel.FUSED.value
        or use_virtual_table
        or compute_device not in {"cuda", "mtia"}
    ):
        return hbm_specific_sizes, ddr_specific_sizes

    weight_tensor_sizes: List[int] = _calculate_tensor_sizes(
        storage=hbm_storage,
        shape=tensor.shape,
        shard_sizes=shard_sizes,
        sharding_type=sharding_type,
    )
    # Split with the same helper so both sizes describe the same rows per shard.
    quantized_weight_sizes: List[int] = (
        weight_tensor_sizes
        if quantized_weight_dtype is None
        else _calculate_tensor_sizes(
            storage=_calculate_quantized_weight_bytes(tensor, quantized_weight_dtype),
            shape=tensor.shape,
            shard_sizes=shard_sizes,
            sharding_type=sharding_type,
        )
    )
    new_hbm_specific_sizes: List[int] = [
        hbm_specific_size - weight_tensor_size + quantized_weight_size
        for hbm_specific_size, weight_tensor_size, quantized_weight_size in zip(
            hbm_specific_sizes, weight_tensor_sizes, quantized_weight_sizes
        )
    ]
    # A negative HBM size would read as free HBM and let the planner over-pack
    # the device, so fail loudly instead.
    for i, size in enumerate(new_hbm_specific_sizes):
        if size < 0:
            raise ValueError(
                f"[TorchRec Planner] Negative HBM size detected in hbm_specific_sizes[{i}]={size} "
                f"after charging weights to DDR for sharding_type={sharding_type}. "
                f"hbm_specific_sizes={hbm_specific_sizes}, "
                f"weight_tensor_sizes={weight_tensor_sizes}, "
                f"quantized_weight_sizes={quantized_weight_sizes}"
            )
    return (
        new_hbm_specific_sizes,
        [
            ddr_specific_size + weight_tensor_size
            for ddr_specific_size, weight_tensor_size in zip(
                ddr_specific_sizes, weight_tensor_sizes
            )
        ],
    )


def _calculate_tensor_sizes(
    storage: int, shape: torch.Size, shard_sizes: List[List[int]], sharding_type: str
) -> List[int]:
    return [
        (
            math.ceil(storage * prod(size) / prod(shape))
            if sharding_type != ShardingType.DATA_PARALLEL.value
            else storage
        )
        for size in shard_sizes
    ]


def _calculate_cache_aux_state_sizes(
    shard_sizes: List[List[int]], clf: Optional[float]
) -> List[int]:
    """
    Calculate cache auxiliary state size for UVM caching (separate from lxu_cache_weights).

    The auxiliary state consists of:
    - cache_index_table_map: 4 bytes/row (int32), maps cache positions to table indices
      (see fbgemm_gpu/split_table_batched_embeddings_ops_common.py:construct_cache_state)
    - lxu_cache_state: 8 bytes/slot (int64), stores cached embedding indices
      (see fbgemm_gpu/split_table_batched_embeddings_ops_training.py)
    - lru_state: 8 bytes/slot (int64), stores timestamps for eviction decisions
      (see fbgemm_gpu/src/split_embeddings_cache/lru_cache_populate.cu)

    Total: hash_size * (4 + clf * 16) bytes
    """
    if clf is None:
        return [0] * len(shard_sizes)
    return [math.ceil(size[0] * (4 + clf * 16)) for size in shard_sizes]


def _calculate_optimizer_sizes(
    tensor_sizes: List[int],
    optimizer_class: Optional[Type[torch.optim.Optimizer]],
    sharding_tensor_shape: torch.Size,
) -> List[int]:
    optimizer_multiplier: float = _get_optimizer_multipler(
        optimizer_class,
        sharding_tensor_shape,
    )
    optimizer_sizes: List[int] = [
        math.ceil(tensor_size * optimizer_multiplier) for tensor_size in tensor_sizes
    ]
    return optimizer_sizes


def _get_optimizer_multipler(
    optimizer_class: Optional[Type[torch.optim.Optimizer]],
    shape: torch.Size,
) -> float:
    if not optimizer_class:
        return 0.0
    if optimizer_class in [torch.optim.SGD, trec_optim.SGD]:
        return 0
    elif optimizer_class in [torch.optim.Adam, trec_optim.Adam]:
        return 2
    elif optimizer_class == trec_optim.RowWiseAdagrad:
        return 1 / shape[-1]
    else:
        return 1


class EmbeddingOffloadStats(CacheStatistics):
    """Computes cache statistics for uvm_fused_cache tables.

    Args:

    cachebility (float):
        The area-under-the-curve of miss-ratio curve.
    expected_lookups (float):
        The expected number of unique embedding ids per global batch.
    mrc_hist_counts (torch.Tensor):
        A 1d tensor (size n) holding a histogram of LRU miss ratio curve. Each bin
        represents 1/nth of possible LRU cache sizes (from load_factor 0 to load_factor
        1.0). The bin contains the number of expected LRU operations that could be
        handled without a cache miss if the LRU load_factor was at least that size.
    height (int):
        The height (num_embeddings) of the embedding table.
    """

    def __init__(
        self,
        cacheability: float,
        expected_lookups: int,
        mrc_hist_counts: torch.Tensor,
        height: int,
    ) -> None:
        self._cacheability = cacheability
        self._expected_lookups = expected_lookups
        self.height = height

        if mrc_hist_counts.dim() != 1:
            raise ValueError(f"expected 1d tensor, got {mrc_hist_counts.dim()}d")
        if mrc_hist_counts.size()[0] == 0:
            raise ValueError("expected non-empty tensor")

        self.hist: torch.Tensor = mrc_hist_counts
        self.bins: torch.Tensor = torch.linspace(0, height, len(mrc_hist_counts) + 1)

    @property
    def expected_lookups(self) -> int:
        return self._expected_lookups

    def expected_miss_rate(self, clf: float) -> float:
        cache_size = torch.tensor(clf * self.height)
        miss_rate = EmbeddingOffloadStats.estimate_cache_miss_rate(
            cache_sizes=cache_size, hist=self.hist, bins=self.bins
        )
        return miss_rate.item()

    @property
    def cacheability(self) -> float:
        return self._cacheability

    def stable_fingerprint(self) -> Tuple[object, ...]:
        self._validate_fingerprint_contract()
        return (
            "embedding_offload_stats",
            1,
            self._cacheability,
            self._expected_lookups,
            self.height,
            str(self.hist.dtype),
            tuple(self.hist.shape),
            self._compute_tensor_digest(self.hist),
            str(self.bins.dtype),
            tuple(self.bins.shape),
            self._compute_tensor_digest(self.bins),
        )

    def _validate_fingerprint_contract(self) -> None:
        stats_type = type(self)
        inherits_fingerprint = (
            stats_type is not EmbeddingOffloadStats
            and stats_type.stable_fingerprint
            is EmbeddingOffloadStats.stable_fingerprint
        )
        inherits_curve_behavior = (
            stats_type.expected_lookups is EmbeddingOffloadStats.expected_lookups
            and stats_type.expected_miss_rate
            is EmbeddingOffloadStats.expected_miss_rate
            and stats_type.estimate_cache_miss_rate
            is EmbeddingOffloadStats.estimate_cache_miss_rate
            and stats_type.cacheability is EmbeddingOffloadStats.cacheability
        )
        if inherits_fingerprint and not inherits_curve_behavior:
            raise RuntimeError(
                f"{type(self).__qualname__} must override stable_fingerprint()"
            )

    @staticmethod
    def _compute_tensor_digest(tensor: torch.Tensor) -> str:
        canonical_bytes = (
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        )
        if sys.byteorder == "big" and tensor.element_size() > 1:
            canonical_bytes = (
                canonical_bytes.reshape(-1, tensor.element_size()).flip(1).reshape(-1)
            )
        return hashlib.sha256(canonical_bytes.numpy().tobytes(order="C")).hexdigest()

    @staticmethod
    def estimate_cache_miss_rate(
        cache_sizes: torch.Tensor, hist: torch.Tensor, bins: torch.Tensor
    ) -> torch.Tensor:
        """Calculate estimated cache miss ratio for the proposed cache_sizes, given the MRC
        histogram.
        """
        ys = hist.cumsum(dim=0)
        if ys[-1] == 0:
            # feature has no usage data -> no cache misses
            return torch.zeros_like(cache_sizes, dtype=torch.float32)
        ys = ys / ys[-1]  # rescale [0,1]
        ys = 1 - ys  # make miss-ratio, not hit-ratio

        # torch.bucketize has slightly different semantics to np.digitize,
        # and np.digitize has a complex interface, read the docs carefully!
        # we're trying to reverse the ops of np.histogram, indices are one larger than
        # the insert positions, since with right=True, index returned such that x <
        # bins[index], so x 'lives' in hist[index-1]
        # A cache size of k will get hits for all stack distances of upto k-1 inclusive.
        larger_bin_indices = torch.bucketize(cache_sizes - 1, bins, right=True)
        # Augment ys to deal with torch.bucketize boundary conditions:
        #   values outside of bins range map to 0, or len(bins).
        # So we extend ys to populate sentinel values for these cases.  With the twist that
        # the left-hand sentinel we put on the right side of the array, as larger_bin_indices - 1
        # maps 0 -> -1, which pytorch maps to most right hand value.
        ys = torch.cat((ys, torch.tensor([0.0, 1.0])))
        return ys[larger_bin_indices - 1]
