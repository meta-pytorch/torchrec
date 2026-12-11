#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""
These tests compares current metric FQNs against a golden baseline and fails if:
1. Any state_dict key is REMOVED (breaks loading old checkpoints into new code)
2. Any state_dict key is ADDED (breaks loading old checkpoints in DCP clients
   unless allow_partial_load=True, which most production trainers don't use)

## How to Fix Breaking Changes

If you need to add a new buffer/state to a metric:
1. Consider if it can be non-persistent (won't appear in state_dict)
2. If it must be persistent, coordinate with the trainers team to enable
   allow_partial_load for metrics, OR add a migration path
3. Edit the affected entries in metric_fqn_golden_snapshot.json by hand, then
   regenerate to confirm the edit matches what the code produces. The updater
   refuses to rewrite an entry whose keys changed, so the hand edit is the
   acknowledgement.

To update the golden snapshot after intentional changes, from fbcode:
    buck2 run //torchrec/metrics/tests:update_metric_fqn_golden_snapshot -- --update-golden
"""

import contextlib
import copy
import inspect
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeVar,
)

import torch
from torch.distributed._shard.metadata import ShardMetadata
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.metrics.accuracy import AccuracyMetric
from torchrec.metrics.auc import AUCMetric
from torchrec.metrics.auprc import AUPRCMetric
from torchrec.metrics.average import AverageMetric
from torchrec.metrics.cali_free_ne import CaliFreeNEMetric
from torchrec.metrics.calibration import CalibrationMetric
from torchrec.metrics.calibration_with_recalibration import (
    RecalibratedCalibrationMetric,
)
from torchrec.metrics.cpu_comms_metric_module import CPUCommsRecMetricModule
from torchrec.metrics.cpu_offloaded_metric_module import CPUOffloadedRecMetricModule
from torchrec.metrics.cpu_offloaded_metric_process import (
    ProcessIsolatedCPUOffloadedRecMetricModule,
)
from torchrec.metrics.cpu_offloaded_metric_worker import oss_worker_factory
from torchrec.metrics.ctr import CTRMetric
from torchrec.metrics.gauc import GAUCMetric
from torchrec.metrics.hindsight_target_pr import HindsightTargetPRMetric
from torchrec.metrics.mae import MAEMetric
from torchrec.metrics.metric_module import (
    generate_metric_module,
    OffloadedRecMetricModule,
    RecMetricModule,
)
from torchrec.metrics.metrics_config import (
    BatchSizeStage,
    MetricsConfig,
    RecComputeMode,
    RecMetricDef,
    RecMetricEnum,
    RecTaskInfo,
    ThroughputDef,
)
from torchrec.metrics.mse import MSEMetric
from torchrec.metrics.multi_label_precision import MultiLabelPrecisionMetric
from torchrec.metrics.multiclass_recall import MulticlassRecallMetric
from torchrec.metrics.ndcg import NDCGMetric
from torchrec.metrics.ne import NEMetric
from torchrec.metrics.ne_positive import NEPositiveMetric
from torchrec.metrics.ne_with_recalibration import RecalibratedNEMetric
from torchrec.metrics.nmse import NMSEMetric
from torchrec.metrics.noop_metric_module import NoOpMetricModule
from torchrec.metrics.num_missing_labels import NumMissingLabelsMetric
from torchrec.metrics.num_positive_samples import NumPositiveSamplesMetric
from torchrec.metrics.output import OutputMetric
from torchrec.metrics.precision import PrecisionMetric
from torchrec.metrics.precision_session import PrecisionSessionMetric
from torchrec.metrics.rauc import RAUCMetric
from torchrec.metrics.rec_metric import RecMetric, RecMetricException, RecMetricList
from torchrec.metrics.recall import RecallMetric
from torchrec.metrics.recall_session import RecallSessionMetric
from torchrec.metrics.scalar import ScalarMetric
from torchrec.metrics.segmented_ne import SegmentedNEMetric
from torchrec.metrics.serving_calibration import ServingCalibrationMetric
from torchrec.metrics.serving_ne import ServingNEMetric
from torchrec.metrics.session_pairwise_auc import SessionPairwiseAUCMetric
from torchrec.metrics.signed_ndcg import SignedNDCGMetric
from torchrec.metrics.sum_weights import SumWeightsMetric
from torchrec.metrics.tensor_weighted_avg import TensorWeightedAvgMetric
from torchrec.metrics.throughput import ThroughputMetric
from torchrec.metrics.tower_qps import TowerQPSMetric
from torchrec.metrics.unweighted_ne import UnweightedNEMetric
from torchrec.metrics.weighted_avg import WeightedAvgMetric
from torchrec.metrics.weighted_sum_predictions import WeightedSumPredictionsMetric
from torchrec.metrics.xauc import XAUCMetric
from torchrec.models.dlrm import DLRM
from torchrec.modules.activation import SwishLayerNorm
from torchrec.modules.crossnet import (
    CrossNet,
    LowRankCrossNet,
    LowRankMixtureCrossNet,
    VectorCrossNet,
)
from torchrec.modules.embedding_configs import (
    BaseEmbeddingConfig,
    DataType,
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.feature_processor import PositionWeightedModule
from torchrec.modules.feature_processor_ import PositionWeightedModuleCollection
from torchrec.modules.fp_embedding_modules import FeatureProcessedEmbeddingBagCollection
from torchrec.modules.hash_mc_evictions import (
    HashZchEvictionConfig,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.itep_embedding_modules import (
    ITEPEmbeddingBagCollection,
    ITEPEmbeddingCollection,
)
from torchrec.modules.itep_modules import GenericITEPModule
from torchrec.modules.keyed_jagged_tensor_pool import KeyedJaggedTensorPool
from torchrec.modules.mc_embedding_modules import (
    ManagedCollisionEmbeddingBagCollection,
    ManagedCollisionEmbeddingCollection,
)
from torchrec.modules.mc_modules import (
    DistanceLFU_EvictionPolicy,
    LFU_EvictionPolicy,
    LRU_EvictionPolicy,
    ManagedCollisionCollection,
    MCHEvictionPolicy,
    MCHManagedCollisionModule,
)
from torchrec.modules.mlp import MLP, Perceptron
from torchrec.modules.tensor_pool import TensorPool


# Path to the golden snapshot file
GOLDEN_SNAPSHOT_PATH = Path(__file__).parent / "metric_fqn_golden_snapshot.json"

_ModuleT = TypeVar("_ModuleT", bound=torch.nn.Module)


def create_test_task(
    task_name: str = "test_task",
    with_tensor_name: bool = False,
    with_session_metric_def: bool = False,
) -> RecTaskInfo:
    from torchrec.metrics.metrics_config import SessionMetricDef

    session_metric_def = None
    if with_session_metric_def:
        session_metric_def = SessionMetricDef(
            session_var_name=f"{task_name}-session",
            top_threshold=1,
            run_ranking_of_labels=False,
        )

    return RecTaskInfo(
        name=task_name,
        label_name=f"{task_name}-label",
        prediction_name=f"{task_name}-prediction",
        weight_name=f"{task_name}-weight",
        tensor_name=f"{task_name}-tensor" if with_tensor_name else None,
        session_metric_def=session_metric_def,
    )


def build_metric(
    metric_class: Type[RecMetric],
    compute_mode: RecComputeMode = RecComputeMode.UNFUSED_TASKS_COMPUTATION,
    task_names: Optional[List[str]] = None,
    use_tensor_task: bool = False,
    use_session_task: bool = False,
    **kwargs: Any,
) -> RecMetric:
    """One metric under the fixed configuration every golden entry is taken at."""
    if task_names is None:
        task_names = ["test_task"]

    tasks = [
        create_test_task(
            name,
            with_tensor_name=use_tensor_task,
            with_session_metric_def=use_session_task,
        )
        for name in task_names
    ]

    return metric_class(
        world_size=1,
        my_rank=0,
        batch_size=32,
        tasks=tasks,
        compute_mode=compute_mode,
        window_size=100,
        fused_update_limit=0,
        **kwargs,
    )


def get_metric_snapshot_key(
    metric_class: Type[RecMetric],
    compute_mode: RecComputeMode,
    variant: str = "",
) -> str:
    key = f"{metric_class.__name__}_{compute_mode.name}"
    if variant:
        key = f"{key}_{variant}"
    return key


def load_golden_snapshot(
    path: Path = GOLDEN_SNAPSHOT_PATH,
) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_required_golden_snapshot(
    path: Path = GOLDEN_SNAPSHOT_PATH,
) -> Dict[str, Dict[str, Any]]:
    """The golden snapshot, or raise.

    An empty file makes the orphan check pass by having nothing to compare.
    Regenerating against one would make every entry look new to the gates.
    """
    snapshot = load_golden_snapshot(path)
    if not snapshot:
        raise RuntimeError(
            f"{path} is missing or empty. It is checked in, so "
            "restore it from source control rather than writing a new one. A "
            "regenerated baseline authorizes whatever the code produces today."
        )
    return snapshot


def save_golden_snapshot(
    snapshot: Dict[str, Dict[str, Any]],
    path: Path = GOLDEN_SNAPSHOT_PATH,
) -> None:
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
        f.write("\n")


# Fixture values for the golden cases.
_THROUGHPUT_BATCH_SIZE_STAGES: List[BatchSizeStage] = [
    BatchSizeStage(batch_size=32, max_iters=100),
    BatchSizeStage(batch_size=64, max_iters=None),
]


def _make_throughput_metric(
    batch_size_stages: Optional[List[BatchSizeStage]] = None,
) -> ThroughputMetric:
    return ThroughputMetric(
        batch_size=32,
        world_size=1,
        window_seconds=100,
        warmup_steps=10,
        batch_size_stages=batch_size_stages,
    )


def _make_rec_metric_module(
    throughput_metric: Optional[ThroughputMetric] = None,
) -> RecMetricModule:
    return RecMetricModule(
        **_module_fixture_kwargs(),
        throughput_metric=throughput_metric,
    )


@dataclass(frozen=True)
class _GoldenCase:
    """One golden snapshot: which entry it is, and how to build it.

    The builder is self-contained, so a case cannot be paired with another
    case's configuration.
    """

    # The golden file's key. The hand-written ids are snake_case, so a class
    # rename leaves them alone. for_metric derives the rest from the class
    # name: those survive a file move but not a rename, which the
    # regeneration test reports as an orphaned entry.
    stable_id: str
    expected_class: Type[torch.nn.Module]
    variant: str
    build: Callable[[], torch.nn.Module]

    @property
    def key(self) -> str:
        return f"{self.stable_id}_{self.variant}" if self.variant else self.stable_id

    def state_dict_keys(self) -> Set[str]:
        module = self.build()
        try:
            assert type(module) is self.expected_class, (
                type(module),
                self.expected_class,
            )
            return set(module.state_dict())
        finally:
            if isinstance(module, ProcessIsolatedCPUOffloadedRecMetricModule):
                module.shutdown()

    @classmethod
    def for_metric(
        cls,
        metric_class: Type[RecMetric],
        compute_mode: RecComputeMode = RecComputeMode.UNFUSED_TASKS_COMPUTATION,
        key_suffix: str = "",
        **kwargs: Any,
    ) -> "_GoldenCase":
        """One case for a RecMetric configuration.

        The id comes from get_metric_snapshot_key rather than a second copy of
        its formula, so the two cannot drift. Named key_suffix rather than
        variant, because every other keyword here reaches the metric's own
        constructor and a metric could one day take a variant.
        """
        return cls(
            stable_id=get_metric_snapshot_key(metric_class, compute_mode),
            expected_class=metric_class,
            variant=key_suffix,
            build=partial(build_metric, metric_class, compute_mode, **kwargs),
        )


_REC_METRIC_MODULE_DEFAULT = _GoldenCase(
    "rec_metric_module", RecMetricModule, "", _make_rec_metric_module
)

# Each stable_id is the golden file's key. It has to survive a rename of the
# class beside it, which is why it is snake_case and not a class name.
_CORE_SCHEMA_CASES: Tuple[_GoldenCase, ...] = (
    _GoldenCase("throughput_metric", ThroughputMetric, "", _make_throughput_metric),
    _GoldenCase(
        "throughput_metric",
        ThroughputMetric,
        "with_batch_size_stages",
        lambda: _make_throughput_metric(_THROUGHPUT_BATCH_SIZE_STAGES),
    ),
    _REC_METRIC_MODULE_DEFAULT,
    _GoldenCase(
        "rec_metric_module",
        RecMetricModule,
        "with_throughput",
        lambda: _make_rec_metric_module(_make_throughput_metric()),
    ),
)


def _module_fixture_kwargs() -> Dict[str, Any]:
    """Construction args shared by every RecMetricModule case.

    One real metric, because an empty RecMetricList produces an empty
    state_dict. Shared so the enrolled modules keep describing comparable
    shapes.
    """
    tasks = [create_test_task("task1")]
    return {
        "batch_size": 32,
        "world_size": 1,
        "rec_tasks": tasks,
        "rec_metrics": RecMetricList(
            [
                NEMetric(
                    world_size=1,
                    my_rank=0,
                    batch_size=32,
                    tasks=tasks,
                    compute_mode=RecComputeMode.UNFUSED_TASKS_COMPUTATION,
                    window_size=100,
                )
            ]
        ),
    }


class _InertThread:
    """A Thread that never runs.

    This file only reads a module's state_dict, so CPUOffloadedRecMetricModule's
    workers do nothing here. It constructs its threads directly, with no seam to
    pass a substitute through, which is why this one arrives by patch. Without
    it the module spawns two real workers that then need shutting down.

    The patch target resolves to the shared threading module, so Thread is
    replaced process-wide for the duration. Safe here: the block wraps one
    synchronous constructor in a single-threaded suite.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def start(self) -> None:
        pass

    def is_alive(self) -> bool:
        return False

    def join(self, timeout: Optional[float] = None) -> None:
        pass


def _make_cpu_offloaded_module(
    throughput_metric: Optional[ThroughputMetric] = None,
) -> CPUOffloadedRecMetricModule:
    with unittest.mock.patch(
        "torchrec.metrics.cpu_offloaded_metric_module.threading.Thread",
        new=_InertThread,
    ):
        return CPUOffloadedRecMetricModule(
            model_out_device=torch.device("cpu"),
            **_module_fixture_kwargs(),
            throughput_metric=throughput_metric,
        )


def _make_process_isolated_module(
    with_throughput: bool = False,
) -> RecMetricModule:
    tasks = [create_test_task("task1")]
    config = MetricsConfig(
        rec_tasks=tasks,
        rec_metrics={RecMetricEnum.NE: RecMetricDef(rec_tasks=tasks, window_size=100)},
        throughput_metric=(
            ThroughputDef(window_size=100, warmup_steps=10) if with_throughput else None
        ),
    )
    return generate_metric_module(
        metric_class=ProcessIsolatedCPUOffloadedRecMetricModule,
        metrics_config=config,
        batch_size=32,
        world_size=1,
        my_rank=0,
        state_metrics_mapping={},
        device=torch.device("cpu"),
        module_kwargs={
            "model_out_device": torch.device("cpu"),
            "worker_factory": oss_worker_factory(config, 32, 1, 0),
            "num_slots": 4,
            "slot_bytes": 1024,
        },
    )


def _make_mch_module(policy: MCHEvictionPolicy) -> MCHManagedCollisionModule:
    return MCHManagedCollisionModule(
        zch_size=64,
        device=torch.device("cpu"),
        eviction_interval=2,
        eviction_policy=policy,
    )


def _make_hash_zch_module(**overrides: Any) -> HashZchManagedCollisionModule:
    return HashZchManagedCollisionModule(
        zch_size=64,
        device=torch.device("cpu"),
        total_num_buckets=4,
        **overrides,
    )


_TABLE_NAME = "table1"
_FEATURE_NAME = "feature1"
# ManagedCollisionCollection asserts this equals the collision module's zch_size.
_MC_NUM_EMBEDDINGS = 64


def _make_mc_collection(config: BaseEmbeddingConfig) -> ManagedCollisionCollection:
    return ManagedCollisionCollection(
        managed_collision_modules={
            _TABLE_NAME: _make_mch_module(DistanceLFU_EvictionPolicy())
        },
        embedding_configs=[config],
    )


def _make_mc_embedding_collection() -> ManagedCollisionEmbeddingCollection:
    # The wrapper asserts both halves hold the same config objects.
    config = EmbeddingConfig(
        name=_TABLE_NAME,
        embedding_dim=4,
        num_embeddings=_MC_NUM_EMBEDDINGS,
        feature_names=[_FEATURE_NAME],
    )
    return ManagedCollisionEmbeddingCollection(
        embedding_collection=EmbeddingCollection(
            tables=[config], device=torch.device("cpu")
        ),
        managed_collision_collection=_make_mc_collection(config),
    )


def _make_mc_embedding_bag_collection() -> ManagedCollisionEmbeddingBagCollection:
    config = EmbeddingBagConfig(
        name=_TABLE_NAME,
        embedding_dim=4,
        num_embeddings=_MC_NUM_EMBEDDINGS,
        feature_names=[_FEATURE_NAME],
    )
    return ManagedCollisionEmbeddingBagCollection(
        embedding_bag_collection=EmbeddingBagCollection(
            tables=[config], device=torch.device("cpu")
        ),
        managed_collision_collection=_make_mc_collection(config),
    )


def _make_fp_embedding_bag_collection() -> FeatureProcessedEmbeddingBagCollection:
    return FeatureProcessedEmbeddingBagCollection(
        embedding_bag_collection=EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_TABLE_NAME,
                    embedding_dim=4,
                    num_embeddings=50,
                    feature_names=[_FEATURE_NAME],
                )
            ],
            is_weighted=True,
            device=torch.device("cpu"),
        ),
        feature_processors=PositionWeightedModuleCollection({_FEATURE_NAME: 8}),
    )


def _make_dlrm() -> DLRM:
    # DLRM requires the last dense layer to match the embedding dim.
    return DLRM(
        embedding_bag_collection=EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_TABLE_NAME,
                    embedding_dim=4,
                    num_embeddings=50,
                    feature_names=[_FEATURE_NAME],
                )
            ],
            device=torch.device("cpu"),
        ),
        dense_in_features=4,
        dense_arch_layer_sizes=[8, 4],
        over_arch_layer_sizes=[8, 1],
    )


class _ITEPEmbedding(torch.nn.Module):
    def __init__(self, table: ShardedEmbeddingTable) -> None:
        super().__init__()
        self._config = GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.DENSE,
            embedding_tables=[table],
        )


class _ITEPLookup(torch.nn.Module):
    def __init__(self, table: ShardedEmbeddingTable) -> None:
        super().__init__()
        self._emb_modules = [_ITEPEmbedding(table)]


def _make_itep_module() -> GenericITEPModule:
    """One ITEP module with the pruning buffers, built without a GPU.

    The table and config are real. The shells above stand in for sharded
    lookups, which need a process group this suite does not have.
    """
    table = ShardedEmbeddingTable(
        name=_TABLE_NAME,
        embedding_dim=4,
        num_embeddings=50,
        feature_names=[_FEATURE_NAME],
        local_metadata=ShardMetadata(
            shard_offsets=[0, 0],
            shard_sizes=[50, 4],
            placement="rank:0/cpu",
        ),
    )
    lookups: List[torch.nn.Module] = [_ITEPLookup(table)]

    # init_address_lookup only fills the buffers and has no CPU kernel.
    # Patching it keeps the names, which is all the golden records.
    # create=True because open-source builds do not register the op at all.
    with unittest.mock.patch(
        "torchrec.modules.itep_modules.torch.ops.fbgemm.init_address_lookup",
        create=True,
    ):
        return GenericITEPModule(
            table_name_to_unpruned_hash_sizes={_TABLE_NAME: 100},
            lookups=lookups,
        )


# Not RecMetric subclasses, so _discover_all_recmetric_subclasses cannot see
# them. test_all_rec_metric_modules_are_covered catches a missing
# RecMetricModule; anything else here is enrolled only by its row.
_MODULE_CASES: Tuple[_GoldenCase, ...] = (
    _GoldenCase("noop_metric_module", NoOpMetricModule, "", NoOpMetricModule),
    _GoldenCase(
        "cpu_comms_rec_metric_module",
        CPUCommsRecMetricModule,
        "",
        lambda: CPUCommsRecMetricModule(**_module_fixture_kwargs()),
    ),
    _GoldenCase(
        "cpu_comms_rec_metric_module",
        CPUCommsRecMetricModule,
        "with_throughput",
        lambda: CPUCommsRecMetricModule(
            **_module_fixture_kwargs(), throughput_metric=_make_throughput_metric()
        ),
    ),
    _GoldenCase(
        "offloaded_rec_metric_module",
        OffloadedRecMetricModule,
        "",
        lambda: OffloadedRecMetricModule(**_module_fixture_kwargs()),
    ),
    # state_dict() reads the comms tree and load_state_dict() writes the offloaded
    # one, but both carry the same keys, so this pins the shape and not which tree
    # a load reached. test_cpu_offloaded_metric_module covers the load direction.
    _GoldenCase(
        "cpu_offloaded_rec_metric_module",
        CPUOffloadedRecMetricModule,
        "",
        _make_cpu_offloaded_module,
    ),
    # The throughput keys reach this tree too, so the base entry above cannot
    # tell a dropped throughput state from a module that never had one.
    _GoldenCase(
        "cpu_offloaded_rec_metric_module",
        CPUOffloadedRecMetricModule,
        "with_throughput",
        lambda: _make_cpu_offloaded_module(_make_throughput_metric()),
    ),
    _GoldenCase(
        "process_isolated_cpu_offloaded_rec_metric_module",
        ProcessIsolatedCPUOffloadedRecMetricModule,
        "",
        _make_process_isolated_module,
    ),
    _GoldenCase(
        "process_isolated_cpu_offloaded_rec_metric_module",
        ProcessIsolatedCPUOffloadedRecMetricModule,
        "with_throughput",
        lambda: _make_process_isolated_module(with_throughput=True),
    ),
    # Buffer names come from the eviction policy, and DistanceLFU is the union
    # of the other two, so each policy needs its own row.
    _GoldenCase(
        "mch_managed_collision_module",
        MCHManagedCollisionModule,
        "",
        lambda: _make_mch_module(DistanceLFU_EvictionPolicy()),
    ),
    _GoldenCase(
        "mch_managed_collision_module",
        MCHManagedCollisionModule,
        "lfu",
        lambda: _make_mch_module(LFU_EvictionPolicy()),
    ),
    _GoldenCase(
        "mch_managed_collision_module",
        MCHManagedCollisionModule,
        "lru",
        lambda: _make_mch_module(LRU_EvictionPolicy()),
    ),
    _GoldenCase(
        "tensor_pool",
        TensorPool,
        "",
        lambda: TensorPool(
            pool_size=16, dim=4, dtype=torch.float, device=torch.device("cpu")
        ),
    ),
    # enable_uvm adds two CUDA-only buffers, while this test target runs on CPU.
    _GoldenCase(
        "keyed_jagged_tensor_pool",
        KeyedJaggedTensorPool,
        "",
        lambda: KeyedJaggedTensorPool(
            pool_size=16,
            feature_max_lengths={"f1": 2},
            device=torch.device("cpu"),
        ),
    ),
    # is_weighted adds a "weights" key; both directions are pinned.
    _GoldenCase(
        "keyed_jagged_tensor_pool",
        KeyedJaggedTensorPool,
        "weighted",
        lambda: KeyedJaggedTensorPool(
            pool_size=16,
            feature_max_lengths={"f1": 2},
            is_weighted=True,
            device=torch.device("cpu"),
        ),
    ),
    _GoldenCase(
        "hash_zch_managed_collision_module",
        HashZchManagedCollisionModule,
        "",
        _make_hash_zch_module,
    ),
    # persist_hash_zch_bucket=False drops the bucket buffer, for warm-loading
    # checkpoints written before it existed. Both shapes are real.
    _GoldenCase(
        "hash_zch_managed_collision_module",
        HashZchManagedCollisionModule,
        "without_bucket_buffer",
        lambda: _make_hash_zch_module(persist_hash_zch_bucket=False),
    ),
    # With no eviction policy the metadata buffer is None and state_dict leaves
    # it out. Callers normally set one, so pin both shapes.
    _GoldenCase(
        "hash_zch_managed_collision_module",
        HashZchManagedCollisionModule,
        "with_eviction",
        lambda: _make_hash_zch_module(
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(features=[], single_ttl=1),
        ),
    ),
    # track_id_freq adds _hash_zch_runtime_meta, which write_runtime_meta_dim
    # also adds. The two are mutually exclusive, so one case covers the key.
    _GoldenCase(
        "hash_zch_managed_collision_module",
        HashZchManagedCollisionModule,
        "with_runtime_meta",
        lambda: _make_hash_zch_module(track_id_freq=True),
    ),
    # Eviction and runtime metadata compose. Only whether a policy is set
    # changes the key set, not which one, so pin the pair.
    _GoldenCase(
        "hash_zch_managed_collision_module",
        HashZchManagedCollisionModule,
        "with_eviction_and_runtime_meta",
        lambda: _make_hash_zch_module(
            eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
            eviction_config=HashZchEvictionConfig(features=[], single_ttl=-1),
            track_id_freq=True,
        ),
    ),
    # These entries carry the wrapped collection's weight names too, so a rename
    # inside the collection fails here, reported under an ITEP id.
    _GoldenCase(
        "itep_embedding_bag_collection",
        ITEPEmbeddingBagCollection,
        "",
        lambda: ITEPEmbeddingBagCollection(
            embedding_bag_collection=EmbeddingBagCollection(
                tables=[
                    EmbeddingBagConfig(
                        name=_TABLE_NAME,
                        embedding_dim=4,
                        num_embeddings=50,
                        feature_names=[_FEATURE_NAME],
                    )
                ],
                device=torch.device("cpu"),
            ),
            itep_module=_make_itep_module(),
        ),
    ),
    _GoldenCase(
        "itep_embedding_collection",
        ITEPEmbeddingCollection,
        "",
        lambda: ITEPEmbeddingCollection(
            embedding_collection=EmbeddingCollection(
                tables=[
                    EmbeddingConfig(
                        name=_TABLE_NAME,
                        embedding_dim=4,
                        num_embeddings=50,
                        feature_names=[_FEATURE_NAME],
                    )
                ],
                device=torch.device("cpu"),
            ),
            itep_module=_make_itep_module(),
        ),
    ),
    # Redundant with the ITEP rows above, which already pin these key paths.
    # These keep the coverage if the ITEP wrappers are ever removed.
    _GoldenCase(
        "embedding_bag_collection",
        EmbeddingBagCollection,
        "",
        lambda: EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=_TABLE_NAME,
                    embedding_dim=4,
                    num_embeddings=50,
                    feature_names=[_FEATURE_NAME],
                )
            ],
            device=torch.device("cpu"),
        ),
    ),
    _GoldenCase(
        "embedding_collection",
        EmbeddingCollection,
        "",
        lambda: EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name=_TABLE_NAME,
                    embedding_dim=4,
                    num_embeddings=50,
                    feature_names=[_FEATURE_NAME],
                )
            ],
            device=torch.device("cpu"),
        ),
    ),
    # The collision modules inside are enrolled above. These wrappers set the
    # prefix of every key beneath them, so renaming one of their attributes
    # moves the whole checkpoint.
    _GoldenCase(
        "managed_collision_collection",
        ManagedCollisionCollection,
        "",
        lambda: _make_mc_collection(
            EmbeddingConfig(
                name=_TABLE_NAME,
                embedding_dim=4,
                num_embeddings=_MC_NUM_EMBEDDINGS,
                feature_names=[_FEATURE_NAME],
            )
        ),
    ),
    _GoldenCase(
        "managed_collision_embedding_collection",
        ManagedCollisionEmbeddingCollection,
        "",
        _make_mc_embedding_collection,
    ),
    _GoldenCase(
        "managed_collision_embedding_bag_collection",
        ManagedCollisionEmbeddingBagCollection,
        "",
        _make_mc_embedding_bag_collection,
    ),
    # Position weights are keyed by feature name under the wrapper's
    # `_feature_processors`, so renaming either moves those keys.
    _GoldenCase(
        "position_weighted_module_collection",
        PositionWeightedModuleCollection,
        "",
        lambda: PositionWeightedModuleCollection({_FEATURE_NAME: 8}),
    ),
    # The older class in `feature_processor`, not the `feature_processor_` one
    # the collection above is built from. Both store `position_weights`.
    _GoldenCase(
        "position_weighted_module",
        PositionWeightedModule,
        "",
        lambda: PositionWeightedModule({_FEATURE_NAME: 8}),
    ),
    _GoldenCase(
        "feature_processed_embedding_bag_collection",
        FeatureProcessedEmbeddingBagCollection,
        "",
        _make_fp_embedding_bag_collection,
    ),
    # Dense modules. Their state is nn.Parameter reached through submodules,
    # so a scan for register_buffer does not find them. Keys are attribute
    # names and positional indices, so a rename or a Sequential reorder moves
    # every one.
    _GoldenCase("mlp", MLP, "", lambda: MLP(in_size=4, layer_sizes=[8, 4])),
    _GoldenCase(
        "perceptron", Perceptron, "", lambda: Perceptron(in_size=4, out_size=8)
    ),
    _GoldenCase(
        "swish_layer_norm", SwishLayerNorm, "", lambda: SwishLayerNorm(input_dims=4)
    ),
    _GoldenCase(
        "cross_net", CrossNet, "", lambda: CrossNet(in_features=4, num_layers=2)
    ),
    _GoldenCase(
        "low_rank_cross_net",
        LowRankCrossNet,
        "",
        lambda: LowRankCrossNet(in_features=4, num_layers=2),
    ),
    _GoldenCase(
        "vector_cross_net",
        VectorCrossNet,
        "",
        lambda: VectorCrossNet(in_features=4, num_layers=2),
    ),
    _GoldenCase(
        "low_rank_mixture_cross_net",
        LowRankMixtureCrossNet,
        "",
        lambda: LowRankMixtureCrossNet(in_features=4, num_layers=2),
    ),
    # A whole model. The arch attribute names prefix every key.
    _GoldenCase("dlrm", DLRM, "", _make_dlrm),
)


# Every RecMetric configuration a golden entry is taken at.
_METRIC_SPECS: Tuple[_GoldenCase, ...] = (
    # Core metrics with persistent state
    # There is no include_logloss row: it only gates which metrics _compute
    # reports, so its entry was identical to the default row below.
    _GoldenCase.for_metric(NEMetric),
    _GoldenCase.for_metric(CalibrationMetric),
    _GoldenCase.for_metric(CTRMetric),
    _GoldenCase.for_metric(MSEMetric),
    _GoldenCase.for_metric(
        MSEMetric,
        key_suffix="with_r_squared",
        include_r_squared=True,
    ),
    _GoldenCase.for_metric(MAEMetric),
    _GoldenCase.for_metric(WeightedAvgMetric),
    _GoldenCase.for_metric(AccuracyMetric),
    _GoldenCase.for_metric(PrecisionMetric),
    _GoldenCase.for_metric(RecallMetric),
    _GoldenCase.for_metric(TowerQPSMetric),
    _GoldenCase.for_metric(NMSEMetric),
    _GoldenCase.for_metric(AverageMetric),
    _GoldenCase.for_metric(HindsightTargetPRMetric),
    _GoldenCase.for_metric(NDCGMetric),
    _GoldenCase.for_metric(XAUCMetric),
    _GoldenCase.for_metric(ScalarMetric),
    _GoldenCase.for_metric(MultiLabelPrecisionMetric, num_labels=1),
    # Metrics with non-persistent state (AUC family)
    _GoldenCase.for_metric(AUCMetric),
    _GoldenCase.for_metric(AUPRCMetric),
    _GoldenCase.for_metric(RAUCMetric),
    _GoldenCase.for_metric(GAUCMetric),
    _GoldenCase.for_metric(SessionPairwiseAUCMetric),
    _GoldenCase.for_metric(SignedNDCGMetric),
    # TensorWeightedAvgMetric requires tensor_name in tasks
    _GoldenCase.for_metric(TensorWeightedAvgMetric, use_tensor_task=True),
    _GoldenCase.for_metric(CaliFreeNEMetric),
    _GoldenCase.for_metric(NEPositiveMetric),
    _GoldenCase.for_metric(ServingNEMetric),
    _GoldenCase.for_metric(UnweightedNEMetric),
    _GoldenCase.for_metric(RecalibratedNEMetric),
    _GoldenCase.for_metric(ServingCalibrationMetric),
    _GoldenCase.for_metric(RecalibratedCalibrationMetric),
    _GoldenCase.for_metric(OutputMetric),
    # MulticlassRecallMetric requires number_of_classes
    _GoldenCase.for_metric(MulticlassRecallMetric, number_of_classes=3),
    # SegmentedNEMetric requires num_groups and grouping_keys
    _GoldenCase.for_metric(
        SegmentedNEMetric,
        num_groups=2,
        grouping_keys="test_task-grouping",
    ),
    # Session-level metrics require session_metric_def in tasks
    _GoldenCase.for_metric(PrecisionSessionMetric, use_session_task=True),
    _GoldenCase.for_metric(RecallSessionMetric, use_session_task=True),
    # FUSED mode tests
    _GoldenCase.for_metric(NEMetric, RecComputeMode.FUSED_TASKS_COMPUTATION),
    _GoldenCase.for_metric(CalibrationMetric, RecComputeMode.FUSED_TASKS_COMPUTATION),
    _GoldenCase.for_metric(WeightedAvgMetric, RecComputeMode.FUSED_TASKS_COMPUTATION),
    # New utility metrics
    _GoldenCase.for_metric(NumMissingLabelsMetric),
    _GoldenCase.for_metric(NumPositiveSamplesMetric),
    _GoldenCase.for_metric(SumWeightsMetric),
    _GoldenCase.for_metric(WeightedSumPredictionsMetric),
)


_SCHEMA_CASES: Tuple[_GoldenCase, ...] = (
    _CORE_SCHEMA_CASES + _MODULE_CASES + _METRIC_SPECS
)


def _validate_case_entry(
    case: _GoldenCase, entry: Dict[str, Any], current_keys: Set[str]
) -> None:
    """Compare one case against its golden entry. Raises on any disagreement."""
    baseline_keys = set(entry["state_dict_keys"])

    removed = baseline_keys - current_keys
    if removed:
        raise AssertionError(
            f"BREAKING CHANGE in {case.key}: state_dict keys removed: "
            f"{sorted(removed)}."
        )

    added = current_keys - baseline_keys
    if added:
        raise AssertionError(
            f"BREAKING CHANGE in {case.key}: state_dict keys added: "
            f"{sorted(added)}.\n"
            "DCP validates every model FQN against checkpoint metadata before "
            "load_state_dict runs, so the planner rejects a checkpoint written "
            "before these keys existed. Loading one in process proves nothing: "
            "state torchmetrics holds by setattr is invisible to the strict "
            "check and still demanded by the planner."
        )


class GoldenCaseTest(unittest.TestCase):
    """Compares each golden case against its recorded entry.

    The entry records the state_dict keys and nothing else, so that is the
    whole comparison. A case pointed at another class is caught by the type
    assertion in _check_case, not by anything stored in the file.
    """

    golden_snapshot: Dict[str, Dict[str, Any]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.golden_snapshot = load_required_golden_snapshot()

    def _check_case(self, case: _GoldenCase) -> None:
        current_keys = case.state_dict_keys()

        if case.key not in self.golden_snapshot:
            self.fail(
                f"No golden entry for {case.key}. Run with --update-golden "
                "to create it. Writing one here would bless whatever the "
                "code currently produces, and concurrent tests writing the "
                "whole file at once corrupt it."
            )

        _validate_case_entry(case, self.golden_snapshot[case.key], current_keys)

    def test_golden_cases(self) -> None:
        for case in _SCHEMA_CASES:
            with self.subTest(case.key):
                self._check_case(case)

    def test_key_drift_is_rejected(self) -> None:
        """Checks that the drift check works.

        Neither failure path runs in a green suite. This makes both run.
        """
        case = _GoldenCase("probe", torch.nn.Module, "", torch.nn.Module)
        for label, baseline, expected in (
            ("removed", ["alpha", "beta", "gamma"], "state_dict keys removed"),
            ("added", ["alpha"], "state_dict keys added"),
        ):
            with self.subTest(label):
                entry = {"state_dict_keys": baseline}
                with self.assertRaisesRegex(AssertionError, expected):
                    _validate_case_entry(case, entry, {"alpha", "beta"})

    def test_regeneration_reproduces_the_checked_in_file(self) -> None:
        """The file must equal what --update-golden writes, entry for entry.

        Compared as three questions rather than one, because a single
        assertEqual over the whole file reports a truncated dump that names
        nothing. An entry nobody generates is dead weight that still reads as
        coverage, so it gets its own answer.
        """
        generated = generate_schema_case_entries()
        checked_in = load_golden_snapshot()

        self.assertEqual(
            sorted(set(checked_in) - set(generated)),
            [],
            "golden entries that no case generates",
        )
        self.assertEqual(
            sorted(set(generated) - set(checked_in)),
            [],
            "cases with no golden entry",
        )
        for key in sorted(set(generated) & set(checked_in)):
            with self.subTest(key):
                self.assertEqual(generated[key], checked_in[key])

    def test_one_class_per_stable_id(self) -> None:
        """A stable id names one class, however many variants it has.

        The key carries the variant, so two classes could share an id and still
        keep distinct keys. Anything that maps id to class would then silently
        keep whichever row it read last.
        """
        classes_by_id: Dict[str, Set[Type[torch.nn.Module]]] = {}
        for case in _SCHEMA_CASES:
            classes_by_id.setdefault(case.stable_id, set()).add(case.expected_class)

        for stable_id, classes in classes_by_id.items():
            with self.subTest(stable_id):
                self.assertEqual(
                    len(classes),
                    1,
                    f"{stable_id} is claimed by "
                    f"{sorted(c.__name__ for c in classes)}.",
                )

    def test_cases_for_same_id_have_distinct_key_sets(self) -> None:
        """Every case under one id must snapshot a different key set.

        The unnamed case counts too, so this catches a named variant whose
        builder forgot the argument that distinguishes it. The key and the
        stored metadata both agree with themselves in that case; only the
        resulting shape disagrees.
        """
        by_id: Dict[str, List[FrozenSet[str]]] = {}
        for case in _SCHEMA_CASES:
            by_id.setdefault(case.stable_id, []).append(
                frozenset(case.state_dict_keys())
            )

        for stable_id, entries in by_id.items():
            with self.subTest(stable_id):
                self.assertEqual(
                    len(set(entries)),
                    len(entries),
                    f"{stable_id} has {len(entries)} cases but "
                    f"{len(set(entries))} distinct key sets. One builder is carrying "
                    "another's configuration.",
                )


class RecMetricModuleBackwardCompatibilityTest(unittest.TestCase):
    """Load checks for RecMetricModule that are not golden comparisons."""

    def test_rec_metric_module_backward_compat_trained_batches(self) -> None:
        module = _make_rec_metric_module()
        state_dict = module.state_dict()

        state_dict["_trained_batches"] = torch.tensor(100)

        fresh_module = _make_rec_metric_module()
        # strict=True matches production. Under strict=False this test passes
        # even without the pop hook.
        fresh_module.load_state_dict(state_dict, strict=True)


class GoldenRegenerationTest(unittest.TestCase):
    """The gates on the real generate-validate-save path.

    The tests above call the comparison helpers directly, which says nothing
    about whether `update_golden_snapshot` consults them or writes anyway. Each
    case here makes a baseline disagree with the code, runs the whole path
    against a temporary file, and requires that file to come back untouched.

    Each case passes a temporary path, so the generation, the gates, and the
    file I/O are all the real ones.
    """

    @classmethod
    def setUpClass(cls) -> None:
        # Building every case is the slow part, so pay it once and reuse the
        # result as the baseline each case then modifies.
        cls.current: Dict[str, Dict[str, Any]] = generate_schema_case_entries()

    @contextlib.contextmanager
    def _baseline(self, snapshot: Dict[str, Dict[str, Any]]) -> Iterator[Path]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "golden.json"
            path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
            yield path

    def _assert_refused(self, baseline: Dict[str, Dict[str, Any]], reason: str) -> None:
        with self._baseline(baseline) as path:
            before = path.read_bytes()
            with self.assertRaises((ValueError, RuntimeError)) as cm:
                update_golden_snapshot(path)
            self.assertIn(reason, str(cm.exception))
            self.assertEqual(path.read_bytes(), before, "the golden was rewritten")

    def _entry_holding_keys(self, baseline: Dict[str, Dict[str, Any]]) -> str:
        """An entry with at least one state key.

        Six entries legitimately have none, the AUC family among them, and they
        sort first. Modifying one of those changes nothing and the gate has
        nothing to catch.
        """
        for key in sorted(baseline):
            if baseline[key]["state_dict_keys"]:
                return key
        self.fail("no golden entry holds a state key")

    def test_an_empty_baseline_is_refused(self) -> None:
        self._assert_refused({}, "restore it from source control")

    def test_a_changed_entry_is_refused(self) -> None:
        """Both directions, because they break different loads.

        An added key is rejected by the planner before load_state_dict runs.
        A removed key is still carried by older checkpoints and read back by a
        checkpoint-derived load.
        """
        for label, modify_keys_fn in (
            # Drop a key from the baseline, so the live code looks like it
            # added one.
            ("added", lambda keys: keys[1:]),
            ("removed", lambda keys: keys + ["a_key_the_code_no_longer_produces"]),
        ):
            with self.subTest(label):
                baseline = copy.deepcopy(type(self).current)
                key = self._entry_holding_keys(baseline)
                baseline[key]["state_dict_keys"] = modify_keys_fn(
                    baseline[key]["state_dict_keys"]
                )
                self._assert_refused(baseline, "change the state_dict keys")

    def test_a_dropped_entry_is_refused(self) -> None:
        baseline = copy.deepcopy(type(self).current)
        baseline["AnEntryTheCodeNoLongerProduces"] = {"state_dict_keys": []}
        self._assert_refused(baseline, "remove golden entries")

    def test_a_brand_new_entry_is_written(self) -> None:
        """A new case has no baseline to break, so it needs no acknowledgement.

        Named, not searched for: most key sets are shared by several entries,
        so asking whether one appears anywhere would accept a sibling's.
        """
        baseline = copy.deepcopy(type(self).current)
        key = self._entry_holding_keys(baseline)
        fresh = baseline.pop(key)
        with self._baseline(baseline) as path:
            update_golden_snapshot(path)
            written = json.loads(path.read_text())
        self.assertIn(key, written)
        self.assertEqual(written[key], fresh)

    def test_an_unchanged_baseline_is_rewritten_identically(self) -> None:
        """Byte-identical, so regeneration never churns the file on its own.

        The other cases parse what was written, which says nothing about
        indent, key order, or the trailing newline.
        """
        with self._baseline(type(self).current) as path:
            before = path.read_bytes()
            update_golden_snapshot(path)
            self.assertEqual(path.read_bytes(), before)


class MetricCoverageTest(unittest.TestCase):
    """
    Test that ensures all RecMetric subclasses are covered by backward compatibility tests.

    This test will FAIL if a new metric is added to torchrec but not added to
    _METRIC_SPECS. When adding a new metric, users must add it to _METRIC_SPECS
    in this file.
    """

    # Metrics that are intentionally excluded from testing (with reason)
    EXCLUDED_METRICS: Dict[str, str] = {
        # Class names, with a reason, e.g.
        # "SomeMetric": "deprecated, removed next release",
    }

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "concurrent.futures._base.Future is type but not a class",
    )
    def test_all_recmetrics_are_covered(self) -> None:
        discovered_metrics: Set[str] = {
            cls.__name__ for cls in _discover_all_recmetric_subclasses()
        }

        covered_metrics: Set[str] = {
            spec.expected_class.__name__ for spec in _METRIC_SPECS
        }

        # A metric the walk stops finding drops out of the check below without
        # failing it. That happens when torchrec.metrics is reorganized, which
        # is a change nobody reviewing this file sees.
        self.assertEqual(
            covered_metrics - discovered_metrics,
            set(),
            "METRICS_TO_TEST names classes that discovery does not find",
        )

        missing_metrics = (
            discovered_metrics - covered_metrics - set(self.EXCLUDED_METRICS.keys())
        )

        if missing_metrics:
            self.fail(
                f"The following RecMetric subclasses are not covered by backward "
                f"compatibility tests: {sorted(missing_metrics)}.\n\n"
                f"To fix this:\n"
                f"1. Add a _METRIC_SPECS row. The check runs from the table, "
                f"so the row is the whole registration.\n"
                f"2. Run with --update-golden to write its entry.\n\n"
                f"If the metric should be excluded, add it to EXCLUDED_METRICS with a reason."
            )

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "concurrent.futures._base.Future is type but not a class",
    )
    def test_all_rec_metric_modules_are_covered(self) -> None:
        """Deleting an id fails, but never adding one does not.

        The orphan check only compares golden entries to the table, so a
        subclass that was never enrolled leaves both sides agreeing.
        """
        # Compared as classes, not names, so two classes sharing a __name__
        # cannot satisfy each other. Names are formatted for the message only.
        discovered_modules: Set[Type[torch.nn.Module]] = set(
            _discover_subclasses(RecMetricModule)
        )

        covered_modules: Set[Type[torch.nn.Module]] = {
            case.expected_class
            for case in _SCHEMA_CASES
            if issubclass(case.expected_class, RecMetricModule)
            and case.expected_class is not RecMetricModule
        }

        self.assertEqual(
            covered_modules - discovered_modules,
            set(),
            "_MODULE_CASES names classes that discovery does not find",
        )

        missing_modules = discovered_modules - covered_modules

        if missing_modules:
            names = sorted(f"{c.__module__}.{c.__qualname__}" for c in missing_modules)
            self.fail(
                f"The following RecMetricModule subclasses are not covered by "
                f"backward compatibility tests: {names}.\n\n"
                f"To fix this:\n"
                f"1. Add a _MODULE_CASES row with a snake_case stable_id and a "
                f"builder. The row is the whole registration.\n"
                f"2. Run with --update-golden to write its entry.\n\n"
                f"There is no exclusion list; add one if a module must stay out."
            )


# Cross-config state_dict tests: detect params whose value changes the
# state_dict keys, and how a checkpoint loads across them. New
# conditional-state params must be added to KNOWN_CONDITIONAL_STATE and
# CROSS_CONFIG_LOAD_OUTCOMES.

_BATCH_SIZE_STAGES_ALTERNATIVE: List[BatchSizeStage] = [
    BatchSizeStage(batch_size=256, max_iters=1),
    BatchSizeStage(batch_size=512, max_iters=None),
]

_BASE_RECMETRIC_PARAMS: Set[str] = {
    "self",
    "args",
    "kwargs",
    "world_size",
    "my_rank",
    "batch_size",
    "tasks",
    "compute_mode",
    "window_size",
    "fused_update_limit",
    "compute_on_all_ranks",
    "should_validate_update",
    "process_group",
    "enable_pt2_compile",
    "should_clone_update_inputs",
}

_BASE_COMPUTATION_PARAMS: Set[str] = {
    "self",
    "args",
    "kwargs",
    "my_rank",
    "batch_size",
    "n_tasks",
    "tasks",
    "window_size",
    "compute_on_all_ranks",
    "should_validate_update",
    "compute_mode",
    "process_group",
    "fused_update_limit",
    "allow_missing_label_with_zero_weight",
    "session_metric_def",
}

_PARAM_ALTERNATIVES: Dict[str, List[Any]] = {
    "batch_size_stages": [_BATCH_SIZE_STAGES_ALTERNATIVE],
    "description": ["test_description"],
    "is_negative_task_mask": [[True]],
    # One name, matching the default num_labels=1. Two names build and write
    # keys but cannot take a batch.
    "label_names": [["label_a"]],
    # default + 1.0 is 1.0, which collides with max_prediction and trips the
    # min < max check, so the auto-generated value is never usable.
    "min_prediction": [0.1],
    "number_of_classes": [5],
    "pairwise_weight_key": ["pairwise_weight"],
    "score_key": ["score"],
}


def _get_metric_specific_params(
    metric_cls: Type[RecMetric],
) -> Dict[str, inspect.Parameter]:
    """Get non-base params from metric and computation class signatures."""
    params: Dict[str, inspect.Parameter] = {}

    for name, param in inspect.signature(metric_cls.__init__).parameters.items():
        if name not in _BASE_RECMETRIC_PARAMS:
            params[name] = param

    comp_cls = getattr(metric_cls, "_computation_class", None)
    if comp_cls is not None:
        for name, param in inspect.signature(comp_cls.__init__).parameters.items():
            if name not in _BASE_COMPUTATION_PARAMS and name not in params:
                params[name] = param

    return params


# The extra kwargs a metric needs before it will construct. Without an entry the
# probe cannot build it, and the param is filed unprobed with nothing reporting it.
_CONSTRUCTION_KWARGS: Dict[str, Dict[str, Any]] = {
    # Its computation requires number_of_classes at construction.
    "MulticlassRecallMetric": {"number_of_classes": 3},
    # Its computation rejects any task without a tensor_name.
    "TensorWeightedAvgMetric": {"use_tensor_task": True},
}


def _construction_kwargs(metric_cls: Type[RecMetric]) -> Dict[str, Any]:
    return _CONSTRUCTION_KWARGS.get(metric_cls.__name__, {})


def _generate_alternatives(
    param: inspect.Parameter,
    baseline: Any = None,
) -> List[Any]:
    """Auto-generate alternative values for a param based on its default.

    A required param has no signature default, so the caller can supply the
    value its fixture builds with instead. Without that, every required param
    reads as unprobeable even when varying it is trivial.
    """
    name = param.name
    default = param.default

    if name in _PARAM_ALTERNATIVES:
        return _PARAM_ALTERNATIVES[name]

    if default is inspect.Parameter.empty:
        default = baseline

    if default is inspect.Parameter.empty or default is None:
        return []

    if isinstance(default, bool):
        return [not default]
    if isinstance(default, int):
        return [default + 1]
    if isinstance(default, float):
        return [default + 1.0]
    if isinstance(default, str):
        return [default + "_alt"]
    return []


# Params that change the state_dict keys. Compared for exact equality, so a
# param that stops changing them must lose its entry here.
KNOWN_CONDITIONAL_STATE: Set[Tuple[str, str]] = {
    ("MSEMetric", "include_r_squared"),
    ("MultiLabelPrecisionMetric", "label_names"),
    ("MultiLabelPrecisionMetric", "num_labels"),
    ("ThroughputMetric", "batch_size_stages"),
    ("TowerQPSMetric", "batch_size_stages"),
}

# Params no probe can settle, each with the reason the probe gives. Safe is
# the default: a param in neither this map nor KNOWN_CONDITIONAL_STATE was
# probed and left the keys alone, so it needs no entry anywhere.
#
# The reason is declared, not just reported. "empty state_dict" means the
# probe ran and found nothing; the others mean it never ran. A param sliding
# between those is a regression from verified to unprobed, and comparing only
# the pairs would not see it.
UNVERIFIABLE_PARAMS: Dict[Tuple[str, str], str] = {
    ("AUCMetric", "apply_bin"): "state_dict is empty under every probed value",
    ("AUCMetric", "grouped_auc"): "state_dict is empty under every probed value",
    ("AUPRCMetric", "grouped_auprc"): "state_dict is empty under every probed value",
    ("AUPRCMetric", "max_prediction"): "state_dict is empty under every probed value",
    ("AUPRCMetric", "min_prediction"): "state_dict is empty under every probed value",
    ("AUPRCMetric", "num_bins"): "state_dict is empty under every probed value",
    ("RAUCMetric", "grouped_rauc"): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "pairwise_weight_key",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "rank_order_label",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "remove_zero_weight_from_pair",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "score_key",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "session_key",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "report_batch_coverage",
    ): "state_dict is empty under every probed value",
    (
        "SessionPairwiseAUCMetric",
        "weight_pairs",
    ): "state_dict is empty under every probed value",
    ("SignedNDCGMetric", "gamma"): "state_dict is empty under every probed value",
    ("SignedNDCGMetric", "k"): "state_dict is empty under every probed value",
    (
        "SignedNDCGMetric",
        "session_key",
    ): "state_dict is empty under every probed value",
}

# How a transfer-learning load goes across each param above, as
# (variant value, default -> variant, variant -> default). The keys must match
# KNOWN_CONDITIONAL_STATE, so a param that starts changing the keys needs a
# declared outcome too.
CROSS_CONFIG_LOAD_OUTCOMES: Dict[Tuple[str, str], Tuple[Any, str, str]] = {
    ("MSEMetric", "include_r_squared"): (True, "loads", "loads"),
    ("MultiLabelPrecisionMetric", "label_names"): (["label_a"], "rejects", "rejects"),
    # Widening loads, leaving the new label's state at its defaults. Narrowing
    # leaves keys nobody claims.
    ("MultiLabelPrecisionMetric", "num_labels"): (2, "loads", "rejects"),
    ("ThroughputMetric", "batch_size_stages"): (
        _BATCH_SIZE_STAGES_ALTERNATIVE,
        "loads",
        "loads",
    ),
    ("TowerQPSMetric", "batch_size_stages"): (
        _BATCH_SIZE_STAGES_ALTERNATIVE,
        "loads",
        "loads",
    ),
}

_THROUGHPUT_COMMON_KWARGS: Dict[str, Any] = {
    "batch_size": 32,
    "world_size": 1,
    "window_seconds": 100,
    "warmup_steps": 10,
}


_cached_recmetric_subclasses: Optional[Set[Type[RecMetric]]] = None


def _discover_subclasses(base: Type[_ModuleT]) -> Set[Type[_ModuleT]]:
    """Every public strict subclass of base in torchrec.metrics.

    A module that would not import used to be skipped in silence. All 51
    modules import today, so a failure here is news rather than noise.
    """
    import importlib
    import pkgutil

    import torchrec.metrics

    subclasses: Set[Type[_ModuleT]] = set()
    failures: List[str] = []
    for _, module_name, _ in pkgutil.iter_modules(torchrec.metrics.__path__):
        try:
            module = importlib.import_module(f"torchrec.metrics.{module_name}")
        except Exception as e:
            failures.append(
                f"  torchrec.metrics.{module_name}: {type(e).__name__}: {e}"
            )
            continue
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, base)
                and attr is not base
                and not attr_name.startswith("_")
            ):
                subclasses.add(attr)

    if failures:
        detail = "\n".join(failures)
        raise RuntimeError(
            f"Could not import every torchrec.metrics module:\n{detail}\n"
            "A module skipped here hides its classes from the coverage checks, "
            "which assert discovery is a subset of the table. Anything that "
            "shrinks discovery makes that assertion easier to satisfy."
        )

    return subclasses


def _discover_all_recmetric_subclasses() -> Set[Type[RecMetric]]:
    global _cached_recmetric_subclasses
    if _cached_recmetric_subclasses is None:
        _cached_recmetric_subclasses = _discover_subclasses(RecMetric)
    return _cached_recmetric_subclasses


def _default_keys(metric_cls: Type[RecMetric]) -> Optional[Set[str]]:
    """The state_dict keys a metric has under its default configuration.

    None when it will not build, which the caller reports as unverifiable.
    """
    try:
        return set(
            build_metric(metric_cls, **_construction_kwargs(metric_cls)).state_dict()
        )
    except (TypeError, ValueError, KeyError, RecMetricException):
        return None


def _recmetric_variant_keys(
    metric_cls: Type[RecMetric], param_name: str, alt_value: Any
) -> Optional[Set[str]]:
    try:
        # Merged, not unpacked twice: the probed param may be the one in the
        # table, and duplicate keyword arguments raise.
        probe_kwargs = {
            **_construction_kwargs(metric_cls),
            param_name: alt_value,
        }
        return set(build_metric(metric_cls, **probe_kwargs).state_dict())
    except (TypeError, ValueError, KeyError, RecMetricException):
        return None


def _throughput_keys(**overrides: Any) -> Optional[Set[str]]:
    try:
        return set(
            ThroughputMetric(**{**_THROUGHPUT_COMMON_KWARGS, **overrides}).state_dict()
        )
    except (TypeError, ValueError, KeyError):
        return None


def _classify_param(
    pair: Tuple[str, str],
    param: inspect.Parameter,
    default_keys: Optional[Set[str]],
    probe: Callable[[str, Any], Optional[Set[str]]],
    conditional: Set[Tuple[str, str]],
    unverifiable: Dict[Tuple[str, str], str],
    baseline: Any = None,
) -> None:
    """File one param into exactly one bucket, or neither when it is safe.

    Probed even when the baseline is empty. An alternative that adds the first
    key is still a change, and skipping the probe would file it as unverifiable
    for good.
    """
    if default_keys is None:
        unverifiable[pair] = "the metric will not build"
        return

    alternatives = _generate_alternatives(param, baseline)
    if not alternatives:
        unverifiable[pair] = "no alternative value to probe with"
        return

    tested_any = False
    for alt_value in alternatives:
        variant_keys = probe(pair[1], alt_value)
        if variant_keys is None:
            continue
        tested_any = True
        if variant_keys != default_keys:
            conditional.add(pair)
            return

    if not tested_any:
        unverifiable[pair] = "no alternative value could be built"
    elif not default_keys:
        unverifiable[pair] = "state_dict is empty under every probed value"


def classify_params() -> Tuple[Set[Tuple[str, str]], Dict[Tuple[str, str], str]]:
    """Probe every metric-specific param once.

    Returns the pairs observed to change the state_dict keys, and the pairs no
    probe can settle mapped to why not. A pair in neither was probed and left
    the keys alone.
    """
    conditional: Set[Tuple[str, str]] = set()
    unverifiable: Dict[Tuple[str, str], str] = {}

    for metric_cls in _discover_all_recmetric_subclasses():
        cls_name = metric_cls.__name__
        default_keys = _default_keys(metric_cls)
        for param_name, param in _get_metric_specific_params(metric_cls).items():
            _classify_param(
                (cls_name, param_name),
                param,
                default_keys,
                partial(_recmetric_variant_keys, metric_cls),
                conditional,
                unverifiable,
            )

    # ThroughputMetric is not a RecMetric, so discovery misses it. Walked the
    # same way rather than varying one argument by hand, so every param of it
    # is classified and not just the one the golden happens to cover.
    throughput_default = _throughput_keys()
    for param_name, param in inspect.signature(
        ThroughputMetric.__init__
    ).parameters.items():
        if param_name == "self":
            continue
        _classify_param(
            ("ThroughputMetric", param_name),
            param,
            throughput_default,
            lambda name, value: _throughput_keys(**{name: value}),
            conditional,
            unverifiable,
            baseline=_THROUGHPUT_COMMON_KWARGS.get(param_name),
        )

    return conditional, unverifiable


class ConditionalStateRegistryTest(unittest.TestCase):

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "concurrent.futures._base.Future is type but not a class",
    )
    def test_param_classification_is_exactly_declared(self) -> None:
        """One probe pass, both maps compared for equality, both directions.

        A param that starts changing the keys has to be declared. One that
        stops has to lose its entry, which an assertIn would never notice.
        The conditional set is compared against the whole declaration, so an
        entry naming a class that no longer exists fails here too.
        """
        observed, unverifiable = classify_params()
        self.assertEqual(observed, KNOWN_CONDITIONAL_STATE)
        # Reasons compared too. A pair whose reason changes has moved between
        # "probed, nothing to see" and "never probed", which the pairs alone
        # would not show.
        self.assertEqual(unverifiable, UNVERIFIABLE_PARAMS)


def _populate(metric: torch.nn.Module) -> None:
    """Feed one real batch. A configuration that cannot take a batch fails
    here."""
    if isinstance(metric, ThroughputMetric):
        metric.update()
        return
    assert isinstance(metric, RecMetric)
    generator = torch.Generator().manual_seed(0)
    size = metric._batch_size
    names = [task.name for task in metric._tasks]

    def binary() -> torch.Tensor:
        return torch.randint(0, 2, (size,), generator=generator).double()

    # Binary predictions suit both probability metrics and the integer-encoded
    # multi-label one, which reads fractional predictions as no label at all.
    metric.update(
        predictions={name: binary() for name in names},
        labels={name: binary() for name in names},
        weights={name: torch.rand(size, generator=generator) for name in names},
    )


# A value no metric state starts at.
_SENTINEL = 17


def _saved_state(src: torch.nn.Module) -> Dict[str, Any]:
    """src's state after one real batch. A tensor the batch left at its initial
    value, such as elapsed time before warmup ends, is set to `_SENTINEL`, so a
    load that skips it cannot match the destination's default."""
    initial = copy.deepcopy(src.state_dict())
    _populate(src)
    state = src.state_dict()
    for key, value in state.items():
        if _same(value, initial[key]):
            value.fill_(_SENTINEL)
    return state


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    # torch.equal compares values across dtypes, so 3 == 3.0 would pass.
    return a.dtype == b.dtype and torch.equal(a, b)


def _build_recmetric(metric_cls: Type[RecMetric], **overrides: Any) -> RecMetric:
    return build_metric(metric_cls, **{**_construction_kwargs(metric_cls), **overrides})


def _build_throughput(**overrides: Any) -> ThroughputMetric:
    return ThroughputMetric(**{**_THROUGHPUT_COMMON_KWARGS, **overrides})


def _builder(cls_name: str) -> Callable[..., torch.nn.Module]:
    if cls_name == "ThroughputMetric":
        return _build_throughput
    metric_cls = next(
        cls for cls in _discover_all_recmetric_subclasses() if cls.__name__ == cls_name
    )
    return partial(_build_recmetric, metric_cls)


class CrossConfigLoadTest(unittest.TestCase):

    @unittest.skipIf(
        sys.version_info < (3, 11),
        "concurrent.futures._base.Future is type but not a class",
    )
    def test_cross_config_loads_are_exactly_declared(self) -> None:
        """Every param that changes the keys must declare how a cross-config
        load goes in both directions, and the observed outcome must match."""
        self.assertEqual(set(CROSS_CONFIG_LOAD_OUTCOMES), KNOWN_CONDITIONAL_STATE)
        for (cls_name, param), (value, to_variant, to_default) in sorted(
            CROSS_CONFIG_LOAD_OUTCOMES.items(), key=lambda item: item[0]
        ):
            with self.subTest(pair=(cls_name, param)):
                build = _builder(cls_name)
                variant = {param: value}
                # Otherwise each load would put a config back into itself.
                self.assertNotEqual(
                    set(build().state_dict()), set(build(**variant).state_dict())
                )
                # Fresh modules per direction: a load mutates its destination.
                with self.subTest(direction="default -> variant"):
                    self._assert_checkpoint_load(build(), build(**variant), to_variant)
                with self.subTest(direction="variant -> default"):
                    self._assert_checkpoint_load(build(**variant), build(), to_default)

    def _assert_checkpoint_load(
        self, src: torch.nn.Module, dst: torch.nn.Module, expected_outcome: str
    ) -> None:
        """Load a populated src into dst the way transfer learning does: a
        checkpoint round trip, then a strict load. "rejects" must fail only on
        keys from the config difference. "loads" must keep the destination's
        keys, restore every shared state, and leave the rest at defaults."""
        self.assertIn(expected_outcome, ("loads", "rejects"))
        buffer = io.BytesIO()
        torch.save(_saved_state(src), buffer)
        buffer.seek(0)
        checkpoint = torch.load(buffer)
        # torchmetrics restores a state by adopting the checkpoint's tensor, so
        # a later in-place change would alter the checkpoint too.
        saved = copy.deepcopy(checkpoint)
        defaults = copy.deepcopy(dst.state_dict())
        # `strict` only decides whether key differences raise. Any other load
        # error still raises.
        incompatible = dst.load_state_dict(checkpoint, strict=False)
        unexpected = set(incompatible.unexpected_keys)
        missing = set(incompatible.missing_keys)
        if expected_outcome == "rejects":
            self.assertTrue(unexpected or missing, "The strict load succeeded.")
            checkpoint_only = set(saved) - set(defaults)
            destination_only = set(defaults) - set(saved)
            # Whatever is left is a key outside the config difference.
            self.assertEqual(unexpected - checkpoint_only, set())
            self.assertEqual(missing - destination_only, set())
            return
        self.assertEqual(unexpected | missing, set(), "A strict load would fail.")
        loaded = dst.state_dict()
        self.assertEqual(set(loaded), set(defaults))
        for key, value in loaded.items():
            if key in saved:
                # A saved value equal to the default would hide a skipped restore.
                self.assertFalse(_same(saved[key], defaults[key]), key)
            want = saved[key] if key in saved else defaults[key]
            self.assertTrue(_same(value, want), key)


def generate_schema_case_entries() -> Dict[str, Dict[str, Any]]:
    """Golden entries for the _SCHEMA_CASES table.

    The comparison path fails rather than writing a missing entry, so this is
    the only way a new case gets one.

    """
    entries: Dict[str, Dict[str, Any]] = {}
    for case in _SCHEMA_CASES:
        if case.key in entries:
            raise ValueError(
                f"Two cases share the key {case.key!r}. One would overwrite "
                "the other's golden entry."
            )
        entries[case.key] = {
            "state_dict_keys": sorted(case.state_dict_keys()),
        }
    return entries


def changed_entries(
    old: Dict[str, Dict[str, Any]], new: Dict[str, Dict[str, Any]]
) -> Dict[str, Tuple[List[str], List[str]]]:
    """For entries both snapshots hold, the state keys regeneration would change.

    Returns key -> (added, removed). Entries missing from either side are
    skipped: a brand-new case has no baseline to break, and a dropped one is
    removed_entries' business.
    """
    changed: Dict[str, Tuple[List[str], List[str]]] = {}
    for golden_key, entry in old.items():
        if golden_key not in new:
            continue
        before = set(entry["state_dict_keys"])
        after = set(new[golden_key]["state_dict_keys"])
        if before != after:
            changed[golden_key] = (sorted(after - before), sorted(before - after))
    return changed


def removed_entries(
    old: Dict[str, Dict[str, Any]], new: Dict[str, Dict[str, Any]]
) -> List[str]:
    """Golden entries that regeneration would drop.

    A renamed metric moves its entry, and the replacement looks brand new, so
    an added key could ride through on the new-entry exemption. Refusing the
    drop is what closes that.
    """
    return sorted(set(old) - set(new))


def update_golden_snapshot(path: Path = GOLDEN_SNAPSHOT_PATH) -> None:
    print("Generating golden snapshot...")
    snapshot = generate_schema_case_entries()

    # Not load_golden_snapshot: an absent file reads as {}, which turns every
    # generated entry into a brand-new one and silences both gates below.
    previous = load_required_golden_snapshot(path)

    dropped = removed_entries(previous, snapshot)
    if dropped:
        raise ValueError(
            f"Regenerating would remove golden entries: {dropped}.\n"
            "If the removal is right, delete those entries from "
            f"{path.name} by hand and run again, in the same "
            "diff that renames or drops the class. The hand edit is the "
            "acknowledgement, and the diff is the record.\n"
            "If it is not right, a case lost its coverage and the table needs "
            "the row back."
        )

    changed = changed_entries(previous, snapshot)
    if changed:
        detail = "\n".join(
            f"  {key}: added {added}, removed {removed}"
            for key, (added, removed) in sorted(changed.items())
        )
        raise ValueError(
            "Regenerating would change the state_dict keys of entries that "
            f"already exist:\n{detail}\n"
            "An added key makes every older checkpoint unloadable, and no "
            "module hook can repair that: the planner rejects the load before "
            "any hook runs. A removed key is still carried by older "
            "checkpoints, and a checkpoint-derived load reads it back and "
            "finds nobody claiming it.\n"
            f"If the change is right, edit those entries in "
            f"{path.name} by hand and run again. The hand edit "
            "is the acknowledgement, and the diff is the record."
        )

    save_golden_snapshot(snapshot, path)
    # Resolved: the path runs through buck-out's link tree, which symlinks back
    # to the source. Printing it unresolved suggests the write went to buck-out.
    print(f"Golden snapshot saved to {path.resolve()}")
    print(f"Total metrics captured: {len(snapshot)}")
    for key in sorted(snapshot.keys()):
        info = snapshot[key]
        print(f"  - {key}: {len(info['state_dict_keys'])} state_dict keys")


if __name__ == "__main__":
    if "--update-golden" in sys.argv or os.environ.get("UPDATE_GOLDEN_SNAPSHOT"):
        if "--update-golden" in sys.argv:
            sys.argv.remove("--update-golden")
        update_golden_snapshot()
    else:
        unittest.main()
