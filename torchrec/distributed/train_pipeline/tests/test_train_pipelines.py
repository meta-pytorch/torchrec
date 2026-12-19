#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import itertools
import os
import unittest
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Generator,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
)
from unittest.mock import MagicMock, patch

import torch
import torchrec.distributed.dist_data as dist_data
import torchrec.distributed.train_pipeline.runtime_forwards as runtime_forwards
from hypothesis import assume, given, settings, strategies as st, Verbosity
from torch import nn, optim
from torch._dynamo.testing import reduce_to_scalar_loss
from torch._dynamo.utils import counters
from torch.autograd import DeviceType
from torch.distributed.fsdp import (
    FSDPModule,
    fully_shard,
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel
from torch.profiler import ProfilerActivity
from torchrec.distributed import DistributedModelParallel
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    EmbeddingTableConfig,
)
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.fp_embeddingbag import (
    FeatureProcessedEmbeddingBagCollectionSharder,
    ShardedFeatureProcessedEmbeddingBagCollection,
)
from torchrec.distributed.model_parallel import DMPCollection
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    row_wise,
    table_wise,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.test_utils.table_config import ManagedCollisionConfig
from torchrec.distributed.test_utils.test_model import (
    ModelInput,
    TestNegSamplingModule,
    TestOverArch,
    TestSparseNN,
)
from torchrec.distributed.test_utils.test_sharding import (
    copy_state_dict,
    TestEBCSharder,
)
from torchrec.distributed.tests.test_fp_embeddingbag_utils import (
    create_module_and_freeze,
)
from torchrec.distributed.train_pipeline.async_optimizer import _AsyncOptimizerRunner
from torchrec.distributed.train_pipeline.batch_attribution import (
    AttributedBatch,
    get_exception_attribution,
)
from torchrec.distributed.train_pipeline.experimental_pipelines import (
    EvalPipelineCPUSparse,
    EvalPipelinePrefetchSparseDist,
    PrefetchTrainPipelineFusedSparseDist,
    TrainEvalHybridPipelineBase,
    TrainPipelinePrefetchEMS,
    TrainPipelineSparseDistBwdOpt,
    TrainPipelineSparseDistOptStash,
    TrainPipelineSparseDistT,
)
from torchrec.distributed.train_pipeline.pec_train_pipeline import TrainPipelinePEC
from torchrec.distributed.train_pipeline.pipeline_context import (
    CPUEmbeddingTrainPipelineContext,
    TrainPipelineContext,
    TrainPipelineContextLite,
)
from torchrec.distributed.train_pipeline.pipeline_stage import (
    PipelineStage,
    SparseDataDistUtil,
    StageOut,
)
from torchrec.distributed.train_pipeline.postproc import PipelinedPostproc
from torchrec.distributed.train_pipeline.runtime_forwards import (
    DistEventReusePipelinedForward,
    EmbeddingPipelinedForward,
    InSyncPrefetchEmbeddingPipelinedForward,
    PipelinedForward,
)
from torchrec.distributed.train_pipeline.tests.test_train_pipelines_base import (
    _FsdpThenDdpWrapper,
    _runner_of,
    split_dtensor_params,
    TrainPipelineSparseDistTestBase,
)
from torchrec.distributed.train_pipeline.train_pipelines import (
    EvalPipelineFusedSparseDist,
    EvalPipelineSparseDist,
    PrefetchTrainPipelineSparseDist,
    StagedTrainPipeline,
    TorchCompileConfig,
    TrainPipeline,
    TrainPipelineBase,
    TrainPipelineFusedSparseDist,
    TrainPipelinePT2,
    TrainPipelineSemiSync,
    TrainPipelineSparseDist,
    TrainPipelineSparseDistCompAutograd,
    TrainPipelineSparseDistLite,
)
from torchrec.distributed.train_pipeline.types import PipelineState
from torchrec.distributed.train_pipeline.utils import (
    _wait_for_batch,
    DataLoadingThread,
    find_ddp_modules,
    get_h2d_func,
)
from torchrec.distributed.types import (
    ModuleSharder,
    ShardingEnv,
    ShardingPlan,
    ShardingType,
)
from torchrec.modules.embedding_configs import DataType, EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.optim.clipping import GradientClippingOptimizer
from torchrec.optim.keyed import (
    CombinedOptimizer,
    KeyedOptimizer,
    KeyedOptimizerWrapper,
)
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.optim.warmup import WarmupOptimizer, WarmupStage
from torchrec.pt2.utils import kjt_for_pt2_tracing
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor, KeyedTensor
from torchrec.streamable import Pipelineable


T = TypeVar("T")

_SUPPORTED_PIPELINES = (
    TrainPipelineBase,
    TrainPipelinePT2,
    TrainPipelineSparseDist,
    TrainPipelineSparseDistLite,
    TrainPipelineFusedSparseDist,
    PrefetchTrainPipelineSparseDist,
    EvalPipelineSparseDist,
    EvalPipelineFusedSparseDist,
    TrainPipelineSparseDistCompAutograd,
    StagedTrainPipeline,
    TrainEvalHybridPipelineBase,
    EvalPipelineCPUSparse,
    TrainPipelineSparseDistBwdOpt,
    TrainPipelineSparseDistOptStash,
    TrainPipelinePrefetchEMS,
    EvalPipelinePrefetchSparseDist,
    PrefetchTrainPipelineFusedSparseDist,
)

_UNSUPPORTED_PIPELINES = {
    TrainPipelinePEC,
    TrainPipelineSemiSync,
}


def _pipeline_subclasses(cls: Type[Any]) -> Iterator[Type[Any]]:
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _pipeline_subclasses(subclass)


@dataclass
class ModelInputSimple(Pipelineable):
    float_features: torch.Tensor
    label: torch.Tensor

    def to(self, device: torch.device, non_blocking: bool) -> "ModelInputSimple":
        return ModelInputSimple(
            float_features=self.float_features.to(
                device=device, non_blocking=non_blocking
            ),
            label=self.label.to(device=device, non_blocking=non_blocking),
        )

    def record_stream(self, stream: torch.Stream) -> None:
        self.float_features.record_stream(stream)
        self.label.record_stream(stream)


@dataclass
class _ContextualStageOutput(Pipelineable):
    batch: torch.Tensor
    context: TrainPipelineContext

    def to(self, device: torch.device, non_blocking: bool) -> "_ContextualStageOutput":
        return _ContextualStageOutput(
            batch=self.batch.to(device=device, non_blocking=non_blocking),
            context=self.context,
        )

    def record_stream(self, stream: torch.Stream) -> None:
        self.batch.record_stream(stream)


class _FailingBatch(Pipelineable):
    def __init__(self, error: RuntimeError) -> None:
        self.error = error

    def to(
        self,
        device: torch.device,
        non_blocking: bool,
        data_copy_stream: Optional[torch.Stream] = None,
        dense_only: bool = False,
    ) -> "_FailingBatch":
        raise self.error

    def record_stream(self, stream: torch.Stream) -> None:
        pass


class _FailingRecordStreamBatch(Pipelineable):
    def __init__(self, error: RuntimeError) -> None:
        self.error = error

    def to(
        self,
        device: torch.device,
        non_blocking: bool,
        data_copy_stream: Optional[torch.Stream] = None,
    ) -> "_FailingRecordStreamBatch":
        return self

    def record_stream(self, stream: torch.Stream) -> None:
        raise self.error


class _StagedBatch(Pipelineable):
    def __init__(self, index: int) -> None:
        self.index = index

    def to(self, device: torch.device, non_blocking: bool) -> "_StagedBatch":
        return self

    def record_stream(self, stream: torch.Stream) -> None:
        pass


class _FakeStream:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.waited_on: List["_FakeStream"] = []

    def wait_stream(self, stream: "_FakeStream") -> None:
        self.waited_on.append(stream)


class _FakeDeviceModule:
    def __init__(self, current_stream: _FakeStream) -> None:
        self._current_stream = current_stream
        self.Event: Callable[[], _FakeEvent] = _FakeEvent

    def current_stream(self) -> _FakeStream:
        return self._current_stream

    @contextmanager
    def stream(self, _stream: _FakeStream) -> Generator[None, None, None]:
        yield


class _FakeEvent:
    def __init__(self) -> None:
        self.waited_on: List[_FakeStream] = []

    def wait(self, stream: _FakeStream) -> None:
        self.waited_on.append(stream)

    def record(self, _stream: _FakeStream) -> None:
        pass


def _assert_exception_attribution(
    test_case: unittest.TestCase,
    error: RuntimeError,
    operation: str,
    metadata: object,
    batch_index: int,
) -> None:
    attribution = get_exception_attribution(error)
    test_case.assertIsNotNone(attribution)
    assert attribution is not None
    test_case.assertEqual(operation, attribution.operation)
    test_case.assertIs(metadata, attribution.metadata)
    test_case.assertEqual(batch_index, attribution.batch_index)


class _RecordingCalls:
    """Calls `fn` and records the positional arguments of each call."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self._fn = fn
        self.calls: List[Tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self._fn(*args)


class TestModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Linear(10, 1)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self._dummy_setting: str = "dummy"

    def forward(
        self, model_input: ModelInputSimple
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pred = self.model(model_input.float_features)
        loss = self.loss_fn(pred, model_input.label)
        return (loss, pred)


class Tracer(torch.fx.Tracer):
    _leaf_module_names: List[str]

    def __init__(self, leaf_module_names: Optional[List[str]] = None) -> None:
        super().__init__()
        self._leaf_module_names = leaf_module_names or []

    def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
        if module_qualified_name in self._leaf_module_names:
            return True
        return super().is_leaf_module(m, module_qualified_name)


class TrainPipelineCapabilityTest(unittest.TestCase):
    def test_progress_override_requires_explicit_support(self) -> None:
        def overridden_progress(
            _pipeline: object,
            _dataloader_iter: Iterator[Any],
        ) -> Any:
            raise NotImplementedError

        for pipeline_type in _SUPPORTED_PIPELINES:
            with self.subTest(pipeline_type=pipeline_type.__name__):
                inherited_type = type(
                    f"Inherited{pipeline_type.__name__}",
                    (pipeline_type,),
                    {},
                )
                overridden_type = type(
                    f"Overridden{pipeline_type.__name__}",
                    (pipeline_type,),
                    {"progress": overridden_progress},
                )

                inherited_pipeline = object.__new__(inherited_type)
                overridden_pipeline = object.__new__(overridden_type)

                self.assertTrue(inherited_pipeline.supports_batch_attribution)
                self.assertFalse(overridden_pipeline.supports_batch_attribution)

    def test_every_progress_override_declares_attribution_support(self) -> None:
        overrides = {
            pipeline_type
            for pipeline_type in _pipeline_subclasses(TrainPipeline)
            if "progress" in vars(pipeline_type)
            and pipeline_type.__module__.startswith(
                "torchrec.distributed.train_pipeline."
            )
            and ".tests." not in pipeline_type.__module__
        }

        self.assertEqual(
            set(),
            overrides - set(_SUPPORTED_PIPELINES) - _UNSUPPORTED_PIPELINES,
        )

    def test_explicitly_unsupported_pipelines_report_false(self) -> None:
        for pipeline_type in _UNSUPPORTED_PIPELINES:
            with self.subTest(pipeline_type=pipeline_type.__name__):
                pipeline = object.__new__(pipeline_type)
                self.assertFalse(pipeline.supports_batch_attribution)

    def test_semi_sync_is_not_supported(self) -> None:
        for stash_gradients in (False, True):
            with self.subTest(stash_gradients=stash_gradients):
                pipeline = object.__new__(TrainPipelineSemiSync)
                pipeline._stash_gradients = stash_gradients

                self.assertFalse(pipeline.supports_batch_attribution)
                self.assertIsNone(pipeline._get_optimizer_context())


class TrainPipelineBaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined(self) -> None:
        model_cpu = TestModule()
        model_gpu = TestModule().to(self.device)
        model_gpu.load_state_dict(model_cpu.state_dict())
        optimizer_cpu = optim.SGD(model_cpu.model.parameters(), lr=0.01)
        optimizer_gpu = optim.SGD(model_gpu.model.parameters(), lr=0.01)
        data = [
            ModelInputSimple(
                float_features=torch.rand((10,)),
                label=torch.randint(2, (1,), dtype=torch.float32),
            )
            for b in range(5)
        ]
        dataloader = iter(data)
        pipeline = TrainPipelineBase(model_gpu, optimizer_gpu, self.device)

        for batch in data[:-1]:
            optimizer_cpu.zero_grad()
            loss, pred = model_cpu(batch)
            loss.backward()
            optimizer_cpu.step()

            pred_gpu = pipeline.progress(dataloader)

            self.assertEqual(pred_gpu.device, self.device)
            # Results will be close but not exactly equal as one model is on CPU and other on GPU
            # If both were on GPU, the results will be exactly the same
            self.assertTrue(torch.isclose(pred_gpu.cpu(), pred))

    def test_new_dataloader_iterator_resets_pipeline(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        model.eval()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineBase(model, optimizer, device)
        first_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        second_batch = ModelInputSimple(
            float_features=torch.ones(10),
            label=torch.ones(1),
        )
        first_dataloader = iter([first_batch])

        pipeline.progress(first_dataloader)
        with self.assertRaises(StopIteration):
            pipeline.progress(first_dataloader)

        output = pipeline.progress(iter([second_batch]))
        expected_output = model(second_batch.to(device, non_blocking=False))[1]
        self.assertTrue(torch.equal(output, expected_output))

    def test_new_dataloader_iterator_preserves_prefetched_batch(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        model.eval()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineBase(model, optimizer, device)
        prefetched_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        old_dataloader = iter([prefetched_batch, prefetched_batch])
        new_batch = ModelInputSimple(
            float_features=torch.ones(10),
            label=torch.ones(1),
        )
        new_dataloader = iter([new_batch])

        pipeline.progress(old_dataloader)
        prefetched_output = pipeline.progress(new_dataloader)
        new_output = pipeline.progress(new_dataloader)

        expected_prefetched_output = model(
            prefetched_batch.to(device, non_blocking=False)
        )[1]
        expected_new_output = model(new_batch.to(device, non_blocking=False))[1]
        self.assertTrue(torch.equal(prefetched_output, expected_prefetched_output))
        self.assertTrue(torch.equal(new_output, expected_new_output))

    def test_attributed_context_follows_prefetched_batch(self) -> None:
        class ContextRecordingPipeline(
            TrainPipelineBase[ModelInputSimple, torch.Tensor]
        ):
            def __init__(
                self,
                model: torch.nn.Module,
                optimizer: torch.optim.Optimizer,
                device: torch.device,
            ) -> None:
                self.copied_contexts: list[
                    tuple[ModelInputSimple, TrainPipelineContextLite]
                ] = []
                super().__init__(model, optimizer, device)

            def _copy_batch_to_gpu(self, cur_batch: ModelInputSimple) -> None:
                context = self._cur_context
                if context is None:
                    raise AssertionError("batch must have a context before copy")
                self.copied_contexts.append((cur_batch, context))
                super()._copy_batch_to_gpu(cur_batch)

        device = torch.device("cpu")
        model = TestModule().to(device)
        model.eval()
        # Citrine C2: foreach=True for multi-tensor optimizer execution.
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = ContextRecordingPipeline(model, optimizer, device)
        data = [
            ModelInputSimple(
                float_features=torch.full((10,), float(index)),
                label=torch.zeros(1),
            )
            for index in range(2)
        ]
        metadata = [object(), object()]

        dataloader = iter(
            [
                cast(ModelInputSimple, AttributedBatch(batch, batch_metadata))
                for batch, batch_metadata in zip(data, metadata)
            ]
        )
        pipeline.progress(dataloader)
        pipeline.progress(dataloader)

        self.assertEqual(
            [context.index for _, context in pipeline.copied_contexts],
            [0, 1],
        )
        self.assertIs(pipeline.copied_contexts[0][0], data[0])
        self.assertIs(pipeline.copied_contexts[1][0], data[1])
        for batch_metadata, (_, context) in zip(metadata, pipeline.copied_contexts):
            self.assertIs(batch_metadata, context.batch_metadata)
        first_context = pipeline.copied_contexts[0][1]
        self.assertIs(type(first_context), TrainPipelineContextLite)
        self.assertIsNot(first_context, pipeline.copied_contexts[1][1])
        self.assertIsNone(pipeline._cur_context)

        pipeline.reset()
        self.assertIsNone(pipeline._cur_context)
        pipeline.progress(
            iter(
                [
                    ModelInputSimple(
                        float_features=torch.full((10,), 2.0),
                        label=torch.zeros(1),
                    )
                ]
            )
        )
        self.assertIsNot(first_context, pipeline.copied_contexts[-1][1])

    def test_copy_failure_uses_batch_context(self) -> None:
        device = torch.device("cpu")
        metadata = object()
        valid_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )

        for copy_path, preceding_batches, batch_index, current_batch_index in (
            ("connect", [], 0, 0),
            ("progress", [valid_batch], 1, 0),
        ):
            with self.subTest(copy_path=copy_path):
                model = TestModule().to(device)
                model.eval()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = TrainPipelineBase(model, optimizer, device)
                error = RuntimeError("copy failed")
                failing_batch = cast(
                    ModelInputSimple,
                    AttributedBatch(_FailingBatch(error), metadata),
                )

                with self.assertRaises(RuntimeError) as raised:
                    pipeline.progress(iter([*preceding_batches, failing_batch]))

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self,
                    error,
                    "copy_to_device",
                    metadata,
                    batch_index,
                )
                self.assertEqual(
                    current_batch_index,
                    pipeline.get_current_batch_index(),
                )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_record_stream_failure_uses_batch_context(self) -> None:
        metadata = object()
        valid_batch = ModelInputSimple(
            float_features=torch.zeros(10, device=self.device),
            label=torch.zeros(1, device=self.device),
        )

        for wait_path, preceding_batches, progress_calls, batch_index in (
            ("connected", [], 1, 0),
            ("prefetched", [valid_batch], 2, 1),
        ):
            with self.subTest(wait_path=wait_path):
                model = TestModule().to(self.device)
                model.eval()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = TrainPipelineBase(model, optimizer, self.device)
                error = RuntimeError("record_stream failed")
                failing_batch = cast(
                    ModelInputSimple,
                    AttributedBatch(_FailingRecordStreamBatch(error), metadata),
                )
                dataloader = iter([*preceding_batches, failing_batch])

                with self.assertRaises(RuntimeError) as raised:
                    for _ in range(progress_calls):
                        pipeline.progress(dataloader)

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self,
                    error,
                    "wait_for_batch",
                    metadata,
                    batch_index,
                )

    def test_none_batch_has_context_but_exhaustion_does_not(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        # Citrine C2: foreach=True for multi-tensor optimizer execution.
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineBase(model, optimizer, device)

        pipeline._connect(iter([cast(ModelInputSimple, None)]))

        self.assertFalse(pipeline._data_iter_stopped)
        self.assertIsNone(pipeline._cur_batch)
        self.assertIsNotNone(pipeline._cur_context)
        self.assertEqual(
            cast(TrainPipelineContextLite, pipeline._cur_context).index,
            0,
        )

        pipeline.reset()
        pipeline._connect(iter(cast(List[ModelInputSimple], [])))

        self.assertTrue(pipeline._data_iter_stopped)
        self.assertIsNone(pipeline._cur_context)


class TrainPipelinePT2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def gen_eb_conf_list(self, is_weighted: bool = False) -> List[EmbeddingBagConfig]:
        weighted_prefix = "weighted_" if is_weighted else ""

        return [
            EmbeddingBagConfig(
                num_embeddings=256,
                embedding_dim=12,
                name=weighted_prefix + "table_0",
                feature_names=[weighted_prefix + "f0"],
            ),
            EmbeddingBagConfig(
                num_embeddings=256,
                embedding_dim=12,
                name=weighted_prefix + "table_1",
                feature_names=[weighted_prefix + "f1"],
            ),
        ]

    def test_context_per_iteration(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        model.eval()
        # Citrine C2: foreach=True for multi-tensor optimizer execution.
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelinePT2(
            model,
            optimizer,
            device,
            compile_configs=TorchCompileConfig(compile_on_iter=100),
        )
        dataloader = iter(
            [
                ModelInputSimple(
                    float_features=torch.full((10,), float(index)),
                    label=torch.zeros(1),
                )
                for index in range(2)
            ]
        )

        pipeline.progress(dataloader)
        first_context = pipeline._cur_context
        pipeline.progress(dataloader)
        second_context = pipeline._cur_context

        self.assertIsNotNone(first_context)
        self.assertIsNotNone(second_context)
        self.assertIs(type(first_context), TrainPipelineContextLite)
        self.assertIs(type(second_context), TrainPipelineContextLite)
        self.assertIsNot(first_context, second_context)
        self.assertEqual(cast(TrainPipelineContextLite, first_context).index, 0)
        self.assertEqual(cast(TrainPipelineContextLite, second_context).index, 1)

        with self.assertRaises(StopIteration):
            pipeline.progress(dataloader)
        self.assertIsNone(pipeline._cur_batch)
        self.assertIsNone(pipeline._cur_context)

        pipeline.reset()
        self.assertIsNone(pipeline._cur_context)

    def test_context_stays_paired_when_copy_fails(self) -> None:
        class FailingModelInput(ModelInputSimple):
            def to(self, device: torch.device, non_blocking: bool) -> ModelInputSimple:
                raise RuntimeError("copy failed")

        device = torch.device("cpu")
        model = TestModule().to(device)
        # Citrine C2: foreach=True for multi-tensor optimizer execution.
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelinePT2(model, optimizer, device)
        batch = FailingModelInput(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )

        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            pipeline.progress(iter([batch]))

        self.assertIs(pipeline._cur_batch, batch)
        self.assertEqual(
            cast(TrainPipelineContextLite, pipeline._cur_context).index,
            0,
        )

    def test_preprocessing_failure_uses_batch_context(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        error = RuntimeError("preprocessing failed")
        received: list[object] = []

        def fail_preprocessing(batch: ModelInputSimple) -> ModelInputSimple:
            received.append(batch)
            raise error

        pipeline = TrainPipelinePT2(
            model,
            optimizer,
            device,
            compile_configs=TorchCompileConfig(compile_on_iter=100),
            input_transformer=fail_preprocessing,
        )
        batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()

        with self.assertRaises(RuntimeError) as raised:
            pipeline.progress(
                iter([cast(ModelInputSimple, AttributedBatch(batch, metadata))])
            )

        self.assertIs(error, raised.exception)
        self.assertEqual(1, len(received))
        self.assertIsInstance(received[0], ModelInputSimple)
        _assert_exception_attribution(self, error, "preprocessing", metadata, 0)

    def test_copy_failure_uses_batch_attribution(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelinePT2(model, optimizer, device)
        error = RuntimeError("copy failed")
        batch = _FailingBatch(error)
        metadata = object()

        with self.assertRaises(RuntimeError) as raised:
            pipeline.progress(
                iter(
                    [
                        cast(
                            ModelInputSimple,
                            AttributedBatch(batch, metadata),
                        )
                    ]
                )
            )

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(self, error, "copy_to_device", metadata, 0)

    def test_attributed_batch_is_unwrapped_into_context(self) -> None:
        device = torch.device("cpu")
        model = TestModule().to(device)
        model.eval()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelinePT2(
            model,
            optimizer,
            device,
            compile_configs=TorchCompileConfig(compile_on_iter=100),
        )
        batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()

        pipeline.progress(
            iter([cast(ModelInputSimple, AttributedBatch(batch, metadata))])
        )

        self.assertIsInstance(pipeline._cur_batch, ModelInputSimple)
        context = pipeline._cur_context
        self.assertIsNotNone(context)
        assert context is not None
        self.assertIs(metadata, context.batch_metadata)

    def gen_model(
        self, device: torch.device, ebc_list: List[EmbeddingBagConfig]
    ) -> nn.Module:
        class M_ebc(torch.nn.Module):
            def __init__(self, vle: EmbeddingBagCollection) -> None:
                super().__init__()
                self.model = vle

            def forward(self, x: KeyedJaggedTensor) -> List[JaggedTensor]:
                kt: KeyedTensor = self.model(x)
                # pyrefly: ignore[no-matching-overload]
                # pyre-fixme[7]: Expected `list[JaggedTensor]` but got `list[Tensor]`.
                return list(kt.to_dict().values())

        return M_ebc(
            EmbeddingBagCollection(
                device=device,
                tables=ebc_list,
            )
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined(self) -> None:
        model_cpu = TestModule()
        model_gpu = TestModule().to(self.device)
        model_gpu.load_state_dict(model_cpu.state_dict())
        optimizer_cpu = optim.SGD(model_cpu.model.parameters(), lr=0.01)
        optimizer_gpu = optim.SGD(model_gpu.model.parameters(), lr=0.01)
        data = [
            ModelInputSimple(
                float_features=torch.rand((10,)),
                label=torch.randint(2, (1,), dtype=torch.float32),
            )
            for b in range(5)
        ]
        dataloader = iter(data)
        pipeline = TrainPipelinePT2(model_gpu, optimizer_gpu, self.device)

        for batch in data[:-1]:
            optimizer_cpu.zero_grad()
            loss, pred = model_cpu(batch)
            loss.backward()
            optimizer_cpu.step()

            pred_gpu = pipeline.progress(dataloader)

            self.assertEqual(pred_gpu.device, self.device)
            self.assertTrue(torch.isclose(pred_gpu.cpu(), pred))

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pre_compile_fn(self) -> None:
        model_cpu = TestModule()
        model_gpu = TestModule().to(self.device)
        model_gpu.load_state_dict(model_cpu.state_dict())
        optimizer_gpu = optim.SGD(model_gpu.model.parameters(), lr=0.01)
        data = [
            ModelInputSimple(
                float_features=torch.rand((10,)),
                label=torch.randint(2, (1,), dtype=torch.float32),
            )
            for b in range(5)
        ]

        def pre_compile_fn(model: nn.Module) -> None:
            # pyrefly: ignore[bad-argument-type]
            model._dummy_setting = "dummy modified"

        dataloader = iter(data)
        pipeline = TrainPipelinePT2(
            model_gpu, optimizer_gpu, self.device, pre_compile_fn=pre_compile_fn
        )
        self.assertEqual(model_gpu._dummy_setting, "dummy")
        for _ in range(len(data)):
            pipeline.progress(dataloader)
        self.assertEqual(model_gpu._dummy_setting, "dummy modified")

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_with_input_transformer(self) -> None:
        cpu = torch.device("cpu:0")
        eb_conf_list = self.gen_eb_conf_list()
        eb_conf_list_weighted = self.gen_eb_conf_list(is_weighted=True)

        model_cpu = self.gen_model(cpu, eb_conf_list)
        model_gpu = self.gen_model(self.device, eb_conf_list).to(self.device)

        _, local_model_inputs = ModelInput.generate(
            batch_size=10,
            world_size=4,
            num_float_features=8,
            tables=eb_conf_list,
            weighted_tables=eb_conf_list_weighted,
            variable_batch_size=False,
        )

        model_gpu.load_state_dict(model_cpu.state_dict())
        #  `parameters`.
        # pyrefly: ignore[missing-attribute]
        optimizer_cpu = optim.SGD(model_cpu.model.parameters(), lr=0.01)
        #  `parameters`.
        # pyrefly: ignore[missing-attribute]
        optimizer_gpu = optim.SGD(model_gpu.model.parameters(), lr=0.01)

        data = [
            i.idlist_features
            for i in local_model_inputs
            if isinstance(i.idlist_features, KeyedJaggedTensor)
        ]
        dataloader = iter(data)
        pipeline = TrainPipelinePT2(
            model_gpu, optimizer_gpu, self.device, input_transformer=kjt_for_pt2_tracing
        )

        for batch in data[:-1]:
            optimizer_cpu.zero_grad()
            loss, pred = model_cpu(batch)
            loss = reduce_to_scalar_loss(loss)
            loss.backward()
            pred_gpu = pipeline.progress(dataloader)

            self.assertEqual(pred_gpu.device, self.device)
            torch.testing.assert_close(pred_gpu.cpu(), pred)


class TrainPipelineProcessedBatchMetadataTest(unittest.TestCase):
    def test_legacy_subclass_defaults_to_no_batch_attribution_state(self) -> None:
        class LegacyTrainPipeline(TrainPipeline[Pipelineable, object]):
            def __init__(self) -> None:
                pass

            def progress(self, dataloader_iter: Iterator[Pipelineable]) -> object:
                return next(dataloader_iter)

        pipeline = LegacyTrainPipeline()
        self.assertIsNone(pipeline.get_last_processed_batch_metadata())
        self.assertIsNone(pipeline.get_current_batch_index())

    def test_cpu_sparse_attribution_tracks_progress_failure_and_reset(self) -> None:
        model = TestModule()
        # Citrine C2: foreach=True for multi-tensor optimizer execution.
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = EvalPipelineCPUSparse(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        batches = [
            ModelInputSimple(
                float_features=torch.zeros(10),
                label=torch.zeros(1),
            )
            for _ in range(3)
        ]
        first_metadata = object()
        second_metadata = object()
        third_metadata = object()
        initial_batches = iter(
            (
                cast(
                    ModelInputSimple,
                    AttributedBatch(batches[0], first_metadata),
                ),
                cast(
                    ModelInputSimple,
                    AttributedBatch(batches[1], second_metadata),
                ),
            )
        )
        self.assertTrue(pipeline.enqueue_batch(initial_batches))
        self.assertTrue(pipeline.enqueue_batch(initial_batches))
        output = object()
        copy_error = RuntimeError("look-ahead copy failed")

        with (
            patch.object(pipeline, "_dense_forward", return_value=output),
            patch.object(
                pipeline,
                "_copy_to_gpu",
                side_effect=[batches[1], copy_error, batches[2]],
            ),
        ):
            self.assertIs(output, pipeline.progress(iter(())))
            self.assertEqual(0, pipeline.get_current_batch_index())
            self.assertIs(
                first_metadata,
                pipeline.get_last_processed_batch_metadata(),
            )

            self.assertTrue(
                pipeline.enqueue_batch(
                    iter(
                        (
                            cast(
                                ModelInputSimple,
                                AttributedBatch(batches[2], third_metadata),
                            ),
                        )
                    )
                )
            )
            with self.assertRaises(RuntimeError) as raised:
                pipeline.progress(iter(()))

            self.assertIs(copy_error, raised.exception)
            self.assertEqual(1, pipeline.get_current_batch_index())
            self.assertIs(
                first_metadata,
                pipeline.get_last_processed_batch_metadata(),
            )

            self.assertIs(output, pipeline.progress(iter(())))
            self.assertEqual(1, pipeline.get_current_batch_index())
            self.assertIs(
                second_metadata,
                pipeline.get_last_processed_batch_metadata(),
            )
            self.assertIs(output, pipeline.progress(iter(())))
            self.assertEqual(2, pipeline.get_current_batch_index())
            self.assertIs(
                third_metadata,
                pipeline.get_last_processed_batch_metadata(),
            )
            with self.assertRaises(StopIteration):
                pipeline.progress(iter(()))

        self.assertIsNone(pipeline.get_current_batch_index())
        self.assertIs(
            third_metadata,
            pipeline.get_last_processed_batch_metadata(),
        )

        pipeline.reset()
        self.assertIsNone(pipeline.get_current_batch_index())
        self.assertIsNone(pipeline.get_last_processed_batch_metadata())


class TrainPipelineSparseDistBatchContextTest(unittest.TestCase):
    def test_next_batch_returns_raw_batch_for_custom_copy_paths(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineSparseDist(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        raw_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )

        batch = pipeline._next_batch(
            iter([cast(ModelInputSimple, AttributedBatch(raw_batch, object()))])
        )

        self.assertIs(raw_batch, batch)

    def test_metadata_aware_fetch_uses_next_batch_override(self) -> None:
        class NextBatchRecordingPipeline(
            TrainPipelineSparseDist[ModelInputSimple, torch.Tensor]
        ):
            next_batch_calls: int = 0

            def _next_batch(
                self, dataloader_iter: Iterator[ModelInputSimple]
            ) -> Optional[ModelInputSimple]:
                self.next_batch_calls += 1
                return super()._next_batch(dataloader_iter)

        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = NextBatchRecordingPipeline(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        raw_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()

        _, context = pipeline.copy_batch_to_gpu(
            iter([cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))])
        )

        self.assertEqual(1, pipeline.next_batch_calls)
        self.assertIsNotNone(context)
        assert context is not None
        self.assertIs(metadata, context.batch_metadata)

    def test_metadata_aware_fetch_does_not_reuse_exhausted_batch_metadata(
        self,
    ) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineSparseDist(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        raw_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()
        dataloader = iter(
            [cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))]
        )

        first_batch, first_metadata = pipeline._next_batch_with_metadata(dataloader)
        exhausted_batch, exhausted_metadata = pipeline._next_batch_with_metadata(
            dataloader
        )

        self.assertIs(raw_batch, first_batch)
        self.assertIs(metadata, first_metadata)
        self.assertIsNone(exhausted_batch)
        self.assertIsNone(exhausted_metadata)

    def test_copy_stores_metadata_and_returns_raw_batch(self) -> None:
        for pipeline_type in (
            TrainPipelineSparseDist,
            TrainPipelineSemiSync,
            TrainEvalHybridPipelineBase,
        ):
            for enable_inplace_copy_batch in (False, True):
                with self.subTest(
                    pipeline=pipeline_type.__name__,
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                ):
                    model = TestModule()
                    optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                    pipeline = pipeline_type(
                        model,
                        optimizer,
                        device=torch.device("cpu"),
                        enable_inplace_copy_batch=enable_inplace_copy_batch,
                    )
                    if isinstance(pipeline, TrainEvalHybridPipelineBase):
                        pipeline._state = PipelineState.UNKNOWN
                    raw_batch = ModelInputSimple(
                        float_features=torch.zeros(10),
                        label=torch.zeros(1),
                    )
                    metadata = object()
                    dataloader = iter(
                        [cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))]
                    )

                    if enable_inplace_copy_batch:
                        batch, context = pipeline.inplace_copy_batch_to_gpu(dataloader)
                    else:
                        batch, context = pipeline.copy_batch_to_gpu(dataloader)

                    self.assertIsInstance(batch, ModelInputSimple)
                    self.assertIsNotNone(context)
                    assert context is not None
                    self.assertIs(metadata, context.batch_metadata)

    def test_hybrid_cached_batch_keeps_its_metadata(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainEvalHybridPipelineBase(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        raw_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()
        dataloader = iter(
            [cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))]
        )
        pipeline.batches.append(raw_batch)
        pipeline._state = PipelineState.IDLE

        pipeline._prepare_pipeline_step(dataloader)
        batch, context = pipeline.copy_batch_to_gpu(dataloader)

        self.assertIsInstance(batch, ModelInputSimple)
        self.assertIsNotNone(context)
        assert context is not None
        self.assertIs(metadata, context.batch_metadata)

    def test_threaded_copy_stores_metadata_and_returns_raw_batch(self) -> None:
        for enable_inplace_copy_batch in (False, True):
            with self.subTest(enable_inplace_copy_batch=enable_inplace_copy_batch):
                model = TestModule()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = TrainPipelineSparseDistT(
                    model,
                    optimizer,
                    device=torch.device("cpu"),
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                )
                self.addCleanup(pipeline._copy_executor.shutdown)
                raw_batch = ModelInputSimple(
                    float_features=torch.zeros(10),
                    label=torch.zeros(1),
                )
                metadata = object()
                dataloader = iter(
                    [cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))]
                )

                if enable_inplace_copy_batch:
                    batch, context = pipeline.inplace_copy_batch_to_gpu(dataloader)
                else:
                    batch, context = pipeline.copy_batch_to_gpu(dataloader)

                self.assertIsNotNone(batch)
                copied_batch = cast(Future[ModelInputSimple], batch).result()
                self.assertIsInstance(copied_batch, ModelInputSimple)
                self.assertIsNotNone(context)
                assert context is not None
                self.assertIs(metadata, context.batch_metadata)

    def test_cpu_embedding_enqueue_stores_metadata_and_raw_batch(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = EvalPipelineCPUSparse(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        raw_batch = ModelInputSimple(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        metadata = object()

        enqueued = pipeline.enqueue_batch(
            iter([cast(ModelInputSimple, AttributedBatch(raw_batch, metadata))])
        )

        self.assertTrue(enqueued)
        self.assertIs(raw_batch, pipeline.batches[0])
        context = pipeline.contexts[0]
        self.assertIsInstance(context, CPUEmbeddingTrainPipelineContext)
        self.assertIs(metadata, context.batch_metadata)

    def test_cpu_embedding_copy_failure_uses_batch_attribution(self) -> None:
        for enable_inplace_copy_batch in (False, True):
            with self.subTest(enable_inplace_copy_batch=enable_inplace_copy_batch):
                model = TestModule()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = EvalPipelineCPUSparse(
                    model,
                    optimizer,
                    device=torch.device("cpu"),
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                )
                error = RuntimeError("copy failed")
                metadata = object()
                context = CPUEmbeddingTrainPipelineContext(index=7, version=1)
                context.batch_metadata = metadata

                with self.assertRaises(RuntimeError) as raised:
                    pipeline.copy_data_to_gpu(_FailingBatch(error), context)

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self, error, "copy_to_device", metadata, 7
                )

    def test_copy_failure_uses_batch_attribution(self) -> None:
        for enable_inplace_copy_batch in (False, True):
            with self.subTest(enable_inplace_copy_batch=enable_inplace_copy_batch):
                model = TestModule()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = TrainPipelineSparseDist(
                    model,
                    optimizer,
                    device=torch.device("cpu"),
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                )
                error = RuntimeError("copy failed")
                metadata = object()
                dataloader = iter(
                    [
                        cast(
                            _FailingBatch,
                            AttributedBatch(_FailingBatch(error), metadata),
                        )
                    ]
                )

                with self.assertRaises(RuntimeError) as raised:
                    if enable_inplace_copy_batch:
                        pipeline.inplace_copy_batch_to_gpu(dataloader)
                    else:
                        pipeline.copy_batch_to_gpu(dataloader)

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self, error, "copy_to_device", metadata, 0
                )

    def test_raw_copy_failure_is_unchanged(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineSparseDist(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        error = RuntimeError("copy failed")

        with self.assertRaises(RuntimeError) as raised:
            pipeline.copy_batch_to_gpu(iter([_FailingBatch(error)]))

        self.assertIs(error, raised.exception)
        self.assertIsNone(get_exception_attribution(error))

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_inplace_copy_failure_uses_batch_attribution(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineSparseDist(
            model,
            optimizer,
            device=torch.device("cuda", torch.cuda.current_device()),
            enable_inplace_copy_batch=True,
            async_inplace_copy=True,
        )
        self.addCleanup(pipeline._shutdown_async_inplace_copy)
        error = RuntimeError("copy failed")
        metadata = object()
        future_batch, _ = pipeline.inplace_copy_batch_to_gpu(
            iter(
                [
                    cast(
                        _FailingBatch,
                        AttributedBatch(_FailingBatch(error), metadata),
                    )
                ]
            )
        )
        self.assertIsNotNone(future_batch)
        copy_future = cast(Future[_FailingBatch], future_batch)

        with self.assertRaises(RuntimeError) as raised:
            copy_future.result()

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(self, error, "copy_to_device", metadata, 0)

    def test_executor_copy_failure_uses_batch_attribution(self) -> None:
        for enable_inplace_copy_batch in (False, True):
            with self.subTest(enable_inplace_copy_batch=enable_inplace_copy_batch):
                model = TestModule()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = TrainPipelineSparseDistT(
                    model,
                    optimizer,
                    device=torch.device("cpu"),
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                )
                self.addCleanup(pipeline._copy_executor.shutdown)
                error = RuntimeError("copy failed")
                metadata = object()
                dataloader = iter(
                    [
                        cast(
                            _FailingBatch,
                            AttributedBatch(_FailingBatch(error), metadata),
                        )
                    ]
                )
                if enable_inplace_copy_batch:
                    future_batch, _ = pipeline.inplace_copy_batch_to_gpu(dataloader)
                else:
                    future_batch, _ = pipeline.copy_batch_to_gpu(dataloader)
                self.assertIsNotNone(future_batch)
                copy_future = cast(Future[_FailingBatch], future_batch)

                with self.assertRaises(RuntimeError) as raised:
                    copy_future.result()

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self, error, "copy_to_device", metadata, 0
                )

    def test_pipeline_variant_copy_failure_uses_batch_attribution(self) -> None:
        for pipeline_type in (TrainEvalHybridPipelineBase, TrainPipelineSemiSync):
            with self.subTest(pipeline_type=pipeline_type.__name__):
                model = TestModule()
                optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
                pipeline = pipeline_type(
                    model,
                    optimizer,
                    device=torch.device("cpu"),
                )
                error = RuntimeError("copy failed")
                metadata = object()
                pipeline._state = PipelineState.UNKNOWN

                with self.assertRaises(RuntimeError) as raised:
                    pipeline.copy_batch_to_gpu(
                        iter(
                            [
                                cast(
                                    _FailingBatch,
                                    AttributedBatch(_FailingBatch(error), metadata),
                                )
                            ]
                        )
                    )

                self.assertIs(error, raised.exception)
                _assert_exception_attribution(
                    self, error, "copy_to_device", metadata, 0
                )

    def test_record_stream_failure_uses_batch_context(self) -> None:
        error = RuntimeError("record_stream failed")
        metadata = object()
        context = TrainPipelineContextLite(
            index=7,
            batch_metadata=metadata,
        )
        source_stream = _FakeStream(torch.device("cuda"))
        current_stream = _FakeStream(torch.device("cuda"))

        with patch(
            "torchrec.distributed.train_pipeline.utils.torch.get_device_module",
            return_value=_FakeDeviceModule(current_stream),
        ):
            with self.assertRaises(RuntimeError) as raised:
                _wait_for_batch(
                    _FailingRecordStreamBatch(error),
                    cast(torch.Stream, source_stream),
                    context=context,
                )

        self.assertIs(error, raised.exception)
        self.assertEqual(current_stream.waited_on, [source_stream])
        _assert_exception_attribution(self, error, "wait_for_batch", metadata, 7)

    def test_record_stream_failure_without_context_is_unchanged(self) -> None:
        error = RuntimeError("record_stream failed")
        source_stream = _FakeStream(torch.device("cuda"))
        current_stream = _FakeStream(torch.device("cuda"))

        with patch(
            "torchrec.distributed.train_pipeline.utils.torch.get_device_module",
            return_value=_FakeDeviceModule(current_stream),
        ):
            with self.assertRaises(RuntimeError) as raised:
                _wait_for_batch(
                    _FailingRecordStreamBatch(error),
                    cast(torch.Stream, source_stream),
                )

        self.assertIs(error, raised.exception)
        self.assertEqual(current_stream.waited_on, [source_stream])
        self.assertIsNone(get_exception_attribution(error))

    def test_sparse_dist_wait_failure_uses_queued_batch_context(self) -> None:
        model = TestModule()
        optimizer = optim.SGD(model.parameters(), lr=0.01, foreach=True)
        pipeline = TrainPipelineSparseDist(
            model,
            optimizer,
            device=torch.device("cpu"),
        )
        error = RuntimeError("record_stream failed")
        metadata = object()
        context = TrainPipelineContext(
            index=11,
            version=1,
            batch_metadata=metadata,
        )
        source_stream = _FakeStream(torch.device("cuda"))
        current_stream = _FakeStream(torch.device("cuda"))
        pipeline.batches.append(_FailingRecordStreamBatch(error))
        pipeline.contexts.append(context)
        pipeline._data_dist_stream = cast(torch.Stream, source_stream)

        with patch(
            "torchrec.distributed.train_pipeline.utils.torch.get_device_module",
            return_value=_FakeDeviceModule(current_stream),
        ):
            with self.assertRaises(RuntimeError) as raised:
                pipeline._wait_for_batch()

        self.assertIs(error, raised.exception)
        self.assertEqual(current_stream.waited_on, [source_stream])
        _assert_exception_attribution(self, error, "wait_for_batch", metadata, 11)


class TrainPipelineSparseDistTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_feature_processed_ebc(self) -> None:
        # don't need weighted tables here
        self.weighted_tables = []

        sharder = cast(
            ModuleSharder[nn.Module], FeatureProcessedEmbeddingBagCollectionSharder()
        )

        class DummyWrapper(nn.Module):
            def __init__(self, sparse_arch):
                super().__init__()
                self.m = sparse_arch

            def forward(self, model_input) -> Tuple[torch.Tensor, torch.Tensor]:
                return self.m(model_input.idlist_features)

        max_feature_lengths = [10, 10, 12, 12]
        sparse_arch = DummyWrapper(
            create_module_and_freeze(
                tables=self.tables,
                device=self.device,
                use_fp_collection=False,
                max_feature_lengths=max_feature_lengths,
            )
        )
        compute_kernel = EmbeddingComputeKernel.FUSED.value
        module_sharding_plan = construct_module_sharding_plan(
            sparse_arch.m._fp_ebc,
            per_param_sharding={
                "table_0": table_wise(rank=0, compute_kernel=compute_kernel),
                "table_1": table_wise(rank=0, compute_kernel=compute_kernel),
                "table_2": table_wise(rank=0, compute_kernel=compute_kernel),
                "table_3": table_wise(rank=0, compute_kernel=compute_kernel),
            },
            local_size=1,
            world_size=1,
            device_type=self.device.type,
            sharder=sharder,
        )
        sharded_sparse_arch_no_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(self.pg),
            sharders=[sharder],
            device=self.device,
        )

        sharded_sparse_arch_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(self.pg),
            sharders=[sharder],
            device=self.device,
        )

        copy_state_dict(
            sharded_sparse_arch_no_pipeline.state_dict(),
            sharded_sparse_arch_pipeline.state_dict(),
        )

        data = self._generate_data(
            num_batches=5, batch_size=1, max_feature_lengths=max_feature_lengths
        )
        dataloader = iter(data)

        optimizer_no_pipeline = optim.SGD(
            sharded_sparse_arch_no_pipeline.parameters(), lr=0.1
        )
        optimizer_pipeline = optim.SGD(
            sharded_sparse_arch_pipeline.parameters(), lr=0.1
        )

        pipeline = self.pipeline_class(
            sharded_sparse_arch_pipeline,
            optimizer_pipeline,
            self.device,
        )

        for batch in data[:-2]:
            batch = batch.to(self.device)
            optimizer_no_pipeline.zero_grad()
            loss, pred = sharded_sparse_arch_no_pipeline(batch)
            loss.backward()
            optimizer_no_pipeline.step()

            pred_pipeline = pipeline.progress(dataloader)
            torch.testing.assert_close(pred_pipeline.cpu(), pred.cpu(), rtol=0, atol=0)

        self.assertEqual(len(pipeline._pipelined_modules), 1)
        self.assertIsInstance(
            pipeline._pipelined_modules[0],
            ShardedFeatureProcessedEmbeddingBagCollection,
        )

    def _setup_pipeline(
        self,
        sharder: EmbeddingBagCollectionSharder,
        execute_all_batches: bool,
        enable_fsdp: bool = False,
        unsharded_model: Optional[nn.Module] = None,
    ) -> TrainPipelineSparseDist[ModelInput, torch.Tensor]:
        if unsharded_model is None:
            unsharded_model = self._setup_model(enable_fsdp=enable_fsdp)

        distributed_model = DistributedModelParallel(
            unsharded_model,
            env=ShardingEnv.from_process_group(self.pg),
            init_data_parallel=False,
            device=self.device,
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    sharder,
                )
            ],
        )
        optimizer_distributed = KeyedOptimizerWrapper(
            dict(in_backward_optimizer_filter(distributed_model.named_parameters())),
            lambda params: optim.SGD(params, lr=0.1),
        )
        return self.pipeline_class(
            model=distributed_model,
            optimizer=optimizer_distributed,
            device=self.device,
            execute_all_batches=execute_all_batches,
        )

    def _setup_cpu_model_and_opt(self) -> Tuple[TestSparseNN, optim.SGD]:
        cpu_model = TestSparseNN(
            tables=self.tables, weighted_tables=self.weighted_tables
        )
        cpu_optimizer = optim.SGD(cpu_model.parameters(), lr=0.1)
        return cpu_model, cpu_optimizer

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=4, deadline=None)
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.COLUMN_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ]
        ),
        execute_all_batches=st.booleans(),
    )
    def test_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        """
        Checks that pipelined training is equivalent to non-pipelined training.
        """
        self._check_equal_to_non_pipelined(
            sharding_type, kernel_type, execute_all_batches
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_pinned_list_copy(self) -> None:
        """
        With TORCHREC_PINNED_LIST_COPY=1 for the pipeline only, the pipelined
        input dist stages its split tensors in pinned memory, and training still
        matches non-pipelined training with the flag off.
        """
        for sharding_type in (
            ShardingType.TABLE_WISE.value,
            ShardingType.COLUMN_WISE.value,
        ):
            pin_and_move = _RecordingCalls(dist_data._pin_and_move)
            list_to_device = _RecordingCalls(runtime_forwards._list_to_device)
            with (
                self.subTest(sharding_type=sharding_type),
                patch.object(dist_data, "_pin_and_move", pin_and_move),
                patch.object(runtime_forwards, "_list_to_device", list_to_device),
            ):
                self._check_equal_to_non_pipelined(
                    sharding_type,
                    EmbeddingComputeKernel.FUSED.value,
                    execute_all_batches=True,
                    pipelined_env={dist_data.PINNED_LIST_COPY_ENV: "1"},
                )
            # The pipelined forward built its split tensors, and each pinned
            # copy went from the CPU to the training GPU.
            self.assertGreater(len(list_to_device.calls), 0)
            self.assertGreaterEqual(len(pin_and_move.calls), len(list_to_device.calls))
            for tensor, device in pin_and_move.calls:
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(device, self.device)

    def _check_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
        pipelined_env: Optional[Dict[str, str]] = None,
    ) -> None:
        pipelined_env = pipelined_env or {}
        baseline_env = dict.fromkeys(pipelined_env, "0")
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        fused_params = {}
        fused_params_pipelined = {}

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = self.pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=execute_all_batches,
        )
        if not execute_all_batches:
            data = data[:-2]

        for batch in data:
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            with patch.dict(os.environ, baseline_env):
                optim.zero_grad()
                loss, pred = sharded_model(batch)
                loss.backward()
                optim.step()

            # Forward + backward w/ pipelining
            with patch.dict(os.environ, pipelined_env):
                pred_pipeline = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipeline)

        with patch.dict(os.environ, pipelined_env):
            self.assertRaises(StopIteration, pipeline.progress, dataloader)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_dist_event_reuse_equal_to_non_pipelined(self) -> None:
        for sharding_type, async_length_per_key in itertools.product(
            [ShardingType.TABLE_WISE.value, ShardingType.COLUMN_WISE.value],
            ["0", "1"],
        ):
            data = self._generate_data(num_batches=6, batch_size=32)
            dataloader = iter(data)
            model = self._setup_model()
            sharded_model, optim = self._generate_sharded_model_and_optimizer(
                model, sharding_type, EmbeddingComputeKernel.FUSED.value, {}
            )
            (
                sharded_model_pipelined,
                optim_pipelined,
            ) = self._generate_sharded_model_and_optimizer(
                model, sharding_type, EmbeddingComputeKernel.FUSED.value, {}
            )
            copy_state_dict(
                sharded_model.state_dict(), sharded_model_pipelined.state_dict()
            )
            pipeline = self.pipeline_class(
                model=sharded_model_pipelined,
                optimizer=optim_pipelined,
                device=self.device,
            )
            pipeline._pipelined_forward_type = DistEventReusePipelinedForward
            with patch.dict(
                os.environ,
                {"TORCHREC_KJT_ASYNC_LENGTH_PER_KEY": async_length_per_key},
            ):
                for batch in data:
                    batch = batch.to(self.device)
                    optim.zero_grad()
                    loss, pred = sharded_model(batch)
                    loss.backward()
                    optim.step()

                    pred_pipeline = pipeline.progress(dataloader)
                    torch.testing.assert_close(pred, pred_pipeline)
            self.assertTrue(
                all(
                    isinstance(module.forward, DistEventReusePipelinedForward)
                    for module in pipeline._pipelined_modules
                )
            )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=4, deadline=None)
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.COLUMN_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ]
        ),
        execute_all_batches=st.booleans(),
    )
    def test_async_inplace_copy_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        """
        Numerics-parity gate for the background-thread in-place copy
        (``async_inplace_copy``): offloading the H2D copy dispatch to a worker
        thread must produce results identical to non-pipelined training. This
        exercises the cross-thread stream/allocation path that carries the
        silent-corruption risk.
        """
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, {}
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, {}
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = self.pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=execute_all_batches,
            enable_inplace_copy_batch=True,
            async_inplace_copy=True,
        )
        # The async path must be active and must swap in the Future-aware queue.
        self.assertTrue(pipeline._async_inplace_copy)
        self.assertIsNotNone(pipeline._inplace_copy_executor)
        self.assertEqual(type(pipeline.batches).__name__, "FutureDeque")

        if not execute_all_batches:
            data = data[:-2]

        for batch in data:
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            # Forward + backward w/ async in-place-copy pipelining
            pred_pipeline = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipeline)

        self.assertRaises(StopIteration, pipeline.progress, dataloader)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_inplace_copy_setup_and_lifecycle(self) -> None:
        """async_inplace_copy: flag-off is a no-op (plain deque, no worker);
        flag-on swaps in a FutureDeque + a worker that shuts down cleanly and
        idempotently."""
        from torchrec.distributed.train_pipeline.utils import FutureDeque

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )

        # Flag off (even with inplace copy on): plain deque, no executor.
        pipeline_off = self.pipeline_class(
            model=sharded_model,
            optimizer=optim,
            device=self.device,
            enable_inplace_copy_batch=True,
            async_inplace_copy=False,
        )
        self.assertFalse(pipeline_off._async_inplace_copy)
        self.assertIsNone(pipeline_off._inplace_copy_executor)
        self.assertNotIsInstance(pipeline_off.batches, FutureDeque)

        # Flag on: FutureDeque + background worker.
        pipeline_on = self.pipeline_class(
            model=sharded_model,
            optimizer=optim,
            device=self.device,
            enable_inplace_copy_batch=True,
            async_inplace_copy=True,
        )
        self.assertTrue(pipeline_on._async_inplace_copy)
        self.assertIsNotNone(pipeline_on._inplace_copy_executor)
        self.assertIsInstance(pipeline_on.batches, FutureDeque)

        # Explicit shutdown clears the executor and is idempotent (no hang/raise).
        pipeline_on._shutdown_async_inplace_copy()
        self.assertIsNone(pipeline_on._inplace_copy_executor)
        pipeline_on._shutdown_async_inplace_copy()

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(
        sharding_type=st.sampled_from([ShardingType.TABLE_WISE.value]),
        kernel_type=st.sampled_from([EmbeddingComputeKernel.FUSED.value]),
        execute_all_batches=st.booleans(),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=2, deadline=None)
    def test_async_next_batch_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        """Numerics-parity gate for ``async_next_batch`` on every copy path:
        regular copy, sync in-place copy, and async in-place copy. ``next()`` runs off
        the main thread, so this pins that the iterator is still consumed exactly once
        and in order, and that results match non-pipelined training."""
        copy_modes = [
            # (enable_inplace_copy_batch, async_inplace_copy)
            (False, False),
            (True, False),
            (True, True),
        ]
        for enable_inplace_copy_batch, async_inplace_copy in copy_modes:
            with self.subTest(
                enable_inplace_copy_batch=enable_inplace_copy_batch,
                async_inplace_copy=async_inplace_copy,
            ):
                data = self._generate_data(num_batches=12, batch_size=32)
                dataloader = iter(data)

                model = self._setup_model()
                sharded_model, optim = self._generate_sharded_model_and_optimizer(
                    model, sharding_type, kernel_type, {}
                )
                (
                    sharded_model_pipelined,
                    optim_pipelined,
                ) = self._generate_sharded_model_and_optimizer(
                    model, sharding_type, kernel_type, {}
                )
                copy_state_dict(
                    sharded_model.state_dict(), sharded_model_pipelined.state_dict()
                )

                pipeline = self.pipeline_class(
                    model=sharded_model_pipelined,
                    optimizer=optim_pipelined,
                    device=self.device,
                    execute_all_batches=execute_all_batches,
                    enable_inplace_copy_batch=enable_inplace_copy_batch,
                    async_inplace_copy=async_inplace_copy,
                    async_next_batch=True,
                )
                self.assertTrue(pipeline._async_next_batch)

                if not execute_all_batches:
                    data = data[:-2]

                for batch in data:
                    batch = batch.to(self.device)
                    optim.zero_grad()
                    loss, pred = sharded_model(batch)
                    loss.backward()
                    optim.step()

                    pred_pipeline = pipeline.progress(dataloader)
                    torch.testing.assert_close(pred, pred_pipeline)

                self.assertRaises(StopIteration, pipeline.progress, dataloader)
                pipeline._shutdown_async_inplace_copy()

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_next_batch_setup_and_exhaustion(self) -> None:
        """async_next_batch works without async_inplace_copy, keeps exactly one
        fetch in flight, and never calls next() again once the iterator is exhausted,
        even though execute_all_batches keeps enqueueing past the end."""
        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )

        pipeline = self.pipeline_class(
            model=sharded_model,
            optimizer=optim,
            device=self.device,
            enable_inplace_copy_batch=True,
            async_inplace_copy=False,
            async_next_batch=True,
        )
        self.assertTrue(pipeline._async_next_batch)
        self.assertIsNotNone(pipeline._next_batch_fetch_executor)
        self.assertIsNone(pipeline._inplace_copy_executor)
        self.assertIsNone(pipeline._pending_next_batch)

        data = self._generate_data(num_batches=2, batch_size=32)
        next_calls = 0

        def counting_iter() -> Generator[ModelInput, None, None]:
            nonlocal next_calls
            for batch in data:
                next_calls += 1
                yield batch
            next_calls += 1

        it = counting_iter()

        first = pipeline._next_batch(it)
        self.assertIs(first, data[0])
        # One fetch runs ahead while the caller works on the batch just handed back.
        self.assertIsNotNone(pipeline._pending_next_batch)

        self.assertIs(pipeline._next_batch(it), data[1])
        self.assertIsNone(pipeline._next_batch(it))
        self.assertTrue(pipeline._dataloader_exhausted)
        self.assertIsNone(pipeline._pending_next_batch)
        calls_at_exhaustion = next_calls

        for _ in range(3):
            self.assertIsNone(pipeline._next_batch(it))
        self.assertEqual(next_calls, calls_at_exhaustion)

        pipeline._shutdown_async_inplace_copy()

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(execute_all_batches=st.booleans())
    @settings(verbosity=Verbosity.verbose, max_examples=2, deadline=None)
    def test_pipelining_fsdp_pre_trace(self, execute_all_batches: bool) -> None:
        unsharded_model = self._setup_model(enable_fsdp=True)
        leaf_module_names = []
        for i, _ in unsharded_model.named_children():
            leaf_module_names.append(i)
        # Simulate a corner case where we trace into the child module
        # so direct children is not part of the graph. This will break the
        # original pipelining logic, because the leaf module is only the direct
        # children, and when the root node calls directly into child's child.
        # It was broken because the child'child is a FSDP module and it
        # breaks because FSDP is not trace-able
        leaf_module_names.remove("over")
        leaf_module_names.append("over.dhn_arch")
        tracer = Tracer(leaf_module_names=leaf_module_names)
        graph = tracer.trace(unsharded_model)

        traced_model = torch.fx.GraphModule(unsharded_model, graph)
        pipeline = self._setup_pipeline(
            TestEBCSharder(
                sharding_type=ShardingType.TABLE_WISE.value,
                kernel_type=EmbeddingComputeKernel.FUSED.value,
            ),
            execute_all_batches,
            enable_fsdp=True,
            unsharded_model=traced_model,
        )
        cpu_model, cpu_optimizer = self._setup_cpu_model_and_opt()
        data = self._generate_data()

        dataloader = iter(data)
        if not execute_all_batches:
            data = data[:-2]

        for batch in data:
            cpu_optimizer.zero_grad()
            loss, pred = cpu_model(batch)
            loss.backward()
            cpu_optimizer.step()

            pred_gpu = pipeline.progress(dataloader)

            self.assertEqual(len(pipeline._pipelined_modules), 2)
            self.assertEqual(pred_gpu.device, self.device)
            self.assertEqual(pred_gpu.cpu().size(), pred.size())

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_multi_dataloader_pipelining(self) -> None:
        pipeline = self._setup_pipeline(
            sharder=TestEBCSharder(
                sharding_type=ShardingType.TABLE_WISE.value,
                kernel_type=EmbeddingComputeKernel.FUSED.value,
            ),
            execute_all_batches=True,
        )
        cpu_model, cpu_optimizer = self._setup_cpu_model_and_opt()
        data = self._generate_data(num_batches=7)

        cpu_preds = []
        for batch in data:
            cpu_optimizer.zero_grad()
            loss, pred = cpu_model(batch)
            loss.backward()
            cpu_optimizer.step()
            cpu_preds.append(pred)

        dataloaders = [iter(data[:-3]), iter(data[-3:-2]), iter(data[-2:])]
        gpu_preds = []
        for dataloader in dataloaders:
            while True:
                try:
                    pred = pipeline.progress(dataloader)
                    self.assertEqual(pred.device, self.device)
                    self.assertEqual(len(pipeline._pipelined_modules), 2)
                    gpu_preds.append(pred.cpu())
                except StopIteration:
                    break

        self.assertEqual(len(pipeline._pipelined_modules), 2)
        self.assertEqual(len(cpu_preds), len(gpu_preds))
        self.assertTrue(
            all(
                cpu_pred.size() == gpu_pred.size()
                for cpu_pred, gpu_pred in zip(cpu_preds, gpu_preds)
            )
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_custom_fwd(
        self,
    ) -> None:
        data = self._generate_data(
            num_batches=4,
            batch_size=32,
        )
        dataloader = iter(data)

        fused_params_pipelined = {}
        sharding_type = ShardingType.ROW_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value
        sharded_model_pipelined: torch.nn.Module

        model = self._setup_model()

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )

        def custom_model_fwd(
            input: Optional[ModelInput],
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            loss, pred = sharded_model_pipelined(input)
            batch_size = pred.size(0)
            return loss, pred.expand(batch_size * 2, -1)

        # pyrefly: ignore[bad-specialization]
        pipeline = self.pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            custom_model_fwd=custom_model_fwd,
        )

        for _ in data:
            # Forward + backward w/ pipelining
            pred_pipeline = pipeline.progress(dataloader)
            self.assertEqual(pred_pipeline.size(0), 64)


def fp_ebc_rw_sharding_test_runner(
    rank: int,
    world_size: int,
    tables: List[EmbeddingTableConfig],
    weighted_tables: List[EmbeddingTableConfig],
    data: List[Tuple[ModelInput, List[ModelInput]]],
    backend: str = "nccl",
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        assert ctx.pg is not None
        sharder = cast(
            ModuleSharder[nn.Module],
            FeatureProcessedEmbeddingBagCollectionSharder(),
        )

        class DummyWrapper(nn.Module):
            def __init__(self, sparse_arch):
                super().__init__()
                self.m = sparse_arch

            def forward(self, model_input) -> Tuple[torch.Tensor, torch.Tensor]:
                return self.m(model_input.idlist_features)

        max_feature_lengths = [10, 10, 12, 12]
        sparse_arch = DummyWrapper(
            create_module_and_freeze(
                # pyrefly: ignore[bad-argument-type]
                tables=tables,
                device=ctx.device,
                use_fp_collection=False,
                max_feature_lengths=max_feature_lengths,
            )
        )

        # compute_kernel = EmbeddingComputeKernel.FUSED.value
        module_sharding_plan = construct_module_sharding_plan(
            sparse_arch.m._fp_ebc,
            per_param_sharding={
                "table_0": row_wise(),
                "table_1": row_wise(),
                "table_2": row_wise(),
                "table_3": row_wise(),
            },
            world_size=2,
            device_type=ctx.device.type,
            sharder=sharder,
        )
        sharded_sparse_arch_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(ctx.pg),
            sharders=[sharder],
            device=ctx.device,
        )
        sharded_sparse_arch_no_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(ctx.pg),
            sharders=[sharder],
            device=ctx.device,
        )

        batches = []
        for d in data:
            batches.append(d[1][ctx.rank].to(ctx.device))
        dataloader = iter(batches)

        optimizer_no_pipeline = optim.SGD(
            sharded_sparse_arch_no_pipeline.parameters(), lr=0.1
        )
        optimizer_pipeline = optim.SGD(
            sharded_sparse_arch_pipeline.parameters(), lr=0.1
        )

        pipeline = TrainPipelineSparseDist(
            sharded_sparse_arch_pipeline,
            optimizer_pipeline,
            ctx.device,
        )

        for batch in batches[:-2]:
            batch = batch.to(ctx.device)
            optimizer_no_pipeline.zero_grad()
            loss, pred = sharded_sparse_arch_no_pipeline(batch)
            loss.backward()
            optimizer_no_pipeline.step()

            pred_pipeline = pipeline.progress(dataloader)
            torch.testing.assert_close(pred_pipeline.cpu(), pred.cpu())


def async_optimizer_parity_test_runner(
    rank: int,
    world_size: int,
    tables: List[EmbeddingBagConfig],
    weighted_tables: List[EmbeddingBagConfig],
    data: List[Tuple[ModelInput, List[ModelInput]]],
    backend: str = "nccl",
    local_size: Optional[int] = None,
    fsdp1_children: Optional[List[str]] = None,
    fsdp1_use_orig_params: bool = False,
    fsdp2_children: Optional[List[str]] = None,
) -> None:
    """
    With ``fsdp1_children`` or ``fsdp2_children``, those children of the model are
    FSDP1 or FSDP2 units.
    """
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        pg = ctx.pg
        assert pg is not None
        # The same seed on every rank gives every rank the same global model.
        torch.manual_seed(0)
        model = TestSparseNN(
            tables=tables,
            weighted_tables=weighted_tables,
            dense_device=ctx.device,
            sparse_device=ctx.device,
        )
        sharder = cast(
            ModuleSharder[nn.Module],
            TestEBCSharder(
                sharding_type=ShardingType.TABLE_WISE.value,
                kernel_type=EmbeddingComputeKernel.FUSED.value,
            ),
        )

        data_parallel_wrapper: Optional[_FsdpThenDdpWrapper] = None
        if fsdp1_children:
            data_parallel_wrapper = _FsdpThenDdpWrapper(
                fsdp1_children, _fsdp1_orig_params if fsdp1_use_orig_params else _fsdp1
            )
        elif fsdp2_children:
            data_parallel_wrapper = _FsdpThenDdpWrapper(fsdp2_children, _fsdp2)

        def make_pipeline(enable_async_optimizer_step: bool) -> TrainPipelineSparseDist:
            sharded_model = DistributedModelParallel(
                module=copy.deepcopy(model),
                env=ShardingEnv.from_process_group(pg),
                device=ctx.device,
                sharders=[sharder],
                init_data_parallel=False,
                data_parallel_wrapper=data_parallel_wrapper,
            )
            # Copy before data parallelism wraps the model: an FSDP's state dict
            # does not write back to its parameters.
            copy_state_dict(sharded_model.state_dict(), model.state_dict())
            sharded_model.init_data_parallel()
            dense_param_groups = split_dtensor_params(
                dict(in_backward_optimizer_filter(sharded_model.named_parameters()))
            )
            optimizer = optim.Adam(
                [{"params": list(group.values())} for group in dense_param_groups],
                lr=0.01,
                foreach=True,
            )
            return TrainPipelineSparseDist(
                sharded_model,
                optimizer,
                ctx.device,
                enable_async_optimizer_step=enable_async_optimizer_step,
            )

        sync_pipeline = make_pipeline(enable_async_optimizer_step=False)
        async_pipeline = make_pipeline(enable_async_optimizer_step=True)
        batches = [local_inputs[rank].to(ctx.device) for _, local_inputs in data]
        sync_iter, async_iter = iter(batches), iter(batches)
        for _ in batches:
            torch.testing.assert_close(
                async_pipeline.progress(async_iter), sync_pipeline.progress(sync_iter)
            )

        assert len(_runner_of(async_pipeline)._ddp_modules) > 0
        assert _runner_of(async_pipeline)._has_automatic_finalization == bool(
            fsdp1_children
        )
        assert len(_runner_of(async_pipeline)._fsdp2_roots) == len(fsdp2_children or [])
        async_params = dict(async_pipeline._model.named_parameters())
        for name, param in sync_pipeline._model.named_parameters():
            torch.testing.assert_close(async_params[name], param)


class TrainPipelineGPUTest(MultiProcessTestBase):
    def setUp(self, backend: str = "nccl") -> None:
        super().setUp()

        self.pipeline_class = TrainPipelineSparseDist
        num_features = 4
        num_weighted_features = 4
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 100,
                embedding_dim=(i + 1) * 4,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_features)
        ]
        self.weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 100,
                embedding_dim=(i + 1) * 4,
                name="weighted_table_" + str(i),
                feature_names=["weighted_feature_" + str(i)],
            )
            for i in range(num_weighted_features)
        ]

        self.backend = backend
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        if self.backend == "nccl" and self.device == torch.device("cpu"):
            self.skipTest("NCCL not supported on CPUs.")

    def _generate_data(
        self,
        num_batches: int = 5,
        batch_size: int = 1,
        max_feature_lengths: Optional[List[int]] = None,
    ) -> List[Tuple[ModelInput, List[ModelInput]]]:
        return [
            ModelInput.generate(
                tables=self.tables,
                weighted_tables=self.weighted_tables,
                batch_size=batch_size,
                world_size=2,
                num_float_features=10,
                max_feature_lengths=max_feature_lengths,
            )
            for i in range(num_batches)
        ]

    def test_fp_ebc_rw(self) -> None:
        data = self._generate_data(max_feature_lengths=[10, 10, 12, 12])
        self._run_multi_process_test(
            callable=fp_ebc_rw_sharding_test_runner,
            world_size=2,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            data=data,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_async_optimizer_matches_sync_two_ranks(self) -> None:
        # Each rank gets different data, so DDP's all-reduce changes the gradients.
        self._run_multi_process_test(
            callable=async_optimizer_parity_test_runner,
            world_size=2,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            data=self._generate_data(num_batches=10, batch_size=32),
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_async_optimizer_fsdp1_matches_sync_two_ranks(self) -> None:
        # With two ranks, FSDP1 actually reduce-scatters the dense arch's
        # gradients and reshards its params.
        for use_orig_params in [False, True]:
            with self.subTest(use_orig_params=use_orig_params):
                self._run_multi_process_test(
                    callable=async_optimizer_parity_test_runner,
                    world_size=2,
                    tables=self.tables,
                    weighted_tables=self.weighted_tables,
                    data=self._generate_data(num_batches=10, batch_size=32),
                    fsdp1_children=["dense"],
                    fsdp1_use_orig_params=use_orig_params,
                )

    @unittest.skipIf(
        torch.cuda.device_count() < 2,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_async_optimizer_fsdp2_matches_sync_two_ranks(self) -> None:
        # With two ranks, FSDP2 actually reduce-scatters the dense arch's
        # gradients, which the side stream must wait for.
        self._run_multi_process_test(
            callable=async_optimizer_parity_test_runner,
            world_size=2,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            data=self._generate_data(num_batches=10, batch_size=32),
            fsdp2_children=["dense"],
        )


def fp_ebc_jk_disabled_pipelined_test_runner(
    rank: int,
    world_size: int,
    tables: List[EmbeddingBagConfig],
    weighted_tables: List[EmbeddingBagConfig],
    data: List[Tuple[ModelInput, List[ModelInput]]],
    backend: str = "nccl",
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        assert ctx.pg is not None

        sharder = cast(
            ModuleSharder[nn.Module],
            FeatureProcessedEmbeddingBagCollectionSharder(),
        )

        class DummyWrapper(nn.Module):
            def __init__(self, sparse_arch: nn.Module) -> None:
                super().__init__()
                self.m = sparse_arch

            def forward(
                self, model_input: ModelInput
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                return self.m(model_input.idlist_features)

        max_feature_lengths = [10, 10, 12, 12]
        sparse_arch = DummyWrapper(
            create_module_and_freeze(
                tables=tables,
                device=ctx.device,
                use_fp_collection=False,
                max_feature_lengths=max_feature_lengths,
            )
        )

        module_sharding_plan = construct_module_sharding_plan(
            # pyrefly: ignore[bad-argument-type]
            sparse_arch.m._fp_ebc,
            per_param_sharding={
                "table_0": row_wise(),
                "table_1": row_wise(),
                "table_2": table_wise(rank=0),
                "table_3": table_wise(rank=1),
            },
            world_size=2,
            device_type=ctx.device.type,
            sharder=sharder,
        )

        # Test pipelined path with JK disabled
        # Both modify_input_for_feature_processor locations should NOT be called
        with (
            patch(
                "torch._utils_internal.justknobs_check",
                return_value=False,
            ),
            patch(
                "torchrec.distributed.fp_embeddingbag.modify_input_for_feature_processor"
            ) as mock_modify_fp_ebc,
            patch(
                "torchrec.distributed.train_pipeline.utils.torch._utils_internal.justknobs_check",
                return_value=False,
            ),
        ):
            sharded_model_pipeline = DistributedModelParallel(
                module=copy.deepcopy(sparse_arch),
                plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
                env=ShardingEnv.from_process_group(ctx.pg),
                sharders=[sharder],
                device=ctx.device,
            )

            optimizer_pipeline = optim.SGD(sharded_model_pipeline.parameters(), lr=0.1)

            batches = [d[1][ctx.rank].to(ctx.device) for d in data]
            dataloader = iter(batches)

            pipeline = TrainPipelineSparseDist(
                sharded_model_pipeline,
                optimizer_pipeline,
                ctx.device,
            )

            try:
                for _ in range(min(3, len(batches) - 2)):
                    _ = pipeline.progress(dataloader)
            except StopIteration:
                pass

            mock_modify_fp_ebc.assert_not_called()


class TestFeatureProcessorJKDisabledPipelined(MultiProcessTestBase):
    def setUp(self, backend: str = "nccl") -> None:
        super().setUp()

        num_features = 4
        num_weighted_features = 4
        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 100,
                embedding_dim=(i + 1) * 4,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_features)
        ]
        self.weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 100,
                embedding_dim=(i + 1) * 4,
                name="weighted_table_" + str(i),
                feature_names=["weighted_feature_" + str(i)],
            )
            for i in range(num_weighted_features)
        ]

        self.backend = backend
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        if self.backend == "nccl" and self.device == torch.device("cpu"):
            self.skipTest("NCCL not supported on CPUs.")

    def _generate_data(
        self,
        num_batches: int = 5,
        batch_size: int = 1,
        max_feature_lengths: Optional[List[int]] = None,
    ) -> List[Tuple[ModelInput, List[ModelInput]]]:
        return [
            ModelInput.generate(
                tables=self.tables,
                weighted_tables=self.weighted_tables,
                batch_size=batch_size,
                world_size=2,
                num_float_features=10,
                max_feature_lengths=max_feature_lengths,
            )
            for _ in range(num_batches)
        ]

    @unittest.skipIf(
        torch.cuda.device_count() <= 1,
        "Not enough GPUs, this test requires at least two GPUs",
    )
    def test_fp_ebc_jk_disabled_pipelined(self) -> None:
        data = self._generate_data(max_feature_lengths=[10, 10, 12, 12])
        self._run_multi_process_test(
            callable=fp_ebc_jk_disabled_pipelined_test_runner,
            world_size=2,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            data=data,
        )


class TrainPipelineSparseDist2DShardingTest(unittest.TestCase):
    @contextmanager
    def _mocked_pipeline(self, obj: T) -> Generator[T, None, None]:
        disabled_methods = [
            "fill_pipeline",
            "_wait_for_batch",
            "enqueue_batch",
            "dequeue_batch",
            "start_sparse_data_dist",
            "wait_sparse_data_dist",
        ]

        with ExitStack() as stack:
            for method in disabled_methods:
                stack.enter_context(
                    patch.object(obj.__class__, method, return_value=None)
                )
            yield obj

    def test_dmp_collection_sync(self) -> None:
        dmp = MagicMock(spec=DMPCollection)
        dmp.training = True
        dmp.return_value = (
            torch.tensor(0.1, requires_grad=True),
            torch.tensor(2),
        )  # loss, output

        optimizer = MagicMock(spec=torch.optim.Optimizer)
        data_iter = MagicMock()
        mock_data: MagicMock = MagicMock(spec=Pipelineable)

        def _add_context(pipeline: TrainPipelineSparseDist) -> None:
            context = TrainPipelineContext()
            context.index = 10
            for _ in range(3):
                pipeline.batches.append(mock_data)
                pipeline.contexts.append(context)

        # disable
        pipeline = TrainPipelineSparseDist(
            dmp,
            optimizer,
            device=torch.device("cpu"),
            dmp_collection_sync_interval_batches=None,
        )
        _add_context(pipeline)
        with self._mocked_pipeline(pipeline):
            pipeline.progress(data_iter)

        dmp.sync.assert_not_called()

        # enable
        dmp.reset_mock()
        pipeline_with_dmp_sync = TrainPipelineSparseDist(
            dmp,
            optimizer,
            device=torch.device("cpu"),
            dmp_collection_sync_interval_batches=10,
        )
        _add_context(pipeline_with_dmp_sync)
        with self._mocked_pipeline(pipeline_with_dmp_sync):
            pipeline_with_dmp_sync.progress(data_iter)

        dmp.assert_called_once()
        dmp.sync.assert_called_once()

    def test_sync_disabled_if_dmp_collection_is_not_used(self) -> None:
        dmp = MagicMock(spec=DistributedModelParallel)
        dmp.training = True
        dmp.return_value = (
            torch.tensor(0.1, requires_grad=True),
            torch.tensor(2),
        )  # loss, output

        optimizer = MagicMock(spec=torch.optim.Optimizer)
        data_iter = MagicMock()
        mock_data: MagicMock = MagicMock(spec=Pipelineable)

        # set interval but pass in raw DMP
        # interval will be ignored
        pipeline = TrainPipelineSparseDist(
            dmp,
            optimizer,
            device=torch.device("cpu"),
            dmp_collection_sync_interval_batches=10,
        )
        context = TrainPipelineContext()
        context.index = 10
        for _ in range(3):
            pipeline.batches.append(mock_data)
            pipeline.contexts.append(context)
        with self._mocked_pipeline(pipeline):
            # no exception
            pipeline.progress(data_iter)

        dmp.assert_called_once()


class _NoConsumerWaitTrainPipelineSparseDist(TrainPipelineSparseDist):
    """Skips the consumer-stream wait to reproduce the race it prevents."""

    def _wait_for_consumer_streams(self) -> None:
        pass


class TrainPipelineSkipBatchRecordStreamTest(TrainPipelineSparseDistTestBase):
    """`skip_batch_record_stream` replaces the per-tensor batch `record_stream` with
    `_wait_for_consumer_streams` before each batch copy. These tests reproduce the
    block-reuse race on real streams and show the wait prevents it."""

    def _run_stalled_skip_batch_record_stream(
        self, pipeline_class: Type[TrainPipelineSparseDist]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Trains a non-pipelined reference and a ``skip_batch_record_stream`` pipeline
        on the same batches and returns both lists of predictions.

        ``skip_batch_record_stream`` drops the record_stream registrations that keep
        a freed batch block from being reused while the default stream still reads
        it. Stalling the default stream before every step, and comparing only after
        the loop, lets the CPU run steps ahead so the next batch copy lands in the
        freed blocks.
        """
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            skip_batch_record_stream=True,
        )
        self.assertTrue(pipeline._skip_batch_record_stream)

        # The non-pipelined reference syncs the host on the default stream every
        # step, so it runs to completion before the pipelined loop starts.
        preds = []
        for batch in data:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()
            preds.append(pred)

        preds_pipeline = []
        for _ in data:
            torch.cuda._sleep(50_000_000)
            preds_pipeline.append(pipeline.progress(dataloader))

        self.assertRaises(StopIteration, pipeline.progress, dataloader)
        torch.cuda.synchronize(self.device)
        return preds, preds_pipeline

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_skip_batch_record_stream_equal_to_non_pipelined(self) -> None:
        preds, preds_pipeline = self._run_stalled_skip_batch_record_stream(
            TrainPipelineSparseDist
        )
        for pred, pred_pipeline in zip(preds, preds_pipeline):
            torch.testing.assert_close(pred, pred_pipeline)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_skip_batch_record_stream_corrupts_batches_without_consumer_wait(
        self,
    ) -> None:
        """
        Reproduces the race the consumer-stream wait prevents: the same stalled run
        with ``_wait_for_consumer_streams`` overridden to a no-op reads batches that
        the next copy has already overwritten. This also shows the batch
        record_stream registrations really are skipped; with them in place there
        would be no race to observe.
        """
        preds, preds_pipeline = self._run_stalled_skip_batch_record_stream(
            _NoConsumerWaitTrainPipelineSparseDist
        )
        self.assertFalse(
            all(
                torch.equal(pred, pred_pipeline)
                for pred, pred_pipeline in zip(preds, preds_pipeline)
            )
        )

    def _consumer_read_after_block_reuse(
        self,
        pipeline: TrainPipelineSparseDist,
        consumer_stream: torch.cuda.Stream,
        wait_for_consumers: bool,
    ) -> torch.Tensor:
        """
        Allocates a batch tensor on the memcpy stream, reads it on a stalled
        ``consumer_stream``, frees it on the CPU without ``record_stream``, and
        allocates the next batch on the memcpy stream, which reuses the freed block.
        Returns what the consumer read: ones if it read before the reuse, twos if
        the next batch overwrote the block first.
        """
        assert pipeline._memcpy_stream is not None
        memcpy_stream = cast(torch.cuda.Stream, pipeline._memcpy_stream)
        numel = 1 << 20
        with torch.cuda.stream(memcpy_stream):
            batch = torch.ones(numel, device=self.device)
        consumer_stream.wait_stream(memcpy_stream)
        with torch.cuda.stream(consumer_stream):
            torch.cuda._sleep(100_000_000)
            read = batch.clone()
        batch_ptr = batch.data_ptr()
        del batch

        if wait_for_consumers:
            pipeline._wait_for_consumer_streams()
        with torch.cuda.stream(memcpy_stream):
            next_batch = torch.full((numel,), 2.0, device=self.device)
        self.assertEqual(next_batch.data_ptr(), batch_ptr)
        torch.cuda.synchronize(self.device)
        return read

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_wait_for_consumer_streams_orders_batch_block_reuse(self) -> None:
        """
        Stream-level repro on the pipeline's real streams: without the wait, the
        next batch allocation on the memcpy stream overwrites a freed batch block
        before a consumer stream (default or data_dist) reads it; with
        ``_wait_for_consumer_streams`` the consumer reads the original values.
        """
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )
        pipeline = TrainPipelineSparseDist(
            model=sharded_model,
            optimizer=optim,
            device=self.device,
            skip_batch_record_stream=True,
        )
        assert pipeline._data_dist_stream is not None
        data_dist_stream = cast(torch.cuda.Stream, pipeline._data_dist_stream)
        for name, consumer_stream in (
            ("default", torch.cuda.current_stream(self.device)),
            ("data_dist", data_dist_stream),
        ):
            with self.subTest(consumer_stream=name):
                read = self._consumer_read_after_block_reuse(
                    pipeline, consumer_stream, wait_for_consumers=False
                )
                self.assertFalse(torch.equal(read, torch.ones_like(read)))

                read = self._consumer_read_after_block_reuse(
                    pipeline, consumer_stream, wait_for_consumers=True
                )
                torch.testing.assert_close(read, torch.ones_like(read))

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_skip_batch_record_stream_ignored_with_inplace_copy(self) -> None:
        """In-place copy allocates the batch on the consuming stream, so it never
        needs the consumer-stream wait and keeps its own record_stream gate."""
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {},
        )
        pipeline = TrainPipelineSparseDist(
            model=sharded_model,
            optimizer=optim,
            device=self.device,
            enable_inplace_copy_batch=True,
            skip_batch_record_stream=True,
        )
        self.assertFalse(pipeline._skip_batch_record_stream)


class TrainPipelineRecordStreamGateTest(unittest.TestCase):
    """`_wait_for_batch` gates its per-leaf `record_stream` on
    `enable_inplace_copy_batch`.

    The gate is load-bearing in BOTH directions, which is why this pins both:
      - flag on: the batch is allocated on the caller's current stream, which is
        also the stream consuming it here, so the allocator ignores the
        registration. Skipping it is safe and drops one call per leaf tensor.
      - flag off: the destination is allocated on the memcpy stream instead, so
        the batch really is consumed cross-stream and the registration is
        REQUIRED. Turning this into an unconditional skip would be a silent
        use-after-free, not a test failure -- hence the guard.
    """

    def _pipeline(self, enable_inplace_copy_batch: bool) -> TrainPipelineSparseDist:
        dmp = MagicMock(spec=DMPCollection)
        dmp.training = True
        pipeline = TrainPipelineSparseDist(
            dmp,
            MagicMock(spec=torch.optim.Optimizer),
            device=torch.device("cpu"),
            enable_inplace_copy_batch=enable_inplace_copy_batch,
        )
        context = TrainPipelineContext()
        context.index = 0
        pipeline.batches.append(MagicMock(spec=Pipelineable))
        pipeline.contexts.append(context)
        return pipeline

    def test_record_stream_gated_on_inplace_copy(self) -> None:
        for enable_inplace_copy_batch, expected_record_stream in (
            (True, False),
            (False, True),
        ):
            with self.subTest(enable_inplace_copy_batch=enable_inplace_copy_batch):
                pipeline = self._pipeline(enable_inplace_copy_batch)
                with patch(
                    "torchrec.distributed.train_pipeline.train_pipelines._wait_for_batch"
                ) as mock_wait_for_batch:
                    pipeline._wait_for_batch()
                mock_wait_for_batch.assert_called_once()
                self.assertEqual(
                    mock_wait_for_batch.call_args.kwargs["record_stream"],
                    expected_record_stream,
                )


class TrainPipelineAttachDetachTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(
        with_postproc=st.booleans(),
        pipeline_class=st.sampled_from(
            [
                TrainPipelineSparseDist,
                TrainPipelineSemiSync,
            ]
        ),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=4, deadline=None)
    def test_model_detach_during_train(
        self,
        with_postproc: bool,
        pipeline_class: Union[TrainPipelineSparseDist, TrainPipelineSemiSync],
    ) -> None:
        """
        Test the scenario in which:
        1) Model training with pipeline.progress()
        2) Mid-training, model is detached
        3) Check that fwd of detached model is same as non-pipelined model
        4) Pipeline progress() re-attaches the model and we can continue progressing
        """
        num_batches = 7
        batch_size = 32

        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value
        fused_params = {}
        pipelined_forward_type = (
            PipelinedForward
            if pipeline_class == TrainPipelineSparseDist
            else EmbeddingPipelinedForward
        )

        postproc_module = None
        if with_postproc:
            extra_input = ModelInput.generate(
                tables=self.tables,
                weighted_tables=self.weighted_tables,
                batch_size=batch_size,
                world_size=1,
                num_float_features=10,
                randomize_indices=False,
            )[0].to(self.device)

            postproc_module = TestNegSamplingModule(
                extra_input=extra_input,
            )

        model = self._setup_model(postproc_module=postproc_module)

        data = self._generate_data(
            num_batches=num_batches,
            batch_size=batch_size,
        )
        dataloader = iter(data)

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        # pyrefly: ignore[not-callable]
        pipeline = pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            pipeline_postproc=True,
        )

        for i in range(3):
            batch = data[i]
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipelined = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        # Check internal states
        ebcs = [
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.ebc,
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.weighted_ebc,
        ]
        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, pipelined_forward_type)

        if with_postproc:
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                PipelinedPostproc,
            )

        detached_model = pipeline.detach()

        if with_postproc:
            # Check we removed pipelined postproc wrapping after detach
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                TestNegSamplingModule,
            )

        # Check internal states
        for ebc in ebcs:
            self.assertNotIsInstance(ebc.forward, pipelined_forward_type)

        # Check fwd of detached model is same as non-pipelined model
        with torch.no_grad():
            batch = data[3].to(self.device)
            _, detached_out = detached_model(batch)
            _, out = sharded_model(batch)
            torch.testing.assert_close(detached_out, out, rtol=0, atol=0)

        # Check that pipeline re-attaches the model again without issues
        for i in range(3, 7):
            batch = data[i]
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipelined = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, pipelined_forward_type)

        if with_postproc:
            # Check we have pipelined postproc after re-attaching
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                PipelinedPostproc,
            )

        # Check pipeline exhausted
        self.assertRaises(StopIteration, pipeline.progress, dataloader)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(
        with_postproc=st.booleans(),
        pipeline_class=st.sampled_from(
            [
                TrainPipelineSparseDist,
                TrainPipelineSemiSync,
            ]
        ),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=4, deadline=None)
    def test_model_detach_after_train(
        self,
        with_postproc: bool,
        pipeline_class: Union[TrainPipelineSparseDist, TrainPipelineSemiSync],
    ) -> None:
        """
        Test the scenario in which:
        1) Model training with pipeline.progress()
        2) Pipeline exhausts dataloader and raises StopIteration
        4) Model is detached
        5) Check that fwd of detached model is same as non-pipelined model
        6) Pipeline progress() with new dataloader re-attaches model
        """
        num_batches = 7
        batch_size = 32

        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value
        fused_params = {}
        pipelined_forward_type = (
            PipelinedForward
            if pipeline_class == TrainPipelineSparseDist
            else EmbeddingPipelinedForward
        )

        postproc_module = None
        if with_postproc:
            extra_input = ModelInput.generate(
                tables=self.tables,
                weighted_tables=self.weighted_tables,
                batch_size=batch_size,
                world_size=1,
                num_float_features=10,
                randomize_indices=False,
            )[0].to(self.device)

            postproc_module = TestNegSamplingModule(
                extra_input=extra_input,
            )

        model = self._setup_model(postproc_module=postproc_module)

        data = self._generate_data(
            num_batches=num_batches,
            batch_size=batch_size,
        )
        dataloader = iter(data)

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        # pyrefly: ignore[not-callable]
        pipeline = pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            pipeline_postproc=True,
        )

        for i in range(7):
            batch = data[i]
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipelined = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        # Check pipeline exhausted
        self.assertRaises(StopIteration, pipeline.progress, dataloader)

        if with_postproc:
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                PipelinedPostproc,
            )

        detached_model = pipeline.detach()

        if with_postproc:
            # Check we removed pipelined postproc wrapping after detach
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                TestNegSamplingModule,
            )

        # Check internal states
        ebcs = [
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.ebc,
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.weighted_ebc,
        ]
        for ebc in ebcs:
            self.assertNotIsInstance(ebc.forward, pipelined_forward_type)

        # Check fwd of detached model is same as non-pipelined model
        with torch.no_grad():
            for i in range(2):
                batch = data[i].to(self.device)
                _, detached_out = detached_model(batch)
                _, out = sharded_model(batch)
                torch.testing.assert_close(detached_out, out, rtol=0, atol=0)

        # Provide new loaded dataloader and check model is re-attached
        data = self._generate_data(
            num_batches=4,
            batch_size=32,
        )
        dataloader = iter(data)

        for i in range(4):
            batch = data[i]
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipelined = pipeline.progress(dataloader)
            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        if with_postproc:
            self.assertIsInstance(
                # pyrefly: ignore[missing-attribute]
                sharded_model_pipelined.module.postproc_module,
                PipelinedPostproc,
            )

        # Check pipeline exhausted
        self.assertRaises(StopIteration, pipeline.progress, dataloader)


class EmbeddingTrainPipelineTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=8, deadline=None)
    @given(
        start_batch=st.sampled_from([0, 6]),
        stash_gradients=st.booleans(),
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.ROW_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ]
        ),
        zch=st.booleans(),
    )
    def test_equal_to_non_pipelined(
        self,
        start_batch: int,
        stash_gradients: bool,
        sharding_type: str,
        kernel_type: str,
        zch: bool,
    ) -> None:
        """
        Checks that pipelined training is equivalent to non-pipelined training.
        """
        # ZCH only supports row-wise currently
        assume(not zch or (zch and sharding_type != ShardingType.TABLE_WISE.value))
        torch.autograd.set_detect_anomaly(True)
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        fused_params = {
            "stochastic_rounding": False,
        }
        fused_params_pipelined = {
            **fused_params,
        }

        model = self._setup_model(zch=zch)
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = TrainPipelineSemiSync(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            start_batch=start_batch,
            stash_gradients=stash_gradients,
        )

        #  `sparse_forward`.
        # pyrefly: ignore[missing-attribute]
        prior_sparse_out = sharded_model._dmp_wrapped_module.sparse_forward(
            data[0].to(self.device)
        )
        prior_batch = data[0].to(self.device)
        prior_stashed_grads = None
        batch_index = 0
        sparse_out = None
        for batch in data[1:]:
            batch_index += 1
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)

            #  `dense_forward`.
            # pyrefly: ignore[missing-attribute]
            loss, pred = sharded_model._dmp_wrapped_module.dense_forward(
                prior_batch, prior_sparse_out
            )
            if batch_index - 1 >= start_batch:
                #  attribute `sparse_forward`.
                # pyrefly: ignore[missing-attribute]
                sparse_out = sharded_model._dmp_wrapped_module.sparse_forward(batch)

            loss.backward()

            stashed_grads = None
            if batch_index - 1 >= start_batch and stash_gradients:
                stashed_grads = []
                for param in optim.param_groups[0]["params"]:
                    stashed_grads.append(
                        param.grad.clone() if param.grad is not None else None
                    )
                    param.grad = None

            if prior_stashed_grads is not None:
                for param, stashed_grad in zip(
                    optim.param_groups[0]["params"], prior_stashed_grads
                ):
                    param.grad = stashed_grad
            optim.step()
            optim.zero_grad()

            if batch_index - 1 < start_batch:
                #  attribute `sparse_forward`.
                # pyrefly: ignore[missing-attribute]
                sparse_out = sharded_model._dmp_wrapped_module.sparse_forward(batch)

            prior_stashed_grads = stashed_grads
            prior_batch = batch
            prior_sparse_out = sparse_out
            # Forward + backward w/ pipelining
            pred_pipeline = pipeline.progress(dataloader)

            if batch_index >= start_batch:
                self.assertTrue(
                    pipeline.is_semi_sync(), msg="pipeline is not semi_sync"
                )
            else:
                self.assertFalse(pipeline.is_semi_sync(), msg="pipeline is semi_sync")
            self.assertTrue(
                torch.equal(pred, pred_pipeline),
                msg=f"batch {batch_index} doesn't match",
            )

        # one more batch
        pred_pipeline = pipeline.progress(dataloader)
        self.assertRaises(StopIteration, pipeline.progress, dataloader)


class PrefetchTrainPipelineSparseDistTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=4, deadline=None)
    @given(
        execute_all_batches=st.booleans(),
        weight_precision=st.sampled_from(
            [
                DataType.FP16,
                DataType.FP32,
            ]
        ),
        cache_precision=st.sampled_from(
            [
                DataType.FP16,
                DataType.FP32,
            ]
        ),
        load_factor=st.sampled_from(
            [
                0.2,
                0.4,
                0.6,
            ]
        ),
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.ROW_WISE.value,
                ShardingType.COLUMN_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            ]
        ),
    )
    def test_equal_to_non_pipelined(
        self,
        execute_all_batches: bool,
        weight_precision: DataType,
        cache_precision: DataType,
        load_factor: float,
        sharding_type: str,
        kernel_type: str,
    ) -> None:
        """
        Checks that pipelined training is equivalent to non-pipelined training.
        """
        mixed_precision: bool = weight_precision != cache_precision
        self._set_table_weights_precision(weight_precision)
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        fused_params = {
            "cache_load_factor": load_factor,
            "cache_precision": cache_precision,
            "stochastic_rounding": False,  # disable non-deterministic behavior when converting fp32<->fp16
        }
        fused_params_pipelined = {
            **fused_params,
            "prefetch_pipeline": True,
        }

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = PrefetchTrainPipelineSparseDist(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=execute_all_batches,
        )

        if not execute_all_batches:
            data = data[:-3]

        for batch in data:
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            # Forward + backward w/ pipelining
            pred_pipeline = pipeline.progress(dataloader)

            if not mixed_precision:
                # Rounding error is expected when using different precisions for weights and cache
                torch.testing.assert_close(pred, pred_pipeline, rtol=0, atol=0)
            else:
                torch.testing.assert_close(pred, pred_pipeline)


class ConvOverArch(TestOverArch):
    """Over arch with a Conv1d between the regroup and the DHN arch.

    Convolution is one of the few ops for which Inductor *chooses* a memory
    layout (channels-last vs contiguous) instead of inheriting its input's, and
    then hardcodes the resulting strides into the generated kernel. That is what
    turns a change in the compiled graph's shape into a hard
    `assert_size_stride` failure rather than a recompile. The default
    `TestOverArch` is pure matmul and never exercises that path.

    The conv is placed downstream of the embedding output so that the tensor
    whose provenance the pipeline changes is the one feeding the layout choice.
    """

    _CONV_CHANNELS = 8

    def __init__(
        self,
        tables: List[EmbeddingBagConfig],
        weighted_tables: List[EmbeddingBagConfig],
        embedding_names: Optional[List[str]] = None,
        device: Optional[torch.device] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(tables, weighted_tables, embedding_names, device, **kwargs)
        # Conv1d does not need the sequence length up front, only the channel
        # count, so the flat feature width stays a forward-time detail.
        self.conv: nn.Module = nn.Conv1d(
            self._CONV_CHANNELS,
            self._CONV_CHANNELS,
            kernel_size=3,
            padding=1,
            device=device,
        )

    def forward(self, dense: torch.Tensor, sparse: KeyedTensor) -> torch.Tensor:
        x = torch.cat([dense] + self.sparse_grouped(sparse), dim=1)
        width = x.size(1)
        pad = -width % self._CONV_CHANNELS
        if pad:
            x = nn.functional.pad(x, (0, pad))
        x = self.conv(x.view(x.size(0), self._CONV_CHANNELS, -1))
        return self.dhn_arch(x.flatten(1)[:, :width])


class PrefetchTrainPipelineFusedSparseDistTest(TrainPipelineSparseDistTestBase):
    _NUM_BATCHES = 12
    _BATCH_SIZE = 32
    _FUSED_PARAMS: dict[str, object] = {"stochastic_rounding": False}

    def _assert_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str = EmbeddingComputeKernel.FUSED.value,
        fused_params: Optional[dict[str, object]] = None,
        model: Optional[nn.Module] = None,
        postproc_module: Optional[nn.Module] = None,
        pipeline_class: Type[PrefetchTrainPipelineSparseDist] = (
            PrefetchTrainPipelineFusedSparseDist
        ),
        compile_over_arch: bool = False,
    ) -> None:
        """Runs the pipeline against a non-pipelined reference and compares predictions.

        Args:
            sharding_type: sharding type for both models.
            kernel_type: compute kernel for both models.
            fused_params: fused params for both models, defaults to `_FUSED_PARAMS`.
                The pipelined model additionally gets `prefetch_pipeline=True`.
            model: unsharded model, defaults to the base class' TestSparseNN.
            postproc_module: postproc module to place in front of the sparse arch.
                Ignored when `model` is given.
            pipeline_class: pipeline under test. Parameterized so the same parity
                gate can be run against PrefetchTrainPipelineSparseDist as a
                control.
            compile_over_arch: wrap the over arch of both models in
                `torch.compile`. Only the dense submodule downstream of the
                embedding output is compiled, mirroring how APS compiles
                individual modules rather than the whole DMP.
        """
        data = self._generate_data(
            num_batches=self._NUM_BATCHES,
            batch_size=self._BATCH_SIZE,
        )
        dataloader = iter(data)

        fused_params = fused_params if fused_params is not None else self._FUSED_PARAMS
        fused_params_pipelined = {**fused_params, "prefetch_pipeline": True}

        if model is None:
            model = self._setup_model(postproc_module=postproc_module)
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        if compile_over_arch:
            # Must happen before the pipeline is constructed: _rewrite_model
            # traces the model to find the modules it will swap forwards on.
            for m in (sharded_model, sharded_model_pipelined):
                # pyrefly: ignore[missing-attribute, bad-argument-type]
                m.module.over = torch.compile(m.module.over, backend="inductor")

        pipeline = pipeline_class(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
        )

        for batch in data:
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            # Forward + backward w/ pipelining
            pred_pipeline = pipeline.progress(dataloader)

            torch.testing.assert_close(pred, pred_pipeline, rtol=0, atol=0)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=3, deadline=None)
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.ROW_WISE.value,
                ShardingType.COLUMN_WISE.value,
            ]
        ),
    )
    def test_equal_to_non_pipelined(self, sharding_type: str) -> None:
        """
        Primary gate: hoisting the lookup out of the forward must not change losses or
        predictions relative to the non-pipelined baseline.
        """
        self._assert_equal_to_non_pipelined(sharding_type=sharding_type)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_uvm_caching(self) -> None:
        """
        The prefetch stage is only a real prefetch for cached kernels: for plain FUSED
        the lookup-level prefetch is filtered out and only the post-prefetch handoff
        happens. This covers the path where the cache is actually populated.
        """
        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.TABLE_WISE.value,
            kernel_type=EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            fused_params={**self._FUSED_PARAMS, "cache_load_factor": 0.4},
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_managed_collision(self) -> None:
        """
        Managed-collision modules make compute_and_output_dist return a 2-tuple of
        awaitables, which exercises the `is_mc_module` branch of the pipelined forward.
        ZCH only supports row-wise sharding.

        The model is built here rather than via `_setup_model(zch=True)`, whose
        `zch_kwargs` are plain dicts that `TestEBCSparseArchZCH` no longer accepts.
        """
        zch_kwargs = {
            table.name: ManagedCollisionConfig(
                mc_type="sort-zch",
                input_hash_size=4000,
            )
            for table in self.tables + self.weighted_tables
        }
        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            dense_device=self.device,
            sparse_device=torch.device("meta"),
            zch_kwargs=zch_kwargs,
        )
        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.ROW_WISE.value,
            model=model,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_postproc(self) -> None:
        """
        The pipeline defaults to pipeline_postproc=True, so a postproc module in front
        of the sparse arch is run one stage ahead.
        """
        # Distinct feature names: TestNegSamplingModule concatenates these onto the
        # batch, and KJT keys have to stay unique.
        extra_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 100,
                embedding_dim=(i + 1) * 4,
                name="extra_table_" + str(i),
                feature_names=["extra_feature_" + str(i)],
            )
            for i in range(2)
        ]
        extra_input = ModelInput.generate(
            tables=extra_tables,
            weighted_tables=[],
            batch_size=self._BATCH_SIZE,
            world_size=1,
            num_float_features=10,
            randomize_indices=False,
        )[0].to(self.device)

        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.TABLE_WISE.value,
            postproc_module=TestNegSamplingModule(extra_input=extra_input),
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_equal_to_non_pipelined_feature_processor(self) -> None:
        """
        Feature-processed EBC is the case TrainPipelineFusedSparseDist cannot handle,
        because it runs the lookup on a stream that is not ordered after the previous
        optimizer. This pipeline runs the lookup on the default stream, so it can.
        """
        # don't need weighted tables here
        self.weighted_tables = []

        sharder = cast(
            ModuleSharder[nn.Module], FeatureProcessedEmbeddingBagCollectionSharder()
        )

        class DummyWrapper(nn.Module):
            def __init__(self, sparse_arch: nn.Module) -> None:
                super().__init__()
                self.m = sparse_arch

            def forward(self, model_input: ModelInput) -> Tuple[
                torch.Tensor,
                torch.Tensor,
            ]:
                return self.m(model_input.idlist_features)

        max_feature_lengths = [10, 10, 12, 12]
        sparse_arch = DummyWrapper(
            create_module_and_freeze(
                tables=self.tables,
                device=self.device,
                use_fp_collection=False,
                max_feature_lengths=max_feature_lengths,
            )
        )
        compute_kernel = EmbeddingComputeKernel.FUSED.value
        module_sharding_plan = construct_module_sharding_plan(
            cast(nn.Module, sparse_arch.m._fp_ebc),
            per_param_sharding={
                table.name: table_wise(rank=0, compute_kernel=compute_kernel)
                for table in self.tables
            },
            local_size=1,
            world_size=1,
            device_type=self.device.type,
            sharder=sharder,
        )
        sharded_sparse_arch_no_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(self.pg),
            sharders=[sharder],
            device=self.device,
        )
        sharded_sparse_arch_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=ShardingPlan({"m._fp_ebc": module_sharding_plan}),
            env=ShardingEnv.from_process_group(self.pg),
            sharders=[sharder],
            device=self.device,
        )
        copy_state_dict(
            sharded_sparse_arch_no_pipeline.state_dict(),
            sharded_sparse_arch_pipeline.state_dict(),
        )

        data = self._generate_data(
            num_batches=5, batch_size=1, max_feature_lengths=max_feature_lengths
        )
        dataloader = iter(data)

        # Citrine C2: use the multi-tensor optimizer implementation.
        optimizer_no_pipeline = optim.SGD(
            sharded_sparse_arch_no_pipeline.parameters(), lr=0.1, foreach=True
        )
        optimizer_pipeline = optim.SGD(
            sharded_sparse_arch_pipeline.parameters(), lr=0.1, foreach=True
        )

        pipeline = PrefetchTrainPipelineFusedSparseDist(
            model=sharded_sparse_arch_pipeline,
            optimizer=optimizer_pipeline,
            device=self.device,
        )

        for batch in data[:-2]:
            batch = batch.to(self.device)
            optimizer_no_pipeline.zero_grad()
            loss, pred = sharded_sparse_arch_no_pipeline(batch)
            loss.backward()
            optimizer_no_pipeline.step()

            pred_pipeline = pipeline.progress(dataloader)
            torch.testing.assert_close(pred_pipeline.cpu(), pred.cpu(), rtol=0, atol=0)

        self.assertEqual(len(pipeline._pipelined_modules), 1)
        self.assertIsInstance(
            pipeline._pipelined_modules[0],
            ShardedFeatureProcessedEmbeddingBagCollection,
        )

    def _setup_pipeline(
        self,
        num_batches: int,
        execute_all_batches: bool = True,
    ) -> Tuple[
        PrefetchTrainPipelineFusedSparseDist,
        Iterator[ModelInput],
        nn.Module,
        optim.Optimizer,
    ]:
        """Builds a table-wise FUSED pipeline and a dataloader over `num_batches`."""
        data = self._generate_data(num_batches=num_batches, batch_size=self._BATCH_SIZE)
        sharded_model, optimizer = self._generate_sharded_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            {**self._FUSED_PARAMS, "prefetch_pipeline": True},
        )
        pipeline = PrefetchTrainPipelineFusedSparseDist(
            model=sharded_model,
            optimizer=optimizer,
            device=self.device,
            execute_all_batches=execute_all_batches,
        )
        return pipeline, iter(data), sharded_model, optimizer

    def _count_outputs_until_exhausted(
        self, num_batches: int, execute_all_batches: bool
    ) -> int:
        """Runs a pipeline to exhaustion and returns how many outputs it produced."""
        pipeline, dataloader, _, _ = self._setup_pipeline(
            num_batches, execute_all_batches=execute_all_batches
        )
        num_outputs = 0
        while True:
            try:
                pipeline.progress(dataloader)
            except StopIteration:
                return num_outputs
            num_outputs += 1

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_wait_failure_uses_current_batch_context(self) -> None:
        pipeline, dataloader, _, _ = self._setup_pipeline(num_batches=4)
        pipeline.fill_pipeline(dataloader)
        context = pipeline.contexts[0]
        metadata = object()
        context.batch_metadata = metadata
        batch = pipeline.batches[0]
        self.assertIsNotNone(batch)
        assert batch is not None
        error = RuntimeError("record_stream failed")

        with (
            patch.object(type(batch), "record_stream", side_effect=error),
            self.assertRaises(RuntimeError) as raised,
        ):
            pipeline.progress(dataloader)

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(
            self,
            error,
            "wait_for_batch",
            metadata,
            cast(int, context.index),
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pipeline_drain(self) -> None:
        """
        A dataloader with N batches yields exactly N outputs, then StopIteration. The
        last two iterations run with fewer than 3 batches in flight, which is where a
        missing len() guard would surface as a KeyError on the post-prefetch dicts.
        """
        num_batches = 6
        self.assertEqual(
            self._count_outputs_until_exhausted(num_batches, execute_all_batches=True),
            num_batches,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pipeline_drop_in_flight_batches(self) -> None:
        """
        With `execute_all_batches` off the pipeline stops as soon as the dataloader is
        exhausted, dropping the 2 batches still in flight rather than draining them.
        """
        num_batches = 6
        self.assertEqual(
            self._count_outputs_until_exhausted(num_batches, execute_all_batches=False),
            num_batches - 2,
        )

    def _record_stage_order(
        self, pipeline: PrefetchTrainPipelineFusedSparseDist
    ) -> List[Tuple[str, Optional[int]]]:
        """Shadows each stage method with a wrapper that records what it ran on.

        Every stage takes the context of the batch it acts on, and a context's
        `index` is that batch's position in the dataloader, so recording the pair
        makes visible both the order of the stages and which batch each one is for.
        The returned list is appended to as `progress` runs.
        """
        order: List[Tuple[str, Optional[int]]] = []

        def spy(stage: str, method: Callable[..., Any]) -> Callable[..., Any]:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                context = next(a for a in args if isinstance(a, TrainPipelineContext))
                order.append((stage, context.index))
                return method(*args, **kwargs)

            return wrapper

        for stage in (
            "start_embedding_lookup",
            "wait_sparse_data_dist",
            "_prefetch",
            "start_sparse_data_dist",
        ):
            setattr(pipeline, stage, spy(stage, getattr(pipeline, stage)))
        return order

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_stage_order_within_iteration(self) -> None:
        """
        The reordering this pipeline exists for: batch i's embedding lookup is issued
        before batch i+1's `wait_sparse_data_dist`, so the output all2all the forward
        is about to block on claims NCCL channels ahead of the input-dist all2all that
        has a full iteration of slack. The remaining stages keep
        PrefetchTrainPipelineSparseDist's placement.
        """
        pipeline, dataloader, _, _ = self._setup_pipeline(num_batches=8)
        # Two iterations to reach steady state: only with 3 batches in flight does
        # progress reach every stage.
        pipeline.progress(dataloader)
        pipeline.progress(dataloader)

        order = self._record_stage_order(pipeline)
        pipeline.progress(dataloader)

        self.assertIsNotNone(order[0][1])
        batch_i = cast(int, order[0][1])
        self.assertEqual(
            order,
            [
                ("start_embedding_lookup", batch_i),
                ("wait_sparse_data_dist", batch_i + 1),
                ("_prefetch", batch_i + 1),
                ("start_sparse_data_dist", batch_i + 2),
            ],
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_detach_and_reattach_mid_train(self) -> None:
        """
        Unlike the pipeline it derives from, this one re-attaches a detached model at
        the top of `progress` rather than running the stages against unpipelined
        forwards. Detaching mid-train puts the original forwards back, and the next
        `progress` restores the hoisted-lookup ones and resumes at parity.
        """
        num_batches = 8
        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value
        data = self._generate_data(num_batches=num_batches, batch_size=self._BATCH_SIZE)
        dataloader = iter(data)

        model = self._setup_model()
        sharded_model, optimizer = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, self._FUSED_PARAMS
        )
        (
            sharded_model_pipelined,
            optimizer_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model,
            sharding_type,
            kernel_type,
            {**self._FUSED_PARAMS, "prefetch_pipeline": True},
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )
        pipeline = PrefetchTrainPipelineFusedSparseDist(
            model=sharded_model_pipelined,
            optimizer=optimizer_pipelined,
            device=self.device,
            execute_all_batches=True,
        )

        def step(batch: ModelInput) -> None:
            """Advances both models by one batch and asserts they agree."""
            optimizer.zero_grad()
            loss, pred = sharded_model(batch.to(self.device))
            loss.backward()
            optimizer.step()
            torch.testing.assert_close(
                pred, pipeline.progress(dataloader), rtol=0, atol=0
            )

        ebcs = [
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.ebc,
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.weighted_ebc,
        ]

        for batch in data[:3]:
            step(batch)
        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, InSyncPrefetchEmbeddingPipelinedForward)

        detached_model = pipeline.detach()
        for ebc in ebcs:
            self.assertNotIsInstance(
                ebc.forward, InSyncPrefetchEmbeddingPipelinedForward
            )
        with torch.no_grad():
            batch = data[3].to(self.device)
            _, detached_pred = detached_model(batch)
            _, pred = sharded_model(batch)
            torch.testing.assert_close(detached_pred, pred, rtol=0, atol=0)

        # Detach keeps the in-flight batches, so the pipeline resumes at data[3].
        for batch in data[3:]:
            step(batch)
        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, InSyncPrefetchEmbeddingPipelinedForward)
        self.assertRaises(StopIteration, pipeline.progress, dataloader)

    def _assert_compiled_equal_to_non_pipelined(
        self,
        pipeline_class: Type[PrefetchTrainPipelineSparseDist],
    ) -> None:
        """Parity gate with a conv-bearing over arch compiled by the shared helper."""
        # Compile caches are process-global; without this the second arm reuses
        # the first arm's compiled artifacts and the comparison is meaningless.
        torch._dynamo.reset()
        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            dense_device=self.device,
            sparse_device=torch.device("meta"),
            over_arch_clazz=ConvOverArch,
        )
        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.TABLE_WISE.value,
            model=model,
            pipeline_class=pipeline_class,
            compile_over_arch=True,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_compiled_equal_to_non_pipelined(self) -> None:
        """
        The eager parity tests above do not cover PT2: hoisting the embedding
        lookup out of the traced forward changes what the compiled region sees,
        which can leave Inductor's layout plan disagreeing with the tensors it
        actually gets at runtime. On an APS ads model that surfaced as

            assert_tensor_metadata(buf8, (80, 80, 3, 1), (240, 1, 80, 80),
                                   torch.float32,
                                   'torch.ops.aten.convolution_backward.default')
            AssertionError: expected size 80==80, stride 3==1 at dim=1

        in the compiled backward on the first batch.
        """
        self._assert_compiled_equal_to_non_pipelined(
            PrefetchTrainPipelineFusedSparseDist
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_compiled_equal_to_non_pipelined_prefetch_control(self) -> None:
        """
        Control arm for `test_compiled_equal_to_non_pipelined`: identical model,
        sharding and compile setup, run through the pipeline this one derives
        from. A failure here means the compiled setup itself is at fault; a pass
        here alongside a failure there isolates the regression to the hoisted
        lookup.
        """
        self._assert_compiled_equal_to_non_pipelined(PrefetchTrainPipelineSparseDist)

    def test_non_cuda_device_raises(self) -> None:
        """
        The prefetch stage early-returns when there is no data-dist stream, which would
        leave the lookup with no input. Fail loudly at construction instead.
        """
        model = nn.Linear(1, 1)
        with self.assertRaisesRegex(
            RuntimeError,
            "requires a cuda or mtia device",
        ):
            # Citrine C2: use the multi-tensor optimizer implementation.
            PrefetchTrainPipelineFusedSparseDist(
                model=model,
                optimizer=optim.SGD(model.parameters(), lr=0.1, foreach=True),
                device=torch.device("cpu"),
            )


class TrainPipelineSparseDistLiteTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=4, deadline=None)
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.ROW_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED.value,
            ]
        ),
    )
    def test_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
    ) -> None:
        """
        Tests TrainPipelineSparseDistLite with various parameter combinations
        produces same results as non-pipelined execution.
        """
        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        fused_params = {
            "stochastic_rounding": False,
        }

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = TrainPipelineSparseDistLite(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
        )

        for batch in data[:-1]:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipeline = pipeline.progress(dataloader)

            torch.testing.assert_close(pred, pred_pipeline)


class DataLoadingThreadTest(unittest.TestCase):
    def test_copy_failure_is_raised_on_consumer_thread(self) -> None:
        error = RuntimeError("copy failed")

        class FailingBatch(ModelInputSimple):
            def to(
                self,
                device: torch.device,
                non_blocking: bool,
            ) -> ModelInputSimple:
                raise error

        batch = FailingBatch(
            float_features=torch.zeros(10),
            label=torch.zeros(1),
        )
        data_loader = DataLoadingThread(
            torch.device("cpu"),
            iter([batch]),
            True,
        )
        data_loader.start()
        self.addCleanup(data_loader.stop)

        with self.assertRaises(RuntimeError) as raised:
            data_loader.get_next_batch()

        self.assertIs(error, raised.exception)

    def test_fetch_data(self) -> None:
        data = []
        for i in range(7):
            data.append(torch.tensor([i]))
        data_iter = iter(data)
        # pyrefly: ignore[bad-specialization]
        data_loader = DataLoadingThread(torch.device("cpu"), data_iter, True)
        data_loader.start()
        for i in range(7):
            item = data_loader.get_next_batch()
            # pyrefly: ignore[missing-attribute]
            self.assertEqual(item.item(), i)

        self.assertIsNone(data_loader.get_next_batch(False))
        with self.assertRaises(StopIteration):
            data_loader.get_next_batch(True)
        data_loader.stop()

    def test_preserves_metadata_with_raw_copied_batch(self) -> None:
        batch = torch.tensor([1])
        metadata = object()
        data_loader = DataLoadingThread(
            torch.device("cpu"),
            iter([cast(torch.Tensor, AttributedBatch(batch, metadata))]),
            True,
        )
        data_loader.start()

        copied_batch, copied_metadata = data_loader.get_next_batch_with_metadata()

        self.assertIsNotNone(copied_batch)
        assert copied_batch is not None
        self.assertTrue(torch.equal(batch, copied_batch))
        self.assertIs(metadata, copied_metadata)
        data_loader.stop()

    def test_copy_failure_uses_batch_attribution(self) -> None:
        error = RuntimeError("copy failed")
        metadata = object()

        data_loader = DataLoadingThread(
            torch.device("cpu"),
            iter(
                [
                    cast(
                        _FailingBatch,
                        AttributedBatch(_FailingBatch(error), metadata),
                    )
                ]
            ),
            True,
        )
        data_loader.start()
        self.addCleanup(data_loader.stop)

        with self.assertRaises(RuntimeError) as raised:
            data_loader.get_next_batch()

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(self, error, "copy_to_device", metadata, 0)

    def test_second_copy_failure_uses_next_batch_index(self) -> None:
        error = RuntimeError("copy failed")
        metadata = object()

        class SecondCopyFails(Pipelineable):
            copies = 0

            def to(
                self,
                device: torch.device,
                non_blocking: bool,
            ) -> "SecondCopyFails":
                type(self).copies += 1
                if type(self).copies == 2:
                    raise error
                return self

            def record_stream(self, stream: torch.Stream) -> None:
                pass

        data_loader = DataLoadingThread(
            torch.device("cpu"),
            iter(
                [
                    SecondCopyFails(),
                    cast(
                        SecondCopyFails,
                        AttributedBatch(SecondCopyFails(), metadata),
                    ),
                ]
            ),
            True,
        )
        data_loader.start()
        self.addCleanup(data_loader.stop)

        self.assertIsNotNone(data_loader.get_next_batch())
        with self.assertRaises(RuntimeError) as raised:
            data_loader.get_next_batch()

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(self, error, "copy_to_device", metadata, 1)


class EvalPipelineSparseDistTest(unittest.TestCase):
    def test_attributed_batch_metadata_is_bound_to_context(self) -> None:
        metadata = object()
        seen_contexts: List[TrainPipelineContext] = []

        class MockPipeline(EvalPipelineSparseDist):
            def _init_pipelined_modules(
                self,
                batch: Any,
                context: TrainPipelineContext,
                pipelined_forward: Type[PipelinedForward] = PipelinedForward,
            ) -> None:
                seen_contexts.append(context)

        model = MagicMock(side_effect=lambda batch: (None, batch))
        pipeline = MockPipeline(model, MagicMock(), torch.device("cpu"))
        raw_batch = torch.tensor([1])

        output = pipeline.progress(
            iter([cast(torch.Tensor, AttributedBatch(raw_batch, metadata))])
        )

        self.assertTrue(torch.equal(raw_batch, output))
        self.assertEqual(1, len(seen_contexts))
        self.assertIs(metadata, seen_contexts[0].batch_metadata)
        self.assertIs(raw_batch, model.call_args.args[0])

    def test_processing(self) -> None:
        mock_model = MagicMock()

        def model_side_effect(
            item: Pipelineable,
        ) -> Tuple[Optional[Pipelineable], Pipelineable]:
            return (None, item)

        mock_model.side_effect = model_side_effect
        mock_optimizer = MagicMock()

        class MockPipeline(EvalPipelineSparseDist):
            def __init__(self, model, optimizer, device: torch.device) -> None:
                super().__init__(model, optimizer, device)

            # pyrefly: ignore[bad-param-name-override]
            def _init_pipelined_modules(
                self,
                item: Pipelineable,
                context: TrainPipelineContext,
                pipelined_forward: Type[PipelinedForward],
            ) -> None:
                pass

            # pyrefly: ignore [bad-override, bad-param-name-override]
            def _start_sparse_data_dist(
                self, item: Pipelineable, context: TrainPipelineContext
            ) -> None:
                pass

            # pyrefly: ignore[bad-override]
            def _wait_sparse_data_dist(self, context: TrainPipelineContext) -> None:
                pass

        pipeline = MockPipeline(mock_model, mock_optimizer, torch.device("cpu"))

        data = []
        for i in range(7):
            data.append(torch.tensor([i]))
        data_iter = iter(data)

        for i in range(7):
            item = pipeline.progress(data_iter)
            self.assertEqual(item.item(), i)

        self.assertRaises(StopIteration, pipeline.progress, data_iter)

        # A new iterator after exhaustion starts a fresh pass.
        next_iter = iter([torch.tensor([7]), torch.tensor([8])])
        self.assertEqual(pipeline.progress(next_iter).item(), 7)
        self.assertEqual(pipeline.progress(next_iter).item(), 8)
        self.assertRaises(StopIteration, pipeline.progress, next_iter)

    def test_first_batch_input_dist_started_once(self) -> None:
        mock_model = MagicMock(side_effect=lambda item: (None, item))

        class MockPipeline(EvalPipelineSparseDist):
            init_context: Optional[TrainPipelineContext] = None

            # pyrefly: ignore[bad-param-name-override]
            def _init_pipelined_modules(
                self,
                item: Pipelineable,
                context: TrainPipelineContext,
                pipelined_forward: Type[PipelinedForward],
            ) -> None:
                # Like the real implementation, this starts the input dist.
                self.init_context = context
                self.start_sparse_data_dist(item, context)

        pipeline = MockPipeline(mock_model, MagicMock(), torch.device("cpu"))
        data_iter = iter([torch.tensor([0]), torch.tensor([1])])

        with patch.object(pipeline, "start_sparse_data_dist") as start:
            pipeline.progress(data_iter)

        first_batch_starts = [
            c for c in start.call_args_list if c.args[1] is pipeline.init_context
        ]
        self.assertEqual(len(first_batch_starts), 1)


class TrainPipelineResetTest(unittest.TestCase):
    def test_reset_drops_batches_from_previous_iterator(self) -> None:
        for pipeline_cls in (
            TrainPipelineBase,
            TrainPipelineSparseDist,
            EvalPipelineSparseDist,
        ):
            with self.subTest(pipeline=pipeline_cls.__name__):
                model = MagicMock(side_effect=lambda batch: (None, batch))
                model.training = False
                pipeline = pipeline_cls(model, MagicMock(), torch.device("cpu"))
                # The mock model has no sharded modules to rewrite.
                with patch.object(pipeline, "_init_pipelined_modules", create=True):
                    pipeline.progress(iter([torch.tensor([i]) for i in range(4)]))

                    pipeline.reset()
                    new_iter = iter([torch.tensor([10]), torch.tensor([11])])
                    outputs = [pipeline.progress(new_iter).item() for _ in range(2)]

                    self.assertEqual(outputs, [10, 11])
                    with self.assertRaises(StopIteration):
                        pipeline.progress(new_iter)


class StagedTrainPipelineTest(TrainPipelineSparseDistTestBase):
    def test_current_batch_index_is_none_before_progress(self) -> None:
        stage_stream = _FakeStream(torch.device("cpu"))
        compute_stream = _FakeStream(torch.device("cpu"))
        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="identity",
                    runnable=lambda value: value,
                    stream=cast(torch.Stream, stage_stream),
                )
            ],
            compute_stream=cast(torch.Stream, compute_stream),
        )

        self.assertIsNone(pipeline.get_current_batch_index())

    def test_fill_failure_uses_oldest_inflight_batch_index(self) -> None:
        error = RuntimeError("fill stage failed")

        def second_stage(batch: _StagedBatch) -> Optional[_StagedBatch]:
            if batch.index == 2:
                return None
            if batch.index == 3:
                raise error
            return batch

        stage_stream = _FakeStream(torch.device("cuda"))
        compute_stream = _FakeStream(torch.device("cuda"))
        device_module = _FakeDeviceModule(compute_stream)
        with patch("torch.get_device_module", return_value=device_module):
            pipeline = StagedTrainPipeline(
                pipeline_stages=[
                    PipelineStage(
                        name="identity",
                        runnable=lambda batch: batch,
                        stream=cast(torch.Stream, stage_stream),
                    ),
                    PipelineStage(
                        name="fail_on_refill",
                        runnable=second_stage,
                        stream=cast(torch.Stream, stage_stream),
                    ),
                ],
                compute_stream=cast(torch.Stream, compute_stream),
            )
            dataloader = iter([_StagedBatch(index) for index in range(4)])

            first_output = pipeline.progress(dataloader)
            self.assertIsInstance(first_output, _StagedBatch)
            self.assertEqual(0, cast(_StagedBatch, first_output).index)

            pipeline.set_flush(True)
            second_output = pipeline.progress(dataloader)
            self.assertIsInstance(second_output, _StagedBatch)
            self.assertEqual(1, cast(_StagedBatch, second_output).index)

            with self.assertRaises(RuntimeError) as raised:
                pipeline.progress(dataloader)

        self.assertIs(error, raised.exception)
        # Batch 2 was dropped, so batch 3 is the oldest batch still in flight.
        self.assertEqual(3, pipeline.get_current_batch_index())

    def test_flush_with_none_output_skips_record_stream(self) -> None:
        stage_stream = _FakeStream(torch.device("cpu"))
        compute_stream = _FakeStream(torch.device("cpu"))
        event = _FakeEvent()
        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="identity",
                    runnable=lambda value: value,
                    stream=cast(torch.Stream, stage_stream),
                )
            ],
            compute_stream=cast(torch.Stream, compute_stream),
        )
        pipeline._initialized = True
        pipeline._flushing = True
        pipeline._stage_outputs[0] = (None, cast(torch.Event, event))

        with (
            patch.object(pipeline, "_run_stage"),
            patch.object(pipeline, "_record_stream") as record_stream,
        ):
            output = pipeline.progress(iter(()))

        self.assertIsNone(output)
        self.assertEqual(event.waited_on, [compute_stream])
        record_stream.assert_not_called()
        self.assertFalse(pipeline._flushing)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_stage_runs_without_attribution_context(self) -> None:
        seen_contexts: List[Optional[TrainPipelineContext]] = []

        def contextual_identity(
            batch: torch.Tensor,
            *,
            context: Optional[TrainPipelineContext],
        ) -> torch.Tensor:
            seen_contexts.append(context)
            return batch

        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="unused",
                    runnable=lambda batch: batch,
                    stream=torch.cuda.Stream(),
                ),
                PipelineStage(
                    name="contextual_identity",
                    runnable=contextual_identity,
                    stream=torch.cuda.Stream(),
                    pass_batch_context=True,
                ),
            ],
            compute_stream=torch.cuda.current_stream(),
        )
        batch = torch.tensor([1], device=self.device)
        event = torch.cuda.Event()
        event.record()
        pipeline._stage_outputs[0] = (batch, event)

        pipeline._run_stage(
            batch_offset=0,
            stage_idx=1,
            dataloader_iter=iter(()),
        )

        self.assertEqual([None], seen_contexts)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_output_context_tracks_returned_batch_across_flush(self) -> None:
        def contextual_identity(
            batch: torch.Tensor,
            *,
            context: TrainPipelineContext,
        ) -> _ContextualStageOutput:
            return _ContextualStageOutput(batch=batch, context=context)

        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="data_copy",
                    runnable=partial(get_h2d_func, device=self.device),
                    stream=torch.cuda.Stream(),
                ),
                PipelineStage(
                    name="identity_1",
                    runnable=contextual_identity,
                    stream=torch.cuda.Stream(),
                    pass_batch_context=True,
                ),
            ],
            compute_stream=torch.cuda.current_stream(),
        )
        metadata = [object() for _ in range(4)]
        dataloader = iter(
            [
                cast(
                    torch.Tensor,
                    AttributedBatch(torch.tensor([batch]), batch_metadata),
                )
                for batch, batch_metadata in enumerate(metadata)
            ]
        )

        outputs: List[int] = []
        output_contexts: List[TrainPipelineContext] = []
        for step in range(4):
            output = pipeline.progress(dataloader)
            self.assertIsInstance(output, _ContextualStageOutput)
            contextual_output = cast(_ContextualStageOutput, output)
            outputs.append(int(contextual_output.batch.item()))
            output_contexts.append(contextual_output.context)
            self.assertIs(
                metadata[step - 1] if step > 0 else None,
                pipeline.get_last_processed_batch_metadata(),
            )
            pipeline.mark_batch_processed()
            self.assertIs(
                metadata[step],
                pipeline.get_last_processed_batch_metadata(),
            )
            if step == 0:
                pipeline.set_flush(True)

        self.assertIsNone(pipeline.progress(dataloader))

        self.assertEqual([0, 1, 2, 3], outputs)
        self.assertEqual([0, 1, 2, 3], [context.index for context in output_contexts])
        for batch_metadata, context in zip(metadata, output_contexts):
            self.assertIs(batch_metadata, context.batch_metadata)
        self.assertIs(
            metadata[-1],
            pipeline.get_last_processed_batch_metadata(),
        )

        pipeline.reset()
        self.assertIsNone(pipeline.get_last_processed_batch_metadata())
        self.assertIsNone(pipeline.get_current_batch_index())

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_record_stream_failure_uses_batch_context(self) -> None:
        successful_metadata = object()
        failing_metadata = object()
        error = RuntimeError("record_stream failed")
        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="identity_0",
                    runnable=lambda value: value,
                    stream=torch.cuda.Stream(),
                ),
                PipelineStage(
                    name="identity_1",
                    runnable=lambda value: value,
                    stream=torch.cuda.Stream(),
                ),
            ],
            compute_stream=torch.cuda.current_stream(),
        )
        dataloader = iter(
            [
                cast(
                    torch.Tensor,
                    AttributedBatch(
                        torch.tensor([0], device=self.device),
                        successful_metadata,
                    ),
                ),
                torch.tensor([1], device=self.device),
                cast(
                    torch.Tensor,
                    AttributedBatch(
                        _FailingRecordStreamBatch(error),
                        failing_metadata,
                    ),
                ),
            ]
        )

        self.assertIsInstance(pipeline.progress(dataloader), torch.Tensor)
        self.assertIsNone(pipeline.get_last_processed_batch_metadata())
        pipeline.mark_batch_processed()
        self.assertIs(
            successful_metadata,
            pipeline.get_last_processed_batch_metadata(),
        )

        with self.assertRaises(RuntimeError) as raised:
            pipeline.progress(dataloader)

        self.assertIs(error, raised.exception)
        _assert_exception_attribution(
            self,
            error,
            "record_stream",
            failing_metadata,
            2,
        )
        self.assertEqual(1, pipeline.get_current_batch_index())
        self.assertIs(
            successful_metadata,
            pipeline.get_last_processed_batch_metadata(),
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pipelining(self) -> None:
        model = self._setup_model()

        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )

        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        num_batches = 12
        data = self._generate_data(
            num_batches=num_batches,
            batch_size=32,
        )

        non_pipelined_outputs = []
        for batch in data:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()
            non_pipelined_outputs.append(pred)

        def gpu_postproc(x: StageOut) -> StageOut:
            return x

        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model_pipelined,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
        )

        pipeline_stages = [
            PipelineStage(
                name="data_copy",
                runnable=partial(get_h2d_func, device=self.device),
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="gpu_postproc",
                runnable=gpu_postproc,
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="gpu_postproc_1",
                runnable=gpu_postproc,
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="gpu_postproc_2",
                runnable=gpu_postproc,
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="start_sparse_data_dist",
                runnable=sdd.start_sparse_data_dist,
                stream=sdd.data_dist_stream,
                fill_callback=sdd.wait_sdd_fill_callback,
                data_exhausted_callback=sdd.data_exhausted_callback,
            ),
        ]
        pipeline = StagedTrainPipeline(
            pipeline_stages=pipeline_stages, compute_stream=torch.cuda.current_stream()
        )
        dataloader = iter(data)

        pipelined_out = []
        num_batches_processed = 0

        while model_in := pipeline.progress(dataloader):
            num_batches_processed += 1
            optim_pipelined.zero_grad()
            loss, pred = sharded_model_pipelined(model_in)
            loss.backward()
            optim_pipelined.step()
            pipelined_out.append(pred)

        self.assertEqual(num_batches_processed, num_batches)

        self.assertEqual(len(pipelined_out), len(non_pipelined_outputs))
        for out, ref_out in zip(pipelined_out, non_pipelined_outputs):
            torch.testing.assert_close(out, ref_out)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_empty_dataloader(self) -> None:
        sharded_model, _ = self._generate_sharded_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
        )
        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
        )
        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="data_copy",
                    runnable=partial(get_h2d_func, device=self.device),
                    stream=torch.cuda.Stream(),
                ),
                sdd.start_sparse_data_dist_stage(),
            ],
            compute_stream=torch.cuda.current_stream(),
        )

        self.assertIsNone(pipeline.progress(iter([])))

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_reset_drops_batches_from_previous_iterator(self) -> None:
        pipeline = StagedTrainPipeline(
            pipeline_stages=[
                PipelineStage(
                    name="data_copy",
                    runnable=partial(get_h2d_func, device=self.device),
                    stream=torch.cuda.Stream(),
                ),
                PipelineStage(
                    name="identity",
                    runnable=lambda batch: batch,
                    stream=torch.cuda.Stream(),
                ),
            ],
            compute_stream=torch.cuda.current_stream(),
        )
        pipeline.progress(iter([torch.tensor([i]) for i in range(4)]))

        pipeline.reset()
        new_iter = iter([torch.tensor([10]), torch.tensor([11])])
        outputs = [pipeline.progress(new_iter) for _ in range(3)]

        self.assertEqual(
            [cast(torch.Tensor, out).item() for out in outputs[:2]], [10, 11]
        )
        self.assertIsNone(outputs[2])

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pipelining_embedding_lookup(self) -> None:
        model = self._setup_model()

        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )

        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        num_batches = 12
        data = self._generate_data(
            num_batches=num_batches,
            batch_size=32,
        )

        non_pipelined_outputs = []
        for batch in data:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()
            non_pipelined_outputs.append(pred)

        embedding_lookup_stream = torch.cuda.Stream()
        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model_pipelined,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
            embedding_lookup_stream=embedding_lookup_stream,
        )

        pipeline_stages = [
            PipelineStage(
                name="data_copy",
                runnable=partial(get_h2d_func, device=self.device),
                stream=torch.cuda.Stream(),
            ),
            sdd.start_sparse_data_dist_stage(),
            sdd.start_embedding_lookup_stage(),
        ]
        pipeline = StagedTrainPipeline(
            pipeline_stages=pipeline_stages, compute_stream=torch.cuda.current_stream()
        )
        dataloader = iter(data)

        pipelined_out = []
        num_batches_processed = 0

        while model_in := pipeline.progress(dataloader):
            num_batches_processed += 1
            optim_pipelined.zero_grad()
            loss, pred = sharded_model_pipelined(model_in)
            loss.backward()
            optim_pipelined.step()
            pipelined_out.append(pred)

        self.assertEqual(num_batches_processed, num_batches)

        self.assertEqual(len(pipelined_out), len(non_pipelined_outputs))
        for out, ref_out in zip(pipelined_out, non_pipelined_outputs):
            torch.testing.assert_close(out, ref_out)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_pipeline_flush(self) -> None:
        model = self._setup_model()

        sharding_type = ShardingType.TABLE_WISE.value
        kernel_type = EmbeddingComputeKernel.FUSED.value

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )

        def gpu_postproc(x: StageOut) -> StageOut:
            return x

        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model_pipelined,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
        )

        pipeline_stages = [
            PipelineStage(
                name="data_copy",
                runnable=partial(get_h2d_func, device=self.device),
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="gpu_postproc",
                runnable=gpu_postproc,
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="start_sparse_data_dist",
                runnable=sdd.start_sparse_data_dist,
                stream=sdd.data_dist_stream,
                fill_callback=sdd.wait_sdd_fill_callback,
                data_exhausted_callback=sdd.data_exhausted_callback,
            ),
        ]

        flush_end_called: int = 0

        def on_flush_end() -> None:
            nonlocal flush_end_called
            flush_end_called += 1

        pipeline = StagedTrainPipeline(
            pipeline_stages=pipeline_stages,
            compute_stream=torch.cuda.current_stream(),
            on_flush_end=on_flush_end,
        )
        self.assertEqual(pipeline._flushing, False)

        data = self._generate_data(
            num_batches=10,
            batch_size=32,
        )
        dataloader = iter(data)

        # Run pipeline for 1 iteration, now internal state should be:
        # pipeline._stage_outputs = [stage 2 output, stage 1 output, stage 0 output]
        # and we exhaust 4 batches from dataloader (3 + 1 in _fill_pipeline)
        out = pipeline.progress(dataloader)
        self.assertIsNotNone(out)

        # Flush pipeline
        pipeline.set_flush(True)

        # Run pipeline for 3 iterations
        # Iteration 1: pipeline returns output from second batch
        # Iteration 2: pipeline returns output from third batch
        # Iteration 3: pipeline returns output from fourth batch
        for _ in range(3):
            out = pipeline.progress(dataloader)
            self.assertIsNotNone(out)

        # Flush end not reached
        self.assertEqual(flush_end_called, 0)

        # After this iteration, pipeline has been completely flushed
        out = pipeline.progress(dataloader)
        self.assertEqual(flush_end_called, 1)
        # output shouldn't be None as we restart pipeline
        # this should be output from fifth batch
        self.assertIsNotNone(out)

        # Pipeline internal state
        self.assertEqual(pipeline._flushing, False)
        self.assertIsNotNone(pipeline._stage_outputs[0])
        self.assertIsNotNone(pipeline._stage_outputs[1])
        self.assertIsNotNone(pipeline._stage_outputs[2])

        # Check that we get 5 more iterations before pipeline exhausts all data
        for _ in range(5):
            out = pipeline.progress(dataloader)
            self.assertIsNotNone(out)

        # Check that pipeline has exhausted all data
        out = pipeline.progress(dataloader)
        self.assertIsNone(out)

        # Flush end not called this time
        self.assertEqual(flush_end_called, 1)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_model_detach(self) -> None:
        model = self._setup_model()

        sharding_type = ShardingType.TABLE_WISE.value
        fused_params = {}
        kernel_type = EmbeddingComputeKernel.FUSED.value

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )

        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type
        )

        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model_pipelined,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
        )

        pipeline_stages = [
            PipelineStage(
                name="data_copy",
                runnable=partial(get_h2d_func, device=self.device),
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="start_sparse_data_dist",
                runnable=sdd.start_sparse_data_dist,
                stream=sdd.data_dist_stream,
                fill_callback=sdd.wait_sdd_fill_callback,
                data_exhausted_callback=sdd.data_exhausted_callback,
            ),
        ]

        pipeline = StagedTrainPipeline(
            pipeline_stages=pipeline_stages,
            compute_stream=torch.cuda.current_stream(),
        )

        data = self._generate_data(
            num_batches=12,
            batch_size=32,
        )
        dataloader = iter(data)

        for i in range(5):
            batch = data[i]
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            model_in = pipeline.progress(dataloader)
            optim_pipelined.zero_grad()
            loss_pred, pred_pipelined = sharded_model_pipelined(model_in)
            loss_pred.backward()
            optim_pipelined.step()

            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        # Check internal states
        ebcs = [
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.ebc,
            #  `sparse`.
            # pyrefly: ignore[missing-attribute]
            sharded_model_pipelined.module.sparse.weighted_ebc,
        ]
        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, PipelinedForward)
        self.assertEqual(len(sharded_model_pipelined._forward_hooks.items()), 1)

        detached_model = sdd.detach()

        # Check internal states
        for ebc in ebcs:
            self.assertNotIsInstance(ebc.forward, PipelinedForward)
        self.assertEqual(len(sharded_model_pipelined._forward_hooks.items()), 0)

        # Check we can run backward and optimizer ond detached model
        batch = data[5].to(self.device)
        loss_detached, detached_out = detached_model(batch)
        loss_sharded, out = sharded_model(batch)
        torch.testing.assert_close(detached_out, out, rtol=0, atol=0)
        loss_detached.backward()
        loss_sharded.backward()
        optim.step()
        optim_pipelined.step()

        # Check fwd of detached model is same as non-pipelined model
        with torch.no_grad():
            batch = data[6].to(self.device)
            _, detached_out = detached_model(batch)
            _, out = sharded_model(batch)
            torch.testing.assert_close(detached_out, out, rtol=0, atol=0)

        # Check that pipeline re-attaches the model again without issues
        for i in range(5, 12):
            batch = data[i]
            # Forward + backward w/o pipelining
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            model_in = pipeline.progress(dataloader)
            optim_pipelined.zero_grad()
            loss_pred, pred_pipelined = sharded_model_pipelined(model_in)
            loss_pred.backward()
            optim_pipelined.step()

            torch.testing.assert_close(pred, pred_pipelined, rtol=0, atol=0)

        for ebc in ebcs:
            self.assertIsInstance(ebc.forward, PipelinedForward)
        self.assertEqual(len(sharded_model_pipelined._forward_hooks.items()), 1)

        # Check pipeline exhausted
        postproc_input = pipeline.progress(dataloader)
        self.assertIsNone(postproc_input)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @settings(max_examples=4, deadline=None)
    @given(
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
            ]
        ),
        kernel_type=st.sampled_from(
            [
                EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            ]
        ),
        cache_precision=st.sampled_from(
            [
                DataType.FP16,
                DataType.FP32,
            ]
        ),
        load_factor=st.sampled_from(
            [
                0.2,
                0.4,
            ]
        ),
    )
    def test_pipelining_prefetch(
        self,
        sharding_type: str,
        kernel_type: str,
        cache_precision: DataType,
        load_factor: float,
    ) -> None:
        model = self._setup_model()

        fused_params = {
            "cache_load_factor": load_factor,
            "cache_precision": cache_precision,
            "stochastic_rounding": False,  # disable non-deterministic behavior when converting fp32<->fp16
        }
        fused_params_pipelined = {
            **fused_params,
            "prefetch_pipeline": True,
        }

        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, kernel_type, fused_params_pipelined
        )

        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        num_batches = 12
        data = self._generate_data(
            num_batches=num_batches,
            batch_size=32,
        )

        non_pipelined_outputs = []
        for batch in data:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()
            non_pipelined_outputs.append(pred)

        def gpu_postproc(x: StageOut) -> StageOut:
            return x

        sdd = SparseDataDistUtil[ModelInput](
            model=sharded_model_pipelined,
            data_dist_stream=torch.cuda.Stream(),
            apply_jit=False,
            prefetch_stream=torch.cuda.Stream(),
        )

        pipeline_stages = [
            PipelineStage(
                name="data_copy",
                runnable=partial(get_h2d_func, device=self.device),
                stream=torch.cuda.Stream(),
            ),
            PipelineStage(
                name="start_sparse_data_dist",
                runnable=sdd.start_sparse_data_dist,
                stream=sdd.data_dist_stream,
                fill_callback=sdd.wait_sdd_fill_callback,
                data_exhausted_callback=sdd.data_exhausted_callback,
            ),
            PipelineStage(
                name="prefetch",
                runnable=sdd.prefetch,
                # pyrefly: ignore[bad-argument-type]
                stream=sdd.prefetch_stream,
                fill_callback=sdd.load_prefetch,
            ),
        ]
        pipeline = StagedTrainPipeline(
            pipeline_stages=pipeline_stages, compute_stream=torch.cuda.current_stream()
        )
        dataloader = iter(data)

        pipelined_out = []
        num_batches_processed = 0

        while model_in := pipeline.progress(dataloader):
            num_batches_processed += 1
            optim_pipelined.zero_grad()
            loss, pred = sharded_model_pipelined(model_in)
            loss.backward()
            optim_pipelined.step()
            pipelined_out.append(pred)

        self.assertEqual(num_batches_processed, num_batches)

        self.assertEqual(len(pipelined_out), len(non_pipelined_outputs))
        for out, ref_out in zip(pipelined_out, non_pipelined_outputs):
            torch.testing.assert_close(out, ref_out)


class TrainPipelineSparseDistCompAutogradTest(TrainPipelineSparseDistTest):
    def setUp(self) -> None:
        super().setUp()
        torch.manual_seed(42)
        self.pipeline_class = TrainPipelineSparseDistCompAutograd
        torch._dynamo.reset()
        counters["compiled_autograd"].clear()
        # Compiled Autograd don't work with Anomaly Mode
        torch.autograd.set_detect_anomaly(False)
        self._exit_stack = ExitStack()
        self._exit_stack.enter_context(
            # type: ignore[attr-defined]
            torch._dynamo.config.patch(
                optimize_ddp="python_reducer_without_compiled_forward"
            ),
        )

    def tearDown(self) -> None:
        self._exit_stack.close()
        self.assertEqual(counters["compiled_autograd"]["captures"], 3)
        return super().tearDown()

    @unittest.skip("Dynamo only supports FSDP with use_orig_params=True")
    @given(execute_all_batches=st.booleans())
    def test_pipelining_fsdp_pre_trace(self, execute_all_batches: bool) -> None:
        super().test_pipelining_fsdp_pre_trace()

    @unittest.skip(
        "TrainPipelineSparseDistTest.test_equal_to_non_pipelined was called from multiple different executors, which fails hypothesis HealthChek, so we skip it here"
    )
    def test_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        super().test_equal_to_non_pipelined()

    @unittest.skip(
        "TORCHREC_PINNED_LIST_COPY is checked on the base TrainPipelineSparseDist; this variant's tearDown expects the compiled-autograd captures of a single run."
    )
    def test_equal_to_non_pipelined_pinned_list_copy(self) -> None:
        super().test_equal_to_non_pipelined_pinned_list_copy()

    @unittest.skip(
        "DistEventReusePipelinedForward is tested with the base TrainPipelineSparseDist; this test builds several pipelines, which breaks the compiled-autograd capture count checked in tearDown"
    )
    def test_dist_event_reuse_equal_to_non_pipelined(self) -> None:
        super().test_dist_event_reuse_equal_to_non_pipelined()

    @unittest.skip(
        "async_inplace_copy is a base TrainPipelineSparseDist feature; the compiled-autograd variant uses a different pipeline class and hits the same hypothesis multi-executor HealthCheck as test_equal_to_non_pipelined. Threading x compiled autograd is validated separately."
    )
    def test_async_inplace_copy_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        super().test_async_inplace_copy_equal_to_non_pipelined()

    @unittest.skip(
        "Construction-only test; the compiled-autograd variant's tearDown asserts compiled-autograd captures that this test does not trigger. async_inplace_copy is a base TrainPipelineSparseDist feature validated in the eager variant."
    )
    def test_async_inplace_copy_setup_and_lifecycle(self) -> None:
        super().test_async_inplace_copy_setup_and_lifecycle()

    @unittest.skip(
        "async_next_batch is a base TrainPipelineSparseDist feature; the compiled-autograd variant uses a different pipeline class and hits the same hypothesis multi-executor HealthCheck as test_equal_to_non_pipelined. Threading x compiled autograd is validated separately."
    )
    def test_async_next_batch_equal_to_non_pipelined(
        self,
        sharding_type: str,
        kernel_type: str,
        execute_all_batches: bool,
    ) -> None:
        super().test_async_next_batch_equal_to_non_pipelined()

    @unittest.skip(
        "Construction-only test; the compiled-autograd variant's tearDown asserts compiled-autograd captures that this test does not trigger. async_next_batch is a base TrainPipelineSparseDist feature validated in the eager variant."
    )
    def test_async_next_batch_setup_and_exhaustion(self) -> None:
        super().test_async_next_batch_setup_and_exhaustion()


class _EvalPairTestSparseNN(TestSparseNN):
    # TrainPipelineSparseDist.progress() unpacks (losses, output) in eval mode too.
    def forward(
        self, input: ModelInput
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        output = super().forward(input)
        if isinstance(output, torch.Tensor):
            return output, output
        return output


def _add_param_outside_ddp(optimizer: CombinedOptimizer) -> CombinedOptimizer:
    """Adds a non-fused child whose param no DDP reduces."""
    outside = KeyedOptimizerWrapper(
        {"outside": nn.Parameter(torch.zeros(2))},
        lambda params: optim.SGD(params, lr=0.1, foreach=True),
    )
    return CombinedOptimizer([*optimizer.optimizers, ("outside", outside)])


# Long enough that the main stream is still busy after the side-stream step.
_MAIN_STREAM_WORK_CYCLES = 2_000_000_000


def _record_step_streams(optimizer: KeyedOptimizer) -> List[torch.Stream]:
    """
    Makes ``optimizer.step()`` record the current CUDA stream and returns the list
    it records into. Step hooks would not do: only ``CombinedOptimizer`` runs them.
    """
    streams: List[torch.Stream] = []
    step = optimizer.step

    def recording_step(closure: Any = None) -> Any:
        streams.append(torch.cuda.current_stream())
        return step(closure)

    optimizer.step = recording_step
    return streams


def _warmup(optimizer: KeyedOptimizer, key: str = "__sparse_fused") -> WarmupOptimizer:
    return WarmupOptimizer(
        optimizer,
        [WarmupStage(max_iters=5, value=0.1)],
        lr=0.1,
        param_name=f"{key}.__warmup",
    )


def _wrap_in_warmup(optimizer: CombinedOptimizer) -> CombinedOptimizer:
    (_, fused), (_, dense) = optimizer.optimizers
    return CombinedOptimizer(
        [
            ("__sparse_fused", _warmup(fused, "__sparse_fused")),
            ("__dense", _warmup(dense, "__dense")),
        ]
    )


def _allocator_stream(tensor: torch.Tensor) -> int:
    """Returns the CUDA stream whose caching-allocator segment holds ``tensor``."""
    ptr = tensor.data_ptr()
    for segment in torch.cuda.memory_snapshot():
        if segment["address"] <= ptr < segment["address"] + segment["total_size"]:
            return segment["stream"]
    raise AssertionError(f"No allocator segment holds address {ptr:#x}")


def _fsdp1(module: nn.Module) -> nn.Module:
    return FSDP(module, use_orig_params=False)


def _fsdp1_orig_params(module: nn.Module) -> nn.Module:
    return FSDP(module, use_orig_params=True)


def _nested_fsdp1(module: nn.Module) -> nn.Module:
    # Each nn.Linear becomes its own FSDP unit inside the outer one.
    return FSDP(
        module, auto_wrap_policy=ModuleWrapPolicy({nn.Linear}), use_orig_params=False
    )


def _fsdp2(module: nn.Module) -> nn.Module:
    return cast(nn.Module, fully_shard(module))


def _nested_fsdp2(module: nn.Module) -> nn.Module:
    # Each nn.Linear becomes its own FSDP2 unit inside the outer one.
    for linear in [m for m in module.modules() if isinstance(m, nn.Linear)]:
        fully_shard(linear)
    return _fsdp2(module)


class _RecordingHandle:
    """Wraps an FSDP2 gradient reduction handle to record the stream it waits on."""

    def __init__(self, handle: Any, wait_streams: List[torch.Stream]) -> None:
        self._handle = handle
        self._wait_streams = wait_streams

    def wait(self) -> None:
        self._wait_streams.append(torch.cuda.current_stream())
        self._handle.wait()


@unittest.skipIf(
    not torch.cuda.is_available(),
    "Not enough GPUs, this test requires at least one GPU",
)
class TrainPipelineAsyncOptimizerTest(TrainPipelineSparseDistTestBase):
    def _setup_async_pipeline(
        self,
        optimizer_class: Type[CombinedOptimizer] = CombinedOptimizer,
        **pipeline_kwargs: Any,
    ) -> Tuple[DistributedModelParallel, TrainPipelineSparseDist]:
        model, optimizer = self._setup_ddp_model_and_optimizer(
            self._setup_model(model_type=_EvalPairTestSparseNN),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
        )
        assert isinstance(optimizer, CombinedOptimizer)
        pipeline = self._async_pipeline(
            model, optimizer_class([*optimizer.optimizers]), **pipeline_kwargs
        )
        return model, pipeline

    def _async_pipeline(
        self, model: nn.Module, optimizer: optim.Optimizer, **pipeline_kwargs: Any
    ) -> TrainPipelineSparseDist:
        return TrainPipelineSparseDist(
            model=model,
            optimizer=optimizer,
            device=self.device,
            enable_async_optimizer_step=True,
            **pipeline_kwargs,
        )

    def _progress_once(self, pipeline: TrainPipelineSparseDist) -> None:
        pipeline.progress(iter(self._generate_data(num_batches=2, batch_size=32)))

    def _assert_no_ddp_enabled(
        self, pipeline: TrainPipelineSparseDist, *models: nn.Module
    ) -> None:
        self.assertEqual(_runner_of(pipeline)._ddp_modules, [])
        for model in models:
            for ddp in find_ddp_modules(model):
                self.assertFalse(ddp.require_manual_backward_finalization)

    def _train_twice_then_eval(
        self, grad_enabled: bool
    ) -> Tuple[DistributedModelParallel, TrainPipelineSparseDist]:
        model, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        pipeline.progress(data_iter)
        pipeline.progress(data_iter)
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)
        model.eval()
        with torch.set_grad_enabled(grad_enabled):
            pipeline.progress(data_iter)
        return model, pipeline

    def test_async_optimizer_matches_sync(self) -> None:
        for sharding_type, kernel_type in [
            (ShardingType.TABLE_WISE.value, EmbeddingComputeKernel.FUSED.value),
            (ShardingType.DATA_PARALLEL.value, EmbeddingComputeKernel.DENSE.value),
        ]:
            with self.subTest(sharding_type=sharding_type):
                self._run_async_optimizer_parity(
                    TrainPipelineSparseDist, sharding_type, kernel_type
                )

    def test_plain_dense_optimizer_matches_sync(self) -> None:
        self._run_async_optimizer_parity(
            TrainPipelineSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            combined_optimizer=False,
        )

    def test_optimizer_step_runs_on_side_stream(self) -> None:
        _, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        # The first step enables DDP.
        pipeline.progress(data_iter)
        optimizer = cast(CombinedOptimizer, pipeline._optimizer)
        child_streams = [
            _record_step_streams(child) for _, child in optimizer.optimizers
        ]

        pipeline.progress(data_iter)
        pipeline.progress(data_iter)

        self.assertNotEqual(
            _runner_of(pipeline)._optimizer_stream, torch.cuda.current_stream()
        )
        self.assertEqual(
            child_streams,
            [
                [_runner_of(pipeline)._optimizer_stream] * 2
                for _ in optimizer.optimizers
            ],
        )

    def test_hooks_added_after_enabling_raise(self) -> None:
        _, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        # The first step enables DDP and checks the optimizer, before the hook exists.
        pipeline.progress(data_iter)
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)
        pipeline._optimizer.register_step_pre_hook(lambda *_: None)

        with self.assertRaisesRegex(ValueError, "step hooks"):
            pipeline.progress(data_iter)

    def test_step_hooks_at_enable_raise(self) -> None:
        model, pipeline = self._setup_async_pipeline()
        pipeline._optimizer.register_step_pre_hook(lambda *_: None)

        with self.assertRaisesRegex(ValueError, "step hooks"):
            self._progress_once(pipeline)

        self._assert_no_ddp_enabled(pipeline, model)

    def _no_ddp_pipeline(self, with_hook: bool) -> TrainPipelineSparseDist:
        # Skips init_data_parallel(), so no DDP reduces the dense params, like a
        # custom DDP whose step pre-hook finalizes the gradients instead.
        model, optimizer = self._generate_sharded_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
        )
        if with_hook:
            optimizer.register_step_pre_hook(lambda *_: None)
        return self._async_pipeline(model, optimizer)

    def test_step_hooks_without_ddp_raise(self) -> None:
        pipeline = self._no_ddp_pipeline(with_hook=True)

        with self.assertRaisesRegex(ValueError, "step hooks"):
            self._progress_once(pipeline)

    def test_dense_params_without_ddp_raise(self) -> None:
        pipeline = self._no_ddp_pipeline(with_hook=False)

        with self.assertRaisesRegex(ValueError, "not reduced by a DDP"):
            self._progress_once(pipeline)

    def test_only_fused_optimizer_runs_async(self) -> None:
        # The side stream finalizes DDP and steps only the fused optimizer, whose
        # step() does no device work.
        self._run_async_optimizer_parity(
            TrainPipelineSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            optimizer_factory=lambda optimizer: CombinedOptimizer(
                [optimizer.optimizers[0]]
            ),
        )

    def test_top_level_optimizer_wrapper_matches_sync(self) -> None:
        # OptimizerWrapper never creates the step hook dicts.
        self._run_async_optimizer_parity(
            TrainPipelineSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            optimizer_factory=GradientClippingOptimizer,
        )

    def _first_step_state_streams(
        self, **pipeline_kwargs: Any
    ) -> Tuple[set[int], TrainPipelineSparseDist]:
        """
        Runs one step and returns the streams whose allocator pools hold the dense
        Adam state, which Adam creates (``exp_avg``, ``exp_avg_sq``) in that step.
        """
        _, pipeline = self._setup_async_pipeline(**pipeline_kwargs)
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        pipeline.progress(data_iter)

        # Fused TBE state is allocated when the module is built, so only the dense
        # child's state is created by the first step.
        _, dense_optimizer = cast(CombinedOptimizer, pipeline._optimizer).optimizers[1]
        state_tensors = [
            value
            for param_state in dense_optimizer.state.values()
            for value in param_state.values()
            if isinstance(value, torch.Tensor) and value.is_cuda
        ]
        self.assertGreater(len(state_tensors), 0)
        return {_allocator_stream(t) for t in state_tensors}, pipeline

    def test_lazy_optimizer_state_allocated_on_caller_stream(self) -> None:
        streams, _ = self._first_step_state_streams()
        self.assertEqual(streams, {torch.cuda.current_stream().cuda_stream})

    def test_no_main_stream_steps_allocates_state_on_side_stream(self) -> None:
        streams, pipeline = self._first_step_state_streams(
            async_optimizer_warmup_steps=0
        )
        optimizer_stream = cast(
            torch.cuda.Stream, _runner_of(pipeline)._optimizer_stream
        )
        self.assertEqual(streams, {optimizer_stream.cuda_stream})

    def test_main_stream_steps_run_before_side_stream_steps(self) -> None:
        _, pipeline = self._setup_async_pipeline(async_optimizer_warmup_steps=2)
        streams = _record_step_streams(cast(CombinedOptimizer, pipeline._optimizer))
        data_iter = iter(self._generate_data(num_batches=4, batch_size=32))

        for _ in range(4):
            pipeline.progress(data_iter)

        main_stream = torch.cuda.current_stream()
        optimizer_stream = _runner_of(pipeline)._optimizer_stream
        self.assertEqual(
            streams, [main_stream, main_stream, optimizer_stream, optimizer_stream]
        )

    def test_negative_main_stream_steps_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "async_optimizer_warmup_steps"):
            self._setup_async_pipeline(async_optimizer_warmup_steps=-1)

    def test_combined_optimizer_subclass_steps_whole(self) -> None:
        class _StepCountingOptimizer(CombinedOptimizer):
            step_count: int = 0

            def step(self, closure: Any = None) -> None:
                self.step_count += 1
                super().step(closure)

        _, pipeline = self._setup_async_pipeline(_StepCountingOptimizer)
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        for _ in range(3):
            pipeline.progress(data_iter)

        self.assertEqual(
            cast(_StepCountingOptimizer, pipeline._optimizer).step_count, 3
        )
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)

    def test_param_outside_ddp_raises(self) -> None:
        model, optimizer = self._setup_ddp_model_and_optimizer(
            self._setup_model(),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
        )
        pipeline = self._async_pipeline(
            model, _add_param_outside_ddp(cast(CombinedOptimizer, optimizer))
        )

        with self.assertRaisesRegex(ValueError, "outside is not reduced by a DDP"):
            self._progress_once(pipeline)

        self._assert_no_ddp_enabled(pipeline, model)

    def test_eval_mode_model_is_not_enabled(self) -> None:
        model, pipeline = self._setup_async_pipeline()
        model.eval()

        with torch.no_grad():
            pipeline.progress(iter(self._generate_data(num_batches=2, batch_size=32)))

        self.assertEqual(_runner_of(pipeline)._ddp_modules, [])
        for ddp in find_ddp_modules(model):
            self.assertFalse(ddp.require_manual_backward_finalization)

    def test_no_sync_step_skips_ddp_finalization(self) -> None:
        model, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=4, batch_size=32))
        pipeline.progress(data_iter)
        pipeline.progress(data_iter)
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)

        # finalize_backward() raises under no_sync(), when DDP did not all-reduce.
        with ExitStack() as stack:
            for ddp in find_ddp_modules(model):
                stack.enter_context(ddp.no_sync())
            pipeline.progress(data_iter)
        pipeline.progress(data_iter)

    def test_optimizer_step_overlaps_main_stream_work(self) -> None:
        _, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=3, batch_size=32))
        # The first steps enable DDP and may run on the main stream.
        pipeline.progress(data_iter)
        pipeline.progress(data_iter)
        step_done = torch.cuda.Event()
        main_stream_done = torch.cuda.Event()
        optimizer_step = pipeline._optimizer.step
        pipeline_optimizer_step = pipeline._optimizer_step

        def recording_step(closure: Any = None) -> Any:
            result = optimizer_step(closure)
            step_done.record()
            return result

        def step_behind_main_stream_work() -> None:
            # Stands in for sparse backward work still queued on the main stream.
            torch.cuda._sleep(_MAIN_STREAM_WORK_CYCLES)
            main_stream_done.record()
            pipeline_optimizer_step()

        pipeline._optimizer.step = recording_step
        pipeline._optimizer_step = step_behind_main_stream_work
        pipeline.progress(data_iter)

        step_done.synchronize()
        self.assertFalse(main_stream_done.query())
        torch.cuda.synchronize()

    def test_warmup_wrapped_optimizers_match_sync(self) -> None:
        # A group with an LR warmup schedule, fused or dense, can be wrapped in a
        # WarmupOptimizer.
        self._run_async_optimizer_parity(
            TrainPipelineSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            optimizer_factory=_wrap_in_warmup,
        )

    def test_fused_optimizer_step_launches_no_device_work(self) -> None:
        for kernel_type in [
            EmbeddingComputeKernel.FUSED.value,
            EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
        ]:
            with self.subTest(kernel_type=kernel_type):
                model, _ = self._setup_ddp_model_and_optimizer(
                    self._setup_model(), ShardingType.TABLE_WISE.value, kernel_type
                )
                optimizer = _warmup(model.fused_optimizer)
                torch.cuda.synchronize()

                with torch.profiler.profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ) as prof:
                    optimizer.step()
                    torch.cuda.synchronize()

                self.assertEqual(
                    [e.name for e in prof.events() if e.device_type == DeviceType.CUDA],
                    [],
                )

    def test_detach_after_no_grad_eval_disables_ddp(self) -> None:
        model, pipeline = self._train_twice_then_eval(grad_enabled=False)

        pipeline.detach()

        for ddp in find_ddp_modules(model):
            self.assertFalse(ddp.require_manual_backward_finalization)

    def test_detach_after_grad_eval_raises_clearly(self) -> None:
        _, pipeline = self._train_twice_then_eval(grad_enabled=True)
        enabled_ddp_modules = list(_runner_of(pipeline)._ddp_modules)

        with self.assertRaisesRegex(RuntimeError, r"torch\.no_grad\(\)"):
            pipeline.detach()

        self.assertTrue(pipeline._model_attached)
        self.assertEqual(_runner_of(pipeline)._ddp_modules, enabled_ddp_modules)

    def test_attach_new_model_without_detach_disables_old_model(self) -> None:
        old_model, pipeline = self._setup_async_pipeline()
        data_iter = iter(self._generate_data(num_batches=4, batch_size=32))
        pipeline.progress(data_iter)
        new_model, _ = self._setup_ddp_model_and_optimizer(
            self._setup_model(model_type=_EvalPairTestSparseNN),
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
        )

        # The pipeline's optimizer steps the old model's params, which no DDP of the
        # new model reduces, so enabling the new model raises.
        with self.assertRaisesRegex(ValueError, "not reduced by a DDP"):
            pipeline.attach(new_model)

        self._assert_no_ddp_enabled(pipeline, old_model, new_model)

    def test_ddp_refusing_manual_finalization_leaves_none_enabled(self) -> None:
        model, pipeline = self._setup_async_pipeline()
        refusing_ddp = DistributedDataParallel(
            nn.Linear(2, 2, device=self.device), process_group=self.pg
        )
        # A forward with grad enabled and no backward leaves DDP waiting for a
        # backward, so it refuses to change its finalization mode.
        refusing_ddp(torch.ones(1, 2, device=self.device))
        model.module.add_module("refusing_ddp", refusing_ddp)

        with self.assertRaisesRegex(RuntimeError, "DDP refused"):
            self._progress_once(pipeline)

        self._assert_no_ddp_enabled(pipeline, model)

    def _run_wrapped_parity(
        self,
        wrapper: Optional[_FsdpThenDdpWrapper],
        expect_automatic_finalization: bool,
        num_batches: int = 10,
        **pipeline_kwargs: Any,
    ) -> TrainPipelineSparseDist:
        _, async_pipeline = self._run_async_optimizer_parity(
            TrainPipelineSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            num_batches=num_batches,
            data_parallel_wrapper=wrapper,
            **pipeline_kwargs,
        )
        self.assertEqual(
            _runner_of(async_pipeline)._has_automatic_finalization,
            expect_automatic_finalization,
        )
        return async_pipeline

    def _wrapped_async_pipeline(
        self, wrapper: _FsdpThenDdpWrapper
    ) -> Tuple[DistributedModelParallel, TrainPipelineSparseDist]:
        model, optimizer = self._init_data_parallel_and_optimizer(
            self._shard_model(
                self._setup_model(),
                ShardingType.TABLE_WISE.value,
                EmbeddingComputeKernel.FUSED.value,
                wrapper,
            )
        )
        return model, self._async_pipeline(model, optimizer)

    def test_fsdp1_matches_sync(self) -> None:
        pipeline = self._run_wrapped_parity(
            _FsdpThenDdpWrapper(["dense"], _fsdp1), expect_automatic_finalization=True
        )
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)

    def test_nested_fsdp1_matches_sync(self) -> None:
        pipeline = self._run_wrapped_parity(
            _FsdpThenDdpWrapper(["over"], _nested_fsdp1),
            expect_automatic_finalization=True,
        )
        self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)

    def test_fsdp1_without_ddp_enables(self) -> None:
        pipeline = self._run_wrapped_parity(
            _FsdpThenDdpWrapper(["dense", "over"], _fsdp1, ddp=False),
            expect_automatic_finalization=True,
        )
        self.assertEqual(_runner_of(pipeline)._ddp_modules, [])

    def test_fsdp1_steps_on_main_stream(self) -> None:
        for name, wrapper in [
            ("fsdp1", _FsdpThenDdpWrapper(["dense"], _fsdp1)),
            ("ddp", None),
        ]:
            with self.subTest(name):
                with patch.object(
                    _AsyncOptimizerRunner,
                    "_side_stream_step",
                    autospec=True,
                    side_effect=_AsyncOptimizerRunner._side_stream_step,
                ) as async_optimizer_step:
                    self._run_wrapped_parity(
                        wrapper,
                        expect_automatic_finalization=wrapper is not None,
                        num_batches=3,
                    )

                # The first of the three steps runs on the main stream either way.
                self.assertEqual(async_optimizer_step.call_count, 0 if wrapper else 2)

    def test_detach_clears_automatic_finalization_and_attach_reenables(self) -> None:
        model, pipeline = self._wrapped_async_pipeline(
            _FsdpThenDdpWrapper(["dense"], _fsdp1)
        )
        data_iter = iter(self._generate_data(num_batches=4, batch_size=32))
        pipeline.progress(data_iter)
        self.assertTrue(_runner_of(pipeline)._has_automatic_finalization)

        pipeline.detach()

        self.assertFalse(_runner_of(pipeline).enabled)
        self.assertFalse(_runner_of(pipeline)._has_automatic_finalization)
        pipeline.attach(model)
        self.assertTrue(_runner_of(pipeline).enabled)
        self.assertTrue(_runner_of(pipeline)._has_automatic_finalization)
        pipeline.progress(data_iter)

    def test_fsdp2_matches_sync(self) -> None:
        # dense gets float features, which need no grad, so FSDP2 defers its
        # post-backward (the reduce-scatter) into finalize_backward().
        for steps in (1, 0):
            with self.subTest(async_optimizer_warmup_steps=steps):
                pipeline = self._run_wrapped_parity(
                    _FsdpThenDdpWrapper(["dense"], _fsdp2),
                    expect_automatic_finalization=False,
                    async_optimizer_warmup_steps=steps,
                )
                self.assertEqual(len(_runner_of(pipeline)._fsdp2_roots), 1)
                self.assertGreater(len(_runner_of(pipeline)._ddp_modules), 0)

    def test_sibling_and_nested_fsdp2_without_ddp_match_sync(self) -> None:
        pipeline = self._run_wrapped_parity(
            _FsdpThenDdpWrapper(["dense", "over"], _nested_fsdp2, ddp=False),
            expect_automatic_finalization=False,
        )
        # The nested nn.Linear units are finalized through their two roots.
        self.assertEqual(len(_runner_of(pipeline)._fsdp2_roots), 2)
        self.assertEqual(_runner_of(pipeline)._ddp_modules, [])

    def test_fsdp2_finalizes_on_caller_and_waits_on_side_stream(self) -> None:
        finalize_streams: List[torch.Stream] = []
        wait_streams: List[torch.Stream] = []
        finalize_backward = FSDPModule.finalize_backward

        def recording_finalize_backward(
            root: FSDPModule, *, async_op: bool = False
        ) -> Any:
            finalize_streams.append(torch.cuda.current_stream())
            handle = finalize_backward(root, async_op=async_op)
            return handle if handle is None else _RecordingHandle(handle, wait_streams)

        with patch.object(FSDPModule, "finalize_backward", recording_finalize_backward):
            pipeline = self._run_wrapped_parity(
                _FsdpThenDdpWrapper(["dense"], _fsdp2),
                expect_automatic_finalization=False,
                num_batches=3,
            )

        # The first step runs on the main stream; the next two wait on the side
        # stream for the reductions finalized on the main stream.
        self.assertEqual(finalize_streams, [torch.cuda.current_stream()] * 3)
        self.assertEqual(wait_streams, [_runner_of(pipeline)._optimizer_stream] * 2)

    def test_fsdp2_without_manual_finalization_steps_on_main_stream(self) -> None:
        with patch(
            "torchrec.distributed.train_pipeline.async_optimizer."
            "_fsdp2_can_finalize_async",
            return_value=False,
        ):
            pipeline = self._run_wrapped_parity(
                _FsdpThenDdpWrapper(["dense"], _fsdp2),
                expect_automatic_finalization=True,
            )

        self.assertEqual(_runner_of(pipeline)._fsdp2_roots, [])

    def test_detach_disables_fsdp2_and_attach_reenables(self) -> None:
        model, pipeline = self._wrapped_async_pipeline(
            _FsdpThenDdpWrapper(["dense"], _fsdp2)
        )
        data_iter = iter(self._generate_data(num_batches=4, batch_size=32))
        pipeline.progress(data_iter)
        roots = list(_runner_of(pipeline)._fsdp2_roots)
        self.assertEqual(len(roots), 1)
        state_ctx = roots[0]._get_fsdp_state()._state_ctx

        pipeline.detach()

        self.assertEqual(_runner_of(pipeline)._fsdp2_roots, [])
        self.assertFalse(state_ctx.manual_backward_finalization)
        pipeline.attach(model)
        self.assertEqual(_runner_of(pipeline)._fsdp2_roots, roots)
        self.assertTrue(state_ctx.manual_backward_finalization)
        pipeline.progress(data_iter)


class TrainPipelineAsyncOptimizerEnableTest(unittest.TestCase):
    def _runner(
        self, ddp_modules: List[MagicMock], fsdp2_roots: List[MagicMock]
    ) -> _AsyncOptimizerRunner:
        runner = _AsyncOptimizerRunner.__new__(_AsyncOptimizerRunner)
        runner._optimizer = torch.optim.SGD(
            [torch.nn.Parameter(torch.zeros(1))], lr=0.1, foreach=True
        )
        runner._ddp_modules = list(ddp_modules)
        runner._fsdp2_roots = list(fsdp2_roots)
        runner._has_automatic_finalization = False
        runner._warmup_steps_left = 0
        runner.enabled = True
        return runner

    def test_step_runs_on_main_stream_when_gradients_finish_there(self) -> None:
        for automatic_finalization, on_main_stream in [(True, True), (False, False)]:
            with self.subTest(automatic_finalization=automatic_finalization):
                runner = self._runner([], [])
                runner._has_automatic_finalization = automatic_finalization
                with (
                    patch.object(
                        runner, "_finalize_backward_and_step"
                    ) as main_stream_step,
                    patch.object(runner, "_side_stream_step") as side_stream_step,
                ):
                    runner.step(0)

                self.assertEqual(main_stream_step.called, on_main_stream)
                self.assertEqual(side_stream_step.called, not on_main_stream)

    def test_partial_disable_moves_steps_to_main_stream(self) -> None:
        first, second = MagicMock(), MagicMock()
        runner = self._runner([first, second], [])

        with patch.object(
            _AsyncOptimizerRunner,
            "_set_manual_ddp_finalization",
            side_effect=[None, RuntimeError("DDP refused")],
        ):
            with self.assertRaisesRegex(RuntimeError, "DDP refused"):
                runner.disable()

        self.assertEqual(runner._ddp_modules, [first])
        self.assertTrue(runner.enabled)
        self.assertTrue(runner._has_automatic_finalization)

    def test_ddp_refusing_disable_leaves_fsdp2_enabled(self) -> None:
        ddp, root = MagicMock(), MagicMock()
        runner = self._runner([ddp], [root])

        with (
            patch.object(
                _AsyncOptimizerRunner,
                "_set_manual_ddp_finalization",
                side_effect=RuntimeError("DDP refused"),
            ),
            patch.object(
                _AsyncOptimizerRunner, "_set_manual_fsdp2_finalization"
            ) as set_fsdp2_finalization,
        ):
            with self.assertRaisesRegex(RuntimeError, "DDP refused"):
                runner.disable()

        set_fsdp2_finalization.assert_not_called()
        self.assertEqual(runner._fsdp2_roots, [root])
        self.assertFalse(runner._has_automatic_finalization)

    def test_unsynced_fsdp2_gradients_step_on_main_stream(self) -> None:
        runner = self._runner([], [])

        with (
            patch(
                "torchrec.distributed.train_pipeline.async_optimizer."
                "_fsdp2_syncs_gradients",
                return_value=False,
            ),
            patch.object(runner, "_finalize_backward_and_step") as main_stream_step,
            patch.object(runner, "_side_stream_step") as side_stream_step,
        ):
            runner.step(0)

        main_stream_step.assert_called_once()
        side_stream_step.assert_not_called()


class TrainPipelineSparseDistWithoutInitTest(unittest.TestCase):
    def test_optimizer_step_without_init_uses_regular_step(self) -> None:
        # Callers build a pipeline with __new__ alone to run one method without a
        # model (for example a test of a subclass's optimizer step).
        optimizer = MagicMock()
        pipeline = TrainPipelineSparseDist.__new__(TrainPipelineSparseDist)
        pipeline._optimizer = optimizer
        pipeline.contexts = deque([TrainPipelineContext(index=0)])

        pipeline._optimizer_step()

        optimizer.step.assert_called_once_with()
