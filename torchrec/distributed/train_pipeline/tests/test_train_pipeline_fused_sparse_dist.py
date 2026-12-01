#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

# pyre-strict

import unittest
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch
from hypothesis import given, settings, strategies as st
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.optim import Optimizer
from torchrec.distributed.embedding import (
    EmbeddingCollectionContext,
    EmbeddingCollectionSharder,
    ShardedEmbeddingCollection,
)
from torchrec.distributed.embedding_types import EmbeddingComputeKernel
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionContext,
    EmbeddingBagCollectionSharder,
    ShardedEmbeddingBagCollection,
)
from torchrec.distributed.fp_embeddingbag import (
    ShardedFeatureProcessedEmbeddingBagCollection,
)
from torchrec.distributed.sharding_plan import (
    construct_module_sharding_plan,
    data_parallel,
)
from torchrec.distributed.test_utils.test_sharding import copy_state_dict
from torchrec.distributed.train_pipeline.pipeline_context import (
    EmbeddingTrainPipelineContext,
)
from torchrec.distributed.train_pipeline.runtime_forwards import (
    InSyncEmbeddingPipelinedForward,
)
from torchrec.distributed.train_pipeline.tests.test_train_pipelines_base import (
    _FsdpThenDdpWrapper,
    TrainPipelineSparseDistTestBase,
)
from torchrec.distributed.train_pipeline.train_pipelines import (
    TrainPipelineFusedSparseDist,
)
from torchrec.distributed.train_pipeline.types import CallArgs
from torchrec.distributed.types import (
    ModuleSharder,
    ShardedModule,
    ShardingEnv,
    ShardingType,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.optim.keyed import CombinedOptimizer
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_FUSED_PARAMS: dict[str, bool] = {"stochastic_rounding": False}
_NUM_BATCHES = 12
_BATCH_SIZE = 32
_DATA_PARALLEL_FEATURE = "data_parallel_feature"


class _DPShardedEmbeddingTrainModel(torch.nn.Module):
    def __init__(
        self,
        sequence: ShardedEmbeddingCollection,
        pooled: ShardedEmbeddingBagCollection,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.sequence = sequence
        self.pooled = pooled
        self.dense_weight = torch.nn.Parameter(torch.ones(4, device=device))

    def forward(self, features: KeyedJaggedTensor) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_embeddings = self.sequence(features)[_DATA_PARALLEL_FEATURE].values()
        pooled_embeddings = self.pooled(features)[_DATA_PARALLEL_FEATURE]
        prediction = torch.sum(
            (sequence_embeddings + pooled_embeddings) * self.dense_weight
        )
        return prediction.square(), prediction


class AsyncOptimizerDeferWaitGuardTest(unittest.TestCase):
    def _pipeline(
        self, async_stream: MagicMock | None = None
    ) -> TrainPipelineFusedSparseDist:
        pipeline = TrainPipelineFusedSparseDist.__new__(TrainPipelineFusedSparseDist)
        pipeline._device = torch.device("cuda")
        pipeline._async_stream = async_stream
        pipeline._async_optimizer_fsdp2_roots = []
        pipeline._async_wait_for_caller_stream = False
        pipeline._async_optimizer_defer_wait = True
        pipeline._async_optimizer_done = None
        return pipeline

    def test_failed_step_waits_immediately(self) -> None:
        async_stream = MagicMock()
        pipeline = self._pipeline(async_stream)
        caller_stream = MagicMock()
        with patch.object(
            torch, "get_device_module"
        ) as get_device_module, patch.object(
            pipeline,
            "_finalize_backward_and_step",
            side_effect=RuntimeError("step failed"),
        ):
            get_device_module.return_value.current_stream.return_value = caller_stream
            with self.assertRaisesRegex(RuntimeError, "step failed"):
                pipeline._async_optimizer_step()

        caller_stream.wait_stream.assert_called_once_with(async_stream)
        async_stream.record_event.assert_not_called()
        self.assertIsNone(pipeline._async_optimizer_done)

    def test_step_records_event_without_waiting(self) -> None:
        async_stream = MagicMock()
        pipeline = self._pipeline(async_stream)
        caller_stream = MagicMock()
        with patch.object(
            torch, "get_device_module"
        ) as get_device_module, patch.object(pipeline, "_finalize_backward_and_step"):
            get_device_module.return_value.current_stream.return_value = caller_stream
            pipeline._async_optimizer_step()

        caller_stream.wait_stream.assert_not_called()
        self.assertIs(
            pipeline._async_optimizer_done, async_stream.record_event.return_value
        )

    def test_feature_processed_ebc_raises(self) -> None:
        pipeline = self._pipeline()
        pipeline._pipelined_modules = [
            MagicMock(spec=ShardedFeatureProcessedEmbeddingBagCollection)
        ]
        with self.assertRaisesRegex(ValueError, "feature-processed"):
            pipeline._arm_async_optimizer()

    def test_overridden_progress_raises(self) -> None:
        class OverridesProgress(TrainPipelineFusedSparseDist):
            def progress(self, dataloader_iter: Any) -> Any:
                return super().progress(dataloader_iter)

        with self.assertRaisesRegex(ValueError, "overrides progress"):
            OverridesProgress(
                model=MagicMock(),
                optimizer=MagicMock(),
                device=torch.device("cuda"),
                async_optimizer=True,
                async_optimizer_defer_wait=True,
            )


class PerModuleLookupFenceTest(unittest.TestCase):
    def _forward(
        self,
        context: EmbeddingTrainPipelineContext,
        stream: torch.Stream,
    ) -> InSyncEmbeddingPipelinedForward:
        return InSyncEmbeddingPipelinedForward(
            name="first",
            args=CallArgs(args=[], kwargs={}),
            module=cast(ShardedModule, MagicMock()),
            context=context,
            stream=stream,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_first_consumer_does_not_wait_for_second_lookup_tail(self) -> None:
        device = torch.device("cuda:0")
        lookup_stream = torch.cuda.Stream(device=device)
        consumer_stream = torch.cuda.Stream(device=device)
        first_ready = torch.cuda.Event()
        second_ready = torch.cuda.Event()
        consumer_done = torch.cuda.Event()
        context = EmbeddingTrainPipelineContext()
        context.defer_pipeline_stream_fences = True
        context.embedding_lookup_events["first"] = first_ready

        with torch.cuda.stream(lookup_stream):
            first_ready.record()
            torch.cuda._sleep(1_000_000_000)
            second_ready.record()

        with torch.cuda.stream(consumer_stream):
            self._forward(context, lookup_stream)._wait_for_lookup_stream(
                consumer_stream
            )
            consumer_done.record()

        consumer_done.synchronize()
        self.assertTrue(first_ready.query())
        self.assertFalse(second_ready.query())
        self.assertNotIn("first", context.embedding_lookup_events)
        lookup_stream.synchronize()

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_default_mode_waits_for_the_complete_lookup_stream(self) -> None:
        device = torch.device("cuda:0")
        lookup_stream = torch.cuda.Stream(device=device)
        consumer_stream = torch.cuda.Stream(device=device)
        lookup_done = torch.cuda.Event()
        consumer_done = torch.cuda.Event()
        context = EmbeddingTrainPipelineContext()

        with torch.cuda.stream(lookup_stream):
            torch.cuda._sleep(1_000_000_000)
            lookup_done.record()

        with torch.cuda.stream(consumer_stream):
            self._forward(context, lookup_stream)._wait_for_lookup_stream(
                consumer_stream
            )
            consumer_done.record()

        consumer_done.synchronize()
        self.assertTrue(lookup_done.query())
        lookup_stream.synchronize()


class TrainPipelineFusedSparseDistTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_optimizer_matches_sync(self) -> None:
        for sharding_type, kernel_type, defer_dp_lookup in [
            (ShardingType.TABLE_WISE.value, EmbeddingComputeKernel.FUSED.value, False),
            (
                ShardingType.DATA_PARALLEL.value,
                EmbeddingComputeKernel.DENSE.value,
                True,
            ),
        ]:
            with self.subTest(sharding_type=sharding_type):
                self._run_async_optimizer_parity(
                    TrainPipelineFusedSparseDist,
                    sharding_type,
                    kernel_type,
                    defer_dp_lookup=defer_dp_lookup,
                )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_optimizer_without_defer_dp_lookup_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "defer_dp_lookup=True"):
            self._run_async_optimizer_parity(
                TrainPipelineFusedSparseDist,
                ShardingType.DATA_PARALLEL.value,
                EmbeddingComputeKernel.DENSE.value,
            )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_optimizer_defer_wait_matches_sync(self) -> None:
        table_wise = (ShardingType.TABLE_WISE.value, EmbeddingComputeKernel.FUSED.value)
        cases: list[tuple[str, tuple[str, str], dict[str, Any]]] = [
            ("data_dist", table_wise, {}),
            ("current", table_wise, {"emb_lookup_stream": "current"}),
            (
                "current_after_data_dist",
                table_wise,
                {
                    "emb_lookup_stream": "current",
                    "embedding_lookup_after_data_dist": True,
                },
            ),
            (
                "data_parallel",
                (ShardingType.DATA_PARALLEL.value, EmbeddingComputeKernel.DENSE.value),
                {"defer_dp_lookup": True},
            ),
            (
                "fsdp1",
                table_wise,
                {
                    "data_parallel_wrapper": _FsdpThenDdpWrapper(
                        ["dense"], lambda module: FSDP(module, use_orig_params=False)
                    )
                },
            ),
        ]
        for name, (sharding_type, kernel_type), kwargs in cases:
            with self.subTest(name):
                _, async_pipeline = self._run_async_optimizer_parity(
                    TrainPipelineFusedSparseDist,
                    sharding_type,
                    kernel_type,
                    async_optimizer_defer_wait=True,
                    **kwargs,
                )
                # The last step recorded an event instead of making the main
                # stream wait.
                self.assertIsNotNone(async_pipeline._async_optimizer_done)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_optimizer_defer_wait_waits_before_zero_grad(self) -> None:
        calls: list[tuple[str, object]] = []
        wait_for_optimizer = TrainPipelineFusedSparseDist.wait_for_optimizer
        zero_grad = CombinedOptimizer.zero_grad

        def recording_wait(pipeline: TrainPipelineFusedSparseDist) -> None:
            calls.append(("wait", pipeline))
            wait_for_optimizer(pipeline)

        def recording_zero_grad(
            optimizer: CombinedOptimizer, set_to_none: bool = False
        ) -> None:
            calls.append(("zero_grad", optimizer))
            zero_grad(optimizer, set_to_none)

        num_batches = 4
        with patch.object(
            TrainPipelineFusedSparseDist, "wait_for_optimizer", recording_wait
        ), patch.object(CombinedOptimizer, "zero_grad", recording_zero_grad):
            _, async_pipeline = self._run_async_optimizer_parity(
                TrainPipelineFusedSparseDist,
                ShardingType.TABLE_WISE.value,
                EmbeddingComputeKernel.FUSED.value,
                num_batches=num_batches,
                async_optimizer_defer_wait=True,
            )

        owners = (async_pipeline, async_pipeline._optimizer)
        self.assertEqual(
            [name for name, owner in calls if any(owner is o for o in owners)],
            ["wait", "zero_grad"] * num_batches,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_async_optimizer_defer_wait_detach_waits(self) -> None:
        _, async_pipeline = self._run_async_optimizer_parity(
            TrainPipelineFusedSparseDist,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            num_batches=4,
            async_optimizer_defer_wait=True,
        )
        pipeline = cast(TrainPipelineFusedSparseDist, async_pipeline)
        with patch.object(
            pipeline, "wait_for_optimizer", wraps=pipeline.wait_for_optimizer
        ) as wait:
            pipeline.detach()
        wait.assert_called_once_with()
        self.assertFalse(pipeline._async_optimizer_armed)

    def _create_dp_sharded_ec(self) -> ShardedEmbeddingCollection:
        module = EmbeddingCollection(
            tables=[
                EmbeddingConfig(
                    name="data_parallel_table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=[_DATA_PARALLEL_FEATURE],
                )
            ],
            device=self.device,
        )
        sharder = EmbeddingCollectionSharder()
        plan = construct_module_sharding_plan(
            module,
            per_param_sharding={"data_parallel_table": data_parallel()},
            local_size=1,
            world_size=1,
            device_type=self.device.type,
            sharder=cast(ModuleSharder[torch.nn.Module], sharder),
        )
        return sharder.shard(
            module=module,
            params=plan,
            env=ShardingEnv.from_process_group(self.pg),
            device=self.device,
        )

    def _create_dp_sharded_ebc(self) -> ShardedEmbeddingBagCollection:
        module = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name="data_parallel_table",
                    embedding_dim=4,
                    num_embeddings=8,
                    feature_names=[_DATA_PARALLEL_FEATURE],
                )
            ],
            device=self.device,
        )
        sharder = EmbeddingBagCollectionSharder()
        plan = construct_module_sharding_plan(
            module,
            per_param_sharding={"data_parallel_table": data_parallel()},
            local_size=1,
            world_size=1,
            device_type=self.device.type,
            sharder=cast(ModuleSharder[torch.nn.Module], sharder),
        )
        return sharder.shard(
            module=module,
            params=plan,
            env=ShardingEnv.from_process_group(self.pg),
            device=self.device,
        )

    def _run_deferred_dp_lookup_parity(
        self,
        reference_model: _DPShardedEmbeddingTrainModel,
        pipeline_model: _DPShardedEmbeddingTrainModel,
    ) -> TrainPipelineFusedSparseDist[KeyedJaggedTensor, torch.Tensor]:
        copy_state_dict(reference_model.state_dict(), pipeline_model.state_dict())

        # Citrine C2: use foreach updates for multi-tensor optimizers.
        reference_optimizer = torch.optim.SGD(
            reference_model.parameters(), lr=0.1, foreach=True
        )
        pipeline_optimizer = torch.optim.SGD(
            pipeline_model.parameters(), lr=0.1, foreach=True
        )
        batches = [
            KeyedJaggedTensor.from_lengths_sync(
                keys=[_DATA_PARALLEL_FEATURE],
                values=torch.tensor([0, 1], device=self.device),
                lengths=torch.tensor([1, 1], device=self.device),
            )
            for _ in range(4)
        ]
        pipeline = TrainPipelineFusedSparseDist(
            model=pipeline_model,
            optimizer=pipeline_optimizer,
            device=self.device,
            execute_all_batches=True,
            emb_lookup_stream="current",
            embedding_lookup_before_optimizer=True,
            defer_dp_lookup=True,
        )
        dataloader = iter(batches)

        for batch in batches[:2]:
            reference_optimizer.zero_grad()
            loss, expected = reference_model(batch)
            loss.backward()
            reference_optimizer.step()

            actual = pipeline.progress(dataloader)

            torch.testing.assert_close(expected, actual)

        return pipeline

    def _assert_equal_to_non_pipelined(
        self,
        sharding_type: str,
        verify_lookup_before_optimizer: bool = False,
        **pipeline_kwargs: object,
    ) -> None:
        """Runs the pipeline against a non-pipelined reference and compares.

        Args:
            sharding_type: sharding type for both models.
            verify_lookup_before_optimizer: verify that the next batch's lookup
                has started when the optimizer step begins.
            pipeline_kwargs: extra kwargs forwarded to TrainPipelineFusedSparseDist.
        """
        data = self._generate_data(
            num_batches=_NUM_BATCHES,
            batch_size=_BATCH_SIZE,
        )
        dataloader = iter(data)

        model = self._setup_model()
        sharded_model, optim = self._generate_sharded_model_and_optimizer(
            model, sharding_type, EmbeddingComputeKernel.FUSED.value, _FUSED_PARAMS
        )
        (
            sharded_model_pipelined,
            optim_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model, sharding_type, EmbeddingComputeKernel.FUSED.value, _FUSED_PARAMS
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = TrainPipelineFusedSparseDist(
            model=sharded_model_pipelined,
            optimizer=optim_pipelined,
            device=self.device,
            execute_all_batches=True,
            # pyre-ignore[6]: kwargs are forwarded verbatim.
            **pipeline_kwargs,
        )

        lookup_verifications = 0

        def verify_lookup_started(
            _optimizer: Optimizer,
            _args: tuple[Any, ...],
            _kwargs: dict[str, Any],
        ) -> None:
            nonlocal lookup_verifications
            context = cast(EmbeddingTrainPipelineContext, pipeline.contexts[1])
            self.assertTrue(context.embedding_a2a_requests)
            lookup_verifications += 1

        if verify_lookup_before_optimizer:
            optim_pipelined.register_step_pre_hook(verify_lookup_started)

        for batch in data[:-2]:
            batch = batch.to(self.device)
            optim.zero_grad()
            loss, pred = sharded_model(batch)
            loss.backward()
            optim.step()

            pred_pipeline = pipeline.progress(dataloader)

            torch.testing.assert_close(pred, pred_pipeline)

        if verify_lookup_before_optimizer:
            self.assertEqual(lookup_verifications, len(data) - 2)

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @patch("torch._utils_internal.justknobs_check", return_value=True)
    def test_new_emb_lookup_stream_equal_to_non_pipelined(
        self, _mock_justknobs_check: MagicMock
    ) -> None:
        """
        Tests that running the embedding lookup on a dedicated stream, rather
        than reusing the data-dist stream, still matches non-pipelined results.
        The lookup then consumes input-dist output across a stream boundary.
        """
        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.TABLE_WISE.value,
            emb_lookup_stream="new",
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @patch("torch._utils_internal.justknobs_check", return_value=True)
    def test_lookup_before_optimizer_equal_to_non_pipelined(
        self, _mock_justknobs_check: MagicMock
    ) -> None:
        """
        Tests hoisting batch i+1's embedding lookup above the dense optimizer.

        Parity holds only because every table here is on the fused compute
        kernel, so its weights are final once backward returns and the dense
        optimizer step the lookup now precedes updates nothing the lookup reads.
        Tables the dense optimizer owns instead -- DATA_PARALLEL shards, or any
        table on a non-fused kernel -- would be read one iteration stale, which
        this configuration deliberately does not cover.
        """
        for sharding_type in (
            ShardingType.TABLE_WISE.value,
            ShardingType.ROW_WISE.value,
        ):
            with self.subTest(sharding_type=sharding_type):
                self._assert_equal_to_non_pipelined(
                    sharding_type=sharding_type,
                    emb_lookup_stream="current",
                    embedding_lookup_before_optimizer=True,
                    verify_lookup_before_optimizer=True,
                )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_embedding_lookup_placements_are_mutually_exclusive(self) -> None:
        model = self._setup_model()
        sharded_model, optimizer = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            _FUSED_PARAMS,
        )

        with self.assertRaisesRegex(ValueError, "alternative placements"):
            TrainPipelineFusedSparseDist(
                model=sharded_model,
                optimizer=optimizer,
                device=self.device,
                embedding_lookup_after_data_dist=True,
                embedding_lookup_before_optimizer=True,
            )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_deferred_dp_lookup_matches_non_pipelined(self) -> None:
        """Deferred EC and EBC lookups observe the current optimizer update."""
        reference_model = _DPShardedEmbeddingTrainModel(
            self._create_dp_sharded_ec(),
            self._create_dp_sharded_ebc(),
            self.device,
        )
        pipeline_model = _DPShardedEmbeddingTrainModel(
            self._create_dp_sharded_ec(),
            self._create_dp_sharded_ebc(),
            self.device,
        )
        # Verifies numerical parity after each optimizer update.
        pipeline = self._run_deferred_dp_lookup_parity(reference_model, pipeline_model)

        # Verifies deferred DP state for both embedding context types.
        context = cast(EmbeddingTrainPipelineContext, pipeline.contexts[0])
        ec_contexts = {
            name: module_context
            for name, module_context in context.module_contexts.items()
            if isinstance(module_context, EmbeddingCollectionContext)
        }
        self.assertEqual(1, len(ec_contexts))
        self.assertTrue(all(ctx.defer_dp_lookup for ctx in ec_contexts.values()))
        ebc_contexts = {
            name: module_context
            for name, module_context in context.module_contexts.items()
            if isinstance(module_context, EmbeddingBagCollectionContext)
        }
        self.assertEqual(1, len(ebc_contexts))
        self.assertTrue(all(ctx.defer_dp_lookup for ctx in ebc_contexts.values()))
        self.assertCountEqual(
            [*ec_contexts, *ebc_contexts],
            pipeline._deferred_dp_module_context_names or [],
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_deferred_stream_fences_equal_to_non_pipelined(self) -> None:
        self._assert_equal_to_non_pipelined(
            sharding_type=ShardingType.TABLE_WISE.value,
            defer_pipeline_stream_fences=True,
        )

    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    # 8 combinations of the axes below; sample all of them so coverage does not
    # depend on which examples hypothesis happens to draw.
    @settings(max_examples=8, deadline=None)
    @given(
        enqueue_batch_after_forward=st.booleans(),
        embedding_lookup_after_data_dist=st.booleans(),
        sharding_type=st.sampled_from(
            [
                ShardingType.TABLE_WISE.value,
                ShardingType.ROW_WISE.value,
            ]
        ),
    )
    def test_equal_to_non_pipelined(
        self,
        enqueue_batch_after_forward: bool,
        embedding_lookup_after_data_dist: bool,
        sharding_type: str,
    ) -> None:
        """
        Tests TrainPipelineFusedSparseDist with various parameter combinations
        produces same results as non-pipelined execution.
        """
        self._assert_equal_to_non_pipelined(
            sharding_type=sharding_type,
            enqueue_batch_after_forward=enqueue_batch_after_forward,
            embedding_lookup_after_data_dist=embedding_lookup_after_data_dist,
        )


class TrainPipelineFusedSparseDistSelectiveStreamTest(TrainPipelineSparseDistTestBase):
    @unittest.skipIf(
        not torch.cuda.is_available(),
        "Not enough GPUs, this test requires at least one GPU",
    )
    @patch("torch._utils_internal.justknobs_check", return_value=True)
    def test_selective_new_stream_matches_non_pipelined(
        self, _mock_justknobs_check: MagicMock
    ) -> None:
        data = self._generate_data(num_batches=12, batch_size=32)
        dataloader = iter(data)
        fused_params = {"stochastic_rounding": False}

        model = self._setup_model()
        sharded_model, optimizer = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            fused_params,
        )
        (
            sharded_model_pipelined,
            optimizer_pipelined,
        ) = self._generate_sharded_model_and_optimizer(
            model,
            ShardingType.TABLE_WISE.value,
            EmbeddingComputeKernel.FUSED.value,
            fused_params,
        )
        copy_state_dict(
            sharded_model.state_dict(), sharded_model_pipelined.state_dict()
        )

        pipeline = TrainPipelineFusedSparseDist(
            model=sharded_model_pipelined,
            optimizer=optimizer_pipelined,
            device=self.device,
            execute_all_batches=True,
            enqueue_batch_after_forward=True,
            emb_lookup_stream="new_for:sparse.ebc",
        )

        for batch in data[:-2]:
            batch = batch.to(self.device)
            optimizer.zero_grad()
            loss, prediction = sharded_model(batch)
            loss.backward()
            optimizer.step()

            pipeline_prediction = pipeline.progress(dataloader)
            torch.testing.assert_close(prediction, pipeline_prediction)

        selected_module = pipeline._selective_emb_lookup_module
        self.assertIsNotNone(selected_module)
        if selected_module is not None:
            self.assertEqual(
                getattr(selected_module.forward, "name", None), "sparse.ebc"
            )
        self.assertIsNot(
            pipeline._selective_emb_lookup_stream, pipeline._data_dist_stream
        )
        self.assertGreater(len(pipeline._pipelined_modules), 1)
