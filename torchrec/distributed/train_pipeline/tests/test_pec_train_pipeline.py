#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import unittest
from dataclasses import replace
from typing import cast, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from parameterized import parameterized
from torchrec.distributed.comm_ops import set_gradient_division
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs_registry,
    QCommsConfig,
)
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.pec_embedding import (
    PECEmbeddingCollectionSharder,
    ShardedPECEmbeddingCollection,
)
from torchrec.distributed.planner import (
    EmbeddingShardingPlanner,
    ParameterConstraints,
    Topology,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.test_utils.test_model import (
    ModelInput,
    TestPECMixedEmbeddingSparseArch,
)
from torchrec.distributed.test_utils.test_sharding import copy_state_dict
from torchrec.distributed.train_pipeline.pec_train_pipeline import TrainPipelinePEC
from torchrec.distributed.types import ModuleSharder, ShardingEnv, ShardingPlan
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
from torchrec.optim.warmup import WarmupOptimizer, WarmupPolicy, WarmupStage
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.test_utils import skip_if_asan_class


class _ReverseSparseFeatures(nn.Module):
    def forward(self, batch: ModelInput) -> ModelInput:
        features = batch.idlist_features
        assert isinstance(features, KeyedJaggedTensor)
        order = list(reversed(range(len(features.keys()))))
        return replace(batch, idlist_features=features.permute(order))


class _PECWithPostproc(TestPECMixedEmbeddingSparseArch):
    def __init__(
        self,
        tables: List[EmbeddingBagConfig] | List[EmbeddingConfig],
        dense_device: torch.device,
        sparse_device: torch.device | None = None,
    ) -> None:
        super().__init__(
            tables=tables, dense_device=dense_device, sparse_device=sparse_device
        )
        self.postproc = _ReverseSparseFeatures()

    def sparse_forward(self, input: ModelInput) -> torch.Tensor:
        return super().sparse_forward(self.postproc(input))


def _create_warmup_optimizer(
    model: DistributedModelParallel, num_batches: int
) -> tuple[CombinedOptimizer, WarmupOptimizer]:
    pec_modules = [
        module
        for module in model.modules()
        if isinstance(module, ShardedPECEmbeddingCollection)
    ]
    assert len(pec_modules) == 1
    sparse_optimizer = WarmupOptimizer(
        pec_modules[0]._embedding_collection.fused_optimizer,
        [WarmupStage(policy=WarmupPolicy.LINEAR, max_iters=num_batches, value=0.25)],
        lr=0.4,
    )
    assert sparse_optimizer.param_groups, "Requires a fused PEC optimizer"
    dense_optimizer = KeyedOptimizerWrapper(
        dict(model.named_parameters()),
        # Citrine C2: foreach=True batches the dense parameter updates.
        lambda params: optim.SGD(params, lr=0.1, foreach=True),
    )
    return (
        CombinedOptimizer([("sparse", sparse_optimizer), ("dense", dense_optimizer)]),
        sparse_optimizer,
    )


def _test_pec_pipeline_numerical(
    rank: int,
    world_size: int,
    tables: List[EmbeddingBagConfig],
    ec_tables: List[EmbeddingConfig],
    data: List[Tuple[ModelInput, List[ModelInput]]],
    backend: str = "nccl",
    local_size: Optional[int] = None,
    qcomms_config: QCommsConfig | None = None,
    use_custom_ec_sharder: bool = False,
    use_warmup: bool = False,
    enable_inplace_copy_batch: bool = False,
    pipeline_postproc: bool = False,
    use_index_dedup: bool = False,
) -> None:
    """Compares PEC pipeline output with a non-pipelined forward.

    Creates two identical sharded models with the same weights:
    - no-pipeline: standard forward + backward + optimizer step
    - pipeline: TrainPipelinePEC.progress()

    The predictions must match exactly -- PEC's NOL deferral is index-safe.
    """
    with MultiProcessContext(rank, world_size, backend, local_size) as ctx:
        torch.manual_seed(42)
        # The reference uses the same gradient sum as PEC's custom backward.
        # This process-local setting keeps normalization identical in both models.
        set_gradient_division(False)

        all_tables: List[EmbeddingBagConfig | EmbeddingConfig] = []
        all_tables.extend(tables)
        all_tables.extend(ec_tables)

        # Meta-device arch for sharding; a real-device copy holds the ground-truth
        # weights copied into both sharded models.
        arch_type = (
            _PECWithPostproc if pipeline_postproc else TestPECMixedEmbeddingSparseArch
        )
        sparse_arch = arch_type(
            # pyrefly: ignore [bad-argument-type]
            tables=all_tables,
            dense_device=ctx.device,
            sparse_device=torch.device("meta"),
        )
        reference_arch = arch_type(
            # pyrefly: ignore [bad-argument-type]
            tables=all_tables,
            dense_device=ctx.device,
        )

        ebc_sharder = cast(ModuleSharder[nn.Module], EmbeddingBagCollectionSharder())
        registry = (
            get_qcomm_codecs_registry(qcomms_config, device=ctx.device)
            if qcomms_config is not None
            else None
        )
        pec_sharder = cast(
            ModuleSharder[nn.Module],
            PECEmbeddingCollectionSharder(
                ec_sharder=(
                    EmbeddingCollectionSharder(
                        qcomm_codecs_registry=registry,
                        use_index_dedup=use_index_dedup,
                    )
                    if use_custom_ec_sharder or use_index_dedup
                    else None
                ),
                qcomm_codecs_registry=registry,
            ),
        )
        sharders = [ebc_sharder, pec_sharder]

        planner = EmbeddingShardingPlanner(
            topology=Topology(
                world_size=world_size,
                compute_device=ctx.device.type,
                local_world_size=local_size,
            ),
            constraints=(
                {
                    table.name: ParameterConstraints(compute_kernels=["fused"])
                    for table in ec_tables
                }
                if use_warmup
                else None
            ),
        )
        plan: ShardingPlan = planner.collective_plan(sparse_arch, sharders, ctx.pg)

        sharded_arch_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=plan,
            # pyrefly: ignore [bad-argument-type]
            env=ShardingEnv.from_process_group(ctx.pg),
            sharders=sharders,
            device=ctx.device,
            init_data_parallel=True,
        ).to(ctx.device)

        sharded_arch_no_pipeline = DistributedModelParallel(
            module=copy.deepcopy(sparse_arch),
            plan=plan,
            # pyrefly: ignore [bad-argument-type]
            env=ShardingEnv.from_process_group(ctx.pg),
            sharders=sharders,
            device=ctx.device,
            init_data_parallel=True,
        ).to(ctx.device)

        # Both the default and caller-supplied EC sharders use their constructor
        # registry when creating the inner sharded EC.
        if qcomms_config is not None:
            for module in sharded_arch_pipeline.modules():
                if isinstance(module, ShardedPECEmbeddingCollection):
                    assert (
                        module._embedding_collection.qcomm_codecs_registry is not None
                    )
                    assert (
                        module._embedding_collection.qcomm_codecs_registry
                        is module.qcomm_codecs_registry
                    )

        # Copy identical ground-truth weights into both sharded models.
        copy_state_dict(
            sharded_arch_no_pipeline.state_dict(), reference_arch.state_dict()
        )
        copy_state_dict(sharded_arch_pipeline.state_dict(), reference_arch.state_dict())

        local_batches = [rank_batches[ctx.rank] for _, rank_batches in data]
        batches = [batch.to(ctx.device) for batch in local_batches]
        dataloader = iter(local_batches if enable_inplace_copy_batch else batches)

        # Citrine C2: foreach=True for multi-tensor optimizer execution. Both
        # optimizers use the same setting so the numerical comparison below
        # stays exact.
        optimizer_no_pipeline: torch.optim.Optimizer = optim.SGD(
            sharded_arch_no_pipeline.parameters(), lr=0.1, foreach=True
        )
        optimizer_pipeline: torch.optim.Optimizer = optim.SGD(
            sharded_arch_pipeline.parameters(), lr=0.1, foreach=True
        )

        warmup_no_pipeline = None
        warmup_pipeline = None
        if use_warmup:
            optimizer_no_pipeline, warmup_no_pipeline = _create_warmup_optimizer(
                sharded_arch_no_pipeline, len(batches)
            )
            optimizer_pipeline, warmup_pipeline = _create_warmup_optimizer(
                sharded_arch_pipeline, len(batches)
            )

        pipeline = TrainPipelinePEC(
            sharded_arch_pipeline,
            optimizer_pipeline,
            ctx.device,
            pipeline_postproc=pipeline_postproc,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
        )
        assert pipeline._enable_inplace_copy_batch == enable_inplace_copy_batch

        # The warmup case drains all batches, including the final deferred update.
        test_batches = batches if use_warmup else batches[:-2]
        for batch in test_batches:
            optimizer_no_pipeline.zero_grad()
            loss, pred = sharded_arch_no_pipeline(batch)
            loss.backward()
            optimizer_no_pipeline.step()

            pred_pipeline = pipeline.progress(dataloader)

            # pyrefly: ignore [missing-attribute]
            torch.testing.assert_close(pred_pipeline.cpu(), pred.cpu())

        if use_warmup:
            assert warmup_pipeline is not None and warmup_no_pipeline is not None
            assert warmup_pipeline._get_warmup_state() == (len(batches), 0)
            assert warmup_no_pipeline._get_warmup_state() == (len(batches), 0)
            for group in warmup_pipeline.param_groups:
                assert abs(group["lr"] - 0.4) < 1e-7

            # The final comparison includes embedding updates invisible to earlier
            # predictions, as well as dense parameters trained by the outer step.
            reference_params = dict(sharded_arch_no_pipeline.named_parameters())
            for name, parameter in sharded_arch_pipeline.named_parameters():
                torch.testing.assert_close(
                    parameter,
                    reference_params[name],
                    msg=lambda message, name=name: f"{name}: {message}",
                )

        # _pipeline_model (run during fill) must have discovered every sharded
        # PEC module in the model -- the pipeline's PEC index should match the
        # PEC modules actually present in the sharded model.
        num_model_pec_modules = sum(
            isinstance(module, ShardedPECEmbeddingCollection)
            for module in sharded_arch_pipeline.modules()
        )
        assert num_model_pec_modules > 0, "expected at least one sharded PEC module"
        assert len(pipeline._pec_modules) == num_model_pec_modules, (
            f"pipeline indexed {len(pipeline._pec_modules)} PEC modules but the "
            f"model has {num_model_pec_modules}"
        )


@skip_if_asan_class
@unittest.skipIf(
    not torch.distributed.is_nccl_available() or torch.cuda.device_count() < 2,
    "Requires NCCL and two GPUs",
)
class TrainPipelinePECTest(MultiProcessTestBase):
    """Multi-process tests for TrainPipelinePEC."""

    @parameterized.expand(
        [
            ("unquantized", None),
            (
                "fp16_bf16",
                QCommsConfig(
                    forward_precision=CommType.FP16,
                    backward_precision=CommType.BF16,
                ),
            ),
            (
                "bf16_fp16_scaled",
                QCommsConfig(
                    forward_precision=CommType.BF16,
                    backward_precision=CommType.FP16,
                    backward_loss_scale=8.0,
                ),
            ),
            (
                "fp8_rowwise",
                QCommsConfig(
                    forward_precision=CommType.FP8,
                    backward_precision=CommType.FP8,
                    fp8_quantize_dim=8,
                    fp8_quantize_dim_bwd=8,
                ),
            ),
            (
                "provided_ec_sharder",
                QCommsConfig(
                    forward_precision=CommType.FP16,
                    backward_precision=CommType.BF16,
                ),
                True,
            ),
            ("warmup", None, False, True),
            ("inplace_copy_batch", None, False, False, True),
            ("postproc", None, False, False, False, True),
            ("index_dedup", None, False, False, False, False, True),
        ]
    )
    def test_pipeline_numerical(
        self,
        name: str,
        qcomms_config: QCommsConfig | None,
        use_custom_ec_sharder: bool = False,
        use_warmup: bool = False,
        enable_inplace_copy_batch: bool = False,
        pipeline_postproc: bool = False,
        use_index_dedup: bool = False,
    ) -> None:
        """Verifies PEC pipeline predictions match the non-pipelined forward."""
        WORLD_SIZE = 2
        D = 8

        ebc_tables = [
            EmbeddingBagConfig(
                name="ebc_table_0",
                feature_names=["ebc_feature_0"],
                embedding_dim=D,
                num_embeddings=100,
            ),
        ]

        ec_tables = [
            EmbeddingConfig(
                name="ec_table_0",
                feature_names=["ec_feature_0"],
                embedding_dim=D,
                num_embeddings=100,
            ),
            EmbeddingConfig(
                name="ec_table_1",
                feature_names=["ec_feature_1"],
                embedding_dim=D,
                num_embeddings=100,
            ),
        ]

        all_tables: List[EmbeddingBagConfig | EmbeddingConfig] = []
        all_tables.extend(ebc_tables)
        all_tables.extend(ec_tables)

        torch.manual_seed(42)

        data = [
            ModelInput.generate(
                # pyrefly: ignore [bad-argument-type]
                tables=all_tables,
                weighted_tables=[],
                batch_size=10,
                world_size=WORLD_SIZE,
                num_float_features=10,
            )
            for _ in range(7)
        ]

        self._run_multi_process_test(
            callable=_test_pec_pipeline_numerical,
            world_size=WORLD_SIZE,
            tables=ebc_tables,
            ec_tables=ec_tables,
            data=data,
            qcomms_config=qcomms_config,
            use_custom_ec_sharder=use_custom_ec_sharder,
            use_warmup=use_warmup,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            pipeline_postproc=pipeline_postproc,
            use_index_dedup=use_index_dedup,
        )
