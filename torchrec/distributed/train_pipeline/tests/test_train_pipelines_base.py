#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import os
import unittest
from typing import Any, Callable, cast, Dict, List, Optional, Tuple, Type

import torch
import torch.distributed as dist
from torch import nn, optim
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torchrec.distributed import DistributedModelParallel
from torchrec.distributed.model_parallel import (
    DataParallelWrapper,
    DefaultDataParallelWrapper,
)
from torchrec.distributed.test_utils.emb_sharder import (
    TestEBCSharder,
    TestEBCSharderMCH,
)
from torchrec.distributed.test_utils.test_model import ModelInput, TestSparseNN
from torchrec.distributed.test_utils.test_sharding import copy_state_dict
from torchrec.distributed.train_pipeline.async_optimizer import _AsyncOptimizerRunner
from torchrec.distributed.train_pipeline.train_pipelines import TrainPipelineSparseDist
from torchrec.distributed.types import ModuleSharder, ShardingEnv
from torchrec.modules.embedding_configs import DataType, EmbeddingBagConfig
from torchrec.optim.keyed import CombinedOptimizer, KeyedOptimizerWrapper
from torchrec.optim.optimizers import in_backward_optimizer_filter
from torchrec.test_utils import init_distributed_single_host


def _runner_of(pipeline: TrainPipelineSparseDist) -> _AsyncOptimizerRunner:
    """The async optimizer runner of a pipeline built with one."""
    runner = pipeline._async_runner
    assert runner is not None
    return runner


def split_dtensor_params(
    params: Dict[str, torch.Tensor],
) -> List[Dict[str, torch.Tensor]]:
    """
    Splits ``params`` into plain tensors and FSDP2's DTensors, dropping an empty
    part, since a foreach optimizer kernel can't mix the two.
    """
    parts: List[Dict[str, torch.Tensor]] = [
        {name: p for name, p in params.items() if not isinstance(p, DTensor)},
        {name: p for name, p in params.items() if isinstance(p, DTensor)},
    ]
    return [part for part in parts if part]


class _FsdpThenDdpWrapper(DataParallelWrapper):
    """
    Replaces the named children of the model with ``wrap_fn(child)`` (an FSDP
    wrapping), then, with ``ddp``, wraps the model in a DDP that ignores the
    FSDP-managed params, as a model that combines FSDP and DDP does.
    """

    def __init__(
        self,
        fsdp_children: List[str],
        wrap_fn: Callable[[nn.Module], nn.Module],
        ddp: bool = True,
    ) -> None:
        self._fsdp_children = fsdp_children
        self._wrap_fn = wrap_fn
        self._ddp = ddp

    def wrap(
        self,
        dmp: DistributedModelParallel,
        env: ShardingEnv,
        device: torch.device,
    ) -> None:
        module = dmp._dmp_wrapped_module
        for name in self._fsdp_children:
            setattr(module, name, self._wrap_fn(getattr(module, name)))
        if not self._ddp:
            return
        # Every param under an FSDP child, whether FSDP1 (flat or original) or FSDP2.
        fsdp_param_names = [
            name
            for name, _ in module.named_parameters()
            if any(name.startswith(f"{child}.") for child in self._fsdp_children)
        ]
        DefaultDataParallelWrapper(params_to_ignore=fsdp_param_names).wrap(
            dmp, env, device
        )


class TrainPipelineSparseDistTestBase(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["MASTER_ADDR"] = str("localhost")
        backend = "gloo"
        if torch.cuda.is_available():
            backend = "nccl"
        self.pg = init_distributed_single_host(backend=backend, rank=0, world_size=1)

        num_features = 4
        num_weighted_features = 2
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

        self.device = torch.device("cuda:0")
        self.pipeline_class = TrainPipelineSparseDist

    def tearDown(self) -> None:
        super().tearDown()
        dist.destroy_process_group(self.pg)

    def _generate_data(
        self,
        num_batches: int = 5,
        batch_size: int = 1,
        max_feature_lengths: Optional[List[int]] = None,
    ) -> List[ModelInput]:
        return [
            ModelInput.generate(
                tables=self.tables,
                weighted_tables=self.weighted_tables,
                batch_size=batch_size,
                world_size=1,
                num_float_features=10,
                max_feature_lengths=max_feature_lengths,
            )[0]
            for i in range(num_batches)
        ]

    def _set_table_weights_precision(self, dtype: DataType) -> None:
        for i in range(len(self.tables)):
            self.tables[i].data_type = dtype

        for i in range(len(self.weighted_tables)):
            self.weighted_tables[i].data_type = dtype

    def _setup_model(
        self,
        model_type: Type[nn.Module] = TestSparseNN,
        enable_fsdp: bool = False,
        postproc_module: Optional[nn.Module] = None,
        max_feature_lengths: Optional[Dict[str, int]] = None,
        zch: bool = False,
    ) -> nn.Module:
        # Create ZCH kwargs arguments if provided
        zch_kwargs = None
        if zch:
            zch_kwargs = {
                table.name: {
                    "mc_type": "sort-zch",
                    "input_hash_size": 4000,
                }
                for table in self.tables
            }
        unsharded_model = model_type(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            dense_device=self.device,
            sparse_device=torch.device("meta"),
            postproc_module=postproc_module,
            max_feature_lengths=max_feature_lengths,
            zch_kwargs=zch_kwargs,
        )
        if enable_fsdp:
            # pyrefly: ignore[missing-attribute]
            unsharded_model.over.dhn_arch.linear0 = FSDP(
                #  attribute `dhn_arch`.
                # pyrefly: ignore[missing-attribute]
                unsharded_model.over.dhn_arch.linear0
            )
            # pyrefly: ignore[missing-attribute]
            unsharded_model.over.dhn_arch.linear1 = FSDP(
                #  attribute `dhn_arch`.
                # pyrefly: ignore[missing-attribute]
                unsharded_model.over.dhn_arch.linear1
            )
            #  `dhn_arch`.
            # pyrefly: ignore[missing-attribute]
            unsharded_model.over.dhn_arch = FSDP(unsharded_model.over.dhn_arch)

        return unsharded_model

    def _generate_sharded_model_and_optimizer(
        self,
        model: nn.Module,
        sharding_type: str,
        kernel_type: str,
        fused_params: Optional[Dict[str, Any]] = None,
        data_parallel_wrapper: Optional[DataParallelWrapper] = None,
    ) -> Tuple[nn.Module, Optimizer]:
        sharder = TestEBCSharder(
            sharding_type=sharding_type,
            kernel_type=kernel_type,
            fused_params=fused_params,
        )
        mc_sharder = TestEBCSharderMCH(
            sharding_type=sharding_type,
            kernel_type=kernel_type,
            fused_params=fused_params,
        )
        sharded_model = DistributedModelParallel(
            module=copy.deepcopy(model),
            env=ShardingEnv.from_process_group(self.pg),
            init_data_parallel=False,
            device=self.device,
            sharders=[
                cast(
                    ModuleSharder[nn.Module],
                    sharder,
                ),
                cast(
                    ModuleSharder[nn.Module],
                    mc_sharder,
                ),
            ],
            data_parallel_wrapper=data_parallel_wrapper,
        )
        # default fused optimizer is SGD w/ lr=0.1; we need to drop params
        fused_named_parameters: List[str] = [
            x for x in DistributedModelParallel._sharded_parameter_names(sharded_model)
        ]
        optimizer = optim.SGD(
            [
                y
                for x, y in sharded_model.named_parameters()
                if x not in fused_named_parameters
            ],
            lr=0.1,
        )
        return sharded_model, optimizer

    def _shard_model(
        self,
        model: nn.Module,
        sharding_type: str,
        kernel_type: str,
        data_parallel_wrapper: Optional[DataParallelWrapper] = None,
    ) -> DistributedModelParallel:
        """Shards ``model`` without initializing data parallelism yet."""
        sharded_model, _ = self._generate_sharded_model_and_optimizer(
            model,
            sharding_type,
            kernel_type,
            data_parallel_wrapper=data_parallel_wrapper,
        )
        return cast(DistributedModelParallel, sharded_model)

    def _setup_ddp_model_and_optimizer(
        self,
        model: nn.Module,
        sharding_type: str,
        kernel_type: str,
        combined_optimizer: bool = True,
    ) -> Tuple[DistributedModelParallel, Optimizer]:
        """
        Shards ``model`` with DDP enabled and returns it with an Adam optimizer over
        the remaining (dense) parameters. With ``combined_optimizer``, the Adam
        optimizer is combined with the model's fused optimizer.
        """
        return self._init_data_parallel_and_optimizer(
            self._shard_model(model, sharding_type, kernel_type), combined_optimizer
        )

    def _init_data_parallel_and_optimizer(
        self, sharded_model: DistributedModelParallel, combined_optimizer: bool = True
    ) -> Tuple[DistributedModelParallel, Optimizer]:
        """
        Initializes the model's data parallelism (DDP unless its
        ``data_parallel_wrapper`` does otherwise) and returns it with an Adam
        optimizer over the dense parameters, combined with the fused optimizer
        when ``combined_optimizer``.
        """
        # _shard_model skips data parallelism, and enable_async_optimizer_step refuses dense
        # params that nothing reduces.
        sharded_model.init_data_parallel()
        dense_param_groups = split_dtensor_params(
            dict(in_backward_optimizer_filter(sharded_model.named_parameters()))
        )
        if not combined_optimizer:
            return sharded_model, optim.Adam(
                [{"params": list(group.values())} for group in dense_param_groups],
                lr=0.01,
                foreach=True,
            )
        dense_optimizers = [
            KeyedOptimizerWrapper(
                group,
                lambda params: optim.Adam(params, lr=0.01, foreach=True),
            )
            for group in dense_param_groups
        ]
        return sharded_model, CombinedOptimizer(
            [sharded_model.fused_optimizer, *dense_optimizers]
        )

    def _run_async_optimizer_parity(
        self,
        pipeline_class: Type[TrainPipelineSparseDist],
        sharding_type: str,
        kernel_type: str,
        num_batches: int = 10,
        combined_optimizer: bool = True,
        optimizer_factory: Optional[Callable[[CombinedOptimizer], Optimizer]] = None,
        data_parallel_wrapper: Optional[DataParallelWrapper] = None,
        **pipeline_kwargs: Any,
    ) -> Tuple[TrainPipelineSparseDist, TrainPipelineSparseDist]:
        """
        Trains the same model with and without ``enable_async_optimizer_step`` and checks
        that every step's output and the final parameters match, and that the
        async pipeline was enabled. With ``optimizer_factory``, both pipelines get the
        optimizer it builds from the combined optimizer. ``data_parallel_wrapper``
        replaces the default DDP wrapping of both models. Returns the sync and
        async pipelines.
        """
        model = self._setup_model()
        data = self._generate_data(num_batches=num_batches, batch_size=32)
        sync_model = self._shard_model(
            model, sharding_type, kernel_type, data_parallel_wrapper
        )
        async_model = self._shard_model(
            model, sharding_type, kernel_type, data_parallel_wrapper
        )
        # Copy before data parallelism wraps the models: an FSDP's state dict does
        # not write back to its parameters.
        copy_state_dict(async_model.state_dict(), sync_model.state_dict())
        sync_model, sync_optimizer = self._init_data_parallel_and_optimizer(
            sync_model, combined_optimizer
        )
        async_model, async_optimizer = self._init_data_parallel_and_optimizer(
            async_model, combined_optimizer
        )
        if optimizer_factory is not None:
            sync_optimizer = optimizer_factory(cast(CombinedOptimizer, sync_optimizer))
            async_optimizer = optimizer_factory(
                cast(CombinedOptimizer, async_optimizer)
            )

        sync_pipeline = pipeline_class(
            model=sync_model,
            optimizer=sync_optimizer,
            device=self.device,
            **pipeline_kwargs,
        )
        async_pipeline = pipeline_class(
            model=async_model,
            optimizer=async_optimizer,
            device=self.device,
            enable_async_optimizer_step=True,
            **pipeline_kwargs,
        )
        sync_iter, async_iter = iter(data), iter(data)
        for _ in range(num_batches):
            torch.testing.assert_close(
                async_pipeline.progress(async_iter), sync_pipeline.progress(sync_iter)
            )

        self.assertTrue(_runner_of(async_pipeline).enabled)
        self.assertIsNone(sync_pipeline._async_runner)
        async_params = dict(async_model.named_parameters())
        for name, param in sync_model.named_parameters():
            torch.testing.assert_close(async_params[name], param)
        return sync_pipeline, async_pipeline
