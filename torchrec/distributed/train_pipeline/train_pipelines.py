#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import abc
import contextlib
import logging
from collections import deque
from dataclasses import dataclass
from enum import Enum, unique
from typing import (
    Any,
    Callable,
    cast,
    ContextManager,
    Deque,
    Dict,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
    Type,
    TYPE_CHECKING,
    Union,
)

import torch
from torch.autograd.profiler import record_function
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.comm_ops import Request  # noqa: F401
from torchrec.distributed.dist_data import KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding import EmbeddingCollectionAwaitable  # noqa: F401
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionAwaitable,  # noqa: F401
)
from torchrec.distributed.fp_embeddingbag import (
    ShardedFeatureProcessedEmbeddingBagCollection,
)

try:
    from torchrec.distributed.logger import one_time_rank0_logger
except Exception:
    # Safety measure against torch package issues: old packages may not have
    # these symbols in their archived torchrec.distributed.logger
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.train_pipelines.import_failure.logger"
    )
    one_time_rank0_logger = logging.getLogger(__name__)


try:
    from torchrec.distributed.logging_handlers import (
        EventLoggingHandler,
        log_inplace_copy_batch,
        TorchrecComponent,
    )
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.train_pipelines.import_failure.logging_handlers"
    )

    if TYPE_CHECKING:
        from torchrec.distributed.logging_handlers import (
            EventLoggingHandler,
            log_inplace_copy_batch,
            TorchrecComponent,
        )
    else:
        from enum import Enum as _Enum

        class TorchrecComponent(_Enum):
            TRAIN_PIPELINE = "train_pipeline"

        class EventLoggingHandler:
            @staticmethod
            def event_logger(*args: object, **kwargs: object) -> Callable:
                def decorator(func: Callable) -> Callable:
                    return func

                return decorator

        def log_inplace_copy_batch(*args: object, **kwargs: object) -> None:
            pass


from torchrec.distributed.attributed_logging import attributed_logger
from torchrec.distributed.model_parallel import DistributedModelParallel, ShardedModule
from torchrec.distributed.train_pipeline.backward_injection import (
    BackwardHookWork,
    InjectionSite,
    register_backward_hook,
)
from torchrec.distributed.train_pipeline.batch_attribution import (
    unwrap_attributed_batch,
)
from torchrec.distributed.train_pipeline.pipeline_context import (
    EmbeddingTrainPipelineContext,
    In,
    Out,
    PrefetchTrainPipelineContext,
    TrainPipelineContext,
    TrainPipelineContextLite,
)
from torchrec.distributed.train_pipeline.pipeline_stage import (
    PipelineStage,
    RunnableType,
    StageOut,
    StageOutputWithEvent,
)
from torchrec.distributed.train_pipeline.runtime_forwards import (
    EmbeddingPipelinedForward,
    InSyncEmbeddingPipelinedForward,
    PipelinedForward,
    PrefetchPipelinedForward,
)
from torchrec.distributed.train_pipeline.tracing import PipelinedPostproc
from torchrec.distributed.train_pipeline.types import PipelineState
from torchrec.distributed.train_pipeline.utils import (
    _batch_tensor_size,
    _clear_input_dist_tensors,
    _override_input_dist_forwards,
    _pipeline_detach_model,
    _rewrite_model,
    _start_data_dist,
    _start_embedding_lookup,
    _to_device,
    _wait_data_dist,
    _wait_for_batch,
    _wait_for_events,
    async_optimizer_unsupported_reason,
    AsyncInplaceCopyMixin,
    DataLoadingThread,
    ddp_managed_param_ids,
    find_ddp_modules,
    find_modules_of_type,
    fsdp1_managed_param_ids,
    fsdp2_managed_param_ids,
    fsdp2_roots,
    fsdp2_supports_manual_finalization,
    has_step_hooks,
    is_deferred_dp_supported,
    prefetch_embeddings,
    use_context_for_postprocs,
)
from torchrec.distributed.types import Awaitable, NoWait, ShardingType  # noqa: F401
from torchrec.pt2.checks import is_torchdynamo_compiling
from torchrec.pt2.utils import default_pipeline_input_transformer
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Pipelineable

try:
    # This is a safety measure against torch package issues for when
    # Torchrec is included in the inference side model code. We should
    # remove this once we are sure all model side packages have the required
    # dependencies
    from torchrec.distributed.logger import _torchrec_method_logger
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure._torchrec_method_logger"
    )

    def _torchrec_method_logger(*args, **kwargs):
        """A no-op decorator that accepts any arguments."""

        def decorator(func):
            return func

        return decorator


logger: logging.Logger = logging.getLogger(__name__)

# Ends every error async_optimizer raises.
_ASYNC_OPTIMIZER_OFF_HINT = "turn off async_optimizer to use the regular optimizer step"

# This is required to support older torch package export for older models
try:
    from torchrec.distributed.comm_ops import torchrec_use_sync_collectives
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure.torchrec_use_sync_collectives"
    )
    logger.warning("torchrec_use_sync_collectives is not available")


torch.ops.import_module("fbgemm_gpu.sparse_ops")


# Note: doesn't make much sense but better than throwing.
# Somehow some users would mess up their dependency when using torch package,
# and we cannot fix their problem sorry
has_2d_support = True
try:
    from torchrec.distributed.model_parallel import DMPCollection
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure.DMPCollection"
    )
    logger.warning("DMPCollection is not available. 2D sharding is not supported.")
    has_2d_support = False


class ModelDetachedException(Exception):
    pass


def _attributed_model_forward(
    model_forward: Callable[..., Tuple[torch.Tensor, Out]],
    *,
    owner: Callable[[Optional[In]], object | None],
) -> Callable[..., Tuple[torch.Tensor, Out]]:
    def call_model(
        batch: Optional[In], *args: Any, **kwargs: Any
    ) -> Tuple[torch.Tensor, Out]:
        return model_forward(batch, *args, **kwargs)

    return attributed_logger("forward", owner=owner)(call_model)


class TrainPipeline(abc.ABC, Generic[In, Out]):
    _last_processed_batch_metadata: object | None = None

    @abc.abstractmethod
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        pass

    def __init__(self) -> None:
        # pipeline state such as in foward, in backward etc, used in training recover scenarios
        self._state: PipelineState = PipelineState.IDLE
        self._last_processed_batch_metadata = None

        logger.info(f"TrainPipeline class: {type(self)}")
        one_time_rank0_logger.info(f"TrainPipeline class: {type(self)}")

    @property
    def supports_batch_attribution(self) -> bool:
        """Whether this pipeline implements the batch-attribution contract.

        Existing subclasses remain compatible by defaulting to unsupported. A
        pipeline that changes batch ownership in ``progress`` must either expose
        matching attribution accessors or remain unsupported.
        """
        return False

    def _get_optimizer_context(
        self,
    ) -> TrainPipelineContextLite | TrainPipelineContext | None:
        """Return the batch context owning the current optimizer operation."""
        return None

    def get_last_processed_batch_metadata(self) -> object | None:
        """Return metadata for the latest successfully processed batch.

        The value must not advance when processing fails and is ``None`` when
        no batch has completed or attribution is unsupported.
        """
        return self._last_processed_batch_metadata

    def get_current_batch_index(self) -> Optional[int]:
        """Return the pipeline-relative index owning the in-flight operation.

        The value is ``None`` when no batch is active or attribution is
        unsupported.
        """
        return None

    def sync_embeddings(
        self,
        model: torch.nn.Module,
        interval_batches: Optional[int],
        context: Optional[TrainPipelineContext] = None,
    ) -> None:
        """
        Sync the embedding weights and fused optimizer states across replicas.
        Only enabled if DMPCollection is used to shard the model.
        Otherwise this is a no op.
        """
        if (
            not has_2d_support
            or not isinstance(model, DMPCollection)
            or interval_batches is None
        ):
            return

        if not context:
            logger.warning(
                f"{self.__class__.__name__} does not support context (not expected). "
                "Embedding weight sync is disabled."
            )
            return
        one_time_rank0_logger.info(f"2D sharding used in {self.__class__.__name__}")
        index = context.index
        assert (
            index is not None
        ), f"{self.__class__.__name__} context does not provide number of batches: {context=}"
        if index % interval_batches == 0:
            with record_function("## dmp_collection_sync ##"):
                model.sync()

    def reset(self) -> None:
        """
        Reset the pipeline state. Override in subclasses if custom reset logic is needed.

        Call before switching to a new dataloader iterator when batches already
        prefetched from the previous iterator must not be consumed, e.g. after a
        warmup or compile phase. It drops all in-flight batches and their contexts
        and clears the dataloader-exhausted state, so the next
        `progress(new_iter)` only yields batches from `new_iter`. Without
        `reset()`, a mid-stream iterator switch may still yield batches prefetched
        from the previous iterator.
        """
        pass


@dataclass
class TorchCompileConfig:
    """
    Configs for torch.compile

    fullgraph: bool = False, whether to compile the whole graph or not
    dynamic: Optional[bool] = None, whether to use dynamic shapes or not, if None, automatic_dynamic_shapes will apply
    backend: str = "inductor", which compiler to use (either inductor or aot)
    compile_on_iter: int = 3, compile the model on which iteration
        this is useful when we want to profile the first few iterations of training
        and then start using compiled model from iteration #3 onwards
    """

    fullgraph: bool = False
    dynamic: Optional[bool] = None
    backend: str = "inductor"
    compile_on_iter: int = 3


class TrainPipelineBase(TrainPipeline[In, Out]):
    """
    This class runs training iterations using a pipeline of two stages, each as a CUDA
    stream, namely, the current (default) stream and `self._memcpy_stream`. For each
    iteration, `self._memcpy_stream` moves the input from host (CPU) memory to GPU
    memory, and the default stream runs forward, backward, and optimization.
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelineBase.progress

    @_torchrec_method_logger()
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        custom_model_fwd: Optional[
            Callable[[In], Tuple[torch.Tensor, List[torch.Tensor]]]
        ] = None,
        enable_inplace_copy_batch: bool = False,
    ) -> None:
        self._model = model
        self._model_fwd: Callable[[Optional[In]], Tuple[torch.Tensor, Out]] = (
            _attributed_model_forward(
                model,
                owner=lambda _batch: self._cur_context,
            )
        )
        self._optimizer = optimizer
        self._device = device
        self._memcpy_stream: Optional[torch.Stream] = (
            torch.get_device_module(device).Stream()
            if device.type in ["cuda", "mtia"]
            else None
        )
        self._batch_count = 0
        self._enable_inplace_copy_batch = enable_inplace_copy_batch
        self._inplace_copy_batch_size_logged = False
        logger.info(
            f"train_pipeline uses enable_inplace_copy_batch: {enable_inplace_copy_batch}"
        )

        self._stream_context = (
            torch.get_device_module(self._device).stream
            if self._device.type in ["cuda", "mtia"]
            else torch.cuda.stream
        )
        self._cur_batch: Optional[In] = None
        self._cur_context: TrainPipelineContextLite | None = None
        self._prev_context: TrainPipelineContextLite | None = None
        self._current_progress_batch_index: Optional[int] = None
        self._dataloader_iter: Optional[Iterator[In]] = None
        # Temporary metadata handoff preserving raw `_next_batch()` returns.
        # `_next_batch_with_metadata()` clears it before fetching and in `finally`.
        self._next_batch_metadata: Optional[object] = None
        self._connected = False
        self._data_iter_stopped = False
        super().__init__()

    def _reset_data_iter(self) -> None:
        self._connected = False
        self._data_iter_stopped = False
        self._cur_batch = None
        self._cur_context = None
        self._next_batch_metadata = None
        self._prev_context = None
        self._current_progress_batch_index = None
        self._last_processed_batch_metadata = None

    def _reset_data_iter_if_needed(self, dataloader_iter: Iterator[In]) -> None:
        if dataloader_iter is not self._dataloader_iter:
            if self._data_iter_stopped:
                self._reset_data_iter()
            self._dataloader_iter = dataloader_iter

    def _connect(self, dataloader_iter: Iterator[In]) -> None:
        """
        Connect the data iterator to the pipeline when first start the pipeline
        It also fetch the first batch from the data iterator and copy batch to gpu
        The batch is stored in self._cur_batch
        """
        cur_batch, batch_metadata = self._next_batch_with_metadata(dataloader_iter)
        self._cur_batch = cur_batch
        self._cur_context = (
            TrainPipelineContextLite(
                index=self._batch_count,
                batch_metadata=batch_metadata,
            )
            if not self._data_iter_stopped
            else None
        )
        self._current_progress_batch_index = (
            self._cur_context.index if self._cur_context is not None else None
        )
        if cur_batch is not None:
            self._copy_batch_to_gpu(cur_batch)
        self._connected = True

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        self._next_batch_metadata = None
        with record_function(
            f"## load batch {self._batch_count} from dataloader (host) ##"
        ):
            try:
                next_batch = next(dataloader_iter)
            except StopIteration:
                self._data_iter_stopped = True
                return None
        next_batch, self._next_batch_metadata = unwrap_attributed_batch(next_batch)
        return next_batch

    def _next_batch_with_metadata(
        self, dataloader_iter: Iterator[In]
    ) -> Tuple[Optional[In], Optional[object]]:
        self._next_batch_metadata = None
        try:
            batch = self._next_batch(dataloader_iter)
            return batch, self._next_batch_metadata
        finally:
            self._next_batch_metadata = None

    def _wait_for_batch(self, cur_batch: In) -> None:
        with record_function("## wait_for_batch ##"):
            _wait_for_batch(
                cur_batch,
                self._memcpy_stream,
                # no need to record stream when using in-place copy
                record_stream=not self._enable_inplace_copy_batch,
                context=self._cur_context,
            )

    @attributed_logger("backward", owner=lambda self: self._prev_context)
    def _backward(self, losses: torch.Tensor) -> None:
        with record_function("## backward ##"):
            torch.sum(losses, dim=0).backward()

    def _get_optimizer_context(self) -> TrainPipelineContextLite | None:
        return self._prev_context

    def get_current_batch_index(self) -> Optional[int]:
        return self._current_progress_batch_index

    @attributed_logger("optimizer", owner=lambda self: self._get_optimizer_context())
    def _optimizer_step(self) -> None:
        self._optimizer.step()

    def _copy_batch_to_gpu(self, cur_batch: In) -> None:
        if self._enable_inplace_copy_batch:
            if not self._inplace_copy_batch_size_logged:
                self._inplace_copy_batch_size_logged = True
                size = _batch_tensor_size(cur_batch)

                log_inplace_copy_batch(size)
            with record_function("## inplace_copy_batch_to_gpu ##"):
                self._cur_batch = _to_device(
                    cur_batch,
                    self._device,
                    non_blocking=True,
                    data_copy_stream=self._memcpy_stream,
                    context=self._cur_context,
                )
        else:
            with record_function("## copy_batch_to_gpu ##"):
                # pyrefly: ignore [bad-argument-type]
                with self._stream_context(self._memcpy_stream):
                    self._cur_batch = _to_device(
                        cur_batch,
                        self._device,
                        non_blocking=True,
                        context=self._cur_context,
                    )

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        self._reset_data_iter_if_needed(dataloader_iter)
        if not self._connected:
            self._connect(dataloader_iter)
        if self._data_iter_stopped:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            raise StopIteration()
        self._current_progress_batch_index = (
            self._cur_context.index if self._cur_context is not None else None
        )
        self._batch_count += 1

        # get the current batch from previous operation
        cur_batch = self._cur_batch

        # Fetch next batch from dataloader (host), aise at start of next progress if depleted
        next_batch, next_batch_metadata = self._next_batch_with_metadata(
            dataloader_iter
        )
        next_context = (
            TrainPipelineContextLite(
                index=self._batch_count,
                batch_metadata=next_batch_metadata,
            )
            if not self._data_iter_stopped
            else None
        )

        # for exhaustive data iter, some ranks will first depletes data,
        # but we still need progress the train pipeline for other ranks;
        # cur_batch could be None

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        if cur_batch is not None:
            self._wait_for_batch(cur_batch)

        # model will need to handle if cur_batch is empty; this is needed if there's
        # communicative ops
        with record_function("## forward ##"):
            (losses, output) = self._model_fwd(cur_batch)

            # The batch and `_cur_context` advance immediately after forward.
            # Retain the previous context for backward and optimizer attribution.
            self._prev_context = self._cur_context
            self._cur_batch = cur_batch = next_batch
            self._cur_context = next_context

        try:
            if self._model.training:
                self._backward(losses)

            # Copy the next batch to GPU
            if cur_batch is not None:
                self._copy_batch_to_gpu(cur_batch)

            # Update
            if self._model.training:
                with record_function("## optimizer ##"):
                    self._optimizer_step()

            self._last_processed_batch_metadata = (
                self._prev_context.batch_metadata
                if self._prev_context is not None
                else None
            )
        finally:
            self._prev_context = None

        return output

    def reset(self) -> None:
        self._reset_data_iter()
        self._dataloader_iter = None


class TrainPipelinePT2(TrainPipelineBase[In, Out]):
    """
    This pipeline uses PT2 compiler to compile the model and run it in a single stream (default)
    Args:
        model (torch.nn.Module): model to pipeline.
        optimizer (torch.optim.Optimizer): optimizer to use.
        device (torch.device): device where the model is run
        compile_configs (TorchCompileConfig): configs for compling the model
        pre_compile_fn (Callable[[torch.nn.Module], [None]]): Optional callable to execute before compiling the model
        post_compile_fn (Callable[[torch.nn.Module], [None]]): Optional callable to execute after compiling the model
        input_transformer (Callable[[In], In]): transforms the input before passing it to the model.
            This is useful when we want to transform KJT parameters for PT2 tracing
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelinePT2.progress

    @_torchrec_method_logger()
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        compile_configs: Optional[TorchCompileConfig] = None,
        pre_compile_fn: Optional[Callable[[torch.nn.Module], None]] = None,
        post_compile_fn: Optional[Callable[[torch.nn.Module], None]] = None,
        input_transformer: Optional[Callable[[In], In]] = None,
    ) -> None:
        self._model = model
        self._model_fwd: Callable[[Optional[In]], Tuple[torch.Tensor, Out]] = (
            _attributed_model_forward(
                model,
                owner=lambda _batch: self._cur_context,
            )
        )
        self._optimizer = optimizer
        self._device = device
        self._compile_configs: TorchCompileConfig = (
            compile_configs or TorchCompileConfig()
        )
        self._pre_compile_fn = pre_compile_fn
        self._post_compile_fn = post_compile_fn
        self._input_transformer = (
            input_transformer or default_pipeline_input_transformer
        )
        self._iter = 0
        self._cur_batch: Optional[In] = None
        self._cur_context: TrainPipelineContextLite | None = None

    @attributed_logger("preprocessing", owner=lambda self: self._cur_context)
    def _apply_input_transformer(self, batch: In) -> In:
        return self._input_transformer(batch)

    @attributed_logger("backward", owner=lambda self: self._cur_context)
    def _backward(self, losses: torch.Tensor) -> None:
        with record_function("## backward ##"):
            self._state = PipelineState.CALL_BWD
            torch.sum(losses).backward()

    def _get_optimizer_context(self) -> TrainPipelineContextLite | None:
        return self._cur_context

    def get_current_batch_index(self) -> Optional[int]:
        return self._cur_context.index if self._cur_context is not None else None

    @attributed_logger("optimizer", owner=lambda self: self._get_optimizer_context())
    def _optimizer_step(self) -> None:
        self._optimizer.step()

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        self._state = PipelineState.IDLE
        if self._iter == 0:
            # Turn on sync collectives for PT2 pipeline.
            # To have similar logic between compiled/graph_break ranks.
            # TODO(ivankobzarev): Call torchrec.distributed.comm_ops.set_use_sync_collectives(True) when torch package issue on import of comm_ops is fixed
            pass

        cc = self._compile_configs

        self._cur_batch, self._cur_context = None, None
        with record_function("## load_batch ##"):
            cur_batch, batch_metadata = unwrap_attributed_batch(next(dataloader_iter))
        context = TrainPipelineContextLite(
            index=self._iter,
            batch_metadata=batch_metadata,
        )
        self._cur_batch, self._cur_context = cur_batch, context

        with record_function("## copy_batch_to_gpu ##"):
            self._cur_batch = _to_device(
                cur_batch,
                self._device,
                non_blocking=False,
                context=context,
            )

        # Input transformer here is used also for pt2 hints to compiler, that should happen on exact object passed to model.compile.
        # Do not move it before _to_device
        if self._input_transformer:
            self._cur_batch = self._apply_input_transformer(self._cur_batch)

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        with record_function("## forward ##"):
            self._state = PipelineState.CALL_FWD
            if self._iter == cc.compile_on_iter:
                logger.info("Compiling model...")
                if self._pre_compile_fn:
                    self._pre_compile_fn(self._model)

                # Mandatory dynamo configuration for Torchrec PT2 compilation
                torch._dynamo.config.capture_scalar_outputs = True
                torch._dynamo.config.capture_dynamic_output_shape_ops = True
                torch._dynamo.config.force_unspec_int_unbacked_size_like_on_torchrec_kjt = (
                    # pyrefly: ignore [bad-assignment]
                    True
                )
                # pyrefly: ignore [bad-assignment]
                torch._dynamo.config.skip_torchrec = False

                # Importing only before compilation to not slow-done train_pipelines import
                torch.ops.import_module("fbgemm_gpu.sparse_ops")

                self._model.compile(
                    fullgraph=cc.fullgraph, dynamic=cc.dynamic, backend=cc.backend
                )
                if self._post_compile_fn:
                    self._post_compile_fn(self._model)

            (losses, output) = self._model_fwd(self._cur_batch)
            self._iter += 1

        if self._model.training:
            self._backward(losses)

            with record_function("## optimizer ##"):
                self._optimizer_step()

        self._last_processed_batch_metadata = context.batch_metadata
        return output

    def reset(self) -> None:
        super().reset()


class TrainPipelineSparseDist(TrainPipeline[In, Out], AsyncInplaceCopyMixin[In]):
    """
    This pipeline overlaps device transfer, and `ShardedModule.input_dist()` with
    forward and backward. This helps hide the all2all latency while preserving the
    training forward / backward ordering.

    stage 3: forward, backward - uses default CUDA stream
    stage 2: ShardedModule.input_dist() - uses data_dist CUDA stream
    stage 1: device transfer - uses memcpy CUDA stream

    `ShardedModule.input_dist()` is only done for top-level modules in the call graph.
    To be considered a top-level module, a module can only depend on 'getattr' calls on
    input.

    Input model must be symbolically traceable with the exception of `ShardedModule` and
    `DistributedDataParallel` modules.

    Args:
        model (torch.nn.Module): model to pipeline.
        optimizer (torch.optim.Optimizer): optimizer to use.
        device (torch.device): device where device transfer, sparse data dist, and
            forward/backward pass will happen.
        execute_all_batches (bool): executes remaining batches in pipeline after
            exhausting dataloader iterator.
        apply_jit (bool): apply torch.jit.script to non-pipelined (unsharded) modules.
        dmp_collection_sync_interval_batches (Optional[int]):
            (applicable to 2D sharding only)
            if set and DMP collection is enabled for 2D sharding,
            sync DMPs every N batches (default to 1, i.e. every batch, None to disable)
        free_features_storage_early (bool): if True, free the original batch KJT
            tensor storage right after permute in input_dist.  Safe because
            PipelinedForward ignores the KJT args during model forward.
        skip_batch_record_stream (bool): (regular copy only) replace the per-tensor
            ``record_stream`` registrations of the copied batch on the default and
            data_dist streams with one memcpy-stream wait on them per batch copy. Requires
            every consumer of batch tensors to be ordered before the default or
            data_dist stream, and the batch copy to run on the thread that frees
            batches. Ignored when ``enable_inplace_copy_batch`` is set.
        async_optimizer (bool): run DDP and FSDP2 gradient finalization
            and the whole optimizer step on a side stream so they overlap the rest
            of backward. Fused optimizers already updated their weights in
            backward, so their ``step()`` does no device work. Every other param
            the optimizer steps must be reduced by a DDP or FSDP2, because the
            side stream does not wait for the main stream, or belong to an FSDP1
            module: with FSDP1 in the model (or FSDP2 on a PyTorch without its
            manual backward finalization), the side stream waits for the main
            stream before the step, which keeps it correct but removes most of the
            overlap. Raises ``ValueError`` when the optimizer can't step on the
            side stream: when ``async_optimizer_unsupported_reason`` gives a
            reason (for example step hooks, or a param no DDP or FSDP reduces)
            when the pipeline arms, or when step hooks are added later. Falls back
            to the regular optimizer step on devices without streams. The first
            ``async_num_opt_steps_on_main_stream`` steps run on the main stream
            instead, so optimizer state they create lazily (e.g.
            ``torch.optim.Adam``'s) lands in the main stream's memory pool rather
            than the side stream's.
        async_num_opt_steps_on_main_stream (int): with ``async_optimizer``, how
            many optimizer steps run on the main stream before the rest move to
            the side stream. The default of 1 covers optimizers that create their
            state in their first step. Raise it for an optimizer that creates
            state in a later step; 0 runs every step on the side stream.
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelineSparseDist.progress

    # The PipelinedForward class that is used in _rewrite_model
    _pipelined_forward_type = PipelinedForward

    @_torchrec_method_logger()
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        context_type: Type[TrainPipelineContext] = TrainPipelineContext,
        # keep for backward compatibility
        pipeline_postproc: bool = False,
        custom_model_fwd: Optional[Callable[..., Tuple[torch.Tensor, Out]]] = None,
        dmp_collection_sync_interval_batches: Optional[int] = 1,
        enqueue_batch_after_forward: bool = False,
        enable_inplace_copy_batch: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
        async_inplace_copy: bool = False,
        async_next_batch: bool = False,
        skip_batch_record_stream: bool = False,
        async_optimizer: bool = False,
        async_num_opt_steps_on_main_stream: int = 1,
    ) -> None:
        if async_num_opt_steps_on_main_stream < 0:
            raise ValueError(
                "async_num_opt_steps_on_main_stream must be >= 0, got "
                f"{async_num_opt_steps_on_main_stream}"
            )
        self._model = model
        self._optimizer = optimizer
        self._device = device
        self._execute_all_batches = execute_all_batches
        self._apply_jit = apply_jit
        self._enqueue_batch_after_forward = enqueue_batch_after_forward
        self._enable_inplace_copy_batch = enable_inplace_copy_batch
        self._skip_batch_record_stream: bool = (
            skip_batch_record_stream
            and not enable_inplace_copy_batch
            and device.type in ["cuda", "mtia"]
        )
        has_device_streams = device.type in ["cuda", "mtia"]
        self._async_optimizer: bool = async_optimizer and has_device_streams
        if async_optimizer and not has_device_streams:
            logger.warning(
                f"async_optimizer: no device streams on {device.type}, "
                "using the regular optimizer step"
            )
        self._free_features_storage_early = free_features_storage_early
        self._batch_count = 0
        self._inplace_copy_batch_size_logged = False
        self._clear_data_dist_inputs = clear_data_dist_inputs

        logger.info(
            f"enqueue_batch_after_forward: {self._enqueue_batch_after_forward} "
            f"execute_all_batches: {self._execute_all_batches} "
            f"enable_inplace_copy_batch: {enable_inplace_copy_batch} "
            f"async_inplace_copy: {async_inplace_copy} "
            f"async_next_batch: {async_next_batch} "
            f"free_features_storage_early: {free_features_storage_early} "
            f"skip_batch_record_stream: {self._skip_batch_record_stream} "
            f"async_optimizer: {self._async_optimizer} "
            "async_num_opt_steps_on_main_stream: "
            f"{async_num_opt_steps_on_main_stream}"
        )

        if device.type == "cuda":
            # use two data streams to support two concurrent batches
            # Dynamo does not support cuda stream specificaiton,
            # this freedom is left for compiler pipelining optimizations.
            assert (
                not is_torchdynamo_compiling()
            ), "Train Pipelines rely on cuda streams, which is not supported by Dynamo"

        self._stream_context = (
            torch.get_device_module(self._device).stream
            if self._device.type in ["cuda", "mtia"]
            else torch.cuda.stream
        )

        self._memcpy_stream: Optional[torch.Stream] = (
            (torch.get_device_module(device).Stream(priority=-1))
            if device.type in ["cuda", "mtia"]
            else None
        )
        self._data_dist_stream: Optional[torch.Stream] = (
            (torch.get_device_module(device).Stream(priority=-1))
            if device.type in ["cuda", "mtia"]
            else None
        )

        self._async_stream: Optional[torch.Stream] = (
            (torch.get_device_module(device).Stream())
            if self._async_optimizer
            else None
        )
        self._async_optimizer_armed: bool = False
        self._async_optimizer_ddp_modules: List[DistributedDataParallel] = []
        self._async_optimizer_fsdp2_roots: List[FSDPModule] = []
        # Set when the model has FSDP1 (or FSDP2 without manual backward
        # finalization), whose gradients the side stream can only wait for by
        # waiting for the main stream.
        self._async_wait_for_caller_stream: bool = False
        self._async_main_stream_steps_left: int = async_num_opt_steps_on_main_stream
        # Set by TrainPipelineFusedSparseDist's async_optimizer_defer_wait: the
        # side-stream step records an event instead of making the caller stream
        # wait for it.
        self._async_optimizer_defer_wait: bool = False
        self._async_optimizer_done: Optional[torch.Event] = None

        self._original_forwards: List[Callable[..., Any]] = []

        self._original_kjt_dist_forwards: List[
            Callable[[KeyedJaggedTensor], Awaitable[KJTAllToAllTensorsAwaitable]]
        ] = []

        self._model_attached = True
        self._pipeline_postproc = pipeline_postproc

        self._next_index: int = 0
        self.contexts: Deque[TrainPipelineContext] = deque()
        self._pipelined_modules: List[ShardedModule] = []
        self._pipelined_postprocs: List[PipelinedPostproc] = []
        self.batches: Deque[Optional[In]] = deque()
        self._dataloader_iter: Optional[Iterator[In]] = None
        self._dataloader_exhausted: bool = False
        # Temporary metadata handoff preserving raw `_next_batch()` returns.
        # `_next_batch_with_metadata()` clears it before fetching and in `finally`.
        self._next_batch_metadata: Optional[object] = None
        self._context_type: Type[TrainPipelineContext] = context_type

        # Opt-in: offload the in-place H2D copy dispatch to a background thread.
        # Must run after self.batches / self._memcpy_stream / self._device are set.
        self._setup_async_inplace_copy(
            async_inplace_copy, device, async_next_batch=async_next_batch
        )

        model_fwd = custom_model_fwd if custom_model_fwd else model
        self._model_fwd: Callable[..., Tuple[torch.Tensor, Out]] = (
            _attributed_model_forward(
                model_fwd,
                owner=lambda _batch: self.contexts[0] if self.contexts else None,
            )
        )
        if self._clear_data_dist_inputs:
            PipelinedForward._use_main_stream_for_dist_init = True

        super().__init__()

        # DEPRECATED FIELDS
        self._batch_i: Optional[In] = None
        self._batch_ip1: Optional[In] = None
        self._batch_ip2: Optional[In] = None
        self._context: TrainPipelineContext = context_type(version=0)

        self._init_2d_sharding(dmp_collection_sync_interval_batches)

    def _init_2d_sharding(
        self, dmp_collection_sync_interval_batches: Optional[int]
    ) -> None:
        """
        This function is called in the init of the train pipeline, when 2D sharding is enabled.
        It will sync DMPs every N batches (default to 1, i.e. every batch, None to disable)
        """
        self._dmp_collection_sync_interval_batches = (
            dmp_collection_sync_interval_batches
        )

        if self._dmp_collection_sync_interval_batches is not None:
            logger.info(
                f"{self.__class__.__name__}: [Sparse 2D] DMP collection will sync every "
                f"{self._dmp_collection_sync_interval_batches} batches"
            )
            one_time_rank0_logger.info(
                f"{self.__class__.__name__}: [Sparse 2D] DMP collection will sync every "
                f"{self._dmp_collection_sync_interval_batches} batches"
            )

    def __del__(self) -> None:
        # Best-effort shutdown of the async in-place copy worker (no-op if unused).
        self._shutdown_async_inplace_copy()

    def detach(self) -> torch.nn.Module:
        """
        Detaches the model from sparse data dist (SDD) pipeline. A user might want to get
        the original model back after training. The original model.forward was previously
        modified by the train pipeline. for more please see:
        https://github.com/meta-pytorch/torchrec/pull/2076

        To use the pipeline after detaching the model, pipeline.attach(model)
        needs to be called.
        Inflight batches are kept so pipeline.progress(data_iter) can be resumed normally.

        With ``async_optimizer``, raises if called between a forward with grad enabled
        and its backward, because DDP cannot leave manual finalization then. The
        pipeline stays attached.

        Returns the original model.
        """
        self._disarm_async_optimizer()
        if self._pipelined_modules:
            _pipeline_detach_model(
                model=self._model,
                pipelined_modules=self._pipelined_modules,
                original_forwards=self._original_forwards,
                original_kjt_dist_forwards=self._original_kjt_dist_forwards,
                pipelined_postprocs=self._pipelined_postprocs,
            )

        self._model_attached = False
        return self._model

    def attach(
        self, model: Optional[torch.nn.Module] = None, sparse_dist: bool = True
    ) -> None:
        """
        should be used with detach function. these functions should only be used from user code,
        when user want to switch the train pipeline. for more please see:
        https://github.com/meta-pytorch/torchrec/pull/2076
        """
        # Without a detach(), the previous model's DDPs are still armed; the model
        # rewrite below re-arms the model being attached.
        self._disarm_async_optimizer()
        if model:
            self._model = model

        self._model_attached = True
        if self.contexts:
            self._pipeline_model(
                batch=self.batches[0] if sparse_dist else None,
                context=self.contexts[0],
                pipelined_forward=self._pipelined_forward_type,
            )
        else:
            # attaching the model after end of train pipeline
            # model rewrite for SDD needs context but self.contexts is empty
            # reset _pipelined_modules so _fill_pipeline will rewrite model on progress()
            self._pipelined_modules = []
            self._pipelined_postprocs = []

    def _set_module_context(self, context: TrainPipelineContext) -> None:
        """
        pipelined modules are the TorchRec's sparse modules like shardedEBC, shardedEC, etc.
        the forward function is swapped with a PipelinedForward in the _rewrite_model call.
        The PipelinedForward needs a context to correctly perform the forward behavior.
        please check PipelinedForward for details.
        """
        for module in self._pipelined_modules:
            # pyrefly: ignore [missing-attribute]
            module.forward.set_context(context)

        for postproc_module in self._pipelined_postprocs:
            # This ensures that next iter model fwd uses cached results
            postproc_module.set_context(context)

    def _wait_for_consumer_streams(self) -> None:
        """
        Makes the memcpy stream wait for all work already enqueued on the streams that
        consume batch tensors (the default and data_dist streams). Calling it before
        every batch copy stands in for ``record_stream`` of earlier batches on those
        streams: a block freed on the CPU can only be reused by a later allocation on
        the memcpy stream, and every consumer use of the freed tensor was enqueued
        before the free, hence before this wait. Requires the batch copy and frees to
        happen on the same thread. Subclasses with additional consumer streams should
        override this to wait on them too.
        """
        if self._memcpy_stream is None:
            return
        for stream in [
            torch.get_device_module(self._device).current_stream(),
            self._data_dist_stream,
        ]:
            if stream is not None:
                self._memcpy_stream.wait_stream(stream)

    def enqueue_batch(self, dataloader_iter: Iterator[In]) -> bool:
        """
        load a data batch from dataloader, and copy it from cpu to gpu
        also create the context for this batch.
        """
        if self._enable_inplace_copy_batch:
            batch, context = self.inplace_copy_batch_to_gpu(dataloader_iter)
        else:
            if self._skip_batch_record_stream:
                self._wait_for_consumer_streams()
            batch, context = self.copy_batch_to_gpu(dataloader_iter)
        if batch is None:
            return False
        self._batch_count += 1
        self.batches.append(batch)
        # pyrefly: ignore [bad-argument-type]
        self.contexts.append(context)

        return True

    def dequeue_batch(self) -> None:
        """
        remove a processed batch from the batch queue, also set the module context if applicable
        """
        self.batches.popleft()
        context = self.contexts.popleft()
        self._last_processed_batch_metadata = getattr(context, "batch_metadata", None)

        # update PipelinedForward context to match next forward pass
        if len(self.batches) >= 1:
            self._set_module_context(self.contexts[0])

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        """
        This function is called in self.progress (one of the main APIs for running train pipeline)
        Here we assume the max pipelined len(batches) == 2 (capacity), which will be the most common
        scenario during the full training job, when this function is effectively doing nothing.
        There would only be two other scenarios:
        len(batches) == 0:
            initialize the pipeline, fill in two batches, start input_dist for the first batch.
        len(batches) == 1:
            dataloader_iter stops, the last batch, do nothing
        """

        # pipeline is already filled with max capacity (2)
        if len(self.batches) >= 2:
            return

        # executes last batch in pipeline, when there is only one batch in the pipeline
        # TODO: this _execute_all_batches doesn't really work here D43546239. it will
        # just throw an exception at copy_to_gpu when the dataloader is exhausted
        if self.batches and self._execute_all_batches:
            return

        # batch i, data (batch) and context
        if not self.enqueue_batch(dataloader_iter):
            logger.info("fill_pipeline: failed to load batch i")
            return

        # modify the (sharded) sparse module forward, and invoke the first part of input_dist
        self._init_pipelined_modules(
            # pyrefly: ignore [bad-argument-type]
            self.batches[0],
            self.contexts[0],
            self._pipelined_forward_type,
        )
        # doing the second part of input_dist, the first part is invoked in _init_pipelined_modules
        self.wait_sparse_data_dist(self.contexts[0])

        # batch i+1
        if not self.enqueue_batch(dataloader_iter):
            logger.info("fill_pipeline: failed to load batch i+1")
            return

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def _wait_for_batch(self) -> None:
        batch_id = self.contexts[0].index if len(self.contexts) > 0 else "?"
        with record_function(f"## wait_for_batch {batch_id} ##"):
            _wait_for_batch(
                cast(In, self.batches[0]),
                self._data_dist_stream,
                # Under in-place copy the batch is allocated on the caller's current
                # stream, which is the same stream consuming it here -- so the
                # allocator ignores this record_stream anyway (it early-returns for
                # uses on a block's own allocation stream). Skipping it drops ~780
                # no-op calls per leaf tensor per step. Mirrors TrainPipelineBase.
                # The gate is load-bearing: without in-place copy the destination is
                # allocated on the memcpy stream and the registration IS required,
                # unless _wait_for_consumer_streams orders its reuse instead.
                record_stream=not (
                    self._enable_inplace_copy_batch or self._skip_batch_record_stream
                ),
                context=self.contexts[0] if self.contexts else None,
            )

    @attributed_logger(
        "backward",
        owner=lambda self: self.contexts[0] if self.contexts else None,
    )
    def _backward(self, losses: torch.Tensor) -> None:
        batch_id = self.contexts[0].index if len(self.contexts) > 0 else "?"
        with record_function(f"## backward {batch_id} ##"):
            torch.sum(losses, dim=0).backward()

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """
        For TrainPipelineSparseDist, we assume the max pipelined batches == 3 (capacity):
            batches[0]: current batch, for emb_lookup, output_dist, and fwd/bwd/opt (expecting input_dist)
            batches[1]: next batch, for input_dist (expecting copied to device)
            batches[2]: i+2 batch, for copy_batch_to_gpu (expecting non-exhausted dataloader iter)
        """

        self._state = PipelineState.IDLE
        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        # fill the pipeline is only needed for the beginning when the pipeline (batches) is empty
        self.fill_pipeline(dataloader_iter)

        # here is the expected stop after exhausting all batches
        if not self.batches:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        # wait for batches[0] being available on device, this should always be completed since
        # the input_dist of batches[0] has be invoked in previous iter. TODO: fact check
        self._wait_for_batch()

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            # invoke splits all_to_all comms (first part of input_dist)
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        if not self._enqueue_batch_after_forward:
            # batch i+2: load data and copy to gpu, the dataload iter will first exhaust here
            self.enqueue_batch(dataloader_iter)

        # forward
        with record_function(f"## forward {self.contexts[0].index} ##"):
            self._state = PipelineState.CALL_FWD
            losses, output = self._model_fwd(self.batches[0])

        if self._enqueue_batch_after_forward:
            # batch i+2: load data and copy to gpu, the dataload iter will first exhaust here.
            # Start this step after the forward of batch i, so that the H2D copy doesn't compete
            # for pcie bandwidth with embedding lookup from UVM/UVM_CACHING.
            self.enqueue_batch(dataloader_iter)

        if len(self.batches) >= 2:
            # invoke data (values, lengths, etc.) all_to_all comms (second part of input_dist)
            self.wait_sparse_data_dist(self.contexts[1])

        if self._model.training:
            # backward
            self._state = PipelineState.CALL_BWD
            self._backward(losses)

            self.sync_embeddings(
                self._model,
                self._dmp_collection_sync_interval_batches,
                self.contexts[0],
            )

            # update
            with record_function(f"## optimizer {self.contexts[0].index} ##"):
                self._optimizer_step()

        self.dequeue_batch()
        return output

    def _get_optimizer_context(self) -> Optional[TrainPipelineContext]:
        return self.contexts[0] if self.contexts else None

    def get_current_batch_index(self) -> Optional[int]:
        return self.contexts[0].index if self.contexts else None

    @attributed_logger("optimizer", owner=lambda self: self._get_optimizer_context())
    def _optimizer_step(self) -> None:
        # getattr: some callers build a pipeline with __new__ alone, skipping
        # __init__, to call this method.
        if getattr(self, "_async_optimizer_armed", False):
            # The pipeline refused step hooks when it armed; refuse ones added since.
            if has_step_hooks(self._optimizer):
                raise ValueError(
                    "async_optimizer: step hooks were added to the optimizer after "
                    "the pipeline armed, and they may touch tensors the side stream "
                    f"does not wait for. Remove them, or {_ASYNC_OPTIMIZER_OFF_HINT}."
                )
            if self._async_main_stream_steps_left > 0:
                # On the main stream, optimizer state that step() creates lazily
                # is allocated from the main stream's memory pool.
                for root in self._async_optimizer_fsdp2_roots:
                    with record_function("## FSDP2 finalize_backward ##"):
                        root.finalize_backward()
                self._finalize_backward_and_step("optimizer")
                self._async_main_stream_steps_left -= 1
            else:
                self._async_optimizer_step()
            return
        self._optimizer.step()

    def _finalize_backward_and_step(self, label: str) -> None:
        """Finalizes the armed DDPs' gradients, then steps the optimizer."""
        with record_function("## finalize_backward ##"):
            for ddp in self._async_optimizer_ddp_modules:
                ddp.finalize_backward()
        with record_function(f"## {label} {self.contexts[0].index} ##"):
            self._optimizer.step()

    def _async_optimizer_step(self) -> None:
        """
        Finalizes DDP and FSDP2 gradients and steps the optimizer on the side
        stream. Their waits for the gradient reductions block only the side
        stream, letting the step overlap the rest of backward. With FSDP1, the
        side stream first waits for the main stream, where FSDP1's end-of-backward
        callback finished its gradients.
        """
        async_stream = self._async_stream
        assert async_stream is not None
        caller_stream = torch.get_device_module(self._device).current_stream()
        try:
            for root in self._async_optimizer_fsdp2_roots:
                with record_function("## FSDP2 finalize_backward ##"):
                    # Finalizing on the caller stream orders any reduce-scatter
                    # FSDP2 still starts (for a unit whose post-backward did not
                    # run in autograd) after the main stream, which wrote the
                    # gradients. The side stream then waits for the reductions.
                    handle = root.finalize_backward(async_op=True)
                    with async_stream:
                        handle.wait()
            with async_stream:
                if self._async_wait_for_caller_stream:
                    async_stream.wait_stream(caller_stream)
                self._finalize_backward_and_step("async optimizer")
        except BaseException:
            caller_stream.wait_stream(async_stream)
            raise
        if self._async_optimizer_defer_wait:
            self._async_optimizer_done = async_stream.record_event()
        else:
            caller_stream.wait_stream(async_stream)

    def _create_context(self) -> TrainPipelineContext:
        context = self._context_type(index=self._next_index, version=1)
        self._next_index += 1
        return context

    def _pipeline_model(
        self,
        batch: Optional[In],
        context: TrainPipelineContext,
        pipelined_forward: Type[PipelinedForward] = PipelinedForward,
    ) -> None:
        (
            self._pipelined_modules,
            self._model,
            self._original_forwards,
            self._pipelined_postprocs,
            _,
        ) = _rewrite_model(
            model=self._model,
            context=context,
            dist_stream=self._data_dist_stream,
            default_stream=torch.get_device_module(self._device).current_stream(),
            batch=batch,
            apply_jit=self._apply_jit,
            pipelined_forward=pipelined_forward,
            pipeline_postproc=self._pipeline_postproc,
        )
        if self._free_features_storage_early:
            for module in self._pipelined_modules:
                if hasattr(module, "_free_features_storage_early"):
                    # pyrefly: ignore [bad-argument-type]
                    module._free_features_storage_early = True
                    fqn = getattr(module.forward, "name", "unknown")
                    logger.info(
                        f"free_features_storage_early enabled on "
                        f"{fqn}({type(module).__name__})"
                    )
        # initializes input dist, so we can override input dist forwards
        self.start_sparse_data_dist(batch, context)
        self._original_kjt_dist_forwards = _override_input_dist_forwards(
            self._pipelined_modules
        )
        self._arm_async_optimizer()

    def _arm_async_optimizer(self) -> None:
        """
        Checks that the optimizer can step on the side stream, raising
        ``ValueError`` if it can't, and makes every DDP and FSDP2 root in the
        model wait for an explicit ``finalize_backward()``, which
        ``_async_optimizer_step`` issues for the side stream. With FSDP1 in the
        model, or FSDP2 on a PyTorch without its manual backward finalization,
        the side stream also waits for the main stream. Runs after each model
        rewrite, so ``attach()`` re-arms it. With no DDP or FSDP and only fused
        optimizers, nothing is armed and the regular step runs, which does the
        same work.
        """
        if not self._async_optimizer or self._async_optimizer_armed:
            return

        ddp_modules = find_ddp_modules(self._model)
        fsdp1_modules = find_modules_of_type(self._model, FullyShardedDataParallel)
        fsdp2_modules = fsdp2_roots(self._model)
        # Check before arming anything, so raising leaves DDP and FSDP2 in
        # automatic mode.
        reason = async_optimizer_unsupported_reason(
            self._optimizer,
            ddp_managed_param_ids(ddp_modules)
            | fsdp1_managed_param_ids(fsdp1_modules)
            | fsdp2_managed_param_ids(fsdp2_modules),
        )
        if reason is not None:
            raise ValueError(f"async_optimizer: {reason}; {_ASYNC_OPTIMIZER_OFF_HINT}.")
        if not ddp_modules and not fsdp1_modules and not fsdp2_modules:
            return
        # Without manual finalization, FSDP2 finishes its gradients on the main
        # stream at the end of backward, as FSDP1 does.
        manual_fsdp2 = fsdp2_supports_manual_finalization()
        try:
            for ddp in ddp_modules:
                self._set_manual_ddp_finalization(ddp, required=True)
                self._async_optimizer_ddp_modules.append(ddp)
            if manual_fsdp2:
                for root in fsdp2_modules:
                    self._set_manual_fsdp2_finalization(root, required=True)
                    self._async_optimizer_fsdp2_roots.append(root)
        except RuntimeError:
            # Arm everything or nothing: the side stream waits only for what is
            # armed.
            self._disarm_async_optimizer()
            raise
        self._async_wait_for_caller_stream = bool(fsdp1_modules) or (
            bool(fsdp2_modules) and not manual_fsdp2
        )
        self._async_optimizer_armed = True
        logger.info(
            f"async_optimizer: enabled manual finalize on {len(ddp_modules)} DDP "
            f"instance(s) and {len(self._async_optimizer_fsdp2_roots)} FSDP2 "
            f"root(s); {len(fsdp1_modules)} FSDP1 module(s)"
            + (
                ", so the side stream waits for the main stream before each step"
                if self._async_wait_for_caller_stream
                else ""
            )
        )

    def _disarm_async_optimizer(self) -> None:
        """
        Returns every armed DDP and FSDP2 root to automatic finalization, so a
        detached model trains normally outside the pipeline. If one refuses
        partway, the lists still hold exactly the ones that remain armed, and the
        pipeline stays armed.
        """
        while self._async_optimizer_fsdp2_roots:
            self._set_manual_fsdp2_finalization(
                self._async_optimizer_fsdp2_roots[-1], required=False
            )
            self._async_optimizer_fsdp2_roots.pop()
        while self._async_optimizer_ddp_modules:
            self._set_manual_ddp_finalization(
                self._async_optimizer_ddp_modules[-1], required=False
            )
            self._async_optimizer_ddp_modules.pop()
        self._async_wait_for_caller_stream = False
        self._async_optimizer_armed = False

    @staticmethod
    def _set_manual_fsdp2_finalization(root: FSDPModule, required: bool) -> None:
        try:
            root.set_manual_backward_finalization(required)
        except RuntimeError as e:
            raise RuntimeError(
                "async_optimizer: FSDP2 refused "
                f"set_manual_backward_finalization({required}) (see the error "
                "above). This usually means a backward started and was not "
                "finalized. Detach right after a training step."
            ) from e

    @staticmethod
    def _set_manual_ddp_finalization(
        ddp: DistributedDataParallel, required: bool
    ) -> None:
        try:
            ddp.require_manual_backward_finalization = required
        except RuntimeError as e:
            raise RuntimeError(
                "async_optimizer: DDP refused "
                f"require_manual_backward_finalization={required} (see the error "
                "above). This usually means a forward ran with grad enabled and no "
                "backward, so DDP is waiting for a backward pass. Run non-training "
                "forwards under torch.no_grad(), or detach right after a training "
                "step."
            ) from e

    def reset(self) -> None:
        self.contexts.clear()
        self.batches.clear()
        self._last_processed_batch_metadata = None
        self._dataloader_exhausted = False
        self._next_batch_metadata = None
        self._next_index = 0
        self._batch_i = None
        self._batch_ip2 = None
        self._batch_ip1 = None
        self._context = self._context_type(version=0)

    def _init_pipelined_modules(
        self,
        batch: In,
        context: TrainPipelineContext,
        pipelined_forward: Type[PipelinedForward] = PipelinedForward,
    ) -> None:
        """
        Retrieves the pipelined modules after overriding their forwards, initializes the
        modules' input dists, and overrides the input dist forwards to support fusing
        the splits collective in the input dist.
        """
        if self._pipelined_modules:
            self._set_module_context(context)
            self.start_sparse_data_dist(batch, context)
            return

        self._pipeline_model(batch, context, pipelined_forward)

    def register_backward_hook(
        self,
        site: InjectionSite,
        work: BackwardHookWork,
    ) -> torch.utils.hooks.RemovableHandle:
        """
        Registers work to execute during backward pass of an EC/EBC.

        Installs a persistent forward hook on the target module via
        ``register_backward_hook``. Each forward pass, the hook finds the
        appropriate output tensor and registers a backward hook that
        executes all work functions for the site.

        Args:
            site: Injection site specification.
                  e.g., InjectionSite(
                      fqn="sparse_arch.ebc",
                      tensor_finder=OutputDistTensorFinder(sharding_type=ShardingType.TABLE_WISE),
                      target_type=InjectionTargetType.ACTIVATION,
                  )
            work: Callable that receives the pipeline instance.
                  Executed sequentially with other work at same site.

        Returns:
            A handle; call ``.remove()`` to unregister. Callers that re-register
            (``detach()``/``attach()`` re-runs ``_pipeline_model``) must remove
            the previous one, or hooks stack up on the same module.

        Example:
            pipeline.register_backward_hook(
                site=InjectionSite(
                    fqn="sparse_arch.ebc",
                    tensor_finder=OutputDistTensorFinder(sharding_type=ShardingType.TABLE_WISE),
                    target_type=InjectionTargetType.ACTIVATION,
                ),
                work=lambda p: p._optimizer.step(),
            )
        """

        # DMP doesn't override named_modules(), so FQNs include the
        # _dmp_wrapped_module (and possibly DDP .module) prefix.
        # Unwrap to the inner model so find_target_module can match
        # user-facing FQNs like "sparse.ebc" directly.
        model = self._model
        if isinstance(model, DistributedModelParallel):
            model = model.module

        def hook_fn(grad: torch.Tensor) -> None:
            with record_function(f"## backward_hook {site} ##"):
                work(self)

        return register_backward_hook(site, model, hook_fn)

    def copy_batch_to_gpu(
        self,
        dataloader_iter: Iterator[In],
    ) -> Tuple[Optional[In], Optional[TrainPipelineContext]]:
        """
        Retrieves batch from dataloader and moves it to the provided device.

        Raises:
            StopIteration: if the dataloader iterator is exhausted; unless
                `self._execute_all_batches=True`, then returns None.
        """
        context = self._create_context()
        with record_function(f"## copy_batch_to_gpu {context.index} ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._memcpy_stream):
                batch, context.batch_metadata = self._next_batch_with_metadata(
                    dataloader_iter
                )
                if batch is not None:
                    batch = _to_device(
                        batch,
                        self._device,
                        non_blocking=True,
                        context=context,
                    )
                elif not self._execute_all_batches:
                    logger.info(
                        "copy_batch_to_gpu: raising StopIteration for None Batch (execute_all_batches=False)"
                    )
                    raise StopIteration
                else:
                    logger.info(
                        "copy_batch_to_gpu: returning None batch (execute_all_batches=True)"
                    )
                return batch, context

    def inplace_copy_batch_to_gpu(
        self,
        dataloader_iter: Iterator[In],
    ) -> Tuple[Optional[In], Optional[TrainPipelineContext]]:
        """
        Moves batch to the provided device on memcpy stream.

        Raises:
            StopIteration: if the dataloader iterator is exhausted; unless
                `self._execute_all_batches=True`, then returns None.
        """
        context = self._create_context()
        with record_function(f"## inplace_copy_batch_to_gpu {context.index} ##"):
            batch, context.batch_metadata = self._next_batch_with_metadata(
                dataloader_iter
            )
            if batch is not None:
                if not self._inplace_copy_batch_size_logged:
                    self._inplace_copy_batch_size_logged = True
                    size = _batch_tensor_size(batch)

                    log_inplace_copy_batch(size)
                if self._async_inplace_copy:
                    # Offload the copy dispatch to the background worker; the Future
                    # placeholder is resolved lazily (FutureDeque) at consumption.
                    return (
                        cast(
                            In,
                            self._submit_inplace_copy(
                                batch,
                                self._device,
                                self._memcpy_stream,
                                context=context,
                            ),
                        ),
                        context,
                    )
                batch = _to_device(
                    batch,
                    self._device,
                    non_blocking=True,
                    data_copy_stream=self._memcpy_stream,
                    context=context,
                )
            elif not self._execute_all_batches:
                logger.info(
                    "inplace_copy_batch_to_gpu: raising StopIteration for None Batch (execute_all_batches=False)"
                )
                raise StopIteration
            else:
                logger.info(
                    "inplace_copy_batch_to_gpu: returning None batch (execute_all_batches=True)"
                )
            return batch, context

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """
        Retrieves next batch from dataloader and prevents calling `next` on an already
        exhausted dataloader, which can cause hanging.
        """
        self._next_batch_metadata = None
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted:
            batch = None
        else:
            with record_function("## next_batch ##"):
                batch = (
                    self._take_async_next_batch(dataloader_iter)
                    if self._async_next_batch
                    else next(dataloader_iter, None)
                )
            if batch is None:
                self._dataloader_exhausted = True

        if batch is None:
            logger.info("_next_batch: dataloader exhausted")
        batch, self._next_batch_metadata = unwrap_attributed_batch(batch)
        return batch

    def _next_batch_with_metadata(
        self, dataloader_iter: Iterator[In]
    ) -> Tuple[Optional[In], Optional[object]]:
        self._next_batch_metadata = None
        try:
            batch = self._next_batch(dataloader_iter)
            return batch, self._next_batch_metadata
        finally:
            self._next_batch_metadata = None

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def start_sparse_data_dist(
        self, batch: Optional[In], context: TrainPipelineContext
    ) -> None:
        """
        Waits for batch to finish getting copied to GPU, then starts the input dist.
        """
        if batch is None:
            return
        with record_function(f"## start_sparse_data_dist {context.index} ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._data_dist_stream):
                _wait_for_batch(
                    batch,
                    self._memcpy_stream,
                    record_stream=not self._skip_batch_record_stream,
                    context=context,
                )

                # Temporarily set context for next iter to populate cache
                with use_context_for_postprocs(self._pipelined_postprocs, context):
                    _start_data_dist(
                        self._pipelined_modules,
                        batch,
                        context=context,
                    )

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def wait_sparse_data_dist(self, context: TrainPipelineContext) -> None:
        """
        Waits on the input dist splits requests to get the input dist tensors requests,
        and populates the context with them.
        """
        with record_function(f"## wait_sparse_data_dist {context.index} ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._data_dist_stream):
                _wait_data_dist(context=context)
        context.input_dist_splits_requests.clear()
        context.fused_splits_awaitables.clear()

    def clear_sparse_data_dist_inputs(self, context: TrainPipelineContext) -> None:
        """
        Clears the input dist tensors requests from the context.
        """
        # Free input tensor storage early, now that AllToAll collectives are in flight.
        one_time_rank0_logger.info(
            f"{self.__class__.__name__} clear_input_dist_tensors"
        )
        logger.info(f"{self.__class__.__name__} clear_input_dist_tensors")
        # pyrefly: ignore [bad-argument-type]
        with self._stream_context(self._data_dist_stream):
            _clear_input_dist_tensors(context)

    def _copy_batch_to_gpu(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """
        DEPRECATED: exists for backward compatibility on TrainPipelineContext.version 0
        """
        one_time_rank0_logger.warning(
            f"{self.__class__.__name__} is using deprecated _copy_batch_to_gpu"
        )
        self._set_module_context(self._context)
        batch, _ = self.copy_batch_to_gpu(dataloader_iter)
        return batch

    def _start_sparse_data_dist(self, batch: Optional[In]) -> None:
        """
        DEPRECATED: exists for backward compatibility
        Waits for batch to finish getting copied to GPU, then starts the input dist.
        """
        one_time_rank0_logger.warning(
            f"{self.__class__.__name__} is using deprecated _start_sparse_data_dist"
        )
        self._set_module_context(self._context)
        self.start_sparse_data_dist(batch, self._context)

    def _wait_sparse_data_dist(self) -> None:
        """
        DEPRECATED: exists for backward compatibility
        Waits on the input dist splits requests to get the input dist tensors requests,
        and populates the context with them.
        """
        one_time_rank0_logger.warning(
            f"{self.__class__.__name__} is using deprecated _wait_sparse_data_dist"
        )
        self._set_module_context(self._context)
        with record_function("## wait_sparse_data_dist ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._data_dist_stream):
                self._context.module_contexts = (
                    self._context.module_contexts_next_batch.copy()
                )
                self._context.input_dist_tensors_requests.clear()
                _wait_data_dist(context=self._context)

    def _fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        """
        DEPRECATED: exists for backward compatibility
        """
        one_time_rank0_logger.warning(
            f"{self.__class__.__name__} is using deprecated _fill_pipeline"
        )
        # pipeline is already filled
        if self._batch_i and self._batch_ip1:
            return
        # executes last batch in pipeline
        if self._batch_i and self._execute_all_batches:
            return

        # batch 1
        self._batch_i = self._copy_batch_to_gpu(dataloader_iter)
        if self._batch_i is None:
            raise StopIteration

        self._init_pipelined_modules(self._batch_i, self._context)
        self._start_sparse_data_dist(self._batch_i)
        self._wait_sparse_data_dist()

        # batch 2
        self._batch_ip1 = self._copy_batch_to_gpu(dataloader_iter)


class TrainPipelineSparseDistLite(TrainPipelineSparseDist[In, Out]):
    """
    Memory-efficient 2-stage pipelined training with minimal memory overhead.

    This pipeline extends TrainPipelineSparseDist by trading off some throughput
    improvement for significantly reduced memory overhead. It maintains only one
    batch in flight for data transfer, making it ideal for memory-constrained
    deployments where the full SDD pipeline's memory cost is prohibitive.

    Pipeline Architecture:
        The pipeline maintains 1 batch in flight (vs 2 for full SDD):

        Stage 1 (Batch i+1): Device Transfer
            - Stream: memcpy CUDA stream
            - Operation: Copy batch from CPU to GPU memory
            - Overlap: Runs concurrently with forward/backward of batch i

        Stage 2 (Batch i): Input Distribution + Forward/Backward/Optimizer
            - Stream: default CUDA stream
            - Operation: start_sparse_data_dist -> wait_sparse_data_dist ->
                         forward -> backward -> optimizer step
            - Note: Input distribution stays in critical path (not overlapped)

    Requirements:
        - Input model must be symbolically traceable except for ShardedModule and
          DistributedDataParallel modules

    Performance Characteristics:
        - Best suited for memory-constrained environments where full SDD is impractical
        - Achieves ~4-5% QPS improvement over TrainPipelineBase
        - Memory overhead: ~1 batch size (1 batch in flight for transfer)
        - Lower throughput than full SDD but much lower memory cost

    Args:
        model (torch.nn.Module): Model to pipeline. Must contain ShardedModule instances
            for sparse features.
        optimizer (torch.optim.Optimizer): Optimizer to use for parameter updates.
        device (torch.device): Device where all pipeline stages will execute (typically
            CUDA device).
        apply_jit (bool): If True, applies torch.jit.script to non-pipelined (unsharded)
            modules for additional optimization. Default: False.
        context_type (Type[TrainPipelineContext]): Context type to use for pipeline
            contexts. Default: TrainPipelineContext.
        pipeline_postproc (bool): If True, enables pipelining of post-processing
            operations. Default: False.
        custom_model_fwd (Optional[Callable]): Custom forward function to use instead
            of model's default forward. Should return (losses, output) tuple.
        enable_inplace_copy_batch (bool): If True, performs in-place device transfer
            to reduce memory allocations. Default: False.

    Example:
        >>> model = MyShardedModel()
        >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        >>> pipeline = TrainPipelineSparseDistLite(
        ...     model=model,
        ...     optimizer=optimizer,
        ...     device=torch.device("cuda:0"),
        ... )
        >>> for _ in range(num_batches):
        ...     output = pipeline.progress(dataloader_iter)
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelineSparseDistLite.progress

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        apply_jit: bool = False,
        context_type: Type[TrainPipelineContext] = TrainPipelineContext,
        pipeline_postproc: bool = False,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        enable_inplace_copy_batch: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
        async_inplace_copy: bool = False,
    ) -> None:
        super().__init__(
            model=model,
            optimizer=optimizer,
            device=device,
            execute_all_batches=True,
            apply_jit=apply_jit,
            context_type=context_type,
            pipeline_postproc=pipeline_postproc,
            custom_model_fwd=custom_model_fwd,
            dmp_collection_sync_interval_batches=None,
            enqueue_batch_after_forward=False,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
            async_inplace_copy=async_inplace_copy,
        )

        # SDD Lite only uses memcpy stream for H2D copy.
        # When invoking self._stream_context() in start_sparse_data_dist and
        # wait_sparse_data_dist, the stream will be set to the default stream.
        self._data_dist_stream = None

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        """
        Fill the pipeline with a single batch (vs 2 batches in full SDD).
        SDD Lite maintains only 1 batch in flight to reduce memory overhead.
        """
        # Pipeline is already filled with max capacity (1 for Lite)
        if len(self.batches) >= 1:
            return

        # batch i: load data and create context
        if not self.enqueue_batch(dataloader_iter):
            logger.info("fill_pipeline: failed to load batch i")
            return

    def _wait_for_batch(self) -> None:
        """
        Wait for batch to be available on device.
        SDD Lite uses memcpy_stream (no dedicated data_dist_stream).
        """
        batch_id = self.contexts[0].index if len(self.contexts) > 0 else "?"
        with record_function(f"## wait_for_batch {batch_id} ##"):
            _wait_for_batch(
                cast(In, self.batches[0]),
                self._memcpy_stream,
                context=self.contexts[0] if self.contexts else None,
            )

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        self._state = PipelineState.IDLE

        if not self._model_attached:
            self.attach(self._model)

        self.fill_pipeline(dataloader_iter)

        if not self.batches:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        # Wait for batch to be on device
        self._wait_for_batch()

        # Input dist in critical path (key difference from full SDD)
        self._init_pipelined_modules(
            # pyrefly: ignore [bad-argument-type]
            self.batches[0],
            self.contexts[0],
            self._pipelined_forward_type,
        )
        self.wait_sparse_data_dist(self.contexts[0])

        # Forward
        with record_function(f"## forward {self.contexts[0].index} ##"):
            self._state = PipelineState.CALL_FWD
            losses, output = self._model_fwd(self.batches[0])

        if self._model.training:
            # Backward
            self._state = PipelineState.CALL_BWD
            self._backward(losses)

        self.enqueue_batch(dataloader_iter)

        if self._model.training:
            with record_function(f"## optimizer {self.contexts[0].index} ##"):
                self._optimizer_step()

        self.dequeue_batch()

        return output


@unique
class EmbeddingLookupPhase(Enum):
    PROGRESS_START = "progress_start"
    AFTER_DATA_DIST = "after_data_dist"
    BEFORE_OPTIMIZER = "before_optimizer"


def _resolve_embedding_lookup_phase(
    embedding_lookup_after_data_dist: bool,
    embedding_lookup_before_optimizer: bool,
) -> EmbeddingLookupPhase:
    """Resolves the embedding lookup placement for the fused SDD pipeline."""
    match (
        embedding_lookup_after_data_dist,
        embedding_lookup_before_optimizer,
    ):
        case True, True:
            raise ValueError(
                "embedding_lookup_after_data_dist and "
                "embedding_lookup_before_optimizer are alternative placements "
                "for the same lookup; set at most one."
            )
        case True, False:
            return EmbeddingLookupPhase.AFTER_DATA_DIST
        case False, True:
            return EmbeddingLookupPhase.BEFORE_OPTIMIZER
        case False, False:
            return EmbeddingLookupPhase.PROGRESS_START
        case _:
            raise AssertionError("unreachable embedding lookup placement")


class TrainPipelineFusedSparseDist(TrainPipelineSparseDist[In, Out]):
    """
    This pipeline modifies TrainPipelineSparseDist by running embedding lookup in a
    separate stream so that it can overlap with the previous optimizer. The assumption
    made here is the embedding is updated in the fused backward (fused-TBE) so the
    embedding lookup can start immediately after backward is completed without dependency
    on the optiimzer.

    NOTE: This assumption is not true if there is feature processor(s).
    NOTE: This pipeline is still experimental, users should always run NE parity tests.

    batch i+0:
                ShardedModule.compute_and_output_dist - uses emb_lookup CUDA stream
                forward (without emb lookup)
                backward and optimizer
    batch i+1:
                ShardedModule.input_dist() - uses data_dist CUDA stream
    batch i+2:
                copy batch to device

    `ShardedModule.input_dist()` is only done for top-level modules in the call graph.
    To be considered a top-level module, a module can only depend on 'getattr' calls on
    input.

    Input model must be symbolically traceable with the exception of `ShardedModule` and
    `DistributedDataParallel` modules.

    Args:
        model (torch.nn.Module): model to pipeline.
        optimizer (torch.optim.Optimizer): optimizer to use.
        device (torch.device): device where device transfer, sparse data dist, and
            forward/backward pass will happen.
        execute_all_batches (bool): executes remaining batches in pipeline after
            exhausting dataloader iterator.
        apply_jit (bool): apply torch.jit.script to non-pipelined (unsharded) modules.
        TODO: pipeline_postproc, custom_model_fwd, strict
        embedding_lookup_before_optimizer (bool): if true, issue batch i+1's
            embedding lookup between the backward and the dense optimizer step,
            instead of batch i's at the top of ``progress()``. The lookup for
            batch 0 is primed in ``fill_pipeline``. Use with
            ``emb_lookup_stream="current"``: the lookup then serializes on the
            default stream as before, but its ``output_dist`` all-to-all escapes
            onto ProcessGroupNCCL's internal stream where it overlaps
            ``optimizer.step()``. On the current stream the top-of-``progress()``
            position lands after the previous optimizer step and buys nothing.

            Safe only for tables updated by backward-fused optimizers. Tables
            updated by the dense optimizer, such as ``DATA_PARALLEL`` shards,
            would otherwise read weights one iteration stale.
        defer_dp_lookup (bool): holds each sharded embedding collection's
            data-parallel lookup until the swapped runtime forward consumes the
            embedding result. This is independent of lookup placement.
        emb_lookup_stream (str): stream used for embedding lookup. Supports `new`,
            `current`, `data_dist`, and `new_for:<module FQN>`. The last option
            moves only the named pipelined module to a new stream.
        defer_pipeline_stream_fences (bool): defer whole-stream waits by recording
            per-module lookup completion events and keeping produced tensors alive
            on their consuming streams.
        async_optimizer (bool): see `TrainPipelineSparseDist`. With
            DATA_PARALLEL tables, use ``defer_dp_lookup=True`` so their lookups
            run in the forward, after the optimizer step; without it, the
            pipeline raises ``ValueError``.
        async_num_opt_steps_on_main_stream (int): see `TrainPipelineSparseDist`.
        async_optimizer_defer_wait (bool): with ``async_optimizer``, the main
            stream waits for the side-stream optimizer step just before the next
            dense forward instead of right after issuing it, so the step also
            overlaps the next batch's embedding lookups. Raises ``ValueError``
            for feature-processed embedding modules, whose lookups read weights
            the step updates, and for a subclass that overrides ``progress``.
            ``detach()`` and the end of the data wait for the step; call
            ``wait_for_optimizer()`` before reading the weights or optimizer
            state between ``progress()`` calls.
    """

    # The PipelinedForward class that is used in _rewrite_model
    # pyrefly: ignore [bad-override]
    _pipelined_forward_type = InSyncEmbeddingPipelinedForward

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelineFusedSparseDist.progress

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        pipeline_postproc: bool = True,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        strict: bool = False,
        emb_lookup_stream: str = "data_dist",
        embedding_lookup_after_data_dist: bool = False,
        enable_inplace_copy_batch: bool = False,
        enqueue_batch_after_forward: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
        embedding_lookup_before_optimizer: bool = False,
        defer_dp_lookup: bool = False,
        defer_pipeline_stream_fences: bool = False,
        async_optimizer: bool = False,
        async_num_opt_steps_on_main_stream: int = 1,
        async_optimizer_defer_wait: bool = False,
    ) -> None:
        if (
            async_optimizer_defer_wait
            and type(self).progress is not TrainPipelineFusedSparseDist.progress
        ):
            raise ValueError(
                f"async_optimizer_defer_wait: {type(self).__name__} overrides "
                "progress(), which may not wait for the side-stream optimizer "
                "step before zero_grad and the forward. Turn off "
                "async_optimizer_defer_wait."
            )
        super().__init__(
            model=model,
            optimizer=optimizer,
            device=device,
            execute_all_batches=execute_all_batches,
            apply_jit=apply_jit,
            context_type=EmbeddingTrainPipelineContext,
            pipeline_postproc=pipeline_postproc,
            custom_model_fwd=custom_model_fwd,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            enqueue_batch_after_forward=enqueue_batch_after_forward,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
            async_optimizer=async_optimizer,
            async_num_opt_steps_on_main_stream=async_num_opt_steps_on_main_stream,
        )
        self._async_optimizer_defer_wait = (
            async_optimizer_defer_wait and self._async_optimizer
        )

        self._embedding_lookup_phase = _resolve_embedding_lookup_phase(
            embedding_lookup_after_data_dist,
            embedding_lookup_before_optimizer,
        )
        self._defer_pipeline_stream_fences = defer_pipeline_stream_fences
        self._context.defer_pipeline_stream_fences = defer_pipeline_stream_fences
        self._embedding_lookup_after_data_dist = embedding_lookup_after_data_dist

        self._defer_dp_lookup = defer_dp_lookup
        self._deferred_dp_module_context_names: Optional[List[str]] = None
        self._selective_emb_lookup_module_name: Optional[str] = None
        self._selective_emb_lookup_stream: Optional[torch.Stream] = None
        self._selective_emb_lookup_module: Optional[ShardedModule] = None
        self._selective_emb_lookup_modules: Optional[List[ShardedModule]] = None
        self._emb_lookup_stream: Optional[torch.Stream]

        if emb_lookup_stream.startswith("new_for:"):
            module_name = emb_lookup_stream.removeprefix("new_for:")
            if not module_name:
                raise RuntimeError(
                    "Expected a module FQN after emb_lookup_stream='new_for:'"
                )
            self._emb_lookup_stream = self._data_dist_stream
            self._selective_emb_lookup_module_name = module_name
            self._selective_emb_lookup_stream = (
                (torch.get_device_module(device).Stream())
                if device.type in ["cuda", "mtia"]
                else None
            )
        elif emb_lookup_stream == "new":
            self._emb_lookup_stream = (
                (torch.get_device_module(device).Stream())
                if device.type in ["cuda", "mtia"]
                else None
            )
        elif emb_lookup_stream == "current":
            self._emb_lookup_stream = torch.get_device_module(
                self._device
            ).current_stream()
        elif emb_lookup_stream == "data_dist":
            # default here: re-use data_dist stream for emb lookup to reduce CUDA memory footprint
            # due to Caching Allocator reserving the memory for each stream
            self._emb_lookup_stream = self._data_dist_stream
        else:
            raise RuntimeError(f"Unknown emb_lookup_stream {emb_lookup_stream}")

    def _arm_async_optimizer(self) -> None:
        """
        Raises ``ValueError`` when the model has DATA_PARALLEL tables and
        ``defer_dp_lookup`` is off. Their weights are updated by the optimizer
        step, and a lookup issued outside the forward is not ordered after the
        side stream. With ``async_optimizer_defer_wait``, also raises for
        feature-processed embedding modules, for the same reason.
        """
        if self._async_optimizer_defer_wait and any(
            isinstance(module, ShardedFeatureProcessedEmbeddingBagCollection)
            for module in self._pipelined_modules
        ):
            raise ValueError(
                "async_optimizer_defer_wait: feature-processed embedding modules "
                "are not supported, because their lookups read feature processor "
                "weights before the side-stream optimizer step finishes updating "
                "them. Turn off async_optimizer_defer_wait."
            )
        # Sharded modules wrap each DATA_PARALLEL lookup in a DDP.
        if (
            self._async_optimizer
            and not self._defer_dp_lookup
            and any(find_ddp_modules(module) for module in self._pipelined_modules)
        ):
            raise ValueError(
                "async_optimizer: DATA_PARALLEL tables need defer_dp_lookup=True, "
                "because their lookups otherwise start on another stream before "
                "the side-stream optimizer step updates them. Set "
                f"defer_dp_lookup=True, or {_ASYNC_OPTIMIZER_OFF_HINT}."
            )
        super()._arm_async_optimizer()

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        super().fill_pipeline(dataloader_iter)
        if (
            self._embedding_lookup_phase is EmbeddingLookupPhase.BEFORE_OPTIMIZER
            and self.batches
        ):
            # Every other batch's lookup is issued by the previous progress() call,
            # just before its optimizer step. Batch 0 has no previous call, and
            # InSyncEmbeddingPipelinedForward raises on an empty
            # embedding_a2a_requests.
            context = cast(EmbeddingTrainPipelineContext, self.contexts[0])
            if not context.embedding_a2a_requests:
                # pyrefly: ignore [bad-argument-type]
                self.start_embedding_lookup(self.batches[0], context)

    def _maybe_start_embedding_lookup_at(
        self,
        phase: EmbeddingLookupPhase,
    ) -> None:
        if self._embedding_lookup_phase is not phase:
            return

        batch_index = 1 if phase is EmbeddingLookupPhase.BEFORE_OPTIMIZER else 0
        if len(self.batches) <= batch_index:
            return

        context = cast(EmbeddingTrainPipelineContext, self.contexts[batch_index])
        self.start_embedding_lookup(self.batches[batch_index], context)

    def _create_context(self) -> TrainPipelineContext:
        context = super()._create_context()
        context.defer_pipeline_stream_fences = self._defer_pipeline_stream_fences
        return context

    def reset(self) -> None:
        super().reset()
        self._context.defer_pipeline_stream_fences = self._defer_pipeline_stream_fences

    def _record_embedding_lookup_event(
        self,
        module: ShardedModule,
        context: EmbeddingTrainPipelineContext,
    ) -> None:
        if not context.defer_pipeline_stream_fences:
            return
        name = getattr(module.forward, "name", None)
        if not isinstance(name, str):
            raise RuntimeError("Pipelined module is missing its forward name")
        if name in context.embedding_lookup_events:
            raise RuntimeError(f"Duplicate lookup completion event for {name}")
        event = torch.get_device_module(self._device).Event()
        event.record()
        context.embedding_lookup_events[name] = event

    def wait_for_optimizer(self) -> None:
        """
        With ``async_optimizer_defer_wait``, makes the current stream wait for the
        latest side-stream optimizer step. A no-op otherwise.
        """
        if self._async_optimizer_done is not None:
            torch.get_device_module(self._device).current_stream().wait_event(
                self._async_optimizer_done
            )

    def detach(self) -> torch.nn.Module:
        self.wait_for_optimizer()
        return super().detach()

    def wait_embedding_lookup(self) -> None:
        """
        Waits on the embedding lookup requests to get the embedding lookup tensors requests
        """
        current_stream = torch.get_device_module(self._device).current_stream()
        current_stream.wait_stream(self._emb_lookup_stream)
        if self._selective_emb_lookup_stream is not None:
            current_stream.wait_stream(self._selective_emb_lookup_stream)

    def _validate_selective_emb_lookup_module(self) -> None:
        module_name = self._selective_emb_lookup_module_name
        if (
            module_name is None
            or self._selective_emb_lookup_modules is self._pipelined_modules
        ):
            return

        matches = [
            module
            for module in self._pipelined_modules
            if getattr(module.forward, "name", None) == module_name
        ]
        if len(matches) != 1:
            available_modules = [
                getattr(module.forward, "name", "unknown")
                for module in self._pipelined_modules
            ]
            raise RuntimeError(
                f"Expected exactly one pipelined module named {module_name!r}, "
                f"found {len(matches)}; available modules: {available_modules}"
            )
        self._selective_emb_lookup_module = matches[0]
        self._selective_emb_lookup_modules = self._pipelined_modules

    def _mark_dp_lookups_deferred(self, context: EmbeddingTrainPipelineContext) -> None:
        """Marks supported module contexts for deferred DP lookup.

        The pipeline caches supported context names after the first batch.
        """
        if self._deferred_dp_module_context_names is None:
            self._deferred_dp_module_context_names = [
                name
                for name, module_context in context.module_contexts.items()
                if is_deferred_dp_supported(module_context)
            ]

        for name in self._deferred_dp_module_context_names:
            module_context = context.module_contexts[name]
            assert is_deferred_dp_supported(module_context)
            module_context.defer_dp_lookup = True

    def start_embedding_lookup(
        self,
        batch: Optional[In],
        context: EmbeddingTrainPipelineContext,
    ) -> None:
        """
        Waits for batch to finish getting copied to GPU, then starts the input dist. This Event based vesrion.

        Defers supported data-parallel lookups until runtime forward when enabled.
        """
        if batch is None:
            return

        if self._defer_dp_lookup:
            self._mark_dp_lookups_deferred(context)

        with record_function(f"## start_embedding_lookup {context.index} ##"):
            current_stream = torch.get_device_module(self._device).current_stream()
            if self._selective_emb_lookup_module_name is None:
                # pyrefly: ignore [bad-argument-type]
                with self._stream_context(self._emb_lookup_stream):
                    for module in self._pipelined_modules:
                        _start_embedding_lookup(
                            module,
                            context,
                            source_stream=self._data_dist_stream,
                            target_stream=current_stream,
                            stream_context=self._stream_context,
                        )
                        self._record_embedding_lookup_event(module, context)
                return

            self._validate_selective_emb_lookup_module()
            for module in self._pipelined_modules:
                lookup_stream = (
                    self._selective_emb_lookup_stream
                    if module is self._selective_emb_lookup_module
                    else self._emb_lookup_stream
                )
                # pyrefly: ignore [bad-argument-type]
                with self._stream_context(lookup_stream):
                    _start_embedding_lookup(
                        module,
                        context,
                        source_stream=self._data_dist_stream,
                        target_stream=current_stream,
                        stream_context=self._stream_context,
                    )
                    self._record_embedding_lookup_event(module, context)

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """
        For TrainPipelineSparseDist, we assume the max pipelined batches == 3 (capacity):
            batches[0]: i+0 batch, fwd/bwd/opt (expecting output_dist)
            batches[1]: i+1 batch, for input_dist (expecting copied to device), and compute_and_output_dist
            batches[2]: i+2 batch, for copy_batch_to_gpu (expecting non-exhausted dataloader iter)
        """

        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        # fill the pipeline is only needed for the beginning when the pipeline (batches) is empty
        self.fill_pipeline(dataloader_iter)

        # here is the expected stop after exhausting all batches
        if not self.batches:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            self.wait_for_optimizer()
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        # start embedding_lookup so it can overlap with previous optimizer
        self._maybe_start_embedding_lookup_at(EmbeddingLookupPhase.PROGRESS_START)

        # With async_optimizer_defer_wait, zero_grad waits for the side-stream
        # optimizer step, which reads the gradients.
        if self._model.training and not self._async_optimizer_defer_wait:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        # wait for batches[0] being available on device, this should always be completed since
        # the input_dist of batches[0] has be invoked in previous iter. TODO: fact check
        self._wait_for_batch()

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            # invoke splits all_to_all comms (first part of input_dist)
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        if not self._enqueue_batch_after_forward:
            # batch i+2: load data and copy to gpu, the dataload iter will
            # first exhaust here.
            self.enqueue_batch(dataloader_iter)

        self._maybe_start_embedding_lookup_at(EmbeddingLookupPhase.AFTER_DATA_DIST)

        if self._async_optimizer_defer_wait:
            self.wait_for_optimizer()
            if self._model.training:
                with record_function("## zero_grad ##"):
                    self._optimizer.zero_grad()

        # forward
        with record_function(f"## forward {self.contexts[0].index} ##"):
            losses, output = self._model_fwd(self.batches[0])

        if self._enqueue_batch_after_forward:
            # batch i+2: load data and copy to gpu, the dataload iter will
            # first exhaust here.
            # Start this step after the forward of batch i, so that the H2D
            # copy doesn't compete for pcie bandwidth with embedding lookup
            # from UVM/UVM_CACHING.
            self.enqueue_batch(dataloader_iter)

        if len(self.batches) >= 2:
            # invoke data (values, lengths, etc.) all_to_all comms (second part of input_dist)
            self.wait_sparse_data_dist(self.contexts[1])

        if self._model.training:
            # backward
            self._backward(losses)

        self._maybe_start_embedding_lookup_at(EmbeddingLookupPhase.BEFORE_OPTIMIZER)

        if self._model.training:
            # update
            with record_function(f"## optimizer {self.contexts[0].index} ##"):
                self._optimizer_step()

        self.dequeue_batch()
        return output


class TrainPipelineSemiSync(TrainPipelineSparseDist[In, Out]):
    """
    Novel method for RecSys model training by leveraging "Semi-Synchronous" training,
    where the model is still synchronous but each batch prediction is calculated
    on parameters which were last updated B-2, instead of the batch prior (ie. B-1).  This
    allows the Embedding All-to-All from B to be fully overlapped with forward pass of B-1; dramatically
    improving peak training performance.


    Args:
        model (torch.nn.Module): model to pipeline.
        optimizer (torch.optim.Optimizer): optimizer to use.
        device (torch.device): device where device transfer, sparse data dist, and
            forward/backward pass will happen.
        execute_all_batches (bool): executes remaining batches in pipeline after
            exhausting dataloader iterator.
        apply_jit (bool): apply torch.jit.script to non-pipelined (unsharded) modules.
        start_batch (int): batch to begin semi-sync training.  Typically small period of synchronous training reduces early stage NEX.
        stash_gradients (bool): if True, will store gradients for each parameter to insure true "Semi-Sync"
            training.  If False, will update dense optimizer as soon as gradients available (naive "Semi-Sync)
        dmp_collection_sync_interval_batches (Optional[int]):
            (applicable to 2D sharding only)
            if set and DMP collection is enabled for 2D sharding,
            sync DMPs every N batches (default to 1, i.e. every batch, None to disable)
    """

    # The PipelinedForward class that is used in _rewrite_model
    # pyrefly: ignore [bad-override]
    _pipelined_forward_type = EmbeddingPipelinedForward

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        start_batch: int = 900,
        stash_gradients: bool = False,
        pipeline_postproc: bool = True,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        strict: bool = False,
        dmp_collection_sync_interval_batches: Optional[int] = 1,
        enable_inplace_copy_batch: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
    ) -> None:
        super().__init__(
            model=model,
            optimizer=optimizer,
            device=device,
            execute_all_batches=execute_all_batches,
            apply_jit=apply_jit,
            context_type=EmbeddingTrainPipelineContext,
            pipeline_postproc=pipeline_postproc,
            custom_model_fwd=custom_model_fwd,
            dmp_collection_sync_interval_batches=dmp_collection_sync_interval_batches,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
        )
        self._start_batch = start_batch
        self._stash_gradients = stash_gradients
        logger.debug(f"Starting semi-sync run at batch: {self._start_batch}")
        self._gradients: Dict[str, torch.Tensor] = {}
        self._strict = strict

    def _grad_swap(self) -> None:
        for name, param in self._model.named_parameters():
            grad = self._gradients.get(name, None)
            if param.grad is not None:
                self._gradients[name] = param.grad.clone()
            param.grad = grad

    def _validate_optimizer(self) -> None:
        for pipelined_module in self._pipelined_modules:
            pipelined_params = set(pipelined_module.parameters())
            for group in self._optimizer.param_groups:
                if not set(group["params"]).isdisjoint(pipelined_params):
                    error_msg = f"SemiSync pipelined {type(pipelined_module)} and optimizer share parameters. This could lead to convergence issues."
                    if self._strict:
                        raise Exception(error_msg)
                    else:
                        logger.warning(error_msg)

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        # pipeline is already filled
        if len(self.batches) >= 3:
            return
        # executes last batch in pipeline
        if self.batches and self._execute_all_batches:
            return

        # batch i
        if not self.enqueue_batch(dataloader_iter):
            return

        self._init_pipelined_modules(
            # pyrefly: ignore [bad-argument-type]
            self.batches[0],
            self.contexts[0],
            # pyrefly: ignore [bad-argument-type]
            self._pipelined_forward_type,
        )
        self.wait_sparse_data_dist(self.contexts[0])
        self._validate_optimizer()
        # pyrefly: ignore [bad-argument-type]
        self.start_embedding_lookup(self.batches[0], self.contexts[0])

        # batch i+1
        if not self.enqueue_batch(dataloader_iter):
            return
        self.start_sparse_data_dist(self.batches[1], self.contexts[1])
        self.wait_sparse_data_dist(self.contexts[1])

        # batch i+2
        if not self.enqueue_batch(dataloader_iter):
            return

    def is_semi_sync(self) -> bool:
        if len(self.batches) >= 1:
            # pyrefly: ignore [unsupported-operation]
            return self.contexts[0].index >= self._start_batch
        return False

    def _mlp_optimizer_step(self, current_batch: int) -> None:
        # special case: not all optimizers support optim.step() on null gradidents
        if current_batch == self._start_batch and self._stash_gradients:
            return
        self._optimizer.step()

    def _get_optimizer_context(self) -> TrainPipelineContext | None:
        return None

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        self.fill_pipeline(dataloader_iter)
        if not self.batches:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            raise StopIteration

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 3:
            self.start_sparse_data_dist(
                self.batches[2],
                self.contexts[2],
            )

        batch, context = self.batches[0], self.contexts[0]
        is_semi_sync = context.index is not None and context.index >= self._start_batch
        iteration: int = context.index or 0
        losses, output = self._mlp_forward(cast(In, batch), context)

        # After this point, pipelined postproc/module forward won't be called
        # so we can advance their contexts to the context of the next batch already
        # and also pop batch and context from self.batches and self.contexts
        self.dequeue_batch()

        # batch no longer needed - delete to free up memory
        del batch

        # cached postproc fwd results no longer needed - delete to free up memory
        del context.postproc_fwd_results

        # batch i+3
        self.enqueue_batch(dataloader_iter)

        if len(self.batches) >= 1 and is_semi_sync:
            # pyrefly: ignore [bad-argument-type]
            self.start_embedding_lookup(self.batches[0], self.contexts[0])

        if len(self.batches) >= 2:
            self.wait_sparse_data_dist(self.contexts[1])

        if self._model.training:
            with record_function(f"## backward {iteration} ##"):
                torch.sum(losses, dim=0).backward()
            with record_function(f"## emb_backward {iteration} ##"):
                # pyrefly: ignore [bad-argument-type]
                self.embedding_backward(context)

            self.sync_embeddings(
                self._model,
                self._dmp_collection_sync_interval_batches,
                context,
            )
            del context  # context is no longer needed, deleting to free up memory

            with record_function(f"## optimizer {iteration - 1} ##"):
                if is_semi_sync and self._stash_gradients:
                    self._grad_swap()
                self._mlp_optimizer_step(iteration)

            with record_function(f"## zero_grad {iteration - 1} ##"):
                self._optimizer.zero_grad()
        else:
            del context

        if len(self.batches) >= 1 and not is_semi_sync:
            torch.get_device_module(
                self._device
            ).synchronize()  # needed to avoid race condition
            # pyrefly: ignore [bad-argument-type]
            self.start_embedding_lookup(self.batches[0], self.contexts[0])

        return output

    def _mlp_forward(
        self, batch: In, context: TrainPipelineContext
    ) -> Tuple[torch.Tensor, Out]:
        with record_function(f"## forward {context.index} ##"):
            _wait_for_events(
                batch, context, torch.get_device_module(self._device).current_stream()
            )
            return self._model_fwd(batch)

    def embedding_backward(self, context: EmbeddingTrainPipelineContext) -> None:
        assert len(context.embedding_features) == len(context.embedding_tensors)
        for emb_tensors, embedding_features, detached_emb_tensors in zip(
            context.embedding_tensors,
            context.embedding_features,
            context.detached_embedding_tensors,
        ):
            grads = [tensor.grad for tensor in detached_emb_tensors]
            """
            Some embeddings may never get used in the final loss computation,
            so the grads will be `None`. If we don't exclude these, it will fail
            with error: "grad can be implicitly created only for scalar outputs"
            Alternatively, if the tensor has only 1 element, pytorch can still
            figure out how to do autograd
            """
            embs_to_backprop, grads_to_use, invalid_features = [], [], []
            assert len(embedding_features) == len(emb_tensors)
            for features, tensor, grad in zip(embedding_features, emb_tensors, grads):
                if tensor.numel() == 1 or grad is not None:
                    embs_to_backprop.append(tensor)
                    grads_to_use.append(grad)
                else:
                    if isinstance(features, str):
                        invalid_features.append(features)
                    elif isinstance(features, Iterable):
                        invalid_features.extend(features)
                    else:
                        invalid_features.append(features)
            if invalid_features and context.index == 0:
                logger.warning(
                    f"SemiSync, the following features have no gradients: {invalid_features}"
                )
            torch.autograd.backward(embs_to_backprop, grads_to_use)

    def copy_batch_to_gpu(
        self,
        dataloader_iter: Iterator[In],
    ) -> Tuple[Optional[In], Optional[TrainPipelineContext]]:
        context = None
        with record_function(f"## copy_batch_to_gpu {self._next_index} ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._memcpy_stream):
                batch, batch_metadata = self._next_batch_with_metadata(dataloader_iter)
                if batch is not None:
                    context = self._create_context()
                    context.batch_metadata = batch_metadata
                    batch = _to_device(
                        batch,
                        self._device,
                        non_blocking=True,
                        context=context,
                    )
                    event = torch.get_device_module(self._device).Event()
                    event.record()
                    context.events.append(event)
                return batch, context

    def extract_model_input_from_batch(self, batch: In) -> Pipelineable:
        return batch

    def start_sparse_data_dist(
        self,
        batch: Optional[In],
        context: TrainPipelineContext,
    ) -> None:
        """
        Waits for batch to finish getting copied to GPU, then starts the input dist.  This is Event based version.
        """
        if batch is None:
            return

        # Temporarily set context for next iter to populate cache
        with use_context_for_postprocs(self._pipelined_postprocs, context):
            with record_function(f"## start_sparse_data_dist {context.index} ##"):
                # pyrefly: ignore [bad-argument-type]
                with self._stream_context(self._data_dist_stream):
                    _wait_for_events(batch, context, self._data_dist_stream)
                    model_input = self.extract_model_input_from_batch(batch)
                    _start_data_dist(
                        self._pipelined_modules,
                        model_input,
                        context=context,
                    )
                    event = torch.get_device_module(self._device).Event()
                    event.record()
                    context.events.append(event)

    def start_embedding_lookup(
        self,
        batch: Optional[In],
        context: EmbeddingTrainPipelineContext,
    ) -> None:
        """
        Waits for batch to finish getting copied to GPU, then starts the input dist. This Event based vesrion.
        """
        if batch is None:
            return

        with record_function(f"## start_embedding_lookup {context.index} ##"):
            current_stream = torch.get_device_module(self._device).current_stream()
            _wait_for_events(batch, context, current_stream)
            for module in self._pipelined_modules:
                _start_embedding_lookup(
                    module,
                    context,
                    source_stream=self._data_dist_stream,
                    target_stream=current_stream,
                    stream_context=self._stream_context,
                )
                event = torch.get_device_module(self._device).Event()
                event.record()
                context.events.append(event)


class PrefetchTrainPipelineSparseDist(TrainPipelineSparseDist[In, Out]):
    """
    Advanced 4-stage pipelined training implementation with cache prefetching support.

    This pipeline extends TrainPipelineSparseDist by adding a dedicated prefetch stage
    that overlaps embedding cache prefetching with computation. It orchestrates four
    concurrent CUDA streams to maximize GPU utilization by hiding memory transfer,
    communication, and cache access latencies behind computation.

    Pipeline Architecture:
        The pipeline maintains 3 batches in flight, each at different stages:

        Stage 1 (Batch i+2): Device Transfer
            - Stream: memcpy CUDA stream
            - Operation: Copy batch from CPU to GPU memory
            - Overlap: Runs concurrently with all other stages

        Stage 2 (Batch i+1): Input Distribution
            - Stream: data_dist CUDA stream
            - Operation: ShardedModule.input_dist() - all-to-all collective communication
            - Overlap: Runs while batch i is being prefetched and processed

        Stage 3 (Batch i+1): Cache Prefetch
            - Stream: prefetch CUDA stream
            - Operation: Prefetch embeddings from cache to GPU
            - Overlap: Runs while batch i is in forward/backward pass

        Stage 4 (Batch i): Forward/Backward/Optimizer
            - Stream: default CUDA stream
            - Operation: Model forward pass, loss computation, backward pass, optimizer step
            - Overlap: Uses prefetched data from previous iterations

    Key Features:
        - Overlaps 4 pipeline stages across 3 batches for maximum throughput
        - Hides embedding cache access latency using dedicated prefetch stream
        - Preserves synchronous training semantics (same loss trajectory as non-pipelined)
        - Supports both training and evaluation modes
        - Compatible with sharded embedding modules (EBC, EC, etc.)

    Requirements:
        - Input model must be symbolically traceable except for ShardedModule and
          DistributedDataParallel modules
        - ShardedModule.input_dist() is only performed for top-level modules in the
          call graph (modules that only depend on 'getattr' calls on input)
        - Embedding modules must support cache prefetching operations

    Performance Characteristics:
        - Best suited for models with significant embedding lookup latency
        - Achieves ~1.5-2x throughput improvement over TrainPipelineSparseDist when
          cache prefetching benefits are significant
        - Memory overhead: 3x batch size (3 batches in flight)
        - Additional CUDA stream overhead for prefetch operations

    Args:
        model (torch.nn.Module): Model to pipeline. Must contain ShardedModule instances
            for sparse features and support cache prefetching.
        optimizer (torch.optim.Optimizer): Optimizer to use for parameter updates.
        device (torch.device): Device where all pipeline stages will execute (typically
            CUDA device).
        execute_all_batches (bool): If True, executes all remaining batches in pipeline
            after dataloader is exhausted. If False, stops immediately when dataloader
            ends. Default: True.
        apply_jit (bool): If True, applies torch.jit.script to non-pipelined (unsharded)
            modules for additional optimization. Default: False.
        pipeline_postproc (bool): If True, enables pipelining of post-processing
            operations. Default: True.
        custom_model_fwd (Optional[Callable]): Custom forward function to use instead
            of model's default forward. Should return (losses, output) tuple.
        enable_inplace_copy_batch (bool): If True, performs in-place device transfer
            to reduce memory allocations. Default: False.

    Example:
        >>> model = MyModel()
        >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        >>> pipeline = PrefetchTrainPipelineSparseDist(
        ...     model=model,
        ...     optimizer=optimizer,
        ...     device=torch.device("cuda:0"),
        ... )
        >>> for batch in dataloader:
        ...     output = pipeline.progress(iter([batch]))
        ...     # Training step is complete, output contains predictions

    See Also:
        - TrainPipelineSparseDist: Base 3-stage pipeline without prefetching
        - TrainPipelineSemiSync: Semi-synchronous training alternative
        - TrainPipelineFusedSparseDist: Pipeline with fused embedding lookup
    """

    # The PipelinedForward class that is used in _rewrite_model
    # pyrefly: ignore [bad-override]
    _pipelined_forward_type = PrefetchPipelinedForward

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is PrefetchTrainPipelineSparseDist.progress

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        pipeline_postproc: bool = True,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        enable_inplace_copy_batch: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
        async_inplace_copy: bool = False,
        context_type: Type[PrefetchTrainPipelineContext] = PrefetchTrainPipelineContext,
    ) -> None:
        super().__init__(
            model=model,
            optimizer=optimizer,
            device=device,
            execute_all_batches=execute_all_batches,
            apply_jit=apply_jit,
            context_type=context_type,
            pipeline_postproc=pipeline_postproc,
            custom_model_fwd=custom_model_fwd,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
            async_inplace_copy=async_inplace_copy,
        )
        self._prefetch_stream: Optional[torch.Stream] = (
            (torch.get_device_module(device).Stream())
            if self._device.type in ["cuda", "mtia"]
            else None
        )
        self._default_stream: Optional[torch.Stream] = (
            (torch.get_device_module(self._device).Stream())
            if self._device.type in ["cuda", "mtia"]
            else None
        )

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        """

        This method fills the pipeline with initial batches to enable overlapping of
        device transfer, input dist, and cache prefetching operations.

        Args:
            dataloader_iter: Iterator that produces training batches.
        """
        # pipeline is already filled: fill_pipeline primes 2 batches, and progress
        # holds 2 at its start (it enqueues a 3rd, then dequeues one at the end).
        if len(self.batches) >= 2:
            return

        # executes last batch in pipeline
        if self.batches and self._execute_all_batches:
            return

        # Fetch data for the first iteration of the whole pipeline
        if not self.enqueue_batch(dataloader_iter):
            return

        self._init_pipelined_modules(
            cast(In, self.batches[0]),
            self.contexts[0],
            # pyrefly: ignore [bad-argument-type]
            self._pipelined_forward_type,
        )

        self.wait_sparse_data_dist(self.contexts[0])
        self._prefetch(cast(PrefetchTrainPipelineContext, self.contexts[0]))

        # Fetch data for the second iteration of the whole pipeline
        if not self.enqueue_batch(dataloader_iter):
            return

        self.start_sparse_data_dist(self.batches[1], self.contexts[1])

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def _wait_for_batch(self) -> None:
        """Order the compute stream after the current batch's cache prefetch."""
        with record_function("## wait_for_batch ##"):
            _wait_for_batch(
                cast(In, self.batches[0]),
                self._prefetch_stream,
                context=self.contexts[0] if self.contexts else None,
            )

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """
        Executes one training iteration with prefetch pipelining.

        This method orchestrates a 4-stage pipeline to overlap:
        - Stage 1: Device transfer (batch i+2) on memcpy stream
        - Stage 2: Input dist (batch i+1) on data_dist stream
        - Stage 3: Cache prefetch (batch i+1) on prefetch stream
        - Stage 4: Forward/backward (batch i) on default stream

        The pipeline maintains 3 batches in flight to maximize GPU utilization by
        hiding memory transfer and communication latency.

        Args:
            dataloader_iter: Iterator that produces training batches.

        Returns:
            Model output from the current batch.

        Raises:
            StopIteration: if the dataloader iterator is exhausted.
        """

        self.fill_pipeline(dataloader_iter)

        if not self.batches:
            raise StopIteration

        self._set_module_context(self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        self._wait_for_batch()

        # batch i+2: load data and copy to gpu
        self.enqueue_batch(dataloader_iter)

        # Wait for sparse data dist for batch i+1 (kicked off in previous
        # iteration or fill_pipeline). This completes the splits all2all and
        # populates input_dist_tensors_requests, which kicks off the tensor
        # data all2all asynchronously. By doing this BEFORE forward, the
        # tensor data transfer overlaps with forward compute.
        if len(self.batches) >= 2:
            self.wait_sparse_data_dist(self.contexts[1])

        # forward
        with record_function("## forward ##"):
            losses, output = self._model_fwd(self.batches[0])

        # Free prefetch data from batch i (just used by forward) so the
        # CUDA caching allocator can reuse those blocks for batch i+1's prefetch.
        cast(
            PrefetchTrainPipelineContext, self.contexts[0]
        ).module_input_post_prefetch.clear()
        cast(
            PrefetchTrainPipelineContext, self.contexts[0]
        ).module_contexts_post_prefetch.clear()

        # Prefetch for batch i+1 after forward. The tensor data all2all has
        # had the entire forward pass to complete, so prefetch_embeddings'
        # request.wait() should resolve quickly.
        if len(self.batches) >= 2:
            self._prefetch(cast(PrefetchTrainPipelineContext, self.contexts[1]))

        if self._model.training:
            self._backward(losses)

            # update
            with record_function("## optimizer ##"):
                self._optimizer_step()

        # Start sparse data dist for batch i+2 at the end, so it overlaps
        # with the next iteration's early phases.
        if len(self.batches) >= 3:
            self.start_sparse_data_dist(self.batches[2], self.contexts[2])

        self.dequeue_batch()

        return output

    def _prefetch(self, context: PrefetchTrainPipelineContext) -> None:
        """
        Prefetches embedding data from cache to GPU memory.

        This method executes on the prefetch stream to overlap cache prefetching
        with the forward pass of the previous batch. It waits for input dist to
        complete, then prefetches embedding data and stores the results in the
        pipeline context for use in the next forward pass.

        Args:
            context: The prefetch pipeline context containing input distribution
                requests and module contexts for the batch to prefetch.

        Note:
            This operation runs on self._prefetch_stream to enable overlap with
            forward/backward computation on the default stream.
        """
        context.module_input_post_prefetch.clear()
        context.module_contexts_post_prefetch.clear()

        with record_function(f"## sharded_module_prefetch {context.index} ##"):
            # pyrefly: ignore [bad-argument-type]
            with self._stream_context(self._prefetch_stream):
                prefetch_embeddings(
                    context,
                    self._pipelined_modules,
                    self._device,
                    # pyrefly: ignore [bad-argument-type]
                    self._stream_context,
                    self._data_dist_stream,
                    self._default_stream,
                )


class EvalPipelineSparseDist(TrainPipelineSparseDist[In, Out]):
    """
    This pipeline overlaps device transfer, and `ShardedModule.input_dist()` with
    forward. This helps hide the all2all latency. We use a background thread to
    perform device transfer to further reduce latency.

    stage 2: forward- uses default CUDA stream
    stage 1: ShardedModule.input_dist() - uses data_dist CUDA stream
    background: device transfer - uses memcpy CUDA stream

    `ShardedModule.input_dist()` is only done for top-level modules in the call graph.
    To be considered a top-level module, a module can only depend on 'getattr' calls on
    input.

    Input model must be symbolically traceable with the exception of `ShardedModule` and
    `DistributedDataParallel` modules.

    Args:
        model (torch.nn.Module): model to pipeline.
        optimizer (torch.optim.Optimizer): optimizer to use.
        device (torch.device): device where device transfer, sparse data dist, and
            forward/backward pass will happen.
        apply_jit (bool): apply torch.jit.script to non-pipelined (unsharded) modules.
        pipeline_postproc (bool): If True, enables pipelining of post-processing
            operations. Default: False.
    """

    # The PipelinedForward class that is used in _rewrite_model
    _pipelined_forward_type = PipelinedForward

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is EvalPipelineSparseDist.progress

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        apply_jit: bool = False,
        pipeline_postproc: bool = False,
        enable_inplace_copy_batch: bool = False,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
    ) -> None:
        super().__init__(
            model,
            optimizer,
            device,
            execute_all_batches=True,
            apply_jit=apply_jit,
            pipeline_postproc=pipeline_postproc,
            enable_inplace_copy_batch=enable_inplace_copy_batch,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
        )
        self._batch_loader: Optional[DataLoadingThread[In]] = None

    def __del__(self) -> None:
        if self._batch_loader is not None:
            self._batch_loader.stop()

    def reset(self) -> None:
        super().reset()
        if self._batch_loader is not None:
            self._batch_loader.stop()
        self._batch_loader = None

    @attributed_logger(
        "forward",
        owner=lambda self: self.contexts[0] if self.contexts else None,
    )
    def _eval_model_forward(
        self,
        batch: Optional[In],
    ) -> Tuple[torch.Tensor, Out]:
        return cast(Tuple[torch.Tensor, Out], self._model(batch))

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        if not self._batch_loader:
            self._batch_loader = DataLoadingThread(
                device=self._device,
                dataloader_iter=dataloader_iter,
                to_device_non_blocking=True,
                memcpy_stream_priority=-1,
                memcpy_stream=self._memcpy_stream,
            )
            self._batch_loader.start()

            # batch 0
            batch, batch_metadata = self._batch_loader.get_next_batch_with_metadata()
            if batch is None:
                self.reset()
                raise StopIteration
            context = self._create_context()
            context.batch_metadata = batch_metadata
            self.batches.append(batch)
            self.contexts.append(context)

            self._init_pipelined_modules(
                # pyrefly: ignore [bad-argument-type]
                self.batches[0],
                self.contexts[0],
                self._pipelined_forward_type,
            )
            # _init_pipelined_modules started batch 0's input dist; only wait on it.
            self.wait_sparse_data_dist(self.contexts[0])

        batch, batch_metadata = self._batch_loader.get_next_batch_with_metadata()
        if batch is not None:
            context = self._create_context()
            context.batch_metadata = batch_metadata
            self.batches.append(batch)
            self.contexts.append(context)

        if len(self.batches) == 0:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            # The loader thread has exited on the exhausted iterator; drop it so the
            # next call starts on the iterator it is given.
            self.reset()
            raise StopIteration

        with record_function("## wait_for_batch ##"):
            _wait_for_batch(
                cast(In, self.batches[0]),
                self._data_dist_stream,
                context=self.contexts[0],
            )

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        # forward
        with record_function("## forward ##"):
            losses, output = self._eval_model_forward(self.batches[0])

        if len(self.batches) >= 2:
            self.wait_sparse_data_dist(self.contexts[1])
        self.dequeue_batch()

        return output


class EvalPipelineFusedSparseDist(TrainPipelineFusedSparseDist[In, Out]):
    """
    Eval variant of the fused SDD pipeline.

    By default it preserves the original behavior: the current batch's embedding
    lookup and dense forward run back-to-back (serially), since the forward
    consumes the lookup output.

    When ``enable_embedding_lookup_prefetch=True``, the pipeline instead keeps the
    embedding lookup one batch ahead -- the lookup for batch i+1 is issued on the
    ``emb_lookup_stream`` right after the dense forward of batch i, so the two
    overlap on the GPU. The invariant is that on entry to ``progress()``,
    ``batches[0]``'s lookup has already been primed (by ``fill_pipeline`` for the
    first batch, or by the tail prefetch of the previous iteration).

    NOTE: The overlap only pays off when the UVM forward (TBE) kernel does not
    monopolize the SMs. Pair this with the ``FBGEMM_FORWARD_UVM_BLOCK_LIMIT`` env
    var so the capped lookup kernel leaves SMs free for the concurrent dense
    forward, and construct with ``emb_lookup_stream="new"`` for clean
    compute/data_dist/emb_lookup stream separation.

    NOTE: prefetch keeps two batches' embedding outputs alive at once, which
    raises peak memory. This pipeline is experimental -- always run NE/output
    parity tests before relying on it.
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is EvalPipelineFusedSparseDist.progress

    def __init__(
        self,
        *args: Any,
        enable_embedding_lookup_prefetch: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._enable_embedding_lookup_prefetch = enable_embedding_lookup_prefetch

    def fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        if not self._enable_embedding_lookup_prefetch:
            super().fill_pipeline(dataloader_iter)
            return

        # prefetch mode: same as the base fill, but additionally prime the first
        # batch's embedding lookup so the first forward has a completed lookup to
        # consume (the base fill_pipeline does not start any lookup).
        # pipeline is already filled to capacity (2 batches in flight)
        if len(self.batches) >= 2:
            return
        # last batch is draining; nothing to prime
        if self.batches and self._execute_all_batches:
            return

        # batch i: load + copy to gpu, swap in pipelined forwards, complete input_dist
        if not self.enqueue_batch(dataloader_iter):
            logger.info("fill_pipeline: failed to load batch i")
            return
        self._init_pipelined_modules(
            # pyrefly: ignore [bad-argument-type]
            self.batches[0],
            self.contexts[0],
            # pyrefly: ignore [bad-argument-type]
            self._pipelined_forward_type,
        )
        self.wait_sparse_data_dist(self.contexts[0])
        # prime lookup(0) so the first forward has something to consume
        # pyrefly: ignore [bad-argument-type]
        self.start_embedding_lookup(self.batches[0], self.contexts[0])

        # batch i+1: load + copy to gpu (input_dist deferred to progress())
        if not self.enqueue_batch(dataloader_iter):
            logger.info("fill_pipeline: failed to load batch i+1")
            return

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        """
        For TrainPipelineSparseDist, we assume the max pipelined batches == 3 (capacity):
            batches[0]: i+0 batch, fwd (expecting output_dist)
            batches[1]: i+1 batch, for input_dist (expecting copied to device), and compute_and_output_dist
            batches[2]: i+2 batch, for copy_batch_to_gpu (expecting non-exhausted dataloader iter)
        """
        if self._enable_embedding_lookup_prefetch:
            return self._progress_prefetch(dataloader_iter)

        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        # fill the pipeline is only needed for the beginning when the pipeline (batches) is empty
        self.fill_pipeline(dataloader_iter)

        # here is the expected stop after exhausting all batches
        if not self.batches:
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        if not self._embedding_lookup_after_data_dist:
            # pyrefly: ignore [bad-argument-type]
            self.start_embedding_lookup(self.batches[0], self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        # wait for batches[0] being available on device, this should always be completed since
        # the input_dist of batches[0] has be invoked in previous iter. TODO: fact check
        self._wait_for_batch()

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            # invoke splits all_to_all comms (first part of input_dist)
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        # batch i+2: load data and copy to gpu, the dataload iter will first exhaust here
        self.enqueue_batch(dataloader_iter)

        if self._embedding_lookup_after_data_dist:
            # pyrefly: ignore [bad-argument-type]
            self.start_embedding_lookup(self.batches[0], self.contexts[0])

        # forward
        with record_function(f"## eval {self.contexts[0].index} ##"):
            with torch.no_grad():
                losses, output = self._model_fwd(self.batches[0])

        if len(self.batches) >= 2:
            # invoke data (values, lengths, etc.) all_to_all comms (second part of input_dist)
            self.wait_sparse_data_dist(self.contexts[1])

        self.dequeue_batch()
        return output

    def _progress_prefetch(self, dataloader_iter: Iterator[In]) -> Out:
        """
        Overlap variant: forward(i) runs on the compute stream while lookup(i+1)
        runs on the emb_lookup stream.

        Invariant on entry: batches[0]'s input_dist is complete and its embedding
        lookup has been primed (by fill_pipeline or the previous iteration's tail
        prefetch).
        """
        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        self.fill_pipeline(dataloader_iter)

        if not self.batches:
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        self._wait_for_batch()

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            # invoke splits all_to_all comms (first part of input_dist for i+1)
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        # batch i+2: load data and copy to gpu, the dataload iter will first exhaust here
        self.enqueue_batch(dataloader_iter)

        # forward batch i FIRST, on the compute stream. It only depends on
        # lookup(i), which was already primed, so issuing it before the prefetch
        # keeps it off the input_dist critical path.
        with record_function(f"## eval {self.contexts[0].index} ##"):
            with torch.no_grad():
                losses, output = self._model_fwd(self.batches[0])

        if len(self.batches) >= 2:
            # complete input_dist (second a2a) for i+1, then prefetch its embedding
            # lookup on the emb_lookup stream so it overlaps forward(i) above.
            self.wait_sparse_data_dist(self.contexts[1])
            # pyrefly: ignore [bad-argument-type]
            self.start_embedding_lookup(self.batches[1], self.contexts[1])

        self.dequeue_batch()
        return output


class StagedTrainPipeline(TrainPipeline[In, Optional[StageOut]]):
    """
    StagedTrainPipeline orchestrates the pipelined execution of its constituent stages
    from inputs of `dataloader_iter`. Namely scheduling the execution of stages before
    model forward.

    NOTE: the SDD stage needs to be the final stage of the pipeline so that the
        `ShardedModule` forward can properly consume the SDD output.

    Calling progress on a `StagedTrainPipeline` provides an output that is equivalent to
    calling each of the pipeline stages in order.

    In the example below a fully synchronous will expose the `data_copy` and
    `gpu_postproc` calls. After pipelining, the `data_copy` of batch i+2 can be
    overlapped with the `gpu_postproc` of batch i+1 and the main model processing of
    batch i.

    Args:
        pipeline_stages (List[PipelineStage]): A list of stages to execute.
        debug_mode (bool): Whether to enable debug mode.
        compute_stream (Optional[torch.cuda.Stream]): The main compute stream in which
            model forward is run, usually torch.cuda.default_stream(). Defaults to the
            current cuda stream.
        on_flush_end (Optional): Callback function that gets invoked after the pipeline
            has been flushed.

    Example::
        train_pipeline = StagedTrainPipeline(
            pipeline=[
                PipelineStage(
                    name="data_copy",
                    runnable=get_h2d_func("cuda"),
                    stream=torch.cuda.Stream(),
                ),
                PipelineStage(
                    name="gpu_postproc",
                    runnable=gpu_postproc,
                    stream=torch.cuda.Stream(),
                ),
            ]
        )

        while batch_for_forward := train_pipeline.progress(dataloader_iter):
            optimizer.zero_grad()
            loss, pred = model(batch_for_forward)
            loss.backward()
            optimizer.step()
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is StagedTrainPipeline.progress

    @_torchrec_method_logger()
    def __init__(
        self,
        pipeline_stages: List[PipelineStage],
        debug_mode: bool = False,
        compute_stream: Optional[Union[torch.cuda.Stream, torch.mtia.Stream]] = None,
        on_flush_end: Optional[Callable[[], None]] = None,
    ) -> None:
        self._pipeline_stages = pipeline_stages
        self._debug_mode = debug_mode
        self._stage_outputs: List[Optional[StageOutputWithEvent]] = cast(
            List[Optional[StageOutputWithEvent]], [None] * len(self._pipeline_stages)
        )
        self._stage_contexts: List[Optional[TrainPipelineContext]] = [None] * len(
            self._pipeline_stages
        )
        self._initialized = False
        self._num_steps = 0
        self._next_index = 0
        self._last_output_context: Optional[TrainPipelineContext] = None
        self._dataloader_iter: Optional[Iterator[In]] = None
        self._dataloader_exhausted: bool = False
        # Temporary metadata handoff preserving raw `_next_batch()` returns.
        # `_next_batch_with_metadata()` clears it before fetching and in `finally`.
        self._next_batch_metadata: Optional[object] = None
        self._current_progress_batch_index: Optional[int] = None
        self._compute_stream: torch.Stream = (
            compute_stream
            or torch.get_device_module(
                self._pipeline_stages[0].stream.device
            ).current_stream()
        )

        self._stream_context = (
            torch.get_device_module(self._compute_stream.device).stream
            if self._compute_stream.device.type in ["cuda", "mtia"]
            else torch.cuda.stream
        )

        self._flushing: bool = False
        self.on_flush_end = on_flush_end

    @property
    def num_stages(self) -> int:
        return len(self._pipeline_stages)

    def _create_context(self) -> TrainPipelineContext:
        context = TrainPipelineContext(index=self._next_index, version=1)
        self._next_index += 1
        return context

    def get_current_batch_index(self) -> Optional[int]:
        if self._current_progress_batch_index is not None:
            return self._current_progress_batch_index

        first_context = self._stage_contexts[0] if self._stage_contexts else None
        return first_context.index if first_context is not None else None

    @property
    def last_output_context(self) -> Optional[TrainPipelineContext]:
        return self._last_output_context

    def mark_batch_processed(self) -> None:
        """Publish metadata after the latest Staged output completes training."""
        if self._last_output_context is not None:
            self._last_processed_batch_metadata = (
                self._last_output_context.batch_metadata
            )

    def _advance(self) -> Optional[StageOutputWithEvent]:
        # left shifts all batch results.
        out = self._stage_outputs[0]
        self._last_output_context = self._stage_contexts[0]
        for idx in range(self.num_stages - 1):
            self._stage_outputs[idx] = self._stage_outputs[idx + 1]
            self._stage_contexts[idx] = self._stage_contexts[idx + 1]
        self._stage_outputs[-1] = None
        self._stage_contexts[-1] = None
        return out

    def _run_with_event(
        self,
        runnable: RunnableType,
        event: Optional[torch.Event],
        inputs: In,
        stream: torch.Stream,
        context: Optional[TrainPipelineContext],
        pass_batch_context: bool,
    ) -> StageOutputWithEvent:
        # pyrefly: ignore [bad-argument-type]
        with self._stream_context(stream):
            # If there is no previous event, data is entering the pipeline
            if event is not None:
                event.wait(stream)
                self._record_stream(inputs, stream, context=context)

            output = (
                runnable(inputs, context=context)
                if pass_batch_context
                else runnable(inputs)
            )
            new_event = torch.get_device_module(stream.device).Event()
            new_event.record(stream)
            return (output, new_event)

    @attributed_logger("record_stream", owner_kwarg="context")
    def _record_stream(
        self,
        inputs: In,
        stream: torch.Stream,
        *,
        context: TrainPipelineContext | None,
    ) -> None:
        inputs.record_stream(stream)

    def _next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """
        Retrieves next batch from dataloader and prevents calling `next` on an already
        exhausted dataloader, which can cause hanging.
        """
        self._next_batch_metadata = None
        if dataloader_iter is not self._dataloader_iter:
            self._dataloader_iter = dataloader_iter
            self._dataloader_exhausted = False

        if self._dataloader_exhausted or self._flushing:
            batch = None
        else:
            with record_function("## next_batch ##"):
                batch = next(dataloader_iter, None)
            if batch is None:
                self._dataloader_exhausted = True
        batch, self._next_batch_metadata = unwrap_attributed_batch(batch)
        return batch

    def _next_batch_with_metadata(
        self, dataloader_iter: Iterator[In]
    ) -> Tuple[Optional[In], Optional[object]]:
        self._next_batch_metadata = None
        try:
            batch = self._next_batch(dataloader_iter)
            return batch, self._next_batch_metadata
        finally:
            self._next_batch_metadata = None

    def _run_stage(
        self,
        batch_offset: int,
        stage_idx: int,
        dataloader_iter: Iterator[In],
        fill: bool = False,
    ) -> StageOutputWithEvent:
        """
        Each stage of the pipeline MUST have an input and output. If the input is None,
        it means there is no more data to process. The stage will short circuit and NOT
        execute the runnable.
        """
        stage = self._pipeline_stages[stage_idx]

        if self._debug_mode:
            logger.info(
                f"Running ## Pipeline Stage {stage_idx} : {stage.name} for batch {batch_offset + self._num_steps} ##",
            )

        with record_function(
            f"## Pipeline Stage {stage_idx} : {stage.name} for batch {batch_offset + self._num_steps} ##"
        ):
            if stage_idx == 0:
                batch_to_wait, batch_metadata = self._next_batch_with_metadata(
                    dataloader_iter
                )
                event = None
                context = self._create_context() if batch_to_wait is not None else None
                if context is not None:
                    context.batch_metadata = batch_metadata
            else:
                batch_to_wait_with_event = self._stage_outputs[batch_offset]
                assert batch_to_wait_with_event is not None
                batch_to_wait, event = batch_to_wait_with_event
                context = self._stage_contexts[batch_offset]

            if batch_to_wait is not None:
                if self._debug_mode:
                    logger.info(
                        f"Executing ## Pipeline Stage {stage_idx} : {stage.name} for batch {batch_offset + self._num_steps} ##",
                    )
                new_result = self._run_with_event(
                    runnable=stage.runnable,
                    event=event,
                    inputs=batch_to_wait,
                    stream=stage.stream,
                    context=context,
                    pass_batch_context=stage.pass_batch_context,
                )
            else:
                if self._debug_mode:
                    logger.info(
                        f"Skipping due to None ## Pipeline Stage {stage_idx} : {stage.name} for batch {batch_offset + self._num_steps} ##",
                    )
                new_result = (None, None)
                if (
                    data_exhausted_callback := stage.data_exhausted_callback
                ) is not None:
                    data_exhausted_callback()

        self._stage_outputs[batch_offset] = new_result
        self._stage_contexts[batch_offset] = context
        if self._debug_mode:
            logger.info(
                f"Finished ## Pipeline Stage {stage_idx} : {stage.name} for batch {batch_offset + self._num_steps} ##",
            )

        if fill and (fill_callback := stage.fill_callback) is not None:
            if self._debug_mode:
                logger.info(f"Started callback for {stage.name}")
            fill_callback()
            if self._debug_mode:
                logger.info(f"Finished callback for {stage.name}")

        return new_result

    def _fill_pipeline(self, dataloader_iter: Iterator[In]) -> None:
        """
        There should always be `self.num_stages` batches in flight. This function
        initializes the pipeline by filling it with `self.num_stages` batches.
        Intuitively, it does all the stages before the model forward.

        NOTE:
            model forward should be executed outside the pipeline in the train loop,
            using the output of `progress` as its input.

        For a 3 stage pipeline during `_fill_pipeline`:
            batch 0: stages 0, 1, 2 will be run
            batch 1: stages 0, 1 will be run
            batch 2: stage 0 will be run
            batch 3: will start in `progress()`

        In the initial `progress()`
            batch 0: model forward will be run
            batch 1: stage 2 will be run
            batch 2: stage 1 will be run
            batch 3: stage 0 will be run
        """
        for batch_offset in range(self.num_stages):
            stages_to_run = self.num_stages - batch_offset
            for stage_idx in range(stages_to_run):
                self._run_stage(
                    batch_offset=batch_offset,
                    stage_idx=stage_idx,
                    dataloader_iter=dataloader_iter,
                    fill=True,
                )

        self._initialized = True
        if self._debug_mode:
            logger.info("Finished fill pipeline")

    def set_flush(self, flush: bool) -> None:
        """
        Sets whether the pipeline should be flushed.

        When the pipeline is in a flushing state, it will stop getting further data from the dataloader and will continue executing the pipeline until all remaining stages are finished. Afterwards, it will invoke a callback and resume the pipeline.
        """
        self._flushing = flush

    def flush_end(self) -> None:
        self.set_flush(False)
        # Ensure pipeline gets filled again
        self._initialized = False

        if self.on_flush_end is not None:
            self.on_flush_end()

    def reset(self) -> None:
        """
        Drops all in-flight stage outputs so the next `progress()` refills the
        pipeline from the iterator it is given. State owned by the stages
        themselves (e.g. `SparseDataDistUtil` contexts) is not reset.
        """
        self._stage_outputs = [None] * self.num_stages
        self._stage_contexts = [None] * self.num_stages
        self._initialized = False
        self._next_index = 0
        self._last_output_context = None
        self._dataloader_iter = None
        self._dataloader_exhausted = False
        self._next_batch_metadata = None
        self._current_progress_batch_index = None
        self._flushing = False
        self._last_processed_batch_metadata = None

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(
        self,
        dataloader_iter: Iterator[In],
    ) -> Optional[StageOut]:
        """
        The pipeline processes data in reverse order, so stage_0 processes the
        newest data and stage_n processes the oldest.

        NOTE:
            if SDD is enabled it must be the last stage in the pipeline.

        Args:
            data_iter (Iterator[In]): An iterator that produces the inputs to
                the pipeline.

        Returns:
            Optional[StageOut]: Output of the final stage. `None` signifies that the
                dataloader iterator is depleted.
        """
        first_context = self._stage_contexts[0] if self._stage_contexts else None
        self._current_progress_batch_index = (
            first_context.index if first_context is not None else None
        )
        if not self._initialized:
            self._fill_pipeline(dataloader_iter)

        output_with_event = self._advance()
        output_context = self._last_output_context
        self._current_progress_batch_index = (
            output_context.index if output_context is not None else None
        )

        if output_with_event is None:
            # All data consumed, exit early
            self._last_output_context = None
            return None

        self._num_steps += 1

        if self._debug_mode:
            logger.info(f"Starting pipeline step {self._num_steps}")

        for stage_idx in range(self.num_stages):
            stage_output_idx = self.num_stages - 1 - stage_idx
            self._run_stage(
                batch_offset=stage_output_idx,
                stage_idx=stage_idx,
                dataloader_iter=dataloader_iter,
            )

        out, event = output_with_event
        if event is not None:
            # Since model forward() is expected to run outside the pipeline,
            # we need to explicitly wait for the last stage to finish
            event.wait(self._compute_stream)
            if out is not None:
                self._record_stream(
                    out,
                    self._compute_stream,
                    context=output_context,
                )

        if out is None and self._flushing:
            # We have exhausted all stages due to flushing
            self._last_output_context = None
            self.flush_end()
            return self.progress(dataloader_iter)

        if self._debug_mode:
            logger.info(f"Finished pipeline step {self._num_steps}")
        return out


class TrainPipelineSparseDistCompAutograd(TrainPipelineSparseDist[In, Out]):
    """
    This pipeline clone the TrainPipelineSparseDist, but execute the progress
    method within compiled autograd context.
    """

    @property
    def supports_batch_attribution(self) -> bool:
        return type(self).progress is TrainPipelineSparseDistCompAutograd.progress

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        execute_all_batches: bool = True,
        apply_jit: bool = False,
        context_type: Type[TrainPipelineContext] = TrainPipelineContext,
        pipeline_postproc: bool = False,
        custom_model_fwd: Optional[
            Callable[[Optional[In]], Tuple[torch.Tensor, Out]]
        ] = None,
        free_features_storage_early: bool = False,
        clear_data_dist_inputs: bool = False,
    ) -> None:
        super().__init__(
            model,
            optimizer,
            device,
            execute_all_batches,
            apply_jit,
            context_type,
            pipeline_postproc,
            custom_model_fwd,
            free_features_storage_early=free_features_storage_early,
            clear_data_dist_inputs=clear_data_dist_inputs,
        )

        torch._logging.set_logs(compiled_autograd_verbose=True)

        # it will check this path on model to inject configuration other than
        # the default one.
        #  `Union[Tensor, Module]`.
        # pyrefly: ignore [bad-assignment]
        self.compiled_autograd_options: Dict[str, Union[str, bool]] = getattr(
            model,
            "_compiled_autograd_options",
            {
                "backend": "inductor",
                "dynamic": True,
                "fullgraph": True,
            },
        )
        torch._dynamo.config.inline_inbuilt_nn_modules = True
        # pyrefly: ignore [missing-attribute]
        if hasattr(torch._dynamo.config, "skip_fsdp_hooks"):
            # pyrefly: ignore [missing-attribute]
            torch._dynamo.config.skip_fsdp_hooks = False
        # pyrefly: ignore [bad-assignment, implicit-import]
        torch._functorch.config.recompute_views = True
        # pyrefly: ignore [bad-assignment, implicit-import]
        torch._functorch.config.cse = False
        # pyrefly: ignore [bad-assignment, implicit-import]
        torch._inductor.config.reorder_for_compute_comm_overlap = True
        # pyrefly: ignore [implicit-import]
        torch._inductor.config.reorder_for_compute_comm_overlap_passes = [
            "sink_waits",
            "raise_comms",
            "reorder_compute_for_overlap",
        ]
        self.initialized = False

    def get_compiled_autograd_ctx(
        self,
    ) -> ContextManager:
        # this allows for pipelining
        # to avoid doing a sum on None
        # when the pipeline is empty
        if not self.initialized:
            self.initialized = True
            return contextlib.nullcontext()

        # pyrefly: ignore [implicit-import]
        return torch._dynamo.compiled_autograd._enable(
            # pyrefly: ignore [no-matching-overload]
            torch.compile(**self.compiled_autograd_options)
        )

    @EventLoggingHandler.event_logger(
        TorchrecComponent.TRAIN_PIPELINE, n=1000, add_wait_counter=True
    )
    def progress(self, dataloader_iter: Iterator[In]) -> Out:
        # attach the model just in case the user forgets to call it, especially when the user
        # pauses the pipeline.progress and detach the model for other purpose.
        if not self._model_attached:
            self.attach(self._model)

        self.fill_pipeline(dataloader_iter)
        if not self.batches:
            one_time_rank0_logger.info(
                f"training stopped at {self._batch_count} batches"
            )
            raise StopIteration

        # TODO: Remove once Bulk Eval migrated (needed for bwd compat, this class only)
        self._set_module_context(self.contexts[0])

        if self._model.training:
            with record_function("## zero_grad ##"):
                self._optimizer.zero_grad()

        with record_function("## wait_for_batch ##"):
            _wait_for_batch(
                cast(In, self.batches[0]),
                self._data_dist_stream,
                context=self.contexts[0],
            )

        if self._clear_data_dist_inputs:
            self.clear_sparse_data_dist_inputs(self.contexts[0])

        if len(self.batches) >= 2:
            self.start_sparse_data_dist(self.batches[1], self.contexts[1])

        # batch i+2
        self.enqueue_batch(dataloader_iter)

        # forward
        ctx = self.get_compiled_autograd_ctx()
        with ctx, torchrec_use_sync_collectives(), record_function("## forward ##"):
            losses, output = self._model_fwd(self.batches[0])

        if len(self.batches) >= 2:
            self.wait_sparse_data_dist(self.contexts[1])

        if self._model.training:
            # backward
            ctx = self.get_compiled_autograd_ctx()
            with ctx, torchrec_use_sync_collectives():
                self._backward(losses)

            # update
            with record_function("## optimizer ##"):
                self._optimizer_step()

        self.dequeue_batch()
        return output
