#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
import logging
import weakref
from contextlib import nullcontext
from typing import (
    Any,
    cast,
    Dict,
    Generic,
    Iterable,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import torch
from torch import distributed as dist
from torch.profiler import record_function

# This is required to support older torch package exports that do not contain
# _check_int_overflow. During repackaging the
# old PackageImporter resolves dist_data from the frozen snapshot which may
# predate this helper.
try:
    from torchrec.distributed.dist_data import _check_int_overflow
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure._check_int_overflow"
    )

    def _check_int_overflow(*args: object, **kwargs: object) -> bool:  # type: ignore[misc]
        return False


# Same torch package safety measure as `_check_int_overflow` above.
try:
    from torchrec.distributed.dist_data import _list_to_device
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure._list_to_device"
    )

    def _list_to_device(  # type: ignore[misc]
        data: List[int],
        device: Optional[torch.device],
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return torch.tensor(data, device=device, dtype=dtype)


# Same torch package safety measure as `_check_int_overflow` above.
try:
    from torchrec.distributed.dist_data import _get_kjt_input_split_tensors
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure._get_kjt_input_split_tensors"
    )

    def _get_kjt_input_split_tensors(  # type: ignore[misc]
        input: object,
        splits: List[int],
    ) -> Optional[List[torch.Tensor]]:
        return None


from torchrec.distributed.dist_data import KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding_sharding import (
    KJTListAwaitable,
    KJTSplitsAllToAllMeta,
)
from torchrec.distributed.model_parallel import ShardedModule

# This is a safety measure against torch package issues. PEC pulls in
# torchrec modules (dist_data, modules.utils, ...) that older packages freeze
# at a revision predating PEC's dependencies, so this import can fail during
# repackaging. PEC training never runs from such a package, so falling back is
# safe: ShardedPECEmbeddingCollection is bound to the empty tuple, which makes
# the isinstance() check in PECPipelinedForward always False and routes every
# module through the inherited InSync path.
try:
    from torchrec.distributed.pec_embedding import (
        PECEmbeddingCollectionContext,
        ShardedPECEmbeddingCollection,
    )
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.import_failure.pec_embedding"
    )
    PECEmbeddingCollectionContext = None  # type: ignore[misc,assignment]
    ShardedPECEmbeddingCollection = ()  # type: ignore[misc,assignment]

from torchrec.distributed.train_pipeline.pipeline_context import (
    CPUEmbeddingTrainPipelineContext,
    EmbeddingTrainPipelineContext,
    PECTrainPipelineContext,
    PrefetchTrainPipelineContext,
    TrainPipelineContext,
)
from torchrec.distributed.train_pipeline.types import CallArgs
from torchrec.distributed.types import Awaitable, LazyAwaitable, LazyNoWait, NoWait
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor, KeyedTensor
from torchrec.streamable import Multistreamable

logger: logging.Logger = logging.getLogger(__name__)

TForwardContext = TypeVar("TForwardContext", bound=TrainPipelineContext)

EmbeddingModuleRetType = Union[Dict[str, JaggedTensor], KeyedTensor]


class BaseForward(Generic[TForwardContext]):
    def __init__(
        self,
        name: str,
        args: CallArgs,
        module: ShardedModule,
        context: TForwardContext,
        stream: Optional[torch.Stream] = None,
    ) -> None:
        self._name = name
        self._args = args
        self._module = module
        self._context = context
        self._stream = stream
        self._device: torch.device = stream.device if stream else torch.device("cuda")

    @property
    def name(self) -> str:
        return self._name

    @property
    def args(self) -> CallArgs:
        return self._args

    def set_context(self, context: TForwardContext) -> None:
        self._context = context

    def get_context(self) -> TForwardContext:
        return self._context


class PipelinedForward(BaseForward[TrainPipelineContext]):
    """
    This pipeline is used in TrainPipelineSparseDist
    """

    _use_main_stream_for_dist_init = False

    def __call__(self, *input, **kwargs) -> Awaitable:
        if self._name not in self._context.input_dist_tensors_requests:
            available_names = list(self._context.input_dist_tensors_requests.keys())
            raise AssertionError(
                f"Invalid PipelinedForward usage, input_dist of {self._name} "
                f"is not available, probably consumed by others. "
                f"This typically means the embedding module '{self._name}' is "
                f"being invoked more than once in the model's forward pass, "
                f"or the pipeline context was not properly populated for this "
                f"iteration. Each embedding module (EBC, EC, etc.) can only be "
                f"invoked once per forward pass when using pipelined training. "
                f"Available input_dist names: {available_names}."
            )
        # we made a basic assumption that an embedding module (EBC, EC, etc.) should only be evoked only
        # once in the model's forward pass. For more details: https://github.com/meta-pytorch/torchrec/pull/3294
        request = self._context.input_dist_tensors_requests.pop(self._name)
        assert isinstance(request, Awaitable)
        ready_event = self._dist_ready_event(request)
        with record_function("## runtime_forward_assemble_KJT ##"):
            stream_ctx = (
                nullcontext()
                if self._use_main_stream_for_dist_init
                else torch.get_device_module(self._device).stream(self._stream)
            )
            # Finish waiting on the dist_stream,
            # in case some delayed stream scheduling happens during the wait() call.
            with stream_ctx:
                data = request.wait()

        # Make sure that both result of input_dist and context
        # are properly transferred to the current stream.
        ctx = self._context.module_contexts.pop(self._name)

        if self._stream is not None:
            cur_stream = torch.get_device_module(self._device).current_stream()
            self._wait_for_dist_stream(cur_stream, ready_event)

            assert isinstance(
                data, (torch.Tensor, Multistreamable)
            ), f"{type(data)} must implement Multistreamable interface"
            data.record_stream(cur_stream)
            ctx.record_stream(cur_stream)

        return self._module.compute_and_output_dist(ctx, data)

    def _dist_ready_event(self, request: Awaitable[Any]) -> Optional[torch.Event]:
        """
        Called before `request.wait()`: an event already recorded on the dist
        stream after all of the dist-stream work `request` needs, or None to wait
        on the whole dist stream.
        """
        return None

    def _wait_for_dist_stream(
        self, cur_stream: torch.Stream, ready_event: Optional[torch.Event]
    ) -> None:
        if ready_event is None:
            cur_stream.wait_stream(cast(torch.Stream, self._stream))
        else:
            cur_stream.wait_event(ready_event)


def _dist_wait_is_launch_free(request: Awaitable[Any], stream: torch.Stream) -> bool:
    """
    True only if `request.wait()`, run with `stream` current, enqueues no kernel,
    copy or stream wait: a callback-free KJTListAwaitable whose members are
    callback-free fixed-stride NoWait KJTs or KJTAllToAllTensorsAwaitables
    prefetched on `stream`
    (`prefetch_length_per_key`), whose wait only synchronizes the host with the
    prefetch event. Must be called before `wait()`, which consumes the prefetch.
    Variable-stride KJTs are excluded: `KJTListAwaitable.wait()` updates the
    sharding context from them, which can enqueue work.
    """
    if type(request) is not KJTListAwaitable or request.callbacks:
        return False
    for awaitable in request.awaitables:
        if awaitable.callbacks:
            return False
        if type(awaitable) is NoWait:
            kjt = awaitable._obj
            if type(kjt) is not KeyedJaggedTensor or kjt.variable_stride_per_key():
                return False
        elif type(awaitable) is KJTAllToAllTensorsAwaitable:
            prefetched = awaitable._prefetched
            if (
                awaitable._workers == 1
                or prefetched is None
                or prefetched.stream != stream
            ):
                return False
        else:
            return False
    return True


class DistEventReusePipelinedForward(PipelinedForward):
    """
    `PipelinedForward` that, where it can, makes the current stream wait on a
    dist-stream event recorded earlier for the same batch instead of recording a
    new one (`wait_stream`) for every pipelined module.

    An event is reused when `request.wait()` enqueues nothing on the dist stream
    (see `_dist_wait_is_launch_free`) and the request was already pending when the
    first pipelined forward of the batch on that stream recorded the event, so all
    of its dist-stream work precedes that event. The pending requests are
    snapshotted once per batch and stream; other requests wait on the whole dist
    stream. Requests that cannot be hashed or weakly referenced never reuse an
    event.

    This requires that, between that record and the reusing wait, nothing other
    than these launch-free waits enqueues work (kernels, copies, in-place writes)
    on the dist stream or makes the dist stream wait on another stream.
    `TrainPipelineSparseDist` meets this: its dist-stream work
    (start_sparse_data_dist, wait_sparse_data_dist,
    clear_sparse_data_dist_inputs) runs outside the model forward.

    Opt in by setting a pipeline's `_pipelined_forward_type` to this class. Waits
    on input dists prefetched with `prefetch_length_per_key` are launch-free.
    """

    def _reuse_enabled(self) -> bool:
        return (
            self._stream is not None
            and not self._use_main_stream_for_dist_init
            and not torch.compiler.is_compiling()
        )

    def _dist_ready_event(self, request: Awaitable[Any]) -> Optional[torch.Event]:
        if not self._reuse_enabled():
            return None
        stream = cast(torch.Stream, self._stream)
        recorded = self._context.dist_ready_events.get(stream)
        if recorded is None:
            return None
        event, pending = recorded
        try:
            was_pending = request in pending
        except TypeError:
            return None
        if was_pending and _dist_wait_is_launch_free(request, stream):
            return event
        return None

    def _wait_for_dist_stream(
        self, cur_stream: torch.Stream, ready_event: Optional[torch.Event]
    ) -> None:
        stream = cast(torch.Stream, self._stream)
        if (
            ready_event is not None
            or not self._reuse_enabled()
            or stream in self._context.dist_ready_events
        ):
            super()._wait_for_dist_stream(cur_stream, ready_event)
            return
        pending: "weakref.WeakSet[Awaitable[Any]]" = weakref.WeakSet()
        for request in self._context.input_dist_tensors_requests.values():
            try:
                pending.add(request)
            except TypeError:
                pass
        event = stream.record_event()
        cur_stream.wait_event(event)
        self._context.dist_ready_events[stream] = (event, pending)


class EmbeddingPipelinedForward(BaseForward[EmbeddingTrainPipelineContext]):
    """
    This pipeline is used in TrainPipelineSemiSync
    """

    def _wait_for_lookup_stream(self, cur_stream: torch.Stream) -> None:
        if self._stream is not None:
            cur_stream.wait_stream(self._stream)

    def __call__(
        self,
        *input,
        **kwargs,
    ) -> Union[
        Awaitable[EmbeddingModuleRetType],
        Tuple[
            Awaitable[EmbeddingModuleRetType], Awaitable[Optional[KeyedJaggedTensor]]
        ],
    ]:
        if self._name not in self._context.embedding_a2a_requests:
            available_names = list(self._context.embedding_a2a_requests.keys())
            raise AssertionError(
                f"Invalid PipelinedForward usage, input_dist of {self._name} "
                f"is not available, probably consumed by others. "
                f"Each embedding module (EBC, EC, etc.) can only be invoked "
                f"once per forward pass when using pipelined training. "
                f"Available embedding_a2a names: {available_names}."
            )
        # we made a basic assumption that an embedding module (EBC, EC, etc.) should only be evoked only
        # once in the model's forward pass. For more details: https://github.com/meta-pytorch/torchrec/pull/3294

        ctx = self._context.module_contexts.pop(self._name)
        cur_stream = torch.get_device_module(self._device).current_stream()

        if self._stream is not None:
            self._wait_for_lookup_stream(cur_stream)
            ctx.record_stream(cur_stream)

        awaitable = self._context.embedding_a2a_requests.pop(self._name)
        # in case of MC modules
        # pyrefly: ignore[unsafe-overlap]
        is_mc_module: bool = isinstance(awaitable, Iterable)
        remapped_kjts: Optional[KeyedJaggedTensor] = None

        if is_mc_module:
            embeddings = awaitable[0].wait()
            remapped_kjts = awaitable[1].wait()
        else:
            assert isinstance(awaitable, Awaitable)
            embeddings = (
                awaitable.wait()
            )  # trigger awaitable manually for type checking

        # pyrefly: ignore[bad-argument-type]
        self.detach_embeddings(embeddings=embeddings, cur_stream=cur_stream)
        if self._context.defer_pipeline_stream_fences and remapped_kjts is not None:
            remapped_kjts.record_stream(cur_stream)

        if is_mc_module:
            # pyrefly: ignore[bad-argument-type]
            return (LazyNoWait(embeddings), LazyNoWait(remapped_kjts))
        else:
            # pyrefly: ignore[bad-argument-type]
            return LazyNoWait(embeddings)

    def detach_embeddings(
        self,
        embeddings: Union[Dict[str, JaggedTensor], KeyedTensor],
        cur_stream: torch.Stream,
    ) -> None:
        """
        detach the grad from embeddings so that the backward/opt of the embeddings
        won't be invoked by loss.backward(). Instead, there is a dedicated embedding_backward
        call in semi-sync pipeline progress.
        """
        tensors = []
        detached_tensors = []
        # in case of EC, embeddings are Dict[str, JaggedTensor]
        if isinstance(embeddings, Dict):
            for jt in embeddings.values():
                assert isinstance(jt, JaggedTensor)
                tensor = jt.values()
                detached_tensor = tensor.detach().requires_grad_()
                detached_tensor.retain_grad()
                jt._values = detached_tensor
                tensors.append(tensor)
                detached_tensors.append(detached_tensor)
            self._context.embedding_tensors.append(tensors)
            self._context.embedding_features.append(list(embeddings.keys()))
            self._context.detached_embedding_tensors.append(detached_tensors)
        else:
            # in case of EBC, embeddings are KeyedTensor
            assert isinstance(embeddings, KeyedTensor)
            # pyrefly: ignore[bad-argument-type]
            embeddings.record_stream(cur_stream)
            tensor = embeddings.values()
            detached_tensor = tensor.detach().requires_grad_()
            detached_tensor.retain_grad()
            embeddings._values = detached_tensor
            tensors.append(tensor)
            detached_tensors.append(detached_tensor)
            self._context.embedding_tensors.append(tensors)
            """
            KeyedTensor is returned by EmbeddingBagCollections and its variants
            KeyedTensor holds dense data from multiple features and .values()
            returns a single concatenated dense tensor. To ensure that
            context.embedding_tensors[i] has the same length as
            context.embedding_features[i], we pass in a list with a single item:
            a list containing all the embedding feature names.
            """
            self._context.embedding_features.append([list(embeddings.keys())])
            self._context.detached_embedding_tensors.append(detached_tensors)


class CPUEmbeddingPipelinedForward(EmbeddingPipelinedForward):
    """
    Pipeline used in CPU eval with 3-stage pipelining.

    Returns pre-copied GPU embeddings from ``ctx.gpu_embedding_outputs``,
    which are populated by Stage 2 (``_copy_to_gpu``) of ``EvalPipelineCPUSparse``.
    """

    # pyrefly: ignore
    def __call__(self, *input, **kwargs) -> Union[
        Awaitable[EmbeddingModuleRetType],
        Tuple[
            Awaitable[EmbeddingModuleRetType], Awaitable[Optional[KeyedJaggedTensor]]
        ],
    ]:
        ctx = self._context
        assert isinstance(ctx, CPUEmbeddingTrainPipelineContext)
        assert self._name in ctx.gpu_embedding_outputs, (
            f"GPU embeddings for {self._name} not available. "
            f"Ensure Stage 2 (copy_to_gpu) ran before dense_forward."
        )
        embeddings = ctx.gpu_embedding_outputs.pop(self._name)
        return LazyNoWait(embeddings)


class InSyncEmbeddingPipelinedForward(EmbeddingPipelinedForward):
    """
    This pipeline is used in TrainPipelineFusedSparseDist
    """

    def _wait_for_lookup_stream(self, cur_stream: torch.Stream) -> None:
        if not self._context.defer_pipeline_stream_fences:
            super()._wait_for_lookup_stream(cur_stream)
            return
        event = self._context.embedding_lookup_events.pop(self._name, None)
        if event is None:
            raise RuntimeError(
                f"Missing lookup completion event for pipelined module {self._name}"
            )
        cur_stream.wait_event(event)

    def detach_embeddings(
        self,
        embeddings: Union[Dict[str, JaggedTensor], KeyedTensor],
        cur_stream: torch.Stream,
    ) -> None:
        if not self._context.defer_pipeline_stream_fences:
            return
        if isinstance(embeddings, dict):
            for jagged_tensor in embeddings.values():
                # JaggedTensor's annotation is CUDA-specific, but the tensor
                # operation dispatches on the actual stream device.
                # pyrefly: ignore[bad-argument-type]
                jagged_tensor.record_stream(cur_stream)
        else:
            # pyrefly: ignore[bad-argument-type]
            embeddings.record_stream(cur_stream)


class InSyncPrefetchEmbeddingPipelinedForward(InSyncEmbeddingPipelinedForward):
    """Returns a hoisted lookup's pending awaitable without waiting on it.

    Deferring the wait until the embeddings reach a torch function preserves the
    graph break and real-tensor layout guards required by ``torch.compile``.
    """

    def __call__(self, *input, **kwargs) -> Union[
        LazyAwaitable[Multistreamable],
        Tuple[LazyAwaitable[KeyedTensor], LazyAwaitable[Optional[KeyedJaggedTensor]]],
    ]:
        if self._name not in self._context.embedding_a2a_requests:
            available_names = list(self._context.embedding_a2a_requests.keys())
            raise AssertionError(
                f"Invalid PipelinedForward usage, embedding lookup of {self._name} "
                f"is not available, probably consumed by others. "
                f"Each embedding module (EBC, EC, etc.) can only be invoked "
                f"once per forward pass when using pipelined training. "
                f"Available embedding_a2a names: {available_names}."
            )
        return self._context.embedding_a2a_requests.pop(self._name)


class PECPipelinedForward(InSyncEmbeddingPipelinedForward):
    """Shared in-sync pipelined forward for PEC and non-PEC modules.

    Both retrieve embeddings computed one stage ahead — nothing is computed
    inline. PEC modules (ShardedPECEmbeddingCollection) merge their precomputed
    OL/NOL partitions via merge_partitioned_embeddings; non-PEC modules use the
    inherited InSyncEmbeddingPipelinedForward path (embedding_a2a_requests, with
    a no-op detach so loss.backward flows through to the fused-TBE update).

    Used by TrainPipelinePEC.
    """

    # pyre-ignore[2,3]
    def __call__(self, *input, **kwargs):
        if not isinstance(self._module, ShardedPECEmbeddingCollection):
            return super().__call__(*input, **kwargs)

        ctx = self._context
        assert isinstance(ctx, PECTrainPipelineContext)
        name = self._name

        pec_ctx = cast(PECEmbeddingCollectionContext, ctx.module_contexts[name])

        # OL/NOL awaitables and forward contexts are consumed by this forward.
        ol_awaitables = ctx.pec_ol_awaitables.pop(name)
        nol_awaitables = ctx.pec_nol_awaitables.pop(name)
        forward_ctxs = ctx.pec_forward_ctxs.pop(name)

        return self._module.merge_partitioned_embeddings(
            pec_ctx,
            ol_awaitables,
            nol_awaitables,
            forward_ctxs,
        )


class PrefetchPipelinedForward(BaseForward[PrefetchTrainPipelineContext]):
    """
    This pipeline is used in PrefetchTrainPipelineSparseDist
    OR in TrainPipelineCustomizedOrderSparseDist, when prefetch is enabled but pipeline_embedding_lookup_fwd is disabled
    """

    def __init__(
        self,
        name: str,
        args: CallArgs,
        module: ShardedModule,
        context: PrefetchTrainPipelineContext,
        prefetch_stream: Optional[torch.Stream] = None,
    ) -> None:
        super().__init__(
            name=name,
            args=args,
            module=module,
            context=context,
            stream=prefetch_stream,
        )

    def __call__(self, *input, **kwargs) -> Awaitable:
        assert (
            self._name in self._context.module_input_post_prefetch
        ), "Invalid PrefetchPipelinedForward usage, please do not directly call model.forward()"
        data = self._context.module_input_post_prefetch.pop(self._name)
        ctx = self._context.module_contexts_post_prefetch.pop(self._name)

        # Make sure that both result of input_dist and context
        # are properly transferred to the current stream.
        if self._stream is not None:
            torch.get_device_module(self._device).current_stream().wait_stream(
                self._stream
            )
            cur_stream = torch.get_device_module(self._device).current_stream()

            assert isinstance(
                data, (torch.Tensor, Multistreamable)
            ), f"{type(data)} must implement Multistreamable interface"
            data.record_stream(cur_stream)

            ctx.record_stream(cur_stream)

        return self._module.compute_and_output_dist(ctx, data)


class PrefetchEmbeddingPipelinedForward(PrefetchPipelinedForward):
    """
    This pipeline is used in TrainPipelineCustomizedOrderSparseDist when
    prefetch is enabled and pipelined_sprase_lookup_fwd is enabled
    compute_and_output_dist for batch N is called at the end of step N - 1
    """

    def __init__(
        self,
        name: str,
        args: CallArgs,
        module: ShardedModule,
        context: PrefetchTrainPipelineContext,
        prefetch_stream: Optional[torch.Stream] = None,
    ) -> None:
        super().__init__(
            name=name,
            args=args,
            module=module,
            context=context,
            prefetch_stream=prefetch_stream,
        )
        self._compute_and_output_dist_awaitable: Optional[
            Awaitable[Multistreamable]
        ] = None

    def compute_and_output_dist(self) -> None:
        assert (
            self._name in self._context.module_input_post_prefetch
        ), "Invalid PrefetchEmbeddingPipelinedForward usage, please do not directly call model.forward()"
        data = self._context.module_input_post_prefetch.pop(self._name)
        ctx = self._context.module_contexts_post_prefetch.pop(self._name)

        # Make sure that both result of input_dist and context
        # are properly transferred to the current stream.
        if self._stream is not None:
            torch.get_device_module(self._device).current_stream().wait_stream(
                self._stream
            )
            cur_stream = torch.get_device_module(self._device).current_stream()

            assert isinstance(
                data, (torch.Tensor, Multistreamable)
            ), f"{type(data)} must implement Multistreamable interface"
            data.record_stream(cur_stream)

            ctx.record_stream(cur_stream)

        self._compute_and_output_dist_awaitable = self._module.compute_and_output_dist(
            ctx, data
        )

    def __call__(self, *input, **kwargs) -> Awaitable:
        awaitable = self._compute_and_output_dist_awaitable
        if not awaitable:
            raise Exception(
                "compute_and_output_dist must be called before __call__",
            )
        # Keeping it would keep its embeddings alive until the next batch.
        self._compute_and_output_dist_awaitable = None
        return awaitable


class KJTAllToAllForward:
    def __init__(
        self, pg: dist.ProcessGroup, splits: List[int], stagger: int = 1
    ) -> None:
        self._pg = pg
        self._splits = splits
        self._stagger = stagger
        self._splits_cumsum: List[int] = [0] + list(itertools.accumulate(splits))

    def __call__(self, input: KeyedJaggedTensor) -> KJTSplitsAllToAllMeta:
        with torch.no_grad():
            assert len(input.keys()) == sum(self._splits)
            rank = dist.get_rank(self._pg)
            local_keys = input.keys()[
                self._splits_cumsum[rank] : self._splits_cumsum[rank + 1]
            ]
            device = input.values().device
            input_split_tensors = _get_kjt_input_split_tensors(input, self._splits)
            input_splits = (
                input.dist_splits(self._splits) if input_split_tensors is None else []
            )
            splits_tensors = (
                [_list_to_device(splits, device) for splits in input_splits]
                if input_split_tensors is None
                else list(input_split_tensors)
            )
            if not input.variable_stride_per_key():
                input_stride = input.stride()
                splits_tensors.append(
                    _list_to_device([input_stride] * self._pg.size(), device)
                )
                # Log corrupted input stride before it enters the
                # AllToAll pipeline.
                _check_int_overflow(
                    "KJTAllToAllForward",
                    [input_stride],
                    "input stride (BEFORE AllToAll)",
                    rank=rank,
                    world_size=self._pg.size(),
                    local_keys=local_keys,
                    splits=self._splits,
                )

            # Log all input split tensors being sent into AllToAll.
            # If these are already corrupted, the bug is upstream.
            for idx, splits in enumerate(input_splits):
                _check_int_overflow(
                    "KJTAllToAllForward",
                    splits,
                    f"input_splits[{idx}] (BEFORE AllToAll)",
                    rank=rank,
                    world_size=self._pg.size(),
                    local_keys=local_keys,
                )

            meta = KJTSplitsAllToAllMeta(
                pg=self._pg,
                _input=input,
                splits=self._splits,
                splits_tensors=splits_tensors,
                input_splits=input_splits,
                input_tensors=input.dist_tensors(),
                labels=input.dist_labels(),
                keys=local_keys,
                device=device,
                stagger=self._stagger,
            )
            # Set only on the device path: a torch package from before this field
            # resolves the fallback above, so it never takes that path, and its
            # `KJTSplitsAllToAllMeta` would reject the field as a keyword.
            if input_split_tensors is not None:
                meta.input_splits_are_tensors = True
            return meta
