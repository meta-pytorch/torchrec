#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
import contextlib
import copy
import dataclasses
import inspect
import logging
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from threading import Event, Thread
from typing import (
    Any,
    Callable,
    cast,
    Deque,
    Dict,
    Generator,
    Generic,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Type,
    TypeGuard,
    TypeVar,
    Union,
)

import torch
from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
from torch.nn.parallel import DistributedDataParallel
from torch.optim.optimizer import (
    _global_optimizer_post_hooks,
    _global_optimizer_pre_hooks,
)
from torch.profiler import record_function
from torch.utils._pytree import tree_flatten
from torchrec.distributed.attributed_logging import attributed_logger
from torchrec.distributed.dist_data import KJTAllToAll, KJTAllToAllTensorsAwaitable
from torchrec.distributed.embedding import EmbeddingCollectionContext
from torchrec.distributed.embedding_sharding import (
    FusedKJTListSplitsAwaitable,
    KJTListAwaitable,
    KJTListSplitsAwaitable,
    KJTSplitsAllToAllMeta,
)
from torchrec.distributed.embedding_types import KJTList
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionContext

try:
    from torchrec.distributed.logging_handlers import (
        log_clear_input_dist_tensors,
        log_free_features_storage_early,
        log_pipeline_module_info,
    )
except Exception:
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.utils.import_failure.logging_handlers"
    )

    def log_clear_input_dist_tensors(*args: Any, **kwargs: Any) -> None:
        pass

    def log_free_features_storage_early(*args: Any, **kwargs: Any) -> None:
        pass

    def log_pipeline_module_info(*args: Any, **kwargs: Any) -> None:
        pass


try:
    from torchrec.distributed.logger import one_time_rank0_logger
except Exception:
    # Safety measure against torch package issues: old packages may not have
    # one_time_rank0_logger in their archived torchrec.distributed.logger
    torch._C._log_api_usage_once(
        "torchrec.distributed.train_pipeline.utils.import_failure.logger"
    )

    one_time_rank0_logger = logging.getLogger(__name__)
from torchrec.distributed.composable.table_batched_embedding_slice import (
    TableBatchedEmbeddingSlice,
)
from torchrec.distributed.model_parallel import (
    DistributedModelParallel,
    get_module,
    ShardedModule,
)
from torchrec.distributed.train_pipeline.batch_attribution import (
    unwrap_attributed_batch,
)
from torchrec.distributed.train_pipeline.pipeline_context import (
    EmbeddingTrainPipelineContext,
    In,
    Out,  # noqa
    PrefetchEmbeddingTrainPipelineContext,
    PrefetchTrainPipelineContext,
    TrainPipelineContext,
    TrainPipelineContextLite,
)
from torchrec.distributed.train_pipeline.postproc import PipelinedPostproc
from torchrec.distributed.train_pipeline.runtime_forwards import (
    BaseForward,
    CPUEmbeddingPipelinedForward,
    EmbeddingPipelinedForward,
    InSyncEmbeddingPipelinedForward,
    InSyncPrefetchEmbeddingPipelinedForward,
    KJTAllToAllForward,
    PipelinedForward,
    PrefetchPipelinedForward,
    TForwardContext,
)
from torchrec.distributed.train_pipeline.tracing import (
    _get_leaf_module_names,
    NodeArgsHelper,
    Tracer,
)
from torchrec.distributed.train_pipeline.types import (  # noqa
    CallArgs,
    PipeliningDiagnostic,
    PipeliningDiagnosticReason,
)
from torchrec.distributed.types import Awaitable
from torchrec.optim.fused import FusedOptimizer
from torchrec.optim.keyed import (
    CombinedOptimizer,
    KeyedOptimizer,
    KeyedOptimizerWrapper,
    OptimizerWrapper,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.streamable import Multistreamable, Pipelineable

logger: logging.Logger = logging.getLogger(__name__)


def is_deferred_dp_supported(
    context: Multistreamable,
) -> TypeGuard[Union[EmbeddingCollectionContext, EmbeddingBagCollectionContext]]:
    """Returns whether the module context supports deferred DP lookup."""
    return isinstance(
        context,
        (EmbeddingCollectionContext, EmbeddingBagCollectionContext),
    )


# Unbound: FSDPModule is a mixin that is not an nn.Module subclass.
_ModuleT = TypeVar("_ModuleT")


# Keep this implementation self-contained: model re-packaging can combine current
# train-pipeline code with an archived model_parallel module that lacks this symbol.
def _find_modules_of_type(
    module: torch.nn.Module, module_type: Type[_ModuleT]
) -> List[_ModuleT]:
    """
    Returns every ``module_type`` instance in a module tree, including hidden
    lookups.
    """
    found: List[_ModuleT] = []
    seen: Set[int] = set()

    def collect(candidate: torch.nn.Module) -> None:
        if isinstance(candidate, module_type) and id(candidate) not in seen:
            seen.add(id(candidate))
            found.append(candidate)

    for submodule in get_module(module).modules():
        collect(submodule)
        # Sharded embedding modules keep per-sharding lookups in a plain list,
        # so those DDP wrappers are not visible to nn.Module.modules().
        # pyrefly: ignore [not-iterable]
        for lookup in getattr(submodule, "_lookups", ()):
            collect(lookup)

    return found


def find_ddp_modules(module: torch.nn.Module) -> List[DistributedDataParallel]:
    """Returns all DDP instances in a module tree, including hidden lookups."""
    return _find_modules_of_type(module, DistributedDataParallel)


def _find_fsdp1_modules(module: torch.nn.Module) -> List[FullyShardedDataParallel]:
    """Returns all FSDP1 instances in a module tree, including hidden lookups."""
    return _find_modules_of_type(module, FullyShardedDataParallel)


def _fsdp1_subtree_param_ids(
    fsdp_modules: Iterable[FullyShardedDataParallel],
) -> Set[int]:
    """
    Returns the ids of every param in the subtrees of ``fsdp_modules``, nested
    FSDP units' included. Unlike ``_ddp_managed_param_ids``, it also counts params
    FSDP ignores, which is safe only because the async optimizer step waits for
    the main stream whenever FSDP1 is present.
    """
    return {
        id(param)
        for fsdp in fsdp_modules
        for param in fsdp.parameters()
        if param.requires_grad
    }


def _find_fsdp2_roots(module: torch.nn.Module) -> List[FSDPModule]:
    """
    Returns the FSDP2 modules in a module tree that are not inside another one:
    the roots after FSDP2's lazy init, which finalize their nested units.
    """
    fsdp_modules = _find_modules_of_type(module, FSDPModule)
    nested = {
        id(nested_module)
        for fsdp in fsdp_modules
        for nested_module in cast(torch.nn.Module, fsdp).modules()
        if nested_module is not fsdp
    }
    return [fsdp for fsdp in fsdp_modules if id(fsdp) not in nested]


def _fsdp2_managed_param_ids(roots: Iterable[FSDPModule]) -> Set[int]:
    """
    Returns the ids of the sharded params that FSDP2 reduces in ``roots`` and
    their nested units, leaving out the params FSDP2 ignores.
    """
    return {
        id(fsdp_param.sharded_param)
        for root in roots
        for module in cast(torch.nn.Module, root).modules()
        if isinstance(module, FSDPModule)
        for group in module._get_fsdp_state()._fsdp_param_groups
        for fsdp_param in group.fsdp_params
    }


def _fsdp2_can_finalize_async(roots: List[FSDPModule]) -> bool:
    """
    Whether ``roots`` can finalize backward asynchronously: this PyTorch's FSDP2
    has manual backward finalization with ``finalize_backward(async_op=True)``
    (which landed after ``set_manual_backward_finalization``), and no two roots
    share a communication context (``share_comm_ctx``), with which asynchronous
    finalization raises.
    """
    if not hasattr(FSDPModule, "set_manual_backward_finalization"):
        return False
    if "async_op" not in inspect.signature(FSDPModule.finalize_backward).parameters:
        return False
    comm_contexts = {id(root._get_fsdp_state()._comm_ctx) for root in roots}
    return len(comm_contexts) == len(roots)


def _fsdp2_syncs_gradients(roots: Iterable[FSDPModule]) -> bool:
    """
    Whether every FSDP2 unit under ``roots`` reduces its gradients, which
    ``set_requires_gradient_sync(False)`` turns off.
    """
    return all(
        group.reduce_grads
        for root in roots
        for state in root._get_fsdp_state()._state_ctx.all_states
        for group in state._fsdp_param_groups
    )


def _ddp_managed_param_ids(ddp_modules: Iterable[DistributedDataParallel]) -> Set[int]:
    """
    Returns the ids of the params whose gradients ``ddp_modules`` all-reduce:
    each DDP's ``_module_parameters`` (which leave out ``parameters_to_ignore``,
    including ``delay_all_reduce_named_params``) that require grad.
    """
    return {
        id(param)
        for ddp in ddp_modules
        for param in ddp._module_parameters
        if param.requires_grad
    }


def _walk_optimizers(
    optimizer: torch.optim.Optimizer, prefix: str = ""
) -> Iterator[Tuple[str, torch.optim.Optimizer]]:
    """
    Yields ``(prefix, optimizer)`` for ``optimizer`` and every optimizer its
    ``step()`` steps: ``CombinedOptimizer`` children, prefixed with their key,
    and the optimizer inside an ``OptimizerWrapper`` or ``KeyedOptimizerWrapper``.
    """
    yield prefix, optimizer
    if isinstance(optimizer, CombinedOptimizer):
        for key, child in optimizer.optimizers:
            yield from _walk_optimizers(child, f"{prefix}{key}." if key else prefix)
    elif isinstance(optimizer, (OptimizerWrapper, KeyedOptimizerWrapper)):
        yield from _walk_optimizers(optimizer._optimizer, prefix)


def _params_stepped_from_grads(
    optimizer: torch.optim.Optimizer,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yields ``(name, param)`` for every param of a non-fused optimizer in ``optimizer``."""
    # A KeyedOptimizerWrapper names the params of the optimizer it wraps.
    named_by_wrapper: Set[int] = set()
    for prefix, opt in _walk_optimizers(optimizer):
        if id(opt) in named_by_wrapper or isinstance(
            opt, (FusedOptimizer, CombinedOptimizer, OptimizerWrapper)
        ):
            continue
        if isinstance(opt, KeyedOptimizerWrapper):
            named_by_wrapper.add(id(opt._optimizer))
        # A KeyedOptimizer's params only name what step() updates: they can also
        # hold params it never steps, such as WarmupOptimizer's placeholder.
        names = (
            {id(param): name for name, param in opt.params.items()}
            if isinstance(opt, KeyedOptimizer)
            else {}
        )
        for i, group in enumerate(opt.param_groups):
            for j, param in enumerate(group["params"]):
                yield prefix + names.get(id(param), f"param_groups[{i}][{j}]"), param


def _has_step_hooks(optimizer: torch.optim.Optimizer) -> bool:
    """
    Whether a step hook runs in ``optimizer.step()``: a global one (from
    ``torch.optim.optimizer.register_optimizer_step_pre_hook`` or
    ``register_optimizer_step_post_hook``), or one on ``optimizer`` or any
    optimizer its ``step()`` steps. ``OptimizerWrapper`` never creates the hook
    dicts, so it has none of its own.
    """
    if _global_optimizer_pre_hooks or _global_optimizer_post_hooks:
        return True
    return any(
        getattr(opt, "_optimizer_step_pre_hooks", None)
        or getattr(opt, "_optimizer_step_post_hooks", None)
        for _, opt in _walk_optimizers(optimizer)
    )


def _async_optimizer_unsupported_reason(
    optimizer: object, reduced_param_ids: Set[int]
) -> Optional[str]:
    """
    Returns why ``optimizer`` can't step on the async optimizer's side stream,
    or ``None`` if it can.

    ``reduced_param_ids`` holds the params whose gradients the side stream waits
    for: those DDP or FSDP2 reduces (through their manual backward finalization)
    and those of FSDP1 modules (the side stream then waits for the main stream).
    Every param stepped from a gradient must be in it. ``FusedOptimizer``
    children are skipped: their update already ran in backward, and their
    ``step()`` only sets a CPU learning rate.
    ``CombinedOptimizer`` children and the optimizer inside an ``OptimizerWrapper``
    are checked recursively. Step hooks, global or on any optimizer in the tree,
    are refused, since they may touch tensors the side stream does not wait for. An optimizer
    with only fused children is supported: its side-stream step does no device work.
    Any optimizer in the tree can also refuse through its own
    ``async_optimizer_unsupported_reason()`` method, which returns a reason or
    ``None``.
    """
    if not isinstance(optimizer, torch.optim.Optimizer):
        return f"{type(optimizer).__name__} is not a torch.optim.Optimizer"
    if _has_step_hooks(optimizer):
        return (
            "the optimizer has step hooks (global ones, or on the optimizer or an "
            "optimizer it steps), which may touch tensors the side stream does not "
            "wait for"
        )
    for _, opt in _walk_optimizers(optimizer):
        check = getattr(opt, "async_optimizer_unsupported_reason", None)
        if callable(check) and (reason := check()) is not None:
            return str(reason)
    for name, param in _params_stepped_from_grads(optimizer):
        if not param.requires_grad:
            continue
        # A per-table view of a batched embedding weight gets its .grad from that
        # weight, which is what DDP reduces.
        grad_source = (
            param._original_tensor
            if isinstance(param, TableBatchedEmbeddingSlice)
            else param
        )
        if id(grad_source) not in reduced_param_ids:
            return (
                f"{name} is not reduced by a DDP or FSDP, so the side stream would "
                "not wait for its gradient"
            )
    return None


def _batch_tensor_size(batch: Any) -> int:
    """Compute total tensor storage size in bytes for a batch."""
    if isinstance(batch, torch.Tensor):
        return batch.element_size() * batch.numel()
    leaves, _ = tree_flatten(batch)
    if len(leaves) == 1 and leaves[0] is batch:
        # pytree didn't decompose it — try dataclass fields
        if dataclasses.is_dataclass(batch) and not isinstance(batch, type):
            return sum(
                _batch_tensor_size(getattr(batch, f.name))
                for f in dataclasses.fields(batch)
            )
        return 0
    return sum(_batch_tensor_size(leaf) for leaf in leaves)


@attributed_logger("copy_to_device", owner_kwarg="context")
def _to_device(
    batch: In,
    device: torch.device,
    non_blocking: bool,
    data_copy_stream: Optional[torch.Stream] = None,
    *,
    # Used only for batch attribution; it does not affect the copy.
    context: TrainPipelineContextLite | TrainPipelineContext | None = None,
) -> In:
    assert isinstance(
        batch, (torch.Tensor, Pipelineable)
    ), f"{type(batch)} must implement Pipelineable interface"
    if data_copy_stream is not None:
        return cast(
            In,
            batch.to(
                device=device,
                non_blocking=non_blocking,
                # pyrefly: ignore[unexpected-keyword]
                data_copy_stream=data_copy_stream,
            ),
        )
    else:
        return cast(
            In,
            batch.to(
                device=device,
                non_blocking=non_blocking,
            ),
        )


@attributed_logger("wait_for_batch", owner_kwarg="context")
def _wait_for_batch(
    batch: In,
    stream: Optional[torch.Stream],
    record_stream: bool = True,
    *,
    context: TrainPipelineContextLite | TrainPipelineContext | None = None,
) -> None:
    """
    As mentioned in
    https://pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html, PyTorch
    uses the "caching allocator" for memory allocation for tensors. When a tensor is
    freed, its memory is likely to be reused by newly constructed tenosrs. By default,
    this allocator traces whether a tensor is still in use by only the CUDA stream where
    it was created. When a tensor is used by additional CUDA streams, we need to call
    `record_stream` to tell the allocator about these streams. Otherwise, the allocator
    might free the underlying memory of the tensor once it is no longer used by the
    creator stream. This is a notable programming trick when we write programs using
    multiple CUDA streams.
    """
    if stream is None:
        return

    # batch is loaded/processed in the given stream, but will be used in the current
    device = stream.device
    curr_stream = torch.get_device_module(device).current_stream()

    # current stream needs to wait for the given stream to complete
    curr_stream.wait_stream(stream)

    # record_stream is needed when the batch is created (allocated) in the given stream
    # but used by another stream (e.g., the current stream), however, when the batch is
    # created in the current stream (in-place copy), we don't need to call
    if record_stream:
        assert isinstance(
            batch, (torch.Tensor, Multistreamable)
        ), f"{type(batch)} must implement Multistreamable interface"
        batch.record_stream(curr_stream)


def _wait_for_events(
    batch: In,
    context: TrainPipelineContext,
    stream: Optional[torch.Stream],
) -> None:
    """
    Wait for any outstanding events for a given context
    """

    for event in context.events:
        event.wait()
    context.events.clear()
    if stream:
        assert isinstance(
            batch, (torch.Tensor, Multistreamable)
        ), f"{type(batch)} must implement Multistreamable interface"
        batch.record_stream(stream)


def _clear_releasable_inputs(context: TrainPipelineContext) -> None:
    """Clear deferred KJT feature storage from a context's module contexts.

    Called after all pipelined modules' input_dist calls are complete, so it's
    safe to free the original batch KJT tensor storage. Each module has already
    permuted and extracted its features into independent tensors.
    """
    # module contexts for the current batch are in module_contexts_next_batch or module_contexts.
    contexts_dict = (
        context.module_contexts_next_batch
        if context.version == 0
        else context.module_contexts
    )
    size = 0
    for module_ctx in contexts_dict.values():
        early_released: list[KeyedJaggedTensor] = getattr(
            module_ctx, "early_releasable_inputs", []
        )
        for kjt in early_released:
            size += kjt.clear_storage()
        early_released.clear()
    if size > 0:
        log_free_features_storage_early(size)


def _clear_input_dist_tensors(context: TrainPipelineContext) -> None:
    """Free input tensor storage for all in-flight KJT AllToAll operations.

    Iterates over input_dist_tensors_requests and calls clear_inputs() on each
    KJTAllToAllTensorsAwaitable. This waits for the AllToAll collectives to
    complete and frees the input tensor storage early, before _wait_impl() is
    called during the model forward pass.
    """
    size = 0
    for request in context.input_dist_tensors_requests.values():
        if isinstance(request, KJTListAwaitable):
            for awaitable in request.awaitables:
                if isinstance(awaitable, KJTAllToAllTensorsAwaitable):
                    size += awaitable.clear_inputs()
    if size > 0:
        log_clear_input_dist_tensors(size)


def _start_data_dist(
    pipelined_modules: List[ShardedModule],
    batch: Pipelineable,
    context: TrainPipelineContext,
) -> None:
    _prep_input_dist(pipelined_modules, batch, context)
    _fuse_input_dist_splits(context)


@attributed_logger("input_dist_start", owner_kwarg="context")
def _prep_input_dist(
    pipelined_modules: List[ShardedModule],
    batch: Pipelineable,
    context: TrainPipelineContext,
) -> None:
    """
    Runs every step of `_start_data_dist` before the splits all-to-all: each pipelined
    module's input_dist builds its splits request; `_fuse_input_dist_splits`
    then issues the splits all-to-all.
    """
    if context.version == 0:
        context.input_dist_splits_requests.clear()
        context.module_contexts_next_batch.clear()
        context.fused_splits_awaitables.clear()

    for module in pipelined_modules:
        forward = module.forward
        assert isinstance(
            forward,
            (
                PipelinedForward,
                PrefetchPipelinedForward,
                EmbeddingPipelinedForward,
                InSyncEmbeddingPipelinedForward,
                CPUEmbeddingPipelinedForward,
            ),
        )

        # Retrieve argument for the input_dist of EBC
        # is_getitem True means this argument could be retrieved by a list
        # False means this argument is getting while getattr
        # and this info was done in the _rewrite_model by tracing the
        # entire model to get the arg_info_list
        args, kwargs = forward.args.build_args_kwargs(batch)
        args, kwargs = module.preprocess_input(args, kwargs)

        # Start input distribution.
        module_ctx = module.create_context()
        if context.version == 0:
            context.module_contexts_next_batch[forward.name] = module_ctx
        else:
            context.module_contexts[forward.name] = module_ctx
        context.input_dist_splits_requests[forward.name] = module.input_dist(
            module_ctx, *args, **kwargs
        )

    # All pipelined modules' input_dist calls are complete. Safe to clear deferred
    # KJT feature storage now — each sharded module has already permuted and extracted
    # its features, so the original input batch KJT storage can be cleared to free up HBM.
    _clear_releasable_inputs(context)


@attributed_logger("input_dist_wait", owner_kwarg="context")
def _wait_data_dist(*, context: TrainPipelineContext) -> None:
    for names, awaitable in context.fused_splits_awaitables:
        for name, request in zip(names, awaitable.wait()):
            context.input_dist_tensors_requests[name] = request


def _start_embedding_lookup_legacy(
    module: ShardedModule,
    context: EmbeddingTrainPipelineContext,
    source_stream: Optional[torch.Stream],
    target_stream: Optional[torch.Stream],
    stream_context: Callable[..., AbstractContextManager[Any, Any]],
) -> None:
    """Records the KJT and module context on target_stream only.

    Retained so `killswitch_emb_lookup_stream_sync` can fall back to it. Races
    when the embedding lookup runs on a stream other than source_stream: nothing
    orders the lookup after the stream producing its input, and the stream that
    actually consumes the KJT is never registered with the caching allocator.
    """
    # pyrefly: ignore[missing-attribute]
    module_context = context.module_contexts[module.forward.name]
    with stream_context(source_stream):
        # pyrefly: ignore[missing-attribute]
        kjt = context.input_dist_tensors_requests[module.forward.name].wait()

    if target_stream is not None:
        kjt.record_stream(target_stream)
        module_context.record_stream(target_stream)
    output_dist_out = module.compute_and_output_dist(module_context, kjt)
    # pyrefly: ignore[missing-attribute]
    context.embedding_a2a_requests[module.forward.name] = output_dist_out


def _start_embedding_lookup_stream_synced(
    module: ShardedModule,
    context: EmbeddingTrainPipelineContext,
    source_stream: Optional[torch.Stream],
    target_stream: Optional[torch.Stream],
    stream_context: Callable[..., AbstractContextManager[Any, Any]],
) -> None:
    """Orders the embedding lookup against the stream producing its input.

    The lookup runs on whatever stream the caller made current, which need not be
    source_stream or target_stream. When it differs from source_stream, CUDA
    orders nothing between them, so this records an event on source_stream and
    has the consumer wait on it, and registers the KJT and module context with
    every stream that consumes them.
    """
    # pyrefly: ignore[missing-attribute]
    name = module.forward.name
    module_context = context.module_contexts[name]

    # The caller may have made a third stream current for the lookup itself, so
    # this is not necessarily source_stream or target_stream.
    current_stream = None
    device_stream = source_stream or target_stream
    if device_stream:
        current_stream = torch.get_device_module(device_stream.device).current_stream()

    # Waiting here keeps the collective-completion wait and the recat kernels off
    # the consumer stream, and their output in the data-dist allocator pool.
    with stream_context(source_stream):
        kjt = context.input_dist_tensors_requests[name].wait()
        source_event = (
            source_stream.record_event()
            if source_stream is not None and source_stream != current_stream
            else None
        )

    # Without this edge the lookup could read input-dist output on a stream that
    # never waited for the stream producing it.
    if current_stream is not None and source_event is not None:
        current_stream.wait_event(source_event)

    consumer_streams = {s for s in (current_stream, target_stream) if s is not None}
    # source_stream allocated them, and record_stream no-ops on a block's own
    # allocating stream. discard() rather than `!= source_stream`: torch.Stream
    # richcompare returns False for every op against None, so `!=` would drop
    # every stream whenever source_stream is None.
    consumer_streams.discard(source_stream)
    for stream in consumer_streams:
        kjt.record_stream(stream)
        module_context.record_stream(stream)

    context.embedding_a2a_requests[name] = module.compute_and_output_dist(
        module_context, kjt
    )


def _start_embedding_lookup(
    module: ShardedModule,
    context: EmbeddingTrainPipelineContext,
    source_stream: Optional[torch.Stream],
    target_stream: Optional[torch.Stream],
    stream_context: Callable[..., AbstractContextManager[Any, Any]],
) -> None:
    if torch._utils_internal.justknobs_check(
        "pytorch/torchrec:killswitch_emb_lookup_stream_sync",
    ):
        _start_embedding_lookup_stream_synced(
            module, context, source_stream, target_stream, stream_context
        )
    else:
        _start_embedding_lookup_legacy(
            module, context, source_stream, target_stream, stream_context
        )


def start_embedding_lookup_post_prefetch(
    module: ShardedModule,
    context: PrefetchEmbeddingTrainPipelineContext,
) -> None:
    """Runs compute_and_output_dist on the main stream using prefetched input.

    Unlike `_start_embedding_lookup`, the input KJT comes from the prefetch stage's
    handoff dicts rather than from a pending input-dist awaitable, so there is no
    input-dist wait to order against the data-dist stream here. The prefetch stage
    already popped both entries off `module_contexts`.

    Args:
        module: A pipelined sharded module.
        context: Context whose post-prefetch dicts hold this module's input.
    """
    # pyrefly: ignore[missing-attribute]
    name = module.forward.name
    data = context.module_input_post_prefetch.pop(name)
    module_context = context.module_contexts_post_prefetch.pop(name)

    context.embedding_a2a_requests[name] = module.compute_and_output_dist(
        module_context, data
    )


@attributed_logger("input_dist_splits", owner_kwarg="context")
def _fuse_input_dist_splits(context: TrainPipelineContext) -> None:
    names_per_pg = defaultdict(list)
    for name, request in context.input_dist_splits_requests.items():
        pg = None
        if isinstance(request, KJTListSplitsAwaitable):
            for awaitable in request.awaitables:
                if isinstance(awaitable, KJTSplitsAllToAllMeta):
                    pg = awaitable.pg
                    break
        names_per_pg[pg].append(name)

    for pg, names in names_per_pg.items():
        context.fused_splits_awaitables.append(
            (
                names,
                FusedKJTListSplitsAwaitable(
                    # pyrefly: ignore[bad-argument-type]
                    requests=[
                        context.input_dist_splits_requests[name] for name in names
                    ],
                    contexts=[
                        (
                            context.module_contexts_next_batch[name]
                            if context.version == 0
                            else context.module_contexts[name]
                        )
                        for name in names
                    ],
                    pg=pg,
                ),
            )
        )


def _jit_modules(module: torch.nn.Module, path: str, optional: bool = True) -> bool:
    sharded_children = set()
    for name, child in module.named_children():
        curr_path = path + name
        if isinstance(child, ShardedModule):
            sharded_children.add(name)
        else:
            child_sharded = _jit_modules(child, curr_path + ".", optional)
            if child_sharded:
                sharded_children.add(name)

    if len(sharded_children) > 0:
        for name, child in module.named_children():
            if name not in sharded_children:
                try:
                    jit_child = torch.jit.script(child)
                    setattr(module, name, jit_child)
                    logger.info(f"jit.script applied to {path + name}.")
                except Exception as error:
                    if not optional:
                        raise
                    else:
                        logger.info(
                            f"Warning: failed to jit.script {path + name}: {error}."
                        )

    return len(sharded_children) > 0


def _pipeline_detach_model(
    model: torch.nn.Module,
    pipelined_modules: List[ShardedModule],
    original_forwards: List[Callable[..., Any]],
    original_kjt_dist_forwards: List[
        Callable[[KeyedJaggedTensor], Awaitable[KJTAllToAllTensorsAwaitable]]
    ],
    pipelined_postprocs: List[PipelinedPostproc],
) -> None:
    # Replace pipelined module forward and input dist forward with original forward
    kjt_dists = []
    for mod, original_fwd in zip(pipelined_modules, original_forwards):
        mod.forward = original_fwd

        for _, child_module in mod.named_modules():
            if not hasattr(child_module, "_input_dists"):
                continue
            # pyrefly: ignore
            for input_dist in child_module._input_dists:
                if hasattr(input_dist, "_dist"):
                    kjt_dists.append(input_dist._dist)
    assert len(kjt_dists) == len(
        original_kjt_dist_forwards
    ), f"Number of KJT dists ({len(kjt_dists)}) does not match number of kjt dist forwards provided ({len(original_kjt_dist_forwards)})"

    for kjt_dist, original_kjt_dist_fwd in zip(
        kjt_dists,
        original_kjt_dist_forwards,
    ):
        kjt_dist.forward = original_kjt_dist_fwd

    # Get underlying nn.Module
    if isinstance(model, DistributedModelParallel):
        model = model.module

    # Replace pipelined postproc modules with original postproc modules.
    # Use a path-aware restore so that postprocs registered at a NESTED fqn
    # (e.g. "hstu._hstu_preprocessor") are reinstalled at their real nested
    # location instead of creating an orphan flat-key entry that no-ops.
    for postproc_mod in pipelined_postprocs:
        parent_fqn, _, leaf = postproc_mod.fqn.rpartition(".")
        parent = model.get_submodule(parent_fqn) if parent_fqn else model
        setattr(parent, leaf, postproc_mod.postproc_module)


def _rewrite_model(  # noqa C901
    model: torch.nn.Module,
    context: TForwardContext,
    dist_stream: Optional[torch.Stream],
    batch: Optional[In] = None,
    apply_jit: bool = False,
    pipelined_forward: Type[BaseForward[TrainPipelineContext]] = PipelinedForward,
    pipeline_postproc: bool = False,
    default_stream: Optional[torch.Stream] = None,
) -> Tuple[
    List[ShardedModule],
    torch.nn.Module,
    List[Callable[..., Any]],
    List[PipelinedPostproc],
    List[str],
]:
    """
    This is a very important util function used by TorchRec's sparse-dist (and others) train pipeline.

    The high-level idea of the sparse-dist train pipeline is to extract the forward calls of the sharded
    modules (e.g., ShardedEBC, ShardedEC, etc.) from the model's forward call, so that the sparse-dist
    pipeline can apply some optimization technique like overlapping the comms (i.e., input_dist) with
    compute (e.g., dense-forward, emb-lookup, etc.). And this "extraction of sharded forward" is done by
    this `_rewrite_model` util function.

    currently the `_rewrite_model` function uses fx tracer to capture the graph of the sharded model,
    and find the "call_module" nodes for sharded modules.

    theoretically the ShardedModule takes a KJT as the only input (EBC, EC, etc.), it calls `_get_node_args`
    to
    """
    input_model = model
    # Get underlying sharded model (nn.Module) from DistributedModelParallel
    #   which will not be wrapped in DDP, FSDP, DMP, or any other parallelism wrappers.
    if isinstance(model, DistributedModelParallel):
        model = model.module

    # Collect a list of sharded modules.
    sharded_modules: Dict[str, ShardedModule] = {}  # fqn -> ShardedModule
    for name, m in model.named_modules():
        if isinstance(m, ShardedModule):
            sharded_modules[name] = m

    ## Trace a model. for more: https://pytorch.org/docs/stable/fx.html
    concrete_args = {}
    """
    concrete_args allows you to partially specialize your function, whether it’s to remove
    control flow or data structures.
    """

    # special handling of placeholder, adding meta/label to the PH node
    if batch:
        if hasattr(batch, "to_proxy"):
            # for some special models, it requires using "input" as the key for input
            # pyrefly: ignore[missing-attribute]
            concrete_args["inputs"] = copy.copy(batch).to_proxy()
        elif hasattr(batch, "to_proxy_tuple"):
            # when the model is pre-fx traced or dynamo exported, the inputs are already flattened,
            # and therefore we use tuple as concrete args that fx.trace will automatically match
            # with the argument names. We pass in the model for the caller side to customize the batch
            concrete_args = batch.to_proxy_tuple(model)

    tracer = Tracer(leaf_modules=_get_leaf_module_names(model))

    # When a compiled (torch.compile) module contains ShardedModules, the FX
    # tracer will trace into it (non-leaf), which triggers dynamo's eval-frame
    # hook. If error_on_nested_fx_trace is True, dynamo rejects the nested FX
    # trace and raises an error.  Temporarily patch the config to False so the
    # FX tracer can operate on compiled models regardless of the global setting.
    if torch._utils_internal.justknobs_check(
        "pytorch/torchrec:killswitch_rewrite_model_patch_nested_fx_trace",
    ):
        with torch._dynamo.config.patch(error_on_nested_fx_trace=False):
            graph = tracer.trace(model, concrete_args=concrete_args)
    else:
        graph = tracer.trace(model, concrete_args=concrete_args)

    # Select sharded modules, which are top-level in the forward call graph,
    # i.e. don't have input transformations, i.e. rely only on 'builtins.getattr'.
    pipelined_forwards = []
    original_forwards = []
    pipelined_sharded_modules = []

    non_pipelined_sharded_modules = []
    non_pipelined_reasons: Dict[str, List[PipeliningDiagnostic]] = {}

    args_helper = NodeArgsHelper(
        model, context, pipeline_postproc, default_stream, dist_stream
    )

    logger.info(
        f"pipeline_postproc is {'enabled' if pipeline_postproc else 'disabled'}"
    )
    for node in graph.nodes:
        # only work on the call_module node which is also a sharded module
        if node.op != "call_module" or node.target not in sharded_modules:
            continue

        total_num_args = len(node.args) + len(node.kwargs)
        # only work on node with input(s), we don't expect zero input count for sharded module
        if total_num_args == 0:
            logger.warning(f"Module '{node.target}' is a ShardedModule with zero input")
            continue

        diagnostics: List[PipeliningDiagnostic] = []
        # List[ArgInfo]: for rebuilding the input arguments, while the num verifies if missing any
        arg_info_list, num_found = args_helper.get_node_args(
            node, diagnostics=diagnostics
        )

        if num_found == total_num_args:
            logger.info(f"Module '{node.target}' will be pipelined")
            child = sharded_modules[node.target]
            original_forwards.append(child.forward)
            # Set pipelining flag on the child module
            child.is_pipelined = True
            # pyrefly: ignore[bad-assignment]
            child.forward = pipelined_forward(
                node.target,
                arg_info_list,
                child,
                context,
                dist_stream,
            )
            pipelined_forwards.append(child)
            pipelined_sharded_modules.append(node.target)
        else:
            logger.warning(
                f"Module '{node.target}' will NOT be pipelined, due to input modifications"
            )
            one_time_rank0_logger.warning(
                f"Module '{node.target}' will NOT be pipelined, due to input modifications"
            )
            non_pipelined_sharded_modules.append(node.target)
            non_pipelined_reasons[str(node.target)] = list(
                dict.fromkeys(diagnostics)
            ) or [PipeliningDiagnostic(reason=PipeliningDiagnosticReason.UNKNOWN)]

    # JIT script unsharded modules if applicable.
    if apply_jit:
        graph_model = torch.fx.GraphModule(model, graph)
        _jit_modules(graph_model, "")
        if isinstance(input_model, DistributedModelParallel):
            input_model.module = graph_model

    if non_pipelined_sharded_modules:
        logger.warning(
            "Sharded modules were not pipelined: %s. "
            + "This should be fixed for pipelining to work to the full extent.",
            ", ".join(non_pipelined_sharded_modules),
        )

    log_pipeline_module_info(
        pipelined_module_fqns=pipelined_sharded_modules,
        non_pipelined_module_fqns=non_pipelined_sharded_modules,
        pipeline_forward_type=pipelined_forward.__name__,
        non_pipelined_reasons=non_pipelined_reasons,
    )

    return (
        pipelined_forwards,
        input_model,
        original_forwards,
        list(args_helper.pipelined_postprocs),
        non_pipelined_sharded_modules,
    )


def _override_input_dist_forwards(
    pipelined_modules: List[ShardedModule],
) -> List[Callable[[KeyedJaggedTensor], Awaitable[KJTAllToAllTensorsAwaitable]]]:
    """
    Overrides each input dist forward to support fusing the splits collective.
    NOTE: this can only be called after the input dists are initialized.
    """
    original_kjt_dist_forwards = []
    for module in pipelined_modules:
        for child_fqn, child_module in module.named_modules():
            if hasattr(child_module, "_has_uninitialized_input_dist"):
                assert (
                    not child_module._has_uninitialized_input_dist
                ), f"{child_fqn} has uninitialized input dist"

            if not hasattr(child_module, "_input_dists"):
                continue

            # pyrefly: ignore
            for input_dist in child_module._input_dists:
                if hasattr(input_dist, "_dist"):
                    assert isinstance(input_dist._dist, KJTAllToAll)
                    original_kjt_dist_forwards.append(input_dist._dist.forward)
                    # pyrefly: ignore[bad-assignment]
                    input_dist._dist.forward = KJTAllToAllForward(
                        pg=input_dist._dist._pg,
                        splits=input_dist._dist._splits,
                        stagger=input_dist._dist._stagger,
                    )
    # pyrefly: ignore[bad-return]
    return original_kjt_dist_forwards


def get_h2d_func(batch: In, device: torch.device) -> Pipelineable:
    return batch.to(device, non_blocking=True)


def _is_data_loading_retriable(exception: Exception) -> bool:
    if hasattr(exception, "is_retryable"):
        return bool(exception.is_retryable)
    if hasattr(exception, "__cause__") and hasattr(exception.__cause__, "is_retryable"):
        return bool(exception.__cause__.is_retryable)
    return False


class DataLoadingThread(Thread, Generic[In]):
    def __init__(
        self,
        device: torch.device,
        dataloader_iter: Iterator[In],
        to_device_non_blocking: bool,
        memcpy_stream_priority: int = 0,
        memcpy_stream: Optional[torch.Stream] = None,
    ) -> None:
        super().__init__(name="DataLoadingThread")
        self._stop: bool = False
        self.daemon = True  # Mark as daemon thread so that Python will not wait for it at shutdown.
        self._dataloader_iter = dataloader_iter
        self._buffer_empty_event: Event = Event()
        self._buffer_filled_event: Event = Event()
        if memcpy_stream is None:
            self._memcpy_stream: Optional[torch.Stream] = (
                torch.get_device_module(device).Stream(priority=memcpy_stream_priority)
                if device.type in ["cuda", "mtia"]
                else None
            )
        else:
            self._memcpy_stream = memcpy_stream
        self._device = device
        self._to_device_non_blocking = to_device_non_blocking
        self._buffered: Optional[In] = None
        self._buffered_batch_metadata: object | None = None
        self._next_batch_index: int = 0
        self._exception: Optional[Exception] = None
        self._buffer_empty_event.set()
        one_time_rank0_logger.info(
            f"{self.__class__.__name__} created with device={device}, "
            f"to_device_non_blocking={to_device_non_blocking}, "
            f"memcpy_stream_priority={memcpy_stream_priority}, "
            f"memcpy_stream={'provided' if memcpy_stream is not None else 'auto-created' if self._memcpy_stream is not None else 'None'}"
        )

    def run(self) -> None:
        if self._device.type == "cuda" and torch.cuda.is_available():
            # set the current device the same as the one used in the main thread
            torch.cuda.set_device(self._device)
        elif self._device.type == "mtia" and torch.mtia.is_available():
            # set the current device the same as the one used in the main thread
            torch.mtia.set_device(self._device)

        while not self._stop:
            self._buffer_empty_event.wait()
            # Set the filled event to unblock progress() and return.
            if self._stop:
                self._buffer_filled_event.set()
                return
            with record_function("## load_batch ##"):
                try:
                    batch, batch_metadata = unwrap_attributed_batch(
                        next(self._dataloader_iter)
                    )
                except StopIteration:
                    self._stop = True
                    self._buffer_filled_event.set()
                    return
                except Exception as e:
                    if _is_data_loading_retriable(e):
                        logger.warning(
                            f"{self.__class__.__name__}: Retriable exception "
                            f"in data loading (skipping batch): "
                            f"{type(e).__name__}: {e}"
                        )
                        continue
                    logger.error(
                        f"{self.__class__.__name__}: Non-retriable exception "
                        f"in data loading: {type(e).__name__}: {e}"
                    )
                    self._exception = e
                    self._stop = True
                    self._buffer_filled_event.set()
                    return
            with record_function("## copy_batch_to_gpu ##"):
                context = TrainPipelineContextLite(
                    index=self._next_batch_index,
                    batch_metadata=batch_metadata,
                )
                try:
                    with torch.get_device_module(self._device).stream(
                        self._memcpy_stream
                    ):
                        self._buffered = _to_device(
                            batch,
                            self._device,
                            self._to_device_non_blocking,
                            context=context,
                        )
                    self._buffered_batch_metadata = batch_metadata
                except Exception as e:
                    self._exception = e
                    self._stop = True
                    self._buffer_filled_event.set()
                    return
                self._next_batch_index += 1
                self._buffer_empty_event.clear()
                self._buffer_filled_event.set()

    def stop(self) -> None:
        logger.info(f"{self.__class__.__name__}: Stopping data loading thread...")
        self._stop = True
        # Unblock any thread that are waiting for these events.
        self._buffer_filled_event.set()
        self._buffer_empty_event.set()
        logger.info(f"{self.__class__.__name__}: Data loading thread stopped.")

    def get_next_batch(self, none_throws: bool = False) -> Optional[In]:
        """Return the next raw batch without its attribution metadata.

        Call ``get_next_batch_with_metadata`` when attribution metadata must
        remain paired with the batch.
        """
        batch, _ = self.get_next_batch_with_metadata(none_throws)
        return batch

    def get_next_batch_with_metadata(
        self,
        none_throws: bool = False,
    ) -> Tuple[Optional[In], object | None]:
        """
        Get the next raw batch and its attribution metadata from the buffer.

        This function is not thread safe. We assume this is only invoked from
        the main thread in the training loop.
        """
        self._buffer_filled_event.wait()
        if self._exception is not None:
            e = self._exception
            self._exception = None
            raise e
        batch = self._buffered
        if batch is None:
            if none_throws:
                raise StopIteration
            return None, None
        batch_metadata = self._buffered_batch_metadata
        self._buffered = None
        self._buffered_batch_metadata = None
        self._buffer_filled_event.clear()
        self._buffer_empty_event.set()
        return batch, batch_metadata


def prefetch_embeddings(
    context: PrefetchTrainPipelineContext,
    pipelined_modules: List[ShardedModule],
    device: torch.device,
    stream_context: Callable[[Optional[torch.Stream]], torch.cuda.StreamContext],
    data_dist_stream: Optional[torch.Stream],
    forward_stream: Optional[torch.Stream],
) -> None:
    """
    Prefetches embeddings for the given batch.

    This function processes each sharded module by:
    1. Retrieving and waiting for the input distribution request for the module
    2. Ensuring proper stream synchronization for the resulting data
    3. Initiating the prefetch operation for the module

    Args:
        context: The prefetch pipeline context containing state information
        pipelined_modules: List of sharded modules to process
        device: The device to use for computation
        stream_context: Context manager for stream operations
        data_dist_stream: Stream used for data distribution operations
        forward_stream: Default stream for operations
    """

    if data_dist_stream is None:
        return

    cur_stream = torch.get_device_module(device).current_stream()

    for sharded_module in pipelined_modules:
        forward = sharded_module.forward
        assert isinstance(
            forward,
            (PrefetchPipelinedForward, InSyncPrefetchEmbeddingPipelinedForward),
        )

        assert forward._name in context.input_dist_tensors_requests
        request = context.input_dist_tensors_requests.pop(forward._name)
        assert isinstance(request, Awaitable)

        with record_function(
            f"## _prefetch_embeddings {forward._name}: {context.index} ##"
        ):
            # Finish waiting on the dist_stream,
            # in case some delayed stream scheduling happens during the wait() call.
            with stream_context(data_dist_stream):
                dist_input = request.wait()
                assert isinstance(
                    dist_input, (torch.Tensor, Multistreamable)
                ), f"{type(dist_input)} must implement Multistreamable interface"

        # Ensure prefetch stream waits for data_dist stream's GPU work
        # before launching prefetch kernels that read the dist output.
        cur_stream.wait_stream(data_dist_stream)

        # Make sure that both result of input_dist and context
        # are properly transferred to the current stream.
        module_context = context.module_contexts[forward._name]

        dist_input.record_stream(cur_stream)
        module_context.record_stream(cur_stream)
        if forward_stream is not None:
            dist_input.record_stream(forward_stream)
            module_context.record_stream(forward_stream)

        sharded_module.prefetch(
            ctx=module_context,
            dist_input=dist_input,
            forward_stream=forward_stream,
        )
        context.module_input_post_prefetch[forward._name] = dist_input
        context.module_contexts_post_prefetch[forward._name] = (
            context.module_contexts.pop(forward._name)
        )


def _prefetch_embeddings(
    batch: In,
    context: PrefetchTrainPipelineContext,
    pipelined_modules: List[ShardedModule],
    device: torch.device,
    stream_context: Callable[[Optional[torch.Stream]], torch.cuda.StreamContext],
    data_dist_stream: Optional[torch.Stream],
    default_stream: Optional[torch.Stream],
) -> Dict[str, KJTList]:
    data_per_sharded_module = {}
    for sharded_module in pipelined_modules:
        forward = sharded_module.forward
        assert isinstance(forward, PrefetchPipelinedForward)
        assert forward._name in context.input_dist_tensors_requests
        request = context.input_dist_tensors_requests.pop(forward._name)
        assert isinstance(request, Awaitable)
        with record_function(
            f"## _prefetch_embeddings {forward._name}: {context.index} ##"
        ):
            # Finish waiting on the dist_stream,
            # in case some delayed stream scheduling happens during the wait() call.
            with stream_context(data_dist_stream):
                data = request.wait()

        # Make sure that both result of input_dist and context
        # are properly transferred to the current stream.
        module_context = context.module_contexts[forward._name]
        if data_dist_stream is not None:
            torch.get_device_module(device).current_stream().wait_stream(
                data_dist_stream
            )
            cur_stream = torch.get_device_module(device).current_stream()

            assert isinstance(
                data, (torch.Tensor, Multistreamable)
            ), f"{type(data)} must implement Multistreamable interface"
            data.record_stream(cur_stream)
            if default_stream:
                data.record_stream(default_stream)

            module_context.record_stream(cur_stream)
            if default_stream:
                module_context.record_stream(default_stream)

        sharded_module.prefetch(
            ctx=module_context,
            dist_input=data,
            forward_stream=default_stream,
        )
        data_per_sharded_module[forward._name] = data
    return data_per_sharded_module


@contextlib.contextmanager
def use_context_for_postprocs(
    pipelined_postprocs: List[PipelinedPostproc],
    next_batch_context: TrainPipelineContext,
) -> Generator[None, None, None]:
    """
    Temporarily set pipelined postproc context for next iter to populate cache.
    """
    # Save original context for model fwd
    original_contexts = [p.get_context() for p in pipelined_postprocs]

    # Temporarily set context for next iter to populate cache
    for postproc_mod in pipelined_postprocs:
        postproc_mod.set_context(next_batch_context)

    try:
        yield
    finally:
        # Restore context for model fwd. This undoes the swap only. A failed
        # body still leaves unwaited input-dist collectives behind.
        for module, context in zip(pipelined_postprocs, original_contexts):
            module.set_context(context)


class FutureDeque(deque):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        one_time_rank0_logger.info("Creating FutureDeque")

    def __getitem__(self, index: Any) -> Any:
        item = super().__getitem__(index)
        if isinstance(item, Future):
            resolved = item.result()
            super().__setitem__(index, resolved)
            return resolved
        return item

    def pop(self) -> Any:
        item = super().pop()
        if isinstance(item, Future):
            return item.result()
        return item

    def popleft(self) -> Any:
        item = super().popleft()
        if isinstance(item, Future):
            return item.result()
        return item


def _init_inplace_copy_worker(device: torch.device) -> None:
    """ThreadPoolExecutor initializer: bind the single copy worker to the training
    device so its stream/allocation calls resolve to the correct device (mirrors
    ``DataLoadingThread.run``)."""
    device_module = torch.get_device_module(device)
    if device.type == "cuda" and torch.cuda.is_available():
        device_module.set_device(device)
    elif device.type == "mtia" and torch.mtia.is_available():
        device_module.set_device(device)


class AsyncInplaceCopyMixin(Generic[In]):
    """
    Opt-in, shared primitive that offloads the in-place H2D batch-copy *dispatch* to a
    single background thread, so the main thread stays free to dispatch GPU kernels.
    The batch is returned as a ``Future`` placeholder and resolved lazily (via
    ``FutureDeque``) at consumption time.

    Gated by ``async_inplace_copy`` (default off). When off, ``_setup_async_inplace_copy``
    is a no-op and the host pipeline behaves byte-for-byte as before.

    ``async_next_batch`` (default off) is independent: it keeps one
    ``next(dataloader_iter)`` in flight on its own thread and works with or without
    ``async_inplace_copy``.

    Correctness: in-place copy allocates the destination on the *caller's current
    stream* (so no ``record_stream`` is needed). A worker thread has its own current
    stream, so we capture the main thread's current stream at submit time and re-enter
    it inside the worker — reproducing the synchronous semantics exactly, independent of
    per-thread-default-stream builds.

    Host must set ``self._device`` / ``self._memcpy_stream`` before calling
    ``_setup_async_inplace_copy`` and expose ``self.batches``.
    """

    # Declared so the mixin may swap the host's batch queue for a Future-aware one.
    batches: Deque[Optional[In]]
    _async_inplace_copy: bool = False
    _inplace_copy_executor: Optional[ThreadPoolExecutor] = None
    _async_next_batch: bool = False
    _next_batch_fetch_executor: Optional[ThreadPoolExecutor] = None
    _pending_next_batch: "Optional[Future[Optional[In]]]" = None
    _async_next_batch_iter: Optional[Iterator[In]] = None

    def _setup_async_inplace_copy(
        self, enabled: bool, device: torch.device, async_next_batch: bool = False
    ) -> None:
        requested = enabled
        if enabled and device.type not in ("cuda", "mtia"):
            logger.warning(
                "async_inplace_copy requested on non-accelerator device %s; disabling.",
                device.type,
            )
            enabled = False
        self._async_inplace_copy = enabled
        self._inplace_copy_executor = None
        self._async_next_batch = async_next_batch
        self._next_batch_fetch_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="async_next_batch")
            if async_next_batch
            else None
        )
        self._pending_next_batch = None
        self._async_next_batch_iter = None
        one_time_rank0_logger.info("async_next_batch: %s", async_next_batch)
        if not enabled:
            # Logged unconditionally (both branches) so a trace/log search can
            # confirm what value actually reached the pipeline, not just the on-case.
            one_time_rank0_logger.info(
                "async_inplace_copy: DISABLED (requested=%s, device=%s)",
                requested,
                device.type,
            )
            return
        self._inplace_copy_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="inplace_copy",
            initializer=_init_inplace_copy_worker,
            initargs=(device,),
        )
        # Batch queue must resolve Futures lazily at consumption.
        self.batches = FutureDeque()
        one_time_rank0_logger.info(
            "async_inplace_copy: ENABLED (background H2D copy, device=%s)", device.type
        )

    def _submit_inplace_copy(
        self,
        batch: In,
        device: torch.device,
        memcpy_stream: Optional[torch.Stream],
        *,
        context: TrainPipelineContextLite | TrainPipelineContext | None = None,
    ) -> "Future[In]":
        # Capture the consumer's current stream on the MAIN thread; the worker
        # re-enters it so the destination is allocated on the consumer stream.
        alloc_stream = torch.get_device_module(device).current_stream(device)

        def _work() -> In:
            device_module = torch.get_device_module(device)
            with device_module.stream(alloc_stream):
                return _to_device(
                    batch,
                    device,
                    non_blocking=True,
                    data_copy_stream=memcpy_stream,
                    context=context,
                )

        assert self._inplace_copy_executor is not None
        return self._inplace_copy_executor.submit(_work)

    def _submit_next_batch_fetch(
        self, dataloader_iter: Iterator[In]
    ) -> "Future[Optional[In]]":
        def _work() -> Optional[In]:
            with record_function("## next_batch (async) ##"):
                return next(dataloader_iter, None)

        assert self._next_batch_fetch_executor is not None
        return self._next_batch_fetch_executor.submit(_work)

    def _take_async_next_batch(self, dataloader_iter: Iterator[In]) -> Optional[In]:
        """Return the host batch the fetch worker already pulled, then queue the next.

        Only ``next()`` runs ahead; the H2D copy is still dispatched by the caller,
        so no extra device batch is held. Fetch runs on its own thread so the copy
        worker never queues behind a slow ``next()``.
        """
        # A new iterator invalidates anything queued against the old one. The
        # in-flight batch is dropped, matching DataLoadingThread's one-iterator
        # lifetime.
        if self._async_next_batch_iter is not dataloader_iter:
            pending = self._pending_next_batch
            if pending is not None:
                pending.cancel()
            self._pending_next_batch = None
            self._async_next_batch_iter = dataloader_iter

        pending = self._pending_next_batch
        if pending is None:
            pending = self._submit_next_batch_fetch(dataloader_iter)
        batch = pending.result()
        # Stop resubmitting once exhausted so the worker does not call next() on a
        # dead iterator.
        self._pending_next_batch = (
            self._submit_next_batch_fetch(dataloader_iter)
            if batch is not None
            else None
        )
        return batch

    def _shutdown_async_inplace_copy(self) -> None:
        pending = self._pending_next_batch
        if pending is not None:
            pending.cancel()
            self._pending_next_batch = None
        self._async_next_batch_iter = None
        for executor in (self._next_batch_fetch_executor, self._inplace_copy_executor):
            if executor is not None:
                executor.shutdown(wait=False)
        self._next_batch_fetch_executor = None
        self._inplace_copy_executor = None
