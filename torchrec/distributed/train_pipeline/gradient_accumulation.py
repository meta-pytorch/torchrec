#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Gradient accumulation for TorchRec training pipelines.

When input exhaustion causes ``PartialWindowPolicy.STEP`` to apply a final incomplete
window, ``progress()`` raises ``StopIteration`` before it can report that optimizer step.
Use ``DISCARD`` or ``RAISE`` when every optimizer step must be observable.
"""

import contextlib
import logging
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    Callable,
    cast,
    ContextManager,
    Generic,
    Iterator,
    Optional,
    Protocol,
    runtime_checkable,
    TYPE_CHECKING,
)

import torch
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.fsdp import FSDPModule
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.attributed_logging import attributed_logger
from torchrec.distributed.train_pipeline.bucket_view_zeroing import BucketViewZeroing
from torchrec.distributed.train_pipeline.fsdp_sync_suppression import (
    FsdpSyncSuppression,
)
from torchrec.distributed.train_pipeline.pipeline_context import In, Out

if TYPE_CHECKING:
    from torchrec.distributed.train_pipeline.train_pipelines import TrainPipeline


class GAWindowObserver(Protocol):
    """Receive accumulation boundaries before each inner ``progress()`` call.

    Pipeline operations that bypass the wrapped optimizer use this callback to share its
    boundary decision. The callback is not invoked when accumulation is disabled.
    """

    def __call__(self, *, should_step: bool, at_window_start: bool) -> None: ...


@runtime_checkable
class _FoldableGradClipper(Protocol):
    """A gradient-clipping optimizer that can apply a step's gradient scale in its clip."""

    @property
    def can_fold_step_grad_scale(self) -> bool: ...

    def set_step_grad_scale(self, scale: float) -> None: ...


def _child_optimizers(opt: torch.optim.Optimizer) -> list[torch.optim.Optimizer]:
    children = getattr(opt, "optimizers", None)
    if isinstance(children, list):
        return [child for _, child in children]
    inner = getattr(opt, "_optimizer", None)
    return [inner] if isinstance(inner, torch.optim.Optimizer) else []


def _is_grad_clipper(opt: torch.optim.Optimizer) -> bool:
    return isinstance(opt, torch.optim.Optimizer) and isinstance(
        opt, _FoldableGradClipper
    )


def _fold_targets(
    roots: list[torch.optim.Optimizer],
) -> Optional[tuple[list[_FoldableGradClipper], set[int]]]:
    """Return the clippers that can take a step's gradient scale, and the parameters they clip.

    Walks down from the optimizers that are stepped. Returns ``None`` when a clipper cannot
    fold or a parameter would be clipped twice, so the caller multiplies every gradient.
    """
    clippers: list[_FoldableGradClipper] = []
    seen: set[int] = set()
    stack = list(roots)
    while stack:
        opt = stack.pop()
        if not _is_grad_clipper(opt):
            stack.extend(_child_optimizers(opt))
            continue
        clipper = cast(_FoldableGradClipper, opt)
        if not clipper.can_fold_step_grad_scale:
            return None
        # A clipper below a clipper clips twice.
        below = _child_optimizers(opt)
        while below:
            inner = below.pop()
            if _is_grad_clipper(inner):
                return None
            below.extend(_child_optimizers(inner))
        for group in opt.param_groups:
            for param in group["params"]:
                if id(param) in seen:
                    return None
                seen.add(id(param))
        clippers.append(clipper)
    return clippers, seen


def _topology_key(optimizers: list[torch.optim.Optimizer]) -> tuple[int, ...]:
    key: list[int] = []
    for opt in optimizers:
        groups = opt.param_groups
        key += [id(opt), len(groups)]
        for group in groups:
            params = group["params"]
            key.append(len(params))
            key.extend(map(id, params))
    return tuple(key)


@dataclass(frozen=True)
class _FoldPlan:
    """Where a step's gradient scale is applied, kept until the optimizers change."""

    key: tuple[int, ...]
    clippers: list[_FoldableGradClipper]
    multiplied: list[torch.Tensor]


def _plan_folds(
    key: tuple[int, ...],
    optimizer: torch.optim.Optimizer,
    roots: list[torch.optim.Optimizer],
) -> _FoldPlan:
    params: list[torch.Tensor] = []
    listed: set[int] = set()
    for group in optimizer.param_groups:
        for param in group["params"]:
            # ShardedTensors cannot hold a gradient, and their .grad reads are slow.
            if not isinstance(param, ShardedTensor) and id(param) not in listed:
                listed.add(id(param))
                params.append(param)
    targets = _fold_targets(roots)
    if targets is None:
        logger.info(
            "Gradient accumulation multiplies all %d gradients by each step's scale: "
            "a gradient clipper cannot take it, or would clip a parameter twice.",
            len(params),
        )
        return _FoldPlan(key, [], params)
    clippers, clipped = targets
    multiplied = [param for param in params if id(param) not in clipped]
    logger.info(
        "Gradient accumulation: %d gradient clippers apply each step's scale in their "
        "clip; %d parameters are multiplied directly.",
        len(clippers),
        len(multiplied),
    )
    return _FoldPlan(key, clippers, multiplied)


@runtime_checkable
class GAStepGradScale(Protocol):
    """The pipeline optimizer installed by ``GradientAccumulationWrapper``.

    If the pipeline steps optimizers directly, call ``apply_step_grad_scale()``
    after the step's last backward pass, before clipping or stepping with
    gradients that need the scale, and before ``progress()`` returns.

    Across streams, make in-place scaling wait for earlier reads and writes
    of the same gradient. Make later reads and writes wait for earlier
    scaling and reductions of that gradient. Wait for required reductions
    before clipping or stepping.

    Clippers passed the scale apply it during clipping.
    """

    @property
    def step_grad_scale(self) -> float: ...

    def set_stepped_optimizers(
        self, optimizers: list[torch.optim.Optimizer]
    ) -> None: ...

    def apply_step_grad_scale(self) -> None: ...


class _GAPipelineHooks(Protocol):
    """Optional operation hooks not declared by ``TrainPipeline``."""

    _optimizer: "torch.optim.Optimizer | _GAOptimizerWrapper"

    def attach(
        self, model: Optional[torch.nn.Module] = None, *args: Any, **kwargs: Any
    ) -> Any: ...


logger: logging.Logger = logging.getLogger(__name__)


def _ga_abort_all_process_groups(reason: str) -> None:
    """Abort process groups before raising on a distributed boundary.

    Without the abort, other ranks may block in their next collective until the watchdog
    times out. The abort is best-effort and is skipped for a single process.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    if torch.distributed.get_world_size() <= 1:
        return
    logger.error(
        f"[gradient_accumulation] aborting all process groups before raising: {reason}"
    )
    try:
        torch.distributed.distributed_c10d._abort_process_group(None)
    except Exception:
        # Report that other ranks may remain blocked if the abort fails.
        logger.exception(
            "[gradient_accumulation] could not abort process groups; other ranks may "
            "remain blocked after this rank raises"
        )


class PartialWindowPolicy(Enum):
    """Handle gradients left over when input ends before an accumulation window is full.

    ``STEP`` updates weights using those gradients, even if they were not
    synchronized across ranks.

    If any native FSDP2 group still needs an all-reduce, ``STEP`` clears all
    native FSDP2 gradients. This also clears gradients already synchronized.

    With ``STEP``, call ``progress(..., is_last_batch=True)`` on the final batch
    to synchronize gradients and apply the partial window.

    ``RAISE`` raises an error. In multi-rank training, it first aborts process
    groups so other ranks do not wait for the rank that ran out of input.

    ``DISCARD`` clears gradients without an optimizer step. It is safe only
    when all ranks run out of input together.
    """

    STEP = "step"
    RAISE = "raise"
    DISCARD = "discard"


@dataclass
class GradientAccumulationConfig:
    """Configuration for gradient accumulation.

    Attributes:
        is_enabled: Whether gradient accumulation is enabled.
        num_steps: Number of micro-batches to accumulate before optimizer step.
        num_warmup_steps: Number of initial micro-batches that synchronize modules
            managed through ``no_sync()``, such as DDP. The default synchronizes only
            the first micro-batch, as required by DDP ``static_graph`` initialization.
            Warmup does not apply to native FSDP2, whose deferred all-reduce and
            resharding run only on optimizer-step micro-batches.
    """

    is_enabled: bool = False
    num_steps: int = 1
    num_warmup_steps: int = 1
    # Preserve DDP bucket aliases across windows of more than one micro-batch by zeroing
    # eligible dense gradients in place. An unused parameter retains a zero gradient
    # instead of None, which can affect optimizers that distinguish those states.
    accumulate_into_buckets: bool = False

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}")
        if self.num_warmup_steps < 1:
            raise ValueError(
                f"num_warmup_steps must be >= 1, got {self.num_warmup_steps}. "
                "At least 1 warmup step is required for DDP static_graph compatibility."
            )
        if self.num_steps > 1 and not self.is_enabled:
            self.is_enabled = True


@dataclass(frozen=True)
class _GAContributor:
    batch_metadata: object | None
    index: int | None


class _GAOptimizerWrapper:
    """Control optimizer clearing and stepping across accumulation windows."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: GradientAccumulationConfig,
        grad_scale_fn: Optional[Callable[[int], float]] = None,
    ) -> None:
        self._optimizer = optimizer
        self._config = config
        self._grad_scale_fn = grad_scale_fn
        # Micro-batch index whose gradients carry this step's factor, so a repeated
        # step() in one micro-batch does not apply it twice.
        self._scaled_at_step: Optional[int] = None
        # Use one stored window size for every boundary calculation.
        self._k: int = config.num_steps
        self._current_step: int = 0
        # Track where the current window starts without resetting the global counter.
        self._window_base: int = 0
        self._needs_zero_grad: bool = True
        # Allow an explicit final partial batch to step before the scheduled boundary.
        self._force_step: bool = False
        # The owning wrapper provides model topology for bucket-view zeroing.
        self._ga_wrapper: Optional["GradientAccumulationWrapper[Any, Any]"] = None
        # Optimizers a pipeline steps directly, instead of this wrapper's step().
        self._stepped_optimizers: Optional[list[torch.optim.Optimizer]] = None
        # Clippers that took the last step's scale. A clipper consumes the scale in its own
        # step(), so one whose step never ran must not keep it for a later step.
        self._armed_clippers: list[_FoldableGradClipper] = []
        self._fold_plan: Optional[_FoldPlan] = None
        # Track processed micro-batches because set_step() can change the window position.
        self._micro_batches_counted: int = 0
        # A window that starts on a boundary must contain exactly _k micro-batches.
        self._window_started_aligned: bool = True
        self._window_contributors: list[_GAContributor] = []

    def _record_optimizer_contributor(self) -> None:
        ga = self._ga_wrapper
        if ga is None or not ga._pipeline.supports_batch_attribution:
            return
        try:
            context = ga._pipeline._get_optimizer_context()
        except Exception:
            logger.warning(
                "Unable to resolve gradient-accumulation optimizer attribution context",
                exc_info=True,
            )
            context = None
        self._window_contributors.append(
            _GAContributor(
                batch_metadata=context.batch_metadata if context is not None else None,
                index=context.index if context is not None else None,
            )
        )

    def _clear_optimizer_contributors(self) -> None:
        self._window_contributors.clear()

    @property
    def batch_metadata(self) -> object | None:
        """Return metadata for every micro-batch contributing to this update."""
        metadata = [item.batch_metadata for item in self._window_contributors]
        if not any(item is not None for item in metadata):
            return None
        return metadata

    @property
    def index(self) -> int | None:
        """Return the latest contributing micro-batch's pipeline index.

        ``batch_metadata`` represents the full accumulation window, while this
        index identifies the batch that completed it, or the last processed
        batch when a partial window is flushed after exhaustion.
        """
        contributor = (
            self._window_contributors[-1] if self._window_contributors else None
        )
        return contributor.index if contributor is not None else None

    @property
    def micro_batches_into_window(self) -> int:
        """Number of processed micro-batches in the current window."""
        return (self._current_step - self._window_base) % self._k

    def _should_step(self) -> bool:
        """Return whether the next optimizer step should run."""
        return (self.micro_batches_into_window + 1) % self._k == 0

    def grad_scale(self, num_micro_batches: int) -> float:
        """Return the gradient factor for a step that accumulated ``num_micro_batches``."""
        if self._grad_scale_fn is None:
            return 1.0
        return self._grad_scale_fn(num_micro_batches)

    @property
    def step_grad_scale(self) -> float:
        """Gradient factor for the optimizer step that the current micro-batch completes."""
        return self.grad_scale(self._micro_batches_counted + 1)

    def apply_step_grad_scale(self) -> None:
        """Apply ``step_grad_scale`` to the accumulated gradients, once per step."""
        self.scale_grads(self.step_grad_scale)

    def set_stepped_optimizers(self, optimizers: list[torch.optim.Optimizer]) -> None:
        """Register the optimizers a pipeline steps directly instead of this wrapper.

        Only gradient clippers below them can take the step's gradient scale in their
        clip multiply.
        """
        self._stepped_optimizers = list(optimizers)
        self._fold_plan = None

    def scale_grads(self, scale: float) -> None:
        """Scale the accumulated gradients by ``scale``, once per optimizer step.

        NORM clippers on the stepped path apply the scale in their clip multiply to the
        parameters they clip; every other gradient is multiplied here. The plan is rebuilt
        when the stepped optimizers or the param groups change. A clipper that took an
        earlier step's scale but never ran its step drops that scale here.
        """
        if self._scaled_at_step == self._current_step:
            return
        for clipper in self._armed_clippers:
            clipper.set_step_grad_scale(1.0)
        self._armed_clippers = []
        if scale == 1.0:
            return
        plan = self._current_fold_plan()
        for clipper in plan.clippers:
            clipper.set_step_grad_scale(scale)
        self._armed_clippers = list(plan.clippers)
        # Foreach ops reject a list that mixes DTensor and plain tensor gradients.
        grads_by_type: defaultdict[type, list[torch.Tensor]] = defaultdict(list)
        for param in plan.multiplied:
            if param.grad is not None:
                grads_by_type[type(param.grad)].append(param.grad)
        for same_type in grads_by_type.values():
            torch._foreach_mul_(same_type, scale)
        self._scaled_at_step = self._current_step

    def _current_fold_plan(self) -> _FoldPlan:
        if self._stepped_optimizers is None:
            roots = [self._optimizer]
            key = _topology_key(roots)
        else:
            roots = self._stepped_optimizers
            key = _topology_key([self._optimizer, *roots])
        if self._fold_plan is None or self._fold_plan.key != key:
            self._fold_plan = _plan_folds(key, self._optimizer, roots)
        return self._fold_plan

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients once at the start of each accumulation window.

        With ``accumulate_into_buckets``, a window of more than one micro-batch zeroes
        bucket-view gradients in place. A one-micro-batch window clears them like the
        wrapped optimizer, so a K = 1 job runs as it would without accumulation.
        Metadata is cleared only after actual zeroing succeeds; skipped calls leave
        both gradients and metadata unchanged.
        """
        if not self._needs_zero_grad:
            return
        if (
            self._config.accumulate_into_buckets
            and self._k > 1
            and self._ga_wrapper is not None
        ):
            self._ga_wrapper._window_start_zero_grad()
        else:
            self._optimizer.zero_grad(set_to_none=set_to_none)
        self._needs_zero_grad = False
        self._clear_optimizer_contributors()

    def step(self, *args: Any, **kwargs: Any) -> None:
        """Run the optimizer at a scheduled or explicitly forced boundary."""
        self._record_optimizer_contributor()
        if self._should_step() or self._force_step:
            self._apply_gradients(*args, **kwargs)

    @attributed_logger("optimizer", owner=lambda wrapper: wrapper)
    def _apply_gradients(
        self, *args: Any, grad_scale: Optional[float] = None, **kwargs: Any
    ) -> None:
        """Scale the gradients once, then step.

        Without ``grad_scale``, the scale is ``step_grad_scale``.
        """
        ga = self._ga_wrapper
        if ga is not None:
            # Deferred resharding may leave parameters unsharded between microbatches.
            # Optimizers must read sharded parameters.
            ga._fsdp_sync_suppression.ensure_sharded(ga._get_fsdp_targets())
        if grad_scale is None:
            self.apply_step_grad_scale()
        else:
            self.scale_grads(grad_scale)
        self._optimizer.step(*args, **kwargs)
        self._needs_zero_grad = True
        self._clear_optimizer_contributors()

    def advance_step(
        self, window_completed: bool = False, expect_full_window: bool = True
    ) -> None:
        """Advance the batch count and validate completed windows.

        An explicit final batch can complete a partial window, so the caller reports
        whether to require a full window.
        """
        self._current_step += 1
        self._micro_batches_counted += 1
        if window_completed:
            if expect_full_window:
                self._validate_completed_window()
            self._start_counted_window()

    def _start_counted_window(self) -> None:
        self._micro_batches_counted = 0
        self._window_started_aligned = True

    def _validate_completed_window(self) -> None:
        """Validate the number of micro-batches in a completed window.

        A window that started on a boundary must contain ``_k`` micro-batches.
        ``set_step()`` can start between boundaries, so an incomplete first window from
        that public API produces a warning instead.
        """
        if self._micro_batches_counted == self._k:
            return
        detail = (
            "gradient accumulation completed an optimizer step after "
            f"{self._micro_batches_counted} micro-batch(es); configured window size "
            f"is {self._k}"
        )
        if self._window_started_aligned:
            raise RuntimeError(
                f"{detail}. The window started on an accumulation boundary, so this "
                "indicates an internal state error."
            )
        logger.warning(
            "%s. set_step() started this window between accumulation boundaries; the "
            "next window starts on a boundary.",
            detail,
        )

    def reset(self) -> None:
        """Reset the counter and gradient-clear state."""
        self._current_step = 0
        self._window_base = 0
        self._needs_zero_grad = True
        self._force_step = False
        self._scaled_at_step = None
        self._clear_optimizer_contributors()
        self._start_counted_window()

    def realign_window(self) -> None:
        """Start a new window without resetting the global micro-batch counter."""
        self._window_base = self._current_step
        self._scaled_at_step = None
        self._start_counted_window()

    def set_step(self, step: int) -> None:
        """Set the micro-batch counter and reset the window origin.

        Resetting the origin restores the configured boundary schedule after a previous
        realignment. Negative values remain accepted for backward compatibility.
        """
        self._current_step = step
        self._window_base = 0
        self._micro_batches_counted = 0
        self._scaled_at_step = None
        # An incomplete first window created by set_step() produces a warning.
        self._window_started_aligned = (step % self._k) == 0

    def __getattr__(self, name: str) -> Any:
        """Proxy all other attributes to the wrapped optimizer."""
        return getattr(self._optimizer, name)


class GradientAccumulationWrapper(Generic[In, Out]):
    """Add gradient accumulation to a ``TrainPipeline``.

    The wrapper controls optimizer boundaries and suppresses distributed gradient
    synchronization between those boundaries. ``set_grad_scale_fn`` installs a function
    that, given the number of micro-batches an optimizer step accumulated, returns a
    factor applied once to the gradients before that step. Pipeline operations that step
    optimizers directly apply it through ``GAStepGradScale``, which the optimizer
    installed as the pipeline's ``_optimizer`` implements.

    Batch attribution snapshots metadata and indexes observed by the wrapped optimizer.
    Split optimizers that bypass it need integration at their update boundaries.
    """

    def __init__(
        self,
        pipeline: "TrainPipeline[In, Out]",
        optimizer: torch.optim.Optimizer,
        model: torch.nn.Module,
        config: GradientAccumulationConfig,
        partial_window_policy: PartialWindowPolicy = PartialWindowPolicy.STEP,
        window_observer: Optional[GAWindowObserver] = None,
    ) -> None:
        self._pipeline = pipeline
        self._model = model
        # Copy the config so caller mutations cannot change accumulation boundaries.
        config = deepcopy(config)
        self._config = config
        # Share accumulation boundaries with pipeline operations that bypass this optimizer.
        self._window_observer = window_observer
        self._partial_window_policy = partial_window_policy
        self._optimizer_wrapper = _GAOptimizerWrapper(optimizer, config)
        self._optimizer_wrapper._ga_wrapper = self
        self._cached_ddp_modules: list[Any] | None = None
        # Track gradients from an incomplete window for exhaustion handling.
        self._pending_uncommitted: bool = False
        # Set after a synchronized backward establishes DDP bucket-view aliases.
        self._bucket_views_ready: bool = False
        self._bucket_view_zeroing: BucketViewZeroing = BucketViewZeroing()
        self._fsdp_sync_suppression: FsdpSyncSuppression = FsdpSyncSuppression()
        self._cached_fsdp_targets: list[FSDPModule] | None = None
        # Report optimizer completion without requiring callers to reproduce boundary logic.
        self._optimizer_step_completed: bool = False

        # Only replace the pipeline's optimizer when GA is enabled.
        if config.is_enabled:
            if not hasattr(pipeline, "_optimizer"):
                raise RuntimeError(
                    f"{type(pipeline).__name__} has no _optimizer attribute required "
                    "for gradient accumulation"
                )
            if isinstance(getattr(pipeline, "_optimizer", None), _GAOptimizerWrapper):
                raise RuntimeError(
                    f"{type(pipeline).__name__} already uses a gradient-accumulation "
                    "optimizer; wrap each pipeline only once"
                )
            self._ga_hooks._optimizer = self._optimizer_wrapper

    def _should_sync_grad(self, is_last_batch: bool = False) -> bool:
        """Return whether ``no_sync()`` modules synchronize gradients on this batch."""
        if is_last_batch:
            return True

        # DDP static_graph requires a synchronized first backward to initialize the reducer.
        if self.current_step == 0:
            return True

        if self.current_step < self._config.num_warmup_steps:
            return True

        # Use the optimizer wrapper's boundary calculation after any realignment.
        return self._optimizer_wrapper._should_step()

    def _get_no_sync_context(self) -> ContextManager[None]:
        """Enter ``no_sync()`` on each registered DDP module.

        DDP modules stored in plain Python containers are not registered and therefore
        continue synchronizing every micro-batch.
        """
        return self._compose_no_sync_contexts()

    def _get_ddp_modules(self) -> list[Any]:
        """Cache modules whose ``no_sync()`` context this wrapper manages.

        The root may be DDP, FSDP, or another wrapper with ``no_sync()``. Descendants must
        be ``DistributedDataParallel`` instances.
        """
        if self._cached_ddp_modules is not None:
            return self._cached_ddp_modules

        ddp_modules: list[Any] = []
        model = self._model

        # Use the wrapped module as the discovery root when available.
        root: torch.nn.Module = model
        if hasattr(model, "_dmp_wrapped_module"):
            dmp_wrapped = model._dmp_wrapped_module
            if isinstance(dmp_wrapped, torch.nn.Module):
                root = dmp_wrapped
            elif hasattr(dmp_wrapped, "no_sync"):
                ddp_modules.append(dmp_wrapped)

        # The root may be DDP, FSDP, or another wrapper that supports ``no_sync``.
        if hasattr(root, "no_sync"):
            ddp_modules.append(root)

        # Collect registered DDP descendants only.
        if hasattr(root, "modules"):
            for module in root.modules():
                if module is not root and isinstance(module, DistributedDataParallel):
                    ddp_modules.append(module)

        self._cached_ddp_modules = ddp_modules
        return ddp_modules

    def _get_fsdp_targets(self) -> list[FSDPModule]:
        """Cache native FSDP2 targets; attach() invalidates the cache.

        fully_shard() modifies modules in place without changing their identities.
        """
        if self._cached_fsdp_targets is None:
            self._cached_fsdp_targets = self._fsdp_sync_suppression.collect(self._model)
        return self._cached_fsdp_targets

    @contextlib.contextmanager
    # pyre-ignore[3]: Return type must be annotated
    def _compose_no_sync_contexts(self):
        """Enter every cached ``no_sync()`` context using ``ExitStack``."""
        ddp_modules = self._get_ddp_modules()

        if not ddp_modules:
            yield
            return

        with contextlib.ExitStack() as stack:
            for ddp in ddp_modules:
                stack.enter_context(ddp.no_sync())
            yield

    def _discard_fsdp_window(self) -> None:
        """Discard native FSDP2 gradients and pending reductions for an incomplete window.

        zero_grad() leaves pending reduction buffers intact.
        Use this only when discarding accumulated gradients.
        """
        self._fsdp_sync_suppression.clear_partial(self._get_fsdp_targets())

    def _window_start_zero_grad(self) -> None:
        """Clear gradients without dropping DDP bucket-view aliases.

        Before aliases exist, or when no gradients are eligible, this uses the default
        ``set_to_none`` behavior.
        """
        optimizer = self._optimizer_wrapper._optimizer
        if not self._bucket_views_ready:
            optimizer.zero_grad(set_to_none=True)
            return
        targets = self._bucket_view_zeroing.collect(self._get_ddp_modules(), optimizer)
        if not targets:
            optimizer.zero_grad(set_to_none=True)
            return
        self._bucket_view_zeroing.zero(optimizer, targets)

    def _flush_accumulated_gradients(self, steps_accumulated: int) -> bool:
        """Handle an incomplete window at exhaustion and report whether it stepped."""
        remaining = steps_accumulated % self.num_micro_batches_per_step
        if remaining > 0:
            if self._partial_window_policy is PartialWindowPolicy.DISCARD:
                self._optimizer_wrapper._needs_zero_grad = True
                self._optimizer_wrapper.zero_grad(set_to_none=True)
                self._fsdp_sync_suppression.clear_partial(self._get_fsdp_targets())
                logger.warning(
                    "Discarded a partial gradient-accumulation window "
                    "(steps_accumulated=%d, num_steps=%d, remaining=%d) under "
                    "PartialWindowPolicy.DISCARD. Cleared %d micro-batch(es) without an "
                    "optimizer step. A later collective may time out if ranks did not "
                    "exhaust together.",
                    steps_accumulated,
                    self.num_micro_batches_per_step,
                    remaining,
                    remaining,
                )
                return False
            multi_rank = (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            )
            if self._partial_window_policy is PartialWindowPolicy.RAISE:
                if multi_rank:
                    # Abort first so other ranks do not wait in their next collective.
                    _ga_abort_all_process_groups(
                        f"partial final window at world_size>1 "
                        f"(steps_accumulated={steps_accumulated}, remaining={remaining})"
                    )
                    raise RuntimeError(
                        "cannot apply a partial gradient-accumulation window "
                        f"(steps_accumulated={steps_accumulated}, num_steps="
                        f"{self.num_micro_batches_per_step}, remaining={remaining}) across "
                        "multiple ranks because its gradients were not synchronized. "
                        "Use a divisible batch count, pass is_last_batch=True for a "
                        "synchronized final step, or use DISCARD only when all ranks "
                        "exhaust together."
                    )
                raise RuntimeError(
                    "partial gradient-accumulation window violates "
                    "PartialWindowPolicy.RAISE "
                    f"(steps_accumulated={steps_accumulated}, num_steps="
                    f"{self.num_micro_batches_per_step}, remaining={remaining}). Use a "
                    "divisible batch count or select PartialWindowPolicy.STEP."
                )
            if multi_rank:
                logger.warning(
                    "Applying a partial gradient-accumulation window across multiple ranks "
                    "(steps_accumulated=%d, num_steps=%d, remaining=%d) under "
                    "PartialWindowPolicy.STEP. The %d micro-batch(es) were not synchronized, "
                    "so model replicas will diverge. Pass is_last_batch=True for a "
                    "synchronized final step, or use DISCARD when all ranks exhaust "
                    "together.",
                    steps_accumulated,
                    self.num_micro_batches_per_step,
                    remaining,
                    remaining,
                )
            targets = self._get_fsdp_targets()
            if self._fsdp_sync_suppression.has_partial(targets):
                # finalize_backward() rejects pending partial reductions.
                # A new collective can hang if ranks exhaust at different times.
                logger.warning(
                    "Dropping the native-FSDP2 gradients of a partial gradient-accumulation "
                    "window (steps_accumulated=%d, num_steps=%d, remaining=%d) under "
                    "PartialWindowPolicy.STEP: their cross-replica all-reduce waits for the "
                    "window's last micro-batch, which never ran. Other parameters still "
                    "step. Pass is_last_batch=True on the final batch to apply them.",
                    steps_accumulated,
                    self.num_micro_batches_per_step,
                    remaining,
                )
                self._fsdp_sync_suppression.clear_partial(targets)
            self._fsdp_sync_suppression.restore(targets)
            optimizer_wrapper = self._optimizer_wrapper
            # Each processed micro-batch recorded its context in step(); exhaustion
            # does not contribute another batch to this partial window.
            optimizer_wrapper._apply_gradients(
                grad_scale=optimizer_wrapper.grad_scale(
                    optimizer_wrapper._micro_batches_counted
                )
            )
            optimizer_wrapper.zero_grad(set_to_none=True)
            return True
        return False

    def _advance_state(self, window_completed: bool, expect_full_window: bool) -> None:
        """Advances internal state after each progress call."""
        self._optimizer_wrapper.advance_step(
            window_completed=window_completed, expect_full_window=expect_full_window
        )

    def progress(
        self, dataloader_iter: Iterator[In], is_last_batch: Optional[bool] = None
    ) -> Out:
        """Run one pipeline step with gradient accumulation.

        ``is_last_batch=True`` synchronizes and applies a final partial window. On input
        exhaustion, any remaining gradients follow ``PartialWindowPolicy`` before
        ``StopIteration`` is raised.
        """
        if not self._config.is_enabled:
            out = self._pipeline.progress(dataloader_iter)
            self._optimizer_step_completed = True if self._model.training else False

            return out

        should_sync = not getattr(
            self._model, "training", True
        ) or self._should_sync_grad(is_last_batch=is_last_batch or False)
        # Reject an explicit partial window before the optimizer runs.
        if (
            is_last_batch
            and self._partial_window_policy is PartialWindowPolicy.RAISE
            and getattr(self._model, "training", True)
            and not self._optimizer_wrapper._should_step()
        ):
            steps_accumulated = self.micro_batches_into_window + 1
            remaining = steps_accumulated % self.num_micro_batches_per_step
            _ga_abort_all_process_groups(
                f"partial final window via is_last_batch under PartialWindowPolicy.RAISE "
                f"(steps_accumulated={steps_accumulated}, remaining={remaining})"
            )
            raise RuntimeError(
                "partial gradient-accumulation window violates "
                "PartialWindowPolicy.RAISE "
                f"(steps_accumulated={steps_accumulated}, num_steps="
                f"{self.num_micro_batches_per_step}, remaining={remaining}). Use a "
                "divisible batch count or select PartialWindowPolicy.STEP."
            )
        # Publish the optimizer boundary before pipeline operations run.
        on_schedule_boundary = self._optimizer_wrapper._should_step()
        should_step = on_schedule_boundary or bool(is_last_batch)
        # An explicit final batch may step before the scheduled boundary.
        self._optimizer_wrapper._force_step = bool(is_last_batch)
        # The counter advances after progress(), so zero marks the window start.
        at_window_start = (
            self.micro_batches_into_window % self.num_micro_batches_per_step
        ) == 0
        if self._window_observer is not None and getattr(self._model, "training", True):
            self._window_observer(
                should_step=should_step, at_window_start=at_window_start
            )
        ctx: ContextManager[None] = (
            contextlib.nullcontext() if should_sync else self._get_no_sync_context()
        )
        # Native FSDP2 ignores no_sync() and needs no synchronized first backward, so
        # restore its all-reduce and resharding only on optimizer steps and in eval.
        fsdp_targets = self._get_fsdp_targets()
        if should_step or not self._model.training:
            self._fsdp_sync_suppression.restore(fsdp_targets)
        else:
            self._fsdp_sync_suppression.suppress(fsdp_targets)

        try:
            with ctx:
                result = self._pipeline.progress(dataloader_iter)
        except StopIteration:
            # No batch was processed, so current_step already reflects completed batches.
            if getattr(self._model, "training", True):
                # Restore flags and sharded parameters before flushing accumulated gradients.
                # Evaluation and checkpointing may read them before the next progress() call.
                self._fsdp_sync_suppression.restore(fsdp_targets)
                self._fsdp_sync_suppression.ensure_sharded(fsdp_targets)
                if self._pending_uncommitted:
                    self._flush_accumulated_gradients(self.micro_batches_into_window)
                    self._pending_uncommitted = False
                # Start the next training phase with a new accumulation window.
                self._optimizer_wrapper.realign_window()
            raise
        except BaseException as original:
            # Restarting a failed window invalidates all accumulated gradients.
            # Clear dense gradients as well as FSDP2 state before retrying.
            if getattr(self._model, "training", True):
                try:
                    self._discard_fsdp_window()
                    self._fsdp_sync_suppression.restore(fsdp_targets)
                    self._optimizer_wrapper._needs_zero_grad = True
                    self._optimizer_wrapper.zero_grad(set_to_none=True)
                    self._pending_uncommitted = False
                    self._optimizer_wrapper.realign_window()
                except BaseException as cleanup_error:  # noqa: B036 -- chained
                    # Preserve the pipeline exception if cleanup fails, including on interruption.
                    raise original from cleanup_error
            raise

        # Split optimizers bypass _GAOptimizerWrapper.step(), so update its clear state here.
        if getattr(self._model, "training", True):
            if should_step:
                self._optimizer_wrapper._needs_zero_grad = True
            self._pending_uncommitted = not should_step
            self._optimizer_step_completed = should_step
            # Evaluation must not advance the training accumulation window.
            self._advance_state(
                window_completed=should_step, expect_full_window=on_schedule_boundary
            )
            if is_last_batch:
                self._optimizer_wrapper.realign_window()
            if should_sync and self._config.accumulate_into_buckets:
                self._bucket_views_ready = True
        else:
            self._optimizer_step_completed = False

        return result

    def reset(self, drop_partial: bool = False) -> None:
        """Resets the wrapper and underlying pipeline state.

        Bucket-view readiness is retained because the model and DDP instances do not
        change across reset.
        """
        # A forced final step may end between boundaries without leaving pending gradients.
        if self._pending_uncommitted and not drop_partial:
            # @lint-ignore FIXIT AllRaisesAreAIExceptions
            raise RuntimeError(
                "cannot reset with uncommitted gradients ("
                f"current_step={self.current_step}, "
                f"num_steps={self.num_micro_batches_per_step}). "
                "Complete the current window or pass drop_partial=True to discard it."
            )
        self._optimizer_wrapper.reset()
        if self._pending_uncommitted:
            self._discard_fsdp_window()
        self._pending_uncommitted = False
        if hasattr(self._pipeline, "reset"):
            self._pipeline.reset()

    def attach(
        self, model: Optional[torch.nn.Module] = None, *args: Any, **kwargs: Any
    ) -> Any:
        """Delegate attachment while requiring the original model.

        The optimizer and caches belong to the original model. Clear both caches because
        its children can change in place (e.g. fully_shard) without replacing the root.
        """
        if model is not None and model is not self._model:
            raise RuntimeError(
                "attach() cannot replace the model used by GradientAccumulationWrapper; "
                "construct a new wrapper for the new model and optimizer"
            )
        if not hasattr(  # @lint-ignore FIXIT [AvoidHasattrEverywhere] the wrapped pipeline is an unconstrained TrainPipeline; attach() is optional on it
            self._pipeline, "attach"
        ):
            raise RuntimeError(
                f"{type(self._pipeline).__name__} does not provide attach(), which is "
                "required by GradientAccumulationWrapper"
            )
        self._cached_ddp_modules = None
        self._cached_fsdp_targets = None
        return self._ga_hooks.attach(model, *args, **kwargs)

    @property
    def _ga_hooks(self) -> _GAPipelineHooks:
        """Return the wrapped pipeline with its optional hook methods typed."""
        return cast(_GAPipelineHooks, self._pipeline)

    @property
    def optimizer_wrapper(self) -> _GAOptimizerWrapper:
        """Returns the optimizer wrapper for testing/inspection."""
        return self._optimizer_wrapper

    @property
    def current_step(self) -> int:
        """Returns the current step count (single source of truth from optimizer wrapper)."""
        return self._optimizer_wrapper._current_step

    @property
    def micro_batches_into_window(self) -> int:
        """Number of processed micro-batches in the current accumulation window."""
        return self._optimizer_wrapper.micro_batches_into_window

    @property
    def num_micro_batches_per_step(self) -> int:
        """Number of micro-batches accumulated per optimizer step."""
        return self._optimizer_wrapper._k

    def set_grad_scale_fn(
        self, grad_scale_fn: Optional[Callable[[int], float]]
    ) -> None:
        """Install the per-step gradient factor, or remove it with None.

        Args:
            grad_scale_fn: Called with the micro-batches an optimizer step accumulated;
                returns the factor that multiplies the gradients once before the step.
        """
        self._optimizer_wrapper._grad_scale_fn = grad_scale_fn

    def set_num_micro_batches_per_step(
        self, k: int, *, allow_open_window: bool = False
    ) -> None:
        """Set the number of micro-batches per optimizer step.

        This starts a new window without resetting ``current_step``. An incomplete current
        window is rejected unless ``allow_open_window`` is true, which discards its
        gradients. Use that option only while handling an existing failure.
        """
        if k < 1:
            raise ValueError(
                f"set_num_micro_batches_per_step requires k >= 1, got {k}."
            )
        if not self._config.is_enabled:
            raise RuntimeError(
                "cannot change num_micro_batches_per_step when gradient accumulation "
                "is disabled"
            )
        if self._pending_uncommitted:
            if not allow_open_window:
                raise RuntimeError(
                    "cannot change num_micro_batches_per_step with uncommitted gradients "
                    "("
                    f"current_step={self.current_step}, "
                    f"num_steps={self.num_micro_batches_per_step}, requested k={k}). "
                    "Complete the current window or pass allow_open_window=True to "
                    "discard it."
                )
            logger.warning(
                "discarding uncommitted gradients while changing "
                "num_micro_batches_per_step to %d (current_step=%d, num_steps=%d) "
                "because allow_open_window=True",
                k,
                self.current_step,
                self.num_micro_batches_per_step,
            )
            # Clear the discarded gradients when the next window starts.
            self._optimizer_wrapper._needs_zero_grad = True
            self._discard_fsdp_window()
            self._pending_uncommitted = False
        self._optimizer_wrapper._k = k
        self._optimizer_wrapper.realign_window()

    @property
    def optimizer_step_completed(self) -> bool:
        """Whether the last successful ``progress()`` took an optimizer step.

        This remains unchanged if ``progress()`` raises. It cannot report a partial-window
        step performed while handling ``StopIteration`` because ``progress()`` does not
        return.
        """
        return self._optimizer_step_completed

    @property
    def has_uncommitted_gradients(self) -> bool:
        """Whether the current window contains gradients not yet applied."""
        return self._pending_uncommitted

    @property
    def will_complete_optimizer_step(self) -> bool:
        """Whether the next scheduled training batch will take an optimizer step.

        This does not account for ``is_last_batch`` passed to the next ``progress()`` call.
        Evaluation does not advance the schedule. ``set_step()``, ``reset()``, or
        ``realign_window()`` can change the result before the next batch.
        """
        return self._optimizer_wrapper._should_step()

    def set_step(self, step: int, *, drop_partial: bool = False) -> None:
        """Set the step counter and start a new accumulation window.

        Uncommitted gradients are rejected unless ``drop_partial`` is true. Dropped
        gradients are cleared when the next window starts.
        """
        if self._pending_uncommitted and not drop_partial:
            # @lint-ignore FIXIT AllRaisesAreAIExceptions
            raise RuntimeError(
                "cannot set the step with uncommitted gradients ("
                f"current_step={self.current_step}, "
                f"num_steps={self.num_micro_batches_per_step}). Complete the current "
                "window or pass drop_partial=True to discard it."
            )
        if self._pending_uncommitted:
            # Clear the discarded gradients when the next window starts.
            self._optimizer_wrapper._needs_zero_grad = True
            self._discard_fsdp_window()
            self._pending_uncommitted = False
        self._optimizer_wrapper.set_step(step)

    def __getattr__(self, name: str) -> Any:
        """Proxy attribute access to the wrapped pipeline."""
        return getattr(self._pipeline, name)
