#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import logging
from typing import List, Optional

import torch
from torch.autograd.profiler import record_function
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.train_pipeline.utils import (
    _async_optimizer_unsupported_reason,
    _ddp_managed_param_ids,
    _find_fsdp1_modules,
    _fsdp1_subtree_param_ids,
    _has_step_hooks,
    find_ddp_modules,
)

logger: logging.Logger = logging.getLogger(__name__)

# Ends every error enable_async_optimizer_step raises.
_ASYNC_OPTIMIZER_OFF_HINT = (
    "turn off enable_async_optimizer_step to use the regular optimizer step"
)


class _AsyncOptimizerRunner:
    """
    Runs DDP gradient finalization and the optimizer step on a side stream for a
    train pipeline's ``enable_async_optimizer_step``, so they overlap the rest of
    backward.

    Args:
        optimizer (torch.optim.Optimizer): the pipeline's optimizer.
        device (torch.device): a device with streams.
        warmup_steps (int): how many steps run on the main stream first.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        warmup_steps: int,
    ) -> None:
        self._optimizer = optimizer
        self._device = device
        self._optimizer_stream: torch.Stream = torch.get_device_module(device).Stream(
            device=device
        )
        # Whether steps go through step(): set when the model is enabled.
        self.enabled: bool = False
        self._ddp_modules: List[DistributedDataParallel] = []
        # Set when some modules finish their gradients in automatic finalization,
        # at the end of backward on the main stream: FSDP1 modules, or the DDPs a
        # disable that stopped partway returned to automatic finalization.
        self._has_automatic_finalization: bool = False
        self._warmup_steps_left: int = warmup_steps

    def enable(self, model: torch.nn.Module) -> None:
        """
        Checks that the optimizer can step on the side stream, raising
        ``ValueError`` if it can't, and makes every DDP in the model wait for an
        explicit ``finalize_backward()``, which ``step()`` issues. With FSDP1 in
        the model, steps run on the main stream. With no DDP or FSDP1 and only
        fused optimizers, nothing is enabled and the regular step runs, which does
        the same work. Enables nothing for a model in eval mode, so an eval pipeline
        leaves DDPs it shares with a training pipeline alone.
        """
        if self.enabled:
            return
        if not model.training:
            logger.warning(
                "enable_async_optimizer_step: the model is in eval mode, so its DDPs are left in "
                "automatic finalization and the regular optimizer step runs until a "
                "model in training mode is attached"
            )
            return

        ddp_modules = find_ddp_modules(model)
        fsdp1_modules = _find_fsdp1_modules(model)
        # Check before enabling any DDP, so raising leaves DDP in automatic mode.
        reason = _async_optimizer_unsupported_reason(
            self._optimizer,
            _ddp_managed_param_ids(ddp_modules)
            | _fsdp1_subtree_param_ids(fsdp1_modules),
        )
        if reason is not None:
            raise ValueError(
                f"enable_async_optimizer_step: {reason}; {_ASYNC_OPTIMIZER_OFF_HINT}."
            )
        if not ddp_modules and not fsdp1_modules:
            return
        for ddp in ddp_modules:
            try:
                self._set_manual_ddp_finalization(ddp, required=True)
            except RuntimeError:
                # Enable every DDP or none: the side stream waits only for enabled ones.
                self.disable()
                raise
            self._ddp_modules.append(ddp)
        self._has_automatic_finalization = bool(fsdp1_modules)
        self.enabled = True
        logger.info(
            f"enable_async_optimizer_step: enabled manual finalize on {len(ddp_modules)} DDP "
            f"instance(s); {len(fsdp1_modules)} FSDP1 module(s)"
            + (", so optimizer steps run on the main stream" if fsdp1_modules else "")
        )

    def disable(self) -> None:
        """
        Returns every enabled DDP to automatic finalization, so a detached model
        trains normally outside the pipeline. If DDP refuses partway, the list
        still holds exactly the DDPs that remain enabled, the runner stays enabled,
        and later steps run on the main stream, where the returned DDPs finish
        their gradients.
        """
        before = len(self._ddp_modules)
        try:
            while self._ddp_modules:
                self._set_manual_ddp_finalization(self._ddp_modules[-1], required=False)
                self._ddp_modules.pop()
        except RuntimeError:
            if len(self._ddp_modules) < before:
                self._has_automatic_finalization = True
            raise
        self._has_automatic_finalization = False
        self.enabled = False

    def step(self, index: Optional[int]) -> None:
        """Finalizes the enabled DDPs' gradients and steps the optimizer."""
        # The runner refused step hooks when it was enabled; refuse ones added since.
        if _has_step_hooks(self._optimizer):
            raise ValueError(
                "enable_async_optimizer_step: step hooks were added to the optimizer after "
                "the pipeline was enabled, and they may touch tensors the side stream "
                f"does not wait for. Remove them, or {_ASYNC_OPTIMIZER_OFF_HINT}."
            )
        # On the main stream, optimizer state that step() creates lazily is
        # allocated from the main stream's memory pool. When some gradients are
        # finished on the main stream, a side-stream step would wait for the main
        # stream, and the main stream for it right after, so it would overlap
        # nothing.
        if self._warmup_steps_left > 0 or self._gradients_finish_on_caller_stream():
            self._finalize_backward_and_step(f"main-stream optimizer {index}")
            if self._warmup_steps_left > 0:
                self._warmup_steps_left -= 1
        else:
            self._side_stream_step(index)

    def _gradients_finish_on_caller_stream(self) -> bool:
        """
        Whether some gradients are finished on the caller stream rather than by
        a reduction the side stream can wait for: with FSDP1, after a partial
        disable, or under DDP's ``no_sync()``, which does not all-reduce.
        """
        return self._has_automatic_finalization or any(
            not ddp.require_backward_grad_sync for ddp in self._ddp_modules
        )

    def _finalize_backward_and_step(self, label: str) -> None:
        """Finalizes the enabled DDPs' gradients, then steps the optimizer."""
        with record_function("## finalize_backward ##"):
            for ddp in self._ddp_modules:
                # finalize_backward() raises under no_sync(), when there is
                # nothing to finalize.
                if ddp.require_backward_grad_sync:
                    ddp.finalize_backward()
        with record_function(f"## {label} ##"):
            self._optimizer.step()

    def _side_stream_step(self, index: Optional[int]) -> None:
        """
        Finalizes DDP gradients and steps the optimizer on the side stream.
        ``finalize_backward()`` runs on the current stream, so its waits on the DDP
        all-reduces block only the side stream, letting the step overlap the rest
        of backward. ``step()`` sends steps whose gradients finish on the main
        stream to the main stream instead.
        """
        optimizer_stream = self._optimizer_stream
        caller_stream = torch.get_device_module(self._device).current_stream()
        try:
            with optimizer_stream:
                self._finalize_backward_and_step(f"async optimizer {index}")
        finally:
            caller_stream.wait_stream(optimizer_stream)

    @staticmethod
    def _set_manual_ddp_finalization(
        ddp: DistributedDataParallel, required: bool
    ) -> None:
        try:
            ddp.require_manual_backward_finalization = required
        except RuntimeError as e:
            raise RuntimeError(
                "enable_async_optimizer_step: DDP refused "
                f"require_manual_backward_finalization={required} (see the error "
                "above). Either this DDP has no manual finalization (the Python "
                "reducer, or delay_all_reduce_named_params covering every param), "
                "or a forward ran with grad enabled and no backward, so DDP is "
                "waiting for a backward pass. For the latter, run non-training "
                "forwards under torch.no_grad(), or detach right after a training "
                "step."
            ) from e
