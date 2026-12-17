#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Where :class:`.plan_manager.MemoryPlanManager` reads the trace it learns from, and how it
computes the plan off the training thread."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import multiprocessing
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any, cast, NamedTuple, Protocol

import torch

from .planner import MemoryPlan

logger: logging.Logger = logging.getLogger(__name__)


class Learned(NamedTuple):
    """A plan computed off the training thread, with what saving it needs."""

    plan: MemoryPlan
    unplanned_peak: int  # peak of the requests the plan leaves to the normal pool
    fingerprint: dict[str, Any]


# (plan or None, error traceback or None, planner attributes a learning
# subprocess wrote and sends back).
LearnResult = tuple[Learned | None, str | None, dict[str, Any]]


class LearningSource(Protocol):
    """Where :class:`.plan_manager.MemoryPlanManager` reads the allocation trace it learns
    from, in the format of ``torch.cuda.memory._snapshot()``."""

    def start(self) -> bool:
        """Start recording unless a recording is on; True if this call started it."""
        ...

    def snapshot(self) -> dict[str, Any]:
        """The trace recorded so far."""
        ...

    def stop(self) -> None:
        """Stop the recording this source started."""
        ...


class MemoryHistorySource:
    """The caching allocator's memory history (``torch.cuda.memory``)."""

    def start(self) -> bool:
        if torch._C._cuda_isHistoryEnabled():
            return False
        torch.cuda.memory._record_memory_history(
            enabled="all", context=None, max_entries=2_000_000, clear_history=True
        )
        return True

    def snapshot(self) -> dict[str, Any]:
        return cast(dict[str, Any], torch.cuda.memory._snapshot())

    def stop(self) -> None:
        torch.cuda.memory._record_memory_history(enabled=None)


@dataclasses.dataclass(frozen=True)
class _LearnInputs:
    """What learning reads from the device, taken when the recording ends, so the
    plan can then be computed off the training thread."""

    device: int
    reserved: int  # reserved memory when the snapshot was taken
    allocated: int
    orphan: int  # bytes still mapped in turned-off arenas
    live_level: int  # reserved minus orphan, read at the same time
    cap: int | None  # per-process memory cap, if one is set
    switch_on_limit: int
    fingerprint: dict[str, Any]


class _Cancel:
    """Lets the training thread abandon a learning thread: once ``cancel()``
    returns, the thread's result is dropped."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    def __enter__(self) -> bool:
        """Holds off ``cancel()``; True if it was already called."""
        self._lock.acquire()
        return self._cancelled

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


# Computes the plan on a thread: (snapshot, inputs) -> plan or None.
ThreadLearn = Callable[[dict[str, Any], _LearnInputs], Learned | None]
# Computes the plan in a subprocess: (planner state, snapshot, inputs) ->
# (plan, attributes written, error). Must be a module-level function.
SubprocessLearn = Callable[
    [dict[str, Any], dict[str, Any], _LearnInputs],
    tuple[Learned | None, dict[str, Any], str | None],
]


class BackgroundLearning:
    """One plan computation at a time off the training thread.

    It runs in a spawned subprocess, so its pure Python doesn't hold the
    training process's GIL, or on a thread if the subprocess can't start or
    dies. The plan comes back in memory; nothing is written to disk.
    """

    def __init__(self, in_subprocess: bool, timeout_s: float | None) -> None:
        self.in_subprocess = in_subprocess
        self.timeout_s = timeout_s
        self._started = 0.0  # time.monotonic() when the current run began
        self._pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._future: concurrent.futures.Future[Any] | None = None
        # (snapshot, inputs) of the subprocess run, to retry on a thread.
        self._args: tuple[dict[str, Any], _LearnInputs] | None = None
        self._learn: ThreadLearn | None = None
        self._thread: threading.Thread | None = None
        # Set when the thread's result is no longer wanted.
        self._cancel: _Cancel | None = None
        self._result: LearnResult | None = None

    def start(
        self,
        snapshot: dict[str, Any],
        inputs: _LearnInputs,
        learn: ThreadLearn,
        learn_in_subprocess: SubprocessLearn,
        state: dict[str, Any],
    ) -> None:
        """Starts computing a plan; ``state`` is what ``learn_in_subprocess`` gets
        of the plan manager."""
        self._result = None
        self._started = time.monotonic()
        self._learn = learn
        if self.in_subprocess and self._submit(
            learn_in_subprocess, state, snapshot, inputs
        ):
            return
        self._start_thread(snapshot, inputs)

    def poll(self) -> LearnResult | None:
        """The run's result once it is done; None while it runs."""
        if self._future is not None:
            if not self._collect():
                return None
        else:
            assert self._thread is not None
            if self._thread.is_alive():
                return None
            self._thread.join()
            self._thread = None
        result, self._result = self._result, None
        assert result is not None
        return result

    def timed_out(self) -> bool:
        return (
            self.timeout_s is not None
            and time.monotonic() - self._started > self.timeout_s
        )

    def stop(self) -> None:
        """Abandons the run."""
        if self._cancel is not None:
            self._cancel.cancel()
            self._cancel = None
        self._thread = None
        self._result = None
        self._args = None
        self._terminate()
        self._close_pool()

    def _submit(
        self,
        learn_in_subprocess: SubprocessLearn,
        state: dict[str, Any],
        snapshot: dict[str, Any],
        inputs: _LearnInputs,
    ) -> bool:
        """Starts learning in a spawned subprocess; False if it can't start."""
        try:
            self._pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            )
            self._future = self._pool.submit(
                learn_in_subprocess, state, snapshot, inputs
            )
        except (OSError, RuntimeError, ValueError) as e:
            logger.warning(
                "memory plan: can't learn in a subprocess (%r), using a thread", e
            )
            self._close_pool()
            return False
        self._args = (snapshot, inputs)
        return True

    def _terminate(self) -> None:
        """Stops a learning subprocess that is still running (shutdown() alone
        leaves it holding a core and a copy of the snapshot)."""
        pool = self._pool
        if pool is None:
            return
        terminate = getattr(pool, "terminate_workers", None)  # Python 3.14+
        if terminate is not None:
            terminate()
            return
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            proc.terminate()

    def _close_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._pool = None
        self._future = None

    def _start_thread(self, snapshot: dict[str, Any], inputs: _LearnInputs) -> None:
        # A fallback from the subprocess gets its own timeout.
        self._started = time.monotonic()
        cancel = _Cancel()
        self._cancel = cancel
        learn = self._learn
        assert learn is not None

        def run() -> None:
            try:
                learned = learn(snapshot, inputs)
            except Exception:  # reported on the training thread, which stops planning
                learned, error = None, traceback.format_exc()
            else:
                error = None
            # Timed out or closed: nothing waits for the result.
            with cancel as cancelled:
                if not cancelled:
                    self._result = (learned, error, {})

        self._thread = threading.Thread(
            target=run, name="memory-plan-learn", daemon=True
        )
        self._thread.start()

    def _collect(self) -> bool:
        """Takes the subprocess's result once it is done (falling back to a
        thread if the subprocess failed); False while it is still running."""
        future = self._future
        assert future is not None
        if not future.done():
            return False
        assert self._args is not None
        snapshot, inputs = self._args
        self._args = None
        try:
            learned, updates, error = future.result()
        except Exception as e:  # the subprocess died or couldn't import: retry here
            logger.warning(
                "memory plan: learning subprocess failed (%r), using a thread", e
            )
            self._close_pool()
            self._start_thread(snapshot, inputs)
            return False
        self._close_pool()
        self._result = (
            (None, error, {}) if error is not None else (learned, None, updates)
        )
        return True
