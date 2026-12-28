#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""MemoryPlanManager end to end on a GPU: learn in the job, serve from the
forwarding allocator, and match the plan learned again from the snapshot the
job recorded.

The forwarding allocator must be installed before CUDA initializes, so every
case runs in a fresh spawned process.
"""

import functools
import multiprocessing
import os
import queue as queue_module
import tempfile
import time
import traceback
import unittest
from collections.abc import Callable
from typing import Any
from unittest import mock

import torch
from torchrec.experimental.memory_plan import forwarding
from torchrec.experimental.memory_plan.plan_file import read_plan
from torchrec.experimental.memory_plan.plan_manager import MemoryPlanManager
from torchrec.experimental.memory_plan.planner import MemoryPlan

MIB: int = 1 << 20
SIZES_MIB: tuple[int, ...] = (64, 24, 128, 16, 96, 40, 160, 32)
PLANNER_ARGS: dict[str, Any] = {
    "start_after": 10,
    "learn_steps": 3,
    "spare_periods": 1,
    "min_size": 8 * MIB,
    "check_periods": 3,
    "stop_recording": False,
    # The test spies on _learn in this process, and its toy steps save little.
    "learn_in_subprocess": False,
    "min_saving": 0.0,
}


def _run_child(body: Callable[[], None], queue: "multiprocessing.Queue[str]") -> None:
    try:
        result = forwarding.install()
        if result != forwarding.InstallResult.INSTALLED:
            raise AssertionError(f"install returned {result!r}")
        body()
        queue.put("")
    except BaseException:  # noqa: B036 report every child failure to the parent
        queue.put(traceback.format_exc())


def _child_result(proc: multiprocessing.process.BaseProcess, queue: Any) -> str:
    """The child's error text ("" if it passed); a child that dies without
    reporting (e.g. a segfault) is an error, not a 600 s queue timeout."""
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            return queue.get(timeout=5)
        except queue_module.Empty:
            if not proc.is_alive():
                try:
                    return queue.get(timeout=1)
                except queue_module.Empty:
                    return f"child exited with code {proc.exitcode} without a result"
    return "child timed out"


def _in_fresh_process(body: Callable[[], None]) -> str:
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_run_child, args=(body, queue))
    proc.start()
    error = _child_result(proc, queue)
    proc.join(timeout=60)
    return error


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _step() -> torch.Tensor:
    acc = torch.zeros(1024, device="cuda")
    live = []
    for k, mib in enumerate(SIZES_MIB):
        live.append(torch.full((mib * MIB // 4,), float(k + 1), device="cuda"))
        if len(live) > 3:
            acc += live.pop(0)[:1024]
    for x in live:
        acc += x[:1024]
    return acc


def _saved_fields(plan: Any) -> tuple[Any, ...]:
    """What a saved plan keeps of a ``MemoryPlan``."""
    columns = (plan.sizes, plan.slots, plan.offsets, plan.lives)
    return (plan.arena, plan.min_size, *(list(c) for c in columns))


def _learn_serve_and_match_the_snapshot_plan(background: bool) -> None:
    torch.cuda.memory._record_memory_history(
        enabled="all", context=None, max_entries=2_000_000
    )
    captured: dict[str, Any] = {}
    learn = MemoryPlanManager._learn

    def spy(
        self: MemoryPlanManager,
        snapshot: dict[str, Any],
        reserved: int | None = None,
        inputs: Any = None,
    ) -> Any:
        captured["snapshot"] = snapshot
        return learn(self, snapshot, reserved, inputs)

    with tempfile.TemporaryDirectory() as tmp:
        saved = os.path.join(tmp, "plan.json")
        planner = MemoryPlanManager(
            save_plan=saved, background_learn=background, **PLANNER_ARGS
        )
        expected = _step()
        torch.cuda.synchronize()
        states = []
        with mock.patch.object(MemoryPlanManager, "_learn", spy):
            for _ in range(PLANNER_ARGS["start_after"] + 9):
                out = _step()
                torch.cuda.synchronize()
                _check(torch.equal(out, expected), "a planned step changed the result")
                planner.step()
                states.append(planner.state)
                if planner.state == "learning":
                    assert planner._background._thread is not None
                    planner._background._thread.join()  # the next step boundary applies it
        # In the background the step that ends the recording only starts learning.
        _check(
            ("learning" in states) == background,
            f"states {states} with background_learn={background}",
        )
        _check(
            planner.state == "active",
            f"plan not active: {planner.state} {planner.disable_reason}",
        )
        stats = planner.stats()
        _check(stats["hits"] > 0, f"no planned allocations: {stats}")
        _check(stats["misses"] == 0, f"misses: {stats}")

        from_snapshot = MemoryPlanManager(**PLANNER_ARGS)
        learned = from_snapshot._learn(captured["snapshot"])
        _check(learned is not None, "learning from the snapshot found no plan")
        assert learned is not None
        in_job = read_plan(saved).plan
        again = learned.plan
        _check(
            _saved_fields(in_job) == _saved_fields(again),
            f"in-job plan {in_job} differs from the snapshot plan {again}",
        )
        _check(
            stats["arena_bytes"] == in_job.arena,
            f"arena {stats['arena_bytes']} != {in_job.arena}",
        )
    torch.cuda.memory._record_memory_history(enabled=None)


def _learns_in_a_subprocess_while_training_goes_on() -> None:
    """The plan is computed in a spawned subprocess (no CUDA there) and loaded
    at a later step boundary; training steps keep running meanwhile."""
    torch.cuda.memory._record_memory_history(
        enabled="all", context=None, max_entries=2_000_000
    )
    args: dict[str, Any] = {**PLANNER_ARGS, "learn_in_subprocess": True}
    planner = MemoryPlanManager(background_learn=True, **args)
    expected = _step()
    torch.cuda.synchronize()
    learning_steps = 0
    deadline = time.monotonic() + 300  # spawning and importing torch takes a while
    while time.monotonic() < deadline:
        out = _step()
        torch.cuda.synchronize()
        _check(torch.equal(out, expected), "a planned step changed the result")
        planner.step()
        learning_steps += planner.state == "learning"
        if planner.state in ("active", "disabled") and learning_steps:
            break
    for _ in range(4):  # planned steps
        _check(torch.equal(_step(), expected), "a planned step changed the result")
        planner.step()
    _check(
        planner._background._thread is None, "learned on a thread, not in a subprocess"
    )
    _check(learning_steps > 0, "never learned in the background")
    _check(
        planner.state == "active",
        f"plan not active: {planner.state} {planner.disable_reason}",
    )
    _check(planner.stats()["hits"] > 0, f"no planned allocations: {planner.stats()}")
    torch.cuda.memory._record_memory_history(enabled=None)


def _load_without_wrapper_is_refused() -> None:
    planner = MemoryPlanManager(**PLANNER_ARGS)
    with mock.patch.object(forwarding, "is_installed", return_value=False):
        try:
            planner._load(MemoryPlan([], [], [], 0, 0), 0.0)
        except RuntimeError as e:
            _check("forwarding allocator" in str(e), str(e))
            return
    raise AssertionError(
        "loading a plan without the forwarding allocator was not refused"
    )


class PlannerGpuTest(unittest.TestCase):
    maxDiff: int | None = None

    def setUp(self) -> None:
        if not (torch.cuda.is_available() and forwarding.available()):
            self.skipTest(
                "needs CUDA and TorchRec's native memory plan extension, which "
                "the open-source build doesn't compile yet"
            )

    def test_learn_serve_and_match_the_snapshot_plan(self) -> None:
        for background in (True, False):
            with self.subTest(background=background):
                self.assertEqual(
                    _in_fresh_process(
                        functools.partial(
                            _learn_serve_and_match_the_snapshot_plan, background
                        )
                    ),
                    "",
                )

    def test_learns_in_a_subprocess_while_training_goes_on(self) -> None:
        self.assertEqual(
            _in_fresh_process(_learns_in_a_subprocess_while_training_goes_on), ""
        )

    def test_load_without_wrapper_is_refused(self) -> None:
        self.assertEqual(_in_fresh_process(_load_without_wrapper_is_refused), "")
