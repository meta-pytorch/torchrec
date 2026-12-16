#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The saved plan: a ``MemoryPlan`` in one JSON file, so a later run can
reuse it instead of learning its own.

The file holds the plan's columns (one entry per position), its arena and
smallest planned request, the match tolerance the arena applies (learning knows
it; the plan itself doesn't), and whatever the writer adds about the run (the
planner adds its fingerprint, period and expected footprint)::

    {"tolerance": 0.05, "arena": 6291456, "min_size": 1048576,
     "sizes": [...], "slots": [...], "offsets": [...], "lives": [...],
     "fingerprint": {...}, "steps_per_period": 1, "expected_footprint": 8388608}

A job never reads this file to serve a plan: the planner hands plans to the
allocator in memory.
"""

from __future__ import annotations

import contextlib
import json
import os
from typing import Any, NamedTuple

from .planner import MemoryPlan

__all__ = ["read_plan", "SavedPlan", "write_plan"]

_COLUMNS: tuple[str, ...] = ("sizes", "slots", "offsets", "lives")
_PLAN_KEYS: frozenset[str] = frozenset((*_COLUMNS, "tolerance", "arena", "min_size"))


class SavedPlan(NamedTuple):
    plan: MemoryPlan
    tolerance: float
    metadata: dict[str, Any]  # what the writer added


def write_plan(
    path: str,
    plan: MemoryPlan,
    tolerance: float,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write ``plan`` (and ``metadata``, which must be JSON) to ``path``.

    Written to a temporary file and renamed, so a reader never sees half a plan.
    """
    extra = dict(metadata or {})
    clash = _PLAN_KEYS & extra.keys()
    if clash:
        raise ValueError(f"metadata can't override plan keys {sorted(clash)}")
    text = json.dumps(
        {
            "tolerance": tolerance,
            "arena": plan.arena,
            "min_size": plan.min_size,
            **{c: list(getattr(plan, c)) for c in _COLUMNS},
            **extra,
        }
    )
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def read_plan(path: str) -> SavedPlan:
    """Read a plan written by ``write_plan``."""
    with open(path) as f:
        saved = json.load(f)
    if not isinstance(saved, dict) or not _PLAN_KEYS <= saved.keys():
        raise ValueError(f"not a memory plan file: {path}")
    n = len(saved["sizes"])
    if any(len(saved[c]) != n for c in _COLUMNS):
        raise ValueError(f"memory plan columns differ in length: {path}")
    plan = MemoryPlan(
        sizes=saved["sizes"],
        slots=saved["slots"],
        offsets=saved["offsets"],
        arena=saved["arena"],
        min_size=saved["min_size"],
        lives=saved["lives"],
    )
    metadata = {k: v for k, v in saved.items() if k not in _PLAN_KEYS}
    return SavedPlan(plan, float(saved["tolerance"]), metadata)
