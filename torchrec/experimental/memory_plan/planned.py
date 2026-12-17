#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Serves a memory plan from the forwarding allocator's arena.

Install the forwarding allocator (``torchrec.experimental.memory_plan.forwarding.install``)
before anything touches CUDA, then load a plan. Planned allocations come from
the arena; everything else, and every request the plan declines, is served by
the wrapped caching allocator.
"""

from . import forwarding
from .planner import MemoryPlan

STATS: tuple[str, ...] = (
    "hits",
    "hit_bytes",
    "unplanned",
    "misses",
    "overlaps",
    "locks",
    "resyncs",
    "arena_bytes",
    "refits",
    "stream_waits",
    "lends",
    "arena_mapped",
    "orphan_mapped",
    "requests",
    "live_bytes",
    "deferred_frees",
    "release_calls",
)


class PlannedPool:
    """The backend ``MemoryPlanManager`` loads plans into: the forwarding allocator."""

    def load_plan(
        self,
        plan: MemoryPlan,
        tolerance: float,
        aligned: bool = True,
        oob_fit: bool = False,
        verify_only: bool = False,
        log: bool = False,
    ) -> None:
        """Serve ``plan`` on the current device, matching request sizes within
        ``tolerance``.

        ``plan`` must have a lifetime per position: a request the plan places
        elsewhere (or, with ``oob_fit``, one outside it) is fitted around the
        slots of the positions still to come within its lifetime."""
        forwarding.ops().plan_load(
            list(plan.sizes),
            list(plan.slots),
            list(plan.offsets),
            list(plan.lives),
            plan.arena,
            plan.min_size,
            tolerance,
            aligned,
            oob_fit,
            verify_only,
            log,
        )

    def boundary(self) -> None:
        forwarding.ops().plan_boundary()

    def disable(self) -> None:
        forwarding.ops().plan_disable()

    def stats(self) -> dict[str, int]:
        return dict(zip(STATS, forwarding.ops().plan_stats()))

    def footprint_adjustment(self) -> int:
        """Bytes to add to torch.cuda reserved reads: none, the wrapper
        already reports the arena in the device stats."""
        return 0

    def min_size(self) -> int:
        return forwarding.ops().plan_min_size()

    def large_handles(self) -> int:
        """64 MiB handles the arena has mapped (the rest uses 2 MiB handles)."""
        return forwarding.ops().plan_large_handles()

    def release_idle(self) -> int:
        return forwarding.ops().plan_release_idle()

    def dump_log(self, path: str) -> int:
        return forwarding.ops().plan_log_dump(path)
