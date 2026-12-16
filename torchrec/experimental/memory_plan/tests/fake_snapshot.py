#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Any

from torchrec.experimental.memory_plan.read_snapshot import STEP_MARKER

MIB: int = 1 << 20
# Address of the resident block, far above the trace's allocations.
RESIDENT_ADDRESS: int = 1 << 40


class FakeSnapshot:
    """Builds a snapshot in the format of ``torch.cuda.memory._snapshot()``."""

    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self.annotations: list[dict[str, Any]] = []
        self.time = 0
        self.next_addr = 0
        self.sizes: dict[int, int] = {}

    def event(self, action: str, addr: int, size: int, stream: int = 0) -> None:
        self.time += 1
        self.trace.append(
            {
                "action": action,
                "addr": addr,
                "size": size,
                "stream": stream,
                "time_us": self.time,
            }
        )

    def alloc(self, size: int, stream: int = 0) -> int:
        self.next_addr += size
        self.sizes[self.next_addr] = size
        self.event("alloc", self.next_addr, size, stream)
        return self.next_addr

    def free(self, addr: int) -> None:
        self.event("free_requested", addr, self.sizes[addr])
        self.event("free_completed", addr, self.sizes.pop(addr))

    def segment(self, action: str, size: int) -> None:
        self.event(action, 0, size)

    def end_step(self, marker: str = STEP_MARKER) -> None:
        self.time += 1
        self.annotations.append(
            {"device": 0, "name": marker, "stage": "END", "time_us": self.time}
        )

    def step(
        self,
        a: int = 4 * MIB,
        b: int = 2 * MIB,
        c: int = 4 * MIB,
        extra: int = 0,
        early_free_b: bool = False,
    ) -> None:
        """A lives until C is allocated, B until C is freed, C to the end.

        ``extra`` adds a request of that size after A; ``early_free_b`` frees B
        before C is allocated.
        """
        addr_a = self.alloc(a)
        addr_extra = self.alloc(extra) if extra else None
        addr_b = self.alloc(b)
        self.free(addr_a)
        if early_free_b:
            self.free(addr_b)
        addr_c = self.alloc(c)
        if not early_free_b:
            self.free(addr_b)
        self.free(addr_c)
        if addr_extra is not None:
            self.free(addr_extra)
        self.end_step()

    def snapshot(self, resident: int = 0, reserved: int = 0) -> dict[str, Any]:
        """``resident`` bytes stay allocated at the end; ``reserved`` is reserved."""
        blocks = [{"size": resident, "state": "active_allocated"}] if resident else []
        return {
            "device_traces": [self.trace],
            "external_annotations": self.annotations,
            "segments": [
                {
                    "device": 0,
                    "address": RESIDENT_ADDRESS,
                    "total_size": max(reserved, resident),
                    "blocks": blocks,
                }
            ],
        }
