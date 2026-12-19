#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""The planned arena's virtual-memory layer, mapped directly on a GPU."""

import unittest

import torch
from torchrec.experimental.memory_plan import forwarding

MIB: int = 1 << 20


def _map(nbytes: int, reject: int = 0) -> tuple[int, int, int, int]:
    """(reserved, bytes mapped, 64 MiB handles mapped, 64 MiB handles left
    after unmapping) for one arena of ``nbytes``."""
    torch.empty(1, device="cuda")
    forwarding.ops().test_reject_large_access(reject)
    try:
        reserved, mapped, large, left = forwarding.ops().test_virtual_arena(nbytes)
    finally:
        forwarding.ops().test_reject_large_access(0)
    return reserved, mapped, large, left


@unittest.skipUnless(
    torch.cuda.is_available() and forwarding.available(),
    "needs a GPU and TorchRec's native memory plan extension, which the "
    "open-source build doesn't compile yet",
)
class VirtualArenaTest(unittest.TestCase):
    def test_maps_whole_slots_with_64_mib_handles(self) -> None:
        self.assertEqual(_map(128 * MIB), (1, 128 * MIB, 2, 0))

    def test_maps_a_partial_slot_with_2_mib_handles(self) -> None:
        # ROCm maps the tail with a whole 64 MiB handle: mixing sizes in one
        # range is refused access there.
        tail = (64 if torch.version.hip else 2) * MIB
        large = 3 if torch.version.hip else 2
        self.assertEqual(_map(130 * MIB), (1, 128 * MIB + tail, large, 0))

    def test_retries_rejected_access_with_device_access_only(self) -> None:
        self.assertEqual(_map(128 * MIB, reject=1), (1, 128 * MIB, 2, 0))

    def test_falls_back_to_2_mib_handles_when_access_is_rejected(self) -> None:
        self.assertEqual(_map(128 * MIB, reject=2), (1, 128 * MIB, 0, 0))
