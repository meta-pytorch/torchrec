#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Replay a memory snapshot's allocations through the CUDA caching allocator.

Re-issues every allocation and free of a recorded job (same sizes, order and
streams) without the model, so the peak memory the allocator reserves measures
how an allocator configuration copes with that job's fragmentation, in seconds
instead of a training run. Allocator settings come from
``PYTORCH_CUDA_ALLOC_CONF`` as usual.

Blocks allocated before recording started (parameters, optimizer state) have no
allocation event; they are allocated first, in address order. Frees are replayed
when they completed, after other streams finished with the memory, so the
allocator sees the same free blocks as the job did. Each recorded stream gets
its own CUDA stream.

The snapshot is the pickle ``torch.cuda.memory._snapshot()`` writes after
``torch.cuda.memory._record_memory_history()`` (e.g. a benchmark's
``--memory_snapshot``). Steps are split at the END of a ``record_function``
marker when one is given; record annotations for that.

Usage::

    python -m torchrec.utils.memory_snapshot_replay \
        snapshot.pickle --scale 0.5 --marker "## zero_grad ##"
"""

import argparse
import dataclasses
import json
import pickle
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch

_GIB: float = float(1 << 30)


def _step_ends(snapshot: dict[str, Any], device: int, marker: str | None) -> list[int]:
    """END times of ``marker`` inside the trace window (none without a marker)."""
    trace = snapshot["device_traces"][device]
    if marker is None or not trace:
        return []
    t_first, t_last = trace[0]["time_us"], trace[-1]["time_us"]
    # Annotations can cover the whole job while the trace keeps only its tail.
    return sorted(
        a["time_us"]
        for a in snapshot.get("external_annotations", [])
        if a["device"] == device
        and a["name"] == marker
        and a["stage"] == "END"
        and t_first <= a["time_us"] <= t_last
    )


def recorded_peak_reserved(snapshot: dict[str, Any], device: int) -> int:
    """Highest memory the recorded job reserved over the trace.

    Reserved memory is known only at the snapshot; segment events walked back
    from there give it at every point of the trace.
    """
    reserved = sum(
        seg["total_size"]
        for seg in snapshot.get("segments", [])
        if seg["device"] == device
    )
    peak = reserved
    for e in reversed(snapshot["device_traces"][device]):
        if e["action"] in ("segment_alloc", "segment_map"):
            reserved -= e["size"]
        elif e["action"] in ("segment_free", "segment_unmap"):
            reserved += e["size"]
        peak = max(peak, reserved)
    return peak


def preexisting_blocks(
    snapshot: dict[str, Any], device: int
) -> list[tuple[int, int, int]]:
    """(address, size, stream) of the blocks allocated before the trace starts.

    These are the blocks the trace frees without allocating them, and the blocks
    still in use at the end (allocated, or freed while other streams still use
    them) that the trace never allocated, in address order.
    """
    allocated: set[int] = set()
    blocks: dict[int, tuple[int, int]] = {}
    for e in snapshot["device_traces"][device]:
        if e["action"] == "alloc":
            allocated.add(e["addr"])
        elif e["action"] == "free_completed":
            if e["addr"] in allocated:
                allocated.discard(e["addr"])
            else:
                blocks[e["addr"]] = (e["size"], e.get("stream") or 0)
    for seg in snapshot.get("segments", []):
        if seg["device"] != device:
            continue
        addr = seg["address"]
        for block in seg["blocks"]:
            if (
                block["state"] in ("active_allocated", "active_pending_free")
                and addr not in allocated
            ):
                blocks[addr] = (block["size"], seg.get("stream") or 0)
            addr += block["size"]
    return [(addr, size, stream) for addr, (size, stream) in sorted(blocks.items())]


@dataclass
class ReplayResult:
    """Memory of a replay, in bytes at the recorded scale.

    Attributes:
        peak_reserved: peak memory the allocator reserved during the replay.
        peak_allocated: peak memory the replay's own tensors held; memory the
            process had already allocated is left out.
        recorded_peak_reserved: peak memory the recorded job reserved over the
            trace, for comparison.
        peak_reserved_by_step: peak reserved within each step (between ``marker``
            boundaries), starting with the part of the trace before the first one;
            a single entry without a marker.
        alloc_retries: allocations that freed the cache and retried.
        ooms: allocations that failed.
    """

    peak_reserved: int
    peak_allocated: int
    recorded_peak_reserved: int
    peak_reserved_by_step: list[int]
    alloc_retries: int
    ooms: int


def replay(  # noqa: C901
    snapshot: dict[str, Any],
    device: int = 0,
    scale: float = 1.0,
    marker: str | None = None,
    empty_cache_after: Collection[int] = (),
) -> ReplayResult:
    """Replay the trace of ``device`` on the current CUDA device.

    ``scale`` multiplies every size, so traces larger than the local GPU fit;
    results are divided back by it. ``empty_cache_after`` lists steps (1-based)
    after which to release the allocator's cache.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    dev = torch.device("cuda", torch.cuda.current_device())
    live: dict[int, torch.Tensor] = {}
    streams: dict[int, torch.cuda.Stream] = {}

    def alloc(addr: int, size: int, stream: int | None) -> None:
        if not stream:
            target = torch.cuda.default_stream(dev)
        else:
            if stream not in streams:
                streams[stream] = torch.cuda.Stream(dev)
            target = streams[stream]
        with torch.cuda.stream(target):
            live[addr] = torch.empty(
                max(1, int(size * scale)), dtype=torch.uint8, device=dev
            )

    ends = _step_ends(snapshot, device, marker)
    outside = sorted(n for n in empty_cache_after if not 0 < n <= len(ends))
    if outside:
        raise ValueError(
            f"empty_cache_after steps {outside} are outside the trace's steps 1..{len(ends)}"
        )
    release_at = {ends[n - 1] for n in empty_cache_after}
    step_peaks: list[int] = []
    # Blocks from before the trace that don't fit (the stats are reset after them).
    early_ooms = 0
    # Resetting the peak stats keeps what the process already holds in them.
    held_before = torch.cuda.memory_allocated(dev)
    try:
        for addr, size, stream in preexisting_blocks(snapshot, device):
            try:
                alloc(addr, size, stream)
            except torch.OutOfMemoryError:
                early_ooms += 1
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.reset_accumulated_memory_stats(dev)
        step_peak = torch.cuda.memory_reserved(dev)
        for e in snapshot["device_traces"][device]:
            while len(step_peaks) < len(ends) and e["time_us"] >= ends[len(step_peaks)]:
                if ends[len(step_peaks)] in release_at:
                    torch.cuda.empty_cache()
                step_peaks.append(step_peak)
                step_peak = torch.cuda.memory_reserved(dev)
            if e["action"] == "alloc":
                try:
                    alloc(e["addr"], e["size"], e.get("stream"))
                except torch.OutOfMemoryError:
                    # Counted in the allocator's num_ooms; its free finds nothing.
                    pass
                step_peak = max(step_peak, torch.cuda.memory_reserved(dev))
            elif e["action"] == "free_completed":
                live.pop(e["addr"], None)
        step_peaks.append(step_peak)
        torch.cuda.synchronize(dev)
        stats = torch.cuda.memory_stats(dev)
    finally:
        live.clear()
        torch.cuda.empty_cache()
    return ReplayResult(
        peak_reserved=int(stats["reserved_bytes.all.peak"] / scale),
        peak_allocated=int((stats["allocated_bytes.all.peak"] - held_before) / scale),
        recorded_peak_reserved=recorded_peak_reserved(snapshot, device),
        peak_reserved_by_step=[int(p / scale) for p in step_peaks],
        alloc_retries=stats.get("num_alloc_retries", 0),
        ooms=stats.get("num_ooms", 0) + early_ooms,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("snapshot", help="pickle from torch.cuda.memory._snapshot()")
    parser.add_argument("--device", type=int, default=0, help="device trace to replay")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument(
        "--marker",
        help="record_function name whose END marks a step boundary",
    )
    parser.add_argument(
        "--empty-cache-after",
        type=int,
        action="append",
        default=[],
        help="release the cache after this step (1-based; repeatable)",
    )
    parser.add_argument(
        "--cap-gib",
        type=float,
        help="cap the memory the process may use, in GiB at the recorded scale",
    )
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)

    with open(args.snapshot, "rb") as f:
        # Snapshots are local files written by torch.cuda.memory._snapshot(),
        # which only exist as pickles.
        # @lint-ignore PYTHONPICKLEISBAD
        snapshot = pickle.load(f)
    if args.cap_gib:
        total = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.cap_gib * _GIB * args.scale / total)
        )
    result = replay(
        snapshot, args.device, args.scale, args.marker, args.empty_cache_after
    )
    if args.json:
        print(json.dumps(dataclasses.asdict(result)))
        return
    print(
        f"replay: peak reserved {result.peak_reserved / _GIB:.2f} GiB, "
        f"peak allocated {result.peak_allocated / _GIB:.2f} GiB, "
        f"{result.alloc_retries} retries, {result.ooms} OOMs\n"
        f"recorded job: peak reserved {result.recorded_peak_reserved / _GIB:.2f} GiB"
    )


if __name__ == "__main__":
    main()
