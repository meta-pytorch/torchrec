#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

"""Unified metrics type for sync and async metric access.

Thread safety: ``_data``, ``_resolved`` and ``_future`` are guarded by
``_lock``, which is never held across ``Future.result()`` or user callbacks.
"""

import logging
import threading
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from typing import Any, Callable

import torch

logger: logging.Logger = logging.getLogger(__name__)


def device_supports_async(device: torch.device) -> bool:
    """Check if a device supports non-blocking async transfers (CUDA events)."""
    return device.type == "cuda"


# Dedicated per-device CUDA stream pool for metric DtoH transfers, so ZORM
# transfers do not serialize with training kernels (and NCCL collectives,
# and main-thread pageable DtoH) on the default stream. Lazily created on
# first use, lives for process lifetime. ZORM has a single update worker
# and a single compute worker per module, so one stream per device suffices.
_metric_dtoh_streams: dict[torch.device, torch.cuda.Stream] = {}


def _get_metric_dtoh_stream(device: torch.device) -> torch.cuda.Stream:
    # Fast path: already initialized.
    stream = _metric_dtoh_streams.get(device)
    if stream is not None:
        return stream
    # Slow path: create-and-publish. Explicit `device=device` so the stream
    # is bound to the source tensors' device regardless of the caller's
    # current device context. setdefault makes insertion atomic under CPython's
    # GIL so concurrent first-time callers from the update- and compute-worker
    # threads agree on a single canonical stream; the losing stream is dropped.
    new_stream = torch.cuda.Stream(device=device)
    return _metric_dtoh_streams.setdefault(device, new_stream)


def transfer_tensors_to_cpu(
    tensors: dict[str, Any],
) -> tuple[dict[str, Any], torch.cuda.Event | None]:
    """Transfer GPU tensors to pinned CPU using non-blocking copies on a
    dedicated CUDA stream.

    Two changes from the default `.to("cpu", non_blocking=True)` pattern:

    1. Issues the copies on a dedicated per-device CUDA stream rather than
       the caller's current stream. The caller's current stream is normally
       the default training stream, where ZORM's large DtoH would queue
       behind training kernels and block any subsequent operation submitted
       there (training kernels, NCCL collectives, main-thread pageable DtoH).
       The dedicated stream is independent, so ZORM transfers run in parallel.
    2. Allocates pinned CPU destinations so cudaMemcpyAsync is truly async
       on the host (no staging buffer wait on the caller side).

    `wait_stream(producer_stream)` preserves the data-dependency on the
    producer's last write to the source tensors before the transfer starts.

    Returns the CPU tensor dict and a CUDA event recorded on the dedicated
    stream that tracks completion. For CPU-only inputs, returns the dict
    as-is with None event. Only CUDA tensors are transferred; CPU tensors and
    non-tensor values are passed through unchanged. CUDA tensors are assumed to
    share a single device.
    """
    source_device: torch.device | None = None
    for v in tensors.values():
        if isinstance(v, torch.Tensor) and v.device.type == "cuda":
            source_device = v.device
            break
    if source_device is None:
        return tensors, None

    dtoh_stream = _get_metric_dtoh_stream(source_device)

    with torch.cuda.device(source_device):
        # Make our transfer wait for the producer's pending writes to drain
        # (the producer is whatever stream the source tensors were last
        # written on, typically the default training stream).
        dtoh_stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(dtoh_stream):
            cpu_tensors: dict[str, Any] = {}
            for k, v in tensors.items():
                if isinstance(v, torch.Tensor) and v.device == source_device:
                    dst = torch.empty(
                        v.shape, dtype=v.dtype, device="cpu", pin_memory=True
                    )
                    dst.copy_(v, non_blocking=True)
                    # The source was allocated on the producer stream; the
                    # caching allocator would otherwise recycle its memory as
                    # soon as the producer stream frees it, racing our in-flight
                    # async copy on dtoh_stream. record_stream holds the block
                    # until dtoh_stream passes this point. record_stream is only
                    # implemented for CUDA/MTIA, so skip it for tensors already
                    # on CPU (a mixed CPU/CUDA input dict would otherwise raise
                    # NotImplementedError: aten::record_stream on the CPU backend).
                    if v.is_cuda:
                        v.record_stream(dtoh_stream)
                    cpu_tensors[k] = dst
                else:
                    cpu_tensors[k] = v
            event = torch.cuda.Event()
            event.record()

    return cpu_tensors, event


class DeferrableMetrics(Mapping[str, Any]):
    """
    Metrics container that wraps either a resolved dict or a pending Future.

    Provides a unified interface for both sync and async metric access:
    - subscribe(callback): async access, always works
    - resolve(): sync access, blocks if backed by Future
    - update(other): deferred merge
    - is_resolved(): check without blocking

    Implements Mapping[str, Any] so it is a drop-in replacement for
    Dict[str, MetricValue] at both type and runtime level. Dict-style
    access (__getitem__, __iter__, __len__) calls resolve() internally.
    """

    _warned: bool = False

    def __init__(
        self,
        inner: dict[str, Any] | Future[dict[str, Any]],
    ) -> None:
        self._lock: threading.Lock = threading.Lock()
        if isinstance(inner, Future):
            self._future: Future[dict[str, Any]] | None = inner
            self._data: dict[str, Any] = {}
            self._resolved: bool = False
        else:
            self._future = None
            self._data = dict(inner)
            self._resolved = True

    def _warn_sync_access(self) -> None:
        """Log a warning once per process when dict-style access
        triggers resolve() on a Future-backed instance."""
        if not DeferrableMetrics._warned:
            DeferrableMetrics._warned = True
            logger.warning(
                "DeferrableMetrics: synchronous dict-style access "
                "is blocking on a Future. Use .subscribe() for async access.",
            )

    def subscribe(
        self,
        callback: Callable[[dict[str, Any]], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Register a callback for when metrics are available.

        If already resolved, callback fires immediately (synchronously).
        If backed by Future, callback fires when Future completes.
        """
        with self._lock:
            resolved = self._resolved
            data = self._data
            future = self._future
        if resolved:
            callback(data)
            return
        if future is None:
            return

        def _on_complete(f: Future[dict[str, Any]]) -> None:
            try:
                result = f.result()
                with self._lock:
                    self._data = result
                    self._resolved = True
                callback(result)
            except Exception as e:
                if on_error:
                    on_error(e)
                else:
                    raise

        future.add_done_callback(_on_complete)

    def resolve(self) -> dict[str, Any]:
        """Synchronously return the resolved metrics dict.

        If backed by a Future, blocks until the Future completes.
        Use subscribe() for non-blocking async access in training paths.
        """
        with self._lock:
            if self._resolved:
                return self._data
            future = self._future
        if future is None:
            raise RuntimeError(
                "DeferrableMetrics is in an invalid state: "
                "not resolved and no Future."
            )
        result = future.result()
        with self._lock:
            if not self._resolved:
                self._data = result
                self._resolved = True
            return self._data

    def update(self, other: dict[str, Any] | DeferrableMetrics) -> None:
        """Merge additional key-value pairs.

        If already resolved, merges immediately.
        If backed by Future, defers the merge until Future resolves.
        If other is a DeferrableMetrics, subscribes to it for deferred merge.

        Any CUDA tensors in `other` are eagerly transferred to pinned CPU
        memory on the calling thread (truly async via pinned destination —
        caller is not blocked). The stored values are always CPU. This
        prevents per-tensor `.detach().cpu()` from running on the resolve
        thread (typically metric_compute), which would otherwise hold the
        GIL and stall backward.

        Ordering constraint: when backed by a Future, update() replaces the
        internal Future with a new merged Future. Any subscribe() callbacks
        registered *before* update() are attached to the original Future and
        will receive un-merged data. Call update() before subscribe() to
        ensure callbacks see the merged result.
        """
        if isinstance(other, DeferrableMetrics):
            self._merge_deferrable(other)
            return

        assert isinstance(other, dict)
        # Eagerly stage CUDA tensors to pinned CPU. Returns the input dict
        # unchanged with event=None when nothing is on CUDA.
        cpu_other, transfer_event = transfer_tensors_to_cpu(other)

        merged_future: Future[dict[str, Any]] = Future()
        with self._lock:
            resolved = self._resolved
            original_future = self._future
            if not resolved and original_future is not None:
                self._future = merged_future

        if resolved:
            if transfer_event is not None:
                transfer_event.synchronize()
            with self._lock:
                self._data.update(cpu_other)
            return
        if original_future is None:
            return

        def _on_complete(f: Future[dict[str, Any]]) -> None:
            try:
                if transfer_event is not None:
                    transfer_event.synchronize()
                result = dict(f.result())
                result.update(cpu_other)
                merged_future.set_result(result)
            except Exception as e:
                merged_future.set_exception(e)

        original_future.add_done_callback(_on_complete)

    def _merge_deferrable(self, other: DeferrableMetrics) -> None:
        if other.is_resolved():
            self.update(other._data)
            return
        with self._lock:
            target_future = self._future

        def _propagate_error(e: Exception) -> None:
            if target_future is not None and not target_future.done():
                target_future.set_exception(e)

        other.subscribe(lambda data: self.update(data), on_error=_propagate_error)

    def is_resolved(self) -> bool:
        """Check if metrics are available without blocking."""
        with self._lock:
            return self._resolved

    def __bool__(self) -> bool:
        """Always True. Prevents ``metrics or {}`` from replacing DeferrableMetrics."""
        return True

    def __setitem__(self, key: str, value: Any) -> None:
        self.resolve()[key] = value

    def __getitem__(self, key: str) -> Any:
        if not self.is_resolved():
            self._warn_sync_access()
        return self.resolve()[key]

    def __iter__(self) -> Iterator[str]:
        if not self.is_resolved():
            self._warn_sync_access()
        return iter(self.resolve())

    def __len__(self) -> int:
        if not self.is_resolved():
            self._warn_sync_access()
        return len(self.resolve())

    def __repr__(self) -> str:
        with self._lock:
            if self._resolved:
                return f"DeferrableMetrics(resolved, {len(self._data)} keys)"
        return "DeferrableMetrics(pending)"
