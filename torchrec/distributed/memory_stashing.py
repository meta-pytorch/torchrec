#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import json
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import torch
from torch import nn
from torch.autograd.profiler import record_function
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed._tensor import DTensor
from torchrec.distributed import logging_handlers
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
)
from torchrec.distributed.logging_handlers import log_ems_config, log_ems_event
from torchrec.distributed.logging_utils import OptimizationTechnique
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


logger: logging.Logger = logging.getLogger(__name__)

# Default trunk size for the bulk stash (D2H) / restore (H2D) copies. ~32 MiB
# trunks keep the copy engine yielding often enough for the main stream's small
# copies to interleave, at a negligible bandwidth cost (see chunked copy
# design). Each use case (embedding / optimizer) and each direction (stash /
# restore) overrides this independently -- see ``set_embedding_trunk_size`` /
# ``set_optimizer_trunk_size``, driven from ``MemoryBouncerConfig``.
_DEFAULT_CHUNK_SIZE_BYTES: int = 32 * 1024**2
DEFAULT_MIN_STASH_TENSOR_BYTES: int = 1 << 20

# Upper bound on how many distinct values a single stash cycle summary may log
# per process, so a summary whose value keeps changing cannot flood the event
# logger.
_CYCLE_SUMMARY_LOG_LIMIT: int = 8


# Technique and event-name prefix for each stash use case. Optimizer-state
# stashing (OMS) is a separate technique from embedding stashing (EMS), so an
# OMS-only job must not register as an EMS job.
_USE_CASE_TECHNIQUES: Dict[str, Tuple[OptimizationTechnique, str]] = {
    "embedding": (OptimizationTechnique.EMS, "ems"),
    "optimizer_state": (OptimizationTechnique.OMS, "oms"),
    "activation": (OptimizationTechnique.NONE, "activation"),
}


def _use_case_technique(use_case: str) -> Tuple[OptimizationTechnique, str]:
    # An unregistered use case raises rather than defaulting to EMS, which
    # would count another technique's jobs as EMS jobs.
    if use_case not in _USE_CASE_TECHNIQUES:
        raise ValueError(
            f"Unknown memory stashing use case {use_case!r}; register it in "
            "_USE_CASE_TECHNIQUES."
        )
    return _USE_CASE_TECHNIQUES[use_case]


@dataclass
class _StashTally:
    """Bytes and tensor counts stashed by one caller during one stash cycle."""

    stashed_bytes: int = 0
    num_tensors: int = 0
    num_stashes: int = 0


def _tensor_size_text(tensor: Union[List[torch.Tensor], torch.Tensor]) -> str:
    """Return a human-readable size string (KB / MB / GB) for a tensor.

    Uses a KB→MB→GB ladder so small stashed groups (e.g. VLE tables under a
    shrunk ``max_ind_range``) are still legible in the ``record_function``
    trace labels for size validation.
    """
    if isinstance(tensor, list):
        size_bytes = sum(t.numel() * t.element_size() for t in tensor)
    else:
        size_bytes = tensor.numel() * tensor.element_size()
    size_kb = size_bytes / 1024
    if size_kb < 1024:
        return f"{size_kb:.2f} KB"
    size_mb = size_kb / 1024
    if size_mb < 1024:
        return f"{size_mb:.2f} MB"
    return f"{size_mb / 1024:.2f} GB"


def chunked_copy_(
    dst: torch.Tensor,
    src: torch.Tensor,
    chunk_size_bytes: int = 512 * 1024**2,  # 512 MiB
    non_blocking: bool = True,
    dummy_compute: bool = True,
) -> None:
    """Copy ``src`` into ``dst`` in byte-bounded chunks to ease copy-engine contention.

    A single bulk ``copy_`` (an H2D restore or a D2H stash) saturates the CUDA
    copy engine until it finishes, serializing every same-direction copy from
    other streams behind it (see the ``copy_engine_execution_order`` study).
    Splitting the transfer into chunks of at most ``chunk_size_bytes`` bytes —
    with a tiny dummy compute op enqueued between chunks — breaks the back-to-back
    readiness of consecutive same-stream copies, so the copy engine yields
    between chunks and lets other streams slip their (typically small) copies
    into the gaps. This reduces, but does not eliminate, the contention latency.

    The copy runs on the current CUDA stream; wrap the call in
    ``with torch.cuda.stream(...)`` to target a specific stream.

    Args:
        dst: Destination tensor, written in place.
        src: Source tensor with the same number of elements and dtype as ``dst``.
        chunk_size_bytes: Maximum size of each chunk in bytes (default 512 MiB).
            Values <= 0 disable chunking and fall back to a single un-chunked
            ``copy_``.
        non_blocking: Passed through to each per-chunk ``copy_`` for async DMA.
        dummy_compute: If True, enqueue a tiny ``add_`` between chunks so the
            copy engine yields to other streams. The study shows chunking alone
            does not yield — under current-stream-first scheduling consecutive
            same-stream copies run back-to-back as one uninterrupted block.

    Note:
        ``dst`` and ``src`` must be contiguous so that flat 1-D slicing aliases
        their storage; non-contiguous tensors fall back to a single ``copy_``.
    """
    if dst.numel() != src.numel():
        raise ValueError(
            f"chunked_copy_ size mismatch: dst has {dst.numel()} elements, "
            f"src has {src.numel()}"
        )

    numel = dst.numel()

    # Fall back to a plain copy when chunking is disabled, the tensor is empty,
    # or the layout cannot be safely flattened into an aliasing view.
    if (
        chunk_size_bytes <= 0
        or numel == 0
        or not dst.is_contiguous()
        or not src.is_contiguous()
    ):
        dst.copy_(src, non_blocking=non_blocking)
        return

    chunk_elems = max(1, chunk_size_bytes // dst.element_size())
    if chunk_elems >= numel:
        dst.copy_(src, non_blocking=non_blocking)
        return

    dst_flat = dst.view(-1)
    src_flat = src.view(-1)

    # Reused single-element scratch tensor for the inter-chunk dummy op, so we
    # do not allocate per chunk. Allocate it directly on the GPU side of the
    # transfer (dst for H2D, src for D2H).
    # Citrine C3: create the scratch tensor directly on device, not on CPU.
    cuda_device = dst.device if dst.is_cuda else src.device if src.is_cuda else None
    dummy = (
        torch.ones(1, device=cuda_device)
        if dummy_compute and cuda_device is not None
        else None
    )

    for start in range(0, numel, chunk_elems):
        end = min(start + chunk_elems, numel)
        dst_flat[start:end].copy_(src_flat[start:end], non_blocking=non_blocking)
        # Break same-stream copy readiness so the copy engine checks other
        # streams before the next chunk runs (no dummy op after the last chunk).
        if dummy is not None and end < numel:
            dummy.add_(1)


class MemoryStashingManager:
    """
    Class-level manager that holds shared resources (streams, threads, etc.)
    for all memory-stashing use cases.

    All state is stored in class variables and accessed via classmethods,
    so there is no need to instantiate or manage a singleton instance.

    Call ``reset()`` to tear down and release all resources (e.g. between
    training runs or in tests).
    """

    _host_to_device_stream: Optional[torch.cuda.Stream] = None
    _device_to_host_stream: Optional[torch.cuda.Stream] = None
    _embedding_weight_restore_callbacks: List[Callable[..., None]] = []
    _optimizer_state_restore_callbacks: List[Callable[..., None]] = []
    _emo_cache_restore_callbacks: List[Callable[..., None]] = []
    _stash_executor: Optional[ThreadPoolExecutor] = None
    _delay_stash: bool = False
    _pending_stash_callbacks: List[Callable[[Optional[torch.Tensor]], None]] = []
    # Event names already emitted to the structured event logger. Used to emit
    # each memory-stashing event at most once per process. Required because
    # TrainingOptimizationLogger.log() has no built-in dedup and several call
    # sites run on every batch; without this guard they would flood the event
    # logger. Intentionally NOT cleared in reset() to avoid re-flooding.
    _logged_event_keys: set[str] = set()
    # HBM freed by every stash since the use case's last cycle summary, keyed by
    # use case then caller. A rank stashes once per lookup (and once per
    # optimizer slice), so only the sum across all of them is the per-rank
    # stashed volume. Guarded by ``_cycle_lock`` because optimizer stashing can
    # run on the background stash thread.
    _cycle_tallies: Dict[str, Dict[str, _StashTally]] = {}
    _cycle_lock: threading.Lock = threading.Lock()
    # Last tally logged per use case and how many times it was logged, so a
    # summary is re-logged only when its value changes. Runs on every restore,
    # so the unchanged case must stay a tuple comparison.
    _last_cycle_signatures: Dict[str, Tuple[Any, ...]] = {}
    _cycle_summary_log_counts: Dict[str, int] = {}
    # Trunk sizes (bytes) for the bulk copies, used as ``chunked_copy_``'s
    # ``chunk_size_bytes``. Embedding and optimizer stashing each get their own
    # pair, and within a use case the D2H stash and H2D restore are independent:
    # the two directions contend with different main-stream traffic (stash
    # overlaps forward, restore overlaps backward), so their optimal trunk sizes
    # differ. All default to ``_DEFAULT_CHUNK_SIZE_BYTES``; override via
    # ``set_embedding_trunk_size`` / ``set_optimizer_trunk_size``.
    _embedding_stash_chunk_size_bytes: int = _DEFAULT_CHUNK_SIZE_BYTES
    _embedding_restore_chunk_size_bytes: int = _DEFAULT_CHUNK_SIZE_BYTES
    _optimizer_stash_chunk_size_bytes: int = _DEFAULT_CHUNK_SIZE_BYTES
    _optimizer_restore_chunk_size_bytes: int = _DEFAULT_CHUNK_SIZE_BYTES
    _stashed_tables: Optional[Set[str]] = None
    # Optimizer stash settings reported in its cycle summary. ``stash_async``
    # stays set once the threaded path has been used in this process.
    _optimizer_num_slices: int = 1
    _optimizer_stash_async: bool = False

    @classmethod
    def _log_once(
        cls,
        event_name: str,
        metadata: Optional[Dict[str, str]] = None,
        technique: OptimizationTechnique = OptimizationTechnique.EMS,
    ) -> None:
        """Emit a memory-stashing event to the structured event logger at most once.

        ``technique`` tags the event with the technique it belongs to: EMS for
        embedding weights and the EMO ``lxu_cache`` stash (told apart by its
        ``emo_`` prefix), OMS for optimizer state, NONE for setup and
        activation stashing.
        """
        if event_name in cls._logged_event_keys:
            return
        cls._logged_event_keys.add(event_name)
        log_ems_event(event_name, metadata, technique=technique)

    @classmethod
    def _tally_stash(
        cls, use_case: str, caller: str, stashed_bytes: int, num_tensors: int
    ) -> None:
        """Add one stash's freed HBM to the current cycle's tally."""
        with cls._cycle_lock:
            tally = cls._cycle_tallies.setdefault(use_case, {}).setdefault(
                caller, _StashTally()
            )
            tally.stashed_bytes += stashed_bytes
            tally.num_tensors += num_tensors
            tally.num_stashes += 1

    @classmethod
    def _cycle_settings(cls, use_case: str) -> Tuple[Tuple[str, Any], ...]:
        """The settings a use case's stashes ran with, for its cycle summary."""
        if use_case == "embedding":
            settings: Tuple[Tuple[str, Any], ...] = (
                ("stash_chunk_size_bytes", cls._embedding_stash_chunk_size_bytes),
                ("restore_chunk_size_bytes", cls._embedding_restore_chunk_size_bytes),
                ("delay_stash", cls._delay_stash),
            )
            if cls._stashed_tables is None:
                return settings + (("stash_selection", "per_table_flags"),)
            return settings + (
                ("stash_selection", "planner"),
                ("num_planner_selected_tables", len(cls._stashed_tables)),
            )
        if use_case == "optimizer_state":
            return (
                ("stash_chunk_size_bytes", cls._optimizer_stash_chunk_size_bytes),
                ("restore_chunk_size_bytes", cls._optimizer_restore_chunk_size_bytes),
                ("num_slices", cls._optimizer_num_slices),
                ("stash_async", cls._optimizer_stash_async),
            )
        return ()

    @classmethod
    def _log_cycle_summary(cls, use_case: str) -> None:
        """Log this rank's total stashed volume for ``use_case`` and reset it.

        Emits ``ems_stash_cycle_summary`` (``oms_`` for optimizer state): the sum
        over every stash in the cycle
        (all lookups, or all optimizer slices), a per-caller breakdown, and the
        settings the stashes ran with (see ``_cycle_settings``).
        Logged again only when the value changes, up to
        ``_CYCLE_SUMMARY_LOG_LIMIT`` times per process.
        """
        # Runs inside restore hooks, so a logging failure must not fail the restore.
        try:
            with cls._cycle_lock:
                tallies = cls._cycle_tallies.pop(use_case, None)
                if not tallies:
                    return
                settings = cls._cycle_settings(use_case)
                signature = (
                    tuple(
                        sorted(
                            (caller, t.stashed_bytes, t.num_tensors, t.num_stashes)
                            for caller, t in tallies.items()
                        )
                    ),
                    settings,
                )
                if cls._last_cycle_signatures.get(use_case) == signature:
                    return
                log_count = cls._cycle_summary_log_counts.get(use_case, 0)
                if log_count >= _CYCLE_SUMMARY_LOG_LIMIT:
                    return
                # Recorded before emitting so that an emit that fails is not
                # retried on every restore.
                cls._last_cycle_signatures[use_case] = signature
                cls._cycle_summary_log_counts[use_case] = log_count + 1
            total_bytes = sum(t.stashed_bytes for t in tallies.values())
            metadata = {
                "use_case": use_case,
                "stashed_bytes": str(total_bytes),
                "stashed_gib": f"{total_bytes / 1024**3:.3f}",
                "num_tensors": str(sum(t.num_tensors for t in tallies.values())),
                "num_stashes": str(sum(t.num_stashes for t in tallies.values())),
                "by_caller": json.dumps(
                    {
                        caller: {
                            "stashed_bytes": t.stashed_bytes,
                            "num_tensors": t.num_tensors,
                            "num_stashes": t.num_stashes,
                        }
                        for caller, t in tallies.items()
                    },
                    sort_keys=True,
                ),
            }
            metadata.update({key: str(value) for key, value in settings})
            technique, prefix = _use_case_technique(use_case)
            log_ems_event(
                f"{prefix}_stash_cycle_summary", metadata, technique=technique
            )
        except Exception:
            logger.warning(
                "MemoryStashingManager: failed to log the %s cycle summary",
                use_case,
                exc_info=True,
            )

    # DCP staging-boundary redirect map (criterion 1: no CUDA invalid-argument).
    # Maps a *freed* GPU StorageImpl identity (``untyped_storage()._cdata``) to
    # ``(full_slab_cpu_buffer, base_storage_offset, orphaned_slab_storage,
    # d2h_done_event)``. The checkpoint stager may
    # capture a view of ``weights_dev`` BEFORE the forward-pass stash swaps it to
    # CPU + ``resize_(0)``s the GPU storage; its later ``copy_`` would then read
    # a 0-byte CUDA storage at a non-zero ``storage_offset`` -> unmapped address
    # -> ``cudaErrorInvalidValue``. ``staged_cpu_view_for`` lets the stager copy
    # from the CPU buffer instead. The key is the StorageImpl pointer, which is
    # SHARED by every aliasing view and SURVIVES ``resize_(0)`` (the StorageImpl
    # is reused, only its DataPtr is freed), so a single registration covers all
    # captured siblings regardless of capture-vs-stash ordering.
    _staged_storage_buffers: Dict[
        int,
        Tuple[
            torch.Tensor,
            Union[int, torch.SymInt],
            torch.UntypedStorage,
            torch.cuda.Event,
        ],
    ] = {}

    @classmethod
    def thread_submit(cls, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        """Submit a function to the shared thread pool executor."""
        if cls._stash_executor is None:
            cls._stash_executor = ThreadPoolExecutor(max_workers=1)
        return cls._stash_executor.submit(fn, *args, **kwargs)

    @classmethod
    def h2d_stream(cls) -> torch.cuda.Stream:
        """Return the shared CUDA stream for H2D transfers."""
        assert cls._host_to_device_stream is not None
        return cls._host_to_device_stream

    @classmethod
    def d2h_stream(cls) -> torch.cuda.Stream:
        """Return the shared CUDA stream for D2H transfers."""
        assert cls._device_to_host_stream is not None
        return cls._device_to_host_stream

    @classmethod
    def is_enabled(cls) -> bool:
        """Return whether memory stashing streams have been initialized."""
        return cls._device_to_host_stream is not None

    @classmethod
    def set_stashed_tables(cls, tables: Optional[Set[str]]) -> None:
        """Set the table names selected for stashing by the planner, or None to clear."""
        cls._stashed_tables = tables

    @classmethod
    def get_stashed_tables(cls) -> Optional[Set[str]]:
        """Return the planner-selected stashed table names, or None if not set."""
        return cls._stashed_tables

    @classmethod
    def resolve_stash_weights(cls, table_name: str, config: Any) -> bool:
        """Resolve whether a table should be stashed.

        Checks the planner-selected table set first. Falls back to the
        per-table ``stash_weights`` attribute on the config object.
        """
        if cls._stashed_tables is not None:
            return table_name in cls._stashed_tables
        return getattr(config, "stash_weights", False)

    @classmethod
    def set_streams(
        cls,
        host_to_device_stream: Optional[torch.cuda.Stream] = None,
        device_to_host_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """Set the shared CUDA streams for H2D and D2H transfers."""
        cls._host_to_device_stream = host_to_device_stream
        if device_to_host_stream is None:
            cls._device_to_host_stream = host_to_device_stream
        else:
            cls._device_to_host_stream = device_to_host_stream
        logger.info("MemoryStashingManager: streams initialized")
        # Technique-neutral: the streams are shared by every use case, so this
        # marks setup without counting toward any technique's adoption.
        cls._log_once(
            "memory_stashing_streams_initialized", technique=OptimizationTechnique.NONE
        )

    @classmethod
    def set_trunk_size(cls, size_bytes: int) -> None:
        """Set the trunk size (in bytes) for bulk stash/restore copies.

        Controls how ``_stash_tensors`` splits each bulk D2H stash and H2D
        restore via ``chunked_copy_``. Smaller trunks let the copy engine yield
        to the main stream's small copies more often, at a small bandwidth cost;
        values <= 0 disable chunking and fall back to a single ``copy_``.
        """
        cls.set_embedding_trunk_size(size_bytes, size_bytes)
        cls.set_optimizer_trunk_size(size_bytes, size_bytes)

    @classmethod
    def set_embedding_trunk_size(
        cls,
        stash_size_bytes: Optional[int] = None,
        restore_size_bytes: Optional[int] = None,
    ) -> None:
        """Set the embedding-weight trunk sizes (in bytes).

        Only the arguments that are not ``None`` are applied, so a caller can
        tune one direction without disturbing the other. Values <= 0 disable
        chunking for that direction and fall back to a single ``copy_``.

        Args:
            stash_size_bytes: Trunk size for the D2H stash (forward pass).
            restore_size_bytes: Trunk size for the H2D restore (backward pass).
        """
        if stash_size_bytes is not None:
            cls._embedding_stash_chunk_size_bytes = stash_size_bytes
        if restore_size_bytes is not None:
            cls._embedding_restore_chunk_size_bytes = restore_size_bytes

    @classmethod
    def set_optimizer_trunk_size(
        cls,
        stash_size_bytes: Optional[int] = None,
        restore_size_bytes: Optional[int] = None,
    ) -> None:
        """Set the optimizer-state trunk sizes (in bytes).

        Only the arguments that are not ``None`` are applied, so a caller can
        tune one direction without disturbing the other. Values <= 0 disable
        chunking for that direction and fall back to a single ``copy_``. When
        the state is stashed in slices (``num_slices > 1``) every slice uses
        these same sizes.

        Args:
            stash_size_bytes: Trunk size for the D2H stash (after the step).
            restore_size_bytes: Trunk size for the H2D restore (backward pass).
        """
        if stash_size_bytes is not None:
            cls._optimizer_stash_chunk_size_bytes = stash_size_bytes
        if restore_size_bytes is not None:
            cls._optimizer_restore_chunk_size_bytes = restore_size_bytes

    @classmethod
    def set_delay_stash(cls, delay: bool) -> None:
        """Enable or disable delayed stashing.

        When enabled, ``stash_embedding_weights`` collects tensors and records
        a sync event but does NOT execute the D2H copy or free HBM.  The
        caller must later invoke ``execute_pending_stashes`` to perform the
        actual stash and register restore callbacks.
        """
        cls._delay_stash = delay

    @classmethod
    def execute_pending_stashes(cls) -> None:
        """Execute all pending (delayed) stash operations.

        For each pending stash, invokes the deferred callable which performs
        the D2H copy, ``resize_(0)`` to free HBM, and registers the restore
        callback so that a subsequent ``restore_embedding_weights`` call can
        bring the data back.
        """
        for cb in cls._pending_stash_callbacks:
            cb(None)
        cls._pending_stash_callbacks.clear()

    @classmethod
    def reset(cls) -> None:
        """Release all resources."""
        logger.info("MemoryStashingManager: resetting all resources")
        cls._host_to_device_stream = None
        cls._device_to_host_stream = None
        cls._embedding_weight_restore_callbacks.clear()
        cls._optimizer_state_restore_callbacks.clear()
        cls._emo_cache_restore_callbacks.clear()
        cls._delay_stash = False
        cls._embedding_stash_chunk_size_bytes = _DEFAULT_CHUNK_SIZE_BYTES
        cls._embedding_restore_chunk_size_bytes = _DEFAULT_CHUNK_SIZE_BYTES
        cls._optimizer_stash_chunk_size_bytes = _DEFAULT_CHUNK_SIZE_BYTES
        cls._optimizer_restore_chunk_size_bytes = _DEFAULT_CHUNK_SIZE_BYTES
        cls._pending_stash_callbacks.clear()
        with cls._cycle_lock:
            cls._cycle_tallies.clear()
            cls._last_cycle_signatures.clear()
            cls._cycle_summary_log_counts.clear()
        cls._optimizer_num_slices = 1
        cls._optimizer_stash_async = False
        cls._staged_storage_buffers.clear()
        cls._stashed_tables = None
        if cls._stash_executor is not None:
            cls._stash_executor.shutdown(wait=False)
            cls._stash_executor = None

    @classmethod
    def _drop_staging_redirect(cls, storages: List[torch.UntypedStorage]) -> None:
        """Remove DCP-staging redirect entries for the given (restored) slabs.

        Called from ``restore`` once ``weights_dev`` points back to valid CUDA
        storage: any view the stager captures from here on is GPU-valid, so the
        redirect is no longer needed. Popping keeps ``_staged_storage_buffers``
        from growing across checkpoints and releases the pinned CPU buffers.
        """
        for storage in storages:
            cls._staged_storage_buffers.pop(storage._cdata, None)

    @classmethod
    def staged_cpu_view_for(cls, obj: torch.Tensor) -> Optional[torch.Tensor]:
        """Return a CPU view to copy from if ``obj`` aliases a stashed slab.

        Called by the DCP staging boundary (``_staging_utils.create_and_copy_tensor``)
        when it is about to copy a CUDA tensor whose storage has been freed
        (``untyped_storage().size() == 0``) by a forward-pass stash. Looks up the
        original GPU StorageImpl (shared by all aliasing views, stable across
        ``resize_(0)``) and reconstructs the matching slice of the pinned CPU
        buffer so the stager performs a valid CPU->CPU copy instead of faulting
        on the unmapped device address. Returns ``None`` if ``obj`` is not a
        known stashed slab (then the caller copies from ``obj`` as usual).
        """
        entry = cls._staged_storage_buffers.get(obj.untyped_storage()._cdata)
        if entry is None:
            return None
        cpu_buffer, base_storage_offset, _slab_storage, d2h_event = entry
        cpu_offset = obj.storage_offset() - base_storage_offset
        if cpu_offset < 0 or cpu_offset + obj.numel() > cpu_buffer.numel():
            return None
        # Ensure the async D2H that fills cpu_buffer has completed before the
        # stager reads it (host-side wait; near-zero cost when already done).
        d2h_event.synchronize()
        # ``cpu_buffer`` holds the stashed tensor's LOGICAL values in CONTIGUOUS
        # layout: ``chunked_copy_`` fills it via ``copy_`` (falling back to a
        # single ``copy_`` for non-contiguous sources), which materializes the
        # source in logical/row-major order. Reconstruct the returned view
        # CONTIGUOUSLY over that data. Using ``obj.stride()`` here would reinterpret
        # the contiguous buffer with the source's original (possibly transposed /
        # non-contiguous) stride and hand the checkpoint stager transposed/garbage
        # values -> silently corrupt optimizer state on resume.
        return cpu_buffer.reshape(-1).narrow(0, cpu_offset, obj.numel()).view(obj.shape)

    @classmethod
    def restore_embedding_weights(
        cls,
        _grad: Optional[torch.Tensor] = None,
        sync_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Pop and call all embedding weight restore callbacks in reverse order."""
        # Every lookup has stashed by the time the first restore runs, so the
        # embedding tally now holds this rank's whole stashed volume.
        cls._log_cycle_summary("embedding")
        if cls._embedding_weight_restore_callbacks:
            cls._log_once(
                "ems_restore_embedding_weights_callbacks",
                {"num_callbacks": str(len(cls._embedding_weight_restore_callbacks))},
            )
        while cls._embedding_weight_restore_callbacks:
            cls._embedding_weight_restore_callbacks.pop()(None, sync_event)

    @classmethod
    def restore_optimizer_state(
        cls,
        _grad: Optional[torch.Tensor] = None,
        sync_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Pop and call all optimizer state restore callbacks in reverse order."""
        # A rank may stash several optimizers (and slices) before one restore, so
        # the per-rank total is only known here.
        cls._log_cycle_summary("optimizer_state")
        if cls._optimizer_state_restore_callbacks:
            cls._log_once(
                "oms_restore_optimizer_state_callbacks",
                {"num_callbacks": str(len(cls._optimizer_state_restore_callbacks))},
                technique=OptimizationTechnique.OMS,
            )
        while cls._optimizer_state_restore_callbacks:
            cls._optimizer_state_restore_callbacks.pop()(None, sync_event)

    @classmethod
    def restore_optimizer_state_next(
        cls,
        _grad: Optional[torch.Tensor] = None,
        sync_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Pop and run exactly ONE optimizer-state restore callback (FIFO).

        Used by the gradual (sliced) restore path: each PARAM_GRAD backward hook
        restores the next slice. Slice 0 -- registered first, i.e. the
        output-side / earliest-firing backward hook -- is restored first. No-op
        when the callback stack is empty (e.g. all slices already restored by the
        ``_step_optimizer`` pop-all guard, or hooks fired more times than there
        are slices).
        """
        cls._log_cycle_summary("optimizer_state")
        if cls._optimizer_state_restore_callbacks:
            logger.debug(
                "restore_optimizer_state_next: restoring one slice (%d remaining)",
                len(cls._optimizer_state_restore_callbacks),
            )
            cls._optimizer_state_restore_callbacks.pop(0)(None, sync_event)

    @classmethod
    def _stash_tensors(
        cls,
        tensors: List[torch.Tensor],
        *,
        use_case: str,
        label: str = "tensor",
        sync_event: Optional[torch.cuda.Event] = None,
        delay: bool = False,
        stash_chunk_size_bytes: Optional[int] = None,
        restore_chunk_size_bytes: Optional[int] = None,
        caller: str = "",
    ) -> Tuple[
        Callable[[Optional[torch.Tensor]], None],
        Callable[[Optional[torch.Tensor]], None],
        Callable[[Optional[torch.Tensor]], None],
    ]:
        """
        Stash a list of CUDA tensors from HBM to CPU asynchronously.

        Core implementation shared by ``stash_embedding_weights`` and
        ``stash_optimizer_state``.  Wraps the D2H copy and HBM free into an
        ``execute_stash`` callable.  In non-delayed mode the callable is
        invoked immediately; in delayed mode it is returned for the caller
        to invoke later.

        Args:
            tensors: CUDA tensors to stash.  Non-CUDA / empty tensors are
                silently skipped.
            label: Human-readable label used in ``record_function`` profiling
                annotations (e.g. ``"embedding"`` or ``"optimizer state"``).
            sync_event: Optional CUDA event recorded on the caller's stream.
                When provided, the D2H stream waits on this event instead of
                calling ``torch.cuda.current_stream()``.  This is required
                when ``_stash_tensors`` runs on a background thread, where
                ``current_stream()`` would return the wrong (idle) stream.
            delay: If True, do NOT execute the stash immediately.  The
                returned ``execute_stash`` callable must be invoked later
                to perform the actual D2H copy and free HBM.  A sync event
                is recorded automatically so that the deferred execution
                waits for the correct GPU work.
            stash_chunk_size_bytes: Trunk size for the D2H copy, passed to
                ``chunked_copy_``.  ``None`` falls back to
                ``_DEFAULT_CHUNK_SIZE_BYTES``; the public ``stash_*`` entry
                points always pass their use case's configured value.
            restore_chunk_size_bytes: Trunk size for the H2D copy in the
                returned ``restore`` callback.  Same fallback as above.
            use_case: Key into ``_USE_CASE_TECHNIQUES``. Picks the technique
                and event-name prefix for this stash's events, and the cycle
                tally the freed HBM is added to (see ``_log_cycle_summary``).
            caller: Attributes the tallied bytes in the cycle summary's
                per-caller breakdown.

        Returns:
            A tuple of three callback functions:
            - await_restore: Pauses current stream awaiting restore completion
            - restore: Retrieves stashed data from CPU back to HBM asynchronously
            - execute_stash: Performs the D2H copy and frees HBM.  Accepts an
              optional ``torch.Tensor`` so it can be registered as a backward
              hook.  In non-delayed mode it has already been called and is
              safe to call again (no-op on empty tensor list).
        """
        # Resolve the trunk sizes once, up front, so a stash and the ``restore``
        # it hands back always use a matched pair -- a later
        # ``set_*_trunk_size`` or ``reset`` cannot re-point an in-flight cycle's
        # restore at a different trunk size than its stash.
        stash_chunk_bytes: int = (
            _DEFAULT_CHUNK_SIZE_BYTES
            if stash_chunk_size_bytes is None
            else stash_chunk_size_bytes
        )
        restore_chunk_bytes: int = (
            _DEFAULT_CHUNK_SIZE_BYTES
            if restore_chunk_size_bytes is None
            else restore_chunk_size_bytes
        )

        technique, event_prefix = _use_case_technique(use_case)

        # (hbm_tensor ref, cpu_buffer, original_storage_size)
        stash_data: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        # Original CUDA storages saved before .data= so restore can
        # re-point tensors (and their views) back to the same storage.
        _orig_storages: List[torch.UntypedStorage] = []
        _orig_storage_offsets: List[Union[int, torch.SymInt]] = []

        # Restore events populated by ``restore`` and consumed by ``await_restore``
        restore_events: List[torch.cuda.Event] = []

        # D2H-completion event recorded by ``execute_stash`` and waited on by
        # ``restore`` before it re-allocates HBM.  This lets the caching allocator
        # REUSE the storage the stash just freed instead of handing out a second
        # block (which double-buffers the state ~2x whenever stash and restore
        # overlap, e.g. the warmup step).
        stash_done_events: List[torch.cuda.Event] = []

        # For delayed mode, capture the current stream state now so
        # execute_stash can correctly synchronize when called later.
        if delay and sync_event is None:
            sync_event = torch.cuda.Event()
            sync_event.record(torch.cuda.current_stream())

        def execute_stash(_grad: Optional[torch.Tensor] = None) -> None:
            """Perform the D2H copy and free HBM."""
            d2h_stream = cls.d2h_stream()
            freed_bytes = 0

            # Ensure all operations on the caller's stream complete before we
            # start copying — prevents reading while still being written.
            # When sync_event is provided (delayed or background thread), use
            # it instead of current_stream() which may have advanced or be the
            # wrong stream.
            if sync_event is not None:
                d2h_stream.wait_event(sync_event)
            else:
                d2h_stream.wait_stream(torch.cuda.current_stream())

            size_text = _tensor_size_text(tensors)
            cls._log_once(
                f"{event_prefix}_stash_summary_{label.replace(' ', '_')}",
                {"label": label, "num_tensors": str(len(tensors)), "size": size_text},
                technique=technique,
            )

            # Start async copy from HBM to CPU
            with record_function(f"stash {label} to host ({size_text})"):
                with torch.cuda.stream(d2h_stream):
                    for tensor in tensors:
                        # Create pinned CPU buffer for efficient async DMA transfer
                        cpu_buffer = torch.empty(
                            tensor.shape,
                            dtype=tensor.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                        # Chunk the bulk D2H copy so the copy engine yields
                        # between trunks, letting other streams' small copies
                        # interleave instead of waiting for the whole transfer.
                        chunked_copy_(
                            cpu_buffer,
                            tensor,
                            chunk_size_bytes=stash_chunk_bytes,
                        )
                        # Tell the caching allocator this tensor is in use on
                        # d2h_stream so the bytes are not reused by default-
                        # stream allocations until the async D2H copy completes.
                        # Without this, resize_(0) below would let the allocator
                        # immediately reuse the HBM, corrupting the in-flight
                        # copy and producing NaN after a few batches.
                        tensor.record_stream(d2h_stream)
                        orig_storage_size = tensor.untyped_storage().size()
                        stash_data.append((tensor, cpu_buffer, orig_storage_size))
                        # Register the (still-CUDA) slab's StorageImpl so the DCP
                        # stager can redirect to this CPU buffer if it captured a
                        # view of weights_dev before the ``tensor.data = cpu_buffer``
                        # swap below. Keyed on the StorageImpl (shared by all
                        # aliasing siblings, survives the resize_(0) free) so one
                        # entry covers every captured shard. Dropped on restore.
                        # Pin the orphaned StorageImpl in the registry value
                        # itself (not just via _orig_storages) so its _cdata key
                        # cannot be reused by the allocator for a NEW storage
                        # while a redirect entry is live (ABA hazard -> would copy
                        # from a stale CPU buffer). resize_(0) below frees the
                        # DataPtr, so this pins the 0-byte shell, not HBM.
                        slab_storage = tensor.untyped_storage()
                        # Record D2H completion so a checkpoint-time redirect can
                        # wait for the async copy that fills cpu_buffer before
                        # reading it (else it could read a not-yet-complete buffer).
                        d2h_done = torch.cuda.Event()
                        d2h_done.record()
                        cls._staged_storage_buffers[slab_storage._cdata] = (
                            cpu_buffer,
                            tensor.storage_offset(),
                            slab_storage,
                            d2h_done,
                        )

                    # Save original CUDA storage refs and offsets before
                    # freeing, so restore can re-point tensors (and views
                    # sharing the same storage) back to the original storage.
                    for tensor, _, _ in stash_data:
                        _orig_storages.append(tensor.untyped_storage())
                        _orig_storage_offsets.append(tensor.storage_offset())

                    # Two-pass: free HBM storage only after all copies are
                    # enqueued.  Tensors may share the same underlying storage
                    # (e.g. views into an all-to-all output buffer), so freeing
                    # one tensor's storage before copying another would
                    # invalidate the shared data.
                    seen_storage_ptrs: set = set()
                    for tensor, _, _ in stash_data:
                        storage_ptr = tensor.untyped_storage().data_ptr()
                        if storage_ptr not in seen_storage_ptrs:
                            seen_storage_ptrs.add(storage_ptr)
                            freed_bytes += tensor.untyped_storage().nbytes()
                            tensor.untyped_storage().resize_(0)

                for tensor, cpu_buffer, _ in stash_data:
                    tensor.data = cpu_buffer
            # Activations have no cycle summary to flush their tally.
            if stash_data and use_case != "activation":
                cls._tally_stash(use_case, caller, freed_bytes, len(stash_data))
            # Record completion of the D2H copies so ``restore`` can wait for
            # them before re-allocating, letting the allocator reuse the bytes
            # this stash just freed instead of double-buffering the state.
            if stash_data:
                stash_done_event = torch.cuda.Event()
                stash_done_event.record(d2h_stream)
                stash_done_events.clear()
                stash_done_events.append(stash_done_event)

        def restore(
            _grad: Optional[torch.Tensor] = None,
            sync_event: Optional[torch.cuda.Event] = None,
        ) -> None:
            """Restore tensors from CPU to HBM asynchronously."""
            restore_events.clear()
            h2d_stream = cls.h2d_stream()

            size_text = _tensor_size_text([hbm_ref for hbm_ref, _, _ in stash_data])
            cls._log_once(
                f"{event_prefix}_restore_summary_{label.replace(' ', '_')}",
                {
                    "label": label,
                    "num_tensors": str(len(stash_data)),
                    "size": size_text,
                },
                technique=technique,
            )
            # Wait (CPU-side) for the matching stash's D2H copy to finish before
            # re-allocating HBM.  Until it completes, the bytes this state was
            # stashed from are still record_stream-protected, so the caching
            # allocator cannot reuse them and hands out a SECOND block --
            # double-buffering the state (~2x) until the copy lands.  Because the
            # allocator's reuse decision is made CPU-side at resize_() time, a
            # GPU stream-wait is insufficient; we must block the CPU here.  At
            # steady state the D2H finished during the forward pass, so query()
            # is already True and this is skipped -- it only costs at warmup /
            # whenever stash and restore overlap.
            if stash_done_events and not stash_done_events[-1].query():
                stash_done_events[-1].synchronize()

            # Re-allocate on the default stream rather than whatever stream is
            # current when the restore hook fires (e.g. FSDP's reduce-scatter
            # stream). The caching allocator only reuses a block on the stream
            # it was allocated on, so a side-stream restore maps new memory the
            # default stream can never reuse.
            default_stream = torch.cuda.default_stream()

            try:
                with record_function(
                    f"restore {label} on device ({size_text})"
                ), torch.cuda.stream(default_stream):
                    for (
                        (hbm_ref, _cpu_buf, orig_storage_size),
                        orig_stor,
                        orig_offset,
                    ) in zip(stash_data, _orig_storages, _orig_storage_offsets):
                        # Re-allocate the original CUDA storage to its full size
                        # (which may be larger than this tensor if storage is
                        # shared).  For shared storage, the first resize allocates
                        # the full buffer; subsequent resizes for sibling views
                        # are no-ops since the storage is already large enough.
                        cur_size = orig_stor.size()
                        if cur_size < orig_storage_size:
                            orig_stor.resize_(orig_storage_size)
                        ref = torch.tensor(
                            [], dtype=hbm_ref.dtype, device=torch.cuda.current_device()
                        )
                        ref.set_(
                            orig_stor, orig_offset, hbm_ref.shape, hbm_ref.stride()
                        )
                        hbm_ref.data = ref

                # Ensure h2d_stream waits for the caller's stream before any
                # copies.  When called from a background thread the default
                # stream may differ from the main thread's, so all GPU work
                # must happen on h2d_stream.
                if sync_event is not None:
                    h2d_stream.wait_event(sync_event)
                else:
                    h2d_stream.wait_stream(torch.cuda.current_stream())
                # A block reused from the default stream's pool may still be in
                # use by work queued on that stream, so the copy has to wait.
                h2d_stream.wait_stream(default_stream)

                with record_function(f"restore {label} from host ({size_text})"):
                    for hbm_ref, cpu_buf, _ in stash_data:
                        # Use a temporary tensor viewing the same storage to
                        # bypass autograd.  copy_() on hbm_ref directly would
                        # increment its version counter, causing "modified by
                        # inplace operation" errors during backward.
                        tmp = torch.tensor(
                            [], dtype=hbm_ref.dtype, device=hbm_ref.device
                        )
                        tmp.set_(
                            hbm_ref.untyped_storage(),
                            storage_offset=hbm_ref.storage_offset(),
                            size=hbm_ref.shape,
                            stride=hbm_ref.stride(),
                        )
                        with torch.cuda.stream(h2d_stream):
                            # Chunk the bulk H2D restore so the copy engine yields
                            # between trunks (see chunked_copy_).
                            chunked_copy_(
                                tmp,
                                cpu_buf,
                                chunk_size_bytes=restore_chunk_bytes,
                            )
                        # Tell the caching allocator this storage is in use on
                        # h2d_stream so the bytes cannot be reused by main-stream
                        # allocations before the H2D copy completes.
                        hbm_ref.record_stream(h2d_stream)

                    # Only need to record the last event — the stream is ordered.
                    restore_event = torch.cuda.Event()
                    restore_event.record(h2d_stream)
                    restore_events.append(restore_event)
            finally:
                # Always drop this cycle's DCP-staging redirect entries (even if
                # the H2D loop raised) so the registry can't leak across cycles.
                # weights_dev is re-pointed to valid CUDA storage above, so future
                # captured views are GPU-valid and need no redirect.
                cls._drop_staging_redirect(_orig_storages)

        def await_restore(_grad: Optional[torch.Tensor] = None) -> None:
            """Pause current stream awaiting restore completion."""
            for restore_event in restore_events:
                torch.cuda.current_stream().wait_event(restore_event)

        if not delay:
            execute_stash()

            def _noop_stash(_grad: Optional[torch.Tensor] = None) -> None:
                pass

            return await_restore, restore, _noop_stash

        return await_restore, restore, execute_stash

    @classmethod
    def stash_embedding_weights(
        cls,
        lookup: nn.Module,
        caller: str = "",
    ) -> Optional[
        Tuple[
            Callable[[Optional[torch.Tensor]], None],
            Callable[[Optional[torch.Tensor]], None],
            Callable[[Optional[torch.Tensor]], None],
        ]
    ]:
        """
        Stash embedding weights from HBM to CPU asynchronously.

        Starts an async copy of embedding weights from GPU (HBM) to CPU
        (pinned memory) using the shared D2H stream. HBM is freed immediately
        using ``record_stream`` to let the caching allocator handle stream
        ordering — no background thread or CPU-blocking synchronize needed.

        Args:
            lookup: A lookup module (e.g., GroupedPooledEmbeddingsLookup) containing
                embedding modules with weights to stash.

        Returns:
            A tuple of three callback functions, or None if no tensors qualify
            for stashing (e.g., all tables have ``stash_weights=False``):
            - await_restore: Pauses current stream awaiting restore completion
            - restore: Retrieves stashed data from CPU back to HBM asynchronously
            - execute_stash: Performs the actual D2H copy and frees HBM.  Takes
              an optional ``torch.Tensor`` argument so it can be registered as
              a backward hook.  In immediate mode this is a no-op (stash
              already happened).  In delayed mode (``set_delay_stash(True)``),
              this callable is auto-appended to the pending list and should be
              triggered later via ``execute_pending_stashes()``.

        Usage:
            >>> await_restore, restore, execute_stash = MemoryStashingManager.stash_embedding_weights(lookup)
            >>> # In immediate mode: stash already happened, execute_stash is no-op
            >>> # In delayed mode: call execute_pending_stashes() later to trigger

        Note:
            - Uses pinned CPU memory for efficient async transfers
            - Uses d2h_stream for stash (GPU->CPU) and h2d_stream for restore (CPU->GPU)
            - record_stream tells the caching allocator not to reuse memory until
              the D2H copy completes, avoiding GIL deadlocks from background threads
            - restore starts async copy, await_restore blocks GPU stream until complete
        """

        # Handle DDP wrapper - unwrap to get the actual module
        module = lookup.module if hasattr(lookup, "module") else lookup

        # Early return if module doesn't have embedding modules
        if not hasattr(module, "_emb_modules"):
            cls._log_once("ems_stash_embedding_weights_skipped")
            return None

        # Collect CUDA embedding weight tensors from TBE groups marked for stashing
        tensors: List[torch.Tensor] = []
        # pyrefly: ignore[not-iterable]
        for emb_module in module._emb_modules:
            if not hasattr(emb_module, "_emb_module"):
                continue
            # Check if this TBE group is marked for stashing via per-table config.
            # If _config is a GroupedEmbeddingConfig, only stash TBEs where at
            # least one table has stash_weights=True. Otherwise (e.g., in tests
            # with mock objects), stash all TBEs.
            config = getattr(emb_module, "_config", None)
            if isinstance(config, GroupedEmbeddingConfig):
                should_stash = any(
                    getattr(t, "stash_weights", False) for t in config.embedding_tables
                )
                if not should_stash:
                    continue
            inner = emb_module._emb_module
            if not hasattr(inner, "weights_dev"):
                continue
            weights_dev = inner.weights_dev
            if weights_dev is None or not weights_dev.is_cuda:
                continue
            tensors.append(weights_dev)

        if not tensors:
            return None

        cls._log_once(
            "ems_stash_embedding_weights_collected",
            {
                "caller": caller,
                "lookup": type(lookup).__name__,
                "module": type(module).__name__,
                "num_tensors": str(len(tensors)),
                "tensor_size": _tensor_size_text(tensors),
            },
        )

        if cls._delay_stash:
            await_restore, restore, execute_stash = cls._stash_tensors(
                tensors,
                label="embedding",
                delay=True,
                stash_chunk_size_bytes=cls._embedding_stash_chunk_size_bytes,
                restore_chunk_size_bytes=cls._embedding_restore_chunk_size_bytes,
                use_case="embedding",
                caller=caller,
            )

            # Wrap execute_stash to also register the restore callback,
            # which only works after stash_data is populated.
            def _deferred_stash(_grad: Optional[torch.Tensor] = None) -> None:
                execute_stash(None)
                cls._embedding_weight_restore_callbacks.append(restore)

            cls._pending_stash_callbacks.append(_deferred_stash)
            return await_restore, restore, _deferred_stash

        await_restore, restore, execute_stash = cls._stash_tensors(
            tensors,
            label="embedding",
            stash_chunk_size_bytes=cls._embedding_stash_chunk_size_bytes,
            restore_chunk_size_bytes=cls._embedding_restore_chunk_size_bytes,
            use_case="embedding",
            caller=caller,
        )
        cls._embedding_weight_restore_callbacks.append(restore)
        return await_restore, restore, execute_stash

    @classmethod
    def restore_emo_cache(
        cls,
        _grad: Optional[torch.Tensor] = None,
        sync_event: Optional[torch.cuda.Event] = None,
    ) -> None:
        """Pop and call all EMO cache restore callbacks."""
        if cls._emo_cache_restore_callbacks:
            cls._log_once(
                "emo_restore_cache_callbacks",
                {"num_callbacks": str(len(cls._emo_cache_restore_callbacks))},
                technique=OptimizationTechnique.EMS,
            )
        while cls._emo_cache_restore_callbacks:
            cls._emo_cache_restore_callbacks.pop()(None, sync_event)

    @classmethod
    def stash_emo_cache(
        cls,
        lookup: nn.Module,
        features: KeyedJaggedTensor,
    ) -> Optional[
        Tuple[
            Callable[[Optional[torch.Tensor]], None],
            Callable[[Optional[torch.Tensor]], None],
        ]
    ]:
        """
        Stash EMO cache (lxu_cache_weights) for MANAGED_CACHING TBE modules.

        For tables using ``fused_uvm_caching`` (EMO), the actual HBM consumer
        is ``lxu_cache_weights``, not ``weights_dev``. This method:

        1. Flushes dirty cache lines back to ``weights_uvm`` (the authoritative
           copy in host DDR).
        2. Frees ``lxu_cache_weights`` HBM via ``resize_(0)``.
        3. Returns restore callbacks that re-allocate the cache, reset cache
           state, and re-prefetch the current batch rows so the TBE backward
           (fused backward+optimizer) can update the correct cache slots.

        Batch_i+1 prefetch is handled separately by the pipeline via
        ``_restore_and_prefetch_embeddings`` which calls
        ``sharded_module.prefetch()`` after this restore completes.

        Args:
            lookup: A lookup module (e.g., GroupedPooledEmbeddingsLookup)
                containing TBE modules with MANAGED_CACHING tables.
            features: The KeyedJaggedTensor used in the current forward pass.
                Captured for re-prefetch at restore time.

        Returns:
            A tuple of (await_restore, restore) callbacks, or None if no
            EMO caches were stashed.
        """
        # Handle DDP wrapper
        module = lookup.module if hasattr(lookup, "module") else lookup

        if not hasattr(module, "_emb_modules"):
            return None

        feature_splits = getattr(module, "_feature_splits", None)
        if feature_splits is None:
            return None

        features_by_group = features.split(feature_splits)

        # Collect EMO TBE modules and their features
        # Each entry: (tbe_inner, group_features)
        emo_stash_data: List[Tuple[Any, KeyedJaggedTensor]] = []

        # pyre-ignore[16]: _emb_modules is dynamically set by lookup modules
        for emb_module, group_features in zip(module._emb_modules, features_by_group):
            config = getattr(emb_module, "_config", None)
            if not isinstance(config, GroupedEmbeddingConfig):
                continue

            has_emo = any(
                t.compute_kernel == EmbeddingComputeKernel.FUSED_UVM_CACHING
                for t in config.embedding_tables
            )
            if not has_emo:
                continue

            inner = getattr(emb_module, "_emb_module", None)
            if inner is None:
                continue

            if (
                not hasattr(inner, "lxu_cache_weights")
                or inner.lxu_cache_weights.numel() == 0
            ):
                continue

            emo_stash_data.append((inner, group_features))

        if not emo_stash_data:
            return None

        with record_function(f"## stash_emo_cache ({len(emo_stash_data)} TBEs) ##"):
            orig_cache_sizes: List[int] = []
            for inner, _group_features in emo_stash_data:
                inner.flush()
                orig_cache_sizes.append(
                    inner.lxu_cache_weights.untyped_storage().size()
                )
                inner.lxu_cache_weights.untyped_storage().resize_(0)

        total_freed_mb = sum(orig_cache_sizes) / (1024**2)
        cls._log_once(
            "emo_stash_cache",
            {
                "num_caches": str(len(emo_stash_data)),
                "freed_mb": f"{total_freed_mb:.2f}",
            },
            technique=OptimizationTechnique.EMS,
        )

        def restore(
            _grad: Optional[torch.Tensor] = None,
            sync_event: Optional[torch.cuda.Event] = None,
        ) -> None:
            """Restore EMO caches and re-prefetch batch_i for backward."""
            with record_function(
                f"## restore_emo_cache ({len(emo_stash_data)} TBEs) ##"
            ):
                for (tbe, group_features), orig_cache_size in zip(
                    emo_stash_data, orig_cache_sizes
                ):
                    # Step 1: Re-allocate cache HBM
                    tbe.lxu_cache_weights.untyped_storage().resize_(orig_cache_size)

                    # Step 2: Invalidate all cache slots and reset LRU/LFU
                    tbe.reset_cache_states()

                    # Step 3: Clear stale prefetch state
                    tbe.lxu_cache_locations_list.clear()
                    if hasattr(tbe, "timesteps_prefetched"):
                        tbe.timesteps_prefetched.clear()

                    # Step 4: Reset locking counter for prefetch_pipeline
                    if (
                        hasattr(tbe, "lxu_cache_locking_counter")
                        and tbe.lxu_cache_locking_counter is not None
                        and tbe.lxu_cache_locking_counter.numel() > 0
                    ):
                        tbe.lxu_cache_locking_counter.fill_(0)

                    # Step 5: Re-prefetch batch_i rows for backward.
                    # With prefetch_pipeline=True, this locks batch_i slots.
                    tbe.prefetch(
                        indices=group_features.values(),
                        offsets=group_features.offsets(),
                    )

                    # Step 6: Consume batch_i's prefetch state — pop cache
                    # locations for backward and the corresponding timestep
                    # so they stay in sync with lxu_cache_locations_list.
                    if tbe.lxu_cache_locations_list:
                        tbe.lxu_cache_locations = tbe.lxu_cache_locations_list.pop(0)
                    if (
                        hasattr(tbe, "timesteps_prefetched")
                        and tbe.timesteps_prefetched
                    ):
                        tbe.timesteps_prefetched.pop(0)

        def await_restore(_grad: Optional[torch.Tensor] = None) -> None:
            """No-op: re-prefetch runs synchronously on the current stream."""
            pass

        cls._emo_cache_restore_callbacks.append(restore)
        return await_restore, restore

    @classmethod
    def stash_optimizer_state(
        cls,
        optimizer: torch.optim.Optimizer,
        sync_event: Optional[torch.cuda.Event] = None,
        num_slices: int = 1,
        min_stash_tensor_bytes: int = DEFAULT_MIN_STASH_TENSOR_BYTES,
        max_stash_bytes: int | None = None,
    ) -> Tuple[
        Callable[[Optional[torch.Tensor]], None],
        Callable[[Optional[torch.Tensor]], None],
    ]:
        r"""
        Stash optimizer state tensors from HBM to CPU asynchronously.

        Starts an async copy of optimizer state tensors from GPU (HBM) to CPU
        (pinned memory) using the shared D2H stream. HBM is freed immediately
        using ``record_stream`` to let the caching allocator handle stream
        ordering — no background thread or CPU-blocking synchronize needed.
        Returns two callback functions for the restore phase.

        This method works with any optimizer that stores state tensors in
        ``optimizer.state``, including Shampoo (with nested
        ShampooKroneckerFactors), Adam, SGD with momentum, etc.

        Args:
            optimizer: A PyTorch optimizer containing state tensors to stash.
            sync_event: Optional CUDA event recorded on the caller's stream that
                the D2H/H2D streams wait on (required when run on a background
                thread). Forwarded to every slice's stash.
            num_slices: Number of byte-balanced slices to partition the collected
                state into for gradual restore. ``1`` (default) preserves the
                single-shot behavior. When ``> 1`` each slice is stashed
                independently and its restore is registered as a separate
                callback (slice 0 first), to be driven per-hook via
                ``restore_optimizer_state_next``; the returned ``await_restore``
                then gates on ALL slices' restore completion.
            min_stash_tensor_bytes: Inclusive minimum in bytes per local CUDA
                tensor before slicing (default 1 MiB). Zero includes all nonempty
                CUDA tensors. A custom cutoff keeps a shared storage resident
                if any of its optimizer tensors falls below the cutoff.
            max_stash_bytes (int, optional): Cap selected local optimizer-state
                storage across all slices. ``None`` retains the original selection.
                Only contiguous tensors covering an entire resizable storage
                with a single eligible entry can be selected. Zero selects
                nothing; a negative budget is invalid. Tensors are never split.

        Returns:
            A tuple of two callback functions:
            - await_restore: Pauses current stream awaiting restore completion
              (of all slices when ``num_slices > 1``)
            - restore: Retrieves stashed data from CPU back to HBM asynchronously
              (all slices when ``num_slices > 1``)

        Usage:
            >>> await_restore, restore = MemoryStashingManager.stash_optimizer_state(optimizer)
            >>> # ... HBM is freed via record_stream (allocator reclaims after D2H completes) ...
            >>> # Before optimizer.step():
            >>> restore()  # Start async restore from CPU to HBM
            >>> await_restore()  # Wait for restore to complete before using state
            >>> optimizer.step()  # Now optimizer state is available

        Note:
            - Uses pinned CPU memory for efficient async transfers
            - Uses d2h_stream for stash (GPU->CPU) and h2d_stream for restore (CPU->GPU)
            - record_stream tells the caching allocator not to reuse memory until
              the D2H copy completes, avoiding GIL deadlocks from background threads
            - restore starts async copy, await_restore blocks GPU stream until complete
            - Only dense CUDA tensors are stashed; sparse tensors, CPU tensors and
              non-tensor state are left unchanged
            - Supports nested structures like Shampoo's ShampooKroneckerFactors
        """
        tensors = _collect_optimizer_state_tensors(
            optimizer.state, min_stash_tensor_bytes
        )
        if max_stash_bytes is not None:
            tensors = _select_optimizer_stash_tensors(tensors, max_stash_bytes)
        cls._optimizer_num_slices = num_slices

        cls._log_once(
            "oms_stash_optimizer_state_collected",
            {
                "optimizer": type(optimizer).__name__,
                "min_stash_tensor_bytes": str(min_stash_tensor_bytes),
                "max_stash_bytes": str(max_stash_bytes),
                "num_tensors": str(len(tensors)),
            },
            technique=OptimizationTechnique.OMS,
        )

        if num_slices <= 1:
            await_restore, restore, _execute_stash = cls._stash_tensors(
                tensors,
                label="optimizer state",
                sync_event=sync_event,
                stash_chunk_size_bytes=cls._optimizer_stash_chunk_size_bytes,
                restore_chunk_size_bytes=cls._optimizer_restore_chunk_size_bytes,
                use_case="optimizer_state",
                caller=type(optimizer).__name__,
            )
            cls._optimizer_state_restore_callbacks.append(restore)
            return await_restore, restore

        # Gradual (throttled) restore: partition the dense optimizer state into
        # byte-balanced slices and stash each independently. Each slice's restore
        # (resize_ + H2D) is registered as its own callback so it can be driven
        # one-at-a-time by per-hook ``restore_optimizer_state_next`` calls placed
        # at progressively deeper backward FQNs -- spreading the H2D bandwidth and
        # deferring each slice's HBM allocation to a later point in backward.
        slices = _partition_tensors_into_slices(tensors, num_slices)
        logger.debug(
            "stash_optimizer_state: partitioned %d tensors into %d slices "
            "(requested %d)",
            len(tensors),
            len(slices),
            num_slices,
        )
        slice_awaits: List[Callable[[Optional[torch.Tensor]], None]] = []
        slice_restores: List[Callable[..., None]] = []
        for k, slice_tensors in enumerate(slices):
            await_restore_k, restore_k, _execute_stash_k = cls._stash_tensors(
                slice_tensors,
                label=f"optimizer state slice {k + 1}/{len(slices)}",
                sync_event=sync_event,
                stash_chunk_size_bytes=cls._optimizer_stash_chunk_size_bytes,
                restore_chunk_size_bytes=cls._optimizer_restore_chunk_size_bytes,
                use_case="optimizer_state",
                caller=type(optimizer).__name__,
            )
            slice_awaits.append(await_restore_k)
            slice_restores.append(restore_k)
            # Append in slice order so ``restore_optimizer_state_next`` (FIFO)
            # maps slice k to the k-th hook to fire.
            cls._optimizer_state_restore_callbacks.append(restore_k)

        def aggregate_await(_grad: Optional[torch.Tensor] = None) -> None:
            """Gate the current stream on EVERY slice's restore completion."""
            for slice_await in slice_awaits:
                slice_await(None)

        def restore_all(
            _grad: Optional[torch.Tensor] = None,
            sync_event: Optional[torch.cuda.Event] = None,
        ) -> None:
            """Restore all slices (used when no per-hook driver is present)."""
            for slice_restore in slice_restores:
                slice_restore(None, sync_event)

        return aggregate_await, restore_all

    @classmethod
    def stash_optimizer_state_threaded(
        cls,
        optimizer: torch.optim.Optimizer,
        num_slices: int = 1,
        min_stash_tensor_bytes: int = DEFAULT_MIN_STASH_TENSOR_BYTES,
        max_stash_bytes: int | None = None,
    ) -> "Future[Tuple[Callable[[Optional[torch.Tensor]], None], Callable[[Optional[torch.Tensor]], None]]]":
        r"""
        Submit ``stash_optimizer_state`` to a background thread.

        The worker applies the same ``min_stash_tensor_bytes`` cutoff and
        ``max_stash_bytes`` budget as inline stashing, before slicing.

        Records a CUDA event on the caller's current stream before submitting,
        so the D2H stream in the background thread correctly waits for all
        prior GPU work (e.g. ``optimizer.step()``) to complete.

        The returned ``Future`` resolves to the same
        ``(await_restore, restore)`` tuple as ``stash_optimizer_state``.
        Call ``.result()`` to block until the stash is done and retrieve the
        callbacks.
        """
        sync_event = torch.cuda.Event()
        sync_event.record(torch.cuda.current_stream())
        device = torch.cuda.current_device()

        def _work() -> Tuple[
            Callable[[Optional[torch.Tensor]], None],
            Callable[[Optional[torch.Tensor]], None],
        ]:
            torch.cuda.set_device(device)
            return cls.stash_optimizer_state(
                optimizer,
                sync_event=sync_event,
                num_slices=num_slices,
                min_stash_tensor_bytes=min_stash_tensor_bytes,
                max_stash_bytes=max_stash_bytes,
            )

        cls._optimizer_stash_async = True
        return cls.thread_submit(_work)

    @classmethod
    def restore_optimizer_state_threaded(cls) -> "Future[None]":
        """
        Submit ``restore_optimizer_state`` to a background thread.

        Records a CUDA event on the caller's current stream before submitting,
        so the H2D stream in the background thread correctly waits for all
        prior GPU work to complete before starting the CPU-to-GPU copies.

        The returned ``Future`` resolves to ``None`` once all restore
        callbacks have been executed.  The caller must still invoke
        ``await_restore`` on the main thread afterwards to make the default
        stream wait for the H2D copies to finish.
        """
        cls._log_once(
            "oms_restore_optimizer_state_threaded", technique=OptimizationTechnique.OMS
        )
        sync_event = torch.cuda.Event()
        sync_event.record(torch.cuda.current_stream())
        device = torch.cuda.current_device()

        def _work() -> None:
            torch.cuda.set_device(device)
            cls.restore_optimizer_state(None, sync_event)

        return cls.thread_submit(_work)

    @classmethod
    def restore_embedding_weights_threaded(cls) -> "Future[None]":
        """
        Submit ``restore_embedding_weights`` to a background thread.

        Records a CUDA event on the caller's current stream before submitting,
        so the H2D stream in the background thread correctly waits for all
        prior GPU work to complete before starting the CPU-to-GPU copies.

        The returned ``Future`` resolves to ``None`` once all restore
        callbacks have been executed.  The caller must still invoke
        ``await_restore`` on the main thread afterwards to make the default
        stream wait for the H2D copies to finish.
        """
        cls._log_once("ems_restore_embedding_weights_threaded")
        sync_event = torch.cuda.Event()
        sync_event.record(torch.cuda.current_stream())
        device = torch.cuda.current_device()

        def _work() -> None:
            torch.cuda.set_device(device)
            cls.restore_embedding_weights(sync_event=sync_event)

        return cls.thread_submit(_work)


def _collect_optimizer_state_tensors(
    state: Mapping[torch.Tensor, Any], min_stash_tensor_bytes: int
) -> list[torch.Tensor]:
    """Filter local tensors before splitting the state into restore slices."""
    if min_stash_tensor_bytes < 0:
        raise ValueError("min_stash_tensor_bytes must be non-negative")

    # Keep the existing fast path at 1 MiB. For other cutoffs, collect small
    # siblings too: resize_(0) would free bytes from a skipped view that the
    # restore would never copy back.
    default_cutoff = min_stash_tensor_bytes == DEFAULT_MIN_STASH_TENSOR_BYTES
    collect_minimum = min_stash_tensor_bytes if default_cutoff else 0
    tensors = [
        tensor
        for slots in state.values()
        if isinstance(slots, dict)
        for value in slots.values()
        for tensor in _collect_cuda_tensors_from_value(value, collect_minimum)
        if tensor.layout == torch.strided  # sparse tensors have no storage to free
    ]
    if default_cutoff or min_stash_tensor_bytes == 0:
        return tensors
    resident = {
        t.untyped_storage()._cdata for t in tensors if t.nbytes < min_stash_tensor_bytes
    }
    return [t for t in tensors if t.untyped_storage()._cdata not in resident]


def _partition_tensors_into_slices(
    tensors: List[torch.Tensor],
    num_slices: int,
) -> List[List[torch.Tensor]]:
    """Partition ``tensors`` into at most ``num_slices`` byte-balanced sublists.

    Tensors that share the same underlying storage (same
    ``untyped_storage().data_ptr()``) are kept together in the same slice so a
    ``resize_(0)`` / ``resize_(orig_size)`` pair is never split across slices
    (splitting shared storage would free/realloc bytes another slice still
    references, corrupting the buffer).

    Uses a greedy longest-processing-time (LPT) assignment: storage groups are
    sorted by descending byte size and each is placed into the currently
    smallest slice. This is deterministic (stable sort + first-min tie-break),
    keeping the slice schedule reproducible across ranks and in tests.

    Returns the non-empty slices in order (slice 0 first). When there are fewer
    storage groups than ``num_slices`` the result has fewer than ``num_slices``
    slices.
    """
    if num_slices <= 1 or len(tensors) <= 1:
        return [tensors] if tensors else []

    # Group tensors by shared storage, preserving first-seen order.
    groups: Dict[int, List[torch.Tensor]] = {}
    for tensor in tensors:
        storage_ptr = tensor.untyped_storage().data_ptr()
        groups.setdefault(storage_ptr, []).append(tensor)

    def group_bytes(group: List[torch.Tensor]) -> int:
        # Count each distinct storage once; tensors in a group share storage.
        return group[0].untyped_storage().nbytes()

    n = min(num_slices, len(groups))
    bins: List[List[torch.Tensor]] = [[] for _ in range(n)]
    bin_bytes: List[int] = [0] * n

    # Largest groups first; assign each to the currently smallest bin.
    for group in sorted(groups.values(), key=group_bytes, reverse=True):
        idx = min(range(n), key=lambda i: bin_bytes[i])
        bins[idx].extend(group)
        bin_bytes[idx] += group_bytes(group)

    return [b for b in bins if b]


def _select_optimizer_stash_tensors(
    tensors: Sequence[torch.Tensor],
    max_stash_bytes: int,
) -> List[torch.Tensor]:
    """Pick the largest tensors that fit the budget, before slicing."""
    if max_stash_bytes < 0:
        raise ValueError("max_stash_bytes must be non-negative")
    # The pinned copy stores logical values in contiguous order. Restoring it
    # must also preserve the original byte layout for other views and DCP.
    by_storage: dict[int, torch.Tensor | None] = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key = storage._cdata
        if key in by_storage:
            # Two eligible entries can describe the same bytes differently.
            by_storage[key] = None
        elif (
            tensor.nbytes == storage.nbytes()
            and tensor.storage_offset() == 0
            and tensor.is_contiguous()
            and not tensor.is_conj()
            and not tensor.is_neg()
            and not tensor.requires_grad
            and not tensor.is_inference()
            and storage.resizable()
        ):
            by_storage[key] = tensor
        else:
            by_storage[key] = None
    candidates = [t for t in by_storage.values() if t is not None]
    # Prefer fewer copies and keep traversal order for equal-sized candidates.
    candidates.sort(key=lambda tensor: tensor.nbytes, reverse=True)
    selected = []
    remaining = max_stash_bytes
    for tensor in candidates:
        if tensor.nbytes <= remaining:
            selected.append(tensor)
            remaining -= tensor.nbytes
    return selected


def _collect_cuda_tensors_from_value(
    value: Any,
    min_size_bytes: int = DEFAULT_MIN_STASH_TENSOR_BYTES,
) -> List[torch.Tensor]:
    """
    Recursively collect CUDA tensors from a value.

    Handles nested structures like:
    - Direct tensors
    - Sharded optimizer state (ShardedTensor / DTensor), unwrapped to their
      local shard tensor(s)
    - Tuples/lists of tensors (e.g., Shampoo's factor_matrices)
    - Objects with tensor attributes (e.g., ShampooKroneckerFactors)
    - Nested dicts

    Args:
        value: The value to extract tensors from.
        min_size_bytes: Minimum tensor size in bytes to include. Tensors smaller
            than this threshold are skipped to avoid overhead of stashing small
            tensors. Default is 1MB.

    Returns:
        List of CUDA tensors found in the value that meet the size threshold.
    """
    tensors: List[torch.Tensor] = []

    if isinstance(value, ShardedTensor):
        for shard in value.local_shards():
            tensors.extend(
                _collect_cuda_tensors_from_value(shard.tensor, min_size_bytes)
            )
    elif isinstance(value, DTensor):
        tensors.extend(
            _collect_cuda_tensors_from_value(value.to_local(), min_size_bytes)
        )
    elif isinstance(value, torch.Tensor):
        if value.is_cuda and value.numel() > 0:
            tensor_size_bytes = value.numel() * value.element_size()
            if tensor_size_bytes >= min_size_bytes:
                tensors.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            tensors.extend(_collect_cuda_tensors_from_value(item, min_size_bytes))
    elif isinstance(value, dict):
        for v in value.values():
            tensors.extend(_collect_cuda_tensors_from_value(v, min_size_bytes))
    elif hasattr(value, "__dataclass_fields__"):
        # Handle dataclass-like objects (e.g., ShampooKroneckerFactors)
        for field_name in value.__dataclass_fields__:
            field_value = getattr(value, field_name, None)
            if field_value is not None:
                tensors.extend(
                    _collect_cuda_tensors_from_value(field_value, min_size_bytes)
                )
    elif hasattr(value, "__dict__"):
        # Handle generic objects with attributes
        for attr_value in value.__dict__.values():
            tensors.extend(_collect_cuda_tensors_from_value(attr_value, min_size_bytes))

    return tensors


@dataclass(frozen=True)
class StashingConfig:
    """One stashing technique a pipeline asked for, and whether it will run.

    Attributes:
        technique: ``OptimizationTechnique.EMS`` or ``OptimizationTechnique.OMS``.
        enabled: Whether the technique will actually stash. False when it was
            requested but turned off.
        disabled_reason: Why a requested technique is off. Required when
            ``enabled`` is False.
        restore_fqns: Modules whose backward hooks restore the stashed state.
        hook_position: Which parameter inside each restore module is hooked.
        stash_chunk_size_mb: Chunk size of the device-to-host copy.
        restore_chunk_size_mb: Chunk size of the host-to-device copy.
        extra: Settings only this pipeline has, logged under their own keys.
    """

    technique: OptimizationTechnique
    enabled: bool
    disabled_reason: Optional[str] = None
    restore_fqns: Sequence[str] = ()
    hook_position: Optional[float] = None
    stash_chunk_size_mb: Optional[int] = None
    restore_chunk_size_mb: Optional[int] = None
    extra: Mapping[str, object] = field(default_factory=dict)


def log_memory_stashing_config(
    pipeline_type: str,
    configs: Sequence[StashingConfig],
    model: Optional[nn.Module] = None,
) -> None:
    """Log one ``ems_config`` / ``oms_config`` event per requested technique.

    A technique that is off is logged under ``OptimizationTechnique.NONE``, so
    adoption counts keyed on the technique only see jobs that stash. Pass the
    sharded ``model`` to add the embedding tables this rank stashes. Never
    raises: a logging failure must not fail pipeline construction.
    """
    for config in configs:
        try:
            _log_stashing_config(pipeline_type, config, model)
        except Exception:
            logger.warning(
                "Failed to log %s memory stashing config",
                config.technique.value,
                exc_info=True,
            )


def _log_stashing_config(
    pipeline_type: str, config: StashingConfig, model: Optional[nn.Module]
) -> None:
    metadata: Dict[str, str] = {
        "pipeline_type": pipeline_type,
        "enabled": str(config.enabled),
        "restore_fqns": json.dumps([str(fqn) for fqn in config.restore_fqns]),
    }
    if not config.enabled:
        metadata["disabled_reason"] = config.disabled_reason or "unspecified"
    for key, value in (
        ("hook_position", config.hook_position),
        ("stash_chunk_size_mb", config.stash_chunk_size_mb),
        ("restore_chunk_size_mb", config.restore_chunk_size_mb),
    ):
        if value is not None:
            metadata[key] = str(value)
    for key, value in config.extra.items():
        metadata[key] = (
            json.dumps(value) if isinstance(value, (list, tuple, dict)) else str(value)
        )
    if config.technique == OptimizationTechnique.EMS and model is not None:
        # The event is still worth logging without the table summary.
        try:
            metadata.update(_stashed_embedding_tables(model))
        except Exception:
            logger.warning("Failed to read the stashed embedding tables", exc_info=True)

    technique = config.technique if config.enabled else OptimizationTechnique.NONE
    if config.technique == OptimizationTechnique.EMS:
        log_ems_config(metadata, technique=technique)
    elif config.technique == OptimizationTechnique.OMS:
        # Looked up at call time: logging_handlers can come from an older base
        # package than this module, one that predates log_oms_config.
        log_oms_config = getattr(logging_handlers, "log_oms_config", None)
        if log_oms_config is not None:
            log_oms_config(metadata, technique=technique)
    else:
        raise ValueError(f"not a memory stashing technique: {config.technique}")


def _stashed_embedding_tables(model: nn.Module) -> Dict[str, str]:
    """The embedding tables this rank stashes, and the HBM bytes they free.

    Read from the sharded lookups, because ``stash_weights`` is resolved at
    sharding time and can be set on the sharded tables afterwards. The
    unsharded table configs do not reflect either.
    """
    names: List[str] = []
    num_bytes = 0
    for module in model.modules():
        # ``_lookups`` is a plain list, so ``modules()`` never visits it.
        # pyrefly: ignore [not-iterable]
        for lookup in getattr(module, "_lookups", None) or []:
            inner = lookup.module if hasattr(lookup, "module") else lookup
            for emb_module in getattr(inner, "_emb_modules", None) or []:
                config = getattr(emb_module, "_config", None)
                tables = [
                    table
                    for table in getattr(config, "embedding_tables", None) or []
                    if getattr(table, "stash_weights", False)
                ]
                if not tables:
                    continue
                names.extend(table.name for table in tables)
                # Matches stash_embedding_weights: the whole group is stashed.
                weights = getattr(
                    getattr(emb_module, "_emb_module", None), "weights_dev", None
                )
                if weights is not None and weights.is_cuda:
                    num_bytes += weights.numel() * weights.element_size()
    return {
        "num_stash_tables": str(len(names)),
        "stash_table_names": ",".join(names),
        "stash_bytes_rank": str(num_bytes),
    }
