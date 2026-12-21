#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
import logging
import os
from contextlib import contextmanager
from functools import lru_cache
from typing import (
    Callable,
    cast,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

import torch
import torch.distributed as dist
from fbgemm_gpu.permute_pooled_embedding_modules_split import (
    PermutePooledEmbeddingsSplit,
)
from torch import nn
from torch.autograd.profiler import record_function
from torchrec.distributed._collective_tag import (
    _collective_tag_from,
    _COLLECTIVE_TAG_MAX_BYTES,
)
from torchrec.distributed.collective_utils import validate_collectives_enabled
from torchrec.distributed.comm_ops import (
    _column_permute_map,
    _has_column_permute_buffers,
    _pooled_codec_op,
    all_gather_base_pooled,
    alltoall_pooled,
    alltoall_sequence,
    AllToAllSingle,
    fold_row_permute_into_seq_decode,
    get_gradient_division,
    get_use_sync_collectives,
    init_seq_a2a_backward_pg,
    is_fake_pg,
    pg_name,
    precompute_seq_a2a_send,
    reduce_scatter_base_pooled,
    reduce_scatter_v_per_feature_pooled,
    reduce_scatter_v_pooled,
    SeqA2APrecomputedSend,
    SIDE_STREAM_OUTPUT_ENCODE_ENV,
    variable_batch_alltoall_pooled,
)
from torchrec.distributed.embedding_types import KJTList
from torchrec.distributed.global_settings import get_propogate_device
from torchrec.distributed.types import (
    Awaitable,
    NoWait,
    QuantizedCommCodecs,
    rank_device,
)
from torchrec.fx.utils import fx_marker
from torchrec.pt2.checks import is_pt2_compiling, is_torchdynamo_compiling
from torchrec.sparse.jagged_tensor import _pin_and_move, JaggedTensor, KeyedJaggedTensor
from torchrec.streamable import Multistreamable

# _safe_tolist and _cuda_to_cpu_safe were added in D101235037 / D101269943.
# Older torch package exports freeze jagged_tensor.py from before those diffs,
# so the symbols may not exist during repackaging.  The fallbacks use plain
# .tolist() / .cpu() — slightly slower on AMD/HIP but functionally correct.
try:
    from torchrec.sparse.jagged_tensor import _safe_tolist
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.dist_data.import_failure._safe_tolist"
    )

    def _safe_tolist(tensor: torch.Tensor) -> List[int]:  # type: ignore[misc]
        return tensor.tolist()


try:
    from torchrec.sparse.jagged_tensor import _cuda_to_cpu_safe
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.dist_data.import_failure._cuda_to_cpu_safe"
    )

    def _cuda_to_cpu_safe(tensor: torch.Tensor) -> torch.Tensor:  # type: ignore[misc]
        return tensor.cpu()


# Added with the async length_per_key prefetch. An older torch package export
# freezes jagged_tensor.py without it; the prefetch is then a no-op, because it must
# recat exactly as `KeyedJaggedTensor.dist_init` does.
try:
    from torchrec.sparse.jagged_tensor import _recat_fixed_stride

    _HAS_RECAT_FIXED_STRIDE: bool = True
except ImportError:
    torch._C._log_api_usage_once(
        "torchrec.distributed.dist_data.import_failure._recat_fixed_stride"
    )
    _HAS_RECAT_FIXED_STRIDE = False

    def _recat_fixed_stride(  # type: ignore[misc]
        recat: torch.Tensor,
        stride_per_rank: List[int],
        lengths: torch.Tensor,
        values: torch.Tensor,
        weights: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError("needs torchrec.sparse.jagged_tensor's version")


try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:merge_pooled_embeddings")
    torch.ops.load_library(
        "//deeplearning/fbgemm/fbgemm_gpu:merge_pooled_embeddings_cpu"
    )
except OSError:
    pass

# Event logging is optional: torch.package inference bundles strip
# logging_handlers, and OSS users get the no-op stub. Catch broad Exception
# (not just ImportError) to match the defensive idiom in
# torchrec/distributed/train_pipeline/train_pipelines.py — a degraded
# telemetry dependency must not break dist_data import.
try:
    from torchrec.distributed.logging_handlers import (
        EventLoggingHandler,
        TorchrecComponent,
    )
    from torchrec.distributed.logging_utils import EventType

    _HAS_EVENT_LOGGER: bool = True
except Exception:
    # Track via _log_api_usage_once so we can quantify the torch.package /
    # OSS callers still missing logging_handlers and remove this try/except
    # once those exports are updated.
    torch._C._log_api_usage_once(
        "torchrec.distributed.dist_data.import_failure.logging_handlers"
    )
    _HAS_EVENT_LOGGER: bool = False


logger: logging.Logger = logging.getLogger()

_UNIFORM_RECAT_CACHE_JK: str = "pytorch/torchrec:enable_uniform_recat_cache"


def _check_pg_for_nccl_error(pg: dist.ProcessGroup) -> None:
    """Raise if the ProcessGroup has been flagged with an NCCL timeout or error.

    No-op under torch.compile: the check reaches into the c10d backend via
    pg._get_backend(), which Dynamo sees as an unregistered member on an
    OpaqueObject (the ProcessGroup) and raises UnsafeScriptObjectError under
    fullgraph=True. This is a runtime safety check that only matters with real
    collective communication, not during graph tracing.
    """
    if is_torchdynamo_compiling():
        return
    try:
        backend = pg._get_backend(torch.device("cuda"))
    except RuntimeError:
        # RuntimeError: cannot get cuda device for cpu machines
        # Exit gracefully
        torch._C._log_api_usage_once(
            "_check_pg_for_nccl_error: could not get cuda backend"
        )
        return
    if not hasattr(backend, "get_error"):
        return
    error = backend.get_error()
    if error != torch._C._distributed_c10d.ErrorType.SUCCESS:
        pg_name = pg.group_name
        pg_desc = pg.group_desc
        raise RuntimeError(
            f"NCCL error detected on ProcessGroup "
            f"(name={pg_name}, desc={pg_desc}, error={error}). "
            f"Aborting to prevent silent data corruption "
            f"from collective failure."
        )


_INT32_MAX: int = 2_147_483_647
_INT64_MAX: int = 9_223_372_036_854_775_807

_DTYPE_MAX: Dict[torch.dtype, int] = {
    torch.int32: _INT32_MAX,
    torch.int64: _INT64_MAX,
}

_TORCHREC_OVERFLOW_DEBUG: bool = os.environ.get("TORCHREC_OVERFLOW_DEBUG", "0") == "1"

PINNED_LIST_COPY_ENV: str = "TORCHREC_PINNED_LIST_COPY"


def _pinned_list_copy_enabled() -> bool:
    """TORCHREC_PINNED_LIST_COPY=1: see `_list_to_device`. Default off."""
    return os.environ.get(PINNED_LIST_COPY_ENV, "0") == "1"


def _list_to_device(
    data: Sequence[int],
    device: Optional[torch.device],
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """
    Returns `torch.tensor(data, device=device, dtype=dtype)`.

    With TORCHREC_PINNED_LIST_COPY=1 and a CUDA device, `data` is staged in pinned
    memory and copied without blocking the host; a copy from pageable memory makes
    the host wait until the work queued on the current stream drains. The copy is
    still issued on the current stream, so work on that stream, or on a stream
    that waits on it like the all-to-all, sees the data.
    """
    if (
        device is None
        or device.type != "cuda"
        or is_pt2_compiling()
        or not _pinned_list_copy_enabled()
    ):
        return torch.tensor(data, device=device, dtype=dtype)
    return _pin_and_move(torch.tensor(data, device="cpu", dtype=dtype), device)


KJT_DEVICE_INPUT_SPLITS_ENV: str = "TORCHREC_KJT_DEVICE_INPUT_SPLITS"


def _kjt_device_input_splits_enabled() -> bool:
    """TORCHREC_KJT_DEVICE_INPUT_SPLITS=1: see `_get_kjt_input_split_tensors`.
    Default off."""
    return os.environ.get(KJT_DEVICE_INPUT_SPLITS_ENV, "0") == "1"


KJT_ASYNC_LENGTH_PER_KEY_ENV: str = "TORCHREC_KJT_ASYNC_LENGTH_PER_KEY"


def _kjt_async_length_per_key_enabled() -> bool:
    """TORCHREC_KJT_ASYNC_LENGTH_PER_KEY=1: see
    `KJTAllToAllTensorsAwaitable.prefetch_length_per_key`. Default off."""
    return os.environ.get(KJT_ASYNC_LENGTH_PER_KEY_ENV, "0") == "1"


def _safe_tolist_2d(tensor: torch.Tensor) -> List[List[int]]:
    """2D analog of _safe_tolist. Avoids the device-wide sync from .tolist().

    Delegates the actual stream-scoped D2H copy to _cuda_to_cpu_safe (defined
    in jagged_tensor.py); this wrapper exists only so the return type can be
    pinned to List[List[int]] for callers in this file. _safe_tolist returns
    List[int] to preserve TorchScript compatibility on KeyedJaggedTensor;
    dist_data.py is not scripted, so a concrete 2D return type is fine here.

    Killswitch: pytorch/torchrec:killswitch_safe_tolist (default on). When off,
    falls back to plain tensor.tolist() — the literal pre-fix call — so the
    revert path is bit-exact, not just behaviorally equivalent.
    TORCHREC_PINNED_SAFE_TOLIST="1" selects the helper's pinned destination;
    an unset variable or any other value selects pageable staging. Both modes
    retain its explicit current-stream wait. The existing killswitch controls
    whether this wrapper uses that helper at all.
    """
    if not tensor.is_cuda:
        return tensor.tolist()
    # During torch.compile tracing, fall back to plain .tolist()
    # (see _safe_tolist in jagged_tensor.py for details).
    if is_torchdynamo_compiling() or not torch._utils_internal.justknobs_check(
        "pytorch/torchrec:killswitch_safe_tolist"
    ):
        return tensor.tolist()
    return _cuda_to_cpu_safe(tensor).tolist()


def _check_int_overflow(
    caller: str,
    values: List[int],
    value_name: str,
    target_dtype: torch.dtype = torch.int32,
    **context: object,
) -> bool:
    """Check if any value in the list overflows the target dtype or is negative.

    Raises RuntimeError when corruption is detected so that training fails early
    instead of producing silent data corruption. Used to debug (corrupted
    batch sizes causing int32 overflow in _get_recat).

    Gated behind the TORCHREC_OVERFLOW_DEBUG=1 environment variable. When not
    enabled, this function is a no-op and returns False immediately.

    Returns True if overflow was detected (only reachable if caller catches the
    RuntimeError).
    """
    if not _TORCHREC_OVERFLOW_DEBUG:
        return False
    if not values:
        return False
    dtype_max = _DTYPE_MAX.get(target_dtype)
    if dtype_max is None:
        return False
    max_val = max(values)
    min_val = min(values)
    context_str = ", ".join(f"{k}={v}" for k, v in context.items())
    if max_val > dtype_max or min_val < 0:
        msg = (
            f"{caller}: corrupted {value_name} detected "
            f"(target_dtype={target_dtype}). "
            f"max={max_val}, min={min_val}, "
            f"values={values}, {context_str}"
        )
        logger.error(msg)
        raise RuntimeError(msg)
    logger.info(
        f"{caller}: {value_name} ok "
        f"(target_dtype={target_dtype}). "
        f"max={max_val}, min={min_val}, "
        f"values={values}, {context_str}"
    )
    return False


def _get_recat_data(
    local_split: int,
    num_splits: int,
    stagger: int,
    device: Optional[torch.device],
) -> Tuple[Tuple[int, ...], torch.Tensor]:
    feature_order: List[int] = [
        x + num_splits // stagger * y
        for x in range(num_splits // stagger)
        for y in range(stagger)
    ]
    recat = tuple(
        i + j * local_split for i in range(local_split) for j in feature_order
    )
    try:
        recat_tensor = _list_to_device(recat, device, torch.int32)
    except RuntimeError as e:
        recat_sample = recat if len(recat) <= 16 else recat[:8] + recat[-8:]
        logger.error(
            f"_get_recat: int32 recat tensor creation failed: {e}. "
            f"recat_len={len(recat)}, "
            f"recat_sample={recat_sample}, "
            f"local_split={local_split}, "
            f"num_splits={num_splits}, "
            f"stagger={stagger}. "
        )
        raise
    return recat, recat_tensor


def _get_recat_tensor(
    local_split: int,
    num_splits: int,
    stagger: int,
    device: Optional[torch.device],
) -> torch.Tensor:
    feature_order = (
        torch.arange(num_splits, device=device, dtype=torch.int32)
        .view(stagger, -1)
        .transpose(0, 1)
        .flatten()
    )
    return (
        torch.arange(local_split, device=device, dtype=torch.int32).unsqueeze(1)
        + feature_order.unsqueeze(0) * local_split
    ).flatten()


@lru_cache(maxsize=128)
def _get_recat_data_cached(
    local_split: int,
    num_splits: int,
    stagger: int,
    device: Optional[torch.device],
) -> torch.Tensor:
    return _get_recat_tensor(local_split, num_splits, stagger, device)


def _check_stagger(num_splits: int, stagger: int) -> None:
    if stagger < 1 or num_splits % stagger != 0:
        raise ValueError(
            f"stagger must be a positive divisor of the number of splits, got "
            f"stagger={stagger}, num_splits={num_splits}"
        )


def _normalize_recat_device(
    device: Optional[torch.device],
) -> Optional[torch.device]:
    if device is not None and device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _apply_variable_batch_per_rank_if_needed(
    recat: Tuple[int, ...],
    recat_tensor: torch.Tensor,
    local_split: int,
    batch_size_per_rank: Optional[List[int]],
) -> torch.Tensor:
    if batch_size_per_rank is None or is_torchdynamo_compiling():
        return recat_tensor

    vb_per_rank_condition = any(
        bs != batch_size_per_rank[0] for bs in batch_size_per_rank
    )

    if not vb_per_rank_condition:
        return recat_tensor

    num_splits = len(batch_size_per_rank)
    batch_size_per_feature = list(
        itertools.chain.from_iterable(
            itertools.repeat(x, local_split)
            # pyrefly: ignore[not-iterable]
            for x in batch_size_per_rank
        )
    )
    permuted_batch_size_per_feature = [batch_size_per_feature[r] for r in recat]
    input_offset = [0] + list(itertools.accumulate(batch_size_per_feature))
    output_offset = [0] + list(itertools.accumulate(permuted_batch_size_per_feature))

    _check_int_overflow(
        "_get_recat",
        batch_size_per_rank,
        "batch_size_per_rank",
        local_split=local_split,
        num_splits=num_splits,
    )
    _check_int_overflow(
        "_get_recat",
        input_offset,
        "input_offset",
        local_split=local_split,
        num_splits=num_splits,
    )
    _check_int_overflow(
        "_get_recat",
        output_offset,
        "output_offset",
        local_split=local_split,
        num_splits=num_splits,
    )

    try:
        input_offset_tensor = _list_to_device(
            input_offset, recat_tensor.device, torch.int32
        )
        output_offset_tensor = _list_to_device(
            output_offset, recat_tensor.device, torch.int32
        )
    except RuntimeError as e:
        logger.error(
            f"_get_recat: int32 tensor creation failed: {e}. "
            f"batch_size_per_rank={batch_size_per_rank}, "
            f"input_offset={input_offset}, "
            f"output_offset={output_offset}, "
            f"local_split={local_split}, "
            f"num_splits={num_splits}. "
        )
        raise

    return torch.ops.fbgemm.expand_into_jagged_permute(
        recat_tensor,
        input_offset_tensor,
        output_offset_tensor,
        output_offset[-1],
    )


def _apply_variable_batch_per_rank_tensor_if_needed(
    recat_tensor: torch.Tensor,
    local_split: int,
    batch_size_per_rank: Optional[List[int]],
) -> torch.Tensor:
    if batch_size_per_rank is None or is_torchdynamo_compiling():
        return recat_tensor

    vb_per_rank_condition = any(
        bs != batch_size_per_rank[0] for bs in batch_size_per_rank
    )

    if not vb_per_rank_condition:
        return recat_tensor

    num_splits = len(batch_size_per_rank)
    max_offset = sum(batch_size_per_rank) * local_split
    if min(batch_size_per_rank) < 0 or max_offset > _INT32_MAX:
        msg = (
            "_get_recat: int32 tensor creation failed: offset overflow. "
            f"batch_size_per_rank={batch_size_per_rank}, "
            f"max_offset={max_offset}"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    _check_int_overflow(
        "_get_recat",
        batch_size_per_rank,
        "batch_size_per_rank",
        local_split=local_split,
        num_splits=num_splits,
    )
    batch_size_per_feature = _list_to_device(
        batch_size_per_rank,
        recat_tensor.device,
        torch.int32,
    ).repeat_interleave(
        local_split,
        output_size=num_splits * local_split,
    )
    permuted_batch_size_per_feature = batch_size_per_feature[recat_tensor]
    input_offset_tensor = torch.cat(
        (
            batch_size_per_feature.new_zeros(1),
            batch_size_per_feature.cumsum(0, dtype=torch.int32),
        )
    )
    output_offset_tensor = torch.cat(
        (
            permuted_batch_size_per_feature.new_zeros(1),
            permuted_batch_size_per_feature.cumsum(0, dtype=torch.int32),
        )
    )

    if _TORCHREC_OVERFLOW_DEBUG:
        _check_int_overflow(
            "_get_recat",
            input_offset_tensor.tolist(),
            "input_offset",
            local_split=local_split,
            num_splits=num_splits,
        )
        _check_int_overflow(
            "_get_recat",
            output_offset_tensor.tolist(),
            "output_offset",
            local_split=local_split,
            num_splits=num_splits,
        )

    return torch.ops.fbgemm.expand_into_jagged_permute(
        recat_tensor,
        input_offset_tensor,
        output_offset_tensor,
        max_offset,
    )


def _get_recat(
    local_split: int,
    num_splits: int,
    stagger: int = 1,
    device: Optional[torch.device] = None,
    batch_size_per_rank: Optional[List[int]] = None,
    cached: bool = False,
) -> Optional[torch.Tensor]:
    """
    Calculates relevant recat indices required to reorder AlltoAll collective.

    Args:
        local_split (int): number of features in local split.
        num_splits (int): number of splits (typically WORLD_SIZE).
        stagger (int): secondary reordering, (typically 1, but
            `WORLD_SIZE/LOCAL_WORLD_SIZE` for TWRW). Must be a positive divisor of
            `num_splits`.
        device (Optional[torch.device]): device on which buffer will be allocated.
        batch_size_per_rank (Optional[List[int]]): batch size per rank, needed for
            variable batch size.
        cached (bool): whether to reuse the base recat data and tensor. Note:
            Dynamo traces through lru_cache wrappers without preserving cache state,
            so compiled execution does not benefit from this cache.

    Returns:
        Optional[torch.Tensor]: recat tensor, None if local rank is empty.

    Example::

        _recat(2, 4, 1)
            # [0, 2, 4, 6, 1, 3, 5, 7]
        _recat(2, 4, 2)
            # [0, 4, 2, 6, 1, 5, 3, 7]
        _recat(0, 4, 2)
            # None
    """

    with record_function("## all2all_data:recat_permute_gen ##"):
        _check_stagger(num_splits, stagger)
        if local_split == 0:
            return None

        device = _normalize_recat_device(device)
        if cached:
            recat_tensor = _get_recat_data_cached(
                local_split,
                num_splits,
                stagger,
                device,
            )
            return _apply_variable_batch_per_rank_tensor_if_needed(
                recat_tensor,
                local_split,
                batch_size_per_rank,
            )
        recat, recat_tensor = _get_recat_data(
            local_split,
            num_splits,
            stagger,
            device,
        )
        return _apply_variable_batch_per_rank_if_needed(
            recat,
            recat_tensor,
            local_split,
            batch_size_per_rank,
        )


class _MergePooledEmbeddingsModuleImpl(torch.nn.Module):
    """
    Does the merge_pooled_embeddings operation. Separate module necessary for lowering.

    Args:
        device (torch.device): device for fbgemm.merge_pooled_embeddings
    """

    def __init__(
        self,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.current_device = device

    # the method will be used by inference application to update the
    # device information
    @torch.jit.export
    def set_device(self, device_str: str) -> None:
        self.current_device = torch.device(device_str)

    def forward(self, tensors: List[torch.Tensor], cat_dim: int) -> torch.Tensor:
        """
        Here we assume input tensors are:
        [TBE_output_0, ..., TBE_output_(n-1)]
        """
        B = tensors[0].size(1 - cat_dim)
        return torch.ops.fbgemm.merge_pooled_embeddings(
            tensors,
            B,
            self.current_device,
            cat_dim,
        )


class MergePooledEmbeddingsModule(torch.nn.Module):
    """
    This module is used for merge_pooled_embedding_optimization.
    _MergePooledEmbeddingsModuleImpl provides the `set_device` API
    to set device at model loading time.

    Args:
        device (torch.device): device for fbgemm.merge_pooled_embeddings
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.impl = _MergePooledEmbeddingsModuleImpl(device)

    # This method can be used by an inference runtime to update the
    # device information for this module.
    @torch.jit.export
    def set_device(self, device_str: str) -> None:
        self.impl.set_device(device_str)

    def forward(self, tensors: List[torch.Tensor], cat_dim: int) -> torch.Tensor:
        """
        Calls _MergePooledEmbeddingsModuleImpl with tensors and cat_dim.

        Args:
            tensors (List[torch.Tensor]): list of embedding tensors.
            cat_dim (int): which dimension you would like to concatenate on.

        Returns:
            torch.Tensor: merged embeddings.
        """
        merged_embeddings = self.impl(tensors, cat_dim)
        return merged_embeddings


class SplitsAllToAllAwaitable(Awaitable[List[List[int]]]):
    """
    Awaitable for splits AlltoAll.

    Args:
        input_tensors (List[torch.Tensor]): tensor of splits to redistribute.
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
    """

    def __init__(
        self,
        input_tensors: List[torch.Tensor],
        pg: dist.ProcessGroup,
        collective_tag: Optional[int] = None,
        collective_tag_parts: Optional[Tuple[object, ...]] = None,
    ) -> None:
        super().__init__()
        self._pg: dist.ProcessGroup = pg
        self.num_workers: int = pg.size()
        self._collective_tag = collective_tag
        self._collective_tag_parts = collective_tag_parts
        self._num_original_tensors = len(input_tensors)
        self._input_list: Optional[List[List[int]]] = None
        self._wait_complete: bool = False

        # Append tag tensor for collective mismatch validation.
        # Requires non-empty input_tensors to inherit device/dtype.
        self._tag_appended: bool = False
        # PG identity, populated only when validation is enabled.
        self._pg_name: str = ""
        self._pg_rank: int = -1
        # PG-local index -> global rank, for the mismatch event.
        self._pg_global_ranks: List[int] = []
        if (
            collective_tag is not None
            and validate_collectives_enabled()
            and input_tensors
        ):
            dtype = input_tensors[0].dtype
            if collective_tag > torch.iinfo(dtype).max:
                raise ValueError(
                    f"Collective tag {collective_tag} exceeds {dtype} range "
                    f"(max={torch.iinfo(dtype).max}). "
                    f"Splits tensors should be int32 or int64."
                )
            tag_tensor = _list_to_device(
                [collective_tag] * self.num_workers, input_tensors[0].device, dtype
            )
            input_tensors = input_tensors + [tag_tensor]
            self._tag_appended = True
            self._pg_name = pg_name(pg)
            self._pg_rank = pg.rank()
            self._pg_global_ranks = [
                dist.get_global_rank(pg, i) for i in range(self.num_workers)
            ]

        if is_torchdynamo_compiling():
            # TODO(ivankobzarev) Remove this dynamo condition once dynamo functional collectives remapping does not emit copy_
            # https://github.com/pytorch/pytorch/issues/122788
            with record_function("## all2all_data:kjt splits ##"):
                input_tensor = torch.stack(input_tensors, dim=1).flatten()
                self._input_tensor = input_tensor
                if is_fake_pg(pg):
                    self._output_tensor = torch.empty(
                        [self.num_workers * len(input_tensors)],
                        device=input_tensors[0].device,
                        dtype=input_tensors[0].dtype,
                    )

                    self._output_tensor = input_tensor[
                        : input_tensor.size(0) // 2
                    ].repeat(2)
                else:
                    self._output_tensor = (
                        # pyrefly: ignore[implicit-import]
                        dist._functional_collectives.all_to_all_single(
                            input_tensor,
                            output_split_sizes=None,
                            input_split_sizes=None,
                            group=pg,
                        )
                    )
            # To avoid hasattr in _wait_impl to check self._splits_awaitable
            # pyrefly: ignore [bad-assignment]
            self._splits_awaitable = None
        else:
            with record_function("## all2all_data:kjt splits ##"):
                self._output_tensor: torch.Tensor = torch.empty(
                    [self.num_workers * len(input_tensors)],
                    device=input_tensors[0].device,
                    dtype=input_tensors[0].dtype,
                )
                input_tensor = torch.stack(input_tensors, dim=1).flatten()
                self._input_tensor = input_tensor
                # pyrefly: ignore [bad-assignment]
                self._splits_awaitable: dist.Work = dist.all_to_all_single(
                    output=self._output_tensor,
                    input=input_tensor,
                    group=pg,
                    async_op=not is_torchdynamo_compiling(),
                )

    def _get_work_sequence_number(self) -> str:
        if not isinstance(self._splits_awaitable, dist.Work):
            return "unavailable"
        try:
            # The PG counter may already include later collectives.
            return str(self._splits_awaitable._get_sequence_number())
        except (AttributeError, RuntimeError):
            return "unavailable"

    def _log_mismatch_event(
        self,
        label: str,
        expected: int,
        tag_row: List[int],
        sequence_number: str,
    ) -> None:
        if not _HAS_EVENT_LOGGER:
            return
        # Logging must not suppress the caller's diagnostic RuntimeError.
        try:
            # Emit both global and PG-local ranks (they differ on sub-PGs).
            mismatched_pg_local = [i for i, t in enumerate(tag_row) if t != expected]
            mismatched_global = [self._pg_global_ranks[i] for i in mismatched_pg_local]
            global_rank = (
                self._pg_global_ranks[self._pg_rank]
                if 0 <= self._pg_rank < len(self._pg_global_ranks)
                else -1
            )
            EventLoggingHandler.log_event(
                component=TorchrecComponent.INPUT_DIST.value,
                event_name="SplitsAllToAllAwaitable.collective_tag_mismatch",
                event_type=EventType.FAILURE,
                metadata={
                    "collective_label": label,
                    "collective_kind": str(
                        self._collective_tag_parts[0]
                        if self._collective_tag_parts
                        else "unknown"
                    ),
                    "expected_tag": str(expected),
                    "received_tags": str(tag_row),
                    "mismatched_peer_global_ranks": str(mismatched_global),
                    "mismatched_peer_pg_ranks": str(mismatched_pg_local),
                    "pg_name": self._pg_name,
                    "collective_sequence_number": sequence_number,
                    "pg_rank": str(self._pg_rank),
                    "global_rank": str(global_rank),
                    "world_size": str(self.num_workers),
                },
                error_message=f"All2All collective mismatch on {label}",
            )
        except Exception:
            logger.exception(
                "Failed to emit collective_tag_mismatch event; "
                "skipping logging the event."
            )

    def _wait_impl(self) -> List[List[int]]:
        # Can not use is_torchdynamo_compiling(), as every such condition should be independent for compilation with graph breaks.
        if isinstance(self._splits_awaitable, dist.Work):
            self._splits_awaitable.wait()

        ret = _safe_tolist_2d(self._output_tensor.view(self.num_workers, -1).T)

        # After .tolist() the CPU has blocked on the GPU.  If a prior
        # collective timed out the watchdog will have flagged the PG by now.
        # Check before the overflow validation below so we report "NCCL
        # timeout" instead of a misleading "int32 overflow on garbage data".
        # (No-op under torch.compile; see _check_pg_for_nccl_error.)
        _check_pg_for_nccl_error(self._pg)

        # Validate collective tag if present. The validation block itself is
        # skipped under torch.compile: .tolist() returns unbacked symints, so
        # `any(tag != expected for tag in tag_row)` produces data-dependent
        # expressions that cannot be guarded with fullgraph=True. The tag is
        # still stripped from `ret` so downstream consumers see the original
        # tensors; cross-rank consistency is then enforced on every eager
        # invocation.
        if self._tag_appended:
            tag_row = ret[-1]
            ret = ret[: self._num_original_tensors]
            if not is_torchdynamo_compiling():
                # Skip tag validation during Dynamo compilation: tag values
                # are symbolic (unbacked SymInts) and the comparison against
                # the concrete expected tag creates a data-dependent guard
                # expression that Dynamo cannot handle (torch._dynamo.exc.
                # UserError: 'Could not guard on data-dependent expression
                # Ne(uNN, <tag>)').  The validation is a runtime safety
                # check that only matters with real collective communication,
                # not during graph tracing.
                # _tag_appended=True implies _collective_tag was not None.
                assert self._collective_tag is not None
                expected: int = self._collective_tag
                if any(tag != expected for tag in tag_row):
                    label = (
                        str(self._collective_tag_parts)
                        if self._collective_tag_parts
                        else "unknown"
                    )
                    sequence_number = self._get_work_sequence_number()
                    self._log_mismatch_event(label, expected, tag_row, sequence_number)
                    raise RuntimeError(
                        f"All2All collective mismatch detected "
                        f"(pg={self._pg_name!r}, sequence={sequence_number}, "
                        f"collective={label!r}): "
                        f"expected tag {expected} but received tags {tag_row} from "
                        f"peers. This can result from different collectives on "
                        f"the same process group or corrupted metadata; the tag "
                        f"check alone does not distinguish these causes.\n"
                        f"To debug: correlate the Work sequence on the mismatched "
                        f"peers, compare their collective inputs (e.g. "
                        f"input.keys(), splits, sharding plan), and inspect "
                        f"send, receive, and readback integrity. "
                        f"Do NOT disable TORCHREC_VALIDATE_COLLECTIVES: "
                        f"continuing with mismatched metadata can cause silent "
                        f"data corruption or an NCCL hang downstream."
                    )

        # Check for int32 overflow in AllToAll input. If the input is already
        # corrupted, the corruption happened before the collective.
        input_list: List[List[int]] = []
        if _TORCHREC_OVERFLOW_DEBUG:
            input_list = _safe_tolist_2d(
                self._input_tensor.view(self.num_workers, -1).T
            )
            # Strip tag row from input_list so overflow checks operate on real data
            if self._tag_appended:
                input_list = input_list[: self._num_original_tensors]
            if input_list:
                _check_int_overflow(
                    "SplitsAllToAllAwaitable",
                    input_list[-1],
                    "AllToAll input last_row (stride_per_rank)",
                    target_dtype=torch.int32,
                    num_workers=self.num_workers,
                    num_tensors=len(input_list),
                    input_tensor_shape=list(self._input_tensor.shape),
                    input_tensor_dtype=self._input_tensor.dtype,
                )

        # Check for int32 overflow in AllToAll output. Although the output
        # tensor may be int64, stride_per_rank values flow downstream to
        # _get_recat which creates int32 tensors.
        if ret:
            _check_int_overflow(
                "SplitsAllToAllAwaitable",
                ret[-1],
                "AllToAll output last_row (stride_per_rank)",
                target_dtype=torch.int32,
                num_workers=self.num_workers,
                num_tensors=len(ret),
                output_tensor_shape=list(self._output_tensor.shape),
                output_tensor_dtype=self._output_tensor.dtype,
                input_last_row=input_list[-1] if input_list else None,
            )

        self._input_list = input_list or None
        self._wait_complete = True

        if not torch.jit.is_scripting() and is_torchdynamo_compiling():
            for i in range(len(ret)):
                for j in range(len(ret[i])):
                    torch._check_is_size(ret[i][j])

        return ret

    def input_list(self) -> List[List[int]]:
        """
        The input splits as host lists, one per input tensor (without the tag).
        Reads the input back from the device unless `wait()` already did; only
        valid after `wait()`.
        """
        if not self._wait_complete:
            raise RuntimeError("wait() must complete before reading input splits")
        if self._input_list is None:
            self._input_list = _safe_tolist_2d(
                self._input_tensor.view(self.num_workers, -1).T
            )[: self._num_original_tensors]
        return self._input_list


def _copy_to_pinned_host(tensor: torch.Tensor) -> torch.Tensor:
    """A pinned CPU copy of `tensor`, issued without blocking: valid once the
    current stream is past it."""
    host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    return host


class _PrefetchedKJT(NamedTuple):
    """The recat output of `KJTAllToAllTensorsAwaitable.prefetch_length_per_key`."""

    lengths: torch.Tensor
    values: torch.Tensor
    weights: Optional[torch.Tensor]
    stride: int
    # Pinned host copy, valid once `ready` completes.
    length_per_key: torch.Tensor
    stream: torch.Stream
    ready: torch.Event


class KJTAllToAllTensorsAwaitable(Awaitable[KeyedJaggedTensor]):
    """
    Awaitable for KJT tensors AlltoAll.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        input (KeyedJaggedTensor): input KJT.
        splits (List[int]): list of len(pg.size()) which indicates how many features to
            send to each pg.rank(). It is assumed the `KeyedJaggedTensor` is ordered by
            destination rank. Same for all ranks.
        input_splits (List[List[int]]): input splits (number of values each rank will
            get) for each tensor in AlltoAll.
        output_splits (List[List[int]]): output splits (number of values per rank in
            output) for each tensor in AlltoAll.
        input_tensors (List[torch.Tensor]): provided KJT tensors (ie. lengths, values)
            to redistribute according to splits.
        labels (List[str]): labels for each provided tensor.
        keys (List[str]): KJT keys after AlltoAll.
        device (torch.device): device on which buffers will be allocated.
        stagger (int): stagger value to apply to recat tensor.
        stride_per_rank (Optional[List[int]]): stride per rank in the non variable
            batch per feature case.
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        input: KeyedJaggedTensor,
        splits: List[int],
        input_splits: List[List[int]],
        output_splits: List[List[int]],
        input_tensors: List[torch.Tensor],
        labels: List[str],
        keys: List[str],
        device: torch.device,
        stagger: int,
        stride_per_rank: Optional[List[int]],
    ) -> None:
        super().__init__()
        self._workers: int = pg.size()
        self._pg: dist.ProcessGroup = pg
        self._device: torch.device = device
        self._input = input
        self._splits = splits
        self._input_splits_list = input_splits
        self._output_splits_list = output_splits
        self._input_splits: Dict[str, List[int]] = dict(zip(labels, input_splits))
        self._output_splits: Dict[str, List[int]] = dict(zip(labels, output_splits))
        self._keys = keys
        self._stagger = stagger
        self._stride_per_rank = stride_per_rank
        self._prefetched: Optional[_PrefetchedKJT] = None

        if stride_per_rank is not None:
            _check_int_overflow(
                "KJTAllToAllTensorsAwaitable",
                stride_per_rank,
                "stride_per_rank (BEFORE _get_recat)",
                rank=pg.rank(),
                world_size=pg.size(),
                splits=splits,
                local_split=splits[pg.rank()],
                keys=keys,
            )

        self._use_cached_recat = torch._utils_internal.justknobs_check(
            _UNIFORM_RECAT_CACHE_JK,
            default=False,
        )
        # Name-mangle the backing tensor to protect cached storage from accidental
        # mutation outside this class.
        self.__recat = _get_recat(
            local_split=splits[pg.rank()],
            num_splits=len(splits),
            stagger=stagger,
            device=device,
            batch_size_per_rank=self._stride_per_rank,
            cached=self._use_cached_recat,
        )
        if self._workers == 1:
            return

        self._output_tensors: List[torch.Tensor] = []
        self._awaitables: List[dist.Work] = []
        self._input_tensors = input_tensors
        self._world_size: int = self._pg.size()
        rank = dist.get_rank(self._pg)

        # Keep the experimental dependency out of non-TPU import and execution paths.
        if getattr(torch, "tpu", None) is not None and (
            torch.accelerator.current_accelerator(check_available=True)
            == torch.device("tpu")
        ):
            from torchrec.experimental.torch_tpu.uneven_all_to_all import (
                maybe_kjt_a2a_uneven_tpu,
            )

            padded_outputs = maybe_kjt_a2a_uneven_tpu(
                self._pg,
                input_tensors,
                input_splits,
                output_splits,
                self._device,
            )
            if padded_outputs is not None:
                self._output_tensors = padded_outputs
                return

        for input_split, output_split, input_tensor, label in zip(
            input_splits,
            output_splits,
            input_tensors,
            labels,
        ):
            if is_torchdynamo_compiling():
                # TODO(ivankobzarev) Remove this dynamo condition once dynamo functional collectives remapping does not emit copy_
                # https://github.com/pytorch/pytorch/issues/122788
                with record_function(f"## all2all_data:kjt {label} ##"):
                    if is_fake_pg(self._pg):
                        if input_tensor.dim() == 2:
                            output_size = [sum(output_split), input_tensor.size(1)]
                        else:
                            output_size = [sum(output_split)]
                        output_tensor = torch.empty(
                            output_size,
                            device=self._device,
                            dtype=input_tensor.dtype,
                        )
                        _l = sum(output_split[:rank])
                        _r = _l + output_split[rank]
                        torch._check(_r < input_tensor.size(0))
                        torch._check(_l < input_tensor.size(0))
                        torch._check(_l <= _r)
                        torch._check(2 * (_r - _l) == output_tensor.size(0))
                        output_tensor.copy_(
                            input_tensor[_l:_r].repeat(self._world_size)
                        )
                    else:
                        # pyrefly: ignore[implicit-import]
                        output_tensor = dist._functional_collectives.all_to_all_single(
                            input_tensor,
                            output_split,
                            input_split,
                            pg,
                        )
                    self._output_tensors.append(output_tensor)
            else:
                if input_tensor.dim() == 2:
                    output_size = [sum(output_split), input_tensor.size(1)]
                else:
                    output_size = [sum(output_split)]
                output_tensor = torch.empty(
                    output_size, device=self._device, dtype=input_tensor.dtype
                )
                with record_function(f"## all2all_data:kjt {label} ##"):
                    awaitable = dist.all_to_all_single(
                        output=output_tensor,
                        input=input_tensor,
                        output_split_sizes=output_split,
                        input_split_sizes=input_split,
                        group=self._pg,
                        async_op=not is_torchdynamo_compiling(),
                    )

                self._output_tensors.append(output_tensor)
                # pyrefly: ignore
                self._awaitables.append(awaitable)

    def clear_inputs(self) -> int:
        """
        Clears input KJT tensors after wait.

        Returns:
            Total bytes freed.
        """
        if self._workers == 1 or is_torchdynamo_compiling():
            return 0

        # Wait for all-to-all collectives to complete before freeing input storage.
        for awaitable in self._awaitables:
            awaitable.wait()

        size = 0
        for tensor in self._input_tensors:
            size += tensor.element_size() * tensor.numel()
            tensor.storage().resize_(0)

        self._input_tensors.clear()
        return size

    @property
    def _recat(self) -> Optional[torch.Tensor]:
        # `_recat` already escapes this class through
        # `SequenceShardingContext.sparse_features_recat`.
        if self.__recat is None:
            return None
        if self._use_cached_recat:
            # Return a copy of cached data so downstream mutation (if any)
            # cannot corrupt shared storage.
            return self.__recat.clone()
        # Without caching, `_get_recat` creates a new tensor for this awaitable anyway
        # So no need to copy
        return self.__recat

    def prefetch_length_per_key(self) -> None:
        """
        Runs `dist_init`'s recat right behind the AlltoAll and copies
        length_per_key to pinned host memory without blocking, so that `wait()`
        returns the same synced KJT without a host sync. Called by the fused
        pipelined input dist with TORCHREC_KJT_ASYNC_LENGTH_PER_KEY=1.

        The permuted KJT is held until `wait()`, so peak memory can grow by one
        permuted KJT; the received AlltoAll buffers are released here. A no-op
        where `dist_init` takes another path (`_can_prefetch`).
        """
        if not self._can_prefetch():
            return
        recat, stride_per_rank = self.__recat, self._stride_per_rank
        assert recat is not None and stride_per_rank is not None
        stream = torch.get_device_module(self._device).current_stream(self._device)
        self._wait_all_to_all_on(stream)
        with record_function("## dist_init:recat_values ##"):
            lengths, values, weights = _recat_fixed_stride(
                recat,
                stride_per_rank,
                self._output_tensors[0],
                self._output_tensors[1],
                self._output_tensors[2] if len(self._output_tensors) == 3 else None,
            )
        stride = sum(stride_per_rank)
        length_per_key = torch.sum(lengths.view(len(self._keys), stride), dim=1)
        self._prefetched = _PrefetchedKJT(
            lengths=lengths,
            values=values,
            weights=weights,
            stride=stride,
            length_per_key=_copy_to_pinned_host(length_per_key),
            stream=stream,
            ready=stream.record_event(),
        )
        self._release_received(stream)

    def _can_prefetch(self) -> bool:
        """Whether `dist_init` would recat this output with `_recat_fixed_stride`:
        a fixed-stride, non-empty KJT on CUDA with local features (a recat),
        from more than one rank, outside Dynamo."""
        stride_per_rank = self._stride_per_rank
        return (
            _HAS_RECAT_FIXED_STRIDE
            and type(self) is KJTAllToAllTensorsAwaitable
            and self._workers > 1
            and not is_torchdynamo_compiling()
            and self._device.type == "cuda"
            and type(self._input) is KeyedJaggedTensor
            and not self._input.variable_stride_per_key()
            and stride_per_rank is not None
            and sum(stride_per_rank) > 0
            and self.__recat is not None
            and len(self._output_tensors) in (2, 3)
            and len(self._awaitables) == len(self._output_tensors)
        )

    def _wait_all_to_all_on(self, stream: torch.Stream) -> None:
        """Makes `stream` wait for the AlltoAll. `clear_inputs()` frees the send
        buffers, possibly from another stream, so they are recorded on `stream`
        too, which keeps them until it is past the AlltoAll."""
        for awaitable in self._awaitables:
            awaitable.wait()
        for tensor in self._input_tensors:
            tensor.record_stream(stream)

    def _release_received(self, stream: torch.Stream) -> None:
        """Drops the received buffers once `stream` is done with them. Each
        dist.Work also holds its output tensor, so both are dropped."""
        for tensor in self._output_tensors:
            tensor.record_stream(stream)
        self._output_tensors = []
        self._awaitables = []

    def _wait_prefetched(self, prefetched: _PrefetchedKJT) -> KeyedJaggedTensor:
        prefetched.ready.synchronize()
        current_stream = torch.get_device_module(self._device).current_stream(
            self._device
        )
        if current_stream != prefetched.stream:
            # The host waited for `ready`, so every stream is already past the
            # prefetch; another stream only has to hold the tensors for the caching
            # allocator.
            for tensor in (prefetched.lengths, prefetched.values, prefetched.weights):
                if tensor is not None:
                    tensor.record_stream(current_stream)
        return KeyedJaggedTensor(
            keys=self._keys,
            values=prefetched.values,
            weights=prefetched.weights,
            lengths=prefetched.lengths,
            stride=prefetched.stride,
            length_per_key=prefetched.length_per_key.tolist(),
        ).sync()

    def _wait_impl(self) -> KeyedJaggedTensor:
        """
        Overwrites wait function as we don't handle callbacks here.

        Returns:
            KeyedJaggedTensor: Synced KJT after AlltoAll.
        """

        if self._workers == 1:
            self._input.sync()
            return self._input

        prefetched = self._prefetched
        if prefetched is not None:
            self._prefetched = None
            return self._wait_prefetched(prefetched)

        if not is_torchdynamo_compiling():
            # dist.Work.wait() is idempotent, so this is safe even if
            # clear_inputs() already waited on these awaitables.
            for awaitable in self._awaitables:
                awaitable.wait()

        kjt = type(self._input).dist_init(
            keys=self._keys,
            tensors=self._output_tensors,
            variable_stride_per_key=self._input.variable_stride_per_key(),
            num_workers=self._workers,
            recat=self.__recat,
            stride_per_rank=self._stride_per_rank,
            stagger=self._stagger,
        )

        if not is_torchdynamo_compiling():
            # Each dist.Work also holds its output tensor, so both lists must be
            # dropped to free the received buffers. dist_init's sync() has
            # already blocked on the current stream past its last read of them.
            self._output_tensors = []
            self._awaitables = []
        return kjt


def _prefetch_kjt_length_per_key(
    awaitables: List[Awaitable[KeyedJaggedTensor]],
) -> None:
    """
    With TORCHREC_KJT_ASYNC_LENGTH_PER_KEY=1, calls `prefetch_length_per_key` on
    each `KJTAllToAllTensorsAwaitable` in `awaitables`; otherwise does nothing.
    """
    if not _kjt_async_length_per_key_enabled():
        return
    for awaitable in awaitables:
        if isinstance(awaitable, KJTAllToAllTensorsAwaitable):
            awaitable.prefetch_length_per_key()


class KJTAllToAllSplitsAwaitable(Awaitable[KJTAllToAllTensorsAwaitable]):
    """
    Awaitable for KJT tensors splits AlltoAll.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        input (KeyedJaggedTensor): input KJT.
        splits (List[int]): list of len(pg.size()) which indicates how many features to
            send to each pg.rank(). It is assumed the `KeyedJaggedTensor` is ordered by
            destination rank. Same for all ranks.
        tensor_splits (Dict[str, List[int]]): tensor splits provided by input KJT.
        input_tensors (List[torch.Tensor]): provided KJT tensors (ie. lengths, values)
            to redistribute according to splits.
        keys (List[str]): KJT keys after AlltoAll.
        device (torch.device): device on which buffers will be allocated.
        stagger (int): stagger value to apply to recat tensor.
        input_split_tensors (Optional[List[torch.Tensor]]): the input splits as
            device tensors (see `_get_kjt_input_split_tensors`), used instead of
            `tensor_splits`, which must then be empty; the host input splits are
            read back after the splits AlltoAll.
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        input: KeyedJaggedTensor,
        splits: List[int],
        labels: List[str],
        tensor_splits: List[List[int]],
        input_tensors: List[torch.Tensor],
        keys: List[str],
        device: torch.device,
        stagger: int,
        input_split_tensors: Optional[List[torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self._workers: int = pg.size()
        self._pg: dist.ProcessGroup = pg
        self._device: torch.device = device
        self._input = input
        self._splits = splits
        self._labels = labels
        self._input_splits = tensor_splits
        self._input_tensors = input_tensors
        self._keys = keys
        self._stagger = stagger
        self._input_splits_are_tensors: bool = input_split_tensors is not None
        self._output_splits: List[List[int]] = self._input_splits
        self._stride_per_rank: Optional[List[int]] = (
            None
            if self._input.variable_stride_per_key()
            else [self._input.stride()] * self._workers
        )

        # Log the input stride before AllToAll to verify it is not
        # already corrupted at the source.
        if not self._input.variable_stride_per_key():
            _check_int_overflow(
                "KJTAllToAllSplitsAwaitable.__init__",
                [self._input.stride()],
                "input stride (BEFORE AllToAll)",
                rank=pg.rank(),
                world_size=self._workers,
                keys=keys,
                splits=splits,
            )

        if self._workers == 1:
            return

        input_tensors = (
            [_list_to_device(splits, device) for splits in self._input_splits]
            if input_split_tensors is None
            else list(input_split_tensors)
        )
        if not self._input.variable_stride_per_key():
            input_tensors.append(
                _list_to_device([input.stride()] * self._workers, device)
            )

        # Log all input split tensors being sent into the AllToAll.
        # If these are already corrupted, the bug is upstream.
        for idx, splits in enumerate(self._input_splits):
            _check_int_overflow(
                "KJTAllToAllSplitsAwaitable.__init__",
                splits,
                f"input_splits[{idx}] (BEFORE AllToAll)",
                rank=pg.rank(),
                world_size=self._workers,
                keys=keys,
            )

        collective_tag: Optional[int] = None
        tag_parts: Optional[Tuple[object, ...]] = None
        # _collective_tag_from hashes with hashlib.blake2b, which Dynamo
        # cannot trace, so skip the tag while compiling.
        if validate_collectives_enabled() and not is_torchdynamo_compiling():
            # Values that all ranks must agree on:
            # - input.keys(): the feature list BEFORE the all-to-all (not
            #   the local `keys` variable, which is the post-all-to-all
            #   subset and differs per rank).
            # - splits: the feature-to-rank assignment. Passed with
            #   length_limit=None so every value is hashed and a wide
            #   keys list can't truncate a rank disagreement in splits.
            tag_parts = (
                "KJTAllToAllSplits",
                input.keys(),
                tuple(self._splits),
            )
            collective_tag = _collective_tag_from(
                *tag_parts,
                per_part_length_limits=[
                    _COLLECTIVE_TAG_MAX_BYTES,
                    _COLLECTIVE_TAG_MAX_BYTES,
                    None,
                ],
            )
        self._splits_awaitable = SplitsAllToAllAwaitable(
            input_tensors,
            self._pg,
            collective_tag=collective_tag,
            collective_tag_parts=tag_parts,
        )

    def _wait_impl(self) -> KJTAllToAllTensorsAwaitable:
        """
        Overwrites wait function as we don't handle callbacks here.

        Returns:
            KJTAllToAllTensorsAwaitable.
        """

        if self._workers > 1:
            output_list = self._splits_awaitable.wait()
            if self._input_splits_are_tensors:
                # Device input splits imply a fixed stride: drop the stride row.
                self._input_splits = self._splits_awaitable.input_list()[:-1]
                # The checks that the host path runs before the AllToAll.
                for idx, splits in enumerate(self._input_splits):
                    _check_int_overflow(
                        "KJTAllToAllSplitsAwaitable",
                        splits,
                        f"input_splits[{idx}] (read back after the splits AllToAll)",
                        rank=self._pg.rank(),
                        world_size=self._workers,
                        keys=self._keys,
                    )
            if self._input.variable_stride_per_key():
                self._output_splits = output_list
            else:
                self._output_splits = output_list[:-1]
                self._stride_per_rank = output_list[-1]

            # Log stride_per_rank right after AllToAll to detect corrupted
            # batch sizes at the earliest point.
            if self._stride_per_rank is not None:
                _check_int_overflow(
                    "KJTAllToAllSplitsAwaitable",
                    self._stride_per_rank,
                    "stride_per_rank (received from AllToAll)",
                    rank=self._pg.rank(),
                    world_size=self._workers,
                    input_stride=self._input.stride(),
                    splits=self._splits,
                    keys=self._keys,
                )

            if is_torchdynamo_compiling():
                rank: int = self._pg.rank()
                for i in range(len(self._output_splits)):
                    for j in range(len(self._output_splits[i])):
                        torch._check_is_size(self._output_splits[i][j])
                    torch._check(
                        self._output_splits[i][rank] == self._input_splits[i][rank]
                    )
                if self._stride_per_rank is not None:
                    for i in range(len(self._stride_per_rank)):
                        torch._check_is_size(self._stride_per_rank[i])

        return KJTAllToAllTensorsAwaitable(
            pg=self._pg,
            input=self._input,
            splits=self._splits,
            input_splits=self._input_splits,
            output_splits=self._output_splits,
            input_tensors=self._input_tensors,
            labels=self._labels,
            keys=self._keys,
            device=self._device,
            stagger=self._stagger,
            stride_per_rank=self._stride_per_rank,
        )


def _key_splits_to_device(splits: List[int], device: torch.device) -> torch.Tensor:
    """`splits` as an int64 tensor on `device`, without a host sync.

    Equal splits (the common case) are filled on the device, so there is no
    host-to-device copy at all. Unequal splits are staged on the CPU, explicitly,
    so that another default device (e.g. `meta`) does not change where the
    staging tensor lives, and copied without blocking.
    """
    if len(set(splits)) == 1:
        return torch.full((len(splits),), splits[0], dtype=torch.int64, device=device)
    return _pin_and_move(torch.tensor(splits, dtype=torch.int64, device="cpu"), device)


def _device_input_splits_supported(input: KeyedJaggedTensor, splits: List[int]) -> bool:
    """Whether `_get_kjt_input_split_tensors` can build the input splits of
    `input` on the device: a fixed stride per key, at least two splits, none
    negative, and integer lengths of size `sum(splits) * stride`."""
    if (
        input.variable_stride_per_key()
        or len(splits) <= 1
        or any(split < 0 for split in splits)
    ):
        return False
    lengths = input.lengths()
    return (
        lengths.dtype in (torch.int32, torch.int64)
        and lengths.numel() == sum(splits) * input.stride()
    )


def _get_kjt_input_split_tensors(
    input: KeyedJaggedTensor,
    splits: List[int],
) -> Optional[List[torch.Tensor]]:
    """
    With TORCHREC_KJT_DEVICE_INPUT_SPLITS=1, returns the KJT AlltoAll input splits
    that `input.dist_splits(splits)` would return, as tensors on `input`'s device,
    so building them needs no `length_per_key()` device-to-host sync. Returns None
    when the flag is off, while compiling, for variable stride per key, for fewer
    than two splits, for lengths that are not integers or for lengths whose size is
    not `sum(splits) * stride`; callers then use `dist_splits`.

    Consumers of the input splits as host lists get them only after the splits
    AlltoAll completes (`SplitsAllToAllAwaitable.input_list`).
    """
    # The compiling check comes first, so a compiled graph does not guard on the
    # environment variable.
    if (
        is_torchdynamo_compiling()
        or not _kjt_device_input_splits_enabled()
        or not _device_input_splits_supported(input, splits)
    ):
        return None

    lengths = input.lengths()
    key_splits = _key_splits_to_device(splits, lengths.device)
    batch_size_per_split = key_splits * input.stride()
    length_per_split = torch.ops.fbgemm.segment_sum_csr(
        1,
        torch.ops.fbgemm.asynchronous_complete_cumsum(batch_size_per_split),
        lengths,
    )
    tensor_splits = [batch_size_per_split, length_per_split]
    if input.weights_or_none() is not None:
        tensor_splits.append(length_per_split)
    return tensor_splits


class KJEAllToAll(nn.Module):
    """
    Redistributes `KeyedJaggedTensor` to a `ProcessGroup` according to splits.

    Implementation utilizes AlltoAll collective as part of torch.distributed.

    The input provides the necessary tensors, embedding weights and input splits to distribute.
    The first collective call in `KJTAllToAllSplitsAwaitable` will transmit output
    splits (to allocate correct space for tensors) and batch size per rank. The
    following collective calls in `KJTAllToAllTensorsAwaitable` will transmit the actual
    tensors asynchronously.
    This module is used for embedding updates wherein input KJT weights are updated into the embedding tables.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        splits (List[int]): List of len(pg.size()) which indicates how many features to
            send to each pg.rank(). It is assumed the `KeyedJaggedTensor` is ordered by
            destination rank. Same for all ranks.
        stagger (int): stagger value to apply to recat tensor, see `_get_recat` function
            for more detail. Must be a positive divisor of `len(splits)`.

    Example::

        keys=['A','B','C']
        splits=[2,1]
        kjeA2A = KJEAllToAll(pg, splits)
        awaitable = kjeA2A(rank0_input)

        # where:
        # rank0_input is KeyedJaggedTensor holding

        #         0           1           2
        # 'A'    [A.V0]       None        [A.V1, A.V2]
        # 'B'    None         [B.V0]      [B.V1]
        # 'C'    [C.V0]       [C.V1]      None

        # rank1_input is KeyedJaggedTensor holding

        #         0           1           2
        # 'A'     [A.V3]      [A.V4]      None
        # 'B'     None        [B.V2]      [B.V3, B.V4]
        # 'C'     [C.V2]      [C.V3]      None

        Output is None since this is write operation but still awaitable for synchronization
        awaitable.wait()

        # where input after the distribution is :
        # rank0

        #         0           1           2           3           4           5
        # 'A'     [A.V0]      None      [A.V1, A.V2]  [A.V3]      [A.V4]      None
        # 'B'     None        [B.V0]    [B.V1]        None        [B.V2]      [B.V3, B.V4]

        # rank1
        #         0           1           2           3           4           5
        # 'C'     [C.V0]      [C.V1]      None        [C.V2]      [C.V3]      None
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        splits: List[int],
        stagger: int = 1,
    ) -> None:
        super().__init__()
        torch._check(len(splits) == pg.size())
        _check_stagger(len(splits), stagger)
        self._pg: dist.ProcessGroup = pg
        self._splits = splits
        self._splits_cumsum: List[int] = [0] + list(itertools.accumulate(splits))
        self._stagger = stagger

    def forward(
        self, input: KeyedJaggedTensor
    ) -> Awaitable[KJTAllToAllTensorsAwaitable]:
        """
        Sends input to relevant `ProcessGroup` ranks.

        The first wait will get the output splits for the provided tensors and issue
        tensors AlltoAll. The second wait will wait for the update.

        Args:
            input (KeyedJaggedTensor): `KeyedJaggedTensor` of values and weights to distribute.

        Returns:
            Awaitable[KJTAllToAllTensorsAwaitable]: awaitable of a `KJTAllToAllTensorsAwaitable`.
        """

        with torch.no_grad():
            assert len(input.keys()) == sum(self._splits)
            rank = dist.get_rank(self._pg)
            local_keys = input.keys()[
                self._splits_cumsum[rank] : self._splits_cumsum[rank + 1]
            ]

            return KJTAllToAllSplitsAwaitable(
                pg=self._pg,
                input=input,
                splits=self._splits,
                labels=input.dist_labels(),
                tensor_splits=input.dist_splits(self._splits),
                input_tensors=input.dist_tensors(),
                keys=local_keys,
                device=input.device(),
                stagger=self._stagger,
            )


class KJTAllToAll(nn.Module):
    """
    Redistributes `KeyedJaggedTensor` to a `ProcessGroup` according to splits.

    Implementation utilizes AlltoAll collective as part of torch.distributed.

    The input provides the necessary tensors and input splits to distribute.
    The first collective call in `KJTAllToAllSplitsAwaitable` will transmit output
    splits (to allocate correct space for tensors) and batch size per rank. The
    following collective calls in `KJTAllToAllTensorsAwaitable` will transmit the actual
    tensors asynchronously.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        splits (List[int]): List of len(pg.size()) which indicates how many features to
            send to each pg.rank(). It is assumed the `KeyedJaggedTensor` is ordered by
            destination rank. Same for all ranks.
        stagger (int): stagger value to apply to recat tensor, see `_get_recat` function
            for more detail. Must be a positive divisor of `len(splits)`.

    Example::

        keys=['A','B','C']
        splits=[2,1]
        kjtA2A = KJTAllToAll(pg, splits)
        awaitable = kjtA2A(rank0_input)

        # where:
        # rank0_input is KeyedJaggedTensor holding

        #         0           1           2
        # 'A'    [A.V0]       None        [A.V1, A.V2]
        # 'B'    None         [B.V0]      [B.V1]
        # 'C'    [C.V0]       [C.V1]      None

        # rank1_input is KeyedJaggedTensor holding

        #         0           1           2
        # 'A'     [A.V3]      [A.V4]      None
        # 'B'     None        [B.V2]      [B.V3, B.V4]
        # 'C'     [C.V2]      [C.V3]      None

        rank0_output = awaitable.wait()

        # where:
        # rank0_output is KeyedJaggedTensor holding

        #         0           1           2           3           4           5
        # 'A'     [A.V0]      None      [A.V1, A.V2]  [A.V3]      [A.V4]      None
        # 'B'     None        [B.V0]    [B.V1]        None        [B.V2]      [B.V3, B.V4]

        # rank1_output is KeyedJaggedTensor holding
        #         0           1           2           3           4           5
        # 'C'     [C.V0]      [C.V1]      None        [C.V2]      [C.V3]      None
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        splits: List[int],
        stagger: int = 1,
    ) -> None:
        super().__init__()
        torch._check(len(splits) == pg.size())
        _check_stagger(len(splits), stagger)
        self._pg: dist.ProcessGroup = pg
        self._splits = splits
        self._splits_cumsum: List[int] = [0] + list(itertools.accumulate(splits))
        self._stagger = stagger

    def forward(
        self, input: KeyedJaggedTensor
    ) -> Awaitable[KJTAllToAllTensorsAwaitable]:
        """
        Sends input to relevant `ProcessGroup` ranks.

        The first wait will get the output splits for the provided tensors and issue
        tensors AlltoAll. The second wait will get the tensors.

        Args:
            input (KeyedJaggedTensor): `KeyedJaggedTensor` of values to distribute.

        Returns:
            Awaitable[KJTAllToAllTensorsAwaitable]: awaitable of a `KJTAllToAllTensorsAwaitable`.
        """

        with torch.no_grad():
            assert len(input.keys()) == sum(self._splits)
            rank = dist.get_rank(self._pg)
            local_keys = input.keys()[
                self._splits_cumsum[rank] : self._splits_cumsum[rank + 1]
            ]

            input_split_tensors = _get_kjt_input_split_tensors(input, self._splits)
            return KJTAllToAllSplitsAwaitable(
                pg=self._pg,
                input=input,
                splits=self._splits,
                labels=input.dist_labels(),
                tensor_splits=(
                    input.dist_splits(self._splits)
                    if input_split_tensors is None
                    else []
                ),
                input_tensors=input.dist_tensors(),
                keys=local_keys,
                device=input.device(),
                stagger=self._stagger,
                input_split_tensors=input_split_tensors,
            )


class KJTOneToAll(nn.Module):
    """
    Redistributes `KeyedJaggedTensor` to all devices.

    Implementation utilizes OnetoAll function, which essentially P2P copies the feature
    to the devices.

    Args:
        splits (List[int]): lengths of features to split the `KeyJaggedTensor` features
            into before copying them.
        world_size (int): number of devices in the topology.
        device (torch.device): the device on which the KJTs will be allocated.
    """

    def __init__(
        self,
        splits: List[int],
        world_size: int,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self._splits = splits
        self._world_size = world_size

        if get_propogate_device():
            self._device_type: str = (
                "cpu" if device is None else device.type
            )  # TODO: replace hardcoded cpu with DEFAULT_DEVICE_TYPE in torchrec.distributed.types when torch package issue resolved
        else:
            # BUG: device will default to cuda if cpu specified
            self._device_type: str = (
                device.type
                if device is not None and device.type in {"meta", "cuda", "mtia"}
                else "cuda"
            )
        assert self._world_size == len(splits)

    def forward(self, kjt: KeyedJaggedTensor) -> KJTList:
        """
        Splits features first and then sends the slices to the corresponding devices.

        Args:
            kjt (KeyedJaggedTensor): the input features.

        Returns:
            Awaitable[List[KeyedJaggedTensor]]: awaitable of `KeyedJaggedTensor` splits.
        """
        fx_marker("KJT_ONE_TO_ALL_FORWARD_BEGIN", kjt)
        kjts: List[KeyedJaggedTensor] = kjt.split(self._splits)
        dist_kjts = [
            (
                kjts[rank]
                if self._device_type == "meta"
                else kjts[rank].to(
                    rank_device(self._device_type, rank),
                    non_blocking=True,
                )
            )
            for rank in range(self._world_size)
        ]
        ret = KJTList(dist_kjts)
        fx_marker("KJT_ONE_TO_ALL_FORWARD_END", kjt)
        return ret


class PooledEmbeddingsAwaitable(Awaitable[torch.Tensor], Multistreamable):
    """
    Awaitable for pooled embeddings after collective operation.

    Args:
        tensor_awaitable (Awaitable[torch.Tensor]): awaitable of concatenated tensors
            from all the processes in the group after collective.
    """

    def __init__(
        self,
        tensor_awaitable: Awaitable[torch.Tensor],
    ) -> None:
        super().__init__()
        self._tensor_awaitable = tensor_awaitable

    def record_stream(self, stream: torch.Stream) -> None:
        if isinstance(self._tensor_awaitable, Multistreamable):
            self._tensor_awaitable.record_stream(stream)

    def _wait_impl(self) -> torch.Tensor:
        """
        Syncs pooled embeddings after collective operation.

        Returns:
            torch.Tensor: synced pooled embeddings.
        """

        ret = self._tensor_awaitable.wait()
        return ret

    @property
    def callbacks(self) -> List[Callable[[torch.Tensor], torch.Tensor]]:
        return self._callbacks


class PooledEmbeddingsAllToAll(nn.Module):
    # TODO: potentially refactor to take KT instead of torch.Tensor: D29174501
    """
    Shards batches and collects keys of tensor with a `ProcessGroup` according to
    `dim_sum_per_rank`.

    Implementation utilizes `alltoall_pooled` operation.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        dim_sum_per_rank (List[int]): number of features (sum of dimensions) of the
            embedding in each rank.
        device (Optional[torch.device]): device on which buffers will be allocated.
        callbacks (Optional[List[Callable[[torch.Tensor], torch.Tensor]]]): callback
            functions.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Example::

        dim_sum_per_rank = [2, 1]
        a2a = PooledEmbeddingsAllToAll(pg, dim_sum_per_rank, device)

        t0 = torch.rand((6, 2))
        t1 = torch.rand((6, 1))
        rank0_output = a2a(t0).wait()
        rank1_output = a2a(t1).wait()
        print(rank0_output.size())
            # torch.Size([3, 3])
        print(rank1_output.size())
            # torch.Size([3, 3])
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        dim_sum_per_rank: List[int],
        device: Optional[torch.device] = None,
        callbacks: Optional[List[Callable[[torch.Tensor], torch.Tensor]]] = None,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        self._pg = pg
        self._callbacks: List[Callable[[torch.Tensor], torch.Tensor]] = []
        if callbacks is not None:
            self._callbacks = callbacks
        self._dim_sum_per_rank = dim_sum_per_rank
        self._codecs = codecs
        self.register_buffer(
            "_dim_sum_per_rank_tensor",
            torch.tensor(dim_sum_per_rank, device=device, dtype=torch.int),
        )
        cumsum_dim_sum_per_rank = list(itertools.accumulate(dim_sum_per_rank))
        self.register_buffer(
            "_cumsum_dim_sum_per_rank_tensor",
            torch.tensor(cumsum_dim_sum_per_rank, device=device, dtype=torch.int),
        )
        # The fbgemm recat kernel indexes the cumsum as each rank's *starting*
        # column, so it needs the exclusive scan, and reads both as int64. Kept
        # separate from the two buffers above, which are persistent and whose
        # inclusive/int32 values are baked into existing checkpoints.
        self.register_buffer(
            "_recat_dim_sum_per_rank_tensor",
            torch.tensor(dim_sum_per_rank, device=device, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_recat_cumsum_dim_sum_per_rank_tensor",
            torch.tensor(
                [0] + cumsum_dim_sum_per_rank[:-1], device=device, dtype=torch.int64
            ),
            persistent=False,
        )
        # (callback, device, `_column_permute_map` of the callback on the device or
        # None) of the last `_wait_column_permute`. Not a buffer: the state dict
        # stays the same.
        self._column_map: Optional[
            Tuple[nn.Module, torch.device, Optional[torch.Tensor]]
        ] = None

    def _wait_column_permute(
        self, device: torch.device
    ) -> Optional[Tuple[PermutePooledEmbeddingsSplit, torch.Tensor]]:
        """
        The leading `PermutePooledEmbeddingsSplit` callback and its column map on
        ``device`` when the all-to-all's wait applies that callback instead of the
        awaitable, so that a forward codec with `decode_pooled` can fuse it into
        the decode; None otherwise.
        """
        codecs = self._codecs
        if (
            codecs is None
            or _pooled_codec_op(codecs.forward, "decode_pooled") is None
            or len(self._callbacks) == 0
            or self._pg.size() == 1
            or get_use_sync_collectives()
            or device.type == "meta"
        ):
            return None
        permute = self._callbacks[0]
        if not isinstance(permute, PermutePooledEmbeddingsSplit):
            return None
        cached = self._column_map
        if cached is None or cached[0] is not permute or cached[1] != device:
            column_map = None
            if _has_column_permute_buffers(permute):
                column_map = _column_permute_map(permute, sum(self._dim_sum_per_rank))
            cached = (
                permute,
                device,
                None if column_map is None else column_map.to(device),
            )
            self._column_map = cached
        column_map = cached[2]
        return None if column_map is None else (permute, column_map)

    def forward(
        self,
        local_embs: torch.Tensor,
        batch_size_per_rank: Optional[List[int]] = None,
    ) -> PooledEmbeddingsAwaitable:
        """
        Performs AlltoAll pooled operation on pooled embeddings tensor.

        Args:
            local_embs (torch.Tensor): tensor of values to distribute.
            batch_size_per_rank (Optional[List[int]]): batch size per rank, to support
                variable batch size.

        Returns:
            PooledEmbeddingsAwaitable: awaitable of pooled embeddings.
        """

        if not batch_size_per_rank:
            B_global = local_embs.size(0)
            assert (
                B_global % self._pg.size() == 0
            ), f"num of ranks {self._pg.size()} doesn't divide global batch size {B_global}"
            B_local = B_global // self._pg.size()
            batch_size_per_rank = [B_local] * self._pg.size()
        callbacks = self._callbacks
        column_permute: Optional[PermutePooledEmbeddingsSplit] = None
        column_map: Optional[torch.Tensor] = None
        wait_permute = self._wait_column_permute(local_embs.device)
        if wait_permute is not None:
            column_permute, column_map = wait_permute
            callbacks = callbacks[1:]

        tensor_awaitable = alltoall_pooled(
            a2a_pooled_embs_tensor=local_embs,
            batch_size_per_rank=batch_size_per_rank,
            dim_sum_per_rank=self._dim_sum_per_rank,
            # pyrefly: ignore[bad-argument-type]
            dim_sum_per_rank_tensor=self._dim_sum_per_rank_tensor,
            # pyrefly: ignore[bad-argument-type]
            cumsum_dim_sum_per_rank_tensor=self._cumsum_dim_sum_per_rank_tensor,
            group=self._pg,
            codecs=self._codecs,
            # pyrefly: ignore[bad-argument-type]
            recat_dim_sum_per_rank_tensor=self._recat_dim_sum_per_rank_tensor,
            # pyrefly: ignore[bad-argument-type]
            recat_cumsum_dim_sum_per_rank_tensor=self._recat_cumsum_dim_sum_per_rank_tensor,
            column_permute=column_permute,
            column_map=column_map,
        )

        pooled_embedding_awaitable = PooledEmbeddingsAwaitable(
            tensor_awaitable=tensor_awaitable,
        )
        pooled_embedding_awaitable.callbacks.extend(callbacks)

        return pooled_embedding_awaitable

    @property
    def callbacks(self) -> List[Callable[[torch.Tensor], torch.Tensor]]:
        return self._callbacks


class VariableBatchPooledEmbeddingsAllToAll(nn.Module):
    """
    Shards batches and collects keys of tensor with a `ProcessGroup` according to
    `dim_sum_per_rank`.

    Implementation utilizes `variable_batch_alltoall_pooled` operation.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
        emb_dim_per_rank_per_feature (List[List[int]]): embedding dimensions per rank
            per feature.
        device (Optional[torch.device]): device on which buffers will be allocated.
        callbacks (Optional[List[Callable[[torch.Tensor], torch.Tensor]]]): callback
            functions.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Example::

        kjt_split = [1, 2]

        # the kjt_split informs the number of features owned by each rank, here t0 owns f0 and
        # t1 owns f1 and f2.

        emb_dim_per_rank_per_feature = [[2], [3, 3]]
        a2a = VariableBatchPooledEmbeddingsAllToAll(
            pg, emb_dim_per_rank_per_feature, device
        )

        t0 = torch.rand(6) # 2 * (2 + 1)
        t1 = torch.rand(24) # 3 * (1 + 2) + 3 * (3 + 2)

        # t0 and t1 are the flattened send buffers of pooled embedding outputs produced on the
        # ranks that own the features, computed as embedding_dim * (sum of variable batch sizes
        # for that feature across all source ranks), summed over the features owned by that destination rank.

        #        r0_batch_size   r1_batch_size
        #  f_0:              2               1
        -----------------------------------------
        #  f_1:              1               2
        #  f_2:              3               2

        # batch_size_per_rank_per_feature tensor is specified from the perspective of the sending rank
        # outer_index = destination rank, inner vector = features ownwed by the sending rank (in emb_dim_per_rank_per_feature order)

        r0_batch_size_per_rank_per_feature = [[2], [1]]
        r1_batch_size_per_rank_per_feature = [[1, 3], [2, 2]]

        #        r0 wants   r1 wants
        # f0:        2          1
        # f1:        1          2
        # f2:        3          2
        # which informs the per_feature_pre_a2a vectors

        r0_batch_size_per_feature_pre_a2a = [2, 1, 3]
        r1_batch_size_per_feature_pre_a2a = [1, 2, 2]

        # r0 should receive f0: 2 (from r0), f1: 1 (from r1), f2: 3 (from r1)
        # r1 should receive f0: 1 (from r0), f1: 2 (from r1), f2: 2 (from r1)

        rank0_output = a2a(
            t0, r0_batch_size_per_rank_per_feature, r0_batch_size_per_feature_pre_a2a
        ).wait()
        rank1_output = a2a(
            t1, r1_batch_size_per_rank_per_feature, r1_batch_size_per_feature_pre_a2a
        ).wait()

        # input splits:
        #   r0: [2*2, 1*2]
        #   r1: [1*3 + 3*3, 2*3 + 2*3]

        # output splits:
        #   r0: [2*2, 1*3 + 3*3]
        #   r1: [1*2, 2*3 + 2*3]

        print(rank0_output.size())
            # torch.Size([16])
            # 2*2 + 1*3 + 3*3
        print(rank1_output.size())
            # torch.Size([14])
            # 1*2 + 2*3 + 2*3
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        emb_dim_per_rank_per_feature: List[List[int]],
        device: Optional[torch.device] = None,
        callbacks: Optional[List[Callable[[torch.Tensor], torch.Tensor]]] = None,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        torch._C._log_api_usage_once("torchrec.distributed.vbe")
        self._pg = pg
        self._emb_dim_per_rank_per_feature = emb_dim_per_rank_per_feature
        self._callbacks: List[Callable[[torch.Tensor], torch.Tensor]] = []
        if callbacks is not None:
            self._callbacks = callbacks
        self._codecs = codecs

    def forward(
        self,
        local_embs: torch.Tensor,
        batch_size_per_rank_per_feature: List[List[int]],
        batch_size_per_feature_pre_a2a: List[int],
    ) -> PooledEmbeddingsAwaitable:
        """
        Performs AlltoAll pooled operation with variable batch size per feature on a
        pooled embeddings tensor.

        Args:
            local_embs (torch.Tensor): tensor of values to distribute.
            batch_size_per_rank_per_feature (List[List[int]]): batch size per rank per
                feature, post a2a. Used to get the input splits.
            batch_size_per_feature_pre_a2a (List[int]): local batch size before
                scattering, used to get the output splits.
                Ordered by rank_0 feature, rank_1 feature, ...

        Returns:
            PooledEmbeddingsAwaitable: awaitable of pooled embeddings.
        """

        padded_output = None
        if getattr(torch, "tpu", None) is not None and (
            torch.accelerator.current_accelerator(check_available=True)
            == torch.device("tpu")
        ):
            from torchrec.experimental.torch_tpu.uneven_all_to_all import (
                maybe_variable_batch_all2all_pooled_uneven_tpu,
            )

            def even_all_to_all(
                input_tensor: torch.Tensor, split_size: int
            ) -> torch.Tensor:
                split_sizes = [split_size] * self._pg.size()
                return AllToAllSingle.apply(
                    input_tensor,
                    split_sizes,
                    split_sizes,
                    pg_name(self._pg),
                    self._pg.size(),
                    get_gradient_division(),
                )

            padded_output = maybe_variable_batch_all2all_pooled_uneven_tpu(
                self._pg,
                local_embs,
                batch_size_per_rank_per_feature,
                batch_size_per_feature_pre_a2a,
                self._emb_dim_per_rank_per_feature,
                has_codecs=self._codecs is not None,
                even_all_to_all=even_all_to_all,
            )

        tensor_awaitable = (
            NoWait(padded_output)
            if padded_output is not None
            else variable_batch_alltoall_pooled(
                a2a_pooled_embs_tensor=local_embs,
                batch_size_per_rank_per_feature=batch_size_per_rank_per_feature,
                batch_size_per_feature_pre_a2a=batch_size_per_feature_pre_a2a,
                emb_dim_per_rank_per_feature=self._emb_dim_per_rank_per_feature,
                group=self._pg,
                codecs=self._codecs,
            )
        )

        pooled_embedding_awaitable = PooledEmbeddingsAwaitable(
            tensor_awaitable=tensor_awaitable,
        )
        pooled_embedding_awaitable.callbacks.extend(self._callbacks)

        return pooled_embedding_awaitable

    @property
    def callbacks(self) -> List[Callable[[torch.Tensor], torch.Tensor]]:
        return self._callbacks


class EmbeddingsAllToOneReduce(nn.Module):
    """
    Merges the pooled embedding tensor on each device into single tensor.

    Args:
        device (torch.device): device on which buffer will be allocated.
        world_size (int): number of devices in the topology.
    """

    def __init__(
        self,
        device: torch.device,
        world_size: int,
    ) -> None:
        super().__init__()
        self._device = device
        self._world_size = world_size

    # This method can be used by an inference runtime to update the
    # device information for this module.
    @torch.jit.export
    def set_device(self, device_str: str) -> None:
        self._device = torch.device(device_str)

    def forward(
        self,
        tensors: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Performs AlltoOne operation with Reduce on pooled embeddings tensors.

        Args:
            tensors (List[torch.Tensor]): list of embedding tensors.

        Returns:
            Awaitable[torch.Tensor]: awaitable of the reduced embeddings.
        """
        assert len(tensors) == self._world_size
        return torch.ops.fbgemm.sum_reduce_to_one(
            tensors,
            self._device,
        )


class EmbeddingsAllToOne(nn.Module):
    """
    Merges the pooled/sequence embedding tensor on each device into single tensor.

    Args:
        device (torch.device): device on which buffer will be allocated.
        world_size (int): number of devices in the topology.
        cat_dim (int): which dimension you would like to concatenate on.
            For pooled embedding it is 1; for sequence embedding it is 0.
    """

    def __init__(
        self,
        device: torch.device,
        world_size: int,
        cat_dim: int,
    ) -> None:
        super().__init__()
        self.merge_pooled_embeddings: Optional[MergePooledEmbeddingsModule] = (
            MergePooledEmbeddingsModule(device) if world_size > 1 else None
        )
        self._world_size = world_size
        self._cat_dim = cat_dim
        self._device = device

    # This method can be used by an inference runtime to update the
    # device information for this module.
    @torch.jit.export
    def set_device(self, device_str: str) -> None:
        self._device = torch.device(device_str)
        if self.merge_pooled_embeddings is not None:
            self.merge_pooled_embeddings.set_device(device_str)

    def forward(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        Performs AlltoOne operation on pooled/sequence embeddings tensors.

        Args:
            tensors (List[torch.Tensor]): list of embedding tensors.

        Returns:
            Awaitable[torch.Tensor]: awaitable of the merged embeddings.
        """
        assert len(tensors) <= self._world_size

        is_target_device_cpu: bool = self._device.type == "cpu"

        if self.merge_pooled_embeddings is None:
            merge = tensors[0]
        else:
            merge = self.merge_pooled_embeddings(
                tensors,
                self._cat_dim,
            )

        return merge if not is_target_device_cpu else merge.to(self._device)


class SeqEmbeddingsAllToOne(nn.Module):
    """
    Merges the pooled/sequence embedding tensor on each device into single tensor.

    Args:
        device (torch.device): device on which buffer will be allocated
        world_size (int): number of devices in the topology.
        cat_dim (int): which dimension you like to concate on.
            For pooled embedding it is 1; for sequence embedding it is 0.
    """

    def __init__(
        self,
        device: torch.device,
        world_size: int,
    ) -> None:
        super().__init__()
        self._device = device
        self._world_size = world_size

    # This method can be used by an inference runtime to update the
    # device information for this module.
    @torch.jit.export
    def set_device(self, device_str: str) -> None:
        self._device = torch.device(device_str)

    def forward(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Performs AlltoOne operation on pooled embeddings tensors.

        Args:
            tensors (List[torch.Tensor]): list of pooled embedding tensors.

        Returns:
            Awaitable[torch.Tensor]: awaitable of the merged pooled embeddings.
        """

        assert (
            len(tensors) == self._world_size
        ), f"length of input tensor {len(tensors)} must match with world size {self._world_size}"
        return torch.ops.fbgemm.all_to_one_device(
            tensors,
            self._device,
        )


class PooledEmbeddingsReduceScatter(nn.Module):
    """
    The module class that wraps reduce-scatter communication primitives for pooled
    embedding communication in row-wise and twrw sharding.

    For pooled embeddings, we have a local model-parallel output tensor with a layout of
    `[num_buckets x batch_size, dimension]`. We need to sum over `num_buckets` dimension
    across batches. We split the tensor along the first dimension into unequal chunks
    (tensor slices of different buckets) according to `input_splits` and reduce them
    into the output tensor and scatter the results for corresponding ranks.

    The class returns the async `Awaitable` handle for pooled embeddings tensor.
    The `reduce-scatter-v` operation is only available for NCCL backend.

    Args:
        pg (dist.ProcessGroup): the process group that the reduce-scatter communication
            happens within.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

     Example::

        init_distributed(rank=rank, size=2, backend="nccl")
        pg = dist.new_group(backend="nccl")
        input = torch.randn(2 * 2, 2)
        input_splits = [1,3]
        m = PooledEmbeddingsReduceScatter(pg)
        output = m(input, input_splits)
        tensor = output.wait()
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        self._pg = pg
        self._codecs = codecs

    def forward(
        self, local_embs: torch.Tensor, input_splits: Optional[List[int]] = None
    ) -> PooledEmbeddingsAwaitable:
        """
        Performs reduce scatter operation on pooled embeddings tensor.

        Args:
            local_embs (torch.Tensor): tensor of shape
                `[num_buckets * batch_size, dimension]`.
            input_splits (Optional[List[int]]): list of splits for `local_embs` dim 0.

        Returns:
            PooledEmbeddingsAwaitable: awaitable of pooled embeddings of tensor of shape [batch_size, dimension].
        """

        # Dynamo can not trace through data dependent condition: len(set(input_splits)) > 1
        if is_torchdynamo_compiling():
            if input_splits is not None:
                tensor_awaitable = reduce_scatter_v_pooled(
                    local_embs, input_splits, self._pg, codecs=self._codecs
                )
            else:
                tensor_awaitable = reduce_scatter_base_pooled(
                    local_embs, self._pg, codecs=self._codecs
                )
        else:
            if input_splits and len(set(input_splits)) > 1:
                tensor_awaitable = reduce_scatter_v_pooled(
                    local_embs, input_splits, self._pg, codecs=self._codecs
                )
            else:
                tensor_awaitable = reduce_scatter_base_pooled(
                    local_embs, self._pg, codecs=self._codecs
                )
        return PooledEmbeddingsAwaitable(tensor_awaitable=tensor_awaitable)


class VariableBatchPooledEmbeddingsReduceScatter(nn.Module):
    """
    The module class that wraps reduce-scatter communication primitives for pooled
    embedding communication of variable batch in rw and twrw sharding.

    For variable batch per feature pooled embeddings, we have a local model-parallel
    output tensor with a 1d layout of the total sum of batch sizes per rank per feature
    multiplied by corresponding embedding dim `[batch_size_r0_f0 * emb_dim_f0 + ...)]`.
    We split the tensor into unequal chunks by rank according to
    `batch_size_per_rank_per_feature` and corresponding `embedding_dims` and reduce them
    into the output tensor and scatter the results for corresponding ranks.

    The class returns the async `Awaitable` handle for pooled embeddings tensor.
    The `reduce-scatter-v` operation is only available for NCCL backend.

    Args:
        pg (dist.ProcessGroup): the process group that the reduce-scatter communication
            happens within.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

     Example::

        init_distributed(rank=rank, size=2, backend="nccl")
        pg = dist.new_group(backend="nccl")
        input = torch.randn(52)
        batch_size_per_rank_per_feature = [[1, 3], [2, 2]]
        embedding_dims = [4, 8]
        m = VariableBatchPooledEmbeddingsReduceScatter(pg)
        output = m(input, batch_size_per_rank_per_feature)
        tensor = output.wait()
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        self._pg = pg
        self._codecs = codecs

    def forward(
        self,
        local_embs: torch.Tensor,
        batch_size_per_rank_per_feature: List[List[int]],
        embedding_dims: List[int],
    ) -> PooledEmbeddingsAwaitable:
        """
        Performs reduce scatter operation on pooled embeddings tensor.

        Args:
            local_embs (torch.Tensor): tensor of shape
                `[num_buckets * batch_size, dimension]`.
            batch_size_per_rank_per_feature (List[List[int]]): batch size per rank per
                feature used to determine input splits.
            embedding_dims (List[int]): embedding dimensions per feature used to
                determine input splits.

        Returns:
            PooledEmbeddingsAwaitable: awaitable of pooled embeddings of tensor of shape [batch_size, dimension].
        """

        tensor_awaitable = reduce_scatter_v_per_feature_pooled(
            input=local_embs,
            batch_size_per_rank_per_feature=batch_size_per_rank_per_feature,
            embedding_dims=embedding_dims,
            group=self._pg,
            codecs=self._codecs,
        )
        return PooledEmbeddingsAwaitable(tensor_awaitable=tensor_awaitable)


class PooledEmbeddingsAllGather(nn.Module):
    """
    The module class that wraps the all-gather communication primitive for pooled
    embedding communication.

    Provided a local input tensor with a layout of `[batch_size, dimension]`, we want to
    gather input tensors from all ranks into a flattened output tensor.

    The class returns the async `Awaitable` handle for pooled embeddings tensor.
    The all-gather is only available for NCCL backend.

    Args:
        pg (dist.ProcessGroup): the process group that the all-gather communication
            happens within.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Example::

        init_distributed(rank=rank, size=2, backend="nccl")
        pg = dist.new_group(backend="nccl")
        input = torch.randn(2, 2)
        m = PooledEmbeddingsAllGather(pg)
        output = m(input)
        tensor = output.wait()
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        self._pg = pg
        self._codecs = codecs

    def forward(self, local_emb: torch.Tensor) -> PooledEmbeddingsAwaitable:
        """
        Performs reduce scatter operation on pooled embeddings tensor.

        Args:
            local_emb (torch.Tensor): tensor of shape
                `[num_buckets x batch_size, dimension]`.

        Returns:
            PooledEmbeddingsAwaitable: awaitable of pooled embeddings of tensor of shape [batch_size, dimension].
        """

        tensor_awaitable = all_gather_base_pooled(
            local_emb, self._pg, codecs=self._codecs
        )
        return PooledEmbeddingsAwaitable(tensor_awaitable=tensor_awaitable)


class SequenceEmbeddingsAwaitable(Awaitable[torch.Tensor]):
    """
    Awaitable for sequence embeddings after collective operation.

    Args:
        tensor_awaitable (Awaitable[torch.Tensor]): awaitable of concatenated tensors
            from all the processes in the group after collective.
        unbucketize_permute_tensor (Optional[torch.Tensor]): stores the permute order of
            KJT bucketize (for row-wise sharding only).
        embedding_dim (int): embedding dimension.

    A caller that applies the unbucketize permute in its own row gather takes it
    from `unbucketize_permute_for_compose` and waits inside `unbucketize_skipped`,
    which then returns the rows in all-to-all order.
    """

    def __init__(
        self,
        tensor_awaitable: Awaitable[torch.Tensor],
        unbucketize_permute_tensor: Optional[torch.Tensor],
        embedding_dim: int,
    ) -> None:
        super().__init__()
        self._tensor_awaitable = tensor_awaitable
        # The permute the unbucketize callback applies, and that callback.
        self._unbucketize_permute: Optional[torch.Tensor] = None
        self._unbucketize_callback: Optional[Callable[[torch.Tensor], torch.Tensor]] = (
            None
        )
        # Set inside unbucketize_skipped; a list so the callback does not hold self.
        self._skip_unbucketize: List[bool] = [False]

        if unbucketize_permute_tensor is not None and not (
            fold_row_permute_into_seq_decode(
                tensor_awaitable, unbucketize_permute_tensor
            )
        ):
            self._unbucketize_permute = unbucketize_permute_tensor
            skip_unbucketize = self._skip_unbucketize

            def _unbucketize(ret: torch.Tensor) -> torch.Tensor:
                if skip_unbucketize[0]:
                    return ret.view(-1, embedding_dim)
                return torch.index_select(
                    ret.view(-1, embedding_dim),
                    0,
                    unbucketize_permute_tensor,
                )

            self._unbucketize_callback = _unbucketize
            self.callbacks.append(_unbucketize)

    def _wait_impl(self) -> torch.Tensor:
        """
        Syncs sequence embeddings after collective operation.

        Returns:
            torch.Tensor: synced sequence embeddings.
        """

        ret = self._tensor_awaitable.wait()
        return ret

    def unbucketize_permute_for_compose(self) -> Optional[torch.Tensor]:
        """The unbucketize permute, for a caller that applies it in its own row
        gather, if this awaitable's own unbucketize callback is its only
        callback; else None.

        Row ``k`` of the waited rows is all-to-all row ``permute[k]``.
        """
        if (
            self._unbucketize_permute is None
            or len(self.callbacks) != 1
            or self.callbacks[0] is not self._unbucketize_callback
        ):
            return None
        return self._unbucketize_permute

    @contextmanager
    def unbucketize_skipped(self) -> Iterator[None]:
        """Waits inside this context return the [rows, dim] rows in all-to-all
        order, without the unbucketize permute; later waits unbucketize again.
        For the caller of `unbucketize_permute_for_compose`."""
        self._skip_unbucketize[0] = True
        try:
            yield
        finally:
            self._skip_unbucketize[0] = False


_side_stream_output_encode_skips: Dict[str, int] = {}
_side_stream_output_encode_used_logged: bool = False


def log_side_stream_output_encode_skip(reason: str) -> None:
    """Logs why the side-stream output encode was skipped, at the 1st, 10th,
    100th and 1000th occurrence of each reason and every 10000th after that."""
    count = _side_stream_output_encode_skips.get(reason, 0) + 1
    _side_stream_output_encode_skips[reason] = count
    if count in (1, 10, 100, 1000) or count % 10000 == 0:
        logger.info(f"[kvzch-side-encode] skipped ({count}x): {reason}")


class SequenceEmbeddingsAllToAll(nn.Module):
    """
    Redistributes sequence embedding to a `ProcessGroup` according to splits.

    Args:
        pg (dist.ProcessGroup): the process group that the AlltoAll communication
            happens within.
        features_per_rank (List[int]): list of number of features per rank.
        device (Optional[torch.device]): device on which buffers will be allocated.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Example::

        init_distributed(rank=rank, size=2, backend="nccl")
        pg = dist.new_group(backend="nccl")
        features_per_rank = [4, 4]
        m = SequenceEmbeddingsAllToAll(pg, features_per_rank)
        local_embs = torch.rand((6, 2))
        sharding_ctx: SequenceShardingContext
        output = m(
            local_embs=local_embs,
            lengths=sharding_ctx.lengths_after_input_dist,
            input_splits=sharding_ctx.input_splits,
            output_splits=sharding_ctx.output_splits,
            unbucketize_permute_tensor=None,
        )
        tensor = output.wait()
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
        features_per_rank: List[int],
        device: Optional[torch.device] = None,
        codecs: Optional[QuantizedCommCodecs] = None,
    ) -> None:
        super().__init__()
        self._pg = pg
        init_seq_a2a_backward_pg(pg)
        self._local_split: int = features_per_rank[self._pg.rank()]
        self._num_splits: int = self._pg.size()

        forward_recat = []
        for j in range(self._num_splits):
            for i in range(self._local_split):
                forward_recat.append(j + i * self._num_splits)
        self.register_buffer(
            "_forward_recat_tensor",
            torch.tensor(forward_recat, device=device, dtype=torch.int),
        )
        backward_recat = []
        for i in range(self._local_split):
            for j in range(self._num_splits):
                backward_recat.append(i + j * self._local_split)
        self.register_buffer(
            "_backward_recat_tensor",
            torch.tensor(backward_recat, device=device, dtype=torch.int),
        )
        self._codecs = codecs
        self._precomputed_send: Optional[SeqA2APrecomputedSend] = None

    def precompute_send(
        self,
        local_embs: torch.Tensor,
        lengths: torch.Tensor,
        sparse_features_recat: Optional[torch.Tensor] = None,
        batch_size_per_rank: Optional[List[int]] = None,
    ) -> bool:
        """Runs the forward permute and encode of a later uniform-batch `forward`
        on the current stream, so that it can run off the stream calling `forward`.

        Only with ``TORCHREC_KVZCH_SIDE_STREAM_OUTPUT_ENCODE=1``. `forward` uses the
        result only for the same ``local_embs``, ``lengths`` and
        ``sparse_features_recat`` tensors, waits on an event recorded here, and
        otherwise computes them as usual. The encode is identical wherever it
        runs except for stochastic rounding, which consumes random state, so that
        is excluded.

        Args:
            local_embs (torch.Tensor): input embeddings of the later `forward`.
            lengths (torch.Tensor): lengths of sparse features after AlltoAll.
            sparse_features_recat (Optional[torch.Tensor]): recat of the sparse
                feature input dist that the later `forward` gets.
            batch_size_per_rank (Optional[List[int]]): batch size per rank that the
                later `forward` gets.

        Returns:
            bool: whether a precomputed send is now pending.
        """
        self._precomputed_send = None
        if os.environ.get(SIDE_STREAM_OUTPUT_ENCODE_ENV, "0") != "1":
            return False
        reason = self._precompute_send_skip_reason(local_embs, batch_size_per_rank)
        if reason is not None:
            log_side_stream_output_encode_skip(reason)
            return False
        if sparse_features_recat is not None:
            if sparse_features_recat.is_cuda:
                # Allocated by the input dist on another stream; read on this one.
                sparse_features_recat.record_stream(
                    torch.get_device_module(local_embs.device).current_stream()
                )
            forward_recat_tensor = torch.ops.fbgemm.invert_permute(
                sparse_features_recat
            )
            recat_source = sparse_features_recat
        else:
            forward_recat_tensor = cast(torch.Tensor, self._forward_recat_tensor)
            recat_source = forward_recat_tensor
        self._precomputed_send = precompute_seq_a2a_send(
            local_embs,
            lengths,
            forward_recat_tensor,
            self._num_splits,
            self._codecs,
            recat_source=recat_source,
        )
        return True

    def _precompute_send_skip_reason(
        self,
        local_embs: torch.Tensor,
        batch_size_per_rank: Optional[List[int]],
    ) -> Optional[str]:
        if self._pg.size() <= 1:
            return "world size 1"
        if local_embs.requires_grad:
            return "rows require grad"
        if batch_size_per_rank is not None and len(set(batch_size_per_rank)) > 1:
            return "variable batch size"
        if self._codecs is not None:
            rounding_mode = getattr(self._codecs.forward, "_rounding_mode", None)
            if rounding_mode is not None and int(rounding_mode) == 3:
                return "stochastic rounding"
        return None

    def clear_precomputed_send(self) -> None:
        self._precomputed_send = None

    def _take_precomputed_send(
        self,
        local_embs: torch.Tensor,
        lengths: torch.Tensor,
        recat_source: torch.Tensor,
        variable_batch_size: bool,
    ) -> Optional[SeqA2APrecomputedSend]:
        global _side_stream_output_encode_used_logged
        send = self._precomputed_send
        self._precomputed_send = None
        if send is None:
            return None
        reason = (
            "variable batch size"
            if variable_batch_size
            else send.mismatch(local_embs, lengths, recat_source, self._codecs)
        )
        if reason is not None:
            log_side_stream_output_encode_skip(f"unused precompute: {reason}")
            return None
        if not _side_stream_output_encode_used_logged:
            _side_stream_output_encode_used_logged = True
            logger.info(
                "[kvzch-side-encode] using the precomputed sequence all-to-all "
                "permute and encode"
            )
        return send

    def forward(
        self,
        local_embs: torch.Tensor,
        lengths: torch.Tensor,
        input_splits: List[int],
        output_splits: List[int],
        unbucketize_permute_tensor: Optional[torch.Tensor] = None,
        batch_size_per_rank: Optional[List[int]] = None,
        sparse_features_recat: Optional[torch.Tensor] = None,
    ) -> SequenceEmbeddingsAwaitable:
        """
        Performs AlltoAll operation on sequence embeddings tensor.

        Args:
            local_embs (torch.Tensor): input embeddings tensor.
            lengths (torch.Tensor): lengths of sparse features after AlltoAll.
            input_splits (List[int]): input splits of AlltoAll.
            output_splits (List[int]): output splits of AlltoAll.
            unbucketize_permute_tensor (Optional[torch.Tensor]): stores the permute
                order of the KJT bucketize (for row-wise sharding only).
            batch_size_per_rank: (Optional[List[int]]): batch size per rank.
            sparse_features_recat (Optional[torch.Tensor]): recat tensor used for sparse
                feature input dist. Must be provided if using variable batch size.

        Returns:
            SequenceEmbeddingsAwaitable: awaitable of sequence embeddings.
        """

        variable_batch_size = (
            batch_size_per_rank is not None and len(set(batch_size_per_rank)) > 1
        )

        if sparse_features_recat is not None:
            forward_recat_tensor = torch.ops.fbgemm.invert_permute(
                sparse_features_recat
            )
            backward_recat_tensor = sparse_features_recat
        else:
            forward_recat_tensor = self._forward_recat_tensor
            backward_recat_tensor = self._backward_recat_tensor

        precomputed_send = None
        if os.environ.get(SIDE_STREAM_OUTPUT_ENCODE_ENV, "0") == "1":
            precomputed_send = self._take_precomputed_send(
                local_embs,
                lengths,
                cast(
                    torch.Tensor,
                    (
                        sparse_features_recat
                        if sparse_features_recat is not None
                        else self._forward_recat_tensor
                    ),
                ),
                variable_batch_size,
            )
        else:
            self.clear_precomputed_send()

        tensor_awaitable = alltoall_sequence(
            a2a_sequence_embs_tensor=local_embs,
            # pyrefly: ignore[bad-argument-type]
            forward_recat_tensor=forward_recat_tensor,
            # pyrefly: ignore[bad-argument-type]
            backward_recat_tensor=backward_recat_tensor,
            lengths_after_sparse_data_all2all=lengths,
            input_splits=input_splits,
            output_splits=output_splits,
            variable_batch_size=variable_batch_size,
            group=self._pg,
            codecs=self._codecs,
            precomputed_send=precomputed_send,
        )
        return SequenceEmbeddingsAwaitable(
            tensor_awaitable=tensor_awaitable,
            unbucketize_permute_tensor=unbucketize_permute_tensor,
            embedding_dim=local_embs.shape[1],
        )


class JaggedTensorAllToAll(Awaitable[JaggedTensor]):
    """
    Redistributes `JaggedTensor` to a `ProcessGroup` along the batch dimension according
    to the number of items to send and receive. The number of items to send
    must be known ahead of time on each rank. This is currently used for sharded
    KeyedJaggedTensorPool, after distributing the number of IDs to lookup or update on
    each rank.

    Implementation utilizes AlltoAll collective as part of torch.distributed.

    Args:
        jt (JaggedTensor): JaggedTensor to distribute.
        num_items_to_send (int): Number of items to send.
        num_items_to_receive (int): Number of items to receive from all other ranks.
            This must be known ahead of time on each rank, usually via another AlltoAll.
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.
    """

    def __init__(
        self,
        jt: JaggedTensor,
        num_items_to_send: torch.Tensor,
        num_items_to_receive: torch.Tensor,
        pg: dist.ProcessGroup,
    ) -> None:
        super().__init__()
        self._workers: int = pg.size()

        self._dist_lengths: torch.Tensor = torch.empty(
            sum(num_items_to_receive),
            device=jt.lengths().device,
            dtype=jt.lengths().dtype,
        )

        dist.all_to_all_single(
            self._dist_lengths,
            jt.lengths(),
            output_split_sizes=_safe_tolist(num_items_to_receive),
            input_split_sizes=_safe_tolist(num_items_to_send),
            group=pg,
            async_op=False,
        )

        # below will calculate chunks sums e.g.
        # num_batches_to_receive = [2,2]
        # lengths = [2,3,1,1]
        # output_splits = [5,2]
        dist_id_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            num_items_to_receive
        )
        value_output_splits = _safe_tolist(
            torch.ops.fbgemm.segment_sum_csr(
                1,
                dist_id_offsets,
                self._dist_lengths,
            )
        )

        self._dist_values: torch.Tensor = torch.empty(
            sum(value_output_splits),
            dtype=jt.values().dtype,
            device=jt.values().device,
        )

        #  same as above, calculate chunk sums
        id_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(num_items_to_send)
        value_input_splits = _safe_tolist(
            torch.ops.fbgemm.segment_sum_csr(
                1,
                id_offsets,
                jt.lengths(),
            )
        )

        # pyrefly: ignore
        self._dist_values_req: dist.Work = dist.all_to_all_single(
            self._dist_values,
            jt.values(),
            output_split_sizes=value_output_splits,
            input_split_sizes=value_input_splits,
            group=pg,
            async_op=True,
        )

        self._dist_weights: Optional[torch.Tensor] = None
        self._dist_weights_req: Optional[dist.Work] = None
        if jt.weights_or_none() is not None:
            self._dist_weights = torch.empty(
                sum(value_output_splits),
                dtype=jt.weights().dtype,
                device=jt.weights().device,
            )

            self._dist_weights_req = dist.all_to_all_single(
                self._dist_weights,
                jt.weights(),
                output_split_sizes=value_output_splits,
                input_split_sizes=value_input_splits,
                group=pg,
                async_op=True,
            )

    def _wait_impl(self) -> JaggedTensor:
        self._dist_values_req.wait()
        if self._dist_weights_req is not None:
            self._dist_weights_req.wait()

        return JaggedTensor(
            values=self._dist_values,
            lengths=self._dist_lengths,
            weights=self._dist_weights,
        )


class TensorAllToAllValuesAwaitable(Awaitable[torch.Tensor]):
    def __init__(
        self,
        pg: dist.ProcessGroup,
        input: torch.Tensor,
        input_splits: torch.Tensor,
        output_splits: torch.Tensor,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._workers: int = pg.size()
        self._device: torch.device = device
        self._input = input

        self._dist_values: torch.Tensor
        if self._workers == 1:
            self._dist_values = input
            return
        else:
            if input.dim() > 1:
                self._dist_values = torch.empty(
                    (sum(output_splits), input.shape[1]),
                    device=self._device,
                    dtype=input.dtype,
                )
            else:
                self._dist_values = torch.empty(
                    sum(output_splits), device=self._device, dtype=input.dtype
                )

        with record_function("## all2all_data:ids ##"):
            # pyrefly: ignore
            self._values_awaitable: dist.Work = dist.all_to_all_single(
                output=self._dist_values,
                input=input,
                output_split_sizes=_safe_tolist(output_splits),
                input_split_sizes=_safe_tolist(input_splits),
                group=pg,
                async_op=True,
            )

    def _wait_impl(self) -> torch.Tensor:
        if self._workers > 1:
            self._values_awaitable.wait()
        return self._dist_values


class TensorAllToAllSplitsAwaitable(Awaitable[TensorAllToAllValuesAwaitable]):
    def __init__(
        self,
        pg: dist.ProcessGroup,
        input: torch.Tensor,
        splits: torch.Tensor,
        device: torch.device,
    ) -> None:
        super().__init__()
        self._workers: int = pg.size()
        self._pg: dist.ProcessGroup = pg
        self._device: torch.device = device
        self._input = input
        self._input_splits = splits

        self._output_splits: torch.Tensor
        if self._workers == 1:
            self._output_splits = splits
            return
        else:
            self._output_splits = torch.empty(
                [self._workers],
                device=device,
                dtype=torch.int,
            )

        with record_function("## all2all_data:ids splits ##"):
            # pyrefly: ignore
            self._num_ids_awaitable: dist.Work = dist.all_to_all_single(
                output=self._output_splits,
                input=splits,
                group=pg,
                async_op=True,
            )

    def _wait_impl(self) -> TensorAllToAllValuesAwaitable:
        if self._workers > 1:
            self._num_ids_awaitable.wait()

        return TensorAllToAllValuesAwaitable(
            pg=self._pg,
            input=self._input,
            input_splits=self._input_splits,
            output_splits=self._output_splits,
            device=self._device,
        )


class TensorValuesAllToAll(nn.Module):
    """
    Redistributes torch.Tensor to a `ProcessGroup` according to input and output splits.

    Implementation utilizes AlltoAll collective as part of torch.distributed.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.

    Example::
        tensor_vals_A2A = TensorValuesAllToAll(pg)
        input_splits = torch.Tensor([1,2]) on rank0 and torch.Tensor([1,1]) on rank1
        output_splits = torch.Tensor([1,1]) on rank0 and torch.Tensor([2,1]) on rank1
        awaitable = tensor_vals_A2A(rank0_input, input_splits, output_splits)

        where:
        rank0_input is 3 x 3 torch.Tensor holding
        [
            [V1, V2, V3],
            [V4, V5, V6],
            [V7, V8, V9],
        ]

        rank1_input is 2 x 3 torch.Tensor holding
        [
            [V10, V11, V12],
            [V13, V14, V15],
        ]

        rank0_output = awaitable.wait()

        # where:
        # rank0_output is torch.Tensor holding
        [
            [V1, V2, V3],
            [V10, V11, V12],
        ]

        # rank1_output is torch.Tensor holding
        [
            [V1, V2, V3],
            [V4, V5, V6],
            [V7, V8, V9],
        ]
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
    ) -> None:
        super().__init__()
        self._pg: dist.ProcessGroup = pg

    def forward(
        self,
        input: torch.Tensor,
        input_splits: torch.Tensor,
        output_splits: torch.Tensor,
    ) -> TensorAllToAllValuesAwaitable:
        """
        Sends tensor to relevant `ProcessGroup` ranks.

        Args:
            input (torch.Tensor): `torch.Tensor` of values to distribute.
            input_splits (torch.Tensor): tensor containing number of rows
                to be sent to each rank.  len(input_splits) must equal self._pg.size()
            output_splits (torch.Tensor): tensor containing number of rows
            to be received from each rank. len(output_splits) must equal self._pg.size()

        Returns: `TensorAllToAllValuesAwaitable`
        """
        with torch.no_grad():
            return TensorAllToAllValuesAwaitable(
                pg=self._pg,
                input=input,
                input_splits=input_splits,
                output_splits=output_splits,
                device=input.device,
            )


class TensorAllToAll(nn.Module):
    """
    Redistributes a 1D tensor to a `ProcessGroup` according to splits.

    Implementation utilizes AlltoAll collective as part of torch.distributed.

    The first collective call in `TensorAllToAllSplitsAwaitable` will transmit
    splits to allocate correct space for the tensor values. The following collective
    calls in `TensorAllToAllValuesAwaitable` will transmit the actual
    tensor values asynchronously.

    Args:
        pg (dist.ProcessGroup): ProcessGroup for AlltoAll communication.

    Example::
        tensor_A2A = TensorAllToAll(pg)
        splits = torch.Tensor([1,1]) on rank0 and rank1
        awaitable = tensor_A2A(rank0_input, splits)

        where:
        rank0_input is torch.Tensor holding
        [
            [V1, V2, V3],
            [V4, V5, V6],
        ]

        rank1_input is torch.Tensor holding
        [
            [V7, V8, V9],
            [V10, V11, V12],
        ]

        rank0_output = awaitable.wait().wait()

        # where:
        rank0_input is torch.Tensor holding
        [
            [V1, V2, V3],
            [V7, V8, V9],
        ]

        rank1_input is torch.Tensor holding
        [
            [V4, V5, V6],
            [V10, V11, V12],
        ]
    """

    def __init__(
        self,
        pg: dist.ProcessGroup,
    ) -> None:
        super().__init__()
        self._pg: dist.ProcessGroup = pg

    def forward(
        self,
        input: torch.Tensor,
        splits: torch.Tensor,
    ) -> TensorAllToAllSplitsAwaitable:
        """
        Sends tensor to relevant `ProcessGroup` ranks.

        The first wait will get the splits for the provided tensors and issue
        tensors AlltoAll. The second wait will get the tensors.

        Args:
            input (torch.Tensor): `torch.Tensor` of values to distribute.

        Returns:
            Awaitable[TensorAllToAllValuesAwaitable]: awaitable of a `TensorAllToAllValuesAwaitable`.
        """
        with torch.no_grad():
            temp = TensorAllToAllSplitsAwaitable(
                pg=self._pg,
                input=input,
                splits=splits,
                device=input.device,
            )
            return temp
