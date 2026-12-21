#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import contextlib
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    TypeVar,
    Union,
)

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives
from fbgemm_gpu.split_embedding_configs import SparseType
from torch import nn, Tensor
from torch.autograd import Function
from torch.autograd.profiler import record_function
from torchrec.distributed.types import Awaitable, NoWait, QuantizedCommCodecs
from torchrec.distributed.utils import none_throws
from torchrec.pt2.checks import is_non_strict_exporting, is_torchdynamo_compiling
from torchrec.streamable import Multistreamable

logger: logging.Logger = logging.getLogger(__name__)

try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
except OSError:
    pass


# Opt-in, off by default. Routes the three all2all-sequence permutes below
# through torchrec's Triton kernel instead of fbgemm's.
#
# Deliberately here and not on KeyedJaggedTensor: that class is pulled into
# TorchScript by dper_lib/silvertorch/modules/serving/value_model.py's
# @torch.jit.interface, which makes a mutable class attribute, a classmethod
# reading one, and a module-level helper naming the class all fail to compile.
# comm_ops is not on the scripting path, so none of that applies. These are also
# the sites that matter: the shape they launch is ~75% of the model's total
# permute_2D_sparse_data GPU time.
def _permute_2D_sparse_data(
    permute: Optional[Tensor],
    lengths: Tensor,
    values: Tensor,
    weights: Optional[Tensor],
    permuted_lengths_sum: Optional[int],
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """fbgemm's permute_2D_sparse_data, or the Triton one when enabled.

    `should_use_triton` decides from shapes alone, so the dispatch itself costs
    no device synchronisation, and it defers to fbgemm on the segment counts
    where fbgemm is faster.
    """
    if get_use_triton_permute_2d() and values.is_cuda and permute is not None:
        from torchrec.sparse.triton_permute_2d import (
            should_use_triton,
            triton_permute_2d_sparse_data,
        )

        if should_use_triton(permute, lengths, permuted_lengths_sum):
            return triton_permute_2d_sparse_data(
                permute, lengths, values, weights, permuted_lengths_sum
            )
    return torch.ops.fbgemm.permute_2D_sparse_data(
        permute, lengths, values, weights, permuted_lengths_sum
    )


# OSS
try:
    pass
except ImportError:
    pass


W = TypeVar("W")

# TODO: T96382816, NE Parity Backward compatibility
GRADIENT_DIVISION: bool = True
USE_SYNC_COLLECTIVES: bool = False
USE_TRITON_PERMUTE_2D: bool = False
USE_TRITON_POOLED_RECAT: bool = False
# Kill switch for the fbgemm fast paths in `_recat_pooled_embedding_grad_out`. Set
# `TORCHREC_USE_FBGEMM_RECAT=0` to fall back to the split/contiguous/cat reference.
# Read once at import, so it has to be set before the process starts;
# `set_use_fbgemm_recat` still overrides it in-process.
USE_FBGEMM_RECAT: bool = os.environ.get("TORCHREC_USE_FBGEMM_RECAT", "0") == "1"


def set_gradient_division(val: bool) -> None:
    global GRADIENT_DIVISION
    GRADIENT_DIVISION = val


def get_gradient_division() -> bool:
    global GRADIENT_DIVISION
    return GRADIENT_DIVISION


def set_use_sync_collectives(val: bool) -> None:
    global USE_SYNC_COLLECTIVES
    USE_SYNC_COLLECTIVES = val


def get_use_sync_collectives() -> bool:
    global USE_SYNC_COLLECTIVES
    return USE_SYNC_COLLECTIVES or is_torchdynamo_compiling()


def set_use_triton_permute_2d(val: bool, *, gfx950_long_segments: bool = False) -> None:
    global USE_TRITON_PERMUTE_2D
    USE_TRITON_PERMUTE_2D = val
    from torchrec.sparse.triton_permute_2d import set_use_gfx950_long_segments

    set_use_gfx950_long_segments(val and gfx950_long_segments)


def get_use_triton_permute_2d() -> bool:
    return USE_TRITON_PERMUTE_2D


def set_use_fbgemm_recat(val: bool) -> None:
    global USE_FBGEMM_RECAT
    USE_FBGEMM_RECAT = val


def get_use_fbgemm_recat() -> bool:
    return USE_FBGEMM_RECAT


def set_use_triton_pooled_recat(val: bool) -> None:
    """
    Opt in (``True``) to the one-kernel rank-major to batch-major copy in the wait of
    `alltoall_pooled` (`pooled_recat.rank_major_to_batch_major`), instead of the
    per-rank split, views, slices and cat: same result, a few host operations
    instead of about three per rank. CUDA outputs only, not while a compiler or
    exporter is tracing.
    """
    global USE_TRITON_POOLED_RECAT
    USE_TRITON_POOLED_RECAT = val


def get_use_triton_pooled_recat() -> bool:
    return USE_TRITON_POOLED_RECAT


@contextmanager
def torchrec_use_sync_collectives():
    original_use_sync_collectives: bool = get_use_sync_collectives()
    set_use_sync_collectives(True)
    yield
    set_use_sync_collectives(original_use_sync_collectives)


def _is_fp8_rowwise_padding_enabled() -> bool:
    return bool(int(os.environ.get("TORCHREC_ENABLE_FP8_ROWWISE_PADDING", 0)))


def _is_mx4_padding_enabled() -> bool:
    return bool(int(os.environ.get("TORCHREC_ENABLE_MX4_PADDING", 0)))


def _qcomm_split_alignment(codec: Any, qcomm_ctx: Any, *, allow_mx4: bool) -> int:
    """Resolve the split alignment once per collective; zero disables padding."""
    if qcomm_ctx is None:
        return 0
    fp8_enabled = _is_fp8_rowwise_padding_enabled()
    mx4_enabled = allow_mx4 and _is_mx4_padding_enabled()
    if not (fp8_enabled or mx4_enabled):
        return 0
    precision = getattr(codec, "_comm_precision", None)
    if fp8_enabled and precision == SparseType.FP8:
        return max(0, getattr(qcomm_ctx, "row_dim", -1))
    if mx4_enabled and precision == SparseType.MX4:
        return max(0, getattr(qcomm_ctx, "mx_group_size", -1))
    return 0


def _qcomm_padded_splits(splits: List[int], alignment: int) -> Optional[List[int]]:
    if alignment == 0:
        return None
    padded = [split + (alignment - split % alignment) % alignment for split in splits]
    return padded if padded != splits else None


def _pad_splits(tensor: Tensor, splits: List[int], padded: List[int]) -> Tensor:
    return torch.cat(
        [
            torch.nn.functional.pad(chunk, (0, p - s))
            for chunk, s, p in zip(tensor.split(splits), splits, padded)
        ]
    )


def _strip_splits(tensor: Tensor, padded: List[int], splits: List[int]) -> Tensor:
    return torch.cat([chunk[:s] for chunk, s in zip(tensor.split(padded), splits)])


# Optional codec ops of the pooled all-to-all (`decode_divided` also of its
# variable-batch twin). A codec may implement any of them; each must return
# exactly what the separate ops it replaces return, or None to leave them to the
# caller:
#
# - forward codec, on the rank that receives the embeddings:
#   ``decode_pooled(received, ctx, layout)``: decode, drop the padding columns of
#   each rank's chunk, concatenate the chunks into a
#   ``[layout.batch_size, sum(layout.dim_sum_per_rank)]`` tensor and, when
#   ``layout.column_map`` is set, move column ``c`` to ``layout.column_map[c]``.
# - backward codec, on the same rank:
#   ``encode_pooled_grad(grad, ctx, layout)``: the inverse layout change of the
#   gradient (column ``layout.column_map[c]`` back to ``c``, then the rank-major
#   send buffer), then encode. ``grad`` can have any strides (e.g. stride 0 for the
#   gradient of a sum).
# - backward codec, on the rank that sent the embeddings:
#   ``decode_divided(received, ctx, divisor)``: bitwise equal to
#   ``decode(received, ctx).div_(divisor)`` (the gradient division by the world
#   size). Multiplying by ``1 / divisor`` instead is exact only for powers of two.
#
# TorchRec calls an op only when the codec has it and no compiler or exporter is
# tracing. Codecs without these methods (all of TorchRec's) keep today's path.


@dataclass(frozen=True)
class PooledAllToAllLayout:
    """
    Output layout of a fixed-batch pooled all-to-all on the receiving rank, for the
    optional codec ops above.

    Attributes:
        batch_size (int): local batch size.
        dim_sum_per_rank (Tuple[int, ...]): number of columns each rank sends,
            without codec padding.
        column_map (Optional[Tensor]): int32 tensor of ``sum(dim_sum_per_rank)``
            entries, the output column of each column of the rank-ordered
            concatenation; None keeps rank order.
    """

    batch_size: int
    dim_sum_per_rank: Tuple[int, ...]
    column_map: Optional[Tensor] = None


def _pooled_codec_op(codec: Any, name: str) -> Optional[Callable[..., Any]]:
    """
    The optional pooled all-to-all codec op ``name`` of ``codec`` (see above), or
    None when the codec's class does not define it or a compiler or exporter is
    tracing. The op is looked up on the class, so a mock codec, which answers every
    attribute, has none.
    """
    if (
        getattr(type(codec), name, None) is None
        or is_torchdynamo_compiling()
        or is_non_strict_exporting()
    ):
        return None
    return getattr(codec, name)


# Buffers of fbgemm's `PermutePooledEmbeddingsSplit`, in the argument order of
# `permute_pooled_embs_split`.
_COLUMN_PERMUTE_BUFFERS: Tuple[str, ...] = (
    "_offset_dim_list",
    "_permute",
    "_inv_offset_dim_list",
    "_inv_permute",
)


def _has_column_permute_buffers(module: nn.Module) -> bool:
    """Whether ``module`` (a `PermutePooledEmbeddingsSplit`) has the buffers the
    wait of `alltoall_pooled` needs to apply it."""
    buffers = dict(module.named_buffers(recurse=False))
    return all(name in buffers for name in _COLUMN_PERMUTE_BUFFERS)


def _column_permute_map(permute: nn.Module, width: int) -> Optional[Tensor]:
    """
    The output column of every input column of a `PermutePooledEmbeddingsSplit`
    (output block ``i`` is input block ``permute._permute[i]``), as an int32 tensor
    on the module's device; None unless the module permutes all of its blocks and
    they are ``width`` columns. Reads the module's buffers on the host.
    """
    offsets = permute.get_buffer("_offset_dim_list")
    bounds = offsets.tolist()
    dims = [end - start for start, end in zip(bounds[:-1], bounds[1:])]
    order = permute.get_buffer("_permute").tolist()
    if sorted(order) != list(range(len(dims))) or sum(dims) != width:
        return None
    out_offsets = [0] * len(dims)
    offset = 0
    for block in order:
        out_offsets[block] = offset
        offset += dims[block]
    columns = [o + j for o, d in zip(out_offsets, dims) for j in range(d)]
    return torch.tensor(columns, dtype=torch.int32, device=offsets.device)


def _apply_column_permute(
    permute: nn.Module, tensor: Tensor, inverse: bool = False
) -> Tensor:
    """`PermutePooledEmbeddingsSplit` (``inverse``: its backward) without autograd:
    the op its autograd function runs in each direction."""
    offsets, order, inv_offsets, inv_order = (
        permute.get_buffer(name).to(tensor.device) for name in _COLUMN_PERMUTE_BUFFERS
    )
    if inverse:
        return torch.ops.fbgemm.permute_pooled_embs_split(
            tensor, inv_offsets, inv_order, offsets, order
        )
    return torch.ops.fbgemm.permute_pooled_embs_split(
        tensor, offsets, order, inv_offsets, inv_order
    )


SEQ_PERMUTE_BEFORE_DECODE_ENV = "TORCHREC_SEQ_A2A_PERMUTE_BEFORE_DECODE"
SIDE_STREAM_OUTPUT_ENCODE_ENV = "TORCHREC_KVZCH_SIDE_STREAM_OUTPUT_ENCODE"
SEQ_A2A_BWD_RECORD_STREAM_ENV = "TORCHREC_SEQ_A2A_BWD_RECORD_STREAM"
SEQ_A2A_MX4_V2_ENV = "TORCHREC_SEQ_A2A_MX4_V2"


def _seq_a2a_bwd_record_stream() -> bool:
    return os.environ.get(SEQ_A2A_BWD_RECORD_STREAM_ENV, "0") == "1"


def _seq_a2a_mx4_v2() -> bool:
    return os.environ.get(SEQ_A2A_MX4_V2_ENV, "0") == "1"


SEQ_A2A_OPT_OVERLAP_ENV = "TORCHREC_SEQ_A2A_OPT_OVERLAP"
# set_seq_a2a_backward_deferral: whether sequence all-to-all waits cut the graph
# now, the (dummy, leaf) of each cut wait, and the process group copies that
# deferred backward all-to-alls run on.
_SEQ_A2A_DEFER: bool = False
_SEQ_A2A_DEFERRED: List[Tuple[Tensor, Tensor]] = []
_SEQ_A2A_BWD_PGS: Dict[dist.ProcessGroup, dist.ProcessGroup] = {}

# Env TORCHREC_SEQ_A2A_MX4_CUDA=1 (read per call, default off): on a CUDA build,
# the TORCHREC_SEQ_A2A_MX4_V2 row-tiled encodes / decodes run mx4_rows_cuda's
# kernels, which write the payload bytes and decoded bits of fbgemm's kernels
# as compiled for NVIDIA GPUs in fewer instructions per value (8:4 tiles).
# TORCHREC_SEQ_A2A_MX4_V2=1 still selects the row-tiled path.
SEQ_A2A_MX4_CUDA_ENV = "TORCHREC_SEQ_A2A_MX4_CUDA"
_mx4_qcomm_fast_logged: List[bool] = []


def _mx4_rows_kernels() -> Tuple[Callable[..., Tensor], Callable[..., Tensor]]:
    """(encode_rows, decode_rows) of the row-tiled MX4 path: mx4_rows_cuda's
    with TORCHREC_SEQ_A2A_MX4_CUDA=1 on a CUDA build, else mx4_rows_v2's. Both
    take the same shapes (mx4v2_supported == mx4_cuda_supported)."""
    if torch.version.hip is None and os.environ.get(SEQ_A2A_MX4_CUDA_ENV, "0") == "1":
        from torchrec.distributed import mx4_rows_cuda

        if not _mx4_qcomm_fast_logged:
            _mx4_qcomm_fast_logged.append(True)
            logger.warning(
                "TORCHREC_SEQ_A2A_MX4_CUDA: active: the sequence all-to-all MX4 "
                "encodes / decodes run the CUDA row-tiled kernels"
            )
        return mx4_rows_cuda.mx4_encode_rows_cuda, mx4_rows_cuda.mx4_decode_rows_cuda
    from torchrec.distributed import mx4_rows_v2

    return mx4_rows_v2.mx4_encode_rows, mx4_rows_v2.mx4_decode_rows


"""
Some commonly used notations for comm ops:
    B - batch size
    T - number of embedding tables
    D - embedding dimension
"""


class Comm(ABC):
    """
    Interface for communication primitives.
    A primitive primarily needs to handle 3 tasks:
    1. **Memory allocation strategy**:
       - Associate each call to a temporary buffer (flexible, simple)
       - Reuse a persistent buffer (efficient, complex)
    2. **Memory location**:
       - NCCL memory pool
       - Regular CUDA caching allocator
    3. **Communication execution**:
       - Actual communication primitive implementation
    See `All2AllSingle` for a concrete example.
    """

    @abstractmethod
    def allocate(
        self,
        size: Sequence[Union[int, torch.SymInt]],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Allocate memory for communication buffers.
        Args:
            size (Sequence[Union[int, torch.SymInt]]): size of the tensor buffer
            dtype (torch.dtype): dtype of the tensor buffer
            device (torch.device): which device to allocate the tensor onto
        Returns:
            torch.Tensor: Allocated tensor buffer
        Example:
            ```python
            tensor = comm.allocate([1024, 512], dtype=torch.float32, device="cuda:0")
            ```
        """
        ...


class Request(Awaitable[W], Multistreamable):
    """
    Defines a collective operation request for a process group on a tensor.

    Args:
        pg (dist.ProcessGroup): The process group the request is for.
    """

    def __init__(self, pg: dist.ProcessGroup, device: torch.device) -> None:
        super().__init__()
        self.pg: dist.ProcessGroup = pg
        self.req: Optional[dist.Work] = None
        self.tensor: Optional[W] = None
        # Input of an in-flight async collective; the collective still reads it
        # after the op that launched it returns.
        self.send_tensor: Optional[torch.Tensor] = None
        self.a2ai = None  # type: ignore
        self.qcomm_ctx = None  # type: ignore
        # Receive splits before encoding, reused after decoding.
        self.padded_output_splits: Optional[List[int]] = None
        self.rsi = None  # type: ignore
        self.agi = None  # type: ignore
        self.wait_function = None  # type: ignore

        # This dummy tensor is used to build the autograd graph between
        # CommOp-Req and CommOp-Await. The actual forward tensors, and backwards gradient tensors
        # are stored in self.tensor
        # torch.zeros is a call_function, not placeholder, hence fx.trace incompatible.
        self.dummy_tensor: torch.Tensor = torch.zeros_like(
            torch.empty(
                1,
                requires_grad=True,
                device=device,
            )
        )

    def record_stream(self, stream: torch.Stream) -> None:
        tensor = self.tensor
        if isinstance(tensor, torch.Tensor) and tensor.device.type in ("cuda", "mtia"):
            tensor.record_stream(stream)

    def _wait_impl(self) -> W:
        """
        Calls the wait function for this request.
        """

        pg, dummy = self.pg, self.dummy_tensor
        if (
            _SEQ_A2A_DEFER
            and self.wait_function is All2All_Seq_Req_Wait
            and dummy.grad_fn is not None
            and torch.is_grad_enabled()
        ):
            pg = _SEQ_A2A_BWD_PGS.get(pg, pg)
            leaf = dummy.detach().requires_grad_()
            _SEQ_A2A_DEFERRED.append((dummy, leaf))
            dummy = leaf
        # pyrefly: ignore[missing-attribute]
        ret = self.wait_function.apply(pg, self, dummy)
        if isinstance(ret, torch.Tensor) and ret.device.type == "cuda":
            ret.record_stream(torch.get_device_module(ret.device).current_stream())
        self.req = None
        self.tensor = None
        # pyrefly: ignore [bad-return]
        return ret


def _opt_overlap_configured() -> bool:
    toggled = os.environ.get("TORCHREC_AB_TOGGLE_FLAGS", "").split(",")
    return SEQ_A2A_OPT_OVERLAP_ENV in os.environ or any(
        flag.split("=")[0].strip() == SEQ_A2A_OPT_OVERLAP_ENV for flag in toggled
    )


def init_seq_a2a_backward_pg(pg: dist.ProcessGroup) -> None:
    """
    Creates the copy of ``pg`` that deferred sequence all-to-all backwards
    (``set_seq_a2a_backward_deferral``) run on, so that other collectives on
    ``pg`` do not queue behind them. Does nothing if the copy exists or unless
    TORCHREC_SEQ_A2A_OPT_OVERLAP is set (to any value) or named in
    TORCHREC_AB_TOGGLE_FLAGS. Collective over the default group: every rank calls
    it in the same order.
    """
    if pg in _SEQ_A2A_BWD_PGS or not _opt_overlap_configured():
        return
    if pg.size() != dist.get_world_size():
        logger.warning(
            f"{SEQ_A2A_OPT_OVERLAP_ENV}: process group {pg_name(pg)} does not span "
            "the default group; its backward all-to-alls stay on it"
        )
        _SEQ_A2A_BWD_PGS[pg] = pg
        return
    _SEQ_A2A_BWD_PGS[pg] = cast(
        dist.ProcessGroup,
        dist.new_group(
            ranks=dist.get_process_group_ranks(pg),
            backend=dist.get_backend(pg),
            group_desc="seq_a2a_bwd",
        ),
    )
    logger.info(
        f"{SEQ_A2A_OPT_OVERLAP_ENV}: deferred sequence all-to-all backwards of "
        f"{pg_name(pg)} run on {pg_name(_SEQ_A2A_BWD_PGS[pg])}"
    )


def reset_deferred_seq_a2a_backward() -> int:
    """
    Clears any deferred sequence all-to-all backward state left behind by an
    aborted, skipped, or eval-with-grad step so retained autograd graphs are
    released immediately and subsequent steps can re-enable deferral cleanly.
    Returns the number of dropped deferred entries.
    """
    global _SEQ_A2A_DEFER
    dropped = len(_SEQ_A2A_DEFERRED)
    _SEQ_A2A_DEFER = False
    _SEQ_A2A_DEFERRED.clear()
    _seq_bwd_launches.clear()
    return dropped


def set_seq_a2a_backward_deferral(enabled: bool) -> None:
    """
    With ``enabled``, the sequence all-to-all waits that follow, while grad is
    enabled and until ``run_deferred_seq_a2a_backward``, cut the autograd graph
    above the all-to-all: ``backward()`` stops after launching the backward
    all-to-all (on the ``init_seq_a2a_backward_pg`` copy of its process group if
    there is one), and ``run_deferred_seq_a2a_backward`` runs the rest. Call it
    before the forward of every training step; enabling while the previous step
    left a deferred backward unrun raises RuntimeError (call
    ``reset_deferred_seq_a2a_backward`` or disable deferral to recover).
    """
    global _SEQ_A2A_DEFER
    if not enabled:
        reset_deferred_seq_a2a_backward()
        return
    if _SEQ_A2A_DEFERRED:
        raise RuntimeError(
            f"{SEQ_A2A_OPT_OVERLAP_ENV}: {len(_SEQ_A2A_DEFERRED)} sequence all-to-all "
            "backward(s) deferred by the previous step never ran"
        )
    _SEQ_A2A_DEFER = True


@contextlib.contextmanager
def deferred_seq_a2a_backward(enabled: bool = True) -> Iterator[None]:
    """
    Context manager that enables sequence all-to-all backward deferral for a
    step and guarantees cleanup via ``reset_deferred_seq_a2a_backward`` if an
    exception (e.g. OOM) aborts the step before ``run_deferred_seq_a2a_backward``.
    """
    set_seq_a2a_backward_deferral(enabled)
    try:
        yield
    except BaseException:
        reset_deferred_seq_a2a_backward()
        raise
    finally:
        if _SEQ_A2A_DEFER and not _SEQ_A2A_DEFERRED:
            reset_deferred_seq_a2a_backward()


def _seq_bwd_launch_last() -> bool:
    """TORCHREC_SEQ_BWD_LAUNCH_LAST=1 while the seq all-to-all backward is
    deferred (TORCHREC_SEQ_A2A_OPT_OVERLAP): its launch moves to the end of the
    backward, after every other collective of the backward is enqueued, so
    that the work which does not need it (the pooled and data-parallel
    embedding backward, their collectives and the dense optimizer step) is
    not queued behind it."""
    return _SEQ_A2A_DEFER and os.environ.get("TORCHREC_SEQ_BWD_LAUNCH_LAST", "0") == "1"


_seq_bwd_launches: List[Callable[[], None]] = []


def _queue_seq_bwd_launch(launch: Callable[[], None]) -> None:
    if not _seq_bwd_launches:
        torch.autograd.Variable._execution_engine.queue_callback(_run_seq_bwd_launches)
    _seq_bwd_launches.append(launch)


def _run_seq_bwd_launches() -> None:
    launches = list(_seq_bwd_launches)
    _seq_bwd_launches.clear()
    for launch in launches:
        launch()


def run_deferred_seq_a2a_backward() -> None:
    """
    Runs the backward that ``set_seq_a2a_backward_deferral`` deferred: waits for
    each backward all-to-all and backpropagates into the embedding lookups that
    fed it. Ends the deferral.
    """
    global _SEQ_A2A_DEFER
    _SEQ_A2A_DEFER = False
    _run_seq_bwd_launches()
    deferred = list(_SEQ_A2A_DEFERRED)
    _SEQ_A2A_DEFERRED.clear()
    pairs = [(dummy, leaf.grad) for dummy, leaf in deferred if leaf.grad is not None]
    if pairs:
        torch.autograd.backward([d for d, _ in pairs], [g for _, g in pairs])


@dataclass
class All2AllPooledInfo:
    """
    The data class that collects the attributes when calling the `alltoall_pooled`
    operation.

    Attributes:
        batch_size_per_rank (List[int]): batch size in each rank
        dim_sum_per_rank (List[int]): number of features (sum of dimensions) of the
            embedding in each rank.
        dim_sum_per_rank_tensor (Optional[Tensor]): the tensor version of
            `dim_sum_per_rank`, this is only used by the fast kernel of
            `_recat_pooled_embedding_grad_out`.
        cumsum_dim_sum_per_rank_tensor (Optional[Tensor]): cumulative sum of
            `dim_sum_per_rank`, this is only used by the fast kernel of
            `_recat_pooled_embedding_grad_out`.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.
        recat_dim_sum_per_rank_tensor (Optional[Tensor]): int64 device tensor of
            `dim_sum_per_rank`, consumed by the fbgemm recat kernel in
            `_recat_pooled_embedding_grad_out`.
        recat_cumsum_dim_sum_per_rank_tensor (Optional[Tensor]): int64 device tensor
            holding the *exclusive* cumulative sum of `dim_sum_per_rank`
            (`[0, d0, d0 + d1, ...]`), i.e. each rank's starting column. Note this
            differs from `cumsum_dim_sum_per_rank_tensor`, which is inclusive.
        column_permute (Optional[nn.Module]): `PermutePooledEmbeddingsSplit` the
            wait applies to the output, fused into the decode by a forward codec
            with `decode_pooled`.
        column_map (Optional[Tensor]): `_column_permute_map(column_permute, ...)`.
    """

    batch_size_per_rank: List[int]
    dim_sum_per_rank: List[int]
    dim_sum_per_rank_tensor: Optional[Tensor]
    cumsum_dim_sum_per_rank_tensor: Optional[Tensor]
    codecs: Optional[QuantizedCommCodecs] = None
    recat_dim_sum_per_rank_tensor: Optional[Tensor] = None
    recat_cumsum_dim_sum_per_rank_tensor: Optional[Tensor] = None
    column_permute: Optional[nn.Module] = None
    column_map: Optional[Tensor] = None


@dataclass
class VariableBatchAll2AllPooledInfo:
    """
    The data class that collects the attributes when calling the
    `variable_batch_alltoall_pooled` operation.

    Attributes:
        batch_size_per_rank_per_feature (List[List[int]]): batch size per rank per
            feature.
        batch_size_per_feature_pre_a2a (List[int]): local batch size before scattering.
        emb_dim_per_rank_per_feature (List[List[int]]): embedding dimension per rank
            per feature
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.
        input_splits (Optional[List[int]]): input splits of tensor all to all.
        output_splits (Optional[List[int]]): output splits of tensor all to all.
    """

    batch_size_per_rank_per_feature: List[List[int]]
    batch_size_per_feature_pre_a2a: List[int]
    emb_dim_per_rank_per_feature: List[List[int]]
    codecs: Optional[QuantizedCommCodecs] = None
    input_splits: Optional[List[int]] = None
    output_splits: Optional[List[int]] = None


@dataclass
class All2AllSequenceInfo:
    """
    The data class that collects the attributes when calling the `alltoall_sequence`
    operation.

    Attributes:
        embedding_dim (int): embedding dimension.
        lengths_after_sparse_data_all2all (Tensor): lengths of sparse features after
            AlltoAll.
        forward_recat_tensor (Optional[Tensor]): recat tensor for forward.
        backward_recat_tensor (Tensor): recat tensor for backward.
        input_splits (List[int]): input splits.
        output_splits (List[int]): output splits.
        variable_batch_size (bool): whether variable batch size is enabled.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.
        permuted_lengths_after_sparse_data_all2all (Optional[Tensor]): lengths of sparse
            features before AlltoAll.
        decode_row_permute (Optional[Tensor]): rows of the received embeddings to
            select before decoding; set by `fold_row_permute_into_seq_decode`.
        precomputed_send (Optional[SeqA2APrecomputedSend]): forward permute and
            encode already run by `precompute_seq_a2a_send`.
    """

    embedding_dim: int
    lengths_after_sparse_data_all2all: Tensor
    forward_recat_tensor: Optional[Tensor]
    backward_recat_tensor: Tensor
    input_splits: List[int]
    output_splits: List[int]
    variable_batch_size: bool = False
    codecs: Optional[QuantizedCommCodecs] = None
    permuted_lengths_after_sparse_data_all2all: Optional[Tensor] = None
    decode_row_permute: Optional[Tensor] = None
    precomputed_send: Optional["SeqA2APrecomputedSend"] = None


@dataclass
class All2AllVInfo:
    """
    The data class that collects the attributes when calling the `alltoallv` operation.

    Attributes:
        dim_sum_per_rank (List[int]): number of features (sum of dimensions) of the
            embedding in each rank.
        B_global (int): global batch size for each rank.
        B_local (int): local batch size before scattering.
        B_local_list: (List[int]): local batch sizes for each embedding table locally
            (in my current rank).
        D_local_list (List[int]): embedding dimension of each embedding table locally
            (in my current rank).
        input_split_sizes (List[int]): The input split sizes for each rank, this
            remembers how to split the input when doing the `all_to_all_single` operation.
        output_split_sizes (List[int]): The output split sizes for each rank, this
            remembers how to fill the output when doing the `all_to_all_single` operation.
    """

    dims_sum_per_rank: List[int]
    B_global: int
    B_local: int
    B_local_list: List[int]
    D_local_list: List[int]
    input_split_sizes: List[int] = field(default_factory=list)
    output_split_sizes: List[int] = field(default_factory=list)
    codecs: Optional[QuantizedCommCodecs] = None


@dataclass
class ReduceScatterInfo:
    """
    The data class that collects the attributes when calling the `reduce_scatter_pooled`
    operation.

    Attributes:
        input_sizes (List[torch.Size]): the sizes of the input tensors. This remembers the
            sizes of the input tensors when running the backward pass and producing the
            gradient.
    """

    input_sizes: List[torch.Size]
    codecs: Optional[QuantizedCommCodecs] = None


@dataclass
class ReduceScatterBaseInfo:
    """
    The data class that collects the attributes when calling the
    `reduce_scatter_base_pooled` operation.

    Attributes:
        input_sizes (torch.Size): the sizes of the input flatten tensor.
    """

    input_sizes: torch.Size
    codecs: Optional[QuantizedCommCodecs] = None


@dataclass
class AllGatherBaseInfo:
    """
    The data class that collects the attributes when calling the
    `all_gatther_base_pooled` operation.

    Attributes:
        input_size (int): the size of the input tensor.
    """

    input_size: torch.Size
    codecs: Optional[QuantizedCommCodecs] = None


@dataclass
class ReduceScatterVInfo:
    """
    The data class that collects the attributes when calling the `reduce_scatter_v_pooled`
    operation.

    Attributes:
        input_sizes (List[List[int]]): the sizes of the input tensors. This saves the
            sizes of the input tensors when running the backward pass and producing the
            gradient.
        input_splits (List[int]): the splits of the input tensors along dim 0.
        equal_splits (bool): ...
        total_input_size: (List[int]): total input size.
        codecs (Optional[QuantizedCommCodecs]): ...
    """

    input_sizes: List[List[int]]
    input_splits: List[int]
    equal_splits: bool
    total_input_size: List[int]
    codecs: Optional[QuantizedCommCodecs]


@dataclass
class All2AllDenseInfo:
    """
    The data class that collects the attributes when calling the `alltoall_dense`
    operation.
    """

    output_splits: List[int]
    batch_size: int
    input_shape: List[int]
    input_splits: List[int]


def _get_split_lengths_by_len(
    world_size: int, my_rank: int, n: int
) -> Tuple[int, List[int]]:
    k = n // world_size
    m = n % world_size
    splits = []
    if m == 0:
        for _ in range(world_size):
            splits.append(k)

        my_len = k
    else:
        for i in range(world_size):
            splits.append((k + 1) if i < m else k)
        my_len = splits[my_rank]
    return (my_len, splits)


class All2AllSingle(Comm):
    """
    Interface for all-to-all single tensor communication.
    This primitive performs an all-to-all scatter/gather operation where each
    rank sends and receives data from all other ranks in a single operation.
    """

    @abstractmethod
    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes: Optional[list[int]] = None,
        input_split_sizes: Optional[list[int]] = None,
        group: Optional[dist.ProcessGroup] = None,
        async_op: bool = False,
    ) -> Optional[dist.Work]:
        """
        Execute all-to-all single operation.
        Args:
            output_tensor: Pre-allocated output tensor
            input_tensor: Input tensor to scatter
            output_split_sizes: Sizes for splitting the output (if None, split evenly)
            input_split_sizes: Sizes for splitting the input (if None, split evenly)
            group: Process group (if None, uses default group)
            async_op: Whether to perform asynchronously
        Returns:
            Optional work handle if async_op=True, None otherwise
        """
        ...

    def prepare_input_for_communication(
        self, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Copy an input into storage allocated by this communicator."""
        registered_input = self.allocate(
            input_tensor.shape,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        registered_input.copy_(input_tensor)
        return registered_input


class DefaultAllocMixin:
    """
    Mixin providing default tensor allocation using PyTorch's standard allocator.
    """

    def allocate(
        self,
        size: Sequence[Union[int, torch.SymInt]],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Allocate tensor using torch.empty with standard CUDA caching allocator."""
        return torch.empty(size, dtype=dtype, device=device)

    def prepare_input_for_communication(
        self, input_tensor: torch.Tensor
    ) -> torch.Tensor:
        """Reuse standard-allocator storage after normalizing its layout."""
        return input_tensor.contiguous()


class DefaultAll2AllSingle(DefaultAllocMixin, All2AllSingle):
    """
    Default implementation of all-to-all single using PyTorch's distributed primitives.

    This implementation uses:
    - Standard CUDA caching allocator for memory allocation
    - PyTorch's dist.all_to_all_single for communication
    """

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes: Optional[list[int]] = None,
        input_split_sizes: Optional[list[int]] = None,
        group: Optional[dist.ProcessGroup] = None,
        async_op: bool = False,
    ) -> Optional[dist.Work]:
        """Execute all-to-all using PyTorch's native implementation."""
        return dist.all_to_all_single(
            output_tensor,
            input_tensor,
            output_split_sizes,
            input_split_sizes,
            group=group,
            async_op=async_op,
        )


def alltoall_pooled(
    a2a_pooled_embs_tensor: Tensor,
    batch_size_per_rank: List[int],
    dim_sum_per_rank: List[int],
    dim_sum_per_rank_tensor: Optional[Tensor] = None,
    cumsum_dim_sum_per_rank_tensor: Optional[Tensor] = None,
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
    all_to_all_single_comm: Optional[All2AllSingle] = None,
    recat_dim_sum_per_rank_tensor: Optional[Tensor] = None,
    recat_cumsum_dim_sum_per_rank_tensor: Optional[Tensor] = None,
    column_permute: Optional[nn.Module] = None,
    column_map: Optional[Tensor] = None,
) -> Awaitable[Tensor]:
    """
    Performs AlltoAll operation for a single pooled embedding tensor.

    Each process splits the input pooled embeddings tensor based on the world size,
    and then scatters the split list to all processes in the group. Then concatenates
    the received tensors from all processes in the group and returns a single output tensor.

    Args:
        a2a_pooled_embs_tensor (Tensor): input pooled embeddings. Must be pooled
            together before passing into this function. Its shape is `B x D_local_sum`,
            where `D_local_sum` is the dimension sum of all the local embedding tables.
        batch_size_per_rank (List[int]): batch size in each rank.
        dim_sum_per_rank (List[int]): number of features (sum of dimensions) of the
            embedding in each rank.
        dim_sum_per_rank_tensor (Optional[Tensor]): the tensor version of
            `dim_sum_per_rank`, this is only used by the fast kernel of
            `_recat_pooled_embedding_grad_out`.
        cumsum_dim_sum_per_rank_tensor (Optional[Tensor]): cumulative sum of
            `dim_sum_per_rank`, this is only used by the fast kernel of
            `_recat_pooled_embedding_grad_out`.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.
        recat_dim_sum_per_rank_tensor (Optional[Tensor]): int64 device tensor of
            `dim_sum_per_rank`, consumed by the fbgemm recat kernel in
            `_recat_pooled_embedding_grad_out`.
        recat_cumsum_dim_sum_per_rank_tensor (Optional[Tensor]): int64 device tensor
            holding the *exclusive* cumulative sum of `dim_sum_per_rank`.
        column_permute (Optional[nn.Module]): `PermutePooledEmbeddingsSplit`
            applied to the output (by the wait, which a forward codec with
            `decode_pooled` can fuse into the decode).
        column_map (Optional[Tensor]): `_column_permute_map(column_permute, ...)`,
            required with `column_permute`.

    Returns:
        Awaitable[Tensor]: Async work handle which can be `wait()`-ed later to
            get the resulting tensor.

    Example:
        ```python
        # Using default implementation
        result = alltoall_pooled(embeddings, batch_sizes, dim_sums)
        output = result.wait()
        # Using custom implementation
        custom_comm = MyCustomAll2All()
        result = alltoall_pooled(embeddings, batch_sizes, dim_sums,
                                 all2all_single_comm=custom_comm)
        ```

    .. warning::
        `alltoall_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if (column_permute is None) != (column_map is None):
        raise ValueError("column_permute and column_map go together")

    def permuted(output: Tensor) -> Tensor:
        return output if column_permute is None else column_permute(output)

    if group.size() <= 1:
        return NoWait(permuted(a2a_pooled_embs_tensor))

    a2ai = All2AllPooledInfo(
        batch_size_per_rank=batch_size_per_rank,
        dim_sum_per_rank=dim_sum_per_rank,
        dim_sum_per_rank_tensor=dim_sum_per_rank_tensor,
        cumsum_dim_sum_per_rank_tensor=cumsum_dim_sum_per_rank_tensor,
        codecs=codecs,
        recat_dim_sum_per_rank_tensor=recat_dim_sum_per_rank_tensor,
        recat_cumsum_dim_sum_per_rank_tensor=recat_cumsum_dim_sum_per_rank_tensor,
        column_permute=column_permute,
        column_map=column_map,
    )

    # Keep the experimental dependency out of non-TPU import and execution paths.
    if getattr(torch, "tpu", None) is not None and (
        torch.accelerator.current_accelerator(check_available=True)
        == torch.device("tpu")
    ):
        from torchrec.experimental.torch_tpu.uneven_all_to_all import (
            maybe_all2all_pooled_uneven_tpu,
        )

        def even_all_to_all(input_tensor: Tensor, split_size: int) -> Tensor:
            split_sizes = [split_size] * group.size()
            return AllToAllSingle.apply(
                input_tensor,
                split_sizes,
                split_sizes,
                pg_name(group),
                group.size(),
                get_gradient_division(),
            )

        uneven = maybe_all2all_pooled_uneven_tpu(
            group,
            a2a_pooled_embs_tensor,
            batch_size_per_rank,
            dim_sum_per_rank,
            has_codecs=codecs is not None,
            even_all_to_all=even_all_to_all,
        )
        if uneven is not None:
            return NoWait(permuted(uneven))

    if get_use_sync_collectives():
        return NoWait(
            permuted(all2all_pooled_sync(group, a2ai, a2a_pooled_embs_tensor))
        )

    myreq = Request(group, device=a2a_pooled_embs_tensor.device)
    if all_to_all_single_comm is None:
        all_to_all_single_comm = DefaultAll2AllSingle()
    All2All_Pooled_Req.apply(
        group,
        myreq,
        a2ai,
        a2a_pooled_embs_tensor,
        all_to_all_single_comm,
    )
    return myreq


def pg_name(pg: dist.ProcessGroup) -> str:
    # pyrefly: ignore[implicit-import]
    return dist._functional_collectives._resolve_group_name(pg, "")


@torch.compiler.assume_constant_result
def is_fake_pg(pg: dist.ProcessGroup) -> bool:
    """
    Whether ``pg`` uses the ``fake`` backend on every device. Mixed backends
    such as ``"cpu:fake,cuda:nccl2"`` are not fake.

    Raises ``ValueError`` if ``pg`` is not registered with torch.distributed.
    """
    backend = dist.get_backend(pg)
    return all(entry.rsplit(":", 1)[-1] == "fake" for entry in backend.split(","))


def all2all_pooled_sync(
    pg: dist.ProcessGroup, a2ai: All2AllPooledInfo, input_embeddings: Tensor
) -> Tensor:
    my_rank = pg.rank()

    (B_global, D_local_sum) = input_embeddings.shape

    dim_sum_per_rank = a2ai.dim_sum_per_rank
    batch_size_per_rank = a2ai.batch_size_per_rank
    B_local = batch_size_per_rank[my_rank]

    assert B_global == sum(batch_size_per_rank)

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        qcomm_ctx = codecs.forward.create_context()
        # Compute padding for quantized comm (e.g. FP8 rowwise, MX4) to ensure
        # dim_sum per rank is aligned to the quantization group size.
        # Mirrors the padding logic in All2All_Pooled_Req.forward().
        padded_D_local_sum, padding_size = codecs.forward.padded_size(
            input_embeddings, dim_sum_per_rank, my_rank, qcomm_ctx
        )

        if padding_size == 0:
            sharded_input_embeddings = input_embeddings.view(-1)
        else:
            sharded_input_embeddings = torch.nn.functional.pad(
                input_embeddings, (0, padding_size)
            )
        sharded_input_embeddings = codecs.forward.encode(
            sharded_input_embeddings,
            qcomm_ctx,
        )
        padded_dim_sum_per_rank = (
            qcomm_ctx.padded_dim_sum_per_rank
            if qcomm_ctx is not None and qcomm_ctx.padded_dim_sum_per_rank is not None
            else dim_sum_per_rank
        )
        output_split_sizes = [
            codecs.forward.calc_quantized_size(
                B_local * D_rank_sum,
                qcomm_ctx,
            )
            for D_rank_sum in padded_dim_sum_per_rank
        ]
        input_split_sizes = [
            codecs.forward.calc_quantized_size(
                padded_D_local_sum * B_rank,
                qcomm_ctx,
            )
            for B_rank in batch_size_per_rank
        ]
    else:
        sharded_input_embeddings = input_embeddings.view(-1)
        output_split_sizes = [B_local * D_rank_sum for D_rank_sum in dim_sum_per_rank]
        input_split_sizes = [D_local_sum * B_rank for B_rank in batch_size_per_rank]
        qcomm_ctx = None

    with record_function("## all2all_pooled ##"):
        sharded_output_embeddings = AllToAllSingle.apply(
            sharded_input_embeddings,
            output_split_sizes,
            input_split_sizes,
            pg_name(pg),
            pg.size(),
            get_gradient_division(),
        )

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        sharded_output_embeddings = codecs.forward.decode(
            sharded_output_embeddings,
            qcomm_ctx,
        )

    padded_dim_sum_per_rank = (
        qcomm_ctx.padded_dim_sum_per_rank
        if qcomm_ctx is not None and qcomm_ctx.padded_dim_sum_per_rank is not None
        else dim_sum_per_rank
    )

    if is_torchdynamo_compiling():
        # Default implementation fails on backward with unbacked symints in full Ads model compilation.
        # This is workaround to do desired split-cat under tracing in custom_op.
        # TODO: Remove when pt2 symbolic shapes default split - cat can be compiled forward and backward with unbacked symints
        if qcomm_ctx is not None and qcomm_ctx.padded_dim_sum_per_rank is not None:
            # When FP8 rowwise padding is applied, the output tensor contains
            # padded data. Remove padding per-rank before the split-cat op.
            outputs_by_rank = sharded_output_embeddings.split(
                [B_local * D_rank_sum for D_rank_sum in padded_dim_sum_per_rank]
            )
            sharded_output_embeddings = torch.cat(
                [
                    output.view(B_local, -1)[:, :dim_sum].reshape(-1)
                    for output, dim_sum in zip(outputs_by_rank, dim_sum_per_rank)
                ]
            )
        return torch.ops.torchrec._split_1d_cat_2d(
            sharded_output_embeddings, B_local, dim_sum_per_rank
        )

    outputs_by_rank = sharded_output_embeddings.split(
        [B_local * D_rank_sum for D_rank_sum in padded_dim_sum_per_rank]
    )
    if qcomm_ctx is not None and qcomm_ctx.padded_dim_sum_per_rank is not None:
        # Remove padding added for quantization alignment.
        # Mirrors the unpadding logic in All2All_Pooled_Wait.forward().
        outputs_by_rank = [
            output.view(B_local, -1)[:, :dim_sum]
            for output, dim_sum in zip(outputs_by_rank, dim_sum_per_rank)
        ]
    return torch.cat(
        [
            output.view(B_local, dim)
            for output, dim in zip(outputs_by_rank, dim_sum_per_rank)
        ],
        dim=1,
    )


def variable_batch_alltoall_pooled(
    a2a_pooled_embs_tensor: Tensor,
    batch_size_per_rank_per_feature: List[List[int]],
    batch_size_per_feature_pre_a2a: List[int],
    emb_dim_per_rank_per_feature: List[List[int]],
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
    all_to_all_single_comm: Optional[All2AllSingle] = None,
) -> Awaitable[Tensor]:

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if dist.get_world_size(group) <= 1:
        return NoWait(a2a_pooled_embs_tensor)

    a2ai = VariableBatchAll2AllPooledInfo(
        batch_size_per_rank_per_feature=batch_size_per_rank_per_feature,
        batch_size_per_feature_pre_a2a=batch_size_per_feature_pre_a2a,
        emb_dim_per_rank_per_feature=emb_dim_per_rank_per_feature,
        codecs=codecs,
    )

    if get_use_sync_collectives():
        return NoWait(
            variable_batch_all2all_pooled_sync(group, a2ai, a2a_pooled_embs_tensor)
        )

    myreq = Request(group, device=a2a_pooled_embs_tensor.device)
    if all_to_all_single_comm is None:
        all_to_all_single_comm = DefaultAll2AllSingle()
    Variable_Batch_All2All_Pooled_Req.apply(
        group, myreq, a2ai, a2a_pooled_embs_tensor, all_to_all_single_comm
    )
    return myreq


def variable_batch_all2all_pooled_sync(
    pg: dist.ProcessGroup,
    a2ai: VariableBatchAll2AllPooledInfo,
    input_embeddings: Tensor,
) -> Tensor:
    my_rank = pg.rank()

    # get input splits
    world_size = dist.get_world_size(pg)
    input_split_sizes = [0 for _ in range(world_size)]
    if a2ai.batch_size_per_rank_per_feature:
        for i in range(world_size):
            curr_size = 0
            for batch_size, emb_dim in zip(
                a2ai.batch_size_per_rank_per_feature[i],
                a2ai.emb_dim_per_rank_per_feature[my_rank],
            ):
                curr_size += batch_size * emb_dim
            input_split_sizes[i] = curr_size
    a2ai.input_splits = input_split_sizes

    # get output splits
    output_split_sizes = [0 for _ in range(world_size)]
    ind = 0
    for i in range(world_size):
        curr_size = 0
        for emb_dim in a2ai.emb_dim_per_rank_per_feature[i]:
            curr_size += a2ai.batch_size_per_feature_pre_a2a[ind] * emb_dim
            ind += 1
        output_split_sizes[i] = curr_size
    a2ai.output_splits = output_split_sizes

    sharded_input_embeddings = input_embeddings.view(-1)
    qcomm_ctx = None
    padded_output_split_sizes = None

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        qcomm_ctx = codecs.forward.create_context()
        alignment = _qcomm_split_alignment(codecs.forward, qcomm_ctx, allow_mx4=False)
        padded_input_split_sizes = _qcomm_padded_splits(input_split_sizes, alignment)
        if padded_input_split_sizes is not None:
            sharded_input_embeddings = _pad_splits(
                sharded_input_embeddings, input_split_sizes, padded_input_split_sizes
            )
            input_split_sizes = padded_input_split_sizes
        padded_output_split_sizes = _qcomm_padded_splits(output_split_sizes, alignment)
        if padded_output_split_sizes is not None:
            output_split_sizes = padded_output_split_sizes

        sharded_input_embeddings = codecs.forward.encode(
            sharded_input_embeddings,
            qcomm_ctx,
        )
        output_split_sizes = [
            codecs.forward.calc_quantized_size(
                split,
                qcomm_ctx,
            )
            for split in output_split_sizes
        ]
        input_split_sizes = [
            codecs.forward.calc_quantized_size(
                split,
                qcomm_ctx,
            )
            for split in input_split_sizes
        ]

    with record_function("## variable_batch_all2all_pooled ##"):
        if is_fake_pg(pg):
            sharded_output_embeddings = torch.empty(
                sum(output_split_sizes),
                device=sharded_input_embeddings.device,
                dtype=sharded_input_embeddings.dtype,
            )
            s0 = sharded_output_embeddings.size(0)
            # Bad assumption that our rank GE than other
            torch._check(s0 <= sharded_input_embeddings.size(0))
            sharded_output_embeddings.copy_(sharded_input_embeddings[:s0])
        else:
            sharded_output_embeddings = AllToAllSingle.apply(
                sharded_input_embeddings,
                output_split_sizes,
                input_split_sizes,
                pg_name(pg),
                pg.size(),
                get_gradient_division(),
            )

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        sharded_output_embeddings = codecs.forward.decode(
            sharded_output_embeddings,
            qcomm_ctx,
        )
        if padded_output_split_sizes is not None:
            sharded_output_embeddings = _strip_splits(
                sharded_output_embeddings,
                padded_output_split_sizes,
                none_throws(a2ai.output_splits),
            )
    return sharded_output_embeddings


def alltoall_sequence(
    # (T, B, L_i * D) flattened
    a2a_sequence_embs_tensor: Tensor,
    forward_recat_tensor: Tensor,
    backward_recat_tensor: Tensor,
    lengths_after_sparse_data_all2all: Tensor,
    input_splits: List[int],
    output_splits: List[int],
    variable_batch_size: bool = False,
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
    precomputed_send: Optional["SeqA2APrecomputedSend"] = None,
) -> Awaitable[Tensor]:
    """
    Performs AlltoAll operation for sequence embeddings. Each process splits the input
    tensor based on the world size, and then scatters the split list to all processes in
    the group. Then concatenates the received tensors from all processes in the group
    and returns a single output tensor.

    NOTE:
        AlltoAll operator for Sequence embedding tensors.
        Does not support mixed dimensions.

    Args:
        a2a_sequence_embs_tensor (Tensor): input embeddings.
        forward_recat_tensor (Tensor): recat tensor for forward.
        backward_recat_tensor (Tensor): recat tensor for backward.
        lengths_after_sparse_data_all2all (Tensor): lengths of sparse features after
            AlltoAll.
        input_splits (List[int]): input splits.
        output_splits (List[int]): output splits.
        variable_batch_size (bool): whether variable batch size is enabled.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.
        precomputed_send (Optional[SeqA2APrecomputedSend]): forward permute and
            encode of ``a2a_sequence_embs_tensor`` already run by
            `precompute_seq_a2a_send`; the caller must have checked it matches.

    Returns:
        Awaitable[List[Tensor]]: async work handle (`Awaitable`), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `alltoall_sequence` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if dist.get_world_size(group) <= 1:
        return NoWait(a2a_sequence_embs_tensor)

    a2ai = All2AllSequenceInfo(
        embedding_dim=a2a_sequence_embs_tensor.shape[1],
        lengths_after_sparse_data_all2all=lengths_after_sparse_data_all2all,
        forward_recat_tensor=forward_recat_tensor,
        backward_recat_tensor=backward_recat_tensor,
        input_splits=input_splits,
        output_splits=output_splits,
        variable_batch_size=variable_batch_size,
        codecs=codecs,
        precomputed_send=precomputed_send,
    )
    # sequence of embeddings, bags are definitely non-uniform

    if get_use_sync_collectives():
        return NoWait(all2all_sequence_sync(group, a2ai, a2a_sequence_embs_tensor))

    myreq = Request(group, device=a2a_sequence_embs_tensor.device)
    All2All_Seq_Req.apply(group, myreq, a2ai, a2a_sequence_embs_tensor)
    return myreq


def all2all_sequence_sync(
    pg: dist.ProcessGroup,
    a2ai: All2AllSequenceInfo,
    sharded_input_embeddings: Tensor,
) -> Tensor:
    world_size = pg.size()
    D = a2ai.embedding_dim
    forward_recat_tensor = a2ai.forward_recat_tensor
    variable_batch_size = a2ai.variable_batch_size
    lengths_after_sparse_data_all2all = a2ai.lengths_after_sparse_data_all2all * D
    input_splits = [i * D for i in a2ai.output_splits]
    output_splits = [i * D for i in a2ai.input_splits]

    a2ai.input_splits = input_splits
    a2ai.output_splits = output_splits

    local_T = lengths_after_sparse_data_all2all.shape[0]
    if local_T > 0:
        with record_function("## all2all_sequence_permute ##"):
            if not variable_batch_size:
                (
                    permuted_lengths_after_sparse_data_all2all,
                    sharded_input_embeddings,
                    _,
                ) = _permute_2D_sparse_data(
                    forward_recat_tensor,
                    lengths_after_sparse_data_all2all.view(local_T * world_size, -1),
                    sharded_input_embeddings.view(-1),
                    None,
                    sharded_input_embeddings.numel(),
                )
            else:
                (
                    permuted_lengths_after_sparse_data_all2all,
                    sharded_input_embeddings,
                    _,
                ) = torch.ops.fbgemm.permute_1D_sparse_data(
                    forward_recat_tensor,
                    lengths_after_sparse_data_all2all.view(-1),
                    sharded_input_embeddings.view(-1),
                    None,
                    sharded_input_embeddings.numel(),
                )
    else:
        # Variable is not used in sync mode, left for conformity with async path
        permuted_lengths_after_sparse_data_all2all = None  # noqa: F841

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        qcomm_ctx = codecs.forward.create_context()
        sharded_input_embeddings = a2ai.codecs.forward.encode(
            sharded_input_embeddings, qcomm_ctx
        )
        output_splits = [
            a2ai.codecs.forward.calc_quantized_size(x, qcomm_ctx) for x in output_splits
        ]
        input_splits = [
            a2ai.codecs.forward.calc_quantized_size(x, qcomm_ctx) for x in input_splits
        ]
    else:
        qcomm_ctx = None

    with record_function("## all2all_sequence ##"):
        sharded_output_embeddings = AllToAllSingle.apply(
            sharded_input_embeddings,
            output_splits,
            input_splits,
            pg_name(pg),
            pg.size(),
            get_gradient_division(),
        )

    if a2ai.codecs is not None:
        codecs = none_throws(a2ai.codecs)
        sharded_output_embeddings = codecs.forward.decode(
            sharded_output_embeddings, qcomm_ctx
        )
    return sharded_output_embeddings.view(-1, D)


def reduce_scatter_pooled(
    inputs: List[Tensor],
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
) -> Awaitable[Tensor]:
    """
    Performs reduce-scatter operation for a pooled embeddings tensor split into world
    size number of chunks. The result of the reduce operation gets scattered to all
    processes in the group.

    Args:
        inputs (List[Tensor]): list of tensors to scatter, one per rank.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Returns:
        Awaitable[Tensor]: async work handle (Awaitable), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `reduce_scatter_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if group.size() <= 1:
        return NoWait(inputs[group.rank()])

    rsi = ReduceScatterInfo(
        input_sizes=[tensor.size() for tensor in inputs], codecs=codecs
    )

    if get_use_sync_collectives():
        return NoWait(reduce_scatter_sync(group, rsi, *inputs))

    myreq = Request(group, device=inputs[0].device)
    ReduceScatter_Req.apply(group, myreq, rsi, *inputs)
    return myreq


def reduce_scatter_sync(
    pg: dist.ProcessGroup,
    rsi: ReduceScatterInfo,
    *inputs: Any,
) -> Tensor:
    if rsi.codecs is not None:
        # pyrefly: ignore[bad-assignment]
        inputs = [rsi.codecs.forward.encode(input) for input in inputs]

    with record_function("## reduce_scatter ##"):
        output = torch.ops.torchrec.reduce_scatter_tensor(
            torch.cat(inputs),
            reduceOp="sum",
            group_size=pg.size(),
            group_name=pg_name(pg),
            gradient_division=get_gradient_division(),
        )
    if rsi.codecs is not None:
        output = rsi.codecs.forward.decode(output)
    return output


def reduce_scatter_base_pooled(
    input: Tensor,
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
) -> Awaitable[Tensor]:
    """
    Reduces then scatters a flattened pooled embeddings tensor to all processes in a
    group.
    Input tensor is of size `output_tensor_size * world_size`.

    Args:
        input (Tensor): flattened tensor to scatter.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Returns:
        Awaitable[Tensor]: async work handle (Awaitable), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `reduce_scatter_base_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if dist.get_world_size(group) <= 1:
        return NoWait(input)

    rsi = ReduceScatterBaseInfo(input_sizes=input.size(), codecs=codecs)

    if get_use_sync_collectives():
        return NoWait(reduce_scatter_base_sync(group, rsi, input))

    myreq = Request(group, device=input.device)
    ReduceScatterBase_Req.apply(group, myreq, rsi, input)
    return myreq


def reduce_scatter_base_sync(
    pg: dist.ProcessGroup,
    rsi: ReduceScatterBaseInfo,
    inputs: Tensor,
) -> Tensor:
    my_size = pg.size()
    assert inputs.size(0) % my_size == 0
    if rsi.codecs is not None:
        inputs = rsi.codecs.forward.encode(inputs)

    with record_function("## reduce_scatter_base ##"):
        output = torch.ops.torchrec.reduce_scatter_tensor(
            inputs,
            reduceOp="sum",
            group_size=pg.size(),
            group_name=pg_name(pg),
            gradient_division=get_gradient_division(),
        )
    if rsi.codecs is not None:
        output = rsi.codecs.forward.decode(output)
    return output


def all_gather_base_pooled(
    input: Tensor,
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
) -> Awaitable[Tensor]:
    """
    All-gathers tensors from all processes in a group to form a flattened pooled
    embeddings tensor.
    Input tensor is of size `output_tensor_size / world_size`.

    Args:
        input (Tensor): tensor to gather.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.

    Returns:
        Awaitable[Tensor]: async work handle (Awaitable), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `all_gather_base_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    agi = AllGatherBaseInfo(input_size=input.size(), codecs=codecs)
    if dist.get_world_size(group) <= 1:
        return NoWait(input)

    if get_use_sync_collectives():
        return NoWait(all_gather_base_sync(group, agi, input))

    myreq = Request(group, device=input.device)
    AllGatherBase_Req.apply(group, myreq, agi, input)
    return myreq


def all_gather_base_sync(
    pg: dist.ProcessGroup,
    agi: AllGatherBaseInfo,
    input: Tensor,
) -> Tensor:
    if agi.codecs is not None:
        input = agi.codecs.forward.encode(input)

    with record_function("## all_gather_base ##"):
        outputs = torch.ops.torchrec.all_gather_into_tensor(
            input,
            gather_dim=0,
            group_name=pg_name(pg),
            group_size=pg.size(),
            gradient_division=get_gradient_division(),
        )
    if agi.codecs is not None:
        outputs = agi.codecs.forward.decode(outputs)
    return outputs


def reduce_scatter_v_pooled(
    input: Tensor,
    input_splits: List[int],
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
) -> Awaitable[Tensor]:
    """
    Performs reduce-scatter-v operation for a pooled embeddings tensor split unevenly
    into world size number of chunks. The result of the reduce operation gets scattered
    to all processes in the group according to `input_splits`.

    Args:
        input (Tensor): tensor to scatter.
        input_splits (List[int]): input splits.
        group (Optional[dist.ProcessGroup]): the process group to work on. If None, the
            default process group will be used.

    Returns:
        Awaitable[Tensor]: async work handle (Awaitable), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `reduce_scatter_v_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    if dist.get_world_size(group) <= 1:
        return NoWait(input)

    input_size = list(input.size())
    input_sizes = [
        [ip_split if d == 0 else input_size[d] for d in range(len(input_size))]
        for ip_split in input_splits
    ]

    equal_splits = False
    if not is_torchdynamo_compiling():
        # We can not check during tracing equality of splits -> fallback on general
        equal_splits = all(ip_split == input_splits[0] for ip_split in input_splits)

    rsvi = ReduceScatterVInfo(
        input_sizes=input_sizes,
        input_splits=input_splits,
        equal_splits=equal_splits,
        total_input_size=input_size,
        codecs=codecs,
    )

    if get_use_sync_collectives():
        return NoWait(reduce_scatter_v_sync(group, rsvi, input))

    myreq = Request(group, device=input.device)
    ReduceScatterV_Req.apply(group, myreq, rsvi, input)
    return myreq


def reduce_scatter_v_sync(
    pg: dist.ProcessGroup,
    rsi: ReduceScatterVInfo,
    input: Tensor,
) -> Tensor:
    world_size = pg.size()
    rank = pg.rank()

    if rsi.codecs is not None:
        input = rsi.codecs.forward.encode(input)

    if rsi.equal_splits:
        with record_function("## reduce_scatter_v ##"):
            output = torch.ops.torchrec.reduce_scatter_tensor(
                input,
                reduceOp="sum",
                group_size=pg.size(),
                group_name=pg_name(pg),
                gradient_division=get_gradient_division(),
            )
    else:
        with record_function("## reduce_scatter_v (AllToAllSingle) ##"):
            input_splits = rsi.input_splits
            output_splits = [rsi.input_splits[rank]] * world_size
            # TODO(ivankobzarev): Replace with _functional_collectives.reduce_scatter_v when it is added
            a2a_output = AllToAllSingle.apply(
                input,
                output_splits,
                input_splits,
                pg_name(pg),
                pg.size(),
                get_gradient_division(),
            )
            output = torch.sum(
                torch.stack(torch.split(a2a_output, output_splits)), dim=0
            )

    if rsi.codecs is not None:
        output = rsi.codecs.forward.decode(output)

    return output


def reduce_scatter_v_per_feature_pooled(
    input: Tensor,
    batch_size_per_rank_per_feature: List[List[int]],
    embedding_dims: List[int],
    group: Optional[dist.ProcessGroup] = None,
    codecs: Optional[QuantizedCommCodecs] = None,
) -> Awaitable[Tensor]:
    """
    Performs reduce-scatter-v operation for a 1-d pooled embeddings tensor of variable
    batch size per feature split unevenly into world size number of chunks. The result
    of the reduce operation gets scattered to all processes in the group.

    Args:
        input (Tensor): tensors to scatter, one per rank.
        batch_size_per_rank_per_feature (List[List[int]]): batch size per rank per
            feature used to determine input splits.
        embedding_dims (List[int]): embedding dimensions per feature used to determine
            input splits.
        group (Optional[dist.ProcessGroup]): The process group to work on. If None, the
            default process group will be used.
        codecs (Optional[QuantizedCommCodecs]): quantized communication codecs.

    Returns:
        Awaitable[Tensor]: async work handle (Awaitable), which can be `wait()` later to get the resulting tensor.

    .. warning::
        `reduce_scatter_v_per_feature_pooled` is experimental and subject to change.
    """

    if group is None:
        group = dist.distributed_c10d._get_default_group()

    world_size = group.size()
    if world_size <= 1:
        return NoWait(input)

    input_splits = [0 for _ in range(world_size)]
    if batch_size_per_rank_per_feature:
        for rank in range(world_size):
            rank_splits = 0
            for batch_size, emb_dim in zip(
                batch_size_per_rank_per_feature[rank], embedding_dims
            ):
                rank_splits += batch_size * emb_dim
            input_splits[rank] = rank_splits
    input_sizes = [[s] for s in input_splits]

    rsvi = ReduceScatterVInfo(
        input_sizes=input_sizes,
        input_splits=input_splits,
        equal_splits=False,
        total_input_size=list(input.size()),
        codecs=codecs,
    )

    if get_use_sync_collectives():
        return NoWait(reduce_scatter_v_sync(group, rsvi, input))

    myreq = Request(group, device=input.device)
    ReduceScatterV_Req.apply(group, myreq, rsvi, input)
    return myreq


# The fbgemm kernels only have float and half dispatch arms.
_FBGEMM_RECAT_DTYPES: Tuple[torch.dtype, ...] = (torch.float32, torch.float16)


# TODO: improve performance of _recat_pooled_embedding_grad_out, see T87591139
def _recat_pooled_embedding_grad_out(
    grad_output: Tensor,
    num_features_per_rank: List[int],
    dim_sum_per_rank_tensor: Optional[Tensor] = None,
    cumsum_dim_sum_per_rank_tensor: Optional[Tensor] = None,
) -> Tensor:
    """
    Regroups a ``[B_local, sum(num_features_per_rank)]`` gradient, whose columns are
    ordered by rank, into the flat rank-major send buffer the backward all-to-all
    expects: ``[rank0 block][rank1 block]...``, each block ``[B_local, D_rank]``
    flattened row-major.

    ``dim_sum_per_rank_tensor`` and ``cumsum_dim_sum_per_rank_tensor`` select the
    single-kernel fbgemm path; both must be int64 and the cumsum must be
    *exclusive* (``[0, d0, d0 + d1, ...]``), which is what the kernel indexes as
    each rank's starting column. Passing an inclusive cumsum silently shifts every
    rank's stripe by one slot.
    """
    if USE_FBGEMM_RECAT and grad_output.dtype in _FBGEMM_RECAT_DTYPES:
        if (
            grad_output.is_cuda
            and dim_sum_per_rank_tensor is not None
            and cumsum_dim_sum_per_rank_tensor is not None
            and dim_sum_per_rank_tensor.dtype == torch.int64
            and cumsum_dim_sum_per_rank_tensor.dtype == torch.int64
        ):
            torch._C._log_api_usage_once(
                "torchrec.distributed.comm_ops.recat_pooled_embedding_grad_out."
                "recat_embedding_grad_output_mixed_D_batch"
            )
            return torch.ops.fbgemm.recat_embedding_grad_output_mixed_D_batch(
                grad_output,
                dim_sum_per_rank_tensor,
                cumsum_dim_sum_per_rank_tensor,
            )
        torch._C._log_api_usage_once(
            "torchrec.distributed.comm_ops.recat_pooled_embedding_grad_out."
            "recat_embedding_grad_output_mixed_D"
        )
        return torch.ops.fbgemm.recat_embedding_grad_output_mixed_D(
            grad_output, num_features_per_rank
        )
    grad_outputs_by_rank = grad_output.split(num_features_per_rank, dim=1)
    return torch.cat(
        [
            grad_output_by_rank.contiguous().view(-1)
            for grad_output_by_rank in grad_outputs_by_rank
        ],
        dim=0,
    )


def _recat_seq_embedding(
    input_embeddings: Tensor,
    split_sizes: List[int],
    T_local: int,
    my_size: int,
    forward: bool,
) -> Tensor:
    seq_embeddings_by_rank = input_embeddings.split(split_sizes)
    if forward:
        return torch.cat(
            [
                seq_embeddings_by_rank[t * my_size + i]
                # .contiguous().view(-1)
                for i in range(my_size)
                for t in range(T_local)
            ],
            dim=0,
        )
    else:
        return torch.cat(
            [
                seq_embeddings_by_rank[i * T_local + t]
                # .contiguous()
                # .view(-1)
                for t in range(T_local)
                for i in range(my_size)
            ],
            dim=0,
        )


def _decode_grad(
    codec: Any, grad_output: Tensor, qcomm_ctx: Any, pg: dist.ProcessGroup
) -> Tuple[Tensor, bool]:
    """
    The decoded gradient of a pooled all-to-all's input, and whether the gradient
    division by the world size is already applied (by the codec's
    `decode_divided`).
    """
    if GRADIENT_DIVISION:
        decode_divided = _pooled_codec_op(codec, "decode_divided")
        if decode_divided is not None:
            grad_input = decode_divided(grad_output, qcomm_ctx, dist.get_world_size(pg))
            if grad_input is not None:
                return grad_input, True
    return codec.decode(grad_output, qcomm_ctx), False


class All2All_Pooled_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        a2ai: All2AllPooledInfo,
        input_embeddings: Tensor,
        all_to_all_single_comm: All2AllSingle,
    ) -> Tensor:
        my_rank = dist.get_rank(pg)
        (B_global, D_local_sum) = input_embeddings.shape

        dim_sum_per_rank = a2ai.dim_sum_per_rank
        batch_size_per_rank = a2ai.batch_size_per_rank
        B_local = batch_size_per_rank[my_rank]

        assert B_global == sum(batch_size_per_rank)

        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            qcomm_ctx = codecs.forward.create_context()
            padded_D_local_sum, padding_size = codecs.forward.padded_size(
                input_embeddings, dim_sum_per_rank, my_rank, qcomm_ctx
            )

            if padding_size == 0:
                sharded_input_embeddings = input_embeddings.view(-1)
            else:
                sharded_input_embeddings = torch.nn.functional.pad(
                    input_embeddings, (0, padding_size)
                )
            sharded_input_embeddings = codecs.forward.encode(
                sharded_input_embeddings,
                qcomm_ctx,
            )
            padded_dim_sum_per_rank = (
                qcomm_ctx.padded_dim_sum_per_rank
                if qcomm_ctx is not None
                and qcomm_ctx.padded_dim_sum_per_rank is not None
                else dim_sum_per_rank
            )
            output_split_sizes = [
                codecs.forward.calc_quantized_size(
                    B_local * D_rank_sum,
                    qcomm_ctx,
                )
                for D_rank_sum in padded_dim_sum_per_rank
            ]
            input_split_sizes = [
                codecs.forward.calc_quantized_size(
                    padded_D_local_sum * B_rank,
                    qcomm_ctx,
                )
                for B_rank in batch_size_per_rank
            ]
        else:
            sharded_input_embeddings = input_embeddings.view(-1)
            output_split_sizes = [
                B_local * D_rank_sum for D_rank_sum in dim_sum_per_rank
            ]
            input_split_sizes = [D_local_sum * B_rank for B_rank in batch_size_per_rank]
            qcomm_ctx = None

        sharded_output_embeddings = all_to_all_single_comm.allocate(
            (sum(output_split_sizes),),
            dtype=sharded_input_embeddings.dtype,
            device=sharded_input_embeddings.device,
        )

        sharded_input_embeddings_registered = (
            all_to_all_single_comm.prepare_input_for_communication(
                sharded_input_embeddings
            )
        )

        with record_function("## All2All_Pooled_fwd ##"):
            req = all_to_all_single_comm(
                output_tensor=sharded_output_embeddings,
                input_tensor=sharded_input_embeddings_registered,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=pg,
                async_op=True,
            )

        myreq.req = req
        myreq.tensor = sharded_output_embeddings
        myreq.qcomm_ctx = qcomm_ctx
        myreq.a2ai = a2ai
        myreq.wait_function = All2All_Pooled_Wait
        ctx.myreq = myreq
        ctx.pg = pg
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused) -> Tuple[None, None, None, Tensor, None]:
        pg = ctx.pg
        my_rank = dist.get_rank(pg)
        myreq = ctx.myreq
        a2ai = myreq.a2ai
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        grad_output = myreq.tensor
        dim_sum_per_rank = a2ai.dim_sum_per_rank
        batch_size_per_rank = a2ai.batch_size_per_rank
        D_local_sum = dim_sum_per_rank[my_rank]
        B_global = sum(batch_size_per_rank)
        divided = False
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            grad_input, divided = _decode_grad(
                codecs.backward, grad_output, myreq.qcomm_ctx, ctx.pg
            )
            splits = [D_local_sum * B_rank for B_rank in batch_size_per_rank]
            padded_splits = myreq.padded_output_splits
            if padded_splits is not None:
                grad_input = _strip_splits(grad_input, padded_splits, splits)
            grad_input = grad_input.view(B_global, D_local_sum)
        else:
            grad_input = grad_output.view(B_global, D_local_sum)
        if GRADIENT_DIVISION and not divided:
            grad_input.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, grad_input, None)


class All2All_Pooled_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: Tensor,
    ) -> Tensor:
        my_rank = dist.get_rank(pg)
        a2ai = myreq.a2ai
        ctx.a2ai = a2ai
        assert myreq.req is not None
        myreq.req.wait()
        sharded_output_embeddings = myreq.tensor
        myreq.req = None
        myreq.tensor = None
        ctx.pg = pg
        ctx.myreq = myreq
        # pyrefly: ignore[missing-attribute]
        dim_sum_per_rank = a2ai.dim_sum_per_rank
        # pyrefly: ignore[missing-attribute]
        batch_size_per_rank = a2ai.batch_size_per_rank
        B_local = batch_size_per_rank[my_rank]

        # pyrefly: ignore[missing-attribute]
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            decode_pooled = _pooled_codec_op(codecs.forward, "decode_pooled")
            if decode_pooled is not None:
                result = decode_pooled(
                    sharded_output_embeddings,
                    myreq.qcomm_ctx,
                    PooledAllToAllLayout(
                        batch_size=B_local,
                        dim_sum_per_rank=tuple(dim_sum_per_rank),
                        # pyrefly: ignore[missing-attribute]
                        column_map=a2ai.column_map,
                    ),
                )
                if result is not None:
                    return result
            # pyrefly: ignore[missing-attribute]
            sharded_output_embeddings = codecs.forward.decode(
                sharded_output_embeddings,
                myreq.qcomm_ctx,
            )

        padded_dim_sum_per_rank = (
            myreq.qcomm_ctx.padded_dim_sum_per_rank
            if myreq.qcomm_ctx is not None
            and myreq.qcomm_ctx.padded_dim_sum_per_rank is not None
            else dim_sum_per_rank
        )
        if (
            USE_TRITON_POOLED_RECAT
            # pyrefly: ignore[missing-attribute]
            and sharded_output_embeddings.is_cuda
            # pyrefly: ignore[missing-attribute]
            and sharded_output_embeddings.dim() == 1
            # pyrefly: ignore[missing-attribute]
            and sharded_output_embeddings.is_contiguous()
            and not is_torchdynamo_compiling()
            and not is_non_strict_exporting()
        ):
            from torchrec.distributed.pooled_recat import rank_major_to_batch_major

            result = rank_major_to_batch_major(
                # pyrefly: ignore[bad-argument-type]
                sharded_output_embeddings,
                B_local,
                padded_dim_sum_per_rank,
                dim_sum_per_rank,
            )
        else:
            # pyrefly: ignore[missing-attribute]
            outputs_by_rank = sharded_output_embeddings.split(
                [B_local * D_rank_sum for D_rank_sum in padded_dim_sum_per_rank]
            )
            final_dim_sum_per_rank = padded_dim_sum_per_rank
            if (
                myreq.qcomm_ctx is not None
                and myreq.qcomm_ctx.padded_dim_sum_per_rank is not None
            ):
                outputs_by_rank = [
                    output.view(B_local, -1)[:, :dim_sum]
                    for output, dim_sum in zip(outputs_by_rank, dim_sum_per_rank)
                ]
                final_dim_sum_per_rank = dim_sum_per_rank

            result = torch.cat(
                [
                    output.view(B_local, dim)
                    for output, dim in zip(outputs_by_rank, final_dim_sum_per_rank)
                ],
                dim=1,
            )
        # pyrefly: ignore[missing-attribute]
        if a2ai.column_permute is not None:
            result = _apply_column_permute(a2ai.column_permute, result)
        return result

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        a2ai = ctx.a2ai
        pg = ctx.pg
        my_rank = dist.get_rank(pg)
        dim_sum_per_rank = a2ai.dim_sum_per_rank
        batch_size_per_rank = a2ai.batch_size_per_rank

        D_local_sum = dim_sum_per_rank[my_rank]
        (B_local, D_global_sum) = grad_output.shape
        assert sum(dim_sum_per_rank) == D_global_sum

        input_split_sizes = [B_local * D_rank_sum for D_rank_sum in dim_sum_per_rank]
        output_split_sizes = [D_local_sum * B_rank for B_rank in batch_size_per_rank]
        qcomm_ctx = None
        alignment = 0
        padded_input_split_sizes = None
        encoded = None
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            qcomm_ctx = codecs.backward.create_context()
            alignment = _qcomm_split_alignment(
                codecs.backward, qcomm_ctx, allow_mx4=True
            )
            padded_input_split_sizes = _qcomm_padded_splits(
                input_split_sizes, alignment
            )
            encode_pooled_grad = _pooled_codec_op(codecs.backward, "encode_pooled_grad")
            if encode_pooled_grad is not None and padded_input_split_sizes is None:
                encoded = encode_pooled_grad(
                    grad_output,
                    qcomm_ctx,
                    PooledAllToAllLayout(
                        batch_size=B_local,
                        dim_sum_per_rank=tuple(dim_sum_per_rank),
                        column_map=a2ai.column_map,
                    ),
                )

        if encoded is not None:
            sharded_grad_output = encoded
        else:
            if a2ai.column_permute is not None:
                grad_output = _apply_column_permute(
                    a2ai.column_permute, grad_output.contiguous(), inverse=True
                )
            sharded_grad_output = _recat_pooled_embedding_grad_out(
                grad_output.contiguous(),
                dim_sum_per_rank,
                a2ai.recat_dim_sum_per_rank_tensor,
                a2ai.recat_cumsum_dim_sum_per_rank_tensor,
            )

        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            if padded_input_split_sizes is not None:
                sharded_grad_output = _pad_splits(
                    sharded_grad_output, input_split_sizes, padded_input_split_sizes
                )
                input_split_sizes = padded_input_split_sizes
            padded_output_split_sizes = _qcomm_padded_splits(
                output_split_sizes, alignment
            )
            myreq.padded_output_splits = padded_output_split_sizes
            if padded_output_split_sizes is not None:
                output_split_sizes = padded_output_split_sizes
            if encoded is None:
                sharded_grad_output = codecs.backward.encode(
                    sharded_grad_output,
                    qcomm_ctx,
                )
            input_split_sizes = [
                codecs.backward.calc_quantized_size(split, qcomm_ctx)
                for split in input_split_sizes
            ]
            output_split_sizes = [
                codecs.backward.calc_quantized_size(split, qcomm_ctx)
                for split in output_split_sizes
            ]

        sharded_grad_input = torch.empty(
            sum(output_split_sizes),
            device=sharded_grad_output.device,
            dtype=sharded_grad_output.dtype,
        )
        with record_function("## All2All_Pooled_bwd ##"):
            req = dist.all_to_all_single(
                output=sharded_grad_input,
                input=sharded_grad_output,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = sharded_grad_input
        myreq.qcomm_ctx = qcomm_ctx

        return (None, None, myreq.dummy_tensor)


class Variable_Batch_All2All_Pooled_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        a2ai: VariableBatchAll2AllPooledInfo,
        input_embeddings: Tensor,
        all_to_all_single_comm: All2AllSingle,
    ) -> Tensor:
        my_rank = dist.get_rank(pg)

        # get input splits
        world_size = dist.get_world_size(pg)
        input_split_sizes = [0 for _ in range(world_size)]
        if a2ai.batch_size_per_rank_per_feature:
            for i in range(world_size):
                curr_size = 0
                for batch_size, emb_dim in zip(
                    a2ai.batch_size_per_rank_per_feature[i],
                    a2ai.emb_dim_per_rank_per_feature[my_rank],
                ):
                    curr_size += batch_size * emb_dim
                input_split_sizes[i] = curr_size
        a2ai.input_splits = input_split_sizes

        # get output splits
        output_split_sizes = [0 for _ in range(world_size)]
        ind = 0
        for i in range(world_size):
            curr_size = 0
            for emb_dim in a2ai.emb_dim_per_rank_per_feature[i]:
                curr_size += a2ai.batch_size_per_feature_pre_a2a[ind] * emb_dim
                ind += 1
            output_split_sizes[i] = curr_size
        a2ai.output_splits = output_split_sizes

        sharded_input_embeddings = input_embeddings.view(-1)
        qcomm_ctx = None

        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            qcomm_ctx = codecs.forward.create_context()
            alignment = _qcomm_split_alignment(
                codecs.forward, qcomm_ctx, allow_mx4=True
            )
            padded_input_split_sizes = _qcomm_padded_splits(
                input_split_sizes, alignment
            )
            if padded_input_split_sizes is not None:
                sharded_input_embeddings = _pad_splits(
                    sharded_input_embeddings,
                    input_split_sizes,
                    padded_input_split_sizes,
                )
                input_split_sizes = padded_input_split_sizes
            padded_output_split_sizes = _qcomm_padded_splits(
                output_split_sizes, alignment
            )
            myreq.padded_output_splits = padded_output_split_sizes
            if padded_output_split_sizes is not None:
                output_split_sizes = padded_output_split_sizes

            sharded_input_embeddings = codecs.forward.encode(
                sharded_input_embeddings,
                qcomm_ctx,
            )
            output_split_sizes = [
                codecs.forward.calc_quantized_size(
                    split,
                    qcomm_ctx,
                )
                for split in output_split_sizes
            ]
            input_split_sizes = [
                codecs.forward.calc_quantized_size(
                    split,
                    qcomm_ctx,
                )
                for split in input_split_sizes
            ]

        sharded_output_embeddings = all_to_all_single_comm.allocate(
            (sum(output_split_sizes),),
            dtype=sharded_input_embeddings.dtype,
            device=sharded_input_embeddings.device,
        )

        sharded_input_embeddings_registered = (
            all_to_all_single_comm.prepare_input_for_communication(
                sharded_input_embeddings
            )
        )

        with record_function("## Variable_Batch_All2All_Pooled_fwd ##"):
            req = all_to_all_single_comm(
                output_tensor=sharded_output_embeddings,
                input_tensor=sharded_input_embeddings_registered,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=pg,
                async_op=True,
            )

        myreq.req = req
        myreq.tensor = sharded_output_embeddings
        myreq.qcomm_ctx = qcomm_ctx
        myreq.a2ai = a2ai
        myreq.wait_function = Variable_Batch_All2All_Pooled_Wait
        ctx.myreq = myreq
        ctx.pg = pg
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused) -> Tuple[None, None, None, Tensor, None]:
        myreq = ctx.myreq
        a2ai = myreq.a2ai
        assert myreq.req is not None
        myreq.req.wait()
        if isinstance(myreq.req, dist.Work):
            myreq.req.wait()

        myreq.req = None
        grad_output = myreq.tensor

        divided = False
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            grad_input, divided = _decode_grad(
                codecs.backward, grad_output, myreq.qcomm_ctx, ctx.pg
            )
            splits = none_throws(a2ai.input_splits)
            padded_splits = myreq.padded_output_splits
            if padded_splits is not None:
                grad_input = _strip_splits(grad_input, padded_splits, splits)
        else:
            grad_input = grad_output
        if GRADIENT_DIVISION and not divided:
            grad_input.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, grad_input, None)


class Variable_Batch_All2All_Pooled_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: Tensor,
    ) -> Tensor:
        a2ai = myreq.a2ai
        ctx.a2ai = a2ai
        assert myreq.req is not None
        if isinstance(myreq.req, dist.Work):
            myreq.req.wait()
        sharded_output_embeddings = myreq.tensor
        myreq.req = None
        myreq.tensor = None
        ctx.pg = pg
        ctx.myreq = myreq

        # pyrefly: ignore[missing-attribute]
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            # pyrefly: ignore[missing-attribute]
            codec = codecs.forward
            padded_splits = myreq.padded_output_splits
            # A placeholder cannot be stripped before the real values are decoded.
            decode = (
                getattr(type(codec), "_decode_without_deferral", None)
                if padded_splits is not None
                else None
            )
            if decode is None:
                sharded_output_embeddings = codec.decode(
                    sharded_output_embeddings, myreq.qcomm_ctx
                )
            else:
                sharded_output_embeddings = decode(
                    codec, sharded_output_embeddings, myreq.qcomm_ctx
                )
            if padded_splits is not None:
                # pyrefly: ignore[missing-attribute]
                splits = none_throws(a2ai.output_splits)
                sharded_output_embeddings = _strip_splits(
                    sharded_output_embeddings, padded_splits, splits
                )
        # the return result is a 1-d tensor, like: f_0_s_0, f_0_s1, ..., f_n_s_0, f_n_s_k
        # f_0, f_1, ... , f_n are ordered by features on each rank
        # pyrefly: ignore[bad-return]
        return sharded_output_embeddings

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        a2ai = ctx.a2ai
        pg = ctx.pg

        assert a2ai.input_splits is not None
        assert a2ai.output_splits is not None
        input_split_sizes = a2ai.output_splits
        output_split_sizes = a2ai.input_splits

        sharded_grad_output = grad_output.contiguous()
        qcomm_ctx = None

        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            qcomm_ctx = codecs.backward.create_context()
            alignment = _qcomm_split_alignment(
                codecs.backward, qcomm_ctx, allow_mx4=True
            )
            padded_input_split_sizes = _qcomm_padded_splits(
                input_split_sizes, alignment
            )
            if padded_input_split_sizes is not None:
                sharded_grad_output = _pad_splits(
                    sharded_grad_output, input_split_sizes, padded_input_split_sizes
                )
                input_split_sizes = padded_input_split_sizes
            padded_output_split_sizes = _qcomm_padded_splits(
                output_split_sizes, alignment
            )
            myreq.padded_output_splits = padded_output_split_sizes
            if padded_output_split_sizes is not None:
                output_split_sizes = padded_output_split_sizes
            sharded_grad_output = codecs.backward.encode(
                sharded_grad_output,
                qcomm_ctx,
            )
            input_split_sizes = [
                codecs.backward.calc_quantized_size(
                    split,
                    qcomm_ctx,
                )
                for split in input_split_sizes
            ]
            output_split_sizes = [
                codecs.backward.calc_quantized_size(
                    split,
                    qcomm_ctx,
                )
                for split in output_split_sizes
            ]

        sharded_grad_input = torch.empty(
            sum(output_split_sizes),
            device=sharded_grad_output.device,
            dtype=sharded_grad_output.dtype,
        )
        with record_function("## Variable_Batch_All2All_Pooled_bwd ##"):
            req = dist.all_to_all_single(
                output=sharded_grad_input,
                input=sharded_grad_output,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = sharded_grad_input
        myreq.qcomm_ctx = qcomm_ctx

        return (None, None, myreq.dummy_tensor)


def _mx4_rows_group_size(codec: Any, qcomm_ctx: Any, D: int) -> Optional[int]:
    """Group size of ``codec`` if it is fbgemm's MX4 codec and the row-tiled
    kernels of `mx4_rows_v2` match it on rows of ``D`` values, else None.
    Not for subclasses, whose own ``encode`` or ``decode`` must run."""
    from fbgemm_gpu.quantize_comm import QuantizedCommCodec

    if (
        is_torchdynamo_compiling()
        or type(codec) is not QuantizedCommCodec
        or qcomm_ctx is None
        or getattr(codec, "_comm_precision", None) != SparseType.MX4
        or getattr(codec, "_loss_scale", None) is not None
    ):
        return None
    # 3 is RoundingMode.stochastic, whose random bits follow fbgemm's work split.
    if qcomm_ctx.rounding_mode is not None and int(qcomm_ctx.rounding_mode) == 3:
        return None
    from torchrec.distributed.mx4_rows_v2 import mx4v2_supported

    group_size = qcomm_ctx.mx_group_size
    return group_size if mx4v2_supported(D, group_size) else None


def _mx4_rows_encode_args(
    codec: Any, qcomm_ctx: Any, D: int, x: Tensor
) -> Optional[Tuple[int, int]]:
    """(group size, rounding mode) if the row-tiled MX4 encode of ``x``, a GPU
    tensor of rows of ``D`` values, writes ``codec.encode(x, qcomm_ctx)``'s
    bytes, else None."""
    if not (
        x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and x.numel() % D == 0
    ):
        return None
    group_size = _mx4_rows_group_size(codec, qcomm_ctx, D)
    if group_size is None:
        return None
    rounding_mode = qcomm_ctx.rounding_mode
    # fbgemm's fp32_to_mx4 rounds with RoundingMode.even when given none.
    return group_size, 2 if rounding_mode is None else int(rounding_mode)


def _mx4_rows_decode_args(
    codec: Any, qcomm_ctx: Any, D: int, payload: Tensor
) -> Optional[Tuple[int, torch.dtype]]:
    """(group size, output dtype) if the row-tiled MX4 decode of ``payload``, a
    GPU payload of rows of ``D`` values, returns ``codec.decode(payload,
    qcomm_ctx)``'s bits, else None."""
    if not (
        payload.is_cuda
        and payload.dtype == torch.uint8
        and payload.dim() == 1
        and payload.is_contiguous()
    ):
        return None
    group_size = _mx4_rows_group_size(codec, qcomm_ctx, D)
    if group_size is None or payload.numel() % (D // 2 + D // group_size) != 0:
        return None
    output_dtype = getattr(codec, "_output_dtype", None)
    out_dtype = torch.float32 if output_dtype is None else output_dtype.as_dtype()
    if out_dtype not in (torch.float32, torch.bfloat16):
        return None
    return group_size, out_dtype


def _seq_a2a_encode(
    codec: Any, x: Tensor, qcomm_ctx: Any, D: int, scope: str
) -> Tensor:
    """``codec.encode(x, qcomm_ctx)`` for rows of ``D`` values. With
    ``TORCHREC_SEQ_A2A_MX4_V2=1``, an MX4 encode runs the row-tiled kernel,
    which writes the same bytes."""
    args = _mx4_rows_encode_args(codec, qcomm_ctx, D, x) if _seq_a2a_mx4_v2() else None
    if args is None:
        return codec.encode(x, qcomm_ctx)
    mx4_encode_rows, _ = _mx4_rows_kernels()

    group_size, rounding_mode = args
    with record_function(f"## All2All_Seq_mx4v2_{scope} ##"):
        return mx4_encode_rows(x, None, D, group_size, rounding_mode)


def _seq_a2a_decode(
    codec: Any, payload: Tensor, qcomm_ctx: Any, D: int, scope: str
) -> Tensor:
    """``codec.decode(payload, qcomm_ctx)`` for rows of ``D`` values. With
    ``TORCHREC_SEQ_A2A_MX4_V2=1``, an MX4 decode runs the row-tiled kernel,
    which returns the same bits."""
    args = (
        _mx4_rows_decode_args(codec, qcomm_ctx, D, payload)
        if _seq_a2a_mx4_v2()
        else None
    )
    if args is None:
        return codec.decode(payload, qcomm_ctx)
    _, mx4_decode_rows = _mx4_rows_kernels()

    group_size, out_dtype = args
    rows = payload.numel() // (D // 2 + D // group_size)
    with record_function(f"## All2All_Seq_mx4v2_{scope} ##"):
        return mx4_decode_rows(payload, None, rows, D, group_size, out_dtype)


def _seq_a2a_fwd_quantize_rowmap(
    sharded_input_embeddings: Tensor,
    lengths: Tensor,
    forward_recat_tensor: Tensor,
    world_size: int,
    codec: Any,
    qcomm_ctx: Any,
    D: int,
) -> Optional[Tuple[Tensor, Tensor]]:
    """The non-variable-batch forward permute and MX4 encode of rows of ``D``
    values as one row-tiled encode through a row map: packed row j is the
    encoded input row ``row_idx[j]``, where ``row_idx`` is the permuted row
    numbers. MX4 groups encode independently, so this writes the bytes of the
    permute and then the encode.

    Returns:
        Optional[Tuple[Tensor, Tensor]]: permuted lengths (times ``D``) and the
        payload, or None if the row-tiled encode does not apply.
    """
    args = _mx4_rows_encode_args(codec, qcomm_ctx, D, sharded_input_embeddings)
    if args is None or sharded_input_embeddings.numel() == 0:
        return None
    mx4_encode_rows, _ = _mx4_rows_kernels()

    rows = sharded_input_embeddings.numel() // D
    local_T = lengths.shape[0]
    permuted_lengths, row_idx, _ = _permute_2D_sparse_data(
        forward_recat_tensor,
        lengths.contiguous().view(local_T * world_size, -1),
        torch.arange(rows, dtype=torch.int64, device=sharded_input_embeddings.device),
        None,
        rows,
    )
    group_size, rounding_mode = args
    payload = mx4_encode_rows(
        sharded_input_embeddings, row_idx, D, group_size, rounding_mode
    )
    return permuted_lengths * D, payload


def _seq_a2a_bwd_dequant_rowmap(
    payload: Tensor,
    permuted_lengths: Tensor,
    backward_recat_tensor: Tensor,
    codec: Any,
    qcomm_ctx: Any,
    D: int,
) -> Optional[Tensor]:
    """The non-variable-batch backward MX4 decode and permute of rows of ``D``
    values as one row-tiled decode through a row map: output row j is the
    decoded packed row ``row_idx[j]``, where ``row_idx`` is the permuted row
    numbers. MX4 groups decode independently, so this returns the bits of the
    decode and then the permute.

    Args:
        payload (Tensor): received MX4 payload.
        permuted_lengths (Tensor): lengths (times ``D``) the forward permuted.
        backward_recat_tensor (Tensor): recat that undoes the forward one.
        codec (Any): backward codec.
        qcomm_ctx (Any): its quantization context.
        D (int): embedding dim.

    Returns:
        Optional[Tensor]: flat gradient, or None if the row-tiled decode does
        not apply.
    """
    args = _mx4_rows_decode_args(codec, qcomm_ctx, D, payload)
    if args is None or payload.numel() == 0:
        return None
    _, mx4_decode_rows = _mx4_rows_kernels()

    group_size, out_dtype = args
    rows = payload.numel() // (D // 2 + D // group_size)
    _, row_idx, _ = _permute_2D_sparse_data(
        backward_recat_tensor,
        permuted_lengths // D,
        torch.arange(rows, dtype=torch.int64, device=payload.device),
        None,
        rows,
    )
    return mx4_decode_rows(payload, row_idx, rows, D, group_size, out_dtype)


def _seq_a2a_permute_and_encode(
    sharded_input_embeddings: Tensor,
    lengths: Tensor,
    forward_recat_tensor: Optional[Tensor],
    variable_batch_size: bool,
    world_size: int,
    codecs: Optional[QuantizedCommCodecs],
    embedding_dim: int,
) -> Tuple[Optional[Tensor], Tensor, Any]:
    local_T = lengths.shape[0]
    qcomm_ctx = None if codecs is None else codecs.forward.create_context()
    if (
        codecs is not None
        and local_T > 0
        and not variable_batch_size
        and forward_recat_tensor is not None
        and _seq_a2a_mx4_v2()
    ):
        with record_function("## All2All_Seq_fwd_quantize_rowmap ##"):
            fused = _seq_a2a_fwd_quantize_rowmap(
                sharded_input_embeddings,
                lengths,
                forward_recat_tensor,
                world_size,
                codecs.forward,
                qcomm_ctx,
                embedding_dim,
            )
        if fused is not None:
            return fused[0], fused[1], qcomm_ctx

    lengths_after_sparse_data_all2all = lengths * embedding_dim
    permuted_lengths_after_sparse_data_all2all = None
    if local_T > 0:
        with record_function("## All2All_Seq_fwd_permute ##"):
            if not variable_batch_size:
                (
                    permuted_lengths_after_sparse_data_all2all,
                    sharded_input_embeddings,
                    _,
                ) = _permute_2D_sparse_data(
                    forward_recat_tensor,
                    lengths_after_sparse_data_all2all.view(local_T * world_size, -1),
                    sharded_input_embeddings.view(-1),
                    None,
                    sharded_input_embeddings.numel(),
                )
            else:
                (
                    permuted_lengths_after_sparse_data_all2all,
                    sharded_input_embeddings,
                    _,
                ) = torch.ops.fbgemm.permute_1D_sparse_data(
                    forward_recat_tensor,
                    lengths_after_sparse_data_all2all.view(-1),
                    sharded_input_embeddings.view(-1),
                    None,
                    sharded_input_embeddings.numel(),
                )

    if codecs is not None:
        sharded_input_embeddings = _seq_a2a_encode(
            codecs.forward,
            sharded_input_embeddings,
            qcomm_ctx,
            embedding_dim,
            "fwd_enc",
        )
    return (
        permuted_lengths_after_sparse_data_all2all,
        sharded_input_embeddings,
        qcomm_ctx,
    )


@dataclass
class SeqA2APrecomputedSend:
    """Forward permute and encode of an `alltoall_sequence` input, run ahead.

    Attributes:
        local_embs (Tensor): the input it was computed from; holding it keeps its
            storage from being reused, so a matching data_ptr means the same rows.
        lengths (Tensor): lengths after the sparse data all-to-all it used.
        forward_recat_tensor (Tensor): recat tensor it used.
        recat_source (Tensor): tensor ``forward_recat_tensor`` was derived from:
            the sparse features recat it inverted, or ``forward_recat_tensor``.
        codecs (Optional[QuantizedCommCodecs]): codecs it used.
        permuted_lengths (Optional[Tensor]): permuted lengths (times embedding dim).
        send_tensor (Tensor): permuted and encoded all-to-all input.
        qcomm_ctx (Any): quantization context of the encode.
        ready (torch.Event): recorded on the producing stream after the encode.
    """

    local_embs: Tensor
    lengths: Tensor
    forward_recat_tensor: Tensor
    recat_source: Tensor
    codecs: Optional[QuantizedCommCodecs]
    permuted_lengths: Optional[Tensor]
    send_tensor: Tensor
    qcomm_ctx: Any
    ready: torch.Event

    def mismatch(
        self,
        local_embs: Tensor,
        lengths: Tensor,
        recat_source: Tensor,
        codecs: Optional[QuantizedCommCodecs],
    ) -> Optional[str]:
        """Returns why an all-to-all of these inputs cannot use this send, or None.

        The recat is compared by source tensor identity, not by the derived
        forward recat: the forward pass rebuilds that with `invert_permute` on
        every call, which is a deterministic function of the same, never
        mutated, source tensor.
        """
        if not (
            local_embs.data_ptr() == self.local_embs.data_ptr()
            and local_embs.shape == self.local_embs.shape
            and local_embs.stride() == self.local_embs.stride()
            and local_embs.dtype == self.local_embs.dtype
        ):
            return "rows differ"
        if not (
            lengths.data_ptr() == self.lengths.data_ptr()
            and lengths.shape == self.lengths.shape
            and lengths.stride() == self.lengths.stride()
        ):
            return "lengths differ"
        if recat_source is not self.recat_source:
            return "recat differs"
        if codecs is not self.codecs:
            return "codecs differ"
        return None


def precompute_seq_a2a_send(
    local_embs: Tensor,
    lengths: Tensor,
    forward_recat_tensor: Tensor,
    world_size: int,
    codecs: Optional[QuantizedCommCodecs],
    recat_source: Optional[Tensor] = None,
) -> SeqA2APrecomputedSend:
    """Runs the non-variable-batch `All2All_Seq_Req` permute and encode on the
    current stream, for a later all-to-all of the same ``local_embs``.
    ``recat_source`` is the tensor ``forward_recat_tensor`` was derived from."""
    permuted_lengths, send_tensor, qcomm_ctx = _seq_a2a_permute_and_encode(
        local_embs,
        lengths,
        forward_recat_tensor,
        False,
        world_size,
        codecs,
        local_embs.shape[1],
    )
    return SeqA2APrecomputedSend(
        local_embs=local_embs,
        lengths=lengths,
        forward_recat_tensor=forward_recat_tensor,
        recat_source=(forward_recat_tensor if recat_source is None else recat_source),
        codecs=codecs,
        permuted_lengths=permuted_lengths,
        send_tensor=send_tensor,
        qcomm_ctx=qcomm_ctx,
        ready=torch.get_device_module(local_embs.device)
        .current_stream()
        .record_event(),
    )


class All2All_Seq_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        a2ai: All2AllSequenceInfo,
        sharded_input_embeddings: Tensor,
    ) -> Tensor:
        world_size = dist.get_world_size(pg)
        my_rank = dist.get_rank(pg)
        D = a2ai.embedding_dim
        forward_recat_tensor = a2ai.forward_recat_tensor
        variable_batch_size = a2ai.variable_batch_size
        input_splits = [i * D for i in a2ai.output_splits]
        output_splits = [i * D for i in a2ai.input_splits]

        a2ai.input_splits = input_splits
        a2ai.output_splits = output_splits

        send = (
            a2ai.precomputed_send
            if os.environ.get(SIDE_STREAM_OUTPUT_ENCODE_ENV, "0") == "1"
            else None
        )
        a2ai.precomputed_send = None
        if send is not None:
            # Computed on another stream by `precompute_seq_a2a_send`.
            current_stream = torch.get_device_module(
                send.send_tensor.device
            ).current_stream()
            current_stream.wait_event(send.ready)
            send.send_tensor.record_stream(current_stream)
            if send.permuted_lengths is not None:
                send.permuted_lengths.record_stream(current_stream)
            permuted_lengths_after_sparse_data_all2all = send.permuted_lengths
            sharded_input_embeddings = send.send_tensor
            qcomm_ctx = send.qcomm_ctx
        else:
            (
                permuted_lengths_after_sparse_data_all2all,
                sharded_input_embeddings,
                qcomm_ctx,
            ) = _seq_a2a_permute_and_encode(
                sharded_input_embeddings,
                a2ai.lengths_after_sparse_data_all2all,
                forward_recat_tensor,
                variable_batch_size,
                world_size,
                a2ai.codecs,
                D,
            )

        if a2ai.codecs is not None:
            output_splits = [
                a2ai.codecs.forward.calc_quantized_size(x, qcomm_ctx)
                for x in output_splits
            ]
            input_splits = [
                a2ai.codecs.forward.calc_quantized_size(x, qcomm_ctx)
                for x in input_splits
            ]

        sharded_output_embeddings = torch.empty(
            sum(output_splits),
            dtype=sharded_input_embeddings.dtype,
            device=sharded_input_embeddings.device,
        )

        with record_function("## All2All_Seq_fwd ##"):
            req = dist.all_to_all_single(
                output=sharded_output_embeddings,
                input=sharded_input_embeddings,
                output_split_sizes=output_splits,
                input_split_sizes=input_splits,
                group=pg,
                async_op=True,
            )
        a2ai.permuted_lengths_after_sparse_data_all2all = (
            permuted_lengths_after_sparse_data_all2all
        )
        myreq.req = req
        myreq.tensor = sharded_output_embeddings
        myreq.a2ai = a2ai
        myreq.wait_function = All2All_Seq_Req_Wait
        ctx.myreq = myreq
        myreq.qcomm_ctx = qcomm_ctx
        ctx.pg = pg
        ctx.my_rank = my_rank
        ctx.world_size = world_size
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused) -> Tuple[None, None, None, Tensor]:
        myreq = ctx.myreq
        a2ai = myreq.a2ai
        D = a2ai.embedding_dim
        variable_batch_size = a2ai.variable_batch_size
        backward_recat_tensor = a2ai.backward_recat_tensor
        permuted_lengths_after_sparse_data_all2all = (
            a2ai.permuted_lengths_after_sparse_data_all2all
        )
        assert myreq.req is not None
        myreq.req.wait()
        sharded_grad_input = myreq.tensor
        if _seq_a2a_bwd_record_stream():
            # The a2a buffers were allocated on the stream that launched it, and
            # wait() only orders this stream after the collective. Without this,
            # freeing them lets the allocator reuse or unmap (expandable segments)
            # memory the collective and the decode below may still be using.
            current_stream = torch.get_device_module(
                sharded_grad_input.device
            ).current_stream()
            sharded_grad_input.record_stream(current_stream)
            if myreq.send_tensor is not None:
                myreq.send_tensor.record_stream(current_stream)
        rowmap_grad_input = None
        if (
            a2ai.codecs is not None
            and permuted_lengths_after_sparse_data_all2all is not None
            and not variable_batch_size
            and _seq_a2a_mx4_v2()
        ):
            with record_function("## All2All_Seq_bwd_dequant_rowmap ##"):
                rowmap_grad_input = _seq_a2a_bwd_dequant_rowmap(
                    sharded_grad_input,
                    permuted_lengths_after_sparse_data_all2all,
                    backward_recat_tensor,
                    none_throws(a2ai.codecs).backward,
                    myreq.qcomm_ctx,
                    D,
                )
        if rowmap_grad_input is not None:
            sharded_grad_input = rowmap_grad_input
        elif a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            sharded_grad_input = _seq_a2a_decode(
                codecs.backward, sharded_grad_input, myreq.qcomm_ctx, D, "bwd_dec"
            )
        myreq.req = None
        myreq.tensor = None
        myreq.send_tensor = None
        myreq.dummy_tensor = None

        if (
            rowmap_grad_input is None
            and permuted_lengths_after_sparse_data_all2all is not None
        ):
            with record_function("## All2All_Seq_bwd_permute ##"):
                if not variable_batch_size:
                    _, sharded_grad_input, _ = _permute_2D_sparse_data(
                        backward_recat_tensor,
                        permuted_lengths_after_sparse_data_all2all,
                        sharded_grad_input,
                        None,
                        sharded_grad_input.numel(),
                    )
                else:
                    _, sharded_grad_input, _ = torch.ops.fbgemm.permute_1D_sparse_data(
                        backward_recat_tensor,
                        permuted_lengths_after_sparse_data_all2all,
                        sharded_grad_input,
                        None,
                        sharded_grad_input.numel(),
                    )
        if GRADIENT_DIVISION:
            sharded_grad_input.div_(dist.get_world_size(ctx.pg))
        return (None, None, None, sharded_grad_input.view(-1, D))


class All2All_Seq_Req_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: torch.Tensor,
    ) -> Tensor:
        a2ai = myreq.a2ai
        # pyrefly: ignore[missing-attribute]
        D = a2ai.embedding_dim
        ctx.a2ai = a2ai
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        sharded_output_embeddings = myreq.tensor
        myreq.tensor = None
        ctx.pg = pg
        ctx.myreq = myreq
        # pyrefly: ignore[missing-attribute]
        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            seq_info = cast(All2AllSequenceInfo, a2ai)
            if seq_info.decode_row_permute is not None:
                sharded_output_embeddings = _select_encoded_rows(
                    none_throws(sharded_output_embeddings),
                    seq_info.decode_row_permute,
                    none_throws(seq_info.codecs).forward.calc_quantized_size(
                        D, myreq.qcomm_ctx
                    ),
                )
            sharded_output_embeddings = _seq_a2a_decode(
                codecs.forward,
                none_throws(sharded_output_embeddings),
                myreq.qcomm_ctx,
                D,
                "fwd_dec",
            )
        # pyrefly: ignore[missing-attribute]
        return sharded_output_embeddings.view(-1, D)

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, sharded_grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        a2ai = ctx.a2ai
        pg = ctx.pg
        if _seq_bwd_launch_last():
            device_module = torch.get_device_module(sharded_grad_output.device)
            stream = device_module.current_stream(sharded_grad_output.device)

            def launch() -> None:
                with device_module.stream(stream):
                    All2All_Seq_Req_Wait._launch_bwd(
                        myreq, a2ai, pg, sharded_grad_output
                    )

            _queue_seq_bwd_launch(launch)
        else:
            All2All_Seq_Req_Wait._launch_bwd(myreq, a2ai, pg, sharded_grad_output)
        return (None, None, myreq.dummy_tensor)

    @staticmethod
    def _launch_bwd(
        myreq: Request[Tensor],
        a2ai: All2AllSequenceInfo,
        pg: dist.ProcessGroup,
        sharded_grad_output: Tensor,
    ) -> None:
        input_splits = a2ai.output_splits
        output_splits = a2ai.input_splits
        if a2ai.decode_row_permute is not None:
            raise RuntimeError(
                "a row permute folded into the sequence all-to-all decode has no "
                "backward"
            )

        if a2ai.codecs is not None:
            codecs = none_throws(a2ai.codecs)
            qcomm_ctx = codecs.backward.create_context()
            sharded_grad_output = _seq_a2a_encode(
                codecs.backward,
                sharded_grad_output,
                qcomm_ctx,
                a2ai.embedding_dim,
                "bwd_enc",
            )
            output_splits = [
                a2ai.codecs.backward.calc_quantized_size(x, qcomm_ctx)
                for x in output_splits
            ]
            input_splits = [
                a2ai.codecs.backward.calc_quantized_size(x, qcomm_ctx)
                for x in input_splits
            ]
        else:
            qcomm_ctx = None

        sharded_grad_input = torch.empty(
            sum(output_splits),
            device=sharded_grad_output.device,
            dtype=sharded_grad_output.dtype,
        )
        with record_function("## All2All_Seq_bwd ##"):
            req = dist.all_to_all_single(
                output=sharded_grad_input,
                input=sharded_grad_output.view(-1),
                output_split_sizes=output_splits,
                input_split_sizes=input_splits,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = sharded_grad_input
        if _seq_a2a_bwd_record_stream():
            myreq.send_tensor = sharded_grad_output
        myreq.qcomm_ctx = qcomm_ctx


def _select_encoded_rows(
    encoded: Tensor, row_permute: Tensor, row_numel: int
) -> Tensor:
    rows = encoded.view(-1, row_numel)
    row_bytes = row_numel * encoded.element_size()
    # Gathering rows of wider elements is several times faster than byte rows.
    for dtype in (torch.int64, torch.int32, torch.int16):
        if row_bytes % dtype.itemsize == 0:
            rows = rows.view(dtype)
            break
    return torch.index_select(rows, 0, row_permute).view(encoded.dtype).view(-1)


def fold_row_permute_into_seq_decode(
    tensor_awaitable: Awaitable[Tensor], row_permute: Tensor
) -> bool:
    """Makes a pending `alltoall_sequence` select ``row_permute`` rows before decoding.

    MX4 groups decode independently, so when each embedding row is a whole number
    of groups, selecting encoded rows and then decoding is bit-identical to decoding
    and then selecting, and the gather moves about 1/7 of the bytes. Only applies
    with ``TORCHREC_SEQ_A2A_PERMUTE_BEFORE_DECODE=1`` and when nothing can
    backpropagate through the request, since the folded select has no backward.

    Args:
        tensor_awaitable (Awaitable[Tensor]): awaitable returned by
            `alltoall_sequence`.
        row_permute (Tensor): row indices to select from the received embeddings.

    Returns:
        bool: whether the select was folded; if not, the caller must apply it.
    """
    if os.environ.get(SEQ_PERMUTE_BEFORE_DECODE_ENV, "0") != "1":
        return False
    if (
        not isinstance(tensor_awaitable, Request)
        or tensor_awaitable.wait_function is not All2All_Seq_Req_Wait
        or tensor_awaitable.dummy_tensor.requires_grad
    ):
        return False
    a2ai = tensor_awaitable.a2ai
    qcomm_ctx = tensor_awaitable.qcomm_ctx
    if not isinstance(a2ai, All2AllSequenceInfo) or a2ai.codecs is None:
        return False
    codec = a2ai.codecs.forward
    if (
        getattr(codec, "_comm_precision", None) != SparseType.MX4
        or getattr(codec, "_loss_scale", None) is not None
        or qcomm_ctx is None
        or a2ai.embedding_dim % qcomm_ctx.mx_group_size != 0
    ):
        return False
    a2ai.decode_row_permute = row_permute
    return True


class All2Allv_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        a2ai: All2AllVInfo,
        inputs: List[Tensor],
    ) -> Tensor:
        input_split_sizes = [m * sum(a2ai.D_local_list) for m in a2ai.B_local_list]
        output_split_sizes = [a2ai.B_local * e for e in a2ai.dims_sum_per_rank]
        input = torch.cat(inputs, dim=1).view([-1])
        if a2ai.codecs is not None:
            input = a2ai.codecs.forward.encode(input)

        output = input.new_empty(sum(output_split_sizes))
        with record_function("## All2Allv_fwd ##"):
            req = dist.all_to_all_single(
                output,
                input,
                output_split_sizes,
                input_split_sizes,
                group=pg,
                async_op=True,
            )

        myreq.req = req
        myreq.tensor = output
        myreq.wait_function = All2Allv_Wait
        a2ai.input_split_sizes = input_split_sizes
        a2ai.output_split_sizes = output_split_sizes
        myreq.a2ai = a2ai
        ctx.a2ai = a2ai
        ctx.myreq = myreq
        ctx.tensor = output
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *grad_output):
        a2ai = ctx.a2ai
        myreq = ctx.myreq
        myreq.req.wait()
        myreq.req = None
        grad_input = myreq.tensor
        if a2ai.codecs is not None:
            grad_input = a2ai.codecs.backward.decode(grad_input)

        grad_inputs = grad_input.view([a2ai.B_global, -1]).split(
            a2ai.D_local_list, dim=1
        )
        grad_inputs = [gin.contiguous() for gin in grad_inputs]
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, *grad_inputs)


class All2Allv_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: torch.Tensor,
    ) -> Tuple[Tensor]:
        a2ai = myreq.a2ai
        ctx.a2ai = a2ai
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        output = myreq.tensor
        myreq.tensor = None
        ctx.pg = pg
        ctx.myreq = myreq

        # pyrefly: ignore[missing-attribute]
        if a2ai.codecs is not None:
            # pyrefly: ignore[missing-attribute]
            output = a2ai.codecs.forward.decode(output)
        outputs = tuple(
            [
                # pyrefly: ignore[missing-attribute]
                out.view([a2ai.B_local, -1])
                # pyrefly: ignore[missing-attribute]
                for out in output.split(a2ai.output_split_sizes)
            ]
        )
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs) -> Tuple[None, None, Tensor]:
        pg = ctx.pg
        myreq = ctx.myreq
        a2ai = ctx.a2ai

        if a2ai.codecs is not None:
            grad_outputs = a2ai.codecs.backward.encode(grad_outputs)

        grad_outputs = [gout.contiguous().view([-1]) for gout in grad_outputs]
        grad_output = torch.cat(grad_outputs)
        grad_input = grad_output.new_empty([a2ai.B_global * sum(a2ai.D_local_list)])
        with record_function("## All2Allv_bwd ##"):
            req = dist.all_to_all_single(
                grad_input,
                grad_output,
                a2ai.input_split_sizes,
                a2ai.output_split_sizes,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = grad_input
        return (None, None, myreq.dummy_tensor)


class ReduceScatter_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        rsi: ReduceScatterInfo,
        *inputs: Any,
    ) -> Tensor:
        my_rank = dist.get_rank(pg)

        if rsi.codecs is not None:
            # pyrefly: ignore[bad-assignment]
            inputs = [rsi.codecs.forward.encode(input) for input in inputs]

        output = inputs[my_rank].new_empty(
            inputs[my_rank].size(),
            dtype=inputs[my_rank].dtype,
            device=inputs[my_rank].device,
        )
        with record_function("## ReduceScatter_fwd ##"):
            req = dist.reduce_scatter(
                output,
                list(inputs),
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = output
        myreq.wait_function = ReduceScatter_Wait
        myreq.rsi = rsi
        ctx.myreq = myreq
        ctx.pg = pg
        ctx.tensor = output
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused: Tensor) -> Tuple[Optional[Tensor], ...]:
        myreq = ctx.myreq
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        grad_inputs = list(myreq.tensor)
        rsi = myreq.rsi
        if rsi.codecs is not None:
            grad_inputs = [
                rsi.codecs.backward.decode(grad_input) for grad_input in grad_inputs
            ]
        # Make it equivalent to running on a single rank.
        if GRADIENT_DIVISION:
            for grad_input in grad_inputs:
                grad_input.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor
        return (None, None, None, *grad_inputs)


class ReduceScatter_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: Tensor,
    ) -> Tensor:
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        output = myreq.tensor
        myreq.tensor = None
        ctx.myreq = myreq
        ctx.pg = pg

        rsi = myreq.rsi
        # pyrefly: ignore[missing-attribute]
        if rsi.codecs is not None:
            # pyrefly: ignore[missing-attribute]
            output = rsi.codecs.forward.decode(output)
        # pyrefly: ignore[bad-return]
        return output

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        rsi = myreq.rsi
        if rsi.codecs is not None:
            grad_output = rsi.codecs.backward.encode(grad_output)

        grad_inputs = [
            grad_output.new_empty(
                in_size,
                dtype=grad_output.dtype,
                device=grad_output.device,
            )
            for in_size in rsi.input_sizes
        ]

        with record_function("## ReduceScatter_bwd (all_gather) ##"):
            req = dist.all_gather(
                grad_inputs,
                grad_output.contiguous(),
                group=ctx.pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = grad_inputs
        return (None, None, myreq.dummy_tensor)


class ReduceScatterBase_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        rsi: ReduceScatterBaseInfo,
        inputs: Tensor,
    ) -> Tensor:
        my_size = dist.get_world_size(pg)
        assert inputs.size(0) % my_size == 0
        if rsi.codecs is not None:
            inputs = rsi.codecs.forward.encode(inputs)
        output = inputs.new_empty((inputs.size(0) // my_size, inputs.size(1)))
        with record_function("## ReduceScatterBase_fwd (tensor) ##"):
            req = dist.reduce_scatter_tensor(
                output,
                inputs,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = output
        myreq.wait_function = ReduceScatterBase_Wait
        myreq.rsi = rsi
        myreq.tensor = output
        ctx.myreq = myreq
        ctx.pg = pg

        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused: Tensor) -> Tuple[Optional[Tensor], ...]:
        myreq = ctx.myreq
        myreq.req.wait()
        myreq.req = None
        grad_inputs = myreq.tensor
        rsi = myreq.rsi
        if rsi.codecs is not None:
            grad_inputs = rsi.codecs.backward.decode(grad_inputs)
        # Make it equivalent to running on a single rank.
        if GRADIENT_DIVISION:
            grad_inputs.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, grad_inputs)


class ReduceScatterBase_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_Tensor: Tensor,
    ) -> Tensor:
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        output = myreq.tensor
        myreq.tensor = None
        ctx.myreq = myreq
        ctx.pg = pg
        rsi = myreq.rsi

        # pyrefly: ignore[missing-attribute]
        if rsi.codecs is not None:
            # pyrefly: ignore[missing-attribute]
            output = rsi.codecs.forward.decode(output)
        # pyrefly: ignore[bad-return]
        return output

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        rsi = myreq.rsi

        if rsi.codecs is not None:
            grad_output = rsi.codecs.backward.encode(grad_output)
        grad_inputs = grad_output.new_empty(rsi.input_sizes)
        with record_function("## ReduceScatterBase_bwd (all_gather) ##"):
            req = dist.all_gather_into_tensor(
                grad_inputs,
                grad_output.contiguous(),
                group=ctx.pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = grad_inputs
        return (None, None, myreq.dummy_tensor)


class AllGatherBase_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        agi: AllGatherBaseInfo,
        input: Tensor,
    ) -> Tensor:
        my_size = dist.get_world_size(pg)

        if agi.codecs is not None:
            input = agi.codecs.forward.encode(input)

        outputs = input.new_empty((input.size(0) * my_size, input.size(1)))
        with record_function("## AllGatherBase_fwd (into_tensor) ##"):
            req = dist.all_gather_into_tensor(
                outputs,
                input,
                group=pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = outputs
        myreq.wait_function = AllGatherBase_Wait
        myreq.agi = agi
        ctx.myreq = myreq
        ctx.pg = pg
        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused: Tensor) -> Tuple[Optional[Tensor], ...]:
        myreq = ctx.myreq
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        agi = myreq.agi
        grad_input = myreq.tensor
        if agi.codecs is not None:
            grad_input = agi.codecs.backward.decode(grad_input)

        # Make it equivalent to running on a single rank.
        if GRADIENT_DIVISION:
            grad_input.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, grad_input)


class AllGatherBase_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: Tensor,
    ) -> Tensor:
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        outputs = myreq.tensor
        myreq.tensor = None
        ctx.myreq = myreq
        ctx.pg = pg

        agi = myreq.agi
        # pyrefly: ignore[missing-attribute]
        if agi.codecs is not None:
            # pyrefly: ignore[missing-attribute]
            outputs = agi.codecs.forward.decode(outputs)
        # pyrefly: ignore[bad-return]
        return outputs

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_outputs: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        agi = myreq.agi

        if agi.codecs is not None:
            grad_outputs = agi.codecs.backward.encode(grad_outputs)
        grad_input = grad_outputs.new_empty(agi.input_size)
        with record_function("## AllGatherBase_bw (reduce_scatter_tensor) ##"):
            req = dist.reduce_scatter_tensor(
                grad_input,
                grad_outputs.contiguous(),
                group=ctx.pg,
                async_op=True,
            )
        myreq.req = req
        myreq.tensor = grad_input

        return (None, None, myreq.dummy_tensor)


class ReduceScatterV_Req(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        rsi: ReduceScatterVInfo,
        input: Tensor,
    ) -> Tensor:
        my_rank = dist.get_rank(pg)

        if rsi.codecs is not None:
            input = rsi.codecs.forward.encode(input)

        output = input.new_empty(rsi.input_sizes[my_rank])

        # Use dist.reduce_scatter_tensor when a vector reduce-scatter is not needed
        # else use dist.reduce_scatter which internally supports vector reduce-scatter
        if rsi.equal_splits:
            with record_function("## ReduceScatterV_fwd (tensor) ##"):
                req = dist.reduce_scatter_tensor(
                    output,
                    input,
                    group=pg,
                    async_op=True,
                )
        else:
            with record_function("## ReduceScatterV_fwd ##"):
                req = dist.reduce_scatter(
                    output,
                    list(torch.split(input, rsi.input_splits)),
                    group=pg,
                    async_op=True,
                )

        myreq.req = req
        myreq.tensor = output
        myreq.wait_function = ReduceScatterV_Wait
        myreq.rsi = rsi
        ctx.myreq = myreq
        ctx.pg = pg

        return myreq.dummy_tensor

    @staticmethod
    def backward(ctx, *unused: Tensor) -> Tuple[Optional[Tensor], ...]:
        myreq = ctx.myreq
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        grad_input = myreq.tensor
        rsi = myreq.rsi
        if rsi.codecs is not None:
            grad_input = rsi.codecs.backward.decode(grad_input)
        # Make it equivalent to running on a single rank.
        if GRADIENT_DIVISION:
            grad_input.div_(dist.get_world_size(ctx.pg))
        myreq.tensor = None
        myreq.dummy_tensor = None
        return (None, None, None, grad_input)


class ReduceScatterV_Wait(Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        pg: dist.ProcessGroup,
        myreq: Request[Tensor],
        *dummy_tensor: Tensor,
    ) -> Tensor:
        assert myreq.req is not None
        myreq.req.wait()
        myreq.req = None
        # pyrefly: ignore[bad-assignment]
        output: torch.Tensor = myreq.tensor
        myreq.tensor = None

        ctx.myreq = myreq
        ctx.pg = pg

        rsi = myreq.rsi
        # pyrefly: ignore[missing-attribute]
        if rsi.codecs is not None:
            # pyrefly: ignore[missing-attribute]
            output = rsi.codecs.forward.decode(output)

        return output

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad_output: Tensor) -> Tuple[None, None, Tensor]:
        myreq = ctx.myreq
        rsi = myreq.rsi
        if rsi.codecs is not None:
            grad_output = rsi.codecs.backward.encode(grad_output)
        grad_input = grad_output.new_empty(rsi.total_input_size)

        if rsi.equal_splits:
            with record_function("## ReduceScatterV_bwd (all_gather) ##"):
                req = dist.all_gather_into_tensor(
                    grad_input,
                    grad_output.contiguous(),
                    group=ctx.pg,
                    async_op=True,
                )
        else:
            with record_function("## ReduceScatterV_bwd (all_gather_v) ##"):
                req = dist.all_gather(
                    list(torch.split(grad_input, rsi.input_splits)),
                    grad_output.contiguous(),
                    group=ctx.pg,
                    async_op=True,
                )
        myreq.req = req
        myreq.tensor = grad_input
        return (None, None, myreq.dummy_tensor)


class AllToAllSingle(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore[bad-override]
    def forward(
        ctx,
        input: Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
        group_name: str,
        group_size: int,
        gradient_division: bool,
    ) -> Tensor:
        ctx.output_split_sizes = input_split_sizes
        ctx.input_split_sizes = output_split_sizes
        ctx.group_name = group_name
        ctx.group_size = group_size
        ctx.gradient_division = gradient_division
        return torch.distributed._functional_collectives.all_to_all_single(
            input,
            output_split_sizes,
            input_split_sizes,
            # pyrefly: ignore[bad-argument-type]
            group_name,
        )

    @staticmethod
    # pyrefly: ignore[bad-override]
    def backward(ctx, grad):
        grad = torch.distributed._functional_collectives.all_to_all_single(
            grad,
            ctx.output_split_sizes,
            ctx.input_split_sizes,
            ctx.group_name,
        )
        if ctx.gradient_division:
            grad.div_(ctx.group_size)

        return grad, None, None, None, None, None


# torchrec::reduce_scatter_tensor
@torch.library.custom_op("torchrec::reduce_scatter_tensor", mutates_args=())
def reduce_scatter_tensor(
    input: Tensor,
    reduceOp: str,
    group_size: int,
    group_name: str,
    gradient_division: bool,
) -> Tensor:
    out = torch.ops._c10d_functional.reduce_scatter_tensor(
        input,
        reduceOp,
        group_size,
        group_name,
    )
    return torch.ops._c10d_functional.wait_tensor(out)


@torch.library.register_fake("torchrec::reduce_scatter_tensor")
def reduce_scatter_tensor_fake(
    input: Tensor,
    reduceOp: str,
    group_size: int,
    group_name: str,
    gradient_division: bool,
) -> Tensor:
    return torch.ops._c10d_functional.reduce_scatter_tensor(
        input,
        reduceOp,
        group_size,
        group_name,
    )


def reduce_scatter_tensor_setup_context(ctx, inputs, output) -> None:
    _, _, group_size, group_name, gradient_division = inputs
    ctx.group_size = group_size
    ctx.group_name = group_name
    ctx.gradient_division = gradient_division


def reduce_scatter_tensor_backward(ctx, grad):
    # TODO(ivankobzarev): Support codecs(quantization) on backward
    out = torch.ops._c10d_functional.all_gather_into_tensor(
        grad,
        ctx.group_size,
        ctx.group_name,
    )
    grad = torch.ops._c10d_functional.wait_tensor(out)
    if ctx.gradient_division:
        grad.div_(ctx.group_size)

    return grad, None, None, None, None


torch.library.register_autograd(
    "torchrec::reduce_scatter_tensor",
    reduce_scatter_tensor_backward,
    setup_context=reduce_scatter_tensor_setup_context,
)


# torchrec::all_gather_into_tensor
@torch.library.custom_op("torchrec::all_gather_into_tensor", mutates_args=())
def all_gather_into_tensor(
    shard: Tensor,
    gather_dim: int,
    group_size: int,
    group_name: str,
    gradient_division: bool,
) -> Tensor:
    out = torch.ops._c10d_functional.all_gather_into_tensor(
        shard, group_size, group_name
    )
    return torch.ops._c10d_functional.wait_tensor(out)


@torch.library.register_fake("torchrec::all_gather_into_tensor")
def all_gather_into_tensor_fake(
    shard: Tensor,
    gather_dim: int,
    group_size: int,
    group_name: str,
    gradient_division: bool,
) -> Tensor:
    return torch.ops._c10d_functional.all_gather_into_tensor(
        shard, group_size, group_name
    )


def all_gather_into_tensor_setup_context(ctx, inputs, output) -> None:
    _, gather_dim, group_size, group_name, gradient_division = inputs
    ctx.group_size = group_size
    ctx.group_name = group_name
    ctx.gradient_division = gradient_division


def all_gather_into_tensor_backward(ctx, grad):
    # TODO(ivankobzarev): Support codecs(quantization) on backward
    out = torch.ops._c10d_functional.reduce_scatter_tensor(
        grad,
        "sum",
        ctx.group_size,
        ctx.group_name,
    )
    grad = torch.ops._c10d_functional.wait_tensor(out)
    if ctx.gradient_division:
        grad.div_(ctx.group_size)

    return grad, None, None, None, None


torch.library.register_autograd(
    "torchrec::all_gather_into_tensor",
    all_gather_into_tensor_backward,
    setup_context=all_gather_into_tensor_setup_context,
)


@torch.library.custom_op("torchrec::_split_1d_cat_2d", mutates_args=())
def _split_1d_cat_2d_impl(t: torch.Tensor, dim0: int, dim1s: List[int]) -> torch.Tensor:
    torch._check_is_size(dim0)
    [torch._check_is_size(dim1) for dim1 in dim1s]
    splits: List[torch.Tensor] = t.split([dim0 * dim1 for dim1 in dim1s])
    return torch.cat(
        [s.reshape(dim0, dim1) for s, dim1 in zip(splits, dim1s)],
        dim=1,
    )


@torch.library.register_fake("torchrec::_split_1d_cat_2d")
def _split_1d_cat_2d_impl_abstract(
    t: torch.Tensor, dim0: int, dim1s: List[int]
) -> torch.Tensor:
    return t.new_empty([dim0, sum(dim1s)])


@torch.library.custom_op("torchrec::_split_1d_cat_2d_backward_impl", mutates_args=())
def _split_1d_cat_2d_backward_impl(
    grad: torch.Tensor, dim1s: List[int]
) -> torch.Tensor:
    splits = grad.split(dim1s, dim=1)
    return torch.cat([s.reshape(-1) for s in splits], dim=0)


@torch.library.register_fake("torchrec::_split_1d_cat_2d_backward_impl")
def _split_1d_cat_2d_backward_impl_fake(
    grad: torch.Tensor, dim1s: List[int]
) -> torch.Tensor:
    return grad.new_empty([grad.numel()])


def _split_1d_cat_2d_backward(ctx, grad):
    ret = torch.ops.torchrec._split_1d_cat_2d_backward_impl(grad, ctx.dim1s)
    return ret, None, None


def _split_1d_cat_2d_setup_context(ctx, inputs, output):
    (x, dim0, dim1s) = inputs
    ctx.dim1s = dim1s


torch.library.register_autograd(
    "torchrec::_split_1d_cat_2d",
    _split_1d_cat_2d_backward,
    setup_context=_split_1d_cat_2d_setup_context,
)
