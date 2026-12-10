#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""Flatten structured data to a list of tensors, rebuild it, and all-to-all it.

A "carrier" (dataclass of tensors / ``KeyedJaggedTensor`` / nested containers) is
flattened on the sender and rebuilt on the receiver from a known *example*
instance. :func:`input_dist` all-to-alls a list of carriers in two phases --
sizes and KJT host metadata over CPU/gloo, then bulk tensors over nccl -- both
async, returning a
:class:`~torchrec.distributed.types.LazyAwaitable`.
"""

import math
from collections import deque
from dataclasses import dataclass, fields, is_dataclass
from itertools import islice
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Generic,
    Iterator,
    List,
    Optional,
    Tuple,
    TypeVar,
)

import torch
import torch.distributed as dist
from torch.autograd.profiler import record_function
from torchrec.distributed.types import LazyAwaitable
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

T = TypeVar("T")


def _empty_on(
    stream: Optional[torch.Stream],
    numel: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if stream is None:
        return torch.empty(numel, dtype=dtype, device=device)
    with torch.get_device_module(device).stream(stream):
        return torch.empty(numel, dtype=dtype, device=device)


def _kjt_tensor_fields(kjt: KeyedJaggedTensor) -> List[Tuple[str, torch.Tensor]]:
    """The KJT's required tensor members in a fixed order.

    A KJT always has values and exactly one length representation (lengths *or*
    offsets). Weights and inverse indices are present only when the source KJT
    carries them. Variable-stride metadata is not a member here: it travels with
    the host-resident KJT metadata (:func:`_flatten_kjt_metadata`). Flatten and
    rebuild use this same order so they line up.
    """
    out: List[Tuple[str, torch.Tensor]] = [("values", kjt.values())]
    weights = kjt.weights_or_none()
    if weights is not None:
        out.append(("weights", weights))
    lengths = kjt.lengths_or_none()
    if lengths is not None:
        out.append(("lengths", lengths))
    else:
        out.append(("offsets", kjt.offsets()))
    inverse_indices = kjt.inverse_indices_or_none()
    if inverse_indices is not None:
        out.append(("inverse_indices", inverse_indices[1]))
    return out


def flatten_to_tensors(obj: Any) -> List[torch.Tensor]:
    """Collect every tensor in ``obj`` into a flat list (deterministic DFS order).

    Recurses through dataclasses, lists/tuples, and dicts (in field / iteration /
    key order), and expands each ``KeyedJaggedTensor`` into its tensor members
    (see :func:`_kjt_tensor_fields`). Non-tensor leaves are ignored.

    Args:
        obj: the structured value to flatten.

    Returns:
        List[torch.Tensor]: the tensors, in the order a matching ``example`` is
        walked by :func:`unflatten_from_tensors`.
    """
    out: List[torch.Tensor] = []
    _flatten(obj, out)
    return out


def _flatten_kjt_metadata(obj: Any, out: List[int]) -> None:
    """Collect source-specific KJT caches that must remain host resident."""
    if isinstance(obj, KeyedJaggedTensor):
        out.extend(obj.stride_per_key())
        out.extend(obj.length_per_key())
        stride_per_key_per_rank = obj.stride_per_key_per_rank_tensor_or_none()
        if stride_per_key_per_rank is not None:
            out.extend(stride_per_key_per_rank.flatten().tolist())
    elif is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            _flatten_kjt_metadata(getattr(obj, f.name), out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten_kjt_metadata(item, out)
    elif isinstance(obj, dict):
        for value in obj.values():
            _flatten_kjt_metadata(value, out)


def _flatten(obj: Any, out: List[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, KeyedJaggedTensor):
        for _name, tensor in _kjt_tensor_fields(obj):
            out.append(tensor)
    elif is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            _flatten(getattr(obj, f.name), out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten(item, out)
    elif isinstance(obj, dict):
        for value in obj.values():
            _flatten(value, out)
    # else: non-tensor leaf -> nothing to collect.


def unflatten_from_tensors(
    tensors: List[torch.Tensor],
    example: T,
    kjt_metadata: Optional[List[int]] = None,
) -> T:
    """Rebuild a value shaped like ``example`` from a flat list of tensors.

    ``tensors`` must be in the order :func:`flatten_to_tensors` produces for a
    value with the same structure as ``example``. Tensor (and KJT) slots are
    filled from ``tensors`` in order; every non-tensor part is copied from
    ``example``. Assumes dataclasses are constructible from their fields as
    keyword arguments.

    Args:
        tensors: the flattened tensors (e.g. received over the wire).
        example: a template instance defining the structure and non-tensor
            values.
        kjt_metadata: source-specific stride and length per key, if available.

    Returns:
        A new value of the same type/structure as ``example``.

    Raises:
        ValueError: if ``tensors`` or ``kjt_metadata`` does not match ``example``.
    """
    it = iter(tensors)
    metadata_length = len(kjt_metadata) if kjt_metadata is not None else 0
    metadata_it = iter(kjt_metadata) if kjt_metadata is not None else None
    result: T = _unflatten(example, it, metadata_it)
    remaining = sum(1 for _ in it)
    if remaining:
        raise ValueError(
            f"too many tensors for the example: {len(tensors)} given, "
            f"{len(tensors) - remaining} used"
        )
    if metadata_it is not None:
        remaining_metadata = sum(1 for _ in metadata_it)
        if remaining_metadata:
            raise ValueError(
                f"too much KJT metadata: {metadata_length} given, "
                f"{metadata_length - remaining_metadata} used"
            )
    return result


def _unflatten(
    example: Any,
    it: Iterator[torch.Tensor],
    metadata_it: Optional[Iterator[int]],
) -> Any:
    if isinstance(example, torch.Tensor):
        return _next(it)
    if isinstance(example, KeyedJaggedTensor):
        return _rebuild_kjt(example, it, metadata_it)
    if is_dataclass(example) and not isinstance(example, type):
        kwargs = {
            f.name: _unflatten(getattr(example, f.name), it, metadata_it)
            for f in fields(example)
        }
        return type(example)(**kwargs)
    if isinstance(example, tuple):
        values = [_unflatten(item, it, metadata_it) for item in example]
        # Preserve namedtuple type (constructed positionally) vs plain tuple.
        if hasattr(example, "_fields"):
            return type(example)(*values)
        return type(example)(values)
    if isinstance(example, list):
        return [_unflatten(item, it, metadata_it) for item in example]
    if isinstance(example, dict):
        return {
            key: _unflatten(value, it, metadata_it) for key, value in example.items()
        }
    # Non-tensor leaf: reuse the example's value.
    return example


def _rebuild_kjt(
    example: KeyedJaggedTensor,
    it: Iterator[torch.Tensor],
    metadata_it: Optional[Iterator[int]],
) -> KeyedJaggedTensor:
    parts: Dict[str, torch.Tensor] = {
        name: _next(it) for name, _tensor in _kjt_tensor_fields(example)
    }
    example_inverse_indices = example.inverse_indices_or_none()
    example_strides = example.stride_per_key_per_rank_tensor_or_none()
    stride_per_key: Optional[List[int]] = None
    length_per_key: Optional[List[int]] = None
    stride_per_key_per_rank: Optional[torch.Tensor] = None
    if metadata_it is not None:
        num_keys = len(example.keys())
        stride_per_key = [_next_metadata(metadata_it) for _ in range(num_keys)]
        length_per_key = [_next_metadata(metadata_it) for _ in range(num_keys)]
        if example_strides is not None:
            # Host resident, as the source holds it: stride_per_key_per_rank()
            # on a CUDA copy would sync the device.
            stride_per_key_per_rank = torch.tensor(
                [_next_metadata(metadata_it) for _ in range(example_strides.numel())],
                dtype=example_strides.dtype,
            ).view(example_strides.shape)
    elif example_strides is not None:
        raise ValueError(
            "rebuilding a variable-batch KeyedJaggedTensor needs its source's KJT "
            "metadata: its strides travel there, not as a tensor"
        )
    return KeyedJaggedTensor(
        keys=example.keys(),
        values=parts["values"],
        weights=parts.get("weights"),
        lengths=parts.get("lengths"),
        offsets=parts.get("offsets"),
        stride_per_key_per_rank=stride_per_key_per_rank,
        # Citrine C6: preserve the source's CPU-side metadata so consumers do
        # not derive it from received CUDA tensors with Tensor.tolist().
        stride_per_key=stride_per_key,
        length_per_key=length_per_key,
        inverse_indices=(
            (example_inverse_indices[0], parts["inverse_indices"])
            if example_inverse_indices is not None
            else None
        ),
    )


def _next(it: Iterator[torch.Tensor]) -> torch.Tensor:
    try:
        return next(it)
    except StopIteration:
        raise ValueError(
            "not enough tensors to reconstruct the example structure"
        ) from None


def _next_metadata(it: Iterator[int]) -> int:
    try:
        return next(it)
    except StopIteration:
        raise ValueError("not enough KJT metadata to reconstruct the example") from None


def split_dense_inputs(
    value: Any,
    batch_size: int,
    num_microbatches: int,
) -> List[Any]:
    r"""split_dense_inputs(value, batch_size, num_microbatches) -> List[Any]

    Split the batch-major tensors in a structured input for dense execution.

    Tensor leaves whose leading dimension equals ``batch_size`` are divided into
    exactly ``num_microbatches`` views. Other tensor and non-tensor leaves are
    shared. :class:`~torchrec.sparse.jagged_tensor.KeyedJaggedTensor` leaves are
    dropped because the sparse net has already consumed them.

    Args:
        value (Any): Structured whole-pass input.
        batch_size (int): Logical whole-pass batch size.
        num_microbatches (int): Number of dense microbatches.

    Returns:
        List[Any]: One dense input per microbatch. Sparse leaves may be replaced
            by ``None``.

    Raises:
        ValueError: If the batch size or microbatch count is invalid.
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must not be negative, got {batch_size}")
    if num_microbatches <= 0:
        raise ValueError(f"num_microbatches must be positive, got {num_microbatches}")
    if batch_size < num_microbatches:
        raise ValueError(
            f"batch_size {batch_size} cannot produce {num_microbatches} "
            "non-empty microbatches"
        )
    if batch_size % num_microbatches:
        raise ValueError(
            f"batch_size {batch_size} must divide evenly into "
            f"{num_microbatches} microbatches"
        )
    return _split_dense_inputs(value, batch_size, num_microbatches)


def _split_dense_inputs(obj: Any, batch_size: int, num_microbatches: int) -> List[Any]:
    if isinstance(obj, KeyedJaggedTensor):
        return [None] * num_microbatches
    if isinstance(obj, torch.Tensor):
        if obj.ndim > 0 and obj.shape[0] == batch_size:
            return list(torch.tensor_split(obj, num_microbatches, dim=0))
        return [obj] * num_microbatches
    if is_dataclass(obj) and not isinstance(obj, type):
        per_field = {
            field.name: _split_dense_inputs(
                getattr(obj, field.name), batch_size, num_microbatches
            )
            for field in fields(obj)
        }
        return [
            type(obj)(
                **{
                    name: field_values[index]
                    for name, field_values in per_field.items()
                }
            )
            for index in range(num_microbatches)
        ]
    if isinstance(obj, tuple):
        values = [
            _split_dense_inputs(item, batch_size, num_microbatches) for item in obj
        ]
        if hasattr(obj, "_fields"):
            return [
                type(obj)(*(item[index] for item in values))
                for index in range(num_microbatches)
            ]
        return [
            type(obj)(item[index] for item in values)
            for index in range(num_microbatches)
        ]
    if isinstance(obj, list):
        values = [
            _split_dense_inputs(item, batch_size, num_microbatches) for item in obj
        ]
        return [[item[index] for item in values] for index in range(num_microbatches)]
    if isinstance(obj, dict):
        values = {
            key: _split_dense_inputs(item, batch_size, num_microbatches)
            for key, item in obj.items()
        }
        return [
            {key: item[index] for key, item in values.items()}
            for index in range(num_microbatches)
        ]
    return [obj] * num_microbatches


def inplace_copy_to_gpu(
    source_tensors: List[torch.Tensor],
    destination_tensors: List[torch.Tensor],
    memcpy_stream: torch.Stream,
    wait_for_current_stream: bool = True,
) -> None:
    """Copy flattened CPU tensors into preallocated GPU tensors.

    By default the dedicated memcpy stream waits for the current stream, which
    allocated the destination storage, before issuing the nonblocking ``copy_``
    operations. Pass ``wait_for_current_stream=False`` only when the destination
    storage was allocated on ``memcpy_stream`` itself.

    The caller is responsible for making the consuming stream wait for
    ``memcpy_stream`` before reading the destination tensors.
    """
    device = destination_tensors[0].device
    device_module = torch.get_device_module(device)
    current_stream = device_module.current_stream(device)
    with record_function("## inplace_copy_to_gpu ##"):
        with device_module.stream(memcpy_stream):
            if wait_for_current_stream:
                memcpy_stream.wait_stream(current_stream)
            for destination, source in zip(destination_tensors, source_tensors):
                destination.copy_(source, non_blocking=True)


class _InputSizeAwaitable(LazyAwaitable[Tuple[List[List[int]], List[List[int]]]]):
    """Awaitable for the input-metadata all-to-all (:func:`input_size_dist`).

    ``wait()`` completes the async exchange and returns tensor sizes plus KJT
    host metadata for each source rank.
    """

    def __init__(
        self,
        flat_send: List[List[torch.Tensor]],
        send_kjt_metadata: List[List[int]],
        recv_slots: int,
        recv_kjt_metadata_slots: int,
        world_size: int,
        pg_gloo: dist.ProcessGroup,
        batch_id: int,
    ) -> None:
        super().__init__()
        self._recv_slots = recv_slots
        self._recv_kjt_metadata_slots = recv_kjt_metadata_slots
        self._batch_id = batch_id
        send_metadata = torch.tensor(
            [
                value
                for tensors, metadata in zip(flat_send, send_kjt_metadata)
                for value in [
                    *(tensor.shape[0] for tensor in tensors),
                    *metadata,
                ]
            ],
            dtype=torch.int64,
        )
        in_splits = [
            len(tensors) + len(metadata)
            for tensors, metadata in zip(flat_send, send_kjt_metadata)
        ]
        recv_metadata_slots = recv_slots + recv_kjt_metadata_slots
        out_splits = [recv_metadata_slots] * world_size
        self._recv_metadata = torch.empty(
            recv_metadata_slots * world_size, dtype=torch.int64
        )
        with record_function(f"## input_size_dist batch{batch_id} ##"):
            self._work = dist.all_to_all_single(
                self._recv_metadata,
                send_metadata,
                out_splits,
                in_splits,
                group=pg_gloo,
                async_op=True,
            )

    def _wait_impl(self) -> Tuple[List[List[int]], List[List[int]]]:
        with record_function(f"## input_size_dist wait batch{self._batch_id} ##"):
            if self._work is not None:
                self._work.wait()
            width = self._recv_slots + self._recv_kjt_metadata_slots
            # Flat on the wire, [source rank][slot] to the caller.
            rows = self._recv_metadata.view(-1, width).tolist()
            return (
                [row[: self._recv_slots] for row in rows],
                [row[self._recv_slots :] for row in rows],
            )


class _InputDataAwaitable(LazyAwaitable[List[T]]):
    """Awaitable for the bulk tensor all-to-all (:func:`input_data_dist`).

    ``wait()`` orders the caller's current stream after ``pp_data_dist_stream``,
    slices each fused receive buffer back into its tensor slots, then regroups
    them per source rank and reconstructs each carrier from ``example``.
    """

    def __init__(
        self,
        out_bufs: List[torch.Tensor],
        in_bufs: List[torch.Tensor],
        out_splits_by_bucket: List[List[int]],
        in_splits_by_bucket: List[List[int]],
        bucket_slots: List[List[int]],
        recv_sizes: List[List[int]],
        recv_kjt_metadata: List[List[int]],
        row_elems: List[int],
        trailing: List[Tuple[int, ...]],
        example: T,
        world_size: int,
        num_tensors: int,
        device: torch.device,
        pg_nccl: dist.ProcessGroup,
        pp_data_dist_stream: torch.Stream,
        batch_id: int,
    ) -> None:
        super().__init__()
        device_module = torch.get_device_module(device)
        data_done_event = device_module.Event()
        with device_module.stream(pp_data_dist_stream):
            for out_buf, in_buf, out_splits, in_splits in zip(
                out_bufs,
                in_bufs,
                out_splits_by_bucket,
                in_splits_by_bucket,
            ):
                with record_function(
                    f"## input_data_dist batch{batch_id} {out_buf.dtype} ##"
                ):
                    dist.all_to_all_single(
                        out_buf,
                        in_buf,
                        out_splits,
                        in_splits,
                        group=pg_nccl,
                        async_op=False,
                    )
            data_done_event.record(pp_data_dist_stream)
        # The send buffers come from the memcpy stream's pool; the allocator must
        # not reuse them while the collectives still read them.
        for in_buf in in_bufs:
            in_buf.record_stream(pp_data_dist_stream)

        self._out_bufs = out_bufs
        # Held only to keep the send buffers alive until the collectives complete.
        self._in_bufs = in_bufs
        self._bucket_slots = bucket_slots
        self._recv_sizes = recv_sizes
        self._recv_kjt_metadata = recv_kjt_metadata
        self._row_elems = row_elems
        self._trailing = trailing
        self._example = example
        self._world_size = world_size
        self._num_tensors = num_tensors
        self._batch_id = batch_id
        self._device = device
        self._data_done_event = data_done_event

    def _wait_impl(self) -> List[T]:
        with record_function(f"## input_data_dist wait batch{self._batch_id} ##"):
            current_stream = torch.get_device_module(self._device).current_stream(
                self._device
            )
            current_stream.wait_event(self._data_done_event)
            # The receive buffers come from the data-distribution stream's pool,
            # and the received carriers are views read on this stream.
            for out_buf in self._out_bufs:
                out_buf.record_stream(current_stream)
            # recv_slot[(k, i)] = slot k of the carrier received from rank i. Each
            # fused buffer is laid out source-major then slot-major, matching the
            # destination-major / slot-major send layout in input_data_dist.
            recv_slot: Dict[Tuple[int, int], torch.Tensor] = {}
            for buf, slots in zip(self._out_bufs, self._bucket_slots):
                pos = 0
                for i in range(self._world_size):
                    for k in slots:
                        rows = self._recv_sizes[i][k]
                        n = rows * self._row_elems[k]
                        recv_slot[(k, i)] = buf[pos : pos + n].view(
                            rows, *self._trailing[k]
                        )
                        pos += n
            recv: List[T] = []
            for i in range(self._world_size):
                recv_tensors = [recv_slot[(k, i)] for k in range(self._num_tensors)]
                recv.append(
                    unflatten_from_tensors(
                        recv_tensors,
                        self._example,
                        self._recv_kjt_metadata[i],
                    )
                )
            return recv


def input_size_dist(
    send: List[T],
    example: T,
    pg_gloo: dist.ProcessGroup,
    device: torch.device,
    memcpy_stream: torch.Stream,
    batch_id: int = 0,
) -> Tuple[
    List[torch.Tensor],
    List[List[int]],
    _InputSizeAwaitable,
    List[torch.Tensor],
    List[torch.dtype],
    Any,
]:
    """Flatten and copy the input, then exchange host metadata.

    ``send`` must have one carrier per rank in ``pg_gloo``. Each carrier is
    flattened and grouped by dtype. One fused GPU input buffer is allocated per
    dtype on ``memcpy_stream``, and the CPU tensors are copied directly into views
    of those buffers on that stream. CPU dim-0 sizes and source-specific KJT stride/length
    caches are exchanged asynchronously over gloo while that copy is in flight.

    Only each tensor's dim-0 size varies; trailing dims and dtype are fixed per
    slot and recovered from ``example`` in :func:`input_data_dist`.

    Args:
        send: one carrier per destination rank; ``send[j]`` goes to rank ``j``.
        example: template carrier defining the received structure and tensor slots.
        pg_gloo: a gloo process group used only for the tiny size exchange.
        device: CUDA device for the copied input tensors.
        memcpy_stream: dedicated stream for the CPU-to-GPU copy.
        batch_id: identifier for this input batch, used only to tag the profiler
            ranges (``## input_size_dist batch{batch_id} ##``).

    Returns:
        The fused GPU input buffers, their per-destination split sizes, the
        metadata-exchange awaitable, flattened example tensors, the common
        dtype-bucket order, and copy-completion event consumed by
        :func:`input_data_dist`.

    Raises:
        ValueError: if ``device`` is not CUDA or ``len(send)`` does not match the
            group size.
    """
    if device.type != "cuda":
        raise ValueError(f"input_size_dist requires a CUDA device, got {device}")
    source_flat_send = _flatten_send(send, pg_gloo)
    in_bufs, in_splits_by_bucket, bucket_dtypes, copy_done_event = (
        copy_inputs_to_device(source_flat_send, device, memcpy_stream)
    )
    size_awaitable, example_flat = start_input_size_exchange(
        send, source_flat_send, example, pg_gloo, batch_id
    )
    return (
        in_bufs,
        in_splits_by_bucket,
        size_awaitable,
        example_flat,
        bucket_dtypes,
        copy_done_event,
    )


def _flatten_send(
    send: List[T], pg_gloo: dist.ProcessGroup
) -> List[List[torch.Tensor]]:
    world_size = dist.get_world_size(pg_gloo)
    if len(send) != world_size:
        raise ValueError(
            f"expected one carrier per rank: got {len(send)} for world size "
            f"{world_size}"
        )
    return [flatten_to_tensors(item) for item in send]


def start_input_size_exchange(
    send: List[T],
    source_flat_send: List[List[torch.Tensor]],
    example: T,
    pg_gloo: dist.ProcessGroup,
    batch_id: int = 0,
) -> Tuple[_InputSizeAwaitable, List[torch.Tensor]]:
    """Start, unwaited, the gloo exchange of ``send``'s sizes and KJT host metadata.

    Returns:
        The size awaitable and the flattened example tensors.
    """
    send_kjt_metadata: List[List[int]] = []
    for item in send:
        metadata: List[int] = []
        _flatten_kjt_metadata(item, metadata)
        send_kjt_metadata.append(metadata)
    example_kjt_metadata: List[int] = []
    _flatten_kjt_metadata(example, example_kjt_metadata)
    example_flat = flatten_to_tensors(example)
    awaitable = _InputSizeAwaitable(
        source_flat_send,
        send_kjt_metadata,
        len(example_flat),
        len(example_kjt_metadata),
        dist.get_world_size(pg_gloo),
        pg_gloo,
        batch_id,
    )
    return awaitable, example_flat


def copy_inputs_to_device(
    source_flat_send: List[List[torch.Tensor]],
    device: torch.device,
    memcpy_stream: torch.Stream,
) -> Tuple[List[torch.Tensor], List[List[int]], List[torch.dtype], Any]:
    """Copy the flattened send set into fused GPU buffers on ``memcpy_stream``.

    Returns:
        The fused buffers, their per-destination split sizes, the dtype-bucket
        order, and the copy-completion event.
    """
    # The send buffers come from the memcpy stream's pool, so a copy from the host
    # need not wait for the current stream, which may be queued behind work the
    # input never reads (e.g. an optimizer tail). Inputs already on the device were
    # written on the current stream, e.g. by a nonblocking move when the batch was
    # read, so their copy waits for it.
    (
        in_bufs,
        in_splits_by_bucket,
        source_tensors,
        destination_tensors,
        bucket_dtypes,
    ) = prepare_input_buffers(
        source_flat_send,
        device,
        alloc_stream=memcpy_stream,
    )
    on_device = [tensor for tensor in source_tensors if tensor.is_cuda]
    inplace_copy_to_gpu(
        source_tensors,
        destination_tensors,
        memcpy_stream,
        wait_for_current_stream=bool(on_device),
    )
    for tensor in on_device:
        tensor.record_stream(memcpy_stream)
    copy_done_event = torch.get_device_module(device).Event()
    copy_done_event.record(memcpy_stream)
    return in_bufs, in_splits_by_bucket, bucket_dtypes, copy_done_event


def prepare_input_buffers(
    source_flat_send: List[List[torch.Tensor]],
    device: torch.device,
    alloc_stream: Optional[torch.Stream] = None,
) -> Tuple[
    List[torch.Tensor],
    List[List[int]],
    List[torch.Tensor],
    List[torch.Tensor],
    List[torch.dtype],
]:
    """Allocate fused GPU input buffers and views for direct CPU-to-GPU copy.

    Returns the fused buffers, their per-destination split sizes, CPU source
    tensors, matching GPU destination views, and the deterministic dtype order.
    The dtype union comes from every destination carrier because different
    pipeline stages can have different input schemas. The buffers are allocated
    on ``alloc_stream`` when given, otherwise on the current stream.
    """
    send_slots: List[Dict[torch.dtype, List[int]]] = []
    for tensors in source_flat_send:
        by_dtype: Dict[torch.dtype, List[int]] = {}
        for k, tensor in enumerate(tensors):
            by_dtype.setdefault(tensor.dtype, []).append(k)
        send_slots.append(by_dtype)
    # Every rank builds the complete destination send set from the same model
    # schema, so the dtype union is common across the cascade. Sorting that union
    # gives every rank the same collective order even when destination schemas
    # use different dtype subsets.
    bucket_dtypes = sorted({dtype for slots in send_slots for dtype in slots}, key=str)

    in_bufs: List[torch.Tensor] = []
    in_splits_by_bucket: List[List[int]] = []
    source_tensors: List[torch.Tensor] = []
    destination_tensors: List[torch.Tensor] = []
    for dtype in bucket_dtypes:
        in_splits = [
            sum(source_flat_send[j][k].numel() for k in send_slots[j].get(dtype, []))
            for j in range(len(source_flat_send))
        ]
        in_buf = _empty_on(alloc_stream, sum(in_splits), dtype, device)
        pos = 0
        for j, tensors in enumerate(source_flat_send):
            for k in send_slots[j].get(dtype, []):
                source = tensors[k]
                next_pos = pos + source.numel()
                source_tensors.append(source)
                destination_tensors.append(in_buf[pos:next_pos].view(source.shape))
                pos = next_pos
        in_bufs.append(in_buf)
        in_splits_by_bucket.append(in_splits)

    return (
        in_bufs,
        in_splits_by_bucket,
        source_tensors,
        destination_tensors,
        bucket_dtypes,
    )


def prepare_output_buffers(
    recv_sizes: List[List[int]],
    example_flat: List[torch.Tensor],
    bucket_dtypes: List[torch.dtype],
    device: torch.device,
    alloc_stream: Optional[torch.Stream] = None,
) -> Tuple[
    Dict[torch.dtype, List[int]],
    List[torch.Tensor],
    List[List[int]],
    List[int],
]:
    """Allocate fused receive buffers and their per-source split sizes.

    The buffers are allocated on ``alloc_stream`` when given, otherwise on the
    current stream.
    """
    world_size = len(recv_sizes)
    row_elems = [math.prod(tensor.shape[1:]) for tensor in example_flat]
    # Retain empty local buckets so a receiver with no slots of a dtype still
    # participates in the matching all-to-all with zero-length splits.
    slots_by_dtype: Dict[torch.dtype, List[int]] = {
        dtype: [] for dtype in bucket_dtypes
    }
    for k, tensor in enumerate(example_flat):
        slots_by_dtype[tensor.dtype].append(k)

    out_bufs: List[torch.Tensor] = []
    out_splits_by_bucket: List[List[int]] = []
    for dtype, slots in slots_by_dtype.items():
        out_splits = [
            sum(recv_sizes[i][k] * row_elems[k] for k in slots)
            for i in range(world_size)
        ]
        out_bufs.append(_empty_on(alloc_stream, sum(out_splits), dtype, device))
        out_splits_by_bucket.append(out_splits)

    return (
        slots_by_dtype,
        out_bufs,
        out_splits_by_bucket,
        row_elems,
    )


def input_data_dist(
    in_bufs: List[torch.Tensor],
    in_splits_by_bucket: List[List[int]],
    recv_sizes: List[List[int]],
    example: T,
    example_flat: List[torch.Tensor],
    bucket_dtypes: List[torch.dtype],
    pg_nccl: dist.ProcessGroup,
    pp_data_dist_stream: torch.Stream,
    copy_done_event: Any,
    batch_id: int = 0,
    recv_kjt_metadata: Optional[List[List[int]]] = None,
) -> LazyAwaitable[List[T]]:
    """Launch CUDA input-data distribution and return its awaitable.

    Receive buffers are allocated from the exchanged sizes, on
    ``pp_data_dist_stream``. The collectives use the fused input buffers prepared
    by :func:`input_size_dist` and are enqueued on ``pp_data_dist_stream`` after
    the CPU-to-GPU copy; ``copy_done_event`` must cover everything that produced
    ``in_bufs``, since this stream does not wait for the current stream. Received
    KJTs retain their
    source-specific host metadata so downstream sparse input distribution does
    not recover it from CUDA tensors.
    """
    device = in_bufs[0].device
    world_size = len(recv_sizes)
    num_tensors = len(example_flat)
    trailing = [tuple(tensor.shape[1:]) for tensor in example_flat]
    if recv_kjt_metadata is None:
        example_kjt_metadata: List[int] = []
        _flatten_kjt_metadata(example, example_kjt_metadata)
        recv_kjt_metadata = [example_kjt_metadata] * world_size

    with record_function(f"## input_data_dist batch{batch_id} ##"):
        (
            buckets,
            out_bufs,
            out_splits_by_bucket,
            row_elems,
        ) = prepare_output_buffers(
            recv_sizes,
            example_flat,
            bucket_dtypes,
            device,
            alloc_stream=pp_data_dist_stream,
        )

    bucket_slots = list(buckets.values())

    # The receive buffers come from this stream's pool, so only the copy is awaited.
    pp_data_dist_stream.wait_event(copy_done_event)

    return _InputDataAwaitable(
        out_bufs,
        in_bufs,
        out_splits_by_bucket,
        in_splits_by_bucket,
        bucket_slots,
        recv_sizes,
        recv_kjt_metadata,
        row_elems,
        trailing,
        example,
        world_size,
        num_tensors,
        device,
        pg_nccl,
        pp_data_dist_stream,
        batch_id,
    )


def input_dist(
    send: List[T],
    example: T,
    pg_gloo: dist.ProcessGroup,
    pg_nccl: dist.ProcessGroup,
    device: torch.device,
    memcpy_stream: torch.Stream,
    pp_data_dist_stream: torch.Stream,
    batch_id: int = 0,
) -> LazyAwaitable[List[T]]:
    """All-to-all a list of structured carriers: one per rank in, one per rank out.

    Chains :func:`input_size_dist` (size metadata over gloo) and
    :func:`input_data_dist` (bulk tensor data over nccl). ``send[j]`` is delivered
    to rank ``j``; the returned awaitable's ``wait()`` yields ``recv[i]`` -- the
    carrier from rank ``i``.

    The size exchange is awaited here because its result lays out the data
    collectives. The data all-to-alls are then enqueued on ``pp_data_dist_stream``
    and returned as a :class:`LazyAwaitable` so the caller can overlap work before
    ``wait()`` establishes the stream dependency.

    Args:
        send: one carrier per destination rank; ``send[j]`` goes to rank ``j``.
        example: template carrier defining structure, dtypes, and non-tensor parts.
        pg_gloo: gloo group for the size-metadata exchange.
        pg_nccl: nccl group for the tensor-data exchange.
        batch_id: identifier for this input batch, threaded to both phases to tag
            the profiler ranges.
        device: CUDA device for the input and data collectives.
        memcpy_stream: dedicated stream for the CPU-to-GPU copy.
        pp_data_dist_stream: dedicated stream for the tensor-data all-to-alls.

    Returns:
        A :class:`LazyAwaitable` whose ``wait()`` yields ``recv`` with ``recv[i]``
        the carrier received from rank ``i``.
    """
    (
        in_bufs,
        in_splits_by_bucket,
        size_awaitable,
        example_flat,
        bucket_dtypes,
        copy_done_event,
    ) = input_size_dist(send, example, pg_gloo, device, memcpy_stream, batch_id)
    recv_sizes, recv_kjt_metadata = size_awaitable.wait()
    return input_data_dist(
        in_bufs,
        in_splits_by_bucket,
        recv_sizes,
        example,
        example_flat,
        bucket_dtypes,
        pg_nccl,
        pp_data_dist_stream,
        copy_done_event,
        batch_id,
        recv_kjt_metadata,
    )


@dataclass
class _Round(Generic[T]):
    """One input-distribution round opened ahead of its pass.

    Opened with its size exchange issued, then staged (copied to the device),
    then launched (data all-to-all enqueued). Each step runs once.
    """

    send: List[T]
    batch_id: int
    source_flat_send: List[List[torch.Tensor]]
    sizes: _InputSizeAwaitable
    example_flat: List[torch.Tensor]
    staged: Optional[
        Tuple[List[torch.Tensor], List[List[int]], List[torch.dtype], Any]
    ] = None
    data: Optional[LazyAwaitable[List[T]]] = None


class InputDistDriver(Generic[T]):
    """Feeds a pipeline schedule with carriers produced by :func:`input_dist`.

    Every dataloader batch is transported whole; this driver never splits it.
    Ordinary schedules interpret a carrier as one microbatch, while
    :class:`~torchrec.distributed.maglev.pipeline.MaglevRail` interprets it as a
    whole pass. One :func:`input_dist` round over a cascade yields one carrier
    per stage. A schedule asks for ``n`` carriers, which need not match the round
    size, so the driver buffers whole rounds in a FIFO.

    * more microbatches than stages (8 wanted, 4 stages) -> 2 rounds per pass;
    * fewer (8 wanted, 16 stages) -> one round every other pass, drained ``n``
      at a time.

    .. warning::
        :func:`input_dist` is a collective over the cascade, so **every rank in
        that cascade must run the same number of rounds**. The refill count here
        is a deterministic function of ``(queue length, open rounds, n)`` and both
        start empty everywhere, which is what keeps them in lock-step. Never make a
        refill depend on rank-local data -- a stage that decides to fetch one
        extra round hangs the whole cascade.

    Args:
        pg_gloo: group for the size-metadata exchange.
        pg_nccl: group for the tensor-data exchange. Usually the same handle: a
            group created on a ``cpu:gloo,cuda:nccl`` job dispatches by tensor
            device, so one handle drives both phases.
        self_index: this rank's own position in the cascade -- the entry it sends
            to itself, used as the reconstruction template since everything it
            receives has that same structure.

    Example::

        driver = InputDistDriver(pg, pg, self_index=stage_index)
        # make_send_set(batch): one carrier per stage, from one raw batch.
        microbatches = driver.take(lambda: make_send_set(next(dataloader_iter)), n=8)
    """

    def __init__(
        self,
        pg_gloo: dist.ProcessGroup,
        pg_nccl: dist.ProcessGroup,
        self_index: int,
    ) -> None:
        self._pg_gloo = pg_gloo
        self._pg_nccl = pg_nccl
        self._self_index = self_index
        self._queue: Deque[T] = deque()
        # Rounds opened by prepare(), oldest first, not yet waited.
        self._rounds: Deque[_Round[T]] = deque()
        self._device: Optional[torch.device] = None
        self._memcpy_stream: Optional[torch.Stream] = None
        self._pp_data_dist_stream: Optional[torch.Stream] = None
        # Monotonic round counter, tagging the profiler ranges.
        self._batch_id = 0
        # Carriers per round: the cascade's size, learned from the first round.
        self._round_size: Optional[int] = None

    def set_device(self, device: torch.device) -> None:
        """Create the copy and data-distribution streams for future exchanges."""
        if device.type != "cuda":
            raise ValueError(f"InputDistDriver requires a CUDA device, got {device}")
        self._device = device
        self._memcpy_stream = torch.get_device_module(device).Stream()
        self._pp_data_dist_stream = torch.get_device_module(device).Stream()

    @property
    def pending(self) -> int:
        """Carriers already received and not yet handed out."""
        return len(self._queue)

    def exchange(self, send: List[T]) -> LazyAwaitable[List[T]]:
        """Run one all-to-all round, unwaited.

        Args:
            send: one carrier per rank of the cascade; ``send[j]`` goes to rank
                ``j``.

        Returns:
            LazyAwaitable[List[T]]: ``wait()`` yields one carrier from each rank,
            all destined here. Returned unwaited so the caller can overlap work.
        """
        batch_id = self._batch_id
        self._batch_id += 1
        self._round_size = len(send)
        device, memcpy_stream, pp_data_dist_stream = self._streams()
        return input_dist(
            send,
            send[self._self_index],
            pg_gloo=self._pg_gloo,
            pg_nccl=self._pg_nccl,
            batch_id=batch_id,
            device=device,
            memcpy_stream=memcpy_stream,
            pp_data_dist_stream=pp_data_dist_stream,
        )

    def _streams(self) -> Tuple[torch.device, torch.Stream, torch.Stream]:
        device = self._device
        if device is None:
            raise ValueError("call set_device() before input distribution")
        memcpy_stream = self._memcpy_stream
        pp_data_dist_stream = self._pp_data_dist_stream
        if memcpy_stream is None or pp_data_dist_stream is None:
            raise ValueError("CUDA input distribution streams are not initialized")
        return device, memcpy_stream, pp_data_dist_stream

    def open_round(self, send: List[T]) -> _Round[T]:
        """Start ``send``'s size exchange, unwaited, as a new round."""
        batch_id = self._batch_id
        self._batch_id += 1
        self._round_size = len(send)
        source_flat_send = _flatten_send(send, self._pg_gloo)
        sizes, example_flat = start_input_size_exchange(
            send, source_flat_send, send[self._self_index], self._pg_gloo, batch_id
        )
        return _Round(send, batch_id, source_flat_send, sizes, example_flat)

    def stage_round(self, round_: _Round[T]) -> None:
        """Copy a round's send set to the device, once."""
        if round_.staged is not None:
            return
        device, memcpy_stream, _ = self._streams()
        round_.staged = copy_inputs_to_device(
            round_.source_flat_send, device, memcpy_stream
        )

    def launch_round(self, round_: _Round[T]) -> LazyAwaitable[List[T]]:
        """Enqueue a staged round's data all-to-all, once, and return its awaitable.

        Waits for the round's size exchange, which has completed already when
        every rank of the cascade opened the round a pass earlier.
        """
        if round_.data is not None:
            return round_.data
        staged = round_.staged
        if staged is None:
            raise ValueError(f"round {round_.batch_id} is launched before it is staged")
        _, _, pp_data_dist_stream = self._streams()
        in_bufs, in_splits_by_bucket, bucket_dtypes, copy_done_event = staged
        recv_sizes, recv_kjt_metadata = round_.sizes.wait()
        round_.data = input_data_dist(
            in_bufs,
            in_splits_by_bucket,
            recv_sizes,
            round_.send[self._self_index],
            round_.example_flat,
            bucket_dtypes,
            self._pg_nccl,
            pp_data_dist_stream,
            copy_done_event,
            round_.batch_id,
            recv_kjt_metadata,
        )
        return round_.data

    def _plan(self, n: int) -> Tuple[int, int, int]:
        """What :meth:`prepare` does for ``n``: how many open rounds it stages,
        how many it opens and stages, and how many it opens ahead."""
        if n <= 0:
            raise ValueError(f"carrier count must be positive, got {n}")
        staged = len(self._queue)
        to_stage = 0
        for round_ in self._rounds:
            if staged >= n:
                break
            to_stage += 1
            staged += len(round_.send)
        ahead = sum(len(r.send) for r in islice(self._rounds, to_stage, None))
        if staged >= n and staged + ahead >= 2 * n:
            return to_stage, 0, 0
        round_size = self._round_size
        if round_size is None:
            # No round has run through this driver yet, so nothing sizes new ones.
            return to_stage, 0, 0
        open_staged = max(0, -(-(n - staged) // round_size))
        covered = staged + open_staged * round_size + ahead
        open_ahead = max(0, -(-(2 * n - covered) // round_size))
        return to_stage, open_staged, open_ahead

    def opens_needed(self, n: int) -> int:
        """How many times :meth:`prepare` will call ``next_send`` for ``n``."""
        _, open_staged, open_ahead = self._plan(n)
        return open_staged + open_ahead

    def prepare(self, next_send: Callable[[], List[T]], n: int) -> None:
        """Stage the rounds the next ``take(n)`` needs, and open the next take's.

        The rounds the next take needs are copied to the device, opening any not
        yet open; the rounds the take after it needs are opened, so their size
        exchange completes a pass ahead of their :meth:`launch`. Every rank of the
        cascade must call it in the same order relative to :meth:`launch` and
        :meth:`take`, though not at the same point of its schedule: the counts
        stay a deterministic function of ``(queue length, open rounds, n)``,
        and :meth:`opens_needed` says beforehand how many sends it reads.

        Args:
            next_send: as :meth:`take`.
            n: the carrier count each later :meth:`take` asks for.
        """
        to_stage, open_staged, open_ahead = self._plan(n)
        for round_ in list(islice(self._rounds, to_stage)):
            self.stage_round(round_)
        for _ in range(open_staged):
            round_ = self.open_round(next_send())
            self._rounds.append(round_)
            self.stage_round(round_)
        for _ in range(open_ahead):
            self._rounds.append(self.open_round(next_send()))

    def launch(self) -> None:
        """Enqueue the data all-to-all of every staged round, unwaited."""
        for round_ in self._rounds:
            if round_.staged is not None:
                self.launch_round(round_)

    def take(self, next_send: Callable[[], List[T]], n: int) -> List[T]:
        """Hand out ``n`` carriers, running whole rounds as needed.

        Open rounds are drained first, in order, staging and launching any that
        :meth:`prepare` and :meth:`launch` did not.

        Args:
            next_send: produces one round's send set (one carrier per rank of the
                cascade). Called once per round, and only when the queue runs
                dry, so a caller reading a dataloader consumes exactly one batch
                per round.
            n: how many carriers to return.

        Returns:
            List[T]: ``n`` carriers for this rank; the remainder of the last
            round stays queued for the next call.
        """
        if n <= 0:
            raise ValueError(f"carrier count must be positive, got {n}")
        while len(self._queue) < n:
            if self._rounds:
                round_ = self._rounds[0]
                self.stage_round(round_)
                data = self.launch_round(round_)
                self._rounds.popleft()
                self._queue.extend(data.wait())
            else:
                self._queue.extend(self.exchange(next_send()).wait())
        # Oldest first: the remainder of the last round stays queued for the
        # next call.
        return [self._queue.popleft() for _ in range(n)]
