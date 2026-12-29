#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import os
import unittest
from types import SimpleNamespace
from typing import Any, Callable, cast, Dict, List, Optional, Tuple
from unittest.mock import patch

import torch
import torch.distributed as dist
import torchrec.distributed.comm_ops as comm_ops
from fbgemm_gpu.split_embedding_configs import SparseType
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs,
    QCommsConfig,
)
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.types import QuantizedCommCodec, QuantizedCommCodecs
from torchrec.distributed.utils import none_throws

_MX4_GROUP_SIZE = 8
_PADDING_FLAGS_ON = {
    "TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "1",
    "TORCHREC_ENABLE_MX4_PADDING": "1",
}
_SPLIT_PADDING_FLAG = "TORCHREC_ENABLE_FP8_ROWWISE_SPLIT_PADDING"
_SPLIT_PADDING_ON = {_SPLIT_PADDING_FLAG: "1"}
_PRECISIONS = (
    CommType.FP32,
    CommType.FP16,
    CommType.BF16,
    CommType.FP8,
    CommType.MX4,
)
_SPLITS = ([], [0, 256], [1, 257], [108, 180, 96])


def _codec(precision: CommType) -> Any:
    return get_qcomm_codecs(
        QCommsConfig(
            forward_precision=precision,
            backward_precision=precision,
            fp8_quantize_dim=256 if precision == CommType.FP8 else None,
            fp8_quantize_dim_bwd=256 if precision == CommType.FP8 else None,
            mx4_quantize_dim=_MX4_GROUP_SIZE if precision == CommType.MX4 else None,
            mx4_quantize_dim_bwd=(
                _MX4_GROUP_SIZE if precision == CommType.MX4 else None
            ),
        )
    ).backward


def _fp8_only_padded_splits(
    codec: Any, qcomm_ctx: Any, splits: List[int]
) -> Optional[List[int]]:
    """The helper as it was before MX4 support (`_fp8_rowwise_padded_splits`)."""
    if (
        not bool(int(os.environ.get("TORCHREC_ENABLE_FP8_ROWWISE_PADDING", 0)))
        or qcomm_ctx is None
        or getattr(qcomm_ctx, "row_dim", -1) <= 0
        or getattr(codec, "_comm_precision", None) != SparseType.FP8
    ):
        return None
    row_dim = qcomm_ctx.row_dim
    padded = [split + (row_dim - split % row_dim) % row_dim for split in splits]
    return padded if padded != splits else None


def _padded_splits(
    codec: Any, qcomm_ctx: Any, splits: List[int]
) -> Optional[List[int]]:
    alignment = comm_ops._qcomm_split_alignment(codec, qcomm_ctx, allow_mx4=True)
    return comm_ops._qcomm_padded_splits(splits, alignment)


class _NoPrecisionAccess:
    @property
    def _comm_precision(self) -> Any:
        raise AssertionError("Disabled padding must not inspect codec precision")


class TestQCommPaddedSplits(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        # These tests exercise the legacy flag, so the split flag must be unset.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(_SPLIT_PADDING_FLAG, None)

    def _padded(
        self, precision: CommType, splits: List[int], mx4: str, fp8: str
    ) -> Optional[List[int]]:
        codec = _codec(precision)
        env = {
            "TORCHREC_ENABLE_MX4_PADDING": mx4,
            "TORCHREC_ENABLE_FP8_ROWWISE_PADDING": fp8,
        }
        with patch.dict(os.environ, env):
            return _padded_splits(codec, codec.create_context(), splits)

    def test_matches_fp8_only_helper_unless_mx4_padding_applies(self) -> None:
        for precision, fp8, mx4, use_context, splits in itertools.product(
            _PRECISIONS, ("0", "1"), ("0", "1"), (False, True), _SPLITS
        ):
            codec = _codec(precision)
            context = codec.create_context() if use_context else None
            env = {
                "TORCHREC_ENABLE_FP8_ROWWISE_PADDING": fp8,
                "TORCHREC_ENABLE_MX4_PADDING": mx4,
            }
            with (
                patch.dict(os.environ, env),
                self.subTest(
                    precision=precision,
                    fp8=fp8,
                    mx4=mx4,
                    context=use_context,
                    splits=splits,
                ),
            ):
                expected = _fp8_only_padded_splits(codec, context, splits)
                if mx4 == "1" and precision == CommType.MX4 and context is not None:
                    self.assertIsNone(expected)
                    rounded = [s + -s % _MX4_GROUP_SIZE for s in splits]
                    expected = rounded if rounded != splits else None
                self.assertEqual(_padded_splits(codec, context, splits), expected)

    def test_mx4_flag_pads_misaligned_splits(self) -> None:
        self.assertEqual(
            self._padded(CommType.MX4, [108, 180, 0, 96], mx4="1", fp8="0"),
            [112, 184, 0, 96],
        )

    def test_mx4_uses_group_size_instead_of_row_dim(self) -> None:
        codec = _codec(CommType.MX4)
        context = codec.create_context()
        context.row_dim = 16
        with patch.dict(os.environ, _PADDING_FLAGS_ON):
            self.assertEqual(_padded_splits(codec, context, [9]), [16])
            self.assertEqual(_padded_splits(codec, context, [4]), [8])
            self.assertEqual(
                comm_ops._qcomm_split_alignment(codec, context, allow_mx4=False), 0
            )

    def test_mx4_aligned_splits_are_unchanged(self) -> None:
        self.assertIsNone(self._padded(CommType.MX4, [96, 160, 0], mx4="1", fp8="0"))

    def test_mx4_padding_is_off_by_default(self) -> None:
        codec = _codec(CommType.MX4)
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "TORCHREC_ENABLE_MX4_PADDING",
                "TORCHREC_ENABLE_FP8_ROWWISE_PADDING",
            )
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertIsNone(_padded_splits(codec, codec.create_context(), [108]))

    def test_split_padding_rejects_fp8_row_dim_not_a_multiple_of_four(self) -> None:
        codec = _RecordingCodec()
        context = SimpleNamespace(row_dim=6)
        with patch.dict(os.environ, {_SPLIT_PADDING_FLAG: "1"}):
            with self.assertRaisesRegex(ValueError, "multiple of 4, got 6"):
                comm_ops._qcomm_split_alignment(codec, context, allow_mx4=False)
            context.row_dim = 8
            self.assertEqual(
                comm_ops._qcomm_split_alignment(codec, context, allow_mx4=False), 8
            )
        context.row_dim = 6
        with patch.dict(os.environ, {_SPLIT_PADDING_FLAG: "0"}):
            self.assertEqual(
                comm_ops._qcomm_split_alignment(codec, context, allow_mx4=False), 0
            )

    def test_split_flag_overrides_the_padding_flag(self) -> None:
        flag = "TORCHREC_ENABLE_FP8_ROWWISE_PADDING"
        env = {
            k: v for k, v in os.environ.items() if k not in (flag, _SPLIT_PADDING_FLAG)
        }
        # (padding flag, split flag) -> (padding enabled, split padding enabled)
        for padding, split, expected in (
            (None, None, (False, False)),
            ("0", None, (False, False)),
            ("1", None, (True, True)),
            (None, "1", (False, True)),
            ("0", "1", (False, True)),
            ("1", "0", (True, False)),
        ):
            flags = dict(env)
            if padding is not None:
                flags[flag] = padding
            if split is not None:
                flags[_SPLIT_PADDING_FLAG] = split
            with self.subTest(padding=padding, split=split), patch.dict(
                os.environ, flags, clear=True
            ):
                self.assertEqual(
                    (
                        comm_ops._is_fp8_rowwise_padding_enabled(),
                        comm_ops._fp8_rowwise_split_padding_enabled(),
                    ),
                    expected,
                )

    def test_flags_only_affect_their_own_precision(self) -> None:
        self.assertIsNone(self._padded(CommType.MX4, [108], mx4="0", fp8="1"))
        self.assertIsNone(self._padded(CommType.FP8, [100], mx4="1", fp8="0"))
        self.assertEqual(self._padded(CommType.FP8, [100], mx4="1", fp8="1"), [256])

    def test_mx4_rejects_misaligned_split_sizes(self) -> None:
        codec = _codec(CommType.MX4)
        with self.assertRaisesRegex(AssertionError, "multiple of group_size"):
            codec.calc_quantized_size(108, codec.create_context())

    def test_symbolic_splits_are_padded_unless_provably_aligned(self) -> None:
        size = cast(int, ShapeEnv().create_unbacked_symint())
        self.assertIsNone(comm_ops._qcomm_padded_splits([8, 16], 8))
        self.assertEqual(comm_ops._qcomm_padded_splits([8, 12], 8), [8, 16])
        self.assertIsNone(comm_ops._qcomm_padded_splits([8, 8 * size], 8))
        padded = none_throws(comm_ops._qcomm_padded_splits([8, 4 * size], 8))
        self.assertEqual(padded[0], 8)
        self.assertIsInstance(padded[1], torch.SymInt)

    def test_disabled_padding_does_not_inspect_codec(self) -> None:
        with patch.dict(
            os.environ,
            {
                "TORCHREC_ENABLE_MX4_PADDING": "0",
                "TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "0",
            },
        ):
            self.assertIsNone(
                _padded_splits(
                    _NoPrecisionAccess(), _codec(CommType.MX4).create_context(), [1]
                )
            )


_ROW_DIM = 8


def _aligned(splits: List[int]) -> List[int]:
    return [split + (-split) % _ROW_DIM for split in splits]


def _set_padding_flags(flags: Dict[str, str]) -> None:
    for flag in (*_PADDING_FLAGS_ON, _SPLIT_PADDING_FLAG):
        os.environ.pop(flag, None)
    os.environ.update(flags)


class _RecordingCodec(QuantizedCommCodec[SimpleNamespace]):
    """Identity codec that records every split size TorchRec quantizes.

    Like fbgemm's FP8 rowwise codec, it rejects FP8 splits that are not a
    multiple of `row_dim`, unless `strict` is False.
    """

    def __init__(
        self,
        precision: SparseType = SparseType.FP8,
        pad_dim: bool = False,
        on_encode: Optional[Callable[[], None]] = None,
        strict: bool = True,
    ) -> None:
        self._comm_precision = precision
        self._pad_dim = pad_dim
        self._on_encode = on_encode
        self._strict = strict
        self.sizes: List[int] = []

    def create_context(self) -> SimpleNamespace:
        return SimpleNamespace(
            row_dim=_ROW_DIM, mx_group_size=_ROW_DIM, padded_dim_sum_per_rank=None
        )

    def padded_size(
        self,
        input_tensor: torch.Tensor,
        dim_per_rank: List[int],
        my_rank: int,
        qcomm_ctx: SimpleNamespace,
    ) -> Tuple[int, int]:
        """Pads every rank's dim to `row_dim` like fbgemm does, when `pad_dim`."""
        if not self._pad_dim:
            return dim_per_rank[my_rank], 0
        qcomm_ctx.padded_dim_sum_per_rank = _aligned(dim_per_rank)
        padded = qcomm_ctx.padded_dim_sum_per_rank[my_rank]
        return padded, padded - dim_per_rank[my_rank]

    def encode(
        self, input_tensor: torch.Tensor, ctx: Optional[SimpleNamespace] = None
    ) -> torch.Tensor:
        if self._on_encode is not None:
            self._on_encode()
        return input_tensor.reshape(-1)

    def decode(
        self, input_grad: torch.Tensor, ctx: Optional[SimpleNamespace] = None
    ) -> torch.Tensor:
        return input_grad

    @property
    def quantized_dtype(self) -> torch.dtype:
        return torch.float32

    def calc_quantized_size(
        self, input_len: int, ctx: Optional[SimpleNamespace] = None
    ) -> int:
        self.sizes.append(input_len)
        if self._strict and self._comm_precision == SparseType.FP8:
            torch._check(input_len % _ROW_DIM == 0)
        return input_len


class _DecodePooledCodec(_RecordingCodec):
    """A codec with the optional `decode_pooled` op, which always declines."""

    decode_pooled_calls = 0

    def decode_pooled(
        self, received: torch.Tensor, ctx: SimpleNamespace, layout: Any
    ) -> None:
        self.decode_pooled_calls += 1
        return None


def _span(sizes: List[int], rank: int) -> slice:
    start = sum(sizes[:rank])
    return slice(start, start + sizes[rank])


def _chunk(src: int, dst: int, numel: int) -> torch.Tensor:
    return torch.arange(numel, dtype=torch.float32) + 1000 * src + 100 * dst


def _run_pooled(
    rank: int,
    variable_batch: bool,
    sync: bool,
    batch_sizes: List[int],
    dims: List[int],
    forward: _RecordingCodec,
    backward: _RecordingCodec,
    before_backward: Optional[Callable[[], None]] = None,
) -> None:
    """Runs one pooled all-to-all and checks its output and input gradient.

    Fixed batch: rank `r` sends the columns `dims[r]` of a global table and
    receives the rows `batch_sizes[r]`. Variable batch: one feature per rank;
    rank `src` sends `batch_sizes[dst] * dims[src]` values to each `dst`.
    """
    pg = none_throws(dist.group.WORLD)
    world_size = len(dims)
    codecs = QuantizedCommCodecs(forward, backward)
    if variable_batch:
        inputs = torch.cat(
            [
                _chunk(rank, dst, batch_sizes[dst] * dims[rank])
                for dst in range(world_size)
            ]
        ).requires_grad_()
        expected = torch.cat(
            [
                _chunk(src, rank, batch_sizes[rank] * dims[src])
                for src in range(world_size)
            ]
        )
        per_feature = [[size] for size in batch_sizes]
        pre_a2a = [batch_sizes[rank]] * world_size
        emb_dims = [[dim] for dim in dims]
        if sync:
            output = comm_ops.variable_batch_all2all_pooled_sync(
                pg,
                comm_ops.VariableBatchAll2AllPooledInfo(
                    per_feature, pre_a2a, emb_dims, codecs=codecs
                ),
                inputs,
            )
        else:
            output = comm_ops.variable_batch_alltoall_pooled(
                inputs, per_feature, pre_a2a, emb_dims, pg, codecs
            ).wait()
    else:
        table = _chunk(0, 0, sum(batch_sizes) * sum(dims)).view(sum(batch_sizes), -1)
        inputs = table[:, _span(dims, rank)].clone().requires_grad_()
        expected = table[_span(batch_sizes, rank)]
        if sync:
            output = comm_ops.all2all_pooled_sync(
                pg,
                comm_ops.All2AllPooledInfo(
                    batch_size_per_rank=batch_sizes,
                    dim_sum_per_rank=dims,
                    dim_sum_per_rank_tensor=None,
                    cumsum_dim_sum_per_rank_tensor=None,
                    codecs=codecs,
                ),
                inputs,
            )
        else:
            output = comm_ops.alltoall_pooled(
                inputs, batch_sizes, dims, group=pg, codecs=codecs
            ).wait()
    torch.testing.assert_close(output, expected)

    if before_backward is not None:
        before_backward()
    # Every output value is its own weight, so each input gets its own value back.
    (output * expected).sum().backward()
    divisor = world_size if comm_ops.get_gradient_division() else 1
    torch.testing.assert_close(none_throws(inputs.grad), inputs.detach() / divisor)


def _sync_pooled(
    inputs: torch.Tensor,
    batch_size_tensor: torch.Tensor,
    variable_batch: bool,
    rank: int,
    dims: List[int],
    codecs: QuantizedCommCodecs,
) -> torch.Tensor:
    """A sync pooled all-to-all whose batch size is read from a tensor at runtime."""
    pg = none_throws(dist.group.WORLD)
    world_size = len(dims)
    batch_size = int(batch_size_tensor.item())
    torch._check_is_size(batch_size)
    if variable_batch:
        torch._check(inputs.size(0) == world_size * batch_size * dims[rank])
        return comm_ops.variable_batch_all2all_pooled_sync(
            pg,
            comm_ops.VariableBatchAll2AllPooledInfo(
                [[batch_size]] * world_size,
                [batch_size] * world_size,
                [[dim] for dim in dims],
                codecs=codecs,
            ),
            inputs,
        )
    torch._check(inputs.size(0) == world_size * batch_size)
    return comm_ops.all2all_pooled_sync(
        pg,
        comm_ops.All2AllPooledInfo(
            batch_size_per_rank=[batch_size] * world_size,
            dim_sum_per_rank=dims,
            dim_sum_per_rank_tensor=None,
            cumsum_dim_sum_per_rank_tensor=None,
            codecs=codecs,
        ),
        inputs,
    )


class CheckFp8RowwiseSplitsTest(unittest.TestCase):
    def test_check_fp8_rowwise_splits(self) -> None:
        context = SimpleNamespace(row_dim=8)
        fp8 = _RecordingCodec()
        check = comm_ops._check_fp8_rowwise_splits
        with self.assertRaisesRegex(
            RuntimeError,
            r"input_len 12 is not a multiple of row dim 8 \(split sizes \[12, 16\]\)",
        ):
            check(fp8, context, [12, 16], alignment=0)
        check(fp8, context, [0, 8, 16], alignment=0)
        check(fp8, context, [12], alignment=8)
        check(fp8, None, [12], alignment=0)
        check(fp8, SimpleNamespace(row_dim=-1), [12], alignment=0)
        check(_RecordingCodec(SparseType.MX4), context, [12], alignment=0)


class PooledPaddingLayoutTest(MultiProcessTestBase):
    """Two gloo ranks; `row_dim` 8 and 4 columns per rank, so 3 rows misalign."""

    @classmethod
    def _run_split_flag(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        _set_padding_flags(_SPLIT_PADDING_ON)
        for variable_batch, sync in itertools.product((False, True), (False, True)):
            forward, backward = _RecordingCodec(), _RecordingCodec()
            _run_pooled(rank, variable_batch, sync, [3, 3], [4, 4], forward, backward)
            assert forward.sizes == [16] * 4, (variable_batch, sync, forward.sizes)
            # The sync paths send gradients without the backward codec.
            assert backward.sizes == ([] if sync else [16] * 4), backward.sizes

        # Variable-batch sync never pads MX4 splits, even with the flag on.
        _set_padding_flags(_PADDING_FLAGS_ON)
        forward = _RecordingCodec(SparseType.MX4)
        _run_pooled(rank, True, True, [3, 3], [4, 4], forward, _RecordingCodec())
        assert forward.sizes == [12] * 4, forward.sizes
        dist.destroy_process_group()

    def test_split_flag_pads_misaligned_splits(self) -> None:
        self._run_multi_process_test(callable=self._run_split_flag, world_size=2)

    @classmethod
    def _run_padding_off(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        for flags, variable_batch, sync in itertools.product(
            (
                {},
                {"TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "0"},
                {"TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "1", _SPLIT_PADDING_FLAG: "0"},
            ),
            (False, True),
            (False, True),
        ):
            _set_padding_flags(flags)
            # Both ranks fail before the exchange, so neither waits on the other.
            try:
                _run_pooled(
                    rank,
                    variable_batch,
                    sync,
                    [3, 3],
                    [4, 4],
                    _RecordingCodec(strict=False),
                    _RecordingCodec(strict=False),
                )
            except RuntimeError as error:
                assert _SPLIT_PADDING_FLAG in str(error), error
            else:
                raise AssertionError(f"misaligned FP8 splits did not raise: {flags}")
        dist.destroy_process_group()

    def test_split_padding_is_off_by_default(self) -> None:
        self._run_multi_process_test(callable=self._run_padding_off, world_size=2)

    @classmethod
    def _run_uneven(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        _set_padding_flags(_SPLIT_PADDING_ON)
        batch_sizes, dims = [2, 3], [4, 4]
        sent = [dims[rank] * size for size in batch_sizes]
        received = [batch_sizes[rank] * dim for dim in dims]
        for variable_batch, sync in itertools.product((False, True), (False, True)):
            forward = _RecordingCodec()
            _run_pooled(
                rank,
                variable_batch,
                sync,
                batch_sizes,
                dims,
                forward,
                _RecordingCodec(),
            )
            # Only the 12-element chunks are padded; the 8-element ones are not.
            assert sorted(forward.sizes) == sorted(
                _aligned(sent) + _aligned(received)
            ), (variable_batch, sync, forward.sizes)
        dist.destroy_process_group()

    def test_uneven_batch_sizes_pad_only_misaligned_chunks(self) -> None:
        self._run_multi_process_test(callable=self._run_uneven, world_size=2)

    @classmethod
    def _run_dim_padding(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        _set_padding_flags({"TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "1"})
        for sync in (False, True):
            forward = _RecordingCodec(pad_dim=True)
            _run_pooled(rank, False, sync, [3, 3], [4, 4], forward, _RecordingCodec())
            # Each rank's 4 columns are padded to 8, so 3 * 8 = 24 needs no split padding.
            assert forward.sizes == [24] * 4, (sync, forward.sizes)
        dist.destroy_process_group()

    def test_dim_padding_makes_split_padding_a_no_op(self) -> None:
        self._run_multi_process_test(callable=self._run_dim_padding, world_size=2)

    @classmethod
    def _run_enqueued_padding(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")

        def flags_off() -> None:
            _set_padding_flags(dict.fromkeys(_PADDING_FLAGS_ON, "0"))

        def flags_on() -> None:
            _set_padding_flags(_PADDING_FLAGS_ON)

        for variable_batch, precision in itertools.product(
            (False, True), (SparseType.FP8, SparseType.MX4)
        ):
            flags_on()
            # The flags turn off while each all-to-all is in flight.
            forward = _RecordingCodec(precision, on_encode=flags_off)
            backward = _RecordingCodec(precision, on_encode=flags_off)
            _run_pooled(
                rank,
                variable_batch,
                False,
                [3, 3],
                [4, 4],
                forward,
                backward,
                before_backward=flags_on,
            )
            # The fixed-batch forward never pads MX4 splits.
            unpadded = precision == SparseType.MX4 and not variable_batch
            assert forward.sizes == ([12] if unpadded else [16]) * 4, forward.sizes
            assert backward.sizes == [16] * 4, backward.sizes
        dist.destroy_process_group()

    def test_completion_uses_enqueued_padding(self) -> None:
        self._run_multi_process_test(callable=self._run_enqueued_padding, world_size=2)

    @classmethod
    def _run_decode_pooled(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        _set_padding_flags(_SPLIT_PADDING_ON)
        # 3 rows of 4 columns are padded; 4 rows are already aligned.
        for batch_size, calls in ((3, 0), (4, 1)):
            forward = _DecodePooledCodec()
            sizes = [batch_size, batch_size]
            _run_pooled(rank, False, False, sizes, [4, 4], forward, _RecordingCodec())
            assert forward.decode_pooled_calls == calls, (batch_size, forward)
        dist.destroy_process_group()

    def test_decode_pooled_skips_padded_splits(self) -> None:
        self._run_multi_process_test(callable=self._run_decode_pooled, world_size=2)

    @classmethod
    def _run_compiled_unbacked(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        _set_padding_flags(_SPLIT_PADDING_ON)
        torch._dynamo.config.skip_torchrec = False
        torch._dynamo.config.capture_scalar_outputs = True
        dims = [4] * world_size
        # 3 rows of 4 columns are padded; 4 rows are already aligned.
        for variable_batch, batch_size in itertools.product((False, True), (3, 4)):
            codec = _RecordingCodec()
            codecs = QuantizedCommCodecs(codec, codec)
            rows = world_size * batch_size
            shape = (rows * dims[rank],) if variable_batch else (rows, dims[rank])
            results = []
            for compiled in (False, True):
                torch._dynamo.reset()
                inputs = torch.arange(rows * dims[rank], dtype=torch.float32)
                inputs = inputs.view(shape).requires_grad_()
                run = _sync_pooled
                if compiled:
                    torch._dynamo.decorators.mark_unbacked(inputs, 0)
                    run = torch.compile(
                        _sync_pooled, fullgraph=True, backend="aot_eager"
                    )
                output = run(
                    inputs, torch.tensor(batch_size), variable_batch, rank, dims, codecs
                )
                (output * output.detach()).sum().backward()
                results.append((output.detach(), none_throws(inputs.grad)))
            (eager_out, eager_grad), (compiled_out, compiled_grad) = results
            torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)
            torch.testing.assert_close(compiled_grad, eager_grad, rtol=0, atol=0)
        dist.destroy_process_group()

    def test_compiled_unbacked_batch_size(self) -> None:
        self._run_multi_process_test(callable=self._run_compiled_unbacked, world_size=2)
