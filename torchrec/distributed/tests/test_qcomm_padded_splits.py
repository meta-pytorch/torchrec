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
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch

import torch
import torchrec.distributed.comm_ops as comm_ops
from fbgemm_gpu.split_embedding_configs import SparseType
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs,
    QCommsConfig,
)
from torchrec.distributed.types import QuantizedCommCodecs

_MX4_GROUP_SIZE = 8
_PADDING_FLAGS_ON = {
    "TORCHREC_ENABLE_FP8_ROWWISE_PADDING": "1",
    "TORCHREC_ENABLE_MX4_PADDING": "1",
}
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
            with patch.dict(os.environ, env), self.subTest(
                precision=precision,
                fp8=fp8,
                mx4=mx4,
                context=use_context,
                splits=splits,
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

    def test_flags_only_affect_their_own_precision(self) -> None:
        self.assertIsNone(self._padded(CommType.MX4, [108], mx4="0", fp8="1"))
        self.assertIsNone(self._padded(CommType.FP8, [100], mx4="1", fp8="0"))
        self.assertEqual(self._padded(CommType.FP8, [100], mx4="1", fp8="1"), [256])

    def test_mx4_rejects_misaligned_split_sizes(self) -> None:
        codec = _codec(CommType.MX4)
        with self.assertRaisesRegex(AssertionError, "multiple of group_size"):
            codec.calc_quantized_size(108, codec.create_context())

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


def _identity_codec(precision: SparseType) -> MagicMock:
    codec = MagicMock()
    codec._comm_precision = precision
    codec.create_context.side_effect = lambda: SimpleNamespace(
        row_dim=8, mx_group_size=8, padded_dim_sum_per_rank=None
    )
    codec.encode.side_effect = lambda value, _: value
    codec.decode.side_effect = lambda value, _: value
    codec.calc_quantized_size.side_effect = lambda size, _: size
    codec.padded_size.side_effect = lambda value, *_: (value.size(1), 0)
    return codec


class PooledPaddingLayoutTest(unittest.TestCase):
    def test_sync_variable_batch_pads_fp8_but_not_mx4(self) -> None:
        pg = MagicMock(spec=torch.distributed.ProcessGroup)
        pg.rank.return_value = 0
        inputs = torch.arange(12, dtype=torch.float32)
        for precision, encoded_count in ((SparseType.FP8, 16), (SparseType.MX4, 12)):
            with (
                self.subTest(precision=precision),
                patch.dict(os.environ, _PADDING_FLAGS_ON),
                patch.object(comm_ops.dist, "get_world_size", return_value=1),
                patch.object(comm_ops, "is_fake_pg", return_value=True),
            ):
                codec = _identity_codec(precision)
                info = comm_ops.VariableBatchAll2AllPooledInfo(
                    [[3]], [3], [[4]], codecs=QuantizedCommCodecs(codec, codec)
                )
                actual = comm_ops.variable_batch_all2all_pooled_sync(pg, info, inputs)
                self.assertEqual(codec.encode.call_args.args[0].numel(), encoded_count)
                torch.testing.assert_close(actual, inputs)

    def test_async_completion_uses_enqueued_padding(self) -> None:
        for variable_batch, precision in itertools.product(
            (False, True), (SparseType.FP8, SparseType.MX4)
        ):
            with self.subTest(variable_batch=variable_batch, precision=precision):
                self._check_async_layout(variable_batch, precision)

    def _check_async_layout(self, variable_batch: bool, precision: SparseType) -> None:
        pg = MagicMock(spec=torch.distributed.ProcessGroup)
        pg.size.return_value = 2
        codec = _identity_codec(precision)
        codecs = QuantizedCommCodecs(codec, codec)
        sent_splits: list[list[int]] = []

        def copy_exchange(
            output: torch.Tensor, input: torch.Tensor, **kwargs: Any
        ) -> Any:
            sent_splits.append(kwargs["input_split_sizes"])
            self.assertEqual(kwargs["input_split_sizes"], kwargs["output_split_sizes"])
            output.copy_(input)
            os.environ.update(dict.fromkeys(_PADDING_FLAGS_ON, "0"))
            return MagicMock()

        exchange = MagicMock(spec=comm_ops.All2AllSingle)
        exchange.allocate.side_effect = torch.empty
        exchange.prepare_input_for_communication.side_effect = (
            lambda input_tensor: comm_ops.All2AllSingle.prepare_input_for_communication(
                exchange, input_tensor
            )
        )
        exchange.side_effect = (
            lambda output_tensor, input_tensor, **kwargs: copy_exchange(
                output_tensor, input_tensor, **kwargs
            )
        )
        inputs = torch.arange(1, 25, dtype=torch.float32).view(6, 4).requires_grad_()
        with (
            patch.dict(os.environ, _PADDING_FLAGS_ON),
            patch.object(comm_ops, "USE_SYNC_COLLECTIVES", False),
            patch.object(comm_ops, "GRADIENT_DIVISION", False),
            patch.object(comm_ops.dist, "get_rank", return_value=0),
            patch.object(comm_ops.dist, "get_world_size", return_value=2),
            patch.object(comm_ops.dist, "all_to_all_single", side_effect=copy_exchange),
        ):
            if variable_batch:
                request = comm_ops.variable_batch_alltoall_pooled(
                    inputs.flatten(),
                    [[3], [3]],
                    [3, 3],
                    [[4], [4]],
                    pg,
                    codecs,
                    exchange,
                )
                expected = inputs.flatten()
            else:
                request = comm_ops.alltoall_pooled(
                    inputs,
                    [3, 3],
                    [4, 4],
                    group=pg,
                    codecs=codecs,
                    all_to_all_single_comm=exchange,
                )
                expected = torch.cat(inputs.chunk(2), dim=1)
            output = request.wait()
            torch.testing.assert_close(output, expected)
            os.environ.update(_PADDING_FLAGS_ON)
            output.sum().backward()

        self.assertEqual(
            sent_splits, [[16, 16] if variable_batch else [12, 12], [16, 16]]
        )
        torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))
