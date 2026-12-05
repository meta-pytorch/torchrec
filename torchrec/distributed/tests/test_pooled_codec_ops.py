#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import collections
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import torch
import torch.distributed as dist
from fbgemm_gpu.permute_pooled_embedding_modules_split import (
    PermutePooledEmbeddingsSplit,
)
from torchrec.distributed import comm_ops
from torchrec.distributed.comm_ops import (
    _apply_column_permute,
    _column_permute_map,
    _pooled_codec_op,
    alltoall_pooled,
    PooledAllToAllLayout,
)
from torchrec.distributed.dist_data import (
    PooledEmbeddingsAllToAll,
    VariableBatchPooledEmbeddingsAllToAll,
)
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.types import QuantizedCommCodecs
from torchrec.distributed.utils import none_throws

# Two ranks: rank 0 owns the first three tables, rank 1 the last two. The output
# order the column permute produces is not the rank order.
_DIMS: List[int] = [8, 4, 12, 4, 8]
_DIM_SUM_PER_RANK: List[int] = [24, 12]
_ORDER: List[int] = [3, 0, 4, 2, 1]
_BATCH_SIZE = 3


class _Fp32Codec:
    """An FP32 codec without the optional pooled ops (like most codecs)."""

    def __init__(self) -> None:
        self.calls: Dict[str, int] = collections.Counter()

    def encode(self, tensor: torch.Tensor, ctx: Optional[Any] = None) -> torch.Tensor:
        return tensor

    def decode(self, tensor: torch.Tensor, ctx: Optional[Any] = None) -> torch.Tensor:
        return tensor

    @property
    def quantized_dtype(self) -> torch.dtype:
        return torch.float32

    def calc_quantized_size(self, input_len: int, ctx: Optional[Any] = None) -> int:
        return input_len

    def create_context(self) -> None:
        return None

    def padded_size(
        self,
        input_tensor: torch.Tensor,
        dim_per_rank: List[int],
        my_rank: int,
        qcomm_ctx: Any,
    ) -> Tuple[int, int]:
        return dim_per_rank[my_rank], 0


class _FusingFp32Codec(_Fp32Codec):
    """
    `_Fp32Codec` with the optional pooled ops, built from the separate ops they
    replace, so results must be bitwise equal to the stock path. ``decline``: every
    op returns None, which leaves the work to the caller.
    """

    def __init__(self, decline: bool = False) -> None:
        super().__init__()
        self._decline = decline

    def decode_pooled(
        self, received: torch.Tensor, ctx: Any, layout: PooledAllToAllLayout
    ) -> Optional[torch.Tensor]:
        self.calls["decode_pooled"] += 1
        if self._decline:
            return None
        dims = layout.dim_sum_per_rank
        chunks = received.split([layout.batch_size * d for d in dims])
        out = torch.cat(
            [chunk.view(layout.batch_size, d) for chunk, d in zip(chunks, dims)], dim=1
        )
        if layout.column_map is None:
            return out
        permuted = torch.empty_like(out)
        permuted[:, layout.column_map.long()] = out
        return permuted

    def encode_pooled_grad(
        self, grad: torch.Tensor, ctx: Any, layout: PooledAllToAllLayout
    ) -> Optional[torch.Tensor]:
        self.calls["encode_pooled_grad"] += 1
        if self._decline:
            return None
        if layout.column_map is not None:
            grad = grad[:, layout.column_map.long()]
        return torch.cat(
            [
                block.contiguous().view(-1)
                for block in grad.split(layout.dim_sum_per_rank, dim=1)
            ]
        )

    def decode_divided(
        self, received: torch.Tensor, ctx: Any, divisor: int
    ) -> Optional[torch.Tensor]:
        self.calls["decode_divided"] += 1
        if self._decline:
            return None
        return received.clone().div_(divisor)


def _inputs(rank: int) -> torch.Tensor:
    """Rank ``rank``'s pooled embeddings for the global batch, [2 * B, D_rank]."""
    generator = torch.Generator().manual_seed(rank)
    return torch.randn(
        2 * _BATCH_SIZE, _DIM_SUM_PER_RANK[rank], generator=generator
    ).requires_grad_(True)


def _run_a2a(
    pg: dist.ProcessGroup,
    rank: int,
    codec: _Fp32Codec,
    permute: bool,
    backward_codec: Optional[_Fp32Codec] = None,
    sum_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Output and input gradient of one pooled all-to-all, fixed batch, with the
    column permute as the callback CW sharding installs. ``sum_grad``: the
    gradient of ``output.sum()``, which has stride 0."""
    callbacks: List[Callable[[torch.Tensor], torch.Tensor]] = (
        [PermutePooledEmbeddingsSplit(_DIMS, _ORDER)] if permute else []
    )
    a2a = PooledEmbeddingsAllToAll(
        pg=pg,
        dim_sum_per_rank=_DIM_SUM_PER_RANK,
        callbacks=callbacks,
        codecs=QuantizedCommCodecs(
            # pyrefly: ignore[bad-argument-type]
            forward=codec,
            # pyrefly: ignore[bad-argument-type]
            backward=codec if backward_codec is None else backward_codec,
        ),
    )
    local_embs = _inputs(rank)
    output = a2a(local_embs).wait()
    if sum_grad:
        output.sum().backward()
    else:
        # A gradient that is not symmetric in the columns.
        grad = torch.arange(output.numel(), dtype=torch.float32).view_as(output)
        output.backward(grad)
    return output.detach(), _grad(local_embs)


def _grad(tensor: torch.Tensor) -> torch.Tensor:
    grad = tensor.grad
    assert grad is not None
    return grad


class PooledCodecOpsTest(MultiProcessTestBase):
    @classmethod
    def _run(cls, rank: int, world_size: int, permute: bool) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        pg = dist.group.WORLD
        assert pg is not None
        expected = _run_a2a(pg, rank, _Fp32Codec(), permute)

        fusing = _FusingFp32Codec()
        fused = _run_a2a(pg, rank, fusing, permute)
        for actual, ref in zip(fused, expected):
            assert torch.equal(actual, ref), (actual, ref)
        assert fusing.calls == {
            "decode_pooled": 1,
            "encode_pooled_grad": 1,
            "decode_divided": 1,
        }, fusing.calls

        # Every op declines: the caller's separate ops, including the column
        # permute and its inverse, which the wait now applies.
        declining = _FusingFp32Codec(decline=True)
        declined = _run_a2a(pg, rank, declining, permute)
        for actual, ref in zip(declined, expected):
            assert torch.equal(actual, ref), (actual, ref)
        assert declining.calls == fusing.calls, declining.calls

        # A fusing forward codec with a backward codec without the ops: the wait
        # applies the inverse permute itself.
        forward_only = _FusingFp32Codec()
        mixed = _run_a2a(pg, rank, forward_only, permute, backward_codec=_Fp32Codec())
        for actual, ref in zip(mixed, expected):
            assert torch.equal(actual, ref), (actual, ref)
        assert forward_only.calls == {"decode_pooled": 1}, forward_only.calls

        # A stride-0 gradient.
        expected_sum = _run_a2a(pg, rank, _Fp32Codec(), permute, sum_grad=True)
        for codec in (_FusingFp32Codec(), _FusingFp32Codec(decline=True)):
            actual_sum = _run_a2a(pg, rank, codec, permute, sum_grad=True)
            for actual, ref in zip(actual_sum, expected_sum):
                assert torch.equal(actual, ref), (actual, ref)

        # Without the gradient division there is nothing for `decode_divided`.
        comm_ops.set_gradient_division(False)
        try:
            expected_undivided = _run_a2a(pg, rank, _Fp32Codec(), permute)
            undivided_codec = _FusingFp32Codec()
            undivided = _run_a2a(pg, rank, undivided_codec, permute)
        finally:
            comm_ops.set_gradient_division(True)
        for actual, ref in zip(undivided, expected_undivided):
            assert torch.equal(actual, ref), (actual, ref)
        assert "decode_divided" not in undivided_codec.calls, undivided_codec.calls

        dist.destroy_process_group()

    @classmethod
    def _run_gate(cls, rank: int, world_size: int) -> None:
        """When `PooledEmbeddingsAllToAll` hands its first callback to the wait."""
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        pg = dist.group.WORLD
        assert pg is not None
        cpu = torch.device("cpu")

        def a2a(
            codec: _Fp32Codec,
            callbacks: List[Callable[[torch.Tensor], torch.Tensor]],
        ) -> PooledEmbeddingsAllToAll:
            return PooledEmbeddingsAllToAll(
                pg=pg,
                dim_sum_per_rank=_DIM_SUM_PER_RANK,
                callbacks=callbacks,
                # pyrefly: ignore[bad-argument-type]
                codecs=QuantizedCommCodecs(forward=codec, backward=codec),
            )

        split = PermutePooledEmbeddingsSplit(_DIMS, _ORDER)
        handed = a2a(_FusingFp32Codec(), [split])._wait_column_permute(cpu)
        assert handed is not None and handed[0] is split
        assert torch.equal(handed[1], none_throws(_column_permute_map(split, 36)))

        def double(t: torch.Tensor) -> torch.Tensor:
            return t * 2

        narrow = PermutePooledEmbeddingsSplit(_DIMS[:4], [3, 0, 2, 1])
        declined: List[
            Tuple[_Fp32Codec, List[Callable[[torch.Tensor], torch.Tensor]]]
        ] = [
            (_Fp32Codec(), [split]),
            (_FusingFp32Codec(), [double, split]),
            (_FusingFp32Codec(), [narrow]),
        ]
        for codec, callbacks in declined:
            assert a2a(codec, callbacks)._wait_column_permute(cpu) is None
        assert (
            a2a(_FusingFp32Codec(), [split])._wait_column_permute(torch.device("meta"))
            is None
        )

        # A new first callback gets its own column map.
        module = a2a(_FusingFp32Codec(), [split])
        assert module._wait_column_permute(cpu) is not None
        other = PermutePooledEmbeddingsSplit(_DIMS, [1, 3, 0, 4, 2])
        module._callbacks[0] = other
        handed = module._wait_column_permute(cpu)
        assert handed is not None and handed[0] is other
        assert torch.equal(handed[1], none_throws(_column_permute_map(other, 36)))

        # The permute handed to the wait, then the other callbacks; same result
        # and the same state dict as with a codec without the ops.
        results = []
        for codec in (_Fp32Codec(), _FusingFp32Codec(), _FusingFp32Codec(True)):
            module = a2a(codec, [PermutePooledEmbeddingsSplit(_DIMS, _ORDER), double])
            local_embs = _inputs(rank)
            output = module(local_embs).wait()
            output.backward(
                torch.arange(output.numel(), dtype=torch.float32).view_as(output)
            )
            results.append(
                (output.detach(), _grad(local_embs), sorted(module.state_dict()))
            )
        for actual in results[1:]:
            assert torch.equal(actual[0], results[0][0])
            assert torch.equal(actual[1], results[0][1])
            assert actual[2] == results[0][2], (actual[2], results[0][2])

        try:
            alltoall_pooled(
                a2a_pooled_embs_tensor=_inputs(rank),
                batch_size_per_rank=[_BATCH_SIZE] * world_size,
                dim_sum_per_rank=_DIM_SUM_PER_RANK,
                group=pg,
                column_permute=split,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("column_permute without column_map")
        dist.destroy_process_group()

    def test_wait_column_permute_gate(self) -> None:
        self._run_multi_process_test(callable=self._run_gate, world_size=2)

    def test_codec_ops_with_column_permute(self) -> None:
        self._run_multi_process_test(callable=self._run, world_size=2, permute=True)

    def test_codec_ops_without_column_permute(self) -> None:
        self._run_multi_process_test(callable=self._run, world_size=2, permute=False)


def _run_variable_batch_a2a(
    pg: dist.ProcessGroup, rank: int, codec: _Fp32Codec
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Output and input gradient of a variable-batch pooled all-to-all: rank 0 owns
    feature 0 (dim 2), rank 1 features 1 and 2 (dim 3)."""
    a2a = VariableBatchPooledEmbeddingsAllToAll(
        pg=pg,
        emb_dim_per_rank_per_feature=[[2], [3, 3]],
        # pyrefly: ignore[bad-argument-type]
        codecs=QuantizedCommCodecs(forward=codec, backward=codec),
    )
    batch_size_per_rank_per_feature = [[[2], [1]], [[1, 3], [2, 2]]][rank]
    batch_size_per_feature_pre_a2a = [[2, 1, 3], [1, 2, 2]][rank]
    generator = torch.Generator().manual_seed(rank)
    local_embs = torch.randn([6, 24][rank], generator=generator).requires_grad_(True)
    output = a2a(
        local_embs, batch_size_per_rank_per_feature, batch_size_per_feature_pre_a2a
    ).wait()
    output.backward(torch.arange(output.numel(), dtype=torch.float32))
    return output.detach(), _grad(local_embs)


class VariableBatchDecodeDividedTest(MultiProcessTestBase):
    @classmethod
    def _run(cls, rank: int, world_size: int) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
        pg = dist.group.WORLD
        assert pg is not None
        expected = _run_variable_batch_a2a(pg, rank, _Fp32Codec())
        for decline in (False, True):
            fusing = _FusingFp32Codec(decline=decline)
            actual = _run_variable_batch_a2a(pg, rank, fusing)
            for a, e in zip(actual, expected):
                assert torch.equal(a, e), (decline, a, e)
            assert fusing.calls == {"decode_divided": 1}, fusing.calls
        dist.destroy_process_group()

    def test_decode_divided(self) -> None:
        self._run_multi_process_test(callable=self._run, world_size=2)


class ColumnPermuteTest(unittest.TestCase):
    def test_column_map_matches_module(self) -> None:
        permute = PermutePooledEmbeddingsSplit(_DIMS, _ORDER)
        x = torch.randn(_BATCH_SIZE, sum(_DIMS))
        column_map = _column_permute_map(permute, sum(_DIMS))
        assert column_map is not None
        self.assertEqual(column_map.dtype, torch.int32)
        expected = permute(x)
        self.assertTrue(torch.equal(expected[:, column_map.long()], x))
        self.assertTrue(torch.equal(_apply_column_permute(permute, x), expected))

    def test_column_map_needs_the_whole_width(self) -> None:
        permute = PermutePooledEmbeddingsSplit(_DIMS, _ORDER)
        self.assertIsNone(_column_permute_map(permute, sum(_DIMS) + 4))

    def test_inverse_matches_module_backward(self) -> None:
        permute = PermutePooledEmbeddingsSplit(_DIMS, _ORDER)
        x = torch.randn(_BATCH_SIZE, sum(_DIMS), requires_grad=True)
        grad = torch.randn(_BATCH_SIZE, sum(_DIMS))
        permute(x).backward(grad)
        self.assertTrue(
            torch.equal(_apply_column_permute(permute, grad, inverse=True), _grad(x))
        )

    def test_codec_op_needs_method(self) -> None:
        self.assertIsNone(_pooled_codec_op(_Fp32Codec(), "decode_pooled"))
        self.assertIsNotNone(_pooled_codec_op(_FusingFp32Codec(), "decode_pooled"))
        self.assertIsNone(_pooled_codec_op(MagicMock(), "decode_pooled"))
