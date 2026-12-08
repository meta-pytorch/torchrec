#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import random
import unittest
from typing import Any, List, Optional, Tuple
from unittest import mock

import torch
import torch.distributed as dist
from fbgemm_gpu.permute_pooled_embedding_modules_split import (
    PermutePooledEmbeddingsSplit,
)
from torchrec.distributed import comm_ops
from torchrec.distributed.dist_data import PooledEmbeddingsAllToAll
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs,
    QCommsConfig,
)
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.types import QuantizedCommCodecs
from torchrec.distributed.utils import none_throws

try:
    from torchrec.distributed import pooled_recat
except ImportError:  # Triton is not installed.
    pooled_recat = None

_NEEDS_TRITON_GPU: str = "needs Triton and a GPU"


def _reference(
    flat: torch.Tensor, batch_size: int, padded_dims: List[int], dims: List[int]
) -> torch.Tensor:
    chunks = flat.split([batch_size * p for p in padded_dims])
    return torch.cat(
        [c.view(batch_size, p)[:, :d] for c, p, d in zip(chunks, padded_dims, dims)],
        dim=1,
    )


@unittest.skipIf(
    pooled_recat is None or not torch.cuda.is_available(), _NEEDS_TRITON_GPU
)
class RankMajorToBatchMajorTest(unittest.TestCase):
    def test_matches_split_view_cat(self) -> None:
        rng = random.Random(0)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for world_size in (1, 3, 64):
                for batch_size in (0, 1, 5, 37):
                    # Empty chunks, widths across a tile boundary, and padding.
                    dims = [
                        rng.choice([0, 4, 64, 515, 1152]) for _ in range(world_size)
                    ]
                    padded_dims = [d + rng.choice([0, 0, 4]) for d in dims]
                    flat = torch.randn(batch_size * sum(padded_dims), device="cuda").to(
                        dtype
                    )
                    actual = none_throws(pooled_recat).rank_major_to_batch_major(
                        flat, batch_size, padded_dims, dims
                    )
                    expected = _reference(flat, batch_size, padded_dims, dims)
                    self.assertTrue(actual.is_contiguous())
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertTrue(
                        torch.equal(actual, expected),
                        (dtype, world_size, batch_size, dims, padded_dims),
                    )

    def test_batch_split_over_launches(self) -> None:
        recat = none_throws(pooled_recat)
        padded_dims, dims = [4, 520, 64], [4, 515, 60]
        for batch_size in (16, 17, 37):
            flat = torch.randn(batch_size * sum(padded_dims), device="cuda")
            with mock.patch.object(recat, "_MAX_ROWS_PER_LAUNCH", 16):
                actual = recat.rank_major_to_batch_major(
                    flat, batch_size, padded_dims, dims
                )
            expected = _reference(flat, batch_size, padded_dims, dims)
            self.assertTrue(torch.equal(actual, expected), batch_size)


class _DecliningCodec:
    """``codec`` with the optional pooled ops, all declining: the all-to-all hands
    its column permute to the wait, which then applies it on its own."""

    def __init__(self, codec: Any) -> None:
        self._codec = codec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._codec, name)

    def decode_pooled(self, *args: Any) -> None:
        return None

    def encode_pooled_grad(self, *args: Any) -> None:
        return None


def _a2a(
    pg: dist.ProcessGroup,
    rank: int,
    qcomms_config: Optional[QCommsConfig],
    declining_ops: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Output and input gradient of a column-wise-style pooled all-to-all.
    ``declining_ops``: codecs with declining pooled ops, so the wait applies the
    column permute."""
    # Rank 0's 100 columns are padded to whole MX4 groups on the wire.
    dims = [32, 68, 36, 92]
    dim_sum_per_rank = [100, 128]
    order = [2, 0, 3, 1]
    device = torch.device("cuda", rank)
    codecs = get_qcomm_codecs(qcomms_config)
    if declining_ops:
        codecs = QuantizedCommCodecs(
            # pyrefly: ignore[bad-argument-type]
            forward=_DecliningCodec(codecs.forward),
            # pyrefly: ignore[bad-argument-type]
            backward=_DecliningCodec(codecs.backward),
        )
    a2a = PooledEmbeddingsAllToAll(
        pg=pg,
        dim_sum_per_rank=dim_sum_per_rank,
        device=device,
        callbacks=[PermutePooledEmbeddingsSplit(dims, order, device)],
        codecs=codecs,
    )
    generator = torch.Generator(device=device).manual_seed(rank)
    local_embs = (
        # 8 rows: each rank's backward send block is whole MX4 groups.
        torch.randn(
            2 * 8, dim_sum_per_rank[rank], generator=generator, device=device
        ).requires_grad_(True)
    )
    output = a2a(local_embs).wait()
    output.backward(torch.ones_like(output).cumsum(dim=1))
    grad = local_embs.grad
    assert grad is not None
    return output.detach(), grad


class PooledRecatAllToAllTest(MultiProcessTestBase):
    @classmethod
    def _run(cls, rank: int, world_size: int) -> None:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        # Without device_id, the group can infer its device from an inherited
        # LOCAL_RANK, which can put both ranks on one GPU.
        dist.init_process_group(
            rank=rank, world_size=world_size, backend="nccl", device_id=device
        )
        pg = dist.group.WORLD
        assert pg is not None
        for qcomms_config in (
            None,
            QCommsConfig(
                forward_precision=CommType.MX4, backward_precision=CommType.MX4
            ),
        ):
            comm_ops.set_use_triton_pooled_recat(False)
            expected = _a2a(pg, rank, qcomms_config)
            for recat in (False, True):
                for declining_ops in (False, True):
                    comm_ops.set_use_triton_pooled_recat(recat)
                    try:
                        actual = _a2a(pg, rank, qcomms_config, declining_ops)
                    finally:
                        comm_ops.set_use_triton_pooled_recat(False)
                    for a, e in zip(actual, expected):
                        assert torch.equal(a, e), (qcomms_config, recat, a, e)
        dist.destroy_process_group()

    @unittest.skipIf(
        pooled_recat is None or torch.cuda.device_count() < 2,
        "needs Triton and two GPUs",
    )
    def test_recat_matches_stock(self) -> None:
        self._run_multi_process_test(callable=self._run, world_size=2)
