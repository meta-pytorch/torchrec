#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import unittest
from typing import Optional, Sequence

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from torchrec.distributed.embedding_lookup import GroupedPooledEmbeddingsLookup
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
)
from torchrec.modules.embedding_configs import DataType, PoolingType


def _lookup(dtypes: Sequence[Optional[SparseType]]) -> GroupedPooledEmbeddingsLookup:
    # Dtype selection precedes native TBE allocation and needs only these configs.
    lookup = GroupedPooledEmbeddingsLookup.__new__(GroupedPooledEmbeddingsLookup)
    torch.nn.Module.__init__(lookup)
    lookup.grouped_configs = [
        GroupedEmbeddingConfig(
            data_type=DataType.FP32,
            pooling=PoolingType.SUM,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.FUSED,
            embedding_tables=[],
            fused_params=None if dtype is None else {"output_dtype": dtype},
        )
        for dtype in dtypes
    ]
    return lookup


class VbeOutputDtypeTest(unittest.TestCase):
    def test_merged_buffer_matches_each_supported_floating_tbe_dtype(self) -> None:
        for dtype, expected in (
            (SparseType.FP32, torch.float32),
            (SparseType.FP16, torch.float16),
            (SparseType.BF16, torch.bfloat16),
        ):
            with self.subTest(dtype=dtype):
                self.assertEqual(_lookup([dtype, dtype])._vbe_output_dtype(), expected)

    def test_no_override_keeps_fp32(self) -> None:
        self.assertEqual(_lookup([None, None])._vbe_output_dtype(), torch.float32)

    def test_mixed_output_dtypes_are_still_rejected(self) -> None:
        with self.assertRaisesRegex(AssertionError, "Mismatch output_dtype"):
            _lookup([SparseType.FP16, SparseType.BF16])._vbe_output_dtype()
