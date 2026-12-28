#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor
from torchrec.sparse.test_utils import keyed_jagged_tensor_equals


def make_kjt(
    *,
    num_keys: int = 4,
    stride: int = 3,
    seed: int = 0,
    weighted: bool = False,
    lengths_dtype: torch.dtype = torch.int64,
) -> KeyedJaggedTensor:
    """A random fixed-stride KJT with keys `f0`, `f1`, ..., lengths in [0, 4)."""
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.randint(
        0, 4, (num_keys * stride,), generator=generator, dtype=lengths_dtype
    )
    num_values = int(lengths.sum())
    return KeyedJaggedTensor(
        keys=[f"f{i}" for i in range(num_keys)],
        values=torch.randint(0, 100, (num_values,), generator=generator),
        lengths=lengths,
        weights=torch.rand(num_values, generator=generator) if weighted else None,
        stride=stride,
    )


def assert_kjt_equal(actual: KeyedJaggedTensor, expected: KeyedJaggedTensor) -> None:
    """Keys, lengths, values and weights, plus the stride and the per-key sizes."""
    assert keyed_jagged_tensor_equals(actual, expected)
    assert actual.stride() == expected.stride()
    assert actual.length_per_key() == expected.length_per_key()
    assert actual.offset_per_key() == expected.offset_per_key()
