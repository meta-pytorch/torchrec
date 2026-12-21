#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import unittest
from typing import Dict, List, Tuple
from unittest.mock import patch

import torch
from torchrec.modules.utils import construct_jagged_tensors
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def _run(
    dtype: torch.dtype, no_save: bool
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, List[str]]:
    """construct_jagged_tensors with the gather select (low duplication) on
    rows of ``dtype``; returns the outputs, the embedding gradient and the
    output grad_fn names."""
    dev = _device()
    g = torch.Generator().manual_seed(0)
    num_rows, dim = 40, 32
    lengths = torch.tensor([3, 0, 5, 4, 2, 6], dtype=torch.int64)
    n = int(lengths.sum())
    reverse_indices = torch.randint(0, num_rows, (n,), generator=g).to(dev)
    features = KeyedJaggedTensor(
        keys=["a", "b"],
        values=torch.arange(n, dtype=torch.int64).to(dev),
        lengths=lengths.to(dev),
    )
    table = torch.randn(num_rows, dim, generator=g).to(dtype).to(dev).requires_grad_()
    env = {"TORCHREC_GATHER_SELECT_NO_SAVE": "1" if no_save else "0"}
    with patch.dict(os.environ, env):
        out = construct_jagged_tensors(
            embeddings=table,
            features=features,
            embedding_names=["a", "b"],
            reverse_indices=reverse_indices,
            use_gather_select=True,
        )
    values = {k: jt.values() for k, jt in out.items()}
    upstream = [
        torch.randn(v.shape, generator=g).to(dtype).to(dev) for v in values.values()
    ]
    names = [type(v.grad_fn).__name__ for v in values.values()]
    torch.autograd.backward(list(values.values()), upstream)
    grad = table.grad
    assert grad is not None
    return {k: v.detach() for k, v in values.items()}, grad, names


class GatherSelectNoSaveTest(unittest.TestCase):
    def test_bitwise_equal_outputs_and_gradients(self) -> None:
        for dtype in (torch.float32, torch.bfloat16):
            ref_out, ref_grad, _ = _run(dtype, no_save=False)
            out, grad, _ = _run(dtype, no_save=True)
            for k in ref_out:
                self.assertTrue(torch.equal(_bits(out[k]), _bits(ref_out[k])), k)
            self.assertTrue(torch.equal(_bits(grad), _bits(ref_grad)))

    def test_flag_selects_lean_gather(self) -> None:
        # The split views' grad_fn is the split; its input is the gather node.
        def gather_node(no_save: bool) -> str:
            dev = _device()
            table = torch.randn(8, 4, device=dev, requires_grad=True)
            features = KeyedJaggedTensor(
                keys=["a"],
                values=torch.arange(4, device=dev),
                lengths=torch.tensor([4], device=dev),
            )
            env = {"TORCHREC_GATHER_SELECT_NO_SAVE": "1" if no_save else "0"}
            with patch.dict(os.environ, env):
                out = construct_jagged_tensors(
                    embeddings=table,
                    features=features,
                    embedding_names=["a"],
                    reverse_indices=torch.tensor([0, 1, 1, 7], device=dev),
                    use_gather_select=True,
                )
            node = out["a"].values().grad_fn
            assert node is not None
            while type(node).__name__.startswith(("Split", "View", "AsStrided")):
                node = node.next_functions[0][0]
            return type(node).__name__

        self.assertEqual(gather_node(False), "GatherBackward0")
        self.assertEqual(gather_node(True), "_GatherRowsSaveShapeBackward")

    def test_no_grad_keeps_plain_gather(self) -> None:
        dev = _device()
        table = torch.randn(8, 4, device=dev)
        features = KeyedJaggedTensor(
            keys=["a"],
            values=torch.arange(3, device=dev),
            lengths=torch.tensor([3], device=dev),
        )
        with patch.dict(os.environ, {"TORCHREC_GATHER_SELECT_NO_SAVE": "1"}):
            out = construct_jagged_tensors(
                embeddings=table,
                features=features,
                embedding_names=["a"],
                reverse_indices=torch.tensor([2, 0, 2], device=dev),
                use_gather_select=True,
            )
        self.assertTrue(torch.equal(out["a"].values(), table[[2, 0, 2]]))
