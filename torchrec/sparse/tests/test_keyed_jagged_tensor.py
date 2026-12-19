#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import List, Tuple
from unittest.mock import patch

import torch
import torch.utils._pytree as pytree
from hypothesis import given, settings, strategies as st
from torch.testing import FileCheck
from torchrec.fx import symbolic_trace
from torchrec.sparse.jagged_tensor import (
    _use_known_kjt_output_size,
    ComputeKJTToJTDict,
    JaggedTensor,
    KeyedJaggedTensor,
    kjt_is_equal,
)
from torchrec.test_utils import skip_if_asan_class

torch.fx.wrap("len")


class TestKeyedJaggedTensor(unittest.TestCase):
    def test_known_output_size_uses_device_type_without_justknobs(self) -> None:
        with (
            patch("torch.tpu", object(), create=True),
            patch("torch.accelerator.current_accelerator") as current_accelerator,
            patch("torch._utils_internal.DISABLE_JUSTKNOBS", True),
            patch("torch._utils_internal.justknobs_check") as check,
        ):
            self.assertFalse(_use_known_kjt_output_size("cpu"))
            self.assertFalse(_use_known_kjt_output_size("cuda"))
            self.assertTrue(_use_known_kjt_output_size("tpu"))
            current_accelerator.assert_not_called()
            check.assert_not_called()

    def test_known_output_size_tpu_switch_can_disable_hints(self) -> None:
        with (
            patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
            patch("torch._utils_internal.justknobs_check", return_value=False) as check,
        ):
            self.assertFalse(_use_known_kjt_output_size("tpu"))
            check.assert_called_once_with(
                "ai_infra/apf:torchrec_kjt_known_output_size",
                default=True,
                switchval="tpu",
            )

    def test_permute_cpu_justknobs(self) -> None:
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b", "c"],
            values=torch.tensor([10, 20, 21, 30], dtype=torch.int32),
            lengths=torch.tensor([1, 0, 2, 1], dtype=torch.int32),
            weights=torch.arange(4, dtype=torch.float32),
            stride_per_key_per_rank=[[2], [1], [1]],
        )
        for enabled in (False, True):
            expected_sizes = [4, 5] if enabled else [None, None]
            with (
                self.subTest(enabled=enabled),
                patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
                patch(
                    "torch._utils_internal.justknobs_check",
                    side_effect=lambda name, enabled=enabled, **_: (
                        name == "ai_infra/apf:torchrec_kjt_known_output_size"
                        and enabled
                    ),
                ) as check,
                patch(
                    "torch.ops.fbgemm.permute_1D_sparse_data",
                    wraps=torch.ops.fbgemm.permute_1D_sparse_data,
                ) as permute_op,
            ):
                output = kjt.permute([1, 0, 1])
                check.assert_called_once_with(
                    "ai_infra/apf:torchrec_kjt_known_output_size",
                    default=False,
                    switchval="cpu",
                )
                self.assertEqual(
                    [call.args[4] for call in permute_op.call_args_list], expected_sizes
                )
                self.assertEqual(output.keys(), ["b", "a", "b"])
                torch.testing.assert_close(
                    output.lengths(), torch.tensor([2, 1, 0, 2], dtype=torch.int32)
                )
                torch.testing.assert_close(
                    output.values(),
                    torch.tensor([20, 21, 10, 20, 21], dtype=torch.int32),
                )
                torch.testing.assert_close(
                    output.weights(), torch.tensor([1, 2, 0, 1, 2], dtype=torch.float32)
                )

    def test_dist_init_cpu_justknobs(self) -> None:
        lengths = torch.tensor([2, 0, 1, 3, 0, 1], dtype=torch.int32)
        values = torch.tensor([10, 11, 20, 30, 31, 32, 40], dtype=torch.int32)
        strides = torch.tensor([2, 1, 1, 2], dtype=torch.int32)
        weights = torch.arange(7, dtype=torch.float32)
        recat = torch.tensor([0, 2, 1, 3], dtype=torch.int32)
        for enabled in (False, True):
            expected_sizes = [6, 7] if enabled else [None, None]
            with (
                self.subTest(enabled=enabled),
                patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
                patch("torch._utils_internal.justknobs_check", return_value=enabled),
                patch(
                    "torch.ops.fbgemm.permute_1D_sparse_data",
                    wraps=torch.ops.fbgemm.permute_1D_sparse_data,
                ) as permute_op,
            ):
                output = KeyedJaggedTensor.dist_init(
                    keys=["a", "b"],
                    tensors=[lengths, values, strides, weights],
                    variable_stride_per_key=True,
                    num_workers=2,
                    recat=recat,
                    stride_per_rank=None,
                )
                self.assertEqual(
                    [call.args[4] for call in permute_op.call_args_list], expected_sizes
                )
                torch.testing.assert_close(
                    output.lengths(),
                    torch.tensor([2, 0, 3, 1, 0, 1], dtype=torch.int32),
                )
                torch.testing.assert_close(
                    output.values(), values[[0, 1, 3, 4, 5, 2, 6]]
                )
                torch.testing.assert_close(
                    output.weights(), weights[[0, 1, 3, 4, 5, 2, 6]]
                )

    def test_permute_cpu_empty_values_with_known_output_sizes(self) -> None:
        for stride in (0, 1):
            kjt = KeyedJaggedTensor.from_lengths_sync(
                keys=["a", "b"],
                values=torch.empty(0, dtype=torch.int32),
                lengths=torch.zeros(2 * stride, dtype=torch.int32),
                weights=torch.empty(0, dtype=torch.float32),
                stride_per_key_per_rank=[[stride], [stride]],
            )
            with (
                self.subTest(stride=stride),
                patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
                patch("torch._utils_internal.justknobs_check", return_value=True),
                patch(
                    "torch.ops.fbgemm.permute_1D_sparse_data",
                    wraps=torch.ops.fbgemm.permute_1D_sparse_data,
                ) as permute_op,
            ):
                output = kjt.permute([1, 0, 1])
                self.assertEqual(
                    [call.args[4] for call in permute_op.call_args_list],
                    [3 * stride, 0],
                )
                self.assertEqual(output.keys(), ["b", "a", "b"])
                torch.testing.assert_close(
                    output.lengths(), torch.zeros(3 * stride, dtype=torch.int32)
                )
                torch.testing.assert_close(output.values(), kjt.values())
                torch.testing.assert_close(output.weights(), kjt.weights())

    def test_stride_per_key_per_rank_tensor_or_none(self) -> None:
        layout = torch.tensor([[2], [4]], dtype=torch.int32)
        variable = KeyedJaggedTensor(
            keys=["index_0", "index_1"],
            values=torch.arange(6),
            lengths=torch.ones(6, dtype=torch.int32),
            stride_per_key_per_rank=layout,
        )
        fixed = KeyedJaggedTensor(
            keys=["index_0", "index_1"],
            values=torch.arange(6),
            lengths=torch.ones(6, dtype=torch.int32),
            stride=3,
        )

        self.assertIs(variable.stride_per_key_per_rank_tensor_or_none(), layout)
        self.assertIsNone(fixed.stride_per_key_per_rank_tensor_or_none())

    def test_key_lookup(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        j0 = jag_tensor["index_0"]
        j1 = jag_tensor["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.weights(), torch.Tensor([1.0, 0.5, 1.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0, 3.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([1, 1, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.weights(),
            torch.Tensor([1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            j1.values(),
            torch.Tensor([4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )

    def test_key_lookup_vb(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])
        stride_per_key_per_rank = [[2], [4]]

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )
        j0 = jag_tensor["index_0"]
        j1 = jag_tensor["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.weights(), torch.Tensor([1.0, 0.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([1, 1, 1, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.weights(),
            torch.Tensor([1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            j1.values(),
            torch.Tensor([3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )

    def test_to_dict(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        jag_tensor_dict = jag_tensor.to_dict()
        j0 = jag_tensor_dict["index_0"]
        j1 = jag_tensor_dict["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.weights(), torch.Tensor([1.0, 0.5, 1.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0, 3.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([1, 1, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.weights(),
            torch.Tensor([1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            j1.values(),
            torch.Tensor([4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )

    def test_pytree_kjt(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])
        stride_per_key_per_rank = [[2], [4]]
        inverse_indices = torch.tensor([[0, 1, 0], [0, 0, 0]])

        kjt_0 = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
            stride_per_key_per_rank=stride_per_key_per_rank,
            inverse_indices=(keys, inverse_indices),
        )
        elems, spec = pytree.tree_flatten(kjt_0)
        kjt_1 = pytree.tree_unflatten(elems, spec)

        torch.testing.assert_close(kjt_0.values(), kjt_1.values(), rtol=0, atol=0)
        self.assertIsNone(kjt_0.lengths_or_none())
        self.assertIsNone(kjt_1.lengths_or_none())
        torch.testing.assert_close(kjt_0.weights(), kjt_1.weights(), rtol=0, atol=0)
        torch.testing.assert_close(kjt_0.offsets(), kjt_1.offsets(), rtol=0, atol=0)
        self.assertEqual(kjt_0.keys(), kjt_1.keys())
        self.assertEqual(
            kjt_0.stride_per_key_per_rank(), kjt_1.stride_per_key_per_rank()
        )
        self.assertEqual(kjt_0.inverse_indices()[0], kjt_1.inverse_indices()[0])
        torch.testing.assert_close(
            kjt_0.inverse_indices()[1],
            kjt_1.inverse_indices()[1],
            rtol=0,
            atol=0,
        )

        kjt_0 = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        elems, spec = pytree.tree_flatten(kjt_0)

        # Simulate missing stride_per_key_per_rank and inverse_indices
        spec = pytree.TreeSpec(
            type=spec.type,
            context=spec.context,
            children_specs=spec.children_specs[:4],
        )
        kjt_1 = pytree.tree_unflatten(elems[:4], spec)

        torch.testing.assert_close(kjt_0.values(), kjt_1.values(), rtol=0, atol=0)
        self.assertIsNone(kjt_0.lengths_or_none())
        self.assertIsNone(kjt_1.lengths_or_none())
        torch.testing.assert_close(kjt_0.weights(), kjt_1.weights(), rtol=0, atol=0)
        torch.testing.assert_close(kjt_0.offsets(), kjt_1.offsets(), rtol=0, atol=0)
        self.assertEqual(kjt_0.keys(), kjt_1.keys())
        self.assertEqual(len(kjt_0.stride_per_key_per_rank()), 0)
        self.assertEqual(len(kjt_1.stride_per_key_per_rank()), 0)
        self.assertIsNone(kjt_0.inverse_indices_or_none())
        self.assertIsNone(kjt_1.inverse_indices_or_none())

        kjt_0 = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        elems, spec = pytree.tree_flatten(kjt_0)

        # Simulate extra fields
        with self.assertRaises(ValueError):
            kjt_1 = pytree.tree_unflatten(elems + elems, spec)

    def test_to_dict_vb(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])
        stride_per_key_per_rank = [[2], [4]]

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )
        jag_tensor_dict = jag_tensor.to_dict()
        j0 = jag_tensor_dict["index_0"]
        j1 = jag_tensor_dict["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.weights(), torch.Tensor([1.0, 0.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([1, 1, 1, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.weights(),
            torch.Tensor([1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            j1.values(),
            torch.Tensor([3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )

    def test_to_dict_vb_offsets_match_per_key_cumsum(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        stride_per_key = [3, 0, 1, 5, 2]
        keys = [f"f{i}" for i in range(len(stride_per_key))]
        generator = torch.Generator().manual_seed(0)
        for device in devices:
            for dtype in (torch.int32, torch.int64):
                lengths = torch.randint(
                    0, 4, (sum(stride_per_key),), dtype=dtype, generator=generator
                )
                lengths[3:4] = 0
                kjt = KeyedJaggedTensor(
                    keys=keys,
                    values=torch.arange(int(lengths.sum().item()), device=device),
                    lengths=lengths.to(device),
                    stride_per_key_per_rank=[[s] for s in stride_per_key],
                )
                jt_dict = kjt.to_dict()
                for key, segment in zip(
                    keys, torch.split(lengths.to(device), stride_per_key)
                ):
                    expected = torch.ops.fbgemm.asynchronous_complete_cumsum(segment)
                    offsets = jt_dict[key].offsets()
                    self.assertEqual(offsets.dtype, dtype)
                    self.assertEqual(offsets.device.type, device.type)
                    torch.testing.assert_close(offsets, expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        jt_dict[key].lengths(), segment, rtol=0, atol=0
                    )

    def test_empty(self) -> None:
        keys = ["index_0"]
        values = torch.tensor([])
        lengths = torch.tensor([])
        offsets = torch.tensor([])

        kjt_0 = KeyedJaggedTensor(keys=keys, values=values, lengths=lengths)
        j0 = kjt_0["index_0"]
        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(j0.lengths(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)

        keys = ["index_1"]
        kjt_1 = KeyedJaggedTensor(keys=keys, values=values, offsets=offsets)
        j1 = kjt_1["index_1"]

        self.assertTrue(isinstance(j1, JaggedTensor))
        torch.testing.assert_close(j1.lengths(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), torch.Tensor([]), rtol=0, atol=0)

        combined_kjt = KeyedJaggedTensor.concat([kjt_0, kjt_1])
        j0 = combined_kjt["index_0"]
        j1 = combined_kjt["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(j0.lengths(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)
        self.assertTrue(isinstance(j1, JaggedTensor))
        torch.testing.assert_close(j1.lengths(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), torch.Tensor([]), rtol=0, atol=0)

        kjt_2 = KeyedJaggedTensor.empty()
        self.assertEqual(kjt_2.to_dict(), {})

        kjt_from_script = torch.jit.script(KeyedJaggedTensor.empty)()
        kjt_like = torch.jit.script(KeyedJaggedTensor.empty_like)(kjt_from_script)
        self.assertEqual(kjt_from_script.to_dict(), {})
        self.assertEqual(kjt_like.to_dict(), {})

    def test_empty_to_dict(self) -> None:
        keys = ["index_0", "index_1"]
        values = torch.tensor([])
        lengths = torch.zeros((2, 0), dtype=torch.int32)
        length_per_key = [0, 0]
        empty_lengths = torch.tensor([], dtype=torch.int32)
        expected_offsets = torch.tensor([0], dtype=torch.int32)

        jag_tensor = KeyedJaggedTensor(
            keys=keys, values=values, lengths=lengths, length_per_key=length_per_key
        )
        jag_tensor_dict = jag_tensor.to_dict()
        j0 = jag_tensor_dict["index_0"]
        j1 = jag_tensor_dict["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(j0.lengths(), empty_lengths, rtol=0, atol=0)
        torch.testing.assert_close(j0.offsets(), expected_offsets, rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)
        self.assertTrue(isinstance(j1, JaggedTensor))
        torch.testing.assert_close(j1.lengths(), empty_lengths, rtol=0, atol=0)
        torch.testing.assert_close(j1.offsets(), expected_offsets, rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), torch.Tensor([]), rtol=0, atol=0)

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            keys=keys, values=values, lengths=lengths
        )
        jag_tensor_dict = jag_tensor.to_dict()
        j0 = jag_tensor_dict["index_0"]
        j1 = jag_tensor_dict["index_1"]

        self.assertTrue(isinstance(j0, JaggedTensor))
        torch.testing.assert_close(j0.lengths(), empty_lengths, rtol=0, atol=0)
        torch.testing.assert_close(j0.offsets(), expected_offsets, rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)
        self.assertTrue(isinstance(j1, JaggedTensor))
        torch.testing.assert_close(j1.lengths(), empty_lengths, rtol=0, atol=0)
        torch.testing.assert_close(j1.offsets(), expected_offsets, rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), torch.Tensor([]), rtol=0, atol=0)

    def test_empty_to_dict_1d_lengths(self) -> None:
        # Regression: a 1D empty lengths must yield one empty JaggedTensor per key.
        keys = ["index_0", "index_1"]
        jag_tensor = KeyedJaggedTensor(
            keys=keys,
            values=torch.tensor([]),
            lengths=torch.zeros(0, dtype=torch.int32),
            length_per_key=[0, 0],
        )
        self.assertFalse(jag_tensor.variable_stride_per_key())
        self.assertEqual(jag_tensor.lengths().dim(), 1)

        jag_tensor_dict = jag_tensor.to_dict()
        self.assertEqual(set(jag_tensor_dict.keys()), set(keys))
        for key in keys:
            jt = jag_tensor_dict[key]
            self.assertTrue(isinstance(jt, JaggedTensor))
            torch.testing.assert_close(
                jt.lengths(), torch.tensor([], dtype=torch.int32), rtol=0, atol=0
            )
            torch.testing.assert_close(jt.values(), torch.Tensor([]), rtol=0, atol=0)
            # offsets must be [0], never empty: the TBE bounds check reads
            # offsets.size(0) - 1.
            torch.testing.assert_close(
                jt.offsets(), torch.tensor([0], dtype=torch.int32), rtol=0, atol=0
            )

    def test_split(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        j0, j1 = jag_tensor.split([1, 1])

        self.assertTrue(isinstance(j0, KeyedJaggedTensor))
        self.assertEqual(j0.keys(), ["index_0"])
        self.assertEqual(j1.keys(), ["index_1"])
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.weights(), torch.Tensor([1.0, 0.5, 1.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0, 3.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([1, 1, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.weights(),
            torch.Tensor([1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            j1.values(),
            torch.Tensor([4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )

    def test_empty_vb(self) -> None:
        keys = ["index_0"]
        values = torch.tensor([])
        lengths = torch.tensor([])
        stride_per_key_per_rank = [[]]

        kjt_0 = KeyedJaggedTensor(
            keys=keys,
            values=values,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )
        torch.testing.assert_close(kjt_0.lengths(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(kjt_0.values(), torch.Tensor([]), rtol=0, atol=0)
        self.assertEqual(kjt_0.stride(), 0)

    def test_split_whole(self) -> None:
        jag_tensor = KeyedJaggedTensor(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0]),
            keys=["index_0", "index_1"],
            lengths=torch.IntTensor([1, 1, 0, 2]),
        )
        flag = "torchrec.sparse.jagged_tensor._KJT_SPLIT_WHOLE_FAST_PATH"
        with patch(flag, True):
            (j0,) = jag_tensor.split([2])
        self.assertIs(j0, jag_tensor)
        # A single segment covering every key needs no per-key lengths.
        self.assertIsNone(jag_tensor._length_per_key)

        with patch(flag, False):
            (j1,) = jag_tensor.split([2])
        self.assertIs(j1, jag_tensor)
        self.assertEqual(jag_tensor._length_per_key, [2, 2])

    def test_split_vb(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        keys = ["index_0", "index_1", "index_2", "index_3"]
        lengths = torch.IntTensor([2, 0, 1, 1, 1, 3, 0, 2])
        stride_per_key_per_rank = [[3], [0], [1], [4]]
        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )
        j0, j1, j2 = jag_tensor.split([1, 1, 2])

        self.assertTrue(isinstance(j0, KeyedJaggedTensor))
        self.assertEqual(j0.keys(), ["index_0"])
        self.assertEqual(j1.keys(), ["index_1"])
        self.assertEqual(j2.keys(), ["index_2", "index_3"])
        self.assertEqual(j0.stride(), 4)
        self.assertEqual(j1.stride(), 4)
        self.assertEqual(j2.stride(), 4)
        torch.testing.assert_close(
            j0.lengths(), torch.IntTensor([2, 0, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j0.values(), torch.Tensor([1.0, 2.0, 3.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(j1.lengths(), torch.IntTensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(
            j2.lengths(), torch.IntTensor([1, 1, 3, 0, 2]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j2.values(),
            torch.Tensor([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            rtol=0,
            atol=0,
        )

        j0, j1, j2, j3 = jag_tensor.split([0, 3, 0, 1])
        self.assertTrue(isinstance(j0, KeyedJaggedTensor))
        self.assertEqual(j0.keys(), [])
        self.assertEqual(j1.keys(), ["index_0", "index_1", "index_2"])
        self.assertEqual(j2.keys(), [])
        self.assertEqual(j3.keys(), ["index_3"])
        self.assertEqual(j0.stride(), 4)
        self.assertEqual(j1.stride(), 4)
        self.assertEqual(j2.stride(), 4)
        self.assertEqual(j3.stride(), 4)
        torch.testing.assert_close(j0.lengths(), torch.IntTensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(
            j1.lengths(), torch.IntTensor([2, 0, 1, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j1.values(), torch.Tensor([1.0, 2.0, 3.0, 4.0]), rtol=0, atol=0
        )
        torch.testing.assert_close(j2.lengths(), torch.IntTensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j2.values(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(
            j3.lengths(), torch.IntTensor([1, 3, 0, 2]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j3.values(),
            torch.Tensor([5.0, 6.0, 7.0, 8.0, 9.0, 10.0]),
            rtol=0,
            atol=0,
        )

    def test_zero_split(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )
        j0, j1 = jag_tensor.split([0, 2])

        self.assertTrue(isinstance(j0, KeyedJaggedTensor))
        self.assertEqual(j0.keys(), [])
        torch.testing.assert_close(j0.lengths(), torch.IntTensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j0.weights(), torch.Tensor([]), rtol=0, atol=0)
        torch.testing.assert_close(j0.values(), torch.Tensor([]), rtol=0, atol=0)
        self.assertEqual(j0.stride(), 3)

        self.assertEqual(j1.keys(), ["index_0", "index_1"])
        torch.testing.assert_close(
            j1.lengths(),
            torch.IntTensor([2, 0, 1, 1, 1, 3]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(j1.weights(), weights, rtol=0, atol=0)
        torch.testing.assert_close(j1.values(), values, rtol=0, atol=0)
        self.assertEqual(j1.stride(), 3)

    def test_permute_w_weights(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3, 0])
        keys = ["index_0", "index_1", "index_2"]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            weights=weights,
        )

        indices = [1, 0, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)
        self.assertEqual(permuted_jag_tensor.keys(), ["index_1", "index_0", "index_2"])
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 3, 5, 8],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values(),
            torch.Tensor([3.0, 4.0, 5.0, 1.0, 2.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths(),
            torch.IntTensor([1, 1, 1, 0, 2, 0, 0, 3, 0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.weights(),
            torch.Tensor([1.5, 1.0, 0.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )

    def test_permute(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3, 0])
        keys = ["index_0", "index_1", "index_2"]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )

        indices = [1, 0, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(permuted_jag_tensor.keys(), ["index_1", "index_0", "index_2"])
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 3, 5, 8],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values(),
            torch.Tensor([3.0, 4.0, 5.0, 1.0, 2.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths(),
            torch.IntTensor([1, 1, 1, 0, 2, 0, 0, 3, 0]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    def test_permute_vb(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        lengths = torch.IntTensor([1, 0, 1, 3, 0, 1, 0, 2, 0])
        keys = ["index_0", "index_1", "index_2"]
        stride_per_key_per_rank = [[2], [4], [3]]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        indices = [1, 0, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(permuted_jag_tensor.keys(), ["index_1", "index_0", "index_2"])
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 5, 6, 8],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values(),
            torch.Tensor([2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths(),
            torch.IntTensor([1, 3, 0, 1, 1, 0, 0, 2, 0]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    def test_permute_vb_duplicate(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        lengths = torch.IntTensor([1, 0, 1, 3, 0, 1, 0, 2, 0])
        keys = ["index_0", "index_1", "index_2"]
        stride_per_key_per_rank = [[2], [4], [3]]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        indices = [1, 1, 0, 0, 2, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(
            permuted_jag_tensor.keys(),
            ["index_1", "index_1", "index_0", "index_0", "index_2", "index_2"],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values(),
            torch.Tensor(
                [
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    1.0,
                    1.0,
                    7.0,
                    8.0,
                    7.0,
                    8.0,
                ]
            ),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths(),
            torch.IntTensor([1, 3, 0, 1, 1, 3, 0, 1, 1, 0, 1, 0, 0, 2, 0, 0, 2, 0]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    def test_permute_duplicates(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3, 0])
        keys = ["index_0", "index_1", "index_2"]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )

        indices = [1, 0, 2, 1, 1]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(
            permuted_jag_tensor.keys(),
            ["index_1", "index_0", "index_2", "index_1", "index_1"],
        )
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 3, 5, 8, 11, 14],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values(),
            torch.Tensor(
                [
                    3.0,
                    4.0,
                    5.0,
                    1.0,
                    2.0,
                    6.0,
                    7.0,
                    8.0,
                    3.0,
                    4.0,
                    5.0,
                    3.0,
                    4.0,
                    5.0,
                ]
            ),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths(),
            torch.IntTensor([1, 1, 1, 0, 2, 0, 0, 3, 0, 1, 1, 1, 1, 1, 1]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    def test_concat(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        keys = ["index_0", "index_1", "index_2"]
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3, 0, 0, 1, 0])

        kjt_expected = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )
        kjt_actual = KeyedJaggedTensor.concat(
            [
                KeyedJaggedTensor.from_lengths_sync(
                    values=values[:4],
                    keys=keys[:1],
                    lengths=lengths[:4],
                ),
                KeyedJaggedTensor.from_lengths_sync(
                    values=values[4:],
                    keys=keys[1:],
                    lengths=lengths[4:],
                ),
            ],
        )
        torch.testing.assert_close(
            kjt_expected.lengths(), kjt_actual.lengths(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            kjt_expected.offsets(), kjt_actual.offsets(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            kjt_expected.values(), kjt_actual.values(), rtol=0, atol=0
        )
        # pyrefly: ignore[bad-argument-type]
        self.assertListEqual(kjt_expected._length_per_key, kjt_actual._length_per_key)

    def test_concat_fxable(self) -> None:
        class MyModule(torch.nn.Module):
            def forward(self, inputs: List[KeyedJaggedTensor]) -> KeyedJaggedTensor:
                return KeyedJaggedTensor.concat(inputs)

        m = MyModule()

        # input
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        keys = ["index_0", "index_1", "index_2"]
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3, 0, 0, 1, 0])
        kjt_1 = KeyedJaggedTensor.from_lengths_sync(
            values=values[:4],
            keys=keys[:1],
            lengths=lengths[:4],
        )
        kjt_2 = KeyedJaggedTensor.from_lengths_sync(
            values=values[4:],
            keys=keys[1:],
            lengths=lengths[4:],
        )
        inputs = [kjt_1, kjt_2]

        # ensure that symbolic tracing works
        gm = torch.fx.symbolic_trace(m)
        kjt_expected = m(inputs)
        kjt_actual = gm(inputs)

        torch.testing.assert_close(
            kjt_expected.lengths(), kjt_actual.lengths(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            kjt_expected.offsets(), kjt_actual.offsets(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            kjt_expected.values(), kjt_actual.values(), rtol=0, atol=0
        )
        self.assertListEqual(kjt_expected._length_per_key, kjt_actual._length_per_key)

    def test_length_vs_offset(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8])
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3])

        j_offset = KeyedJaggedTensor.from_offsets_sync(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )

        j_lens = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            weights=weights,
        )

        torch.testing.assert_close(j_offset.lengths(), j_lens.lengths(), rtol=0, atol=0)
        # TO DO: T88149179
        torch.testing.assert_close(
            j_offset.offsets(), j_lens.offsets().int(), rtol=0, atol=0
        )

    def test_2d(self) -> None:
        values = torch.Tensor([[i * 0.5, i * 1.0, i * 1.5] for i in range(1, 9)])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        j = KeyedJaggedTensor.from_offsets_sync(
            values=values,
            weights=weights,
            keys=keys,
            offsets=offsets,
        )
        j_0 = j["index_0"]

        torch.testing.assert_close(
            j_0.lengths(), torch.IntTensor([2, 0, 1]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            j_0.values(),
            torch.Tensor(
                [
                    [0.5, 1.0, 1.5],
                    [1.0, 2.0, 3.0],
                    [1.5, 3.0, 4.5],
                ],
            ),
            rtol=0,
            atol=0,
        )

    def test_float_lengths_offsets_throws(self) -> None:
        values = torch.rand((7, 3))
        keys = ["f1", "f2"]
        # torch.Tensor([3, 4]) also fails
        #  param but got `Type[float]`.
        # pyrefly: ignore[bad-argument-type]
        lengths = torch.tensor([3, 4], dtype=float)
        #  param but got `Type[float]`.
        # pyrefly: ignore[bad-argument-type]
        offsets = torch.tensor([0, 3, 7], dtype=float)

        with self.assertRaises(AssertionError):
            KeyedJaggedTensor.from_lengths_sync(
                keys=keys, values=values, lengths=lengths
            )
        with self.assertRaises(AssertionError):
            KeyedJaggedTensor.from_offsets_sync(
                keys=keys, values=values, offsets=offsets
            )

    def test_scriptable(self) -> None:
        class MyModule(torch.nn.Module):
            def forward(self, input: KeyedJaggedTensor) -> torch.Tensor:
                values = input["any"].values()
                return values

        m = MyModule()
        torch.jit.script(m)

    def test_to(self) -> None:
        j = KeyedJaggedTensor.from_offsets_sync(
            offsets=torch.tensor([0, 2, 2, 3, 4, 5, 8]),
            values=torch.arange(8),
            weights=torch.arange(8 * 10),
            keys=["index_0", "index_1"],
        )
        j2 = j.to(device=torch.device("cpu"))
        torch.testing.assert_close(j.offsets(), j2.offsets(), rtol=0, atol=0)
        torch.testing.assert_close(j.lengths(), j2.lengths(), rtol=0, atol=0)
        torch.testing.assert_close(j.values(), j2.values(), rtol=0, atol=0)
        torch.testing.assert_close(j.weights(), j2.weights(), rtol=0, atol=0)

    def test_string_none(self) -> None:
        jag_tensor = KeyedJaggedTensor(
            [],
            torch.Tensor(),
        )

        self.assertEqual(
            str(jag_tensor),
            """KeyedJaggedTensor()\n""",
        )

    def test_string_basic(self) -> None:
        values = torch.Tensor([1.0])
        keys = ["key"]
        offsets = torch.IntTensor([0, 1])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
        )

        self.assertEqual(
            str(jag_tensor),
            """KeyedJaggedTensor({\n    "key": [[1.0]]\n})\n""",
        )

    def test_string_values(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
        )

        self.assertEqual(
            str(jag_tensor),
            'KeyedJaggedTensor({\n    "index_0": [[1.0, 2.0], [], [3.0]],\n'
            '    "index_1": [[4.0], [5.0], [6.0, 7.0, 8.0]]\n})\n',
        )

    def test_string_weights(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )

        self.assertEqual(
            str(jag_tensor),
            'KeyedJaggedTensor({\n    "index_0": {\n'
            '        "values": [[1.0, 2.0], [], [3.0]],\n'
            '        "weights": [[1.0, 0.5], [], [1.5]]\n'
            '    },\n    "index_1": {\n'
            '        "values": [[4.0], [5.0], [6.0, 7.0, 8.0]],\n'
            '        "weights": [[1.0], [0.5], [1.0, 1.0, 1.5]]\n    }\n})\n',
        )

    def test_string_vb(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 2, 2, 3, 4, 5, 8])
        stride_per_key_per_rank = [[1, 1], [1, 3]]

        jag_tensor = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        self.assertEqual(
            str(jag_tensor),
            'KeyedJaggedTensor({\n    "index_0": {\n        '
            '"values": [[1.0, 2.0], []],\n        '
            '"weights": [[1.0, 0.5], []]\n    },\n    '
            '"index_1": {\n        '
            '"values": [[3.0], [4.0], [5.0], [6.0, 7.0, 8.0]],\n        '
            '"weights": [[1.5], [1.0], [0.5], [1.0, 1.0, 1.5]]\n    }\n})\n',
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_record_stream(self) -> None:
        j = KeyedJaggedTensor.from_offsets_sync(
            offsets=torch.tensor([0, 2, 2, 3, 4, 5, 8]),
            values=torch.arange(8),
            weights=torch.arange(8 * 10),
            keys=["index_0", "index_1"],
        ).to(torch.device("cuda"))
        j.record_stream(torch.cuda.current_stream())

    def test_equality(self) -> None:
        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8])
        lengths = torch.IntTensor([0, 2, 0, 1, 1, 1, 0, 3])
        """
        KJT looks like, represented from the inputs above
        #              0         1        2         3    <-- dim_1
        # "index_0"   None  [1.0, 2.0]  None     [3.0]
        # "index_1"   [4.0]    [5.0]    None [1.0, 1.0, 1.5]
        #   ^
        #  dim_0
        """
        kt = KeyedJaggedTensor.from_offsets_sync(
            values=values,
            keys=keys,
            offsets=offsets,
        )

        kt_2 = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )

        kt_3 = KeyedJaggedTensor(
            values=values,
            keys=["index_1", "index_0"],
            offsets=offsets,
        )

        kt_4 = KeyedJaggedTensor(
            values=torch.Tensor([10.0, 4.0, 2.0, 5.0, 2.0, 6.0, 9.0, 8.0]),
            keys=keys,
            lengths=lengths,
        )

        kt_5 = KeyedJaggedTensor(
            values=values,
            keys=["index_0"],
            offsets=offsets,
        )

        weighted_kt = KeyedJaggedTensor.from_offsets_sync(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )

        self.assertTrue(kjt_is_equal(kt, kt_2))  # base check
        self.assertFalse(kjt_is_equal(kt, kt_3))  # different order of keys
        self.assertFalse(kjt_is_equal(kt, kt_4))  # different values
        self.assertFalse(kjt_is_equal(kt, kt_5))  # different keys
        self.assertFalse(kjt_is_equal(kt, weighted_kt))  # different weights

        # Different lengths
        lengths = torch.IntTensor([1, 2, 3, 4, 5, 6, 7, 8])
        lengths_2 = torch.IntTensor([8, 7, 6, 5, 4, 3, 2, 1])
        kt_length_1 = KeyedJaggedTensor.from_lengths_sync(
            values=values, keys=keys, lengths=lengths
        )
        kt_length_2 = KeyedJaggedTensor.from_lengths_sync(
            values=values, keys=keys, lengths=lengths_2
        )
        self.assertFalse(kjt_is_equal(kt_length_1, kt_length_2))

        # Different offsets
        offsets_2 = torch.IntTensor([8, 4, 1, 5, 0, 1, 2, 1, 2])
        kt_offset_1 = KeyedJaggedTensor.from_offsets_sync(
            values=values, keys=keys, offsets=offsets
        )
        kt_offset_2 = KeyedJaggedTensor.from_offsets_sync(
            values=values, keys=keys, offsets=offsets_2
        )
        self.assertFalse(kjt_is_equal(kt_offset_1, kt_offset_2))

        # Different length_per_key and offset_per_key
        length_per_key_1 = [4, 4]
        length_per_key_2 = [3, 5]
        offset_per_key_1 = [0, 4]
        offset_per_key_2 = [0, 3]
        kt_lpk_opk_1 = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            length_per_key=length_per_key_1,
            offset_per_key=offset_per_key_1,
        )
        kt_lpk_opk_2 = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            length_per_key=length_per_key_2,
            offset_per_key=offset_per_key_2,
        )
        self.assertFalse(kjt_is_equal(kt_lpk_opk_1, kt_lpk_opk_2))

        # None values in optional fields
        kt_none_fields = KeyedJaggedTensor(values=values, keys=keys, offsets=offsets)
        kt_some_fields = KeyedJaggedTensor(
            values=values, keys=keys, offsets=offsets, lengths=lengths, weights=weights
        )
        self.assertFalse(kjt_is_equal(kt_none_fields, kt_some_fields))

        # Empty KeyedJaggedTensor
        kt_empty = KeyedJaggedTensor(
            values=torch.Tensor([]), keys=[], offsets=torch.IntTensor([])
        )
        self.assertTrue(kjt_is_equal(kt_empty, kt_empty))
        self.assertFalse(kjt_is_equal(kt, kt_empty))

        # Non-KeyedJaggedTensor input
        non_kjt_input = "not a KeyedJaggedTensor instance"
        # pyrefly: ignore[bad-argument-type]
        self.assertFalse(kjt_is_equal(kt, non_kjt_input))

    def test_meta_device_compatibility(self) -> None:
        keys = ["index_0", "index_1", "index_2", "index_3"]
        lengths = torch.tensor(
            [2, 0, 1, 1, 1, 3, 0, 2],
            device=torch.device("meta"),
        )
        offsets = torch.tensor(
            [0, 2, 2, 3, 4, 5, 8, 8, 10],
            device=torch.device("meta"),
        )
        values = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            device=torch.device("meta"),
        )
        weights = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            device=torch.device("meta"),
        )
        kjt = KeyedJaggedTensor(
            keys=keys,
            values=values,
            weights=weights,
            lengths=lengths,
        )

        kjt.sync()
        kjt.unsync()

        jt_dict = kjt.to_dict()
        kjt = KeyedJaggedTensor.from_jt_dict(jt_dict)

        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=keys, values=values, weights=weights, lengths=lengths
        )

        kjt = KeyedJaggedTensor.from_offsets_sync(
            keys=keys, values=values, weights=weights, offsets=offsets
        )

        # test empty keys case
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=[],
            values=torch.tensor([], device=torch.device("meta")),
            lengths=torch.tensor([], device=torch.device("meta")),
        )

    def test_vbe_kjt_stride(self) -> None:
        inverse_indices = torch.tensor([[0, 1, 0], [0, 0, 0]])
        kjt = KeyedJaggedTensor(
            keys=["f1", "f2", "f3"],
            values=torch.tensor([5, 6, 7, 1, 2, 3, 0, 1]),
            lengths=torch.tensor([3, 3, 2]),
            stride_per_key_per_rank=[[2], [1]],
            inverse_indices=(["f1", "f2"], inverse_indices),
        )

        self.assertEqual(kjt.stride(), inverse_indices.shape[-1])

    def test_empty_like_basic(self) -> None:
        # Setup: Create a weighted KJT with explicit stride
        values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        offsets = torch.tensor([0, 2, 2, 3, 4, 5, 8])

        kjt = KeyedJaggedTensor(
            values=values,
            keys=keys,
            offsets=offsets,
            weights=weights,
        )

        # Execute: Create an empty_like KJT
        empty_kjt = KeyedJaggedTensor.empty_like(kjt)

        # Assert: Verify the empty KJT has the same structure but empty tensors
        self.assertEqual(empty_kjt.keys(), [])
        self.assertEqual(empty_kjt.device(), kjt.device())
        self.assertEqual(empty_kjt.values().dtype, kjt.values().dtype)
        self.assertEqual(empty_kjt.values().numel(), 0)
        self.assertEqual(empty_kjt.lengths().numel(), 0)
        self.assertEqual(empty_kjt.weights().numel(), 0)
        self.assertEqual(empty_kjt.weights().dtype, kjt.weights().dtype)
        # Assert: Verify stride is preserved
        self.assertEqual(empty_kjt.stride(), kjt.stride())
        # Assert: Verify stride_per_key_per_rank is None (since original KJT doesn't have it)
        self.assertIsNone(empty_kjt._stride_per_key_per_rank)

    def test_empty_like_without_weights(self) -> None:
        # Setup: Create a non-weighted KJT with explicit stride
        values = torch.tensor([1.0, 2.0, 3.0, 4.0])
        keys = ["index_0"]
        lengths = torch.tensor([2, 2])

        kjt = KeyedJaggedTensor(
            values=values,
            keys=keys,
            lengths=lengths,
        )

        # Execute: Create an empty_like KJT
        empty_kjt = KeyedJaggedTensor.empty_like(kjt)

        # Assert: Verify the empty KJT has no weights
        self.assertEqual(empty_kjt.keys(), [])
        self.assertEqual(empty_kjt.values().numel(), 0)
        self.assertEqual(empty_kjt.lengths().numel(), 0)
        self.assertIsNone(empty_kjt.weights_or_none())
        # Assert: Verify stride is preserved
        self.assertEqual(empty_kjt.stride(), kjt.stride())
        # Assert: Verify stride_per_key_per_rank is None (since original KJT doesn't have it)
        self.assertIsNone(empty_kjt._stride_per_key_per_rank)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_empty_like_with_device(self) -> None:
        # Setup: Create a KJT on CPU
        values = torch.tensor([1.0, 2.0, 3.0])
        weights = torch.tensor([0.1, 0.2, 0.3])
        keys = ["index_0"]
        lengths = torch.tensor([3])

        kjt = KeyedJaggedTensor(
            values=values,
            keys=keys,
            lengths=lengths,
            weights=weights,
        )

        # Execute: Create an empty_like KJT on CUDA device (cross-device)
        empty_kjt = KeyedJaggedTensor.empty_like(kjt, device=torch.device("cuda"))

        # Assert: Verify the empty KJT preserves structure and is on the correct device
        self.assertEqual(empty_kjt.keys(), kjt.keys())
        self.assertEqual(empty_kjt.device().type, "cuda")
        self.assertEqual(empty_kjt.values().dtype, kjt.values().dtype)
        self.assertEqual(empty_kjt.weights().dtype, kjt.weights().dtype)
        # Assert: Verify tensors are allocated on CUDA
        self.assertTrue(empty_kjt.values().is_cuda)
        self.assertTrue(empty_kjt.lengths().is_cuda)
        self.assertTrue(empty_kjt.weights().is_cuda)
        # Assert: Verify tensor sizes match the original
        self.assertEqual(empty_kjt.values().size(), kjt.values().size())
        self.assertEqual(empty_kjt.weights().size(), kjt.weights().size())
        self.assertEqual(empty_kjt.lengths().size(), kjt.lengths().size())

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_empty_like_with_device_and_inverse_indices(self) -> None:
        # Setup: Create a KJT with inverse_indices on CPU
        values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        keys = ["index_0", "index_1"]
        lengths = torch.tensor([3, 3])
        stride_per_key_per_rank = [[1], [1]]
        inverse_indices = torch.tensor([[0, 1, 0], [0, 0, 0]])

        kjt = KeyedJaggedTensor(
            values=values,
            keys=keys,
            lengths=lengths,
            weights=weights,
            stride_per_key_per_rank=stride_per_key_per_rank,
            inverse_indices=(keys, inverse_indices),
        )

        # Execute: Create an empty_like KJT on CUDA device (cross-device)
        empty_kjt = KeyedJaggedTensor.empty_like(kjt, device=torch.device("cuda"))

        # Assert: Verify the empty KJT preserves structure and is on the correct device
        self.assertEqual(empty_kjt.keys(), kjt.keys())
        self.assertEqual(empty_kjt.device().type, "cuda")
        self.assertEqual(empty_kjt.values().dtype, kjt.values().dtype)
        self.assertEqual(empty_kjt.weights().dtype, kjt.weights().dtype)
        # Assert: Verify tensors are allocated on CUDA
        self.assertTrue(empty_kjt.values().is_cuda)
        self.assertTrue(empty_kjt.lengths().is_cuda)
        self.assertTrue(empty_kjt.weights().is_cuda)
        # Assert: Verify tensor sizes match the original
        self.assertEqual(empty_kjt.values().size(), kjt.values().size())
        self.assertEqual(empty_kjt.weights().size(), kjt.weights().size())
        self.assertEqual(empty_kjt.lengths().size(), kjt.lengths().size())
        # Assert: Verify stride_per_key_per_rank is preserved
        self.assertEqual(
            empty_kjt.stride_per_key_per_rank(), kjt.stride_per_key_per_rank()
        )
        # Assert: Verify inverse_indices are preserved and on CUDA
        self.assertIsNotNone(empty_kjt.inverse_indices_or_none())
        empty_inverse_indices = empty_kjt.inverse_indices()
        kjt_inverse_indices = kjt.inverse_indices()
        self.assertEqual(empty_inverse_indices[0], kjt_inverse_indices[0])
        self.assertTrue(empty_inverse_indices[1].is_cuda)
        self.assertEqual(empty_inverse_indices[1].size(), kjt_inverse_indices[1].size())

    def test_empty_like_with_stride_per_key_per_rank(self) -> None:
        # Setup: Create a KJT with variable stride per key
        values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        keys = ["index_0", "index_1"]
        lengths = torch.tensor([2, 1, 3])
        stride_per_key_per_rank = [[2], [1]]

        kjt = KeyedJaggedTensor(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        # Execute: Create an empty_like KJT
        empty_kjt = KeyedJaggedTensor.empty_like(kjt)

        # Assert: Verify stride per key per rank is preserved
        self.assertEqual(empty_kjt.keys(), [])
        self.assertTrue(empty_kjt.variable_stride_per_key())
        self.assertEqual(empty_kjt.values().numel(), 0)
        # Assert: Verify stride_per_key_per_rank is correctly preserved
        self.assertEqual(
            empty_kjt.stride_per_key_per_rank(), kjt.stride_per_key_per_rank()
        )
        self.assertIsNotNone(empty_kjt._stride_per_key_per_rank)
        torch.testing.assert_close(
            empty_kjt._stride_per_key_per_rank,
            # pyrefly: ignore[bad-argument-type]
            kjt._stride_per_key_per_rank,
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_copy_basic(self) -> None:
        # Setup: Create source KJT on CPU and destination KJT on CUDA
        source_values = torch.tensor([1.0, 2.0, 3.0, 4.0])
        source_weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
        source_lengths = torch.tensor([2, 2])
        keys = ["index_0"]

        source_kjt = KeyedJaggedTensor(
            values=source_values,
            keys=keys,
            lengths=source_lengths,
            weights=source_weights,
        )

        dest_values = torch.zeros(4, device=torch.device("cuda"))
        dest_weights = torch.zeros(4, device=torch.device("cuda"))
        dest_lengths = torch.zeros(2, dtype=torch.int64, device=torch.device("cuda"))

        dest_kjt = KeyedJaggedTensor(
            values=dest_values,
            keys=keys,
            lengths=dest_lengths,
            weights=dest_weights,
        )

        # Execute: Copy source KJT (CPU) to destination KJT (CUDA)
        result_kjt = dest_kjt.copy_(source_kjt)

        # Assert: Verify the destination KJT has the source values
        torch.testing.assert_close(
            result_kjt.values().cpu(), source_values, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result_kjt.weights().cpu(), source_weights, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result_kjt.lengths().cpu(), source_lengths, rtol=0, atol=0
        )
        self.assertIs(result_kjt, dest_kjt)
        # Assert: Verify tensors are on CUDA
        self.assertTrue(result_kjt.values().is_cuda)
        self.assertTrue(result_kjt.weights().is_cuda)
        self.assertTrue(result_kjt.lengths().is_cuda)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_copy_without_weights(self) -> None:
        # Setup: Create source KJT on CPU and destination KJT on CUDA without weights
        source_values = torch.tensor([5.0, 6.0, 7.0])
        source_lengths = torch.tensor([1, 2])
        keys = ["index_0"]

        source_kjt = KeyedJaggedTensor(
            values=source_values,
            keys=keys,
            lengths=source_lengths,
        )

        dest_values = torch.zeros(3, device=torch.device("cuda"))
        dest_lengths = torch.zeros(2, dtype=torch.int64, device=torch.device("cuda"))

        dest_kjt = KeyedJaggedTensor(
            values=dest_values,
            keys=keys,
            lengths=dest_lengths,
        )

        # Execute: Copy source KJT (CPU) to destination KJT (CUDA)
        result_kjt = dest_kjt.copy_(source_kjt)

        # Assert: Verify the destination KJT has the source values
        torch.testing.assert_close(
            result_kjt.values().cpu(), source_values, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result_kjt.lengths().cpu(), source_lengths, rtol=0, atol=0
        )
        # Assert: Verify tensors are on CUDA
        self.assertTrue(result_kjt.values().is_cuda)
        self.assertTrue(result_kjt.lengths().is_cuda)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_copy_with_offsets(self) -> None:
        # Setup: Create source KJT on CPU and destination KJT on CUDA with offsets
        source_values = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
        source_offsets = torch.tensor([0, 2, 5])
        keys = ["index_0", "index_1"]

        source_kjt = KeyedJaggedTensor(
            values=source_values,
            keys=keys,
            offsets=source_offsets,
        )

        dest_values = torch.zeros(5, device=torch.device("cuda"))
        dest_offsets = torch.zeros(3, dtype=torch.int64, device=torch.device("cuda"))

        dest_kjt = KeyedJaggedTensor(
            values=dest_values,
            keys=keys,
            offsets=dest_offsets,
        )

        # Execute: Copy source KJT (CPU) to destination KJT (CUDA)
        result_kjt = dest_kjt.copy_(source_kjt)

        # Assert: Verify the destination KJT has the source values and offsets
        torch.testing.assert_close(
            result_kjt.values().cpu(), source_values, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result_kjt.offsets().cpu(), source_offsets, rtol=0, atol=0
        )
        self.assertTrue(result_kjt.values().is_cuda)
        self.assertTrue(result_kjt.offsets().is_cuda)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "CUDA is not available",
    )
    def test_copy_non_blocking(self) -> None:
        # Setup: Create source KJT on CPU and destination KJT on CUDA
        source_values = torch.tensor([1.0, 2.0, 3.0])
        source_lengths = torch.tensor([3])
        keys = ["index_0"]

        source_kjt = KeyedJaggedTensor(
            values=source_values,
            keys=keys,
            lengths=source_lengths,
        )

        dest_values = torch.zeros(3, device=torch.device("cuda"))
        dest_lengths = torch.zeros(1, dtype=torch.int64, device=torch.device("cuda"))

        dest_kjt = KeyedJaggedTensor(
            values=dest_values,
            keys=keys,
            lengths=dest_lengths,
        )

        # Execute: Copy source KJT (CPU) to destination KJT (CUDA) with non_blocking=True
        result_kjt = dest_kjt.copy_(source_kjt, non_blocking=True)

        # Assert: Verify the copy succeeded
        torch.testing.assert_close(
            result_kjt.values().cpu(), source_values, rtol=0, atol=0
        )
        torch.testing.assert_close(
            result_kjt.lengths().cpu(), source_lengths, rtol=0, atol=0
        )
        # Assert: Verify tensors are on CUDA
        self.assertTrue(result_kjt.values().is_cuda)
        self.assertTrue(result_kjt.lengths().is_cuda)

    def test_clear_storage(self) -> None:
        kjt = KeyedJaggedTensor(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            keys=["index_0", "index_1"],
            lengths=torch.IntTensor([1, 0, 2, 3]),
            weights=torch.Tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        )
        assert kjt._lengths is not None
        assert kjt._weights is not None
        self.assertGreater(kjt._values.untyped_storage().nbytes(), 0)
        self.assertGreater(kjt._lengths.untyped_storage().nbytes(), 0)
        self.assertGreater(kjt._weights.untyped_storage().nbytes(), 0)
        kjt.clear_storage()
        self.assertEqual(kjt._values.untyped_storage().nbytes(), 0)
        self.assertEqual(kjt._lengths.untyped_storage().nbytes(), 0)
        self.assertEqual(kjt._weights.untyped_storage().nbytes(), 0)


class TestKeyedJaggedTensorScripting(unittest.TestCase):
    def test_scriptable_vb_permute_does_not_check_justknobs(self) -> None:
        class MyModule(torch.nn.Module):
            def forward(self, input: KeyedJaggedTensor) -> torch.Tensor:
                return input.permute([1, 0, 1]).values()

        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b", "c"],
            values=torch.tensor([10, 20, 21, 30], dtype=torch.int32),
            lengths=torch.tensor([1, 0, 2, 1], dtype=torch.int32),
            stride_per_key_per_rank=[[2], [1], [1]],
        )
        with (
            patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
            patch("torch._utils_internal.justknobs_check", return_value=True) as check,
        ):
            scripted = torch.jit.script(MyModule())
            torch.testing.assert_close(
                scripted(kjt), torch.tensor([20, 21, 10, 20, 21], dtype=torch.int32)
            )
            check.assert_not_called()

    def test_scriptable_forward(self) -> None:
        class MyModule(torch.nn.Module):
            def forward(self, input: KeyedJaggedTensor) -> KeyedJaggedTensor:
                input["any"].values()
                input.dist_labels()
                input.dist_splits([1, 2])
                return KeyedJaggedTensor.dist_init(
                    keys=input.keys(),
                    tensors=input.dist_tensors(),
                    variable_stride_per_key=False,
                    num_workers=2,
                    recat=torch.tensor([]),
                    stride_per_rank=[2, 3],
                )

        m = MyModule()
        torch.jit.script(m)

    def test_scriptable_split(self) -> None:
        class MyModule(torch.nn.Module):
            def forward(self, input: KeyedJaggedTensor) -> List[KeyedJaggedTensor]:
                return input.split([1, 0, 1])

        m = MyModule()
        torch.jit.script(m)

    def test_scriptable_init(self) -> None:
        def create_kjt() -> KeyedJaggedTensor:
            return KeyedJaggedTensor.from_offsets_sync(
                values=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                weights=torch.tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
                keys=["index_0", "index_1"],
                offsets=torch.tensor([0, 0, 2, 2, 3, 4, 5, 5, 8], dtype=torch.int32),
            )

        def create_vb_kjt() -> KeyedJaggedTensor:
            return KeyedJaggedTensor.from_offsets_sync(
                values=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                weights=torch.tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
                keys=["index_0", "index_1"],
                offsets=torch.tensor([0, 0, 2, 2, 3, 4, 5, 5, 8], dtype=torch.int32),
                stride_per_key_per_rank=[[2], [4]],
            )

        # assert that we can script KJT creation
        torch.jit.script(create_kjt)
        torch.jit.script(create_vb_kjt)

    def test_scriptable_empty(self) -> None:
        def create_empty() -> KeyedJaggedTensor:
            return KeyedJaggedTensor.empty()

        def create_empty_weighted() -> KeyedJaggedTensor:
            return KeyedJaggedTensor.empty(is_weighted=True)

        # assert that we can script KJT creation
        torch.jit.script(create_empty)
        torch.jit.script(create_empty_weighted)


class TestKeyedJaggedTensorTracingScripting(unittest.TestCase):
    def test_jit_tracable(self) -> None:
        # This module will simply go through the constructor of the
        # KeyedJaggedTensor to construct it with multiple different batch sizes
        class MyModule(torch.nn.Module):
            def forward(
                self, offsets: torch.Tensor, values: torch.Tensor, weights: torch.Tensor
            ) -> torch.Tensor:
                j = KeyedJaggedTensor.from_offsets_sync(
                    offsets=offsets,
                    values=values,
                    weights=weights,
                    keys=["index_0", "index_1"],
                )
                return j["index_0"].offsets()

        sample_2 = (
            torch.tensor([0, 2, 2]),
            torch.arange(2),
            torch.arange(2 * 10),
        )
        sample_6 = (
            torch.tensor([0, 2, 2, 3, 4, 6, 8]),
            torch.arange(8),
            torch.arange(8 * 10),
        )
        m = MyModule()
        model_eager_traced: torch.jit.ScriptModule = torch.jit.trace(
            m, sample_2, strict=False
        )
        torch.testing.assert_close(
            model_eager_traced(*sample_2),
            torch.tensor([0, 2]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model_eager_traced(*sample_6),
            torch.tensor([0, 2, 2, 3]),
            rtol=0,
            atol=0,
        )

    def test_create_and_access_keyed_jagged_tensor(self) -> None:
        class ModuleCreateAndAccessKeyedJaggedTensor(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input: int) -> int:
                features = KeyedJaggedTensor.from_offsets_sync(
                    values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                    weights=torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
                    keys=["index_0", "index_1"],
                    offsets=torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8]),
                )
                return (
                    len(features.keys())
                    + features.values().numel()
                    + features.weights().numel()
                    + features.lengths().numel()
                    + features.offsets().numel()
                )

        # Case 4: KeyedJaggedTensor is only used within the root module and not as part of
        # the root module's input/output interface.
        m = ModuleCreateAndAccessKeyedJaggedTensor()
        gm = symbolic_trace(m)
        FileCheck().check("return 35").check_not("KeyedJaggedTensor").run(gm.code)
        ref_out = m(8)
        traced_out = gm(8)
        self.assertEqual(ref_out, traced_out)
        torch.jit.script(gm)

    def test_create_and_access_empty_keyed_jagged_tensor(self) -> None:
        class ModuleCreateAndAccessEmptyKeyedJaggedTensor(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input: int) -> int:
                features = KeyedJaggedTensor.empty(is_weighted=True)
                return (
                    len(features.keys())
                    + features.values().numel()
                    + features.weights().numel()
                    + features.lengths().numel()
                    + features.offsets().numel()
                )

        # Case 4: KeyedJaggedTensor is only used within the root module and not as part of
        # the root module's input/output interface.
        m = ModuleCreateAndAccessEmptyKeyedJaggedTensor()
        gm = symbolic_trace(m)
        FileCheck().check("return 1").check_not("KeyedJaggedTensor").run(gm.code)
        ref_out = m(8)
        traced_out = gm(8)
        self.assertEqual(ref_out, traced_out)
        torch.jit.script(gm)

    def test_traceable_empty_like(self) -> None:
        class ModuleCreateAndAccessEmptyLikeKeyedJaggedTensor(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, kjt: KeyedJaggedTensor) -> int:
                features = KeyedJaggedTensor.empty_like(kjt)
                return (
                    len(features.keys())
                    + features.values().numel()
                    + features.weights().numel()
                    + features.lengths().numel()
                    + features.offsets().numel()
                )

        # Case 4: KeyedJaggedTensor is only used within the root module and not as part of
        # the root module's input/output interface.
        m = ModuleCreateAndAccessEmptyLikeKeyedJaggedTensor()
        kjt = KeyedJaggedTensor.from_offsets_sync(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            weights=torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            keys=["index_0", "index_1"],
            offsets=torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8]),
        )
        gm = symbolic_trace(m)
        ref_out = m(kjt)
        traced_out = gm(kjt)
        self.assertEqual(ref_out, traced_out)
        torch.jit.script(gm)

    def test_use_keyed_jagged_tensor_as_input_and_output(self) -> None:
        class ModuleUseKeyedJaggedTensorAsInputAndOutput(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(
                self, input: KeyedJaggedTensor
            ) -> Tuple[KeyedJaggedTensor, int]:
                output = KeyedJaggedTensor(
                    input.keys(),
                    input.values(),
                    input.weights(),
                    lengths=input.lengths(),
                    offsets=input.offsets(),
                )
                return output, output.stride()

        # Case 3: KeyedJaggedTensor is used as both an input and an output of the root module.
        m = ModuleUseKeyedJaggedTensorAsInputAndOutput()
        gm = symbolic_trace(m)
        FileCheck().check("KeyedJaggedTensor").check("keys()").check("values()").check(
            "stride"
        ).run(gm.code)
        input = KeyedJaggedTensor.from_offsets_sync(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            weights=torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            keys=["index_0", "index_1"],
            offsets=torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8]),
        )
        ref_out = m(input)
        traced_out = gm(input)
        self.assertEqual(ref_out[1], traced_out[1])
        torch.jit.script(gm)

    def test_use_keyed_jagged_tensor_as_input(self) -> None:
        class ModuleUseKeyedJaggedTensorAsInput(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, input: KeyedJaggedTensor) -> int:
                return (
                    len(input.keys())
                    + input.values().numel()
                    + input.weights().numel()
                    + input.lengths().numel()
                    + input.offsets().numel()
                )

        # Case 2: KeyedJaggedTensor is only used as an input of the root module.
        m = ModuleUseKeyedJaggedTensorAsInput()
        gm = symbolic_trace(m)
        FileCheck().check("KeyedJaggedTensor").check("keys()").check("len").check(
            "values()"
        ).check("numel()").run(gm.code)

        input = KeyedJaggedTensor.from_offsets_sync(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            weights=torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            keys=["index_0", "index_1"],
            offsets=torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8]),
        )
        ref_out = m(input)
        traced_out = gm(input)
        self.assertEqual(ref_out, traced_out)
        torch.jit.script(gm)

    def test_use_keyed_jagged_tensor_as_output(self) -> None:
        class ModuleUseKeyedJaggedTensorAsOutput(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(
                self,
                keys: List[str],
                values: torch.Tensor,
                weights: torch.Tensor,
                lengths: torch.Tensor,
            ) -> Tuple[KeyedJaggedTensor, int]:
                output = KeyedJaggedTensor(keys, values, weights, lengths)
                return output, output.stride()

        # Case 1: KeyedJaggedTensor is only used as an output of the root module.
        m = ModuleUseKeyedJaggedTensorAsOutput()
        gm = symbolic_trace(m)
        FileCheck().check("KeyedJaggedTensor").check(
            "return (keyed_jagged_tensor,"
        ).run(gm.code)

        values = torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        weights = torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5])
        keys = ["index_0", "index_1"]
        lengths = torch.IntTensor([2, 0, 1, 1, 1, 3])

        ref_out = m(keys, values, weights, lengths)
        traced_out = gm(keys, values, weights, lengths)

        self.assertEqual(ref_out[1], traced_out[1])
        torch.testing.assert_close(
            traced_out[0].offsets(), ref_out[0].offsets(), rtol=0, atol=0
        )
        torch.jit.script(gm)


class TestComputeKJTToJTDict(unittest.TestCase):
    def test_key_lookup(self) -> None:
        m = ComputeKJTToJTDict()
        input = KeyedJaggedTensor.from_offsets_sync(
            values=torch.Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            weights=torch.Tensor([1.0, 0.5, 1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            keys=["index_0", "index_1"],
            offsets=torch.IntTensor([0, 0, 2, 2, 3, 4, 5, 5, 8]),
            stride_per_key_per_rank=[[0, 2], [3, 3]],
        )

        out = m(input)

        i0 = out["index_0"]
        torch.testing.assert_close(i0._values, torch.tensor([1.0, 2.0]), rtol=0, atol=0)
        torch.testing.assert_close(
            i0._weights, torch.tensor([1.0, 0.5]), rtol=0, atol=0
        )
        torch.testing.assert_close(i0._lengths, torch.IntTensor([0, 2]), rtol=0, atol=0)
        torch.testing.assert_close(
            i0._offsets, torch.IntTensor([0, 0, 2]), rtol=0, atol=0
        )

        i1 = out["index_1"]
        torch.testing.assert_close(
            i1._values,
            torch.tensor([3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            i1._weights,
            torch.tensor([1.5, 1.0, 0.5, 1.0, 1.0, 1.5]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            i1._lengths, torch.IntTensor([0, 1, 1, 1, 0, 3]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            i1._offsets, torch.IntTensor([0, 0, 1, 2, 3, 3, 6]), rtol=0, atol=0
        )


@skip_if_asan_class
class TestKeyedJaggedTensorGPU(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.device = torch.cuda.current_device()

    @unittest.skipIf(torch.cuda.device_count() <= 0, "requires a GPU")
    def test_permute_vb_supplies_selected_output_sizes(self) -> None:
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["a", "b", "c"],
            values=torch.tensor(
                [10, 11, 20, 21, 22, 30], dtype=torch.int32, device=self.device
            ),
            lengths=torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=self.device),
            weights=torch.arange(6, dtype=torch.float32, device=self.device),
            stride_per_key_per_rank=[[2], [1], [1]],
        )
        expected_indices = torch.tensor(
            [2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.int64, device=self.device
        )
        for enabled in (False, True):
            expected_sizes = [4, 8] if enabled else [None, None]
            with (
                self.subTest(enabled=enabled),
                patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
                patch(
                    "torch._utils_internal.justknobs_check",
                    side_effect=lambda name, enabled=enabled, **_: (
                        name == "ai_infra/apf:torchrec_kjt_known_output_size"
                        and enabled
                    ),
                ) as check,
                patch(
                    "torch.ops.fbgemm.keyed_jagged_index_select_dim1",
                    wraps=torch.ops.fbgemm.keyed_jagged_index_select_dim1,
                ) as permute_op,
            ):
                output = kjt.permute([1, 0, 1])
                check.assert_any_call(
                    "ai_infra/apf:torchrec_kjt_known_output_size",
                    default=False,
                    switchval="cuda",
                )
                self.assertEqual(
                    [
                        call.kwargs["selected_lengths_sum"]
                        for call in permute_op.call_args_list
                    ],
                    expected_sizes,
                )
                self.assertEqual(output.keys(), ["b", "a", "b"])
                torch.testing.assert_close(
                    output.lengths(),
                    torch.tensor([3, 2, 0, 3], dtype=torch.int32, device=self.device),
                )
                torch.testing.assert_close(
                    output.values(), kjt.values()[expected_indices]
                )
                torch.testing.assert_close(
                    output.weights(), kjt.weights()[expected_indices]
                )

    @unittest.skipIf(torch.cuda.device_count() <= 0, "requires a GPU")
    def test_dist_init_vb_supplies_output_sizes(self) -> None:
        lengths = torch.tensor(
            [2, 0, 1, 3, 0, 1], dtype=torch.int32, device=self.device
        )
        values = torch.tensor(
            [10, 11, 20, 30, 31, 32, 40], dtype=torch.int32, device=self.device
        )
        strides = torch.tensor([2, 1, 1, 2], dtype=torch.int32, device=self.device)
        weights = torch.arange(7, dtype=torch.float32, device=self.device)
        recat = torch.tensor([0, 2, 1, 3], dtype=torch.int32, device=self.device)
        expected_indices = torch.tensor(
            [0, 1, 3, 4, 5, 2, 6], dtype=torch.int64, device=self.device
        )
        for enabled in (False, True):
            expected_sizes = [6, 7] if enabled else [None, None]
            with (
                self.subTest(enabled=enabled),
                patch("torch._utils_internal.DISABLE_JUSTKNOBS", False),
                patch(
                    "torch._utils_internal.justknobs_check",
                    side_effect=lambda name, enabled=enabled, **_: (
                        name == "ai_infra/apf:torchrec_kjt_known_output_size"
                        and enabled
                    ),
                ) as check,
                patch(
                    "torch.ops.fbgemm.keyed_jagged_index_select_dim1",
                    wraps=torch.ops.fbgemm.keyed_jagged_index_select_dim1,
                ) as permute_op,
            ):
                output = KeyedJaggedTensor.dist_init(
                    keys=["a", "b"],
                    tensors=[lengths, values, strides, weights],
                    variable_stride_per_key=True,
                    num_workers=2,
                    recat=recat,
                    stride_per_rank=None,
                )
                check.assert_any_call(
                    "ai_infra/apf:torchrec_kjt_known_output_size",
                    default=False,
                    switchval="cuda",
                )
                self.assertEqual(
                    [
                        call.kwargs["selected_lengths_sum"]
                        for call in permute_op.call_args_list
                    ],
                    expected_sizes,
                )
                torch.testing.assert_close(
                    output.lengths(),
                    torch.tensor(
                        [2, 0, 3, 1, 0, 1], dtype=torch.int32, device=self.device
                    ),
                )
                torch.testing.assert_close(output.values(), values[expected_indices])
                torch.testing.assert_close(output.weights(), weights[expected_indices])

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(has_weights=st.booleans(), empty=st.booleans())
    @settings(deadline=None)
    def test_scripted_permute_preserves_optional_weights(
        self, has_weights: bool, empty: bool
    ) -> None:
        class PermuteModule(torch.nn.Module):
            def forward(
                self, kjt: KeyedJaggedTensor
            ) -> Tuple[KeyedJaggedTensor, KeyedJaggedTensor]:
                first = kjt.permute([1, 0])
                return first, first.permute([1, 0])

        values = torch.tensor(
            [] if empty else [1, 2, 3], dtype=torch.int64, device=self.device
        )
        lengths = torch.tensor(
            [0, 0, 0, 0] if empty else [2, 0, 0, 1],
            dtype=torch.int32,
            device=self.device,
        )
        weights = (
            torch.tensor([] if empty else [0.5, 1.0, 1.5], device=self.device)
            if has_weights
            else None
        )
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["index_0", "index_1"],
            values=values,
            lengths=lengths,
            weights=weights,
        )
        module = torch.jit.script(PermuteModule())
        # Bypass Python autograd wrappers, which can convert an undefined Tensor
        # to None and mask the native TorchScript failure on the second permute.
        with torch.inference_mode():
            first, second = module(kjt)

        self.assertEqual(first.keys(), ["index_1", "index_0"])
        torch.testing.assert_close(
            first.values(),
            torch.tensor(
                [] if empty else [3, 1, 2], dtype=torch.int64, device=self.device
            ),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            first.lengths(),
            torch.tensor(
                [0, 0, 0, 0] if empty else [0, 1, 2, 0],
                dtype=torch.int32,
                device=self.device,
            ),
            rtol=0,
            atol=0,
        )
        if has_weights:
            torch.testing.assert_close(
                first.weights(),
                torch.tensor([] if empty else [1.5, 0.5, 1.0], device=self.device),
                rtol=0,
                atol=0,
            )
        else:
            self.assertIsNone(first.weights_or_none())
        self.assertEqual(second.keys(), kjt.keys())
        torch.testing.assert_close(second.values(), values, rtol=0, atol=0)
        torch.testing.assert_close(second.lengths(), lengths, rtol=0, atol=0)
        torch.testing.assert_close(second.weights_or_none(), weights, rtol=0, atol=0)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "Not enough GPUs, this test requires at least one GPUs",
    )
    def test_permute(self) -> None:
        values = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=self.device
        )
        lengths = torch.tensor([0, 2, 0, 1, 1, 1, 0, 3, 0], device=self.device)
        keys = ["index_0", "index_1", "index_2"]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )
        indices = [1, 0, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(permuted_jag_tensor.keys(), ["index_1", "index_0", "index_2"])
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 3, 5, 8],
        )
        self.assertEqual(
            permuted_jag_tensor.values().tolist(),
            [3.0, 4.0, 5.0, 1.0, 2.0, 6.0, 7.0, 8.0],
        )
        self.assertEqual(
            permuted_jag_tensor.lengths().tolist(), [1, 1, 1, 0, 2, 0, 0, 3, 0]
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "Not enough GPUs, this test requires at least one GPUs",
    )
    def test_permute_vb(self) -> None:
        values = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=self.device
        )
        lengths = torch.tensor([1, 0, 1, 3, 0, 1, 0, 2, 0], device=self.device)
        keys = ["index_0", "index_1", "index_2"]
        stride_per_key_per_rank = [[2], [4], [3]]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        indices = [1, 0, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(permuted_jag_tensor.keys(), ["index_1", "index_0", "index_2"])
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 5, 6, 8],
        )
        self.assertEqual(
            permuted_jag_tensor.values().tolist(),
            [2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 7.0, 8.0],
        )
        self.assertEqual(
            permuted_jag_tensor.lengths().tolist(), [1, 3, 0, 1, 1, 0, 0, 2, 0]
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "Not enough GPUs, this test requires at least one GPUs",
    )
    def test_permute_vb_duplicate(self) -> None:
        values = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=self.device
        )
        lengths = torch.tensor([1, 0, 1, 3, 0, 1, 0, 2, 0], device=self.device)
        keys = ["index_0", "index_1", "index_2"]
        stride_per_key_per_rank = [[2], [4], [3]]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
            stride_per_key_per_rank=stride_per_key_per_rank,
        )

        indices = [1, 1, 0, 0, 2, 2]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(
            permuted_jag_tensor.keys(),
            ["index_1", "index_1", "index_0", "index_0", "index_2", "index_2"],
        )
        torch.testing.assert_close(
            permuted_jag_tensor.values().cpu(),
            torch.Tensor(
                [
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    1.0,
                    1.0,
                    7.0,
                    8.0,
                    7.0,
                    8.0,
                ]
            ),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            permuted_jag_tensor.lengths().cpu(),
            torch.tensor([1, 3, 0, 1, 1, 3, 0, 1, 1, 0, 1, 0, 0, 2, 0, 0, 2, 0]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)

    @unittest.skipIf(
        torch.cuda.device_count() <= 0,
        "Not enough GPUs, this test requires at least one GPUs",
    )
    def test_permute_duplicates(self) -> None:
        values = torch.tensor(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], device=self.device
        )
        lengths = torch.tensor([0, 2, 0, 1, 1, 1, 0, 3, 0], device=self.device)
        keys = ["index_0", "index_1", "index_2"]

        jag_tensor = KeyedJaggedTensor.from_lengths_sync(
            values=values,
            keys=keys,
            lengths=lengths,
        )

        indices = [1, 0, 2, 1, 1]
        permuted_jag_tensor = jag_tensor.permute(indices)

        self.assertEqual(
            permuted_jag_tensor.keys(),
            ["index_1", "index_0", "index_2", "index_1", "index_1"],
        )
        self.assertEqual(
            permuted_jag_tensor.offset_per_key(),
            [0, 3, 5, 8, 11, 14],
        )
        self.assertEqual(
            permuted_jag_tensor.values().tolist(),
            [
                3.0,
                4.0,
                5.0,
                1.0,
                2.0,
                6.0,
                7.0,
                8.0,
                3.0,
                4.0,
                5.0,
                3.0,
                4.0,
                5.0,
            ],
        )
        self.assertEqual(
            permuted_jag_tensor.lengths().tolist(),
            [1, 1, 1, 0, 2, 0, 0, 3, 0, 1, 1, 1, 1, 1, 1],
        )
        self.assertEqual(permuted_jag_tensor.weights_or_none(), None)
