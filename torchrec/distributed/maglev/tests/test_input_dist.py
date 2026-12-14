#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch
from torchrec.distributed.maglev.input_dist import (
    _flatten_kjt_metadata,
    flatten_to_tensors,
    InputDistDriver,
    prepare_input_buffers,
    split_dense_inputs,
    unflatten_from_tensors,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


@dataclass
class _Carrier:
    name: str  # non-tensor leaf
    activation: torch.Tensor
    extras: List[torch.Tensor]
    pair: Tuple[torch.Tensor, int]  # mixed tensor + non-tensor
    named: Dict[str, torch.Tensor]
    features: KeyedJaggedTensor


@dataclass
class _DenseCarrier:
    values: torch.Tensor
    labels: torch.Tensor
    static: torch.Tensor
    features: Optional[KeyedJaggedTensor]
    nested: Dict[str, List[torch.Tensor]]
    name: str


def _kjt(values: torch.Tensor) -> KeyedJaggedTensor:
    return KeyedJaggedTensor(
        keys=["f1", "f2"],
        values=values,
        lengths=torch.tensor([1, 2, 1, 2], dtype=torch.int64),
    )


def _example() -> _Carrier:
    return _Carrier(
        name="carrier",
        activation=torch.zeros(2, 3),
        extras=[torch.zeros(4), torch.zeros(5)],
        pair=(torch.zeros(1), 7),
        named={"a": torch.zeros(2), "b": torch.zeros(3)},
        features=_kjt(torch.zeros(6, dtype=torch.int64)),
    )


def _instance() -> _Carrier:
    return _Carrier(
        name="carrier",
        activation=torch.randn(2, 3),
        extras=[torch.randn(4), torch.randn(5)],
        pair=(torch.randn(1), 7),
        named={"a": torch.randn(2), "b": torch.randn(3)},
        features=_kjt(torch.randint(0, 10, (6,), dtype=torch.int64)),
    )


class InputDistTest(unittest.TestCase):
    def test_flatten_count(self) -> None:
        tensors = flatten_to_tensors(_instance())
        # activation(1) + extras(2) + pair tensor(1) + named(2) + kjt values+lengths(2)
        self.assertEqual(len(tensors), 8)
        for t in tensors:
            self.assertIsInstance(t, torch.Tensor)

    def test_roundtrip(self) -> None:
        obj = _instance()
        rebuilt = unflatten_from_tensors(flatten_to_tensors(obj), _example())

        self.assertIsInstance(rebuilt, _Carrier)
        self.assertEqual(rebuilt.name, "carrier")
        torch.testing.assert_close(rebuilt.activation, obj.activation)
        self.assertEqual(len(rebuilt.extras), 2)
        for got, want in zip(rebuilt.extras, obj.extras):
            torch.testing.assert_close(got, want)
        torch.testing.assert_close(rebuilt.pair[0], obj.pair[0])
        self.assertEqual(rebuilt.pair[1], 7)  # non-tensor leaf from example
        torch.testing.assert_close(rebuilt.named["a"], obj.named["a"])
        torch.testing.assert_close(rebuilt.named["b"], obj.named["b"])
        self.assertEqual(rebuilt.features.keys(), ["f1", "f2"])
        torch.testing.assert_close(rebuilt.features.values(), obj.features.values())
        torch.testing.assert_close(rebuilt.features.lengths(), obj.features.lengths())

    def test_non_tensor_comes_from_example(self) -> None:
        obj = _instance()
        example = _example()
        example.name = "from_example"
        rebuilt = unflatten_from_tensors(flatten_to_tensors(obj), example)
        # ``name`` is a non-tensor leaf, so it is taken from the example.
        self.assertEqual(rebuilt.name, "from_example")

    def test_dict_of_kjt_roundtrip(self) -> None:
        obj = {
            "a": _kjt(torch.randint(0, 10, (6,), dtype=torch.int64)),
            "b": _kjt(torch.randint(0, 10, (6,), dtype=torch.int64)),
        }
        example = {
            "a": _kjt(torch.zeros(6, dtype=torch.int64)),
            "b": _kjt(torch.zeros(6, dtype=torch.int64)),
        }
        tensors = flatten_to_tensors(obj)
        # Two KJTs, each contributing values + lengths.
        self.assertEqual(len(tensors), 4)

        rebuilt = unflatten_from_tensors(tensors, example)
        self.assertEqual(list(rebuilt.keys()), ["a", "b"])
        for key in ("a", "b"):
            torch.testing.assert_close(rebuilt[key].values(), obj[key].values())
            torch.testing.assert_close(rebuilt[key].lengths(), obj[key].lengths())
            self.assertEqual(rebuilt[key].keys(), ["f1", "f2"])

    def test_variable_stride_kjt_roundtrip(self) -> None:
        keys = ["f1", "f2"]
        inverse_indices = torch.tensor([[0, 1, 0], [0, 0, 0]])
        obj = KeyedJaggedTensor(
            keys=keys,
            values=torch.arange(8),
            lengths=torch.tensor([2, 0, 1, 1, 1, 3]),
            stride_per_key_per_rank=torch.tensor([[2], [4]], dtype=torch.int32),
            inverse_indices=(keys, inverse_indices),
        )
        # The receiver's own batch: same shape, other strides.
        example = KeyedJaggedTensor(
            keys=keys,
            values=torch.zeros(8),
            lengths=torch.zeros(6, dtype=torch.int64),
            stride_per_key_per_rank=torch.tensor([[4], [2]], dtype=torch.int32),
            inverse_indices=(keys, torch.zeros_like(inverse_indices)),
        )

        rebuilt = unflatten_from_tensors(
            flatten_to_tensors(obj),
            example,
            [*obj.stride_per_key(), *obj.length_per_key(), 2, 4],
        )

        self.assertTrue(rebuilt.variable_stride_per_key())
        torch.testing.assert_close(
            rebuilt._stride_per_key_per_rank, obj._stride_per_key_per_rank
        )
        self.assertEqual(rebuilt._stride_per_key, [2, 4])
        self.assertEqual(rebuilt.length_per_key_or_none(), [2, 6])
        torch.testing.assert_close(rebuilt.lengths(), obj.lengths())
        self.assertEqual(rebuilt.stride_per_key(), [2, 4])
        rebuilt_inverse_indices = rebuilt.inverse_indices()
        self.assertEqual(rebuilt_inverse_indices[0], keys)
        torch.testing.assert_close(rebuilt_inverse_indices[1], inverse_indices)

    def test_variable_strides_travel_as_host_metadata(self) -> None:
        """stride_per_key_per_rank crosses in the host metadata, not as a tensor,
        so the receiver's copy is on the CPU and reading it never syncs."""
        keys = ["f1", "f2"]
        strides = torch.tensor([[2, 1], [4, 3]], dtype=torch.int32)
        obj = KeyedJaggedTensor(
            keys=keys,
            values=torch.arange(10),
            lengths=torch.ones(10, dtype=torch.int64),
            stride_per_key_per_rank=strides,
        )
        tensors = flatten_to_tensors(obj)
        self.assertFalse(any(t is obj._stride_per_key_per_rank for t in tensors))
        metadata: List[int] = []
        _flatten_kjt_metadata(obj, metadata)
        self.assertEqual(metadata[-4:], [2, 1, 4, 3])

        # The receiver's own batch: same shape, other strides, on another device.
        example = KeyedJaggedTensor(
            keys=keys,
            values=torch.zeros(10, device="meta"),
            lengths=torch.ones(10, dtype=torch.int64, device="meta"),
            stride_per_key_per_rank=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        )
        rebuilt = unflatten_from_tensors(
            [tensor.to("meta") for tensor in tensors], example, metadata
        )
        rebuilt_strides = rebuilt.stride_per_key_per_rank_tensor_or_none()
        assert rebuilt_strides is not None
        self.assertEqual(rebuilt_strides.device.type, "cpu")
        self.assertEqual(rebuilt_strides.dtype, torch.int32)
        self.assertEqual(rebuilt.stride_per_key_per_rank(), [[2, 1], [4, 3]])
        with self.assertRaisesRegex(ValueError, "source's KJT metadata"):
            unflatten_from_tensors(tensors, example)

    def test_too_few_tensors_raises(self) -> None:
        tensors = flatten_to_tensors(_instance())
        with self.assertRaises(ValueError):
            unflatten_from_tensors(tensors[:-1], _example())

    def test_too_many_tensors_raises(self) -> None:
        tensors = flatten_to_tensors(_instance())
        with self.assertRaises(ValueError):
            unflatten_from_tensors(tensors + [torch.zeros(1)], _example())

    def test_input_buffers_include_dtypes_from_every_destination(self) -> None:
        source_flat_send = [
            [torch.ones(2, dtype=torch.int32)],
            [torch.ones(3, dtype=torch.float32)],
        ]

        in_bufs, in_splits, _, _, bucket_dtypes = prepare_input_buffers(
            source_flat_send,
            device=torch.device("cpu"),
        )

        self.assertEqual(bucket_dtypes, [torch.float32, torch.int32])
        self.assertEqual([buf.dtype for buf in in_bufs], bucket_dtypes)
        self.assertEqual(in_splits, [[0, 3], [2, 0]])

    def test_split_dense_inputs_returns_views_and_drops_sparse_fields(self) -> None:
        value = _DenseCarrier(
            values=torch.arange(18).view(6, 3),
            labels=torch.arange(6),
            static=torch.arange(3),
            features=_kjt(torch.arange(6)),
            nested={
                "batch": [torch.arange(12).view(6, 2)],
                "static": [torch.arange(4)],
            },
            name="batch",
        )

        parts = split_dense_inputs(value, batch_size=6, num_microbatches=3)

        self.assertEqual([part.values.shape[0] for part in parts], [2, 2, 2])
        self.assertEqual([part.labels.shape[0] for part in parts], [2, 2, 2])
        torch.testing.assert_close(
            torch.cat([part.values for part in parts]), value.values
        )
        torch.testing.assert_close(
            torch.cat([part.labels for part in parts]), value.labels
        )
        torch.testing.assert_close(
            torch.cat([part.nested["batch"][0] for part in parts]),
            value.nested["batch"][0],
        )
        for part in parts:
            self.assertEqual(
                part.values.untyped_storage().data_ptr(),
                value.values.untyped_storage().data_ptr(),
            )
            self.assertIs(part.static, value.static)
            self.assertIsNone(part.features)
            self.assertEqual(part.nested["batch"][0].shape, torch.Size([2, 2]))
            self.assertIs(part.nested["static"][0], value.nested["static"][0])
            self.assertIs(part.name, value.name)

    def test_split_dense_inputs_rejects_invalid_counts(self) -> None:
        value = _DenseCarrier(
            values=torch.ones(2, 3),
            labels=torch.ones(2),
            static=torch.ones(3),
            features=_kjt(torch.arange(6)),
            nested={},
            name="batch",
        )

        with self.assertRaisesRegex(ValueError, "must be positive"):
            split_dense_inputs(value, batch_size=2, num_microbatches=0)
        with self.assertRaisesRegex(ValueError, "non-empty microbatches"):
            split_dense_inputs(value, batch_size=2, num_microbatches=3)
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            split_dense_inputs(value, batch_size=6, num_microbatches=4)


class InputDistDriverTakeTest(unittest.TestCase):
    def test_a_round_runs_only_when_the_queue_is_dry(self) -> None:
        driver: InputDistDriver[str] = InputDistDriver(
            MagicMock(), MagicMock(), self_index=0
        )
        rounds: list[list[str]] = []

        def exchange(send: list[str]) -> MagicMock:
            rounds.append(send)
            return MagicMock(wait=MagicMock(return_value=list(send)))

        sends = iter([["a0", "a1"], ["b0", "b1"]])
        with patch.object(driver, "exchange", side_effect=exchange):
            taken = [driver.take(lambda: next(sends), 1) for _ in range(3)]
        self.assertEqual(taken, [["a0"], ["a1"], ["b0"]])
        self.assertEqual(len(rounds), 2)
        self.assertEqual(driver.pending, 1)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            driver.take(lambda: next(sends), 0)

    def _ahead_driver(self) -> Tuple[InputDistDriver[str], MagicMock]:
        """A driver whose round steps are recorded: a round's sizes are a mock
        named after its first carrier, and its data yields its send set."""
        driver: InputDistDriver[str] = InputDistDriver(
            MagicMock(), MagicMock(), self_index=0
        )
        driver._device = torch.device("cuda")
        driver._memcpy_stream = MagicMock()
        driver._pp_data_dist_stream = MagicMock()
        driver._round_size = 2
        steps = MagicMock()

        def sizes(send: List[str], *_args: Any) -> Tuple[MagicMock, List[Any]]:
            steps.sizes(send[0])
            return MagicMock(wait=MagicMock(return_value=([], []))), []

        def copy(flat: List[str], *_args: Any) -> Tuple[Any, ...]:
            steps.copy(flat[0])
            return flat, [], [], None

        def data(in_bufs: List[str], *_args: Any) -> MagicMock:
            steps.data(in_bufs[0])
            return MagicMock(wait=MagicMock(return_value=list(in_bufs)))

        module = "torchrec.distributed.maglev.input_dist"
        for target, side_effect in [
            ("_flatten_send", lambda send, _pg: send),
            ("start_input_size_exchange", sizes),
            ("copy_inputs_to_device", copy),
            ("input_data_dist", data),
        ]:
            patcher = patch(f"{module}.{target}", side_effect=side_effect)
            patcher.start()
            self.addCleanup(patcher.stop)
        return driver, steps

    @staticmethod
    def _steps(steps: MagicMock) -> List[Tuple[str, str]]:
        names = [(name, args[0]) for name, args, _kwargs in steps.mock_calls]
        steps.reset_mock()
        return names

    def test_prepare_stages_the_next_take_and_opens_the_one_after(self) -> None:
        driver, steps = self._ahead_driver()
        sends = iter([["a0", "a1"], ["b0", "b1"], ["c0", "c1"]])

        driver.prepare(lambda: next(sends), 2)
        self.assertEqual(
            self._steps(steps), [("sizes", "a0"), ("copy", "a0"), ("sizes", "b0")]
        )
        driver.launch()
        self.assertEqual(self._steps(steps), [("data", "a0")])
        self.assertEqual(driver.take(lambda: next(sends), 2), ["a0", "a1"])
        self.assertEqual(self._steps(steps), [])
        driver.prepare(lambda: next(sends), 2)
        self.assertEqual(self._steps(steps), [("copy", "b0"), ("sizes", "c0")])
        driver.launch()
        self.assertEqual(self._steps(steps), [("data", "b0")])
        self.assertEqual(driver.take(lambda: next(sends), 2), ["b0", "b1"])

    def test_take_drains_open_rounds_in_order_before_a_new_round(self) -> None:
        driver, steps = self._ahead_driver()
        sends = iter([["a0", "a1"], ["b0", "b1"]])
        driver.prepare(lambda: next(sends), 2)
        steps.reset_mock()
        self.assertEqual(driver.take(lambda: next(sends), 2), ["a0", "a1"])
        self.assertEqual(self._steps(steps), [("data", "a0")])
        self.assertEqual(driver.take(lambda: next(sends), 2), ["b0", "b1"])
        self.assertEqual(self._steps(steps), [("copy", "b0"), ("data", "b0")])
        with patch.object(
            driver,
            "exchange",
            return_value=MagicMock(wait=MagicMock(return_value=["c0", "c1"])),
        ) as exchange:
            self.assertEqual(driver.take(lambda: ["c0", "c1"], 2), ["c0", "c1"])
        exchange.assert_called_once_with(["c0", "c1"])

    def test_prepare_counts_carriers_not_calls(self) -> None:
        driver, steps = self._ahead_driver()
        sends = iter([["a0", "a1"], ["b0", "b1"]])
        rounds: List[List[str]] = []
        for _ in range(3):
            driver.prepare(lambda: next(sends), 1)
            driver.launch()
            rounds.append(driver.take(lambda: next(sends), 1))
        self.assertEqual(rounds, [["a0"], ["a1"], ["b0"]])
        self.assertEqual(
            self._steps(steps),
            [
                ("sizes", "a0"),
                ("copy", "a0"),
                ("data", "a0"),
                ("sizes", "b0"),
                ("copy", "b0"),
                ("data", "b0"),
            ],
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            driver.prepare(lambda: next(sends), 0)

    def test_opens_needed_counts_the_sends_prepare_reads(self) -> None:
        for n in (1, 2, 3, 4):
            driver, _steps = self._ahead_driver()
            reads = 0

            def next_send() -> List[str]:
                nonlocal reads
                reads += 1
                return [f"r{reads}a", f"r{reads}b"]

            for _ in range(4):
                expected = driver.opens_needed(n)
                before = reads
                driver.prepare(next_send, n)
                self.assertEqual(reads - before, expected)
                driver.launch()
                driver.take(next_send, n)

    def test_prepare_opens_nothing_before_a_round_sizes_new_ones(self) -> None:
        driver: InputDistDriver[str] = InputDistDriver(
            MagicMock(), MagicMock(), self_index=0
        )
        next_send = MagicMock()

        driver.prepare(next_send, 1)
        driver.launch()

        self.assertEqual(driver.opens_needed(1), 0)
        next_send.assert_not_called()

    def test_a_round_is_launched_only_once_staged(self) -> None:
        driver, _steps = self._ahead_driver()
        round_ = driver.open_round(["a0", "a1"])
        with self.assertRaisesRegex(ValueError, "before it is staged"):
            driver.launch_round(round_)
        driver.stage_round(round_)
        self.assertIs(driver.launch_round(round_), driver.launch_round(round_))
