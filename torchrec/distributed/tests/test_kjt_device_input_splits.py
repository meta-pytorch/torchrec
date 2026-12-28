#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import os
import tempfile
import unittest
from dataclasses import dataclass
from typing import cast, List, Tuple
from unittest.mock import patch

import torch
import torch.distributed as dist
import torchrec.distributed.collective_utils as cu
import torchrec.distributed.dist_data as dist_data
import torchrec.distributed.embedding_sharding as embedding_sharding
import torchrec.distributed.train_pipeline.runtime_forwards as runtime_forwards
from pyre_extensions import none_throws
from torchrec.distributed.dist_data import (
    _get_kjt_input_split_tensors,
    KJTAllToAll,
    KJTAllToAllTensorsAwaitable,
    SplitsAllToAllAwaitable,
)
from torchrec.distributed.embedding_sharding import (
    FusedKJTListSplitsAwaitable,
    KJTListSplitsAwaitable,
)
from torchrec.distributed.embedding_types import KJTList
from torchrec.distributed.test_utils.kjt_utils import assert_kjt_equal, make_kjt
from torchrec.distributed.test_utils.multi_process import MultiProcessTestBase
from torchrec.distributed.train_pipeline.runtime_forwards import KJTAllToAllForward
from torchrec.distributed.types import Awaitable, NullShardingContext
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

_FLAG = "TORCHREC_KJT_DEVICE_INPUT_SPLITS"
_SPLITS_CASES: List[List[int]] = [[2, 2], [1, 3], [0, 4], [3, 0, 1]]


def _compiling() -> bool:
    return True


class GetKJTInputSplitTensorsTest(unittest.TestCase):
    def test_flag_off_returns_none(self) -> None:
        with patch.dict(os.environ, {_FLAG: "0"}):
            self.assertIsNone(_get_kjt_input_split_tensors(make_kjt(), [2, 2]))
        with patch.dict(os.environ):
            os.environ.pop(_FLAG, None)
            self.assertIsNone(_get_kjt_input_split_tensors(make_kjt(), [2, 2]))

    def test_matches_dist_splits(self) -> None:
        for splits in _SPLITS_CASES:
            for weighted in (False, True):
                for lengths_dtype in (torch.int32, torch.int64):
                    for stride in (0, 1, 5):
                        kjt = make_kjt(
                            num_keys=sum(splits),
                            stride=stride,
                            seed=1,
                            weighted=weighted,
                            lengths_dtype=lengths_dtype,
                        )
                        with patch.dict(os.environ, {_FLAG: "1"}):
                            tensors = none_throws(
                                _get_kjt_input_split_tensors(kjt, splits)
                            )
                        # Built without computing length_per_key on the host.
                        self.assertIsNone(kjt._length_per_key)
                        self.assertEqual(
                            [t.tolist() for t in tensors], kjt.dist_splits(splits)
                        )
                        # The splits AlltoAll sizes its output buffer from the
                        # first split tensor's dtype.
                        self.assertEqual(tensors[0].dtype, torch.int64)

    def test_kjt_from_offsets(self) -> None:
        reference = make_kjt(seed=2)
        kjt = KeyedJaggedTensor(
            keys=reference.keys(),
            values=reference.values(),
            offsets=reference.offsets(),
            stride=3,
        )
        with patch.dict(os.environ, {_FLAG: "1"}):
            tensors = none_throws(_get_kjt_input_split_tensors(kjt, [1, 3]))
        self.assertEqual([t.tolist() for t in tensors], reference.dist_splits([1, 3]))

    def test_unsupported_inputs_return_none(self) -> None:
        # Variable stride per key, with as many lengths as sum(splits) * stride,
        # so only the variable-stride check rejects it.
        variable_stride = KeyedJaggedTensor(
            keys=["f0", "f1"],
            values=torch.arange(4),
            lengths=torch.tensor([1, 1, 1, 1]),
            stride_per_key_per_rank=[[2], [2]],
        )
        self.assertTrue(variable_stride.variable_stride_per_key())
        self.assertEqual(
            variable_stride.lengths().numel(), 2 * variable_stride.stride()
        )
        with patch.dict(os.environ, {_FLAG: "1"}):
            self.assertIsNone(_get_kjt_input_split_tensors(variable_stride, [1, 1]))
            self.assertIsNone(_get_kjt_input_split_tensors(make_kjt(), [4]))
            with patch.object(dist_data, "is_torchdynamo_compiling", _compiling):
                self.assertIsNone(_get_kjt_input_split_tensors(make_kjt(), [2, 2]))

    def test_compiling_does_not_read_the_flag(self) -> None:
        # A compiled graph would otherwise guard on the environment variable.
        def flag_read() -> bool:
            raise AssertionError("read the flag while compiling")

        with patch.object(
            dist_data, "is_torchdynamo_compiling", _compiling
        ), patch.object(dist_data, "_kjt_device_input_splits_enabled", flag_read):
            self.assertIsNone(_get_kjt_input_split_tensors(make_kjt(), [2, 2]))

    def test_lengths_size_mismatch_returns_none(self) -> None:
        # 2 keys with stride 2 need 4 lengths; `dist_splits` rejects 3.
        short = KeyedJaggedTensor(
            keys=["f0", "f1"],
            values=torch.arange(3),
            lengths=torch.tensor([1, 1, 1]),
            stride=2,
        )
        with patch.dict(os.environ, {_FLAG: "1"}):
            self.assertIsNone(_get_kjt_input_split_tensors(short, [1, 1]))
        with self.assertRaises(RuntimeError):
            short.dist_splits([1, 1])

    def test_non_integer_lengths_return_none(self) -> None:
        empty = KeyedJaggedTensor.empty(lengths_dtype=torch.float32)
        with patch.dict(os.environ, {_FLAG: "1"}):
            self.assertIsNone(_get_kjt_input_split_tensors(empty, [0, 0]))

    def test_unequal_splits_under_another_default_device(self) -> None:
        kjt = make_kjt(seed=3)
        with patch.dict(os.environ, {_FLAG: "1"}), torch.device("meta"):
            tensors = none_throws(_get_kjt_input_split_tensors(kjt, [1, 3]))
        self.assertTrue(all(t.device.type == "cpu" for t in tensors))
        self.assertEqual([t.tolist() for t in tensors], kjt.dist_splits([1, 3]))

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_matches_dist_splits(self) -> None:
        for default_device in ("cpu", "meta", "cuda"):
            for splits in _SPLITS_CASES:
                kjt = make_kjt(num_keys=sum(splits), seed=4, weighted=True).to(
                    torch.device("cuda")
                )
                with patch.dict(os.environ, {_FLAG: "1"}), torch.device(default_device):
                    tensors = none_throws(_get_kjt_input_split_tensors(kjt, splits))
                self.assertTrue(all(t.device.type == "cuda" for t in tensors))
                self.assertEqual([t.tolist() for t in tensors], kjt.dist_splits(splits))

    @unittest.skipIf(not torch.cuda.is_available(), "requires a GPU")
    def test_cuda_builds_splits_without_syncing(self) -> None:
        for splits in _SPLITS_CASES:
            kjt = make_kjt(num_keys=sum(splits), seed=5, weighted=True).to(
                torch.device("cuda")
            )
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                with patch.dict(os.environ, {_FLAG: "1"}):
                    tensors = none_throws(_get_kjt_input_split_tensors(kjt, splits))
                # The host path syncs, so the mode does catch a sync here.
                with self.assertRaises(RuntimeError):
                    kjt.dist_splits(splits)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            self.assertEqual([t.tolist() for t in tensors], kjt.dist_splits(splits))


class SplitsAllToAllInputListTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        dist.init_process_group(
            backend="gloo",
            store=dist.FileStore(os.path.join(tmpdir.name, "store"), 1),
            rank=0,
            world_size=1,
        )
        self.addCleanup(dist.destroy_process_group)

    def _awaitable(self) -> SplitsAllToAllAwaitable:
        return SplitsAllToAllAwaitable(
            input_tensors=[
                torch.tensor([3], dtype=torch.int64),
                torch.tensor([5], dtype=torch.int64),
            ],
            pg=none_throws(dist.group.WORLD),
            collective_tag=7,
        )

    def test_input_list_requires_wait(self) -> None:
        with self.assertRaises(RuntimeError):
            self._awaitable().input_list()

    def test_input_list_without_tag(self) -> None:
        # With overflow debug, wait() caches the input rows it read back; the tag
        # row must be dropped there too.
        for validate in (False, True):
            for overflow_debug in (False, True):
                with patch.object(
                    cu, "_USE_COLLECTIVE_VALIDATION", validate
                ), patch.object(dist_data, "_TORCHREC_OVERFLOW_DEBUG", overflow_debug):
                    awaitable = self._awaitable()
                    self.assertEqual(awaitable.wait(), [[3], [5]])
                    self.assertEqual(awaitable.input_list(), [[3], [5]])

    def _count_reads(self, overflow_debug: bool) -> int:
        real = dist_data._safe_tolist_2d
        calls = 0

        def counting(tensor: torch.Tensor) -> List[List[int]]:
            nonlocal calls
            calls += 1
            return real(tensor)

        with patch.object(dist_data, "_safe_tolist_2d", counting), patch.object(
            dist_data, "_TORCHREC_OVERFLOW_DEBUG", overflow_debug
        ):
            awaitable = self._awaitable()
            awaitable.wait()
            self.assertEqual(awaitable.input_list(), [[3], [5]])
            self.assertEqual(awaitable.input_list(), [[3], [5]])
        return calls

    def test_input_list_reads_back_once(self) -> None:
        # The output read-back plus one input read-back, cached by input_list or,
        # with overflow debug, done by wait() itself.
        self.assertEqual(self._count_reads(overflow_debug=False), 2)
        self.assertEqual(self._count_reads(overflow_debug=True), 2)


@dataclass
class _MetaBeforeDeviceSplits:
    """`KJTSplitsAllToAllMeta` as packaged before `input_splits_are_tensors`."""

    pg: dist.ProcessGroup
    _input: KeyedJaggedTensor
    splits: List[int]
    splits_tensors: List[torch.Tensor]
    input_splits: List[List[int]]
    input_tensors: List[torch.Tensor]
    labels: List[str]
    keys: List[str]
    device: torch.device
    stagger: int


class KJTAllToAllForwardTorchPackageTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        dist.init_process_group(
            backend="gloo",
            store=dist.FileStore(os.path.join(tmpdir.name, "store"), 1),
            rank=0,
            world_size=1,
        )
        self.addCleanup(dist.destroy_process_group)

    def test_meta_from_before_device_splits(self) -> None:
        # An older torch package: the meta has no new field, and the device
        # splits are not used (flag unset, single split), as with the import
        # fallback.
        kjt = make_kjt(num_keys=2)
        with patch.object(
            runtime_forwards, "KJTSplitsAllToAllMeta", _MetaBeforeDeviceSplits
        ):
            meta = KJTAllToAllForward(pg=none_throws(dist.group.WORLD), splits=[2])(kjt)
        self.assertIsInstance(meta, _MetaBeforeDeviceSplits)
        self.assertEqual(meta.input_splits, kjt.dist_splits([2]))


def _input_for_rank(rank: int, weighted: bool) -> KeyedJaggedTensor:
    # Different batch sizes per rank exercise the variable-batch recat.
    return make_kjt(stride=2 + rank, seed=10 + rank, weighted=weighted)


def _run_kjt_all_to_all(
    rank: int,
    world_size: int,
    splits: List[int],
    weighted: bool,
    flag: str,
) -> KJTAllToAllTensorsAwaitable:
    with patch.dict(os.environ, {_FLAG: flag}):
        a2a = KJTAllToAll(pg=none_throws(dist.group.WORLD), splits=splits)
        splits_awaitable = a2a(_input_for_rank(rank, weighted))
        assert splits_awaitable._input_splits_are_tensors == (flag == "1")
        return cast(KJTAllToAllTensorsAwaitable, splits_awaitable.wait())


def _run_fused(
    rank: int,
    splits: List[int],
    weighted: bool,
    flags: Tuple[str, str],
) -> Tuple[KJTList, int]:
    """Fuses one meta built with each flag value; returns the output and how
    many split tensors were read back."""
    pg = none_throws(dist.group.WORLD)
    real_safe_tolist = embedding_sharding._safe_tolist
    read_backs = 0

    def counting_safe_tolist(tensor: torch.Tensor) -> List[int]:
        nonlocal read_backs
        read_backs += 1
        return real_safe_tolist(tensor)

    metas = []
    for flag in flags:
        with patch.dict(os.environ, {_FLAG: flag}):
            meta = KJTAllToAllForward(pg=pg, splits=splits)(
                _input_for_rank(rank, weighted)
            )
        assert meta.input_splits_are_tensors == (flag == "1")
        metas.append(meta)
    with patch.object(embedding_sharding, "_safe_tolist", counting_safe_tolist):
        fused = FusedKJTListSplitsAwaitable(
            requests=[
                KJTListSplitsAwaitable(
                    awaitables=cast(
                        List[Awaitable[Awaitable[KeyedJaggedTensor]]], metas
                    ),
                    ctx=NullShardingContext(),
                )
            ],
            contexts=[NullShardingContext()],
            pg=pg,
        )
    for meta in metas:
        if meta.input_splits_are_tensors:
            assert meta.input_splits == []
    kjt_list = fused.wait()[0].wait()
    for meta in metas:
        assert meta.input_splits == meta._input.dist_splits(splits)
    return kjt_list, read_backs


def _run_flag_on_matches_flag_off(rank: int, world_size: int) -> None:
    dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
    try:
        # Collective validation (on by default internally) appends a tag row to
        # the splits AlltoAll.
        for validate, splits, weighted in itertools.product(
            (False, True), ([2, 2], [1, 3], [0, 4]), (False, True)
        ):
            with patch.object(cu, "_USE_COLLECTIVE_VALIDATION", validate):
                _check_flag_on_matches_flag_off(rank, world_size, splits, weighted)
    finally:
        dist.destroy_process_group()


def _no_input_read(self: SplitsAllToAllAwaitable) -> List[List[int]]:
    raise AssertionError("flag off must not read the input splits back")


def _check_flag_on_matches_flag_off(
    rank: int, world_size: int, splits: List[int], weighted: bool
) -> None:
    expected = _run_kjt_all_to_all(rank, world_size, splits, weighted, "0")
    actual = _run_kjt_all_to_all(rank, world_size, splits, weighted, "1")
    assert actual._input_splits_list == expected._input_splits_list
    assert actual._output_splits_list == expected._output_splits_list
    assert actual._stride_per_rank == expected._stride_per_rank
    assert_kjt_equal(actual.wait(), expected.wait())

    # The constructor reads host-split tensors only for overflow debugging.
    # Device-split tensors must never be read before the collective, even then.
    for debug in (False, True):
        with patch.object(dist_data, "_TORCHREC_OVERFLOW_DEBUG", debug):
            _check_fused_readbacks(rank, splits, weighted, debug)


def _check_fused_readbacks(
    rank: int, splits: List[int], weighted: bool, debug: bool
) -> None:
    with patch.object(SplitsAllToAllAwaitable, "input_list", _no_input_read):
        expected_list, expected_reads = _run_fused(rank, splits, weighted, ("0", "0"))
    reads_per_host_meta = (4 if weighted else 3) if debug else 0
    assert expected_reads == 2 * reads_per_host_meta, (debug, expected_reads)
    for flags, reads in ((("1", "1"), 0), (("1", "0"), reads_per_host_meta)):
        actual_list, actual_reads = _run_fused(rank, splits, weighted, flags)
        assert actual_reads == reads, (debug, flags, actual_reads)
        assert len(actual_list) == len(expected_list) == 2
        for actual_kjt, expected_kjt in zip(actual_list, expected_list):
            assert_kjt_equal(actual_kjt, expected_kjt)


def _run_overflow_checks_after_the_all_to_all(rank: int, world_size: int) -> None:
    dist.init_process_group(rank=rank, world_size=world_size, backend="gloo")
    checked: List[str] = []
    check_int_overflow = dist_data._check_int_overflow

    def recording(
        caller: str,
        values: List[int],
        value_name: str,
        target_dtype: torch.dtype = torch.int32,
        **context: object,
    ) -> bool:
        checked.append(value_name)
        return check_int_overflow(caller, values, value_name, target_dtype, **context)

    try:
        with patch.object(dist_data, "_TORCHREC_OVERFLOW_DEBUG", True), patch.object(
            dist_data, "_check_int_overflow", recording
        ), patch.object(embedding_sharding, "_check_int_overflow", recording):
            _run_kjt_all_to_all(rank, world_size, [1, 3], False, "1")
            _run_fused(rank, [1, 3], False, ("1", "1"))
        # With device input splits, the input-split checks run on the splits read
        # back after the AlltoAll: batch sizes and lengths, for each path.
        for after in ("the splits AllToAll", "fused AllToAll"):
            for idx in range(2):
                name = f"input_splits[{idx}] (read back after {after})"
                assert name in checked, (name, checked)
    finally:
        dist.destroy_process_group()


class KJTDeviceInputSplitsAllToAllTest(MultiProcessTestBase):
    def __init__(self, methodName: str = "runTest") -> None:
        # A forkserver (the default from Python 3.14) keeps the environment it
        # started with, so env flags patched in a test would not reach the ranks.
        super().__init__(methodName, mp_init_mode="spawn")

    def test_flag_on_matches_flag_off(self) -> None:
        self._run_multi_process_test(
            callable=_run_flag_on_matches_flag_off,
            world_size=2,
        )

    def test_overflow_checks_run_after_the_all_to_all(self) -> None:
        self._run_multi_process_test(
            callable=_run_overflow_checks_after_the_all_to_all,
            world_size=2,
        )
