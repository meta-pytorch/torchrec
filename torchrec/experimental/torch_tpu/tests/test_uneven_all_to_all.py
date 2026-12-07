#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import math
import os
import unittest
from typing import cast
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from parameterized import parameterized
from torchrec.distributed.comm_ops import AllToAllSingle, pg_name
from torchrec.distributed.test_utils.process_runner import (
    run_local_multi_process_func,
    SingleProcessContext,
)
from torchrec.experimental.torch_tpu.uneven_all_to_all import (
    _bucket_capacity,
    _pad_segments,
    _pick_aligned_row_width,
    _unpad_segments,
    maybe_all2all_pooled_uneven_tpu,
    maybe_kjt_a2a_uneven_tpu,
    maybe_variable_batch_all2all_pooled_uneven_tpu,
)


_BACKENDS: list[tuple[str, str]] = [("gloo", "cpu")]
if importlib.util.find_spec("torch_tpu") is not None:
    _BACKENDS.append(("tpu_dist", "tpu"))


def _reference_pad(
    packed: torch.Tensor, splits: list[int], padded_size: int
) -> torch.Tensor:
    blocks = []
    for segment in packed.split(splits, dim=0):
        padding = packed.new_zeros((padded_size - segment.shape[0], *packed.shape[1:]))
        blocks.append(torch.cat([segment, padding]))
    return torch.cat(blocks)


def _reference_unpad(
    padded: torch.Tensor, splits: list[int], padded_size: int
) -> torch.Tensor:
    blocks = padded.split(padded_size, dim=0)
    return torch.cat([block[:size] for block, size in zip(blocks, splits)])


class PaddedLayoutTest(unittest.TestCase):
    @parameterized.expand(
        [
            ("uneven_1d", [3, 0, 5, 1], 5, ()),
            ("uneven_2d", [2, 4, 1], 6, (3,)),
            ("even", [2, 2, 2, 2], 2, ()),
            ("all_empty", [0, 0, 0], 1, (2,)),
            ("one_rank_full", [0, 7, 0], 7, ()),
        ]
    )
    def test_matches_loop_reference(
        self, _name: str, splits: list[int], padded_size: int, trailing: tuple[int, ...]
    ) -> None:
        for dtype in (torch.float32, torch.int64):
            packed = (torch.arange(sum(splits) * math.prod(trailing)) + 1).to(dtype)
            packed = packed.view(sum(splits), *trailing)
            padded = _pad_segments(packed, splits, padded_size)
            self.assertTrue(
                torch.equal(padded, _reference_pad(packed, splits, padded_size))
            )
            self.assertTrue(
                torch.equal(_unpad_segments(padded, splits, padded_size), packed)
            )
            self.assertTrue(
                torch.equal(
                    _unpad_segments(padded, splits, padded_size),
                    _reference_unpad(padded, splits, padded_size),
                )
            )

    def test_empty_input_keeps_gradient_connection(self) -> None:
        for trailing in ((), (2,)):
            with self.subTest(trailing=trailing):
                packed = torch.empty((0, *trailing), requires_grad=True)
                padded = _pad_segments(packed, [0, 0, 0], 1)
                self.assertTrue(padded.requires_grad)
                torch.testing.assert_close(padded, _reference_pad(packed, [0, 0, 0], 1))
                padded.sum().backward()
                self.assertIsNotNone(packed.grad)
                torch.testing.assert_close(packed.grad, torch.zeros_like(packed))

    @parameterized.expand(
        [
            ("uneven", [3, 0, 5, 1], 7, (2, 3)),
            ("all_empty", [0, 0, 0], 1, (2,)),
            ("one_rank_full", [0, 7, 0], 7, ()),
            ("single_rank", [3], 4, (2,)),
        ]
    )
    def test_unpad_ignores_padding_values_and_gradients(
        self, _name: str, splits: list[int], padded_size: int, trailing: tuple[int, ...]
    ) -> None:
        padded = torch.arange(
            len(splits) * padded_size * math.prod(trailing), dtype=torch.float32
        ).reshape(len(splits) * padded_size, *trailing)
        padded.requires_grad_()
        output = _unpad_segments(padded, splits, padded_size)
        torch.testing.assert_close(
            output, _reference_unpad(padded, splits, padded_size)
        )
        grad_output = (torch.arange(output.numel()) + 1).reshape(output.shape).float()
        output.backward(grad_output)

        expected_grad = torch.zeros_like(padded)
        start = 0
        for rank, size in enumerate(splits):
            expected_grad[rank * padded_size : rank * padded_size + size] = grad_output[
                start : start + size
            ]
            start += size
        torch.testing.assert_close(padded.grad, expected_grad)

    @parameterized.expand(
        [
            ("uneven", [3, 0, 5, 1], 7),
            ("all_full", [3, 3, 3], 3),
        ]
    )
    def test_pad_strided_input_and_gradients(
        self, _name: str, splits: list[int], padded_size: int
    ) -> None:
        packed = (
            torch.arange(sum(splits) * 6, dtype=torch.float32).reshape(6, sum(splits)).T
        )
        packed.requires_grad_()
        self.assertFalse(packed.is_contiguous())
        padded = _pad_segments(packed, splits, padded_size)
        torch.testing.assert_close(padded, _reference_pad(packed, splits, padded_size))

        grad_output = (torch.arange(padded.numel()) + 1).reshape(padded.shape).float()
        padded.backward(grad_output)
        torch.testing.assert_close(
            packed.grad, _reference_unpad(grad_output, splits, padded_size)
        )

    def test_gradients_match_loop_reference(self) -> None:
        splits, padded_size = [3, 0, 5, 1], 5
        weights = torch.randn(len(splits) * padded_size, 2)
        grads = []
        for pad, unpad in (
            (_pad_segments, _unpad_segments),
            (_reference_pad, _reference_unpad),
        ):
            packed = torch.randn(
                sum(splits), 2, generator=torch.Generator().manual_seed(0)
            )
            packed.requires_grad_()
            padded = pad(packed, splits, padded_size)
            (
                unpad(padded * weights, splits, padded_size).sum() + padded.sum()
            ).backward()
            grads.append(packed.grad)
        torch.testing.assert_close(grads[0], grads[1])


class UnevenAllToAllTest(unittest.TestCase):
    @parameterized.expand([(8,), (64,)])
    def test_variable_batch_empty_rank_receives_embeddings(
        self, world_size: int
    ) -> None:
        group = MagicMock()
        group.size.return_value = world_size
        group.rank.return_value = world_size - 1
        dims = [[16] for _ in range(4)] + [[] for _ in range(world_size - 4)]
        even_all_to_all = MagicMock(
            return_value=torch.arange(world_size * 32, dtype=torch.float32)
        )
        with patch(
            "torchrec.experimental.torch_tpu.uneven_all_to_all._global_padding_metadata",
            return_value=([32], True),
        ) as padding_metadata:
            output = maybe_variable_batch_all2all_pooled_uneven_tpu(
                group,
                torch.empty(0),
                [],
                [2] * 4,
                dims,
                has_codecs=False,
                even_all_to_all=even_all_to_all,
            )
        self.assertIsNotNone(output)
        torch.testing.assert_close(output, torch.arange(128, dtype=torch.float32))
        even_all_to_all.assert_called_once()
        padded_input, split_size = even_all_to_all.call_args.args
        self.assertEqual(split_size, 32)
        torch.testing.assert_close(padded_input, torch.zeros(world_size * 32))
        padding_metadata.assert_called_once_with(group, [32], True, torch.device("cpu"))

    def test_variable_batch_rejects_invalid_rank_metadata(self) -> None:
        group = MagicMock()
        group.size.return_value = 2
        group.rank.return_value = 0
        input_embeddings = torch.empty(0)
        valid_batch_sizes = [[0], [0]]
        valid_embedding_dims = [[1], [1]]

        for batch_sizes, embedding_dims in (
            (valid_batch_sizes[:-1], valid_embedding_dims),
            (valid_batch_sizes, valid_embedding_dims[:-1]),
            ([], valid_embedding_dims),
        ):
            with self.subTest(
                batch_size_rank_count=len(batch_sizes),
                embedding_dim_rank_count=len(embedding_dims),
            ):
                with self.assertRaisesRegex(
                    ValueError, "VBE metadata must match the process-group size"
                ):
                    maybe_variable_batch_all2all_pooled_uneven_tpu(
                        group,
                        input_embeddings,
                        batch_sizes,
                        [0, 0],
                        embedding_dims,
                        has_codecs=False,
                        even_all_to_all=MagicMock(),
                    )

    def test_variable_batch_with_codecs_uses_native_path(self) -> None:
        group = MagicMock()
        group.size.return_value = 2
        even_all_to_all = MagicMock()

        self.assertIsNone(
            maybe_variable_batch_all2all_pooled_uneven_tpu(
                group,
                torch.empty(0),
                [[0], [0]],
                [0, 0],
                [[1], [1]],
                has_codecs=True,
                even_all_to_all=even_all_to_all,
            )
        )
        even_all_to_all.assert_not_called()

    @staticmethod
    def _assert_kjt_all_to_all(
        rank: int,
        world_size: int,
        group: dist.ProcessGroup,
        device: torch.device,
    ) -> None:
        input_splits_2d = [rank + destination + 1 for destination in range(world_size)]
        output_splits_2d = [source + rank + 1 for source in range(world_size)]
        rows_2d = torch.arange(sum(input_splits_2d), device=device) + rank * 1000
        input_2d = torch.stack([rows_2d * 2, rows_2d * 2 + 1], dim=1)

        input_splits_1d = [
            int(rank != destination) for destination in range(world_size)
        ]
        output_splits_1d = [int(source != rank) for source in range(world_size)]
        input_1d = torch.arange(sum(input_splits_1d), device=device) + rank * 100
        outputs = maybe_kjt_a2a_uneven_tpu(
            group,
            [input_2d, input_1d],
            [input_splits_2d, input_splits_1d],
            [output_splits_2d, output_splits_1d],
            device,
        )
        if outputs is None:
            raise AssertionError("uneven KJT adapter did not handle uneven splits")

        expected_rows = []
        for source in range(world_size):
            source_splits = [
                source + destination + 1 for destination in range(world_size)
            ]
            start = sum(source_splits[:rank])
            expected_rows.append(
                torch.arange(start, start + output_splits_2d[source], device=device)
                + source * 1000
            )
        expected_rows_tensor = torch.cat(expected_rows)
        expected = torch.stack(
            [expected_rows_tensor * 2, expected_rows_tensor * 2 + 1], dim=1
        )
        torch.testing.assert_close(outputs[0], expected)

        expected_1d = torch.tensor(
            [source * 100 for source in range(world_size) if source != rank],
            device=device,
        )
        torch.testing.assert_close(outputs[1], expected_1d)

        even_splits = [[1] * world_size]
        even_output = maybe_kjt_a2a_uneven_tpu(
            group,
            [torch.arange(world_size, device=device)],
            even_splits,
            even_splits,
            device,
        )
        if even_output is not None:
            raise AssertionError("even KJT splits should use the native path")

    @staticmethod
    def _assert_pooled_all_to_all(
        rank: int,
        world_size: int,
        group: dist.ProcessGroup,
        device: torch.device,
    ) -> None:
        def even_all_to_all(tensor: torch.Tensor, split_size: int) -> torch.Tensor:
            splits = [split_size] * world_size
            return cast(
                torch.Tensor,
                AllToAllSingle.apply(
                    tensor, splits, splits, pg_name(group), world_size, False
                ),
            )

        batch_sizes = [rank_index + 1 for rank_index in range(world_size)]
        dimensions = [rank_index + 1 for rank_index in range(world_size)]
        local_dim = dimensions[rank]
        pooled_input = (
            torch.arange(sum(batch_sizes) * local_dim, device=device).float()
            + rank * 1000
        ).view(sum(batch_sizes), local_dim)
        pooled_input.requires_grad_()
        output = maybe_all2all_pooled_uneven_tpu(
            group,
            pooled_input,
            batch_sizes,
            dimensions,
            has_codecs=False,
            even_all_to_all=even_all_to_all,
        )
        if output is None:
            raise AssertionError("uneven pooled adapter did not handle uneven splits")

        batch_start = sum(batch_sizes[:rank])
        expected_blocks = []
        for source, source_dim in enumerate(dimensions):
            source_input = (
                torch.arange(sum(batch_sizes) * source_dim, device=device).float()
                + source * 1000
            ).view(sum(batch_sizes), source_dim)
            expected_blocks.append(
                source_input[batch_start : batch_start + batch_sizes[rank]]
            )
        torch.testing.assert_close(output, torch.cat(expected_blocks, dim=1))
        output.sum().backward()
        if pooled_input.grad is None:
            raise AssertionError("padded all-to-all did not propagate gradients")
        torch.testing.assert_close(pooled_input.grad, torch.ones_like(pooled_input))

        even_batch_sizes = [2] * world_size
        even_dimensions = [3] * world_size
        even_input = torch.zeros(
            sum(even_batch_sizes), even_dimensions[rank], device=device
        )
        if (
            maybe_all2all_pooled_uneven_tpu(
                group,
                even_input,
                even_batch_sizes,
                even_dimensions,
                has_codecs=False,
                even_all_to_all=even_all_to_all,
            )
            is not None
        ):
            raise AssertionError("even pooled splits should use the native path")

    @staticmethod
    def _assert_variable_batch_all_to_all(
        rank: int,
        world_size: int,
        group: dist.ProcessGroup,
        device: torch.device,
        empty_ranks: bool = False,
    ) -> None:
        def even_all_to_all(tensor: torch.Tensor, split_size: int) -> torch.Tensor:
            splits = [split_size] * world_size
            return cast(
                torch.Tensor,
                AllToAllSingle.apply(
                    tensor, splits, splits, pg_name(group), world_size, False
                ),
            )

        emb_dim_per_rank_per_feature = [
            [source + 1] if not empty_ranks or source == 0 else []
            for source in range(world_size)
        ]
        local_dim = sum(emb_dim_per_rank_per_feature[rank])
        batch_size_per_rank_per_feature = (
            [[destination + 1] for destination in range(world_size)]
            if local_dim
            else []
        )
        batch_size_per_feature_pre_a2a = [
            rank + 1 for dims in emb_dim_per_rank_per_feature for _ in dims
        ]
        input_splits = [
            local_dim * (destination + 1) for destination in range(world_size)
        ]
        output_splits = [
            sum(dims) * (rank + 1) for dims in emb_dim_per_rank_per_feature
        ]
        input_blocks = [
            torch.arange(size, device=device).float() + rank * 1000 + destination * 100
            for destination, size in enumerate(input_splits)
        ]
        variable_input = torch.cat(input_blocks).requires_grad_()
        output = maybe_variable_batch_all2all_pooled_uneven_tpu(
            group,
            variable_input,
            batch_size_per_rank_per_feature,
            batch_size_per_feature_pre_a2a,
            emb_dim_per_rank_per_feature,
            has_codecs=False,
            even_all_to_all=even_all_to_all,
        )
        if output is None:
            raise AssertionError("uneven VBE adapter did not handle uneven splits")

        expected = torch.cat(
            [
                torch.arange(output_splits[source], device=device).float()
                + source * 1000
                + rank * 100
                for source in range(world_size)
            ]
        )
        torch.testing.assert_close(output, expected)
        output.sum().backward()
        if variable_input.grad is None:
            raise AssertionError("padded VBE all-to-all did not propagate gradients")
        torch.testing.assert_close(variable_input.grad, torch.ones_like(variable_input))

    @classmethod
    def _run_uneven_all_to_all(
        cls,
        ctx: SingleProcessContext,
        rank: int,
        world_size: int,
        device_type: str,
        test_kind: str,
    ) -> None:
        group = ctx.pg
        if group is None:
            raise AssertionError("process group is not initialized")
        device = torch.device(device_type)
        if test_kind == "kjt":
            cls._assert_kjt_all_to_all(rank, world_size, group, device)
        elif test_kind == "pooled":
            cls._assert_pooled_all_to_all(rank, world_size, group, device)
        else:
            cls._assert_variable_batch_all_to_all(
                rank,
                world_size,
                group,
                device,
                empty_ranks=test_kind == "variable_batch_empty",
            )

    def _run_backend(self, backend: str, device_type: str, test_kind: str) -> bool:
        if backend == "gloo":
            run_local_multi_process_func(
                func=self._run_uneven_all_to_all,
                world_size=2,
                backend=backend,
                device_type=device_type,
                test_kind=test_kind,
            )
            return True

        try:
            import torch_tpu  # pyre-ignore[21]  # noqa: F401
        except ImportError:
            self.skipTest("requires torch_tpu")
        configured_world_size = int(os.environ.get("WORLD_SIZE", "1"))
        tpu = getattr(torch, "tpu", None)
        if tpu is None or not tpu.is_available() or configured_world_size < 2:
            self.skipTest("requires a multi-rank TPU launch")
        with SingleProcessContext(backend=backend) as ctx:
            self._run_uneven_all_to_all(
                ctx=ctx,
                rank=ctx.rank,
                world_size=ctx.world_size,
                device_type=device_type,
                test_kind=test_kind,
            )
        return True

    @parameterized.expand(_BACKENDS)
    def test_kjt_forward(self, backend: str, device_type: str) -> None:
        self.assertTrue(self._run_backend(backend, device_type, "kjt"))

    @parameterized.expand(_BACKENDS)
    def test_pooled_forward_and_backward(self, backend: str, device_type: str) -> None:
        self.assertTrue(self._run_backend(backend, device_type, "pooled"))

    @parameterized.expand(_BACKENDS)
    def test_variable_batch_forward_and_backward(
        self, backend: str, device_type: str
    ) -> None:
        self.assertTrue(self._run_backend(backend, device_type, "variable_batch"))

    @parameterized.expand(_BACKENDS)
    def test_variable_batch_empty_rank_forward_and_backward(
        self, backend: str, device_type: str
    ) -> None:
        self.assertTrue(self._run_backend(backend, device_type, "variable_batch_empty"))


class RaggedAllToAllHelperTest(unittest.TestCase):
    def test_bucket_capacity_bounded_headroom(self) -> None:
        self.assertEqual(_bucket_capacity(0, min_capacity=16), 16)
        self.assertEqual(_bucket_capacity(16, min_capacity=16), 16)
        self.assertEqual(_bucket_capacity(1024, min_capacity=1024), 1024)
        for size in (17, 100, 1025, 10_000, 100_000, 1_000_001, 20_000_000):
            bucket = _bucket_capacity(size, min_capacity=16)
            self.assertGreaterEqual(bucket, size)
            # Sub-power-of-2 4-step bucketing keeps headroom strictly <= 25%.
            self.assertLessEqual(bucket - size, size // 4 + 16)

    def test_pick_aligned_row_width(self) -> None:
        self.assertEqual(_pick_aligned_row_width(0), 128)
        self.assertEqual(_pick_aligned_row_width(256), 128)
        self.assertEqual(_pick_aligned_row_width(192), 64)
        self.assertEqual(_pick_aligned_row_width(96), 32)
        self.assertEqual(_pick_aligned_row_width(16), 16)
        self.assertEqual(_pick_aligned_row_width(7), 1)

    @staticmethod
    def _emulate_ragged_op(
        group: dist.ProcessGroup,
    ):
        def _op(
            operand: torch.Tensor,
            output: torch.Tensor,
            input_offsets: torch.Tensor,
            send_sizes: torch.Tensor,
            output_offsets: torch.Tensor,
            recv_sizes: torch.Tensor,
            _group_name: str,
        ) -> torch.Tensor:
            world = group.size()
            rank = group.rank()
            gathered_ops = [torch.empty_like(operand) for _ in range(world)]
            gathered_in = [torch.empty_like(input_offsets) for _ in range(world)]
            gathered_send = [torch.empty_like(send_sizes) for _ in range(world)]
            gathered_out = [torch.empty_like(output_offsets) for _ in range(world)]
            dist.all_gather(gathered_ops, operand.contiguous(), group=group)
            dist.all_gather(gathered_in, input_offsets.contiguous(), group=group)
            dist.all_gather(gathered_send, send_sizes.contiguous(), group=group)
            dist.all_gather(gathered_out, output_offsets.contiguous(), group=group)
            result = output.clone()
            for src in range(world):
                cnt = int(gathered_send[src][rank].item())
                if cnt == 0:
                    continue
                src_off = int(gathered_in[src][rank].item())
                dst_off = int(gathered_out[src][rank].item())
                result[dst_off : dst_off + cnt] = gathered_ops[src][
                    src_off : src_off + cnt
                ]
            return result

        return _op

    @classmethod
    def _run_emulated_ragged(
        cls, ctx: SingleProcessContext, rank: int, world_size: int
    ) -> None:
        from torchrec.distributed.comm_ops import (
            get_gradient_division,
            set_gradient_division,
        )

        group = ctx.pg
        if group is None:
            raise AssertionError("process group is not initialized")
        device = torch.device("cpu")
        fake_op = cls._emulate_ragged_op(group)
        prev_gdiv = get_gradient_division()
        set_gradient_division(False)
        try:
            with (
                patch(
                    "torchrec.experimental.torch_tpu.uneven_all_to_all._can_use_ragged",
                    return_value=True,
                ),
                patch(
                    "torchrec.experimental.torch_tpu.uneven_all_to_all._ragged_operator",
                    return_value=fake_op,
                ),
                patch(
                    "torchrec.experimental.torch_tpu.uneven_all_to_all._sync_tpu_tensors",
                ),
            ):
                UnevenAllToAllTest._assert_kjt_all_to_all(
                    rank, world_size, group, device
                )
                UnevenAllToAllTest._assert_pooled_all_to_all(
                    rank, world_size, group, device
                )
                UnevenAllToAllTest._assert_variable_batch_all_to_all(
                    rank, world_size, group, device, empty_ranks=False
                )
                UnevenAllToAllTest._assert_variable_batch_all_to_all(
                    rank, world_size, group, device, empty_ranks=True
                )
                # Also verify unaligned KJT with an empty peer in the middle
                # (all_ld must stay 0 for empty peers so seg_lengths prefix sums stay aligned).
                mid_empty_in = [131, 0] if rank == 0 else [0, 77]
                mid_empty_out = [131, 0] if rank == 0 else [0, 77]
                mid_t = torch.arange(sum(mid_empty_in), dtype=torch.int32) + rank * 1000
                mid_res = maybe_kjt_a2a_uneven_tpu(
                    group, [mid_t], [mid_empty_in], [mid_empty_out], device
                )
                if mid_res is None:
                    raise AssertionError("expected ragged KJT output")
                torch.testing.assert_close(mid_res[0], mid_t)

                # Also verify gradient_division=True scales pooled gradients by 1/world_size.
                set_gradient_division(True)
                bs_per_rank = [2, 2]
                dim_per_rank = [2, 4]
                pooled_in = torch.ones(
                    sum(bs_per_rank), dim_per_rank[rank], requires_grad=True
                )
                pooled_out = maybe_all2all_pooled_uneven_tpu(
                    group,
                    pooled_in,
                    bs_per_rank,
                    dim_per_rank,
                    has_codecs=False,
                    even_all_to_all=MagicMock(),
                )
                if pooled_out is None:
                    raise AssertionError("expected ragged pooled output")
                pooled_out.sum().backward()
                torch.testing.assert_close(
                    pooled_in.grad, torch.full_like(pooled_in, 1.0 / world_size)
                )
        finally:
            set_gradient_division(prev_gdiv)

    def test_emulated_ragged_paths_match_reference(self) -> None:
        run_local_multi_process_func(
            func=self._run_emulated_ragged,
            world_size=2,
            backend="gloo",
        )
