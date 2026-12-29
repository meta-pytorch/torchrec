#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import functools
import itertools
import multiprocessing
import os
import unittest
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable, List, Optional, Tuple, Union
from unittest.mock import MagicMock, patch

import hypothesis.strategies as st
import torch
import torch.distributed as dist
import torchrec
import torchrec.distributed.comm_ops as comm_ops
from hypothesis import given, settings
from torch import Tensor
from torch.distributed.distributed_c10d import GroupMember
from torch.testing._internal.distributed.fake_pg import _create_fake_pg, FakeStore
from torchrec.distributed import comm
from torchrec.distributed.comm import get_2d_pod_size, get_resolved_pod_size
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs,
    QCommsConfig,
)
from torchrec.distributed.types import QuantizedCommCodec, QuantizedCommCodecs
from torchrec.distributed.utils import none_throws
from torchrec.test_utils import get_free_port, seed_and_log

torch.ops.import_module("fbgemm_gpu.sparse_ops")


@dataclass
class _CompileConfig:
    # backend is None means no compilation
    backend: Optional[str] = "inductor"
    fullgraph: bool = True
    skip_sync_backward: bool = False
    skip_compile_backward: bool = False
    test_compiled_with_noncompiled_ranks: bool = False


def compile_config_to_fn_transform(
    compile_config: Optional[_CompileConfig],
) -> Callable:
    if compile_config is None:
        return lambda x: x

    return functools.partial(
        torch.compile,
        backend=compile_config.backend,
        fullgraph=compile_config.fullgraph,
        dynamic=True,
    )


def _copy_input_tensors(t, device):
    if isinstance(t, torch.Tensor):
        ret = t.detach().clone().to(device)
        ret.requires_grad = True
        ret.retain_grad()
        return ret
    elif isinstance(t, list):
        return [_copy_input_tensors(_t, device) for _t in t]
    else:
        raise ValueError(f"Unsupported type {type(t)}")


def _grad_detach_clone(t):
    if isinstance(t, torch.Tensor):
        # pyrefly: ignore[missing-attribute]
        return t.grad.detach().clone()
    elif isinstance(t, list):
        return [_grad_detach_clone(_t) for _t in t]
    else:
        raise ValueError(f"Unsupported type {type(t)}")


def _assert_close(actual, expected) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected)
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        for _a, _e in zip(actual, expected):
            _assert_close(_a, _e)
    else:
        raise ValueError(f"Unsupported type {type(expected)}")


class All2AllSingleInputPreparationTest(unittest.TestCase):
    def test_default_backend_reuses_contiguous_input(self) -> None:
        communicator = comm_ops.DefaultAll2AllSingle()
        input_tensor = torch.randn(4, 8)

        prepared = communicator.prepare_input_for_communication(input_tensor)

        self.assertIs(prepared, input_tensor)

    def test_default_backend_normalizes_noncontiguous_input(self) -> None:
        communicator = comm_ops.DefaultAll2AllSingle()
        input_tensor = torch.randn(4, 8).transpose(0, 1)

        prepared = communicator.prepare_input_for_communication(input_tensor)

        self.assertTrue(prepared.is_contiguous())
        self.assertIsNot(prepared, input_tensor)
        torch.testing.assert_close(prepared, input_tensor)

    def test_custom_allocator_path_retains_allocate_and_copy(self) -> None:
        communicator = MagicMock(spec=comm_ops.All2AllSingle)
        input_tensor = torch.randn(4, 8)
        allocated = torch.empty_like(input_tensor)
        communicator.allocate.return_value = allocated

        prepared = comm_ops.All2AllSingle.prepare_input_for_communication(
            communicator, input_tensor
        )

        communicator.allocate.assert_called_once_with(
            input_tensor.shape,
            dtype=input_tensor.dtype,
            device=input_tensor.device,
        )
        self.assertIs(prepared, allocated)
        torch.testing.assert_close(prepared, input_tensor)


def _test_async_sync_compile(
    fn,
    input_tensor: Union[torch.Tensor, List[torch.Tensor]],
    device: torch.device,
    compile_config: _CompileConfig,
    rank: int,
    *args,
    **kwargs,
) -> None:
    input_tensor_async = _copy_input_tensors(input_tensor, device)
    input_tensor_sync = _copy_input_tensors(input_tensor, device)
    input_tensor_compile = _copy_input_tensors(input_tensor, device)

    # Async
    # pyrefly: ignore[implicit-import]
    torchrec.distributed.comm_ops.set_use_sync_collectives(False)
    out = fn(input_tensor_async, *args, **kwargs)
    out.retain_grad()
    out.backward(out)
    async_fwd_out = out.clone()
    async_bwd_out = _grad_detach_clone(input_tensor_async)

    # Sync
    # pyrefly: ignore[implicit-import]
    torchrec.distributed.comm_ops.set_use_sync_collectives(True)
    out = fn(input_tensor_sync, *args, **kwargs)
    sync_fwd_out = out.clone()
    _assert_close(sync_fwd_out, async_fwd_out)

    sync_bwd_out: Optional[torch.Tensor] = None
    if not compile_config.skip_sync_backward:
        out.retain_grad()
        out.backward(out)
        sync_bwd_out = _grad_detach_clone(input_tensor_sync)
        _assert_close(sync_bwd_out, async_bwd_out)

    if compile_config.backend is not None:
        fn_transform = compile_config_to_fn_transform(compile_config)

        # pyrefly: ignore[implicit-import]
        with unittest.mock.patch(
            "torch._dynamo.config.skip_torchrec",
            False,
        ):
            if compile_config.test_compiled_with_noncompiled_ranks and rank == 1:
                # Turn off compilation for rank==1 to test compatibility of compiled rank and non-compiled
                fn_transform = lambda x: x

            torch._dynamo.config.capture_scalar_outputs = True
            torch._dynamo.config.capture_dynamic_output_shape_ops = True

            out = fn_transform(fn)(
                input_tensor_compile,
                *args,
                **kwargs,
            )
            compile_fwd_out = out.clone()
            _assert_close(compile_fwd_out, sync_fwd_out)

            if (
                not compile_config.skip_sync_backward
                and not compile_config.skip_compile_backward
            ):
                out.retain_grad()
                out.backward(out)
                compile_bwd_out = _grad_detach_clone(input_tensor_compile)

                assert sync_bwd_out is not None
                _assert_close(compile_bwd_out, sync_bwd_out)


_MX4_GROUP_SIZE = 8

# Per-rank batch sizes and shard widths for the MX4 padding tests. Widths are
# multiples of 4; the cases mix aligned and misaligned splits relative to groups of 8.
_MX4_PADDING_CASES: List[Tuple[List[int], List[int]]] = [
    # Every slice with rank 0's 9 rows is misaligned, although its send buffer
    # (108 + 180 = 288) is a multiple of the group size.
    ([9, 8], [12, 20]),
    # Rank 0 sends aligned slices (160, 128) but receives a misaligned one (180).
    ([8, 9], [20, 16]),
    # Aligned slices: the comm is unchanged with padding on.
    ([8, 8], [12, 20]),
]


def _mx4_codecs() -> QuantizedCommCodecs:
    return get_qcomm_codecs(
        QCommsConfig(
            forward_precision=CommType.MX4,
            backward_precision=CommType.MX4,
            mx4_quantize_dim=_MX4_GROUP_SIZE,
            mx4_quantize_dim_bwd=_MX4_GROUP_SIZE,
        )
    )


def _mx4_round_trip(codec: Any, flat: Tensor, splits: List[int]) -> Tensor:
    """Each split zero-padded to the group size, MX4 encoded and decoded, cut back."""
    ctx = codec.create_context()
    chunks = []
    for chunk in flat.split(splits):
        padded = torch.nn.functional.pad(chunk, (0, -chunk.numel() % _MX4_GROUP_SIZE))
        decoded = codec.decode(codec.encode(padded, ctx), ctx)
        chunks.append(decoded[: chunk.numel()].to(flat.dtype))
    return torch.cat(chunks)


class _SizeRecordingCodec(QuantizedCommCodec[Any]):
    """Wraps a real qcomm codec and records split lengths and encoded sizes."""

    def __init__(self, codec: Any) -> None:
        self._codec = codec
        self._comm_precision = codec._comm_precision
        self.split_lengths: List[int] = []
        self.encoded_numels: List[int] = []

    def create_context(self) -> Any:
        return self._codec.create_context()

    def padded_size(
        self,
        input_tensor: Tensor,
        dim_per_rank: List[int],
        my_rank: int,
        qcomm_ctx: Any,
    ) -> Tuple[int, int]:
        return self._codec.padded_size(input_tensor, dim_per_rank, my_rank, qcomm_ctx)

    def encode(self, input_tensor: Tensor, ctx: Optional[Any] = None) -> Tensor:
        encoded = self._codec.encode(input_tensor, ctx)
        self.encoded_numels.append(encoded.numel())
        return encoded

    def decode(self, input_grad: Tensor, ctx: Optional[Any] = None) -> Tensor:
        return self._codec.decode(input_grad, ctx)

    @property
    def quantized_dtype(self) -> torch.dtype:
        return self._codec.quantized_dtype

    def calc_quantized_size(self, input_len: int, ctx: Optional[Any] = None) -> int:
        self.split_lengths.append(input_len)
        return self._codec.calc_quantized_size(input_len, ctx)


class TestAllToAll(unittest.TestCase):
    @seed_and_log
    def setUp(self) -> None:
        os.environ["MASTER_ADDR"] = str("localhost")
        os.environ["MASTER_PORT"] = str(get_free_port())
        os.environ["GLOO_DEVICE_TRANSPORT"] = "TCP"
        os.environ["NCCL_SOCKET_IFNAME"] = "lo"
        self.WORLD_SIZE = 2

    def tearDown(self) -> None:
        del os.environ["GLOO_DEVICE_TRANSPORT"]
        del os.environ["NCCL_SOCKET_IFNAME"]
        super().tearDown()

    def _run_multi_process_test(
        self,
        world_size: int,
        backend: str,
        callable: Callable[[], None],
        *args,
        **kwargs,
    ) -> None:
        processes = []
        ctx = multiprocessing.get_context("spawn")
        for rank in range(world_size):
            p = ctx.Process(
                target=callable,
                args=(
                    rank,
                    world_size,
                    backend,
                    *args,
                ),
                kwargs=kwargs,
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            self.assertEqual(0, p.exitcode)

    @classmethod
    def _test_alltoall_sequence(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
        skip_dynamo_backwards: bool = False,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        ranks = 2
        tables_mp = [[0], [1, 2]]
        lengths_dp = [
            torch.tensor([[1, 2], [1, 1], [2, 1]], dtype=torch.int),
            torch.tensor([[1, 2], [2, 1], [3, 1]], dtype=torch.int),
        ]  # W, T_g, B_l
        lengths_a2a = [
            torch.tensor([[[1, 2]], [[1, 2]]], dtype=torch.int),  # Rank 0
            torch.tensor(
                [
                    [[1, 1], [2, 1]],  # from Rank 0
                    [[2, 1], [3, 1]],  # from rank 1
                ],
                dtype=torch.int,
            ),  # Rank 1
        ]  # W, W, T_l, B_l
        lengths_mp = [
            torch.tensor(
                [
                    [1, 2, 1, 2],
                ],
                dtype=torch.int,
            ),
            torch.tensor([[1, 1, 2, 1], [2, 1, 3, 1]], dtype=torch.int),
        ]  # w, t_l, b_g
        input_seg = list(itertools.accumulate([0] + [len(i) for i in tables_mp]))
        input_splits = [
            [
                int(lengths_dp[i][input_seg[j] : input_seg[j + 1], :].sum())
                for j in range(ranks)
            ]
            for i in range(ranks)
        ]
        output_splits = [lengths_a2a[i].sum(dim=(1, 2)).tolist() for i in range(ranks)]
        table_dim = 3
        num_features_per_rank = [len(features) for features in tables_mp]
        seq_all2all_forward_recat = []
        for j in range(ranks):
            for i in range(num_features_per_rank[rank]):
                seq_all2all_forward_recat.append(j + i * ranks)
        seq_all2all_forward_recat_tensor = torch.IntTensor(seq_all2all_forward_recat)
        seq_all2all_backward_recat = []
        for i in range(num_features_per_rank[rank]):
            for j in range(ranks):
                seq_all2all_backward_recat.append(i + j * num_features_per_rank[rank])

        seq_all2all_backward_recat_tensor = torch.IntTensor(seq_all2all_backward_recat)
        input_embeddings = torch.rand(
            int(lengths_mp[rank].sum()),
            table_dim,
            device=device,
            requires_grad=True,
        )
        lengths_after_sparse_data_all2all = torch.IntTensor(lengths_mp[rank])

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.alltoall_sequence(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn,
            input_embeddings,
            device,
            compile_config,
            rank,
            forward_recat_tensor=seq_all2all_forward_recat_tensor.cuda(),
            backward_recat_tensor=seq_all2all_backward_recat_tensor.cuda(),
            lengths_after_sparse_data_all2all=lengths_after_sparse_data_all2all.cuda(),
            input_splits=input_splits[rank],
            output_splits=output_splits[rank],
            group=pg if specify_pg else None,
        )
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_alltoall_sequence(
        self,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_alltoall_sequence,
            compile_config=_CompileConfig(),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_alltoall_pooled(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        pg = dist.distributed_c10d._get_default_group()

        # Each rank's local batch size

        batch_size_per_rank = [4] * world_size

        # Global batch size is the sum of all rank's local batch size
        B_global = sum(batch_size_per_rank)
        # sum of dimensions of the embedding tables hosted on each rank
        dim_sum_per_rank = [8] * world_size

        D_local_sum = dim_sum_per_rank[rank]

        # Construct pooled embeddings
        pooled_embs = torch.randn([B_global, D_local_sum], requires_grad=True).to(
            device
        )

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.alltoall_pooled(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn,
            pooled_embs,
            device,
            compile_config,
            rank,
            batch_size_per_rank,
            dim_sum_per_rank,
            pg,
        )

        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        test_compiled_with_noncompiled_ranks=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_alltoall_pooled(
        self,
        specify_pg: bool,
        test_compiled_with_noncompiled_ranks: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_alltoall_pooled,
            compile_config=_CompileConfig(
                test_compiled_with_noncompiled_ranks=test_compiled_with_noncompiled_ranks
            ),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_alltoall_pooled_fp8_bwd_padding(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        batch_size_per_rank: List[int],
        dim_sum_per_rank: List[int],
        variable_batch: bool,
        gradient_division: bool,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        comm_ops.set_gradient_division(gradient_division)

        torch.manual_seed(rank)
        pooled_embs = torch.randn(
            sum(batch_size_per_rank), dim_sum_per_rank[rank], device=device
        )
        grad_out = torch.randn(
            batch_size_per_rank[rank], sum(dim_sum_per_rank), device=device
        )

        def bwd_grad(codecs: Optional[QuantizedCommCodecs], padding: bool) -> Tensor:
            os.environ["TORCHREC_ENABLE_FP8_ROWWISE_PADDING"] = str(int(padding))
            embs = pooled_embs.clone().requires_grad_()
            if variable_batch:
                # One feature per rank, each with every rank's batch size.
                out = comm_ops.variable_batch_alltoall_pooled(
                    embs.view(-1),
                    batch_size_per_rank_per_feature=[[b] for b in batch_size_per_rank],
                    batch_size_per_feature_pre_a2a=[batch_size_per_rank[rank]]
                    * world_size,
                    emb_dim_per_rank_per_feature=[[d] for d in dim_sum_per_rank],
                    group=pg,
                    codecs=codecs,
                ).wait()
                out.backward(grad_out.view(-1))
            else:
                comm_ops.alltoall_pooled(
                    embs, batch_size_per_rank, dim_sum_per_rank, group=pg, codecs=codecs
                ).wait().backward(grad_out)
            return none_throws(embs.grad)

        fp8 = get_qcomm_codecs(
            QCommsConfig(
                forward_precision=CommType.FP8,
                backward_precision=CommType.FP8,
                fp8_quantize_dim=256,
                fp8_quantize_dim_bwd=256,
            )
        )
        padded = bwd_grad(fp8, padding=True)
        torch.testing.assert_close(
            padded, bwd_grad(None, padding=False), rtol=0.1, atol=0.1
        )
        if all(b * d % 256 == 0 for b in batch_size_per_rank for d in dim_sum_per_rank):
            # Backward grads don't depend on forward values, so forward padding
            # can't affect this comparison.
            torch.testing.assert_close(
                padded, bwd_grad(fp8, padding=False), rtol=0, atol=0
            )
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        variable_batch=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([False, True]),
    )
    @settings(deadline=None)
    def test_alltoall_pooled_fp8_bwd_padding(
        self, variable_batch: bool, gradient_division: bool
    ) -> None:
        for batch_size_per_rank, dim_sum_per_rank in [
            # Every B_r * D_s split unaligned to 256.
            ([3, 5], [36, 72]),
            # Rank 0 sends aligned splits but receives a padded one.
            ([4, 3], [64, 64]),
            # Aligned splits: the comm is unchanged with padding on.
            ([4, 4], [128, 256]),
        ]:
            self._run_multi_process_test(
                world_size=self.WORLD_SIZE,
                backend="nccl",
                # pyrefly: ignore[bad-argument-type]
                callable=self._test_alltoall_pooled_fp8_bwd_padding,
                batch_size_per_rank=batch_size_per_rank,
                dim_sum_per_rank=dim_sum_per_rank,
                variable_batch=variable_batch,
                gradient_division=gradient_division,
            )

    @classmethod
    def _test_variable_batch_alltoall_pooled_fp8_fwd_padding(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        batch_size_per_rank: List[int],
        dim_sum_per_rank: List[int],
        use_sync: bool,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        comm_ops.set_use_sync_collectives(use_sync)

        torch.manual_seed(rank)
        pooled_embs = torch.randn(
            sum(batch_size_per_rank), dim_sum_per_rank[rank], device=device
        )

        def fwd(codecs: Optional[QuantizedCommCodecs], padding: bool) -> Tensor:
            os.environ["TORCHREC_ENABLE_FP8_ROWWISE_PADDING"] = str(int(padding))
            # One feature per rank, each with every rank's batch size.
            return comm_ops.variable_batch_alltoall_pooled(
                pooled_embs.view(-1),
                batch_size_per_rank_per_feature=[[b] for b in batch_size_per_rank],
                batch_size_per_feature_pre_a2a=[batch_size_per_rank[rank]] * world_size,
                emb_dim_per_rank_per_feature=[[d] for d in dim_sum_per_rank],
                group=pg,
                codecs=codecs,
            ).wait()

        fp8 = get_qcomm_codecs(
            QCommsConfig(
                forward_precision=CommType.FP8,
                backward_precision=CommType.FP8,
                fp8_quantize_dim=256,
                fp8_quantize_dim_bwd=256,
            )
        )
        padded = fwd(fp8, padding=True)
        torch.testing.assert_close(padded, fwd(None, padding=False), rtol=0.1, atol=0.1)
        if all(b * d % 256 == 0 for b in batch_size_per_rank for d in dim_sum_per_rank):
            torch.testing.assert_close(padded, fwd(fp8, padding=False), rtol=0, atol=0)
        comm_ops.set_use_sync_collectives(False)
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    def test_variable_batch_alltoall_pooled_fp8_fwd_padding(self) -> None:
        for use_sync, (batch_size_per_rank, dim_sum_per_rank) in itertools.product(
            [False, True],
            [
                # Every B_r * D_s split unaligned to 256.
                ([3, 5], [36, 72]),
                # Each rank sends one aligned and one padded split.
                ([4, 3], [64, 64]),
                # Aligned splits: the comm is unchanged with padding on.
                ([4, 4], [128, 256]),
            ],
        ):
            self._run_multi_process_test(
                world_size=self.WORLD_SIZE,
                backend="nccl",
                # pyrefly: ignore[bad-argument-type]
                callable=self._test_variable_batch_alltoall_pooled_fp8_fwd_padding,
                batch_size_per_rank=batch_size_per_rank,
                dim_sum_per_rank=dim_sum_per_rank,
                use_sync=use_sync,
            )

    @classmethod
    def _test_alltoall_pooled_fp8_split_padding(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        batch_size_per_rank: List[int],
        dim_sum_per_rank: List[int],
        variable_batch: bool,
        use_sync: bool,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        comm_ops.set_use_sync_collectives(use_sync)

        torch.manual_seed(rank)
        pooled_embs = torch.randn(
            sum(batch_size_per_rank), dim_sum_per_rank[rank], device=device
        )
        grad_out = torch.randn(
            batch_size_per_rank[rank], sum(dim_sum_per_rank), device=device
        )

        def run(
            codecs: Optional[QuantizedCommCodecs], split_padding: Optional[str]
        ) -> Tuple[Tensor, Optional[Tensor]]:
            os.environ.pop("TORCHREC_ENABLE_FP8_ROWWISE_PADDING", None)
            os.environ.pop("TORCHREC_ENABLE_FP8_ROWWISE_SPLIT_PADDING", None)
            if split_padding is not None:
                os.environ["TORCHREC_ENABLE_FP8_ROWWISE_SPLIT_PADDING"] = split_padding
            embs = pooled_embs.clone().requires_grad_()
            if variable_batch:
                # One feature per rank, each with every rank's batch size.
                out = comm_ops.variable_batch_alltoall_pooled(
                    embs.view(-1),
                    batch_size_per_rank_per_feature=[[b] for b in batch_size_per_rank],
                    batch_size_per_feature_pre_a2a=[batch_size_per_rank[rank]]
                    * world_size,
                    emb_dim_per_rank_per_feature=[[d] for d in dim_sum_per_rank],
                    group=pg,
                    codecs=codecs,
                ).wait()
                grad = grad_out.view(-1)
            else:
                out = comm_ops.alltoall_pooled(
                    embs, batch_size_per_rank, dim_sum_per_rank, group=pg, codecs=codecs
                ).wait()
                grad = grad_out
            if use_sync:
                # Real FP8 quantization is not differentiable on the sync path.
                return out.detach(), None
            out.backward(grad)
            return out.detach(), none_throws(embs.grad)

        def fp8_codecs() -> QuantizedCommCodecs:
            return get_qcomm_codecs(
                QCommsConfig(
                    forward_precision=CommType.FP8,
                    backward_precision=CommType.FP8,
                    fp8_quantize_dim=256,
                    fp8_quantize_dim_bwd=256,
                )
            )

        fp8 = fp8_codecs()
        forward = _SizeRecordingCodec(fp8.forward)
        backward = _SizeRecordingCodec(fp8.backward)
        out, grad = run(QuantizedCommCodecs(forward, backward), split_padding="1")

        # Unpadded FP8 crashes on misaligned splits, so compare to no codec.
        ref_out, ref_grad = run(None, split_padding=None)
        torch.testing.assert_close(out, ref_out, rtol=0.1, atol=0.1)
        if grad is not None:
            torch.testing.assert_close(grad, ref_grad, rtol=0.1, atol=0.1)

        def aligned(splits: List[int]) -> List[int]:
            return [split + (-split) % 256 for split in splits]

        sent = [dim_sum_per_rank[rank] * b for b in batch_size_per_rank]
        received = [batch_size_per_rank[rank] * d for d in dim_sum_per_rank]
        # Every split TorchRec quantizes is its true split padded to 256, and the
        # encoded buffer holds exactly the quantized sizes of the padded splits.
        for codec, splits in ((forward, sent), (backward, received)):
            if use_sync and codec is backward:
                continue
            assert sorted(codec.split_lengths) == sorted(
                aligned(sent) + aligned(received)
            ), (codec.split_lengths, sent, received)
            ctx = codec.create_context()
            assert codec.encoded_numels == [
                sum(codec.calc_quantized_size(s, ctx) for s in aligned(splits))
            ], (codec.encoded_numels, splits)

        if all(b * d % 256 == 0 for b in batch_size_per_rank for d in dim_sum_per_rank):
            # Aligned splits: split padding leaves the FP8 comm unchanged.
            unpadded_out, unpadded_grad = run(fp8_codecs(), split_padding="0")
            torch.testing.assert_close(out, unpadded_out, rtol=0, atol=0)
            if grad is not None:
                torch.testing.assert_close(grad, unpadded_grad, rtol=0, atol=0)
        comm_ops.set_use_sync_collectives(False)
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    def test_alltoall_pooled_fp8_split_padding(self) -> None:
        for (
            variable_batch,
            use_sync,
            (batch_size_per_rank, dim_sum_per_rank),
        ) in itertools.product(
            [False, True],
            [False, True],
            [
                # Every B_r * D_s split unaligned to 256.
                ([3, 5], [36, 72]),
                # Each rank sends one aligned and one padded split.
                ([4, 3], [64, 64]),
                # Aligned splits: the comm is unchanged.
                ([4, 4], [128, 256]),
            ],
        ):
            self._run_multi_process_test(
                world_size=self.WORLD_SIZE,
                backend="nccl",
                # pyrefly: ignore[bad-argument-type]
                callable=self._test_alltoall_pooled_fp8_split_padding,
                batch_size_per_rank=batch_size_per_rank,
                dim_sum_per_rank=dim_sum_per_rank,
                variable_batch=variable_batch,
                use_sync=use_sync,
            )

    @classmethod
    def _test_alltoall_pooled_mx4_bwd_padding(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        batch_size_per_rank: List[int],
        dim_sum_per_rank: List[int],
        variable_batch: bool,
        gradient_division: bool,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        comm_ops.set_gradient_division(gradient_division)
        os.environ["TORCHREC_ENABLE_MX4_PADDING"] = "1"

        torch.manual_seed(rank)
        B_local = batch_size_per_rank[rank]
        pooled_embs = (
            torch.rand(sum(batch_size_per_rank), dim_sum_per_rank[rank], device=device)
            * 2
            - 1
        )
        grad_out = torch.rand(B_local, sum(dim_sum_per_rank), device=device) * 2 - 1

        def bwd_grad(codecs: Optional[QuantizedCommCodecs], grad: Tensor) -> Tensor:
            embs = pooled_embs.clone().requires_grad_()
            if variable_batch:
                # One feature per rank, each with every rank's batch size.
                out = comm_ops.variable_batch_alltoall_pooled(
                    embs.view(-1),
                    batch_size_per_rank_per_feature=[[b] for b in batch_size_per_rank],
                    batch_size_per_feature_pre_a2a=[B_local] * world_size,
                    emb_dim_per_rank_per_feature=[[d] for d in dim_sum_per_rank],
                    group=pg,
                    codecs=codecs,
                ).wait()
                out.backward(grad.view(-1))
            else:
                comm_ops.alltoall_pooled(
                    embs, batch_size_per_rank, dim_sum_per_rank, group=pg, codecs=codecs
                ).wait().backward(grad)
            return none_throws(embs.grad)

        mx4 = _mx4_codecs()
        splits = [B_local * d for d in dim_sum_per_rank]
        if variable_batch:
            # The flat gradient goes back split by the forward's output splits.
            quantized_grad_out = _mx4_round_trip(
                mx4.backward, grad_out.reshape(-1), splits
            ).view_as(grad_out)
        else:
            # The send buffer is one [B_local, D_r] block per rank, row-major.
            blocks = [b.reshape(-1) for b in grad_out.split(dim_sum_per_rank, dim=1)]
            quantized_blocks = _mx4_round_trip(
                mx4.backward, torch.cat(blocks), splits
            ).split(splits)
            quantized_grad_out = torch.cat(
                [
                    b.view(B_local, d)
                    for b, d in zip(quantized_blocks, dim_sum_per_rank)
                ],
                dim=1,
            )

        padded = bwd_grad(mx4, grad_out)
        # Quantizing each padded slice locally and sending it unquantized must give
        # exactly what the padded MX4 comm delivers.
        torch.testing.assert_close(
            padded, bwd_grad(None, quantized_grad_out), rtol=0, atol=0
        )
        torch.testing.assert_close(
            padded, bwd_grad(None, grad_out), rtol=0.1, atol=0.15
        )
        if all(
            b * d % _MX4_GROUP_SIZE == 0
            for b in batch_size_per_rank
            for d in dim_sum_per_rank
        ):
            os.environ["TORCHREC_ENABLE_MX4_PADDING"] = "0"
            torch.testing.assert_close(padded, bwd_grad(mx4, grad_out), rtol=0, atol=0)
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        variable_batch=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([False, True]),
    )
    @settings(deadline=None)
    def test_alltoall_pooled_mx4_bwd_padding(
        self, variable_batch: bool, gradient_division: bool
    ) -> None:
        for batch_size_per_rank, dim_sum_per_rank in _MX4_PADDING_CASES:
            self._run_multi_process_test(
                world_size=self.WORLD_SIZE,
                backend="nccl",
                # pyrefly: ignore[bad-argument-type]
                callable=self._test_alltoall_pooled_mx4_bwd_padding,
                batch_size_per_rank=batch_size_per_rank,
                dim_sum_per_rank=dim_sum_per_rank,
                variable_batch=variable_batch,
                gradient_division=gradient_division,
            )

    @classmethod
    def _test_variable_batch_alltoall_pooled_mx4_fwd_padding(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        batch_size_per_rank: List[int],
        dim_sum_per_rank: List[int],
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.distributed_c10d._get_default_group()
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)
        os.environ["TORCHREC_ENABLE_MX4_PADDING"] = "1"

        torch.manual_seed(rank)
        pooled_embs = (
            torch.rand(sum(batch_size_per_rank), dim_sum_per_rank[rank], device=device)
            * 2
            - 1
        )

        def fwd(codecs: Optional[QuantizedCommCodecs], embs: Tensor) -> Tensor:
            # One feature per rank, each with every rank's batch size.
            return comm_ops.variable_batch_alltoall_pooled(
                embs.view(-1),
                batch_size_per_rank_per_feature=[[b] for b in batch_size_per_rank],
                batch_size_per_feature_pre_a2a=[batch_size_per_rank[rank]] * world_size,
                emb_dim_per_rank_per_feature=[[d] for d in dim_sum_per_rank],
                group=pg,
                codecs=codecs,
            ).wait()

        mx4 = _mx4_codecs()
        # Rows for each destination rank are contiguous in the flat input.
        splits = [b * dim_sum_per_rank[rank] for b in batch_size_per_rank]
        quantized_embs = _mx4_round_trip(mx4.forward, pooled_embs.reshape(-1), splits)

        padded = fwd(mx4, pooled_embs)
        torch.testing.assert_close(padded, fwd(None, quantized_embs), rtol=0, atol=0)
        torch.testing.assert_close(padded, fwd(None, pooled_embs), rtol=0.1, atol=0.15)
        if all(
            b * d % _MX4_GROUP_SIZE == 0
            for b in batch_size_per_rank
            for d in dim_sum_per_rank
        ):
            os.environ["TORCHREC_ENABLE_MX4_PADDING"] = "0"
            torch.testing.assert_close(padded, fwd(mx4, pooled_embs), rtol=0, atol=0)
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    def test_variable_batch_alltoall_pooled_mx4_fwd_padding(self) -> None:
        for batch_size_per_rank, dim_sum_per_rank in _MX4_PADDING_CASES:
            self._run_multi_process_test(
                world_size=self.WORLD_SIZE,
                backend="nccl",
                # pyrefly: ignore[bad-argument-type]
                callable=self._test_variable_batch_alltoall_pooled_mx4_fwd_padding,
                batch_size_per_rank=batch_size_per_rank,
                dim_sum_per_rank=dim_sum_per_rank,
            )

    @classmethod
    def _test_reduce_scatter_pooled(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        pg = dist.distributed_c10d._get_default_group()

        batch_size_per_rank = [4] * world_size
        B_global = sum(batch_size_per_rank)
        dim_sum_per_rank = [8] * world_size

        D_local_sum = dim_sum_per_rank[rank]

        inputs: List[torch.Tensor] = []
        for _ in range(world_size):
            input = torch.randn([B_global, D_local_sum], requires_grad=True).to(device)
            input.retain_grad()
            inputs.append(input)

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.reduce_scatter_pooled(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn,
            inputs,
            device,
            compile_config,
            rank,
            pg if specify_pg else None,
        )

        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        test_compiled_with_noncompiled_ranks=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_reduce_scatter_pooled(
        self,
        specify_pg: bool,
        test_compiled_with_noncompiled_ranks: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_reduce_scatter_pooled,
            compile_config=_CompileConfig(
                test_compiled_with_noncompiled_ranks=test_compiled_with_noncompiled_ranks
            ),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_reduce_scatter_v_pooled(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        pg = dist.distributed_c10d._get_default_group()

        src: List[int] = [1, 2, 3] * world_size
        input_splits: List[int] = src[:world_size]
        inputs_dim: int = sum(input_splits)

        input: torch.Tensor = torch.randn(inputs_dim, 2, requires_grad=True).to(device)

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.reduce_scatter_v_pooled(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn,
            input,
            device,
            compile_config,
            rank,
            input_splits,
            pg if specify_pg else None,
        )

        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        test_compiled_with_noncompiled_ranks=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_reduce_scatter_v_pooled(
        self,
        specify_pg: bool,
        test_compiled_with_noncompiled_ranks: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_reduce_scatter_v_pooled,
            compile_config=_CompileConfig(
                test_compiled_with_noncompiled_ranks=test_compiled_with_noncompiled_ranks
            ),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_reduce_scatter_v_per_feature_pooled(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        pg = dist.distributed_c10d._get_default_group()

        batch_size_per_feature: List[int] = [2, 4, 4, 7, 2]
        batch_size_per_rank_per_feature: List[List[int]] = []
        for _ in range(world_size):
            batch_size_per_rank_per_feature.append(batch_size_per_feature)

        embedding_dims: List[int] = [12] * len(batch_size_per_feature)

        n = world_size * sum(
            [b * emb_dim for b, emb_dim in zip(batch_size_per_feature, embedding_dims)]
        )
        input: torch.Tensor = torch.randn(n, requires_grad=True).to(device)

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.reduce_scatter_v_per_feature_pooled(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn,
            input,
            device,
            compile_config,
            rank,
            batch_size_per_rank_per_feature,
            embedding_dims,
            pg if specify_pg else None,
        )
        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        test_compiled_with_noncompiled_ranks=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_reduce_scatter_v_per_feature_pooled(
        self,
        specify_pg: bool,
        test_compiled_with_noncompiled_ranks: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_reduce_scatter_v_per_feature_pooled,
            compile_config=_CompileConfig(
                test_compiled_with_noncompiled_ranks=test_compiled_with_noncompiled_ranks
            ),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_all_gather_base_pooled(
        cls,
        rank: int,
        world_size: int,
        backend: str,
        compile_config: _CompileConfig,
        specify_pg: bool,
        gradient_division: bool,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        pg = dist.distributed_c10d._get_default_group()

        input = torch.randn([4, 4], requires_grad=True).to(device)

        def fn(*args, **kwargs) -> torch.Tensor:
            return comm_ops.all_gather_base_pooled(*args, **kwargs).wait()

        comm_ops.set_gradient_division(gradient_division)
        _test_async_sync_compile(
            fn, input, device, compile_config, rank, pg if specify_pg else None
        )

        dist.destroy_process_group()

    @unittest.skipIf(
        torch.cuda.device_count() < 2, "Need at least two ranks to run this test"
    )
    @given(
        specify_pg=st.sampled_from([True]),
        test_compiled_with_noncompiled_ranks=st.sampled_from([False, True]),
        gradient_division=st.sampled_from([True, False]),
    )
    @settings(deadline=None)
    def test_all_gather_base_pooled(
        self,
        specify_pg: bool,
        test_compiled_with_noncompiled_ranks: bool,
        gradient_division: bool,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_all_gather_base_pooled,
            compile_config=_CompileConfig(
                test_compiled_with_noncompiled_ranks=test_compiled_with_noncompiled_ranks
            ),
            specify_pg=specify_pg,
            gradient_division=gradient_division,
        )

    @classmethod
    def _test_all_gather_base_pooled_cpu(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        pg = GroupMember.WORLD
        if pg is None:
            dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
            pg = GroupMember.WORLD

        device = torch.device(f"cpu")
        input_tensor = torch.randn([4, 4], requires_grad=True).to(device)
        comm_ops.all_gather_base_pooled(input_tensor, pg).wait()
        dist.destroy_process_group()

    def test_all_gather_base_pooled_cpu(
        self,
    ) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_all_gather_base_pooled_cpu,
        )

    @classmethod
    def _test_custom_backend_is_not_fake(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = none_throws(GroupMember.WORLD)
        assert pg._get_backend_name() == "custom"
        assert not comm_ops.is_fake_pg(pg)

        comm_ops.set_use_sync_collectives(True)
        # One feature per rank, batch size 1, dim 1: rank r sends
        # [10 * r, 10 * r + 1] and receives [r, 10 + r].
        out = comm_ops.variable_batch_alltoall_pooled(
            torch.tensor([10.0 * rank, 10.0 * rank + 1]),
            batch_size_per_rank_per_feature=[[1], [1]],
            batch_size_per_feature_pre_a2a=[1, 1],
            emb_dim_per_rank_per_feature=[[1], [1]],
            group=pg,
        ).wait()
        torch.testing.assert_close(out, torch.tensor([float(rank), 10.0 + rank]))
        dist.destroy_process_group()

    def test_custom_backend_is_not_fake(self) -> None:
        # A real backend registered via register_backend (as nccl2 is) reports
        # backend name "custom", like FakeProcessGroup, and must still run the
        # real all_to_all.
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="wrapped_gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_custom_backend_is_not_fake,
        )


def _create_wrapped_gloo(
    store: dist.Store, rank: int, size: int, timeout: timedelta
) -> dist.ProcessGroupGloo:
    return dist.ProcessGroupGloo(store, rank, size, timeout)


# A real backend registered via register_backend, like nccl2.
dist.Backend.register_backend("wrapped_gloo", _create_wrapped_gloo, devices=["cpu"])
# A non-"fake" name for a fake implementation, to build mixed device maps.
dist.Backend.register_backend(
    "fake_alias", _create_fake_pg, extended_api=True, devices=["cpu", "cuda"]
)


class TestIsFakePg(unittest.TestCase):
    def tearDown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
        # Drop compiled entries guarded on (and keeping alive) destroyed PGs.
        torch._dynamo.reset()

    def _check_fake(
        self,
        backend: str,
        expected: bool,
        store: Optional[dist.Store] = None,
        world_size: int = 2,
    ) -> None:
        dist.init_process_group(
            backend=backend,
            store=store if store is not None else FakeStore(),
            rank=0,
            world_size=world_size,
        )
        pg = none_throws(GroupMember.WORLD)
        self.assertEqual(comm_ops.is_fake_pg(pg), expected)

        @torch.compile(backend="eager", fullgraph=True)
        def f(x: Tensor) -> Tensor:
            return x + 1 if comm_ops.is_fake_pg(pg) else x - 1

        # Dynamo skips torchrec frames (including this test) by default.
        with torch._dynamo.config.patch(skip_torchrec=False):
            out = f(torch.zeros(1))
        self.assertEqual(out.item(), 1.0 if expected else -1.0)

    def test_fake_pg(self) -> None:
        self._check_fake("fake", True)

    def test_multi_device_fake_pg(self) -> None:
        self._check_fake("cpu:fake,cuda:fake", True)

    def test_mixed_device_backends_is_not_fake(self) -> None:
        self._check_fake("cpu:fake,cuda:fake_alias", False)

    def test_real_pg_is_not_fake(self) -> None:
        self._check_fake("gloo", False, store=dist.HashStore(), world_size=1)

    def test_unregistered_pg_raises(self) -> None:
        pg = dist.ProcessGroupGloo(dist.HashStore(), 0, 1, timedelta(seconds=30))
        with self.assertRaisesRegex(ValueError, "not initialized"):
            comm_ops.is_fake_pg(pg)


class TestResolvedPodSize(unittest.TestCase):
    """
    pod_size is the multiplier that makes the runtime's TwRw/Grid node width match
    the planner's Topology.intra_group_size. It is absent on every SKU whose NVLink
    domain is a single host, so these cases pin the unset default as tightly as the
    NVL72 values -- a regression there silently narrows the runtime group and drops
    embedding shards rather than failing.
    """

    def test_unset_is_none_so_non_nvl72_skus_are_unaffected(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(get_resolved_pod_size())

    def test_reads_planner_resolved_value(self) -> None:
        for raw, expected in (("1", 1), ("2", 2), ("4", 4), ("18", 18), ("36", 36)):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"TORCHREC_RESOLVED_POD_SIZE": raw}, clear=True
            ):
                self.assertEqual(get_resolved_pod_size(), expected)

    def test_rejects_non_positive_instead_of_zeroing_the_node_width(self) -> None:
        # A 0 would zero devices_per_node and turn the callers' divisibility checks
        # into a ZeroDivisionError, hiding the misconfiguration.
        for raw in ("0", "-1"):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"TORCHREC_RESOLVED_POD_SIZE": raw}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "must be a positive integer"):
                    get_resolved_pod_size()

    def test_rejects_non_numeric_with_the_same_descriptive_error(self) -> None:
        # Otherwise a typo'd launcher value surfaces as a bare
        # "invalid literal for int()" that names neither the variable nor the value.
        for raw in ("abc", "", "2.5"):
            with self.subTest(raw=raw), patch.dict(
                os.environ, {"TORCHREC_RESOLVED_POD_SIZE": raw}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "must be a positive integer"):
                    get_resolved_pod_size()

    def test_topology_domain_multiple_alone_does_not_set_pod_size(self) -> None:
        # Parity with the 1D path (get_topology_group_world_size): only the
        # planner-exported TORCHREC_RESOLVED_POD_SIZE is authoritative, because
        # TOPOLOGY_DOMAIN_MULTIPLE is the configured *minimum* and can disagree
        # with the placement MAST actually gave the job.
        with patch.dict(os.environ, {"TOPOLOGY_DOMAIN_MULTIPLE": "36"}, clear=True):
            self.assertIsNone(get_resolved_pod_size())


class TestTwoDPodSizeKillswitch(unittest.TestCase):
    """
    get_2d_pod_size() is the single place the 2D killswitch is read, so these cases
    pin both of its inputs: the knob and the planner-exported env var. Collapsing to
    1 when the knob is off is what makes the knob a revert rather than a hard failure
    -- the TwRw width check is gated on the same knob.
    """

    def test_knob_on_applies_planner_pod_size(self) -> None:
        with patch.dict(
            os.environ, {"TORCHREC_RESOLVED_POD_SIZE": "4"}, clear=True
        ), patch(
            "torch._utils_internal.justknobs_check", return_value=True
        ) as jk_check:
            self.assertEqual(get_2d_pod_size(), 4)
        jk_check.assert_called_with("pytorch/torchrec:enable_2D_support_for_pod_size")

    def test_knob_off_collapses_to_one_even_when_planner_exported_a_value(self) -> None:
        with patch.dict(
            os.environ, {"TORCHREC_RESOLVED_POD_SIZE": "36"}, clear=True
        ), patch("torch._utils_internal.justknobs_check", return_value=False):
            self.assertEqual(get_2d_pod_size(), 1)

    def test_knob_on_with_no_planner_value_is_a_no_op_multiplier(self) -> None:
        with patch.dict(os.environ, {}, clear=True), patch(
            "torch._utils_internal.justknobs_check", return_value=True
        ):
            self.assertEqual(get_2d_pod_size(), 1)


@dataclass
class _FakeShardingEnv2D:
    """
    Stands in for ShardingEnv2D, which cannot be constructed without live process
    groups. intra_and_cross_node_pg_2D reads exactly these three attributes, so a
    narrower double would not change the code path under test.
    """

    sharding_pg: object
    node_group_size: Optional[int]
    use_inter_host_allreduce: bool = False


class TestIntraAndCrossNodePg2DNodeWidth(unittest.TestCase):
    """
    The node width intra_and_cross_node_pg_2D builds must equal the planner's
    Topology.intra_group_size (pod_size * local_world_size). When it is narrower,
    TwRw places only the first `local_size` row shards of a longer plan and drops
    the rest, while the checkpoint metadata still advertises the whole tensor -- the
    model then trains on a partial embedding table and the gap only surfaces much
    later as a DCP "Global Plan Validation Failed" tensor-volume vs chunks-volume
    mismatch. These cases pin the width arithmetic directly, since reproducing it
    end to end needs an NVL72 job and a checkpoint save.
    """

    def setUp(self) -> None:
        # The builder memoizes its groups in module globals and skips rebuilding when
        # they are already set, so a value leaked from one case would satisfy the next
        # case's `if _INTRA_PG_2D is None` guard and silently skip the assertions.
        self._reset_module_globals()
        self.addCleanup(self._reset_module_globals)

    @staticmethod
    def _reset_module_globals() -> None:
        comm._INTRA_PG_2D = None
        comm._CROSS_PG_2D = None
        comm._NODE_GROUP_SIZE_2D = None

    @staticmethod
    def _fake_dist(world_size: int, sharding_group_size: int) -> MagicMock:
        """A dist double whose get_world_size distinguishes global from sharding-group."""
        fake = MagicMock()
        fake.get_backend.return_value = "fake_backend"
        fake.get_rank.return_value = 0
        # The builder calls get_world_size(env.sharding_pg) for the sharding group and
        # get_world_size() for the global world; the argument is what separates them.
        fake.get_world_size.side_effect = lambda group=None: (
            sharding_group_size if group is not None else world_size
        )
        fake.new_group.side_effect = lambda **kwargs: ("pg", tuple(kwargs["ranks"]))
        return fake

    def _build(
        self,
        world_size: int,
        sharding_group_size: int,
        node_group_size: Optional[int],
        pod_size: Optional[str],
        local_world_size: Optional[str] = None,
    ) -> MagicMock:
        env_vars: dict[str, str] = {}
        if pod_size is not None:
            env_vars["TORCHREC_RESOLVED_POD_SIZE"] = pod_size
        if local_world_size is not None:
            env_vars["LOCAL_WORLD_SIZE"] = local_world_size

        fake_dist = self._fake_dist(world_size, sharding_group_size)
        with patch.dict(os.environ, env_vars, clear=True), patch.object(
            comm, "dist", fake_dist
        ):
            comm.intra_and_cross_node_pg_2D(
                # pyrefly: ignore[bad-argument-type]
                _FakeShardingEnv2D(
                    sharding_pg=object(), node_group_size=node_group_size
                ),
            )
        return fake_dist

    def test_pod_size_widens_the_node_group(self) -> None:
        # The regression this fix exists for. On an NVL72 SKU one NVLink domain spans
        # pod_size hosts, so the planner cuts pod_size * node_group_size row shards.
        # Before the fix this width was node_group_size alone -- exactly pod_size too
        # narrow, which is the 2x volume ratio seen in the field.
        self._build(
            world_size=32,
            sharding_group_size=16,
            node_group_size=2,
            pod_size="2",
        )
        self.assertEqual(comm.get_node_group_size(), 4)

    def test_node_group_scales_with_each_pod_size(self) -> None:
        for pod_size, expected in (("1", 2), ("2", 4), ("4", 8)):
            with self.subTest(pod_size=pod_size):
                self._reset_module_globals()
                self._build(
                    world_size=64,
                    sharding_group_size=32,
                    node_group_size=2,
                    pod_size=pod_size,
                )
                self.assertEqual(comm.get_node_group_size(), expected)

    def test_unset_pod_size_leaves_the_width_unchanged(self) -> None:
        # Every SKU whose NVLink domain is a single host leaves this unset, so the
        # multiplier must be a no-op there rather than defaulting to something wider.
        self._build(
            world_size=32,
            sharding_group_size=16,
            node_group_size=2,
            pod_size=None,
        )
        self.assertEqual(comm.get_node_group_size(), 2)

    def test_falls_back_to_local_world_size_when_node_group_size_is_unset(self) -> None:
        # node_group_size=None routes through get_local_size(world_size), and pod_size
        # has to multiply that fallback too -- not just the explicit setting.
        self._build(
            world_size=32,
            sharding_group_size=16,
            node_group_size=None,
            pod_size="2",
            local_world_size="4",
        )
        self.assertEqual(comm.get_node_group_size(), 8)

    def test_intra_groups_are_exactly_one_node_wide(self) -> None:
        # The width is what TwRw._shard() iterates when placing row shards, so assert
        # on the rank lists actually handed to new_group, not only the cached int.
        fake_dist = self._build(
            world_size=32,
            sharding_group_size=16,
            node_group_size=2,
            pod_size="2",
        )
        intra_calls = [
            call.kwargs["ranks"]
            for call in fake_dist.new_group.call_args_list
            if call.kwargs["group_desc"] == "sharding_intra_pg"
        ]
        self.assertTrue(intra_calls)
        for ranks in intra_calls:
            self.assertEqual(len(ranks), 4)

    def test_non_tiling_topology_raises_before_building_any_group(self) -> None:
        # A width that does not divide the sharding group cannot place the plan. It has
        # to fail here, while both numbers are still in scope, rather than let the
        # truncating loop below build a malformed group.
        fake_dist = self._fake_dist(world_size=24, sharding_group_size=6)
        with patch.dict(
            os.environ, {"TORCHREC_RESOLVED_POD_SIZE": "2"}, clear=True
        ), patch.object(comm, "dist", fake_dist):
            with self.assertRaisesRegex(ValueError, "does not tile the sharding group"):
                comm.intra_and_cross_node_pg_2D(
                    # pyrefly: ignore[bad-argument-type]
                    _FakeShardingEnv2D(sharding_pg=object(), node_group_size=2),
                )
        fake_dist.new_group.assert_not_called()

    def test_non_tiling_failure_is_a_valueerror_not_an_assert(self) -> None:
        # Deliberately not an assert: under `python -O` a stripped assert would let a
        # non-tiling topology through and reintroduce the silent shard drop.
        fake_dist = self._fake_dist(world_size=24, sharding_group_size=6)
        with patch.dict(
            os.environ, {"TORCHREC_RESOLVED_POD_SIZE": "2"}, clear=True
        ), patch.object(comm, "dist", fake_dist):
            with self.assertRaises(ValueError) as ctx:
                comm.intra_and_cross_node_pg_2D(
                    # pyrefly: ignore[bad-argument-type]
                    _FakeShardingEnv2D(sharding_pg=object(), node_group_size=2),
                )
        self.assertNotIsInstance(ctx.exception, AssertionError)
        # The message has to name the operands, otherwise the failure gives no hint
        # about which of pod_size / node_group_size produced the bad width.
        message = str(ctx.exception)
        for expected in ("devices_per_node=4", "sharding_group_size=6", "pod_size=2"):
            self.assertIn(expected, message)

    def test_meta_device_short_circuits_before_touching_dist(self) -> None:
        # Meta-device construction has no process groups to build; TwRw mirrors the
        # width itself in that case, so this must stay a no-op.
        fake_dist = self._fake_dist(world_size=32, sharding_group_size=16)
        with patch.object(comm, "dist", fake_dist):
            intra, cross = comm.intra_and_cross_node_pg_2D(
                # pyrefly: ignore[bad-argument-type]
                _FakeShardingEnv2D(sharding_pg=object(), node_group_size=2),
                device=torch.device("meta"),
            )
        self.assertIsNone(intra)
        self.assertIsNone(cross)
        fake_dist.new_group.assert_not_called()


def _reference_recat(
    grad_output: torch.Tensor, dim_sum_per_rank: List[int]
) -> torch.Tensor:
    grad_outputs_by_rank = grad_output.split(dim_sum_per_rank, dim=1)
    return torch.cat(
        [g.contiguous().view(-1) for g in grad_outputs_by_rank],
        dim=0,
    )


@unittest.skipIf(not torch.cuda.is_available(), "test requires a GPU")
class TestRecatPooledEmbeddingGradOut(unittest.TestCase):
    """
    `_recat_pooled_embedding_grad_out` has a fbgemm fast path behind
    `USE_FBGEMM_RECAT`. It is a pure permutation of the input values, so every
    path must agree bit for bit with the split/contiguous/cat reference.
    """

    def setUp(self) -> None:
        self._original: bool = comm_ops.get_use_fbgemm_recat()

    def tearDown(self) -> None:
        comm_ops.set_use_fbgemm_recat(self._original)

    def _make_case(
        self, b_local: int, dim_sum_per_rank: List[int], dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.randn(b_local, sum(dim_sum_per_rank), device="cuda", dtype=dtype)

    def _recat_tensors(
        self, dim_sum_per_rank: List[int], dtype: torch.dtype = torch.int64
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        cumsum = list(itertools.accumulate(dim_sum_per_rank))
        return (
            torch.tensor(dim_sum_per_rank, device="cuda", dtype=dtype),
            torch.tensor([0] + cumsum[:-1], device="cuda", dtype=dtype),
        )

    @given(
        b_local=st.sampled_from([1, 4, 128]),
        dtype=st.sampled_from([torch.float32, torch.float16]),
    )
    @settings(deadline=None, max_examples=6)
    def test_batch_kernel_matches_reference(
        self, b_local: int, dtype: torch.dtype
    ) -> None:
        dim_sum_per_rank = [8, 16, 4, 32, 12, 4, 20, 8]
        grad_output = self._make_case(b_local, dim_sum_per_rank, dtype)
        expected = _reference_recat(grad_output, dim_sum_per_rank)

        dims, cumsum = self._recat_tensors(dim_sum_per_rank)
        comm_ops.set_use_fbgemm_recat(True)
        actual = comm_ops._recat_pooled_embedding_grad_out(
            grad_output, dim_sum_per_rank, dims, cumsum
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mixed_d_kernel_matches_reference(self) -> None:
        # No recat tensors supplied -> the cudaMemcpy2D-per-rank fbgemm path.
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.float32)
        expected = _reference_recat(grad_output, dim_sum_per_rank)

        comm_ops.set_use_fbgemm_recat(True)
        actual = comm_ops._recat_pooled_embedding_grad_out(
            grad_output, dim_sum_per_rank
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_flag_off_uses_reference(self) -> None:
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.float32)
        dims, cumsum = self._recat_tensors(dim_sum_per_rank)

        comm_ops.set_use_fbgemm_recat(False)
        actual = comm_ops._recat_pooled_embedding_grad_out(
            grad_output, dim_sum_per_rank, dims, cumsum
        )
        torch.testing.assert_close(
            actual, _reference_recat(grad_output, dim_sum_per_rank), rtol=0, atol=0
        )

    def test_int32_tensors_fall_back(self) -> None:
        # The legacy All2AllPooledInfo tensors are int32 with an *inclusive*
        # cumsum. Feeding those to the batch kernel would silently shift every
        # rank's stripe, so the dtype guard must route them to the safe path.
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.float32)
        dims, cumsum = self._recat_tensors(dim_sum_per_rank, dtype=torch.int32)

        comm_ops.set_use_fbgemm_recat(True)
        actual = comm_ops._recat_pooled_embedding_grad_out(
            grad_output, dim_sum_per_rank, dims, cumsum
        )
        torch.testing.assert_close(
            actual, _reference_recat(grad_output, dim_sum_per_rank), rtol=0, atol=0
        )

    def test_unsupported_dtype_falls_back(self) -> None:
        # fbgemm dispatches float and half only.
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.bfloat16)
        dims, cumsum = self._recat_tensors(dim_sum_per_rank)

        comm_ops.set_use_fbgemm_recat(True)
        actual = comm_ops._recat_pooled_embedding_grad_out(
            grad_output, dim_sum_per_rank, dims, cumsum
        )
        torch.testing.assert_close(
            actual, _reference_recat(grad_output, dim_sum_per_rank), rtol=0, atol=0
        )

    def test_fbgemm_path_reports_api_usage(self) -> None:
        # torch dedupes the event itself; patching it out here only checks that
        # the fbgemm path is the one attributed.
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.float32)
        dims, cumsum = self._recat_tensors(dim_sum_per_rank)

        comm_ops.set_use_fbgemm_recat(True)
        with patch.object(torch._C, "_log_api_usage_once") as log_api_usage_once:
            comm_ops._recat_pooled_embedding_grad_out(
                grad_output, dim_sum_per_rank, dims, cumsum
            )
        log_api_usage_once.assert_called_once_with(
            "torchrec.distributed.comm_ops.recat_pooled_embedding_grad_out."
            "recat_embedding_grad_output_mixed_D_batch"
        )

    def test_reference_path_reports_no_api_usage(self) -> None:
        dim_sum_per_rank = [8, 16, 4, 32]
        grad_output = self._make_case(16, dim_sum_per_rank, torch.float32)
        dims, cumsum = self._recat_tensors(dim_sum_per_rank)

        comm_ops.set_use_fbgemm_recat(False)
        with patch.object(torch._C, "_log_api_usage_once") as log_api_usage_once:
            comm_ops._recat_pooled_embedding_grad_out(
                grad_output, dim_sum_per_rank, dims, cumsum
            )
        log_api_usage_once.assert_not_called()
