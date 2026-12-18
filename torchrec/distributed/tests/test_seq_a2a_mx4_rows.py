#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the row-tiled MX4 kernels (`mx4_rows_v2`) and of the sequence
all-to-all paths in `comm_ops` that use them.

The kernels run on GPU (the test_seq_a2a_mx4_rows_gpu target), or on CPU
under the Triton interpreter (TRITON_INTERPRET=1, the test_seq_a2a_mx4_rows
target), and are compared bit for bit with fbgemm's Triton MX4 kernels on the
same device. On GPU nothing is patched."""

import ast
import contextlib
import itertools
import os
import unittest
from typing import Any, Iterator, List, Optional, Tuple
from unittest import mock

try:
    import triton  # noqa: F401
except ImportError:
    # torchrec's CPU-only GitHub CI has no Triton: skip, rather than fail collection.
    raise unittest.SkipTest("mx4_rows_v2 needs Triton")

import torch
import torch.distributed as dist
import torchrec.distributed.comm_ops as comm_ops
import triton.language as tl
from fbgemm_gpu import quantize_utils
from fbgemm_gpu.split_embedding_configs import SparseType
from fbgemm_gpu.triton.common import RoundingMode
from fbgemm_gpu.triton.quantize import triton_dequantize_mx4, triton_quantize_mx4
from torchrec.distributed import mx4_rows_v2
from torchrec.distributed.fbgemm_qcomm_codec import (
    CommType,
    get_qcomm_codecs,
    QCommsConfig,
)
from torchrec.distributed.types import QuantizedCommCodecs
from torchrec.distributed.utils import none_throws
from torchrec.test_utils import get_free_port
from triton.runtime import interpreter

_INTERPRET: bool = os.environ.get("TRITON_INTERPRET") == "1"
_DEVICE: Optional[torch.device] = (
    torch.device("cpu")
    if _INTERPRET
    else torch.device("cuda") if torch.cuda.is_available() else None
)
_SKIP_REASON = "needs a GPU or the Triton interpreter (TRITON_INTERPRET=1)"


def _device() -> torch.device:
    assert _DEVICE is not None
    return _DEVICE


def _tl_and(a: object, b: object) -> object:
    if isinstance(a, tl.tensor):
        return a.logical_and(b)
    if isinstance(b, tl.tensor):
        return b.logical_and(a)
    return a and b


def _tl_or(a: object, b: object) -> object:
    if isinstance(a, tl.tensor):
        return a.logical_or(b)
    if isinstance(b, tl.tensor):
        return b.logical_or(a)
    return a or b


def _tl_not(a: object) -> object:
    return a.__not__() if isinstance(a, tl.tensor) else not a


@contextlib.contextmanager
def _compiled_bool_ops() -> Iterator[None]:
    """Makes the Triton interpreter evaluate `and`, `or` and `not` on tensors
    elementwise, as compiled Triton does. fbgemm's MX4 quantize kernel uses
    them, and the interpreter otherwise takes every block tensor as true."""
    if not _INTERPRET:
        yield
        return
    base = interpreter.FunctionRewriter.ast_transformer

    class Transformer(type(base)):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            node.value = self.visit(node.value)
            return super().visit_Assign(node)

        def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
            self.generic_visit(node)
            name = "_tl_and" if isinstance(node.op, ast.And) else "_tl_or"
            expr = node.values[0]
            for value in node.values[1:]:
                expr = ast.Call(ast.Name(name, ast.Load()), [expr, value], [])
            return expr

        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            self.generic_visit(node)
            if isinstance(node.op, ast.Not):
                return ast.Call(ast.Name("_tl_not", ast.Load()), [node.operand], [])
            return node

    # The interpreter adds its module's globals to a rewritten kernel's.
    with mock.patch.object(
        interpreter.FunctionRewriter, "ast_transformer", Transformer()
    ), mock.patch.object(
        interpreter, "_tl_and", _tl_and, create=True
    ), mock.patch.object(
        interpreter, "_tl_or", _tl_or, create=True
    ), mock.patch.object(
        interpreter, "_tl_not", _tl_not, create=True
    ):
        interpreter.InterpretedFunction.rewritten_fn.clear()
        try:
            yield
        finally:
            interpreter.InterpretedFunction.rewritten_fn.clear()


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Raw bits, so that NaNs compare equal to themselves."""
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _edge_rows(D: int, dtype: torch.dtype) -> torch.Tensor:
    """[40, D] encode input: random rows of very different magnitudes, rows
    with zeros, signed zeros, infinities, quiet NaNs, values near the format's
    max and subnormals among ordinary values, values far enough below their
    group max that the mantissa shift amount passes 31, and values on the E2M1
    rounding boundaries."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(40, D, generator=gen) * torch.exp2(
        torch.randint(-40, 40, (40, 1), generator=gen).float()
    )
    specials = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), 3.3e38]
        + [-(2.0**-127), 2.0**-133, 1e-40, 1.75, 7.5, -6.0]
    )
    head = x[:16].view(-1)[::8]
    head.copy_(specials.repeat(head.numel() // specials.numel() + 1)[: head.numel()])
    # Groups of 4.0 and +-2^-8 .. 2^-31: from 2^-11 on the shift passes 31.
    tiny = x[16:24].view(-1, 8)
    k = torch.arange(tiny.shape[0] * 7)
    tiny[:, 0] = 4.0
    tiny[:, 1:] = (torch.exp2(-(8 + k % 24).float()) * (1 - 2 * (k % 2))).view(-1, 7)
    x[24] = 0.0
    x[25] = float("inf")
    x[26] = torch.exp2(torch.randint(-149, -120, (D,), generator=gen).float())
    x[27] = torch.exp2(torch.randint(100, 128, (D,), generator=gen).float())
    x[28] = torch.tensor([7.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]).repeat(
        D // 8
    ) * torch.exp2((torch.arange(D) // 8 % 16 - 8).float())
    return x.to(dtype).to(_device())


def _payload(D: int, group_size: int) -> torch.Tensor:
    """An MX4 payload of 64 rows of D values with every nibble byte value and
    every exponent byte value."""
    G = D // group_size
    gen = torch.Generator().manual_seed(1)
    nibbles = torch.randint(0, 256, (64 * G, group_size // 2), generator=gen)
    nibbles.view(-1)[:256] = torch.arange(256)
    exps = (torch.arange(64 * G) % 256).view(-1, 1)
    return torch.cat([nibbles, exps], dim=1).to(torch.uint8).view(-1).to(_device())


@unittest.skipIf(_DEVICE is None, _SKIP_REASON)
class Mx4RowsKernelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(_compiled_bool_ops())

    def test_encode_matches_fbgemm(self) -> None:
        D = 512
        for dtype, group_size, rounding in itertools.chain(
            itertools.product([torch.float32, torch.bfloat16], [8, 256], [2]),
            itertools.product([torch.bfloat16], [32], [0, 1, 4]),
        ):
            x = _edge_rows(D, dtype)
            row_idx = torch.tensor([3, 0, 39, 3, 17, 16, 25, 8], device=x.device)
            for idx in (None, row_idx):
                with self.subTest(
                    dtype=dtype, group_size=group_size, rounding=rounding, idx=idx
                ):
                    rows = x if idx is None else x[idx].contiguous()
                    ref = triton_quantize_mx4(rows, group_size, rounding_mode=rounding)
                    out = mx4_rows_v2.mx4_encode_rows(x, idx, D, group_size, rounding)
                    self.assertTrue(torch.equal(out, ref.view(-1)))

    def test_encode_clamps_large_mantissa_shift(self) -> None:
        """Values more than 2^11 below their group max need mantissa shifts of
        32 to 45, which are clamped to 31, so they quantize to a signed zero as
        in fbgemm (masking the amount to 5 bits instead gives nonzero codes)."""
        D, group_size = 256, 8
        x = torch.zeros(1, D)
        groups = x.view(-1, group_size)
        groups[:, 0] = 4.0
        k = torch.arange(groups.shape[0] * (group_size - 1))
        mantissa = 1 + torch.rand(k.shape, generator=torch.Generator().manual_seed(0))
        groups[:, 1:] = (
            mantissa * torch.exp2(-(11 + k % 21).float()) * (1 - 2 * (k % 2))
        ).view(-1, group_size - 1)
        x = x.to(_device())
        out = mx4_rows_v2.mx4_encode_rows(x, None, D, group_size, 2)
        ref = triton_quantize_mx4(x, group_size, rounding_mode=2).view(-1)
        self.assertTrue(torch.equal(out, ref))
        codes = out.view(-1, group_size // 2 + 1)[:, : group_size // 2].cpu()
        codes = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(-1, group_size)
        self.assertTrue(torch.all(codes[:, 0] == 0b0110))
        self.assertTrue(torch.all((codes[:, 1:] & 0b0111) == 0))

    def test_decode_matches_fbgemm(self) -> None:
        D = 512
        for group_size, dtype in itertools.product(
            [8, 256], [torch.float32, torch.bfloat16]
        ):
            payload = _payload(D, group_size)
            row_bytes = D // 2 + D // group_size
            row_idx = torch.tensor([5, 0, 63, 5, 31], device=payload.device)
            for idx in (None, row_idx):
                with self.subTest(group_size=group_size, dtype=dtype, idx=idx):
                    rows = payload.view(-1, row_bytes)
                    rows = rows if idx is None else rows[idx]
                    ref = triton_dequantize_mx4(
                        rows.reshape(-1), group_size, output_dtype=dtype
                    )
                    out = mx4_rows_v2.mx4_decode_rows(
                        payload, idx, rows.shape[0], D, group_size, dtype
                    )
                    self.assertTrue(torch.equal(_bits(out), _bits(ref)))

    def test_empty(self) -> None:
        x = torch.empty(0, 512, device=_device())
        out = mx4_rows_v2.mx4_encode_rows(x, None, 512, 8, 2)
        self.assertEqual((0, torch.uint8), (out.numel(), out.dtype))
        out = mx4_rows_v2.mx4_decode_rows(
            torch.empty(0, dtype=torch.uint8, device=_device()),
            None,
            0,
            512,
            8,
            torch.bfloat16,
        )
        self.assertEqual((0, torch.bfloat16), (out.numel(), out.dtype))


class Mx4RowsCodecTypeTest(unittest.TestCase):
    def test_only_the_stock_codec(self) -> None:
        """A subclass that overrides decode (e.g. to defer it) keeps its own
        methods."""
        stock = _codecs().forward

        class _DeferredDecode(type(stock)):
            def decode(self, input_grad: torch.Tensor, ctx: Any = None) -> torch.Tensor:
                return input_grad

        sub = _DeferredDecode.__new__(_DeferredDecode)
        sub.__dict__.update(stock.__dict__)
        ctx = stock.create_context()
        self.assertEqual(comm_ops._mx4_rows_group_size(stock, ctx, 512), 8)
        self.assertIsNone(comm_ops._mx4_rows_group_size(sub, ctx, 512))


class Mx4RowsSupportedTest(unittest.TestCase):
    def test_supported(self) -> None:
        self.assertTrue(mx4_rows_v2.mx4v2_supported(512, 8))
        self.assertTrue(mx4_rows_v2.mx4v2_supported(512, 256))
        self.assertTrue(mx4_rows_v2.mx4v2_supported(8, 8))
        self.assertFalse(mx4_rows_v2.mx4v2_supported(4, 8))
        self.assertFalse(mx4_rows_v2.mx4v2_supported(96, 32))
        self.assertFalse(mx4_rows_v2.mx4v2_supported(4096, 8))
        self.assertFalse(mx4_rows_v2.mx4v2_supported(512, 4))
        self.assertFalse(mx4_rows_v2.mx4v2_supported(512, 512))


@contextlib.contextmanager
def _env(**flags: str) -> Iterator[None]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TORCHREC_")}
    env.update(flags)
    with mock.patch.dict(os.environ, env, clear=True):
        yield


@contextlib.contextmanager
def _gpu_codec_paths() -> Iterator[None]:
    """On CPU under the interpreter, makes tensors report is_cuda, so that the
    sequence all-to-all takes its GPU paths and fbgemm's MX4 codec runs its
    Triton kernels, as on GPU."""
    if _device().type == "cuda":
        yield
        return
    with mock.patch.object(
        quantize_utils, "quantize_mx4", triton_quantize_mx4, create=True
    ), mock.patch.object(
        quantize_utils, "triton_dequantize_mx4", triton_dequantize_mx4, create=True
    ), mock.patch.object(
        torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True
    ):
        yield


@contextlib.contextmanager
def _kernel_calls() -> Iterator[List[str]]:
    """Records the row-tiled kernel calls as "encode" / "decode", with a
    "_rowmap" suffix for calls through a row map."""
    calls: List[str] = []
    encode, decode = mx4_rows_v2.mx4_encode_rows, mx4_rows_v2.mx4_decode_rows

    def spy_encode(*args: Any) -> torch.Tensor:
        calls.append("encode" if args[1] is None else "encode_rowmap")
        return encode(*args)

    def spy_decode(*args: Any) -> torch.Tensor:
        calls.append("decode" if args[1] is None else "decode_rowmap")
        return decode(*args)

    with mock.patch.object(
        mx4_rows_v2, "mx4_encode_rows", spy_encode
    ), mock.patch.object(mx4_rows_v2, "mx4_decode_rows", spy_decode):
        yield calls


def _codecs(output_dtype: Optional[SparseType] = None) -> QuantizedCommCodecs:
    return get_qcomm_codecs(
        QCommsConfig(
            forward_precision=CommType.MX4,
            backward_precision=CommType.MX4,
            mx4_quantize_dim=8,
            mx4_quantize_dim_bwd=256,
            output_dtype=output_dtype,
        )
    )


def _a2ai(
    D: int,
    lengths: torch.Tensor,
    codecs: QuantizedCommCodecs,
    variable_batch_size: bool = False,
) -> comm_ops.All2AllSequenceInfo:
    """An All2AllSequenceInfo of a world size 1 sequence all-to-all whose
    forward recat reverses the features (segments for a variable batch)."""
    n = lengths.shape[0]
    recat = torch.arange(n - 1, -1, -1, dtype=torch.int32, device=lengths.device)
    rows = int(lengths.sum())
    return comm_ops.All2AllSequenceInfo(
        embedding_dim=D,
        lengths_after_sparse_data_all2all=lengths,
        forward_recat_tensor=recat,
        backward_recat_tensor=recat,
        input_splits=[rows],
        output_splits=[rows],
        variable_batch_size=variable_batch_size,
        codecs=codecs,
    )


def _seq_a2a(
    x: torch.Tensor, a2ai: comm_ops.All2AllSequenceInfo
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Output and input gradient of a sequence all-to-all of x on the world
    size 1 group, for an output gradient of 1, 2, 3, ..."""
    pg = none_throws(dist.GroupMember.WORLD)
    x = x.detach().requires_grad_()
    myreq = comm_ops.Request(pg, device=x.device)
    comm_ops.All2All_Seq_Req.apply(pg, myreq, a2ai, x)
    out = myreq.wait()
    grad = torch.arange(out.numel(), device=out.device).view(out.shape) / 7 - 30
    out.backward(grad.to(out.dtype))
    return out.detach(), none_throws(x.grad)


class _SeqA2ATestCase(unittest.TestCase):
    """Runs on a world size 1 group (NCCL on GPU, gloo on CPU), with the GPU
    codec paths."""

    @classmethod
    def setUpClass(cls) -> None:
        dist.init_process_group(
            "nccl" if _device().type == "cuda" else "gloo",
            init_method=f"tcp://127.0.0.1:{get_free_port()}",
            rank=0,
            world_size=1,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        dist.destroy_process_group()

    def setUp(self) -> None:
        self.enterContext(_compiled_bool_ops())
        self.enterContext(_gpu_codec_paths())

    def _inputs(
        self, D: int, variable_batch_size: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(2)
        if variable_batch_size:
            lengths = torch.tensor([3, 0, 5, 2], dtype=torch.int32)
        else:
            lengths = torch.tensor([[2, 0, 3], [1, 4, 0]], dtype=torch.int32)
        x = torch.randn(int(lengths.sum()), D, generator=gen)
        return x.to(_device()), lengths.to(_device())


@unittest.skipIf(_DEVICE is None, _SKIP_REASON)
class SeqA2AMx4RowsTest(_SeqA2ATestCase):
    def test_flag_off_is_codec_path(self) -> None:
        x, lengths = self._inputs(512, False)
        for flags in ({}, {"TORCHREC_SEQ_A2A_MX4_V2": "0"}):
            with self.subTest(flags=flags), _env(**flags), _kernel_calls() as calls:
                self.assertFalse(comm_ops._seq_a2a_mx4_v2())
                _seq_a2a(x, _a2ai(512, lengths, _codecs()))
                self.assertEqual([], calls)

    def test_bitwise_equal_to_codec(self) -> None:
        for (dtype, output_dtype), variable_batch_size in itertools.product(
            [(torch.float32, None), (torch.bfloat16, SparseType.BF16)], [False, True]
        ):
            with self.subTest(dtype=dtype, variable_batch_size=variable_batch_size):
                x, lengths = self._inputs(512, variable_batch_size)
                x = x.to(dtype)
                codecs = _codecs(output_dtype)
                with _env():
                    ref = _seq_a2a(x, _a2ai(512, lengths, codecs, variable_batch_size))
                with _env(TORCHREC_SEQ_A2A_MX4_V2="1"), _kernel_calls() as calls:
                    out = _seq_a2a(x, _a2ai(512, lengths, codecs, variable_batch_size))
                # With a fixed batch, the forward permute folds into the encode
                # and the backward permute into the decode.
                self.assertEqual(
                    (
                        ["encode", "decode", "encode", "decode"]
                        if variable_batch_size
                        else ["encode_rowmap", "decode", "encode", "decode_rowmap"]
                    ),
                    calls,
                )
                for o, r in zip(out, ref):
                    self.assertEqual(r.dtype, o.dtype)
                    self.assertTrue(torch.equal(_bits(o), _bits(r)))

    def test_unsupported_falls_back(self) -> None:
        """Rows that are not a power of two long (D=24), and an empty input,
        take the codec."""
        for D, empty in ((24, False), (512, True)):
            with self.subTest(D=D, empty=empty):
                x, lengths = self._inputs(D, False)
                if empty:
                    x, lengths = x[:0], lengths[:0]
                codecs = get_qcomm_codecs(
                    QCommsConfig(
                        forward_precision=CommType.MX4,
                        backward_precision=CommType.MX4,
                        mx4_quantize_dim=8,
                        mx4_quantize_dim_bwd=8,
                    )
                )
                with _env():
                    ref = _seq_a2a(x, _a2ai(D, lengths, codecs))
                with _env(TORCHREC_SEQ_A2A_MX4_V2="1"), _kernel_calls() as calls:
                    out = _seq_a2a(x, _a2ai(D, lengths, codecs))
                self.assertEqual(
                    ["encode", "decode", "encode", "decode"] if empty else [], calls
                )
                for o, r in zip(out, ref):
                    self.assertTrue(torch.equal(_bits(o), _bits(r)))

    def test_stochastic_rounding_takes_codec(self) -> None:
        codec = get_qcomm_codecs(
            QCommsConfig(
                forward_precision=CommType.MX4,
                mx4_quantize_dim=8,
                mx4_rounding_mode=RoundingMode.stochastic,
            )
        ).forward
        x = torch.randn(4, 512, device=_device())
        self.assertIsNone(
            comm_ops._mx4_rows_encode_args(codec, codec.create_context(), 512, x)
        )

    def test_permute_before_decode(self) -> None:
        """With TORCHREC_SEQ_A2A_PERMUTE_BEFORE_DECODE, the decode of the
        selected packed rows also takes the row-tiled kernel."""
        x, lengths = self._inputs(512, False)
        row_permute = torch.tensor([9, 0, 4, 4, 7], device=x.device)
        ref, _ = _seq_a2a(x, _a2ai(512, lengths, _codecs()))
        pg = none_throws(dist.GroupMember.WORLD)
        with _env(
            TORCHREC_SEQ_A2A_MX4_V2="1", TORCHREC_SEQ_A2A_PERMUTE_BEFORE_DECODE="1"
        ), _kernel_calls() as calls:
            myreq = comm_ops.Request(pg, device=x.device)
            myreq.dummy_tensor.requires_grad_(False)
            comm_ops.All2All_Seq_Req.apply(pg, myreq, _a2ai(512, lengths, _codecs()), x)
            self.assertTrue(
                comm_ops.fold_row_permute_into_seq_decode(myreq, row_permute)
            )
            out = myreq.wait()
        self.assertEqual(["encode_rowmap", "decode"], calls)
        self.assertTrue(torch.equal(out, ref[row_permute]))


@unittest.skipIf(_DEVICE is None, _SKIP_REASON)
class SeqA2AFusedRowmapFwdTest(_SeqA2ATestCase):

    def _permute_and_encode(
        self, x: torch.Tensor, a2ai: comm_ops.All2AllSequenceInfo
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Any]:
        return comm_ops._seq_a2a_permute_and_encode(
            x,
            a2ai.lengths_after_sparse_data_all2all,
            a2ai.forward_recat_tensor,
            a2ai.variable_batch_size,
            1,
            a2ai.codecs,
            a2ai.embedding_dim,
        )

    def test_payload_bitwise_equal(self) -> None:
        """The permuted lengths and the payload are the permute-then-encode
        ones."""
        for dtype in [torch.float32, torch.bfloat16]:
            with self.subTest(dtype=dtype):
                x, lengths = self._inputs(512, False)
                x = x.to(dtype)
                a2ai = _a2ai(512, lengths, _codecs())
                with _env():
                    ref = self._permute_and_encode(x, a2ai)
                with _env(TORCHREC_SEQ_A2A_MX4_V2="1"), _kernel_calls() as calls:
                    out = self._permute_and_encode(x, a2ai)
                self.assertEqual(["encode_rowmap"], calls)
                self.assertTrue(torch.equal(none_throws(out[0]), none_throws(ref[0])))
                self.assertTrue(torch.equal(out[1], ref[1]))

    def test_noncontiguous_lengths(self) -> None:
        """Lengths that cannot be viewed as [T * world_size, B] (a slice, stride
        (5, 1)) give the same result as their contiguous copy; two ranks."""
        lengths = torch.tensor([[2, 0, 3, 1], [1, 4, 0, 2]], dtype=torch.int32)
        wide = torch.zeros(2, 5, dtype=torch.int32, device=_device())
        wide[:, :4] = lengths
        strided = wide[:, :4]
        self.assertFalse(strided.is_contiguous())
        x = torch.randn(
            int(lengths.sum()), 512, generator=torch.Generator().manual_seed(3)
        )
        x = x.to(_device())
        recat = torch.tensor([0, 2, 1, 3], dtype=torch.int32, device=_device())
        codec = _codecs().forward
        with _env(TORCHREC_SEQ_A2A_MX4_V2="1"):
            ref = comm_ops._seq_a2a_fwd_quantize_rowmap(
                x, strided.contiguous(), recat, 2, codec, codec.create_context(), 512
            )
            out = comm_ops._seq_a2a_fwd_quantize_rowmap(
                x, strided, recat, 2, codec, codec.create_context(), 512
            )
        assert ref is not None and out is not None
        self.assertTrue(torch.equal(out[0], ref[0]))
        self.assertTrue(torch.equal(out[1], ref[1]))

    def test_falls_back(self) -> None:
        """A variable batch, an unsupported D and an empty input permute, then
        encode."""
        for D, variable_batch_size, empty in (
            (512, True, False),
            (24, False, False),
            (512, False, True),
        ):
            with self.subTest(
                D=D, variable_batch_size=variable_batch_size, empty=empty
            ):
                x, lengths = self._inputs(D, variable_batch_size)
                if empty:
                    x, lengths = x[:0], lengths[:, :0]
                a2ai = _a2ai(D, lengths, _codecs(), variable_batch_size)
                with _env():
                    ref = self._permute_and_encode(x, a2ai)
                with _env(TORCHREC_SEQ_A2A_MX4_V2="1"), _kernel_calls() as calls:
                    out = self._permute_and_encode(x, a2ai)
                self.assertNotIn("encode_rowmap", calls)
                self.assertTrue(torch.equal(out[1], ref[1]))


@unittest.skipIf(_DEVICE is None, _SKIP_REASON)
class SeqA2AFusedRowmapBwdTest(_SeqA2ATestCase):
    def test_falls_back(self) -> None:
        """A variable batch, an unsupported D and an empty input decode, then
        permute."""
        for D, variable_batch_size, empty in (
            (512, True, False),
            (24, False, False),
            (512, False, True),
        ):
            with self.subTest(
                D=D, variable_batch_size=variable_batch_size, empty=empty
            ):
                x, lengths = self._inputs(D, variable_batch_size)
                if empty:
                    x, lengths = x[:0], lengths[:, :0]
                codecs = get_qcomm_codecs(
                    QCommsConfig(
                        forward_precision=CommType.MX4,
                        backward_precision=CommType.MX4,
                        mx4_quantize_dim=8,
                        mx4_quantize_dim_bwd=8,
                    )
                )
                with _env():
                    ref = _seq_a2a(x, _a2ai(D, lengths, codecs, variable_batch_size))
                with _env(TORCHREC_SEQ_A2A_MX4_V2="1"), _kernel_calls() as calls:
                    out = _seq_a2a(x, _a2ai(D, lengths, codecs, variable_batch_size))
                self.assertNotIn("decode_rowmap", calls)
                for o, r in zip(out, ref):
                    self.assertTrue(torch.equal(_bits(o), _bits(r)))
