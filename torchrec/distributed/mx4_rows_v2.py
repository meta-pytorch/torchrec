#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Row-tiled MX4 kernels for the sequence all-to-all codec in comm_ops.

A packed fbgemm MX4 (ebits=2, mbits=1) row of D values is D // group_size
groups of group_size // 2 nibble bytes followed by one exponent byte, and no
group spans two rows when D % group_size == 0. Each program here handles
BLOCK_R whole rows, optionally gathered through a row map, so a row permute
can be folded into the encode or the decode. The encode loads every row with
16-byte loads, takes each group's max in registers and packs the nibbles
without index math per value. Its per-group and per-value arithmetic is
fbgemm's (_kernel_quantize_mx4 in fbgemm_gpu/triton/quantize.py) op for op,
except that it multiplies by 2^-e instead of dividing by the scale 2^e: for
the shared exponent e in [-127, 125], 2^-e is a normal fp32, so both round the
same exact value. Like fbgemm, it clamps the mantissa shift amount to 31.

So the payload bytes equal fbgemm's for rounding modes other than stochastic,
an optional row map and any input values: zeros, infinities, quiet NaNs,
subnormals. Signaling NaN bit patterns, which arithmetic never produces, are
the exception: the compiler takes a bf16 one for a quiet NaN when it orders a
group's max, so where it lands in that order decides the max.
"""

import logging
import os
from typing import Callable

import torch
import triton
import triton.language as tl
from fbgemm_gpu.triton.quantize import _compute_exp

logger: logging.Logger = logging.getLogger(__name__)

# Group sizes and row lengths the kernels take: the tile shapes are powers of
# two.
MX4V2_GROUP_SIZES = (8, 16, 32, 64, 128, 256)
MX4V2_MAX_D = 2048


def mx4v2_supported(D: int, group_size: int) -> bool:
    """Whether the kernels take rows of D values in groups of group_size."""
    return (
        group_size in MX4V2_GROUP_SIZES
        and group_size <= D <= MX4V2_MAX_D
        and D & (D - 1) == 0
    )


@triton.jit(do_not_specialize=["n_rows"])
def _mx4v2_encode_kernel(
    A,
    row_idx,
    out,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EBITS: tl.constexpr,
    MBITS: tl.constexpr,
    ROUNDING_MODE: tl.constexpr,
    FP4_EXP_BIAS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
) -> None:
    """Packed row j of `out` is the MX4 payload of row row_idx[j] (row j
    without a row map) of the [*, D] input A, for the BLOCK_R rows j of this
    program."""
    # pyrefly: ignore [bad-assignment]
    FP32_EXP_MASK: tl.constexpr = 0x7F800000
    # pyrefly: ignore [bad-assignment]
    FP32_EXP_OFFSET: tl.constexpr = 23
    # pyrefly: ignore [bad-assignment]
    FP32_EXP_BIAS: tl.constexpr = 127
    # pyrefly: ignore [bad-assignment]
    FP32_SIGN_OFFSET: tl.constexpr = 31
    # pyrefly: ignore [bad-assignment]
    SIGN_MASK: tl.constexpr = 0x1
    # pyrefly: ignore [bad-assignment]
    FP32_MANTISSA_MASK: tl.constexpr = 0x007FFFFF
    MBITS_IMPLICIT: tl.constexpr = MBITS + 1
    # pyrefly: ignore [bad-assignment]
    MAX_FP32_MANTISSA_BITS: tl.constexpr = 24
    # pyrefly: ignore [bad-assignment]
    IMPLIED_1_BIT: tl.constexpr = 1 << 23
    # pyrefly: ignore [bad-assignment]
    FP32_MIN_NORMAL: tl.constexpr = 2 ** (-126)
    # pyrefly: ignore [bad-assignment, unsupported-operation]
    MANTISSA_OVERFLOW_THRESHOLD: tl.constexpr = (1 << MBITS_IMPLICIT) - 1
    # pyrefly: ignore [bad-assignment, unsupported-operation]
    EXPONENT_OVERFLOW_THRESHOLD: tl.constexpr = (1 << EBITS) - 1
    IMPLICIT_1_MASK: tl.constexpr = (1 << (MBITS_IMPLICIT - 1)) - 1
    G: tl.constexpr = D // GROUP_SIZE
    PACKED_GROUP_SIZE: tl.constexpr = GROUP_SIZE // 2 + 1
    ROW_BYTES: tl.constexpr = D // 2 + G

    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = r < n_rows
    if HAS_ROW_IDX:
        src = tl.load(row_idx + r, mask=row_mask, other=0).to(tl.int64)
    else:
        src = r.to(tl.int64)
    g = tl.arange(0, G)
    col = g[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    a = tl.load(
        A + src[:, None, None] * D + col[None, :, :],
        mask=row_mask[:, None, None],
        other=0,
    )

    # Scaling step, fbgemm's.
    group_max = tl.max(tl.abs(a), axis=2)
    group_max = tl.where(group_max == 0, FP32_MIN_NORMAL, group_max)
    group_exp = _compute_exp(group_max, ROUNDING_MODE, None, MBITS)
    group_exp = group_exp - EBITS
    group_exp = tl.clamp(group_exp, -127, 125)
    group_exp_int = group_exp.to(tl.int32)
    # 1 / scale: below -126 the scale is 2^-127 (also for a NaN exponent,
    # whose int conversion is target-defined).
    rcp_exp = FP32_EXP_BIAS - tl.maximum(group_exp_int, -127)
    rcp = (rcp_exp << FP32_EXP_OFFSET).to(tl.float32, bitcast=True)
    scaled_a = a * rcp[:, :, None]
    group_start = r.to(tl.int64)[:, None] * ROW_BYTES + g[None, :] * PACKED_GROUP_SIZE
    tl.store(
        out + group_start + GROUP_SIZE // 2,
        (group_exp + FP32_EXP_BIAS).to(tl.uint8),
        mask=row_mask[:, None],
    )

    # Quantization step, fbgemm's.
    scaled_a = scaled_a.to(tl.int32, bitcast=True)
    sign_bit = (scaled_a >> FP32_SIGN_OFFSET) & SIGN_MASK
    biased_exp = (scaled_a & FP32_EXP_MASK) >> FP32_EXP_OFFSET
    trailing_mantissa = scaled_a & FP32_MANTISSA_MASK
    new_biased_exp = biased_exp - FP32_EXP_BIAS + FP4_EXP_BIAS
    exp_diff = tl.where(new_biased_exp <= 0, 1 - new_biased_exp, 0)
    exp_diff = tl.minimum(exp_diff, MAX_FP32_MANTISSA_BITS)
    is_subnorm = biased_exp == 0
    mantissa = tl.where(
        is_subnorm, trailing_mantissa, trailing_mantissa + IMPLIED_1_BIT
    )
    fp32_sig_bits = tl.where(is_subnorm, 23, 24).to(tl.int32)
    # The amount reaches 45 for values far below the group max; shifting an
    # int32 by 32 or more is undefined, so it is clamped to 31 as in fbgemm.
    mantissa = mantissa >> tl.minimum(fp32_sig_bits + exp_diff - MBITS_IMPLICIT - 1, 31)
    mantissa = (mantissa + 1) >> 1
    overflow = mantissa > MANTISSA_OVERFLOW_THRESHOLD
    mantissa = tl.where(overflow & (~is_subnorm), mantissa >> 1, mantissa)
    new_biased_exp = tl.where(
        (new_biased_exp <= 0) & (mantissa == 2), 1, new_biased_exp
    )
    mantissa = mantissa & IMPLICIT_1_MASK
    new_biased_exp = tl.where(overflow, new_biased_exp + 1, new_biased_exp)
    mantissa = tl.where(new_biased_exp > EXPONENT_OVERFLOW_THRESHOLD, 1, mantissa)
    new_biased_exp = tl.maximum(
        tl.minimum(new_biased_exp, EXPONENT_OVERFLOW_THRESHOLD), 0
    )
    mx4_value = (new_biased_exp << (MBITS_IMPLICIT - 1)) | mantissa
    mx4_value = (sign_bit << (EBITS + MBITS)) | mx4_value
    low_mx4, high_mx4 = tl.split(
        tl.reshape(mx4_value, [BLOCK_R, G, GROUP_SIZE // 2, 2])
    )
    packed_mx4 = ((high_mx4 << 4) | low_mx4).to(tl.int8)
    tl.store(
        out + group_start[:, :, None] + tl.arange(0, GROUP_SIZE // 2)[None, None, :],
        packed_mx4,
        mask=row_mask[:, None, None],
    )


def _mx4v2_encode_launch(
    a: torch.Tensor,
    row_idx: "torch.Tensor | None",
    out: torch.Tensor,
    n_rows: int,
    D: int,
    group_size: int,
    rounding_mode: int,
    block_r: int,
    num_warps: int,
) -> None:
    _mx4v2_encode_kernel[(triton.cdiv(n_rows, block_r),)](
        a,
        a if row_idx is None else row_idx,
        out,
        n_rows,
        D=D,
        GROUP_SIZE=group_size,
        EBITS=2,
        MBITS=1,
        ROUNDING_MODE=int(rounding_mode),
        FP4_EXP_BIAS=1,
        BLOCK_R=block_r,
        HAS_ROW_IDX=row_idx is not None,
        num_warps=num_warps,
    )


def mx4_encode_rows(
    a: torch.Tensor,
    row_idx: torch.Tensor | None,
    D: int,
    group_size: int,
    rounding_mode: int,
    block_r: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    """Quantizes rows `row_idx` of `a`, a contiguous float tensor of D-value
    rows (all of its rows without a row map), into a flat uint8 fbgemm MX4
    payload. Bitwise equal to the payload of fp32_to_mx4 (on GPU
    triton_quantize_mx4) of those rows for mx4v2_supported(D, group_size) and
    a rounding mode other than stochastic. TORCHREC_SEQ_A2A_MX4_V3 routes the BF16
    shapes it tunes to _mx4v3_encode_kernel (see there)."""
    assert mx4v2_supported(D, group_size) and int(rounding_mode) != 3
    n_rows = a.numel() // D if row_idx is None else row_idx.numel()
    out = torch.empty(
        n_rows * (D // 2 + D // group_size), device=a.device, dtype=torch.uint8
    )
    if n_rows == 0:
        return out
    args = (D, group_size, rounding_mode, block_r, num_warps)
    key = (
        _mx4v3_key("enc", a, row_idx, D, group_size)
        if a.dtype == torch.bfloat16 and int(rounding_mode) == 2
        else None
    )
    if (
        key is not None
        and key not in _mx4v3_checked
        and torch.cuda.is_current_stream_capturing()
    ):
        # An unverified configuration takes the original kernel until a call
        # outside graph capture has run the check.
        key = None
    if key is not None and _mx4v3_launch(
        key, lambda: _mx4v3_encode_launch(a, row_idx, out, n_rows, D, group_size)
    ):
        if key in _mx4v3_checked:
            return out
        ref = torch.empty_like(out)
        _mx4v2_encode_launch(a, row_idx, ref, n_rows, *args)
        x = _mx4v3_edge_rows(D, a.device)
        n = x.shape[0]
        idx = None
        if row_idx is not None:
            idx = (torch.arange(n, device=a.device) * 37 % n).to(row_idx.dtype)
        edge_new = torch.empty(
            n * (D // 2 + D // group_size), device=a.device, dtype=torch.uint8
        )
        edge_ref = torch.empty_like(edge_new)
        _mx4v3_encode_launch(x, idx, edge_new, n, D, group_size)
        _mx4v2_encode_launch(x, idx, edge_ref, n, *args)
        return _mx4v3_check(key, out, ref, edge_new, edge_ref)
    _mx4v2_encode_launch(a, row_idx, out, n_rows, *args)
    return out


# The decode loads each packed row once, rebuilds the E2M1 values with integer
# ops instead of table loads and stores whole rows with 16-byte stores. Its
# arithmetic is fbgemm's (_kernel_dequantize_mx4): the same table values, the
# scale built from the exponent byte, scale * value in fp32, one cast on store.
# So the decoded bits equal fbgemm's for any payload bytes and row map.


@triton.jit
def _e2m1_to_fp32(code):
    """The fp32 E2M1 value of the low 4 bits s|e1|e0|m of the int32 `code`,
    fbgemm's E2M1_LUT entry: (code & 7) << 22 is the fp32 2^(e-127)(1+m/2),
    or m * 2^-127 for e == 0, so times 2^126 it is the magnitude exactly, and
    adding +0.0 turns code 8 into the table's +0.0."""
    bits = ((code & 7) << 22) | ((code & 8) << 28)
    return tl.fma(bits.to(tl.float32, bitcast=True), 2.0**126, 0.0)


@triton.jit(do_not_specialize=["n_rows"])
def _mx4v2_decode_kernel(
    A,
    row_idx,
    out,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
) -> None:
    """Row j of `out` is the dequantized packed row row_idx[j] (row j without
    a row map) of the MX4 payload A, for the BLOCK_R rows j of this program:
    scale * value in fp32, the low nibble first, one cast on store."""
    G: tl.constexpr = D // GROUP_SIZE
    PACKED_GROUP_SIZE: tl.constexpr = GROUP_SIZE // 2 + 1
    ROW_BYTES: tl.constexpr = D // 2 + G

    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_mask = r < n_rows
    if HAS_ROW_IDX:
        src = tl.load(row_idx + r, mask=row_mask, other=0).to(tl.int64)
    else:
        src = r.to(tl.int64)
    g = tl.arange(0, G)
    group_start = src[:, None] * ROW_BYTES + g[None, :] * PACKED_GROUP_SIZE
    a = tl.load(
        A + group_start[:, :, None] + tl.arange(0, GROUP_SIZE // 2)[None, None, :],
        mask=row_mask[:, None, None],
        other=0,
    ).to(tl.int32)
    exp = tl.load(A + group_start + GROUP_SIZE // 2, mask=row_mask[:, None], other=0)
    exp = exp.to(tl.int32) - 127
    scale = tl.where(
        exp >= -126,
        ((exp + 127) << 23).to(tl.float32, bitcast=True),
        2.0**-127,
    )
    scaled_fp32 = tl.interleave(
        scale[:, :, None] * _e2m1_to_fp32(a), scale[:, :, None] * _e2m1_to_fp32(a >> 4)
    )
    col = g[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    tl.store(
        out + r.to(tl.int64)[:, None, None] * D + col[None, :, :],
        scaled_fp32.to(out.dtype.element_ty),
        mask=row_mask[:, None, None],
    )


def _mx4v2_decode_launch(
    payload: torch.Tensor,
    row_idx: "torch.Tensor | None",
    out: torch.Tensor,
    n_rows: int,
    D: int,
    group_size: int,
    block_r: int,
    num_warps: int,
) -> None:
    _mx4v2_decode_kernel[(triton.cdiv(n_rows, block_r),)](
        payload,
        payload if row_idx is None else row_idx,
        out,
        n_rows,
        D=D,
        GROUP_SIZE=group_size,
        BLOCK_R=block_r,
        HAS_ROW_IDX=row_idx is not None,
        num_warps=num_warps,
    )


def mx4_decode_rows(
    payload: torch.Tensor,
    row_idx: torch.Tensor | None,
    n_rows: int,
    D: int,
    group_size: int,
    output_dtype: torch.dtype,
    block_r: int = 4,
    num_warps: int = 4,
) -> torch.Tensor:
    """Dequantizes packed rows `row_idx` (rows 0 .. n_rows - 1 without a row
    map) of `payload`, a flat uint8 fbgemm MX4 payload of D-value rows, into
    a flat [n_rows * D] tensor of output_dtype (float32 or bfloat16). Bitwise
    equal to those rows of triton_dequantize_mx4(payload, group_size,
    output_dtype=output_dtype) for mx4v2_supported(D, group_size).
    TORCHREC_SEQ_A2A_MX4_V3 routes the BF16 shapes it tunes to _mx4v3_decode_kernel."""
    assert mx4v2_supported(D, group_size)
    assert output_dtype in (torch.float32, torch.bfloat16)
    out = torch.empty(n_rows * D, device=payload.device, dtype=output_dtype)
    if n_rows == 0:
        return out
    key = (
        _mx4v3_key("dec", payload, row_idx, D, group_size)
        if output_dtype == torch.bfloat16
        else None
    )
    if (
        key is not None
        and key not in _mx4v3_checked
        and torch.cuda.is_current_stream_capturing()
    ):
        # An unverified configuration takes the original kernel until a call
        # outside graph capture has run the check.
        key = None
    if key is not None and _mx4v3_launch(
        key,
        lambda: _mx4v3_decode_launch(payload, row_idx, out, n_rows, D, group_size),
    ):
        if key in _mx4v3_checked:
            return out
        ref = torch.empty_like(out)
        _mx4v2_decode_launch(
            payload, row_idx, ref, n_rows, D, group_size, block_r, num_warps
        )
        x = _mx4v3_edge_payload(D, group_size, payload.device)
        n = x.numel() // (D // 2 + D // group_size)
        idx = None
        if row_idx is not None:
            idx = (torch.arange(n, device=x.device) * 37 % n).to(row_idx.dtype)
        edge_new = torch.empty(n * D, device=x.device, dtype=output_dtype)
        edge_ref = torch.empty_like(edge_new)
        _mx4v3_decode_launch(x, idx, edge_new, n, D, group_size)
        _mx4v2_decode_launch(x, idx, edge_ref, n, D, group_size, block_r, num_warps)
        return _mx4v3_check(key, out, ref, edge_new, edge_ref)
    _mx4v2_decode_launch(
        payload, row_idx, out, n_rows, D, group_size, block_r, num_warps
    )
    return out


# TORCHREC_SEQ_A2A_MX4_V3 (read on every call; "1" selects the kernels below, unset
# or any other value the original kernels): BF16 encodes of 512-value rows in
# groups of 8 or 256 with rounding mode even and the reciprocal multiply take
# _mx4v3_encode_kernel, and BF16 decodes of such rows _mx4v3_decode_kernel.
# Other shapes and dtypes keep the original kernels. The first call of each
# configuration also runs the original kernel on the same input and on a fixed
# edge input and compares the bits; on a mismatch or a failed launch it logs an
# error, returns the original's result and keeps that configuration on the
# original kernel for the rest of the process.
SEQ_A2A_MX4_V3_ENV = "TORCHREC_SEQ_A2A_MX4_V3"
_MX4V3_D = 512
_MX4V3_GROUP_SIZES = (8, 256)
_MX4V3_ROWS = 4
_mx4v3_checked: set[tuple[object, ...]] = set()
_mx4v3_off: set[tuple[object, ...]] = set()
_mx4v3_edge_cache: dict[tuple[object, ...], torch.Tensor] = {}


def ofqps_mx4_enabled() -> bool:
    """Whether TORCHREC_SEQ_A2A_MX4_V3 selects the faster MX4 kernels (read per
    call, so that an in-job toggle takes effect on the next call)."""
    return os.environ.get(SEQ_A2A_MX4_V3_ENV, "0") == "1"


@triton.jit
def _mx4v3_load_row(
    A,
    row_idx,
    r,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
):
    """Row r (row row_idx[r] with a row map) of A as a [1, G, GROUP_SIZE]
    tile, zeros past n_rows."""
    G: tl.constexpr = D // GROUP_SIZE
    rr = r + tl.arange(0, 1)
    ok = rr < n_rows
    if HAS_ROW_IDX:
        src = tl.load(row_idx + rr, mask=ok, other=0).to(tl.int64)
    else:
        src = rr.to(tl.int64)
    col = tl.arange(0, G)[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    return tl.load(
        A + src[:, None, None] * D + col[None, :, :],
        mask=ok[:, None, None],
        other=0,
    )


@triton.jit
def _mx4v3_codes_ref(af, rcp):
    """fbgemm's quantization step of _mx4v2_encode_kernel (ebits=2, mbits=1)
    for the fp32 values af of groups with reciprocal scale rcp: the 4-bit
    codes s|e1|e0|m."""
    EBITS: tl.constexpr = 2
    MBITS: tl.constexpr = 1
    FP4_EXP_BIAS: tl.constexpr = 1
    FP32_EXP_MASK: tl.constexpr = 0x7F800000
    FP32_EXP_OFFSET: tl.constexpr = 23
    FP32_EXP_BIAS: tl.constexpr = 127
    FP32_SIGN_OFFSET: tl.constexpr = 31
    SIGN_MASK: tl.constexpr = 0x1
    FP32_MANTISSA_MASK: tl.constexpr = 0x007FFFFF
    MBITS_IMPLICIT: tl.constexpr = MBITS + 1
    MAX_FP32_MANTISSA_BITS: tl.constexpr = 24
    IMPLIED_1_BIT: tl.constexpr = 1 << 23
    MANTISSA_OVERFLOW_THRESHOLD: tl.constexpr = (1 << MBITS_IMPLICIT) - 1
    EXPONENT_OVERFLOW_THRESHOLD: tl.constexpr = (1 << EBITS) - 1
    IMPLICIT_1_MASK: tl.constexpr = (1 << (MBITS_IMPLICIT - 1)) - 1
    scaled_a = af * rcp[:, :, None]
    scaled_a = scaled_a.to(tl.int32, bitcast=True)
    sign_bit = (scaled_a >> FP32_SIGN_OFFSET) & SIGN_MASK
    biased_exp = (scaled_a & FP32_EXP_MASK) >> FP32_EXP_OFFSET
    trailing_mantissa = scaled_a & FP32_MANTISSA_MASK
    new_biased_exp = biased_exp - FP32_EXP_BIAS + FP4_EXP_BIAS
    exp_diff = tl.where(new_biased_exp <= 0, 1 - new_biased_exp, 0)
    exp_diff = tl.minimum(exp_diff, MAX_FP32_MANTISSA_BITS)
    is_subnorm = biased_exp == 0
    mantissa = tl.where(
        is_subnorm, trailing_mantissa, trailing_mantissa + IMPLIED_1_BIT
    )
    fp32_sig_bits = tl.where(is_subnorm, 23, 24).to(tl.int32)
    # Clamped like _mx4v2_encode_kernel on this stack (the LC OT fork masked
    # the shift amount to 5 bits instead).
    mantissa = mantissa >> tl.minimum(fp32_sig_bits + exp_diff - MBITS_IMPLICIT - 1, 31)
    mantissa = (mantissa + 1) >> 1
    overflow = mantissa > MANTISSA_OVERFLOW_THRESHOLD
    mantissa = tl.where(overflow & (~is_subnorm), mantissa >> 1, mantissa)
    new_biased_exp = tl.where(
        (new_biased_exp <= 0) & (mantissa == 2), 1, new_biased_exp
    )
    mantissa = mantissa & IMPLICIT_1_MASK
    new_biased_exp = tl.where(overflow, new_biased_exp + 1, new_biased_exp)
    mantissa = tl.where(new_biased_exp > EXPONENT_OVERFLOW_THRESHOLD, 1, mantissa)
    new_biased_exp = tl.maximum(
        tl.minimum(new_biased_exp, EXPONENT_OVERFLOW_THRESHOLD), 0
    )
    mx4_value = (new_biased_exp << (MBITS_IMPLICIT - 1)) | mantissa
    return (sign_bit << (EBITS + MBITS)) | mx4_value


@triton.jit
def _mx4v3_pack8(x):
    """int32 word of the 8 codes held in bits 28..31 of x along its last axis
    (size 8), the first in the low nibble."""
    e, o = tl.split(tl.reshape(x, x.shape[:-1] + [4, 2]))
    ee, eo = tl.split(tl.reshape(e, e.shape[:-1] + [2, 2]))
    oe, oo = tl.split(tl.reshape(o, o.shape[:-1] + [2, 2]))
    x0, x4 = tl.split(ee)
    x2, x6 = tl.split(eo)
    x1, x5 = tl.split(oe)
    x3, x7 = tl.split(oo)
    w = x7.to(tl.uint32, bitcast=True) >> 28
    w = (w << 4) | (x6.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x5.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x4.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x3.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x2.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x1.to(tl.uint32, bitcast=True) >> 28)
    w = (w << 4) | (x0.to(tl.uint32, bitcast=True) >> 28)
    return w.to(tl.int32, bitcast=True)


@triton.jit
def _mx4v3_encode_row(
    a,
    r,
    n_rows,
    out,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Packed row r of `out` from the BF16 [1, G, GROUP_SIZE] tile a.

    The group exponent is fbgemm's (rounding mode even, ebits=2) in integer
    form, and |y| = |a| * 2^-e is exact unless it is an fp32 subnormal. E2M1
    rounds |y| < 1 like 1 + |y| and |y| >= 1 like 2|y| at the fp32 bit-22 ulp,
    ties away from zero, so with s = |y| + max(|y|, 1) clamped to 13 (code 7
    for |y| >= 5, infinities and NaNs) the magnitude code is bits 22..24 of
    bits(s) + 0xA00000. fbgemm's codes of fp32 subnormal |y| (which a group max
    2^128 times larger, or an infinity, produces) follow its mantissa
    shift (clamped to 31 here) instead, so a row that has one takes fbgemm's step."""
    G: tl.constexpr = D // GROUP_SIZE
    PACKED_GROUP_SIZE: tl.constexpr = GROUP_SIZE // 2 + 1
    ROW_BYTES: tl.constexpr = D // 2 + G
    W: tl.constexpr = GROUP_SIZE // 8
    rr = r + tl.arange(0, 1)
    row_mask = rr < n_rows
    aa = tl.abs(a).to(tl.float32)
    gbits = tl.max(aa, axis=2).to(tl.int32, bitcast=True)
    # fbgemm takes 2^-126 for a zero max: exponent 1 - 129, clamped to -127,
    # as the zero bits give here (0 - 129).
    e = ((gbits + 0x1FFFFF) & 0x7F800000) >> 23
    e = tl.minimum(tl.maximum(e - 129, -127), 125)
    rcp = ((127 - e) << 23).to(tl.float32, bitcast=True)
    group_start = (
        rr.to(tl.int64)[:, None] * ROW_BYTES
        + tl.arange(0, G)[None, :] * PACKED_GROUP_SIZE
    )
    tl.store(
        out + group_start + GROUP_SIZE // 2,
        (e + 127).to(tl.uint8),
        mask=row_mask[:, None],
    )
    ay = aa * rcp[:, :, None]
    ayb = ay.to(tl.int32, bitcast=True)
    s = (ay + tl.maximum(ayb, 0x3F800000).to(tl.float32, bitcast=True)).to(
        tl.uint32, bitcast=True
    )
    t = (tl.minimum(s, 0x41500000).to(tl.int32) + 0xA00000) << 6
    sign = (a.to(tl.int16, bitcast=True).to(tl.int32) << 16) & -0x80000000
    code = (t & 0x7FFFFFFF) | sign
    if tl.min((ayb - 1).to(tl.uint32)) < 0x7FFFFF:
        code = _mx4v3_codes_ref(a.to(tl.float32), rcp) << 28
    words = _mx4v3_pack8(tl.reshape(code, [1, G, W, 8]))
    ptr = out + group_start[:, :, None] + 4 * tl.arange(0, W)[None, None, :]
    tl.store(ptr.to(tl.pointer_type(tl.int32)), words, mask=row_mask[:, None, None])


@triton.jit(do_not_specialize=["n_rows"])
def _mx4v3_encode_kernel(
    A,
    row_idx,
    out,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
) -> None:
    """_mx4v2_encode_kernel's payload for BF16 input, rounding mode even and
    the reciprocal multiply, bit for bit, with a quarter of its VALU work.
    Each one-warp program loads its 4 rows first and then encodes them one
    after the other, 8 values per lane, with 4-byte nibble stores."""
    r = tl.program_id(0) * 4
    a0 = _mx4v3_load_row(A, row_idx, r, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a1 = _mx4v3_load_row(A, row_idx, r + 1, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a2 = _mx4v3_load_row(A, row_idx, r + 2, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a3 = _mx4v3_load_row(A, row_idx, r + 3, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    _mx4v3_encode_row(a0, r, n_rows, out, D, GROUP_SIZE)
    _mx4v3_encode_row(a1, r + 1, n_rows, out, D, GROUP_SIZE)
    _mx4v3_encode_row(a2, r + 2, n_rows, out, D, GROUP_SIZE)
    _mx4v3_encode_row(a3, r + 3, n_rows, out, D, GROUP_SIZE)


@triton.jit
def _mx4v3_decode_load(
    A,
    row_idx,
    r,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
):
    """Nibble bytes [1, G, GROUP_SIZE // 2] and exponent bytes [1, G] of packed
    row r (row row_idx[r] with a row map) of the payload A."""
    G: tl.constexpr = D // GROUP_SIZE
    PACKED_GROUP_SIZE: tl.constexpr = GROUP_SIZE // 2 + 1
    ROW_BYTES: tl.constexpr = D // 2 + G
    rr = r + tl.arange(0, 1)
    ok = rr < n_rows
    if HAS_ROW_IDX:
        src = tl.load(row_idx + rr, mask=ok, other=0).to(tl.int64)
    else:
        src = rr.to(tl.int64)
    group_start = (
        src[:, None] * ROW_BYTES + tl.arange(0, G)[None, :] * PACKED_GROUP_SIZE
    )
    a = tl.load(
        A + group_start[:, :, None] + tl.arange(0, GROUP_SIZE // 2)[None, None, :],
        mask=ok[:, None, None],
        other=0,
    )
    exp = tl.load(A + group_start + GROUP_SIZE // 2, mask=ok[:, None], other=0)
    return a, exp


@triton.jit
def _mx4v3_decode_row(
    a,
    exp,
    r,
    n_rows,
    out,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Row r of `out` from one packed row: _mx4v2_decode_kernel's arithmetic."""
    G: tl.constexpr = D // GROUP_SIZE
    rr = r + tl.arange(0, 1)
    a = a.to(tl.int32)
    exp = exp.to(tl.int32) - 127
    scale = tl.where(
        exp >= -126,
        ((exp + 127) << 23).to(tl.float32, bitcast=True),
        2.0**-127,
    )
    scaled_fp32 = tl.interleave(
        scale[:, :, None] * _e2m1_to_fp32(a), scale[:, :, None] * _e2m1_to_fp32(a >> 4)
    )
    col = tl.arange(0, G)[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    tl.store(
        out + rr.to(tl.int64)[:, None, None] * D + col[None, :, :],
        scaled_fp32.to(out.dtype.element_ty),
        mask=(rr < n_rows)[:, None, None],
    )


@triton.jit(do_not_specialize=["n_rows"])
def _mx4v3_decode_kernel(
    A,
    row_idx,
    out,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
) -> None:
    """_mx4v2_decode_kernel's rows, bit for bit, from one-warp programs that
    load their 4 packed rows first and then decode them one after the other,
    which keeps 4 rows of loads in flight per wave."""
    r = tl.program_id(0) * 4
    a0, e0 = _mx4v3_decode_load(A, row_idx, r, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a1, e1 = _mx4v3_decode_load(A, row_idx, r + 1, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a2, e2 = _mx4v3_decode_load(A, row_idx, r + 2, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    a3, e3 = _mx4v3_decode_load(A, row_idx, r + 3, n_rows, D, GROUP_SIZE, HAS_ROW_IDX)
    _mx4v3_decode_row(a0, e0, r, n_rows, out, D, GROUP_SIZE)
    _mx4v3_decode_row(a1, e1, r + 1, n_rows, out, D, GROUP_SIZE)
    _mx4v3_decode_row(a2, e2, r + 2, n_rows, out, D, GROUP_SIZE)
    _mx4v3_decode_row(a3, e3, r + 3, n_rows, out, D, GROUP_SIZE)


def _mx4v3_same_bits(out: torch.Tensor, ref: torch.Tensor) -> bool:
    # Raw bits, so that NaNs compare equal to themselves.
    if out.dtype != ref.dtype or out.shape != ref.shape:
        return False
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[out.element_size()]
    return torch.equal(out.view(bits), ref.view(bits))


def _mx4v3_edge_rows(D: int, device: torch.device) -> torch.Tensor:
    """A fixed [64, D] BF16 encode input of edge groups: zeros, signed zeros,
    infinities and quiet NaNs among ordinary values, all-zero, all-NaN and
    all-infinity rows, groups with an infinity or a max 2^130 times larger
    than the other values (fp32 subnormal scaled values), BF16 subnormals,
    E2M1 rounding boundaries and random bit patterns."""
    key = ("enc", D, device)
    if key in _mx4v3_edge_cache:
        return _mx4v3_edge_cache[key]
    gen = torch.Generator().manual_seed(0x4D5A)
    x = torch.randn(64, D, generator=gen) * torch.exp2(
        torch.randint(-40, 40, (64, 1), generator=gen).float()
    )
    specials = torch.tensor(
        [0.0, -0.0, float("inf"), float("-inf"), float("nan"), -float("nan")]
        + [6.0e37, -3.0e38, 3.3895e38, 2.0**-126, 2.0**-127, -(2.0**-133)]
        + [1.0e-40, 1.75, 7.5, -6.0]
    )
    head = x[:16].view(-1)[::8]
    head.copy_(specials.repeat(head.numel() // specials.numel() + 1)[: head.numel()])
    x[16] = 0.0
    x[17] = float("nan")
    x[18] = float("inf")
    x[19] = float("-inf")
    x[20:28] = torch.randn(8, D, generator=gen) * 2.0**-30
    x[20:24].view(-1)[::8] = float("inf")
    x[24:28].view(-1)[::8] = 2.0**100
    x[28] = torch.exp2(torch.randint(-149, -120, (D,), generator=gen).float())
    x[29] = torch.tensor([7.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]).repeat(
        D // 8
    ) * torch.exp2((torch.arange(D) // 8 % 16 - 8).float())
    x = x.to(torch.bfloat16)
    bits = torch.randint(
        -(2**15), 2**15, (8, D), generator=gen, dtype=torch.int64
    ).to(torch.int16)
    nan = bits.view(torch.bfloat16).isnan()
    x[-8:] = torch.where(nan, bits | 0x40, bits).view(torch.bfloat16)
    out = x.to(device)
    _mx4v3_edge_cache[key] = out
    return out


def _mx4v3_edge_payload(D: int, group_size: int, device: torch.device) -> torch.Tensor:
    """A fixed MX4 payload of max(64, 512 // G) packed D-value rows in which
    every byte value occurs as a nibble byte and as an exponent byte."""
    G = D // group_size
    rows = max(64, 512 // G)
    key = ("dec", D, group_size, device)
    if key not in _mx4v3_edge_cache:
        gen = torch.Generator().manual_seed(0x4D5B)
        nibbles = torch.randint(0, 256, (rows * G, group_size // 2), generator=gen)
        nibbles.view(-1)[:1024] = torch.arange(256).repeat(4)
        exps = (torch.arange(rows * G) % 256).view(-1, 1)
        packed = torch.cat([nibbles, exps], dim=1).to(torch.uint8).view(-1)
        _mx4v3_edge_cache[key] = packed.to(device)
    return _mx4v3_edge_cache[key]


def _mx4v3_key(
    kind: str, t: torch.Tensor, row_idx: "torch.Tensor | None", D: int, group_size: int
) -> "tuple[object, ...] | None":
    """The configuration key of a call the faster kernels take, or None."""
    if not (
        ofqps_mx4_enabled()
        and t.is_cuda
        and torch.version.hip is not None
        and D == _MX4V3_D
        and group_size in _MX4V3_GROUP_SIZES
    ):
        return None
    key = (kind, D, group_size, row_idx is not None, t.device)
    return None if key in _mx4v3_off else key


def _mx4v3_launch(key: "tuple[object, ...]", launch: "Callable[[], None]") -> bool:
    """Runs the faster kernel's launch; on an exception keeps `key` on the
    original kernel and returns False."""
    try:
        launch()
    except Exception:
        logger.exception(
            "%s: MX4 kernel failed for %s; using the original kernel for it",
            SEQ_A2A_MX4_V3_ENV,
            key,
        )
        _mx4v3_off.add(key)
        return False
    return True


def _mx4v3_check(
    key: "tuple[object, ...]",
    out: torch.Tensor,
    ref: torch.Tensor,
    edge_new: torch.Tensor,
    edge_ref: torch.Tensor,
) -> torch.Tensor:
    """First-call check of `key`: `out` and the edge output of the faster
    kernel against the original's `ref` and `edge_ref`. Syncs on the rank."""
    _mx4v3_checked.add(key)
    ok = _mx4v3_same_bits(out, ref)
    edge_ok = _mx4v3_same_bits(edge_new, edge_ref)
    if ok and edge_ok:
        logger.info(
            "%s: first-call check of the faster MX4 kernel passed for %s "
            "(%d output bytes, edge input included)",
            SEQ_A2A_MX4_V3_ENV,
            key,
            out.numel() * out.element_size(),
        )
        return out
    _mx4v3_off.add(key)
    logger.error(
        "%s: first-call check of the faster MX4 kernel FAILED for %s (ok=%s "
        "edge_ok=%s); returning the original kernel's result and using the "
        "original kernel for it from now on",
        SEQ_A2A_MX4_V3_ENV,
        key,
        ok,
        edge_ok,
    )
    return ref


def _mx4v3_encode_launch(
    a: torch.Tensor,
    row_idx: "torch.Tensor | None",
    out: torch.Tensor,
    n_rows: int,
    D: int,
    group_size: int,
) -> None:
    _mx4v3_encode_kernel[(triton.cdiv(n_rows, _MX4V3_ROWS),)](
        a,
        a if row_idx is None else row_idx,
        out,
        n_rows,
        D=D,
        GROUP_SIZE=group_size,
        HAS_ROW_IDX=row_idx is not None,
        num_warps=1,
    )


def _mx4v3_decode_launch(
    payload: torch.Tensor,
    row_idx: "torch.Tensor | None",
    out: torch.Tensor,
    n_rows: int,
    D: int,
    group_size: int,
) -> None:
    _mx4v3_decode_kernel[(triton.cdiv(n_rows, _MX4V3_ROWS),)](
        payload,
        payload if row_idx is None else row_idx,
        out,
        n_rows,
        D=D,
        GROUP_SIZE=group_size,
        HAS_ROW_IDX=row_idx is not None,
        num_warps=1,
    )
