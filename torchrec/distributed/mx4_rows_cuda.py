#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

"""Row-tiled MX4 kernels for the sequence all-to-all codec on NVIDIA GPUs
(TORCHREC_SEQ_A2A_MX4_CUDA in comm_ops).

These are the CUDA counterparts of mx4_rows_v2's ROCm kernels. A packed fbgemm
MX4 (ebits=2, mbits=1) row of D values is D // group_size groups of
group_size // 2 nibble bytes followed by one exponent byte, and no group spans
two rows when D % group_size == 0. Each program handles BLOCK_R whole rows
with no loop: the values come in with 16-byte loads, a group's max is an
in-thread (group_size 8) or in-warp (group_size 256) reduction, and Triton
stores the payload bytes through a coalescing layout. fbgemm's kernels instead
loop over 64-group steps (group_size 256 spills registers on sm_100) and spend
about 95 instructions per value in the encode; these spend about 23.

The payload bytes and decoded bits are those of fbgemm's kernels
(_kernel_quantize_mx4 / _kernel_dequantize_mx4 in fbgemm_gpu/triton/quantize.py,
and torchrec's row-map variants) as compiled for NVIDIA GPUs, for rounding
modes other than stochastic and any input values:

- the group max, shared exponent, exponent byte and scale are fbgemm's ops
  (even rounding in int32: the integers fbgemm takes through exact
  integer-valued floats);
- the scaled value is fbgemm's `a / scale`, the same op (the default). Triton
  lowers the fp32 division to PTX div.full.f32, which ptxas (sm_100a) expands
  to MUFU.RCP of the divisor times the dividend, both first multiplied by
  2^24 when the divisor is subnormal (the scale 2^-127), and takes the
  reciprocal once per group. With `mul_rcp` the kernel takes it as
  `1.0 / scale`, also div.full.f32, and multiplies: for a power-of-two scale
  the 2^24 rescaling is exact on either side, so both forms round the same
  real product once and give the same bits, whatever MUFU.RCP returns (for
  that expansion; the self-check's edge input sweeps every scale);
- the per-value E2M1 code is a threshold function of the scaled value's bits
  (_e2m1_code) that equals fbgemm's integer sequence for all 2^32 fp32 bit
  patterns under NVIDIA semantics, where PTX shr clamps shift amounts of 32
  or more (fbgemm's amount reaches 45) and `and`/`not` on tensors are
  elementwise. The ROCm kernels mask the amount to 5 bits instead, which is
  why they are not used here;
- the decode builds fbgemm's E2M1 table value with integer ops and an exact
  fma, multiplies by the scale in fp32 and casts once, as fbgemm does.

Signaling NaN bit patterns, which arithmetic never produces, are excluded as
in mx4_rows_v2: where a bf16 one lands in the max order decides the max.
"""

import torch
import triton
import triton.language as tl
from fbgemm_gpu.triton.quantize import _compute_exp

# Group sizes and row lengths the kernels take: the tile shapes are powers of
# two.
MX4_CUDA_GROUP_SIZES = (8, 16, 32, 64, 128, 256)
MX4_CUDA_MAX_D = 2048


def mx4_cuda_supported(D: int, group_size: int) -> bool:
    """Whether the kernels take rows of D values in groups of group_size."""
    return (
        group_size in MX4_CUDA_GROUP_SIZES
        and group_size <= D <= MX4_CUDA_MAX_D
        and D & (D - 1) == 0
    )


# _e2m1_code's table: entry k (3 bits at 3k) is the code magnitude of the
# fp32 magnitudes whose bits 21..30 (exponent and top two mantissa bits) are
# 499 + k, for k in 0..20: 0 up to 0.25, 1 up to 0.75, 2 up to 1.25, 3 up to
# 1.75, 4 up to 2.5, 5 up to 3.5, 6 up to 5.0 and 7 from 5.0 to 7.0.
E2M1_CODE_LUT = tl.constexpr(0x7FF6B646D2449248)


@triton.jit
def _e2m1_code(s):
    """fbgemm's 4-bit E2M1 code (FP4_EXP_BIAS 1) of the fp32 value with int32
    bits `s`, as compiled for NVIDIA GPUs. The magnitude is a threshold
    function of |s|: below 0.25 -> 0, then 0.5, 1, 1.5, 2, 3, 4 up to the
    midpoints 0.75, 1.25, 1.75, 2.5, 3.5, 5 (ties up), 6 at and above 5 and for
    inf / NaN. Every threshold has zero mantissa bits below the top two, so the
    magnitude is a function of bits 21..30 alone (x, capped at 519: 7.0 and
    up, inf and NaN), entry max(x - 499, 0) of E2M1_CODE_LUT. Integer ops
    only, so no NaN or denormal semantics enter. The sign is s's sign bit, also
    for zero codes. Checked against fbgemm's integer sequence for all 2^32 bit
    patterns."""
    x = tl.minimum((s >> 21) & 0x3FF, 519)
    k3 = tl.maximum(x * 3 - 1497, 0)
    lut = tl.full(k3.shape, E2M1_CODE_LUT, tl.int64)
    mag = ((lut >> k3.to(tl.int64)) & 7).to(tl.int32)
    return mag | ((s >> 28) & 8)


@triton.jit(do_not_specialize=["n_rows"])
def _mx4_cuda_encode_kernel(
    A,
    row_idx,
    out,
    n_rows,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    EBITS: tl.constexpr,
    MBITS: tl.constexpr,
    ROUNDING_MODE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_ROW_IDX: tl.constexpr,
    MUL_RCP: tl.constexpr,
) -> None:
    """Packed row j of `out` is the MX4 payload of row row_idx[j] (row j
    without a row map) of the [*, D] input A, for the BLOCK_R rows j of this
    program."""
    FP32_EXP_BIAS = 127
    FP32_MIN_NORMAL = 2 ** (-126)
    # _compute_exp's even-rounding increment: (1 << (23 - MBITS - 1)) - 1.
    M_ROUND: tl.constexpr = (1 << (23 - MBITS - 1)) - 1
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
    group_max = tl.max(tl.abs(a), axis=2).to(tl.float32)
    group_max = tl.where(group_max == 0, FP32_MIN_NORMAL, group_max)
    if ROUNDING_MODE == 2:
        # _compute_exp's even rounding, -EBITS and the clamp in int32: fbgemm
        # takes the same integer through exact integer-valued floats.
        biased = ((group_max.to(tl.int32, bitcast=True) + M_ROUND) >> 23) & 0xFF
        group_exp_int = tl.minimum(tl.maximum(biased - 127 - EBITS, -127), 125)
        exp_byte = (group_exp_int + FP32_EXP_BIAS).to(tl.uint8)
    else:
        group_exp = _compute_exp(group_max, ROUNDING_MODE, None, MBITS)
        group_exp = group_exp - EBITS
        group_exp = tl.clamp(group_exp, -127, 125)
        group_exp_int = group_exp.to(tl.int32)
        exp_byte = (group_exp + FP32_EXP_BIAS).to(tl.uint8)
    scale = tl.where(
        group_exp_int >= -126,
        ((group_exp_int + 127) << 23).to(tl.float32, bitcast=True),
        2.0**-127,
    )
    if MUL_RCP:
        # div.full.f32 once per group; see the module docstring.
        scaled_a = a.to(tl.float32) * (1.0 / scale)[:, :, None]
    else:
        scaled_a = a / scale[:, :, None]
    group_start = r.to(tl.int64)[:, None] * ROW_BYTES + g[None, :] * PACKED_GROUP_SIZE
    tl.store(
        out + group_start + GROUP_SIZE // 2,
        exp_byte,
        mask=row_mask[:, None],
    )

    # Quantization step: fbgemm's codes, packed low nibble first.
    code = _e2m1_code(scaled_a.to(tl.int32, bitcast=True))
    low, high = tl.split(tl.reshape(code, [BLOCK_R, G, GROUP_SIZE // 2, 2]))
    packed = (low | (high << 4)).to(tl.int8)
    tl.store(
        out + group_start[:, :, None] + tl.arange(0, GROUP_SIZE // 2)[None, None, :],
        packed,
        mask=row_mask[:, None, None],
    )


def mx4_encode_rows_cuda(
    a: torch.Tensor,
    row_idx: "torch.Tensor | None",
    D: int,
    group_size: int,
    rounding_mode: int,
    block_r: int = 8,
    num_warps: int = 4,
    mul_rcp: bool = False,
) -> torch.Tensor:
    """Quantizes rows `row_idx` of `a`, a contiguous float tensor of D-value
    rows (all of its rows without a row map), into a flat uint8 fbgemm MX4
    payload. Bitwise equal to the payload of triton_quantize_mx4 of those rows
    compiled for an NVIDIA GPU, for mx4_cuda_supported(D, group_size) and a
    rounding mode other than stochastic."""
    assert mx4_cuda_supported(D, group_size) and int(rounding_mode) != 3
    n_rows = a.numel() // D if row_idx is None else row_idx.numel()
    out = torch.empty(
        n_rows * (D // 2 + D // group_size), device=a.device, dtype=torch.uint8
    )
    if n_rows == 0:
        return out
    _mx4_cuda_encode_kernel[(triton.cdiv(n_rows, block_r),)](
        a,
        a if row_idx is None else row_idx,
        out,
        n_rows,
        D=D,
        GROUP_SIZE=group_size,
        EBITS=2,
        MBITS=1,
        ROUNDING_MODE=int(rounding_mode),
        BLOCK_R=block_r,
        HAS_ROW_IDX=row_idx is not None,
        MUL_RCP=mul_rcp,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _e2m1_value(code):
    """fbgemm's E2M1_LUT entry for the low 4 bits s|e1|e0|m of the int32
    `code`: (code & 7) << 22 is the fp32 2^(e-127)(1+m/2), or m * 2^-127 for
    e == 0, so times 2^126 it is the magnitude exactly (fma.rn.f32 keeps
    subnormal inputs), and adding +0.0 turns code 8 into the table's +0.0."""
    bits = ((code & 7) << 22) | ((code & 8) << 28)
    return tl.fma(bits.to(tl.float32, bitcast=True), 2.0**126, 0.0)


@triton.jit(do_not_specialize=["n_rows"])
def _mx4_cuda_decode_kernel(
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
        scale[:, :, None] * _e2m1_value(a), scale[:, :, None] * _e2m1_value(a >> 4)
    )
    col = g[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    tl.store(
        out + r.to(tl.int64)[:, None, None] * D + col[None, :, :],
        scaled_fp32.to(out.dtype.element_ty),
        mask=row_mask[:, None, None],
    )


def mx4_decode_rows_cuda(
    payload: torch.Tensor,
    row_idx: "torch.Tensor | None",
    n_rows: int,
    D: int,
    group_size: int,
    output_dtype: torch.dtype,
    block_r: int = 8,
    num_warps: int = 4,
) -> torch.Tensor:
    """Dequantizes packed rows `row_idx` (rows 0 .. n_rows - 1 without a row
    map) of `payload`, a flat uint8 fbgemm MX4 payload of D-value rows, into
    a flat [n_rows * D] tensor of output_dtype (float32 or bfloat16). Bitwise
    equal to those rows of triton_dequantize_mx4(payload, group_size,
    output_dtype=output_dtype) for mx4_cuda_supported(D, group_size)."""
    assert mx4_cuda_supported(D, group_size)
    assert output_dtype in (torch.float32, torch.bfloat16)
    out = torch.empty(n_rows * D, device=payload.device, dtype=output_dtype)
    if n_rows == 0:
        return out
    _mx4_cuda_decode_kernel[(triton.cdiv(n_rows, block_r),)](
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
    return out
