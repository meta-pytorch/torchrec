#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Launchers that run the CuTe DSL TBE kernels (``cute_tbe``) in place of Triton
TBE kernel launches, for ``TritonTableBatchedEmbeddingBags(cute_kernels=True)``.

Each launcher takes its Triton kernel's launch arguments unchanged, so
``triton_table_batched_embeddings`` only swaps the kernel object at its launch
sites (``_cute_or``), and falls back to that Triton kernel for what the CuTe
kernels don't cover: split weight tensors, stochastic rounding with non-fp16
weights, optimizers other than exact row-wise Adagrad, non-fp32 outputs, and unsupported embedding dims.
"""

from functools import partial
from typing import Any, Dict, Optional, Tuple

import torch
import torchrec.distributed.triton_tbe.triton_table_batched_embeddings as ttbe
from torchrec.distributed.triton_tbe import cute_tbe

_ROWWISE_ADAGRAD = 1  # OPTIM_TYPE_TO_INT[EXACT_ROWWISE_ADAGRAD]

_meta_cache: Dict[Tuple, torch.Tensor] = {}
_ok_cache: Dict[Tuple, bool] = {}


def _key(t: Optional[torch.Tensor]) -> Optional[Tuple[int, int]]:
    return None if t is None else (cute_tbe._tensor_key(t), t.numel())


def _meta(table_offsets, dims, out_offsets, ftm, hash_cumsum, rows_cumsum):
    """cute_tbe metadata for the module tensors (same objects every call)."""
    tensors = (table_offsets, dims, out_offsets, ftm, hash_cumsum, rows_cumsum)
    key = tuple(_key(t) for t in tensors)
    if key not in _meta_cache:
        _meta_cache[key] = cute_tbe.build_meta(
            ftm.tolist(),
            table_offsets.tolist(),
            dims.tolist(),
            out_offsets.tolist(),
            None if hash_cumsum is None else hash_cumsum.tolist(),
            rows_cumsum.tolist(),
            table_offsets.device,
        )
    return _meta_cache[key]


def _sr_ok(weight: torch.Tensor, kw: Dict[str, Any]) -> bool:
    """Stochastic rounding: the CuTe backward does it for fp16 weights only."""
    return not kw.get("STOCHASTIC_ROUNDING") or weight.dtype == torch.float16


def _sr_seed(kw: Dict[str, Any]) -> Optional[int]:
    return kw["stochastic_rounding_seed"] if kw.get("STOCHASTIC_ROUNDING") else None


def _cached(key: Tuple, check) -> bool:
    if key not in _ok_cache:
        _ok_cache[key] = bool(check())
    return _ok_cache[key]


def _fwd_ok(weight, output, meta, total_D: int, vbe: bool) -> bool:
    """cute_tbe.tbe_forward's constraints: fp16/bf16 weights, fp32 output, even D
    and table offsets, 4-element aligned output rows (D % 4 == 0 under VBE)."""

    def check():
        m = meta.cpu()
        dims = m[:, cute_tbe.META_D].tolist()
        tbl = m[:, cute_tbe.META_TABLE_OFFSET].tolist()
        outs = m[:, cute_tbe.META_OUT_OFFSET].tolist()
        return (
            all(d % 2 == 0 and o % 2 == 0 for d, o in zip(dims, tbl))
            and all(o % 4 == 0 for o in outs)
            and (all(d % 4 == 0 for d in dims) if vbe else total_D % 4 == 0)
        )

    if weight.dtype not in (torch.float16, torch.bfloat16):
        return False
    if output.dtype != torch.float32:
        return False
    return _cached(("fwd", _key(meta), total_D, vbe), check)


_spec_cache: Dict[Tuple, Tuple[bool, int, int]] = {}


def _short_spec(
    embedding_dims, table_offsets, feature_table_map, num_short, block_size: int
) -> Tuple[bool, int, int]:
    """Pick a lane group whose vector loads are aligned for the whole bucket."""
    bucketed = num_short.untyped_storage().nbytes() > num_short.element_size()
    key = (
        "short_spec",
        _key(embedding_dims),
        _key(table_offsets),
        _key(feature_table_map),
        block_size,
        bucketed,
    )
    if key not in _spec_cache:
        dims = embedding_dims.tolist()
        ftm = feature_table_map.tolist()
        offsets = table_offsets.tolist()
        features = [
            (d, offsets[t])
            for d, t in zip(dims, ftm)
            if not bucketed or max(32, 1 << (d - 1).bit_length()) == block_size
        ]
        spec = (False, 0, 8)
        if (
            features
            and block_size <= 256
            and all(d % 4 == 0 and o % 4 == 0 for d, o in features)
        ):
            max_d = max(d for d, _ in features)
            # Contiguous 8-element loads require 8-element table alignment.
            if all(d % 8 == 0 and o % 8 == 0 for d, o in features):
                lanes = max(max_d // 8, 1)
                spec = (True, min(1 << (lanes - 1).bit_length(), 32), 8)
            elif block_size <= 128:
                lanes = max(max_d // 4, 1)
                spec = (True, min(1 << (lanes - 1).bit_length(), 32), 4)
        _spec_cache[key] = spec
    return _spec_cache[key]


def _dout_aligned(dims, embo, total_D: int, vbe: bool) -> bool:
    return _cached(
        ("dout_aligned", _key(dims), _key(embo), total_D, vbe),
        lambda: (
            all(d % 4 == 0 for d in dims.tolist())
            if vbe
            else (total_D % 4 == 0 and all(o % 4 == 0 for o in embo.tolist()))
        ),
    )


def _long_width_ok(dims) -> bool:
    return _cached(
        ("long_width", _key(dims)), lambda: all(0 < d <= 256 for d in dims.tolist())
    )


def _long_apply_aligned(
    weight: torch.Tensor,
    dims: torch.Tensor,
    table_offsets: torch.Tensor,
    feature_table_map: torch.Tensor,
) -> bool:
    if weight.data_ptr() % (4 * weight.element_size()):
        return False

    def check() -> bool:
        offsets = table_offsets.tolist()
        return all(
            d % 4 == 0
            and (d <= 128 or (d <= 256 and d % 8 == 0))
            and offsets[t] % 4 == 0
            for d, t in zip(dims.tolist(), feature_table_map.tolist())
        )

    return _cached(
        (
            "long_apply_aligned",
            _key(dims),
            _key(table_offsets),
            _key(feature_table_map),
        ),
        check,
    )


def _has_rest(dims) -> bool:
    """Any feature TbeLongRunAccum leaves to Triton (D % 4 != 0, or D > 128 and
    D % 8 != 0)."""
    return _cached(
        ("rest", _key(dims)),
        lambda: any(d % 4 or (d > 128 and d % 8) for d in dims.tolist()),
    )


def _psw_grad_spec(meta) -> Tuple[bool, int, int]:
    """Lane group and elements per lane for cute_tbe.tbe_psw_grad: the widest
    loads every feature's D and table offset allow, up to 32 lanes per row. Its
    row IDs are int32."""
    key = ("psw_grad_spec", _key(meta))
    if key not in _spec_cache:
        m = meta.cpu()
        dims = m[:, cute_tbe.META_D].tolist()
        offsets = m[:, cute_tbe.META_TABLE_OFFSET].tolist()
        rows = m[:, cute_tbe.META_NUM_ROWS].tolist()
        spec = (False, 0, 0)
        for vec in (8, 4):
            if all(x % vec == 0 for x in dims + offsets):
                lanes = max(dims) // vec
                if lanes <= 32 and max(rows) <= 1 << 31:
                    spec = (True, 1 << (lanes - 1).bit_length(), vec)
                break
        _spec_cache[key] = spec
    return _spec_cache[key]


def psw_grad(
    grad,
    dout,
    indices,
    offsets,
    weight,
    table_offsets,
    embedding_dims,
    embedding_offsets,
    feature_table_map,
    rows_cumsum,
    total_D: int,
    B: int,
    vbe_B_offsets=None,
    vbe_brpf=None,
    vbe_oofr=None,
) -> bool:
    """Write the per-sample-weight gradient to grad with the CuTe kernel, which
    needs no per-bag VBE tables. False, having done nothing, if it does not cover
    the call: what the CuTe forward does not, rows wider than 32 lanes, tables of
    more than 2^31 rows, or VBE without the per-rank tables."""
    vbe = vbe_B_offsets is not None
    if vbe and (vbe_brpf is None or vbe_oofr is None):
        return False
    meta = _meta(
        table_offsets,
        embedding_dims,
        embedding_offsets,
        feature_table_map,
        None,
        rows_cumsum,
    )
    if (
        grad.dtype != torch.float32
        or dout.data_ptr() % 16 != 0
        or indices.numel() >= 1 << 30
        or not _fwd_ok(weight, dout, meta, total_D, vbe)
    ):
        return False
    ok, G, vec = _psw_grad_spec(meta)
    if not ok or weight.data_ptr() % (vec * weight.element_size()) != 0:
        return False
    cute_tbe.tbe_psw_grad(
        dout,
        weight,
        indices,
        offsets,
        grad,
        meta,
        B,
        total_D,
        vec,
        G,
        vbe_B_offsets=vbe_B_offsets,
        vbe_brpf=vbe_brpf,
        vbe_oofr=vbe_oofr,
    )
    return True


class _Launcher:
    """Stands in for one Triton kernel (``self.triton``, the fallback).
    ``specialized``: whether Triton launches it through _specialize_weight_ptrs
    (the fallback must then be the 1-weight specialization)."""

    def __init__(self, triton_kernel: Any, specialized: bool = True) -> None:
        self.triton = triton_kernel
        self.specialized = specialized

    def specialize_weight_ptrs(self, num_weight_ptrs: int) -> Any:
        """For ttbe._specialize_weight_ptrs: the CuTe kernels take one weight
        tensor; split weights run the Triton kernel."""
        if num_weight_ptrs == 1:
            return self
        return ttbe._specialize_weight_ptrs(self.triton, num_weight_ptrs)

    def __getitem__(self, grid: Any) -> Any:
        return partial(self._launch, grid)

    def _fallback(self, grid: Any, *args: Any, **kw: Any) -> None:
        kernel = self.triton
        if self.specialized:
            kernel = ttbe._specialize_weight_ptrs(kernel, 1)
        kernel[grid](*args, **kw)

    def _launch(self, grid: Any, *args: Any, **kw: Any) -> None:
        raise NotImplementedError


class _Forward(_Launcher):
    """table_batched_embedding_bag_forward_unweighted_kernel."""

    def _launch(self, grid, *args, **kw):
        (output, indices, offsets, weight, table_offsets, embedding_dims) = args[:6]
        (embedding_offsets, feature_table_map, rows_cumsum, warn) = args[6:10]
        (row_output_offsets, B_offsets, total_D, B, T) = args[10:15]
        feature_batches = kw.pop("cute_vbe_feature_batches", None)
        vbe_brpf = kw.pop("cute_vbe_brpf", None)
        vbe_oofr = kw.pop("cute_vbe_oofr", None)
        vbe = bool(kw.get("vbe"))
        meta = _meta(  # hash_size_cumsum is not needed in forward
            table_offsets,
            embedding_dims,
            embedding_offsets,
            feature_table_map,
            None,
            rows_cumsum,
        )
        if not _fwd_ok(weight, output, meta, total_D, vbe):
            return self._fallback(grid, *args, **kw)
        fs = kw.get("FEATURE_START", 0)
        fe = kw.get("FEATURE_END", -1)
        fe = T if fe < 0 else fe
        cute_tbe.tbe_forward(  # meta rows carry their global feature index
            weight,
            indices,
            offsets,
            meta[fs:fe],
            B,
            fe - fs,
            total_D,
            out=output,
            warn=warn if kw.get("FUSED_BOUNDS_CHECK") else None,
            vbe_B_offsets=B_offsets if vbe else None,
            vbe_row_output_offsets=row_output_offsets if vbe else None,
            vbe_feature_batches=feature_batches,
            vbe_brpf=vbe_brpf if vbe else None,
            vbe_oofr=vbe_oofr if vbe else None,
        )


class _WeightedForward(_Launcher):
    """table_batched_embedding_bag_forward_weighted_kernel."""

    def _launch(self, grid, *args, **kw):
        (output, indices, offsets, weight, _chunk_starts, _split_starts) = args[:6]
        (table_offsets, embedding_dims, embedding_offsets, ftm) = args[6:10]
        (per_sample_weights, rows_cumsum, warn, row_output_offsets) = args[10:14]
        (b_t_map, total_D, B) = args[14:17]
        feature_batches = kw.pop("cute_vbe_feature_batches", None)
        B_offsets = kw.pop("cute_vbe_B_offsets", None)
        vbe_brpf = kw.pop("cute_vbe_brpf", None)
        vbe_oofr = kw.pop("cute_vbe_oofr", None)
        vbe = bool(kw.get("vbe"))
        T = embedding_dims.numel()
        meta = _meta(
            table_offsets, embedding_dims, embedding_offsets, ftm, None, rows_cumsum
        )
        if per_sample_weights.dtype != torch.float32 or not _fwd_ok(
            weight, output, meta, total_D, vbe
        ):
            return self._fallback(grid, *args, **kw)
        if vbe and B_offsets is None:
            # Compatibility with launchers that only supply Triton's b_t_map.
            bits = kw["info_B_num_bits"]
            feat = (b_t_map >> bits) & ((1 << (32 - bits)) - 1)
            B_offsets = torch.searchsorted(
                feat, torch.arange(T + 1, dtype=torch.int32, device=feat.device)
            ).to(torch.int32)
        cute_tbe.tbe_forward(
            weight,
            indices,
            offsets,
            meta,
            B,
            T,
            total_D,
            out=output,
            warn=warn if kw.get("FUSED_BOUNDS_CHECK") else None,
            per_sample_weights=per_sample_weights,
            vbe_B_offsets=B_offsets,
            vbe_row_output_offsets=row_output_offsets if vbe else None,
            vbe_feature_batches=feature_batches,
            vbe_brpf=vbe_brpf if vbe else None,
            vbe_oofr=vbe_oofr if vbe else None,
        )


class _ShortRun(_Launcher):
    """triton_tbe_backward_short_run_{unweighted,weighted}. Weighted launches
    take the sorted per-sample weights after rows_cumsum."""

    def __init__(self, triton_kernel: Any, weighted: bool) -> None:
        super().__init__(triton_kernel)
        self.weighted = weighted

    def _launch(self, grid, dout, *args, **kw):
        vbe_brpf = kw.pop("cute_vbe_brpf", None)
        vbe_oofr = kw.pop("cute_vbe_oofr", None)
        rest = list(args)
        psw = rest.pop(14) if self.weighted else None
        (weight, _cs, _ss, infos, lin_run, cum, run_ids, tbl_off, dims) = rest[:9]
        (embo, ftm, hsc, momentum, rows_cumsum, num_short) = rest[9:15]
        (vbe_rows, vbe_B, total_D, B, lr, eps, optimizer) = rest[15:22]
        block = kw.get("BLOCK_SIZE", 0)
        ok, G, vec = _short_spec(dims, tbl_off, ftm, num_short, block)
        vbe = bool(kw.get("vbe"))
        if (
            optimizer != _ROWWISE_ADAGRAD
            or not _sr_ok(weight, kw)
            or dout.dtype != torch.float32
            or dout.data_ptr() % 16 != 0
            or weight.data_ptr() % (vec * weight.element_size()) != 0
            or not ok
            or not _dout_aligned(dims, embo, total_D, vbe)
        ):
            return self._fallback(grid, dout, *args, **kw)
        cute_tbe.tbe_backward_short_runs(
            dout,
            weight,
            momentum,
            infos,
            lin_run,
            cum,
            run_ids,
            num_short,
            _meta(tbl_off, dims, embo, ftm, hsc, rows_cumsum),
            total_D,
            kw["info_B_num_bits"],
            kw["info_B_mask"],
            lr,
            eps,
            B=B,
            block_size=block,
            per_sample_weights=psw,
            vbe_B_offsets=vbe_B if vbe else None,
            vbe_row_output_offsets=vbe_rows if vbe else None,
            vbe_brpf=vbe_brpf if vbe else None,
            vbe_oofr=vbe_oofr if vbe else None,
            stochastic_rounding_seed=_sr_seed(kw),
            group_lanes=G,
            vec=vec,
        )


class _LongRun(_Launcher):
    """triton_tbe_backward_long_run_grad_accum_{unweighted,weighted} (fused=False)
    and the CLC triton_tbe_backward_long_run_fused_{unweighted,weighted}
    (fused=True, accumulate + apply): cute_tbe.tbe_long_run reorders and
    accumulates the chunks, Triton's accumulate takes the chunks it leaves (if
    any table has such a D), then the fused entry point applies with
    cute_tbe.tbe_long_run_apply."""

    def __init__(
        self, triton_kernel: Any, fused: bool, accum: Any, weighted: bool = False
    ) -> None:
        super().__init__(triton_kernel, specialized=fused)
        self.fused = fused
        self.accum = accum  # Triton's unfused accumulate, for the left chunks
        self.weighted = weighted

    def _launch(self, grid, *args, **kw):
        num_long_runs_arg = kw.pop("cute_num_long_runs", None)
        vbe_brpf = kw.pop("cute_vbe_brpf", None)
        vbe_oofr = kw.pop("cute_vbe_oofr", None)
        vbe = bool(kw.get("vbe"))
        bits, mask = kw["info_B_num_bits"], kw["info_B_mask"]
        rest = list(args)
        psw = None
        if self.fused:
            if self.weighted:
                psw = rest.pop(9)
            (dout, infos, ss, se, gid, temp, counter, dims, embo, w, _cs, _ws) = rest[
                :12
            ]
            lin_run, cum, orig_ids, tbl_off, ftm, hsc, mom, rcs = rest[12:20]
            max_long_runs, num, vr, vb, total_D, lr, eps, optim = rest[20:28]
            if (
                optim != _ROWWISE_ADAGRAD
                or not _sr_ok(w, kw)
                or not _long_apply_aligned(w, dims, tbl_off, ftm)
            ):
                return self._fallback(grid, *args, **kw)
        else:
            if self.weighted:
                psw = rest.pop(8)
            (dout, infos, ss, se, gid, temp, dims, embo, num, vr, vb, total_D) = rest
        # tbe_long_run shuffles 4-element-aligned dout row offsets >> 2 as uint32
        # (up to 2^34 elements = 68.7 GB fp32).
        if (
            dout.dtype != torch.float32
            or dout.data_ptr() % 16 != 0
            or dout.numel() >= (1 << 34)
            or (psw is not None and psw.dtype != torch.float32)
            or not _long_width_ok(dims)
            or not _dout_aligned(dims, embo, total_D, vbe)
        ):
            return self._fallback(grid, *args, **kw)
        perm, n_rest = cute_tbe.tbe_long_run(
            dout,
            infos,
            ss,
            se,
            gid,
            temp,
            dims,
            embo,
            num,
            total_D,
            bits,
            mask,
            vbe_B_offsets=vb if vbe else None,
            vbe_row_output_offsets=vr if vbe else None,
            vbe_brpf=vbe_brpf if vbe else None,
            vbe_oofr=vbe_oofr if vbe else None,
            per_sample_weights=psw,
        )
        if _has_rest(dims):
            # Chunks CuTe leaves sort last: perm[num - n_rest : num].
            tail = perm[
                (torch.arange(perm.numel(), device=perm.device) + num - n_rest)
                % perm.numel()
            ]
            if self.weighted:
                self.accum[(grid[0],)](
                    dout,
                    infos,
                    ss[tail],
                    se[tail],
                    gid[tail],
                    temp,
                    dims,
                    embo,
                    psw,
                    n_rest,
                    vr,
                    vb,
                    total_D,
                    BLOCK_SIZE=kw["BLOCK_SIZE"],
                    info_B_num_bits=bits,
                    info_B_mask=mask,
                    num_warps=kw.get("num_warps", 1),
                    vbe=vbe,
                )
            else:
                self.accum[(grid[0],)](
                    dout,
                    infos,
                    ss[tail],
                    se[tail],
                    gid[tail],
                    temp,
                    dims,
                    embo,
                    n_rest,
                    vr,
                    vb,
                    total_D,
                    BLOCK_SIZE=kw["BLOCK_SIZE"],
                    info_B_num_bits=bits,
                    info_B_mask=mask,
                    num_warps=kw.get("num_warps", 1),
                    vbe=vbe,
                    ENABLE_TRITON_TBE_OPTIMIZATIONS=kw.get(
                        "ENABLE_TRITON_TBE_OPTIMIZATIONS", True
                    ),
                )
        if self.fused:
            num_long_runs = (
                num_long_runs_arg
                if num_long_runs_arg is not None
                else (counter[:max_long_runs] > 0).sum(dtype=torch.int32).view(1)
            )
            cute_tbe.tbe_long_run_apply(
                w,
                temp,
                lin_run,
                cum,
                infos,
                orig_ids,
                num_long_runs,
                tbl_off,
                dims,
                ftm,
                hsc,
                mom,
                rcs,
                bits,
                lr,
                eps,
                stochastic_rounding_seed=_sr_seed(kw),
            )


class _LongRunApply(_Launcher):
    """triton_tbe_backward_long_run_apply_unweighted (non-fused path)."""

    def _launch(self, grid, *args, **kw):
        # Triton's (w, chunk_starts, split_starts, temp, lin_run, cum, infos,
        # orig_ids, num, tbl_off, dims, ftm, hsc, mom, rcs, lr, eps, optim).
        if (
            args[17] != _ROWWISE_ADAGRAD
            or not _sr_ok(args[0], kw)
            or not _long_apply_aligned(args[0], args[10], args[9], args[11])
        ):
            return self._fallback(grid, *args, **kw)
        bits = kw["info_B_num_bits"]
        cute_tbe.tbe_long_run_apply(
            args[0],
            *args[3:15],
            bits,
            *args[15:17],
            stochastic_rounding_seed=_sr_seed(kw),
        )


_launchers: Dict[Any, _Launcher] = {}


def launcher(triton_kernel: Any) -> Any:
    """The CuTe launcher standing in for triton_kernel (the kernel itself if
    there is none)."""
    if not _launchers:
        accum = ttbe.triton_tbe_backward_long_run_grad_accum_unweighted
        accum_w = ttbe.triton_tbe_backward_long_run_grad_accum_weighted
        for launch in (
            _Forward(ttbe.table_batched_embedding_bag_forward_unweighted_kernel, False),
            _WeightedForward(ttbe.table_batched_embedding_bag_forward_weighted_kernel),
            _ShortRun(ttbe.triton_tbe_backward_short_run_unweighted, weighted=False),
            _ShortRun(ttbe.triton_tbe_backward_short_run_weighted, weighted=True),
            _LongRun(accum, fused=False, accum=accum, weighted=False),
            _LongRun(
                ttbe.triton_tbe_backward_long_run_fused_unweighted, True, accum, False
            ),
            _LongRun(accum_w, fused=False, accum=accum_w, weighted=True),
            _LongRun(
                ttbe.triton_tbe_backward_long_run_fused_weighted, True, accum_w, True
            ),
            _LongRunApply(ttbe.triton_tbe_backward_long_run_apply_unweighted),
        ):
            _launchers[launch.triton] = launch
    return _launchers.get(triton_kernel, triton_kernel)
