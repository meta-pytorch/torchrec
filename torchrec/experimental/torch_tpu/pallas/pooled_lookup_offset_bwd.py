#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc
from torchrec.experimental.torch_tpu.pallas import pooled_lookup_offset


def _rsqrt_sc(a: jax.Array) -> jax.Array:
    """Reciprocal square root on the SparseCore vector subcore.

    The SC vector subcore has no `sqrt`/`rsqrt`/`pow`/`log`
    so Adagrad's 1/sqrt is computed with the classic fast-inverse-sqrt
    bit-trick seed + 3 Newton iterations (~f32 precision).
    Assumes `a >= 0`; `a == 0` returns a large finite value, and callers
    form `sqrt(a) = a * rsqrt(a)` so the 0 case collapses to 0 (no NaN).
    """
    i = jax.lax.bitcast_convert_type(a, jnp.int32)
    i = jnp.int32(0x5F3759DF) - jax.lax.shift_right_logical(i, 1)
    y = jax.lax.bitcast_convert_type(i, jnp.float32)
    half_a = a * jnp.float32(0.5)
    for _ in range(3):
        y = y * (jnp.float32(1.5) - half_a * y * y)
    return y


@functools.partial(jax.jit, static_argnames=["emb_dim", "eps"])
def fused_rowwise_adagrad_update(  # noqa: C901
    indices: jax.Array,
    bag_ids: jax.Array,
    num_valid: jax.Array,
    row_output_offsets: jax.Array | None,
    grad_out: jax.Array,
    emb_tables: jax.Array,
    momentum: jax.Array,
    lr: jax.Array,
    eps: float,
    emb_dim: int,
) -> tuple[jax.Array, jax.Array]:
    """
    Fused rowwise Adagrad update for sparse embedding tables on SparseCore.

    Args:
        indices: [N] the sorted global indices of the table
        bag_ids: [N] which bag the index in `indices` is part of, used to get grad_out
        num_valid: Scalar count of valid (non-padded) entries in `indices` / `bag_ids`
        row_output_offsets: [num_bags] start element offset in grad_out for each input bag.
        grad_out: [M, D] Gradient for each bag
        emb_tables: Full (stacked) embedding table
        momentum: [num_rows] Rowwise Adagrad accumulator
        lr: Learning rate
        eps: Adagrad epsilon
        emb_dim: Dimension D of embedding table

    Algorithm is as follows:
    1) Partition `[0, num_valid)` evenly by index range across all SparseCore subcores
    2) Stream `(indices, bag_ids, grad_out)` in ping-pong chunks and pool gradients per unique row
    3) Flush exclusively-owned interior rows in batches of `NUMB_UNIQUE_ROWS` with async DMA + Adagrad update
    4) Emit at most two boundary partials (first and last row of each subcore's slice) into `(num_subcores * 2, emb_dim)`
    5) Reduce boundary partials and apply in-place Adagrad in a SparseCore epilogue
    """
    # Kernel parameters
    LANE_SIZE = 16
    NUMB_UNIQUE_ROWS = 32  # Gather X number of unique rows per subcore
    IDS_PER_FETCH = 256  # How many embedding rows to fetch from `NUMB_UNIQUE_ROWS`
    TILE = 8
    assert emb_dim % LANE_SIZE == 0
    assert (
        NUMB_UNIQUE_ROWS % LANE_SIZE == 0
    ), "Current kernel assumes NUMB_UNIQUE_ROWS is mult of lane-size"

    lr = jnp.broadcast_to(jnp.asarray(lr, dtype=jnp.float32), (LANE_SIZE,))
    num_valid_tile = jnp.full(
        (LANE_SIZE,), num_valid.astype(jnp.int32), dtype=jnp.int32
    )

    # Typical sparse-core subcore information
    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores
    bound_slots = ((num_subcores * 2 + LANE_SIZE - 1) // LANE_SIZE) * LANE_SIZE

    # Parallelization strategy is to assign an index slice to each sparse-core subcore,
    # then the lanes work over embedding dimensions.
    grid = (num_subcores,)

    indices = jnp.pad(indices, (0, IDS_PER_FETCH), constant_values=-1)
    if row_output_offsets is not None:
        # If VBE, rewrite the bag_ids to use the actual output offsets in rank-major order.
        # TODO: Look into int64 once we go there
        bag_ids = (row_output_offsets[bag_ids] // emb_dim).astype(jnp.int32)
    bag_ids = jnp.pad(bag_ids, (0, IDS_PER_FETCH))

    bound_row_ids_init = jnp.full((bound_slots,), -1, dtype=jnp.int32)
    bound_grads_init = jnp.zeros((bound_slots, emb_dim), dtype=emb_tables.dtype)

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((NUMB_UNIQUE_ROWS,), jnp.int32),  # indices_vmem
            pltpu.VMEM((2, IDS_PER_FETCH), jnp.int32),  # rows_vmem
            pltpu.VMEM((2, IDS_PER_FETCH), jnp.int32),  # bag_ids_vmem
            pltpu.VMEM((LANE_SIZE,), jnp.int32),  # num_valid_vmem
            pltpu.VMEM((2, IDS_PER_FETCH, emb_dim), grad_out.dtype),
            pltpu.VMEM((NUMB_UNIQUE_ROWS,), momentum.dtype),
            pltpu.VMEM((NUMB_UNIQUE_ROWS, emb_dim), emb_tables.dtype),
            pltpu.VMEM((NUMB_UNIQUE_ROWS, emb_dim), emb_tables.dtype),
            pltpu.VMEM((LANE_SIZE,), lr.dtype),
            pltpu.VMEM((LANE_SIZE,), jnp.int32),  # b_ids_vmem (uses slots 0..1)
            pltpu.VMEM((TILE, emb_dim), emb_tables.dtype),  # b_grads_vmem (slots 0..1)
            pltpu.SemaphoreType.DMA((2,)),  # grad_sem
            pltpu.SemaphoreType.DMA(()),  # mom_sem
            pltpu.SemaphoreType.DMA(()),  # emb_sem
        ],
        name="rowwise_adagrad_sc_bwd",
        mesh=mesh,
    )
    def kernel(
        indices_hbm,
        bag_ids_hbm,
        num_valid_hbm,
        grad_out_hbm,
        momentum_hbm,
        emb_tables_hbm,
        lr_hbm,
        bound_row_ids_hbm,
        bound_grads_hbm,
        indices_vmem,
        rows_vmem,
        bag_ids_vmem,
        num_valid_vmem,
        grad_out_vmem,
        momentum_vmem,
        emb_tables_vmem,
        grad_buffer_vmem,
        lr_vmem,
        b_ids_vmem,
        b_grads_vmem,
        grad_sem,
        mom_sem,
        emb_sem,
    ):
        # Copy these outside of tiles
        pltpu.sync_copy(lr_hbm, lr_vmem)
        pltpu.sync_copy(num_valid_hbm, num_valid_vmem)

        # for loop over subcores
        @functools.partial(
            pltpu.emit_pipeline,
            grid=grid,
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.PARALLEL,),
        )
        def _inner():
            core_id = pl.program_id(0)
            lanes = jnp.arange(LANE_SIZE, dtype=jnp.int32)
            zeros_lane = jnp.zeros((LANE_SIZE,), dtype=grad_buffer_vmem.dtype)

            def _load_s(ref, idx):
                return plsc.load_gather(
                    ref, (jnp.full((LANE_SIZE,), idx, dtype=jnp.int32),)
                )[0]

            def _store_s(ref, idx, val):
                chunk_base = (idx // LANE_SIZE) * LANE_SIZE
                lane_off = idx - chunk_base
                sl = pl.ds(chunk_base, LANE_SIZE)
                ref[sl] = jnp.where(lanes == lane_off, val, ref[sl])

            n_val = num_valid_vmem[...][0]
            slice_len = (n_val + num_subcores - 1) // num_subcores
            sub_start = jnp.minimum(n_val, core_id * slice_len)
            sub_end = jnp.minimum(n_val, (core_id + 1) * slice_len)

            lr_val = lr_vmem[...]
            inv_emb_dim = jnp.float32(1.0 / emb_dim)

            def _flush_batch(valid_runs):
                for base_u in range(0, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    i_slice = pl.ds(base_u, LANE_SIZE)
                    indices_vmem[i_slice] = jnp.where(
                        (base_u + lanes) < valid_runs, indices_vmem[i_slice], -1
                    )
                    momentum_vmem[i_slice] = jnp.zeros(
                        (LANE_SIZE,), dtype=momentum_vmem.dtype
                    )

                # Pull embeddings and momentums
                valid_id = plsc.Indices(indices_vmem, ignored_value=-1)
                # Start async momentum and embedding reads before mean_sq_grad VPU compute.
                mom_read = pltpu.make_async_copy(
                    momentum_hbm.at[valid_id], momentum_vmem, mom_sem
                )
                emb_read = pltpu.make_async_copy(
                    emb_tables_hbm.at[valid_id], emb_tables_vmem, emb_sem
                )
                mom_read.start()
                emb_read.start()

                # Do the Adagrad update
                # Calculate mean sq gradient
                msq_vecs = []
                for i in range(0, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    # Pack the mean sq gradient into the LANE size
                    mean_sq_grad = jnp.zeros((LANE_SIZE,), dtype=jnp.float32)
                    for lane in range(LANE_SIZE):
                        u = i + lane
                        mean_sq = jnp.float32(0.0)
                        for col_id in range(0, emb_dim, LANE_SIZE):
                            g = grad_buffer_vmem[u, pl.ds(col_id, LANE_SIZE)]
                            mean_sq += jnp.sum(g * g)
                        mean_sq *= inv_emb_dim
                        mean_sq_grad = jnp.where(lanes == lane, mean_sq, mean_sq_grad)
                    msq_vecs.append(mean_sq_grad)

                mom_read.wait()
                emb_read.wait()

                for vec_idx, i in enumerate(range(0, NUMB_UNIQUE_ROWS, LANE_SIZE)):
                    i_slice = pl.ds(i, LANE_SIZE)

                    # Vectorized momentum update + step across all 16 rows at once
                    new_m = momentum_vmem[i_slice] + msq_vecs[vec_idx]
                    sqrt_m = new_m * _rsqrt_sc(new_m)
                    step_vec = lr_val / (sqrt_m + jnp.float32(eps))
                    momentum_vmem[i_slice] = new_m

                    # Update each valid embedding row
                    for lane in range(LANE_SIZE):
                        u = i + lane

                        @pl.when(u < valid_runs)
                        def _update_row(u=u, lane=lane, step_vec=step_vec):
                            step_u = jnp.full(
                                (LANE_SIZE,), step_vec[lane], dtype=jnp.float32
                            )
                            for col_id in range(0, emb_dim, LANE_SIZE):
                                cols = pl.ds(col_id, LANE_SIZE)
                                emb_tables_vmem[u, cols] -= (
                                    step_u * grad_buffer_vmem[u, cols]
                                )

                # Write all NUMB_UNIQUE_ROWS back to HBM (masked tail lanes are -1 in valid_id)
                emb_write = pltpu.make_async_copy(
                    emb_tables_vmem, emb_tables_hbm.at[valid_id], emb_sem
                )
                mom_write = pltpu.make_async_copy(
                    momentum_vmem, momentum_hbm.at[valid_id], mom_sem
                )
                emb_write.start()
                mom_write.start()
                emb_write.wait()
                mom_write.wait()

            aligned_start = pl.multiple_of((sub_start // TILE) * TILE, TILE)
            num_id_chunks = jnp.where(
                sub_start < sub_end,
                (sub_end - aligned_start + IDS_PER_FETCH - 1) // IDS_PER_FETCH,
                0,
            )

            def _start_grad_fetch(i_fetch, slot):
                chunk_start_tile = pl.multiple_of(
                    aligned_start + i_fetch * IDS_PER_FETCH, TILE
                )
                pltpu.sync_copy(
                    indices_hbm.at[pl.ds(chunk_start_tile, IDS_PER_FETCH)],
                    rows_vmem.at[slot],
                )
                pltpu.sync_copy(
                    bag_ids_hbm.at[pl.ds(chunk_start_tile, IDS_PER_FETCH)],
                    bag_ids_vmem.at[slot],
                )
                for i in range(0, IDS_PER_FETCH, LANE_SIZE):
                    id_slice = pl.ds(i, LANE_SIZE)
                    positions = chunk_start_tile + i + lanes
                    valid = (positions >= sub_start) & (positions < sub_end)
                    bag_ids_vmem[slot, id_slice] = jnp.where(
                        valid, bag_ids_vmem[slot, id_slice], -1
                    )
                pltpu.make_async_copy(
                    grad_out_hbm.at[
                        plsc.Indices(bag_ids_vmem.at[slot], ignored_value=-1)
                    ],
                    grad_out_vmem.at[slot],
                    grad_sem.at[slot],
                ).start()

            def _wait_grad_fetch(slot):
                pltpu.make_async_copy(
                    grad_out_hbm.at[
                        plsc.Indices(bag_ids_vmem.at[slot], ignored_value=-1)
                    ],
                    grad_out_vmem.at[slot],
                    grad_sem.at[slot],
                ).wait()

            # Initialize boundary slots: slot 0 holds left-boundary partial, slot 1 right-boundary.
            b_ids_vmem[pl.ds(0, LANE_SIZE)] = jnp.full(
                (LANE_SIZE,), -1, dtype=jnp.int32
            )
            for col_id in range(0, emb_dim, LANE_SIZE):
                b_grads_vmem[0, pl.ds(col_id, LANE_SIZE)] = zeros_lane
                b_grads_vmem[1, pl.ds(col_id, LANE_SIZE)] = zeros_lane

            @pl.loop(
                0,
                num_id_chunks,
                init_carry=(jnp.int32(0), jnp.int32(-1), jnp.bool_(False)),
            )
            def _process_shared_id_fetches(i_fetch, carry):
                @pl.when(i_fetch == 0)
                def _prefetch_first():
                    _start_grad_fetch(0, 0)

                slot = i_fetch % 2
                next_slot = (i_fetch + 1) % 2

                @pl.when(i_fetch + 1 < num_id_chunks)
                def _prefetch_next():
                    _start_grad_fetch(i_fetch + 1, next_slot)

                _wait_grad_fetch(slot)

                chunk_start_tile = pl.multiple_of(
                    aligned_start + i_fetch * IDS_PER_FETCH, TILE
                )
                lo = jnp.maximum(sub_start, chunk_start_tile) - chunk_start_tile
                hi = (
                    jnp.minimum(sub_end, chunk_start_tile + IDS_PER_FETCH)
                    - chunk_start_tile
                )

                r_first = _load_s(rows_vmem.at[slot], lo)
                r_last = _load_s(rows_vmem.at[slot], hi - 1)
                same_row = r_first == r_last

                # Fast path when all IDs in [lo, hi) share one sorted row (hot Zipf runs).
                b_cnt, c_row, saved_left = carry
                is_new_fast = same_row & (r_first != c_row)
                leaving_left_fast = is_new_fast & (~saved_left) & (c_row != -1)

                @pl.when(leaving_left_fast)
                def _save_left_fast():
                    _store_s(b_ids_vmem, jnp.int32(0), c_row)
                    for col_id in range(0, emb_dim, LANE_SIZE):
                        cols = pl.ds(col_id, LANE_SIZE)
                        b_grads_vmem[0, cols] = grad_buffer_vmem[0, cols]

                b_cnt_f = jnp.where(leaving_left_fast, jnp.int32(0), b_cnt)
                saved_left_f = saved_left | leaving_left_fast
                need_flush_f = (
                    is_new_fast & saved_left_f & (b_cnt_f == NUMB_UNIQUE_ROWS)
                )

                @pl.when(need_flush_f)
                def _flush_full_fast():
                    _flush_batch(jnp.int32(NUMB_UNIQUE_ROWS))

                b_cnt_f = jnp.where(need_flush_f, jnp.int32(0), b_cnt_f)

                @pl.when(is_new_fast)
                def _init_new_fast():
                    _store_s(indices_vmem, b_cnt_f, r_first)
                    for col_id in range(0, emb_dim, LANE_SIZE):
                        grad_buffer_vmem[b_cnt_f, pl.ds(col_id, LANE_SIZE)] = zeros_lane

                slot_u_f = jnp.where(is_new_fast, b_cnt_f, b_cnt_f - 1)

                @pl.when(same_row)
                def _acc_same_row():
                    @pl.loop(lo, hi)
                    def _sum_pos(local_pos):
                        for col_id in range(0, emb_dim, LANE_SIZE):
                            cols = pl.ds(col_id, LANE_SIZE)
                            grad_buffer_vmem[slot_u_f, cols] += grad_out_vmem[
                                slot, local_pos, cols
                            ].astype(grad_buffer_vmem.dtype)

                fast_carry = (
                    jnp.where(is_new_fast, b_cnt_f + 1, b_cnt_f),
                    jnp.where(is_new_fast, r_first, c_row),
                    saved_left_f,
                )

                # General path when the fetched chunk spans one or more row transitions.
                slow_lo = jnp.where(same_row, hi, lo)

                @pl.loop(slow_lo, hi, init_carry=fast_carry)
                def _walk_ids(local_pos, st):
                    bc, cr, sl_done = st
                    r = _load_s(rows_vmem.at[slot], local_pos)
                    is_new = r != cr
                    leaving_left = is_new & (~sl_done) & (cr != -1)

                    @pl.when(leaving_left)
                    def _save_left():
                        _store_s(b_ids_vmem, jnp.int32(0), cr)
                        for col_id in range(0, emb_dim, LANE_SIZE):
                            cols = pl.ds(col_id, LANE_SIZE)
                            b_grads_vmem[0, cols] = grad_buffer_vmem[0, cols]

                    bc = jnp.where(leaving_left, jnp.int32(0), bc)
                    sl_done = sl_done | leaving_left
                    need_flush = is_new & sl_done & (bc == NUMB_UNIQUE_ROWS)

                    @pl.when(need_flush)
                    def _flush_full():
                        _flush_batch(jnp.int32(NUMB_UNIQUE_ROWS))

                    bc = jnp.where(need_flush, jnp.int32(0), bc)

                    @pl.when(is_new)
                    def _init_new_slot():
                        _store_s(indices_vmem, bc, r)
                        for col_id in range(0, emb_dim, LANE_SIZE):
                            grad_buffer_vmem[bc, pl.ds(col_id, LANE_SIZE)] = zeros_lane

                    slot_u = jnp.where(is_new, bc, bc - 1)
                    bc = jnp.where(is_new, bc + 1, bc)
                    cr = jnp.where(is_new, r, cr)

                    for col_id in range(0, emb_dim, LANE_SIZE):
                        cols = pl.ds(col_id, LANE_SIZE)
                        grad_buffer_vmem[slot_u, cols] += grad_out_vmem[
                            slot, local_pos, cols
                        ].astype(grad_buffer_vmem.dtype)

                    return (bc, cr, sl_done)

                return _walk_ids

            final_cnt, final_row, saved_left = _process_shared_id_fetches

            @pl.when(final_cnt > 0)
            def _finish_slice():
                last_u = final_cnt - 1
                _store_s(b_ids_vmem, jnp.int32(1), final_row)
                for col_id in range(0, emb_dim, LANE_SIZE):
                    cols = pl.ds(col_id, LANE_SIZE)
                    b_grads_vmem[1, cols] = grad_buffer_vmem[last_u, cols]

                interior_cnt = jnp.where(saved_left, last_u, jnp.int32(0))

                @pl.when(interior_cnt > 0)
                def _flush_interior():
                    _flush_batch(interior_cnt)

                out_idx = jnp.full((LANE_SIZE,), -1, dtype=jnp.int32)
                out_idx = jnp.where(lanes == 0, core_id * 2, out_idx)
                out_idx = jnp.where(lanes == 1, core_id * 2 + 1, out_idx)
                indices_vmem[pl.ds(0, LANE_SIZE)] = out_idx
                for base_u in range(LANE_SIZE, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    indices_vmem[pl.ds(base_u, LANE_SIZE)] = jnp.full(
                        (LANE_SIZE,), -1, dtype=jnp.int32
                    )
                pltpu.sync_copy(
                    b_ids_vmem,
                    bound_row_ids_hbm.at[
                        plsc.Indices(
                            indices_vmem.at[pl.ds(0, LANE_SIZE)], ignored_value=-1
                        )
                    ],
                )
                for col_id in range(0, emb_dim, LANE_SIZE):
                    cols = pl.ds(col_id, LANE_SIZE)
                    emb_tables_vmem[0, cols] = b_grads_vmem[0, cols]
                    emb_tables_vmem[1, cols] = b_grads_vmem[1, cols]
                pltpu.sync_copy(
                    emb_tables_vmem,
                    bound_grads_hbm.at[plsc.Indices(indices_vmem, ignored_value=-1)],
                )

        _inner()

    weights_ref = jax.new_ref(emb_tables)
    momentum_ref = jax.new_ref(momentum)
    b_ids_ref = jax.new_ref(bound_row_ids_init)
    b_grads_ref = jax.new_ref(bound_grads_init)
    kernel(
        indices,
        bag_ids,
        num_valid_tile,
        grad_out,
        momentum_ref,
        weights_ref,
        lr,
        b_ids_ref,
        b_grads_ref,
    )
    # Reduce at most 2 * num_subcores boundary partials and apply Rowwise Adagrad
    # completely in-place on SparseCore (zero TensorCore ops between the two SC kernels,
    # preserving full TC/SC overlap with dense backward/optimizer).
    ep_mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=1,
        num_subcores=1,  # pyrefly: ignore [unexpected-keyword]
    )

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((bound_slots,), jnp.int32),  # raw_ids_vmem
            pltpu.VMEM((bound_slots, emb_dim), emb_tables.dtype),  # raw_grads_vmem
            pltpu.VMEM((bound_slots,), jnp.int32),  # uniq_ids_vmem
            pltpu.VMEM((bound_slots, emb_dim), emb_tables.dtype),  # uniq_grads_vmem
            pltpu.VMEM((LANE_SIZE,), momentum.dtype),  # ep_mom_vmem
            pltpu.VMEM((LANE_SIZE, emb_dim), emb_tables.dtype),  # ep_emb_vmem
            pltpu.VMEM((LANE_SIZE,), lr.dtype),  # ep_lr_vmem
        ],
        name="rowwise_adagrad_sc_bwd_epilogue",
        mesh=ep_mesh,
    )
    def epilogue_kernel(
        raw_ids_hbm,
        raw_grads_hbm,
        momentum_hbm,
        emb_tables_hbm,
        lr_hbm,
        raw_ids_vmem,
        raw_grads_vmem,
        uniq_ids_vmem,
        uniq_grads_vmem,
        ep_mom_vmem,
        ep_emb_vmem,
        ep_lr_vmem,
    ):
        lanes = jnp.arange(LANE_SIZE, dtype=jnp.int32)
        pltpu.sync_copy(lr_hbm, ep_lr_vmem)
        pltpu.sync_copy(raw_ids_hbm, raw_ids_vmem)
        pltpu.sync_copy(raw_grads_hbm, raw_grads_vmem)

        def _load_e(ref, idx):
            return plsc.load_gather(
                ref, (jnp.full((LANE_SIZE,), idx, dtype=jnp.int32),)
            )[0]

        def _store_e(ref, idx, val):
            chunk_base = (idx // LANE_SIZE) * LANE_SIZE
            lane_off = idx - chunk_base
            sl = pl.ds(chunk_base, LANE_SIZE)
            ref[sl] = jnp.where(lanes == lane_off, val, ref[sl])

        for base_b in range(0, bound_slots, LANE_SIZE):
            uniq_ids_vmem[pl.ds(base_b, LANE_SIZE)] = jnp.full(
                (LANE_SIZE,), -1, dtype=jnp.int32
            )

        # Boundary IDs are monotonically non-decreasing across subcores (ignoring -1s),
        # so equal boundary row IDs are adjacent and merge in one linear pass.
        @pl.loop(0, bound_slots, init_carry=(jnp.int32(0), jnp.int32(-1)))
        def _merge_boundaries(i, st):
            u_cnt, cur_r = st
            r = _load_e(raw_ids_vmem, i)
            valid_r = r >= 0
            same_r = valid_r & (r == cur_r)
            new_r = valid_r & (r != cur_r)

            @pl.when(same_r)
            def _add_dup():
                prev_u = u_cnt - 1
                for col_id in range(0, emb_dim, LANE_SIZE):
                    cols = pl.ds(col_id, LANE_SIZE)
                    uniq_grads_vmem[prev_u, cols] += raw_grads_vmem[i, cols]

            @pl.when(new_r)
            def _add_new():
                _store_e(uniq_ids_vmem, u_cnt, r)
                for col_id in range(0, emb_dim, LANE_SIZE):
                    cols = pl.ds(col_id, LANE_SIZE)
                    uniq_grads_vmem[u_cnt, cols] = raw_grads_vmem[i, cols]

            next_cnt = jnp.where(new_r, u_cnt + 1, u_cnt)
            next_r = jnp.where(new_r, r, cur_r)
            return (next_cnt, next_r)

        ep_lr = ep_lr_vmem[...]
        inv_emb_dim = jnp.float32(1.0 / emb_dim)
        for base_b in range(0, bound_slots, LANE_SIZE):
            id_slice = uniq_ids_vmem.at[pl.ds(base_b, LANE_SIZE)]
            ep_mom_vmem[pl.ds(0, LANE_SIZE)] = jnp.zeros(
                (LANE_SIZE,), dtype=ep_mom_vmem.dtype
            )
            vid = plsc.Indices(id_slice, ignored_value=-1)
            pltpu.sync_copy(momentum_hbm.at[vid], ep_mom_vmem)
            pltpu.sync_copy(emb_tables_hbm.at[vid], ep_emb_vmem)

            mean_sq_grad = jnp.zeros((LANE_SIZE,), dtype=jnp.float32)
            for lane in range(LANE_SIZE):
                u = base_b + lane
                mean_sq = jnp.float32(0.0)
                for col_id in range(0, emb_dim, LANE_SIZE):
                    g = uniq_grads_vmem[u, pl.ds(col_id, LANE_SIZE)]
                    mean_sq += jnp.sum(g * g)
                mean_sq *= inv_emb_dim
                mean_sq_grad = jnp.where(lanes == lane, mean_sq, mean_sq_grad)

            new_m = ep_mom_vmem[...] + mean_sq_grad
            sqrt_m = new_m * _rsqrt_sc(new_m)
            step_vec = ep_lr / (sqrt_m + jnp.float32(eps))
            ep_mom_vmem[...] = new_m
            for lane in range(LANE_SIZE):
                u = base_b + lane
                step_u = jnp.full((LANE_SIZE,), step_vec[lane], dtype=jnp.float32)
                for col_id in range(0, emb_dim, LANE_SIZE):
                    cols = pl.ds(col_id, LANE_SIZE)
                    ep_emb_vmem[lane, cols] -= step_u * uniq_grads_vmem[u, cols]
            pltpu.sync_copy(ep_emb_vmem, emb_tables_hbm.at[vid])
            pltpu.sync_copy(ep_mom_vmem, momentum_hbm.at[vid])

    epilogue_kernel(
        b_ids_ref,
        b_grads_ref,
        momentum_ref,
        weights_ref,
        lr,
    )
    return weights_ref[...], momentum_ref[...]


@functools.partial(jax.jit, static_argnames=["eps", "emb_dim"])
def embedding_pooled_batched_lookup_fused_adagrad_bwd_jax(
    grad_out: jax.Array,
    indices: jax.Array,
    offsets: jax.Array,
    row_offsets: jax.Array,
    emb_tables: jax.Array,
    momentum: jax.Array,
    lr: jax.Array,
    eps: float,
    emb_dim: int,
    row_output_offsets: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    num_rows = emb_tables.size // emb_dim
    bag_grad_rows = None
    # VBE bags must map from input order to gradient-output order.
    if (
        row_output_offsets is not None
        and offsets.dtype == row_offsets.dtype == jnp.int32
    ):
        # TODO: optimize VBE preprocessing for int64 metadata.
        bag_grad_rows = (row_output_offsets // emb_dim).astype(jnp.int32)
        # Preprocessing will return gradient-row IDs, skip the later remapping.
        row_output_offsets = None

    rows, bags, valid = (
        pooled_lookup_offset.embedding_pooled_batched_lookup_gradient_map_jax(
            indices, offsets, row_offsets
        )
        if bag_grad_rows is None
        else pooled_lookup_offset._gradient_map(
            indices, offsets, row_offsets, bag_grad_rows
        )
    )
    # Unstable sort drops XLA's third iota tie-breaker array; fused rowwise Adagrad
    # sums gradients within each row run so bag order within a run is immaterial.
    sorted_rows, bag_ids = jax.lax.sort_key_val(
        jnp.where(valid, rows, num_rows),
        bags,
        dimension=0,
        is_stable=False,
    )
    num_valid = offsets[-1].astype(jnp.int32)
    # Reshaping is required since XLA compiler converts the layouts of the
    # 2-D tables from row-major to col-major before passing it to the kernel
    # Thus decided to keep emb_tables one-dimensional and do a reshape to 2-D
    # right before the kernel.
    new_tables, new_momentum = fused_rowwise_adagrad_update(
        sorted_rows,
        bag_ids,
        num_valid,
        row_output_offsets,
        grad_out,
        emb_tables.reshape((-1, emb_dim)),
        momentum,
        lr,
        eps,
        emb_dim,
    )
    return new_tables.reshape(emb_tables.shape), new_momentum
