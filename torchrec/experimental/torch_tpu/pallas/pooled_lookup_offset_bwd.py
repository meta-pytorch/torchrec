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
    run_offsets: jax.Array,
    row_output_offsets: jax.Array | None,
    num_runs: jax.Array,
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
        grad_out: [M, D] Gradient for each bag
        indices: [N] the sorted global indices of the table
        bag_index: [N] which bag the index in `indices` is part of, used to get grad_out
        run_offsets: Offset of each unique index, used to find which table it's part of.
        row_output_offsets: [num_bags] start element offset in grad_out for each input bag.
        emb_tables: Full (stacked) embedding table
        emb_dim: Dimension D of embedding table

    Algorithm is as follows:
    1) Obtain a mapping from unique indices to which bag it is part of
    2) For each subcore, assign batches of unique row indices to it
    3) Gather the gradients for those chunks of unique row indices
    4) Pool the gradients for that chunk
    5) Do the rowwise adagrad update for that chunk

    TODO: Convert most of these sync copies with async copies to overlap with compute
    TODO: Add double buffering/ping-pong algo, and also zero out temp buffers, e.g. could do batches
          or embedding tables
    TODO: Don't assign unique rows to each subcore but rather assign indices, this prevents
          recompilation without any empty tails, saved around 100MB within the kernel, and drops
          expensive nonzero operation.
    """
    # Kernel parameters
    LANE_SIZE = 16
    NUMB_UNIQUE_ROWS = 32  # Gather X number of unique rows per subcore
    IDS_PER_FETCH = 256  # How many embedding rows to fetch from `NUMB_UNIQUE_ROWS`
    TILE = 8
    RUN_OFFSETS_CHUNK_SIZE = NUMB_UNIQUE_ROWS + LANE_SIZE
    assert emb_dim % LANE_SIZE == 0
    assert (
        NUMB_UNIQUE_ROWS % LANE_SIZE == 0
    ), "Current kernel assumes NUMB_UNIQUE_ROWS is mult of lane-size"

    lr = jnp.broadcast_to(jnp.asarray(lr, dtype=jnp.float32), (LANE_SIZE,))

    # Typical sparse-core subcore information
    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores

    # Parallelization strategy is to assign each unique index to a sparse-core
    # Then the lanes work over embedding dimensions.
    grid = (num_subcores,)

    # Pad the variables, the idea [0, uniq_rows) is split into chunks of `NUMB_UNIQUE_ROWS`,
    # each contigious slice is assigned to a subcore, and these contigious chunks are distributed
    # across subcores.
    run_offsets = jnp.pad(
        run_offsets,
        (
            0,
            RUN_OFFSETS_CHUNK_SIZE,
        ),
        mode="edge",
    )
    # num_runs is the actual amount of uniq rows?
    num_runs_tile = jnp.full((LANE_SIZE,), num_runs, dtype=run_offsets.dtype)
    indices = jnp.pad(indices, (0, LANE_SIZE))
    if row_output_offsets is not None:
        # If VBE, rewrite the bag_ids to use the actual output offsets in rank-major order.
        # TODO: Look into int64 once we go there
        bag_ids = (row_output_offsets[bag_ids] // emb_dim).astype(jnp.int32)
    bag_ids = jnp.pad(bag_ids, (0, IDS_PER_FETCH))

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=(),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((NUMB_UNIQUE_ROWS,), jnp.int32),  # indices_vmem
            pltpu.VMEM((IDS_PER_FETCH,), jnp.int32),  # bag_ids_vmem
            pltpu.VMEM((RUN_OFFSETS_CHUNK_SIZE,), jnp.int32),  # run_offsets_vmem
            pltpu.VMEM((LANE_SIZE,), jnp.int32),  # num_runs_vmem
            pltpu.VMEM((IDS_PER_FETCH, emb_dim), grad_out.dtype),
            pltpu.VMEM((NUMB_UNIQUE_ROWS,), momentum.dtype),
            pltpu.VMEM((NUMB_UNIQUE_ROWS, emb_dim), emb_tables.dtype),
            pltpu.VMEM(
                (
                    NUMB_UNIQUE_ROWS,
                    emb_dim,
                ),
                emb_tables.dtype,
            ),
            pltpu.VMEM((LANE_SIZE,), lr.dtype),
        ],
        name="rowwise_adagrad_sc_bwd",
        mesh=mesh,
    )
    def kernel(
        indices_hbm,
        bag_ids_hbm,
        run_offsets_hbm,
        num_uniq_rows_hbm,
        grad_out_hbm,
        momentum_hbm,
        emb_tables_hbm,
        lr_hbm,
        indices_vmem,
        bag_ids_vmem,
        run_offsets_vmem,
        num_uniq_rows_vmem,
        grad_out_vmem,
        momentum_vmem,
        emb_tables_vmem,
        grad_buffer_vmem,
        lr_vmem,
    ):
        # Copy these outside of tiles
        pltpu.sync_copy(lr_hbm, lr_vmem)
        pltpu.sync_copy(num_uniq_rows_hbm, num_uniq_rows_vmem)

        # for loop over subcores
        @functools.partial(
            pltpu.emit_pipeline,
            grid=grid,
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.PARALLEL,),
        )
        def _inner():
            # Each subcore gets chunks of `NUMB_UNIQUE_ROWS`, and each subcore
            # gets X number of chunks
            core_id = pl.program_id(0)
            num_uniq_rows = num_uniq_rows_vmem[...][0]
            total_chunks = (num_uniq_rows + NUMB_UNIQUE_ROWS - 1) // NUMB_UNIQUE_ROWS
            subcore_num_chunks = jnp.maximum(
                0, (total_chunks - core_id + num_subcores - 1) // num_subcores
            )

            # Loop over each chunk to process in this subcore
            @pl.loop(0, subcore_num_chunks)
            def _process_chunk(chunk_id):
                # Get the starting unique index of this chunk
                starting_id = (chunk_id * num_subcores + core_id) * NUMB_UNIQUE_ROWS
                valid_runs = jnp.minimum(NUMB_UNIQUE_ROWS, num_uniq_rows - starting_id)

                # Grab `NUMB_UNIQUE_ROWS` unique rows
                starting_id_tile = pl.multiple_of(starting_id, TILE)
                pltpu.sync_copy(
                    run_offsets_hbm.at[pl.ds(starting_id_tile, RUN_OFFSETS_CHUNK_SIZE)],
                    run_offsets_vmem,
                )

                # Get the start and end of this chunk of unique rows
                chunk_start = plsc.load_gather(
                    run_offsets_vmem,
                    (jnp.zeros((LANE_SIZE,), dtype=jnp.int32),),
                )[0]
                chunk_end = plsc.load_gather(
                    run_offsets_vmem,
                    (jnp.full((LANE_SIZE,), valid_runs, dtype=jnp.int32),),
                )[0]

                # Gather unique row IDS for this chunk
                lanes = jnp.arange(LANE_SIZE, dtype=indices_vmem.dtype)
                # We can use run_offsets_vmem to get the starting indices of each unique rows
                # indices_vmem holds the condensed embedding row IDS, one table row ID per uinque row
                # used inside emb_tables_hbm and momentum_hbm
                pltpu.sync_copy(
                    indices_hbm.at[
                        plsc.Indices(run_offsets_vmem.at[pl.ds(0, NUMB_UNIQUE_ROWS)])
                    ],
                    indices_vmem,
                )
                for base_u in range(0, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    i_slice = pl.ds(base_u, LANE_SIZE)
                    indices_vmem[i_slice] = jnp.where(
                        (base_u + lanes) < valid_runs, indices_vmem[i_slice], -1
                    )

                # Pull embeddings and momentums
                for i in range(0, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    momentum_vmem[pl.ds(i, LANE_SIZE)] = jnp.zeros(
                        (LANE_SIZE,), dtype=momentum_vmem.dtype
                    )
                valid_id = plsc.Indices(indices_vmem, ignored_value=-1)
                pltpu.sync_copy(momentum_hbm.at[valid_id], momentum_vmem)
                pltpu.sync_copy(emb_tables_hbm.at[valid_id], emb_tables_vmem)

                # Zero out the gradient buffers/accumulator
                zeros_lane = jnp.zeros((LANE_SIZE,), dtype=grad_buffer_vmem.dtype)

                @pl.loop(0, NUMB_UNIQUE_ROWS)
                def zero_grad(u):
                    for col_id in range(0, emb_dim, LANE_SIZE):
                        grad_buffer_vmem[u, pl.ds(col_id, LANE_SIZE)] = zeros_lane

                # Using start/end variables to get the `IDS_PER_FETCH`` of ids
                aligned_start = pl.multiple_of((chunk_start // TILE) * TILE, TILE)
                num_id_chunks = jnp.where(
                    chunk_start == chunk_end,
                    0,
                    (chunk_end - aligned_start + IDS_PER_FETCH - 1) // IDS_PER_FETCH,
                )

                @pl.loop(0, num_id_chunks)
                def _process_shared_id_fetches(i_fetch):
                    # Basically grab `IDS_PER_FETCH` ids/gradients at a time
                    start_index = aligned_start + i_fetch * IDS_PER_FETCH
                    chunk_start_tile = pl.multiple_of(start_index, TILE)
                    fetch_end = chunk_start_tile + IDS_PER_FETCH
                    pltpu.sync_copy(
                        bag_ids_hbm.at[pl.ds(chunk_start_tile, IDS_PER_FETCH)],
                        bag_ids_vmem,
                    )

                    # Only grab valid IDS since can we align to nearest TILE
                    for i in range(0, IDS_PER_FETCH, LANE_SIZE):
                        id_slice = pl.ds(i, LANE_SIZE)
                        positions = chunk_start_tile + i + lanes
                        valid = (positions >= chunk_start) & (positions < chunk_end)
                        bag_ids_vmem[id_slice] = jnp.where(
                            valid, bag_ids_vmem[id_slice], -1
                        )

                    # Pull all gradients using bag_ids now
                    pltpu.sync_copy(
                        grad_out_hbm.at[plsc.Indices(bag_ids_vmem, ignored_value=-1)],
                        grad_out_vmem,
                    )

                    # Accumulate all overlapping gradients of the unique rows
                    # Since every window only holds IDS_PER_FETCH at a time, a given unique row is either
                    # 1) Completely before/after this window
                    # 2) completely inside this window
                    # 3) Split across the edge
                    @pl.loop(0, NUMB_UNIQUE_ROWS)
                    def _process_single_bag_id(id_unique_row):
                        @pl.when(id_unique_row < valid_runs)
                        def _is_valid_row():
                            # Grab the start/end of the indices of the gradients that need to be summed
                            u_start = plsc.load_gather(
                                run_offsets_vmem,
                                (
                                    jnp.full(
                                        (LANE_SIZE,), id_unique_row, dtype=jnp.int32
                                    ),
                                ),
                            )[0]
                            u_end = plsc.load_gather(
                                run_offsets_vmem,
                                (
                                    jnp.full(
                                        (LANE_SIZE,), id_unique_row + 1, dtype=jnp.int32
                                    ),
                                ),
                            )[0]
                            lo = jnp.maximum(u_start, chunk_start_tile)
                            hi = jnp.minimum(u_end, fetch_end)

                            @pl.when(lo < hi)
                            def _acc_range():
                                @pl.loop(lo - chunk_start_tile, hi - chunk_start_tile)
                                def _acc_pos(local_pos):
                                    for col_id in range(0, emb_dim, LANE_SIZE):
                                        cols = pl.ds(col_id, LANE_SIZE)
                                        grad_buffer_vmem[
                                            id_unique_row, cols
                                        ] += grad_out_vmem[local_pos, cols].astype(
                                            grad_buffer_vmem.dtype
                                        )

                # Do the Adagrad update
                # Calculate mean sq gradient
                lr_val = lr_vmem[...]
                inv_emb_dim = jnp.float32(1.0 / emb_dim)

                for i in range(0, NUMB_UNIQUE_ROWS, LANE_SIZE):
                    i_slice = pl.ds(i, LANE_SIZE)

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

                    # Vectorized momentum update + step across all 16 rows at once
                    new_m = momentum_vmem[i_slice] + mean_sq_grad
                    sqrt_m = new_m * _rsqrt_sc(new_m)
                    step_vec = lr_val / (sqrt_m + jnp.float32(eps))
                    momentum_vmem[i_slice] = new_m

                    # Update each valid embedding row
                    for lane in range(LANE_SIZE):
                        u = i + lane

                        @pl.when(u < valid_runs)
                        def _update_row(u=u, lane=lane):
                            step_u = jnp.full(
                                (LANE_SIZE,), step_vec[lane], dtype=jnp.float32
                            )
                            for col_id in range(0, emb_dim, LANE_SIZE):
                                cols = pl.ds(col_id, LANE_SIZE)
                                emb_tables_vmem[u, cols] -= (
                                    step_u * grad_buffer_vmem[u, cols]
                                )

                # Write all NUMB_UNIQUE_ROWS back to HBM (masked tail lanes are -1 in valid_id)
                pltpu.sync_copy(emb_tables_vmem, emb_tables_hbm.at[valid_id])
                pltpu.sync_copy(momentum_vmem, momentum_hbm.at[valid_id])

        _inner()

    weights_ref = jax.new_ref(emb_tables)
    momentum_ref = jax.new_ref(momentum)
    kernel(
        indices,
        bag_ids,
        run_offsets,
        num_runs_tile,
        grad_out,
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

    sorted_rows, bag_ids, run_offsets, num_runs = (
        pooled_lookup_offset.embedding_pooled_batched_lookup_row_runs_jax(
            indices, offsets, row_offsets, num_rows, bag_grad_rows
        )
    )
    # Reshaping is required since XLA compiler converts the layouts of the
    # 2-D tables from row-major to col-major before passing it to the kernel
    # Thus decided to keep emb_tables one-dimensional and do a reshape to 2-D
    # right before the kernel.
    new_tables, new_momentum = fused_rowwise_adagrad_update(
        sorted_rows,
        bag_ids,
        run_offsets,
        row_output_offsets,
        num_runs,
        grad_out,
        emb_tables.reshape((-1, emb_dim)),
        momentum,
        lr,
        eps,
        emb_dim,
    )
    return new_tables.reshape(emb_tables.shape), new_momentum
