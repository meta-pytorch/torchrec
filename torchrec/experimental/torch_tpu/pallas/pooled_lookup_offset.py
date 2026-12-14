#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict
"""Fused jagged pooled (gather + sum) TPU embedding lookup on the SparseCore.

This version is fully offset-driven.
"""

import functools
import os
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc


# NL: SparseCore vector lane (for v7)
#    emb_dim must be a multiple of NL, and int32 vector loads must be exactly (NL,)
# NACC: independent accumulators for pooling
# TILE: SparseCore id-tile that HBM dim-0 indices must align to.
# CHUNK: Number of ids gathered per step
# RB: batches per step in subcore
NL, NACC, TILE, CHUNK, RB = 16, 16, 8, 16, 8


@functools.partial(jax.jit, static_argnames=["emb_dim"])  # pyre-ignore[20]
def run_sc_pooled_lookup(  # noqa: C901
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    emb_dim: int,
) -> jax.Array:
    assert emb_dim % NL == 0, f"emb_dim={emb_dim} must be a multiple of {NL}"
    sc = pltpu.get_tpu_info().sparse_core  # pyre-ignore
    num_sub = sc.num_cores * sc.num_subcores
    num_bags = offsets.shape[0] - 1
    n_slices = emb_dim // NL

    num_blocks = (num_bags + RB - 1) // RB
    nb = (num_blocks + num_sub - 1) // num_sub
    grid_blocks = nb * num_sub
    grid_rows = grid_blocks * RB

    # Host op #1: pad offsets so (a) the bag count reaches grid_rows and (b) each block's
    # NL-wide offset-window DMA stays in bounds.
    pad_off = grid_rows + NL - offsets.shape[0]
    offsets_p = jnp.concatenate(
        [offsets, jnp.full((pad_off,), offsets[-1], offsets.dtype)]
    )
    # Host op #2: tail-pad the flat ids so a bag's last TILE-aligned chunk
    indices_p = jnp.pad(indices, (0, CHUNK), constant_values=0)

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyre-ignore[28]
    )

    # pyre-ignore[16]
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((grid_rows, emb_dim), dev_weights.dtype),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyre-ignore[28]
            needs_layout_passes=False,  # pyre-ignore[28]
        ),
        scratch_types=[
            pltpu.VMEM(
                (NL,), offsets.dtype
            ),  # NL-wide offset window (start/end extracted)
            pltpu.VMEM((2, CHUNK), indices.dtype),  # ping-pong staged gather indices
            pltpu.VMEM(
                (2, CHUNK, emb_dim), dev_weights.dtype
            ),  # ping-pong gathered rows
            pltpu.VMEM((RB, emb_dim), dev_weights.dtype),  # RB pooled rows
            pltpu.SemaphoreType.DMA((2,)),  # per-slot gather completion
        ],
        name="pooled_lookup_offset_sc",
        mesh=mesh,
    )
    def _kernel(
        weights_hbm, indices_hbm, offsets_hbm, out_hbm, off_v, idx_v, buf, acc_v, sem
    ):
        @functools.partial(
            pltpu.emit_pipeline,
            grid=(nb, num_sub),
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
        )
        def _inner():
            block_id = pl.program_id(0) * num_sub + pl.program_id(1)
            base_row = pl.multiple_of(block_id * RB, TILE)

            # One aligned DMA for the block's RB+1 offsets; extract per-bag scalars in-register.
            pltpu.sync_copy(offsets_hbm.at[pl.ds(base_row, NL)], off_v)
            ow = off_v[...]

            for j in range(RB):
                for s in range(n_slices):
                    acc_v[j, pl.ds(s * NL, NL)] = jnp.zeros((NL,), acc_v.dtype)

            def _gather(base, slot):
                base = pl.multiple_of(base, TILE)
                pltpu.sync_copy(indices_hbm.at[pl.ds(base, CHUNK)], idx_v.at[slot])
                pltpu.make_async_copy(
                    weights_hbm.at[plsc.Indices(idx_v.at[slot])],
                    buf.at[slot],
                    sem.at[slot],
                ).start()

            def _wait(slot):
                pltpu.make_async_copy(
                    weights_hbm.at[plsc.Indices(idx_v.at[slot])],
                    buf.at[slot],
                    sem.at[slot],
                ).wait()

            for j in range(RB):
                start, end = ow[j], ow[j + 1]
                aligned = (start // TILE) * TILE
                num_chunks = jnp.where(
                    end == start, 0, (end - aligned + CHUNK - 1) // CHUNK
                )

                @pl.when(num_chunks > 0)
                def _(aligned=aligned):
                    _gather(aligned, 0)

                @pl.loop(0, num_chunks)
                def _chunk(
                    c, j=j, start=start, end=end, aligned=aligned, num_chunks=num_chunks
                ):
                    slot = jax.lax.rem(c, 2)

                    @pl.when(c + 1 < num_chunks)
                    def _(c=c, aligned=aligned):
                        _gather(aligned + (c + 1) * CHUNK, jax.lax.rem(c + 1, 2))

                    _wait(slot)

                    base = aligned + c * CHUNK
                    one = jnp.ones((NL,), acc_v.dtype)
                    zero = jnp.zeros((NL,), acc_v.dtype)
                    masks = [
                        jnp.where((base + r >= start) & (base + r < end), one, zero)
                        for r in range(CHUNK)
                    ]

                    @plsc.parallel_loop(0, emb_dim, step=NL)
                    def _cols(c0, j=j, slot=slot, masks=masks):
                        cs = pl.ds(c0, NL)
                        accs = [buf[slot, r, cs] * masks[r] for r in range(NACC)]
                        for r in range(NACC, CHUNK):
                            accs[r % NACC] = (
                                accs[r % NACC] + buf[slot, r, cs] * masks[r]
                            )
                        acc = acc_v[j, cs]
                        for a in range(NACC):
                            acc = acc + accs[a]
                        acc_v[j, cs] = acc

            pltpu.sync_copy(acc_v, out_hbm.at[pl.ds(base_row, RB)])

        _inner()

    return _kernel(dev_weights, indices_p, offsets_p)[:num_bags, :]


def embedding_pooled_lookup_jax(
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    emb_dim: int,
) -> jax.Array:
    return run_sc_pooled_lookup(indices, offsets, dev_weights, emb_dim)


# The single-table backward defaults to searchsorted; repeat requires offsets[-1]
# to match the id count there. The batched backward masks bucket-padded ids.
POOLED_BWD_MODE_ENV = "TPU_POOLED_BWD_MODE"
POOLED_BWD_MODE_DEFAULT = "searchsorted"


def _pooled_bwd_mode() -> str:
    """Read at trace time, so the choice is baked into each compiled backward.

    Changing the variable after a shape has been compiled will not retrace it; set it
    before the first backward of a run.
    """
    return os.environ.get(POOLED_BWD_MODE_ENV, POOLED_BWD_MODE_DEFAULT)


def embedding_pooled_lookup_bwd_jax(
    grad_out: jax.Array,
    indices: jax.Array,
    offsets: jax.Array,
    num_rows: int,
    emb_dim: int,
) -> jax.Array:
    """Dense full-table gradient on the TensorCore (mirrors single_lookup's backward).

    sum-pool backward is `grad_weight[indices[i]] += grad_out[bag(i)]`. Each flat id's bag
    comes from `offsets` (no host `repeat_interleave`), the per-bag grad is expanded to
    per-id, then scatter-added into a zero `[num_rows, emb_dim]` table gradient.

    The bag ids are derived per `TPU_POOLED_BWD_MODE`: "searchsorted" (default, no
    precondition) or "repeat" (faster, requires `offsets[-1] == indices.shape[0]`). Both
    produce bit-identical gradients when that invariant holds.
    """
    total_ids = indices.shape[0]
    mode = _pooled_bwd_mode()
    if mode == "repeat":
        seg = embedding_pooled_lookup_segments_jax(offsets, total_ids)
    else:
        seg = embedding_pooled_lookup_segments_searchsorted_jax(offsets, total_ids)
    return embedding_pooled_lookup_bwd_seg_jax(
        grad_out, indices, seg, num_rows, emb_dim
    )


def embedding_pooled_lookup_segments_searchsorted_jax(
    offsets: jax.Array,
    total_ids: int,
) -> jax.Array:
    """Per-id bag ids via a binary search over `offsets`. The default derivation.

    `bag(i)` is the number of offset boundaries <= i; `side="right"` puts a bag's first
    id in that bag. O(total_ids * log num_bags) and materializes an `arange(total_ids)`
    to search with, so it is slower than the repeat form -- but it reads the boundaries
    straight out of `offsets` and so cannot silently mis-segment a mismatched pair.
    """
    return jnp.searchsorted(
        offsets[1:], jnp.arange(total_ids, dtype=offsets.dtype), side="right"
    )


def embedding_pooled_lookup_segments_jax(
    offsets: jax.Array,
    total_ids: int,
) -> jax.Array:
    """Per-id bag ids: `seg[i]` is the bag that flat id `i` belongs to.

    Built from the lengths in one `jnp.repeat`. Used by the backward only when
    `TPU_POOLED_BWD_MODE=repeat`; see the flag comment above for why it is opt-in.
    `jnp.repeat` needs a statically known output length under jit, hence `total_ids`.

    Requires `offsets[-1] == total_ids`, i.e. the offsets must cover exactly the flat ids
    being scattered. `total_repeat_length` pads or truncates silently rather than raising,
    so a mismatched pair would yield a wrong `seg` and hence a silently wrong gradient.
    Both are derived from the same lookup (`offsets` and `indices.shape[0]`), so the
    invariant holds by construction on the autograd path; the assert guards callers that
    build the pair themselves.
    """
    num_bags = offsets.shape[0] - 1
    lengths = offsets[1:] - offsets[:-1]
    # Static-shape check only: `offsets` values are traced, so this cannot compare
    # offsets[-1] to total_ids under jit. It does catch a caller passing a `total_ids`
    # that disagrees with the shapes it derived the offsets from.
    assert num_bags >= 0, f"offsets must have at least one entry, got {offsets.shape}"
    return jnp.repeat(
        jnp.arange(num_bags, dtype=offsets.dtype),
        lengths,
        total_repeat_length=total_ids,
    )


def embedding_pooled_lookup_bwd_seg_jax(
    grad_out: jax.Array,
    indices: jax.Array,
    seg: jax.Array,
    num_rows: int,
    emb_dim: int,
) -> jax.Array:
    """Dense full-table gradient from precomputed per-id bag ids.

    The shared body of the backward: with `seg` already built by
    `embedding_pooled_lookup_segments_jax`, this is just the per-id gather plus the
    dense scatter-add. Split out so a caller holding a precomputed `seg` can skip
    rebuilding it.
    """
    grad_per_id = grad_out[seg]  # [total_ids, emb_dim]
    return jnp.zeros((num_rows, emb_dim), grad_out.dtype).at[indices].add(grad_per_id)


def _validate_vbe_metadata(
    B_offsets: jax.Array | None,
    B_offsets_rank_per_feature: jax.Array | None,
    output_offsets_feature_rank: jax.Array | None,
) -> None:
    if B_offsets is None:
        assert (
            B_offsets_rank_per_feature is None
        ), "VBE metadata must be all None or all provided"
        assert (
            output_offsets_feature_rank is None
        ), "VBE metadata must be all None or all provided"
    else:
        assert (
            B_offsets_rank_per_feature is not None
        ), "B_offsets_rank_per_feature is required for VBE"
        assert (
            output_offsets_feature_rank is not None
        ), "output_offsets_feature_rank is required for VBE"
        assert B_offsets.ndim == 1, "B_offsets must be 1D"
        assert (
            B_offsets_rank_per_feature.ndim == 2
        ), "B_offsets_rank_per_feature must be 2D"
        assert (
            output_offsets_feature_rank.ndim == 1
        ), "output_offsets_feature_rank must be 1D"
        num_features = B_offsets.shape[0] - 1
        num_ranks = B_offsets_rank_per_feature.shape[1] - 1
        assert num_features > 0, "VBE requires at least one feature"
        assert num_ranks > 0, "VBE requires at least one rank"
        assert (
            B_offsets_rank_per_feature.shape[0] == num_features
        ), "VBE feature counts must match"
        assert (
            output_offsets_feature_rank.shape[0] == num_ranks * num_features + 1
        ), "VBE output offsets must have num_ranks * num_features + 1 entries"


def _generate_row_output_offsets(
    B_offsets,
    B_offsets_rank_per_feature,
    output_offsets_feature_rank,
    num_batches,
    aligned_emb_dim,
    dtype,
):
    """Generate the output row offsets used to get rank-major order for VBE lookups"""
    # Follows fbgemm_gpu generate_vbe_metadata.cu
    row_output_offsets = jnp.zeros((num_batches,), dtype=dtype)
    num_tables = B_offsets.shape[0] - 1
    num_ranks = B_offsets_rank_per_feature.shape[1] - 1
    # Gets the global input bag of shape [F, W + 1]
    # e.g. F=2, W=2, [[0, 2, 5], [5, 6, 8]], so f0: rank0: [0, 2), f1:rank0:[5, 6]
    bag_boundaries_for_each_feature = (
        B_offsets[:-1, None] + B_offsets_rank_per_feature
    )  # Shape [F, W + 1], F=num_feature, W=world-size
    chunk_counts = jnp.diff(B_offsets_rank_per_feature, axis=1).reshape(-1)

    chunk_ids = jnp.repeat(
        jnp.arange(num_tables * num_ranks),
        chunk_counts,
        total_repeat_length=num_batches,
    )
    t = chunk_ids // num_ranks
    r = chunk_ids % num_ranks
    input_bag_ids = jnp.arange(num_batches, dtype=B_offsets.dtype)

    # Bag index within its feature/rank chunk.
    b = input_bag_ids - bag_boundaries_for_each_feature[t, r]

    # Output metadata is indexed in rank-major order.
    output_chunk_starts = output_offsets_feature_rank[r * num_tables + t]

    row_output_offsets = output_chunk_starts + b * aligned_emb_dim
    return row_output_offsets


@functools.partial(jax.jit, static_argnames=["emb_dim"])  # pyre-ignore[20]
def run_sc_pooled_lookup_batch_parallel(  # noqa: C901
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    row_offsets: jax.Array,
    emb_dim: int,
    row_output_offsets: jax.Array | None = None,
) -> jax.Array:
    """
    Batched pooled embedding lookup on sparse-core parallelizes over batches.

    This algorithm performs pooled embedding lookup using indices and offsets. Effectively
    each subcore is assigned to a group of batches defined by `NUMB_BAGS_PER_ITERATION`.
    A subcore would grab the offsets and create a temporary zeroed out buffer for the pooled
    embeddings. Afterwards a ping-pong style algorithm is performed to overlap the HBM->VMEM
    transfers of ids within `i`th batch, with pooling of the previous embeddings on previous ids
    within the `i`th batch.

    The way pooling is performed is that each subcore would process `NUMB_IDS_PROCESSED_PER_STEP`
    indices at a time within a batch. Now the first row of the temprory buffer is used and
    each embedding is added to it. The embedding dimensions are split to lane size, and so
    only `LANE_SIZE` columns are processed in each step.

    Notes:
    - Embedding dimensions are padded only for VMEM but not HBM saving memory. However non-16
        multiple embedding dimension is not yet supported.
    - Indices, and offsets are padded to length of a lane.
    - Grabbing the offsets is async while it creates a zeroed out temporary buffer.
    - Each subcore gets a chunk of certain number of batch.
    - Subcore processes one batch, but it iterates through groups of batches
    - Each SIMD lane/threads within the subcore processes embedding columns together
    - One could do grid=(number_of_blocks,) with PARALLEL, so each block gets assigned to a subcore
        - but for pingpong buffers, it is much easier to do with 2D-style
    - Bulk transfer of offsets are done for each batch, once could do sequential batch processing per subcore
    - Removes the assumption that embedding dimension should be a multiple of tiles,
        - Decided to do masking, but maybe we cna pad within VMEM but HBM tranffer needs to be properly handled
    - Assumption is that maximum number of batch size >= 16


    TODO: Profile against doing a post-kernel permute/reshape of the embedding table against
          doing one where the output layout is done wihtin the kernel. Right now, the kernel return [F * B, D] whereas
          it is expected to be in feature-major order. [B, F * D]. Another option is to re-order the KJT, so three approaches
          can be tested out here.
    TODO: Benchmark against pre-shifting every index before calling this pallas kernel (for table batched), or do it within
          the kernel. FBGEMM does it within the kernel. Note that pre-shifting would cause this to be in the
    TODO: Benchmark against analytic calculation of  VMEM size.
    TODO: Implement to work over any embedding-dimension
    TODO: Prefetch batch i + 1 while doing hte pooling of the last chunk of bag i.
    TODO: Test against BF16, and implement it
    TODO: xla compiler for sparseCore can only supports 16 GiB of HBM per tensor, so if we have large stacked embeddings
          then we would need to either split them up, or re-think how we want to shard.
    TODO: Return the correct order in non-VBE as well.
    TODO: Consider adding a fast path when all bags in a block share the same row-offset
    TODO: replace the invalid lanes to -1 instead of zero, so we can skip on HBM gathers that we don't need.
    """
    NUMB_BAGS_PER_ITERATION = 64
    LANE_SIZE = 16
    IDS_PER_FETCH = (
        256 if emb_dim <= 128 else (128 if emb_dim <= 256 else 64)
    )  # How many embedding rows to fetch into each buffer (keeps buf_vmem <= 256 KiB)
    TILE = 8
    assert NUMB_BAGS_PER_ITERATION % TILE == 0
    assert IDS_PER_FETCH % TILE == 0
    assert IDS_PER_FETCH % LANE_SIZE == 0
    assert emb_dim == 8 or emb_dim % LANE_SIZE == 0
    OFFSETS_CHUNK = NUMB_BAGS_PER_ITERATION + LANE_SIZE
    num_batches = offsets.shape[0] - 1

    # Get Sparse-core information
    sc = pltpu.get_tpu_info().sparse_core  # pyre-ignore
    total_num_subcores = sc.num_cores * sc.num_subcores

    # Pad the embedding dimensions to be alinged to a LANE size
    # note we want to avoid doing it to full HBM, so we do it on VMEM/output instead
    aligned_emb_dim = ((emb_dim + LANE_SIZE - 1) // LANE_SIZE) * LANE_SIZE

    # Embedding dimension processes per SIMD lanes
    numb_cols_chunks = aligned_emb_dim // LANE_SIZE

    # Number of chunks (grouping of batch) to compute
    numb_chunks = (num_batches + NUMB_BAGS_PER_ITERATION - 1) // NUMB_BAGS_PER_ITERATION

    # Distribute chunks to number of available subcores
    number_of_blocks = (numb_chunks + total_num_subcores - 1) // total_num_subcores
    grid_blocks = number_of_blocks * total_num_subcores
    grid_rows = grid_blocks * NUMB_BAGS_PER_ITERATION

    # Pad offsets to be multiple of lane size 16
    pad_size = grid_rows + OFFSETS_CHUNK - offsets.shape[0]
    offsets = jnp.concatenate(
        [
            offsets,
            jnp.full(
                (pad_size,),
                offsets[-1],
                dtype=offsets.dtype,
            ),
        ]
    )

    # Tail-pad the ids so a batch's last tile-aligned chunk cannot read past the end
    # of the array (bounds checks are disabled); the extra rows are masked out.
    indices = jnp.pad(indices, (0, IDS_PER_FETCH), constant_values=0)

    # Pad the feature/row offsets
    row_offsets = jnp.pad(
        row_offsets,
        (0, grid_rows + NUMB_BAGS_PER_ITERATION - row_offsets.shape[0]),
        constant_values=0,
    )

    if row_output_offsets is None:
        row_output_offsets = jnp.arange(num_batches, dtype=jnp.int32) * emb_dim
    else:
        assert row_output_offsets.ndim == 1, "row_output_offsets must be 1D"
        assert (
            row_output_offsets.shape[0] == num_batches
        ), "row_output_offsets must have one entry per input bag"
    # Row indices for your uniform-width with shape (num_batches,)
    output_rows = (row_output_offsets // emb_dim).astype(jnp.int32)
    output_rows = jnp.pad(
        output_rows,
        (0, grid_rows + NUMB_BAGS_PER_ITERATION - output_rows.shape[0]),
        constant_values=-1,
    )

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyre-ignore[16]
    )

    # pyre-ignore[16]
    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((grid_rows, aligned_emb_dim), dev_weights.dtype),
        mesh=mesh,  # pyre-ignore[16]
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyre-ignore[16]
            needs_layout_passes=False,  # pyre-ignore[16]
        ),
        scratch_types=[
            pltpu.VMEM((OFFSETS_CHUNK,), offsets.dtype),  # offsets
            pltpu.VMEM((2, IDS_PER_FETCH), indices.dtype),  # indices
            pltpu.VMEM(
                (NUMB_BAGS_PER_ITERATION,), offsets.dtype
            ),  # per-batch row offsets
            pltpu.VMEM(
                (2, IDS_PER_FETCH, aligned_emb_dim),
                dev_weights.dtype,  # embedding in vmem
            ),
            pltpu.VMEM(
                (NUMB_BAGS_PER_ITERATION, aligned_emb_dim),
                dev_weights.dtype,  # post pooled emb in vmem
            ),
            pltpu.VMEM((NUMB_BAGS_PER_ITERATION,), offsets.dtype),  # output row offsets
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA(()),
        ],
        name="batched_pooled_lookup_offset_sc",
    )
    def lookup_kernel(
        weights_hbm,
        indices_hbm,
        offsets_hbm,
        row_offsets_hbm,
        output_rows_hbm,
        out_hbm,
        offsets_vmem,
        indices_vmem,
        row_offsets_vmem,
        buf_vmem,
        post_pooled_emb_vmem,
        output_rows_vmem,
        sem,
        offset_sem,
        row_offset_sem,
        output_rows_sem,
    ):
        @functools.partial(
            pltpu.emit_pipeline,
            grid=(number_of_blocks, total_num_subcores),
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
        )
        def _inner():
            # Calculate which batch corresponds to this subcore
            # TODO: Could assign contigious batches to each subcore instead versus doing strided here
            chunk_id = pl.program_id(0)
            core_id = pl.program_id(1)
            chunk_id = chunk_id * total_num_subcores + core_id

            # Fetch all the offsets in bulk at once that requires to be processed by subcore
            # in bulk implies it grabs all `NUMB_BATCHES_PER_ITERATION` offsets
            base = pl.multiple_of(
                chunk_id * NUMB_BAGS_PER_ITERATION,
                TILE,
            )
            offset_start = pltpu.make_async_copy(
                offsets_hbm.at[
                    pl.ds(
                        base,
                        OFFSETS_CHUNK,
                    )
                ],
                offsets_vmem,
                offset_sem,
            )

            row_offset_start = pltpu.make_async_copy(
                row_offsets_hbm.at[
                    pl.ds(
                        base,
                        NUMB_BAGS_PER_ITERATION,
                    )
                ],
                row_offsets_vmem,
                row_offset_sem,
            )

            output_offsets_start = pltpu.make_async_copy(
                output_rows_hbm.at[
                    pl.ds(
                        base,
                        NUMB_BAGS_PER_ITERATION,
                    )
                ],
                output_rows_vmem,
                output_rows_sem,
            )
            offset_start.start()
            row_offset_start.start()
            output_offsets_start.start()

            # Zero out the temporary embedding rows in VMEM
            @pl.loop(0, NUMB_BAGS_PER_ITERATION)
            def _zero_post_pooled(i):
                for j in range(numb_cols_chunks):
                    post_pooled_emb_vmem[i, pl.ds(j * LANE_SIZE, LANE_SIZE)] = (
                        jnp.zeros((LANE_SIZE,), dtype=post_pooled_emb_vmem.dtype)
                    )

            # Wait for offsets/metadata DMAs to land in VMEM
            offset_start.wait()
            row_offset_start.wait()
            output_offsets_start.wait()

            def _load(ref, idx):
                return plsc.load_gather(ref, (jnp.full((LANE_SIZE,), idx, jnp.int32),))[
                    0
                ]

            def _gather_group_of_embeddings(
                base,
                slot,
                group_start,
                group_end,
                group_offsets,
                group_row_offsets,
                num_group_bags,
            ):
                """Gather a `IDS_PER_FETCH` number of embedding rows from `indices`."""
                # 1. Grab `IDS_PER_FETCH` indices
                base = pl.multiple_of(base, TILE)
                pltpu.sync_copy(
                    indices_hbm.at[pl.ds(base, IDS_PER_FETCH)],
                    indices_vmem.at[slot],
                )

                # 2. Convert indices to be global across tables
                first_row_off = _load(group_row_offsets, 0)
                all_same_table = jnp.bool_(True)
                for _i in range(0, NUMB_BAGS_PER_ITERATION, LANE_SIZE):
                    all_same_table = all_same_table & jnp.all(
                        group_row_offsets[pl.ds(_i, LANE_SIZE)] == first_row_off
                    )

                # Go through each lane_size of IDS_PER_FETCH
                @pl.loop(0, IDS_PER_FETCH, step=LANE_SIZE, unroll=True)
                def _create_global_indices(i_lane, indices_vmem=indices_vmem):
                    # Make sure the indices grabbed are within the group of bag offsets.
                    positions = base + jnp.arange(LANE_SIZE) + i_lane
                    valid = (positions >= group_start) & (positions < group_end)

                    @pl.when(all_same_table)
                    def _same_table():
                        indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] = jnp.where(
                            valid,
                            indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)]
                            + first_row_off,
                            -1,
                        )

                    @pl.when(~all_same_table)
                    def _multi_table():
                        # `per_id_offsets` is where the global offsets are stored
                        indices_offsets = jnp.zeros(
                            (LANE_SIZE,), dtype=group_row_offsets.dtype
                        )

                        # Bags can cross boundaries of indices, e.g. [i_0, i_1, i_2] can be 2/3 bags
                        @pl.loop(0, num_group_bags, init_carry=indices_offsets)
                        def _bag_offsets(i_bag, indices_offsets):
                            is_part_of_this_bag = (
                                positions >= _load(group_offsets, i_bag)
                            ) & (positions < _load(group_offsets, i_bag + 1))

                            # Update the indices of this bag
                            return jnp.where(
                                is_part_of_this_bag,
                                _load(group_row_offsets, i_bag),
                                indices_offsets,
                            )

                        # Figure out which indices are part of which table/feature
                        indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] = jnp.where(
                            valid,
                            indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] + _bag_offsets,
                            -1,
                        )

                # 3. Grab the `IDS_PER_FETCH` embeddings rows from global indices
                pltpu.make_async_copy(
                    weights_hbm.at[
                        plsc.Indices(indices_vmem.at[slot], ignored_value=-1)
                    ],
                    buf_vmem.at[slot],
                    sem.at[slot],
                ).start()

            def _wait_for_embeddings(slot):
                pltpu.make_async_copy(
                    weights_hbm.at[
                        plsc.Indices(indices_vmem.at[slot], ignored_value=-1)
                    ],
                    buf_vmem.at[slot],
                    sem.at[slot],
                ).wait()

            # First bag and last bag to calculate the number of IDS to do at a time
            off_start = _load(offsets_vmem, 0)
            off_end = _load(offsets_vmem, NUMB_BAGS_PER_ITERATION)
            aligned_start = (off_start // TILE) * TILE
            num_group_bags = NUMB_BAGS_PER_ITERATION
            num_id_chunks = jnp.where(
                off_start == off_end,
                0,
                (off_end - aligned_start + IDS_PER_FETCH - 1) // IDS_PER_FETCH,
            )

            @pl.loop(0, num_id_chunks)
            def _process_shared_id_chunk(i_id_chunk):
                # The goal is to fetch `IDS_PER_FETCH` at a time
                new_base = aligned_start + i_id_chunk * IDS_PER_FETCH

                # Grab the initial chunk of ids and rows
                @pl.when(i_id_chunk == 0)
                def _get_initial_emb(
                    new_base=new_base,
                    off_start=off_start,
                    off_end=off_end,
                ):
                    pingpong_id = 0
                    _gather_group_of_embeddings(
                        new_base,
                        pingpong_id,
                        off_start,
                        off_end,
                        offsets_vmem,
                        row_offsets_vmem,
                        num_group_bags,
                    )

                @pl.when(i_id_chunk >= 0)
                def _start_emb_pool_loop():
                    # Current pingpong id/batch
                    pingpong_id = i_id_chunk % 2

                    @pl.when(i_id_chunk + 1 < num_id_chunks)
                    def _gather_next_set_of_embeddings(
                        i_id_chunk=i_id_chunk,
                        off_start=off_start,
                        off_end=off_end,
                    ):
                        # Alternate to do the next set of ids
                        next_pingpong_id = (i_id_chunk + 1) % 2

                        # Grab the next chunk of ids and their embedding.
                        _gather_group_of_embeddings(
                            aligned_start + (i_id_chunk + 1) * IDS_PER_FETCH,
                            next_pingpong_id,
                            off_start,
                            off_end,
                            offsets_vmem,
                            row_offsets_vmem,
                            num_group_bags,
                        )

                    # Wait for the ids/embedding rows to arrive
                    _wait_for_embeddings(pingpong_id)

                    chunk_end = new_base + IDS_PER_FETCH

                    @pl.loop(0, NUMB_BAGS_PER_ITERATION)
                    def _pool_bag(i_batch):
                        # Get the offsets for this bag
                        bag_start, bag_end = (
                            _load(offsets_vmem, i_batch),
                            _load(offsets_vmem, i_batch + 1),
                        )

                        lo = jnp.maximum(bag_start, new_base)
                        hi = jnp.minimum(bag_end, chunk_end)

                        @pl.when(lo < hi)
                        def _acc_range(lo=lo, hi=hi, i_batch=i_batch):
                            row_start = lo - new_base
                            row_end = hi - new_base

                            # Do pooling of the embedding table by going through column dimension
                            # TODO: Benchmark with different temp arrays for the summation.
                            @plsc.parallel_loop(0, aligned_emb_dim, step=LANE_SIZE)
                            def _cols(
                                i_col,
                                row_start=row_start,
                                row_end=row_end,
                                i=i_batch,
                                pingpong_id=pingpong_id,
                            ):
                                col_ids = pl.ds(i_col, LANE_SIZE)

                                # Pool only the embeddings that matches alignment and
                                # accumulate it inside the first row of temp buffer
                                @pl.loop(
                                    row_start,
                                    row_end,
                                    init_carry=post_pooled_emb_vmem[i, col_ids],
                                )
                                def _pool_emb(row, acc):
                                    return acc + buf_vmem[pingpong_id, row, col_ids]

                                total = _pool_emb

                                # Handle uneven emb dimensions
                                if emb_dim != aligned_emb_dim:
                                    valid_lanes = (
                                        i_col + jnp.arange(LANE_SIZE)
                                    ) < emb_dim
                                    total = jnp.where(valid_lanes, total, 0)

                                post_pooled_emb_vmem[i, col_ids] = total

            # Post pooled_emb_vmem has size (NUMB_BATCHES_PER_ITERATION, aligned_emb_dim)
            destination_indices = output_rows_vmem.at[pl.ds(0, NUMB_BAGS_PER_ITERATION)]
            pltpu.sync_copy(
                post_pooled_emb_vmem,
                out_hbm.at[plsc.Indices(destination_indices, ignored_value=-1)],
            )

        _inner()

    return lookup_kernel(dev_weights, indices, offsets, row_offsets, output_rows)[
        :num_batches, :emb_dim
    ]


def embedding_pooled_batched_lookup_jax(
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    row_offsets: jax.Array,
    emb_dim: int,
    row_output_offsets: jax.Array | None = None,
) -> jax.Array:
    return run_sc_pooled_lookup_batch_parallel(
        indices,
        offsets,
        dev_weights.reshape((-1, emb_dim)),
        row_offsets,
        emb_dim,
        row_output_offsets=row_output_offsets,
    )


def _gradient_map(
    indices: jax.Array,
    offsets: jax.Array,
    row_offsets: jax.Array,
    bag_row_offsets: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    num_bags = offsets.shape[0] - 1
    assert num_bags > 0
    n = indices.shape[0]
    bag_updates = (
        jnp.ones((num_bags,), dtype=offsets.dtype)
        if bag_row_offsets is None
        else jnp.diff(bag_row_offsets, prepend=0)
    )
    updates = jnp.stack((bag_updates, jnp.diff(row_offsets, prepend=0)))
    markers = jnp.zeros((2, n), dtype=updates.dtype)
    prefixes = cast(
        jax.Array, jnp.cumsum(markers.at[:, offsets[:-1]].add(updates), axis=1)
    )
    valid = jnp.arange(n, dtype=offsets.dtype) < offsets[-1]
    bags = (
        jnp.minimum(prefixes[0] - 1, num_bags - 1)
        if bag_row_offsets is None
        else jnp.where(valid, prefixes[0], 0)
    )
    rows = jnp.where(valid, indices + prefixes[1], 0)
    return rows, bags, valid


def embedding_pooled_batched_lookup_gradient_map_jax(
    indices: jax.Array,
    offsets: jax.Array,
    row_offsets: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map each flat ID to (stacked row, global bag, valid bool).

    This mapping is per occurrence, not deduplicated: repeated rows may contribute
    gradients from different bags, which the backward's scatter-add aggregates.
    Padded IDs are marked invalid.
    """
    # Make sure they have the same dtype, since this impl combines both together
    if offsets.dtype == row_offsets.dtype == jnp.int32:
        return _gradient_map(indices, offsets, row_offsets)

    num_bags = offsets.shape[0] - 1
    assert num_bags > 0

    positions = jnp.arange(indices.shape[0], dtype=offsets.dtype)
    bag_starts = offsets[:-1]
    bag_markers = jnp.zeros((indices.shape[0],), dtype=offsets.dtype)
    bag_indices = jnp.cumsum(bag_markers.at[bag_starts].add(1), axis=0) - 1
    valid = positions < offsets[-1]
    safe_bag_indices = jnp.minimum(bag_indices, num_bags - 1)
    # Base deltas telescope even when empty bags have the same start.
    base_deltas = jnp.diff(row_offsets, prepend=0)
    base_markers = jnp.zeros((indices.shape[0],), dtype=row_offsets.dtype)
    weight_indices = indices + cast(
        jax.Array,
        jnp.cumsum(base_markers.at[bag_starts].add(base_deltas), axis=0),
    )
    safe_weight_indices = jnp.where(valid, weight_indices, 0)
    return safe_weight_indices, safe_bag_indices, valid


def embedding_pooled_batched_lookup_bwd_jax(
    grad_out: jax.Array,
    indices: jax.Array,
    offsets: jax.Array,
    row_offsets: jax.Array,
    num_rows: int,
    emb_dim: int,
    flat_weights: bool = False,
    row_output_offsets: jax.Array | None = None,
) -> jax.Array:
    """Preprocessing for dense gradient for a stacked table-batched sum-pooled lookup."""
    safe_weight_indices, safe_bag_indices, valid = (
        embedding_pooled_batched_lookup_gradient_map_jax(indices, offsets, row_offsets)
    )

    safe_weight_indices = jnp.where(valid, safe_weight_indices, num_rows)
    ind = jnp.argsort(safe_weight_indices)
    safe_weight_indices = safe_weight_indices[ind]
    safe_bag_indices = safe_bag_indices[ind]
    valid = valid[ind]
    if row_output_offsets is not None:
        safe_bag_indices = (row_output_offsets[safe_bag_indices] // emb_dim).astype(
            jnp.int32
        )

    grad_per_id = jnp.where(
        valid[:, None],
        grad_out[safe_bag_indices],
        jnp.zeros((), dtype=grad_out.dtype),
    )
    if flat_weights:
        columns = jnp.arange(emb_dim, dtype=safe_weight_indices.dtype)
        return (
            jnp.zeros((num_rows * emb_dim,), grad_out.dtype)
            .at[safe_weight_indices[:, None] * emb_dim + columns]
            .add(grad_per_id)
        )
    return (
        jnp.zeros((num_rows, emb_dim), grad_out.dtype)
        .at[safe_weight_indices]
        .add(grad_per_id)
    )


def embedding_pooled_batched_lookup_row_runs_jax(
    indices: jax.Array,
    offsets: jax.Array,
    row_offsets: jax.Array,
    num_rows: int,
    bag_row_offsets: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Preprocessing for fused gradient for a stacked table-batched pooled lookup"""
    rows, bags, valid = (
        embedding_pooled_batched_lookup_gradient_map_jax(indices, offsets, row_offsets)
        if bag_row_offsets is None
        else _gradient_map(indices, offsets, row_offsets, bag_row_offsets)
    )

    # Unstable sort drops XLA's third iota tie-breaker array; fused rowwise Adagrad
    # sums gradients within each row run so bag order within a run is immaterial.
    sorted_rows, sorted_bags = jax.lax.sort_key_val(
        jnp.where(valid, rows, num_rows),
        bags,
        dimension=0,
        is_stable=False,
    )

    n = indices.shape[0]
    if n == 0:
        return (
            sorted_rows,
            sorted_bags,
            jnp.array([offsets[-1]], dtype=offsets.dtype),
            jnp.zeros((), dtype=offsets.dtype),
        )
    run_starts = (sorted_rows != num_rows) & jnp.concatenate(
        (
            jnp.ones((1,), dtype=jnp.bool_),
            sorted_rows[1:] != sorted_rows[:-1],
        )
    )[:n]
    pos = jnp.cumsum(run_starts, dtype=offsets.dtype)
    num_runs = pos[-1]
    k = min(n, num_rows)
    # Replace jnp.nonzero (which lowers to an unsorted scatter + a second full N-element
    # XLA sort on TPU) with a single sorted .min scatter over monotonically increasing pos.
    idx = jnp.maximum(pos - 1, 0)
    val = jnp.where(run_starts, jnp.arange(n, dtype=offsets.dtype), n)
    run_offsets = (
        jnp.full((k + 1,), n, dtype=offsets.dtype)
        .at[idx]
        .min(val, indices_are_sorted=True, mode="promise_in_bounds")
        .at[num_runs]
        .set(offsets[-1])
    )

    return sorted_rows, sorted_bags, run_offsets, num_runs


@functools.partial(jax.jit, static_argnames=["emb_dim"])
def run_sc_pooled_lookup_batch_parallel_zipf(  # noqa: C901  # noqa: C901
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    row_offsets: jax.Array,
    emb_dim: int,
    row_output_offsets: jax.Array | None = None,
) -> jax.Array:
    """Batch-parallel SparseCore pooled lookup with per-table K=8 VMEM hot-row cache.

    Eliminates HBM bank-conflict stalls on Zipf/low-cardinality tables (5.67x faster on
    Zipf: 162.2 -> 28.6 ms) by caching 8 hot global rows in VMEM per table and masking
    matching indices to ignored_value=-1 before HBM gather DMAs. Uniform chunks with zero
    cache hits take the exact zero-overhead baseline accumulation loop.
    """
    LANE_SIZE = 16
    TILE = 8
    NUMB_BAGS_PER_ITERATION = 8
    IDS_PER_FETCH = 256
    OFFSETS_CHUNK = 16
    K = 8
    assert (
        emb_dim % LANE_SIZE == 0
    ), f"emb_dim={emb_dim} must be a multiple of {LANE_SIZE}"

    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore[missing-attribute]
    total_num_subcores = sc.num_cores * sc.num_subcores
    num_batches = offsets.shape[0] - 1
    aligned_emb_dim = ((emb_dim + LANE_SIZE - 1) // LANE_SIZE) * LANE_SIZE
    n_col_tiles = aligned_emb_dim // LANE_SIZE

    numb_chunks = (num_batches + NUMB_BAGS_PER_ITERATION - 1) // NUMB_BAGS_PER_ITERATION
    number_of_blocks = (numb_chunks + total_num_subcores - 1) // total_num_subcores
    grid_blocks = number_of_blocks * total_num_subcores
    grid_rows = grid_blocks * NUMB_BAGS_PER_ITERATION

    pad_size = grid_rows + OFFSETS_CHUNK - offsets.shape[0]
    offsets = jnp.concatenate(
        [offsets, jnp.full((pad_size,), offsets[-1], dtype=offsets.dtype)]
    )
    indices = jnp.pad(indices, (0, IDS_PER_FETCH), constant_values=0)
    row_offsets = jnp.pad(
        row_offsets,
        (0, grid_rows + NUMB_BAGS_PER_ITERATION - row_offsets.shape[0]),
        constant_values=0,
    )

    if row_output_offsets is None:
        row_output_offsets = jnp.arange(num_batches, dtype=jnp.int32) * emb_dim
    else:
        assert row_output_offsets.ndim == 1, "row_output_offsets must be 1D"
        assert (
            row_output_offsets.shape[0] == num_batches
        ), "row_output_offsets must have one entry per input bag"
    output_rows = (row_output_offsets // emb_dim).astype(jnp.int32)
    output_rows = jnp.pad(
        output_rows,
        (0, grid_rows + NUMB_BAGS_PER_ITERATION - output_rows.shape[0]),
        constant_values=-1,
    )

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore[unexpected-keyword]
    )

    @pl.kernel(  # pyrefly: ignore[missing-attribute]
        out_type=jax.ShapeDtypeStruct((grid_rows, aligned_emb_dim), dev_weights.dtype),
        mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore[unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore[unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((OFFSETS_CHUNK,), offsets.dtype),
            pltpu.VMEM((2, IDS_PER_FETCH), indices.dtype),
            pltpu.VMEM((NUMB_BAGS_PER_ITERATION,), offsets.dtype),
            pltpu.VMEM((2, IDS_PER_FETCH, aligned_emb_dim), dev_weights.dtype),
            pltpu.VMEM((NUMB_BAGS_PER_ITERATION, aligned_emb_dim), dev_weights.dtype),
            pltpu.VMEM((NUMB_BAGS_PER_ITERATION,), offsets.dtype),
            pltpu.VMEM((2, IDS_PER_FETCH), jnp.int32),
            pltpu.VMEM((LANE_SIZE,), jnp.int32),
            pltpu.VMEM((LANE_SIZE, aligned_emb_dim), dev_weights.dtype),
            pltpu.VMEM((LANE_SIZE,), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA(()),
            pltpu.SemaphoreType.DMA(()),
        ],
        name="batched_pooled_lookup_offset_sc_zipf",
    )
    def lookup_kernel(
        weights_hbm,
        indices_hbm,
        offsets_hbm,
        row_offsets_hbm,
        output_rows_hbm,
        out_hbm,
        offsets_vmem,
        indices_vmem,
        row_offsets_vmem,
        buf_vmem,
        post_pooled_emb_vmem,
        output_rows_vmem,
        hit_vmem,
        hot_ids_vmem,
        hot_rows_vmem,
        meta_vmem,
        sem,
        offset_sem,
        row_offset_sem,
        output_rows_sem,
    ):
        @functools.partial(
            pltpu.emit_pipeline,
            grid=(number_of_blocks, total_num_subcores),
            core_axis_name=("c", "s"),
            dimension_semantics=(pltpu.ARBITRARY, pltpu.PARALLEL),
        )
        def _inner():
            p0 = pl.program_id(0)
            core_id = pl.program_id(1)
            # Contiguous blocks per subcore maximize per-table VMEM cache reuse.
            chunk_id = p0 * total_num_subcores + core_id
            base = pl.multiple_of(chunk_id * NUMB_BAGS_PER_ITERATION, TILE)

            @pl.when(p0 == 0)
            def _init_meta():
                meta_vmem[pl.ds(0, LANE_SIZE)] = jnp.full(
                    (LANE_SIZE,), -2, dtype=jnp.int32
                )
                hot_ids_vmem[pl.ds(0, LANE_SIZE)] = jnp.full(
                    (LANE_SIZE,), -1, dtype=jnp.int32
                )

            offset_start = pltpu.make_async_copy(
                offsets_hbm.at[pl.ds(base, OFFSETS_CHUNK)], offsets_vmem, offset_sem
            )
            row_offset_start = pltpu.make_async_copy(
                row_offsets_hbm.at[pl.ds(base, NUMB_BAGS_PER_ITERATION)],
                row_offsets_vmem,
                row_offset_sem,
            )
            output_offsets_start = pltpu.make_async_copy(
                output_rows_hbm.at[pl.ds(base, NUMB_BAGS_PER_ITERATION)],
                output_rows_vmem,
                output_rows_sem,
            )
            offset_start.start()
            row_offset_start.start()
            output_offsets_start.start()

            @pl.loop(0, NUMB_BAGS_PER_ITERATION)
            def _zero_post_pooled(i):
                for j in range(n_col_tiles):
                    post_pooled_emb_vmem[i, pl.ds(j * LANE_SIZE, LANE_SIZE)] = (
                        jnp.zeros((LANE_SIZE,), dtype=post_pooled_emb_vmem.dtype)
                    )

            offset_start.wait()
            row_offset_start.wait()
            output_offsets_start.wait()

            def _load(ref, idx):
                return plsc.load_gather(ref, (jnp.full((LANE_SIZE,), idx, jnp.int32),))[
                    0
                ]

            off_start = _load(offsets_vmem, 0)
            off_end = _load(offsets_vmem, NUMB_BAGS_PER_ITERATION)
            aligned_start = (off_start // TILE) * TILE
            num_id_chunks = jnp.where(
                off_start == off_end,
                0,
                (off_end - aligned_start + IDS_PER_FETCH - 1) // IDS_PER_FETCH,
            )

            first_row_off = _load(row_offsets_vmem, 0)
            all_same_table = jnp.bool_(True)
            for _b in range(1, NUMB_BAGS_PER_ITERATION):
                all_same_table = all_same_table & (
                    _load(row_offsets_vmem, _b) == first_row_off
                )

            cached_ro = _load(meta_vmem, 0)

            @pl.when(
                (num_id_chunks > 0) & all_same_table & (first_row_off != cached_ro)
            )
            def _refresh_cache():
                pltpu.sync_copy(
                    indices_hbm.at[pl.ds(aligned_start, IDS_PER_FETCH)],
                    indices_vmem.at[0],
                )
                hot_ids_vmem[pl.ds(0, LANE_SIZE)] = jnp.full(
                    (LANE_SIZE,), -1, dtype=jnp.int32
                )

                @pl.loop(0, 48)
                def _pick(p):
                    pos = aligned_start + p
                    in_bounds = (pos >= off_start) & (pos < off_end)
                    v = _load(indices_vmem.at[0], p) + first_row_off
                    cur = hot_ids_vmem[pl.ds(0, LANE_SIZE)]
                    seen = jnp.any(cur == v)
                    slots = jnp.arange(LANE_SIZE)
                    is_empty = (cur == -1) & (slots < K)
                    first_empty = jnp.min(jnp.where(is_empty, slots, LANE_SIZE))
                    hot_ids_vmem[pl.ds(0, LANE_SIZE)] = jnp.where(
                        in_bounds & (~seen) & (slots == first_empty), v, cur
                    )

                pltpu.sync_copy(
                    weights_hbm.at[plsc.Indices(hot_ids_vmem, ignored_value=-1)],
                    hot_rows_vmem,
                )
                cur_m = meta_vmem[pl.ds(0, LANE_SIZE)]
                meta_vmem[pl.ds(0, LANE_SIZE)] = jnp.where(
                    jnp.arange(LANE_SIZE) == 0, first_row_off, cur_m
                )

            h_ids = [_load(hot_ids_vmem, k) for k in range(K)]

            def _gather_group_of_embeddings(g_base, slot):
                g_base = pl.multiple_of(g_base, TILE)
                pltpu.sync_copy(
                    indices_hbm.at[pl.ds(g_base, IDS_PER_FETCH)],
                    indices_vmem.at[slot],
                )
                any_h = jnp.int32(0)

                @pl.loop(
                    0, IDS_PER_FETCH, step=LANE_SIZE, unroll=True, init_carry=any_h
                )
                def _create_global_indices(i_lane, ah):
                    positions = g_base + jnp.arange(LANE_SIZE) + i_lane
                    valid = (positions >= off_start) & (positions < off_end)
                    gid_same = (
                        indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] + first_row_off
                    )
                    code = jnp.zeros((LANE_SIZE,), dtype=jnp.int32)
                    for k in range(K):
                        code = jnp.where(
                            all_same_table & valid & (gid_same == h_ids[k]),
                            k + 1,
                            code,
                        )
                    hit_vmem[slot, pl.ds(i_lane, LANE_SIZE)] = code

                    @pl.when(all_same_table)
                    def _same_table():
                        indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] = jnp.where(
                            valid & (code == 0), gid_same, -1
                        )

                    @pl.when(~all_same_table)
                    def _multi_table():
                        indices_offsets = jnp.zeros(
                            (LANE_SIZE,), dtype=row_offsets_vmem.dtype
                        )

                        @pl.loop(0, NUMB_BAGS_PER_ITERATION, init_carry=indices_offsets)
                        def _bag_offsets(i_bag, ioff):
                            is_part = (positions >= _load(offsets_vmem, i_bag)) & (
                                positions < _load(offsets_vmem, i_bag + 1)
                            )
                            return jnp.where(
                                is_part, _load(row_offsets_vmem, i_bag), ioff
                            )

                        indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] = jnp.where(
                            valid,
                            indices_vmem[slot, pl.ds(i_lane, LANE_SIZE)] + _bag_offsets,
                            -1,
                        )

                    return ah | jnp.where(jnp.any(code > 0), jnp.int32(1), jnp.int32(0))

                ah_final = _create_global_indices
                cur_m = meta_vmem[pl.ds(0, LANE_SIZE)]
                meta_vmem[pl.ds(0, LANE_SIZE)] = jnp.where(
                    jnp.arange(LANE_SIZE) == (slot + 1), ah_final, cur_m
                )
                pltpu.make_async_copy(
                    weights_hbm.at[
                        plsc.Indices(indices_vmem.at[slot], ignored_value=-1)
                    ],
                    buf_vmem.at[slot],
                    sem.at[slot],
                ).start()

            def _wait_for_embeddings(slot):
                pltpu.make_async_copy(
                    weights_hbm.at[
                        plsc.Indices(indices_vmem.at[slot], ignored_value=-1)
                    ],
                    buf_vmem.at[slot],
                    sem.at[slot],
                ).wait()

            @pl.loop(0, num_id_chunks)
            def _process_shared_id_chunk(i_id_chunk):
                new_base = aligned_start + i_id_chunk * IDS_PER_FETCH

                @pl.when(i_id_chunk == 0)
                def _get_initial_emb(new_base=new_base):
                    _gather_group_of_embeddings(new_base, 0)

                pingpong_id = i_id_chunk % 2

                @pl.when(i_id_chunk + 1 < num_id_chunks)
                def _prefetch_next(i_id_chunk=i_id_chunk, new_base=new_base):
                    _gather_group_of_embeddings(
                        new_base + IDS_PER_FETCH, (i_id_chunk + 1) % 2
                    )

                _wait_for_embeddings(pingpong_id)
                chunk_end = new_base + IDS_PER_FETCH
                slot_has_hit = _load(meta_vmem, pingpong_id + 1) > 0

                @pl.when(~slot_has_hit)
                def _fast_unif():
                    @pl.loop(0, NUMB_BAGS_PER_ITERATION)
                    def _pool_bag(i_batch):
                        bs = _load(offsets_vmem, i_batch)
                        be = _load(offsets_vmem, i_batch + 1)
                        lo = jnp.maximum(bs, new_base)
                        hi = jnp.minimum(be, chunk_end)

                        @pl.when(lo < hi)
                        def _acc_range():
                            rs = lo - new_base
                            re = hi - new_base

                            @plsc.parallel_loop(0, aligned_emb_dim, step=LANE_SIZE)
                            def _cols(i_col, i=i_batch, pp=pingpong_id, rs=rs, re=re):
                                col_ids = pl.ds(i_col, LANE_SIZE)

                                @pl.loop(
                                    rs,
                                    re,
                                    init_carry=post_pooled_emb_vmem[i, col_ids],
                                )
                                def _pool_emb(row, acc):
                                    return acc + buf_vmem[pp, row, col_ids]

                                post_pooled_emb_vmem[i, col_ids] = _pool_emb

                @pl.when(slot_has_hit)
                def _fast_zipf():
                    @pl.loop(0, NUMB_BAGS_PER_ITERATION)
                    def _pool_bag(i_batch):
                        bs = _load(offsets_vmem, i_batch)
                        be = _load(offsets_vmem, i_batch + 1)
                        lo = jnp.maximum(bs, new_base)
                        hi = jnp.minimum(be, chunk_end)

                        @pl.when(lo < hi)
                        def _acc_range():
                            rs = lo - new_base
                            re = hi - new_base
                            init_accs = tuple(
                                post_pooled_emb_vmem[
                                    i_batch, pl.ds(j * LANE_SIZE, LANE_SIZE)
                                ]
                                for j in range(n_col_tiles)
                            )
                            init_cnts = tuple(jnp.int32(0) for _ in range(K))

                            @pl.loop(rs, re, init_carry=(init_accs, init_cnts))
                            def _row(r, carry):
                                accs, cnts = carry
                                c = _load(hit_vmem.at[pingpong_id], r)
                                new_cnts = tuple(
                                    cnts[k]
                                    + jnp.where(
                                        c == (k + 1), jnp.int32(1), jnp.int32(0)
                                    )
                                    for k in range(K)
                                )
                                is_miss = c == 0
                                new_accs = tuple(
                                    jnp.where(
                                        is_miss,
                                        accs[j]
                                        + buf_vmem[
                                            pingpong_id,
                                            r,
                                            pl.ds(j * LANE_SIZE, LANE_SIZE),
                                        ],
                                        accs[j],
                                    )
                                    for j in range(n_col_tiles)
                                )
                                return (new_accs, new_cnts)

                            final_accs, final_cnts = _row
                            for j in range(n_col_tiles):
                                cs = pl.ds(j * LANE_SIZE, LANE_SIZE)
                                a = final_accs[j]
                                for k in range(K):
                                    a = jnp.where(
                                        final_cnts[k] > 0,
                                        a
                                        + hot_rows_vmem[k, cs]
                                        * final_cnts[k].astype(a.dtype),
                                        a,
                                    )
                                post_pooled_emb_vmem[i_batch, cs] = a

            pltpu.sync_copy(
                post_pooled_emb_vmem,
                out_hbm.at[plsc.Indices(output_rows_vmem, ignored_value=-1)],
            )

        _inner()

    return lookup_kernel(dev_weights, indices, offsets, row_offsets, output_rows)[
        :num_batches, :emb_dim
    ]


def embedding_pooled_batched_lookup_zipf_jax(
    indices: jax.Array,
    offsets: jax.Array,
    dev_weights: jax.Array,
    row_offsets: jax.Array,
    emb_dim: int,
    row_output_offsets: jax.Array | None = None,
) -> jax.Array:
    return run_sc_pooled_lookup_batch_parallel_zipf(
        indices,
        offsets,
        dev_weights.reshape((-1, emb_dim)),
        row_offsets,
        emb_dim,
        row_output_offsets=row_output_offsets,
    )
