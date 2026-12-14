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
from torchrec.experimental.torch_tpu.pallas import associative_scan


@functools.partial(jax.jit, static_argnames=("permuted_lengths_sum",))
def permute_1d_sparse_data_indices_jax(
    permute: jax.Array,
    lengths: jax.Array,
    permuted_lengths_sum: int,  # Total length of the output
) -> tuple[jax.Array, jax.Array]:
    permute = permute.astype(jnp.int32)
    permuted_lengths = lengths[permute]
    input_offsets = associative_scan.complete_cumsum_jax(lengths)
    output_offsets = associative_scan.complete_cumsum_jax(permuted_lengths)
    source_offsets = input_offsets[permute] - output_offsets[:-1]
    source_indices = jnp.arange(permuted_lengths_sum, dtype=jnp.int32) + jnp.repeat(
        source_offsets,
        permuted_lengths,
        total_repeat_length=permuted_lengths_sum,
    )
    return permuted_lengths, source_indices


@functools.partial(jax.jit, static_argnames=("permuted_lengths_sum",))
def permute_1d_sparse_data_jax(
    permute: jax.Array,
    lengths: jax.Array,
    values: jax.Array,
    weights: jax.Array | None,
    permuted_lengths_sum: int,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Permute variable-length segments of values and optional weights."""
    permuted_lengths, source_indices = permute_1d_sparse_data_indices_jax(
        permute, lengths, permuted_lengths_sum
    )
    return (
        permuted_lengths,
        values[source_indices],
        None if weights is None else weights[source_indices],
    )


@functools.partial(jax.jit, static_argnames=["permuted_lengths_sum"])
def permute_1d_sparse_data_sc(  # noqa: C901
    permute: jax.Array,
    lengths: jax.Array,
    indices: jax.Array,
    weights: jax.Array | None,
    permuted_lengths_sum: int | None,
) -> tuple[jax.Array, jax.Array]:
    """
    Permute variable-length segments of values.

    Args:
        permute (jax.Array): input segment indices in output order. Indices
            may be repeated to duplicate segments.
        lengths (jax.Array): one-dimensional array of input segment lengths.
        indices (jax.Array): one-dimensional array of concatenated input values.
        weights (Optional[jax.Array]): optional weights. Only ``None`` is
            currently supported.
        permuted_lengths_sum (Optional[int]): total number of output values.
            Must be supplied as a static integer.

    Returns:
        Tuple[jax.Array, jax.Array]: permuted segment lengths and concatenated
            values.

    """
    if weights is not None:
        raise NotImplementedError("Permuting weights is not added yet")
    if permuted_lengths_sum is None:
        raise ValueError("Pallas requires a static permuted_lengths_sum")

    # TODO: Test support for int64, or look into adding overflow condition outside.
    lengths = lengths.astype(jnp.int32)
    if permuted_lengths_sum == 0:
        return lengths[permute], jnp.empty((0,), dtype=indices.dtype)

    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores
    NL = 16
    # dma_granule_size_bytes is the size of one SparseCore DMA transfer, e.g. 64
    ALIGN = max(NL, sc.dma_granule_size_bytes // indices.dtype.itemsize)
    average_length = (permuted_lengths_sum + permute.size - 1) // permute.size
    # 1024 is the chosen cap
    ID_TILE = min(1024, max(ALIGN, 1 << (average_length - 1).bit_length()))
    permuted_lengths = lengths[permute]
    input_offsets = associative_scan.complete_cumsum_jax(lengths)
    output_offsets = associative_scan.complete_cumsum_jax(permuted_lengths)
    # Each metadata row occupies one 64-byte DMA granule.
    metadata = jnp.stack(
        (input_offsets[permute], permuted_lengths, output_offsets[:-1]), axis=1
    )
    metadata = jnp.pad(metadata, ((0, 0), (0, NL - 3))).reshape(-1)
    # Remainder reads can span a full tile plus the alignment granule.
    indices = jnp.pad(indices, (0, (-indices.size) % ALIGN + ID_TILE + ALIGN))
    numb_bags = permute.size
    n_blocks = (numb_bags + num_subcores - 1) // num_subcores

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=jax.ShapeDtypeStruct((permuted_lengths_sum,), indices.dtype),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((NL,), jnp.int32),
            pltpu.VMEM((2, ID_TILE + ALIGN), indices.dtype),
            pltpu.VMEM((NL,), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        name="permute_1d_sparse_data_sc",
        mesh=mesh,
    )
    def _kernel(
        metadata_hbm, values_hbm, output_hbm, meta, buffer, pointers, semaphore
    ):
        @functools.partial(pltpu.emit_pipeline, grid=(n_blocks,))
        def _inner():
            subcore_id = jax.lax.axis_index("c") * sc.num_subcores + jax.lax.axis_index(
                "s"
            )
            segment = pl.program_id(0) * num_subcores + subcore_id

            @pl.when(segment < numb_bags)
            def _segment():
                pltpu.sync_copy(
                    metadata_hbm.at[pl.ds(pl.multiple_of(segment * NL, NL), NL)], meta
                )
                metadata_values = meta[...]
                input_start, size, output_start = (
                    metadata_values[0],
                    metadata_values[1],
                    metadata_values[2],
                )
                lanes = jnp.arange(NL, dtype=jnp.int32)
                prefix = jnp.minimum((-output_start) % ALIGN, size)
                remaining = size - prefix
                full_chunks = remaining // ID_TILE

                def edge(local_start, count):
                    # Copies count values from one segment's input to its output
                    # local_start is offset within the segment
                    # count is how many values to copy
                    @pl.loop(0, (count + NL - 1) // NL)
                    def _edge_block(block):
                        # Grab which indices to grab
                        local = block * NL + lanes
                        pointers[...] = jnp.where(
                            local < count, input_start + local_start + local, -1
                        )
                        # Copy the indices required from HBM to VMEM
                        pltpu.sync_copy(
                            values_hbm.at[plsc.Indices(pointers, ignored_value=-1)],
                            buffer.at[0, pl.ds(0, NL)],
                        )
                        # Calculate the indices for output segment, rest get -1
                        pointers[...] = jnp.where(
                            local < count, output_start + local_start + local, -1
                        )

                        # Copy the indices to hte output
                        pltpu.sync_copy(
                            buffer.at[0, pl.ds(0, NL)],
                            output_hbm.at[plsc.Indices(pointers, ignored_value=-1)],
                        )

                edge(0, prefix)
                source_start = input_start + prefix
                aligned_source = (source_start // ALIGN) * ALIGN
                head = source_start - aligned_source

                def transfer(chunk, slot):
                    return pltpu.make_async_copy(
                        values_hbm.at[
                            pl.ds(
                                pl.multiple_of(aligned_source + chunk * ID_TILE, ALIGN),
                                ID_TILE + ALIGN,
                            )
                        ],
                        buffer.at[slot],
                        semaphore.at[slot],
                    )

                @pl.when(full_chunks > 0)
                def _copy_bulk_tiles():
                    transfer(0, 0).start()

                    @pl.loop(0, full_chunks)
                    def _process_tile(i_tile):
                        pingpong_id = i_tile % 2
                        next_pingpong_id = (i_tile + 1) % 2

                        @pl.when(i_tile + 1 < full_chunks)
                        def _prefetch_next_tile():
                            transfer(i_tile + 1, next_pingpong_id).start()

                        transfer(i_tile, pingpong_id).wait()

                        # Shifting down in place preserves subsequent source granules.
                        @pl.when(head != 0)
                        def _shift_full():
                            for block in range(ID_TILE // NL):
                                buffer[pingpong_id, pl.ds(block * NL, NL)] = (
                                    plsc.load_gather(
                                        buffer.at[pingpong_id],
                                        (head + block * NL + lanes,),
                                    )
                                )

                        pltpu.sync_copy(
                            buffer.at[pingpong_id, pl.ds(0, ID_TILE)],
                            output_hbm.at[
                                pl.ds(
                                    pl.multiple_of(
                                        output_start + prefix + i_tile * ID_TILE, ALIGN
                                    ),
                                    ID_TILE,
                                )
                            ],
                        )

                tail_count = remaining % ID_TILE
                tail_start = prefix + full_chunks * ID_TILE

                # Runs at the end of each output segment
                @pl.when(tail_count >= ALIGN)
                def _copy_tail_end():
                    transfer(full_chunks, 0).start()
                    transfer(full_chunks, 0).wait()

                    @pl.when(head != 0)
                    def _shift_tail():
                        @pl.loop(0, ((tail_count // ALIGN) * ALIGN) // NL)
                        def _shift(block):
                            offset = block * NL
                            buffer[0, pl.ds(pl.multiple_of(offset, NL), NL)] = (
                                plsc.load_gather(buffer.at[0], (head + offset + lanes,))
                            )

                    for exponent in range(
                        ID_TILE.bit_length() - 2, ALIGN.bit_length() - 2, -1
                    ):
                        block_size = 1 << exponent

                        @pl.when((tail_count // block_size) % 2 == 1)
                        def _copy_word(block_size=block_size):
                            offset = (tail_count // (2 * block_size)) * (2 * block_size)
                            pltpu.sync_copy(
                                buffer.at[
                                    0, pl.ds(pl.multiple_of(offset, NL), block_size)
                                ],
                                output_hbm.at[
                                    pl.ds(
                                        pl.multiple_of(
                                            output_start + tail_start + offset, ALIGN
                                        ),
                                        block_size,
                                    )
                                ],
                            )

                tail_words = (tail_count // ALIGN) * ALIGN
                edge(tail_start + tail_words, tail_count % ALIGN)

        _inner()

    out = _kernel(metadata, indices)
    total_valid = output_offsets[-1]
    out = jnp.where(
        jnp.arange(permuted_lengths_sum, dtype=jnp.int32) < total_valid,
        out,
        jnp.zeros((), dtype=out.dtype),
    )
    return permuted_lengths, out


@jax.jit
def permute_1d_sparse_data_backward_sc(
    grad_output: jax.Array,
    permute: jax.Array,
    permuted_lengths: jax.Array,
) -> jax.Array:
    """Undo a full segment permutation using the forward SparseCore kernel.

    ``permute`` must select every input segment exactly once.
    """
    inverse_permute = jnp.argsort(permute).astype(jnp.int32)
    _, grad_input = permute_1d_sparse_data_sc(
        permute=inverse_permute,
        lengths=permuted_lengths,
        indices=grad_output,
        weights=None,
        permuted_lengths_sum=grad_output.size,
    )
    return grad_input
