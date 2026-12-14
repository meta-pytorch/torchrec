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


@functools.partial(jax.jit, static_argnames=["batch_size"])
def segment_sum_csr_sc(  # noqa: C901
    batch_size: int,
    csr_seg: jax.Array,
    values: jax.Array,
) -> jax.Array:
    """
    Sum each segment/component inside an array.

    Args:
        batch_size (int): The batch-size to multiply the indices with
        csr_seg (jax.Array): one-dimensional array of input segment offsets.
        values (jax.Array): one-dimensional array of values to be summed.

    Returns:
        jax.Array: Summation of each segment of values, same size of csr_seg

    TODO: Improve this by removing the grab by plsc.Indices, and just do a separate tail handling component
          Consider doing an aligned DMA with closet multiple then doing plsc.Indices.
    TODO: Compute/memory optimization: While summing, grab the next set of indices
    """
    if values.shape[0] == 0:
        return jnp.zeros((len(csr_seg) - 1,), dtype=values.dtype)
    # Typical sparse-core subcore information
    sc = pltpu.get_tpu_info().sparse_core  # pyrefly: ignore [missing-attribute]
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,  # pyrefly: ignore [unexpected-keyword]
    )
    num_subcores = sc.num_cores * sc.num_subcores
    NL = 16
    CHUNK_LEN = 1024

    # Adaptive Split-K across subcores: when numb_segments < num_subcores (e.g. 1-2
    # huge UHM VBE segments), split each segment across multiple subcores so all
    # SparseCore subcores stay busy; when numb_segments >= num_subcores, 1 split/seg.
    numb_segments = len(csr_seg) - 1
    splits_per_seg = max(1, num_subcores // max(1, numb_segments))
    total_workers = numb_segments * splits_per_seg
    n_blocks = (total_workers + num_subcores - 1) // num_subcores

    csr_seg = jnp.repeat(csr_seg, NL)

    # Pad values on the right to a multiple of CHUNK_LEN so aligned slice DMAs stay in bounds.
    pad_right = (-values.shape[0]) % CHUNK_LEN
    if pad_right > 0:
        values = jnp.pad(values, (0, pad_right), constant_values=0)

    @pl.kernel(  # pyrefly: ignore [missing-attribute]
        out_type=jax.ShapeDtypeStruct((total_workers,), values.dtype),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            use_tc_tiling_on_sc=False,  # pyrefly: ignore [unexpected-keyword]
            needs_layout_passes=False,  # pyrefly: ignore [unexpected-keyword]
        ),
        scratch_types=[
            pltpu.VMEM((NL,), jnp.int32),
            pltpu.VMEM((2, CHUNK_LEN), values.dtype),
            pltpu.VMEM((NL,), values.dtype),
            pltpu.SemaphoreType.DMA((2,)),
        ],
        name="segment_sum_csr_sc",
        mesh=mesh,
    )
    def _kernel(
        csr_seg_hbm,
        values_hbm,
        sum_arr_out,
        csr_seg_vmem,
        values_vmem,
        summation_buffer_vmem,
        sem,
    ):
        @functools.partial(
            pltpu.emit_pipeline,
            grid=(n_blocks,),
        )
        def _inner():
            core_index = jax.lax.axis_index("c")
            subcore_in_core = jax.lax.axis_index("s")
            subcore_id = core_index * sc.num_subcores + subcore_in_core
            worker_id = pl.program_id(0) * num_subcores + subcore_id

            @pl.when(worker_id < total_workers)
            def _valid_worker():
                segment_id = worker_id // splits_per_seg
                split_id = worker_id % splits_per_seg

                segment_id_tile = pl.multiple_of(segment_id * NL, NL)
                pltpu.sync_copy(
                    csr_seg_hbm.at[pl.ds(segment_id_tile, NL)], csr_seg_vmem
                )
                start_id = csr_seg_vmem[...][0]

                next_id_tile = pl.multiple_of((segment_id + 1) * NL, NL)
                pltpu.sync_copy(csr_seg_hbm.at[pl.ds(next_id_tile, NL)], csr_seg_vmem)
                end_id = csr_seg_vmem[...][0]

                start_elem = start_id * batch_size
                end_elem = end_id * batch_size
                seg_len = jnp.maximum(end_elem - start_elem, 0)
                per_split = (seg_len + splits_per_seg - 1) // splits_per_seg
                lo = jnp.minimum(start_elem + split_id * per_split, end_elem)
                hi = jnp.minimum(lo + per_split, end_elem)

                first_chunk = lo // CHUNK_LEN
                last_chunk = (hi + CHUNK_LEN - 1) // CHUNK_LEN
                num_chunks = jnp.maximum(last_chunk - first_chunk, 0)

                summation_buffer_vmem[...] = jnp.zeros(
                    (NL,), dtype=summation_buffer_vmem.dtype
                )

                def _start_chunk(c, slot):
                    base = pl.multiple_of((first_chunk + c) * CHUNK_LEN, CHUNK_LEN)
                    pltpu.make_async_copy(
                        values_hbm.at[pl.ds(base, CHUNK_LEN)],
                        values_vmem.at[slot],
                        sem.at[slot],
                    ).start()

                def _wait_chunk(c, slot):
                    base = pl.multiple_of((first_chunk + c) * CHUNK_LEN, CHUNK_LEN)
                    pltpu.make_async_copy(
                        values_hbm.at[pl.ds(base, CHUNK_LEN)],
                        values_vmem.at[slot],
                        sem.at[slot],
                    ).wait()

                @pl.when(num_chunks > 0)
                def _run_chunks():
                    _start_chunk(0, 0)

                    @pl.loop(0, num_chunks)
                    def _chunk_loop(c):
                        cur_slot = c & 1
                        next_slot = cur_slot ^ 1

                        @pl.when(c + 1 < num_chunks)
                        def _prefetch():
                            _start_chunk(c + 1, next_slot)

                        _wait_chunk(c, cur_slot)
                        base = (first_chunk + c) * CHUNK_LEN
                        is_interior = (base >= lo) & (base + CHUNK_LEN <= hi)

                        @pl.when(is_interior)
                        def _sum_interior():
                            @pl.loop(
                                0,
                                CHUNK_LEN,
                                step=NL,
                                init_carry=summation_buffer_vmem[...],
                            )
                            def _acc_full(j, acc):
                                return acc + values_vmem[cur_slot, pl.ds(j, NL)]

                            summation_buffer_vmem[...] = _acc_full

                        @pl.when(~is_interior)
                        def _sum_boundary():
                            @pl.loop(
                                0,
                                CHUNK_LEN,
                                step=NL,
                                init_carry=summation_buffer_vmem[...],
                            )
                            def _acc_masked(j, acc):
                                pos = base + j + jnp.arange(NL, dtype=jnp.int32)
                                valid = (pos >= lo) & (pos < hi)
                                return acc + jnp.where(
                                    valid, values_vmem[cur_slot, pl.ds(j, NL)], 0
                                )

                            summation_buffer_vmem[...] = _acc_masked

                output = jnp.sum(summation_buffer_vmem[...])
                summation_buffer_vmem[...] = jnp.broadcast_to(output, (NL,))
                csr_seg_vmem[...] = jnp.where(
                    jnp.arange(NL, dtype=jnp.int32) == 0, worker_id, -1
                )
                pltpu.sync_copy(
                    summation_buffer_vmem,
                    sum_arr_out.at[plsc.Indices(csr_seg_vmem, ignored_value=-1)],
                )

        _inner()

    partials = _kernel(csr_seg, values)
    if splits_per_seg > 1:
        return jnp.sum(partials.reshape(numb_segments, splits_per_seg), axis=1)
    return partials
