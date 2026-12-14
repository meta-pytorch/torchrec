#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""
Example usage:

Buck2 (internal):
    buck2 run @fbcode//mode/opt fbcode//torchrec/distributed/benchmark:benchmark_comms -- \
        all_to_all_base --name=$(hg whereami | cut -c 1-10)

OSS (external):
    python -m torchrec.distributed.benchmark.benchmark_comms \
        all_to_all_base --name=$(git rev-parse --short HEAD || echo $USER)

see README.md for more details
"""

import logging
import threading
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.profiler import record_function
from torchrec.distributed.benchmark.base import (
    BenchFuncConfig,
    benchmark_func,
    cmd_conf,
)
from torchrec.distributed.collective_utils import create_on_rank_and_share_result
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    run_multi_process_func,
)
from torchrec.distributed.types import DeviceToHostTensorAwaitable

logger: logging.Logger = logging.getLogger(__name__)

# pyrefly: ignore[missing-argument]
_cc = cmd_conf()


#################################### util functions ####################################
def _compute(
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    x: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    a dummy compute function to simulate the GPU load for computing, all
    operations are on the GPU side, no need to block CPU operations
    """
    if x is None:
        x = torch.rand(dim, dim, device=ctx.device) - 0.5
    for _ in range(num_mul):
        x = F.normalize(x @ x) * 10
    x = torch.sigmoid(x).reshape(1, dim, dim) + ctx.rank
    return torch.concat([x] * num_concat)


def _validate(x: torch.Tensor, ctx: MultiProcessContext) -> torch.Tensor:
    """
    validate the correctness of the comms result, the validation is done on GPU
    returns a GPU tensor with a single boolean value, non-blocking on CPU
    """
    mixed_ranks = x.to(torch.int).reshape(ctx.world_size, -1)
    checks = torch.empty(ctx.world_size, dtype=torch.bool, device=ctx.device)
    for i in range(ctx.world_size):
        checks[i] = torch.all(mixed_ranks[i, :] == i)
    return torch.all(checks)


################################# framework components #################################
@dataclass
class CommsConfig(BenchFuncConfig):
    name: str = ""
    world_size: int = 2
    dim: int = 2048
    profile_dir: str = "."
    num_benchmarks: int = 2
    num_profiles: int = 2
    num_mul: int = 5
    num_concat: int = 100
    debug_mode: bool = False
    backend: str = "nccl"


# single-rank runner
def single_rank_runner(
    rank: int,
    world_size: int,
    arg: CommsConfig,
    bench_func: Callable[..., None],
) -> None:
    if arg.backend == "nccl":
        # Ensure GPUs are available and we have enough of them
        assert (
            torch.cuda.is_available() and torch.cuda.device_count() >= world_size
        ), "CUDA not available or insufficient GPUs for the requested world_size"

    arg.set_log_level()

    # debug mode only works with vscode for now.
    if arg.debug_mode:
        # pyrefly: ignore[missing-module-attribute]
        from fbvscode import attach_debugger

        attach_debugger()

    new_keys = {f.name for f in fields(type(arg))} - {
        f.name for f in fields(CommsConfig)
    }
    new_kwargs = {k: getattr(arg, k) for k in new_keys}
    func_name = getattr(bench_func, "__name__", arg.name)
    name: str = f"{func_name}_{arg.name}" if arg.name else func_name

    torch.autograd.set_detect_anomaly(True)
    with MultiProcessContext(
        rank=rank,
        world_size=world_size,
        backend=arg.backend,
        use_deterministic_algorithms=False,
    ) as ctx:
        # benchmarks that issue a second collective need a dedicated all-reduce
        # process group, created here inside the initialized MultiProcessContext
        if new_kwargs.pop("needs_ar_pg", False):
            new_kwargs["ar_pg"] = dist.new_group(ranks=list(range(ctx.world_size)))

        result = benchmark_func(
            bench_inputs=[],
            prof_inputs=[],
            benchmark_func_kwargs={
                "ctx": ctx,
                "dim": arg.dim,
                "num_mul": arg.num_mul,
                "num_concat": arg.num_concat,
            }
            | new_kwargs,
            func_to_benchmark=bench_func,
            rank=rank,
            # Input is empty, actual traffic is determined by the benchmark function
            sample_count=0,
            **arg.benchmark_func_kwargs(name=name),
        )

        if rank == 0:
            print(result)


def register_benchmark(
    config: type[CommsConfig],
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """
    Decorator factory: register a benchmark function with the CLI, bound to the
    given config class. The decorated function is the per-iteration benchmark and
    its name is the CLI subcommand. Define the config class first, then:

    @register_benchmark(AllToAllBaseConfig)
    def all_to_all_base(_batch_inputs, ..., ctx, async_op=False, **_kwargs): ...
    """

    def decorator(func: Callable[..., None]) -> Callable[..., None]:
        def dispatch(arg: CommsConfig) -> None:
            run_multi_process_func(
                func=single_rank_runner,
                world_size=arg.world_size,
                arg=arg,
                bench_func=func,
            )

        # CLI subcommand key = benchmark function name; the annotation must be the
        # concrete config subclass so cmd_conf builds its argparse from its fields
        dispatch.__name__ = func.__name__
        dispatch.__annotations__ = {"arg": config, "return": None}
        # pyrefly: ignore[missing-attribute]
        _cc.register(dispatch)
        return func

    return decorator


###################################### benchmarks ######################################


@dataclass
class AllToAllBaseConfig(CommsConfig):
    """
    run commands:
    1. sync (default): blocking all_to_all_single on a single stream
    > python -m torchrec.distributed.benchmark.benchmark_comms all_to_all_base \
        --name=sync

    2. async: async_op=True, the main stream waits via req.wait() before post-comms
    > python -m torchrec.distributed.benchmark.benchmark_comms all_to_all_base \
        --name=async \
        --async_op=True

    use case:
        benchmark all_to_all_single with and without async_op. With async_op the comms
        runs on a separate (comms) stream, non-blocking for the following main-stream
        ops, but the pre-allocated output is not valid until the comms is done (the
        pre-check fails); when a later op depends on the output, the caller must
        req.wait() so the main stream waits on the comms stream. Either way, the
        device-side validation result is read on the host via a non-blocking D2H copy
        gated by a CUDA event, so the host assertion only blocks until the value is
        actually available -- not on the whole comms.
        see https://github.com/meta-pytorch/torchrec/pull/3436 for more details
    """

    async_op: bool = False


# all_to_all_single on a single stream, sync or async
@register_benchmark(AllToAllBaseConfig)
def all_to_all_base(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    async_op: bool = False,
    **_kwargs: Dict[str, Any],
) -> None:
    with record_function("## pre-comms compute ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## all_to_all_single ##"):
        # use zeros instead of empty to make sure no previous data is used
        post_comms = torch.zeros_like(pre_comms)
        req = dist.all_to_all_single(
            output=post_comms,
            input=pre_comms,
            group=ctx.pg,
            async_op=async_op,
        )

    with record_function("## comms pre-check ##"):
        # in the async case this runs before the comms is done (a "pre-check");
        # in the sync case the (blocking) comms has completed so it is the real check.
        # this non-blocking copy to CPU triggers a device-to-host data transfer; since
        # it's issued from the device side, the CPU doesn't know when it finishes, so we
        # need a cuda event to mark completion before reading it on the host.
        pre_checks = _validate(post_comms, ctx).to("cpu", non_blocking=True)
        ev_d2h = torch.cuda.Event()
        ev_d2h.record()

    with record_function("## irrelevant compute ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    ev_d2h.synchronize()  # make sure the pre_checks is available from cpu side
    with record_function(f"## comms check and pre-check: {pre_checks} ##"):
        if async_op:
            # assertion fails without wait(): this wait() makes the main cuda stream
            # wait for the comms to finish before the post-comms compute
            assert req is not None
            req.wait()
        checks = _validate(post_comms, ctx).to("cpu", non_blocking=True)
        ev_d2h.record()  # record the device-to-host data transfer

    with record_function("## post-comms compute ##"):
        post_comms = _compute(
            dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx, x=post_comms[0]
        )

    with record_function("## assert ##"):
        # make sure the device-to-host data transfer is done before the assertion
        ev_d2h.synchronize()
        assert checks


@dataclass
class A2AAsyncTwiceConfig(CommsConfig):
    """
    run commands:
    > python -m torchrec.distributed.benchmark.benchmark_comms a2a_async_twice

    use case:
        model the data-dependent comms chain in TWRW output dist (intra-node
        reduce_scatter -> decode/convert -> cross-node all_to_all). The second a2a and
        the decode run on a side stream so the main stream's following compute
        (rw-lookup / dense forward) overlaps instead of blocking on req.wait(). The
        side stream's allocations inflate GPU reserved memory (the caching allocator
        reserves per-stream pools) -- the compute-overlap vs memory-footprint tradeoff.
        see https://github.com/meta-pytorch/torchrec/pull/3440 for more details
    """

    memory_snapshot: bool = True


# all_to_all_single with sync and single stream
@register_benchmark(A2AAsyncTwiceConfig)
def a2a_async_twice(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    **_kwargs: Dict[str, Any],
) -> None:
    with record_function("## pre-comms compute ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## pre-allocation ##"):
        # use zeros instead of empty to make sure no previous data used
        post_comms1 = torch.zeros_like(pre_comms)
        post_comms2 = torch.zeros_like(pre_comms)

    with record_function("## comms1 ##"):
        req1 = dist.all_to_all_single(
            output=post_comms1,
            input=pre_comms,
            group=ctx.pg,
            async_op=True,
        )

    with record_function("## comms1 pre-validation ##"):
        # pre-check is performed before comms' done
        pre_checks1 = _validate(post_comms1, ctx).to("cpu", non_blocking=True)
        # need this cuda.event to record the device-to-host data transfer
        ev_d2h = torch.cuda.Event()
        ev_d2h.record()

    with record_function("## comms2 ##"):
        side_stream = torch.cuda.Stream()
        post_comms2.record_stream(side_stream)
        with torch.cuda.stream(side_stream):
            assert req1 is not None
            req1.wait()  # let the side stream wait for comms1 to finish
            pre_comms = torch.sigmoid(post_comms1) + ctx.rank
            req2 = dist.all_to_all_single(
                output=post_comms2,
                input=pre_comms,
                group=ctx.pg,
                async_op=True,
            )

    with record_function("## irrelevant compute1 ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## comms2 pre-validation ##"):
        # pre-check is performed before comms' done, actually even before comms2 starts
        pre_checks2 = _validate(post_comms2, ctx).to("cpu", non_blocking=True)
        ev_d2h.record()  # record the device-to-host data transfer

    with record_function("## irrelevant compute2 ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    ev_d2h.synchronize()  # make sure the pre_checks is available from cpu side
    with record_function(f"## comms1 checks and pre-checks1 {pre_checks1} ##"):
        assert req1 is not None
        req1.wait()  # let the main stream wait for comms1 to finish
        checks1 = _validate(post_comms1, ctx).to("cpu", non_blocking=True)
    with record_function(f"## comms2 checks and pre-checks2 {pre_checks2} ##"):
        assert req2 is not None
        req2.wait()  # let the main stream wait for comms2 to finish
        checks2 = _validate(post_comms2, ctx).to("cpu", non_blocking=True)
        ev_d2h.record()  # record the device-to-host data transfer

    with record_function("## post-comms comput ##"):
        post_comms2 = _compute(
            dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx, x=post_comms2[0]
        )

    with record_function("## assert ##"):
        # again, make sure the device-to-host data transfer is done before the assertion
        ev_d2h.synchronize()
        assert checks1 and checks2


@dataclass
class SharedMemoryAcrossProcessConfig(CommsConfig):
    """
    run commands:
    > python -m torchrec.distributed.benchmark.benchmark_comms shared_memory_across_process

    use case:
        for read-only eval/inference, place the full embedding table in CPU shared
        memory (/dev/shm) once and let all ranks on the host map the same physical
        pages -- no sharding, no input/output dist, zero data copies (except one copy
        on the creator rank). Host-level embedding footprint stays the size of the full
        table regardless of rank count. Delegates to create_on_rank_and_share_result;
        CPU-only, same-host (pass an intra-node process group).
        see https://github.com/meta-pytorch/torchrec/pull/3810 for more details
    """

    memory_snapshot: bool = True


@register_benchmark(SharedMemoryAcrossProcessConfig)
def shared_memory_across_process(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    CPU shared memory benchmark: rank 0 creates a large CPU tensor in POSIX
    shared memory (/dev/shm) and shares the storage metadata with other ranks
    via a broadcast collective. Other ranks open the same shared memory region
    and access the tensor without any data copy.

    Both processes hold the mapping open simultaneously so you can verify
    from the host that only one copy of the data exists:
        ls -lh /dev/shm/torch_*
    """

    # Use (num_concat * dim, dim) to make the shared region large enough
    # to be clearly visible in /dev/shm.
    # Default: num_concat=100, dim=2048 => 100*2048*2048*4 bytes ≈ 1.6 GB
    shm_shape = (num_concat * dim, dim)

    assert ctx.pg is not None
    with record_function("## create and share tensor ##"):
        shared_tensor = create_on_rank_and_share_result(
            ctx.pg,
            0,
            creator=lambda: torch.full(shm_shape, fill_value=42.0, dtype=torch.float32),
            extractor=lambda t: [t],
            constructor=lambda ts: ts[0],  # pyrefly: ignore[bad-argument-type]
        )
        # Keep the tensor alive across benchmark iterations so the shared
        # memory file in /dev/shm is not cleaned up prematurely.
        # pyrefly: ignore[missing-attribute]
        shared_memory_across_process._shm_tensor = shared_tensor

    if ctx.rank != 0:
        with record_function(f"## rank-{ctx.rank}: validate shared data ##"):
            # pyrefly: ignore [no-matching-overload]
            assert torch.all(
                shared_tensor == 42.0
            ).item(), "Shared memory validation failed"
            logger.info(
                # pyrefly: ignore [missing-attribute]
                f"[rank-{ctx.rank}] validated shared tensor {list(shared_tensor.shape)}, "
                f"data_ptr matches rank 0's /dev/shm region"
            )


@dataclass
class MultiAsyncCommsConfig(CommsConfig):
    """
    run commands:
    > python -m torchrec.distributed.benchmark.benchmark_comms multi_async_comms

    use case:
        demonstrate two collectives (a2a + all_reduce) issued in different CPU-side
        order across two ranks, over two independent process groups (ctx.pg + ar_pg):
        rank 0 runs a2a then all_reduce, rank 1 runs them in the opposite order. Both
        ranks still complete correctly since each collective matches on its own group.
        see https://github.com/meta-pytorch/torchrec/pull/4149 for more details
    """

    # request a dedicated all-reduce process group (passed to func as ar_pg)
    needs_ar_pg: bool = True
    all_rank_traces: bool = True


@register_benchmark(MultiAsyncCommsConfig)
def multi_async_comms(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    ar_pg: dist.ProcessGroup | None = None,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Rank 0 and rank 1 issue two different collectives (a2a_single + all_reduce)
    in different CPU-side order. The a2a uses ctx.pg and the all_reduce uses
    a separate process group, so they have independent NCCL communicators.

    Rank 0: a2a → compute → all_reduce
    Rank 1: all_reduce → compute → a2a

    The two collectives operate on different-sized tensors
    (input_a: num_concat, input_b: num_concat*2).
    """
    with record_function("## setup ##"):
        rank = ctx.rank
        assert ar_pg is not None
        # Warm up the NCCL communicator so subsequent ops are truly async;
        # the first collective on a new pg blocks for ncclCommInitRank
        dist.barrier(group=ar_pg)

    with record_function("## pre-comms compute ##"):
        input_a = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)
        input_b = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat * 2, ctx=ctx)

    def do_a2a(
        input_tensor: torch.Tensor,
        label: str,
    ) -> tuple[torch.Tensor, dist.Work]:
        out = torch.zeros_like(input_tensor)
        with record_function(f"## rank {rank}: {label} ##"):
            req = dist.all_to_all_single(
                output=out,
                input=input_tensor,
                group=ctx.pg,
                async_op=True,
            )
        assert req is not None
        return out, req

    def do_all_reduce(
        input_tensor: torch.Tensor,
        label: str,
    ) -> tuple[torch.Tensor, dist.Work]:
        out = input_tensor.clone()
        with record_function(f"## rank {rank}: {label} ##"):
            req = dist.all_reduce(
                out,
                op=dist.ReduceOp.SUM,
                group=ar_pg,
                async_op=True,
            )
        return out, req

    if rank == 0:
        out_a, req_a = do_a2a(input_a, "a2a")
        with record_function("## irrelevant compute ##"):
            _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)
        out_b, req_b = do_all_reduce(input_b, "all_reduce")
    else:
        out_b, req_b = do_all_reduce(input_b, "all_reduce")
        with record_function("## irrelevant compute ##"):
            _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)
        out_a, req_a = do_a2a(input_a, "a2a")

    with record_function("## irrelevant compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## wait and validate ##"):
        req_a.wait()
        req_b.wait()
        checks_a = _validate(out_a, ctx)
        # all_reduce(SUM) of values from rank 0 in (0,1) and rank 1 in (1,2)
        # produces sums in (1,3), so int values >= 1
        checks_b = torch.all(out_b.to(torch.int) >= 1)
        checks = DeviceToHostTensorAwaitable(checks_a & checks_b)

    with record_function("## post-comms compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx, x=out_a[0])

    with record_function("## assert ##"):
        assert checks.item()


@dataclass
class SamePGAsyncA2ASyncAllReduceConfig(CommsConfig):
    """
    run commands:
    > python -m torchrec.distributed.benchmark.benchmark_comms \
        same_pg_async_a2a_sync_all_reduce

    use case:
        show the ordering between an async all_to_all_single and a synchronous
        all_reduce on the same process group, with independent compute between
        them. The profiler trace shows the compute overlapping the async a2a and
        whether the collectives overlap, while the logged completion state shows
        whether the all_reduce call waits for the earlier all-to-all on the CPU.
    """

    all_rank_traces: bool = True


@register_benchmark(SamePGAsyncA2ASyncAllReduceConfig)
def same_pg_async_a2a_sync_all_reduce(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Issue an async a2a, overlapping compute, and a sync all-reduce on ctx.pg,
    without an explicit wait between the collectives. Every rank must issue the
    collectives in this same order because they share one communicator.
    """
    with record_function("## pre-comms compute ##"):
        input_a = _compute(
            dim=dim,
            num_mul=num_mul,
            num_concat=num_concat,
            ctx=ctx,
        )
        input_b = _compute(
            dim=dim,
            num_mul=num_mul,
            num_concat=num_concat,
            ctx=ctx,
        )

    with record_function("## async a2a on shared pg ##"):
        out_a = torch.zeros_like(input_a)
        req_a = dist.all_to_all_single(
            output=out_a,
            input=input_a,
            group=ctx.pg,
            async_op=True,
        )
        assert req_a is not None

    with record_function("## compute overlapping async a2a ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## sync all_reduce on shared pg ##"):
        dist.all_reduce(
            input_b,
            op=dist.ReduceOp.SUM,
            group=ctx.pg,
            async_op=False,
        )

    with record_function("## a2a completion probe after sync all_reduce ##"):
        a2a_completed_after_all_reduce = req_a.is_completed()

    with record_function("## wait and validate ##"):
        req_a.wait()
        checks_a = _validate(out_a, ctx)
        expected_sum = ctx.world_size * (ctx.world_size - 1) // 2
        checks_b = torch.all(input_b.to(torch.int) >= expected_sum)
        checks = DeviceToHostTensorAwaitable(checks_a & checks_b)

    with record_function(
        f"## async a2a completed when sync all_reduce returned: "
        f"{a2a_completed_after_all_reduce} ##"
    ):
        logger.info(
            f"[rank-{ctx.rank}] async a2a completed when sync all_reduce returned: "
            f"{a2a_completed_after_all_reduce}"
        )

    with record_function("## assert ##"):
        assert checks.item()


@dataclass
class CompetingCommsConfig(CommsConfig):
    """
    run commands:
    1. default: a2a and all_reduce compete freely on separate streams
    > python -m torchrec.distributed.benchmark.benchmark_comms competing_comms

    2. wait for comm1: stream_b waits for the a2a before issuing the all_reduce
    > python -m torchrec.distributed.benchmark.benchmark_comms competing_comms \
        --name=serialized \
        --serialized=True

    use case:
        collectives on different process groups have independent NCCL communicators, so
        two of them issued concurrently genuinely compete for NVLink bandwidth (e.g.
        sparse-dist a2a overlapping with dense-grad all_reduce). This runs a2a on
        stream_a and all_reduce on stream_b (separate PGs). With serialized=True,
        stream_b calls req_a.wait() before issuing the all_reduce, serializing the two
        so each gets full bandwidth -- without blocking the CPU or main stream (only the
        side stream waits). Compare against the default (free overlap) to see the
        contention vs serialization tradeoff.
        see https://github.com/meta-pytorch/torchrec/pull/4251 for more details
    """

    serialized: bool = False
    all_rank_traces: bool = True
    # request a dedicated all-reduce process group (passed to func as ar_pg)
    needs_ar_pg: bool = True


@register_benchmark(CompetingCommsConfig)
def competing_comms(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    serialized: bool = False,
    ar_pg: dist.ProcessGroup | None = None,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Two collectives (a2a on pg1, all_reduce on pg2) on separate streams
    with independent NCCL communicators. When serialized=False (default),
    both comms compete freely. When serialized=True, stream_b waits
    for comm1 to finish before issuing comm2.
    """
    with record_function("## setup ##"):
        main_stream = torch.cuda.current_stream()
        stream_a = torch.cuda.Stream()
        stream_b = torch.cuda.Stream()
        assert ar_pg is not None
        dist.barrier(group=ar_pg)

    with record_function("## pre-comms compute ##"):
        input_a = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)
        input_b = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat * 2, ctx=ctx)

    with record_function("## comm1: a2a on stream_a ##"):
        out_a = torch.zeros_like(input_a)
        out_a.record_stream(stream_a)
        with torch.cuda.stream(stream_a):
            stream_a.wait_stream(main_stream)
            req_a = dist.all_to_all_single(
                output=out_a,
                input=input_a,
                group=ctx.pg,
                async_op=True,
            )
            assert req_a is not None

    with record_function("## comm2: all_reduce on stream_b ##"):
        out_b = input_b.clone()
        out_b.record_stream(stream_b)
        with torch.cuda.stream(stream_b):
            if serialized:
                assert req_a is not None
                req_a.wait()
            stream_b.wait_stream(main_stream)
            req_b = dist.all_reduce(
                out_b,
                op=dist.ReduceOp.SUM,
                group=ar_pg,
                async_op=True,
            )
            assert req_b is not None

    with record_function("## irrelevant compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## wait and validate ##"):
        assert req_a is not None
        assert req_b is not None
        req_a.wait()
        req_b.wait()
        main_stream.wait_stream(stream_a)
        main_stream.wait_stream(stream_b)
        checks_a = _validate(out_a, ctx)
        checks_b = torch.all(out_b.to(torch.int) >= 1)
        checks = DeviceToHostTensorAwaitable(checks_a & checks_b)

    with record_function("## post-comms compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx, x=out_a[0])

    with record_function("## assert ##"):
        assert checks.item()


@dataclass
class TolistOverlapCommsConfig(CommsConfig):
    """
    run commands:
    > python -m torchrec.distributed.benchmark.benchmark_comms tolist_overlap_comms

    use case:
        probe how .tolist() (a CPU-blocking D2H sync) interacts with in-flight async
        comms across streams, used to investigate an AMD NCCL hang. .tolist() only
        blocks the CPU thread; it should not stall comms already enqueued on other
        streams -- which holds on NVIDIA, and on AMD too once the streams stay separate.
        The real divergence is comm-stream allocation: on AMD a side stream can collapse
        into the main stream, serializing comm+compute and making .tolist() appear to
        wait on the comms (a device-wide sync that was never issued). So .tolist() is
        not the root cause; the AMD side-stream collapse is.
        see https://github.com/meta-pytorch/torchrec/pull/4299 for more details
    """

    num_comms_rounds: int = 5


@register_benchmark(TolistOverlapCommsConfig)
def tolist_overlap_comms(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    num_comms_rounds: int = 5,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Test whether .tolist() on AMD waits for in-flight async comms to complete.

    Two .tolist() calls for comparison:
    1. On comms stream: comms launched (async_op) -> compute -> .tolist()
       while comms are still in flight. On AMD this may block until comms
       finish; on NVIDIA it should only wait for the compute D2H.
    2. On main stream: after comms are waited -> compute -> .tolist()
       This should be fast on both platforms since no comms are in flight.
    """
    with record_function("## setup ##"):
        main_stream = torch.cuda.current_stream()
        comms_stream = torch.cuda.Stream()

    with record_function("## pre-comms compute ##"):
        pre_comms = _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## comms stream: async comms + tolist during comms ##"):
        post_comms = torch.zeros_like(pre_comms)
        post_comms.record_stream(comms_stream)
        with torch.cuda.stream(comms_stream):
            comms_stream.wait_stream(main_stream)
            requests = [
                dist.all_to_all_single(
                    output=post_comms,
                    input=pre_comms,
                    group=ctx.pg,
                    async_op=True,
                )
                for _ in range(num_comms_rounds)
            ]
            compute_result1 = _compute(
                dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx
            )
            _ = compute_result1[0][0].tolist()

            for req in requests:
                assert req is not None
                req.wait()

    with record_function("## tolist after comms (no in-flight comms) ##"):
        compute_result2 = _compute(dim=dim, num_mul=1, num_concat=1, ctx=ctx)
        _ = compute_result2[0][0].tolist()

    with record_function("## irrelevant compute ##"):
        _compute(dim=dim, num_mul=1, num_concat=1, ctx=ctx)

    with record_function("## wait and validate ##"):
        for req in requests:
            assert req is not None
            req.wait()
        main_stream.wait_stream(comms_stream)
        checks = DeviceToHostTensorAwaitable(_validate(post_comms, ctx))

    with record_function("## post-comms compute ##"):
        _compute(
            dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx, x=post_comms[0]
        )

    with record_function("## assert ##"):
        assert checks.item()


@dataclass
class CudaEventWaitConfig(CommsConfig):
    """
    run commands:
    1. blocking (default): Event.synchronize() sleeps the calling thread, leaving
       the CPU core free for the side thread
    > python -m torchrec.distributed.benchmark.benchmark_comms cuda_event_wait \
        --name=blocking

    2. spin: the default cuda Event busy-waits inside synchronize(), burning a
       CPU core that contends with the side thread
    > python -m torchrec.distributed.benchmark.benchmark_comms cuda_event_wait \
        --name=spin \
        --blocking=False

    use case:
        measure how a blocking vs busy-waiting cuda Event.synchronize() affects a
        concurrent CPU-side workload. Compare the ## side-thread matmul ## slice
        of the two runs in the chrome trace.
    """

    blocking: bool = True
    num_profiles: int = 10
    # capture the raw Python side thread in the chrome trace
    profile_all_threads: bool = True


@register_benchmark(CudaEventWaitConfig)
def cuda_event_wait(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    blocking: bool = True,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Measure how a blocking vs busy-waiting cuda Event.synchronize() affects a
    concurrent CPU-side workload.

    A long-running GPU kernel is launched on the main stream and an event is
    recorded right after it. Just before the main thread waits on the event, a
    side CPU thread starts running pure-CPU matmuls. The main thread then waits
    on the event:

      - blocking=True:  torch.cuda.Event(blocking=True) maps to
                        cudaEventBlockingSync, so Event.synchronize() puts the
                        calling thread to sleep on an OS primitive, leaving the
                        CPU core free for the side thread.
      - blocking=False: the default event busy-waits (spins) inside
                        cudaEventSynchronize, burning a full CPU core that
                        contends with the side thread.

    The GIL is released both during synchronize() and during the matmuls, so
    the contention being measured is purely for CPU cores. The side thread runs
    a fixed number of matmuls wrapped in a single ## side-thread matmul ##
    slice; under the spin variant (blocking=False) that slice is longer because
    the spin steals a CPU core. Compare the slice of the blocking and spin runs
    in the trace.

    The side thread is a raw Python thread, which is invisible to the default
    profiler (it installs RecordFunction callbacks thread-locally). The runner
    sets ``profile_all_threads=True`` for this benchmark so the profiler uses
    global callbacks and the side thread's slice appears in the chrome trace.

    Tip: to amplify the effect, constrain the cores available to the process
    (e.g. ``taskset -c 0-1``).
    """
    # cpu_mat_dim and n_side_matmuls set the side thread's total run time, which
    # should outlast the event wait so the contention spans the whole wait.
    cpu_mat_dim = 512
    n_side_matmuls = 1000

    with record_function("## setup ##"):
        # single-threaded CPU matmul, so the side thread maps to ~1 core and the
        # event-wait spin clearly steals cycles from it
        prev_num_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        a = torch.rand(cpu_mat_dim, cpu_mat_dim)
        b = torch.rand(cpu_mat_dim, cpu_mat_dim)
        start_gate = threading.Event()

    def _side_compute() -> None:
        c = a
        start_gate.wait()
        # The whole loop is one slice. It shows on the side thread's row only
        # because the runner sets profile_all_threads=True (global callbacks);
        # under the default thread-local profiler a raw Python thread fires no
        # callbacks and is invisible.
        with record_function("## side-thread matmul ##"):
            for _ in range(n_side_matmuls):
                c = a @ b  # recompute (no accumulation) so values stay bounded
        _ = float(c.sum())  # touch the result so it isn't optimized away

    with record_function("## launch long-running GPU kernel ##"):
        # A few LARGE matmuls (one kernel launch each) keep the GPU busy for a
        # long wall-clock time so the event wait is the long pole. Avoid many
        # small kernels (e.g. a long F.normalize chain): the CPU enqueues them
        # faster than the GPU drains, overflowing the launch queue ("Command
        # Buffer Full"), which stalls the CPU on launch instead of on the event.
        # Bump gpu_mat_dim / gpu_iters if the wait is too short to overlap with
        # the side-thread compute.
        gpu_mat_dim = 8192
        gpu_iters = 50
        g_a = torch.rand(gpu_mat_dim, gpu_mat_dim, device=ctx.device)
        # small-magnitude operand keeps repeated matmul from overflowing to inf
        g_b = (torch.rand(gpu_mat_dim, gpu_mat_dim, device=ctx.device) - 0.5) * 0.01
        g_out = torch.empty_like(g_a)
        for _ in range(gpu_iters):
            torch.mm(g_a, g_b, out=g_out)
            g_a, g_out = g_out, g_a

    with record_function("## record event ##"):
        ev = torch.cuda.Event(blocking=blocking)
        ev.record()

    with record_function("## start side thread ##"):
        side_thread = threading.Thread(target=_side_compute, name="side_compute")
        side_thread.start()
        # release the side thread just before the main thread waits on the event
        start_gate.set()

    with record_function(f"## event.synchronize(blocking={blocking}) ##"):
        ev.synchronize()

    with record_function("## join side thread ##"):
        side_thread.join()

    with record_function("## report ##"):
        torch.set_num_threads(prev_num_threads)
        logger.info(
            f"[rank-{ctx.rank}] blocking={blocking}: side thread ran "
            f"{n_side_matmuls} matmuls ({cpu_mat_dim}x{cpu_mat_dim}); compare the "
            f"## side-thread matmul ## slices against the spin variant in the trace"
        )


@dataclass
class P2PConfig(CommsConfig):
    """
    run commands:
    1. default: async isend + async irecv, everything on the main stream
    > python -m torchrec.distributed.benchmark.benchmark_comms p2p_comm_buffer

    2. larger buffer: sweep the transfer size to see the buffer-size effect
    > python -m torchrec.distributed.benchmark.benchmark_comms p2p_comm_buffer \
        --name=64mb \
        --size_mb=64

    use case:
        probe NCCL point-to-point execution order and buffer-size sensitivity. Both
        ranks send to and recv from each other on a single communicator (ctx.pg) with
        everything on the main stream, but only rank 0 runs a heavy pre-comms compute
        before firing, so rank 1 posts its send/recv early and idles until rank 0 catches
        up -- the trace shows how NCCL orders the two matching transfers under that skew.
        Both the send and the recv are async (isend/irecv), issued back-to-back on the
        main stream and joined later via req.wait(), so the CPU posts both and the
        following main-stream compute without blocking on either. Compare across --size_mb
        to see the buffer-size effect: small (eager-protocol) payloads complete without the
        peer's matching op posted yet, while large (rendezvous) payloads depend on the
        execution order across ranks (all_rank_traces captures both ranks).
    """

    # point-to-point buffer size in MiB (float32 payload)
    size_mb: float = 4
    all_rank_traces: bool = True


# bidirectional point-to-point exchange between 2 ranks
@register_benchmark(P2PConfig)
def p2p_comm_buffer(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    size_mb: float,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Rank 0 and rank 1 exchange a buffer: each sends a tensor filled with its own
    rank id to the peer and receives the peer's. Only rank 0 runs a heavy
    pre-comms compute, so the two ranks arrive at the P2P at different times.

    One communicator (ctx.pg), everything on the main stream. The async send
    (isend) and async recv (irecv) are issued back-to-back so they serialize on
    the single communicator -- no concurrent multi-stream use of one communicator
    (that corrupts its channel state -> illegal memory access). Both are async, so
    the CPU posts them and the following main-stream compute without blocking; both
    are joined later via req.wait().
    """
    assert ctx.world_size == 2, "p2p_comm_buffer requires exactly 2 ranks"
    rank = ctx.rank
    peer = 1 - rank
    numel = max(1, int(size_mb * 1024 * 1024) // 4)

    with record_function("## setup ##"):
        # send buffer carries this rank's id; recv buffer starts at -1 so an
        # incomplete transfer fails the peer-id validation below
        send_buf = torch.full((numel,), float(rank), device=ctx.device)
        recv_buf = torch.full((numel,), -1.0, device=ctx.device)

    # NCCL brings up each P2P connection lazily on first use, via a two-sided
    # handshake that exchanges the ring-buffer / IPC handles the sender writes into
    # and the receiver drains -- no bytes move until it completes. If the symmetric
    # isend/irecv below were the first use, both ranks would send first and each
    # rank's setup would wait on the peer's not-yet-reached recv: a first-use cycle
    # that hangs (size-independent -- it's connection setup, not bandwidth). One
    # matched send/recv here brings a connection up first, which breaks the cycle
    # (the peer's later isend then returns immediately, so it reaches the recv that
    # completes the other direction) and the exchange below runs on an established
    # link.
    with record_function("## P2P comm lazy init ##"):
        seed = torch.empty(1, device=ctx.device)
        if rank == 0:
            dist.recv(seed, src=peer, group=ctx.pg)  # 1->0
        else:
            dist.send(seed, dst=peer, group=ctx.pg)  # 1->0

    # only rank 0 has heavy compute before firing, creating the arrival skew
    if rank == 0:
        with record_function("## pre-comms compute ##"):
            _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## async send ##"):
        send_req = dist.isend(send_buf, dst=peer, group=ctx.pg)

    with record_function("## async recv ##"):
        recv_req = dist.irecv(recv_buf, src=peer, group=ctx.pg)

    with record_function("## irrelevant compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## wait and validate ##"):
        assert send_req is not None and recv_req is not None
        recv_req.wait()
        send_req.wait()
        checks = DeviceToHostTensorAwaitable(torch.all(recv_buf.to(torch.int) == peer))

    with record_function("## post-comms compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## assert ##"):
        assert checks.item()


@dataclass
class P2PBatchConfig(CommsConfig):
    """
    run commands:
    1. default: batched bidirectional P2P via batch_isend_irecv
    > python -m torchrec.distributed.benchmark.benchmark_comms p2p_batch_comms

    2. larger buffer: sweep the transfer size to see the buffer-size effect
    > python -m torchrec.distributed.benchmark.benchmark_comms p2p_batch_comms \
        --name=64mb \
        --size_mb=64

    use case:
        2-rank bidirectional exchange of three buffers each way (two of size_mb, one of
        half that -- 2 equal, 1 different), submitted together as one P2POp list of 3
        isends + 3 irecvs through batch_isend_irecv, which wraps them all in a single
        ncclGroupStart/End. Grouping makes the matching send/recv co-resident, so --
        unlike the separate isend/irecv in p2p_comm_buffer -- it needs no manual seed and
        no ordering trick: the first-use P2P connection is brought up inside the group.
        Compare against p2p_comm_buffer to see the batched-vs-separate tradeoff, and sweep
        --size_mb for the buffer-size effect (all_rank_traces captures both ranks).
    """

    # point-to-point buffer size in MiB (float32 payload)
    size_mb: float = 4
    all_rank_traces: bool = True


# bidirectional point-to-point exchange between 2 ranks via batch_isend_irecv
@register_benchmark(P2PBatchConfig)
def p2p_batch_comms(
    _batch_inputs: List[Dict[str, Any]],
    dim: int,
    num_mul: int,
    num_concat: int,
    ctx: MultiProcessContext,
    size_mb: float,
    **_kwargs: Dict[str, Any],
) -> None:
    """
    Rank 0 and rank 1 exchange three buffers with a single batch_isend_irecv over
    a P2POp list of 3 isends + 3 irecvs (two buffers of size_mb, one of half that
    -- 2 equal, 1 different). batch_isend_irecv coalesces every op into one
    ncclGroupStart/End, so all matching send/recv are co-resident and the first-use
    P2P connection comes up inside the group -- no seed needed (cf. p2p_comm_buffer,
    whose separate isend/irecv require a seeding send/recv). Only rank 0 runs a
    heavy pre-comms compute, so the ranks reach the P2P skewed.
    """
    assert ctx.world_size == 2, "p2p_batch_comms requires exactly 2 ranks"
    rank = ctx.rank
    peer = 1 - rank
    numel = max(1, int(size_mb * 1024 * 1024) // 4)
    # 3 transfers each way: two of size_mb, one of half that (2 equal, 1 different)
    sizes = [numel, numel, max(1, numel // 2)]

    with record_function("## setup ##"):
        # send buffers carry this rank's id; recv buffers start at -1 so an
        # incomplete transfer fails the peer-id validation below
        send_bufs = [torch.full((n,), float(rank), device=ctx.device) for n in sizes]
        recv_bufs = [torch.full((n,), -1.0, device=ctx.device) for n in sizes]

    # only rank 0 has heavy compute before firing, creating the arrival skew
    if rank == 0:
        with record_function("## pre-comms compute ##"):
            _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## batch_isend_irecv ##"):
        p2p_op_list = [
            dist.P2POp(dist.isend, buf, peer, group=ctx.pg) for buf in send_bufs
        ] + [dist.P2POp(dist.irecv, buf, peer, group=ctx.pg) for buf in recv_bufs]
        reqs = dist.batch_isend_irecv(p2p_op_list)

    with record_function("## irrelevant compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## wait and validate ##"):
        for req in reqs:
            req.wait()
        checks = DeviceToHostTensorAwaitable(
            torch.stack(
                [torch.all(buf.to(torch.int) == peer) for buf in recv_bufs]
            ).all()
        )

    with record_function("## post-comms compute ##"):
        _compute(dim=dim, num_mul=num_mul, num_concat=num_concat, ctx=ctx)

    with record_function("## assert ##"):
        assert checks.item()


if __name__ == "__main__":
    # pyrefly: ignore[missing-attribute]
    _cc.main()
