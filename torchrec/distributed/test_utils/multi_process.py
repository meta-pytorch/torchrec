#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

#!/usr/bin/env python3

import functools
import logging
import multiprocessing
import os
import sys
import threading
import traceback
import unittest
from multiprocessing.pool import Pool
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.distributed as dist
from torchrec.distributed import comm as _comm
from torchrec.test_utils import (
    get_free_port,
    init_distributed_single_host,
    seed_and_log,
)


def _picklable_exception_wrapper(
    callable: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    # multiprocessing.Pool pickles worker exceptions (with their traceback)
    # to send them back to the parent. If the exception value or any frame
    # locals in the traceback reference unpicklable objects (e.g. modules
    # held alive by torch._dynamo / torch.compile errors), pickling fails
    # with MaybeEncodingError and the original error is lost. Convert any
    # exception to a plain RuntimeError carrying a stringified traceback so
    # the real failure always reaches the parent process.
    # Pool workers only report Exception. Any other BaseException, such as
    # DCP's CheckpointException, kills the worker and the parent waits forever.
    try:
        return callable(*args, **kwargs)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # noqa: B036 re-raised as RuntimeError below
        raise RuntimeError(
            f"Worker raised {type(e).__name__}: {e}\n{traceback.format_exc()}"
        ) from None


def _close_and_join_pool(pool: Pool, timeout: float = 60.0) -> None:
    """Lets pool workers exit on their own so they can save test coverage.

    Leaving a ``with Pool()`` block calls ``terminate()``, which kills workers
    while they save. A worker still alive after ``timeout`` falls through to it.
    """
    pool.close()
    joiner = threading.Thread(target=pool.join, daemon=True)
    joiner.start()
    joiner.join(timeout)


class MultiProcessContext:
    """Per-rank context for the local multi-process test/benchmark path.

    NOTE: Prefer :class:`torchrec.distributed.test_utils.process_runner.SingleProcessContext`
    for new code. ``SingleProcessContext`` uses the same per-rank entry path as a
    torchrun/MAST job, so a benchmark/test written against it runs unchanged both
    locally and on remote (multi-host) jobs. ``MultiProcessContext`` is retained
    for the existing callers (largely unit tests) and is being phased out; do not
    add new usages.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        backend: str = "gloo",
        local_size: Optional[int] = None,
        use_deterministic_algorithms: bool = True,
        disable_cuda_tf_32: bool = True,
    ) -> None:

        self.rank = rank
        self.world_size = world_size
        self.backend = backend
        self.local_size = local_size
        self.disable_cuda_tf_32 = disable_cuda_tf_32

        if torch.cuda.is_available() and world_size <= torch.cuda.device_count():
            self.device: torch.device = torch.device(f"cuda:{rank}")
            torch.cuda.set_device(self.device)

            if self.disable_cuda_tf_32:
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
        else:
            self.device: torch.device = torch.device("cpu")

        if use_deterministic_algorithms:
            if torch.cuda.is_available():
                torch.backends.cudnn.allow_tf32 = False
                torch.backends.cuda.matmul.allow_tf32 = False
            torch.use_deterministic_algorithms(True)

        self.pg: Optional[dist.ProcessGroup] = None

    def __enter__(self) -> "MultiProcessContext":
        """
        Override local_size after pg construction because unit test device count is
        larger than local_size setup. This can be problematic for twrw because we have
        ShardedTensor placement check.

        TODO (T108556130) Mock out functions in comm.py instead of overriding env vars
        """

        os.environ["LOCAL_WORLD_SIZE"] = str(self.local_size or self.world_size)
        if self.local_size is not None:
            os.environ["LOCAL_RANK"] = str(self.rank % self.local_size)

        self.pg = init_distributed_single_host(
            rank=self.rank,
            world_size=self.world_size,
            backend=self.backend,
            local_size=self.local_size,
            device_id=(
                self.device
                if self.device.type == "cuda" and "nccl" in self.backend
                else None
            ),
        )
        return self

    def __exit__(self, exc_type, exc_instance, traceback) -> None:
        if exc_type is not None:
            # Teardown below can hang when peers are stuck in a collective, which
            # would hide this rank's error, so log it first.
            logging.error(
                f"Rank {self.rank} raised before process-group teardown",
                exc_info=(exc_type, exc_instance, traceback),
            )
        # Access via `_comm.X`, not `from comm import X`: a `from`-import snapshots
        # the value at import time, so a re-entered context would see the stale handle.
        if _comm._INTRA_PG is not None:
            dist.destroy_process_group(_comm._INTRA_PG)
            _comm._INTRA_PG = None
        if _comm._CROSS_PG is not None:
            dist.destroy_process_group(_comm._CROSS_PG)
            _comm._CROSS_PG = None
        if _comm._INTRA_PG_2D is not None:
            dist.destroy_process_group(_comm._INTRA_PG_2D)
            _comm._INTRA_PG_2D = None
        if _comm._CROSS_PG_2D is not None:
            dist.destroy_process_group(_comm._CROSS_PG_2D)
            _comm._CROSS_PG_2D = None
        dist.destroy_process_group(self.pg)
        torch.use_deterministic_algorithms(False)
        if torch.cuda.is_available() and self.disable_cuda_tf_32:
            torch.backends.cudnn.allow_tf32 = True


class MultiProcessTestBase(unittest.TestCase):
    def __init__(
        self, methodName: str = "runTest", mp_init_mode: str = "forkserver"
    ) -> None:
        super().__init__(methodName)

        # 1) In CUDA 12.8 we're seeing hangs from using forkserver, so we're
        # switching to spawn.
        # 2) AMD's HIP runtime doesn't seem to work with forkserver; hipMalloc will fail
        # Therefore we use spawn for HIP runtime until AMD fixes the issue
        # 3) Python 3.14+ also has issues with forkserver and pytest, where the forkserver
        # process uses the cached environment variables from the first test run
        if (
            (torch.version.cuda is not None and torch.version.cuda >= "12.8")
            or torch.version.hip is not None
            or sys.version_info >= (3, 14)
        ):
            self._mp_init_mode: str = "spawn"
        else:
            self._mp_init_mode: str = mp_init_mode
        logging.info(f"Using {self._mp_init_mode} for multiprocessing")

    @seed_and_log
    def setUp(self) -> None:
        os.environ["MASTER_ADDR"] = str("localhost")
        os.environ["MASTER_PORT"] = str(get_free_port())
        os.environ["GLOO_DEVICE_TRANSPORT"] = "TCP"
        os.environ["NCCL_NET"] = "Socket"
        os.environ["NCCL_SOCKET_IFNAME"] = "lo"
        os.environ["NCCL_DEBUG"] = "WARN"
        # Some GPU pairs on a host have no peer-to-peer path, and the host NCCL
        # config may disable shared memory, leaving those pairs with no transport.
        # Shared memory is then used only for those pairs.
        os.environ["NCCL_SHM_DISABLE"] = "0"

        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    def tearDown(self) -> None:
        torch.use_deterministic_algorithms(False)
        del os.environ["GLOO_DEVICE_TRANSPORT"]
        del os.environ["NCCL_NET"]
        del os.environ["NCCL_SOCKET_IFNAME"]
        del os.environ["NCCL_SHM_DISABLE"]
        if torch.cuda.is_available():
            os.unsetenv("CUBLAS_WORKSPACE_CONFIG")
        super().tearDown()

    def _run_multi_process_test(
        self,
        *,
        callable: Callable[
            ...,
            None,
        ],
        world_size: int = 2,
        **kwargs,
    ) -> None:
        ctx = multiprocessing.get_context(self._mp_init_mode)
        async_results = []
        exceptions = []

        with ctx.Pool(processes=world_size) as pool:

            kwargs["world_size"] = world_size
            for i in range(world_size):
                kwargs["rank"] = i
                async_result = pool.apply_async(
                    functools.partial(_picklable_exception_wrapper, callable, **kwargs),
                    error_callback=exceptions.append,
                )
                async_results.append(async_result)

            # Wait for the tasks first, so the timeout only bounds the exit.
            for async_result in async_results:
                async_result.wait()
            _close_and_join_pool(pool)

        if exceptions:
            self.fail(
                "Detected unsuccessful runs:\n"
                + "\n".join(
                    "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    for e in exceptions
                )
            )

    def _run_multi_process_test_per_rank(
        self,
        *,
        callable: Callable[
            ...,
            None,
        ],
        world_size: int,
        kwargs_per_rank: List[Dict[str, Any]],
    ) -> None:
        ctx = multiprocessing.get_context(self._mp_init_mode)
        processes = []
        for rank in range(world_size):
            kwargs = {}
            kwargs["rank"] = rank
            kwargs["world_size"] = world_size
            kwargs.update(kwargs_per_rank[rank])
            # pyrefly: ignore[missing-attribute]
            p = ctx.Process(
                target=callable,
                kwargs=kwargs,
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            self.assertEqual(0, p.exitcode)


def _wrapper_func_for_multiprocessing(args):
    """Wrapper function that unpacks arguments and calls the original func"""
    func, rank, world_size, kwargs = args
    kwargs["rank"] = rank
    kwargs["world_size"] = world_size
    return func(**kwargs)


def run_multi_process_func(
    func: Callable[
        # pyrefly: ignore[invalid-argument]
        [int, int, ...],  # rank, world_size, ...
        Any,  # Changed from None to Any to allow return values
    ],
    multiprocessing_method: str = "spawn",
    use_deterministic_algorithms: bool = True,
    world_size: int = 2,
    **kwargs,
) -> List[Any]:
    """ """
    os.environ["MASTER_ADDR"] = str("localhost")
    os.environ["MASTER_PORT"] = str(get_free_port())
    os.environ["GLOO_DEVICE_TRANSPORT"] = "TCP"
    os.environ["NCCL_NET"] = "Socket"
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.environ["NCCL_SHM_DISABLE"] = "0"

    torch.use_deterministic_algorithms(use_deterministic_algorithms)
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    if world_size == 1:
        # skip multiprocess env for single-rank job
        kwargs["world_size"] = 1
        kwargs["rank"] = 0
        result = func(**kwargs)
        return [result]

    ctx = multiprocessing.get_context(multiprocessing_method)

    # Prepare arguments for each process
    args_list = [(func, rank, world_size, kwargs.copy()) for rank in range(world_size)]

    # Create a pool of worker processes for each rank
    with ctx.Pool(processes=world_size) as pool:
        # `map` would raise a worker's error here and skip the graceful exit.
        async_result = pool.map_async(_wrapper_func_for_multiprocessing, args_list)
        async_result.wait()
        _close_and_join_pool(pool)
    return async_result.get()
