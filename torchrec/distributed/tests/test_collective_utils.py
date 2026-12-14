#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import multiprocessing
import os
import unittest
from typing import Callable, List
from unittest import mock

import torch
import torch.distributed as dist
import torchrec.distributed.collective_utils as cu
from torch._utils_internal import TEST_MASTER_ADDR as MASTER_ADDR  # @manual
from torchrec.distributed.collective_utils import (
    create_on_rank_and_share_result,
    init_collective_validation,
    invoke_on_rank_and_broadcast_result,
    is_leader,
    run_on_leader,
    validate_collectives_enabled,
)
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.test_utils import get_free_port, seed_and_log


class CollectiveUtilsTest(unittest.TestCase):
    @seed_and_log
    def setUp(self) -> None:
        os.environ["MASTER_ADDR"] = str(MASTER_ADDR)
        os.environ["MASTER_PORT"] = str(get_free_port())
        os.environ["GLOO_DEVICE_TRANSPORT"] = "TCP"
        os.environ["NCCL_SOCKET_IFNAME"] = "lo"
        self.WORLD_SIZE = 2

    def tearDown(self) -> None:
        del os.environ["GLOO_DEVICE_TRANSPORT"]
        del os.environ["NCCL_SOCKET_IFNAME"]
        super().tearDown()

    def _run_multi_process_test(
        self,
        world_size: int,
        backend: str,
        callable: Callable[[], None],
    ) -> None:
        processes = []
        ctx = multiprocessing.get_context("spawn")
        for rank in range(world_size):
            p = ctx.Process(
                target=callable,
                args=(
                    rank,
                    world_size,
                    backend,
                ),
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            self.assertEqual(0, p.exitcode)

    @classmethod
    def _test_is_leader(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(
            ranks=[0, 1],
            backend=backend,
        )
        assert isinstance(pg, dist.ProcessGroup)
        if pg.rank() == 0:
            assert is_leader(pg, 0) is True
            assert is_leader(pg, 1) is False
        else:
            assert is_leader(pg, 1) is True
            assert is_leader(pg, 0) is False
        dist.destroy_process_group()

    def test_is_leader(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_is_leader,
        )

    @classmethod
    def _test_invoke_on_rank_and_broadcast_result(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(
            ranks=[0, 1],
            backend=backend,
        )
        assert isinstance(pg, dist.ProcessGroup)

        func = mock.MagicMock()
        func.return_value = pg.rank()

        res = invoke_on_rank_and_broadcast_result(pg=pg, rank=0, func=func)
        assert res == 0, f"Expect res to be 0 (got {res})"

        if pg.rank() == 0:
            func.assert_called_once()
        else:
            func.assert_not_called()
        func.reset_mock()

        res = invoke_on_rank_and_broadcast_result(pg=pg, rank=1, func=func)
        assert res == 1, f"Expect res to be 1 (got {res})"

        if pg.rank() == 0:
            func.assert_not_called()
        else:
            func.assert_called_once()

        dist.destroy_process_group()

    def test_invoke_on_rank_and_broadcast_result(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_invoke_on_rank_and_broadcast_result,
        )

    @classmethod
    def _test_invoke_on_rank_and_broadcast_result_subgroup(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        # Every rank has to call new_group, including the one left out of it.
        pg = dist.new_group(ranks=[1, 2], backend=backend)
        if rank != 0:
            assert isinstance(pg, dist.ProcessGroup)
            # Group-local rank 0 is global rank 1 for this group.
            res = invoke_on_rank_and_broadcast_result(pg=pg, rank=0, func=lambda: 42)
            assert res == 42, f"Expect res to be 42 (got {res})"
        dist.destroy_process_group()

    def test_invoke_on_rank_and_broadcast_result_subgroup(self) -> None:
        self._run_multi_process_test(
            world_size=3,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_invoke_on_rank_and_broadcast_result_subgroup,
        )

    @classmethod
    def _test_invoke_on_rank_and_broadcast_result_unsorted_subgroup(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        # sort_ranks=False leaves global rank 0 at group-local index 1, so the
        # two rank spaces disagree for every member of the group.
        pg = dist.new_group(ranks=[1, 0], backend=backend, sort_ranks=False)
        assert isinstance(pg, dist.ProcessGroup)
        # Group-local rank 0 is global rank 1, so it is the one that runs func.
        res = invoke_on_rank_and_broadcast_result(pg=pg, rank=0, func=lambda: pg.rank())
        assert res == 0, f"Expect res to be 0 (got {res})"
        dist.destroy_process_group()

    def test_invoke_on_rank_and_broadcast_result_unsorted_subgroup(self) -> None:
        self._run_multi_process_test(
            world_size=2,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_invoke_on_rank_and_broadcast_result_unsorted_subgroup,
        )

    @classmethod
    def _test_run_on_leader_decorator(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        if backend == "nccl":
            torch.cuda.set_device(rank)
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(
            ranks=[0, 1],
            backend=backend,
        )
        assert isinstance(pg, dist.ProcessGroup)

        @run_on_leader(pg, 0)
        def _test_run_on_0(rank: int) -> int:
            return rank

        res = _test_run_on_0(pg.rank())  # pyrefly: ignore
        assert res == 0

        @run_on_leader(pg, 1)
        def _test_run_on_1(rank: int) -> int:
            return rank

        res = _test_run_on_1(pg.rank())  # pyrefly: ignore
        assert res == 1
        dist.destroy_process_group()

    def test_run_on_leader_decorator(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_run_on_leader_decorator,
        )

    @classmethod
    def _test_create_on_rank_and_share_result_single_tensor(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(ranks=list(range(world_size)), backend=backend)
        assert isinstance(pg, dist.ProcessGroup)

        shape = (64, 32)
        fill_value = 42.0

        result = create_on_rank_and_share_result(
            pg,
            0,
            creator=lambda: torch.full(
                shape, fill_value=fill_value, dtype=torch.float32
            ),
            extractor=lambda t: [t],
            constructor=lambda ts: ts[0],  # pyrefly: ignore[bad-argument-type]
        )

        assert result.shape == shape, f"Expected shape {shape}, got {result.shape}"
        assert result.dtype == torch.float32, f"Expected float32, got {result.dtype}"
        assert torch.all(result == fill_value).item(), "Shared tensor data mismatch"

        if rank != 0:
            assert result.is_shared(), "Non-creator rank should map shared memory"

        dist.destroy_process_group()

    def test_create_on_rank_and_share_result_single_tensor(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_create_on_rank_and_share_result_single_tensor,
        )

    @classmethod
    def _test_create_on_rank_and_share_result_subgroup(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        # Every rank has to call new_group, including the one left out of it.
        pg = dist.new_group(ranks=[1, 2], backend=backend)
        if rank != 0:
            assert isinstance(pg, dist.ProcessGroup)
            shape = (8, 4)
            fill_value = 7.0
            # Group-local rank 0 is global rank 1 for this group.
            result = create_on_rank_and_share_result(
                pg,
                0,
                creator=lambda: torch.full(
                    shape, fill_value=fill_value, dtype=torch.float32
                ),
                extractor=lambda t: [t],
                constructor=lambda ts: ts[0],  # pyrefly: ignore[bad-argument-type]
            )
            assert result.shape == shape, f"Expected shape {shape}, got {result.shape}"
            assert torch.all(result == fill_value).item(), "Shared tensor data mismatch"
        dist.destroy_process_group()

    def test_create_on_rank_and_share_result_subgroup(self) -> None:
        self._run_multi_process_test(
            world_size=3,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_create_on_rank_and_share_result_subgroup,
        )

    @classmethod
    def _test_create_on_rank_and_share_result_multiple_tensors(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(ranks=list(range(world_size)), backend=backend)
        assert isinstance(pg, dist.ProcessGroup)

        def _creator() -> List[torch.Tensor]:
            return [
                torch.full((8, 4), fill_value=1.0, dtype=torch.float32),
                torch.full((16,), fill_value=2.0, dtype=torch.float64),
                torch.full((3, 5, 7), fill_value=3.0, dtype=torch.float16),
            ]

        result = create_on_rank_and_share_result(
            pg,
            0,
            creator=_creator,
            extractor=lambda ts: ts,  # pyrefly: ignore[bad-argument-type]
            constructor=lambda ts: ts,  # pyrefly: ignore[bad-argument-type]
        )

        assert len(result) == 3, f"Expected 3 tensors, got {len(result)}"

        assert result[0].shape == (8, 4)
        assert result[0].dtype == torch.float32
        assert torch.all(result[0] == 1.0).item()

        assert result[1].shape == (16,)
        assert result[1].dtype == torch.float64
        assert torch.all(result[1] == 2.0).item()

        assert result[2].shape == (3, 5, 7)
        assert result[2].dtype == torch.float16
        assert torch.all(result[2] == 3.0).item()

        dist.destroy_process_group()

    def test_create_on_rank_and_share_result_multiple_tensors(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_create_on_rank_and_share_result_multiple_tensors,
        )

    @classmethod
    def _test_create_on_rank_and_share_result_repeated_calls(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        """Verifies the function is safe to call repeatedly (no stale state)."""
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(ranks=list(range(world_size)), backend=backend)
        assert isinstance(pg, dist.ProcessGroup)

        for i in range(3):
            fill_value = float(i + 1)
            result = create_on_rank_and_share_result(
                pg,
                0,
                creator=lambda fv=fill_value: torch.full(
                    (32, 16), fill_value=fv, dtype=torch.float32
                ),
                extractor=lambda t: [t],
                constructor=lambda ts: ts[0],  # pyrefly: ignore[bad-argument-type]
            )
            assert torch.all(
                result == fill_value
            ).item(), f"Iteration {i}: expected {fill_value}, got mismatched data"

        dist.destroy_process_group()

    def test_create_on_rank_and_share_result_repeated_calls(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_create_on_rank_and_share_result_repeated_calls,
        )

    @classmethod
    def _test_create_on_rank_and_share_result_non_zero_rank(
        cls,
        rank: int,
        world_size: int,
        backend: str,
    ) -> None:
        dist.init_process_group(rank=rank, world_size=world_size, backend=backend)
        pg = dist.new_group(ranks=list(range(world_size)), backend=backend)
        assert isinstance(pg, dist.ProcessGroup)

        result = create_on_rank_and_share_result(
            pg,
            1,
            creator=lambda: torch.full((16, 8), fill_value=99.0, dtype=torch.float32),
            extractor=lambda t: [t],
            constructor=lambda ts: ts[0],  # pyrefly: ignore[bad-argument-type]
        )

        assert result.shape == (16, 8)
        assert torch.all(result == 99.0).item(), "Data mismatch when creator is rank 1"

        dist.destroy_process_group()

    def test_create_on_rank_and_share_result_non_zero_rank(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="gloo",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_create_on_rank_and_share_result_non_zero_rank,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.device_count() >= 2,
        "Not enough GPUs for NCCL test",
    )
    def test_is_leader_nccl(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_is_leader,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.device_count() >= 2,
        "Not enough GPUs for NCCL test",
    )
    def test_invoke_on_rank_and_broadcast_result_nccl(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_invoke_on_rank_and_broadcast_result,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.device_count() >= 2,
        "Not enough GPUs for NCCL test",
    )
    def test_run_on_leader_decorator_nccl(self) -> None:
        self._run_multi_process_test(
            world_size=self.WORLD_SIZE,
            backend="nccl",
            # pyrefly: ignore[bad-argument-type]
            callable=self._test_run_on_leader_decorator,
        )


def _collective_count(pg: dist.ProcessGroup) -> int:
    # The c10d type stub doesn't declare this binding.
    return pg._get_sequence_number_for_group()  # pyrefly: ignore[missing-attribute]


class TestEnableCollectiveValidation(MultiProcessTestBase):
    def tearDown(self) -> None:
        cu._USE_COLLECTIVE_VALIDATION = False
        os.environ.pop("TORCHREC_VALIDATE_COLLECTIVES", None)
        cu._INITIALIZED = False
        super().tearDown()

    @staticmethod
    def _test_env_var_decides_without_collective(
        rank: int, world_size: int, backend: str
    ) -> None:
        with MultiProcessContext(rank, world_size, backend) as ctx:
            assert ctx.pg is not None
            # Internal builds ship True and open-source builds ship False, so each
            # build's CI checks the default it actually uses.
            default = cu.VALIDATE_COLLECTIVES_BY_DEFAULT
            for env_val in (None, "0", "1", "true"):
                if env_val is None:
                    os.environ.pop("TORCHREC_VALIDATE_COLLECTIVES", None)
                else:
                    os.environ["TORCHREC_VALIDATE_COLLECTIVES"] = env_val
                expected = {"0": False, "1": True}.get(env_val or "", default)
                cu._INITIALIZED = False
                seq_before = _collective_count(ctx.pg)

                init_collective_validation(ctx.pg)

                assert _collective_count(ctx.pg) == seq_before
                assert cu._INITIALIZED is True
                assert validate_collectives_enabled() is expected, env_val

    def test_env_var_decides_without_collective(self) -> None:
        """ "0" and "1" override the build default, and init runs no collective."""
        self._run_multi_process_test(
            world_size=2,
            backend="gloo",
            callable=TestEnableCollectiveValidation._test_env_var_decides_without_collective,
        )
