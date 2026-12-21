#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
from typing import List, Optional, Tuple
from unittest.mock import patch

import torch
import torch.distributed as dist
import torchrec.distributed.comm_ops as comm_ops
from torchrec.distributed.dist_data import SequenceEmbeddingsAllToAll
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)

_ENV: str = comm_ops.SEQ_A2A_OPT_OVERLAP_ENV


def _seq_a2a_inputs(
    rank: int, world_size: int
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    """Embeddings of this rank's tables (rank 0 has table 0, rank 1 tables 1
    and 2) and the lengths and splits of their sequence all-to-all."""
    tables = [[0], [1, 2]]
    batch = 3
    gen = torch.Generator().manual_seed(0)
    lengths = torch.randint(1, 5, (3, world_size * batch), generator=gen).int()
    local_lengths = lengths[tables[rank]]
    input_splits = [
        int(lengths[tables[j]][:, rank * batch : (rank + 1) * batch].sum())
        for j in range(world_size)
    ]
    output_splits = [
        int(local_lengths[:, j * batch : (j + 1) * batch].sum())
        for j in range(world_size)
    ]
    gen.manual_seed(1 + rank)
    embs = torch.randn(int(local_lengths.sum()), 4, generator=gen)
    return embs, local_lengths, input_splits, output_splits


def _test_deferred_backward(rank: int, world_size: int) -> None:
    with MultiProcessContext(rank, world_size, backend="gloo") as ctx:
        pg = ctx.pg
        assert pg is not None
        unset = {k: v for k, v in os.environ.items() if k != _ENV}
        with patch.dict(os.environ, unset, clear=True):
            other_pg = dist.new_group()
            assert isinstance(other_pg, dist.ProcessGroup)
            SequenceEmbeddingsAllToAll(other_pg, [1, 2])
        assert other_pg not in comm_ops._SEQ_A2A_BWD_PGS
        with patch.dict(os.environ, {_ENV: "0"}):
            seq_a2a = SequenceEmbeddingsAllToAll(pg, [1, 2])
            SequenceEmbeddingsAllToAll(pg, [1, 2])
        bwd_pg = comm_ops._SEQ_A2A_BWD_PGS[pg]
        assert bwd_pg is not pg and list(comm_ops._SEQ_A2A_BWD_PGS) == [pg]

        embs, lengths, input_splits, output_splits = _seq_a2a_inputs(rank, world_size)
        weight = torch.randn(4, 2, generator=torch.Generator().manual_seed(7))

        def step(
            defer: bool,
        ) -> Tuple[
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            List[dist.ProcessGroup],
        ]:
            x = embs.clone().requires_grad_(True)
            w = weight.clone().requires_grad_(True)
            comm_ops.set_seq_a2a_backward_deferral(defer)
            out = seq_a2a(x, lengths, input_splits, output_splits).wait()
            with patch.object(
                dist, "all_to_all_single", wraps=dist.all_to_all_single
            ) as a2a:
                (out @ w).square().sum().backward()
            groups = [call.kwargs["group"] for call in a2a.call_args_list]
            phase1_grad = None if x.grad is None else x.grad.clone()
            comm_ops.run_deferred_seq_a2a_backward()
            return phase1_grad, x.grad, w.grad, groups

        with patch.dict(os.environ, {_ENV: "1"}):
            ref_phase1, ref_grad, ref_w_grad, ref_groups = step(False)
        assert ref_phase1 is not None and ref_groups == [pg]

        phase1, grad, w_grad, groups = step(True)
        assert phase1 is None and groups == [bwd_pg]
        assert grad is not None and torch.equal(grad, ref_phase1)
        assert w_grad is not None and ref_w_grad is not None
        assert torch.equal(w_grad, ref_w_grad)
        assert not comm_ops._SEQ_A2A_DEFER and not comm_ops._SEQ_A2A_DEFERRED

        # TORCHREC_SEQ_BWD_LAUNCH_LAST: the all-to-all launches at the end of
        # the backward instead of in place; same groups and grads.
        with patch.dict(os.environ, {"TORCHREC_SEQ_BWD_LAUNCH_LAST": "1"}):
            phase1, grad, w_grad, groups = step(True)
        assert phase1 is None and groups == [bwd_pg]
        assert grad is not None and torch.equal(grad, ref_phase1)
        assert w_grad is not None and torch.equal(w_grad, ref_w_grad)
        assert not comm_ops._seq_bwd_launches

        comm_ops.set_seq_a2a_backward_deferral(True)
        with torch.no_grad():
            seq_a2a(embs, lengths, input_splits, output_splits).wait()
        assert not comm_ops._SEQ_A2A_DEFERRED

        x = embs.clone().requires_grad_(True)
        seq_a2a(
            x, lengths, input_splits, output_splits
        ).wait().square().sum().backward()
        assert x.grad is None and len(comm_ops._SEQ_A2A_DEFERRED) == 1
        try:
            comm_ops.set_seq_a2a_backward_deferral(True)
            raise AssertionError("a leftover deferred backward must raise")
        except RuntimeError as e:
            assert "never ran" in str(e)
        comm_ops.run_deferred_seq_a2a_backward()
        assert x.grad is not None
        comm_ops.set_seq_a2a_backward_deferral(False)


class SeqA2ADeferredBackwardTest(MultiProcessTestBase):
    def test_deferred_backward(self) -> None:
        self._run_multi_process_test(callable=_test_deferred_backward, world_size=2)

    def test_opt_overlap_configured(self) -> None:
        keys = (_ENV, "TORCHREC_AB_TOGGLE_FLAGS")
        env = {k: v for k, v in os.environ.items() if k not in keys}
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(comm_ops._opt_overlap_configured())
            os.environ["TORCHREC_AB_TOGGLE_FLAGS"] = f"A,{_ENV}X"
            self.assertFalse(comm_ops._opt_overlap_configured())
            os.environ["TORCHREC_AB_TOGGLE_FLAGS"] = f"A, {_ENV}=1:0"
            self.assertTrue(comm_ops._opt_overlap_configured())
            del os.environ["TORCHREC_AB_TOGGLE_FLAGS"]
            os.environ[_ENV] = "0"
            self.assertTrue(comm_ops._opt_overlap_configured())

    def test_reset_and_context_manager_recover_after_failed_step(self) -> None:
        import gc
        import weakref

        comm_ops.reset_deferred_seq_a2a_backward()
        dummy = torch.zeros(4, requires_grad=True)
        leaf = torch.zeros(4, requires_grad=True)
        ref = weakref.ref(dummy)
        comm_ops.set_seq_a2a_backward_deferral(True)
        comm_ops._SEQ_A2A_DEFERRED.append((dummy, leaf))
        del dummy, leaf
        # Enabling again without reset still raises RuntimeError.
        with self.assertRaisesRegex(RuntimeError, "never ran"):
            comm_ops.set_seq_a2a_backward_deferral(True)
        # Explicit reset drops stale entries, releases graph refs, and allows recovery.
        self.assertEqual(comm_ops.reset_deferred_seq_a2a_backward(), 1)
        gc.collect()
        self.assertIsNone(ref())
        self.assertFalse(comm_ops._SEQ_A2A_DEFER)
        self.assertFalse(comm_ops._SEQ_A2A_DEFERRED)
        comm_ops.set_seq_a2a_backward_deferral(True)
        comm_ops.set_seq_a2a_backward_deferral(False)

        # Context manager automatically cleans up on mid-step exception (e.g. OOM).
        d2 = torch.zeros(4, requires_grad=True)
        l2 = torch.zeros(4, requires_grad=True)
        ref2 = weakref.ref(d2)
        with self.assertRaisesRegex(RuntimeError, "simulated OOM"):
            with comm_ops.deferred_seq_a2a_backward(True):
                comm_ops._SEQ_A2A_DEFERRED.append((d2, l2))
                del d2, l2
                raise RuntimeError("simulated OOM")
        gc.collect()
        self.assertIsNone(ref2())
        self.assertFalse(comm_ops._SEQ_A2A_DEFER)
        self.assertFalse(comm_ops._SEQ_A2A_DEFERRED)
        # Subsequent step can enable deferral cleanly without raising.
        with comm_ops.deferred_seq_a2a_backward(True):
            self.assertTrue(comm_ops._SEQ_A2A_DEFER)
        self.assertFalse(comm_ops._SEQ_A2A_DEFER)
