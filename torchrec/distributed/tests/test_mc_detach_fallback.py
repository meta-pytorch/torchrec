#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import dataclasses
import unittest
import warnings
from collections import Counter
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
)
from unittest.mock import patch, PropertyMock

import torch
import torch.distributed as dist
import torch.nn as nn
from fbgemm_gpu.split_table_batched_embeddings_ops_training import (
    UserEnabledConfigDefinition,
)
from torchrec.distributed.comm_ops import get_gradient_division, set_gradient_division
from torchrec.distributed.embedding import EmbeddingCollectionSharder
from torchrec.distributed.embedding_types import KJTList
from torchrec.distributed.embeddingbag import EmbeddingBagCollectionSharder
from torchrec.distributed.mc_embedding import (
    ManagedCollisionEmbeddingCollectionSharder,
    ShardedManagedCollisionEmbeddingCollection,
)
from torchrec.distributed.mc_embeddingbag import (
    ShardedManagedCollisionEmbeddingBagCollection,
)
from torchrec.distributed.mc_modules import ManagedCollisionCollectionSharder
from torchrec.distributed.shard import _shard_modules
from torchrec.distributed.sharding_plan import construct_module_sharding_plan, row_wise
from torchrec.distributed.test_utils.multi_process import (
    MultiProcessContext,
    MultiProcessTestBase,
)
from torchrec.distributed.types import ModuleSharder, ShardingEnv, ShardingPlan
from torchrec.modules.embedding_configs import EmbeddingBagConfig, EmbeddingConfig
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.hash_mc_modules import HashZchManagedCollisionModule
from torchrec.modules.mc_embedding_modules import (
    ManagedCollisionEmbeddingBagCollection,
    ManagedCollisionEmbeddingCollection,
)
from torchrec.modules.mc_modules import (
    DistanceLFU_EvictionPolicy,
    ManagedCollisionCollection,
    MCHManagedCollisionModule,
)
from torchrec.optim.apply_optimizer_in_backward import apply_optimizer_in_backward
from torchrec.optim.optimizers import SGD
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor
from torchrec.test_utils import skip_if_asan_class

WORLD_SIZE = 2
# One bucket of four slots per rank, probed whole, so an id falls back only once
# its rank's slots are all taken.
_NUM_SLOTS = 8
_NUM_IDS_PER_RANK = 8
_EMBEDDING_DIM = 4


@dataclasses.dataclass(frozen=True)
class _Table:
    name: str
    features: Tuple[str, ...]
    detach_fallback: bool
    disable_fallback: bool = False


class _SparseArch(nn.Module):
    def __init__(
        self,
        device: torch.device,
        tables: Sequence[_Table],
        mc_ec_cls: Type[
            ManagedCollisionEmbeddingCollection
        ] = ManagedCollisionEmbeddingCollection,
    ) -> None:
        super().__init__()
        configs = [
            EmbeddingConfig(
                name=table.name,
                num_embeddings=_NUM_SLOTS,
                embedding_dim=_EMBEDDING_DIM,
                feature_names=list(table.features),
            )
            for table in tables
        ]
        self.mc_ec: ManagedCollisionEmbeddingCollection = mc_ec_cls(
            embedding_collection=EmbeddingCollection(tables=configs, device=device),
            managed_collision_collection=ManagedCollisionCollection(
                managed_collision_modules={
                    table.name: HashZchManagedCollisionModule(
                        zch_size=_NUM_SLOTS,
                        device=device,
                        total_num_buckets=WORLD_SIZE,
                        max_probe=_NUM_SLOTS // WORLD_SIZE,
                        input_hash_size=0,
                        name=table.name,
                        no_bag=True,
                        detach_fallback=table.detach_fallback,
                        disable_fallback=table.disable_fallback,
                    )
                    for table in tables
                },
                embedding_configs=configs,
            ),
        )

    def forward(self, kjt: KeyedJaggedTensor) -> torch.Tensor:
        ec_out, _ = self.mc_ec(kjt)
        return torch.cat([ec_out[key].values() for key in kjt.keys()])


def _shard(
    sparse_arch: _SparseArch,
    tables: Sequence[_Table],
    sharder: ModuleSharder[nn.Module],
    ctx: MultiProcessContext,
    world_size: int,
) -> nn.Module:
    module_sharding_plan = construct_module_sharding_plan(
        sparse_arch.mc_ec,
        per_param_sharding={
            table.name: row_wise(num_buckets=world_size) for table in tables
        },
        local_size=ctx.local_size,
        world_size=world_size,
        device_type="cuda",
        sharder=sharder,
    )
    # Not a deepcopy: Parameter.__deepcopy__ drops the optimizer that
    # apply_optimizer_in_backward attached, leaving the TBE on its default.
    return _shard_modules(
        module=sparse_arch,
        plan=ShardingPlan({"mc_ec": module_sharding_plan}),
        # pyrefly: ignore[bad-argument-type]
        env=ShardingEnv.from_process_group(ctx.pg),
        sharders=[sharder],
        device=ctx.device,
    )


def _sharded_mc_ec(
    sharded_sparse_arch: nn.Module,
) -> ShardedManagedCollisionEmbeddingCollection:
    mc_ec = sharded_sparse_arch.mc_ec
    assert isinstance(mc_ec, ShardedManagedCollisionEmbeddingCollection)
    return mc_ec


def _mcm(sharded_sparse_arch: nn.Module, table: str) -> HashZchManagedCollisionModule:
    mc_ec = _sharded_mc_ec(sharded_sparse_arch=sharded_sparse_arch)
    mcm = mc_ec._managed_collision_collection._managed_collision_modules[table]
    assert isinstance(mcm, HashZchManagedCollisionModule)
    return mcm


def _local_weight(sharded_sparse_arch: nn.Module, table: str) -> torch.Tensor:
    for key, value in sharded_sparse_arch.state_dict().items():
        if key.endswith(f"embeddings.{table}.weight"):
            return value.local_shards()[0].tensor.detach().clone()
    raise AssertionError(f"no weight for {table}")


def _kjt(query: Dict[str, List[int]], device: torch.device) -> KeyedJaggedTensor:
    """One sample per feature, holding all of its ids."""
    return KeyedJaggedTensor.from_lengths_sync(
        keys=list(query),
        values=torch.tensor(
            [i for ids in query.values() for i in ids], dtype=torch.int64
        ),
        lengths=torch.tensor([len(ids) for ids in query.values()], dtype=torch.int64),
    ).to(device)


def _queries(tables: Sequence[_Table], world_size: int) -> List[Dict[str, List[int]]]:
    """
    Per rank, the ids of each feature: per table _NUM_IDS_PER_RANK distinct ids
    per rank, the same draw on every rank, with rank 0 repeating its first one,
    dealt round robin over the table's features.
    """
    queries: List[Dict[str, List[int]]] = [{} for _ in range(world_size)]
    for seed, table in enumerate(tables):
        ids = (
            torch.randperm(100_000, generator=torch.Generator().manual_seed(seed))[
                : world_size * _NUM_IDS_PER_RANK
            ]
            .view(world_size, _NUM_IDS_PER_RANK)
            .tolist()
        )
        ids[0].append(ids[0][0])
        for rank, rank_ids in enumerate(ids):
            for i, feature in enumerate(table.features):
                queries[rank][feature] = rank_ids[i :: len(table.features)]
    return queries


def _owner_steps_agree(
    ctx: MultiProcessContext, moved: torch.Tensor, owner_counts: torch.Tensor
) -> bool:
    """Whether, on all ranks, every slot moved by one same step per lookup of its
    owner, and the slots without one did not move."""
    owned = owner_counts > 0
    steps = moved[owned] / owner_counts[owned].unsqueeze(-1)
    unowned_moves = moved[~owned].abs()
    inf = float("inf")
    # [min step, -max step, max move of an unowned slot], reduced over ranks.
    stats = torch.tensor(
        [
            steps.min().item() if steps.numel() else inf,
            -steps.max().item() if steps.numel() else inf,
            unowned_moves.max().item() if unowned_moves.numel() else 0.0,
        ],
        device=ctx.device,
    )
    dist.all_reduce(stats[:2], op=dist.ReduceOp.MIN)
    dist.all_reduce(stats[2:], op=dist.ReduceOp.MAX)
    min_step, max_step, unowned_move = stats[0], -stats[1], stats[2]
    return bool(
        min_step > 0
        and max_step - min_step <= 1e-3 * max_step
        and unowned_move <= 1e-3 * max_step
    )


def _moves_by_owner_only(
    ctx: MultiProcessContext,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    tables: Sequence[_Table],
) -> Dict[str, bool]:
    """
    Trains one step with the same gradient on every looked-up row and returns,
    per table, whether every slot moved only by its owner's lookups (see
    _owner_steps_agree).

    Each table's ids take every slot and the rest fall back, or with
    disable_fallback miss onto row 0.  Such a lookup that is not detached steps
    its slot too, and as a table's 17 lookups are no whole multiple of its
    owners' 8 or 9, some slot ends up off.
    """
    sparse_arch = _SparseArch(device=torch.device("meta"), tables=tables)
    apply_optimizer_in_backward(
        torch.optim.SGD,
        # pyrefly: ignore[bad-argument-type]
        [
            sparse_arch.mc_ec._embedding_collection.embeddings[table.name].weight
            for table in tables
        ],
        {"lr": 1.0},
    )
    sharded_sparse_arch = _shard(
        sparse_arch=sparse_arch,
        tables=tables,
        sharder=sharder,
        ctx=ctx,
        world_size=world_size,
    )
    queries = _queries(tables=tables, world_size=world_size)
    weights_0 = {
        table.name: _local_weight(
            sharded_sparse_arch=sharded_sparse_arch, table=table.name
        )
        for table in tables
    }
    sharded_sparse_arch(
        _kjt(query=queries[ctx.rank], device=ctx.device)
    ).sum().backward()

    moves_by_owner_only: Dict[str, bool] = {}
    for table in tables:
        counts = Counter(
            i for query in queries for feature in table.features for i in query[feature]
        )
        identities = _mcm(
            sharded_sparse_arch=sharded_sparse_arch, table=table.name
        )._hash_zch_identities
        owner_counts = torch.tensor(
            [counts.get(identity, 0) for identity in identities.flatten().tolist()],
            dtype=torch.float,
            device=ctx.device,
        )
        moved = weights_0[table.name] - _local_weight(
            sharded_sparse_arch=sharded_sparse_arch, table=table.name
        )
        moves_by_owner_only[table.name] = _owner_steps_agree(
            ctx=ctx, moved=moved, owner_counts=owner_counts
        )
    return moves_by_owner_only


def _eval_masks(
    ctx: MultiProcessContext,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    tables: Sequence[_Table],
    grad_enabled: bool,
) -> List[Optional[torch.Tensor]]:
    """The fallback owned masks of an eval-mode module, which reads only, as in
    deterministic replay, of an empty input."""
    sparse_arch = _SparseArch(device=torch.device("meta"), tables=tables)
    sharded_sparse_arch = _shard(
        sparse_arch=sparse_arch,
        tables=tables,
        sharder=sharder,
        ctx=ctx,
        world_size=world_size,
    )
    mcc = _sharded_mc_ec(
        sharded_sparse_arch=sharded_sparse_arch
    )._managed_collision_collection
    # One sharding, of the tables in order.
    assert mcc._sharding_tables == [[table.name for table in tables]]
    mcc.eval()
    kjts = KJTList(
        [
            _kjt(
                query={feature: [] for table in tables for feature in table.features},
                device=ctx.device,
            )
        ]
    )
    with torch.set_grad_enabled(grad_enabled):
        return mcc.fallback_owned_masks(dist_input=kjts, remapped_kjts=kjts)


def _test_detach_fallback(
    rank: int,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    backend: str,
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(
        rank=rank, world_size=world_size, backend=backend, local_size=local_size
    ) as ctx:
        tc = unittest.TestCase()
        # Without detach_fallback, to show the step does fall back.  With
        # disable_fallback, the misses read row 0 instead.
        for disable_fallback in (False, True):
            for detach_fallback in (True, False):
                table = _Table(
                    name="media",
                    features=("media",),
                    detach_fallback=detach_fallback,
                    disable_fallback=disable_fallback,
                )
                tc.assertEqual(
                    _moves_by_owner_only(
                        ctx=ctx, world_size=world_size, sharder=sharder, tables=[table]
                    ),
                    {"media": detach_fallback},
                    f"{disable_fallback=}",
                )


def _test_detach_fallback_tables(
    rank: int,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    backend: str,
    local_size: Optional[int] = None,
) -> None:
    # One sharding of both tables, the detaching one second and with two
    # features, so its mask starts past the other table's values.
    tables = [
        _Table(name="author", features=("author",), detach_fallback=False),
        _Table(name="media", features=("media", "media_2"), detach_fallback=True),
    ]
    with MultiProcessContext(
        rank=rank, world_size=world_size, backend=backend, local_size=local_size
    ) as ctx:
        tc = unittest.TestCase()
        tc.assertEqual(
            _moves_by_owner_only(
                ctx=ctx, world_size=world_size, sharder=sharder, tables=tables
            ),
            {"author": False, "media": True},
        )
        # Gradients, not the training mode, decide: one empty mask, or None.
        for grad_enabled, mask_sizes in ((True, [0]), (False, [None])):
            masks = _eval_masks(
                ctx=ctx,
                world_size=world_size,
                sharder=sharder,
                tables=tables,
                grad_enabled=grad_enabled,
            )
            tc.assertEqual(
                [None if mask is None else mask.numel() for mask in masks],
                mask_sizes,
                f"{grad_enabled=}",
            )


class _CacheWrite(torch.autograd.Function):
    """A memory-layer cache write: backward ignores grad_output and returns
    (cache - target), which SGD at lr 1 with the writeback prehook turns into
    storing target in the row."""

    @staticmethod
    # pyre-ignore[14]
    def forward(ctx: Any, emb_from_cache: torch.Tensor, target: torch.Tensor) -> Any:
        diff = emb_from_cache - target
        ctx.save_for_backward(diff)
        return diff.pow(2).mean()

    @staticmethod
    # pyre-ignore[14]
    def backward(ctx: Any, grad: torch.Tensor) -> Any:
        return ctx.saved_tensors[0], None


def _target(media_id: int) -> List[float]:
    """A row only this id writes: its base-100 digits."""
    return [float(media_id // 100**k % 100) for k in range(_EMBEDDING_DIM)]


def _holds(rows: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per row of rows [N, D], whether it equals one of targets [T, D]."""
    return (
        torch.isclose(rows.unsqueeze(1), targets.unsqueeze(0), rtol=0, atol=1e-3)
        .all(-1)
        .any(-1)
    )


@contextlib.contextmanager
def _gradient_division(enabled: bool) -> Iterator[None]:
    previous = get_gradient_division()
    set_gradient_division(enabled)
    try:
        yield
    finally:
        set_gradient_division(previous)


@dataclasses.dataclass(frozen=True)
class _CacheWriteCounts:
    """Over all ranks, the slots holding their owner's target and another id's."""

    owner_targets: int
    other_targets: int


def _cache_writer(
    ctx: MultiProcessContext,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    table: _Table,
) -> nn.Module:
    """The table sharded and trained as a memory-layer cache is: SGD at lr 1 with
    the writeback prehook, under _gradient_division(enabled=False)."""
    sparse_arch = _SparseArch(device=torch.device("meta"), tables=[table])
    apply_optimizer_in_backward(
        SGD,
        # pyrefly: ignore[bad-argument-type]
        [sparse_arch.mc_ec._embedding_collection.embeddings[table.name].weight],
        {
            "learning_rate": 1.0,
            "extra_optimizer_config": UserEnabledConfigDefinition(
                use_writeback_bwd_prehook=True, precompute_writeback=True
            ),
        },
    )
    return _shard(
        sparse_arch=sparse_arch,
        tables=[table],
        sharder=sharder,
        ctx=ctx,
        world_size=world_size,
    )


def _lookup(
    sharded_sparse_arch: nn.Module, query: List[int], device: torch.device
) -> torch.Tensor:
    # One id per sample: the writeback prehook takes one index per bag.
    return sharded_sparse_arch(
        KeyedJaggedTensor.from_lengths_sync(
            keys=["media"],
            values=torch.tensor(query, dtype=torch.int64),
            lengths=torch.ones(len(query), dtype=torch.int64),
        ).to(device)
    )


def _write_targets(
    sharded_sparse_arch: nn.Module, query: List[int], device: torch.device
) -> None:
    _CacheWrite.apply(
        _lookup(sharded_sparse_arch=sharded_sparse_arch, query=query, device=device),
        torch.tensor([_target(i) for i in query], device=device),
    ).backward()


def _cache_write_counts(
    ctx: MultiProcessContext,
    identities_0: torch.Tensor,
    identities_1: torch.Tensor,
    weight_0: torch.Tensor,
    weight_1: torch.Tensor,
    looked_up: Set[int],
) -> _CacheWriteCounts:
    """
    Checks on all ranks that the fill took every slot, that the writes inserted
    nothing (identities_0 after the fill, identities_1 after the writes), and that
    each slot the writes changed holds the target of a looked-up id.
    """
    slot_owners = identities_0.flatten().tolist()
    changed = (weight_1 != weight_0).any(dim=-1)
    holds_looked_up_target = _holds(
        rows=weight_1,
        targets=torch.tensor([_target(i) for i in looked_up], device=ctx.device),
    )
    holds_owner_target = torch.isclose(
        weight_1,
        torch.tensor([_target(max(i, 0)) for i in slot_owners], device=ctx.device),
        rtol=0,
        atol=1e-3,
    ).all(-1)
    # AND over ranks, so a failure raises on every rank.
    checks = torch.tensor(
        [
            bool((identities_0 >= 0).all()),
            torch.equal(identities_1, identities_0),
            bool(holds_looked_up_target[changed].all()),
        ],
        dtype=torch.int,
        device=ctx.device,
    )
    counts = torch.stack(
        [(changed & holds_owner_target).sum(), (changed & ~holds_owner_target).sum()]
    )
    dist.all_reduce(checks, op=dist.ReduceOp.MIN)
    dist.all_reduce(counts)
    tc = unittest.TestCase()
    tc.assertTrue(checks[0], "the fill left a slot empty")
    tc.assertTrue(checks[1], "a write inserted an id")
    tc.assertTrue(checks[2], "a slot holds the target of no looked-up id")
    return _CacheWriteCounts(
        owner_targets=int(counts[0].item()), other_targets=int(counts[1].item())
    )


def _fallback_cache_writes(
    ctx: MultiProcessContext,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    detach_fallback: bool,
) -> _CacheWriteCounts:
    """
    Fills the table and lets the ids owning this rank's slots write their
    targets, then writes targets for new ids, which fall back onto filled slots,
    followed by the owners again.

    The writeback prehook keeps one lookup per slot, the first, so a fallback
    ahead of the owner writes the slot unless detached.  Detached, it still drops
    the owner's write for that step, and the slot keeps its owner's target.
    """
    table = _Table(name="media", features=("media",), detach_fallback=detach_fallback)
    num_fill = 16 * _NUM_SLOTS
    ids = (
        torch.randperm(100_000, generator=torch.Generator().manual_seed(1))[
            : world_size * (num_fill + _NUM_IDS_PER_RANK)
        ]
        .view(world_size, num_fill + _NUM_IDS_PER_RANK)
        .tolist()
    )
    with _gradient_division(enabled=False):
        sharded_sparse_arch = _cache_writer(
            ctx=ctx, world_size=world_size, sharder=sharder, table=table
        )
        _lookup(
            sharded_sparse_arch=sharded_sparse_arch,
            query=ids[ctx.rank][:num_fill],
            device=ctx.device,
        )
        mcm = _mcm(sharded_sparse_arch=sharded_sparse_arch, table=table.name)
        identities = mcm._hash_zch_identities.detach().clone()
        # The owners route back to their slots on this rank.
        owners = [i for i in identities.flatten().tolist() if i >= 0]
        weight_0 = _local_weight(
            sharded_sparse_arch=sharded_sparse_arch, table=table.name
        )
        for query in (owners, ids[ctx.rank][num_fill:] + owners):
            _write_targets(
                sharded_sparse_arch=sharded_sparse_arch, query=query, device=ctx.device
            )
    return _cache_write_counts(
        ctx=ctx,
        identities_0=identities,
        identities_1=mcm._hash_zch_identities,
        weight_0=weight_0,
        weight_1=_local_weight(
            sharded_sparse_arch=sharded_sparse_arch, table=table.name
        ),
        looked_up={i for rank_ids in ids for i in rank_ids[num_fill:]} | set(owners),
    )


def _test_detach_fallback_cache_write(
    rank: int,
    world_size: int,
    sharder: ModuleSharder[nn.Module],
    backend: str,
    local_size: Optional[int] = None,
) -> None:
    with MultiProcessContext(
        rank=rank, world_size=world_size, backend=backend, local_size=local_size
    ) as ctx:
        tc = unittest.TestCase()
        tc.assertEqual(
            _fallback_cache_writes(
                ctx=ctx, world_size=world_size, sharder=sharder, detach_fallback=True
            ),
            _CacheWriteCounts(owner_targets=_NUM_SLOTS, other_targets=0),
        )
        # Without it, a fallback ahead of its slot's owner writes its own target.
        tc.assertGreater(
            _fallback_cache_writes(
                ctx=ctx, world_size=world_size, sharder=sharder, detach_fallback=False
            ).other_targets,
            0,
        )


@skip_if_asan_class
class McDetachFallbackTest(MultiProcessTestBase):
    def _run(self, test_fn: Callable[..., None]) -> None:
        for use_index_dedup in (False, True):
            with self.subTest(use_index_dedup=use_index_dedup):
                self._run_multi_process_test(
                    callable=test_fn,
                    world_size=WORLD_SIZE,
                    sharder=ManagedCollisionEmbeddingCollectionSharder(
                        ec_sharder=EmbeddingCollectionSharder(
                            use_index_dedup=use_index_dedup
                        ),
                    ),
                    backend="nccl",
                )

    @unittest.skipIf(
        torch.cuda.device_count() < WORLD_SIZE,
        f"needs {WORLD_SIZE} GPUs",
    )
    def test_detach_fallback(self) -> None:
        self._run(_test_detach_fallback)

    @unittest.skipIf(
        torch.cuda.device_count() < WORLD_SIZE,
        f"needs {WORLD_SIZE} GPUs",
    )
    def test_detach_fallback_tables(self) -> None:
        self._run(_test_detach_fallback_tables)

    @unittest.skipIf(
        torch.cuda.device_count() < WORLD_SIZE,
        f"needs {WORLD_SIZE} GPUs",
    )
    def test_detach_fallback_cache_write(self) -> None:
        self._run(_test_detach_fallback_cache_write)


class OwnedMaskTest(unittest.TestCase):
    @unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
    def test_owned_mask(self) -> None:
        device = torch.device("cuda")
        perm = torch.randperm(100_000, generator=torch.Generator().manual_seed(2))[
            : 2 * _NUM_SLOTS
        ]
        # No two ids share an id // WORLD_SIZE identity, and id % WORLD_SIZE
        # spreads them over every rank's bucket.
        ids = (WORLD_SIZE * perm + torch.arange(perm.numel()) % WORLD_SIZE).to(device)
        for div in (False, True):
            with self.subTest(inference_dispatch_div_train_world_size=div):
                mcm = HashZchManagedCollisionModule(
                    zch_size=_NUM_SLOTS,
                    device=device,
                    total_num_buckets=WORLD_SIZE,
                    max_probe=_NUM_SLOTS // WORLD_SIZE,
                    input_hash_size=0,
                    name="media",
                    no_bag=True,
                    detach_fallback=True,
                    # Stores id // WORLD_SIZE as the identity.
                    inference_dispatch_div_train_world_size=div,
                )
                remapped = mcm.remap(
                    {"media": JaggedTensor(values=ids, lengths=torch.ones_like(ids))}
                )["media"].values()
                owners = set(mcm._hash_zch_identities.flatten().tolist())
                owned = mcm.owned_mask(values=ids, remapped_ids=remapped)
                self.assertEqual(
                    owned.tolist(),
                    [(i // WORLD_SIZE if div else i) in owners for i in ids.tolist()],
                )
                # Every rank's bucket filled its slots, and the rest fell back.
                self.assertEqual(
                    Counter(
                        i % WORLD_SIZE
                        for i, is_owned in zip(ids.tolist(), owned.tolist())
                        if is_owned
                    ),
                    {rank: _NUM_SLOTS // WORLD_SIZE for rank in range(WORLD_SIZE)},
                )


class _SkipsBaseInit(ManagedCollisionEmbeddingCollection):
    """Sets its attributes without the base __init__, as some subclasses do."""

    def __init__(
        self,
        embedding_collection: EmbeddingCollection,
        managed_collision_collection: ManagedCollisionCollection,
    ) -> None:
        nn.Module.__init__(self)
        self._embedding_module = embedding_collection
        self._managed_collision_collection = managed_collision_collection
        self._return_remapped_features = False
        self._allow_in_place_embed_weight_update = False


class UnshardedLookupTest(unittest.TestCase):
    @unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
    def test_warns_only_with_gradients(self) -> None:
        device = torch.device("cuda")
        sparse_arch = _SparseArch(
            device=device,
            tables=[_Table(name="media", features=("media",), detach_fallback=True)],
        )
        kjt = _kjt(query={"media": [86, 19, 532]}, device=device)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.no_grad():
                sparse_arch(kjt)
        self.assertEqual(
            [w for w in caught if "sharded lookup only" in str(w.message)], []
        )
        with self.assertWarnsRegex(UserWarning, "sharded lookup only"):
            sparse_arch(kjt)

    @unittest.skipIf(not torch.cuda.is_available(), "needs a GPU")
    def test_subclass_skipping_base_init(self) -> None:
        device = torch.device("cuda")
        sparse_arch = _SparseArch(
            device=device,
            tables=[_Table(name="media", features=("media",), detach_fallback=True)],
            mc_ec_cls=_SkipsBaseInit,
        )
        embeddings = sparse_arch(_kjt(query={"media": [86, 19, 532]}, device=device))
        self.assertEqual(embeddings.size(), (3, _EMBEDDING_DIM))


def _hash_zch(
    device: torch.device, detach_fallback: bool
) -> HashZchManagedCollisionModule:
    return HashZchManagedCollisionModule(
        zch_size=_NUM_SLOTS,
        device=device,
        total_num_buckets=WORLD_SIZE,
        no_bag=True,
        detach_fallback=detach_fallback,
    )


def _mc_ebc(
    mcm: HashZchManagedCollisionModule, device: torch.device
) -> ManagedCollisionEmbeddingBagCollection:
    config = EmbeddingBagConfig(
        name="media",
        num_embeddings=_NUM_SLOTS,
        embedding_dim=_EMBEDDING_DIM,
        feature_names=["media"],
    )
    return ManagedCollisionEmbeddingBagCollection(
        embedding_bag_collection=EmbeddingBagCollection(tables=[config], device=device),
        managed_collision_collection=ManagedCollisionCollection(
            managed_collision_modules={"media": mcm}, embedding_configs=[config]
        ),
    )


class DetachFallbackConfigTest(unittest.TestCase):
    def test_rejects_ebc(self) -> None:
        meta = torch.device("meta")
        with self.assertRaisesRegex(AssertionError, "need an EC"):
            _mc_ebc(mcm=_hash_zch(device=meta, detach_fallback=True), device=meta)

    def test_sharder_rejects_ebc(self) -> None:
        meta = torch.device("meta")
        module = _mc_ebc(mcm=_hash_zch(device=meta, detach_fallback=False), device=meta)
        ebc_sharder = EmbeddingBagCollectionSharder()
        # Flagged only after the MC-EBC's __init__ checked it.
        with patch.object(
            HashZchManagedCollisionModule,
            "detach_fallback",
            new_callable=PropertyMock,
            return_value=True,
        ), patch.object(
            ebc_sharder, "shard", autospec=True
        ) as shard, self.assertRaisesRegex(
            AssertionError, "need an EC"
        ):
            ShardedManagedCollisionEmbeddingBagCollection(
                module=module,
                table_name_to_parameter_sharding={},
                ebc_sharder=ebc_sharder,
                mc_sharder=ManagedCollisionCollectionSharder(),
                env=ShardingEnv.from_local(world_size=1, rank=0),
                device=meta,
            )
        shard.assert_not_called()

    def test_needs_owned_mask(self) -> None:
        meta = torch.device("meta")
        config = EmbeddingConfig(
            name="media",
            num_embeddings=_NUM_SLOTS,
            embedding_dim=_EMBEDDING_DIM,
            feature_names=["media"],
        )
        mcm = MCHManagedCollisionModule(
            zch_size=_NUM_SLOTS,
            device=meta,
            eviction_policy=DistanceLFU_EvictionPolicy(),
            eviction_interval=1,
        )
        # Flagged, but without owned_mask() to tell which IDs own their slots.
        setattr(mcm, "detach_fallback", True)  # noqa: B010
        with self.assertRaisesRegex(AssertionError, "has no owned_mask"):
            ManagedCollisionEmbeddingCollection(
                embedding_collection=EmbeddingCollection(tables=[config], device=meta),
                managed_collision_collection=ManagedCollisionCollection(
                    managed_collision_modules={"media": mcm},
                    embedding_configs=[config],
                ),
            )

    def test_needs_no_bag(self) -> None:
        with self.assertRaisesRegex(AssertionError, "requires no_bag"):
            HashZchManagedCollisionModule(
                zch_size=_NUM_SLOTS,
                device=torch.device("cpu"),
                total_num_buckets=WORLD_SIZE,
                detach_fallback=True,
            )

    def test_rejects_opt_in(self) -> None:
        with self.assertRaisesRegex(AssertionError, "opt_in_prob must be -1"):
            HashZchManagedCollisionModule(
                zch_size=_NUM_SLOTS,
                device=torch.device("cpu"),
                total_num_buckets=WORLD_SIZE,
                no_bag=True,
                opt_in_prob=50,
                detach_fallback=True,
            )
