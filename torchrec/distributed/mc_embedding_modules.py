#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar, Union

import torch
import torch.distributed as dist
from torch.autograd.profiler import record_function
from torchrec.distributed.embedding import (
    EmbeddingCollectionSharder,
    ShardedEmbeddingCollection,
)
from torchrec.distributed.embedding_types import (
    BaseEmbeddingSharder,
    EmbeddingComputeKernel,
    KJTList,
    ShardedEmbeddingModule,
)
from torchrec.distributed.embeddingbag import (
    EmbeddingBagCollectionSharder,
    ShardedEmbeddingBagCollection,
)
from torchrec.distributed.mc_modules import (
    ManagedCollisionCollectionSharder,
    ShardedManagedCollisionCollection,
)
from torchrec.distributed.types import (
    Awaitable,
    LazyAwaitable,
    Multistreamable,
    NoWait,
    ParameterSharding,
    QuantizedCommCodecs,
    ShardingEnv,
    ShardingType,
)
from torchrec.distributed.utils import append_prefix
from torchrec.modules.embedding_modules import (
    EmbeddingBagCollection,
    EmbeddingCollection,
)
from torchrec.modules.mc_embedding_modules import (
    BaseManagedCollisionEmbeddingCollection,
    ManagedCollisionEmbeddingBagCollection,
    ManagedCollisionEmbeddingCollection,
)
from torchrec.modules.mc_modules import (
    assert_no_pooled_detach_fallback,
    detach_fallback_tables,
)
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor, KeyedTensor


logger: logging.Logger = logging.getLogger(__name__)


ShrdCtx = TypeVar("ShrdCtx", bound=Multistreamable)


def _detach_rows(embedding: torch.Tensor, owned: torch.Tensor) -> torch.Tensor:
    torch._check(
        owned.size(0) == embedding.size(0),
        lambda: f"{owned.size()=}, {embedding.size()=}",
    )
    return torch.where(owned.unsqueeze(-1), embedding, embedding.detach())


def _detach_unowned(
    embeddings: List[torch.Tensor], owned_masks: List[Optional[torch.Tensor]]
) -> List[torch.Tensor]:
    """A fallback row reads another ID's embedding; detached, its gradient cannot
    write into that row."""
    assert len(embeddings) == len(
        owned_masks
    ), f"{len(embeddings)=}, {len(owned_masks)=}"
    return [
        embedding if owned is None else _detach_rows(embedding=embedding, owned=owned)
        for embedding, owned in zip(embeddings, owned_masks)
    ]


class BaseShardedManagedCollisionEmbeddingCollection(
    ShardedEmbeddingModule[
        KJTList,
        List[torch.Tensor],
        Tuple[LazyAwaitable[KeyedTensor], LazyAwaitable[Optional[KeyedJaggedTensor]]],
        ShrdCtx,
    ]
):
    def __init__(
        self,
        module: Union[
            ManagedCollisionEmbeddingBagCollection, ManagedCollisionEmbeddingCollection
        ],
        table_name_to_parameter_sharding: Dict[str, ParameterSharding],
        e_sharder: Union[EmbeddingBagCollectionSharder, EmbeddingCollectionSharder],
        mc_sharder: ManagedCollisionCollectionSharder,
        # TODO - maybe we need this to manage unsharded/sharded consistency/state consistency
        env: ShardingEnv,
        device: torch.device,
        module_fqn: Optional[str] = None,
    ) -> None:
        super().__init__()

        self._device = device
        self._env = env
        detaching_tables = detach_fallback_tables(
            managed_collision_collection=module._managed_collision_collection
        )
        self._detach_fallback: bool = bool(detaching_tables)

        if isinstance(module, ManagedCollisionEmbeddingBagCollection):
            assert isinstance(e_sharder, EmbeddingBagCollectionSharder)
            assert isinstance(module._embedding_module, EmbeddingBagCollection)
            # Again here, for a module whose flags changed after its __init__.
            assert_no_pooled_detach_fallback(tables=detaching_tables)
            self.bagged: bool = True

            self._embedding_module: ShardedEmbeddingBagCollection = e_sharder.shard(
                module._embedding_module,
                table_name_to_parameter_sharding,
                env=env,
                device=device,
                module_fqn=module_fqn,
            )
        else:
            assert isinstance(e_sharder, EmbeddingCollectionSharder)
            assert isinstance(module._embedding_module, EmbeddingCollection)
            self.bagged: bool = False

            # pyrefly: ignore[bad-assignment]
            self._embedding_module: ShardedEmbeddingCollection = e_sharder.shard(
                module._embedding_module,
                table_name_to_parameter_sharding,
                env=env,
                device=device,
                module_fqn=module_fqn,
            )
        # TODO: This is a hack since _embedding_module doesn't need input
        # dist, so eliminating it so all fused a2a will ignore it.
        self._embedding_module._has_uninitialized_input_dist = False
        embedding_shardings = (
            self._embedding_module._embedding_shardings
            if isinstance(self._embedding_module, ShardedEmbeddingBagCollection)
            else list(self._embedding_module._sharding_type_to_sharding.values())
        )
        self._managed_collision_collection: ShardedManagedCollisionCollection = (
            mc_sharder.shard(
                module._managed_collision_collection,
                table_name_to_parameter_sharding,
                env=env,
                device=device,
                embedding_shardings=embedding_shardings,
                # Sharded EC has already resolved the global
                # get_ec_index_dedup() policy and performs that input dedup
                # upstream. MCC must mirror the resulting per-module contract:
                # enabling another dedup here changes remapping semantics,
                # while forcing it off would diverge when EC dedup is enabled.
                use_index_dedup=(
                    self._embedding_module.use_index_dedup()
                    if isinstance(self._embedding_module, ShardedEmbeddingCollection)
                    else False
                ),
                module_fqn=module_fqn,
                sharding_types=self._embedding_module._sharding_types,
            )
        )
        if not self.bagged:
            # The sequence output dist sends back one row per id, so an EC cannot drop
            # the disable_fallback misses: its remap must keep them in place.
            for (
                table,
                mcm,
            ) in self._managed_collision_collection._managed_collision_modules.items():
                assert not getattr(mcm, "_disable_fallback", False) or getattr(
                    mcm, "_no_bag", False
                ), f"disable_fallback table {table} of an EC needs no_bag=True"
        self._free_features_storage_early: bool = False
        self._return_remapped_features: bool = module._return_remapped_features
        self._allow_in_place_embed_weight_update: bool = (
            module._allow_in_place_embed_weight_update
        )

        self._table_to_tbe_and_index = {}
        # FBGEMM reset metadata is indexed by feature, so a table's logical id is
        # the position of its first feature within the TBE.
        self._table_to_logical_table_ids: Dict[str, torch.Tensor] = {}
        for lookup in self._embedding_module._lookups:
            #  a function.
            # pyrefly: ignore[not-iterable]
            for emb_module in lookup._emb_modules:
                logical_table_idx = 0
                for table_idx, table in enumerate(emb_module._config.embedding_tables):
                    self._table_to_tbe_and_index[table.name] = (
                        emb_module._emb_module,
                        torch.tensor([table_idx], dtype=torch.int, device=self._device),
                    )
                    self._table_to_logical_table_ids[table.name] = torch.tensor(
                        [logical_table_idx], dtype=torch.int, device=self._device
                    )
                    logical_table_idx += table.num_features()
        self._buffer_ids: torch.Tensor = torch.tensor(
            [0], device=self._device, dtype=torch.int
        )

    def input_dist(
        self,
        ctx: ShrdCtx,
        features: KeyedJaggedTensor,
    ) -> Awaitable[Awaitable[KJTList]]:
        # TODO: resolve incompatibility with different contexts
        return self._managed_collision_collection.input_dist(
            # pyrefly: ignore[bad-argument-type]
            ctx,
            features,
        )

    def _evict(self, evictions_per_table: Dict[str, Optional[torch.Tensor]]) -> None:
        open_slots = None
        for table, evictions_indices_for_table in evictions_per_table.items():
            if evictions_indices_for_table is not None:
                tbe = self._table_to_tbe_and_index[table][0]
                logical_table_ids = self._table_to_logical_table_ids[table]
                pruned_indices_offsets = torch.tensor(
                    [0, evictions_indices_for_table.shape[0]],
                    dtype=torch.long,
                    device=self._device,
                )
                if open_slots is None:
                    open_slots = self._managed_collision_collection.open_slots()
                logger.info(
                    f"Table {table}: inserting {evictions_indices_for_table.numel()} ids with {open_slots[table].item()} open slots"
                )
                with torch.no_grad():
                    # embeddings, and optimizer state will be reset
                    tbe.reset_embedding_weight_momentum(
                        pruned_indices=evictions_indices_for_table.long(),
                        pruned_indices_offsets=pruned_indices_offsets,
                        logical_table_ids=logical_table_ids,
                        buffer_ids=self._buffer_ids,
                    )

                    if self.bagged:
                        table_weight_param = (
                            #  | Module` has no attribute `get_parameter`.
                            self._embedding_module.embedding_bags.get_parameter(
                                f"{table}.weight"
                            )
                        )
                    else:
                        table_weight_param = (
                            #  | Module` has no attribute `get_parameter`.
                            # pyrefly: ignore[missing-attribute]
                            self._embedding_module.embeddings.get_parameter(
                                f"{table}.weight"
                            )
                        )

                    init_fn = self._embedding_module._table_name_to_config[
                        table
                    ].init_fn
                    # Set evicted indices to original init_fn instead of all zeros
                    if self._allow_in_place_embed_weight_update:
                        # In-place update with .data to bypass PyTorch's autograd tracking.
                        # This is required for model training with multiple forward passes where the autograd graph
                        # is already created. Direct tensor modification would trigger PyTorch's in-place operation
                        # checks and invalidate gradients, while .data allows safe reinitialization of evicted
                        # embeddings without affecting the computational graph.
                        # pyrefly: ignore[not-callable, unsupported-operation]
                        table_weight_param.data[evictions_indices_for_table] = init_fn(
                            table_weight_param[evictions_indices_for_table]
                        )
                    else:
                        # pyrefly: ignore[not-callable, unsupported-operation]
                        table_weight_param[evictions_indices_for_table] = init_fn(
                            table_weight_param[evictions_indices_for_table]
                        )

    def compute(
        self,
        ctx: ShrdCtx,
        dist_input: KJTList,
    ) -> List[torch.Tensor]:
        with record_function("## compute:mcc ##"):
            remapped_kjt = self._managed_collision_collection.compute(
                # pyrefly: ignore[bad-argument-type]
                ctx,
                dist_input,
            )
            owned_masks = (
                self._managed_collision_collection.fallback_owned_masks(
                    dist_input=dist_input, remapped_kjts=remapped_kjt
                )
                if self._detach_fallback
                else None
            )
            evictions_per_table = self._managed_collision_collection.evict()

            self._evict(evictions_per_table)
            # pyrefly: ignore[missing-attribute]
            ctx.remapped_kjt = remapped_kjt
            # pyrefly: ignore[missing-attribute]
            ctx.evictions_per_table = evictions_per_table

            # pyrefly: ignore[bad-argument-type]
            embeddings = self._embedding_module.compute(ctx, remapped_kjt)
            if owned_masks is None:
                return embeddings
            return _detach_unowned(embeddings=embeddings, owned_masks=owned_masks)

    # pyrefly: ignore[bad-override]
    def output_dist(
        self,
        ctx: ShrdCtx,
        output: List[torch.Tensor],
    ) -> Tuple[LazyAwaitable[KeyedTensor], LazyAwaitable[Optional[KeyedJaggedTensor]]]:

        # pyrefly: ignore[bad-argument-type]
        ebc_awaitable = self._embedding_module.output_dist(ctx, output)

        if self._return_remapped_features:
            kjt_awaitable = self._managed_collision_collection.output_dist(
                # pyrefly: ignore[bad-argument-type]
                ctx,
                # pyrefly: ignore[missing-attribute]
                ctx.remapped_kjt,
            )
        else:
            kjt_awaitable = NoWait(None)

        # pyrefly: ignore[bad-return]
        return ebc_awaitable, kjt_awaitable

    def lookup_remapped_lengths_mask(self, features: KeyedJaggedTensor) -> torch.Tensor:
        return self._managed_collision_collection.lookup_remapped_lengths_mask(features)

    def sharded_parameter_names(self, prefix: str = "") -> Iterator[str]:
        for fqn, _ in self.named_parameters():
            yield append_prefix(prefix, fqn)
        for fqn, _ in self.named_buffers():
            yield append_prefix(prefix, fqn)

    def sync_hash_zch_weights(
        self,
        table_name: str,
        rank_to_global: torch.Tensor,
        survived: torch.Tensor,
        include_optimizer_state: bool,
        allreduce_fn: Callable[
            [
                Dict[torch.dtype, List[torch.Tensor]],
                str,
                dist.AllreduceCoalescedOptions,
            ],
            None,
        ],
        indices_slots: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Sync the embedding weights and optimizers states.

        Embedding weights that are still in the sync, are re-arranged to match the
        global ordering. The weights of the identites that aren't found in
        global are zeroed out. Certain replica may have identites that others don't,
        the count of which replica has the that row is recorded, and then used when
        doing the allreduce averaging. The rows for the reserved slots are averaged
        out.

        Args:
            table_name (str): the name of the table to get tbe.
            survived: Which local identities survived the sync/merging
            rank_to_global: Mapping from this rank i to the global identity for syncing
            include_optimizer_state (bool): whether to include optimizer state in the sync.
            allreduce_fn (Callable): the function to perform allreduce.
            indices_slots (Optional[torch.Tensor]): the indices of the reserved slots
        """
        # Grab tbe/optimizers
        tbe, table_idx = self._table_to_tbe_and_index[table_name]
        emb_t = tbe.split_embedding_weights()[table_idx]  # pyre-ignore[29]
        optimizer = tbe.get_optimizer_state()  # pyre-ignore[29]
        optim = optimizer[table_idx]["sum"] if optimizer else None

        # Re-arrange embedding tables, align all tables to global hash identities
        #  We use clone here because kernel async
        emb_t[rank_to_global[survived]] = emb_t[survived].clone()
        if optim is not None:
            optim[rank_to_global[survived]] = optim[survived].clone()

        # Zero out those that didn't survive global merge.
        #  This shouldn't zero out the reserved slots of the identities
        indices_zeroed = torch.where(rank_to_global == -1)[0]
        emb_t[indices_zeroed] = 0.0
        if optim is not None:
            optim[indices_zeroed] = 0.0

        # Do all reduce of tables/optimizers based on sums rather than Avg
        #    because later we divide by count to be the right 'Avg'
        opts = dist.AllreduceCoalescedOptions()
        opts.reduceOp = dist.ReduceOp.SUM
        allreduce_fn({emb_t.dtype: [emb_t]}, "## 2d_hash_weight_sync ##", opts)
        if include_optimizer_state and optim is not None:
            allreduce_fn({optim.dtype: [optim]}, "## 2d_hash_optimizer_sync ##", opts)

        # Broadcast the counts of non-zero rows
        emb_t_size = emb_t.shape[0]
        nonzero_counts = torch.zeros(
            (emb_t_size, 1),
            device=emb_t.device,
            requires_grad=False,
            dtype=torch.int32,
        )
        nonzero_counts[rank_to_global[survived]] = 1

        # Set the indices of the reserved slots to 1
        #   this causes all embedding weights of reserved slots to be averaged
        if indices_slots is not None:
            nonzero_counts[indices_slots] = 1

        # Allreduce the counts to get number of non-zero
        opts = dist.AllreduceCoalescedOptions()
        opts.reduceOp = dist.ReduceOp.SUM
        allreduce_fn(
            {nonzero_counts.dtype: [nonzero_counts]}, "## 2d_hash_counts_sync ##", opts
        )
        nonzero_counts[nonzero_counts == 0] = 1  # Handle division by zero

        # Divide the embedding tables by the number of non-zero rows
        emb_t /= nonzero_counts.to(emb_t.dtype)
        if include_optimizer_state and optim is not None:
            if optim.ndim == 2:
                optim /= nonzero_counts.to(optim.dtype)
            else:
                optim /= nonzero_counts.to(optim.dtype).squeeze()


M = TypeVar("M", bound=BaseManagedCollisionEmbeddingCollection)


class BaseManagedCollisionEmbeddingCollectionSharder(BaseEmbeddingSharder[M]):
    def __init__(
        self,
        e_sharder: Union[EmbeddingBagCollectionSharder, EmbeddingCollectionSharder],
        mc_sharder: ManagedCollisionCollectionSharder,
        qcomm_codecs_registry: Optional[Dict[str, QuantizedCommCodecs]] = None,
    ) -> None:
        super().__init__(qcomm_codecs_registry=qcomm_codecs_registry)
        self._e_sharder: Union[
            EmbeddingBagCollectionSharder, EmbeddingCollectionSharder
        ] = e_sharder
        self._mc_sharder: ManagedCollisionCollectionSharder = mc_sharder

    def shardable_parameters(
        self, module: BaseManagedCollisionEmbeddingCollection
    ) -> Dict[str, torch.nn.Parameter]:
        # pyrefly: ignore[bad-argument-type]
        return self._e_sharder.shardable_parameters(module._embedding_module)

    def compute_kernels(
        self,
        sharding_type: str,
        compute_device_type: str,
    ) -> List[str]:
        kernels = [
            EmbeddingComputeKernel.FUSED.value,
            EmbeddingComputeKernel.FUSED_UVM_CACHING.value,
            EmbeddingComputeKernel.FUSED_UVM.value,
            EmbeddingComputeKernel.KEY_VALUE.value,
        ]
        if (
            compute_device_type == "cuda"
            and sharding_type != ShardingType.DATA_PARALLEL.value
            and self._e_sharder.supports_fused_triton
        ):
            kernels.append(EmbeddingComputeKernel.FUSED_TRITON.value)
            kernels.append(EmbeddingComputeKernel.TRITON_UVM.value)
        return kernels

    def sharding_types(self, compute_device_type: str) -> List[str]:
        return list(
            set.intersection(
                set(self._e_sharder.sharding_types(compute_device_type)),
                set(self._mc_sharder.sharding_types(compute_device_type)),
            )
        )

    @property
    def fused_params(self) -> Optional[Dict[str, Any]]:
        # TODO: to be deprecate after planner get cache_load_factor from ParameterConstraints
        return self._e_sharder.fused_params
