#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging as logger
from abc import ABC, abstractmethod
from collections import Counter, OrderedDict
from collections.abc import Sequence
from functools import partial
from typing import cast, Dict, Iterable, List, NamedTuple, Optional, Tuple

import torch
from fbgemm_gpu.split_embedding_configs import EmbOptimType as OptimType
from fbgemm_gpu.split_table_batched_embeddings_ops import (
    EmbeddingLocation,
    SplitTableBatchedEmbeddingBagsCodegen,
)
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torchrec.distributed.batched_embedding_kernel import (
    BatchedFusedEmbedding,
    KeyValueEmbedding,
    KeyValueEmbeddingBag,
)
from torchrec.distributed.embedding import ShardedEmbeddingCollection
from torchrec.distributed.embedding_lookup import (
    BatchedFusedEmbeddingBag,
    GroupedEmbeddingsLookup,
    GroupedPooledEmbeddingsLookup,
)
from torchrec.distributed.embeddingbag import ShardedEmbeddingBagCollection
from torchrec.distributed.model_tracker.delta_store import DeltaStoreTrec
from torchrec.distributed.model_tracker.types import (
    TrackingMode,
    UniqueRows,
    UpdateMode,
)
from torchrec.distributed.utils import none_throws
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

UPDATE_MODE_MAP: Dict[TrackingMode, UpdateMode] = {
    # Only IDs are tracked, no additional state is stored.
    TrackingMode.ID_ONLY: UpdateMode.NONE,
    # TrackingMode.EMBEDDING utilizes UpdateMode.FIRST to ensure that
    # the earliest embedding values are stored since the last checkpoint
    # or snapshot. This mode is used for computing topk delta rows, which
    # is currently achieved by running (new_emb - old_emb).norm().topk().
    TrackingMode.EMBEDDING: UpdateMode.FIRST,
    # TrackingMode.MOMENTUM utilizes UpdateMode.LAST to ensure that
    # the most recent momentum values—capturing the accumulated gradient
    # direction and magnitude—are stored since the last batch.
    # This mode supports approximate top-k delta-row selection, can be
    # obtained by running momentum.norm().topk().
    TrackingMode.MOMENTUM_LAST: UpdateMode.LAST,
    # MOMENTUM_DIFF keeps a running sum of the square of the gradients per row.
    # Within each publishing interval, we track the starting value of this running
    # sum on all used rows and then do a lookup when ``get_delta`` is called to query
    # the latest sum. Then we can compute the delta of the two values and return them
    # together with the row ids.
    TrackingMode.MOMENTUM_DIFF: UpdateMode.FIRST,
    # The same as MOMENTUM_DIFF. Adding for backward compatibility.
    TrackingMode.ROWWISE_ADAGRAD: UpdateMode.FIRST,
}

# Tracking is current only supported for ShardedEmbeddingCollection and ShardedEmbeddingBagCollection.
SUPPORTED_MODULES = (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection)


def _uses_ssd_uvm_momentum(emb: KeyValueEmbedding | KeyValueEmbeddingBag) -> bool:
    tbe = emb.emb_module
    return (
        tbe.kv_zch_params is None
        and tbe.optimizer in (OptimType.ADAM, OptimType.PARTIAL_ROWWISE_ADAM)
        and EmbeddingLocation.MANAGED
        in cast(
            Sequence[EmbeddingLocation],
            getattr(tbe, "momentum1_physical_placements", ()),
        )
    )


class _MomentumRoute(NamedTuple):
    use_uvm: bool
    feature_fqns: tuple[str | None, ...]


_MomentumHook = tuple[
    GroupedEmbeddingsLookup | GroupedPooledEmbeddingsLookup,
    dict[int, _MomentumRoute],
]


class ModelDeltaTracker(ABC):
    r"""

    Abstract base class for ModelDeltaTracker that provides a way to track and retrieve unique IDs for supported modules,
    along with optional support for tracking corresponding embeddings or states. This is useful for identifying and
    retrieving the latest delta or unique rows for a given model, which can help compute topk or to stream updated
    embeddings from predictors to trainers during online training.

    """

    DEFAULT_CONSUMER: str = "default"

    @abstractmethod
    def record_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
        raw_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Records the IDs from a given KeyedJaggedTensor and their corresponding embeddings/parameter states.

        Args:
            emb_module (nn.Module): The embedding module in which the lookup was performed.
            kjt (KeyedJaggedTensor): The KeyedJaggedTensor containing IDs to record.
            states (torch.Tensor): The embeddings or states corresponding to the IDs in the kjt.
        """
        ...

    @abstractmethod
    def get_unique_ids(self, consumer: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Return a dictionary of hit local IDs for each sparse feature.

        Args:
            consumer (str, optional): The consumer to retrieve unique IDs for.
        """
        ...

    @abstractmethod
    def get_unique(
        self,
        consumer: Optional[str] = None,
        top_percentage: Optional[float] = 1.0,
        per_table_percentage: Optional[Dict[str, Tuple[float, str]]] = None,
        sorted_by_indices: Optional[bool] = True,
    ) -> Dict[str, UniqueRows]:
        """
        Return a dictionary of hit local IDs and parameter states / embeddings for each sparse feature.

        Args:
            consumer (str, optional): The consumer to retrieve delta values for.
        """
        ...

    @abstractmethod
    def clear(self, consumer: Optional[str] = None) -> None:
        """
        Clear tracked IDs for a given consumer.

        Args:
            consumer (str, optional): The consumer to clear IDs/States for.
        """
        ...

    def step(self) -> None:
        """
        Advance the batch index for all consumers.
        """
        pass


class ModelDeltaTrackerTrec(ModelDeltaTracker):
    r"""

    ModelDeltaTrackerTrec provides a way to track and retrieve unique IDs for supported modules, along with optional support
    for tracking corresponding embeddings or states. This is useful for identifying and retrieving the latest delta or
    unique rows for a given model, which can help compute topk or to stream updated embeddings from predictors to trainers during
    online training. Unique IDs or states can be retrieved by calling the get_delta() method.

    Args:
        model (nn.Module): the model to track.
        consumers (List[str], optional): list of consumers to track. Each consumer will
            have its own batch offset index. Every get_delta and get_delta_ids invocation will
            only return the new values for the given consumer since last call.
        delete_on_read (bool, optional): whether to delete the tracked ids after all consumers have read them.
        auto_compact (bool, optional): Trigger compaction automatically during communication at each train cycle.
        When set false, compaction is triggered at get_delta() call. Default: False.
        mode (TrackingMode, optional): tracking mode to use from supported tracking modes. Default: TrackingMode.ID_ONLY.
        fqns_to_skip (Iterable[str], optional): list of FQNs to skip tracking. Default: None.

    """

    def __init__(
        self,
        model: nn.Module,
        consumers: Optional[List[str]] = None,
        delete_on_read: bool = True,
        auto_compact: bool = False,
        mode: TrackingMode = TrackingMode.ID_ONLY,
        fqns_to_skip: Iterable[str] = (),
    ) -> None:
        self._model = model
        self._consumers: List[str] = consumers or [self.DEFAULT_CONSUMER]
        self._delete_on_read = delete_on_read
        self._auto_compact = auto_compact
        self._mode = mode
        self._fqn_to_feature_map: Dict[str, List[str]] = {}
        self._fqns_to_skip: tuple[str, ...] = tuple(fqns_to_skip)

        logger.info(f"Model tracker enabled for {type(model.module)}")

        # per_consumer_batch_idx is used to track the batch index for each consumer.
        # This is used to retrieve the delta values for a given consumer as well as
        # start_ids for compaction window.
        self.per_consumer_batch_idx: Dict[str, int] = {
            c: -1 for c in (consumers or [self.DEFAULT_CONSUMER])
        }
        logger.info(f"Model tracker Consumers: {self.per_consumer_batch_idx}")
        self.curr_batch_idx: int = 0
        self.curr_compact_index: int = 0

        # from module FQN to ShardedEmbeddingCollection/ShardedEmbeddingBagCollection
        self.tracked_modules: Dict[str, nn.Module] = {}
        self.table_to_fqn: Dict[str, str] = {}
        self.feature_to_fqn: Dict[str, str] = {}
        # Generate the mapping from FQN to feature names.
        self.fqn_to_feature_names()
        # Validate is the mode is supported for the given module and initialize tracker functions
        self._validate_and_init_tracker_fns()

        self.store: DeltaStoreTrec = DeltaStoreTrec(UPDATE_MODE_MAP[self._mode])

        # Mapping feature name to corresponding FQNs. This is used for retrieving
        # the FQN associated with a given feature name in record_lookup().
        for fqn, feature_names in self._fqn_to_feature_map.items():
            for feature_name in feature_names:
                if feature_name in self.feature_to_fqn:
                    logger.warning(
                        f"Duplicate feature name: {feature_name} in fqn {fqn}"
                    )
                    continue
                self.feature_to_fqn[feature_name] = fqn
        logger.info(f"feature_to_fqn: {self.feature_to_fqn}")

    def step(self) -> None:
        # Move batch index forward for all consumers.
        self.curr_batch_idx += 1

    def trigger_compaction(self) -> None:
        if self.curr_compact_index >= self.curr_batch_idx:
            # only trigger compaction once per iteration
            return

        # TODO: May need to revisit the compaction logic with multiple consmers.
        # At present we take the max per_consumer_batch_idx to ensure we only compact
        # newely received lookups

        # The trigger_compaction() function is expected to overlap with comms to hide
        # compaction compute overhead. Currently, we overlap compaction with odist
        # because ID tracking occurs during local embedding lookup, which takes place
        # before odist. This way, auto_compact always merges all past IDs tensors since
        # the last get_delta call into a single IDs tensor per FQN.
        #
        # For delete_on_read=True, get_delta() should delete up to per_consumer_batch_idx
        # (exclusive). So the compaction should start from per_consumer_batch_idx.
        #
        # For delete_on_read=False, get_delta() won't delete tensors, but it does advance
        # per_consumer_batch_idx accordingly, where all ids prior to per_consumer_batch_idx (exclusive)
        # should have been compacted into one tensor regardless of auto_compact=True/False.
        # Therefore, all future compactions should start from per_consumer_batch_idx.
        start_idx = max(self.per_consumer_batch_idx.values())
        end_idx = self.curr_batch_idx
        if start_idx < end_idx:
            self.compact(start_idx=start_idx, end_idx=end_idx)

            # Update the current compact index to the end index to avoid duplicate compaction.
            self.curr_compact_index = end_idx

    def record_lookup(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: Optional[nn.Module] = None,
        raw_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Records the IDs from a given KeyedJaggedTensor and their corresponding embeddings/parameter states.

        This method is run post-lookup, after the embedding lookup has been performed,
        as it needs access to both the input IDs and the resulting embeddings.

        This function processes the input KeyedJaggedTensor and records either just the IDs
        (in ID_ONLY mode) or both IDs and their corresponding embeddings (in EMBEDDING mode).

        Args:
            emb_module (nn.Module): The embedding module in which the lookup was performed.
            kjt (KeyedJaggedTensor): The KeyedJaggedTensor containing IDs to record.
            states (torch.Tensor): The embeddings or states corresponding to the IDs in the kjt.
        """

        # In ID_ONLY mode, we only track feature IDs received in the current batch.
        if self._mode == TrackingMode.ID_ONLY:
            self.record_ids(kjt)
        # In EMBEDDING mode, we track per feature IDs and corresponding embeddings received in the current batch.
        elif self._mode == TrackingMode.EMBEDDING:
            self.record_embeddings(kjt, states)
        # In MOMENTUM_LAST mode, we track per feature IDs and corresponding momentum values received in the current batch.
        elif self._mode == TrackingMode.MOMENTUM_LAST:
            self.record_momentum(none_throws(emb_module), kjt)
        elif (
            self._mode == TrackingMode.MOMENTUM_DIFF
            or self._mode == TrackingMode.ROWWISE_ADAGRAD
        ):
            self.record_rowwise_optim_state(none_throws(emb_module), kjt)
        else:
            raise NotImplementedError(f"Tracking mode {self._mode} is not supported")

    def record_ids(self, kjt: KeyedJaggedTensor) -> None:
        """
        Record Ids from a given KeyedJaggedTensor.

        Args:
            kjt (KeyedJaggedTensor): the KeyedJaggedTensor to record.
        """
        per_table_ids: Dict[str, List[torch.Tensor]] = {}
        for key in kjt.keys():
            table_fqn = self.feature_to_fqn[key]
            ids_list: List[torch.Tensor] = per_table_ids.get(table_fqn, [])
            ids_list.append(kjt[key].values())
            per_table_ids[table_fqn] = ids_list

        for table_fqn, ids_list in per_table_ids.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=torch.cat(ids_list),
                states=None,
            )

    def record_embeddings(
        self, kjt: KeyedJaggedTensor, embeddings: torch.Tensor
    ) -> None:
        """
        Record Ids along with Embeddings from a given KeyedJaggedTensor and embeddings.

        Args:
            kjt (KeyedJaggedTensor): the KeyedJaggedTensor to record.
            embeddings (torch.Tensor): the embeddings to record.
        """
        per_table_ids: Dict[str, List[torch.Tensor]] = {}
        per_table_emb: Dict[str, List[torch.Tensor]] = {}
        assert embeddings.numel() % kjt.values().numel() == 0, (
            f"ids and embeddings size mismatch, expect [{kjt.values().numel()} * emb_dim], "
            f"but got {embeddings.numel()}"
        )
        embeddings_2d = embeddings.view(kjt.values().numel(), -1)

        offset: int = 0
        for key in kjt.keys():
            table_fqn = self.feature_to_fqn[key]
            ids_list: List[torch.Tensor] = per_table_ids.get(table_fqn, [])
            emb_list: List[torch.Tensor] = per_table_emb.get(table_fqn, [])

            ids = kjt[key].values()
            ids_list.append(ids)
            emb_list.append(embeddings_2d[offset : offset + ids.numel()])
            offset += ids.numel()

            per_table_ids[table_fqn] = ids_list
            per_table_emb[table_fqn] = emb_list

        for table_fqn, ids_list in per_table_ids.items():
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=table_fqn,
                ids=torch.cat(ids_list),
                states=torch.cat(per_table_emb[table_fqn]),
            )

    def _record_registered_momentum(
        self,
        kjt: KeyedJaggedTensor,
        states: torch.Tensor,
        emb_module: nn.Module | None,
        *,
        routes: dict[int, _MomentumRoute],
    ) -> None:
        module = none_throws(emb_module)
        route = routes.get(id(module))
        if route is not None and all(fqn is None for fqn in route.feature_fqns):
            return
        if route is None or not route.use_uvm:
            self.record_momentum(
                module, kjt, feature_fqns=route.feature_fqns if route else None
            )
            return

        assert isinstance(module, (KeyValueEmbedding, KeyValueEmbeddingBag))
        tbe = module.emb_module
        iter_data = none_throws(tbe.current_iter_data)
        states_by_table = tbe.split_optimizer_states()
        # Use the indices and offsets SSD actually consumed after bounds checking.
        # Fetch one offset per feature slot, not every per-bag offset.
        feature_slots = torch.tensor(
            kjt.lengths_offset_per_key(),
            device=iter_data.offsets.device,
            dtype=torch.long,
        )
        offsets = iter_data.offsets.index_select(0, feature_slots).tolist()
        for fqn, table_idx, start, end in zip(
            route.feature_fqns,
            tbe.feature_table_map,
            offsets[:-1],
            offsets[1:],
            strict=True,
        ):
            if fqn is None:
                continue
            momentum1 = states_by_table[table_idx][0]
            if momentum1.size(0) == 0:
                continue
            # Feature names can repeat. SSD assigns IDs by feature slot.
            ids = iter_data.indices[start:end]
            ids = ids[(ids >= 0) & (ids < momentum1.size(0))]
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=fqn,
                ids=ids,
                states=momentum1[ids].norm(dim=1),
            )

    def record_momentum(
        self,
        emb_module: nn.Module,
        kjt: KeyedJaggedTensor,
        *,
        feature_fqns: tuple[str | None, ...] | None = None,
    ) -> None:
        # FIXME: this is the momentum from last iteration, use momentum from current iter
        # for correctness.
        if feature_fqns is not None and all(fqn is None for fqn in feature_fqns):
            return
        # pyrefly: ignore[missing-attribute]
        momentum = emb_module._emb_module.momentum1_dev
        # FIXME: support multiple tables per group, information can be extracted from
        # module._config (i.e., GroupedEmbeddingConfig)
        # pyrefly: ignore[missing-attribute]
        momentum_rows = momentum.view(-1, emb_module._config.embedding_dims()[0])
        if feature_fqns is not None and None in feature_fqns:
            ranges = kjt.offset_per_key()
            for fqn, start, end in zip(
                feature_fqns, ranges[:-1], ranges[1:], strict=True
            ):
                if fqn is not None:
                    ids = kjt.values()[start:end]
                    self.store.append(
                        batch_idx=self.curr_batch_idx,
                        fqn=fqn,
                        ids=ids,
                        states=momentum_rows[ids].norm(dim=1),
                    )
            return

        states = momentum_rows[kjt.values()].norm(dim=1)
        offsets: torch.Tensor = torch.ops.fbgemm.asynchronous_complete_cumsum(
            torch.tensor(kjt.length_per_key(), dtype=torch.int64)
        )
        assert (
            kjt.values().numel() == states.numel()
        ), f"number of ids and states mismatch, expect {kjt.values()=}, {kjt.values().numel()}, but got {states.numel()} "

        if feature_fqns is not None:
            for fqn, start, end in zip(
                feature_fqns, offsets[:-1], offsets[1:], strict=True
            ):
                if fqn is not None:
                    self.store.append(
                        batch_idx=self.curr_batch_idx,
                        fqn=fqn,
                        ids=kjt.values()[start:end],
                        states=states[start:end],
                    )
            return

        for i, key in enumerate(kjt.keys()):
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=self.feature_to_fqn[key],
                ids=kjt[key].values(),
                states=states[offsets[i] : offsets[i + 1]],
            )

    def record_rowwise_optim_state(
        self,
        emb_module: nn.Module,
        kjt: KeyedJaggedTensor,
    ) -> None:
        opt_states: List[List[torch.Tensor]] = (
            #  `split_optimizer_states`.
            # pyrefly: ignore[missing-attribute]
            emb_module._emb_module.split_optimizer_states()
        )
        proxy: torch.Tensor = torch.cat([state[0] for state in opt_states])
        states = proxy[kjt.values()]
        assert (
            kjt.values().numel() == states.numel()
        ), f"number of ids and states mismatch, expect {kjt.values()=}, {kjt.values().numel()}, but got {states.numel()} "
        offsets: torch.Tensor = torch.ops.fbgemm.asynchronous_complete_cumsum(
            torch.tensor(kjt.length_per_key(), dtype=torch.int64)
        )
        for i, key in enumerate(kjt.keys()):
            fqn = self.feature_to_fqn[key]
            per_key_states = states[offsets[i] : offsets[i + 1]]
            self.store.append(
                batch_idx=self.curr_batch_idx,
                fqn=fqn,
                ids=kjt[key].values(),
                states=per_key_states,
            )

    def get_latest(self) -> Dict[str, torch.Tensor]:
        ret: Dict[str, torch.Tensor] = {}
        for module in self.tracked_modules.values():
            # pyrefly: ignore[not-iterable]
            for lookup in module._lookups:
                if isinstance(lookup, DistributedDataParallel):
                    continue
                for embs_module in lookup._emb_modules:
                    assert isinstance(
                        embs_module, (BatchedFusedEmbeddingBag, BatchedFusedEmbedding)
                    ), f"expect BatchedFusedEmbeddingBag or BatchedFusedEmbedding, but {type(embs_module)} found"
                    tbe = embs_module._emb_module

                    assert isinstance(tbe, SplitTableBatchedEmbeddingBagsCodegen)
                    table_names = [t.name for t in embs_module._config.embedding_tables]
                    opt_states = tbe.split_optimizer_states()
                    assert len(table_names) == len(opt_states)

                    for i, table_name in enumerate(table_names):
                        emb_fqn = self.table_to_fqn[table_name]
                        table_state = opt_states[i][0]
                        assert (
                            emb_fqn not in ret
                        ), f"a table with {emb_fqn} already exists"
                        ret[emb_fqn] = table_state

        return ret

    def get_unique_ids(self, consumer: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Return a dictionary of hit local IDs for each sparse feature. Ids are
        first keyed by submodule FQN.

        Args:
            consumer (str, optional): The consumer to retrieve unique IDs for. If not specified, "default" is used as the default consumer.
        """
        per_table_delta_rows = self.get_unique(consumer)
        return {fqn: delta_rows.ids for fqn, delta_rows in per_table_delta_rows.items()}

    def get_unique(
        self,
        consumer: Optional[str] = None,
        top_percentage: Optional[float] = 1.0,
        per_table_percentage: Optional[Dict[str, Tuple[float, str]]] = None,
        sorted_by_indices: Optional[bool] = True,
    ) -> Dict[str, UniqueRows]:
        """
        Return a dictionary of hit local IDs and parameter states / embeddings for each sparse feature. The Values are first keyed by submodule FQN.

        Args:
            consumer (str, optional): The consumer to retrieve delta values for. If not specified, "default" is used as the default consumer.
        """
        consumer = consumer or self.DEFAULT_CONSUMER
        assert (
            consumer in self.per_consumer_batch_idx
        ), f"consumer {consumer} not present in {self.per_consumer_batch_idx.values()}"

        index_end: int = self.curr_batch_idx + 1
        index_start = max(self.per_consumer_batch_idx.values())

        # In case of multiple consumers, it is possible that the previous consumer has already compact these indices
        # and index_start could be equal to index_end, in which case we should not compact again.
        if index_start < index_end:
            self.compact(index_start, index_end)
        tracker_rows = self.store.get_unique(
            from_idx=self.per_consumer_batch_idx[consumer]
        )
        self.per_consumer_batch_idx[consumer] = index_end
        if self._delete_on_read:
            self.store.delete(up_to_idx=min(self.per_consumer_batch_idx.values()))

        if self._mode in (TrackingMode.MOMENTUM_DIFF, TrackingMode.ROWWISE_ADAGRAD):
            square_sum_map = self.get_latest()
            for fqn, rows in tracker_rows.items():
                assert (
                    fqn in square_sum_map
                ), f"{fqn} not found in {square_sum_map.keys()}"
                # pyrefly: ignore[unsupported-operation]
                rows.states = square_sum_map[fqn][rows.ids] - rows.states

        return tracker_rows

    def get_tracked_modules(self) -> Dict[str, nn.Module]:
        """
        Returns a dictionary of tracked modules.
        """
        return self.tracked_modules

    def fqn_to_feature_names(self) -> Dict[str, List[str]]:
        """
        Returns a mapping of FQN to feature names from all Supported Modules [EmbeddingCollection and EmbeddingBagCollection] present in the given model.
        """
        if (self._fqn_to_feature_map is not None) and len(self._fqn_to_feature_map) > 0:
            return self._fqn_to_feature_map

        table_to_feature_names: Dict[str, List[str]] = OrderedDict()
        for fqn, named_module in self._model.named_modules():
            split_fqn = fqn.split(".")
            # Skipping partial FQNs present in fqns_to_skip
            # TODO: Validate if we need to support more complex patterns for skipping fqns
            should_skip = False
            for fqn_to_skip in self._fqns_to_skip:
                if fqn_to_skip in split_fqn:
                    logger.info(f"Skipping {fqn} because it is part of fqns_to_skip")
                    should_skip = True
                    break
            if should_skip:
                continue
            # Using FQNs of the embedding and mapping them to features as state_dict() API uses these to key states.
            if isinstance(named_module, SUPPORTED_MODULES):
                for table_name, config in named_module._table_name_to_config.items():
                    logger.info(
                        f"Found {table_name} for {fqn} with features {config.feature_names}"
                    )
                    table_to_feature_names[table_name] = config.feature_names
                    self.tracked_modules[self._clean_fqn_fn(fqn)] = named_module
            for table_name in table_to_feature_names:
                # Using the split FQN to get the exact table name matching. Otherwise, checking "table_name in fqn"
                # will incorrectly match fqn with all the table names that have the same prefix
                if table_name in split_fqn:
                    embedding_fqn = self._clean_fqn_fn(fqn)
                    if table_name in self.table_to_fqn:
                        # Sanity check for validating that we don't have more then one table mapping to same fqn.
                        logger.warning(
                            f"Override {self.table_to_fqn[table_name]} with {embedding_fqn} for entry {table_name}"
                        )
                    self.table_to_fqn[table_name] = embedding_fqn
            logger.info(f"Table to fqn: {self.table_to_fqn}")
        flatten_names = [
            name for names in table_to_feature_names.values() for name in names
        ]
        # TODO: Validate if there is a better way to handle duplicate feature names.
        # Logging a warning if duplicate feature names are found across tables, but continue execution as this could be a valid case.
        if len(set(flatten_names)) != len(flatten_names):
            counts = Counter(flatten_names)
            duplicates = [item for item, count in counts.items() if count > 1]
            logger.warning(f"duplicate feature names found: {duplicates}")

        fqn_to_feature_names: Dict[str, List[str]] = OrderedDict()
        for table_name in table_to_feature_names:
            if table_name not in self.table_to_fqn:
                # This is likely unexpected, where we can't locate the FQN associated with this table.
                logger.warning(
                    f"Table {table_name} not found in {self.table_to_fqn}, skipping"
                )
                continue
            fqn_to_feature_names[self.table_to_fqn[table_name]] = (
                table_to_feature_names[table_name]
            )
        self._fqn_to_feature_map = fqn_to_feature_names
        return fqn_to_feature_names

    def clear(self, consumer: Optional[str] = None) -> None:
        """
        Clear tracked IDs for a given consumer.

        Args:
            consumer (str, optional): The consumer to clear IDs/States for. If not specified, "default" is used as the default consumer.
        """
        # 1. If consumer is None, delete globally.
        if consumer is None:
            self.store.delete()
            return

        assert (
            consumer in self.per_consumer_batch_idx
        ), f"consumer {consumer} not found in {self.per_consumer_batch_idx.values()}"

        # 2. For single consumer, we can just delete all ids
        if len(self.per_consumer_batch_idx) == 1:
            self.store.delete()
            return

    def compact(self, start_idx: int, end_idx: int) -> None:
        """
        Compact tracked IDs for a given range of indices.

        Args:
            start_idx (int): Starting index for compaction.
            end_idx (int): Ending index for compaction.
        """
        self.store.compact(start_idx, end_idx)

    def _clean_fqn_fn(self, fqn: str) -> str:
        # strip FQN prefixes added by DMP and other TorchRec operations to match state dict FQN
        # handles both "_dmp_wrapped_module.module." and "module." prefixes
        prefixes_to_strip = ["_dmp_wrapped_module.module.", "module."]
        for prefix in prefixes_to_strip:
            if fqn.startswith(prefix):
                return fqn[len(prefix) :]
        return fqn

    def _prepare_momentum_last_hooks(
        self,
        raw_module_fqn: str,
        module: ShardedEmbeddingCollection | ShardedEmbeddingBagCollection,
    ) -> list[_MomentumHook]:
        is_pooled = isinstance(module, ShardedEmbeddingBagCollection)
        table_container = "embedding_bags" if is_pooled else "embeddings"
        scoped_prefix = ".".join(filter(None, (raw_module_fqn, table_container)))
        skipped = set(self._fqns_to_skip)
        seen_uvm_tables: set[str] = set()
        hooks: list[_MomentumHook] = []
        for lookup in module._lookups:
            assert isinstance(
                lookup, (GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup)
            )
            routes: dict[int, _MomentumRoute] = {}
            for emb, config in zip(
                lookup._emb_modules, lookup.grouped_configs, strict=True
            ):
                use_uvm = isinstance(
                    emb, (KeyValueEmbedding, KeyValueEmbeddingBag)
                ) and (_uses_ssd_uvm_momentum(emb))
                feature_fqns: list[str | None] = []
                for table in config.embedding_tables:
                    raw_fqn = f"{scoped_prefix}.{table.name}"
                    if not skipped.isdisjoint(raw_fqn.split(".")):
                        feature_fqns.extend(None for _ in table.feature_names)
                        continue
                    fqn = self._clean_fqn_fn(raw_fqn)
                    if use_uvm:
                        if (
                            table.local_cols != table.embedding_dim
                            or table.name in seen_uvm_tables
                        ):
                            raise ValueError(
                                f"MOMENTUM_LAST with UVM optimizer state does not support "
                                f"column-sharded or repeated table {fqn!r} on this rank"
                            )
                        seen_uvm_tables.add(table.name)
                    feature_fqns.extend(fqn for _ in table.feature_names)
                    self._fqn_to_feature_map.setdefault(fqn, table.feature_names)
                routes[id(emb)] = _MomentumRoute(use_uvm, tuple(feature_fqns))
            hooks.append((lookup, routes))
        return hooks

    def _validate_and_init_tracker_fns(self) -> None:
        "To validate the mode is supported for the given module"
        if self._mode == TrackingMode.MOMENTUM_LAST:
            # Validate every lookup before installing any callback.
            tracked_ids = {id(module) for module in self.tracked_modules.values()}
            hooks = [
                hook
                for raw_fqn, module in self._model.named_modules()
                if id(module) in tracked_ids
                and isinstance(
                    module, (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection)
                )
                for hook in self._prepare_momentum_last_hooks(raw_fqn, module)
            ]
            for lookup, routes in hooks:
                lookup.register_optim_state_tracker_fn(
                    partial(self._record_registered_momentum, routes=routes)
                )
            if self._auto_compact:
                for module in self.tracked_modules.values():
                    assert isinstance(
                        module,
                        (ShardedEmbeddingCollection, ShardedEmbeddingBagCollection),
                    )
                    module.register_post_odist_tracker_fn(self.trigger_compaction)
            return

        for module in self.tracked_modules.values():
            # EMBEDDING mode is only supported for ShardedEmbeddingCollection
            assert not (
                isinstance(module, ShardedEmbeddingBagCollection)
                and self._mode == TrackingMode.EMBEDDING
            ), "EBC's lookup returns pooled embeddings and currently, we do not support tracking raw embeddings."

            if (
                self._mode == TrackingMode.ID_ONLY
                or self._mode == TrackingMode.EMBEDDING
            ):
                # register post lookup function
                # pyrefly: ignore[not-callable]
                module.register_post_lookup_tracker_fn(self.record_lookup)
            elif (
                self._mode == TrackingMode.ROWWISE_ADAGRAD
                or self._mode == TrackingMode.MOMENTUM_DIFF
            ):
                # pyrefly: ignore[not-iterable]
                for lookup in module._lookups:
                    if isinstance(
                        lookup,
                        (GroupedEmbeddingsLookup, GroupedPooledEmbeddingsLookup),
                    ):
                        for emb in lookup._emb_modules:
                            assert (
                                isinstance(
                                    emb,
                                    (BatchedFusedEmbedding, BatchedFusedEmbeddingBag),
                                )
                                and emb._emb_module.optimizer
                                # TorchRec maps ROWWISE_ADAGRAD to EXACT_ROWWISE_ADAGRAD
                                == OptimType.EXACT_ROWWISE_ADAGRAD
                                or OptimType.PARTIAL_ROWWISE_ADAM
                            )
                            lookup.register_optim_state_tracker_fn(self.record_lookup)
            else:
                raise NotImplementedError(
                    f"Tracking mode {self._mode} is not supported"
                )
            # register auto compaction function at odist
            if self._auto_compact:
                # pyrefly: ignore[not-callable]
                module.register_post_odist_tracker_fn(self.trigger_compaction)
