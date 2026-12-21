#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import bisect
import json
import logging
from copy import deepcopy
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    OrderedDict,
    Set,
    Tuple,
    Union,
)

import torch
from torch import optim
from torch.distributed._shard.sharded_tensor import ShardedTensor
from torch.distributed.tensor import DTensor

OptimizerFactory = Callable[[List[Union[torch.Tensor, ShardedTensor]]], optim.Optimizer]

logger: logging.Logger = logging.getLogger(__name__)

# With ``side_stream_small_optimizers``, optimizers with fewer param elements
# than this step on a side stream.
_SIDE_STREAM_MAX_NUMEL: int = 1 << 26
# Device types on which ``side_stream_small_optimizers`` uses a side stream.
_SIDE_STREAM_DEVICE_TYPES: Tuple[str, ...] = ("cuda",)
# The side stream of each device, made on first use.
_SIDE_STREAMS: Dict[torch.device, Any] = {}


class KeyedOptimizer(optim.Optimizer):
    """
    Takes a dict of parameters and exposes state_dict by parameter key.

    This implementation is much stricter than the one in torch.Optimizer:
    it requires implementations to fully initialize their state during first optimization iteration,
    and it prohibits loading an empty state into already initialized KeyedOptimizer and vise versa.

    It also doesn't expose param_groups in state_dict() by default
    Old behavior can be switch on by setting save_param_groups flag.
    The reason is that during distributed training not all parameters are present on all ranks
    and we identify param_group by its parameters.
    In addition to that, param_groups are typically re-set during training initialization,
    so it makes little sense to save them as a part of the state to begin with.
    """

    def __init__(
        self,
        params: Mapping[str, Union[torch.Tensor, ShardedTensor]],
        state: Mapping[Any, Any],
        param_groups: Collection[Mapping[str, Any]],
    ) -> None:
        torch._C._log_api_usage_once(f"torchrec.optim.{self.__class__.__name__}")

        # TODO: remove these and call super().__init__()
        # super().__init__ calls add_param_group, which we've explicitly marked as not implemented.
        # However, we need to ensure that all Optimizer member variables are created.
        self._optimizer_step_pre_hooks: Dict[int, Callable] = OrderedDict()
        self._optimizer_step_post_hooks: Dict[int, Callable] = OrderedDict()

        # pyrefly: ignore[bad-override]
        self.state: Mapping[Any, Any] = state
        # pyrefly: ignore[bad-override]
        self.param_groups: Collection[Mapping[str, Any]] = param_groups
        self.params = params
        self.defaults: Dict[str, Any] = {"_save_param_groups": False}

        params_set = set(params.values())
        non_param_state_keys = [key for key in self.state if key not in params_set]
        if len(non_param_state_keys) > 0:
            raise ValueError(
                "All state keys must be params. The following keys are not: {}.".format(
                    non_param_state_keys
                )
            )

    @staticmethod
    def _extract_state_dict_content(
        input_dict: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Converts nested dictionary with objects with state dict functionality.

        Args:
            input_dict (Dict[str, Any]): Nested dictionary containing objects with
                state dict functionality.

        Output:
            output_dict (Dict[str, Any]): Nested dictionary where the terminal values
                cannot have state dict functionality.

        """
        result = {}
        for k, v in input_dict.items():
            if isinstance(v, dict):
                result[k] = KeyedOptimizer._extract_state_dict_content(v)
            elif hasattr(v, "state_dict") and callable(v.state_dict):
                # pyrefly: ignore[unsupported-operation]
                result[k] = v.state_dict()
            else:
                result[k] = v
        return result

    @staticmethod
    def _update_param_state_dict_object(
        current_param_state_dict: Dict[str, Any],
        param_state_dict_to_load: Dict[str, Any],
        parent_keys: List[Union[str, int, float, bool, None]],
    ) -> None:
        # Import at function level to avoid circular dependency.
        from torchrec.distributed.shards_wrapper import LocalShardsWrapper

        for k, v in current_param_state_dict.items():
            new_v = param_state_dict_to_load[k]
            parent_keys.append(k)

            if isinstance(v, dict):
                KeyedOptimizer._update_param_state_dict_object(
                    v,
                    new_v,
                    parent_keys,
                )
            elif hasattr(v, "load_state_dict") and callable(v.load_state_dict):
                v.load_state_dict(new_v)
            elif isinstance(v, ShardedTensor):
                assert isinstance(new_v, ShardedTensor)
                num_shards = len(v.local_shards())
                num_new_shards = len(new_v.local_shards())
                if num_shards != num_new_shards:
                    raise ValueError(
                        f"Different number of shards {num_shards} vs {num_new_shards} for the path of {json.dumps(parent_keys)}"
                    )
                for shard, new_shard in zip(v.local_shards(), new_v.local_shards()):
                    # CW sharding can create different size tensors
                    if shard.tensor.shape != new_shard.tensor.shape:
                        # Resize the tensor to match the new shape
                        shard.tensor.resize_(new_shard.tensor.shape)
                    shard.tensor.detach().copy_(new_shard.tensor)
            elif isinstance(v, DTensor):
                assert isinstance(new_v, DTensor)
                if isinstance(v.to_local(), LocalShardsWrapper):
                    assert isinstance(new_v.to_local(), LocalShardsWrapper)
                    # pyrefly: ignore[missing-attribute]
                    num_shards = len(v.to_local().local_shards())
                    # pyrefly: ignore[missing-attribute]
                    num_new_shards = len(new_v.to_local().local_shards())
                    if num_shards != num_new_shards:
                        raise ValueError(
                            f"Different number of shards {num_shards} vs {num_new_shards} for the path of {json.dumps(parent_keys)}"
                        )
                    for shard, new_shard in zip(
                        # pyrefly: ignore[missing-attribute]
                        v.to_local().local_shards(),
                        # pyrefly: ignore[missing-attribute]
                        new_v.to_local().local_shards(),
                    ):
                        shard.detach().copy_(new_shard)
                else:
                    assert isinstance(new_v.to_local(), torch.Tensor)
                    v.detach().copy_(new_v)
            elif isinstance(v, torch.Tensor):
                v.detach().copy_(new_v)
            else:
                current_param_state_dict[k] = deepcopy(new_v)

    def state_dict(self) -> Dict[str, Any]:
        """
        Returned state and param_groups will contain parameter keys
        instead of parameter indices in torch.Optimizer.
        This allows for advanced functionality like optimizer re-sharding to be implemented.

        Can also handle classes and supported data structures that follow the PyTorch stateful
        protocol.
        """

        param_groups = self.param_groups
        params = self.params
        param_to_key = {param: key for key, param in params.items()}

        ret_state = {
            param_to_key[param]: self._extract_state_dict_content(param_state)
            for param, param_state in self.state.items()
        }

        ret_groups = []
        for group in param_groups:
            param_keys = []
            for param in group["params"]:
                param_keys.append(param_to_key[param])
            ret_group = {"params": sorted(param_keys)}
            for k, v in group.items():
                if k != "params":
                    ret_group[k] = deepcopy(v)
            ret_groups.append(ret_group)

        ret: Dict[str, object] = {"state": ret_state}
        if self.defaults["_save_param_groups"]:
            ret["param_groups"] = ret_groups
        return ret

    def post_load_state_dict(self) -> None:
        pass

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """
        This implementation is much stricter than the one in torch.Optimizer:
        it requires implementations to fully initialize their state during first optimization iteration,
        and it prohibits loading an empty state into already initialized KeyedOptimizer and vise versa.

        Because of introduced strictness it allows us to:
            * do compatibility checks for state and param_groups, which improves usability
            * avoid state duplication by directly copying into state tensors, e.g.
              optimizer.step()  # make sure optimizer is initialized
              sd = optimizer.state_dict()
              load_checkpoint(sd)  # copy state directly into tensors, re-shard if needed
              optimizer.load_state_dict(sd)  # replace param_groups
        """

        new_state = state_dict["state"]
        state = self.state
        params = self.params

        # Load state
        if len(state) != len(new_state):
            raise ValueError(
                f"Different parameter count: {len(state)} vs {len(new_state)}"
            )
        for param_key, param in params.items():
            if param not in state:
                continue
            if param_key not in new_state:
                raise ValueError(f"Parameter {param_key} not found")
            if len(state[param]) != len(new_state[param_key]):
                raise ValueError(
                    f"Different state size: {len(state[param])} vs {len(new_state[param_key])}"
                )

            KeyedOptimizer._update_param_state_dict_object(
                current_param_state_dict=state[param],
                param_state_dict_to_load=new_state[param_key],
                parent_keys=[param_key],
            )

        # Load param_groups.
        if self.defaults["_save_param_groups"]:
            new_param_groups = state_dict["param_groups"]
            param_groups = self.param_groups

            if len(param_groups) != len(new_param_groups):
                raise ValueError(
                    f"Different param_groups count: {len(param_groups)} vs {len(new_param_groups)}"
                )
            param_to_key = {param: key for key, param in params.items()}
            group_map = {}
            for group in param_groups:
                param_keys = []
                for param in group["params"]:
                    param_keys.append(param_to_key[param])
                group_map["/".join(sorted(param_keys))] = group
            new_group_map = {}
            for new_group in new_param_groups:
                param_keys = []
                for param_key in new_group["params"]:
                    param_keys.append(param_key)
                new_group_map["/".join(sorted(param_keys))] = new_group
            for group_key, group in group_map.items():
                if group_key not in new_group_map:
                    raise ValueError(f"Group {group_key} not found")
                new_group = new_group_map[group_key]
                if len(group) != len(new_group):
                    raise ValueError(
                        f"Different param_group size: {len(group)} vs {len(new_group)}"
                    )
                for k in group:
                    if k not in new_group:
                        raise ValueError(
                            f"Group key {k} not found for group {group_key}"
                        )
                    if k != "params":
                        # pyrefly: ignore[unsupported-operation]
                        group[k] = deepcopy(new_group[k])

        self.post_load_state_dict()

    def add_param_group(self, param_group: Any) -> None:
        raise NotImplementedError()

    def init_state(
        self,
        sparse_grad_parameter_names: Optional[Set[str]] = None,
    ) -> None:
        """
        Runs a dummy optimizer step, which allows to initialize
        optimizer state, which is typically lazy.
        This allows us to do in-place loading of optimizer state from a checkpoint.
        """
        for key, param in self.params.items():
            if param.requires_grad:
                # An FP32 gradient on FP16 DATA_PARALLEL embedding weights (see
                # dp_fp32_grad.py) needs a dummy gradient of that dtype. PyTorch builds
                # without grad_dtype fall back to the param dtype.
                grad_dtype = getattr(param, "grad_dtype", None) or param.dtype
                t = torch.zeros_like(param, dtype=grad_dtype)
                if (
                    sparse_grad_parameter_names is not None
                    and key in sparse_grad_parameter_names
                ):
                    t = t.to_sparse()
                param.grad = torch.autograd.Variable(t)
        self.step(closure=None)

    def save_param_groups(self, save: bool) -> None:
        self.defaults["_save_param_groups"] = save

    def __getstate__(self) -> Dict[str, Any]:
        return self.__dict__


class CombinedOptimizer(KeyedOptimizer):
    """
    Combines multiple KeyedOptimizers into one.

    Meant to combine different optimizers for different submodules

    Args:
        optims: the optimizers to combine, optionally with a key each.
        side_stream_small_optimizers: step the optimizers with fewer than
            2**26 param elements on a side stream, concurrently with the others
            on the current stream. The side stream starts after the work
            already on the current stream, and the current stream continues
            only after the side stream finishes, so the results are bitwise the
            same as stepping serially. Only optimizers that are known not to
            depend on the stream use it: a ``torch.optim.Adam`` or ``AdamW``
            with ``fused=True`` and initialized state, of plain dense CUDA
            tensors on one device, wrapped by ``KeyedOptimizerWrapper`` and
            wrappers that declare themselves stream-safe
            (``OptimizerWrapper._side_stream_blocker``), with no step hooks,
            no closure, and no param or grad memory shared with an optimizer
            on the current stream. The others step on the current stream, in
            the usual order; one with step hooks waits for the earlier
            side-stream steps, and the later ones wait for it. With global
            optimizer step hooks, all step serially. Defaults to False.
    """

    # The defaults for an instance built without __init__ (a pickle restore).
    _side_stream_small_optimizers: bool = False
    # The side-stream plans logged so far, each once; made on first use.
    _side_stream_logged: Optional[Set[Tuple[Tuple[str, ...], ...]]] = None

    def __init__(
        self,
        optims: List[Union[KeyedOptimizer, Tuple[str, KeyedOptimizer]]],
        side_stream_small_optimizers: bool = False,
    ) -> None:
        self.defaults: Dict[str, Any] = {}
        self._side_stream_small_optimizers = side_stream_small_optimizers
        self._side_stream_logged = None
        # Append empty optimizer key if not passed.
        self._optims: List[Tuple[str, KeyedOptimizer]] = []
        for key_value in optims:
            if isinstance(key_value, KeyedOptimizer):
                key_value = ("", key_value)
            self._optims.append(key_value)

        all_keys: Set[str] = set()
        self.defaults["_save_param_groups"] = (
            False
            if len(self._optims) == 0
            else self._optims[0][1].defaults["_save_param_groups"]
        )
        for opt_key, opt in self._optims:
            assert (
                self.defaults["_save_param_groups"]
                == opt.defaults["_save_param_groups"]
            )

            for param_key in opt.params.keys():
                new_param = CombinedOptimizer.prepend_opt_key(param_key, opt_key)
                if new_param in all_keys:
                    raise ValueError(f"Duplicate param key {new_param}")
                all_keys.add(new_param)

        self._optimizer_step_pre_hooks: Dict[int, Callable] = OrderedDict()
        self._optimizer_step_post_hooks: Dict[int, Callable] = OrderedDict()

        self._patch_step_function()

    def __repr__(self) -> str:
        ret = []
        for key, opt in self._optims:
            ret.append(f"{key}: {opt.__repr__()}")
        return ",".join(ret)

    def zero_grad(self, set_to_none: bool = False) -> None:
        for _, opt in self._optims:
            opt.zero_grad(set_to_none=set_to_none)

    # pyrefly: ignore[bad-override]
    def step(self, closure: Any = None) -> None:
        if self._side_stream_small_optimizers and closure is None:
            side, device = self._side_stream_plan()
            if side and device is not None:
                self._step_with_side_stream(side, device)
                return
        for _, opt in self._optims:
            opt.step(closure=closure)

    def _side_stream_plan(self) -> Tuple[Set[int], Optional[torch.device]]:
        """The ids of the optimizers that step on the side stream now, and
        their device; empty if none can."""
        if torch.compiler.is_compiling():
            return set(), None
        side: List[Tuple[str, KeyedOptimizer]] = []
        kept: List[str] = []
        devices: Set[torch.device] = set()
        global_hooks = _has_global_step_hooks()
        for key, opt in self._optims:
            if global_hooks:
                # They run around every step, and may read any optimizer.
                kept.append(f"{key or '<unnamed>'} (global step hooks are set)")
                continue
            reason, device = _side_stream_blocker(opt)
            if reason is None:
                assert device is not None
                side.append((key, opt))
                devices.add(device)
            else:
                kept.append(f"{key or '<unnamed>'} ({reason})")
        if len(devices) > 1:
            kept += [f"{key or '<unnamed>'} (on several devices)" for key, _ in side]
            side = []
        shared = self._side_stream_shared_params(frozenset(id(o) for _, o in side))
        if shared:
            kept += [
                f"{key or '<unnamed>'} (shares a param or grad memory with an "
                "optimizer on the current stream)"
                for key, opt in side
                if id(opt) in shared
            ]
            side = [(key, opt) for key, opt in side if id(opt) not in shared]
        self._log_side_stream_plan(side, kept)
        return {id(opt) for _, opt in side}, devices.pop() if side else None

    def _side_stream_shared_params(self, candidates: FrozenSet[int]) -> FrozenSet[int]:
        """The ids of the optimizers in ``candidates`` that share a param, or
        grad memory, with an optimizer stepping on the current stream, whose
        concurrent steps would race; with those moved to the current stream
        too. Both are read at every step, since the grads can change."""
        if not candidates:
            return frozenset()
        params = {
            id(opt): {id(p) for p in opt.params.values()} for _, opt in self._optims
        }
        spans = {id(opt): _grad_spans(opt) for _, opt in self._optims}
        moved: Set[int] = set()
        while True:
            current_params: Set[int] = set()
            current_spans: List[Tuple[int, int]] = []
            unknown = False
            for i, ids in params.items():
                if i not in candidates or i in moved:
                    current_params |= ids
                    span = spans[i]
                    if span is None:
                        unknown = True
                    else:
                        current_spans += span
            merged = _merge_spans(current_spans)
            newly = {
                i
                for i in candidates - moved
                if unknown or params[i] & current_params or _overlaps(spans[i], merged)
            }
            if not newly:
                break
            moved |= newly
        return frozenset(moved)

    def _log_side_stream_plan(
        self, side: List[Tuple[str, KeyedOptimizer]], kept: List[str]
    ) -> None:
        plan = (tuple(key for key, _ in side), tuple(kept))
        if self._side_stream_logged is None:
            self._side_stream_logged = set()
        if plan in self._side_stream_logged:
            return
        self._side_stream_logged.add(plan)
        numel = sum(_param_numel(_unwrap(opt)) for _, opt in side)
        logger.info(
            f"CombinedOptimizer: {len(side)} optimizers "
            f"({', '.join(key or '<unnamed>' for key, _ in side)}; {numel} "
            "elements) step on a side stream; the current stream keeps "
            f"{'; '.join(kept) or 'nothing'}"
        )

    def _step_with_side_stream(self, side: Set[int], device: torch.device) -> None:
        """Steps the optimizers in order, those in ``side`` on the side stream
        of ``device``, which first waits for the current stream; the current
        stream waits for the side stream at the end. Tensors that the side
        stream allocates and that outlive the step (e.g. clipping norms) are
        safe to read on the current stream after the join, and their blocks
        are only reused by the side stream in a later step, after it waited
        for the current stream again."""
        streams = torch.get_device_module(device)
        current = streams.current_stream(device)
        side_stream = _side_stream(device)
        side_stream.wait_stream(current)
        try:
            for _, opt in self._optims:
                if id(opt) in side:
                    with streams.stream(side_stream):
                        opt.step()
                elif _has_step_hooks_at_any_level(opt):
                    # Its hooks may read other optimizers' params or state:
                    # they see the earlier side-stream steps, and the later
                    # ones wait for them, as when stepping serially.
                    current.wait_stream(side_stream)
                    opt.step()
                    side_stream.wait_stream(current)
                else:
                    opt.step()
        finally:
            current.wait_stream(side_stream)

    @property
    def optimizers(self) -> List[Tuple[str, KeyedOptimizer]]:
        return self._optims

    @staticmethod
    def prepend_opt_key(name: str, opt_key: str) -> str:
        if not name:
            return opt_key
        return opt_key + ("." if opt_key else "") + name

    @property
    # pyrefly: ignore[bad-override]
    def param_groups(self) -> Collection[Mapping[str, Any]]:
        return [
            param_group for _, opt in self._optims for param_group in opt.param_groups
        ]

    @property
    # pyrefly: ignore[bad-override]
    def params(self) -> Mapping[str, Union[torch.Tensor, ShardedTensor]]:
        ret = {}
        for opt_key, opt in self._optims:
            for param_key, param in opt.params.items():
                ret[CombinedOptimizer.prepend_opt_key(param_key, opt_key)] = param
        return ret

    @property
    # pyrefly: ignore[bad-override]
    def state(self) -> Mapping[torch.Tensor, Any]:
        ret: Dict[torch.Tensor, Any] = {}
        for _, opt in self._optims:
            ret.update(opt.state)
        return ret

    def post_load_state_dict(self) -> None:
        for _, opt in self._optims:
            opt.post_load_state_dict()

    def save_param_groups(self, save: bool) -> None:
        self.defaults["_save_param_groups"] = save
        for _, opt in self._optims:
            opt.save_param_groups(save)

    def set_optimizer_step(self, step: int) -> None:
        for _, opt in self._optims:
            if hasattr(opt, "set_optimizer_step"):
                opt.set_optimizer_step(step)

    def update_hyper_parameters(self, params_dict: Dict[str, Any]) -> None:
        for _, opt in self._optims:
            if hasattr(opt, "update_hyper_parameters"):
                opt.update_hyper_parameters(params_dict)


class KeyedOptimizerWrapper(KeyedOptimizer):
    """
    Takes a dict of parameters and exposes state_dict by parameter key.

    Convenience wrapper to take in optim_factory callable to create KeyedOptimizer
    """

    def __init__(
        self,
        params: Mapping[str, Union[torch.Tensor, ShardedTensor]],
        optim_factory: OptimizerFactory,
        pass_params_dict: bool = False,
    ) -> None:

        pass_params = params if pass_params_dict else list(params.values())
        # pyrefly: ignore[bad-argument-type]
        self._optimizer: optim.Optimizer = optim_factory(pass_params)
        super().__init__(params, self._optimizer.state, self._optimizer.param_groups)

    def zero_grad(self, set_to_none: bool = False) -> None:
        self._optimizer.zero_grad()

    # pyrefly: ignore[bad-override]
    def step(self, closure: Any = None) -> None:
        self._optimizer.step(closure=closure)

    def set_optimizer_step(self, step: int) -> None:
        if hasattr(self._optimizer, "set_optimizer_step"):
            self._optimizer.set_optimizer_step(step)

    def update_hyper_parameters(self, params_dict: Dict[str, Any]) -> None:
        if hasattr(self._optimizer, "update_hyper_parameters"):
            self._optimizer.update_hyper_parameters(params_dict)


class OptimizerWrapper(KeyedOptimizer):
    """
    Wrapper which takes in a KeyedOptimizer and is a KeyedOptimizer

    Subclass for Optimizers like GradientClippingOptimizer and WarmupOptimizer
    """

    def __init__(self, optimizer: KeyedOptimizer) -> None:
        # PyTorch can wrap the class's step during deepcopy via __setstate__.
        self._optimizer_step_pre_hooks: Dict[int, Callable] = OrderedDict()
        self._optimizer_step_post_hooks: Dict[int, Callable] = OrderedDict()
        self._optimizer = optimizer
        self.params: Mapping[str, Union[torch.Tensor, ShardedTensor]] = optimizer.params
        self.state: Mapping[Any, Any] = optimizer.state
        self.param_groups: Collection[Mapping[str, Any]] = optimizer.param_groups
        self.defaults: Dict[str, Any] = {"_save_param_groups": False}

    def __repr__(self) -> str:
        return self._optimizer.__repr__()

    def _side_stream_blocker(self) -> Optional[str]:
        """
        Why this wrapper's step may not run on a side stream
        (``CombinedOptimizer(side_stream_small_optimizers=True)``), or None.

        A wrapper is stream-safe if its step only adds host bookkeeping and
        stream-ordered device ops on the current stream around the wrapped
        step: no collectives, host syncs or other streams. Wrappers declare it
        by overriding this method in their own class; subclasses that do not
        override it are not stream-safe, whatever their base class declares.
        """
        return f"{type(self).__name__} is not a known stream-safe wrapper"

    def zero_grad(self, set_to_none: bool = False) -> None:
        self._optimizer.zero_grad(set_to_none=set_to_none)

    # pyrefly: ignore[bad-override]
    def step(self, closure: Any = None) -> None:
        self._optimizer.step(closure=closure)

    def add_param_group(self, param_group: Any) -> None:
        raise NotImplementedError()

    def state_dict(self) -> Dict[str, Any]:
        return self._optimizer.state_dict()

    def post_load_state_dict(self) -> None:
        self._optimizer.post_load_state_dict()

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self._optimizer.load_state_dict(state_dict)
        # Reassign references because self._optimizer receives new state and param_group
        # references after load_state_dict.
        self.state = self._optimizer.state
        self.param_groups = self._optimizer.param_groups

        self.post_load_state_dict()

    def save_param_groups(self, save: bool) -> None:
        self._optimizer.save_param_groups(save)

    def set_optimizer_step(self, step: int) -> None:
        if hasattr(self._optimizer, "set_optimizer_step"):
            self._optimizer.set_optimizer_step(step)

    def update_hyper_parameters(self, params_dict: Dict[str, Any]) -> None:
        if hasattr(self._optimizer, "update_hyper_parameters"):
            self._optimizer.update_hyper_parameters(params_dict)


def _side_stream(device: torch.device) -> Any:
    stream = _SIDE_STREAMS.get(device)
    if stream is None:
        stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda"
            else torch.get_device_module(device).Stream()
        )
        _SIDE_STREAMS[device] = stream
    return stream


def _unwrap(opt: KeyedOptimizer) -> Any:
    """The innermost optimizer under ``OptimizerWrapper`` and
    ``KeyedOptimizerWrapper`` layers."""
    o: Any = opt
    while isinstance(o, (OptimizerWrapper, KeyedOptimizerWrapper)):
        o = o._optimizer
    return o


def _param_numel(inner: optim.Optimizer) -> int:
    return sum(p.numel() for group in inner.param_groups for p in group["params"])


def _has_step_hooks(o: Any) -> bool:
    return bool(
        getattr(o, "_optimizer_step_pre_hooks", None)
        or getattr(o, "_optimizer_step_post_hooks", None)
    )


def _has_step_hooks_at_any_level(opt: Any) -> bool:
    """Whether ``opt``, a wrapper it wraps, the torch optimizer inside, or an
    optimizer of a nested ``CombinedOptimizer`` has step hooks."""
    o: Any = opt
    while o is not None:
        if _has_step_hooks(o):
            return True
        if any(_has_step_hooks_at_any_level(c) for _, c in getattr(o, "_optims", ())):
            return True
        o = getattr(o, "_optimizer", None)
    return False


def _has_global_step_hooks() -> bool:
    """Whether hooks for every optimizer step are registered
    (``torch.optim.optimizer.register_optimizer_step_pre_hook`` / ``_post_hook``)."""
    from torch.optim import optimizer as torch_optimizer

    return bool(
        getattr(torch_optimizer, "_global_optimizer_pre_hooks", None)
        or getattr(torch_optimizer, "_global_optimizer_post_hooks", None)
    )


def _grad_spans(opt: KeyedOptimizer) -> Optional[List[Tuple[int, int]]]:
    """The device address ranges ``[start, end)`` of the grads of ``opt``'s
    params (a DTensor's local shard); None if some grad's memory is unknown.
    Separate allocations never overlap, so overlapping ranges mean shared
    memory."""
    spans: List[Tuple[int, int]] = []
    for p in opt.params.values():
        grad = getattr(p, "grad", None)
        if grad is None:
            continue
        if isinstance(grad, DTensor):
            grad = grad._local_tensor
        if type(grad) is not torch.Tensor or grad.layout != torch.strided:
            return None
        if grad.numel() == 0:
            continue
        start = grad.data_ptr()
        extent = 1 + sum((n - 1) * st for n, st in zip(grad.shape, grad.stride()))
        spans.append((start, start + extent * grad.element_size()))
    return spans


def _merge_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """``spans`` as sorted, disjoint ranges."""
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _overlaps(
    spans: Optional[List[Tuple[int, int]]], merged: List[Tuple[int, int]]
) -> bool:
    """Whether any of ``spans`` (None: unknown) overlaps the sorted, disjoint
    ranges ``merged``."""
    if spans is None:
        return True
    starts = [start for start, _ in merged]
    for start, end in spans:
        i = bisect.bisect_right(starts, start) - 1
        if i >= 0 and merged[i][1] > start:
            return True
        if i + 1 < len(merged) and merged[i + 1][0] < end:
            return True
    return False


def _side_stream_blocker(
    opt: KeyedOptimizer,
) -> Tuple[Optional[str], Optional[torch.device]]:
    """Why ``opt`` steps on the current stream now (or None), and else the
    device of its params."""
    o: Any = opt
    while not isinstance(o, KeyedOptimizerWrapper):
        if not isinstance(o, OptimizerWrapper):
            return f"{type(o).__name__} is not a known stream-safe wrapper", None
        if "_side_stream_blocker" not in type(o).__dict__:
            return OptimizerWrapper._side_stream_blocker(o), None
        reason = o._side_stream_blocker()
        if reason is not None:
            return reason, None
        if _has_step_hooks(o):
            return f"{type(o).__name__} has step hooks", None
        o = o._optimizer
    if type(o) is not KeyedOptimizerWrapper:
        return f"{type(o).__name__} is not a known stream-safe wrapper", None
    inner = o._optimizer
    if type(inner) not in (optim.Adam, optim.AdamW) or not all(
        group.get("fused") for group in inner.param_groups
    ):
        return f"{type(inner).__name__} is not a fused torch Adam(W)", None
    if _has_step_hooks(o) or _has_step_hooks(inner):
        return "it has step hooks", None
    if _param_numel(inner) >= _SIDE_STREAM_MAX_NUMEL:
        return f"at least {_SIDE_STREAM_MAX_NUMEL} elements", None
    return _side_stream_ready(inner)


def _side_stream_ready(
    inner: optim.Optimizer,
) -> Tuple[Optional[str], Optional[torch.device]]:
    """Why the params of ``inner`` cannot be stepped on a side stream now (or
    None), and their device. Optimizer state must be initialized, so the side
    stream never allocates long-lived state."""
    device: Optional[torch.device] = None
    for group in inner.param_groups:
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if (
                type(p) not in (torch.Tensor, torch.nn.Parameter)
                or type(grad) is not torch.Tensor
                or grad.layout != torch.strided
            ):
                return "a param or grad is not a plain dense tensor", None
            if device is not None and p.device != device:
                return "its params are on several devices", None
            device = p.device
            if not inner.state.get(p):
                return "its state is not initialized yet", None
    if device is None:
        return "no param has a grad", None
    if device.type not in _SIDE_STREAM_DEVICE_TYPES:
        return f"{device.type} is not a supported device type", None
    return None, device
