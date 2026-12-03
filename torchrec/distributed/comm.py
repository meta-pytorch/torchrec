#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging
import os
import re
from contextlib import contextmanager
from typing import cast, Iterator, List, Optional, Tuple

import torch
import torch._utils_internal
import torch.distributed as dist
from torchrec.distributed.types import ShardingEnv2D

logger: logging.Logger = logging.getLogger(__name__)

# Global, only should be accessed via intra_and_cross_node_pg()
_INTRA_PG: Optional[dist.ProcessGroup] = None
_CROSS_PG: Optional[dist.ProcessGroup] = None

# For 2D parallel
_INTRA_PG_2D: Optional[dist.ProcessGroup] = None
_CROSS_PG_2D: Optional[dist.ProcessGroup] = None
_NODE_GROUP_SIZE_2D: Optional[int] = None
_LOCAL_TOPOLOGY: Optional[Tuple[int, int]] = None
# Entered override_local_topology scopes, innermost last.
_TOPOLOGY_SCOPES: List[object] = []


@contextmanager
def override_local_topology(local_size: int, local_rank: int) -> Iterator[None]:
    """Scope a virtual host topology without changing the launch environment.

    This is process-wide: worker threads see it too. Communication groups created
    inside the scope belong to that topology and are destroyed when it exits, so
    every rank enters and exits it together, and it must outlive any module
    sharded inside it, since sharded modules keep using those groups. Nested
    scopes restore the previous topology and its cached groups, and must exit in
    the reverse order of entry: an out-of-order exit raises and changes nothing,
    since restoring its topology would clobber the scope still open inside it.

    Example::

        with override_local_topology(local_size=8, local_rank=0):
            intra_pg, cross_pg = intra_and_cross_node_pg()

    Args:
        local_size (int): ranks per virtual host, returned by ``get_local_size``.
        local_rank (int): this rank's index on its virtual host, returned by
            ``get_local_rank``.

    Raises:
        ValueError: if ``local_rank`` is not in ``[0, local_size)``.
        RuntimeError: if scopes exit out of order.
    """
    if local_size <= 0 or not 0 <= local_rank < local_size:
        raise ValueError(
            "Local topology requires local_size > 0 and 0 <= local_rank < local_size; "
            f"got local_size={local_size}, local_rank={local_rank}"
        )
    global _LOCAL_TOPOLOGY, _INTRA_PG, _CROSS_PG
    global _INTRA_PG_2D, _CROSS_PG_2D, _NODE_GROUP_SIZE_2D
    previous = (
        _LOCAL_TOPOLOGY,
        _INTRA_PG,
        _CROSS_PG,
        _INTRA_PG_2D,
        _CROSS_PG_2D,
        _NODE_GROUP_SIZE_2D,
    )
    scope = object()
    _TOPOLOGY_SCOPES.append(scope)
    _LOCAL_TOPOLOGY = (local_size, local_rank)
    _INTRA_PG = _CROSS_PG = _INTRA_PG_2D = _CROSS_PG_2D = None
    _NODE_GROUP_SIZE_2D = None
    try:
        yield
    finally:
        if _TOPOLOGY_SCOPES[-1] is not scope:
            raise RuntimeError(
                "override_local_topology scopes must exit in the reverse order of "
                "entry"
            )
        _TOPOLOGY_SCOPES.pop()
        try:
            if dist.is_initialized():
                world = dist.GroupMember.WORLD
                destroyed: List[dist.ProcessGroup] = []
                for group in (_INTRA_PG, _CROSS_PG, _INTRA_PG_2D, _CROSS_PG_2D):
                    # Groups shared with the enclosing scope, such as the
                    # default group, outlive this topology.
                    if (
                        group is None
                        or group is world
                        or any(group is outer for outer in previous[1:5])
                        or any(group is done for done in destroyed)
                    ):
                        continue
                    destroyed.append(group)
                    try:
                        dist.destroy_process_group(group)
                    except Exception as e:
                        # Cleanup is best effort: keep releasing the other groups
                        # and do not mask how the scope's body ended.
                        logger.warning(
                            "Could not destroy a local-topology process group: %s", e
                        )
        finally:
            (
                _LOCAL_TOPOLOGY,
                _INTRA_PG,
                _CROSS_PG,
                _INTRA_PG_2D,
                _CROSS_PG_2D,
                _NODE_GROUP_SIZE_2D,
            ) = previous


def _env2int(env_list: List[str], default: int = -1) -> int:
    for e in env_list:
        val = int(os.environ.get(e, -1))
        if val >= 0:
            return val
    return default


def _slurm_local_size(world_size: int) -> Optional[int]:
    # A nested launcher inherits the entire step environment. Only the launcher
    # knows whether its workers are the Slurm tasks, even when their counts match.
    if os.environ.get("TORCHREC_USE_SLURM_TOPOLOGY") != "1":
        return None
    # Only the first component describes placement across nodes. The group
    # builder partitions consecutive global ranks into equal-sized node groups.
    distribution = os.environ.get("SLURM_DISTRIBUTION", "")
    if not re.match(r"block(?:[,:]|$)", distribution):
        return None

    layout = os.environ.get("SLURM_STEP_TASKS_PER_NODE", "")
    match = re.fullmatch(r"([1-9][0-9]*)(?:\(x([1-9][0-9]*)\))?", layout)
    if match:
        tasks = int(match[1])
        if tasks * int(match[2] or 1) == world_size:
            return tasks
    return None


def get_local_size(world_size: Optional[int] = None) -> int:
    if world_size is None:
        world_size = dist.get_world_size()
    """
    Gets the local world size (see https://pytorch.org/docs/stable/elastic/run.html)
    This is usually the size of workers on each node, or nproc_per_node
    """
    local_size = (
        _LOCAL_TOPOLOGY[0]
        if _LOCAL_TOPOLOGY is not None
        else _env2int(
            [
                "LOCAL_WORLD_SIZE",
                "MPI_LOCALNRANKS",
                "OMPI_COMM_WORLD_LOCAL_SIZE",
                "MV2_COMM_WORLD_LOCAL_SIZE",
            ],
        )
    )

    if local_size == -1:
        local_size = _slurm_local_size(world_size) or 8

    if world_size % local_size != 0:
        logging.warning(
            "Could not determine LOCAL_WORLD_SIZE from environment, falling back to WORLD_SIZE."
        )
        local_size = world_size
    return local_size


def get_node_group_size(world_size: Optional[int] = None) -> int:
    """
    Get the local world size accounting for 2D environment, if not set, we fallback to global environment
    """
    if _NODE_GROUP_SIZE_2D is None:
        return get_local_size(world_size)
    return _NODE_GROUP_SIZE_2D


def get_local_rank(world_size: Optional[int] = None, rank: Optional[int] = None) -> int:
    """
    Gets the local rank of the local processes (see https://pytorch.org/docs/stable/elastic/run.html)
    This is usually the rank of the worker on its node
    """
    my_local_rank = (
        _LOCAL_TOPOLOGY[1]
        if _LOCAL_TOPOLOGY is not None
        else _env2int(
            [
                "LOCAL_RANK",
                "MPI_LOCALRANKID",
                "OMPI_COMM_WORLD_LOCAL_RANK",
                "MV2_COMM_WORLD_LOCAL_RANK",
            ],
            -1,
        )
    )
    if world_size is None:
        world_size = dist.get_world_size()
    local_size = get_local_size(world_size)
    if (
        my_local_rank == -1
        and "SLURM_LOCALID" in os.environ
        and _slurm_local_size(world_size) == local_size
    ):
        try:
            my_local_rank = _env2int(["SLURM_LOCALID"])
        except ValueError:
            my_local_rank = -1

    if my_local_rank == -1 or my_local_rank >= local_size:
        logging.warning(
            "Could not determine LOCAL_RANK from environment, falling back to GLOBAL_RANK % LOCAL_SIZE."
        )
        if rank is None:
            rank = dist.get_rank()
        my_local_rank = rank % local_size
    return my_local_rank


def get_group_rank(world_size: Optional[int] = None, rank: Optional[int] = None) -> int:
    """
    Gets the group rank of the worker group. Also available with GROUP_RANK environment varible
    A number between 0 and get_num_groups() (See https://pytorch.org/docs/stable/elastic/run.html)
    """
    if rank is None:
        rank = dist.get_rank()
    return rank // get_local_size(world_size)


def get_num_groups(world_size: Optional[int] = None) -> int:
    """
    Gets the number of worker groups.
    Usually equivalent to max_nnodes (See https://pytorch.org/docs/stable/elastic/run.html)
    """
    if world_size is None:
        world_size = dist.get_world_size()
    return world_size // get_local_size(world_size)


def get_topology_domain_multiple() -> Optional[int]:
    """The number of host/server/node per pod/domain."""
    topology_domain_multiple = _env2int(
        [
            "TOPOLOGY_DOMAIN_MULTIPLE",
        ],
        -1,
    )
    if topology_domain_multiple == -1:
        return None
    return topology_domain_multiple


def get_resolved_pod_size() -> Optional[int]:
    """
    Hosts wired into one high-bandwidth (NVLink) domain, as resolved by the planner
    and exported via TORCHREC_RESOLVED_POD_SIZE. None when unset.

    The value itself is resolved fb-internally (hardware_utilities.resolve_pod_size,
    from the MAST host_count_per_domain); it reaches this OSS module only through the
    env var, which is why it is read rather than passed. This is the single reader --
    both the 1D and 2D process-group builders go through it so they cannot drift.

    Only the NVL72 parts (GB200/GB300) put several hosts in one domain. Everywhere
    else a host is its own domain and this is unset, making it a no-op multiplier.
    """
    resolved = os.environ.get("TORCHREC_RESOLVED_POD_SIZE")
    if resolved is None:
        return None
    # Validating here keeps a misconfigured launcher from reaching the callers, where
    # a 0 turns their divisibility checks into a ZeroDivisionError and a non-numeric
    # value surfaces as a bare "invalid literal for int()" with no hint of the source.
    invalid = ValueError(
        f"TORCHREC_RESOLVED_POD_SIZE must be a positive integer, got {resolved!r}"
    )
    try:
        pod_size = int(resolved)
    except ValueError as e:
        raise invalid from e
    if pod_size < 1:
        raise invalid
    return pod_size


_ENABLE_2D_POD_SIZE_JK = "pytorch/torchrec:enable_2D_support_for_pod_size"


def is_2d_pod_size_enabled() -> bool:
    """
    Killswitch for applying pod_size to 2D node groups, and for the TwRw node-width
    check that enforces planner/runtime agreement. Turning it off restores the
    pre-existing 2D behaviour end to end: no pod_size factor, and no width check to
    reject the mismatch that its absence creates.

    Callers outside this module read it too, so that the planner and runtime halves of
    the pod_size handshake revert together rather than one at a time -- a planner that
    keeps adjusting pod_size while the runtime stops widening its node group is exactly
    the disagreement the knob exists to undo.

    Aimed at 2D: the 1D group builder applies pod_size ungated, and it is only under 2D
    that the node group is carved out of a shard group narrower than the world, so only
    there can a pod that tiles the world fail to tile the group. A 1D path is not
    completely untouched by the knob, though, since consumers may gate work on it that
    feeds values 1D also reads.
    """
    return torch._utils_internal.justknobs_check(_ENABLE_2D_POD_SIZE_JK)


def get_2d_pod_size() -> int:
    """
    pod_size to apply to a 2D node group: the planner-resolved value, or 1 when the
    knob is off or the planner exported nothing.
    """
    if not is_2d_pod_size_enabled():
        return 1
    return get_resolved_pod_size() or 1


def get_topology_group_world_size(world_size: Optional[int] = None) -> int:
    """
    Gets topology group world size, total number of processes linked within a topology group

    This is the largest number of processes linked together by high-bandwidth communication.
    If it isn't specified, it falls back to LOCAL_WORLD_SIZE
    """
    local_world_size = get_local_size(world_size)

    # Check TORCHREC_RESOLVED_POD_SIZE — set by the planner
    # When pod sizes are dynamically allocated,
    # 'TORCHREC_RESOLVED_POD_SIZE' env variable can be set
    # to the actual allocation while 'TOPOLOGY_DOMAIN_MULTIPLE'
    # will give us the minimum configured pod size.
    topology_domain_multiple = get_resolved_pod_size()
    if topology_domain_multiple is None:
        logger.warning(
            "TORCHREC_RESOLVED_POD_SIZE not set," " utilizing LOCAL_WORLD_SIZE instead."
        )
        return local_world_size

    # Total number of processes/gpu in domain = topology_domain_mult * number_gpu_per_domain
    numb_proc_per_pod = topology_domain_multiple * local_world_size
    world_size = dist.get_world_size() if world_size is None else world_size
    if world_size % numb_proc_per_pod != 0:
        raise ValueError(
            f"World size {world_size} is not a multiple of the topology group: {numb_proc_per_pod}"
        )
    return numb_proc_per_pod


def intra_and_cross_node_pg(
    device: Optional[torch.device] = None,
    backend: Optional[str] = None,
) -> Tuple[Optional[dist.ProcessGroup], Optional[dist.ProcessGroup]]:
    """
    Creates sub process groups (intra and cross node)

    e.g. world_size = 12 need to split into groups of size `local_size = 6`
    process groups = [0, 1, 2, ... 11]

    intra-group:
        [0] -> [0, 1, .., 5]
        [1] -> [0, 1, .., 5]
        ...
        [6] -> [6, ..., 11]
        ...
        [11] -> [6, ..., 11]
    cross-group:
        [0] -> [[0, 6]]
        [1] -> [[1, 7]]
        ...
        [5] -> [[5, 11]]
    """
    if device is not None and device.type == "meta":
        return None, None

    global _INTRA_PG  # intra node process group
    global _CROSS_PG  # cross node process group

    world_size = dist.get_world_size()
    my_rank = dist.get_rank()
    local_size = get_topology_group_world_size(world_size)
    # TODO: Alireza look into incorporating topology group WS in
    #       get_group_rank, get_num_groups, get_local_rank
    my_group_rank = my_rank // local_size
    group_count = world_size // local_size
    my_local_rank = my_rank % local_size  # Not the same as the actual local_rank

    if backend is None:
        backend = dist.get_backend()

    logger.info(
        f"[{my_rank}] my_local_rank = {my_local_rank}, local_size = {local_size},"
        f"my_group_rank = {my_group_rank}, group_count = {group_count}, backend = {backend}"
    )
    if _INTRA_PG is None:
        for group_rank in range(group_count):
            peers = [group_rank * local_size + r for r in range(local_size)]
            curr_intra_group_pg = dist.new_group(backend=backend, ranks=peers)
            if my_group_rank == group_rank:
                logger.warning(
                    "[Connection] intra_group: [%d] -> [%s]" % (my_rank, peers)
                )
                _INTRA_PG = cast(dist.ProcessGroup, curr_intra_group_pg)
        assert _INTRA_PG is not None
        dist.barrier()

    if _CROSS_PG is None:
        for l_rank in range(local_size):
            peers = [l_rank + g * local_size for g in range(group_count)]
            curr_cross_group_pg = dist.new_group(backend=backend, ranks=peers)
            if l_rank == my_local_rank:
                logger.warning(
                    "[Connection] cross_group: [%d] -> [%s]" % (my_rank, peers)
                )
                _CROSS_PG = cast(dist.ProcessGroup, curr_cross_group_pg)
        assert _CROSS_PG is not None
        dist.barrier()

    return _INTRA_PG, _CROSS_PG


def intra_and_cross_node_pg_2D(
    env: ShardingEnv2D,
    device: Optional[torch.device] = None,
) -> Tuple[Optional[dist.ProcessGroup], Optional[dist.ProcessGroup]]:
    """
    Creates sub process groups (intra and cross node) under 2D parallelism scheme
    The concept of "intra" and "cross" node is lost under a 2D parallelism scheme
    due to the ranks that exist under a sharding group do not have gurantee of the typical
    node topology. And as such there are no guarantees of "intra" group exploiting intra node bandwidth.

    NOTE:
    These process groups are created for sharding schemes (ie: GRID) that were designed to exploit
    intra node bandwidth for optimized comms. There will be future work to redesign the comms for GRID
    sharding to be optimized under a 2D setup.

    Example::
    Here is what "intra" and "cross" groups look like in a 2D environment,
    Sharding Groups:
        Group 0: [0, 2, 4, 6]
        Group 1: [1, 3, 5, 7]
    devices_per_node = 2:
    "intra" groups for each sharding group,
        Group 0: [0, 2], [4, 6]
        Group 1: [1, 3], [5, 7]
    "cross" groups for each sharding group,
        Group 0: [0, 4], [2, 6]
        Group 1: [1, 5], [3, 7]

    We can see as this scales to real world topologies how the "intra" and "cross" node ideas in a traditional
    sense are not applicable here.
    """
    if device is not None and device.type == "meta":
        return None, None

    global _INTRA_PG_2D
    global _CROSS_PG_2D
    global _NODE_GROUP_SIZE_2D

    backend = dist.get_backend(env.sharding_pg)
    my_rank = dist.get_rank()

    sharding_group_size = dist.get_world_size(
        env.sharding_pg
    )  # Local replica group world size
    world_size = dist.get_world_size()  # Global world size
    step = world_size // sharding_group_size
    # The planner sizes a TWRW/GRID row-shard group as pod_size * local_world_size
    # (Topology.intra_group_size), because on NVL72 the NVLink domain spans several
    # hosts. Applying pod_size here too keeps this group the same width as the one
    # the plan was cut for; omitting it makes the runtime group narrower by exactly
    # pod_size, and TwRw then silently drops the surplus shards while the checkpoint
    # metadata still advertises the full tensor. The 1D path already agrees with the
    # planner via get_topology_group_world_size().
    pod_size = get_2d_pod_size()
    devices_per_node = pod_size * (
        env.node_group_size if env.node_group_size else get_local_size(world_size)
    )
    _NODE_GROUP_SIZE_2D = devices_per_node

    # Checked against the sharding group, not the global world: under 2D a node group
    # is carved out of a sharding group, so the sharding group is what has to tile.
    # Raised rather than asserted so the check survives `python -O`, where a stripped
    # assert would let a non-tiling topology build a malformed group instead.
    if sharding_group_size % devices_per_node != 0:
        raise ValueError(
            "2D node group does not tile the sharding group: "
            f"{devices_per_node=} does not divide {sharding_group_size=} "
            f"({pod_size=}, node_group_size={env.node_group_size}). "
            "The plan cannot be placed on this topology."
        )
    intra_pg_groups: List[List[List[int]]] = [[] for _ in range(step)]

    if _INTRA_PG_2D is None:
        for group_rank in range(step):
            if env.use_inter_host_allreduce:
                # for inter host all reduce, we change the sharding group calculation to be continuous
                ranks = group_rank * sharding_group_size
                sharding_pg_peers = list(range(ranks, ranks + sharding_group_size))
            else:
                sharding_pg_peers = [
                    step * r + group_rank for r in range(sharding_group_size)
                ]
            for group in range(len(sharding_pg_peers) // devices_per_node):
                intra_pg_peers = sharding_pg_peers[
                    group * devices_per_node : (group + 1) * devices_per_node
                ]
                intra_pg_groups[group_rank].append(intra_pg_peers)
                curr_intra_pg = dist.new_group(
                    backend=backend,
                    ranks=intra_pg_peers,
                    group_desc="sharding_intra_pg",
                )
                if my_rank in intra_pg_peers:
                    logger.warning(
                        f"[Connection] 2D rank {my_rank} -> intra_pg_peers {intra_pg_peers}"
                    )
                    _INTRA_PG_2D = cast(dist.ProcessGroup, curr_intra_pg)
        assert _INTRA_PG_2D is not None, "INTRA_PG_2D is not initialized!"
        dist.barrier()

    if _CROSS_PG_2D is None:
        for group_rank in range(step):
            intra_pg_group = intra_pg_groups[group_rank]
            for cross_group_rank in range(devices_per_node):
                cross_pg_peers = [
                    intra_pg_group[j][cross_group_rank]
                    for j in range(len(intra_pg_group))
                ]
                curr_cross_pg = dist.new_group(
                    backend=backend,
                    ranks=cross_pg_peers,
                    group_desc="sharding_cross_pg",
                )
                if my_rank in cross_pg_peers:
                    logger.warning(
                        f"[Connection] 2D rank {my_rank} -> cross_pg_peers {cross_pg_peers}"
                    )
                    _CROSS_PG_2D = cast(dist.ProcessGroup, curr_cross_pg)
        assert _CROSS_PG_2D is not None, "CROSS_PG_2D is not initialized!"
        dist.barrier()

    return _INTRA_PG_2D, _CROSS_PG_2D
