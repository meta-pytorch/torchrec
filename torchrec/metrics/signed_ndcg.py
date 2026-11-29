#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""Signed NDCG@k for ranking with explicit positive and negative feedback.

Signed NDCG was proposed in *Sign-aware Recommendation Needs Sign-aware
Evaluation* (NeurIPS 2026, Evaluations & Datasets Track; arXiv:2609.33346).
"""

import math
from typing import Any, cast, Dict, List, Optional, Type

import torch
from torch import distributed as dist
from torchrec.metrics.metrics_config import RecComputeMode, RecTaskInfo
from torchrec.metrics.metrics_namespace import MetricName, MetricNamespace, MetricPrefix
from torchrec.metrics.rec_metric import (
    MetricComputationReport,
    RecMetric,
    RecMetricComputation,
    RecMetricException,
)


SUM_WEIGHTED_SIGNED_NDCG = "sum_weighted_signed_ndcg"
SUM_SESSION_WEIGHTS = "sum_session_weights"
REQUIRED_INPUTS = "required_inputs"
DEFAULT_SESSION_KEY = "session_id"
DEFAULT_K = 20
DEFAULT_GAMMA = 1.0


def _validate_signed_ndcg_params(*, k: int, gamma: float) -> None:
    """Raise ``RecMetricException`` unless ``k`` and ``gamma`` are valid.

    Args:
        k (int): rank cutoff. Must be a positive integer.
        gamma (float): penalty applied to negative items. Must be finite and
            non-negative.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise RecMetricException(f"k must be a positive integer, got {k!r}")
    if (
        isinstance(gamma, bool)
        or not isinstance(gamma, (int, float))
        or not math.isfinite(gamma)
        or gamma < 0
    ):
        raise RecMetricException(
            f"gamma must be a finite non-negative number, got {gamma!r}"
        )


def _get_signed_ndcg_states(
    *,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    session_ids: torch.Tensor,
    k: int,
    gamma: float,
) -> Dict[str, torch.Tensor]:
    """Compute the per-batch states of Signed NDCG@k.

    Examples are grouped into sessions by ``session_ids`` and ranked within
    each session by descending prediction. Ties are broken by input order. An
    example is a positive if its label is greater than 0, a negative if its
    label is less than 0, and unlabeled if its label is 0. For a session with
    rank positions ``i = 0, 1, ...``::

        SDCG@k = sum_{i < k} gain_i / log2(i + 2)
        gain_i = 1 if positive, -gamma if negative, 0 otherwise
        IDCG@k = sum_{i < min(P, k)} 1 / log2(i + 2)
        SNDCG@k = SDCG@k / IDCG@k if P > 0 else 0

    where ``P`` is the number of positives in the session. The ideal DCG is
    computed over positives only, so a session scores 1 when its positives fill
    the top of the ranking and no negative appears in the top ``k``, and can be
    negative when negatives are ranked above positives. A session without
    positives scores 0 and is still counted.

    Each session is weighted by the largest example weight in it, matching
    ``NDCGMetric``. The states are the weighted sum of session scores and the
    sum of session weights.

    Args:
        predictions (torch.Tensor): tensor of size (n_tasks, n_examples).
        labels (torch.Tensor): tensor of size (n_tasks, n_examples) whose sign
            marks positive, negative and unlabeled examples.
        weights (torch.Tensor): tensor of size (n_tasks, n_examples).
        session_ids (torch.Tensor): tensor of size (n_examples,).
        k (int): rank cutoff.
        gamma (float): penalty applied to negative examples.

    Returns:
        Dict[str, torch.Tensor]: the states, each of size (n_tasks,).
    """
    if predictions.shape != labels.shape or predictions.shape != weights.shape:
        raise RecMetricException(
            "predictions, labels and weights must have identical shapes"
        )
    if predictions.dim() != 2:
        raise RecMetricException("metric inputs must have shape [n_tasks, n_examples]")
    if session_ids.dim() != 1 or session_ids.numel() != predictions.shape[1]:
        raise RecMetricException("session_ids must have shape [n_examples]")

    n_tasks, n_examples = predictions.shape
    device = predictions.device
    if n_examples == 0:
        zeros = torch.zeros(n_tasks, dtype=torch.double, device=device)
        return {SUM_WEIGHTED_SIGNED_NDCG: zeros, SUM_SESSION_WEIGHTS: zeros.clone()}

    _, session_index, session_lengths = torch.unique(
        session_ids, return_inverse=True, return_counts=True
    )
    n_sessions = session_lengths.numel()
    session_starts = torch.cumsum(session_lengths, dim=0) - session_lengths

    by_prediction = torch.argsort(predictions, dim=-1, descending=True, stable=True)
    sessions_by_prediction = session_index.expand(n_tasks, -1).gather(-1, by_prediction)
    by_session = torch.argsort(sessions_by_prediction, dim=-1, stable=True)
    order = by_prediction.gather(-1, by_session)
    ranked_sessions = session_index.expand(n_tasks, -1).gather(-1, order)
    ranked_labels = labels.gather(-1, order)

    positions = torch.arange(n_examples, device=device).expand(n_tasks, -1)
    ranks = positions - session_starts[ranked_sessions]
    discounts = torch.where(
        ranks < k,
        torch.reciprocal(torch.log2(ranks.double() + 2.0)),
        torch.zeros((), dtype=torch.double, device=device),
    )
    gains = (ranked_labels > 0).double() - gamma * (ranked_labels < 0).double()

    signed_dcg = torch.zeros(
        n_tasks, n_sessions, dtype=torch.double, device=device
    ).scatter_add_(-1, ranked_sessions, gains * discounts)
    num_positives = torch.zeros(
        n_tasks, n_sessions, dtype=torch.long, device=device
    ).scatter_add_(-1, ranked_sessions, (ranked_labels > 0).long())

    max_ideal_length = min(k, n_examples)
    ideal_dcg_table = torch.cat(
        [
            torch.zeros(1, dtype=torch.double, device=device),
            torch.cumsum(
                torch.reciprocal(
                    torch.log2(
                        torch.arange(max_ideal_length, device=device).double() + 2.0
                    )
                ),
                dim=0,
            ),
        ]
    )
    ideal_dcg = ideal_dcg_table[num_positives.clamp(max=max_ideal_length)]
    signed_ndcg = torch.where(
        num_positives > 0,
        signed_dcg / ideal_dcg.clamp(min=torch.finfo(torch.double).tiny),
        torch.zeros((), dtype=torch.double, device=device),
    )

    session_weights = torch.zeros(
        n_tasks, n_sessions, dtype=torch.double, device=device
    ).scatter_reduce_(
        -1,
        session_index.expand(n_tasks, -1),
        weights.double(),
        reduce="amax",
        include_self=False,
    )

    return {
        SUM_WEIGHTED_SIGNED_NDCG: torch.sum(session_weights * signed_ndcg, dim=-1),
        SUM_SESSION_WEIGHTS: torch.sum(session_weights, dim=-1),
    }


def _compute_signed_ndcg(
    *, sum_weighted_signed_ndcg: torch.Tensor, sum_session_weights: torch.Tensor
) -> torch.Tensor:
    return torch.where(
        sum_session_weights > 0,
        sum_weighted_signed_ndcg / sum_session_weights,
        torch.zeros_like(sum_weighted_signed_ndcg),
    )


class SignedNDCGMetricComputation(RecMetricComputation):
    r"""
    This class implements the RecMetricComputation for Signed NDCG@k, proposed
    in *Sign-aware Recommendation Needs Sign-aware Evaluation* (NeurIPS 2026,
    Evaluations & Datasets Track; arXiv:2609.33346).

    Labels carry the feedback sign: a label greater than 0 marks a positive, a
    label less than 0 marks a negative (for example an explicit dislike), and
    a label of 0 marks an unlabeled example. Positives in the top ``k`` add to
    the score, negatives in the top ``k`` subtract ``gamma`` times their
    discount, and unlabeled examples contribute nothing. The score is
    normalized by the ideal DCG of the session's positives, so it is at most 1
    and can be negative. Unlike ``NDCGMetric``, the value is reported as is,
    not as ``1 - NDCG``. See ``_get_signed_ndcg_states`` for the formula.

    Sessions are formed within each update call. The reported value is the
    mean of the session scores weighted by each session's largest example
    weight.

    The constructor arguments are defined in RecMetricComputation.
    See the docstring of RecMetricComputation for more detail.

    Args:
        session_key (str): name of the required input holding session ids.
        k (int): rank cutoff. Must be a positive integer.
        gamma (float): penalty applied to negatives. Must be finite and
            non-negative. ``gamma=0`` ignores negatives.
    """

    def __init__(
        self,
        *args: Any,
        session_key: str = DEFAULT_SESSION_KEY,
        k: int = DEFAULT_K,
        gamma: float = DEFAULT_GAMMA,
        **kwargs: Any,
    ) -> None:
        _validate_signed_ndcg_params(k=k, gamma=gamma)
        super().__init__(*args, **kwargs)
        self._session_key: str = session_key
        self._k: int = k
        self._gamma: float = float(gamma)
        for state_name in (SUM_WEIGHTED_SIGNED_NDCG, SUM_SESSION_WEIGHTS):
            self._add_state(
                state_name,
                torch.zeros(self._n_tasks, dtype=torch.double),
                add_window_state=True,
                dist_reduce_fx="sum",
                persistent=False,
            )

    @torch.compiler.disable
    def update(
        self,
        *,
        predictions: Optional[torch.Tensor],
        labels: torch.Tensor,
        weights: Optional[torch.Tensor],
        **kwargs: Dict[str, Any],
    ) -> None:
        """
        Args:
            predictions (torch.Tensor): tensor of size (n_tasks, n_examples).
            labels (torch.Tensor): tensor of size (n_tasks, n_examples).
            weights (torch.Tensor): tensor of size (n_tasks, n_examples).
            required_inputs (Dict[str, torch.Tensor]): must contain the session
                ids under ``session_key``, of size (n_examples,) or of the same
                size as ``labels`` with identical rows.
        """
        required_inputs = kwargs.get(REQUIRED_INPUTS, {})
        session_ids = required_inputs.get(self._session_key)
        if session_ids is None:
            raise RecMetricException(
                f"Input '{self._session_key}' is required for SignedNDCG"
            )
        if predictions is None or weights is None:
            raise RecMetricException(
                "Inputs 'predictions' and 'weights' should not be None for "
                "SignedNDCGMetricComputation update"
            )

        n_examples = labels.shape[-1]
        labels = labels.reshape(self._n_tasks, n_examples)
        predictions = predictions.reshape(self._n_tasks, n_examples)
        weights = weights.reshape(self._n_tasks, n_examples)
        if session_ids.numel() == self._n_tasks * n_examples and self._n_tasks > 1:
            session_rows = session_ids.reshape(self._n_tasks, n_examples)
            if not bool((session_rows == session_rows[0]).all()):
                raise RecMetricException(
                    "session ids must be identical across tasks for SignedNDCG"
                )
            session_ids = session_rows[0]
        else:
            session_ids = session_ids.reshape(-1)

        states = _get_signed_ndcg_states(
            predictions=predictions.double(),
            labels=labels.double(),
            weights=weights.double(),
            session_ids=session_ids,
            k=self._k,
            gamma=self._gamma,
        )
        for state_name, state_value in states.items():
            state = getattr(self, state_name).to(labels.device)
            state += state_value
            self._aggregate_window_state(state_name, state_value, n_examples)

    def _compute(self) -> List[MetricComputationReport]:
        return [
            MetricComputationReport(
                name=MetricName.SIGNED_NDCG,
                metric_prefix=MetricPrefix.LIFETIME,
                value=_compute_signed_ndcg(
                    sum_weighted_signed_ndcg=cast(
                        torch.Tensor, getattr(self, SUM_WEIGHTED_SIGNED_NDCG)
                    ),
                    sum_session_weights=cast(
                        torch.Tensor, getattr(self, SUM_SESSION_WEIGHTS)
                    ),
                ),
            ),
            MetricComputationReport(
                name=MetricName.SIGNED_NDCG,
                metric_prefix=MetricPrefix.WINDOW,
                value=_compute_signed_ndcg(
                    sum_weighted_signed_ndcg=self.get_window_state(
                        SUM_WEIGHTED_SIGNED_NDCG
                    ),
                    sum_session_weights=self.get_window_state(SUM_SESSION_WEIGHTS),
                ),
            ),
        ]


class SignedNDCGMetric(RecMetric):
    r"""
    Signed NDCG@k over sessions, proposed in *Sign-aware Recommendation Needs
    Sign-aware Evaluation* (NeurIPS 2026, Evaluations & Datasets Track;
    arXiv:2609.33346). See ``SignedNDCGMetricComputation`` for the label
    convention and the formula.

    Sessions are formed within each update call, so the metric opts out of
    ``CPUOffloadedRecMetricModule``, which may merge several update calls into
    one.

    Metric-specific keyword arguments (``session_key``, ``k`` and ``gamma``)
    are forwarded to ``SignedNDCGMetricComputation``.

    Example::

        metric = SignedNDCGMetric(
            world_size=1,
            my_rank=0,
            batch_size=4,
            tasks=[RecTaskInfo(name="task")],
            k=10,
            gamma=1.0,
        )
        metric.update(
            predictions={"task": torch.tensor([0.9, 0.8, 0.3, 0.1])},
            labels={"task": torch.tensor([1.0, -1.0, 0.0, 1.0])},
            weights={"task": torch.ones(4)},
            required_inputs={"session_id": torch.tensor([7, 7, 7, 7])},
        )
        metric.compute()
    """

    supports_cpu_offloaded_metric_module: bool = False

    # pyrefly: ignore[bad-override]
    _namespace: MetricNamespace = MetricNamespace.SIGNED_NDCG
    _computation_class: Type[RecMetricComputation] = SignedNDCGMetricComputation

    def __init__(
        self,
        world_size: int,
        my_rank: int,
        batch_size: int,
        tasks: List[RecTaskInfo],
        compute_mode: RecComputeMode = RecComputeMode.UNFUSED_TASKS_COMPUTATION,
        window_size: int = 100,
        fused_update_limit: int = 0,
        compute_on_all_ranks: bool = False,
        should_validate_update: bool = False,
        process_group: Optional[dist.ProcessGroup] = None,
        **kwargs: Dict[str, Any],
    ) -> None:
        if fused_update_limit > 0:
            raise RecMetricException("Fused update is not supported for signed NDCG")
        super().__init__(
            world_size=world_size,
            my_rank=my_rank,
            batch_size=batch_size,
            tasks=tasks,
            compute_mode=compute_mode,
            window_size=window_size,
            fused_update_limit=fused_update_limit,
            compute_on_all_ranks=compute_on_all_ranks,
            should_validate_update=should_validate_update,
            process_group=process_group,
            **kwargs,
        )
        self._required_inputs.add(
            cast(str, kwargs.get("session_key", DEFAULT_SESSION_KEY))
        )
