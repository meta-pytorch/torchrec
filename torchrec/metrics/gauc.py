#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Any, cast, Dict, List, Optional, Type

import torch
import torch.nn.functional as F
from torch.autograd.profiler import record_function
from torchrec.metrics.metrics_namespace import MetricName, MetricNamespace, MetricPrefix
from torchrec.metrics.rec_metric import (
    MetricComputationReport,
    RecMetric,
    RecMetricComputation,
    RecMetricException,
)


def compute_gauc_3d(
    predictions: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Both predictions and labels are 3-d tensors in shape [n_task, n_group, n_sample]."""

    n_task, n_group, n_sample = predictions.size()
    max_len = max(n_task, n_group, n_sample)
    # Pre-register an arange to avoid multiple cpu=>gpu assignment.
    pre_arange = torch.arange(max_len, device=predictions.device)

    with record_function("## gauc_argsort ##"):
        sorted_indices = torch.argsort(predictions, dim=-1)
    task_indices = (
        pre_arange[:n_task][:, None, None]
        .expand(n_task, n_group, n_sample)
        .contiguous()
        .view(-1)
    )
    group_indices = (
        pre_arange[:n_group][None, :, None]
        .expand(n_task, n_group, n_sample)
        .contiguous()
        .view(-1)
    )
    sample_indices = sorted_indices.contiguous().view(-1)
    sorted_labels = labels[task_indices, group_indices, sample_indices].view(
        n_task, n_group, n_sample
    )
    sorted_weights = weights[task_indices, group_indices, sample_indices].view(
        n_task, n_group, n_sample
    )

    with record_function("## gauc_calculation ##"):
        pos_mask = sorted_labels
        neg_mask = 1 - sorted_labels

        # cumulative negative *weight* up to and including each position
        neg_weight = sorted_weights * neg_mask
        cum_neg_weight = torch.cumsum(neg_weight, dim=-1)

        # Negatives tied with a positive count 1/2, as in
        # sklearn.metrics.roc_auc_score, so the result does not depend on the
        # order of tied samples. For every position, find the negative weight
        # ranked strictly lower than its tie group and the negative weight
        # ranked lower or tied with it. cum_neg_weight is nondecreasing, so 0 and
        # the total negative weight are neutral fill values for cummax/cummin
        # (and keep integer weights working).
        sorted_predictions = predictions.gather(-1, sorted_indices)
        tie_break = sorted_predictions.diff(dim=-1) != 0
        is_group_start = F.pad(tie_break, [1, 0], value=True)
        is_group_end = F.pad(tie_break, [0, 1], value=True)
        neg_weight_lower = (
            torch.where(
                is_group_start,
                cum_neg_weight - neg_weight,
                torch.zeros_like(cum_neg_weight),
            )
            .cummax(dim=-1)
            .values
        )
        neg_weight_lower_or_tied = (
            torch.where(
                is_group_end,
                cum_neg_weight,
                cum_neg_weight[..., -1:].expand_as(cum_neg_weight),
            )
            .flip(-1)
            .cummin(dim=-1)
            .values.flip(-1)
        )

        # contribution of every positive example:
        # w_pos * (sum w_neg ranked lower + 1/2 sum w_neg tied)
        contrib = (
            pos_mask
            * sorted_weights
            * 0.5
            * (neg_weight_lower + neg_weight_lower_or_tied)
        )
        numerator = contrib.sum(-1)  # [n_task, n_group]

        w_pos = (pos_mask * sorted_weights).sum(-1)  # [n_task, n_group]
        w_neg = (neg_mask * sorted_weights).sum(-1)  # [n_task, n_group]
        denominator = w_pos * w_neg

        auc = numerator / (denominator + 1e-10)

    # Skip identical prediction sessions.
    identical_prediction_mask = ~(
        torch.all(
            torch.logical_or(
                predictions == predictions[:, :, 0:1],
                predictions == 0,  # avoid padding zeros.
            ),
            dim=-1,
        )
    )
    # Skip identical label(all 0s/1s) sessions.
    identical_label_mask = (w_pos > 0) & (w_neg > 0)
    auc_mask = identical_label_mask * identical_prediction_mask
    auc *= auc_mask
    num_effective_samples = auc_mask.sum(-1)  # [n_task]
    auc = auc.sum(-1)  # [n_task]
    return {"auc_sum": auc, "num_samples": num_effective_samples}


def to_3d(
    tensor_2d: torch.Tensor, seq_lengths: torch.Tensor, max_length: int
) -> torch.Tensor:
    offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(seq_lengths)
    return torch.ops.fbgemm.jagged_2d_to_dense(tensor_2d, offsets, max_length)


@torch.compiler.disable
def get_auc_states(
    labels: torch.Tensor,
    predictions: torch.Tensor,
    weights: torch.Tensor,
    num_candidates: torch.Tensor,
    max_num_candidates: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Compute GAUC states with optional sync-free static candidate padding.

    max_num_candidates must bound every num_candidates value in the batch.
    The checks below run asynchronously on CUDA, so malformed lengths are
    reported at a later synchronization rather than at this call boundary.
    They are not a synchronous preflight for untrusted input.
    """

    # predictions, labels: [n_task, n_sample]
    if max_num_candidates is None:
        max_length = int(num_candidates.max().item())
    else:
        if max_num_candidates < 0:
            raise ValueError("max_num_candidates must be nonnegative")
        max_length = max_num_candidates
        # Citrine C6: validate static padding on device without syncing lengths.
        torch._assert_async(
            (num_candidates >= 0).all(), "num_candidates must be nonnegative"
        )
        torch._assert_async(
            (num_candidates <= max_length).all(),
            "num_candidates must not exceed max_num_candidates",
        )
        torch._assert_async(
            num_candidates.sum() == predictions.shape[-1],
            "sum(num_candidates) must match predictions.shape[-1]",
        )
    predictions_perm = predictions.permute(1, 0)
    labels_perm = labels.permute(1, 0)
    weights_perm = weights.permute(1, 0)
    predictions_3d = to_3d(predictions_perm, num_candidates, max_length).permute(
        2, 0, 1
    )
    labels_3d = to_3d(labels_perm, num_candidates, max_length).permute(2, 0, 1)
    weights_3d = to_3d(weights_perm, num_candidates, max_length).permute(2, 0, 1)

    return compute_gauc_3d(
        predictions_3d,
        labels_3d,
        weights_3d,
    )


@torch.fx.wrap
def compute_window_auc(
    auc: torch.Tensor,
    num_samples: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    # [n_task]
    return {
        "gauc": (auc + 1e-9) / (num_samples + 2e-9),
        "num_samples": num_samples,
    }


class GAUCMetricComputation(RecMetricComputation):
    r"""
    This class implements the RecMetricComputation for GAUC, i.e. Session AUC.

    The constructor arguments are defined in RecMetricComputation.
    See the docstring of RecMetricComputation for more detail.
    """

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self._add_state(
            "auc_sum",
            torch.zeros(self._n_tasks, dtype=torch.double),
            add_window_state=True,
            dist_reduce_fx="sum",
            persistent=True,
        )
        self._add_state(
            "num_samples",
            torch.zeros(self._n_tasks, dtype=torch.double),
            add_window_state=True,
            dist_reduce_fx="sum",
            persistent=True,
        )

    # pyrefly: ignore[bad-override]
    def update(
        self,
        *,
        predictions: Optional[torch.Tensor],
        labels: torch.Tensor,
        weights: Optional[torch.Tensor],
        num_candidates: torch.Tensor,
        max_num_candidates: Optional[int] = None,
        **kwargs: Dict[str, Any],
    ) -> None:
        if predictions is None or weights is None:
            raise RecMetricException(
                "Inputs 'predictions' and 'weights' should not be None for GAUCMetricComputation update"
            )

        states = get_auc_states(
            labels,
            predictions,
            weights,
            num_candidates,
            max_num_candidates=max_num_candidates,
        )
        num_samples = predictions.shape[-1]

        for state_name, state_value in states.items():
            state = getattr(self, state_name)
            state += state_value
            self._aggregate_window_state(state_name, state_value, num_samples)

    def _compute(self) -> List[MetricComputationReport]:
        reports = [
            MetricComputationReport(
                name=MetricName.GAUC,
                metric_prefix=MetricPrefix.LIFETIME,
                value=compute_window_auc(
                    cast(torch.Tensor, self.auc_sum),
                    cast(torch.Tensor, self.num_samples),
                )["gauc"],
            ),
            MetricComputationReport(
                name=MetricName.GAUC,
                metric_prefix=MetricPrefix.WINDOW,
                value=compute_window_auc(
                    self.get_window_state("auc_sum"),
                    self.get_window_state("num_samples"),
                )["gauc"],
            ),
            MetricComputationReport(
                name=MetricName.GAUC_NUM_SAMPLES,
                metric_prefix=MetricPrefix.LIFETIME,
                value=compute_window_auc(
                    cast(torch.Tensor, self.auc_sum),
                    cast(torch.Tensor, self.num_samples),
                )["num_samples"],
            ),
            MetricComputationReport(
                name=MetricName.GAUC_NUM_SAMPLES,
                metric_prefix=MetricPrefix.WINDOW,
                value=compute_window_auc(
                    self.get_window_state("auc_sum"),
                    self.get_window_state("num_samples"),
                )["num_samples"],
            ),
        ]

        return reports


class GAUCMetric(RecMetric):
    # pyrefly: ignore[bad-override]
    _namespace: MetricNamespace = MetricNamespace.GAUC
    _computation_class: Type[RecMetricComputation] = GAUCMetricComputation
