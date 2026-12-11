#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import math
import unittest
from typing import Any, Collection, Dict, List, Optional, Sequence

import torch
from torchrec.metrics.metric_module import REC_METRICS_MAPPING
from torchrec.metrics.metrics_config import RecComputeMode, RecMetricEnum, RecTaskInfo
from torchrec.metrics.rec_metric import RecMetricException
from torchrec.metrics.signed_ndcg import (
    _compute_signed_ndcg,
    _get_signed_ndcg_states,
    SignedNDCGMetric,
    SignedNDCGMetricComputation,
    SUM_SESSION_WEIGHTS,
    SUM_WEIGHTED_SIGNED_NDCG,
)


LIFETIME_KEY = "signed_ndcg-task|lifetime_signed_ndcg"
WINDOW_KEY = "signed_ndcg-task|window_signed_ndcg"


def reference_sndcg_at_k(
    topk_items: Sequence[int],
    pos_items: Collection[int],
    neg_items: Collection[int],
    k: int = 20,
    gamma: float = 1.0,
) -> float:
    """Reference Signed NDCG@k for one ranked list.

    Ported from ``sndcg_at_k`` in the reference implementation of *Sign-aware
    Recommendation Needs Sign-aware Evaluation* (NeurIPS 2026, Evaluations &
    Datasets Track; arXiv:2609.33346), with ``numpy.log2`` replaced by
    ``math.log2``.
    """
    sdcg = 0.0
    for i, item in enumerate(topk_items[:k]):
        discount = 1.0 / math.log2(i + 2)
        if item in pos_items:
            sdcg += 1.0 * discount
        elif item in neg_items:
            sdcg -= gamma * discount
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(pos_items), k)))
    return sdcg / idcg if idcg > 0 else 0.0


def reference_session_scores(
    predictions: List[float],
    labels: List[float],
    session_ids: List[int],
    k: int,
    gamma: float,
) -> Dict[int, float]:
    """Rank each session by descending prediction, ties in input order, and
    score it with ``reference_sndcg_at_k``."""
    scores: Dict[int, float] = {}
    for session in sorted(set(session_ids)):
        items = [i for i, s in enumerate(session_ids) if s == session]
        ranked = sorted(items, key=lambda i: -predictions[i])
        pos = {i for i in items if labels[i] > 0}
        neg = {i for i in items if labels[i] < 0}
        scores[session] = reference_sndcg_at_k(ranked, pos, neg, k=k, gamma=gamma)
    return scores


def _task(name: str = "task") -> RecTaskInfo:
    return RecTaskInfo(
        name=name,
        label_name=f"label_{name}",
        prediction_name=f"prediction_{name}",
        weight_name=f"weight_{name}",
    )


class SignedNDCGStatesTest(unittest.TestCase):
    def _signed_ndcg(
        self,
        predictions: List[float],
        labels: List[float],
        session_ids: List[int],
        weights: Optional[List[float]] = None,
        k: int = 20,
        gamma: float = 1.0,
    ) -> float:
        states = _get_signed_ndcg_states(
            predictions=torch.tensor([predictions], dtype=torch.double),
            labels=torch.tensor([labels], dtype=torch.double),
            weights=(
                torch.ones(1, len(predictions), dtype=torch.double)
                if weights is None
                else torch.tensor([weights], dtype=torch.double)
            ),
            session_ids=torch.tensor(session_ids),
            k=k,
            gamma=gamma,
        )
        return _compute_signed_ndcg(
            sum_weighted_signed_ndcg=states[SUM_WEIGHTED_SIGNED_NDCG],
            sum_session_weights=states[SUM_SESSION_WEIGHTS],
        ).item()

    def test_hand_computed_session(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8, 0.3, 0.1],
            labels=[1.0, -1.0, 0.0, 1.0],
            session_ids=[7, 7, 7, 7],
        )
        expected = (1.0 - 1.0 / math.log2(3) + 1.0 / math.log2(5)) / (
            1.0 + 1.0 / math.log2(3)
        )
        self.assertAlmostEqual(actual, expected, places=12)
        self.assertAlmostEqual(actual, 0.490363, places=6)

    def test_cutoff_k(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8, 0.3, 0.1],
            labels=[1.0, -1.0, 0.0, 1.0],
            session_ids=[7, 7, 7, 7],
            k=2,
        )
        expected = (1.0 - 1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
        self.assertAlmostEqual(actual, expected, places=12)

    def test_gamma_scales_negative_penalty(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8, 0.1],
            labels=[-1.0, 1.0, -1.0],
            session_ids=[1, 1, 1],
            gamma=0.5,
        )
        expected = -0.5 + 1.0 / math.log2(3) - 0.5 / math.log2(4)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_gamma_zero_ignores_negatives(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8],
            labels=[-1.0, 1.0],
            session_ids=[1, 1],
            gamma=0.0,
        )
        self.assertAlmostEqual(actual, 1.0 / math.log2(3), places=12)

    def test_negative_ranked_first_gives_negative_score(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.1],
            labels=[-1.0, 1.0],
            session_ids=[1, 1],
        )
        self.assertAlmostEqual(actual, -1.0 + 1.0 / math.log2(3), places=12)
        self.assertLess(actual, 0.0)

    def test_session_without_positives_scores_zero_and_is_counted(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.5, 0.8, 0.2],
            labels=[-1.0, 0.0, 1.0, 0.0],
            session_ids=[1, 1, 2, 2],
        )
        self.assertAlmostEqual(actual, 0.5, places=12)

    def test_session_without_negatives_matches_binary_ndcg(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8, 0.7],
            labels=[0.0, 1.0, 1.0],
            session_ids=[3, 3, 3],
        )
        expected = (1.0 / math.log2(3) + 1.0 / math.log2(4)) / (
            1.0 + 1.0 / math.log2(3)
        )
        self.assertAlmostEqual(actual, expected, places=12)

    def test_perfect_ranking_scores_one(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.1, 0.9, 0.8, 0.2],
            labels=[-1.0, 1.0, 1.0, 0.0],
            session_ids=[1, 1, 1, 1],
            k=3,
        )
        self.assertAlmostEqual(actual, 1.0, places=12)

    def test_prediction_ties_are_broken_by_input_order(self) -> None:
        first_negative = self._signed_ndcg(
            predictions=[0.5, 0.5],
            labels=[-1.0, 1.0],
            session_ids=[1, 1],
        )
        first_positive = self._signed_ndcg(
            predictions=[0.5, 0.5],
            labels=[1.0, -1.0],
            session_ids=[1, 1],
        )
        self.assertAlmostEqual(first_negative, -1.0 + 1.0 / math.log2(3), places=12)
        self.assertAlmostEqual(first_positive, 1.0 - 1.0 / math.log2(3), places=12)

    def test_label_sign_defines_positive_and_negative(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.8, 0.7],
            labels=[2.0, -3.0, 0.5],
            session_ids=[1, 1, 1],
        )
        expected = reference_sndcg_at_k([0, 1, 2], {0, 2}, {1})
        self.assertAlmostEqual(actual, expected, places=12)

    def test_sessions_weighted_by_max_example_weight(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.1, 0.9, 0.1],
            labels=[1.0, 0.0, -1.0, 1.0],
            session_ids=[1, 1, 2, 2],
            weights=[1.0, 3.0, 1.0, 1.0],
        )
        session_2 = -1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(actual, (3.0 * 1.0 + session_2) / 4.0, places=12)

    def test_zero_weight_sessions_are_excluded(self) -> None:
        actual = self._signed_ndcg(
            predictions=[0.9, 0.1, 0.9, 0.1],
            labels=[1.0, 0.0, -1.0, 1.0],
            session_ids=[1, 1, 2, 2],
            weights=[1.0, 1.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(actual, 1.0, places=12)

    def test_randomized_sessions_match_reference(self) -> None:
        generator = torch.Generator().manual_seed(0)
        for trial in range(50):
            n_examples = int(torch.randint(1, 60, (1,), generator=generator))
            n_sessions = int(torch.randint(1, 8, (1,), generator=generator))
            k = int(torch.randint(1, 15, (1,), generator=generator))
            gamma = float(torch.rand(1, generator=generator)) * 2.0
            predictions = torch.randint(0, 10, (n_examples,), generator=generator)
            predictions = (predictions.double() / 10.0).tolist()
            labels = (
                torch.randint(-1, 2, (n_examples,), generator=generator)
                .double()
                .tolist()
            )
            session_ids = torch.randint(
                0, n_sessions, (n_examples,), generator=generator
            ).tolist()
            weights = (torch.rand(n_examples, generator=generator) + 0.1).tolist()
            with self.subTest(trial=trial):
                scores = reference_session_scores(
                    predictions, labels, session_ids, k=k, gamma=gamma
                )
                session_weights = {
                    s: max(w for w, t in zip(weights, session_ids) if t == s)
                    for s in scores
                }
                expected = sum(session_weights[s] * scores[s] for s in scores) / sum(
                    session_weights.values()
                )
                actual = self._signed_ndcg(
                    predictions,
                    labels,
                    session_ids,
                    weights=weights,
                    k=k,
                    gamma=gamma,
                )
                self.assertAlmostEqual(actual, expected, places=10)

    def test_empty_batch_returns_zero_states(self) -> None:
        states = _get_signed_ndcg_states(
            predictions=torch.empty(2, 0, dtype=torch.double),
            labels=torch.empty(2, 0, dtype=torch.double),
            weights=torch.empty(2, 0, dtype=torch.double),
            session_ids=torch.empty(0, dtype=torch.long),
            k=5,
            gamma=1.0,
        )
        torch.testing.assert_close(
            states[SUM_WEIGHTED_SIGNED_NDCG], torch.zeros(2, dtype=torch.double)
        )
        torch.testing.assert_close(
            states[SUM_SESSION_WEIGHTS], torch.zeros(2, dtype=torch.double)
        )

    def test_rejects_invalid_input_shapes(self) -> None:
        good = torch.ones(1, 3, dtype=torch.double)
        cases: Dict[str, Dict[str, torch.Tensor]] = {
            "identical shapes": {"labels": torch.ones(1, 2, dtype=torch.double)},
            "n_tasks, n_examples": {
                "predictions": torch.ones(3, dtype=torch.double),
                "labels": torch.ones(3, dtype=torch.double),
                "weights": torch.ones(3, dtype=torch.double),
            },
            "session_ids must have shape": {"session_ids": torch.ones(2)},
        }
        for message, overrides in cases.items():
            inputs: Dict[str, Any] = {
                "predictions": good,
                "labels": good,
                "weights": good,
                "session_ids": torch.ones(3),
                **overrides,
            }
            with self.subTest(message=message):
                with self.assertRaisesRegex(RecMetricException, message):
                    _get_signed_ndcg_states(k=5, gamma=1.0, **inputs)


class SignedNDCGMetricTest(unittest.TestCase):
    def _metric(
        self,
        *,
        tasks: Optional[List[RecTaskInfo]] = None,
        compute_mode: RecComputeMode = RecComputeMode.UNFUSED_TASKS_COMPUTATION,
        **kwargs: Any,
    ) -> SignedNDCGMetric:
        return SignedNDCGMetric(
            world_size=1,
            my_rank=0,
            batch_size=4,
            tasks=tasks if tasks is not None else [_task()],
            compute_mode=compute_mode,
            **kwargs,
        )

    def test_update_and_compute(self) -> None:
        metric = self._metric(k=10)
        metric.update(
            predictions={"task": torch.tensor([0.9, 0.8, 0.3, 0.1])},
            labels={"task": torch.tensor([1.0, -1.0, 0.0, 1.0])},
            weights={"task": torch.ones(4)},
            required_inputs={"session_id": torch.tensor([7, 7, 7, 7])},
        )
        result = metric.compute()
        expected = torch.tensor(
            [
                (1.0 - 1.0 / math.log2(3) + 1.0 / math.log2(5))
                / (1.0 + 1.0 / math.log2(3))
            ],
            dtype=torch.double,
        )
        torch.testing.assert_close(result[LIFETIME_KEY], expected)
        torch.testing.assert_close(result[WINDOW_KEY], expected)

    def test_lifetime_accumulates_sessions_across_updates(self) -> None:
        metric = self._metric(session_key="query")
        batches = [
            ([0.9, 0.1, 0.8, 0.2], [1.0, -1.0, -1.0, 1.0], [1, 1, 2, 2]),
            ([0.3, 0.6, 0.5, 0.4], [0.0, 1.0, 0.0, -1.0], [5, 5, 5, 5]),
        ]
        expected_scores: List[float] = []
        for predictions, labels, session_ids in batches:
            metric.update(
                predictions={"task": torch.tensor(predictions)},
                labels={"task": torch.tensor(labels)},
                weights={"task": torch.ones(4)},
                required_inputs={"query": torch.tensor(session_ids)},
            )
            expected_scores.extend(
                reference_session_scores(
                    predictions, labels, session_ids, k=20, gamma=1.0
                ).values()
            )
        result = metric.compute()
        torch.testing.assert_close(
            result[LIFETIME_KEY],
            torch.tensor(
                [sum(expected_scores) / len(expected_scores)], dtype=torch.double
            ),
        )

    def test_default_weights_are_used_when_weights_are_missing(self) -> None:
        metric = self._metric()
        metric.update(
            predictions={"task": torch.tensor([0.9, 0.1, 0.8, 0.2])},
            labels={"task": torch.tensor([1.0, 0.0, -1.0, 1.0])},
            weights=None,
            required_inputs={"session_id": torch.tensor([1, 1, 2, 2])},
        )
        expected = (1.0 + (-1.0 + 1.0 / math.log2(3))) / 2.0
        torch.testing.assert_close(
            metric.compute()[LIFETIME_KEY],
            torch.tensor([expected], dtype=torch.double),
        )

    def test_no_update_reports_zero(self) -> None:
        torch.testing.assert_close(
            self._metric().compute()[LIFETIME_KEY],
            torch.zeros(1, dtype=torch.double),
        )

    def test_fused_computation_matches_unfused_for_multiple_tasks(self) -> None:
        tasks = [_task("task_0"), _task("task_1")]
        outputs: Dict[RecComputeMode, Dict[str, torch.Tensor]] = {}
        for compute_mode in RecComputeMode:
            metric = self._metric(tasks=tasks, compute_mode=compute_mode, k=3)
            metric.update(
                predictions={
                    "task_0": torch.tensor([0.9, 0.2, 0.6, 0.1]),
                    "task_1": torch.tensor([0.1, 0.8, 0.4, 0.7]),
                },
                labels={
                    "task_0": torch.tensor([1.0, -1.0, 1.0, 0.0]),
                    "task_1": torch.tensor([-1.0, 1.0, 0.0, 1.0]),
                },
                weights={
                    "task_0": torch.tensor([1.0, 1.0, 2.0, 0.5]),
                    "task_1": torch.tensor([1.0, 2.0, 1.0, 1.0]),
                },
                required_inputs={"session_id": torch.tensor([10, 10, 20, 20])},
            )
            outputs[compute_mode] = metric.compute()

        reference = outputs[RecComputeMode.UNFUSED_TASKS_COMPUTATION]
        self.assertEqual(len(reference), 4)
        for compute_mode in (
            RecComputeMode.FUSED_TASKS_COMPUTATION,
            RecComputeMode.FUSED_TASKS_AND_STATES_COMPUTATION,
        ):
            with self.subTest(compute_mode=compute_mode):
                self.assertEqual(reference.keys(), outputs[compute_mode].keys())
                for key, value in reference.items():
                    torch.testing.assert_close(
                        outputs[compute_mode][key].squeeze(), value.squeeze()
                    )

    def test_update_requires_session_ids(self) -> None:
        metric = self._metric()
        with self.assertRaisesRegex(RecMetricException, "session_id"):
            metric.update(
                predictions={"task": torch.tensor([0.9, 0.1, 0.8, 0.2])},
                labels={"task": torch.tensor([1.0, -1.0, -1.0, 1.0])},
                weights={"task": torch.ones(4)},
            )

    def test_required_inputs_include_session_key(self) -> None:
        self.assertEqual(self._metric().get_required_inputs(), {"session_id"})
        self.assertEqual(
            self._metric(session_key="query").get_required_inputs(), {"query"}
        )

    def test_rejects_invalid_parameters(self) -> None:
        invalid: List[Dict[str, Any]] = [
            {"k": 0},
            {"k": -1},
            {"k": 2.5},
            {"k": True},
            {"gamma": -0.1},
            {"gamma": float("inf")},
            {"gamma": float("nan")},
            {"gamma": True},
            {"gamma": "1.0"},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RecMetricException):
                    self._metric(**kwargs)

    def test_accepts_boundary_parameters(self) -> None:
        computation = SignedNDCGMetricComputation(
            my_rank=0,
            batch_size=4,
            n_tasks=1,
            window_size=100,
            k=1,
            gamma=0,
        )
        self.assertEqual(computation._k, 1)
        self.assertEqual(computation._gamma, 0.0)

    def test_fused_update_is_rejected(self) -> None:
        with self.assertRaisesRegex(RecMetricException, "Fused update"):
            self._metric(fused_update_limit=2)

    def test_opts_out_of_cpu_offloaded_metric_module(self) -> None:
        self.assertFalse(self._metric().supports_cpu_offloaded_metric_module)

    def test_state_is_not_persistent(self) -> None:
        self.assertEqual(self._metric().state_dict(), {})

    def test_registered_in_rec_metrics_mapping(self) -> None:
        self.assertIs(REC_METRICS_MAPPING[RecMetricEnum.SIGNED_NDCG], SignedNDCGMetric)
        self.assertEqual(
            list(REC_METRICS_MAPPING)[-1],
            RecMetricEnum.SIGNED_NDCG,
        )
