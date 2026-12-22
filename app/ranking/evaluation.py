"""Ranking evaluation over the reference job offers.

Component scores are computed once per (offer, resume) and stacked into a
``(components, offers, resumes)`` tensor, so evaluating any blend of weights is
a cheap tensor contraction; this is what makes the weight grid search fast.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from app.data.dataset import ResumeRecord
from app.data.job_offers import JobOffer, RelevanceJudgments
from app.ranking.metrics import average_precision, ndcg_at_k, precision_at_k, reciprocal_rank
from app.ranking.scorers import WeightedScorer

METRICS: dict[str, Any] = {
    "ndcg@10": lambda grades: ndcg_at_k(grades, 10),
    "ndcg@5": lambda grades: ndcg_at_k(grades, 5),
    "p@5": lambda grades: precision_at_k(grades, 5),
    "p@10": lambda grades: precision_at_k(grades, 10),
    "map": average_precision,
    "mrr": reciprocal_rank,
}


@dataclass
class SystemResult:
    name: str
    per_offer: dict[str, np.ndarray]
    weights: dict[str, float] = field(default_factory=dict)

    def mean(self, metric: str) -> float:
        return float(np.mean(self.per_offer[metric]))

    def bootstrap_ci(self, metric: str, n: int = 2000, seed: int = 0) -> tuple[float, float]:
        values = self.per_offer[metric]
        rng = np.random.default_rng(seed)
        samples = rng.choice(values, size=(n, values.size), replace=True).mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        return float(low), float(high)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "weights": {k: round(v, 3) for k, v in self.weights.items()},
            **{metric: round(self.mean(metric), 4) for metric in self.per_offer},
        }


def paired_bootstrap(
    a: SystemResult, b: SystemResult, metric: str = "ndcg@10", n: int = 5000, seed: int = 0
) -> dict[str, float]:
    """Mean difference ``a - b`` over offers, 95% CI and the share of resamples where ``a <= b``."""
    diff = a.per_offer[metric] - b.per_offer[metric]
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(n, diff.size), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_not_better": float(np.mean(samples <= 0)),
        "wins": int(np.sum(diff > 0)),
        "losses": int(np.sum(diff < 0)),
    }


def weight_grid(n_components: int, steps: int = 10) -> Iterator[tuple[float, ...]]:
    """All weight vectors on the simplex with resolution ``1/steps`` (stars and bars)."""
    for bars in combinations(range(steps + n_components - 1), n_components - 1):
        edges = (-1, *bars, steps + n_components - 1)
        yield tuple((edges[i + 1] - edges[i] - 1) / steps for i in range(n_components))


class RankingEvaluator:
    def __init__(self, offers: Sequence[JobOffer], judgments: RelevanceJudgments | None = None) -> None:
        if not offers:
            raise ValueError("at least one job offer is required")
        self.offers = list(offers)
        self.judgments = judgments or RelevanceJudgments()

    def grades(self, resumes: Sequence[ResumeRecord]) -> np.ndarray:
        return np.asarray(
            [[self.judgments.grade(offer, resume) for resume in resumes] for offer in self.offers], dtype=int
        )

    def component_tensor(self, scorer: WeightedScorer, encoded: Mapping[str, Any]) -> dict[str, np.ndarray]:
        per_offer = [scorer.component_scores(offer.text, dict(encoded)) for offer in self.offers]
        return {name: np.stack([scores[name] for scores in per_offer]) for name in per_offer[0]}

    @staticmethod
    def blend(components: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
        total = sum(weights.values()) or 1.0
        return sum((w / total) * components[name] for name, w in weights.items() if w > 0)

    def evaluate(
        self,
        name: str,
        scores: np.ndarray,
        grades: np.ndarray,
        weights: Mapping[str, float] | None = None,
        metrics: Sequence[str] = tuple(METRICS),
    ) -> SystemResult:
        per_offer: dict[str, list[float]] = {metric: [] for metric in metrics}
        for offer_scores, offer_grades in zip(scores, grades, strict=True):
            ranked = offer_grades[np.argsort(-offer_scores, kind="stable")]
            for metric in metrics:
                per_offer[metric].append(METRICS[metric](ranked))
        return SystemResult(name, {m: np.asarray(v) for m, v in per_offer.items()}, dict(weights or {}))

    def grid_search(
        self,
        components: Mapping[str, np.ndarray],
        grades: np.ndarray,
        metric: str = "ndcg@10",
        steps: int = 10,
    ) -> tuple[dict[str, float], float, int]:
        names = list(components)
        stacked = np.stack([components[name] for name in names])
        best_weights, best_value, evaluated = None, -1.0, 0
        for weights in weight_grid(len(names), steps):
            scores = np.tensordot(np.asarray(weights), stacked, axes=1)
            value = self.evaluate("grid", scores, grades, metrics=(metric,)).mean(metric)
            evaluated += 1
            if value > best_value + 1e-9:
                best_weights, best_value = dict(zip(names, weights, strict=True)), value
        return best_weights or {}, best_value, evaluated
