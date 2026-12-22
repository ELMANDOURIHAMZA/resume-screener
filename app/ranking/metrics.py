"""Information-retrieval metrics as pure functions.

Every function takes ``ranked_grades``: the relevance grade of each document in
ranked order (best first). Binary metrics treat ``grade >= threshold`` as
relevant; nDCG uses the graded gains ``2**grade - 1``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _relevant(ranked_grades: Sequence[int], threshold: int) -> np.ndarray:
    return np.asarray(ranked_grades) >= threshold


def precision_at_k(ranked_grades: Sequence[int], k: int, threshold: int = 2) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return float(np.sum(_relevant(ranked_grades, threshold)[:k]) / k)


def recall_at_k(ranked_grades: Sequence[int], k: int, threshold: int = 2) -> float:
    relevant = _relevant(ranked_grades, threshold)
    total = relevant.sum()
    return float(relevant[:k].sum() / total) if total else 0.0


def average_precision(ranked_grades: Sequence[int], threshold: int = 2) -> float:
    relevant = _relevant(ranked_grades, threshold)
    if not relevant.any():
        return 0.0
    hits = np.cumsum(relevant)
    ranks = np.arange(1, len(relevant) + 1)
    return float(np.sum((hits / ranks)[relevant]) / relevant.sum())


def reciprocal_rank(ranked_grades: Sequence[int], threshold: int = 2) -> float:
    positions = np.flatnonzero(_relevant(ranked_grades, threshold))
    return float(1.0 / (positions[0] + 1)) if positions.size else 0.0


def dcg_at_k(grades: Sequence[int], k: int) -> float:
    gains = (2.0 ** np.asarray(grades[:k], dtype=float)) - 1.0
    discounts = np.log2(np.arange(2, gains.size + 2))
    return float(np.sum(gains / discounts))


def ndcg_at_k(ranked_grades: Sequence[int], k: int) -> float:
    ideal = dcg_at_k(sorted(ranked_grades, reverse=True), k)
    return dcg_at_k(list(ranked_grades), k) / ideal if ideal else 0.0
