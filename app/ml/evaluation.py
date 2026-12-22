"""Classification evaluation: stratified cross-validation, hold-out test and significance."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from app.core.decorators import timed
from app.data.dataset import ResumeDataset
from app.ml.classifiers import ModelSpec

logger = logging.getLogger(__name__)

CV_METRICS = ("accuracy", "f1_macro", "balanced_accuracy")


@dataclass
class CVResult:
    name: str
    summary: str
    scores: dict[str, np.ndarray]
    seconds: float

    def mean(self, metric: str) -> float:
        return float(np.mean(self.scores[metric]))

    def std(self, metric: str) -> float:
        return float(np.std(self.scores[metric]))

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "summary": self.summary,
            "seconds": round(self.seconds, 1),
            **{f"{m}_mean": round(self.mean(m), 4) for m in CV_METRICS},
            **{f"{m}_std": round(self.std(m), 4) for m in CV_METRICS},
        }


@dataclass
class HoldoutResult:
    name: str
    labels: list[str]
    y_true: np.ndarray
    y_pred: np.ndarray
    report: dict = field(repr=False)

    @classmethod
    def compute(cls, name: str, y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> HoldoutResult:
        report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
        return cls(name, labels, np.asarray(y_true), np.asarray(y_pred), report)

    @property
    def accuracy(self) -> float:
        return float(accuracy_score(self.y_true, self.y_pred))

    @property
    def f1_macro(self) -> float:
        return float(f1_score(self.y_true, self.y_pred, average="macro", labels=self.labels, zero_division=0))

    @property
    def f1_weighted(self) -> float:
        return float(
            f1_score(self.y_true, self.y_pred, average="weighted", labels=self.labels, zero_division=0)
        )

    @property
    def balanced_accuracy(self) -> float:
        return float(balanced_accuracy_score(self.y_true, self.y_pred))

    @property
    def confusion(self) -> np.ndarray:
        return confusion_matrix(self.y_true, self.y_pred, labels=self.labels)

    def per_class(self) -> list[dict]:
        return [
            {
                "label": label,
                "precision": round(self.report[label]["precision"], 3),
                "recall": round(self.report[label]["recall"], 3),
                "f1": round(self.report[label]["f1-score"], 3),
                "support": int(self.report[label]["support"]),
            }
            for label in self.labels
        ]

    def top_confusions(self, n: int = 8) -> list[tuple[str, str, int]]:
        matrix = self.confusion.copy()
        np.fill_diagonal(matrix, 0)
        pairs = [
            (self.labels[i], self.labels[j], int(matrix[i, j]))
            for i in range(len(self.labels))
            for j in range(len(self.labels))
            if matrix[i, j]
        ]
        return sorted(pairs, key=lambda pair: -pair[2])[:n]

    def summary(self) -> dict:
        return {
            "accuracy": round(self.accuracy, 4),
            "f1_macro": round(self.f1_macro, 4),
            "f1_weighted": round(self.f1_weighted, 4),
            "balanced_accuracy": round(self.balanced_accuracy, 4),
            "n_test": len(self.y_true),
        }


def mcnemar_p_value(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test on the discordant pairs of two classifiers on the same test set."""
    a_right = pred_a == y_true
    b_right = pred_b == y_true
    only_a = int(np.sum(a_right & ~b_right))
    only_b = int(np.sum(~a_right & b_right))
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, float(binomtest(only_a, only_a + only_b, 0.5).pvalue)


class ClassificationEvaluator:
    def __init__(self, folds: int = 5, random_state: int = 42, n_jobs: int = -1) -> None:
        self.folds = folds
        self.random_state = random_state
        self.n_jobs = n_jobs

    @property
    def splitter(self) -> StratifiedKFold:
        return StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=self.random_state)

    @timed("training.cross_validate")
    def cross_validate(self, spec: ModelSpec, data: ResumeDataset) -> CVResult:
        start = time.perf_counter()
        # Embedding pipelines share an in-process cache, so they run in this process.
        n_jobs = 1 if spec.uses_embeddings else self.n_jobs
        raw = cross_validate(
            spec.build(), data.texts, data.labels, cv=self.splitter, scoring=list(CV_METRICS), n_jobs=n_jobs
        )
        result = CVResult(
            name=spec.name,
            summary=spec.summary,
            scores={metric: raw[f"test_{metric}"] for metric in CV_METRICS},
            seconds=time.perf_counter() - start,
        )
        logger.info(
            "CV %-20s f1_macro=%.4f±%.4f accuracy=%.4f (%.0fs)",
            spec.name,
            result.mean("f1_macro"),
            result.std("f1_macro"),
            result.mean("accuracy"),
            result.seconds,
        )
        return result

    @timed("training.holdout")
    def holdout(
        self, spec_or_model: ModelSpec | Pipeline, train: ResumeDataset, test: ResumeDataset
    ) -> tuple[Pipeline, HoldoutResult]:
        if isinstance(spec_or_model, ModelSpec):
            model, name = spec_or_model.build(), spec_or_model.name
        else:
            model, name = clone(spec_or_model), type(spec_or_model).__name__
        model.fit(train.texts, train.labels)
        predictions = model.predict(test.texts)
        return model, HoldoutResult.compute(name, test.labels, predictions, train.classes)
