"""Screening facade used by the API: classify resumes and rank them against an offer."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.config import Settings
from app.core.decorators import timed
from app.ml.artifacts import INDEX_NAME, ModelArtifact, ModelStore
from app.ml.embeddings import shared_embedder
from app.ranking.index import CandidateDocument, RankedCandidate, RankingIndex
from app.ranking.scorers import BM25Scorer, TfidfScorer, WeightedScorer

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """The requested feature needs a trained model that is not loaded."""


@dataclass(frozen=True)
class CategoryPrediction:
    label: str
    confidence: float
    top: tuple[tuple[str, float], ...]


@dataclass
class RankingOutcome:
    candidates: list[RankedCandidate]
    predictions: dict[str, CategoryPrediction]
    offer_category: CategoryPrediction | None
    source: str
    n_candidates: int
    weights: dict[str, float]
    warnings: list[str] = field(default_factory=list)


class ScreeningService:
    def __init__(
        self,
        settings: Settings,
        classifier: ModelArtifact | None = None,
        index: ModelArtifact | None = None,
    ) -> None:
        self.settings = settings
        self.classifier = classifier
        self.index_artifact = index
        self.index: RankingIndex | None = index.model if index else None
        self.warnings: list[str] = []
        if self.index is not None:
            self._configure_embeddings(self.index)

    # --- construction ---------------------------------------------------------------
    @classmethod
    def load(cls, settings: Settings) -> ScreeningService:
        store = ModelStore(settings.models_dir)
        artifacts: dict[str, ModelArtifact | None] = {}
        for name in (settings.classifier_name, INDEX_NAME):
            try:
                artifacts[name] = store.load(name)
                logger.info("loaded %s version %s", name, artifacts[name].version)
            except Exception as exc:  # missing, corrupted or incompatible artifact
                logger.warning("could not load %s: %s", name, exc)
                artifacts[name] = None
        service = cls(settings, artifacts[settings.classifier_name], artifacts[INDEX_NAME])
        if service.classifier is None:
            service.warnings.append("Aucun classifieur entraîné : lancez `python -m train`.")
        if service.index is None:
            service.warnings.append(
                "Aucun index de classement : classement BM25 + TF-IDF sur les CV envoyés."
            )
        return service

    def _configure_embeddings(self, index: RankingIndex) -> None:
        """Re-attach a runtime embedder, or drop the semantic component if it is unavailable."""
        scorer = index.scorer
        names = {s.name: s for _, s in scorer.components}
        if "sbert" not in names:
            return
        embedder = shared_embedder(self.settings.embedding_model, None)
        if self.settings.use_embeddings and embedder.available:
            names["sbert"].embedder = embedder
            return
        weights = {name: w for name, w in scorer.weights.items() if name != "sbert"}
        index.scorer = scorer.with_weights(weights)
        self.warnings.append("Modèle sémantique indisponible : score calculé sans SBERT.")

    # --- state ------------------------------------------------------------------------
    @property
    def classifier_ready(self) -> bool:
        return self.classifier is not None

    @property
    def corpus_size(self) -> int:
        return self.index.size if self.index else 0

    def info(self) -> dict[str, Any]:
        def describe(artifact: ModelArtifact | None) -> dict[str, Any] | None:
            if artifact is None:
                return None
            keep = (
                "name",
                "version",
                "created_at",
                "model",
                "summary",
                "holdout",
                "cv",
                "weights",
                "test_metrics",
                "corpus_size",
                "git_commit",
                "artifact_sha256",
            )
            return {key: artifact.metadata[key] for key in keep if key in artifact.metadata}

        return {
            "classifier": describe(self.classifier),
            "ranking_index": describe(self.index_artifact),
            "classes": list(self.classifier.model.classes_) if self.classifier else [],
            "weights": self.index.scorer.weights if self.index else self._fallback_scorer().weights,
            "warnings": self.warnings,
        }

    # --- use cases --------------------------------------------------------------------
    def _predict(self, texts: Sequence[str], top: int = 3) -> list[CategoryPrediction]:
        if self.classifier is None:
            raise ModelNotReadyError("the category classifier is not trained yet")
        model = self.classifier.model
        probabilities = model.predict_proba(list(texts))
        classes = model.classes_
        predictions = []
        for row in probabilities:
            order = np.argsort(-row)[:top]
            predictions.append(
                CategoryPrediction(
                    label=str(classes[order[0]]),
                    confidence=round(float(row[order[0]]), 4),
                    top=tuple((str(classes[i]), round(float(row[i]), 4)) for i in order),
                )
            )
        return predictions

    @timed("service.classify")
    def classify(self, text: str) -> CategoryPrediction:
        return self._predict([text])[0]

    @staticmethod
    def _fallback_scorer() -> WeightedScorer:
        return 0.5 * BM25Scorer() + 0.5 * TfidfScorer()

    @timed("service.rank")
    def rank(
        self, job_description: str, documents: Sequence[CandidateDocument] | None, top_k: int
    ) -> RankingOutcome:
        warnings = list(self.warnings)
        if documents:
            source = "request"
            if self.index is not None:
                index = self.index
            else:
                index = RankingIndex(self._fallback_scorer().fit([d.text for d in documents]))
            candidates = index.rank(job_description, documents, top_k)
            n_candidates = len(documents)
        else:
            if self.index is None:
                raise ModelNotReadyError(
                    "no indexed corpus: send resumes with the request or train the models"
                )
            source = "corpus"
            index = self.index
            candidates = index.search(job_description, top_k)
            n_candidates = index.size

        predictions: dict[str, CategoryPrediction] = {}
        offer_category = None
        if self.classifier is not None and candidates:
            texts = {doc.id: doc.text for doc in (documents or [])}
            if source == "corpus":
                by_id = {doc.id: doc.text for doc in index.documents}
                texts = {c.resume_id: by_id[c.resume_id] for c in candidates}
            ordered = [c.resume_id for c in candidates]
            *resume_predictions, offer_category = self._predict(
                [*(texts[i] for i in ordered), job_description]
            )
            predictions = dict(zip(ordered, resume_predictions, strict=True))
        return RankingOutcome(
            candidates=candidates,
            predictions=predictions,
            offer_category=offer_category,
            source=source,
            n_candidates=n_candidates,
            weights=index.scorer.weights,
            warnings=warnings,
        )
