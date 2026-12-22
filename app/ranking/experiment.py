"""End-to-end ranking experiment: tune blend weights on validation, report on test.

Everything a scorer learns (BM25/TF-IDF statistics, the category classifier)
is fitted on training resumes only, and the resumes ranked during evaluation
are never seen during fitting.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from app.data.dataset import ResumeDataset
from app.data.job_offers import JobOffer, RelevanceJudgments
from app.ml.classifiers import ModelSpec
from app.ml.embeddings import SentenceEmbedder
from app.ranking.evaluation import RankingEvaluator, SystemResult, paired_bootstrap
from app.ranking.scorers import (
    BM25Scorer,
    CategoryScorer,
    EmbeddingScorer,
    Scorer,
    SkillScorer,
    SupportsPredictProba,
    TfidfScorer,
    WeightedScorer,
)

logger = logging.getLogger(__name__)

REFERENCE = "bm25"


def build_scorer(
    classifier: SupportsPredictProba | None, embedder: SentenceEmbedder | None
) -> WeightedScorer:
    components: list[Scorer] = [BM25Scorer(), TfidfScorer(), SkillScorer()]
    if embedder is not None and embedder.available:
        components.append(EmbeddingScorer(embedder))
    if classifier is not None:
        components.append(CategoryScorer(classifier))
    return WeightedScorer([(1.0, component) for component in components])


@dataclass
class RankingExperimentResult:
    systems: list[SystemResult]
    tuned_weights: dict[str, float]
    tuned_weights_no_category: dict[str, float]
    validation_ndcg: float
    grid_size: int
    comparisons: dict[str, dict[str, float]]
    corpus_size: int
    validation_size: int
    n_offers: int
    resume_level_judgments: bool
    notes: list[str] = field(default_factory=list)

    def system(self, name: str) -> SystemResult:
        return next(system for system in self.systems if system.name == name)

    def as_dict(self) -> dict:
        return {
            "systems": [system.as_dict() for system in self.systems],
            "tuned_weights": self.tuned_weights,
            "tuned_weights_no_category": self.tuned_weights_no_category,
            "validation_ndcg@10": round(self.validation_ndcg, 4),
            "grid_size": self.grid_size,
            "comparisons_vs_bm25": self.comparisons,
            "corpus_size": self.corpus_size,
            "n_offers": self.n_offers,
        }


class RankingExperiment:
    def __init__(
        self,
        offers: Sequence[JobOffer],
        spec: ModelSpec,
        embedder: SentenceEmbedder | None,
        judgments: RelevanceJudgments | None = None,
        random_state: int = 42,
    ) -> None:
        self.evaluator = RankingEvaluator(offers, judgments)
        self.spec = spec
        self.embedder = embedder
        self.random_state = random_state

    def _prepare(self, fit_on: ResumeDataset, rank: ResumeDataset):
        classifier = self.spec.build().fit(fit_on.texts, fit_on.labels)
        scorer = build_scorer(classifier, self.embedder).fit(fit_on.texts)
        components = self.evaluator.component_tensor(scorer, scorer.encode(rank.texts))
        return components, self.evaluator.grades(rank.records)

    def run(self, train: ResumeDataset, test: ResumeDataset) -> RankingExperimentResult:
        inner_train, validation = train.split(0.25, self.random_state)
        logger.info("ranking: tuning weights on %d validation resumes", len(validation))
        components, grades = self._prepare(inner_train, validation)
        tuned, validation_value, grid_size = self.evaluator.grid_search(components, grades)
        no_category = {name: values for name, values in components.items() if name != "category"}
        tuned_no_category, _, _ = self.evaluator.grid_search(no_category, grades)
        logger.info("ranking: best validation nDCG@10=%.4f with %s", validation_value, tuned)

        logger.info("ranking: evaluating on %d held-out resumes", len(test))
        components, grades = self._prepare(train, test)
        evaluate = self.evaluator.evaluate
        systems = [evaluate(name, scores, grades, {name: 1.0}) for name, scores in components.items()]
        if "sbert" in components:
            equal = {"bm25": 0.5, "sbert": 0.5}
            systems.append(
                evaluate("bm25+sbert (50/50)", self.evaluator.blend(components, equal), grades, equal)
            )
        systems.append(
            evaluate(
                "hybrid tuned, no category",
                self.evaluator.blend(components, tuned_no_category),
                grades,
                tuned_no_category,
            )
        )
        systems.append(evaluate("hybrid tuned", self.evaluator.blend(components, tuned), grades, tuned))

        reference = next(system for system in systems if system.name == REFERENCE)
        comparisons = {
            system.name: paired_bootstrap(system, reference) for system in systems if system.name != REFERENCE
        }
        return RankingExperimentResult(
            systems=systems,
            tuned_weights=tuned,
            tuned_weights_no_category=tuned_no_category,
            validation_ndcg=validation_value,
            grid_size=grid_size,
            comparisons=comparisons,
            corpus_size=len(test),
            validation_size=len(validation),
            n_offers=len(self.evaluator.offers),
            resume_level_judgments=self.evaluator.judgments.has_resume_level,
        )
