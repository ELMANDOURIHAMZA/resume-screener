import numpy as np
import pytest

from app.core.decorators import NotFittedError
from app.data.dataset import ResumeDataset
from app.data.job_offers import JobOffer
from app.ml.classifiers import ModelSpec
from app.ranking import metrics
from app.ranking.evaluation import RankingEvaluator, SystemResult, paired_bootstrap, weight_grid
from app.ranking.index import CandidateDocument, RankingIndex
from app.ranking.scorers import (
    BM25Scorer,
    CategoryScorer,
    MinMaxNormalizer,
    Scorer,
    SkillScorer,
    TfidfScorer,
    WeightedScorer,
)

DOCS = [
    "python developer docker kubernetes aws linux",
    "chef culinary kitchen menu food safety",
    "python python data analysis sql excel",
    "teacher classroom lesson planning students",
]


def test_ir_metrics():
    ranked = [2, 0, 2, 1, 0]
    assert metrics.precision_at_k(ranked, 2) == 0.5
    assert metrics.recall_at_k(ranked, 1) == 0.5
    assert metrics.reciprocal_rank([0, 0, 2]) == pytest.approx(1 / 3)
    assert metrics.average_precision(ranked) == pytest.approx((1 + 2 / 3) / 2)
    assert metrics.ndcg_at_k([2, 1, 0], 3) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([0, 1, 2], 3) < 1.0
    assert metrics.ndcg_at_k([0, 0], 2) == 0.0
    assert metrics.average_precision([0, 0]) == 0.0 and metrics.reciprocal_rank([0]) == 0.0
    with pytest.raises(ValueError):
        metrics.precision_at_k(ranked, 0)


def test_bm25_and_tfidf_rank_relevant_documents_first():
    for scorer in (BM25Scorer(), TfidfScorer()):
        scores = scorer.fit(DOCS).score("python docker developer", DOCS)
        assert int(np.argmax(scores)) == 0
        assert scores[1] == 0.0


def test_bm25_hyperparameters_are_validated():
    with pytest.raises(ValueError):
        BM25Scorer(k1=5)
    with pytest.raises(NotFittedError):
        BM25Scorer().encode(DOCS)
    assert "k1=1.2" in repr(BM25Scorer(k1=1.2))


def test_skill_scorer_coverage():
    scores = SkillScorer().score("python and docker and aws", DOCS)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == 0.0
    assert SkillScorer().score("no known skill here", DOCS).sum() == 0.0


def test_scorer_arithmetic_builds_weighted_scorer():
    combined = 0.7 * BM25Scorer() + 0.3 * TfidfScorer()
    assert isinstance(combined, WeightedScorer)
    assert combined.weights == pytest.approx({"bm25": 0.7, "tfidf": 0.3})
    doubled = combined * 2
    assert doubled.weights == pytest.approx(combined.weights)
    assert "0.70*bm25" in repr(combined)
    with pytest.raises(ValueError):
        BM25Scorer() + BM25Scorer()
    with pytest.raises(ValueError):
        WeightedScorer([(-1.0, BM25Scorer())])
    assert set(Scorer.registry.names()) >= {"bm25", "tfidf", "skills", "sbert", "category", "weighted"}


def test_weighted_scorer_scores_and_reweights():
    scorer = (BM25Scorer() + TfidfScorer() + SkillScorer()).fit(DOCS)
    assert scorer.is_fitted
    encoded = scorer.encode(DOCS)
    components = scorer.component_scores("python docker", encoded)
    assert set(components) == {"bm25", "tfidf", "skills"}
    assert all(v.min() >= 0.0 and v.max() <= 1.0 for v in components.values())
    final = scorer.score_encoded("python docker", encoded)
    assert int(np.argmax(final)) == 0
    only_bm25 = scorer.with_weights({"bm25": 1.0, "tfidf": 0.0})
    assert list(only_bm25.weights) == ["bm25"]


def test_min_max_normalizer_edge_cases():
    normalize = MinMaxNormalizer()
    assert normalize(np.array([])).size == 0
    assert normalize(np.array([0.4])).tolist() == [1.0]
    assert normalize(np.array([0.0, 0.0])).tolist() == [0.0, 0.0]
    assert normalize(np.array([1.0, 3.0])).tolist() == [0.0, 1.0]


def test_category_scorer_and_index(workspace):
    data = ResumeDataset.from_csv(workspace / "Resume.csv")
    classifier = ModelSpec.create("logreg_baseline").build().fit(data.texts, data.labels)
    scorer = (BM25Scorer() + CategoryScorer(classifier)).fit(data.texts)
    index = RankingIndex(scorer).build([CandidateDocument(r.id, r.text, r.category) for r in data])
    assert index.size == len(data)
    top = index.search("kitchen management, menu development and food safety", top_k=5)
    assert len(top) == 5 and [c.rank for c in top] == [1, 2, 3, 4, 5]
    assert all(c.category == "CHEF" for c in top)
    assert top[0].score >= top[-1].score
    assert "menu development" in top[0].matched_skills or top[0].missing_skills

    adhoc = index.rank(
        "python docker developer", [CandidateDocument("a", DOCS[0]), CandidateDocument("b", DOCS[1])]
    )
    assert adhoc[0].resume_id == "a"
    assert index.rank("query", []) == []
    with pytest.raises(NotFittedError):
        RankingIndex(scorer).search("query")


def test_weight_grid_covers_the_simplex():
    grid = list(weight_grid(3, steps=10))
    assert len(grid) == 66
    assert all(sum(w) == pytest.approx(1.0) for w in grid)
    assert (1.0, 0.0, 0.0) in grid


def test_evaluator_grid_search_prefers_the_informative_component():
    offers = [JobOffer(f"O{i}", "t", "d", {"A": 2}) for i in range(3)]
    evaluator = RankingEvaluator(offers)
    grades = np.array([[2, 2, 0, 0]] * 3)
    good = np.array([[0.9, 0.8, 0.1, 0.0]] * 3)
    noise = np.array([[0.0, 0.1, 0.9, 1.0]] * 3)
    weights, value, size = evaluator.grid_search({"good": good, "noise": noise}, grades, steps=4)
    assert weights["good"] > weights["noise"] and value == pytest.approx(1.0) and size == 5

    a = evaluator.evaluate("a", good, grades)
    b = evaluator.evaluate("b", noise, grades)
    assert isinstance(a, SystemResult) and a.mean("p@5") == pytest.approx(0.4)
    low, high = a.bootstrap_ci("ndcg@10")
    assert low <= a.mean("ndcg@10") <= high
    comparison = paired_bootstrap(a, b)
    assert comparison["mean_diff"] > 0 and comparison["wins"] == 3
    assert a.as_dict()["name"] == "a"
    with pytest.raises(ValueError):
        RankingEvaluator([])
