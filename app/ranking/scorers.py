"""Relevance scorers between a job offer and resumes.

Every scorer follows the same two-step protocol so a large corpus is encoded
once and reused for every query:

* ``encode(documents)`` builds the scorer's representation of the documents;
* ``score_encoded(query, encoded)`` scores a query against that representation.

Scorers compose with arithmetic: ``0.6 * BM25Scorer() + 0.4 * EmbeddingScorer(...)``
returns a :class:`WeightedScorer` that normalises and blends its components.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar, Protocol, Self

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from app.core.decorators import require_fitted
from app.core.descriptors import Bounded
from app.core.registry import Registry
from app.ml.embeddings import SentenceEmbedder
from app.nlp.cleaning import default_cleaner
from app.nlp.skills import SkillExtractor


class SupportsPredictProba(Protocol):
    classes_: np.ndarray

    def predict_proba(self, X: Sequence[str]) -> np.ndarray: ...


class Scorer(ABC):
    registry: ClassVar[Registry[type[Scorer]]] = Registry("scorer")
    key: ClassVar[str] = ""

    def __init_subclass__(cls, *, key: str = "", **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if key:
            cls.key = key
            Scorer.registry.register(key, cls)

    _fitted: bool = False

    @property
    def name(self) -> str:
        return self.key

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, background: Sequence[str]) -> Self:
        """Learn corpus statistics (vocabulary, IDF...). Stateless scorers just mark themselves ready."""
        self._fitted = True
        return self

    @abstractmethod
    def encode(self, documents: Sequence[str]) -> Any: ...

    @abstractmethod
    def score_encoded(self, query: str, encoded: Any) -> np.ndarray: ...

    def score(self, query: str, documents: Sequence[str]) -> np.ndarray:
        return self.score_encoded(query, self.encode(documents))

    # --- composition --------------------------------------------------------------
    def __mul__(self, weight: float) -> WeightedScorer:
        return WeightedScorer([(float(weight), self)])

    __rmul__ = __mul__

    def __add__(self, other: Scorer) -> WeightedScorer:
        return WeightedScorer([(1.0, self)]) + other

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class TfidfScorer(Scorer, key="tfidf"):
    """Cosine similarity between TF-IDF vectors (1-2 grams, sublinear tf)."""

    def __init__(self, ngram_max: int = 2) -> None:
        self.ngram_max = ngram_max
        self.vectorizer: TfidfVectorizer | None = None

    def fit(self, background: Sequence[str]) -> Self:
        min_df = 2 if len(background) >= 50 else 1
        self.vectorizer = TfidfVectorizer(
            preprocessor=default_cleaner(),
            stop_words="english",
            ngram_range=(1, self.ngram_max),
            min_df=min_df,
            max_df=0.9,
            sublinear_tf=True,
        ).fit(background)
        return super().fit(background)

    @require_fitted
    def encode(self, documents: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(documents)

    @require_fitted
    def score_encoded(self, query: str, encoded: sparse.csr_matrix) -> np.ndarray:
        return np.asarray((encoded @ self.vectorizer.transform([query]).T).toarray()).ravel()


class BM25Scorer(Scorer, key="bm25"):
    """Okapi BM25 with corpus statistics learned on the background corpus (reference baseline)."""

    k1 = Bounded(0.0, 3.0)
    b = Bounded(0.0, 1.0)

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vectorizer: CountVectorizer | None = None
        self.idf: np.ndarray | None = None
        self.avgdl = 1.0

    def fit(self, background: Sequence[str]) -> Self:
        self.vectorizer = CountVectorizer(preprocessor=default_cleaner(), stop_words="english")
        counts = self.vectorizer.fit_transform(background)
        n_docs = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        self.avgdl = float(counts.sum(axis=1).mean()) or 1.0
        return super().fit(background)

    @require_fitted
    def encode(self, documents: Sequence[str]) -> sparse.csr_matrix:
        tf = self.vectorizer.transform(documents).tocsr().astype(np.float64)
        lengths = np.asarray(tf.sum(axis=1)).ravel()
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        norm = self.k1 * (1.0 - self.b + self.b * lengths[rows] / self.avgdl)
        tf.data = tf.data * (self.k1 + 1.0) / (tf.data + norm) * self.idf[tf.indices]
        return tf

    @require_fitted
    def score_encoded(self, query: str, encoded: sparse.csr_matrix) -> np.ndarray:
        query_terms = (self.vectorizer.transform([query]) > 0).astype(np.float64)
        return np.asarray((encoded @ query_terms.T).toarray()).ravel()

    def __repr__(self) -> str:
        return f"BM25Scorer(k1={self.k1}, b={self.b})"


class EmbeddingScorer(Scorer, key="sbert"):
    """Cosine similarity of Sentence-BERT document embeddings."""

    def __init__(self, embedder: SentenceEmbedder) -> None:
        self.embedder = embedder

    def encode(self, documents: Sequence[str]) -> np.ndarray:
        return self.embedder.encode(documents)

    def score_encoded(self, query: str, encoded: np.ndarray) -> np.ndarray:
        if encoded.shape[0] == 0:
            return np.zeros(0)
        return np.clip(encoded @ self.embedder.encode([query])[0], 0.0, 1.0)


class SkillScorer(Scorer, key="skills"):
    """Share of the skills required by the offer that appear in the resume."""

    def __init__(self, extractor: SkillExtractor | None = None) -> None:
        self.extractor = extractor or SkillExtractor()

    def encode(self, documents: Sequence[str]) -> list[frozenset[str]]:
        return [self.extractor.extract(document) for document in documents]

    def score_encoded(self, query: str, encoded: list[frozenset[str]]) -> np.ndarray:
        required = self.extractor.extract(query)
        if not required:
            return np.zeros(len(encoded))
        return np.asarray([len(required & skills) / len(required) for skills in encoded])


class CategoryScorer(Scorer, key="category"):
    """Probability that offer and resume belong to the same domain, from the category classifier."""

    def __init__(self, classifier: SupportsPredictProba) -> None:
        self.classifier = classifier

    def encode(self, documents: Sequence[str]) -> np.ndarray:
        return self.classifier.predict_proba(list(documents))

    def score_encoded(self, query: str, encoded: np.ndarray) -> np.ndarray:
        return encoded @ self.classifier.predict_proba([query])[0]


class Normalizer(ABC):
    @abstractmethod
    def __call__(self, scores: np.ndarray) -> np.ndarray: ...


class MinMaxNormalizer(Normalizer):
    """Rescale to [0, 1] within the candidate set; falls back to max-scaling for one candidate."""

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        low, high = float(scores.min()), float(scores.max())
        if high - low > 1e-12:
            return (scores - low) / (high - low)
        return np.clip(scores / high, 0.0, 1.0) if high > 0 else np.zeros_like(scores)


class WeightedScorer(Scorer, key="weighted"):
    """Weighted sum of normalised component scores; components run concurrently."""

    def __init__(
        self,
        components: Sequence[tuple[float, Scorer]],
        normalizer: Normalizer | None = None,
        max_workers: int = 4,
    ) -> None:
        names = [scorer.name for _, scorer in components]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate scorer names in {names}")
        if any(weight < 0 for weight, _ in components):
            raise ValueError("weights must be non-negative")
        self.components = [(float(weight), scorer) for weight, scorer in components]
        self.normalizer = normalizer or MinMaxNormalizer()
        self.max_workers = max_workers

    @property
    def weights(self) -> dict[str, float]:
        total = sum(weight for weight, _ in self.components) or 1.0
        return {scorer.name: weight / total for weight, scorer in self.components}

    @property
    def is_fitted(self) -> bool:
        return all(scorer.is_fitted for _, scorer in self.components)

    def _map(self, function, items):
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(function, items))

    def fit(self, background: Sequence[str]) -> Self:
        self._map(lambda scorer: scorer.fit(background), [scorer for _, scorer in self.components])
        return self

    def encode(self, documents: Sequence[str]) -> dict[str, Any]:
        scorers = [scorer for _, scorer in self.components]
        encoded = self._map(lambda scorer: scorer.encode(documents), scorers)
        return {scorer.name: value for scorer, value in zip(scorers, encoded, strict=True)}

    def component_scores(self, query: str, encoded: dict[str, Any]) -> dict[str, np.ndarray]:
        scorers = [scorer for _, scorer in self.components]
        raw = self._map(lambda scorer: scorer.score_encoded(query, encoded[scorer.name]), scorers)
        return {
            scorer.name: self.normalizer(np.asarray(values, dtype=float))
            for scorer, values in zip(scorers, raw, strict=True)
        }

    def combine(self, component_scores: dict[str, np.ndarray]) -> np.ndarray:
        weights = self.weights
        return sum(weights[name] * scores for name, scores in component_scores.items())

    def score_encoded(self, query: str, encoded: dict[str, Any]) -> np.ndarray:
        return self.combine(self.component_scores(query, encoded))

    def with_weights(self, weights: dict[str, float]) -> WeightedScorer:
        """Same scorers, new weights; components with weight 0 are dropped."""
        by_name = {scorer.name: scorer for _, scorer in self.components}
        return WeightedScorer(
            [(weights[name], by_name[name]) for name in weights if weights[name] > 0 and name in by_name],
            self.normalizer,
            self.max_workers,
        )

    def __add__(self, other: Scorer) -> WeightedScorer:
        extra = other.components if isinstance(other, WeightedScorer) else [(1.0, other)]
        return WeightedScorer([*self.components, *extra], self.normalizer, self.max_workers)

    def __mul__(self, factor: float) -> WeightedScorer:
        return WeightedScorer(
            [(w * factor, s) for w, s in self.components], self.normalizer, self.max_workers
        )

    __rmul__ = __mul__

    def __repr__(self) -> str:
        return " + ".join(f"{weight:.2f}*{scorer.name}" for weight, scorer in self.components)
