"""Candidate category classifiers, each described by a :class:`ModelSpec` subclass.

A spec builds an *unfitted* pipeline whose first step is text cleaning, so the
persisted model cleans its input exactly as during training. Resampling (SMOTE)
is placed inside an imbalanced-learn pipeline: it only ever sees the training
folds, never the evaluation data.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.core.registry import Registry
from app.ml.embeddings import EmbeddingTransformer
from app.nlp.cleaning import TextCleanerTransformer


def word_tfidf(ngram_max: int = 2, max_features: int | None = None, max_df: float = 0.8) -> Pipeline:
    return Pipeline(
        [
            ("clean", TextCleanerTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, ngram_max),
                    min_df=2,
                    max_df=max_df,
                    max_features=max_features,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
        ]
    )


def char_tfidf() -> Pipeline:
    return Pipeline(
        [
            ("clean", TextCleanerTransformer()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=150_000, sublinear_tf=True
                ),
            ),
        ]
    )


class ModelSpec(ABC):
    """Describes how to build one candidate classifier."""

    registry: ClassVar[Registry[type[ModelSpec]]] = Registry("model spec")
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    uses_embeddings: ClassVar[bool] = False
    expensive: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.name:  # abstract intermediate classes leave ``name`` empty
            ModelSpec.registry.register(cls.name, cls)

    def __init__(
        self,
        random_state: int = 42,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.random_state = random_state
        self.embedding_model = embedding_model
        self.cache_dir = str(cache_dir) if cache_dir else None

    # --- template method ------------------------------------------------------
    def build(self) -> Pipeline:
        features = self.features()
        steps: list[tuple[str, Any]] = [("features", features)]
        resampler = self.resampler()
        if resampler is not None:
            # imbalanced-learn refuses nested Pipelines as intermediate steps: flatten them.
            if isinstance(features, Pipeline):
                steps = list(features.steps)
            steps.append(("resample", resampler))
            steps.append(("clf", self.estimator()))
            return ImbPipeline(steps)
        steps.append(("clf", self.estimator()))
        return Pipeline(steps)

    def features(self) -> BaseEstimator | TransformerMixin:
        return word_tfidf()

    def resampler(self) -> Any | None:
        return None

    @abstractmethod
    def estimator(self) -> BaseEstimator: ...

    def embeddings(self) -> EmbeddingTransformer:
        return EmbeddingTransformer(self.embedding_model, self.cache_dir)

    # --- factory --------------------------------------------------------------
    @classmethod
    def create(cls, name: str, **kwargs: Any) -> ModelSpec:
        return cls.registry.get(name)(**kwargs)

    @classmethod
    def names(cls, include_embeddings: bool = True, include_expensive: bool = True) -> list[str]:
        specs = (cls.registry.get(name) for name in cls.registry)
        return [
            spec.name
            for spec in specs
            if (include_embeddings or not spec.uses_embeddings) and (include_expensive or not spec.expensive)
        ]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def calibrated_svc(c: float = 0.5) -> CalibratedClassifierCV:
    """LinearSVC is strong on sparse text but has no probabilities; sigmoid calibration adds them."""
    return CalibratedClassifierCV(LinearSVC(C=c, class_weight="balanced"), cv=3, method="sigmoid")


class LogisticRegressionBaseline(ModelSpec):
    name = "logreg_baseline"
    summary = "TF-IDF (1-2 grams) + logistic regression, default settings (reference)"

    def estimator(self) -> BaseEstimator:
        return LogisticRegression(max_iter=3000)


class LogisticRegressionBalanced(ModelSpec):
    name = "logreg_balanced"
    summary = "TF-IDF + logistic regression, C=10, class_weight='balanced', no SMOTE"

    def estimator(self) -> BaseEstimator:
        return LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000)


class SmoteLogisticRegression(LogisticRegressionBalanced):
    name = "smote_logreg"
    summary = "TF-IDF + SMOTE (inside the training folds) + logistic regression, C=10"

    def resampler(self) -> Any:
        return SMOTE(k_neighbors=5, random_state=self.random_state)

    def estimator(self) -> BaseEstimator:
        return LogisticRegression(C=10.0, max_iter=3000)


class LinearSvm(ModelSpec):
    name = "linear_svm"
    summary = "TF-IDF + calibrated linear SVM, class_weight='balanced'"

    def estimator(self) -> BaseEstimator:
        return calibrated_svc()


class ComplementNaiveBayes(ModelSpec):
    name = "complement_nb"
    summary = "TF-IDF + Complement Naive Bayes (designed for imbalanced text)"

    def estimator(self) -> BaseEstimator:
        return ComplementNB(alpha=0.3)


class WordCharSvm(LinearSvm):
    name = "word_char_svm"
    summary = "Word (1-2) + character (3-5) TF-IDF + calibrated linear SVM"

    def features(self) -> BaseEstimator:
        return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])


class SoftVotingEnsemble(ModelSpec):
    name = "soft_voting"
    summary = "Soft vote of logistic regression, calibrated SVM and Complement NB"

    def estimator(self) -> BaseEstimator:
        return VotingClassifier(
            [
                ("lr", LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000)),
                ("svm", calibrated_svc()),
                ("nb", ComplementNB(alpha=0.3)),
            ],
            voting="soft",
        )


class LegacyEnsemble(ModelSpec):
    """The original project's model (TF-IDF 1-3 grams, SMOTE, LR + LightGBM + RF vote),
    re-evaluated without leakage so its real performance can be compared."""

    name = "legacy_ensemble"
    summary = "Original model: TF-IDF 1-3 grams + SMOTE + soft vote (LR, LightGBM, RF)"
    expensive = True

    def features(self) -> BaseEstimator:
        return word_tfidf(ngram_max=3, max_features=60_000, max_df=0.5)

    def resampler(self) -> Any:
        return SMOTE(random_state=self.random_state)

    def estimator(self) -> BaseEstimator:
        from lightgbm import LGBMClassifier

        return VotingClassifier(
            [
                ("lr", LogisticRegression(C=20.0, class_weight="balanced", max_iter=3000)),
                (
                    "lgb",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        colsample_bytree=0.3,
                        random_state=self.random_state,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
                ("rf", RandomForestClassifier(n_estimators=200, random_state=self.random_state, n_jobs=1)),
            ],
            voting="soft",
            weights=[3, 3, 1],
        )


class SbertLogisticRegression(ModelSpec):
    name = "sbert_logreg"
    summary = "Sentence-BERT (MiniLM, chunked mean pooling) + logistic regression"
    uses_embeddings = True

    def features(self) -> BaseEstimator:
        return self.embeddings()

    def estimator(self) -> BaseEstimator:
        return LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000)


class TfidfSbertLogisticRegression(ModelSpec):
    name = "tfidf_sbert_logreg"
    summary = "TF-IDF + Sentence-BERT features concatenated + logistic regression"
    uses_embeddings = True

    def features(self) -> BaseEstimator:
        return FeatureUnion([("word", word_tfidf()), ("sbert", self.embeddings())])

    def estimator(self) -> BaseEstimator:
        return LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000)


class TfidfSbertSvm(TfidfSbertLogisticRegression):
    name = "tfidf_sbert_svm"
    summary = "TF-IDF + Sentence-BERT features concatenated + calibrated linear SVM"

    def estimator(self) -> BaseEstimator:
        return calibrated_svc()
