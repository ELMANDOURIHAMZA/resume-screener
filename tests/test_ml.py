import json

import numpy as np
import pytest

from app.data.dataset import ResumeDataset
from app.ml.artifacts import ArtifactIntegrityError, ArtifactNotFoundError, ModelStore
from app.ml.classifiers import ModelSpec
from app.ml.embeddings import EmbeddingCache, SentenceEmbedder, chunk_words
from app.ml.evaluation import ClassificationEvaluator, mcnemar_p_value
from app.ml.reporting import MarkdownDocument


@pytest.fixture(scope="module")
def data(workspace):
    return ResumeDataset.from_csv(workspace / "Resume.csv")


def test_registry_lists_candidates():
    names = ModelSpec.names()
    assert {"logreg_baseline", "logreg_balanced", "smote_logreg", "linear_svm", "legacy_ensemble"} <= set(
        names
    )
    assert "sbert_logreg" not in ModelSpec.names(include_embeddings=False)
    assert "legacy_ensemble" not in ModelSpec.names(include_expensive=False)
    assert "logreg_baseline" in repr(ModelSpec.create("logreg_baseline"))


@pytest.mark.parametrize(
    "name", ["logreg_baseline", "smote_logreg", "linear_svm", "complement_nb", "soft_voting"]
)
def test_specs_fit_and_predict_probabilities(name, data):
    model = ModelSpec.create(name).build().fit(data.texts, data.labels)
    probabilities = model.predict_proba(data.texts[:3])
    assert probabilities.shape == (3, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (model.predict(data.texts) == data.labels).mean() > 0.9


def test_cross_validation_and_holdout(data):
    evaluator = ClassificationEvaluator(folds=3, n_jobs=1)
    train, test = data.split(0.2, 42)
    cv = evaluator.cross_validate(ModelSpec.create("logreg_balanced"), train)
    assert cv.mean("f1_macro") > 0.9 and len(cv.scores["accuracy"]) == 3
    assert cv.as_dict()["name"] == "logreg_balanced"
    model, holdout = evaluator.holdout(ModelSpec.create("logreg_balanced"), train, test)
    assert holdout.accuracy > 0.9
    assert holdout.confusion.shape == (4, 4)
    assert len(holdout.per_class()) == 4
    assert holdout.summary()["n_test"] == 20
    _, again = evaluator.holdout(model, train, test)
    assert again.accuracy == holdout.accuracy


def test_mcnemar():
    y = np.array(list("aaaaabbbbb"))
    assert mcnemar_p_value(y, y, y) == (0, 0, 1.0)
    only_a, only_b, p = mcnemar_p_value(y, y, np.array(list("bbbbbaaaaa")))
    assert (only_a, only_b) == (10, 0) and p < 0.01


def test_model_store_versions_and_integrity(tmp_path):
    store = ModelStore(tmp_path)
    with pytest.raises(ArtifactNotFoundError):
        store.load("clf")
    first = store.save("clf", {"w": 1}, {"note": "a"})
    second = store.save("clf", {"w": 2}, {"note": "b"})
    assert store.versions("clf") == sorted([first.version, second.version])
    assert store.latest_version("clf") == second.version
    loaded = store.load("clf")
    assert loaded.model == {"w": 2} and loaded.metadata["note"] == "b"
    assert store.load("clf", first.version).model == {"w": 1}
    (second.path / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError):
        store.load("clf")


def test_embedding_helpers_without_a_model(tmp_path):
    assert list(chunk_words("a b c d e", size=2, limit=2)) == ["a b", "c d"]
    cache = EmbeddingCache(tmp_path / "c.npz")
    cache.put("k", np.ones(3, dtype=np.float32))
    cache.save()
    assert len(EmbeddingCache(tmp_path / "c.npz")) == 1

    embedder = SentenceEmbedder("does/not-exist-model", cache_dir=tmp_path)
    embedder._load_model = lambda: (_ for _ in ()).throw(OSError("offline"))  # simulate no network
    assert embedder.available is False
    state = embedder.__getstate__()
    assert state["_model"] is None and state["_cache"] is None


def test_markdown_document():
    text = (
        MarkdownDocument()
        .heading("Title", 1)
        .paragraph("hello")
        .bullets(["a", "b"])
        .table(["name", "value"], [["x", 0.5]])
        .image("fig", "f.png")
        .render()
    )
    assert "# Title" in text and "| x | 0.5000 |" in text and "- a" in text and "![fig](f.png)" in text


def test_training_pipeline_end_to_end(trained, settings):
    assert trained.best in {"logreg_baseline", "logreg_balanced", "complement_nb"}
    assert trained.holdout[trained.best].accuracy > 0.9
    assert trained.ranking is not None
    hybrid = trained.ranking.system("hybrid tuned")
    assert hybrid.mean("ndcg@10") >= trained.ranking.system("bm25").mean("ndcg@10") - 1e-9
    assert sum(trained.ranking.tuned_weights.values()) == pytest.approx(1.0)

    report = (settings.docs_dir / "results.md").read_text(encoding="utf-8")
    assert "Validation croisée" in report and "Classement des CV" in report and trained.best in report
    assert (settings.docs_dir / "figures" / "confusion_matrix.png").is_file()

    meta = json.loads(settings.classifier_meta_path.read_text(encoding="utf-8"))
    assert meta["model"] == trained.best and meta["holdout"]["accuracy"] > 0.9
    assert meta["artifact_sha256"] and meta["dataset"]["kept"] == 100
    ranking = json.loads(settings.ranking_config_path.read_text(encoding="utf-8"))
    assert sum(ranking["weights"].values()) == pytest.approx(1.0)
