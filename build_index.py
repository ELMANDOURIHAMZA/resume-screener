"""Rebuild the production ranking index without retraining: ``python -m build_index``.

Examples::

    python -m build_index --weights bm25=0.1 tfidf=0.4 skills=0.1 sbert=0.4
    python -m build_index --weights bm25=0.5 tfidf=0.5 --no-embeddings

The category classifier is loaded from the model store only when ``category`` has a weight.
Sentence-BERT vectors come from the on-disk cache when available.
"""

from __future__ import annotations

import argparse
import json

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.data.dataset import ResumeDataset
from app.ml.artifacts import INDEX_NAME, ModelStore
from app.ml.embeddings import shared_embedder
from app.ranking.experiment import build_scorer
from app.ranking.index import CandidateDocument, RankingIndex


def parse_weights(pairs: list[str]) -> dict[str, float]:
    weights = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        weights[name.strip().lower()] = float(value)
    if not weights or sum(weights.values()) <= 0:
        raise SystemExit("give at least one positive weight, e.g. --weights bm25=0.5 tfidf=0.5")
    return weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", nargs="+", required=True, metavar="NAME=W")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    weights = parse_weights(args.weights)
    store = ModelStore(settings.models_dir)

    classifier = store.load(settings.classifier_name) if weights.get("category", 0) > 0 else None
    embedder = None
    if weights.get("sbert", 0) > 0 and not args.no_embeddings:
        embedder = shared_embedder(settings.embedding_model, str(settings.cache_dir))
    scorer = build_scorer(classifier.model if classifier else None, embedder)
    unknown = set(weights) - {name for _, s in scorer.components for name in [s.name]}
    if unknown:
        raise SystemExit(f"unavailable scorers: {sorted(unknown)}")

    dataset = ResumeDataset.from_csv(settings.dataset_path)
    scorer = scorer.with_weights(weights).fit(dataset.texts)
    index = RankingIndex(scorer).build([CandidateDocument(r.id, r.text, r.category) for r in dataset])
    artifact = store.save(
        INDEX_NAME,
        index,
        {
            "system": "build_index",
            "weights": scorer.weights,
            "components": list(scorer.weights),
            "classifier_version": classifier.version if classifier else None,
            "corpus_size": index.size,
            "embedding_model": settings.embedding_model if "sbert" in scorer.weights else None,
        },
    )
    settings.ranking_config_path.write_text(
        json.dumps(artifact.metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    print(f"saved {INDEX_NAME} {artifact.version} with weights {scorer.weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
