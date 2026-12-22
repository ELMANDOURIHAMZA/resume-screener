"""Evaluate ranking alone, without retraining the production models: ``python -m evaluate_ranking``.

Uses the classifier type recorded in ``data/models/classifier_meta.json`` (or
``--model``), the same train/test split as ``python -m train``, and prints the
metrics of every scorer and blend against the BM25 reference.
"""

from __future__ import annotations

import argparse
import json
import warnings

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.data.dataset import ResumeDataset
from app.data.job_offers import RelevanceJudgments, load_job_offers
from app.ml.classifiers import ModelSpec
from app.ml.embeddings import shared_embedder
from app.ranking.experiment import RankingExperiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="classifier spec used by the category scorer")
    parser.add_argument("--no-embeddings", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level)
    warnings.filterwarnings("ignore", category=FutureWarning)

    model = args.model
    if model is None and settings.classifier_meta_path.is_file():
        model = json.loads(settings.classifier_meta_path.read_text(encoding="utf-8")).get("model")
    model = model or "linear_svm"

    embedder = None
    if settings.use_embeddings and not args.no_embeddings:
        embedder = shared_embedder(settings.embedding_model, str(settings.cache_dir))
        embedder = embedder if embedder.available else None

    dataset = ResumeDataset.from_csv(settings.dataset_path)
    train, test = dataset.split(settings.test_size, settings.random_state)
    spec = ModelSpec.create(
        model,
        random_state=settings.random_state,
        embedding_model=settings.embedding_model,
        cache_dir=settings.cache_dir,
    )
    result = RankingExperiment(
        load_job_offers(settings.job_offers_path),
        spec,
        embedder,
        RelevanceJudgments.from_csv(settings.qrels_path),
        settings.random_state,
    ).run(train, test)

    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
        return 0
    print(f"\n{result.n_offers} offers, {result.corpus_size} held-out resumes, category model: {model}")
    print(f"{'system':28s}" + "".join(f"{m:>9s}" for m in ("p@5", "p@10", "ndcg@10", "map", "mrr")))
    for system in result.systems:
        print(
            f"{system.name:28s}"
            + "".join(f"{system.mean(m):9.4f}" for m in ("p@5", "p@10", "ndcg@10", "map", "mrr"))
        )
    print(f"tuned weights: {result.tuned_weights}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
