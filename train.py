"""Train, evaluate and publish the models: ``python -m train``.

Examples::

    python -m train                       # every candidate, ranking evaluation, save + report
    python -m train --fast                # three cheap candidates, useful for a quick check
    python -m train --models logreg_baseline linear_svm --no-ranking
    python -m train --list                # show the candidate models
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.data.dataset import DatasetError
from app.ml.classifiers import ModelSpec
from app.ml.training import FAST_SPECS, TrainingPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, help="path to Resume.csv (default: data/Resume.csv)")
    parser.add_argument("--models", nargs="+", metavar="NAME", help="candidate models to compare")
    parser.add_argument("--fast", action="store_true", help=f"only {', '.join(FAST_SPECS)}")
    parser.add_argument("--no-embeddings", action="store_true", help="skip Sentence-BERT everywhere")
    parser.add_argument("--no-ranking", action="store_true", help="skip the ranking evaluation and index")
    parser.add_argument("--no-save", action="store_true", help="evaluate only, write no artifact")
    parser.add_argument("--list", action="store_true", help="list candidate models and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in ModelSpec.names():
            spec = ModelSpec.registry.get(name)
            print(f"{name:20s} {spec.summary}")
        return 0

    overrides = {}
    if args.csv:
        overrides["dataset_path"] = args.csv
    if args.no_embeddings:
        overrides["use_embeddings"] = False
    settings = get_settings().model_copy(update=overrides)
    configure_logging(settings.log_level)
    warnings.filterwarnings("ignore", category=FutureWarning)

    specs = list(FAST_SPECS) if args.fast else args.models
    try:
        summary = TrainingPipeline(
            settings, specs=specs, run_ranking=not args.no_ranking, save=not args.no_save
        ).run()
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    best = summary.holdout[summary.best]
    print(f"\nBest model: {summary.best}")
    print(f"  test accuracy : {best.accuracy:.4f}")
    print(f"  test F1 macro : {best.f1_macro:.4f}")
    if summary.ranking:
        hybrid = summary.ranking.system("hybrid tuned")
        bm25 = summary.ranking.system("bm25")
        print(f"  ranking nDCG@10: hybrid {hybrid.mean('ndcg@10'):.4f} vs BM25 {bm25.mean('ndcg@10'):.4f}")
    if summary.report_path:
        print(f"Report: {summary.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
