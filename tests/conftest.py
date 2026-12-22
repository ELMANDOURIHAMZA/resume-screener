"""Shared fixtures. Everything runs on a small synthetic corpus: no Kaggle file, no model download."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("RS_USE_EMBEDDINGS", "false")

from app.core.config import Settings

VOCABULARY = {
    "INFORMATION-TECHNOLOGY": "python java sql linux docker kubernetes aws git microservices django api "
    "networking troubleshooting servers developer software agile",
    "FINANCE": "accounting budgeting forecasting financial analysis reporting excel audit gaap ledger "
    "reconciliation cash flow investment tax variance",
    "CHEF": "culinary menu development kitchen management food safety catering banquet baking sanitation "
    "food cost restaurant cooking servsafe",
    "TEACHER": "lesson planning classroom management curriculum development students teaching tutoring "
    "special education assessment school esl parents",
}
COMMON = [
    "experience",
    "team",
    "responsible",
    "managed",
    "company",
    "work",
    "years",
    "skills",
    "professional",
    "summary",
]


def make_resume(category: str, rng: random.Random, n_words: int = 70) -> str:
    own = VOCABULARY[category].split()
    words = [rng.choice(own) if rng.random() < 0.6 else rng.choice(COMMON) for _ in range(n_words)]
    return f"{category.title()} professional. " + " ".join(words)


def synthetic_frame(per_class: int = 25, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for category in VOCABULARY:
        for i in range(per_class):
            rows.append(
                {
                    "ID": f"{category[:3]}{i:03d}",
                    "Resume_str": make_resume(category, rng),
                    "Resume_html": "<div></div>",
                    "Category": category,
                }
            )
    return pd.DataFrame(rows)


OFFERS = [
    {
        "id": "T1",
        "title": "Python Developer",
        "relevance": {"INFORMATION-TECHNOLOGY": 2},
        "description": "Backend developer with python, sql, docker, kubernetes and aws experience on linux.",
    },
    {
        "id": "T2",
        "title": "Financial Analyst",
        "relevance": {"FINANCE": 2},
        "description": "Budgeting, forecasting, financial analysis and reporting with excel and gaap knowledge.",
    },
    {
        "id": "T3",
        "title": "Executive Chef",
        "relevance": {"CHEF": 2},
        "description": "Menu development, kitchen management, food safety and catering for our restaurant.",
    },
    {
        "id": "T4",
        "title": "Teacher",
        "relevance": {"TEACHER": 2},
        "description": "Lesson planning, classroom management and curriculum development for school students.",
    },
]


@pytest.fixture(scope="session")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("workspace")
    synthetic_frame().to_csv(root / "Resume.csv", index=False)
    (root / "job_offers.json").write_text(json.dumps(OFFERS), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def settings(workspace: Path) -> Settings:
    return Settings(
        dataset_path=workspace / "Resume.csv",
        pdf_dir=workspace / "pdf",
        job_offers_path=workspace / "job_offers.json",
        qrels_path=workspace / "qrels.csv",
        cache_dir=workspace / "cache",
        models_dir=workspace / "models",
        docs_dir=workspace / "docs",
        use_embeddings=False,
        cv_folds=3,
        n_jobs=1,
    )


@pytest.fixture(scope="session")
def trained(settings: Settings):
    """Run the real training pipeline once on the synthetic corpus."""
    from app.ml.training import TrainingPipeline

    return TrainingPipeline(settings, specs=["logreg_baseline", "logreg_balanced", "complement_nb"]).run()
