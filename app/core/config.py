"""Application settings, read from environment variables prefixed with ``RS_``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Single source of truth for paths and tunables.

    Every field can be overridden with an environment variable, for example
    ``RS_USE_EMBEDDINGS=false`` or ``RS_MODELS_DIR=/srv/models``.
    """

    model_config = SettingsConfigDict(env_prefix="RS_", env_file=".env", extra="ignore")

    # Data
    dataset_path: Path = DATA_DIR / "Resume.csv"
    pdf_dir: Path = DATA_DIR / "pdf"
    job_offers_path: Path = DATA_DIR / "job_offers.json"
    qrels_path: Path = DATA_DIR / "judgments" / "qrels.csv"
    cache_dir: Path = DATA_DIR / "cache"

    # Artifacts and reports
    models_dir: Path = DATA_DIR / "models"
    docs_dir: Path = PROJECT_ROOT / "docs"
    classifier_name: str = "category_classifier"

    # Experiment
    random_state: int = 42
    test_size: float = Field(0.2, gt=0.0, lt=0.5)
    cv_folds: int = Field(5, ge=2, le=10)
    n_jobs: int = -1

    # NLP / ranking
    use_embeddings: bool = True
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # API
    default_top_k: int = Field(10, ge=1, le=100)
    max_resumes_per_request: int = Field(500, ge=1)
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: str = "*"
    log_level: str = "INFO"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def classifier_meta_path(self) -> Path:
        return self.models_dir / "classifier_meta.json"

    @property
    def ranking_config_path(self) -> Path:
        return self.models_dir / "ranking_config.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
