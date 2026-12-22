"""Versioned model store: every training run writes a new immutable version.

Layout::

    data/models/<name>/<version>/model.joblib
    data/models/<name>/<version>/metadata.json   (metrics, params, data and artifact hashes)
    data/models/<name>/LATEST                     (the version served by default)
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import sklearn

from app.data.dataset import file_sha256

logger = logging.getLogger(__name__)

INDEX_NAME = "ranking_index"


class ArtifactNotFoundError(FileNotFoundError):
    pass


class ArtifactIntegrityError(RuntimeError):
    """The model file does not match the hash recorded when it was saved."""


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    version: str
    path: Path
    metadata: dict[str, Any]
    model: Any


def git_commit(cwd: Path | None = None) -> str | None:
    try:
        output = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return output.stdout.strip() or None


def environment_info() -> dict[str, str]:
    return {"python": platform.python_version(), "scikit_learn": sklearn.__version__}


class ModelStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, name: str) -> Path:
        return self.root / name

    def save(self, name: str, model: Any, metadata: dict[str, Any]) -> ModelArtifact:
        version = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
        target = self._dir(name) / version
        target.mkdir(parents=True, exist_ok=False)
        model_path = target / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        full_metadata = {
            "name": name,
            "version": version,
            "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "artifact_sha256": file_sha256(model_path),
            "git_commit": git_commit(self.root),
            "environment": environment_info(),
            **metadata,
        }
        (target / "metadata.json").write_text(
            json.dumps(full_metadata, indent=2, default=str), encoding="utf-8"
        )
        (self._dir(name) / "LATEST").write_text(version, encoding="utf-8")
        logger.info("saved %s version %s (%s)", name, version, model_path)
        return ModelArtifact(name, version, target, full_metadata, model)

    def versions(self, name: str) -> list[str]:
        directory = self._dir(name)
        if not directory.is_dir():
            return []
        return sorted(p.name for p in directory.iterdir() if (p / "model.joblib").is_file())

    def latest_version(self, name: str) -> str | None:
        pointer = self._dir(name) / "LATEST"
        if pointer.is_file():
            return pointer.read_text(encoding="utf-8").strip()
        versions = self.versions(name)
        return versions[-1] if versions else None

    def read_metadata(self, name: str, version: str | None = None) -> dict[str, Any]:
        version = version or self.latest_version(name)
        if version is None:
            raise ArtifactNotFoundError(f"no saved version of '{name}' in {self.root}")
        path = self._dir(name) / version / "metadata.json"
        if not path.is_file():
            raise ArtifactNotFoundError(f"metadata missing for {name}/{version}")
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self, name: str, version: str | None = None) -> ModelArtifact:
        metadata = self.read_metadata(name, version)
        target = self._dir(name) / metadata["version"]
        model_path = target / "model.joblib"
        if file_sha256(model_path) != metadata["artifact_sha256"]:
            raise ArtifactIntegrityError(f"{model_path} does not match its recorded sha256")
        return ModelArtifact(name, metadata["version"], target, metadata, joblib.load(model_path))
