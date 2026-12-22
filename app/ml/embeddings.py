"""Sentence-transformer embeddings for long documents, with a persistent cache.

MiniLM reads at most 256 word pieces while a resume holds well over a
thousand, so each document is split into word chunks, every chunk is encoded,
and the chunk vectors are averaged then L2-normalised.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from app.core.decorators import retry, timed
from app.nlp.cleaning import CleaningPipeline, ContactInfoRemover, UnicodeNormalizer

logger = logging.getLogger(__name__)


class EmbeddingUnavailableError(RuntimeError):
    """sentence-transformers is missing or the model could not be loaded."""


def chunk_words(text: str, size: int, limit: int) -> Iterator[str]:
    words = text.split()
    for start in range(0, max(len(words), 1), size):
        if start // size >= limit:
            return
        yield " ".join(words[start : start + size])


class EmbeddingCache:
    """Thread-safe ``text hash -> vector`` store persisted as one ``.npz`` file per model."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._vectors: dict[str, np.ndarray] = {}
        self._dirty = False
        self._lock = threading.Lock()
        if path is not None and path.is_file():
            with np.load(path) as stored:
                self._vectors = dict(zip(stored["keys"].tolist(), stored["vectors"], strict=True))
            logger.info("embedding cache: %d vectors loaded from %s", len(self._vectors), path)

    def get(self, key: str) -> np.ndarray | None:
        return self._vectors.get(key)

    def put(self, key: str, vector: np.ndarray) -> None:
        with self._lock:
            self._vectors[key] = vector
            self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            keys = np.asarray(list(self._vectors))
            vectors = np.stack(list(self._vectors.values())).astype(np.float32)
            np.savez(self.path, keys=keys, vectors=vectors)
            self._dirty = False

    def __len__(self) -> int:
        return len(self._vectors)


class SentenceEmbedder:
    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path | None = None,
        chunk_size: int = 180,
        max_chunks: int = 12,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self.batch_size = batch_size
        self.cleaner = CleaningPipeline(UnicodeNormalizer(), ContactInfoRemover())
        self._model = None
        self._load_error: str | None = None
        self._cache = EmbeddingCache(self._cache_path())

    def _cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        slug = self.model_name.replace("/", "__")
        return Path(self.cache_dir) / f"embeddings_{slug}_{self.chunk_size}x{self.max_chunks}.npz"

    @retry(times=2, delay=1.0)
    def _load_model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name, device="cpu")

    @property
    def available(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            self._model = self._load_model()
        except Exception as exc:  # ImportError, network errors, corrupted weights...
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("embedding model unavailable: %s", self._load_error)
            return False
        return True

    @property
    def dimension(self) -> int:
        self._require()
        return int(self._model.get_sentence_embedding_dimension())

    def _require(self) -> None:
        if not self.available:
            raise EmbeddingUnavailableError(self._load_error or "embedding model not loaded")

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model_name}\x00{text}".encode()).hexdigest()

    @timed("embeddings.encode")
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        cleaned = [" ".join(self.cleaner(str(text)).split()) for text in texts]
        keys = [self._key(text) for text in cleaned]
        missing = [i for i, key in enumerate(keys) if self._cache.get(key) is None]
        if missing:
            self._require()
            self._encode_missing([cleaned[i] for i in missing], [keys[i] for i in missing])
        if not keys:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([self._cache.get(key) for key in keys])

    def _encode_missing(self, texts: list[str], keys: list[str]) -> None:
        chunks: list[str] = []
        owners: list[int] = []
        for owner, text in enumerate(texts):
            pieces = list(chunk_words(text, self.chunk_size, self.max_chunks)) or [""]
            chunks.extend(pieces)
            owners.extend([owner] * len(pieces))
        log = logger.info if len(texts) > 10 else logger.debug
        log("encoding %d documents (%d chunks) with %s", len(texts), len(chunks), self.model_name)
        vectors = self._model.encode(
            chunks, batch_size=self.batch_size, show_progress_bar=False, normalize_embeddings=True
        )
        owners_array = np.asarray(owners)
        for owner, key in enumerate(keys):
            mean = vectors[owners_array == owner].mean(axis=0)
            norm = np.linalg.norm(mean)
            self._cache.put(key, (mean / norm if norm else mean).astype(np.float32))
        self._cache.save()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_model"] = None  # weights are reloaded lazily, never pickled
        state["_load_error"] = None
        state["_cache"] = None
        state["cache_dir"] = None  # a path of the training machine means nothing where the model is loaded
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._cache = EmbeddingCache(self._cache_path())


@lru_cache(maxsize=4)
def shared_embedder(model_name: str, cache_dir: str | None) -> SentenceEmbedder:
    """One embedder per (model, cache) per process, shared by every pipeline clone."""
    return SentenceEmbedder(model_name, Path(cache_dir) if cache_dir else None)


class EmbeddingTransformer(BaseEstimator, TransformerMixin):
    """scikit-learn adapter producing dense document embeddings."""

    def __init__(self, model_name: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir

    def fit(self, X: Sequence[str], y: object = None) -> EmbeddingTransformer:
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        return shared_embedder(self.model_name, self.cache_dir).encode(list(X))
