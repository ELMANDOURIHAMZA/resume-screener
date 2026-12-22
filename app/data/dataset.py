"""The Kaggle resume dataset as an immutable, validated sequence of records."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.nlp.readers import html_to_text

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = frozenset({"ID", "Resume_str", "Category"})
MIN_TEXT_CHARS = 100


class DatasetError(ValueError):
    """The dataset file is missing or does not have the expected shape."""


@dataclass(frozen=True, slots=True)
class ResumeRecord:
    id: str
    text: str
    category: str


@dataclass(frozen=True)
class LoadReport:
    """What happened while loading: kept rows and the reason for every dropped row."""

    rows_read: int
    kept: int
    recovered_from_html: int
    dropped_short: int
    dropped_duplicates: int

    def as_dict(self) -> dict[str, int]:
        return {
            "rows_read": self.rows_read,
            "kept": self.kept,
            "recovered_from_html": self.recovered_from_html,
            "dropped_short": self.dropped_short,
            "dropped_duplicates": self.dropped_duplicates,
        }


@dataclass(frozen=True)
class ResumeDataset(Sequence[ResumeRecord]):
    records: tuple[ResumeRecord, ...]
    source: Path | None = None
    sha256: str | None = None
    report: LoadReport | None = field(default=None, compare=False)

    # --- Sequence protocol -------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    @overload
    def __getitem__(self, index: int) -> ResumeRecord: ...
    @overload
    def __getitem__(self, index: slice) -> ResumeDataset: ...

    def __getitem__(self, index: int | slice) -> ResumeRecord | ResumeDataset:
        if isinstance(index, slice):
            return ResumeDataset(self.records[index], self.source, self.sha256)
        return self.records[index]

    def __iter__(self) -> Iterator[ResumeRecord]:
        return iter(self.records)

    # --- Views ----------------------------------------------------------------
    @property
    def ids(self) -> list[str]:
        return [record.id for record in self.records]

    @property
    def texts(self) -> list[str]:
        return [record.text for record in self.records]

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([record.category for record in self.records])

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.labels.tolist()))

    def class_distribution(self) -> dict[str, int]:
        return dict(sorted(Counter(self.labels.tolist()).items(), key=lambda item: (-item[1], item[0])))

    def subset(self, indices: Sequence[int] | np.ndarray) -> ResumeDataset:
        return ResumeDataset(tuple(self.records[i] for i in indices), self.source, self.sha256)

    def split(self, test_size: float, random_state: int) -> tuple[ResumeDataset, ResumeDataset]:
        """Stratified split, so every category keeps its share in both parts."""
        indices = np.arange(len(self))
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, stratify=self.labels, random_state=random_state
        )
        return self.subset(np.sort(train_idx)), self.subset(np.sort(test_idx))

    # --- Construction ---------------------------------------------------------
    @classmethod
    def from_csv(cls, path: str | Path, min_chars: int = MIN_TEXT_CHARS) -> ResumeDataset:
        path = Path(path)
        if not path.is_file():
            raise DatasetError(
                f"dataset not found at {path}. Download Resume.csv from Kaggle "
                "(snehaanbhawal/resume-dataset) and place it there; see docs/DATA.md."
            )
        frame = pd.read_csv(path, dtype={"ID": str})
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing:
            raise DatasetError(f"{path.name} is missing columns: {sorted(missing)}")
        dataset = cls.from_frame(frame, min_chars=min_chars, source=path)
        logger.info("loaded %s: %s", path.name, dataset.report.as_dict() if dataset.report else {})
        return dataset

    @classmethod
    def from_frame(
        cls, frame: pd.DataFrame, min_chars: int = MIN_TEXT_CHARS, source: Path | None = None
    ) -> ResumeDataset:
        frame = frame.dropna(subset=["Category"]).copy()
        frame["Category"] = frame["Category"].astype(str).str.strip().str.upper()
        texts = frame["Resume_str"].fillna("").astype(str).map(lambda t: " ".join(t.split()))

        # Resume_html holds the same resume as markup; use it when the plain text is unusable.
        recovered = 0
        if "Resume_html" in frame.columns:
            weak = texts.str.len() < min_chars
            html_texts = frame.loc[weak, "Resume_html"].fillna("").astype(str).map(html_to_text)
            better = html_texts.str.len() > texts[weak].str.len()
            texts.loc[better[better].index] = html_texts[better]
            recovered = int(better.sum())

        frame["text"] = texts
        too_short = frame["text"].str.len() < min_chars
        kept = frame[~too_short]
        duplicates = kept["text"].duplicated(keep="first")
        kept = kept[~duplicates]

        records = tuple(
            ResumeRecord(id=str(row.ID), text=row.text, category=row.Category)
            for row in kept.itertuples(index=False)
        )
        report = LoadReport(
            rows_read=len(frame),
            kept=len(records),
            recovered_from_html=recovered,
            dropped_short=int(too_short.sum()),
            dropped_duplicates=int(duplicates.sum()),
        )
        sha = file_sha256(source) if source is not None else None
        return cls(records, source, sha, report)


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
