"""Reference job offers and relevance judgments used to evaluate ranking.

Two sources of judgments are combined:

* **category-level judgments** stored with each offer (``relevance`` maps a
  Kaggle category to a grade: 2 = target domain, 1 = adjacent domain);
* optional **resume-level judgments** in ``data/judgments/qrels.csv``
  (``offer_id,resume_id,relevance``), for example written by recruiters.
  When a pair is judged there, it overrides the category-level grade.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from app.data.dataset import ResumeRecord


@dataclass(frozen=True, slots=True)
class JobOffer:
    id: str
    title: str
    description: str
    relevance: Mapping[str, int] = field(default_factory=dict)

    @property
    def target_category(self) -> str:
        return max(self.relevance.items(), key=lambda item: item[1])[0]

    @property
    def text(self) -> str:
        return f"{self.title}. {self.description}"


def load_job_offers(path: str | Path) -> list[JobOffer]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    offers = [
        JobOffer(
            id=item["id"],
            title=item["title"],
            description=item["description"],
            relevance={k.upper(): int(v) for k, v in item.get("relevance", {}).items()},
        )
        for item in raw
    ]
    ids = [offer.id for offer in offers]
    if len(ids) != len(set(ids)):
        raise ValueError("job offer ids must be unique")
    return offers


class RelevanceJudgments:
    """Graded relevance of (offer, resume) pairs."""

    def __init__(self, overrides: Mapping[tuple[str, str], int] | None = None) -> None:
        self.overrides = dict(overrides or {})

    @classmethod
    def from_csv(cls, path: str | Path | None) -> RelevanceJudgments:
        if path is None or not Path(path).is_file():
            return cls()
        with Path(path).open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            return cls({(row["offer_id"], row["resume_id"]): int(row["relevance"]) for row in rows})

    @property
    def has_resume_level(self) -> bool:
        return bool(self.overrides)

    def grade(self, offer: JobOffer, resume: ResumeRecord) -> int:
        override = self.overrides.get((offer.id, resume.id))
        if override is not None:
            return override
        return offer.relevance.get(resume.category, 0)

    def grades(self, offer: JobOffer, resumes: Iterable[ResumeRecord]) -> dict[str, int]:
        return {resume.id: self.grade(offer, resume) for resume in resumes}
