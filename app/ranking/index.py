"""A searchable, pre-encoded collection of resumes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np

from app.core.decorators import require_fitted, timed
from app.nlp.skills import SkillExtractor
from app.ranking.scorers import WeightedScorer


@dataclass(frozen=True, slots=True)
class CandidateDocument:
    id: str
    text: str
    category: str | None = None


@dataclass(frozen=True)
class RankedCandidate:
    resume_id: str
    rank: int
    score: float
    components: dict[str, float]
    matched_skills: tuple[str, ...]
    missing_skills: tuple[str, ...]
    category: str | None = None
    snippet: str = field(default="", repr=False)


class RankingIndex:
    def __init__(self, scorer: WeightedScorer, skills: SkillExtractor | None = None) -> None:
        self.scorer = scorer
        self.skills = skills or SkillExtractor()
        self.documents: tuple[CandidateDocument, ...] = ()
        self._encoded: dict[str, Any] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._encoded is not None

    @property
    def size(self) -> int:
        return len(self.documents)

    @timed("ranking.build_index")
    def build(self, documents: Sequence[CandidateDocument]) -> Self:
        self.documents = tuple(documents)
        self._encoded = self.scorer.encode([doc.text for doc in self.documents])
        return self

    @require_fitted
    def search(self, query: str, top_k: int = 10) -> list[RankedCandidate]:
        return self._rank(query, self.documents, self._encoded, top_k)

    def rank(
        self, query: str, documents: Sequence[CandidateDocument], top_k: int = 10
    ) -> list[RankedCandidate]:
        """Rank documents supplied with the request (not part of the indexed corpus)."""
        if not documents:
            return []
        encoded = self.scorer.encode([doc.text for doc in documents])
        return self._rank(query, tuple(documents), encoded, top_k)

    def _rank(
        self,
        query: str,
        documents: Sequence[CandidateDocument],
        encoded: dict[str, Any],
        top_k: int,
    ) -> list[RankedCandidate]:
        if not documents:
            return []
        components = self.scorer.component_scores(query, encoded)
        final = self.scorer.combine(components)
        order = np.argsort(-final, kind="stable")[:top_k]
        required = self.skills.extract(query)
        results = []
        for rank, index in enumerate(order, start=1):
            document = documents[index]
            match = self.skills.compare(required, self.skills.extract(document.text))
            results.append(
                RankedCandidate(
                    resume_id=document.id,
                    rank=rank,
                    score=round(float(final[index]), 4),
                    components={name: round(float(values[index]), 4) for name, values in components.items()},
                    matched_skills=match.matched,
                    missing_skills=match.missing,
                    category=document.category,
                    snippet=" ".join(document.text.split()[:60]),
                )
            )
        return results
