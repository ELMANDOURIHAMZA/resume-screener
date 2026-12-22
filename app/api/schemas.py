"""Request and response models of the public API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_RESUME_CHARS = 100_000


class ResumeIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=128, examples=["cand-001"])
    text: str = Field(..., min_length=20, max_length=MAX_RESUME_CHARS)


class RankRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    job_description: str = Field(..., min_length=20, max_length=20_000)
    resumes: list[ResumeIn] = Field(
        default_factory=list,
        max_length=500,
        description="Resumes to rank. Leave empty to search the indexed Kaggle corpus.",
    )
    top_k: int = Field(10, ge=1, le=100)

    @model_validator(mode="after")
    def unique_ids(self) -> RankRequest:
        ids = [resume.id for resume in self.resumes]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate resume ids: {duplicates}")
        return self


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=MAX_RESUME_CHARS)


class CategoryScore(BaseModel):
    label: str
    probability: float = Field(..., ge=0, le=1)


class ClassifyResponse(BaseModel):
    label: str
    confidence: float = Field(..., ge=0, le=1)
    top: list[CategoryScore]


class RankedResume(BaseModel):
    resume_id: str
    rank: int = Field(..., ge=1)
    score: float = Field(..., ge=0, le=1)
    components: dict[str, float] = Field(description="Normalised score of each signal, in [0, 1]")
    matched_skills: list[str]
    missing_skills: list[str]
    category: str | None = Field(None, description="Dataset label (corpus search only)")
    predicted_category: str | None = None
    category_confidence: float | None = None
    snippet: str = ""

    @field_validator("score")
    @classmethod
    def clip(cls, value: float) -> float:
        return round(min(max(value, 0.0), 1.0), 4)


class RejectedFile(BaseModel):
    filename: str
    reason: str


class RankResponse(BaseModel):
    source: Literal["corpus", "request"]
    n_candidates: int
    offer_category: ClassifyResponse | None = None
    weights: dict[str, float]
    results: list[RankedResume]
    rejected: list[RejectedFile] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    elapsed_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


class ReadinessResponse(BaseModel):
    ready: bool
    classifier: bool
    ranking_index: bool
    corpus_size: int
    warnings: list[str]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str | None = None
