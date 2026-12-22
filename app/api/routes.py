"""API routes. CPU-bound work runs in the thread pool so the event loop stays responsive."""

from __future__ import annotations

import asyncio
import time
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app import __version__
from app.api.dependencies import get_app_settings, get_service
from app.api.schemas import (
    CategoryScore,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    RankedResume,
    RankRequest,
    RankResponse,
    ReadinessResponse,
    RejectedFile,
)
from app.core.config import Settings
from app.nlp.readers import DocumentReader, DocumentReadError, UnsupportedDocumentError
from app.ranking.index import CandidateDocument
from app.services.screening import CategoryPrediction, RankingOutcome, ScreeningService

router = APIRouter()
Service = Annotated[ScreeningService, Depends(get_service)]
AppSettings = Annotated[Settings, Depends(get_app_settings)]


def _prediction_out(prediction: CategoryPrediction) -> ClassifyResponse:
    return ClassifyResponse(
        label=prediction.label,
        confidence=prediction.confidence,
        top=[CategoryScore(label=label, probability=p) for label, p in prediction.top],
    )


def _ranking_out(outcome: RankingOutcome, started: float, rejected: list[RejectedFile]) -> RankResponse:
    def resume_out(candidate) -> RankedResume:
        prediction = outcome.predictions.get(candidate.resume_id)
        return RankedResume(
            resume_id=candidate.resume_id,
            rank=candidate.rank,
            score=candidate.score,
            components=candidate.components,
            matched_skills=list(candidate.matched_skills),
            missing_skills=list(candidate.missing_skills),
            category=candidate.category,
            predicted_category=prediction.label if prediction else None,
            category_confidence=prediction.confidence if prediction else None,
            snippet=candidate.snippet,
        )

    return RankResponse(
        source=outcome.source,
        n_candidates=outcome.n_candidates,
        offer_category=_prediction_out(outcome.offer_category) if outcome.offer_category else None,
        weights={k: round(v, 3) for k, v in outcome.weights.items()},
        results=list(map(resume_out, outcome.candidates)),
        rejected=rejected,
        warnings=outcome.warnings,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
    )


@router.get("/health", response_model=HealthResponse, tags=["ops"], summary="Liveness probe")
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@router.get("/ready", response_model=ReadinessResponse, tags=["ops"], summary="Readiness: are models loaded?")
async def ready(service: Service) -> ReadinessResponse:
    return ReadinessResponse(
        ready=service.classifier_ready and service.index is not None,
        classifier=service.classifier_ready,
        ranking_index=service.index is not None,
        corpus_size=service.corpus_size,
        warnings=service.warnings,
    )


@router.get("/model", tags=["ops"], summary="Versions, metrics and weights of the served models")
async def model_info(service: Service) -> dict:
    return service.info()


@router.post(
    "/classify", response_model=ClassifyResponse, tags=["screening"], summary="Predict a resume's category"
)
async def classify(payload: ClassifyRequest, service: Service) -> ClassifyResponse:
    prediction = await run_in_threadpool(service.classify, payload.text)
    return _prediction_out(prediction)


@router.post(
    "/rank", response_model=RankResponse, tags=["screening"], summary="Rank resumes against a job offer"
)
async def rank(payload: RankRequest, service: Service) -> RankResponse:
    started = time.perf_counter()
    documents = [CandidateDocument(resume.id, resume.text) for resume in payload.resumes]
    outcome = await run_in_threadpool(service.rank, payload.job_description, documents, payload.top_k)
    return _ranking_out(outcome, started, [])


async def _read_upload(upload: UploadFile, limit: int) -> CandidateDocument | RejectedFile:
    name = upload.filename or "unnamed"
    try:
        reader = DocumentReader.for_filename(name)
        data = await upload.read(limit + 1)
        if len(data) > limit:
            return RejectedFile(filename=name, reason=f"file larger than {limit // (1024 * 1024)} MB")
        text = await asyncio.to_thread(reader.read_bytes, data)
    except (UnsupportedDocumentError, DocumentReadError) as exc:
        return RejectedFile(filename=name, reason=str(exc))
    if len(text) < 20:
        return RejectedFile(filename=name, reason="no extractable text (scanned image?)")
    return CandidateDocument(name, text)


@router.post(
    "/rank/files",
    response_model=RankResponse,
    tags=["screening"],
    summary="Rank uploaded resumes (PDF, DOCX, TXT, HTML)",
)
async def rank_files(
    service: Service,
    settings: AppSettings,
    job_description: Annotated[str, Form(min_length=20, max_length=20_000)],
    files: Annotated[list[UploadFile], File(description="Resume files")],
    top_k: Annotated[int, Form(ge=1, le=100)] = 10,
) -> RankResponse:
    started = time.perf_counter()
    if len(files) > settings.max_resumes_per_request:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "too many files")
    # Files are decoded concurrently: extraction is I/O and C-extension bound.
    results = await asyncio.gather(*(_read_upload(f, settings.max_upload_bytes) for f in files))
    documents = [r for r in results if isinstance(r, CandidateDocument)]
    rejected = [r for r in results if isinstance(r, RejectedFile)]
    names = [d.id for d in documents]
    if len(names) != len(set(names)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "file names must be unique")
    if not documents:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            {"message": "no readable resume", "rejected": [r.model_dump() for r in rejected]},
        )
    outcome = await run_in_threadpool(service.rank, job_description, documents, top_k)
    return _ranking_out(outcome, started, rejected)
