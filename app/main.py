"""FastAPI application factory: ``uvicorn app.main:app``."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from app import __version__
from app.api.routes import router
from app.core.config import PROJECT_ROOT, Settings, get_settings
from app.core.decorators import NotFittedError
from app.core.logging import configure_logging
from app.services.screening import ModelNotReadyError, ScreeningService

logger = logging.getLogger(__name__)
FRONTEND_DIR = PROJECT_ROOT / "frontend"

REQUESTS = Counter(
    "resume_screener_http_requests_total", "HTTP requests", labelnames=("method", "route", "status")
)


def create_app(settings: Settings | None = None, service: ScreeningService | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            app.state.service = await run_in_threadpool(ScreeningService.load, settings)
        for warning in app.state.service.warnings:
            logger.warning(warning)
        yield

    app = FastAPI(
        title="Resume Screening Assistant",
        version=__version__,
        description=(
            "Classe des CV par rapport à une offre d'emploi : BM25, TF-IDF, Sentence-BERT, compétences et "
            "catégorie prédite, combinés avec des poids appris. Le score assiste une revue humaine."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        route = request.scope.get("route")
        REQUESTS.labels(request.method, getattr(route, "path", "other"), response.status_code).inc()
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.1f}"
        return response

    def error(request: Request, status_code: int, kind: str, detail: str) -> JSONResponse:
        return JSONResponse(
            status_code=status_code,
            content={
                "error": kind,
                "detail": detail,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(ModelNotReadyError)
    async def not_ready(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return error(request, 503, "model_not_ready", str(exc))

    @app.exception_handler(NotFittedError)
    async def not_fitted(request: Request, exc: NotFittedError) -> JSONResponse:
        return error(request, 503, "model_not_ready", str(exc))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s", request.url.path)
        return error(request, 500, "internal_error", "unexpected server error; see server logs")

    app.include_router(router, prefix="/api/v1")

    @app.get("/metrics", include_in_schema=False)
    @app.get("/metrics/", include_in_schema=False)
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    if Path(FRONTEND_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
