"""FastAPI application factory for MedVision AI.

Run: uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app import APP_NAME, APP_VERSION, DISCLAIMER
from app.api.middleware import RequestContextMiddleware, SecurityHeadersMiddleware
from app.api.routes import analysis, evaluation, health, models, system
from app.core.config import Settings, get_settings
from app.core.exceptions import MedVisionError
from app.core.logging import configure_logging, get_logger
from app.models.registry import ModelRegistry
from app.services.analysis_service import AnalysisService
from app.services.history_service import HistoryService
from app.services.model_service import ModelService

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_logs=settings.environment == "production")
    settings.ensure_dirs()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        history: HistoryService = app.state.history_service
        history.init_schema()
        logger.info(
            "%s v%s started | device=%s | models registered=%d",
            APP_NAME,
            APP_VERSION,
            settings.resolved_device,
            len(app.state.model_service.list_summaries()),
        )
        yield
        logger.info("%s shutting down", APP_NAME)

    app = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description=(
            "Intelligent Medical Imaging Analysis & Explainable AI platform. "
            "\n\n**RESEARCH USE ONLY** - not a medical device; outputs are not "
            "diagnoses and must never inform clinical decisions.\n\n"
            "If no model weights are installed, analysis endpoints return 409 "
            "`model_not_available` until valid checkpoints are provided."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ------------------------------------------------------------ components
    app.state.settings = settings
    app.state.registry = ModelRegistry(
        registry_path=settings.model_registry_path,
        checkpoints_base=settings.checkpoints_dir,
    )
    app.state.model_service = ModelService(app.state.registry, settings)
    app.state.history_service = HistoryService(settings)
    app.state.history_service.init_schema()  # idempotent (create_all)
    app.state.analysis_service = AnalysisService(
        app.state.model_service, settings, app.state.history_service
    )

    # ------------------------------------------------------------- middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    # --------------------------------------------------------------- handlers
    @app.exception_handler(MedVisionError)
    async def medvision_error_handler(request: Request, exc: MedVisionError):
        payload = exc.to_payload()
        payload["request_id"] = getattr(request.state, "request_id", "-")
        payload["disclaimer"] = DISCLAIMER
        return JSONResponse(status_code=exc.status_code, content={"error": payload})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred. Check server logs.",
                    "request_id": getattr(request.state, "request_id", "-"),
                }
            },
        )

    # ----------------------------------------------------------------- routes
    app.include_router(health.router)
    app.include_router(models.router, prefix=settings.api_v1_prefix)
    app.include_router(analysis.router, prefix=settings.api_v1_prefix)
    app.include_router(evaluation.router, prefix=settings.api_v1_prefix)
    app.include_router(system.router, prefix=settings.api_v1_prefix)

    # -------------------------------------------- optional static frontend UI
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if (frontend_dist / "index.html").is_file():
        app.mount(
            "/",
            StaticFiles(directory=str(frontend_dist), html=True),
            name="frontend",
        )
        logger.info("Serving built frontend from %s", frontend_dist)

    return app


app = create_app()
