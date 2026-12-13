"""Health and liveness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app import APP_VERSION
from app.schemas.system import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Liveness/readiness probe (unauthenticated, no sensitive data)."""
    settings = request.app.state.settings
    checks: dict[str, str] = {}

    db_ok = request.app.state.history_service.healthcheck()
    checks["database"] = "ok" if db_ok else "fail"

    registry: int = len(request.app.state.model_service.list_summaries())
    available = sum(
        1 for m in request.app.state.model_service.list_summaries() if m.available
    )
    checks["model_registry"] = f"{registry} registered, {available} available"
    checks["device"] = str(settings.resolved_device)

    status = "ok" if db_ok else "degraded"
    return HealthResponse(
        status=status,
        app=settings.app_name,
        version=APP_VERSION,
        environment=settings.environment,
        checks=checks,
    )
