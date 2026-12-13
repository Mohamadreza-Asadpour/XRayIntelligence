"""FastAPI dependency providers - components live on app.state."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings
from app.models.registry import ModelRegistry
from app.services.analysis_service import AnalysisService
from app.services.history_service import HistoryService
from app.services.model_service import ModelService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_history_service(request: Request) -> HistoryService:
    return request.app.state.history_service


def get_analysis_service(request: Request) -> AnalysisService:
    return request.app.state.analysis_service
