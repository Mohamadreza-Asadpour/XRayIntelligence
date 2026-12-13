"""System and health schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    app: str
    version: str
    environment: str
    checks: dict[str, str]


class SystemInfoResponse(BaseModel):
    app: str
    version: str
    environment: str
    python_version: str
    torch_version: str
    device: dict = Field(default_factory=dict)
    capabilities: dict = Field(default_factory=dict)
    limits: dict = Field(default_factory=dict)
    database: dict = Field(default_factory=dict)
    registry: dict = Field(default_factory=dict)
    supported_formats: list[str] = Field(default_factory=list)
    disclaimer: str


class MetricsSummaryResponse(BaseModel):
    reports: list[dict]
    total_reports: int
    any_reports: bool
    message: str
    disclaimer: str
