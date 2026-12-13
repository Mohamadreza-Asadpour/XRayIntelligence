"""Centralised application configuration.

All runtime configuration flows through :class:`Settings` so that behaviour can be
controlled by environment variables (optionally via a ``.env`` file) without code
changes. Every environment variable is prefixed with ``MEDVISION_``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png")
SUPPORTED_CONTENT_TYPES = ("image/jpeg", "image/jpg", "image/png")

# JPEG (FFD8FF variants) and PNG magic signatures used for content sniffing.
MAGIC_BYTES: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
)


class Settings(BaseSettings):
    """Application settings, overridable via ``MEDVISION_``-prefixed env vars."""

    model_config = SettingsConfigDict(
        env_prefix="MEDVISION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ app
    app_name: str = "MedVision AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # ----------------------------------------------------------------- paths
    project_root: Path = PROJECT_ROOT
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    checkpoints_dir: Path = PROJECT_ROOT / "artifacts" / "checkpoints"
    visualizations_dir: Path = PROJECT_ROOT / "artifacts" / "visualizations"
    uploads_dir: Path = PROJECT_ROOT / "artifacts" / "uploads"
    reports_dir: Path = PROJECT_ROOT / "reports" / "evaluations"
    model_registry_path: Path = PROJECT_ROOT / "configs" / "models" / "registry.json"

    # --------------------------------------------------------------- storage
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'artifacts' / 'medvision.db'}"

    # ------------------------------------------------------------- inference
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    inference_batch_size: int = 8

    # -------------------------------------------------------------- uploads
    upload_max_size_mb: int = 15
    upload_min_image_dim: int = 32
    upload_max_image_dim: int = 8192
    keep_uploaded_images: bool = False

    # ------------------------------------------------------------- retention
    visualization_retention_days: int = 30

    # ------------------------------------------------------------------- web
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:5173",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
        ]
    )
    log_level: str = "INFO"

    # ------------------------------------------------------------ disclaimer
    disclaimer_version: str = "1.0"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        """Allow comma-separated CORS origins via environment variables."""
        if isinstance(value, str) and not value.startswith("["):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        allowed = {"auto", "cpu", "cuda"}
        if value not in allowed:
            raise ValueError(f"device must be one of {sorted(allowed)}, got '{value}'")
        return value

    @property
    def upload_max_size_bytes(self) -> int:
        return self.upload_max_size_mb * 1024 * 1024

    @property
    def resolved_device(self) -> torch.device:
        """Resolve the inference device, honouring availability."""
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but CUDA is not available")
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def ensure_dirs(self) -> None:
        """Create runtime directories if missing (idempotent)."""
        for path in (
            self.artifacts_dir,
            self.checkpoints_dir,
            self.visualizations_dir,
            self.uploads_dir,
            self.reports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return Settings()
