"""ORM models: analysis history metadata (never images).

Privacy: the database stores analysis *metadata* and prediction summaries only.
Original images are not persisted by default (see settings.keep_uploaded_images)
and derived visualizations are subject to the retention policy.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)  # store naive UTC


class Base(DeclarativeBase):
    pass


class AnalysisRecord(Base):
    """One completed (or failed) analysis request."""

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    status: Mapped[str] = mapped_column(String(20), default="completed", index=True)
    request_id: Mapped[str] = mapped_column(String(64), default="", index=True)

    # Model provenance
    model_id: Mapped[str] = mapped_column(String(120), index=True)
    model_version: Mapped[str] = mapped_column(String(40), default="")
    model_architecture: Mapped[str] = mapped_column(String(60), default="")
    task_type: Mapped[str] = mapped_column(String(20), default="")
    labels: Mapped[list] = mapped_column(JSON, default=list)

    # Input summary (metadata only, no pixels)
    filename: Mapped[str] = mapped_column(String(255), default="")
    file_hash: Mapped[str] = mapped_column(String(64), default="")
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    image_width: Mapped[int] = mapped_column(Integer, default=0)
    image_height: Mapped[int] = mapped_column(Integer, default=0)
    image_format: Mapped[str] = mapped_column(String(10), default="")

    # Outcome
    top_label: Mapped[str | None] = mapped_column(String(120), nullable=True)
    top_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_level: Mapped[str | None] = mapped_column(String(12), nullable=True)
    probabilities: Mapped[dict | list | None] = mapped_column(JSON, nullable=True)
    thresholds_used: Mapped[dict | list | None] = mapped_column(JSON, nullable=True)
    gradcam_available: Mapped[bool] = mapped_column(Boolean, default=False)
    visualization_paths: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # Operational metadata
    device: Mapped[str] = mapped_column(String(10), default="cpu")
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    disclaimer_version: Mapped[str] = mapped_column(String(10), default="1.0")

    def to_summary(self) -> dict:
        return {
            "analysis_id": self.id,
            "created_at": self.created_at.isoformat(timespec="seconds") + "Z",
            "status": self.status,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_architecture": self.model_architecture,
            "filename": self.filename,
            "top_label": self.top_label,
            "top_probability": self.top_probability,
            "confidence_level": self.confidence_level,
            "duration_ms": self.duration_ms,
        }
