"""Data access layer for analysis history."""

from __future__ import annotations

import builtins
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.database.models import AnalysisRecord


class AnalysisRepository:
    """CRUD + analytics queries over :class:`AnalysisRecord`."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------- write
    def create(self, record: AnalysisRecord) -> AnalysisRecord:
        self.session.add(record)
        self.session.flush()
        return record

    def delete(self, analysis_id: str) -> bool:
        record = self.get(analysis_id)
        if record is None:
            return False
        self.session.delete(record)
        self.session.flush()  # make deletion immediately observable
        return True

    def purge_older_than(self, days: int) -> int:
        """Retention policy: delete records older than ``days``; return count."""
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
        result = self.session.execute(
            delete(AnalysisRecord).where(AnalysisRecord.created_at < cutoff)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    # -------------------------------------------------------------------- read
    def get(self, analysis_id: str) -> AnalysisRecord | None:
        return self.session.get(AnalysisRecord, analysis_id)

    def list(  # noqa: A003 - repository API name
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model_id: str | None = None,
        status: str | None = None,
    ) -> tuple[builtins.list[AnalysisRecord], int]:
        query = select(AnalysisRecord)
        count_query = select(func.count(AnalysisRecord.id))
        if model_id:
            query = query.where(AnalysisRecord.model_id == model_id)
            count_query = count_query.where(AnalysisRecord.model_id == model_id)
        if status:
            query = query.where(AnalysisRecord.status == status)
            count_query = count_query.where(AnalysisRecord.status == status)
        total = int(self.session.execute(count_query).scalar() or 0)
        rows = self.session.execute(
            query.order_by(AnalysisRecord.created_at.desc()).limit(limit).offset(offset)
        ).scalars().all()
        return builtins.list(rows), total

    def recent(self, limit: int = 8) -> builtins.list[AnalysisRecord]:
        return builtins.list(
            self.session.execute(
                select(AnalysisRecord)
                .order_by(AnalysisRecord.created_at.desc())
                .limit(limit)
            ).scalars().all()
        )

    # ---------------------------------------------------------------- analytics
    def stats(self) -> dict:
        total = int(self.session.execute(select(func.count(AnalysisRecord.id))).scalar() or 0)
        completed = int(
            self.session.execute(
                select(func.count(AnalysisRecord.id)).where(AnalysisRecord.status == "completed")
            ).scalar() or 0
        )
        avg_duration = self.session.execute(
            select(func.avg(AnalysisRecord.duration_ms)).where(AnalysisRecord.status == "completed")
        ).scalar()
        per_model_rows = self.session.execute(
            select(
                AnalysisRecord.model_id,
                func.count(AnalysisRecord.id),
            ).group_by(AnalysisRecord.model_id)
        ).all()
        last_24h = int(
            self.session.execute(
                select(func.count(AnalysisRecord.id)).where(
                    AnalysisRecord.created_at
                    >= datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=24)
                )
            ).scalar() or 0
        )
        return {
            "total_analyses": total,
            "completed_analyses": completed,
            "failed_analyses": total - completed,
            "last_24h": last_24h,
            "avg_duration_ms": float(avg_duration) if avg_duration is not None else None,
            "per_model_counts": {
                str(model_id): int(count) for model_id, count in per_model_rows
            },
        }
