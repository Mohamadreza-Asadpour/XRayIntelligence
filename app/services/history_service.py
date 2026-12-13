"""History service: API-facing access to persisted analysis metadata."""

from __future__ import annotations

from app.core.config import Settings
from app.database.base import Database
from app.database.repository import AnalysisRepository
from app.schemas.analysis import AnalysisStatsResponse, HistoryItem, HistoryResponse


class HistoryService:
    """Owns the process-wide database and exposes history operations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings)

    def init_schema(self) -> None:
        self.db.create_all()

    def healthcheck(self) -> bool:
        return self.db.healthcheck()

    def get_history(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        model_id: str | None = None,
        status: str | None = None,
    ) -> HistoryResponse:
        with self.db.session() as session:
            repo = AnalysisRepository(session)
            records, total = repo.list(
                limit=min(limit, 200), offset=max(offset, 0),
                model_id=model_id, status=status,
            )
            return HistoryResponse(
                items=[HistoryItem(**r.to_summary()) for r in records],
                total=total,
                limit=limit,
                offset=offset,
            )

    def get_analysis(self, analysis_id: str):
        with self.db.session() as session:
            return AnalysisRepository(session).get(analysis_id)

    def recent(self, limit: int = 8) -> list[HistoryItem]:
        with self.db.session() as session:
            repo = AnalysisRepository(session)
            return [HistoryItem(**r.to_summary()) for r in repo.recent(limit)]

    def stats(self) -> AnalysisStatsResponse:
        with self.db.session() as session:
            data = AnalysisRepository(session).stats()
        return AnalysisStatsResponse(**data)

    def purge_older_than(self, days: int) -> int:
        with self.db.session() as session:
            return AnalysisRepository(session).purge_older_than(days)
