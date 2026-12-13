"""Evaluation metrics endpoints - read persisted evaluation reports only.

No metrics are computed or invented at serve time: the Evaluation Center shows
exactly what exists in ``reports/evaluations/*.json``, which are produced by the
training/evaluation CLI on data the operator actually ran. If no reports exist,
the API says so plainly.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app import DISCLAIMER
from app.api.dependencies import get_settings
from app.core.config import Settings
from app.core.exceptions import InvalidRequestError
from app.evaluation.report_generator import compare_reports, list_evaluation_reports
from app.schemas.system import MetricsSummaryResponse

router = APIRouter(tags=["evaluation"])


@router.get("/metrics", response_model=MetricsSummaryResponse)
def metrics_summary(settings: Settings = Depends(get_settings)) -> MetricsSummaryResponse:
    """List persisted evaluation reports (per-model performance summaries)."""
    reports = list_evaluation_reports(settings.reports_dir)
    message = (
        "Evaluation reports found on disk."
        if reports
        else (
            "No evaluation reports found. Run `python -m training.evaluate --help` "
            "after training to generate reports from a dataset split. Metrics are "
            "never fabricated by the platform."
        )
    )
    return MetricsSummaryResponse(
        reports=reports,
        total_reports=len(reports),
        any_reports=bool(reports),
        message=message,
        disclaimer=DISCLAIMER,
    )


@router.get("/metrics/compare")
def metrics_compare(
    reports: str,
    settings: Settings = Depends(get_settings),
) -> dict:
    """Benchmark comparison across persisted reports (same dataset/split only)."""
    ids = [r.strip() for r in reports.split(",") if r.strip()]
    if not ids:
        raise InvalidRequestError("Provide at least one report id.")
    result = compare_reports(ids, settings.reports_dir)
    result["disclaimer"] = DISCLAIMER
    return result
