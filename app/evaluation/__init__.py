"""MedVision AI evaluation package."""

from app.evaluation.confusion_matrix import aggregate_confusion, render_confusion_matrix_image
from app.evaluation.metrics import (
    LabelMetrics,
    MetricsReport,
    bootstrap_confidence_interval,
    calibration_analysis,
    compute_multilabel_metrics,
    pr_curve_points,
    roc_curve_points,
)
from app.evaluation.report_generator import (
    compare_reports,
    list_evaluation_reports,
    run_evaluation,
)
from app.evaluation.roc_analysis import (
    render_calibration_image,
    render_pr_image,
    render_roc_image,
)

__all__ = [
    "LabelMetrics",
    "MetricsReport",
    "aggregate_confusion",
    "bootstrap_confidence_interval",
    "calibration_analysis",
    "compare_reports",
    "compute_multilabel_metrics",
    "list_evaluation_reports",
    "pr_curve_points",
    "render_calibration_image",
    "render_confusion_matrix_image",
    "render_pr_image",
    "render_roc_image",
    "roc_curve_points",
    "run_evaluation",
]
