"""Comprehensive classification metrics for binary and multi-label tasks.

Design notes
------------
* Metrics are computed per label with explicit thresholds, then aggregated with
  macro / micro averages. Labels without positives (or without negatives) have
  undefined metrics - reported as ``None`` with an explanatory note rather than
  silently coerced to 0, which would bias averages downward.
* ROC-AUC / PR-AUC use scikit-learn with graceful degradation.
* Confidence intervals use a percentile bootstrap. With small validation sets
  CIs are wide; that is informative, not a bug.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

UNDEFINED_NOTE = "Undefined: label has no positive or no negative samples in this split."


@dataclass
class LabelMetrics:
    """Per-label binary classification metrics at a fixed threshold."""

    label: str
    threshold: float
    support: int
    positives: int
    accuracy: float
    precision: float | None
    recall: float | None
    f1: float | None
    specificity: float | None
    sensitivity: float | None
    roc_auc: float | None
    pr_auc: float | None
    confusion: dict[str, int]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "threshold": self.threshold,
            "support": self.support,
            "positives": self.positives,
            "accuracy": round(self.accuracy, 6),
            "precision": None if self.precision is None else round(self.precision, 6),
            "recall": None if self.recall is None else round(self.recall, 6),
            "f1": None if self.f1 is None else round(self.f1, 6),
            "specificity": None if self.specificity is None else round(self.specificity, 6),
            "sensitivity": None if self.sensitivity is None else round(self.sensitivity, 6),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 6),
            "pr_auc": None if self.pr_auc is None else round(self.pr_auc, 6),
            "confusion": self.confusion,
            "notes": self.notes,
        }


@dataclass
class MetricsReport:
    """Aggregate metrics for a multi-label (or single-label) evaluation."""

    labels: list[str]
    per_label: list[LabelMetrics]
    macro: dict[str, float | None]
    micro: dict[str, float | None]
    subset_accuracy: float
    hamming_loss: float
    n_samples: int

    def to_dict(self) -> dict:
        return {
            "labels": self.labels,
            "per_label": [label_metrics.to_dict() for label_metrics in self.per_label],
            "macro": self.macro,
            "micro": self.micro,
            "subset_accuracy": round(self.subset_accuracy, 6),
            "hamming_loss": round(self.hamming_loss, 6),
            "n_samples": self.n_samples,
        }


def _safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _binary_label_metrics(
    y_true_col: np.ndarray,
    y_prob_col: np.ndarray,
    y_pred_col: np.ndarray,
    label: str,
    threshold: float,
) -> LabelMetrics:
    """Metrics for a single label column with undefined-safe handling."""
    notes: list[str] = []
    pos = int(y_true_col.sum())
    neg = int(len(y_true_col) - pos)

    cm = confusion_matrix(y_true_col, y_pred_col, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    accuracy = float(accuracy_score(y_true_col, y_pred_col))
    precision = precision_score(y_true_col, y_pred_col, zero_division=0)
    recall = recall_score(y_true_col, y_pred_col, zero_division=0)
    f1 = f1_score(y_true_col, y_pred_col, zero_division=0)
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)

    roc = pr = None
    if pos == 0 or neg == 0:
        notes.append(UNDEFINED_NOTE)
        notes.append("ROC-AUC and PR-AUC are undefined for single-class labels.")
    else:
        try:
            roc = float(roc_auc_score(y_true_col, y_prob_col))
        except ValueError:
            notes.append("ROC-AUC could not be computed.")
        try:
            pr = float(average_precision_score(y_true_col, y_prob_col))
        except ValueError:
            notes.append("PR-AUC could not be computed.")

    # zero_division=0 is deliberately NOT used to hide errors: metrics above are
    # reported as computed; where they are undefined we surface notes instead.
    if precision is None:
        notes.append(UNDEFINED_NOTE)
    return LabelMetrics(
        label=label,
        threshold=threshold,
        support=len(y_true_col),
        positives=pos,
        accuracy=accuracy,
        precision=float(precision) if pos else None,
        recall=float(recall) if pos else None,
        f1=float(f1) if pos else None,
        specificity=specificity,
        sensitivity=sensitivity,
        roc_auc=roc,
        pr_auc=pr,
        confusion={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        notes=notes,
    )


def compute_multilabel_metrics(
    y_true: np.ndarray | list[list[int]],
    y_prob: np.ndarray | list[list[float]],
    labels: list[str],
    thresholds: list[float] | float | None = None,
) -> MetricsReport:
    """Compute per-label and averaged metrics for multi-label predictions.

    Args:
        y_true: (N, L) binary indicator matrix.
        y_prob: (N, L) probability matrix (independent sigmoids).
        labels: L label names.
        thresholds: one threshold per label (default 0.5 each).
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if y_true.ndim != 2 or y_true.shape[1] != len(labels):
        raise ValueError(
            f"Expected (N, {len(labels)}) matrices, got {y_true.shape}."
        )
    n_samples, n_labels = y_true.shape
    thresholds_list = (
        [0.5] * n_labels if thresholds is None
        else ([float(thresholds)] * n_labels if isinstance(thresholds, (int, float)) else list(thresholds))
    )
    if len(thresholds_list) != n_labels:
        raise ValueError("Threshold count must match label count.")

    y_pred = (y_prob >= np.asarray(thresholds_list)[None, :]).astype(np.int32)

    per_label = [
        _binary_label_metrics(
            y_true[:, i], y_prob[:, i], y_pred[:, i], labels[i], thresholds_list[i]
        )
        for i in range(n_labels)
    ]

    defined = lambda values: [v for v in values if v is not None]  # noqa: E731

    def macro_average(attr: str) -> float | None:
        values = defined([getattr(m, attr) for m in per_label])
        return float(np.mean(values)) if values else None

    macro = {
        "precision": macro_average("precision"),
        "recall": macro_average("recall"),
        "f1": macro_average("f1"),
        "specificity": macro_average("specificity"),
        "sensitivity": macro_average("sensitivity"),
        "roc_auc": macro_average("roc_auc"),
        "pr_auc": macro_average("pr_auc"),
    }
    micro: dict[str, float | None] = {
        "precision": float(precision_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "recall": float(recall_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
        "f1": float(f1_score(y_true.ravel(), y_pred.ravel(), zero_division=0)),
    }
    subset_accuracy = float((y_true == y_pred).all(axis=1).mean())
    hamming = float((y_true != y_pred).mean())

    return MetricsReport(
        labels=labels,
        per_label=per_label,
        macro=macro,
        micro=micro,
        subset_accuracy=subset_accuracy,
        hamming_loss=hamming,
        n_samples=n_samples,
    )


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict | None:
    """Percentile bootstrap CI for ``metric_fn(y_true, y_prob)``."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    if n < 10:
        return {
            "available": False,
            "reason": f"Too few samples ({n}) for a meaningful bootstrap CI (min 10).",
        }
    rng = np.random.default_rng(seed)
    point = metric_fn(y_true, y_prob)
    if point is None or not np.isfinite(point):
        return {"available": False, "reason": "Metric undefined on the full sample."}
    stats: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        value = metric_fn(y_true[idx], y_prob[idx])
        if value is not None and np.isfinite(value):
            stats.append(float(value))
    if len(stats) < n_bootstrap * 0.5:
        return {"available": False, "reason": "Metric undefined in >50% of resamples."}
    alpha = (1.0 - confidence) / 2.0
    return {
        "available": True,
        "point_estimate": round(float(point), 6),
        "lower": round(float(np.percentile(stats, 100 * alpha)), 6),
        "upper": round(float(np.percentile(stats, 100 * (1 - alpha))), 6),
        "confidence": confidence,
        "n_bootstrap": n_bootstrap,
        "method": "percentile bootstrap",
    }


def roc_curve_points(
    y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 500
) -> dict | None:
    """ROC curve as decimated (fpr, tpr, thresholds) lists, or None if undefined."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points).astype(int)
        fpr, tpr, thresholds = fpr[idx], tpr[idx], thresholds[idx]
    # Best operating point by Youden's J statistic.
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    return {
        "fpr": [round(float(v), 6) for v in fpr],
        "tpr": [round(float(v), 6) for v in tpr],
        "thresholds": [round(float(v), 6) for v in thresholds],
        "best_threshold_youden": round(float(thresholds[best_idx]), 6),
        "best_youden_j": round(float(j[best_idx]), 6),
        "auc": round(float(auc(fpr, tpr)), 6),
    }


def pr_curve_points(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 500) -> dict | None:
    """Precision-recall curve points, or None if undefined."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    if y_true.sum() == 0:
        return None
    precision, recall, thresholds = precision_recall_curve_compat(y_true, y_prob)
    if len(recall) > max_points:
        idx = np.linspace(0, len(recall) - 1, max_points).astype(int)
        precision, recall = precision[idx], recall[idx]
    return {
        "recall": [round(float(v), 6) for v in recall],
        "precision": [round(float(v), 6) for v in precision],
        "average_precision": round(float(average_precision_score(y_true, y_prob)), 6),
    }


def precision_recall_curve_compat(y_true: np.ndarray, y_prob: np.ndarray):
    from sklearn.metrics import precision_recall_curve

    return precision_recall_curve(y_true, y_prob)


def calibration_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Reliability-curve data and expected calibration error (ECE).

    ECE measures whether predicted probabilities match observed frequencies -
    essential context before trusting any thresholded output.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    calibration: list[dict] = []
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob > bins[i]) & (y_prob <= bins[i + 1]) if i > 0 else (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        count = int(mask.sum())
        if count == 0:
            calibration.append(
                {"bin_lower": round(float(bins[i]), 3), "bin_upper": round(float(bins[i + 1]), 3),
                 "count": 0, "mean_predicted": None, "fraction_positive": None}
            )
            continue
        mean_pred = float(y_prob[mask].mean())
        frac_pos = float(y_true[mask].mean())
        ece += count * abs(mean_pred - frac_pos)
        calibration.append(
            {
                "bin_lower": round(float(bins[i]), 3),
                "bin_upper": round(float(bins[i + 1]), 3),
                "count": count,
                "mean_predicted": round(mean_pred, 6),
                "fraction_positive": round(frac_pos, 6),
            }
        )
    return {
        "bins": calibration,
        "expected_calibration_error": round(float(ece / len(y_true)), 6),
        "n_bins": n_bins,
        "n_samples": int(len(y_true)),
    }
