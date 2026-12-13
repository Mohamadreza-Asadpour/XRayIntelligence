"""ROC / PR curve rendering and calibration plot images."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.evaluation.metrics import calibration_analysis, pr_curve_points, roc_curve_points

LINE_COLOR = "#22d3ee"


def render_roc_image(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str,
    out_path: Path,
    dpi: int = 150,
) -> Path | None:
    """Render a ROC curve with AUC and the Youden operating point."""
    points = roc_curve_points(y_true, y_prob)
    if points is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), constrained_layout=True)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot(points["fpr"], points["tpr"], color=LINE_COLOR, lw=2,
            label=f"AUC = {points['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#475569", lw=1, ls="--", label="Chance")
    ax.scatter(
        [points["fpr"][points["thresholds"].index(points["best_threshold_youden"])]],
        [points["tpr"][points["thresholds"].index(points["best_threshold_youden"])]],
        color="#f472b6", s=40, zorder=5,
        label=f"Youden J = {points['best_youden_j']:.3f}",
    )
    ax.set_xlabel("False positive rate", color="#c9d4e3")
    ax.set_ylabel("True positive rate", color="#c9d4e3")
    ax.set_title(f"ROC curve - {label}", color="#e8eef7", fontsize=12)
    ax.tick_params(colors="#8ea0b8")
    for spine in ax.spines.values():
        spine.set_color("#31415a")
    legend = ax.legend(loc="lower right", fontsize=8)
    for text in legend.get_texts():
        text.set_color("#c9d4e3")
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_pr_image(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str,
    out_path: Path,
    dpi: int = 150,
) -> Path | None:
    """Render a precision-recall curve with average precision."""
    points = pr_curve_points(y_true, y_prob)
    if points is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), constrained_layout=True)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot(points["recall"], points["precision"], color="#a78bfa", lw=2,
            label=f"AP = {points['average_precision']:.3f}")
    prevalence = float(np.mean(y_true))
    ax.axhline(prevalence, color="#475569", lw=1, ls="--",
               label=f"Prevalence = {prevalence:.3f}")
    ax.set_xlabel("Recall", color="#c9d4e3")
    ax.set_ylabel("Precision", color="#c9d4e3")
    ax.set_title(f"Precision-Recall - {label}", color="#e8eef7", fontsize=12)
    ax.tick_params(colors="#8ea0b8")
    for spine in ax.spines.values():
        spine.set_color("#31415a")
    legend = ax.legend(loc="lower left", fontsize=8)
    for text in legend.get_texts():
        text.set_color("#c9d4e3")
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_calibration_image(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str,
    out_path: Path,
    n_bins: int = 10,
    dpi: int = 150,
) -> Path:
    """Render a reliability diagram with ECE annotation."""
    analysis = calibration_analysis(y_true, y_prob, n_bins=n_bins)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), constrained_layout=True)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.plot([0, 1], [0, 1], color="#475569", lw=1, ls="--", label="Perfect calibration")
    xs = [b["mean_predicted"] for b in analysis["bins"] if b["mean_predicted"] is not None]
    ys = [b["fraction_positive"] for b in analysis["bins"] if b["mean_predicted"] is not None]
    ax.plot(xs, ys, marker="o", ms=4, color="#34d399", label="Model")
    ax.set_xlabel("Mean predicted probability", color="#c9d4e3")
    ax.set_ylabel("Observed fraction of positives", color="#c9d4e3")
    ax.set_title(
        f"Calibration - {label} (ECE={analysis['expected_calibration_error']:.3f})",
        color="#e8eef7", fontsize=11,
    )
    ax.tick_params(colors="#8ea0b8")
    for spine in ax.spines.values():
        spine.set_color("#31415a")
    legend = ax.legend(loc="upper left", fontsize=8)
    for text in legend.get_texts():
        text.set_color("#c9d4e3")
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
