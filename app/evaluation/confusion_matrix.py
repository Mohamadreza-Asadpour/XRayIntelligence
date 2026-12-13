"""Confusion matrix utilities: per-label matrices and rendered PNG images."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering for servers/CI
import matplotlib.pyplot as plt
import numpy as np


def aggregate_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Binary confusion counts for a single label column."""
    cm = np.array(
        [
            [int(((y_pred == 0) & (y_true == 0)).sum()), int(((y_pred == 1) & (y_true == 0)).sum())],
            [int(((y_pred == 0) & (y_true == 1)).sum()), int(((y_pred == 1) & (y_true == 1)).sum())],
        ]
    )
    return {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])}


def render_confusion_matrix_image(
    cm: dict[str, int],
    label: str,
    out_path: Path,
    dpi: int = 150,
) -> Path:
    """Render a 2x2 confusion matrix as a dark-theme PNG.

    Layout convention (standard sklearn orientation):
        rows = true class, columns = predicted class;
        [[TN, FP], [FN, TP]].
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])

    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    image = ax.imshow(matrix, cmap="viridis", alpha=0.85)

    ax.set_xticks([0, 1], labels=["Pred negative", "Pred positive"], color="#c9d4e3")
    ax.set_yticks([0, 1], labels=["True negative", "True positive"], color="#c9d4e3")
    thresh = matrix.max() / 2 if matrix.max() else 0.5
    for r in range(2):
        for c in range(2):
            ax.text(
                c, r, str(matrix[r, c]),
                ha="center", va="center",
                color="white" if matrix[r, c] < thresh else "black",
                fontsize=14, fontweight="bold",
            )
    ax.set_title(f"Confusion matrix - {label}", color="#e8eef7", fontsize=12, pad=10)
    for spine in ax.spines.values():
        spine.set_color("#31415a")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
