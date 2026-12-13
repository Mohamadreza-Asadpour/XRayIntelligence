"""Evaluation report generation, persistence and model comparison.

Reports are JSON documents written to ``reports/evaluations/<name>.json`` (plus
rendered curve/matrix images next to them). The API's Evaluation Center reads
these files - nothing is fabricated at serve time: if no evaluation has been
run, the endpoints report that honestly.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.core.exceptions import EvaluationError
from app.evaluation.confusion_matrix import render_confusion_matrix_image
from app.evaluation.metrics import (
    MetricsReport,
    bootstrap_confidence_interval,
    calibration_analysis,
    compute_multilabel_metrics,
)
from app.evaluation.roc_analysis import render_calibration_image, render_pr_image, render_roc_image

DISCLAIMER = (
    "All metrics describe model behaviour on a specific research dataset split. "
    "They are not clinical validation and do not imply safety or efficacy for "
    "patient care. Metrics can degrade under distribution shift."
)


def run_evaluation(
    y_true: np.ndarray | list[list[int]],
    y_prob: np.ndarray | list[list[float]],
    labels: list[str],
    *,
    model_id: str,
    model_version: str = "0.1.0",
    dataset: str = "unspecified",
    split: str = "test",
    thresholds: list[float] | float | None = None,
    bootstrap: bool = True,
    render_images: bool = True,
    reports_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Compute a full evaluation and persist a report.

    Returns the report payload. Raises EvaluationError on invalid inputs.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.size == 0:
        raise EvaluationError("No samples supplied for evaluation.")

    metrics: MetricsReport = compute_multilabel_metrics(y_true, y_prob, labels, thresholds)

    # Macro-AUC bootstrap CI (across all samples with any defined label).
    def macro_auc_fn(yt: np.ndarray, yp: np.ndarray) -> float | None:
        from sklearn.metrics import roc_auc_score

        aucs: list[float] = []
        for i in range(yt.shape[1]):
            col_true = yt[:, i]
            if len(np.unique(col_true)) < 2:
                continue
            aucs.append(float(roc_auc_score(col_true, yp[:, i])))
        return float(np.mean(aucs)) if aucs else None

    macro_auc_ci = (
        bootstrap_confidence_interval(
            y_true, y_prob, macro_auc_fn, seed=seed
        )
        if bootstrap
        else {"available": False, "reason": "Bootstrap disabled."}
    )

    report_id = f"{model_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    artifacts: dict[str, dict[str, str]] = {}

    if render_images:
        out_dir = Path(reports_dir or "reports/evaluations") / report_id
        for i, label in enumerate(labels):
            label_slug = label.lower().replace(" ", "_").replace("/", "_")
            cm_img = render_confusion_matrix_image(
                metrics.per_label[i].confusion, label, out_dir / f"cm_{label_slug}.png"
            )
            roc_img = render_roc_image(
                y_true[:, i], y_prob[:, i], label, out_dir / f"roc_{label_slug}.png"
            )
            pr_img = render_pr_image(
                y_true[:, i], y_prob[:, i], label, out_dir / f"pr_{label_slug}.png"
            )
            cal_img = render_calibration_image(
                y_true[:, i], y_prob[:, i], label, out_dir / f"calibration_{label_slug}.png"
            )
            artifacts[label] = {
                "confusion_matrix": str(cm_img),
                "roc": str(roc_img) if roc_img else "",
                "pr": str(pr_img) if pr_img else "",
                "calibration": str(cal_img),
            }

    payload = {
        "report_id": report_id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": model_id,
        "model_version": model_version,
        "dataset": dataset,
        "split": split,
        "n_samples": int(y_true.shape[0]),
        "metrics": metrics.to_dict(),
        "macro_auc_confidence_interval": macro_auc_ci,
        "calibration_summary": {
            "labels": {
                label: {
                    "expected_calibration_error": calibration_analysis(
                        y_true[:, i], y_prob[:, i]
                    )["expected_calibration_error"]
                }
                for i, label in enumerate(labels)
            }
        },
        "artifacts": artifacts,
        "limitations": [
            DISCLAIMER,
            "Per-label thresholds are fixed at evaluation time; operating-point "
            "selection must be reported alongside metrics.",
            "Undefined metrics (no positive or no negative samples) are reported "
            "as null and excluded from macro averages.",
            "Bootstrap CIs are resample statistics of this split only.",
        ],
    }

    # The JSON report is always persisted (metrics without images are still
    # valuable); rendered images are optional.
    report_file = Path(reports_dir or "reports/evaluations") / f"{report_id}.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["report_file"] = str(report_file)

    return payload


def list_evaluation_reports(reports_dir: Path) -> list[dict]:
    """Read all persisted evaluation reports (lightweight summary)."""
    summaries: list[dict] = []
    directory = Path(reports_dir)
    if not directory.is_dir():
        return summaries
    for file in sorted(directory.glob("*.json")):
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            metrics = data.get("metrics", {})
            summaries.append(
                {
                    "report_id": data.get("report_id", file.stem),
                    "model_id": data.get("model_id"),
                    "model_version": data.get("model_version"),
                    "dataset": data.get("dataset"),
                    "split": data.get("split"),
                    "generated_at": data.get("generated_at"),
                    "n_samples": data.get("n_samples"),
                    "macro": metrics.get("macro"),
                    "micro": metrics.get("micro"),
                    "labels": metrics.get("labels", []),
                    "file": str(file),
                }
            )
        except (json.JSONDecodeError, OSError):
            continue
    return summaries


def compare_reports(report_ids: list[str], reports_dir: Path) -> dict:
    """Build a benchmark comparison table across persisted reports."""
    directory = Path(reports_dir)
    rows: list[dict] = []
    for report_id in report_ids:
        file = directory / f"{report_id}.json"
        if not file.is_file():
            raise EvaluationError(f"Report '{report_id}' not found in {directory}.")
        data = json.loads(file.read_text(encoding="utf-8"))
        metrics = data.get("metrics", {})
        rows.append(
            {
                "report_id": report_id,
                "model_id": data.get("model_id"),
                "model_version": data.get("model_version"),
                "dataset": data.get("dataset"),
                "macro_roc_auc": (metrics.get("macro") or {}).get("roc_auc"),
                "macro_pr_auc": (metrics.get("macro") or {}).get("pr_auc"),
                "macro_f1": (metrics.get("macro") or {}).get("f1"),
                "micro_f1": (metrics.get("micro") or {}).get("f1"),
                "hamming_loss": metrics.get("hamming_loss"),
                "n_samples": data.get("n_samples"),
            }
        )
    return {
        "comparison": rows,
        "note": (
            "Fair comparison requires identical dataset, split, preprocessing and "
            "label set. Reports produced under different conditions are NOT "
            "comparable and must not be ranked against each other."
        ),
    }
