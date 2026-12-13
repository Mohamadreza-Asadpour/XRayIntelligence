"""Prediction post-processing: probabilities -> labelled decisions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LabelPrediction:
    """One label's probability and thresholded decision."""

    label: str
    probability: float
    threshold: float
    predicted: bool

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "probability": round(self.probability, 6),
            "threshold": self.threshold,
            "predicted": self.predicted,
        }


def apply_thresholds(
    probabilities: list[float],
    labels: list[str],
    thresholds: list[float] | float | None = None,
) -> list[LabelPrediction]:
    """Attach per-label thresholds and predicted flags.

    For multi-label tasks each output is an independent sigmoid probability -
    labels are NOT mutually exclusive and are never normalised to sum to 1.
    """
    if len(probabilities) != len(labels):
        raise ValueError(
            f"Probability/label length mismatch: {len(probabilities)} vs {len(labels)}"
        )
    if thresholds is None:
        per_label = [0.5] * len(labels)
    elif isinstance(thresholds, (int, float)):
        per_label = [float(thresholds)] * len(labels)
    else:
        if len(thresholds) != len(labels):
            raise ValueError("Per-label thresholds must match label count.")
        per_label = [float(t) for t in thresholds]
    if any(not (0.0 < t < 1.0) for t in per_label):
        raise ValueError("Thresholds must be strictly within (0, 1).")

    return [
        LabelPrediction(
            label=label,
            probability=float(prob),
            threshold=thr,
            predicted=bool(prob >= thr),
        )
        for label, prob, thr in zip(labels, probabilities, per_label, strict=True)
    ]


def top_k(predictions: list[LabelPrediction], k: int = 3) -> list[LabelPrediction]:
    """The k highest-probability labels (desc)."""
    k = max(1, min(k, len(predictions)))
    return sorted(predictions, key=lambda p: p.probability, reverse=True)[:k]


def probabilities_from_logits(
    logits: list[float],
    task_type: str,
) -> list[float]:
    """Convert raw logits to calibrated-by-architecture probabilities.

    - multi_label: independent sigmoids (one probability per condition).
    - binary: softmax over 2 outputs; the positive-class probability is
      reported and the negative class is its complement.

    NOTE: multi-label probabilities are not mutually exclusive and must never
    be normalised to sum to 1 - doing so would imply a single diagnosis.
    """
    import math

    if task_type == "multi_label":
        return [1.0 / (1.0 + math.exp(-z)) for z in logits]
    if task_type == "binary" and len(logits) == 1:
        p = 1.0 / (1.0 + math.exp(-logits[0]))
        return [1.0 - p, p]
    if task_type == "binary":
        max_z = max(logits)
        exps = [math.exp(z - max_z) for z in logits]
        total = sum(exps)
        return [e / total for e in exps]
    raise ValueError(f"Unknown task_type '{task_type}'")
