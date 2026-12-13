"""Statistical confidence metrics for model outputs.

Confidence here is purely *statistical* (how decisive the model's output
distribution is). It is NOT clinical certainty and NOT a correctness guarantee:
a high-confidence model can still be wrong, especially under distribution
shift. These quantities exist so researchers can triage analyses, not to
convey diagnostic validity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.inference.postprocessing import LabelPrediction


@dataclass
class ConfidenceReport:
    """Statistical confidence summary for one analysis."""

    method: str
    score: float          # primary scalar score in [0, 1]
    level: str            # "low" | "moderate" | "high"
    entropy: float | None # normalized entropy of the output distribution
    margin: float | None  # top1 - top2 probability gap
    caveats: list[str]

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "score": round(self.score, 6),
            "level": self.level,
            "entropy": None if self.entropy is None else round(self.entropy, 6),
            "margin": None if self.margin is None else round(self.margin, 6),
            "caveats": self.caveats,
        }


def _level_from_score(score: float) -> str:
    """Map the primary score to a qualitative band.

    Bands: low < 0.60 (near or below typical decision thresholds - the model is
    barely decisive), moderate 0.60-0.75, high >= 0.75. These bands describe
    statistical decisiveness only.
    """
    if score >= 0.75:
        return "high"
    if score >= 0.60:
        return "moderate"
    return "low"


def compute_confidence(
    predictions: list[LabelPrediction],
    task_type: str,
) -> ConfidenceReport:
    """Compute a confidence report from label predictions.

    - multi_label: score = highest probability; margin = top1 - top2.
      Normalised entropy over labels is reported for information only.
    - binary: score = probability of the predicted class; margin likewise.
    """
    if not predictions:
        raise ValueError("Cannot compute confidence without predictions.")
    ordered = sorted(predictions, key=lambda p: p.probability, reverse=True)
    top1 = ordered[0].probability
    top2 = ordered[1].probability if len(ordered) > 1 else 0.0

    n = len(ordered)
    probs = [p.probability for p in ordered]
    total = sum(probs)
    if total > 0 and n > 1:
        normalized = [p / total for p in probs]
        entropy = -sum(p * math.log(p + 1e-12) for p in normalized)
        entropy_norm = entropy / math.log(n)
    else:
        entropy_norm = 0.0

    caveats = [
        "Statistical confidence describes output decisiveness, not correctness.",
        "High confidence under distribution shift (new scanners/preprocessing) "
        "is a known failure mode of neural networks.",
    ]
    if task_type == "multi_label":
        caveats.insert(
            0,
            "Labels are independent (multi-label): probabilities do not sum to 1 "
            "and the model may flag several findings or none at all.",
        )

    return ConfidenceReport(
        method="max_probability",
        score=top1,
        level=_level_from_score(top1),
        entropy=entropy_norm if n > 1 else None,
        margin=max(0.0, top1 - top2),
        caveats=caveats,
    )
