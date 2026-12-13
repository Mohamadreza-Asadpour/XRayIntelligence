"""Patient-level dataset splitting with leakage prevention.

The single most important methodological rule in chest X-ray research: images
from the same patient must never appear in both training and evaluation
splits. In NIH ChestX-ray14 the filename prefix (e.g. ``00000013_001.png``)
encodes the patient id; RSNA pneumonia uses an explicit ``patientId`` column.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from app.core.exceptions import EvaluationError


@dataclass
class SplitResult:
    train: list[str]
    val: list[str]
    test: list[str]
    n_patients: int
    leakage_detected: bool = False


def patient_id_from_chestxray14_filename(filename: str) -> str:
    """Extract the patient id from an NIH filename (``00000013_001.png`` -> ``00000013``)."""
    match = re.match(r"(\d+)_\d+\.(?:png|jpg|jpeg)", filename.lower())
    if match:
        return match.group(1)
    return filename.rsplit(".", 1)[0]


def patient_level_split(
    image_to_patient: dict[str, str],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_labels: dict[str, int] | None = None,
) -> SplitResult:
    """Split images into train/val/test at the *patient* level.

    Args:
        image_to_patient: mapping of image id -> patient id.
        train_ratio/val_ratio/test_ratio: must sum to ~1.0.
        stratify_labels: optional image id -> binary label used for stratified
            patient sampling (keeps positive prevalence similar across splits).

    Raises:
        EvaluationError: on ratio mismatch or detected leakage.
    """
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise EvaluationError(
            f"Split ratios must sum to 1.0 (got {train_ratio}+{val_ratio}+{test_ratio}={total})."
        )

    rng = np.random.default_rng(seed)
    patients = sorted(set(image_to_patient.values()))
    if stratify_labels:
        # Patient-level label: a patient is "positive" if any image is positive.
        patient_positive = {
            p: int(any(stratify_labels.get(img, 0) == 1
                       for img, pat in image_to_patient.items() if pat == p))
            for p in patients
        }
        buckets: dict[int, list[str]] = {0: [], 1: []}
        for p in patients:
            buckets[patient_positive[p]].append(p)
        patient_splits: dict[int, list[list[str]]] = {0: [], 1: []}
        for key, plist in buckets.items():
            plist = sorted(plist)
            rng.shuffle(plist)
            n = len(plist)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            patient_splits[key] = [
                plist[:n_train],
                plist[n_train:n_train + n_val],
                plist[n_train + n_val:],
            ]
        train_p = patient_splits[0][0] + patient_splits[1][0]
        val_p = patient_splits[0][1] + patient_splits[1][1]
        test_p = patient_splits[0][2] + patient_splits[1][2]
    else:
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_p = patients[:n_train]
        val_p = patients[n_train:n_train + n_val]
        test_p = patients[n_train + n_val:]

    result = SplitResult(
        train=sorted(img for img, p in image_to_patient.items() if p in set(train_p)),
        val=sorted(img for img, p in image_to_patient.items() if p in set(val_p)),
        test=sorted(img for img, p in image_to_patient.items() if p in set(test_p)),
        n_patients=len(patients),
    )

    # Leakage assertion - raise rather than silently continue.
    if set(result.train) & set(result.val) or set(result.train) & set(result.test) or set(result.val) & set(result.test):
        result.leakage_detected = True
        raise EvaluationError("Patient-level split produced overlapping image sets.")
    return result


def assert_no_patient_overlap(
    split_a: list[str], split_b: list[str], image_to_patient: dict[str, str]
) -> None:
    """Explicit leakage guard for ad-hoc splits."""
    patients_a = {image_to_patient[img] for img in split_a}
    patients_b = {image_to_patient[img] for img in split_b}
    overlap = patients_a & patients_b
    if overlap:
        raise EvaluationError(
            f"Data leakage: {len(overlap)} patients appear in both splits."
        )


def class_distribution(labels: list[str], label_names: list[str]) -> dict[str, int]:
    """Count per-label prevalence for dataset cards."""
    return {name: int(sum(1 for lbl in labels if lbl == name)) for name in label_names}


def multi_hot_distribution(indicator_matrix: np.ndarray, label_names: list[str]) -> dict[str, int]:
    """Count positives per column of a multi-hot matrix."""
    counts = indicator_matrix.sum(axis=0)
    return {name: int(counts[i]) for i, name in enumerate(label_names)}
