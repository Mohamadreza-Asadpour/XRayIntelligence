"""Unit tests for evaluation metrics, calibration and bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.exceptions import EvaluationError
from app.evaluation import (
    aggregate_confusion,
    bootstrap_confidence_interval,
    calibration_analysis,
    compute_multilabel_metrics,
    pr_curve_points,
    roc_curve_points,
)


class TestMultilabelMetrics:
    def test_perfect_predictions(self, sample_multilabel_data):
        y_true, _ = sample_multilabel_data
        report = compute_multilabel_metrics(y_true, y_true.astype(float), ["a", "b", "c"])
        assert report.macro["f1"] == 1.0
        assert report.macro["roc_auc"] == 1.0
        assert report.subset_accuracy == 1.0
        assert report.hamming_loss == 0.0

    def test_shape_validation(self):
        with pytest.raises(ValueError):
            compute_multilabel_metrics([[1, 0]], [[0.5]], ["a"])
        with pytest.raises(ValueError):
            compute_multilabel_metrics([[1, 0]], [[0.5, 0.2]], ["a"])

    def test_undefined_label_handled_as_null(self):
        y_true = np.array([[0, 1], [0, 0], [0, 1], [0, 0]])
        y_prob = np.array([[0.1, 0.9], [0.2, 0.8], [0.1, 0.7], [0.3, 0.6]])
        report = compute_multilabel_metrics(y_true, y_prob, ["never_present", "always"])
        label_a = report.per_label[0]
        assert label_a.roc_auc is None
        assert any("Undefined" in n for n in label_a.notes)
        assert report.macro["roc_auc"] is not None  # only from defined label

    def test_thresholds_per_label(self):
        y_true = np.array([[1, 0], [0, 1]])
        y_prob = np.array([[0.55, 0.45], [0.44, 0.56]])
        report = compute_multilabel_metrics(y_true, y_prob, ["a", "b"], thresholds=[0.5, 0.7])
        assert report.per_label[0].sensitivity == 1.0  # 0.55 >= 0.5 -> predicted
        assert report.per_label[1].sensitivity == 0.0  # 0.56 < 0.7 -> missed
        assert report.per_label[1].roc_auc == 1.0       # threshold-free ranking still perfect

    def test_confusion_counts(self):
        cm = aggregate_confusion(np.array([1, 0, 1, 0]), np.array([1, 1, 0, 0]))
        assert cm == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


class TestCurvesAndCI:
    def test_roc_points_structure(self, sample_multilabel_data):
        y_true, y_prob = sample_multilabel_data
        points = roc_curve_points(y_true[:, 0], y_prob[:, 0])
        assert points is not None
        assert 0.0 <= points["auc"] <= 1.0
        assert "best_threshold_youden" in points

    def test_roc_undefined_single_class(self):
        assert roc_curve_points(np.zeros(10), np.linspace(0, 1, 10)) is None

    def test_pr_points(self, sample_multilabel_data):
        y_true, y_prob = sample_multilabel_data
        points = pr_curve_points(y_true[:, 1], y_prob[:, 1])
        assert points is not None and 0 <= points["average_precision"] <= 1

    def test_bootstrap_ci(self, sample_multilabel_data):
        from sklearn.metrics import roc_auc_score

        y_true, y_prob = sample_multilabel_data
        ci = bootstrap_confidence_interval(
            y_true[:, 0], y_prob[:, 0], lambda yt, yp: roc_auc_score(yt, yp), n_bootstrap=200
        )
        assert ci["available"]
        assert ci["lower"] <= ci["point_estimate"] <= ci["upper"]

    def test_bootstrap_ci_too_few_samples(self):
        ci = bootstrap_confidence_interval(np.array([1, 0]), np.array([0.9, 0.1]), lambda a, b: 0.5)
        assert not ci["available"]


class TestCalibration:
    def test_perfectly_calibrated(self):
        rng = np.random.default_rng(3)
        probs = rng.uniform(0.0, 1.0, 4000)
        y_true = (rng.random(4000) < probs).astype(float)
        analysis = calibration_analysis(y_true, probs, n_bins=10)
        assert analysis["expected_calibration_error"] < 0.05

    def test_miscalibrated_detected(self):
        rng = np.random.default_rng(3)
        probs = rng.uniform(0.0, 1.0, 4000)
        y_true = (rng.random(4000) < probs * 0.5).astype(float)
        analysis = calibration_analysis(y_true, probs)
        assert analysis["expected_calibration_error"] > 0.05


class TestSplitLogic:
    def test_patient_level_split_no_leakage(self):
        from training.datasets.splits import patient_level_split

        image_to_patient = {f"p{i:04d}_{j}.png": f"p{i:04d}" for i in range(50) for j in range(3)}
        result = patient_level_split(image_to_patient, seed=1)
        assert not (set(result.train) & set(result.val))
        assert not (set(result.train) & set(result.test))
        assert len(result.train) + len(result.val) + len(result.test) == 150

    def test_bad_ratios_rejected(self):
        from training.datasets.splits import patient_level_split

        with pytest.raises(EvaluationError):
            patient_level_split({"a.png": "a"}, train_ratio=0.9, val_ratio=0.9, test_ratio=0.1)

    def test_chestxray14_patient_id(self):
        from training.datasets.splits import patient_id_from_chestxray14_filename

        assert patient_id_from_chestxray14_filename("00000013_001.png") == "00000013"
