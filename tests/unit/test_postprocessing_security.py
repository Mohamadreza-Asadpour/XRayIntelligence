"""Unit tests for post-processing, confidence and security helpers."""

from __future__ import annotations

import pytest

from app.core.exceptions import UnsupportedImageFormatError
from app.core.security import (
    ensure_path_within,
    sanitize_filename,
    sha256_hex,
    sniff_image_format,
)
from app.inference import apply_thresholds, compute_confidence, probabilities_from_logits, top_k


class TestPostprocessing:
    def test_multilabel_sigmooids_independent(self):
        probs = probabilities_from_logits([2.0, -1.0, 0.0], "multi_label")
        assert len(probs) == 3
        # Not normalized to 1 (independent labels).
        assert abs(sum(probs) - 1.0) > 0.5
        assert probs[0] > 0.85 and probs[1] < 0.3

    def test_binary_softmax(self):
        probs = probabilities_from_logits([1.0, 3.0], "binary")
        assert abs(sum(probs) - 1.0) < 1e-6
        assert probs[1] > probs[0]

    def test_binary_single_logit(self):
        probs = probabilities_from_logits([1.5], "binary")
        assert abs(probs[0] + probs[1] - 1.0) < 1e-9

    def test_apply_thresholds(self):
        predictions = apply_thresholds([0.6, 0.4, 0.9], ["a", "b", "c"], 0.5)
        assert [p.predicted for p in predictions] == [True, False, True]
        assert top_k(predictions, 2)[0].label == "c"

    def test_threshold_validation(self):
        with pytest.raises(ValueError):
            apply_thresholds([0.6], ["a"], 1.5)
        with pytest.raises(ValueError):
            apply_thresholds([0.6, 0.4], ["a"], 0.5)  # length mismatch

    def test_confidence_report(self):
        predictions = apply_thresholds([0.95, 0.03], ["Normal", "Pneumonia"], 0.5)
        report = compute_confidence(predictions, "multi_label")
        assert report.score == pytest.approx(0.95, abs=1e-3)
        assert report.level == "high"
        assert report.margin == pytest.approx(0.92, abs=1e-2)
        assert any("not clinical" in c or "not correctness" in c for c in report.caveats)

    def test_low_confidence_level(self):
        predictions = apply_thresholds([0.51, 0.49], ["a", "b"], 0.5)
        report = compute_confidence(predictions, "binary")
        assert report.level == "low"


class TestSecurityHelpers:
    def test_sniff_formats(self, sample_image_bytes):
        assert sniff_image_format(sample_image_bytes) == "png"
        with pytest.raises(UnsupportedImageFormatError):
            sniff_image_format(b"GIF89a-nope")

    def test_sanitize_filename_removes_traversal(self):
        assert ".." not in sanitize_filename("../../etc/passwd.png")
        assert "\\" not in sanitize_filename("..\\..\\evil.png")
        assert sanitize_filename("my cat scan.PNG") == "my_cat_scan.PNG"

    def test_sha256_stable(self):
        assert sha256_hex(b"abc") == sha256_hex(b"abc")
        assert len(sha256_hex(b"abc")) == 64

    def test_path_traversal_blocked(self, tmp_path):
        outside = tmp_path.parent / "outside.txt"
        outside.write_text("x")
        with pytest.raises(ValueError):
            ensure_path_within(tmp_path, outside)
        inside = ensure_path_within(tmp_path, tmp_path / "sub" / ".." / "ok.png")
        assert inside.is_absolute()

    def test_path_traversal_via_dotdot(self, tmp_path):
        with pytest.raises(ValueError):
            ensure_path_within(tmp_path, tmp_path / ".." / "escape.png")
