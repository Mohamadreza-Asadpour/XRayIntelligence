"""Unit tests for image validation and loading."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from app.core.exceptions import CorruptedImageError, UnsupportedImageFormatError
from app.preprocessing import load_image_from_bytes, validate_image_bytes
from tests.conftest import make_xray_bytes


class TestImageValidation:
    def test_valid_png_passes(self, sample_image_bytes):
        report = validate_image_bytes(sample_image_bytes)
        assert report.is_valid
        assert report.detected_format == "png"
        assert report.width == 256 and report.height == 256

    def test_valid_jpeg_passes(self):
        data = make_xray_bytes(fmt="JPEG")
        report = validate_image_bytes(data)
        assert report.detected_format == "jpeg"
        assert any("JPEG" in w for w in report.warnings)

    def test_empty_payload_rejected(self):
        with pytest.raises(UnsupportedImageFormatError):
            validate_image_bytes(b"")

    def test_non_image_rejected(self):
        with pytest.raises(UnsupportedImageFormatError):
            validate_image_bytes(b"this is definitely not an image" * 10)

    def test_truncated_png_rejected(self, sample_image_bytes):
        truncated = sample_image_bytes[: len(sample_image_bytes) // 3]
        with pytest.raises(CorruptedImageError):
            validate_image_bytes(truncated)

    def test_too_small_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), 128).save(buffer, "PNG")
        with pytest.raises(CorruptedImageError, match="too small"):
            validate_image_bytes(buffer.getvalue())

    def test_near_uniform_image_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256), 100).save(buffer, "PNG")
        with pytest.raises(CorruptedImageError, match="near-uniform"):
            validate_image_bytes(buffer.getvalue())

    def test_low_contrast_warning(self):
        buffer = io.BytesIO()
        rng = __import__("numpy").random.default_rng(1)
        array = rng.normal(128, 12, (128, 128)).clip(0, 255).astype("uint8")
        Image.fromarray(array).convert("RGB").save(buffer, "PNG")
        report = validate_image_bytes(buffer.getvalue())
        assert report.is_valid
        assert any("Low contrast" in w for w in report.warnings)


class TestImageLoading:
    def test_grayscale_converted_to_rgb(self):
        buffer = io.BytesIO()
        Image.new("L", (64, 64), 90).save(buffer, "PNG")
        image = load_image_from_bytes(buffer.getvalue())
        assert image.mode == "RGB"
        assert image.size == (64, 64)

    def test_rgba_composited_on_black(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (64, 64), (30, 40, 50, 255)).save(buffer, "PNG")
        image = load_image_from_bytes(buffer.getvalue())
        assert image.mode == "RGB"

    def test_corrupt_raises(self):
        with pytest.raises(CorruptedImageError):
            load_image_from_bytes(b"\x89PNG\r\n\x1a\n" + b"junkjunkjunk")
