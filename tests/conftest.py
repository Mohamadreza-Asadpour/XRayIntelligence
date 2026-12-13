"""Shared pytest fixtures.

Tests use synthetic images and tiny randomly-initialised checkpoints - no
dataset downloads, no pretrained weights, no network access.
"""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from app.core.config import Settings
from app.main import create_app
from app.models import ModelMetadata, create_model, save_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_xray_bytes(
    width: int = 256,
    height: int = 256,
    seed: int = 7,
    fmt: str = "PNG",
) -> bytes:
    """Deterministic synthetic grayscale-ish image bytes with usable variance."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = 60 + 40 * np.sin(yy / height * np.pi)
    image = base + rng.normal(0, 18, (height, width))
    image += 25 * np.sin(xx / width * np.pi * 14)
    array = np.clip(image, 0, 255).astype(np.uint8)
    rgb = np.stack([array] * 3, axis=-1)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, fmt)
    return buffer.getvalue()


@pytest.fixture()
def sample_image_bytes() -> bytes:
    return make_xray_bytes()


@pytest.fixture()
def tiny_checkpoint(tmp_path: Path) -> Path:
    """A 2-label binary EfficientNet-B0 checkpoint with random weights."""
    model = create_model("efficientnet_b0", num_classes=2, dropout=0.1)
    metadata = ModelMetadata(
        model_id="test-tiny",
        architecture="efficientnet_b0",
        labels=["Normal", "Pneumonia"],
        task_type="binary",
        input_size=[224, 224],
        model_version="9.9.9-test",
        is_smoke_test=True,
    )
    path = tmp_path / "checkpoints" / "tiny" / "best.pt"
    save_checkpoint(path, model, metadata)
    return path


@pytest.fixture()
def test_settings(tmp_path: Path, tiny_checkpoint: Path) -> Settings:
    """Settings pointed at temporary directories with an isolated registry."""
    registry_path = tmp_path / "registry.json"
    import json

    registry_path.write_text(json.dumps({
        "models": [{
            "model_id": "test-tiny",
            "architecture": "efficientnet_b0",
            "task_type": "binary",
            "display_name": "Tiny test model",
            "description": "Random-init model used by the test suite.",
            "checkpoint_path": str(tiny_checkpoint),
            "model_version": "9.9.9-test",
            "input_size": [224, 224],
            "status_hint": "smoke_test",
            "dataset": "synthetic",
            "labels": ["Normal", "Pneumonia"],
            "training_summary": {},
            "notes": "test-only",
        }]
    }))
    return Settings(
        artifacts_dir=tmp_path,
        checkpoints_dir=tmp_path / "checkpoints",
        visualizations_dir=tmp_path / "visualizations",
        uploads_dir=tmp_path / "uploads",
        reports_dir=tmp_path / "reports",
        model_registry_path=registry_path,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        upload_max_size_mb=5,
        device="cpu",
        environment="test",
        log_level="WARNING",
        _env_file=None,  # never read a developer's .env during tests
    )


@pytest.fixture()
def app(test_settings: Settings):
    application = create_app(test_settings)
    application.state.model_service.evict_cache()
    return application


@pytest.fixture()
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest.fixture()
def sample_multilabel_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, (80, 3)).astype(np.int32)
    y_prob = np.clip(
        y_true * 0.55 + rng.random((80, 3)) * 0.4, 0.01, 0.99
    ).astype(np.float64)
    return y_true, y_prob


@pytest.fixture(scope="session")
def torch_seed():
    torch.manual_seed(0)
    np.random.seed(0)
    return None
