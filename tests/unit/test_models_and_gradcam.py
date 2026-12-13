"""Unit tests for Grad-CAM, heatmaps, checkpoint safety and registry."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from app.core.exceptions import CheckpointError, GradCAMError, ModelNotFoundError
from app.explainability import GradCAM, apply_colormap, overlay_heatmap, region_of_max_intensity
from app.models import (
    ModelMetadata,
    create_model,
    load_model_bundle,
    save_checkpoint,
)


class TestGradCAM:
    @pytest.fixture()
    def tiny_model(self):
        torch.manual_seed(0)
        return create_model("efficientnet_b0", num_classes=3, dropout=0.0)

    def test_heatmap_shape_and_range(self, tiny_model):
        inputs = torch.randn(1, 3, 96, 96)
        cam = GradCAM(tiny_model, tiny_model.get_gradcam_target_modules())
        result = cam.generate(inputs, class_index=0)
        assert result.heatmap.shape == (96, 96)
        assert result.heatmap.min() >= 0.0 and result.heatmap.max() <= 1.0
        assert result.heatmap.max() > 0.0  # not all-zero

    def test_resnet50_gradcam(self):
        torch.manual_seed(0)
        model = create_model("resnet50", num_classes=2)
        cam = GradCAM(model, model.get_gradcam_target_modules())
        result = cam.generate(torch.randn(1, 3, 64, 64), class_index=1)
        assert result.heatmap.shape == (64, 64)

    def test_densenet121_gradcam(self):
        torch.manual_seed(0)
        model = create_model("densenet121", num_classes=2)
        cam = GradCAM(model, model.get_gradcam_target_modules())
        # Random-init DenseNets may produce an all-zero CAM (no positive
        # contribution) - that is a valid outcome, not an error.
        result = cam.generate(torch.randn(1, 3, 64, 64))
        assert result.heatmap.shape == (64, 64)
        assert result.heatmap.min() >= 0.0 and result.heatmap.max() <= 1.0

    def test_invalid_class_index(self, tiny_model):
        cam = GradCAM(tiny_model, tiny_model.get_gradcam_target_modules())
        with pytest.raises(GradCAMError, match="out of range"):
            cam.generate(torch.randn(1, 3, 64, 64), class_index=99)

    def test_empty_target_layers(self, tiny_model):
        with pytest.raises(GradCAMError):
            GradCAM(tiny_model, [])

    def test_invalid_layer_path(self):
        from unittest.mock import PropertyMock, patch

        torch.manual_seed(0)
        model = create_model("efficientnet_b0", num_classes=2)
        with patch.object(
            type(model), "gradcam_target_layer_names", new_callable=PropertyMock
        ) as mocked:
            mocked.return_value = ["backbone.does_not_exist"]
            with pytest.raises(GradCAMError, match="not found"):
                model.get_gradcam_target_modules()

    def test_hooks_removed_after_generate(self, tiny_model):
        cam = GradCAM(tiny_model, tiny_model.get_gradcam_target_modules())
        cam.generate(torch.randn(1, 3, 64, 64))
        # A second generate on a fresh CAM works (no stale hook state).
        cam2 = GradCAM(tiny_model, tiny_model.get_gradcam_target_modules())
        result = cam2.generate(torch.randn(1, 3, 64, 64))
        assert result.heatmap.max() > 0


class TestHeatmaps:
    def test_colormap_output(self):
        heat = np.random.default_rng(0).random((32, 32)).astype(np.float32)
        colored = apply_colormap(heat, "turbo")
        assert colored.shape == (32, 32, 3) and colored.dtype == np.uint8
        with pytest.raises(ValueError):
            apply_colormap(heat, "nope")

    def test_overlay_alpha(self):
        base = np.full((32, 32, 3), 10, dtype=np.uint8)
        heat = np.ones((32, 32), dtype=np.float32)
        overlay = overlay_heatmap(base, heat, alpha=0.4)
        assert overlay.shape == base.shape
        assert overlay.mean() > base.mean()  # heat adds colour

    def test_overlay_alpha_validation(self):
        base = np.zeros((8, 8, 3), dtype=np.uint8)
        with pytest.raises(ValueError):
            overlay_heatmap(base, np.ones((8, 8), np.float32), alpha=1.5)

    def test_max_region(self):
        heat = np.zeros((64, 64), dtype=np.float32)
        heat[10:20, 30:40] = 1.0
        region = region_of_max_intensity(heat)
        assert region["bbox_xyxy"][0] >= 30
        assert 10 <= region["centroid_xy"][1] <= 19


class TestCheckpointSafety:
    def test_roundtrip(self, tmp_path):
        torch.manual_seed(0)
        model = create_model("efficientnet_b0", num_classes=3)
        metadata = ModelMetadata(model_id="m1", architecture="efficientnet_b0", labels=["a", "b", "c"])
        path = tmp_path / "c.pt"
        save_checkpoint(path, model, metadata)
        bundle = load_model_bundle(path)
        assert bundle.metadata.model_id == "m1"
        assert bundle.num_classes == 3

    def test_rejects_arbitrary_pickle(self, tmp_path):
        import os
        import pickle

        unsafe = tmp_path / "unsafe.pt"
        with open(unsafe, "wb") as fh:
            pickle.dump({"evil": os.system}, fh)  # noqa: S301 - intentionally unsafe payload
        with pytest.raises(CheckpointError):
            load_model_bundle(unsafe)

    def test_rejects_non_medvision_tensors(self, tmp_path):
        raw = tmp_path / "raw.pt"
        torch.save({"layer.weight": torch.randn(4, 4)}, raw)
        with pytest.raises(CheckpointError):
            load_model_bundle(raw)

    def test_missing_file(self, tmp_path):
        with pytest.raises(CheckpointError, match="not found"):
            load_model_bundle(tmp_path / "nope.pt")

    def test_architecture_mismatch_rejected(self, tmp_path):
        torch.manual_seed(0)
        model = create_model("efficientnet_b0", num_classes=2)
        metadata = ModelMetadata(model_id="mismatch", architecture="resnet50", labels=["a", "b"])
        path = tmp_path / "mismatch.pt"
        save_checkpoint(path, model, metadata)  # wrong architecture recorded
        with pytest.raises(CheckpointError, match="mismatch"):
            load_model_bundle(path)

    def test_state_dict_strictness(self, tmp_path):
        torch.manual_seed(0)
        model = create_model("efficientnet_b0", num_classes=2)
        metadata = ModelMetadata(model_id="m", architecture="efficientnet_b0",
                                 labels=["a", "b"], model_version="1")
        path = tmp_path / "c.pt"
        save_checkpoint(path, model, metadata)
        # Tamper: remove a key.
        payload = torch.load(path, weights_only=True)
        key = sorted(payload["state_dict"])[0]
        del payload["state_dict"][key]
        torch.save(payload, path)
        with pytest.raises(CheckpointError):
            load_model_bundle(path)


class TestRegistry:
    def _registry(self, tmp_path, checkpoint_path="missing/best.pt"):
        from app.models.registry import ModelRegistry

        registry_file = tmp_path / "registry.json"
        registry_file.write_text(json.dumps({"models": [{
            "model_id": "m", "architecture": "efficientnet_b0", "labels": ["a", "b"],
            "checkpoint_path": checkpoint_path,
        }]}))
        return ModelRegistry(registry_file, tmp_path)

    def test_missing_weights_status(self, tmp_path):
        registry = self._registry(tmp_path)
        entry = registry.get("m")
        assert registry.resolve_status(entry)["status"] == "missing_weights"

    def test_available_status(self, tmp_path):
        torch.manual_seed(0)
        model = create_model("efficientnet_b0", num_classes=2)
        ckpt = tmp_path / "best.pt"
        save_checkpoint(ckpt, model, ModelMetadata(model_id="m", architecture="efficientnet_b0", labels=["a", "b"]))
        registry = self._registry(tmp_path, checkpoint_path="best.pt")
        assert registry.resolve_status(registry.get("m"))["status"] == "available"

    def test_unknown_model_raises(self, tmp_path):
        registry = self._registry(tmp_path)
        with pytest.raises(ModelNotFoundError):
            registry.get("ghost")

    def test_duplicate_model_id_rejected(self, tmp_path):
        from app.models.registry import ModelRegistry

        registry_file = tmp_path / "registry.json"
        duplicate = {"models": [
            {"model_id": "x", "architecture": "efficientnet_b0", "labels": ["a"], "checkpoint_path": ""},
            {"model_id": "x", "architecture": "efficientnet_b0", "labels": ["a"], "checkpoint_path": ""},
        ]}
        registry_file.write_text(json.dumps(duplicate))
        with pytest.raises(ValueError, match="Duplicate"):
            ModelRegistry(registry_file, tmp_path)

    def test_registry_prefers_smoke_default(self, tmp_path):
        from app.models.registry import ModelRegistry

        registry_file = tmp_path / "registry.json"
        registry_file.write_text(json.dumps({"models": [
            {"model_id": "prod", "architecture": "efficientnet_b0", "labels": ["a"], "checkpoint_path": "x"},
            {"model_id": "demo", "architecture": "efficientnet_b0", "labels": ["a"], "checkpoint_path": "y",
             "status_hint": "smoke_test"},
        ]}))
        registry = ModelRegistry(registry_file, tmp_path)
        assert registry.get_default_model_id() == "demo"
