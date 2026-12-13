"""Unit tests for transforms and normalization utilities."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from app.preprocessing import (
    IMAGENET_MEAN,
    apply_inference_transform,
    build_inference_transform,
    build_train_transform,
    compute_dataset_statistics,
    resolve_normalization,
)


class TestTransforms:
    def test_inference_transform_shape(self, sample_image_bytes):
        image = Image.open(__import__("io").BytesIO(sample_image_bytes))
        transform = build_inference_transform((128, 128))
        tensor = apply_inference_transform(image, transform)
        assert tensor.shape == (1, 3, 128, 128)
        assert tensor.dtype == torch.float32

    def test_train_transform_output_range(self):
        transform = build_train_transform((64, 64))
        image = np.asarray(Image.new("RGB", (80, 80), 120))
        tensor = transform(image=image)["image"]
        assert tensor.shape == (3, 64, 64)
        # Normalized with ImageNet stats: values are z-scaled, not [0,1].
        assert -6.0 < float(tensor.min()) <= float(tensor.max()) < 12.0

    def test_train_transform_structure(self):
        transform = build_train_transform((64, 64), augmentation={"horizontal_flip_p": 1.0})
        image = np.array(Image.new("RGB", (64, 64), 100))
        image[10, :, :] = 255
        out1 = transform(image=image)["image"]
        out2 = transform(image=image)["image"]
        # Stochastic transform: only assert structure (determinism is validated
        # end-to-end by the seeded synthetic dataset test).
        assert out1.shape == out2.shape == (3, 64, 64)

    def test_default_normalization_is_imagenet(self):
        assert IMAGENET_MEAN == (0.485, 0.456, 0.406)
        mean, std = resolve_normalization(None)
        assert mean == IMAGENET_MEAN

    def test_resolve_normalization_from_metadata(self):
        mean, std = resolve_normalization({"normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}})
        assert mean == (0.5, 0.5, 0.5)
        assert std == (0.25, 0.25, 0.25)


class TestDatasetStatistics:
    def test_statistics_on_simple_dataset(self):
        images = [Image.new("RGB", (32, 32), 60) for _ in range(4)]
        dataset = [(img, 0) for img in images]
        stats = compute_dataset_statistics(dataset, sample_limit=4)
        assert 3 == len(stats["mean"]) == len(stats["std"])
        assert stats["images_sampled"] == 4
        # Constant images -> std ~ 0
        assert all(s < 1e-3 for s in stats["std"])
