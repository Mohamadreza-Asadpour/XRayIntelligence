"""Synthetic chest X-ray-like dataset for pipeline verification.

IMPORTANT: images are procedurally generated intensity patterns, NOT medical
data. This dataset exists so developers can verify the whole training ->
checkpoint -> inference -> Grad-CAM chain without downloading any restricted
dataset. Models trained on it are smoke tests by definition and are labelled
``smoke_test`` in the registry; their predictions have no clinical meaning.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from app.preprocessing.transforms import DEFAULT_INPUT_SIZE


def _synthesize_image(
    label_vector: np.ndarray,
    input_size: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a synthetic 'radiograph' with label-dependent structures.

    Deterministic given the RNG state: class-distinguishing features are added
    (e.g. strong horizontal density bands, bright focal circles), then noise -
    so a model *can* learn the mapping, letting training actually converge.
    """
    h, w = input_size
    yy, xx = np.mgrid[0:h, 0:w]
    base = 40 + 25 * np.sin(yy / h * np.pi)  # torso-like vertical profile
    image = np.stack([base] * 3, axis=-1).astype(np.float32)

    # Rib-like vertical streaks.
    image += (12 * np.sin(xx / w * np.pi * 18 + rng.normal(0, 0.2)))[:, :, None]

    n_classes = len(label_vector)
    for class_idx, active in enumerate(label_vector):
        if active < 0.5:
            continue
        cx = rng.uniform(0.25, 0.75) * w
        cy = rng.uniform(0.2, 0.5 + 0.5 * class_idx / max(1, n_classes - 1)) * h
        radius = rng.uniform(w * 0.05, w * 0.12)
        distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        image += 70 * np.exp(-(distance / radius) ** 2)[:, :, None]
        if class_idx % 2 == 0:  # add band-like structures
            image += 45 * np.exp(-((yy - cy) / (radius)) ** 2)[:, :, None]

    image += rng.normal(0, 10, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


class SyntheticXrayDataset(Dataset):
    """Procedurally generated multi-label dataset (not medical data)."""

    def __init__(
        self,
        n_samples: int,
        labels: list[str],
        input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
        transform=None,
        seed: int = 42,
        positive_rate: float = 0.35,
    ) -> None:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        self.labels = list(labels)
        self.input_size = input_size
        self.transform = transform
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.targets = (
            rng.random((n_samples, len(self.labels))) < positive_rate
        ).astype(np.float32)
        # Guarantee each label appears at least once (metrics need both classes).
        for col in range(len(self.labels)):
            self.targets[rng.integers(0, n_samples), col] = 1.0
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.targets)

    def _render(self, index: int) -> Image.Image:
        if index not in self._cache:
            rng = np.random.default_rng(self.seed + index)
            self._cache[index] = _synthesize_image(
                self.targets[index], self.input_size, rng
            )
        return Image.fromarray(self._cache[index]).convert("RGB")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self._render(index)
        if self.transform is not None:
            tensor = self.transform(image=np.asarray(image))["image"]
        else:
            tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        return tensor, torch.from_numpy(self.targets[index])

    def class_distribution(self) -> dict[str, int]:
        return {
            name: int(self.targets[:, i].sum()) for i, name in enumerate(self.labels)
        }
