"""Normalization constants and dataset statistics helpers.

The ImageNet statistics are used by default because every supported backbone is
initialized from ImageNet-pretrained weights during transfer learning. Dataset
specific statistics can be computed with :func:`compute_dataset_statistics` and
then propagated through the checkpoint metadata so that *inference always uses
the exact statistics the model was trained with*.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

# Standard ImageNet channel statistics (RGB).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: Fixed grayscale reference statistics for plain chest X-ray inference when a
#: checkpoint does not carry its own statistics (backwards compatibility).
GRAYSCALE_MEAN = (0.5, 0.5, 0.5)
GRAYSCALE_STD = (0.25, 0.25, 0.25)


def resolve_normalization(metadata: dict | None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return (mean, std) from checkpoint metadata with sensible defaults."""
    if not metadata:
        return IMAGENET_MEAN, IMAGENET_STD
    norm = metadata.get("normalization") or {}
    mean = tuple(norm.get("mean", IMAGENET_MEAN))
    std = tuple(norm.get("std", IMAGENET_STD))
    if len(mean) != 3 or len(std) != 3:
        return IMAGENET_MEAN, IMAGENET_STD
    return mean, std  # type: ignore[return-value]


def compute_dataset_statistics(
    dataset: Dataset,
    sample_limit: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-channel mean/std over (up to) ``sample_limit`` raw samples.

    The dataset must yield RGB PIL images (i.e. expose ``__getitem__`` returning
    ``(image, target)`` tuples, as all MedVision training datasets do). The RNG
    is seeded so statistics are reproducible.
    """
    rng = np.random.default_rng(seed)
    total = len(dataset)  # type: ignore[arg-type]
    if total == 0:
        raise ValueError("Cannot compute statistics on an empty dataset.")
    indices = rng.permutation(total)[: min(total, sample_limit)]

    running_sum = np.zeros(3, dtype=np.float64)
    running_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for idx in indices:
        item = dataset[int(idx)]
        image = item[0] if isinstance(item, tuple) else item
        if isinstance(image, torch.Tensor):
            arr = image.permute(1, 2, 0).numpy()
        else:
            arr = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0
        running_sum += arr.reshape(-1, 3).sum(axis=0)
        running_sq += (arr.reshape(-1, 3) ** 2).sum(axis=0)
        count += arr.shape[0]

    mean = running_sum / count
    std = np.sqrt(np.maximum(running_sq / count - mean**2, 1e-12))
    return {
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "pixels_sampled": float(count),
        "images_sampled": float(len(indices)),
    }
