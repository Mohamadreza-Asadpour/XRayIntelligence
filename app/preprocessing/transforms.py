"""Train / inference transform builders.

Design rules
------------
* Inference uses torchvision transforms only: resize -> center crop -> tensor ->
  normalize. Deterministic and identical across training validation and serving.
* Training augmentation defaults are deliberately conservative (small affine,
  horizontal flip) because aggressive photometric transforms (histogram
  equalisation, heavy CLAHE, colour jitter) can destroy clinically relevant
  intensity information in radiographs. Optional stronger augmentations must be
  enabled explicitly in the experiment config, never silently applied.

Augmentation is implemented with ``albumentations`` (spatial transforms operate
on uint8 HWC arrays) and then normalized with the *same* statistics the model
will see at inference time.
"""

from __future__ import annotations

from typing import Any

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torchvision import transforms

from app.preprocessing.normalization import IMAGENET_MEAN, IMAGENET_STD

DEFAULT_INPUT_SIZE = (224, 224)


def build_inference_transform(
    input_size: tuple[int, int] | int = DEFAULT_INPUT_SIZE,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic transform used for validation and serving."""
    if isinstance(input_size, int):
        input_size = (input_size, input_size)
    return transforms.Compose(
        [
            transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_train_transform(
    input_size: tuple[int, int] | int = DEFAULT_INPUT_SIZE,
    mean: tuple[float, ...] = IMAGENET_MEAN,
    std: tuple[float, ...] = IMAGENET_STD,
    augmentation: dict[str, Any] | None = None,
) -> A.Compose:
    """Training transform with explicitly opt-in augmentation.

    ``augmentation`` keys (all optional, all conservative by default):

    - ``horizontal_flip_p``: probability of horizontal flip (default 0.5).
    - ``vertical_flip_p``: probability of vertical flip (default 0.0 - anatomy
      is orientation-sensitive).
    - ``shift_limit`` / ``scale_limit`` / ``rotate_limit``: affine jitter.
    - ``clahe_p``: probability of CLAHE application (default 0.0 - opt-in only;
      may alter clinically relevant intensity cues).
    """
    if isinstance(input_size, int):
        input_size = (input_size, input_size)
    aug = augmentation or {}
    spatial = A.Compose(
        [
            A.Resize(height=input_size[0], width=input_size[1]),
            A.Affine(
                scale=1.0 + float(aug.get("scale_limit", 0.05)),
                translate_percent={"x": float(aug.get("shift_limit", 0.05)), "y": float(aug.get("shift_limit", 0.05))},
                rotate=float(aug.get("rotate_limit", 7)),
                p=0.5,
            ),
            A.HorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
            A.VerticalFlip(p=float(aug.get("vertical_flip_p", 0.0))),
        ]
    )
    photometric: list[A.BasicTransform] = []
    clahe_p = float(aug.get("clahe_p", 0.0))
    if clahe_p > 0:
        photometric.append(A.CLAHE(p=clahe_p))

    return A.Compose(
        [
            *spatial.transforms,
            *photometric,
            A.Normalize(mean=list(mean), std=list(std)),
            ToTensorV2(),
        ]
    )


def apply_inference_transform(
    image: Image.Image,
    transform: transforms.Compose,
) -> torch.Tensor:
    """PIL image -> normalized CHW float tensor ready for the model."""
    tensor = transform(image)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    return tensor


def tensor_to_display_image(tensor: torch.Tensor) -> np.ndarray:
    """Inverse-normalize a single CHW tensor back to an HWC uint8 image.

    Used by Grad-CAM to overlay heatmaps on the exact pixels the model saw.
    """
    if tensor.ndim != 3:
        raise ValueError(f"Expected CHW tensor, got shape {tuple(tensor.shape)}")
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    # Support custom statistics recorded on the tensor itself.
    if hasattr(tensor, "medvision_mean") and hasattr(tensor, "medvision_std"):
        mean = torch.tensor(tensor.medvision_mean).view(3, 1, 1)  # type: ignore[attr-defined]
        std = torch.tensor(tensor.medvision_std).view(3, 1, 1)  # type: ignore[attr-defined]
    display = tensor.cpu().float() * std + mean
    return (display.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
