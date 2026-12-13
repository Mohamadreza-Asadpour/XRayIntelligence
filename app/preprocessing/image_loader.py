"""Image decoding and loading utilities.

All loaders return RGB PIL images: X-ray sources are usually grayscale, but
torchvision pretrained backbones and Grad-CAM overlay rendering expect 3-channel
input, so a single, explicit conversion point keeps training and inference
identical.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

from app.core.exceptions import CorruptedImageError
from app.core.security import ensure_path_within


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Decode raw bytes into an RGB PIL image.

    Handles EXIF orientation, palette/alpha/CMYK modes. Raises
    CorruptedImageError on decode failure.
    """
    try:
        image: Image.Image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        if image.mode == "RGBA":
            # Composite onto a black background (X-rays are dark-field images).
            background = Image.new("RGB", image.size, (0, 0, 0))
            background.paste(image, mask=image.split()[-1])
            image = background
        elif image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except CorruptedImageError:
        raise
    except Exception as exc:
        raise CorruptedImageError(f"Image decoding failed: {exc}") from exc


def load_image_from_path(path, base_dir=None) -> Image.Image:
    """Load an image from disk with optional path-containment enforcement."""
    path = ensure_path_within(base_dir, path) if base_dir else path.resolve()
    if not path.is_file():
        raise CorruptedImageError(f"Image file not found: {path}")
    return load_image_from_bytes(path.read_bytes())


def image_to_array(image: Image.Image) -> np.ndarray:
    """RGB PIL image -> HWC uint8 numpy array."""
    return np.asarray(image, dtype=np.uint8)
