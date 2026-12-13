"""Security helpers: file validation, hashing and path-traversal protection.

The platform never trusts client-supplied filenames. Uploads are stored under
generated UUID names; helpers in this module validate the *content* of uploads
rather than their names, and all artifact paths are resolved against a fixed
base directory so that path traversal is impossible.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from app.core.config import MAGIC_BYTES, SUPPORTED_CONTENT_TYPES, SUPPORTED_IMAGE_EXTENSIONS
from app.core.exceptions import ImageTooLargeError, UnsupportedImageFormatError


def sniff_image_format(data: bytes) -> str:
    """Detect the true image container from magic bytes.

    Raises:
        UnsupportedImageFormatError: if the payload is not a JPEG/PNG stream.
    """
    for signature, fmt in MAGIC_BYTES:
        if data.startswith(signature):
            return fmt
    raise UnsupportedImageFormatError(detected="unknown")


def validate_upload_size(data: bytes, max_bytes: int) -> None:
    if len(data) == 0:
        raise UnsupportedImageFormatError(detected="empty")
    if len(data) > max_bytes:
        raise ImageTooLargeError(size_bytes=len(data), max_bytes=max_bytes)


def validate_content_type(content_type: str | None) -> None:
    if content_type is not None and content_type.lower() not in SUPPORTED_CONTENT_TYPES:
        raise UnsupportedImageFormatError(detected=content_type)


def is_allowed_extension(filename: str | None) -> bool:
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[-1].lower() in SUPPORTED_IMAGE_EXTENSIONS


def sanitize_filename(filename: str | None) -> str:
    """Return a conservative display-only filename (never used for storage)."""
    if not filename:
        return "unnamed.png"
    name = unicodedata.normalize("NFKC", filename)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    name = name[:120] if name else "unnamed"
    return name


def sha256_hex(data: bytes) -> str:
    """Content hash - used for dedup/anonymised traceability, never for identity."""
    return hashlib.sha256(data).hexdigest()


def ensure_path_within(base_dir: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and guarantee it stays inside ``base_dir``.

    Prevents path traversal via ``..`` or symlinked components.

    Raises:
        ValueError: if the resolved path escapes the base directory.
    """
    base = base_dir.resolve()
    resolved = candidate.resolve()
    if base != resolved and base not in resolved.parents:
        raise ValueError(f"Path '{candidate}' escapes the allowed directory '{base}'")
    return resolved
