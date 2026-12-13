"""Safe checkpoint persistence and loading.

Security model
--------------
* Checkpoints are written with a strict envelope: ``{"format_version", "state_dict",
  "metadata"}`` where metadata contains only JSON primitives.
* Loading uses ``torch.load(..., weights_only=True)`` so arbitrary pickled code
  cannot execute. Untrusted serialized files are therefore never executed.
* The state dict is loaded with ``strict=True`` after validating that the
  checkpoint's recorded architecture / class count match the target model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch

from app.core.exceptions import CheckpointError
from app.models.architectures import MedVisionModel, create_model

CHECKPOINT_FORMAT_VERSION = 2


@dataclass
class ModelMetadata:
    """Everything needed to reproduce inference from a checkpoint."""

    model_id: str
    architecture: str
    labels: list[str]
    task_type: str = "multi_label"  # "multi_label" | "binary"
    input_size: list[int] = field(default_factory=lambda: [224, 224])
    normalization: dict[str, list[float]] = field(
        default_factory=lambda: {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
    )
    model_version: str = "0.1.0"
    training_summary: dict = field(default_factory=dict)
    dataset: str = "unspecified"
    notes: str = ""
    is_smoke_test: bool = False
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "labels": list(self.labels),
            "task_type": self.task_type,
            "input_size": list(self.input_size),
            "normalization": self.normalization,
            "model_version": self.model_version,
            "training_summary": self.training_summary,
            "dataset": self.dataset,
            "notes": self.notes,
            "is_smoke_test": self.is_smoke_test,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ModelMetadata:
        return cls(
            model_id=str(data["model_id"]),
            architecture=str(data["architecture"]),
            labels=[str(label) for label in data["labels"]],
            task_type=str(data.get("task_type", "multi_label")),
            input_size=[int(v) for v in data.get("input_size", [224, 224])],
            normalization=dict(data.get("normalization") or {}),
            model_version=str(data.get("model_version", "0.1.0")),
            training_summary=dict(data.get("training_summary") or {}),
            dataset=str(data.get("dataset", "unspecified")),
            notes=str(data.get("notes", "")),
            is_smoke_test=bool(data.get("is_smoke_test", False)),
            created_at=str(data.get("created_at", "")),
        )


@dataclass
class ModelBundle:
    """A model loaded and ready for inference, with its metadata."""

    model: MedVisionModel
    metadata: ModelMetadata
    checkpoint_path: Path

    @property
    def num_classes(self) -> int:
        return len(self.metadata.labels)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    metadata: ModelMetadata,
) -> Path:
    """Persist a model + metadata envelope. Parent dirs are created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "state_dict": model.state_dict(),
        "metadata": metadata.to_dict(),
    }
    torch.save(payload, path)
    return path


def load_checkpoint_raw(path: Path) -> dict:
    """Load a checkpoint with weights_only=True and validate the envelope.

    Raises:
        CheckpointError: missing file, unsupported format or bad envelope.
    """
    if not path.is_file():
        raise CheckpointError(f"Checkpoint file not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(
            f"Checkpoint '{path.name}' could not be loaded safely "
            f"(weights_only mode rejected it): {exc}"
        ) from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise CheckpointError(
            f"Checkpoint '{path.name}' is not a MedVision checkpoint envelope."
        )
    fmt = payload.get("format_version")
    if fmt not in (1, CHECKPOINT_FORMAT_VERSION):
        raise CheckpointError(
            f"Checkpoint format version {fmt!r} is not supported "
            f"(supported: 1, {CHECKPOINT_FORMAT_VERSION})."
        )
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or "labels" not in metadata:
        raise CheckpointError(
            f"Checkpoint '{path.name}' is missing required metadata (labels)."
        )
    return payload


def validate_checkpoint_metadata(metadata: dict, expected: dict | None = None) -> ModelMetadata:
    """Validate parsed metadata, optionally against registry expectations."""
    try:
        parsed = ModelMetadata.from_dict(metadata)
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError(f"Checkpoint metadata is invalid: {exc}") from exc
    if not parsed.labels:
        raise CheckpointError("Checkpoint metadata has an empty label list.")
    if parsed.architecture not in ("resnet50", "densenet121", "efficientnet_b0"):
        raise CheckpointError(
            f"Checkpoint architecture '{parsed.architecture}' is not supported."
        )
    if parsed.task_type not in ("multi_label", "binary"):
        raise CheckpointError(f"Unknown task_type '{parsed.task_type}'.")
    if expected:
        for key, value in expected.items():
            if parsed.to_dict().get(key) != value:
                raise CheckpointError(
                    f"Checkpoint mismatch: {key}={parsed.to_dict().get(key)!r} "
                    f"but registry expects {value!r}."
                )
    return parsed


def load_model_bundle(
    checkpoint_path: Path,
    *,
    device: torch.device | str = "cpu",
    expected: dict | None = None,
) -> ModelBundle:
    """Load, validate and materialise a model bundle ready for inference.

    Steps: envelope validation -> metadata validation -> architecture
    construction -> strict state-dict load -> eval mode / move to device.
    """
    payload = load_checkpoint_raw(checkpoint_path)
    metadata = validate_checkpoint_metadata(payload["metadata"], expected=expected)

    state_dict = payload["state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise CheckpointError("Checkpoint state_dict is empty or invalid.")

    model = create_model(metadata.architecture, num_classes=len(metadata.labels))
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(
            f"Checkpoint does not match the '{metadata.architecture}' architecture "
            f"with {len(metadata.labels)} outputs: {exc}"
        ) from exc
    model.eval()
    model.to(device)
    return ModelBundle(model=model, metadata=metadata, checkpoint_path=checkpoint_path)


def export_metadata_sidecar(checkpoint_path: Path) -> Path:
    """Write a human-readable JSON next to a checkpoint (for inspection)."""
    payload = load_checkpoint_raw(checkpoint_path)
    sidecar = checkpoint_path.with_suffix(".metadata.json")
    sidecar.write_text(json.dumps(payload["metadata"], indent=2), encoding="utf-8")
    return sidecar
