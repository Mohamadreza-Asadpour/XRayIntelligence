"""Lightweight file-based model registry.

The registry is a JSON file (``configs/models/registry.json``) describing every
known model: identifiers, architecture, label set, checkpoint location, status
and training metadata. It intentionally does *not* download anything or trust
client input; availability is derived from the filesystem state.

Status semantics (computed, never stored):

- ``available``      : checkpoint exists and loads safely.
- ``missing_weights``: registered, but the checkpoint file does not exist.
- ``invalid``        : checkpoint exists but fails validation/loading.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.core.exceptions import ModelNotFoundError
from app.models.architectures.registry_info import ARCHITECTURES
from app.models.model_loader import ModelBundle, load_model_bundle

MODEL_STATUSES = ("available", "missing_weights", "invalid")


@dataclass
class RegistryEntry:
    """A single registered model."""

    model_id: str
    architecture: str
    labels: list[str]
    task_type: str = "multi_label"
    display_name: str = ""
    description: str = ""
    checkpoint_path: str = ""
    model_version: str = "0.1.0"
    input_size: list[int] = field(default_factory=lambda: [224, 224])
    status_hint: str = "registered"  # authors' intent: "registered" | "smoke_test" | "production"
    dataset: str = "unspecified"
    training_summary: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> RegistryEntry:
        required = ("model_id", "architecture", "labels")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Registry entry missing required fields: {missing}")
        if data["architecture"] not in ARCHITECTURES:
            raise ValueError(
                f"Registry entry '{data['model_id']}' has unknown architecture "
                f"'{data['architecture']}'."
            )
        if not isinstance(data["labels"], list) or not data["labels"]:
            raise ValueError(f"Registry entry '{data['model_id']}' has no labels.")
        return cls(
            model_id=str(data["model_id"]),
            architecture=str(data["architecture"]),
            labels=[str(label) for label in data["labels"]],
            task_type=str(data.get("task_type", "multi_label")),
            display_name=str(data.get("display_name", "")),
            description=str(data.get("description", "")),
            checkpoint_path=str(data.get("checkpoint_path", "")),
            model_version=str(data.get("model_version", "0.1.0")),
            input_size=[int(v) for v in data.get("input_size", [224, 224])],
            status_hint=str(data.get("status_hint", "registered")),
            dataset=str(data.get("dataset", "unspecified")),
            training_summary=dict(data.get("training_summary") or {}),
            notes=str(data.get("notes", "")),
        )


class ModelRegistry:
    """Thread-safe, file-backed model registry with availability resolution."""

    def __init__(self, registry_path: Path, checkpoints_base: Path) -> None:
        self.registry_path = Path(registry_path)
        self.checkpoints_base = Path(checkpoints_base)
        self._lock = threading.Lock()
        self._entries: dict[str, RegistryEntry] = {}
        self.reload()

    # ------------------------------------------------------------- persistence
    def reload(self) -> None:
        """(Re)read the registry file; tolerate an absent file (empty registry)."""
        with self._lock:
            if not self.registry_path.is_file():
                self._entries = {}
                return
            try:
                raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Model registry '{self.registry_path}' is not valid JSON: {exc}"
                ) from exc
            entries: dict[str, RegistryEntry] = {}
            models = raw.get("models", raw) if isinstance(raw, dict) else raw
            if not isinstance(models, list):
                raise ValueError("Model registry must contain a 'models' list.")
            for item in models:
                entry = RegistryEntry.from_dict(item)
                if entry.model_id in entries:
                    raise ValueError(f"Duplicate model_id '{entry.model_id}' in registry.")
                entries[entry.model_id] = entry
            self._entries = entries

    def save(self) -> None:
        with self._lock:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "models": [entry.to_dict() for entry in self._entries.values()]
            }
            self.registry_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8"
            )

    # ------------------------------------------------------------------ lookup
    def list_entries(self) -> list[RegistryEntry]:
        return list(self._entries.values())

    def get(self, model_id: str) -> RegistryEntry:
        entry = self._entries.get(model_id)
        if entry is None:
            raise ModelNotFoundError(
                f"Model '{model_id}' is not registered.",
                details={"registered": sorted(self._entries)},
            )
        return entry

    def get_default_model_id(self) -> str | None:
        """Prefer a smoke-test entry (explicitly marked safe-to-demo), else first."""
        for entry in self._entries.values():
            if entry.status_hint == "smoke_test":
                return entry.model_id
        return next(iter(self._entries), None)

    def upsert(self, entry: RegistryEntry) -> None:
        with self._lock:
            self._entries[entry.model_id] = entry
        self.save()

    # ------------------------------------------------------- availability logic
    def checkpoint_file(self, entry: RegistryEntry) -> Path:
        path = Path(entry.checkpoint_path)
        if not path.is_absolute():
            path = self.checkpoints_base / path
        return path

    def resolve_status(self, entry: RegistryEntry, deep: bool = False) -> dict:
        """Return computed availability for an entry.

        ``deep=True`` additionally performs a full safe load (used on demand,
        not on list endpoints, to keep listings fast).
        """
        path = self.checkpoint_file(entry)
        if not path.is_file():
            return {
                "status": "missing_weights",
                "available": False,
                "reason": (
                    "Checkpoint file not found. Obtain or train weights and place them at "
                    f"'{entry.checkpoint_path}'. See docs/DATASETS.md and docs/TRAINING.md."
                ),
                "checkpoint_path": str(path),
            }
        if deep:
            try:
                self.load_bundle(entry)
            except Exception as exc:
                return {
                    "status": "invalid",
                    "available": False,
                    "reason": f"Checkpoint failed validation: {exc}",
                    "checkpoint_path": str(path),
                }
        return {
            "status": "available",
            "available": True,
            "reason": "",
            "checkpoint_path": str(path),
        }

    def load_bundle(self, entry: RegistryEntry, device: str = "cpu") -> ModelBundle:
        """Safely load the checkpoint for an entry into memory."""
        return load_model_bundle(
            self.checkpoint_file(entry),
            device=device,
            expected={
                "architecture": entry.architecture,
                "labels": entry.labels,
                "task_type": entry.task_type,
            },
        )
