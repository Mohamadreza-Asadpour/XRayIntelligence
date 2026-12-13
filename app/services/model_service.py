"""Model service: registry access, availability resolution, predictor cache."""

from __future__ import annotations

import logging

from app.core.config import Settings
from app.core.exceptions import ModelNotAvailableError, ModelNotFoundError
from app.models.architectures.registry_info import get_architecture_info
from app.models.model_loader import ModelBundle
from app.models.registry import ModelRegistry, RegistryEntry
from app.schemas.analysis import ModelSummary

logger = logging.getLogger(__name__)

SMOKE_TEST_NOTE = (
    "SMOKE-TEST WEIGHTS: trained on synthetic images to verify the pipeline only. "
    "Predictions carry no medical meaning."
)


class ModelService:
    """High-level access to the model registry for API layers."""

    def __init__(self, registry: ModelRegistry, settings: Settings) -> None:
        self.registry = registry
        self.settings = settings
        # Only one bundle per process is held open at a time (4GB-RAM friendly).
        self._cached_model_id: str | None = None
        self._cached_bundle: ModelBundle | None = None

    # ------------------------------------------------------------------ lookup
    def summary(self, entry: RegistryEntry) -> ModelSummary:
        status = self.registry.resolve_status(entry)
        info = get_architecture_info(entry.architecture)
        metadata_note = entry.notes
        return ModelSummary(
            model_id=entry.model_id,
            display_name=entry.display_name or entry.model_id,
            architecture=entry.architecture,
            architecture_display_name=info.display_name,
            architecture_description=info.description,
            task_type=entry.task_type,
            labels=entry.labels,
            num_labels=len(entry.labels),
            input_size=entry.input_size,
            model_version=entry.model_version,
            dataset=entry.dataset,
            status=status["status"],
            available=status["available"],
            status_reason=status["reason"],
            status_hint=entry.status_hint,
            gradcam_supported=info.gradcam_supported,
            parameter_count_millions=info.parameter_count_millions,
            is_smoke_test=entry.status_hint == "smoke_test",
            training_summary=entry.training_summary,
            notes=metadata_note,
        )

    def list_summaries(self) -> list[ModelSummary]:
        return [self.summary(entry) for entry in self.registry.list_entries()]

    def get_entry(self, model_id: str | None) -> RegistryEntry:
        if model_id is None:
            default_id = self.registry.get_default_model_id()
            if default_id is None:
                raise ModelNotFoundError(
                    "No models are registered. Register a model in "
                    "configs/models/registry.json or run the smoke-checkpoint script."
                )
            return self.registry.get(default_id)
        return self.registry.get(model_id)

    def require_available_entry(self, model_id: str | None) -> RegistryEntry:
        entry = self.get_entry(model_id)
        status = self.registry.resolve_status(entry)
        if not status["available"]:
            raise ModelNotAvailableError(
                f"Model '{entry.model_id}' cannot serve inference: {status['reason']}",
                details={"model_id": entry.model_id, "status": status["status"]},
            )
        return entry

    # --------------------------------------------------------------- lifecycle
    def load_bundle(self, entry: RegistryEntry) -> ModelBundle:
        """Load (or reuse a cached) bundle for the given entry."""
        if (
            self._cached_bundle is not None
            and self._cached_model_id == entry.model_id
        ):
            return self._cached_bundle
        device = self.settings.resolved_device
        bundle = self.registry.load_bundle(entry, device=str(device))
        self._cached_model_id = entry.model_id
        self._cached_bundle = bundle
        logger.info(
            "Loaded model '%s' (%s, %d labels) from %s onto %s",
            entry.model_id,
            entry.architecture,
            len(entry.labels),
            bundle.checkpoint_path.name,
            device,
        )
        return bundle

    def evict_cache(self) -> None:
        self._cached_bundle = None
        self._cached_model_id = None

    def reload_registry(self) -> None:
        self.registry.reload()
        self.evict_cache()
