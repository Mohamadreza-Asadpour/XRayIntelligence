"""Analysis orchestration: validation -> inference -> persistence -> response."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from app.core.config import Settings
from app.core.exceptions import MedVisionError
from app.core.logging import request_id_var
from app.core.security import sanitize_filename, sha256_hex, validate_upload_size
from app.database.models import AnalysisRecord
from app.database.repository import AnalysisRepository
from app.explainability.visualization import save_combined_report_image
from app.inference.predictor import AnalysisOptions, AnalysisResult, Predictor
from app.models.model_loader import ModelBundle
from app.preprocessing.validation import ImageValidationReport, validate_image_bytes
from app.schemas.analysis import (
    AnalysisResponse,
    BatchAnalysisItem,
    BatchAnalysisResponse,
    ConfidenceInfo,
    GradCamInfo,
    GradCamRegion,
    InputSummary,
    ModelSummary,
    PredictionItem,
)
from app.services.history_service import HistoryService
from app.services.model_service import ModelService

logger = logging.getLogger(__name__)


class AnalysisService:
    """Coordinates single and batch image analyses."""

    def __init__(
        self,
        model_service: ModelService,
        settings: Settings,
        history_service: HistoryService | None = None,
    ) -> None:
        self.model_service = model_service
        self.settings = settings
        self.history_service = history_service or HistoryService(settings)

    # ------------------------------------------------------------------ single
    def analyze(
        self,
        image_bytes: bytes,
        filename: str | None,
        model_id: str | None,
        *,
        thresholds: list[float] | float | None = None,
        enable_gradcam: bool = True,
        gradcam_colormap: str = "turbo",
        gradcam_alpha: float = 0.4,
        gradcam_class_index: int | None = None,
    ) -> AnalysisResponse:
        entry = self.model_service.require_available_entry(model_id)
        bundle = self.model_service.load_bundle(entry)

        validate_upload_size(image_bytes, self.settings.upload_max_size_bytes)
        validation_report = validate_image_bytes(
            image_bytes,
            min_dim=self.settings.upload_min_image_dim,
            max_dim=self.settings.upload_max_image_dim,
        )

        predictor = Predictor(bundle, device=self.settings.resolved_device)
        options = AnalysisOptions(
            thresholds=thresholds,
            enable_gradcam=enable_gradcam,
            gradcam_colormap=gradcam_colormap,
            gradcam_alpha=gradcam_alpha,
            gradcam_class_index=gradcam_class_index,
        )
        result = predictor.analyze_bytes(
            image_bytes, options, validation_warnings=validation_report.warnings
        )

        analysis_id = str(uuid.uuid4())
        visualization_paths = self._persist_visualizations(
            analysis_id, result, enable_gradcam
        )

        model_summary = self.model_service.summary(entry)
        response = self._build_response(
            analysis_id=analysis_id,
            model_summary=model_summary,
            bundle=bundle,
            result=result,
            validation_report=validation_report,
            filename=filename,
            image_bytes=image_bytes,
        )

        self._persist_record(
            analysis_id, response, entry, result,
            validation_report, filename, image_bytes, visualization_paths,
        )
        return response

    # ------------------------------------------------------------------- batch
    def analyze_batch(
        self,
        images: list[tuple[bytes, str | None]],
        model_id: str | None,
        *,
        thresholds: list[float] | float | None = None,
        enable_gradcam: bool = False,
        gradcam_colormap: str = "turbo",
        gradcam_alpha: float = 0.4,
    ) -> BatchAnalysisResponse:
        batch_id = str(uuid.uuid4())
        results: list[BatchAnalysisItem] = []
        completed = failed = 0

        # Resolve the model once; report unavailability up-front for all items.
        try:
            entry = self.model_service.require_available_entry(model_id)
        except MedVisionError as exc:
            raise MedVisionError(
                f"Batch rejected: {exc.message}", details=exc.details
            ) from exc

        for index, (image_bytes, filename) in enumerate(images):
            try:
                response = self.analyze(
                    image_bytes,
                    filename,
                    entry.model_id,
                    thresholds=thresholds,
                    enable_gradcam=enable_gradcam,
                    gradcam_colormap=gradcam_colormap,
                    gradcam_alpha=gradcam_alpha,
                )
                top = max(response.predictions, key=lambda p: p.probability)
                results.append(
                    BatchAnalysisItem(
                        index=index,
                        filename=response.input.filename,
                        status="completed",
                        analysis_id=response.analysis_id,
                        top_label=top.label,
                        top_probability=round(top.probability, 6),
                    )
                )
                completed += 1
            except MedVisionError as exc:
                results.append(
                    BatchAnalysisItem(
                        index=index,
                        filename=sanitize_filename(filename),
                        status="failed",
                        error_code=exc.code,
                        error_message=exc.message,
                    )
                )
                failed += 1

        return BatchAnalysisResponse(
            batch_id=batch_id,
            status="completed" if failed == 0 else "partial_failure" if completed else "failed",
            model_id=entry.model_id,
            completed=completed,
            failed=failed,
            results=results,
            disclaimer=(
                "RESEARCH USE ONLY. Batch results are research outputs and are not "
                "medical diagnoses."
            ),
        )

    # ------------------------------------------------------------- persistence
    def _persist_visualizations(
        self,
        analysis_id: str,
        result: AnalysisResult,
        enable_gradcam: bool,
    ) -> dict[str, str]:
        paths: dict[str, str] = {}
        if not enable_gradcam or result.gradcam is None or result.gradcam.overlay_b64 == "":
            return paths
        try:
            from app.explainability.gradcam import resize_heatmap
            from app.explainability.heatmap import png_base64_to_array

            overlay_dir = self.settings.visualizations_dir / analysis_id
            _overlay_png = png_base64_to_array(result.gradcam.overlay_b64)
            combined_path = save_combined_report_image(
                result.image_rgb,
                resize_heatmap(png_base64_to_array(result.gradcam.heatmap_b64),
                               (result.image_rgb.shape[1], result.image_rgb.shape[0])),
                overlay_dir / "report.png",
                alpha=result.gradcam.alpha,
                colormap=result.gradcam.colormap,
            )
            paths = {"combined_report": str(combined_path)}
        except Exception as exc:
            logger.warning("Visualization persistence failed: %s", exc)
        return paths

    def _persist_record(
        self,
        analysis_id: str,
        response: AnalysisResponse,
        entry,
        result: AnalysisResult,
        validation_report: ImageValidationReport,
        filename: str | None,
        image_bytes: bytes,
        visualization_paths: dict[str, str],
    ) -> None:
        top = max(response.predictions, key=lambda p: p.probability)
        record = AnalysisRecord(
            id=analysis_id,
            status="completed",
            request_id=request_id_var.get(),
            model_id=entry.model_id,
            model_version=entry.model_version,
            model_architecture=entry.architecture,
            task_type=entry.task_type,
            labels=entry.labels,
            filename=sanitize_filename(filename),
            file_hash=sha256_hex(image_bytes),
            file_size_bytes=len(image_bytes),
            image_width=response.input.width,
            image_height=response.input.height,
            image_format=response.input.format,
            top_label=top.label,
            top_probability=top.probability,
            confidence_score=result.confidence.score,
            confidence_level=result.confidence.level,
            probabilities=[p.to_dict() for p in result.predictions],
            thresholds_used=[p.threshold for p in result.predictions],
            gradcam_available=bool(result.gradcam and result.gradcam.overlay_b64),
            visualization_paths=visualization_paths,
            device=result.device,
            duration_ms=result.timing.get("total_ms", 0.0),
            disclaimer_version=self.settings.disclaimer_version,
        )
        with self.history_service.db.session() as session:
            AnalysisRepository(session).create(record)
        if not self.settings.keep_uploaded_images:
            # Original pixels are never stored by default.
            logger.debug("Analysis %s persisted (image not retained).", analysis_id)

    # ------------------------------------------------------------ construction
    def _build_response(
        self,
        analysis_id: str,
        model_summary: ModelSummary,
        bundle: ModelBundle,
        result: AnalysisResult,
        validation_report: ImageValidationReport,
        filename: str | None,
        image_bytes: bytes,
    ) -> AnalysisResponse:
        gradcam = result.gradcam
        gradcam_info = GradCamInfo(
            available=bool(gradcam and gradcam.overlay_b64),
            target_layer=gradcam.target_layer if gradcam else "",
            colormap=gradcam.colormap if gradcam else "",
            alpha=gradcam.alpha if gradcam else None,
            images=gradcam.to_dict()["images"] if gradcam else {},
            max_region=(
                GradCamRegion(**gradcam.max_region) if gradcam and gradcam.max_region else None
            ),
            notes=gradcam.notes if gradcam else [],
            interpretation_limit=(
                "Grad-CAM highlights regions that influenced the model's prediction. "
                "It does NOT prove the highlighted regions contain disease."
            ),
            error=result.gradcam_error,
        )
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return AnalysisResponse(
            analysis_id=analysis_id,
            status="completed",
            created_at=created,
            request_id=request_id_var.get(),
            model=model_summary,
            input=InputSummary(
                filename=sanitize_filename(filename),
                size_bytes=len(image_bytes),
                width=validation_report.width,
                height=validation_report.height,
                format=validation_report.detected_format,
                sha256=sha256_hex(image_bytes),
                warnings=validation_report.warnings,
            ),
            preprocessing=result.preprocessing_info,
            task_type=bundle.metadata.task_type,
            predictions=[
                PredictionItem(
                    label=p.label,
                    probability=round(p.probability, 6),
                    threshold=p.threshold,
                    predicted=p.predicted,
                )
                for p in result.predictions
            ],
            confidence=ConfidenceInfo(**result.confidence.to_dict()),
            gradcam=gradcam_info,
            timing=result.timing,
            disclaimer=result.disclaimer,
            disclaimer_version=self.settings.disclaimer_version,
        )
