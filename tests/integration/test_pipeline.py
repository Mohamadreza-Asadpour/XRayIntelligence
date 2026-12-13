"""Integration tests: predictor pipeline and training smoke run."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.inference import AnalysisOptions, Predictor
from app.models import create_model, load_model_bundle


class TestPredictorPipeline:
    def test_full_analysis_with_gradcam(self, tiny_checkpoint, sample_image_bytes):
        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        predictor = Predictor(bundle, device="cpu")
        result = predictor.analyze_bytes(sample_image_bytes, AnalysisOptions(enable_gradcam=True))
        assert len(result.predictions) == 2
        assert all(0.0 <= p.probability <= 1.0 for p in result.predictions)
        assert result.confidence.score >= max(p.probability for p in result.predictions)
        assert result.gradcam is not None
        assert result.gradcam.overlay_b64
        assert result.gradcam.heatmap_b64
        assert result.gradcam.original_b64
        assert result.gradcam.max_region["bbox_xyxy"]
        assert result.timing["inference_ms"] > 0
        assert "RESEARCH" in result.disclaimer.upper()

    def test_gradcam_disabled(self, tiny_checkpoint, sample_image_bytes):
        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        predictor = Predictor(bundle)
        result = predictor.analyze_bytes(sample_image_bytes, AnalysisOptions(enable_gradcam=False))
        assert result.gradcam is None

    def test_custom_thresholds(self, tiny_checkpoint, sample_image_bytes):
        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        predictor = Predictor(bundle)
        result = predictor.analyze_bytes(
            sample_image_bytes, AnalysisOptions(thresholds=[0.01, 0.99])
        )
        assert result.predictions[0].threshold == 0.01
        assert result.predictions[1].threshold == 0.99

    def test_gradcam_targets_specific_class(self, tiny_checkpoint, sample_image_bytes):
        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        predictor = Predictor(bundle)
        result = predictor.analyze_bytes(
            sample_image_bytes,
            AnalysisOptions(enable_gradcam=True, gradcam_class_index=1),
        )
        assert result.gradcam is not None

    def test_preprocessing_uses_checkpoint_metadata(self, tiny_checkpoint):
        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        predictor = Predictor(bundle)
        assert predictor.input_size == (224, 224)
        assert predictor.mean == pytest.approx((0.485, 0.456, 0.406))


@pytest.mark.slow
class TestTrainingSmoke:
    def test_train_two_epochs_on_synthetic(self, tmp_path):
        """A tiny real training run on EfficientNet-B0 with synthetic images."""
        from app.models import ModelMetadata
        from training.datasets.synthetic import SyntheticXrayDataset
        from training.trainers.callbacks import CheckpointManager
        from training.trainers.engine import Trainer

        torch.manual_seed(0)
        labels = ["a", "b"]
        train_set = SyntheticXrayDataset(8, labels, input_size=(96, 96), seed=0)
        val_set = SyntheticXrayDataset(8, labels, input_size=(96, 96), seed=1)
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=4, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_set, batch_size=4)

        model = create_model("efficientnet_b0", num_classes=2, dropout=0.0)
        metadata = ModelMetadata(
            model_id="trainer-smoke",
            architecture="efficientnet_b0",
            labels=labels,
            task_type="multi_label",
            input_size=[96, 96],
            is_smoke_test=True,
        )
        manager = CheckpointManager(tmp_path / "run", monitor="val_macro_auc", mode="max")
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=torch.device("cpu"),
            task_type="multi_label",
            learning_rate=1e-2,
            epochs=2,
            mixed_precision=False,
            early_stopping_patience=10,
            checkpoint_manager=manager,
            metadata_builder=lambda: metadata,
        )
        result = trainer.fit()
        assert result["epochs_ran"] == 2
        assert len(trainer.history.history["epoch"]) == 2
        assert (tmp_path / "run" / "best.pt").is_file()
        # Checkpoint can be loaded back safely with full strict validation.
        bundle = load_model_bundle(tmp_path / "run" / "best.pt", device="cpu")
        assert bundle.metadata.model_id == "trainer-smoke"
        assert bundle.metadata.input_size == [96, 96]

    def test_evaluation_pipeline_on_synthetic(self, tmp_path, tiny_checkpoint):
        """evaluate.collect_predictions + run_evaluation end-to-end."""
        from torch.utils.data import DataLoader

        from app.evaluation.report_generator import run_evaluation
        from training.datasets.synthetic import SyntheticXrayDataset
        from training.evaluate import collect_predictions

        bundle = load_model_bundle(tiny_checkpoint, device="cpu")
        dataset = SyntheticXrayDataset(24, bundle.metadata.labels, input_size=(224, 224), seed=9)
        loader = DataLoader(dataset, batch_size=8)
        y_true, y_prob = collect_predictions(bundle, loader, torch.device("cpu"))
        assert y_true.shape == y_prob.shape == (24, 2)
        report = run_evaluation(
            y_true, y_prob, bundle.metadata.labels,
            model_id="test", render_images=True, reports_dir=tmp_path, bootstrap=True,
        )
        assert report["metrics"]["n_samples"] == 24
        report_file = Path(report["report_file"])
        assert report_file.is_file()
        assert any(p.suffix == ".png" for p in report_file.parent.rglob("*.png"))
