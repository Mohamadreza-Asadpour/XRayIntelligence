"""Evaluation CLI - compute honest metrics from a trained checkpoint.

Examples
--------
Evaluate a smoke checkpoint on synthetic data::

    python -m training.evaluate --checkpoint artifacts/checkpoints/smoke_run/best.pt \
        --dataset synthetic --n-samples 120 --render

Evaluate on the NIH test split (dataset must exist locally)::

    python -m training.evaluate --checkpoint artifacts/checkpoints/resnet50_run/best.pt \
        --dataset chestxray14 --data-dir data/chestxray14 \
        --labels-csv data/chestxray14/Data_Entry_2017.csv --render
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.config import get_settings
from app.evaluation.report_generator import run_evaluation
from app.models.model_loader import load_model_bundle
from training.datasets.synthetic import SyntheticXrayDataset

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MedVision AI evaluation CLI")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=["synthetic", "chestxray14", "rsna_pneumonia"], default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=200, help="Synthetic evaluation size")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--render", action="store_true", help="Render curve/matrix images")
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=None)
    return parser


@torch.inference_mode()
def collect_predictions(model_bundle, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a loader; returns (y_true (N,L), y_prob (N,L))."""
    model = model_bundle.model.to(device).eval()
    y_true, y_prob = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        if model_bundle.metadata.task_type == "multi_label":
            probs = torch.sigmoid(logits)
        else:
            # Binary: keep both class columns so metrics align with targets.
            probs = torch.softmax(logits, dim=1)
        y_prob.append(probs.cpu().numpy())
        y_true.append(targets.numpy())
    return np.concatenate(y_true, axis=0), np.concatenate(y_prob, axis=0)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    settings = get_settings()
    requested = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(str(requested))

    bundle = load_model_bundle(args.checkpoint, device=device)
    labels = bundle.metadata.labels
    task_type = bundle.metadata.task_type

    if args.dataset == "synthetic":
        dataset = SyntheticXrayDataset(args.n_samples, labels, seed=4242)
    else:
        from training.datasets.chestxray import ChestXray14Dataset
        from training.datasets.rsna_pneumonia import RSNAPneumoniaDataset

        if args.data_dir is None or args.labels_csv is None:
            raise SystemExit("--data-dir and --labels-csv are required for real datasets.")
        cls: Any = {"chestxray14": ChestXray14Dataset, "rsna_pneumonia": RSNAPneumoniaDataset}[args.dataset]
        # Evaluate on the *patient-level* test split only (no leakage).
        splits = cls.split(args.data_dir, args.labels_csv, seed=42)
        dataset = splits[args.split]

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    y_true, y_prob = collect_predictions(bundle, loader, device)

    report = run_evaluation(
        y_true,
        y_prob,
        labels,
        model_id=bundle.metadata.model_id,
        model_version=bundle.metadata.model_version,
        dataset=f"{args.dataset} ({bundle.metadata.dataset})" if args.dataset == "synthetic" else args.dataset,
        split=args.split if args.dataset != "synthetic" else "synthetic_eval",
        bootstrap=not args.no_bootstrap,
        render_images=args.render,
        reports_dir=args.report_dir or settings.reports_dir,
        seed=42,
    )

    macro = report["metrics"]["macro"]
    print("=== Evaluation report:", report["report_id"])
    print(f"n_samples: {report['n_samples']} | task: {task_type} | labels: {len(labels)}")
    for key, value in macro.items():
        print(f"  macro {key}: {value}")
    ci = report["macro_auc_confidence_interval"]
    if ci.get("available"):
        print(f"  macro AUC 95% CI: [{ci['lower']}, {ci['upper']}]")
    else:
        print(f"  macro AUC CI unavailable: {ci.get('reason')}")
    if report.get("report_file"):
        print("  report:", report["report_file"])
    print("NOTE: metrics describe this split only; no clinical validation is implied.")


if __name__ == "__main__":
    main()
