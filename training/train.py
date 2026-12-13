"""Training CLI.

Examples
--------
Train on the synthetic smoke dataset (no downloads, CPU-friendly)::

    python -m training.train --config training/experiments/exp_smoke_synthetic.yaml

Train on NIH ChestX-ray14 (requires the dataset locally; see docs/DATASETS.md)::

    python -m training.train --config training/experiments/exp_resnet50_chestxray14.yaml \
        --data-dir data/chestxray14 --pretrained
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from app.models import ModelMetadata, create_model
from app.preprocessing.normalization import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_dataset_statistics,
)
from app.preprocessing.transforms import build_train_transform
from training.datasets.chestxray import ChestXray14Dataset
from training.datasets.rsna_pneumonia import RSNAPneumoniaDataset
from training.datasets.synthetic import SyntheticXrayDataset
from training.trainers.callbacks import CheckpointManager
from training.trainers.engine import Trainer

logger = logging.getLogger(__name__)

DATASETS: dict[str, Any] = {
    "chestxray14": ChestXray14Dataset,
    "rsna_pneumonia": RSNAPneumoniaDataset,
    "synthetic": SyntheticXrayDataset,
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MedVision AI training CLI")
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root (overrides config)")
    parser.add_argument("--labels-csv", type=Path, default=None, help="Labels CSV (overrides config)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Artifacts output root")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None, help="cpu | cuda (default: auto)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--pretrained", action="store_true", help="ImageNet initialisation")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--dataset-stats", action="store_true", help="Print dataset statistics and exit")
    return parser


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    required = {"experiment_name", "dataset", "model", "labels"}
    missing = required - set(config)
    if missing:
        raise SystemExit(f"Experiment config missing keys: {sorted(missing)}")
    return config


def resolve_class_weights(targets: torch.Tensor) -> torch.Tensor | None:
    """Inverse-frequency pos_weight for BCE loss (imbalance handling)."""
    pos = targets.sum(dim=0)
    neg = targets.shape[0] - pos
    weights = torch.where(pos > 0, neg / pos.clamp(min=1.0), torch.ones_like(pos))
    return weights if bool(pos.any()) else None


def run_training(config: dict, args: argparse.Namespace) -> Path:
    torch.manual_seed(int(config.get("seed", 42)))
    requested = args.device or str(config.get("device", "auto"))
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available on this machine.")
    device = torch.device("cpu" if requested == "auto" else requested)
    dataset_name = config["dataset"]
    if dataset_name not in DATASETS:
        raise SystemExit(f"Unknown dataset '{dataset_name}'. Options: {sorted(DATASETS)}")
    architecture = config["model"]["architecture"]
    labels = list(config["labels"])
    input_size = tuple(config["model"].get("input_size", [224, 224]))
    batch_size = args.batch_size or int(config["training"].get("batch_size", 32))
    epochs = args.epochs or int(config["training"].get("epochs", 20))
    num_workers = args.num_workers if args.num_workers is not None else int(config["training"].get("num_workers", 2))

    output_dir = args.output_dir or Path(config.get("output_dir", "artifacts/checkpoints"))
    run_dir = output_dir / f"{config['experiment_name']}"

    mean = tuple(config["data"].get("normalization", {}).get("mean", IMAGENET_MEAN)) if config.get("data") else IMAGENET_MEAN
    std = tuple(config["data"].get("normalization", {}).get("std", IMAGENET_STD)) if config.get("data") else IMAGENET_STD
    augmentation = (config.get("data") or {}).get("augmentation", {})
    train_transform = build_train_transform(input_size, mean, std, augmentation)

    if dataset_name == "synthetic":
        n_train = int(config["data"].get("n_samples", 200))
        n_val = max(8, n_train // 5)
        splits = {
            "train": SyntheticXrayDataset(n_train, labels, input_size, train_transform, seed=42),
            "val": SyntheticXrayDataset(n_val, labels, input_size, None, seed=43),
        }
    else:
        data_dir = args.data_dir or Path((config["data"] or {}).get("root", ""))
        labels_csv = args.labels_csv or Path((config["data"] or {}).get("labels_csv", ""))
        splits = DATASETS[dataset_name].split(
            data_dir, labels_csv,
            train_ratio=float(config["data"].get("train_ratio", 0.8)),
            val_ratio=float(config["data"].get("val_ratio", 0.1)),
            test_ratio=float(config["data"].get("test_ratio", 0.1)),
            seed=int(config.get("seed", 42)),
        )
        if args.dataset_stats:
            train_set = splits["train"]
            print("train class distribution:", train_set.class_distribution())
            print("normalization:", compute_dataset_statistics(train_set))
            sys.exit(0)

    pin_memory = device.type == "cuda"
    train_loader = torch.utils.data.DataLoader(
        splits["train"], batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = torch.utils.data.DataLoader(
        splits["val"], batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    model = create_model(
        architecture,
        num_classes=len(labels),
        pretrained=args.pretrained,
        dropout=float(config["model"].get("dropout", 0.2)),
        head_hidden_dim=config["model"].get("head_hidden_dim"),
    )
    is_smoke = dataset_name == "synthetic"
    model_version = config["model"].get("version", "0.1.0" + ("-smoke" if is_smoke else ""))

    def metadata_builder() -> ModelMetadata:
        return ModelMetadata(
            model_id=f"{architecture}-{dataset_name}",
            architecture=architecture,
            labels=labels,
            task_type=config.get("task_type", "multi_label" if len(labels) > 1 else "binary"),
            input_size=list(input_size),
            normalization={"mean": list(mean), "std": list(std)},
            model_version=model_version,
            dataset=dataset_name,
            is_smoke_test=is_smoke,
            training_summary={
                "epochs_requested": epochs,
                "batch_size": batch_size,
                "learning_rate": args.lr or config["training"].get("learning_rate", 1e-4),
                "pretrained_backbone": args.pretrained,
                "augmentation": augmentation,
            },
        )

    manager = CheckpointManager(run_dir, monitor="val_macro_auc", mode="max")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        task_type=config.get("task_type", "multi_label"),
        learning_rate=args.lr or float(config["training"].get("learning_rate", 1e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1e-5)),
        epochs=epochs,
        scheduler=config["training"].get("scheduler", "cosine"),
        grad_clip_norm=float(config["training"].get("grad_clip_norm", 2.0)),
        mixed_precision=bool(config["training"].get("mixed_precision", True)) and not args.no_amp,
        early_stopping_patience=int(config["training"].get("early_stopping_patience", 5)),
        checkpoint_manager=manager,
        metadata_builder=metadata_builder,
    )

    # pos_weight from the *full* train targets (no image rendering needed).
    train_targets = torch.as_tensor(splits["train"].targets)
    trainer.criterion.pos_weight = (
        resolve_class_weights(train_targets) if config["training"].get("use_class_weights", True)
        else None
    )

    logger.info("Starting experiment '%s' on %s", config["experiment_name"], device)
    result = trainer.fit()
    trainer.history.save(run_dir / "history.json")
    print(f"Training complete: {result['epochs_ran']} epochs, best metric {result['best_metric']:.4f}")
    print(f"Artifacts: {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    run_training(config, args)


if __name__ == "__main__":
    main()
