#!/usr/bin/env python3
"""Create synthetic smoke-test checkpoints and register them.

WHAT THIS IS
------------
A verification tool: it trains (or instantiates) EfficientNet-B0 / ResNet-50 /
DenseNet-121 models on *procedurally generated images* so the complete platform
chain (registry -> checkpoint -> inference -> Grad-CAM -> database) can be
exercised without downloading any dataset.

WHAT THIS IS NOT
----------------
A medically trained model. Every checkpoint created here is registered with
``status_hint: "smoke_test"`` and ``is_smoke_test: true``; dashboards and API
responses warn that predictions carry no clinical meaning.

Usage::

    python scripts/create_smoke_checkpoint.py                 # fast (random init)
    python scripts/create_smoke_checkpoint.py --train 2       # brief synthetic training
    python scripts/create_smoke_checkpoint.py --all --train 1 # all three architectures
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running as a script from anywhere in the repo.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.models import ModelMetadata, create_model  # noqa: E402
from training.datasets.synthetic import SyntheticXrayDataset  # noqa: E402
from training.trainers.callbacks import CheckpointManager  # noqa: E402
from training.trainers.engine import Trainer  # noqa: E402

logger = logging.getLogger("smoke")

ARCHITECTURES = {
    "efficientnet_b0": {"params": {"dropout": 0.1}, "batch": 8},
    "resnet50": {"params": {"dropout": 0.1}, "batch": 8},
    "densenet121": {"params": {"dropout": 0.1}, "batch": 8},
}


def create_smoke_checkpoint(
    architecture: str,
    *,
    epochs: int,
    device: str,
    labels: list[str],
    output_root: Path,
    n_samples: int = 64,
    seed: int = 42,
) -> Path:
    """Train (briefly) on synthetic data and save a registered checkpoint."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    spec = ARCHITECTURES[architecture]

    train_set = SyntheticXrayDataset(n_samples, labels, seed=seed)
    val_set = SyntheticXrayDataset(max(16, n_samples // 4), labels, seed=seed + 1)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=spec["batch"], shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=spec["batch"], shuffle=False)

    model = create_model(architecture, num_classes=len(labels), **spec["params"])
    checkpoint_dir = output_root / "smoke" / f"{architecture}_smoke"

    def metadata_builder() -> ModelMetadata:
        return ModelMetadata(
            model_id=f"smoke-{architecture}",
            architecture=architecture,
            labels=labels,
            task_type="multi_label",
            input_size=[224, 224],
            model_version="0.1.0-smoke",
            dataset="synthetic (procedurally generated, not medical)",
            is_smoke_test=True,
            notes="Smoke-test weights: trained on synthetic images; predictions have no medical meaning.",
            training_summary={
                "epochs": epochs,
                "n_train_samples": n_samples,
                "purpose": "pipeline verification",
            },
        )

    manager = CheckpointManager(checkpoint_dir, monitor="val_macro_auc", mode="max")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=dev,
        task_type="multi_label",
        learning_rate=1e-3,
        epochs=epochs,
        scheduler="cosine",
        mixed_precision=False,  # CPU sandbox: keep fp32
        early_stopping_patience=max(3, epochs),
        checkpoint_manager=manager,
        metadata_builder=metadata_builder,
    )
    result = trainer.fit()
    trainer.history.save(checkpoint_dir / "history.json")
    logger.info(
        "%s smoke checkpoint: %s (%d epochs, best=%.4f)",
        architecture, checkpoint_dir / "best.pt", result["epochs_ran"], result["best_metric"],
    )
    return checkpoint_dir / "best.pt"


def register_in_registry(checkpoint: Path, architecture: str) -> None:
    """Insert/update the smoke-test entry in configs/models/registry.json."""
    from app.models.registry import RegistryEntry

    settings = get_settings()
    registry = ModelRegistryShim(settings)
    labels_path = settings.project_root / "configs" / "labels" / "chestxray14.yaml"
    raw_labels = yaml.safe_load(labels_path.read_text())["labels"]
    labels = [item["name"] if isinstance(item, dict) else str(item) for item in raw_labels]
    entry = RegistryEntry(
        model_id=f"smoke-{architecture}",
        architecture=architecture,
        task_type="multi_label",
        display_name=f"{architecture} · Smoke Test (synthetic)",
        description=(
            "Synthetic smoke-test weights created by scripts/create_smoke_checkpoint.py. "
            "They verify the pipeline (inference, Grad-CAM, database). Predictions carry "
            "NO medical meaning."
        ),
        checkpoint_path=str(checkpoint.relative_to(settings.checkpoints_dir)),
        model_version="0.1.0-smoke",
        status_hint="smoke_test",
        dataset="synthetic (procedurally generated, not medical)",
        labels=labels,
        notes="SMOKE TEST ONLY - not trained on medical data.",
    )
    registry.upsert(entry)
    logger.info("Registered '%s' in %s", entry.model_id, settings.model_registry_path)


class ModelRegistryShim:
    """Small wrapper so this script only needs the registry file path."""

    def __init__(self, settings) -> None:
        from app.models.registry import ModelRegistry

        self._registry = ModelRegistry(
            registry_path=settings.model_registry_path,
            checkpoints_base=settings.checkpoints_dir,
        )

    def upsert(self, entry) -> None:
        self._registry.upsert(entry)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architectures", default="efficientnet_b0",
        help="Comma list among: efficientnet_b0,resnet50,densenet121 (or 'all')",
    )
    parser.add_argument("--train", type=int, default=0,
                        help="Train N epochs on synthetic data (0 = random init)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--random-init", action="store_true",
                        help="Skip training entirely (fastest; predictions vary per run)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    settings = get_settings()
    settings.ensure_dirs()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    raw_labels = yaml.safe_load(
        (settings.project_root / "configs" / "labels" / "chestxray14.yaml").read_text()
    )["labels"]
    labels = [item["name"] if isinstance(item, dict) else str(item) for item in raw_labels]

    archs = sorted(ARCHITECTURES) if args.architectures == "all" else [
        a.strip() for a in args.architectures.split(",") if a.strip()
    ]
    for arch in archs:
        if arch not in ARCHITECTURES:
            raise SystemExit(f"Unknown architecture '{arch}'. Options: {sorted(ARCHITECTURES)}")
        if args.train > 0 and not args.random_init:
            checkpoint = create_smoke_checkpoint(
                arch, epochs=args.train, device=device, labels=labels,
                output_root=settings.checkpoints_dir, n_samples=args.n_samples,
            )
        else:
            # Instantiation-only checkpoint (still a valid envelope for loading).
            model = create_model(arch, num_classes=len(labels), dropout=0.1)
            from app.models.model_loader import ModelMetadata, save_checkpoint

            checkpoint = settings.checkpoints_dir / "smoke" / f"{arch}_smoke" / "best.pt"
            save_checkpoint(
                checkpoint, model,
                ModelMetadata(
                    model_id=f"smoke-{arch}",
                    architecture=arch,
                    labels=labels,
                    task_type="multi_label",
                    input_size=[224, 224],
                    model_version="0.1.0-smoke",
                    dataset="synthetic (random init, not medical)",
                    is_smoke_test=True,
                    notes="Random-initialised smoke-test weights; predictions have no medical meaning.",
                ),
            )
            logger.info("Saved random-init smoke checkpoint %s", checkpoint)
        register_in_registry(checkpoint, arch)

    print("Smoke checkpoints ready. The API now reports these models as available "
          "(clearly marked as smoke tests).")


if __name__ == "__main__":
    main()
