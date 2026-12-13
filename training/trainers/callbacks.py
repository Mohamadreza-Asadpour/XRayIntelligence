"""Trainer callbacks: checkpointing, early stopping, history logging."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.models.model_loader import ModelMetadata, save_checkpoint


class CheckpointManager:
    """Saves best/last checkpoints and versioned artifacts."""

    def __init__(self, output_dir: Path, monitor: str = "val_loss", mode: str = "min") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode  # "min" or "max"
        self.best_value: float | None = None

    def _better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value < self.best_value if self.mode == "min" else value > self.best_value

    def save(
        self,
        model: torch.nn.Module,
        metadata: ModelMetadata,
        metrics: dict,
        *,
        final: bool = False,
    ) -> Path:
        name = "last.pt" if final else "best.pt"
        path = self.output_dir / name
        save_checkpoint(path, model, metadata)
        # Training history sidecar (plain JSON next to the checkpoint).
        history_path = self.output_dir / "training_history.json"
        existing = json.loads(history_path.read_text()) if history_path.is_file() else []
        existing.append({"final": final, "metrics": metrics})
        history_path.write_text(json.dumps(existing[-200:], indent=2))
        return path


class EarlyStopping:
    """Patience-based early stopping with best-metric bookkeeping."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, mode: str = "min") -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Record a monitored value; return True when training should stop."""
        improved = (
            self.best is None
            or (value < self.best - self.min_delta if self.mode == "min"
                else value > self.best + self.min_delta)
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class HistoryLogger:
    """In-memory per-epoch history, flushed to JSON on demand."""

    def __init__(self) -> None:
        self.history: dict[str, list[float]] = {}

    def append(self, epoch: int, **metrics: float) -> None:
        self.history.setdefault("epoch", []).append(epoch)
        for key, value in metrics.items():
            self.history.setdefault(key, []).append(round(float(value), 6))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.history, indent=2))
        return path
