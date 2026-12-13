"""Training and validation engine.

Features
--------
* Multi-label (BCEWithLogits, optional pos_weight) and binary heads.
* WeightedRandomSampler for class imbalance.
* Mixed precision via ``torch.amp`` when CUDA is available (CPU runs in fp32;
  autocast on CPU exists but is slower for these small models - documented).
* Gradient clipping, LR scheduling (cosine / plateau / step), early stopping.
* Best checkpoint by monitored metric; full history in JSON.

Every reported number is measured on the data actually processed - the trainer
never fabricates metrics.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from training.trainers.callbacks import CheckpointManager, EarlyStopping, HistoryLogger

logger = logging.getLogger(__name__)


class Trainer:
    """Standard supervised trainer for MedVision classifiers."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        device: torch.device,
        *,
        task_type: str = "multi_label",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        epochs: int = 20,
        scheduler: str = "cosine",
        grad_clip_norm: float = 2.0,
        class_weights: torch.Tensor | None = None,
        mixed_precision: bool = True,
        early_stopping_patience: int = 5,
        checkpoint_manager: CheckpointManager | None = None,
        metadata_builder=None,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.task_type = task_type
        self.epochs = epochs
        self.grad_clip_norm = grad_clip_norm
        self.checkpoint_manager = checkpoint_manager
        self.metadata_builder = metadata_builder

        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        if scheduler == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, epochs)
            )
        elif scheduler == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=2
            )
        elif scheduler == "step":
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=5, gamma=0.5)
        else:
            self.scheduler = None

        self.use_amp = bool(mixed_precision and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.early_stopping = EarlyStopping(patience=early_stopping_patience, mode="max")
        self.history = HistoryLogger()

    # -------------------------------------------------------------- utilities
    @staticmethod
    def make_weighted_sampler(targets: np.ndarray, labels: list[str]) -> WeightedRandomSampler | None:
        """Balance multi-label sampling by inverse label frequency."""
        if targets.ndim != 2 or len(labels) != targets.shape[1]:
            return None
        freq = targets.sum(axis=0)
        freq[freq == 0] = 1
        weights_per_label = 1.0 / freq
        sample_weights = (targets * weights_per_label[None, :]).sum(axis=1)
        sample_weights = sample_weights / sample_weights.sum() * len(sample_weights)
        return WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double).tolist(),
            num_samples=len(targets),
            replacement=True,
        )

    # ------------------------------------------------------------------ loops
    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss, batches = 0.0, 0
        start = time.perf_counter()
        for images, targets in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total_loss += float(loss.detach())
            batches += 1
        if self.scheduler and not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step()
        return {
            "train_loss": total_loss / max(1, batches),
            "train_time_s": round(time.perf_counter() - start, 2),
        }

    @torch.inference_mode()
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss, batches = 0.0, 0
        all_targets, all_probs = [], []
        for images, targets in self.val_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            logits = self.model(images)
            loss = self.criterion(logits, targets)
            total_loss += float(loss)
            batches += 1
            probs = torch.sigmoid(logits) if self.task_type == "multi_label" else torch.softmax(logits, dim=1)
            all_targets.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
        metrics = {"val_loss": total_loss / max(1, batches)}
        auc = self._macro_auc(y_true, y_prob)
        if auc is not None:
            metrics["val_macro_auc"] = auc
        return metrics

    @staticmethod
    def _macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
        aucs = []
        for i in range(y_true.shape[1]):
            col = y_true[:, i]
            if len(np.unique(col)) < 2:
                continue
            try:
                aucs.append(float(roc_auc_score(col, y_prob[:, i])))
            except ValueError:
                continue
        return float(np.mean(aucs)) if aucs else None

    # ------------------------------------------------------------------- run
    def fit(self) -> dict:
        """Run the full training loop; returns final history + artifacts."""
        best_metric = -np.inf
        epochs_ran = 0
        for epoch in range(1, self.epochs + 1):
            train_stats = self.train_one_epoch(epoch)
            val_stats = self.validate()
            epochs_ran = epoch
            combined = {**train_stats, **val_stats}
            self.history.append(epoch, **combined)
            logger.info("Epoch %d/%d | %s", epoch, self.epochs, combined)

            monitored = val_stats.get("val_macro_auc", -train_stats["train_loss"])
            if self.scheduler and isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(monitored)
            if monitored > best_metric:
                best_metric = monitored
                if self.checkpoint_manager and self.metadata_builder:
                    self.checkpoint_manager.save(self.model, self.metadata_builder(), combined)
            if val_stats and self.early_stopping.step(monitored):
                logger.info("Early stopping at epoch %d (no improvement).", epoch)
                break

        if self.checkpoint_manager and self.metadata_builder:
            self.checkpoint_manager.save(self.model, self.metadata_builder(), {}, final=True)
        return {"history": self.history.history, "epochs_ran": epochs_ran, "best_metric": best_metric}
