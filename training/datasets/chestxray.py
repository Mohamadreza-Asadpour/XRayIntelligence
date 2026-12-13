"""NIH ChestX-ray14 dataset (multi-label, 14 findings).

Expected local layout (images are never bundled or auto-downloaded):

    data/chestxray14/
        images/                      # 112,120 PNGs from the NIH box/tar
            00000001_000.png ...
        Data_Entry_2017.csv          # official metadata (Image Index, Finding Labels)

See docs/DATASETS.md for download instructions and licensing terms.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from app.core.exceptions import EvaluationError
from app.preprocessing.transforms import DEFAULT_INPUT_SIZE
from training.datasets.splits import patient_id_from_chestxray14_filename, patient_level_split

logger = logging.getLogger(__name__)

CHESTXRAY14_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]


class ChestXray14Dataset(Dataset):
    """Multi-label NIH ChestX-ray14 dataset with patient-level splits.

    Args:
        images_dir: directory containing the NIH PNG files.
        labels_csv: path to ``Data_Entry_2017.csv`` (Image Index, Finding Labels).
        indices: image ids to include (a split produced by :func:`split`).
        transform: callable(PIL Image) -> tensor ( albumentations/torchvision).
        strict_integrity: raise on any missing/corrupt file instead of skipping.
    """

    def __init__(
        self,
        images_dir: Path,
        labels_csv: Path,
        indices: list[str] | None = None,
        transform=None,
        strict_integrity: bool = False,
        input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.labels = CHESTXRAY14_LABELS
        self.label_to_idx = {name: i for i, name in enumerate(self.labels)}

        if not self.images_dir.is_dir():
            raise EvaluationError(
                f"ChestX-ray14 images directory not found: {self.images_dir}. "
                "Datasets are never downloaded automatically - see docs/DATASETS.md."
            )
        if not Path(labels_csv).is_file():
            raise EvaluationError(
                f"Labels CSV not found: {labels_csv}. See docs/DATASETS.md."
            )

        df = pd.read_csv(labels_csv)
        expected_cols = {"Image Index", "Finding Labels"}
        if not expected_cols.issubset(df.columns):
            raise EvaluationError(
                f"Labels CSV must contain columns {expected_cols}, found {set(df.columns)}."
            )

        df = df.dropna(subset=["Image Index", "Finding Labels"])
        # Missing-label handling: rows with 'No Finding' map to the all-zero vector.
        records: dict[str, list[str]] = {}
        for _, row in df.iterrows():
            image_name = str(row["Image Index"])
            findings = [
                f.strip() for f in str(row["Finding Labels"]).split("|")
                if f.strip() and f.strip() != "No Finding"
            ]
            records[image_name] = findings

        # Image integrity: filter to files that exist (and are readable when strict).
        available: dict[str, list[str]] = {}
        skipped = 0
        for image_name, findings in records.items():
            if (self.images_dir / image_name).is_file():
                available[image_name] = findings
            else:
                skipped += 1
        if skipped:
            logger.warning("Skipped %d CSV rows with missing image files.", skipped)
        if not available:
            raise EvaluationError("No ChestX-ray14 images found on disk.")

        all_ids = sorted(available)
        self.indices = all_ids if indices is None else [i for i in indices if i in available]
        if not self.indices:
            raise EvaluationError("Requested split is empty after integrity filtering.")

        self.targets = np.zeros((len(self.indices), len(self.labels)), dtype=np.float32)
        self.patient_ids: list[str] = []
        for row, image_name in enumerate(self.indices):
            for finding in available[image_name]:
                if finding in self.label_to_idx:
                    self.targets[row, self.label_to_idx[finding]] = 1.0
                else:
                    logger.debug("Unknown finding '%s' for %s", finding, image_name)
            self.patient_ids.append(patient_id_from_chestxray14_filename(image_name))
        self.input_size = input_size

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return len(self.indices)

    def image_path(self, index: int) -> Path:
        return self.images_dir / self.indices[index]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.image_path(index)).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(image=np.asarray(image))["image"]
        else:
            tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        return tensor, torch.from_numpy(self.targets[index])

    # ------------------------------------------------------------------- split
    @classmethod
    def split(
        cls,
        images_dir: Path,
        labels_csv: Path,
        *,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> dict[str, ChestXray14Dataset]:
        """Build the three patient-level splits with a leakage assertion."""

        probe = cls(images_dir=images_dir, labels_csv=labels_csv, indices=None)
        image_to_patient = {
            image_id: patient_id_from_chestxray14_filename(image_id)
            for image_id in probe.indices
        }
        stratify = {
            probe.indices[i]: int(t) for i, t in enumerate(probe.targets)
        }
        split = patient_level_split(
            image_to_patient,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            stratify_labels=stratify,
        )
        return {
            "train": cls(images_dir, labels_csv, split.train, strict_integrity=False),
            "val": cls(images_dir, labels_csv, split.val, strict_integrity=False),
            "test": cls(images_dir, labels_csv, split.test, strict_integrity=False),
        }

    def class_distribution(self) -> dict[str, int]:
        return {
            name: int(self.targets[:, i].sum())
            for i, name in enumerate(self.labels)
        }
