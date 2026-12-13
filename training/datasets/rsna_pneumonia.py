"""RSNA Pneumonia Detection Challenge dataset (binary).

Expected local layout (see docs/DATASETS.md; DICOM support needs the
``dicom`` extra: ``pip install medvision-ai[dicom]``):

    data/rsna-pneumonia/
        stage_2_train_labels.csv     # patientId,x,y,width,height,Target
        stage_2_train_images/        # .dcm or pre-converted .png/.jpg files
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

logger = logging.getLogger(__name__)

RSNA_LABELS = ["Normal", "Pneumonia"]


def _load_dicom(path: Path):
    try:
        import pydicom
    except ImportError as exc:
        raise EvaluationError(
            f"DICOM file {path.name} found but pydicom is not installed. "
            "Install with: pip install medvision-ai[dicom] (or convert to PNG)."
        ) from exc
    dcm = pydicom.dcmread(str(path))
    pixel_array = dcm.pixel_array.astype(np.float32)
    if float(pixel_array.max()) > 0:
        pixel_array = pixel_array / pixel_array.max() * 255.0
    if getattr(dcm, "PhotometricInterpretation", "") == "MONOCHROME1":
        pixel_array = 255.0 - pixel_array  # invert to dark-field convention
    return Image.fromarray(pixel_array.astype(np.uint8)).convert("RGB")


class RSNAPneumoniaDataset(Dataset):
    """Binary pneumonia classification with patient-level splits."""

    labels = RSNA_LABELS

    def __init__(
        self,
        images_dir: Path,
        labels_csv: Path,
        indices: list[str] | None = None,
        transform=None,
        input_size: tuple[int, int] | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform

        if not Path(labels_csv).is_file():
            raise EvaluationError(
                f"RSNA labels CSV not found: {labels_csv}. See docs/DATASETS.md."
            )
        df = pd.read_csv(labels_csv)
        if "patientId" not in df.columns or "Target" not in df.columns:
            raise EvaluationError("RSNA CSV must contain 'patientId' and 'Target' columns.")
        # Aggregate duplicate bounding-box rows to one image-level label.
        agg = df.groupby("patientId")["Target"].max().reset_index()

        extension_priority = [".png", ".jpg", ".jpeg", ".dcm"]
        records: dict[str, int] = {}
        for _, row in agg.iterrows():
            patient_id = str(row["patientId"])
            target = int(row["Target"])
            found = None
            for ext in extension_priority:
                candidate = self.images_dir / f"{patient_id}{ext}"
                if candidate.is_file():
                    found = candidate
                    break
            if found is not None:
                records[patient_id] = target
        if not records:
            raise EvaluationError(
                "No readable RSNA images found; ensure images are pre-converted "
                "or install pydicom."
            )

        all_ids = sorted(records)
        self.indices = all_ids if indices is None else [i for i in indices if i in records]
        if not self.indices:
            raise EvaluationError("Requested RSNA split is empty.")
        self.targets = np.array(
            [[0.0, float(records[i])] if records[i] == 1 else [1.0, 0.0] for i in self.indices],
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def image_path(self, index: int) -> Path:
        patient_id = self.indices[index]
        for ext in (".png", ".jpg", ".jpeg", ".dcm"):
            candidate = self.images_dir / f"{patient_id}{ext}"
            if candidate.is_file():
                return candidate
        raise EvaluationError(f"Image for patient {patient_id} vanished.")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.image_path(index)
        image = _load_dicom(path) if path.suffix == ".dcm" else Image.open(path).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(image=np.asarray(image))["image"]
        else:
            tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        return tensor, torch.from_numpy(self.targets[index])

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
    ) -> dict[str, RSNAPneumoniaDataset]:
        from training.datasets.splits import patient_level_split

        probe = cls(images_dir=images_dir, labels_csv=labels_csv, indices=None)
        image_to_patient = {pid: pid for pid in probe.indices}  # id == patient id
        stratify = {probe.indices[i]: int(t[1]) for i, t in enumerate(probe.targets)}
        split = patient_level_split(
            image_to_patient,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            stratify_labels=stratify,
        )
        return {
            "train": cls(images_dir, labels_csv, split.train),
            "val": cls(images_dir, labels_csv, split.val),
            "test": cls(images_dir, labels_csv, split.test),
        }

    def class_distribution(self) -> dict[str, int]:
        return {
            "Normal": int((self.targets[:, 1] == 0).sum()),
            "Pneumonia": int((self.targets[:, 1] == 1).sum()),
        }
