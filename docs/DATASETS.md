# Datasets

MedVision AI supports public research datasets and **never downloads, bundles,
or commits** medical data. You obtain the data under its own license, place it
under `data/` (gitignored), and the loaders handle the rest.

> Ethics: medical images can re-identify patients. Follow your institution's
> data-governance rules; do not upload real patient images to unapproved
> systems; cite the dataset source in any derived work.

## 1. NIH ChestX-ray14 (multi-label, 14 findings)

- Source: <https://nihcc.app.box.com/v/ChestXray14> (Wang et al., CVPR 2017;
  freely available for research after registration).
- License: research use per NIH terms.

Expected layout:

```
data/chestxray14/
├── images/                    # 112,120 PNGs (112 GB as provided; subset works)
│   ├── 00000001_000.png
│   └── ...
└── Data_Entry_2017.csv        # Image Index | Finding Labels | ...
```

Loader: `training.datasets.chestxray.ChestXray14Dataset`

- Parses `Finding Labels` (`|`-separated); rows labelled `No Finding` map to
  the all-zero target vector (missing-label handling).
- Patient id extracted from the filename prefix (`00000013_001.png` →
  `00000013`); **patient-level** train/val/test splitting with stratification
  and a leakage assertion.
- Known caveat: NIH labels come from NLP mining of radiology reports - treat
  them as weak supervision and expect label noise.

Experiment config: `training/experiments/exp_resnet50_chestxray14.yaml`
(and DenseNet121 / EfficientNet-B0 variants).

## 2. RSNA Pneumonia Detection Challenge (binary)

- Source: <https://www.kaggle.com/c/rsna-pneumonia-detection-challenge> (free
  account required; data © RSNA).
- Layout:

```
data/rsna-pneumonia/
├── stage_2_train_labels.csv       # patientId, x, y, width, height, Target
└── stage_2_train_images/          # .dcm (needs pydicom) or pre-converted .png/.jpg
```

Loader: `training.datasets.rsna_pneumonia.RSNAPneumoniaDataset`

- Aggregates bounding-box rows to one image-level label.
- DICOM support via the optional extra: `pip install medvision-ai[dicom]`
  (applies rescale + `MONOCHROME1` inversion).
- `patientId` **is** the patient id → patient-level splits by construction.

## 3. CheXpert (multi-label, 14 tasks)

- Source: <https://stanfordmlgroup.github.io/competitions/chexpert/>
- Download requires accepting Stanford's terms. Convert the official
  `train.csv` (Frontal/Lateral paths + one column per pathology) to the
  MedVision CSV contract (image path, `|`-joined findings) or subclass
  `ChestXray14Dataset` and override the CSV parsing. Keep the existing label
  order or update `configs/labels/` and your experiment YAML together.

## 4. Synthetic dataset (no download, CI-safe)

`training.datasets.synthetic.SyntheticXrayDataset` generates deterministic
intensity patterns with label-dependent structures so the whole chain
(training → checkpoint → registry → inference → Grad-CAM → database) can run
in tests and demos with zero medical data.

**Smoke-test models trained on it are registered with `status_hint:
"smoke_test"` and `is_smoke_test: true`; dashboards warn that their outputs
carry no medical meaning.**

## Splitting policy (leakage prevention)

```mermaid
flowchart LR
    A["images (patient-stamped)"] --> B["group by patient"]
    B --> C["stratify by any-positive label"]
    C --> D["shuffle patients (seed)"]
    D --> E["train 80% / val 10% / test 10%"]
    E --> F{"overlap check"}
    F -- leak --> G["raise EvaluationError"]
    F -- clean --> H["splits locked for all experiments"]
```

- Implemented in `training/datasets/splits.py::patient_level_split`.
- Stratification keeps positive prevalence comparable across splits.
- The same seed (42 by default) reproduces identical splits.
- `assert_no_patient_overlap` is available for ad-hoc checks.

## Integrity checks

- CSV rows whose image files are missing are dropped with a logged count.
- Upload-time validation (independent of training): magic-byte sniffing,
  PIL decode verification, dimension bounds, near-uniform-intensity rejection,
  decompression-bomb guard (`app/preprocessing/validation.py`).
- `python -m training.train --dataset-stats` prints class distribution and
  computed normalization statistics before training.
