# Training Guide

## Quick start (no dataset required)

```bash
# 2 epochs on synthetic data - verifies the full chain end-to-end
python -m training.train --config training/experiments/exp_smoke_synthetic.yaml
# -> artifacts/checkpoints/smoke_synthetic_efficientnet_b0/{best.pt,last.pt,history.json}
```

## Real training (NIH ChestX-ray14)

```bash
# 1. place the dataset (see docs/DATASETS.md)
# 2. inspect class balance + compute normalization statistics
python -m training.train --config training/experiments/exp_resnet50_chestxray14.yaml --dataset-stats

# 3. train with ImageNet initialisation
python -m training.train --config training/experiments/exp_resnet50_chestxray14.yaml --pretrained

# override any knob from the CLI
python -m training.train --config ... --epochs 20 --batch-size 16 --lr 3e-4 --device cuda
```

## Experiment configuration

`training/experiments/*.yaml` is the single source of truth for a run:

| Key group | Keys | Notes |
| --- | --- | --- |
| header | `experiment_name`, `dataset`, `task_type`, `seed`, `output_dir` | deterministic runs via `seed` |
| `labels` | list | label space; must match the dataset |
| `model` | `architecture`, `dropout`, `input_size`, `head_hidden_dim` | architecture zoo |
| `data` | `root`, `labels_csv`, ratios, `augmentation` | see below |
| `training` | `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `scheduler`, `grad_clip_norm`, `early_stopping_patience`, `mixed_precision`, `use_class_weights`, `num_workers` | trainer knobs |

### Augmentation policy (conservative by default)

Radiograph intensity carries diagnostic meaning, so aggressive photometric
transforms are **off unless you explicitly enable them**:

```yaml
data:
  augmentation:
    horizontal_flip_p: 0.5   # safe
    rotate_limit: 7          # small affine jitter
    scale_limit: 0.05
    shift_limit: 0.05
    vertical_flip_p: 0.0     # anatomy is orientation-sensitive
    clahe_p: 0.0             # opt-in only; may destroy intensity cues
```

### Class imbalance

- `BCEWithLogitsLoss(pos_weight=...)` with inverse-frequency weights computed
  from the full training targets (`use_class_weights: true`).
- Optional inverse-frequency `WeightedRandomSampler`
  (`Trainer.make_weighted_sampler`) for heavily skewed label spaces.
- Always report **per-label** metrics; macro averages alone hide rare-class
  failures.

## Trainer internals (`training/trainers/engine.py`)

- Loss: `BCEWithLogitsLoss` (multi-label) — logits stay raw until
  post-processing applies sigmoids.
- Optimizer: AdamW; schedulers: `cosine`, `plateau` (monitors val macro-AUC),
  `step`.
- Mixed precision: `torch.amp` on CUDA only (CPU runs fp32 — autocast on CPU
  is slower for these model sizes; documented, not hidden).
- Gradient clipping: global norm (`grad_clip_norm`, default 2.0).
- Early stopping: patience on val macro-AUC (max mode).
- Checkpoints: `best.pt` (monitor metric) + `last.pt`, each a full MedVision
  envelope (state_dict + metadata), plus `history.json` and
  `training_history.json` sidecars.

```mermaid
flowchart LR
    subgraph epoch
    T[train loop: fwd/bwd, AMP, clip] --> V[val loop: loss + macro AUC]
    V --> CK{best so far?}
    CK -- yes --> B[save best.pt + metadata]
    CK -- no --> ES{patience exhausted?}
    B --> ES
    ES -- yes --> X[stop]
    ES -- no --> T
    end
    X --> L[save last.pt + history.json]
```

## Reproducibility

- `seed` in the config seeds torch/NumPy; dataloaders are seeded.
- Splitting is patient-level and seeded — the same config reproduces identical
  splits across machines.
- Checkpoint metadata records architecture, labels, input size, normalization,
  version, dataset and training summary, so any inference can be traced to its
  training conditions.
- Determinism note: CUDA ops are not bit-deterministic by default; for strict
  determinism add `torch.use_deterministic_algorithms(True)` (slower).

## Registering a trained checkpoint

Training writes checkpoints under `output_dir/<experiment_name>/`. Register
them by adding an entry to `configs/models/registry.json`:

```json
{
  "model_id": "resnet50-chestxray14",
  "architecture": "resnet50",
  "task_type": "multi_label",
  "checkpoint_path": "exp_resnet50_chestxray14/best.pt",
  "model_version": "0.1.0",
  "status_hint": "registered",
  "dataset": "NIH ChestX-ray14",
  "labels": ["Atelectasis", "...", "Hernia"],
  "training_summary": {"epochs": 30, "batch_size": 32, "learning_rate": 0.0001}
}
```

The entry becomes available as soon as the checkpoint file exists and passes
safe loading — no code changes.

## Evaluate after training

```bash
python -m training.evaluate \
    --checkpoint artifacts/checkpoints/exp_resnet50_chestxray14/best.pt \
    --dataset chestxray14 --data-dir data/chestxray14 \
    --labels-csv data/chestxray14/Data_Entry_2017.csv \
    --split test --render
```

Writes `reports/evaluations/<model>-<timestamp>.json` + curve PNGs and prints
macro metrics with bootstrap CIs. See docs/EVALUATION.md for metric semantics.
