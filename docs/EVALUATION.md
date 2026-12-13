# Evaluation Guide

> All metrics describe model behaviour on one research dataset split. They are
> not clinical validation. Metrics can degrade silently under distribution
> shift; a model that looks excellent on its own test split may fail on data
> from another hospital.

## Running an evaluation

```bash
# Synthetic (no dataset needed)
python -m training.evaluate --checkpoint artifacts/checkpoints/smoke_synthetic_efficientnet_b0/best.pt \
    --dataset synthetic --n-samples 100 --render

# NIH ChestX-ray14 test split (patient-level, leakage-free)
python -m training.evaluate --checkpoint <ckpt> --dataset chestxray14 \
    --data-dir data/chestxray14 --labels-csv data/chestxray14/Data_Entry_2017.csv --render
```

Outputs:

```
reports/evaluations/<model_id>-<timestamp>.json     # full machine-readable report
reports/evaluations/<report_id>/cm_<label>.png      # confusion matrices
reports/evaluations/<report_id>/roc_<label>.png     # ROC curves (Youden point)
reports/evaluations/<report_id>/pr_<label>.png      # precision-recall curves
reports/evaluations/<report_id>/calibration_<label>.png  # reliability diagrams
```

## Metric definitions (`app/evaluation/metrics.py`)

Computed per label at a fixed threshold (default 0.5), with support/positives
recorded:

| Metric | Definition |
| --- | --- |
| accuracy | (TP+TN)/N |
| precision | TP/(TP+FP) |
| recall / sensitivity | TP/(TP+FN) |
| specificity | TN/(TN+FP) |
| F1 | harmonic mean of precision and recall |
| ROC-AUC | ranking quality, threshold-free |
| PR-AUC | average precision, prevalence-sensitive |
| confusion | {tn, fp, fn, tp} |

Aggregates: **macro** (mean over labels with defined values), **micro**
(pooled over all decisions), **subset accuracy** (exact match over all labels),
**Hamming loss** (fraction of wrong label decisions).

### Undefined-metric policy

A label with no positives or no negatives in the split has undefined
precision/recall/AUC. MedVision reports these as `null` **with an explanatory
note** and excludes them from macro averages — rather than coercing to 0,
which would bias averages downward.

### Thresholds

Thresholds drive the thresholded metrics and are recorded with the report.
`roc_curve_points` also reports the Youden-J operating point per label —
useful, but **operating-point selection must be reported alongside metrics**;
tuning thresholds on the test split is overfitting to the test set.

## Confidence intervals

Percentile bootstrap (n=1000, seed=42) on macro-AUC over the whole
multi-label matrix:

```json
"macro_auc_confidence_interval": {
  "available": true,
  "point_estimate": 0.86,
  "lower": 0.83, "upper": 0.89,
  "confidence": 0.95, "n_bootstrap": 1000
}
```

Rules: `<10` samples → CI marked unavailable; metric undefined in >50% of
resamples → unavailable, with the reason stated. Bootstrap CIs quantify
sampling uncertainty **within this split**, not generalisation.

## Calibration

Reliability-curve bins (10) + Expected Calibration Error per label:

```
ECE = Σ_b (n_b/N) · |mean_predicted_b − observed_frequency_b|
```

Why it matters: a model with AUC 0.9 can still be badly calibrated — its
"90%" may correspond to 60% observed prevalence. Thresholded research
protocols (and any human review workflow) need calibrated probabilities.
The persisted report includes ECE per label; render with `--render` to see
reliability diagrams.

## Confusion matrices

Per label at the chosen threshold in standard sklearn orientation
(`[[TN, FP], [FN, TP]]`), rendered as dark-theme PNGs and stored in the JSON.

## Error analysis (recipe)

```python
# After loading y_true, y_prob from a run (see training/evaluate.py):
import numpy as np
errors = (y_prob >= 0.5) != y_true
per_sample_error = errors.mean(axis=1)
worst = np.argsort(per_sample_error)[-20:]   # inspect these images manually
```

Inspect the worst offenders with the Grad-CAM viewer — but remember Grad-CAM
explains the model, not the truth (docs/EXPLAINABILITY.md).

## Model comparison

`app/evaluation/report_generator.compare_reports` builds a benchmark table
(macro AUC/PR-AUC/F1, micro F1, Hamming, n_samples) across report ids:

```bash
curl "http://localhost:8000/api/v1/metrics/compare?reports=<id1>,<id2>"
```

**Fairness requirements** (enforced culturally, stated in every response):
identical dataset, identical patient-level split, identical preprocessing and
label space. Reports produced under different conditions are not comparable
and must not be ranked against each other.

## Reporting checklist

When you publish results produced with MedVision AI, include:

1. Dataset + version, split method (patient-level, seed), n per split.
2. Full per-label table at the operating threshold, plus threshold selection
   method.
3. ROC-AUC and PR-AUC with CIs; note prevalence where relevant.
4. Calibration (ECE) if probabilities are interpreted.
5. Dataset labels' provenance (e.g. NLP-mined → noisy).
6. The research-use-only disclaimer.
