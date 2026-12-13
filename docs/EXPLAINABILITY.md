# Explainability (Grad-CAM)

## What it is

Grad-CAM (Selvaraju et al., ICCV 2017 / IJCV 2020) produces a coarse,
class-discriminative saliency map by weighting the feature-map activations of
a target convolutional layer with the spatially-averaged gradients of the
target class score:

```mermaid
flowchart LR
    A["input tensor"] --> B["forward pass<br/>capture activations A_k at target layer"]
    B --> C["backward pass on class score y_c<br/>capture gradients"]
    C --> D["channel weights w_k = ReLU(mean spatial gradient)"]
    D --> E["CAM = ReLU( Σ_k w_k · A_k )"]
    E --> F["upsample to input size (bilinear)"]
    F --> G["min-max normalize → heatmap"]
    G --> H["overlay on original image (colormap + alpha)"]
```

Implementation: `app/explainability/gradcam.py` — pure PyTorch forward/backward
hooks, no external CAM library.

## Target layers per architecture

| Architecture | Target | Why |
| --- | --- | --- |
| ResNet-50 | `backbone.layer4` | final residual stage (7×7 grid at 224px) |
| DenseNet-121 | `backbone.features.denseblock4` | final dense block |
| EfficientNet-B0 | `backbone.features.8` | final conv block before pooling (1280 ch) |

Deeper layers produce the most semantically aligned CAMs for classification.
Invalid target paths raise `GradCAMError` instead of silently producing
garbage; hook bookkeeping is fully removed after each call.

## Behavioural guarantees

- `class_index=None` explains the top-predicted class; any index 0..L-1 is
  accepted (`gradcam_class_index` in the API).
- An **all-zero CAM is a valid outcome** (no positive contribution for that
  class) and is returned as such — not treated as an error.
- Grad-CAM failures never fail the analysis: the response carries
  `gradcam.available=false` plus `gradcam.error` explaining why.

## Artifacts per analysis

| Image | Contents |
| --- | --- |
| `original` | the decoded RGB image (post-EXIF-orientation) |
| `heatmap` | colormap-rendered CAM alone |
| `overlay` | CAM blended over the original (`alpha`, default 0.4) |
| `max_region` | bounding box + centroid of cells ≥ 50% of peak intensity |

All three are returned as base64 PNGs; the combined triptych is persisted
under `artifacts/visualizations/<analysis_id>/report.png` subject to the
retention policy. Colormaps: `turbo`, `jet`, `inferno`, `hot`.

## How to read (and how NOT to read) a heatmap

**Reasonable research uses:**

- Sanity-checking *what the model attends to* (e.g. lungs vs. corner text vs.
  ECG leads).
- Comparing attention across architectures for the same prediction.
- Spotting shortcut learning: if "Pneumonia" CAMs light up the *device
  markers*, the model likely learned a dataset artefact — a serious finding.
- Triaging analyses for human review (which cases did the model find hard?).

**Invalid conclusions a heatmap cannot support:**

1. "The highlighted region contains the pathology" — Grad-CAM identifies
   regions *influential to the model's output*, not ground truth. The
   highlighted area is often larger or offset from true lesions.
2. "A dark heatmap means the model looked at the wrong place" — weights are
   averaged over channels; spatial precision is limited to the target layer's
   resolution (≈7×7 upsampled).
3. "Grad-CAM proves the model reasons like a radiologist" — it proves nothing
   about reasoning; it is a post-hoc linearisation of a deep computation.
4. "Absence of highlight means absence of disease" — no.

Every Grad-CAM payload from the API includes `interpretation_limit` stating
items 1-3 verbatim; the dashboard renders it under the viewer.

## Known limitations

- Resolution: coarse grids upsampled to input size; edges are smoothed
  (bilinear), so never use CAM boundaries for localisation tasks.
- Variants not implemented: Grad-CAM++, LayerCAM, ScoreCAM, HiResCAM. For
  multi-layer maps the current implementation averages normalized per-layer
  CAMs when multiple targets are configured.
- Miscalibrated models produce misleading CAMs — run calibration analysis
  first (docs/EVALUATION.md).
- Known Grad-CAM pitfalls apply unchanged: saturation effects, negative-
  evidence hiding (ReLU), and class-dependent maps for multi-label heads.
