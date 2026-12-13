# Architecture

MedVision AI follows a layered, dependency-light architecture: each package can
be imported and tested independently, and nothing in the domain layer knows
about HTTP.

```mermaid
flowchart TD
    subgraph app
        A1[api/ - routes, middleware, dependencies] --> A2[services/]
        A1 --> A3[schemas/ - pydantic contracts]
        A2 --> A4[models/ - registry + safe loader]
        A2 --> A5[preprocessing/]
        A2 --> A6[inference/]
        A6 --> A7[explainability/]
        A2 --> A8[database/]
        A2 --> A9[evaluation/]
        A10[core/ - config, logging, exceptions, security]
    end
    A1 --> T[training/ - datasets, trainer, CLI]
```

## Layers

| Layer | Package | Responsibility | Knows about |
| --- | --- | --- | --- |
| HTTP | `app/api`, `app/main.py` | routing, validation, middleware, error mapping | services, schemas, core |
| Contracts | `app/schemas` | pydantic request/response models | nothing (pure data) |
| Orchestration | `app/services` | analysis pipeline, model lifecycle, history | domain + database + core |
| Domain | `app/preprocessing`, `app/inference`, `app/explainability`, `app/evaluation` | image validation, transforms, predictor, Grad-CAM, metrics | core (+ torch/sklearn) |
| Persistence | `app/database` | SQLAlchemy models + repository | core |
| Model assets | `app/models` | architecture zoo, registry, checkpoint safety | core, torch |
| Training | `training/` | datasets, splits, trainer, CLIs | app domain packages |

Dependency rule: arrows point inward. `app/preprocessing` never imports
services; services never import `fastapi`.

## Request flow (single analysis)

```mermaid
sequenceDiagram
    participant C as Dashboard/curl
    participant M as Middleware
    participant R as POST /api/v1/analyze
    participant S as AnalysisService
    participant P as Predictor
    participant G as GradCAM
    participant D as Database

    C->>M: multipart image + options
    M->>R: assign X-Request-ID, start timer
    R->>S: analyze(bytes, filename, options)
    S->>S: resolve registry entry (409 if weights missing)
    S->>S: validate bytes (magic, size, decode, intensity)
    S->>P: preprocess with checkpoint metadata (resize/mean/std)
    P->>P: forward pass -> logits
    P->>P: sigmoid/softmax -> per-label probabilities
    P->>G: hooks on target layer -> Grad-CAM heatmap
    P->>S: AnalysisResult (predictions, confidence, CAM, timing)
    S->>S: persist visualization PNG artifact
    S->>D: insert AnalysisRecord (metadata only, no pixels)
    S->>R: AnalysisResponse schema
    R->>C: JSON + X-Request-ID + X-Process-Time-Ms
```

## Key design decisions

1. **Checkpoint metadata is the single source of truth for preprocessing.**
   `input_size` and `normalization` travel inside the checkpoint envelope, so a
   served model always receives exactly the preprocessing it was trained with
   (`app/inference/predictor.py`, `app/preprocessing/normalization.py`).

2. **Availability is derived, never stored.** The registry JSON declares
   *intent*; `ModelRegistry.resolve_status` computes *reality* from the
   filesystem (missing → `missing_weights`, bad file → `invalid`). The API and
   dashboard therefore cannot claim a model works when it does not.

3. **Safe checkpoint envelope.** `{format_version, state_dict, metadata}` where
   metadata contains JSON primitives only. Loading uses `torch.load(weights_only=True)`
   plus strict `state_dict` validation against a freshly constructed
   architecture — mismatched keys/class counts are rejected.

4. **Multi-label honesty.** Sigmoid outputs are independent; probabilities are
   never normalised to sum to 1; thresholds are per-label and reported with
   every prediction.

5. **Sync endpoints + threadpool.** CPU inference is blocking; FastAPI runs
   `def` endpoints in a worker pool, keeping the event loop responsive.

6. **Logs never touch pixels.** The access middleware logs route/status/duration
   only; the database stores metadata; original images are discarded unless
   `MEDVISION_KEEP_UPLOADED_IMAGES=true`.

7. **Evaluation artifacts are files.** Reports live in
   `reports/evaluations/*.json` with curve PNGs next to them. Serve-time
   endpoints only *read* what the CLI produced — the Evaluation Center cannot
   fabricate metrics.

## Extending

- **New architecture**: subclass `MedVisionModel`
  (`app/models/architectures/`), expose `gradcam_target_layer_names`, register
  in `MODEL_CLASSES` and `ARCHITECTURES`. Add a unit test with Grad-CAM.
- **New dataset**: implement a `Dataset` with `.targets`, `.indices`,
  `.class_distribution()` and a patient-level `split()` classmethod
  (see `training/datasets/chestxray.py`).
- **New endpoint**: schema in `app/schemas`, service logic, thin route in
  `app/api/routes`, tests in `tests/api`.
