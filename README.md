<h1 align="center">MedVision AI</h1>

<p align="center">
  <strong>Intelligent Medical Imaging Analysis &amp; Explainable AI Platform</strong><br>
  Chest X-ray research console · PyTorch · FastAPI · React · Grad-CAM
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black">
  <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-passing-brightgreen">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-yellow">
</p>

> [!CAUTION]
> **RESEARCH USE ONLY — NOT A MEDICAL DEVICE.**
> MedVision AI is an experimental prototype for research and education. Its
> outputs are statistical model estimates, **not medical diagnoses**. It has no
> regulatory clearance, no clinical validation, and must never be used for
> clinical decision making or as a substitute for a qualified radiologist.
> Every API response and every dashboard view carries this disclaimer.

---

## What is MedVision AI?

MedVision AI is a complete, self-hosted research platform for exploring
**deep-learning-based chest X-ray analysis** with **explainability**:

- **Multi-label classification** (NIH ChestX-ray14 label space) and **binary**
  tasks (e.g. RSNA pneumonia) with independent sigmoid outputs — labels are
  never treated as mutually exclusive classes.
- **Grad-CAM explanations** with adjustable overlay, colormap and exportable
  PNGs — implemented from scratch with PyTorch hooks (no external CAM library).
- **Honest state reporting**: if no trained weights are installed, the API and
  dashboard say so explicitly (`model_not_available` / `missing_weights`).
  Nothing is simulated.
- **Measured-only metrics**: evaluation reports are produced by the CLI from
  data you actually ran; the Evaluation Center refuses to invent numbers.
- **Reproducibility**: seeded splits, patient-level leakage prevention,
  checkpoint metadata that carries preprocessing parameters end-to-end.

The repository ships with a FastAPI backend, a React/TypeScript research
dashboard, a training + evaluation engine, a 103-test suite, Docker packaging,
and full documentation.

## Architecture

```mermaid
flowchart LR
    subgraph Browser["Research Dashboard (React + Vite + TS)"]
        UI["Pages: Dashboard · Analysis · Model Lab<br/>Evaluation Center · History · Settings"]
    end

    subgraph Backend["FastAPI Backend (app/)"]
        MW["Middleware: request-id · timing · security headers"]
        API["REST API /api/v1"]
        SVC["Services: analysis · model · history"]
        PRE["Preprocessing: validation · transforms · normalization"]
        INF["Inference: predictor · postprocessing · confidence"]
        CAM["Explainability: Grad-CAM · heatmap · visualization"]
        REG["Model registry + safe checkpoint loader"]
        EVAL["Evaluation: metrics · ROC/PR · calibration · reports"]
        DB[("SQLite / PostgreSQL<br/>analysis metadata only")]
        FS[("Artifacts: Grad-CAM PNGs<br/>(retention policy)")]
    end

    subgraph Training["Training Engine (training/)"]
        DS["Datasets: ChestX-ray14 · RSNA · synthetic"]
        TR["Trainer: AMP · clipping · schedulers · early stop"]
        CLI["CLIs: train · evaluate"]
    end

    UI -->|"relative URLs /api → proxy"| MW --> API --> SVC
    SVC --> PRE --> INF --> CAM
    SVC --> REG
    SVC --> DB
    CAM --> FS
    SVC --> EVAL
    DS --> TR --> CLI --> REG
    CLI --> EVAL --> FS
```

### Repository layout

```
medvision-ai/
├── app/                    # FastAPI backend (core, api, models, preprocessing,
│   │                       # inference, explainability, evaluation, services,
│   │                       # database, schemas)
│   └── main.py             # application factory
├── frontend/               # React 18 + TypeScript + Vite + Tailwind dashboard
├── training/               # datasets, splits, trainer, callbacks, CLI, experiments
├── configs/
│   ├── models/registry.json   # model registry (availability derived from disk)
│   └── labels/chestxray14.yaml
├── scripts/                # smoke checkpoints, environment check
├── tests/                  # unit / integration / API (pytest, no downloads)
├── docs/                   # ARCHITECTURE, API, DATASETS, TRAINING, EVALUATION,
│   │                       # EXPLAINABILITY, SECURITY, DEVELOPMENT
├── reports/evaluations/    # persisted evaluation reports (JSON + curve PNGs)
├── artifacts/              # checkpoints + Grad-CAM artifacts (gitignored)
├── deployment/nginx.conf   # SPA + API reverse proxy
├── Dockerfile              # backend image (CPU-first)
├── frontend/Dockerfile     # frontend image (nginx)
├── docker-compose.yml      # backend + frontend with healthchecks
├── Makefile · pyproject.toml · .github/workflows/ci.yml
```

## Feature list

| Area | Features |
| --- | --- |
| Models | ResNet-50, DenseNet-121, EfficientNet-B0 · transfer learning · configurable heads · fine-tuning/freeze |
| Training | AMP (CUDA) · gradient clipping · cosine/plateau/step LR · early stopping · checkpoint manager · class-imbalance (pos_weight, weighted sampling) · multi-label BCE |
| Data | NIH ChestX-ray14 · RSNA pneumonia loaders · patient-level splits with leakage assertions · integrity checks · class distribution analysis · synthetic dataset for CI |
| Inference | strict validation (magic bytes, size, intensity) · checkpoint-metadata-consistent preprocessing · calibrated confidence metrics (score/entropy/margin) · per-label thresholds |
| Explainability | Grad-CAM for all three architectures · colormaps (turbo/jet/inferno/hot) · adjustable opacity · original/heatmap/overlay triptych · persisted artifacts |
| Evaluation | per-label accuracy/precision/recall/F1/sensitivity/specificity/ROC-AUC/PR-AUC · macro/micro aggregates · undefined-metric safety · bootstrap CIs · calibration (ECE) · confusion-matrix/curve rendering · report comparison |
| API | `/health`, `/api/v1/models`, `/api/v1/analyze`, `/analyze/batch`, `/analysis/{id}`, `/analysis/history`, `/analysis/stats`, `/metrics`, `/metrics/compare`, `/system/info`, `/system/training-runs` · request IDs · structured errors · CORS · OpenAPI docs at `/docs` |
| Frontend | 6 pages wired to the real API · drag-and-drop upload · Grad-CAM viewer · probability bars · history with persisted detail · live training curves · research disclaimers |
| Ops | Docker + Compose + healthchecks · GitHub Actions CI (lint/type/test/build) · Makefile · `.env` configuration |

## Quickstart

### 1. Backend (Python 3.11+)

```bash
git clone https://github.com/medvision-ai/medvision-ai.git
cd medvision-ai

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # CPU wheels
pip install --no-deps -e .
pip install pytest pytest-asyncio httpx ruff mypy types-PyYAML

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000/docs> for the interactive API documentation.

### 2. Dashboard (Node 20+)

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000 (proxies /api to :8000)
```

### 3. Make inference available

The platform starts with **no usable weights** — that is intentional and
honest. Two options:

```bash
# Option A: synthetic smoke-test weights (no dataset needed; predictions have
#           NO medical meaning but exercise the entire pipeline)
python scripts/create_smoke_checkpoint.py --architectures efficientnet_b0

# Option B: train on real data (requires the dataset locally; see docs/DATASETS.md)
python -m training.train --config training/experiments/exp_efficientnet_b0_chestxray14.yaml \
    --pretrained
```

The registry (`configs/models/registry.json`) tracks every model; the dashboard
updates its availability state live from the filesystem.

### 4. Verify everything

```bash
make test            # 103 tests (unit + integration + API)
make lint            # ruff + mypy
python scripts/check_environment.py
curl http://localhost:8000/health
```

## Dataset setup

Datasets are **never downloaded automatically** and never committed.
See [docs/DATASETS.md](docs/DATASETS.md) for obtaining NIH ChestX-ray14 /
CheXpert / RSNA pneumonia and the expected local layout:

```
data/chestxray14/
├── images/                 # 112,120 PNGs
└── Data_Entry_2017.csv
```

## Training & evaluation

```bash
# Train (experiment configs in training/experiments/)
python -m training.train --config training/experiments/exp_resnet50_chestxray14.yaml --pretrained

# Evaluate on the patient-level test split; writes reports/evaluations/<id>.json
python -m training.evaluate --checkpoint artifacts/checkpoints/exp_resnet50_chestxray14/best.pt \
    --dataset chestxray14 --data-dir data/chestxray14 \
    --labels-csv data/chestxray14/Data_Entry_2017.csv --render
```

See [docs/TRAINING.md](docs/TRAINING.md) and [docs/EVALUATION.md](docs/EVALUATION.md).

## API usage

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
     -H "X-Request-ID: my-trace-1" \
     -F "file=@sample_xray.png" \
     -F 'model_id=resnet50-chestxray14' \
     -F 'enable_gradcam=true' \
     -F 'gradcam_colormap=turbo'
```

The response contains probabilities (independent sigmoids), statistical
confidence with caveats, base64 Grad-CAM images, preprocessing provenance, and
timings — plus the disclaimer. Full reference: [docs/API.md](docs/API.md).

## Dashboard screenshots

> Placeholders — add screenshots of your local deployment here.

| Dashboard | Image Analysis |
| :---: | :---: |
| ![Dashboard placeholder](docs/assets/placeholder-dashboard.png) | ![Analysis placeholder](docs/assets/placeholder-analysis.png) |
| **Model Laboratory** | **Evaluation Center** |
| ![Models placeholder](docs/assets/placeholder-models.png) | ![Evaluation placeholder](docs/assets/placeholder-evaluation.png) |

## Model comparison methodology

1. Train each architecture with the same label space, split seed and
   preprocessing (`training/experiments/*.yaml`).
2. Evaluate each checkpoint on the **same patient-level test split** with
   `training.evaluate` — one report per model.
3. Compare in the dashboard (Evaluation Center → Benchmark comparison) or via
   `GET /api/v1/metrics/compare?reports=<id1>,<id2>`.
4. Reports from different datasets/splits/preprocessing are **not comparable**;
   the API refuses to rank them silently.

## Testing

```bash
pytest tests/ -q                     # 103 tests, CPU-only, no downloads
pytest tests/ -q -m "not slow"       # skip the tiny training integration test
```

The suite uses synthetic images and randomly-initialised micro-checkpoints; it
never requires datasets, pretrained weights, or network access.

## Docker

```bash
docker compose up --build -d
# Dashboard:  http://localhost:8080
# API + docs: http://localhost:8000
```

Volumes: `medvision-artifacts` (checkpoints, Grad-CAM artifacts, SQLite DB).
CPU-first; optional GPU notes in `docker-compose.yml` and
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Project limitations

- **No clinical validity**: labels in public datasets are mined from reports
  (noisy weak supervision); models trained on them inherit those errors.
- **Dataset bias**: demographic, scanner and site biases transfer to models;
  distribution shift can silently degrade performance.
- **Grad-CAM is not evidence**: it explains the model, not the patient.
- **Small validation sets** make every metric (including bootstrap CIs) fragile.
- **No authentication** — bind to localhost or put an authenticating proxy in
  front for shared deployments.
- Preprocessing defaults to bilinear resize without cropping; extreme aspect
  ratios are flagged but preserved (documented in docs/EXPLAINABILITY.md).

## Roadmap

- [ ] DICOM (`.dcm`) upload path for the API (dataset loaders already support it)
- [ ] Temperature scaling / isotonic calibration utilities + recalibration CLI
- [ ] ONNX export path for inference benchmarking
- [ ] Test-time augmentation option with aggregated probabilities
- [ ] Multi-architecture benchmark harness (one command, all reports)
- [ ] WebGPU/WebGL-accelerated Grad-CAM viewer side-by-scan navigation
- [ ] PostgreSQL migration guide + Alembic migrations

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layered architecture, data flow, design decisions |
| [docs/API.md](docs/API.md) | Endpoint reference, error codes, examples |
| [docs/DATASETS.md](docs/DATASETS.md) | Obtaining datasets, layout, licensing, ethics |
| [docs/TRAINING.md](docs/TRAINING.md) | Experiment configs, trainer internals, reproducibility |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metric definitions, thresholds, calibration, CIs |
| [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md) | Grad-CAM math, reading heatmaps, limitations |
| [docs/SECURITY.md](docs/SECURITY.md) | Threat model, safe checkpoint loading, privacy |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Local setup, testing, CI, Docker, GPU notes |

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). The
project's honesty rules (no fabricated results, strict safety checks, research
disclaimers) apply to every change.

## License

[MIT](LICENSE) — with an explicit research-use-only notice. This software is
not a medical device and carries no warranty.
