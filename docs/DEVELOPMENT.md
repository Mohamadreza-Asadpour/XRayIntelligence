# Development Guide

## Prerequisites

- Python 3.11+ (3.12 recommended), Node.js 20+, optional Docker.
- 4 GB RAM is sufficient for CPU inference and the full test suite.

## Setup

```bash
make setup            # backend deps (CPU torch) + frontend deps
# or manually:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps -e .
pip install pytest pytest-asyncio pytest-cov httpx ruff mypy types-PyYAML
cd frontend && npm install
```

Windows: create the venv with `py -3.11 -m venv .venv`, activate via
`.venv\Scripts\activate`; all paths in the codebase are handled with
`pathlib` and are Windows-safe.

## Daily commands

```bash
make api              # uvicorn on :8000 (reload)
make frontend         # vite on :3000, proxies /api
make test             # pytest (103 tests)
make test-fast        # without the slow training test
make lint             # ruff + mypy
make typecheck        # frontend tsc
make smoke-checkpoint # synthetic weights for manual testing
```

## Code standards

- **Type hints everywhere** in `app/` and `training/`; `mypy` passes with
  `check_untyped_defs = true` (strictness beyond that is welcome).
- **Ruff** with rules E/F/W/I/B/UP/C4/SIM; line length 110.
- Docstrings on every public module/class/function; explain *why* in the body.
- Modules stay small and focused; no circular imports (domain never imports
  HTTP layers).
- Explicit exceptions from `app/core/exceptions.py` — never bare `except`.
- Tests for every bug fix (regression test first).

## Test suite layout

```
tests/
├── conftest.py                 # synthetic images, tiny checkpoint, app fixtures
├── unit/                       # validation, transforms, metrics, Grad-CAM,
│                               # checkpoints, registry, database, security
├── integration/                # predictor pipeline, tiny real training run,
│                               # evaluation pipeline
└── api/                        # endpoint tests via ASGI transport (async httpx)
```

Principles: no network, no datasets, no pretrained weights; tiny
random-initialised checkpoints; strict assertions (the suite caught real bugs:
a lazy-delete issue in the repository, a checkpoint-label bug, an evaluation
persistence bug).

## CI (`.github/workflows/ci.yml`)

1. `backend-tests` (matrix 3.11/3.12): CPU torch → ruff → mypy → pytest with
   coverage.
2. `frontend`: npm ci → tsc → vite build.
3. `docker` (main pushes only): builds both images after green tests.

## Docker

```bash
docker compose up --build -d        # backend :8000, frontend :8080
docker compose logs -f backend
docker compose down
```

- Backend image: python-slim + CPU torch, non-root user, curl healthcheck,
  artifacts volume.
- Frontend image: node build stage → nginx runtime, `/api` + `/health` + docs
  proxied to the `backend` service, SPA fallback.
- Configuration via `MEDVISION_*` env vars (`.env.example`).

## GPU notes

- Install CUDA wheels instead of the CPU index: `pip install torch torchvision`
  (default index) and run with `MEDVISION_DEVICE=cuda`.
- Training enables `torch.amp` automatically on CUDA; inference runs fp32.
- docker-compose: uncomment the NVIDIA device block (requires
  nvidia-container-toolkit).

## Database migrations

Development uses `Base.metadata.create_all` (idempotent). Schema-breaking
changes should ship with a migration note in the PR and, once the project
adopts Alembic (roadmap), a revision script.

## Release checklist

- [ ] `make lint && make test && make typecheck`
- [ ] `docker compose up --build` smoke test: `/health`, `/docs`, dashboard
      loads, analysis works with a smoke checkpoint
- [ ] Docs updated (API.md for contract changes; this file for workflow changes)
- [ ] Version bump in `pyproject.toml` + `app/__init__.py::APP_VERSION`
- [ ] No fabricated numbers anywhere in the changelog
