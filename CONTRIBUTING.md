# Contributing to MedVision AI

Thank you for considering a contribution. This project is research software with
a strict honesty policy: **nothing is ever fabricated** — no metrics, no
"demo" predictions, no simulated dashboards.

## Ground rules

1. **Research-only scope.** Contributions must not present outputs as
   diagnostics or claim clinical validity. Every user-facing surface carries
   the research-only disclaimer; keep it.
2. **Real code only.** No empty placeholder modules, no mocked endpoints that
   pretend to work. If a feature is incomplete, open an issue describing
   exactly what is missing.
3. **No medical data in Git.** Datasets, weights, and PHI never enter the
   repository or CI artifacts.
4. **Safety checks stay strict.** Checkpoint loading stays `weights_only=True`
   with strict state-dict validation; upload validation must never be loosened
   to make a test pass.

## Development workflow

```bash
make setup          # install backend + frontend deps
make lint           # ruff + mypy
make test           # pytest (103 tests; no downloads needed)
make typecheck      # frontend tsc
make smoke-checkpoint   # synthetic weights for manual testing
make api            # backend on :8000
make frontend       # dashboard on :3000
```

## Pull requests

- Small, focused PRs with a clear description of the change and motivation.
- New backend code needs type hints, docstrings, and tests.
- Any change to the API contract updates `docs/API.md` and the TS types in
  `frontend/src/types/api.ts`.
- CI (`.github/workflows/ci.yml`) must pass: ruff, mypy, pytest (3.11 + 3.12),
  frontend type-check + build.

## Reporting security or safety issues

See [SECURITY.md](SECURITY.md). Please do not open public issues for
exploitable problems.
