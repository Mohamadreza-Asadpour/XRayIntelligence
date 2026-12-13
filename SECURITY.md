# Security Policy

## Scope

MedVision AI is research software for analysing medical images in local,
supervised settings. It is not hardened for hostile networks or multi-tenant
deployment.

## Reporting a vulnerability

- Email: `security@medvision-ai.example` (placeholder — replace before publishing).
- Please include reproduction steps and affected versions.
- We aim to respond within 7 days. Do not open public issues for exploitable
  bugs.

## Security model and guarantees

| Area | Status |
| --- | --- |
| Model loading | `torch.load(..., weights_only=True)` — arbitrary pickled code cannot execute; envelope + strict `state_dict` validation enforced (`app/models/model_loader.py`) |
| Upload handling | extension + magic-byte sniffing, size limits, decompression-bomb guard, decode verification; corrupted files rejected with structured errors |
| Path traversal | client filenames are sanitised and never used for storage; artifacts stored under generated UUIDs; `ensure_path_within` guards filesystem access |
| Data privacy | original images are processed in memory and **not persisted** by default; DB stores metadata only; derived visualizations follow a configurable retention policy |
| Logs | image payloads are never logged; request ids allow tracing without content |
| Headers | `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` set by middleware |
| Secrets | none required for local use; never commit `.env` |

## Known limitations

- No authentication/authorisation layer — bind the API to localhost or an
  authenticating reverse proxy before exposing it.
- SQLite is fine for single-user research; use PostgreSQL for shared deployments.
- CORS defaults cover local development ports; tighten for shared deployments.
- Runs as a non-root user in Docker; the `artifacts` volume is writable by the
  service user only.

## Responsible use

Even with correct security behaviour, **medical images may identify patients**.
Follow your institution's data-governance rules, use anonymised data, and do
not upload real patient images to systems that are not approved for them.
