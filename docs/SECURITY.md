# Security & Medical Responsibility

## Threat model

| Threat | Mitigation |
| --- | --- |
| Malicious checkpoint file (pickle code execution) | `torch.load(weights_only=True)` rejects non-tensor payloads; envelope validation; strict `state_dict` load against a freshly constructed architecture (`app/models/model_loader.py`) |
| Crafted image (decompression bomb, truncated file) | magic-byte sniffing, `PIL.MAX_IMAGE_PIXELS` guard, size limits, full-decode verification, intensity checks (`app/preprocessing/validation.py`) |
| Path traversal via client filenames | filenames sanitised and never used for storage (UUID artifact names); `ensure_path_within` containment checks |
| Oversized uploads | configurable `MEDVISION_UPLOAD_MAX_SIZE_MB` (default 15 MB) enforced before decoding |
| Log-based data leakage | access logs contain route/status/duration only — never image bytes or metadata contents |
| Header/clickjacking | `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` (middleware + nginx) |
| CORS abuse in shared deployments | explicit allow-list via `MEDVISION_CORS_ORIGINS` |

## Safe checkpoint loading — details

1. Envelope must be `{format_version, state_dict, metadata}`; metadata must
   contain `labels` and only JSON primitives (str/int/float/bool/list/dict).
2. `weights_only=True` makes unpickling arbitrary objects impossible — the
   suite proves this with an intentionally malicious pickle test
   (`tests/unit/test_models_and_gradcam.py::test_rejects_arbitrary_pickle`).
3. Metadata ↔ registry expectations are cross-checked (architecture, labels,
   task type); `state_dict` loads with `strict=True`, so missing/extra keys or
   shape mismatches are rejected.
4. Only locally-trained or locally-verified checkpoints are ever loaded. The
   platform has no code path that fetches weights from the network.

## Data protection

- **Original images are never persisted by default.** They are decoded in
  memory and discarded after inference. The database stores analysis metadata
  only (hashes, dimensions, predictions, timings).
- Derived Grad-CAM artifacts live under `artifacts/visualizations/<id>/` and
  are governed by `MEDVISION_VISUALIZATION_RETENTION_DAYS` (purge via the
  repository's `purge_older_than`).
- The content hash (`sha256`) supports deduplication/auditing; it is not an
  identity mechanism and cannot be reversed to the image.
- For shared deployments set `MEDVISION_DATABASE_URL` to PostgreSQL and keep
  the machine out of public networks.

## Medical responsibility (non-negotiable)

- The system is **research software**, not a medical device. It has no FDA/CE
  status and must not contact patient care workflows.
- Every API response embeds the disclaimer; every dashboard page shows it.
- Predictions are model estimates; confidence bands describe statistical
  decisiveness only, never correctness.
- Grad-CAM regions are model artefacts, never evidence of pathology.
- Dataset limitations (NLP-mined noisy labels, demographic/scanner bias,
  distribution shift) are documented and surfaced in reports.
- Operators are responsible for ensuring patient data only enters approved,
  governed systems.

## Disclosure policy

See [SECURITY.md](../SECURITY.md) at the repository root (contact, response
time, known limitations).
