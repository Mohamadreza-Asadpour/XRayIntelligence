"""API endpoint tests (full request/response cycle via ASGI transport)."""

from __future__ import annotations

from tests.conftest import make_xray_bytes


class TestHealthAndSystem:
    async def test_health(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("ok", "degraded")
        assert data["checks"]["database"] == "ok"

    async def test_system_info(self, client):
        response = await client.get("/api/v1/system/info")
        assert response.status_code == 200
        data = response.json()
        assert data["device"]["resolved"] == "cpu"
        assert data["database"]["stores_images"] is False
        assert len(data["capabilities"]["architectures"]) == 3
        assert "RESEARCH" in data["disclaimer"].upper()

    async def test_training_runs_endpoint(self, client):
        response = await client.get("/api/v1/system/training-runs")
        assert response.status_code == 200
        assert "runs" in response.json()


class TestModelsEndpoints:
    async def test_list_models(self, client):
        response = await client.get("/api/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert len(data["models"]) == 1
        model = data["models"][0]
        assert model["status"] == "available"
        assert model["available"] is True
        assert model["is_smoke_test"] is True
        assert data["any_available"] is True

    async def test_model_detail(self, client):
        response = await client.get("/api/v1/models/test-tiny")
        assert response.status_code == 200
        assert response.json()["model"]["labels"] == ["Normal", "Pneumonia"]

    async def test_unknown_model_404(self, client):
        response = await client.get("/api/v1/models/nope")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "model_not_found"

    async def test_deep_check(self, client):
        response = await client.get("/api/v1/models?deep_check=true")
        assert response.status_code == 200
        assert response.json()["models"][0]["status"] == "available"


class TestAnalyze:
    async def test_successful_analysis(self, client, sample_image_bytes):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("scan.png", sample_image_bytes, "image/png")},
            data={"enable_gradcam": "true", "gradcam_colormap": "turbo"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["model"]["model_id"] == "test-tiny"
        assert len(data["predictions"]) == 2
        prediction = data["predictions"][0]
        assert {"label", "probability", "threshold", "predicted"} <= set(prediction)
        assert data["confidence"]["level"] in ("low", "moderate", "high")
        assert data["gradcam"]["available"] is True
        assert data["gradcam"]["images"]["overlay"].startswith("iVBOR")  # PNG magic in b64
        assert data["input"]["sha256"]
        assert "RESEARCH" in data["disclaimer"].upper()
        assert data["timing"]["total_ms"] > 0

    async def test_gradcam_can_be_disabled(self, client, sample_image_bytes):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("scan.png", sample_image_bytes, "image/png")},
            data={"enable_gradcam": "false"},
        )
        assert response.status_code == 200
        assert response.json()["gradcam"]["available"] is False

    async def test_rejects_non_image(self, client):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("scan.png", b"definitely not an image", "image/png")},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] in ("image_validation_failed", "unsupported_image_format")

    async def test_rejects_wrong_content_type(self, client):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("scan.gif", b"GIF89a" + b"0" * 200, "image/gif")},
        )
        assert response.status_code == 422

    async def test_rejects_oversized(self, client, test_settings):
        huge = make_xray_bytes(512, 512) + b"\0" * (test_settings.upload_max_size_bytes + 1)
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("huge.png", huge, "image/png")},
        )
        assert response.status_code in (413, 422)

    async def test_batch_analysis(self, client, sample_image_bytes):
        files = [
            ("files", (f"img{i}.png", sample_image_bytes, "image/png"))
            for i in range(3)
        ]
        files.append(("files", ("bad.png", b"junk", "image/png")))
        response = await client.post(
            "/api/v1/analyze/batch",
            files=files,
            data={"enable_gradcam": "false"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["completed"] == 3
        assert data["failed"] == 1
        assert data["status"] == "partial_failure"
        assert data["results"][3]["error_code"]

    async def test_batch_size_limit(self, client, sample_image_bytes):
        files = [
            ("files", (f"img{i}.png", sample_image_bytes, "image/png"))
            for i in range(33)
        ]
        response = await client.post("/api/v1/analyze/batch", files=files)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"

    async def test_analysis_persisted_and_retrievable(self, client, sample_image_bytes):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("scan.png", sample_image_bytes, "image/png")},
            data={"enable_gradcam": "false"},
        )
        analysis_id = response.json()["analysis_id"]

        history = await client.get("/api/v1/analysis/history")
        assert history.status_code == 200
        assert history.json()["total"] >= 1
        assert history.json()["items"][0]["analysis_id"] == analysis_id

        detail = await client.get(f"/api/v1/analysis/{analysis_id}")
        assert detail.status_code == 200
        assert detail.json()["input"]["filename"] == "scan.png"

        missing = await client.get("/api/v1/analysis/ghost-id")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "analysis_not_found"

    async def test_stats_endpoint(self, client, sample_image_bytes):
        await client.post(
            "/api/v1/analyze",
            files={"file": ("s.png", sample_image_bytes, "image/png")},
            data={"enable_gradcam": "false"},
        )
        stats = await client.get("/api/v1/analysis/stats")
        assert stats.status_code == 200
        assert stats.json()["total_analyses"] >= 1

    async def test_request_id_header(self, client, sample_image_bytes):
        response = await client.post(
            "/api/v1/analyze",
            files={"file": ("s.png", sample_image_bytes, "image/png")},
            data={"enable_gradcam": "false"},
            headers={"X-Request-ID": "trace-123"},
        )
        assert response.headers["X-Request-ID"] == "trace-123"


class TestMetricsEndpoints:
    async def test_no_reports_message(self, client, test_settings):
        # Fresh reports dir per test run (tmp_path) - may or may not have reports.
        response = await client.get("/api/v1/metrics")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["reports"], list)
        assert "never fabricated" in data["message"] or data["any_reports"]

    async def test_metrics_compare_validation(self, client):
        response = await client.get("/api/v1/metrics/compare?reports=does-not-exist")
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "evaluation_error"

    async def test_generate_then_read_report(self, client, test_settings, sample_multilabel_data):
        from app.evaluation.report_generator import run_evaluation

        y_true, y_prob = sample_multilabel_data
        run_evaluation(
            y_true, y_prob, ["a", "b", "c"],
            model_id="api-test", dataset="synthetic", render_images=False,
            reports_dir=test_settings.reports_dir,
        )
        response = await client.get("/api/v1/metrics")
        assert response.status_code == 200
        data = response.json()
        assert data["any_reports"] is True
        report_id = data["reports"][0]["report_id"]
        compare = await client.get(f"/api/v1/metrics/compare?reports={report_id}")
        assert compare.status_code == 200
        assert compare.json()["comparison"][0]["model_id"] == "api-test"


class TestErrorContract:
    async def test_error_payload_shape(self, client):
        response = await client.get("/api/v1/models/ghost")
        payload = response.json()["error"]
        assert {"code", "message", "details"} <= set(payload)
        assert payload["code"] == "model_not_found"

    async def test_openapi_available(self, client):
        response = await client.get("/openapi.json")
        assert response.status_code == 200
        assert "MedVision" in response.json()["info"]["title"]
