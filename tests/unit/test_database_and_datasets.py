"""Database layer and synthetic dataset unit tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
import torch

from app.database import AnalysisRecord, AnalysisRepository, Database
from app.database.models import utcnow


@pytest.fixture()
def db(test_settings):
    database = Database(test_settings)
    database.create_all()
    return database


def make_record(analysis_id: str, **overrides) -> AnalysisRecord:
    defaults = {
        "id": analysis_id,
        "status": "completed",
        "model_id": "m",
        "model_version": "1.0",
        "model_architecture": "efficientnet_b0",
        "task_type": "multi_label",
        "labels": ["a"],
        "filename": "img.png",
        "file_hash": "0" * 64,
        "file_size_bytes": 10,
        "image_width": 64,
        "image_height": 64,
        "image_format": "png",
        "top_label": "a",
        "top_probability": 0.9,
        "confidence_score": 0.9,
        "confidence_level": "high",
        "duration_ms": 12.5,
        "created_at": utcnow(),
    }
    defaults.update(overrides)
    return AnalysisRecord(**defaults)


class TestRepository:
    def test_create_and_get(self, db):
        with db.session() as session:
            repo = AnalysisRepository(session)
            repo.create(make_record("id-1"))
        with db.session() as session:
            record = AnalysisRepository(session).get("id-1")
        assert record is not None
        assert record.model_id == "m"
        assert record.top_probability == pytest.approx(0.9)

    def test_list_and_stats(self, db):
        with db.session() as session:
            repo = AnalysisRepository(session)
            for i in range(5):
                repo.create(make_record(f"id-{i}", status="failed" if i == 4 else "completed"))
        with db.session() as session:
            repo = AnalysisRepository(session)
            records, total = repo.list(limit=3)
            assert total == 5 and len(records) == 3
            stats = repo.stats()
        assert stats["total_analyses"] == 5
        assert stats["failed_analyses"] == 1
        assert stats["completed_analyses"] == 4
        assert "m" in stats["per_model_counts"]

    def test_filter_by_model(self, db):
        with db.session() as session:
            repo = AnalysisRepository(session)
            repo.create(make_record("a", model_id="m1"))
            repo.create(make_record("b", model_id="m2"))
        with db.session() as session:
            records, total = AnalysisRepository(session).list(model_id="m2")
        assert total == 1 and records[0].id == "b"

    def test_delete_and_purge(self, db):
        with db.session() as session:
            repo = AnalysisRepository(session)
            repo.create(make_record("del-1"))
            assert repo.delete("del-1") is True
            assert repo.delete("del-1") is False
        with db.session() as session:
            repo = AnalysisRepository(session)
            stale_created = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=4000)
            repo.create(make_record("old", status="completed", created_at=stale_created))
            assert repo.purge_older_than(3650) == 1


class TestSyntheticDataset:
    def test_shapes_and_targets(self):
        from training.datasets.synthetic import SyntheticXrayDataset

        dataset = SyntheticXrayDataset(16, ["a", "b", "c"], input_size=(64, 64), seed=1)
        assert len(dataset) == 16
        tensor, target = dataset[0]
        assert tensor.shape == (3, 64, 64)
        assert target.shape == (3,)
        assert set(dataset.class_distribution()) == {"a", "b", "c"}

    def test_deterministic_with_seed(self):
        from training.datasets.synthetic import SyntheticXrayDataset

        d1 = SyntheticXrayDataset(4, ["a"], input_size=(32, 32), seed=5)
        d2 = SyntheticXrayDataset(4, ["a"], input_size=(32, 32), seed=5)
        t1, _ = d1[2]
        t2, _ = d2[2]
        assert torch.equal(t1, t2)

    def test_empty_rejected(self):
        from training.datasets.synthetic import SyntheticXrayDataset

        with pytest.raises(ValueError):
            SyntheticXrayDataset(0, ["a"])

    def test_each_label_present(self):
        from training.datasets.synthetic import SyntheticXrayDataset

        dataset = SyntheticXrayDataset(50, [f"l{i}" for i in range(14)], input_size=(32, 32))
        counts = dataset.class_distribution()
        assert all(v >= 1 for v in counts.values())
