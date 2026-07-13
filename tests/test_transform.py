"""Tests for transactional Bronze-to-Silver transformation."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pandas as pd
import pytest

import health_platform.transform as transform_module
from health_platform.database import database_connection
from health_platform.ingest import compute_file_hash, ingest_wearable_csv
from health_platform.models import IngestionResult
from health_platform.transform import (
    transform_bronze_batch,
    transform_completed_bronze,
)


SECRET = "transform-test-secret"
HEADER = "user_id,timestamp,heart_rate,sleep_minutes\n"


def _ingest(
    tmp_path: Path,
    rows: str,
    name: str = "wearable.csv",
) -> tuple[Path, IngestionResult]:
    source = tmp_path / "input" / name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(HEADER + rows, encoding="utf-8")
    db_path = tmp_path / "database" / "health.duckdb"
    result = ingest_wearable_csv(source, db_path, tmp_path / "bronze")
    return db_path, result


def _fetchall(db_path: Path, sql: str) -> list[tuple[object, ...]]:
    with database_connection(db_path) as connection:
        return connection.execute(sql).fetchall()


def test_sample_transformation_counts_mapping_privacy_and_state(tmp_path: Path) -> None:
    source = tmp_path / "input" / "wearable.csv"
    source.parent.mkdir()
    shutil.copy2(Path("data/input/wearable.csv"), source)
    db_path = tmp_path / "database" / "health.duckdb"
    ingestion = ingest_wearable_csv(source, db_path, tmp_path / "bronze")

    result = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert (result.status, result.observation_count, result.rejection_count) == (
        "completed",
        31,
        6,
    )
    mappings = _fetchall(
        db_path,
        """
        SELECT observation_type, coding_system, coding_code, unit_system, unit_code
        FROM silver_observations GROUP BY ALL ORDER BY observation_type
        """,
    )
    assert mappings == [
        (
            "heart_rate",
            "http://loinc.org",
            "8867-4",
            "http://unitsofmeasure.org",
            "/min",
        ),
        (
            "sleep_minutes",
            "http://loinc.org",
            "93832-4",
            "http://unitsofmeasure.org",
            "min",
        ),
    ]
    rule_counts = dict(
        _fetchall(
            db_path,
            "SELECT rule_code, COUNT(*) FROM quality_rejections GROUP BY rule_code",
        )
    )
    assert rule_counts == {
        "DUPLICATE_SOURCE_ROW": 1,
        "HEART_RATE_OUT_OF_RANGE": 1,
        "INVALID_TIMESTAMP": 1,
        "REQUIRED_HEART_RATE": 1,
        "REQUIRED_USER_ID": 1,
        "SLEEP_MINUTES_OUT_OF_RANGE": 1,
    }
    run = _fetchall(
        db_path,
        """
        SELECT status, observation_count, rejection_count, completed_at IS NOT NULL
        FROM transformation_runs
        """,
    )
    assert run == [("completed", 31, 6, True)]

    silver_columns = {
        row[1] for row in _fetchall(db_path, "PRAGMA table_info('silver_observations')")
    }
    rejection_columns = {
        row[1] for row in _fetchall(db_path, "PRAGMA table_info('quality_rejections')")
    }
    assert "user_id" not in silver_columns | rejection_columns
    identifiers = _fetchall(
        db_path,
        """
        SELECT observation_id, member_key FROM silver_observations
        UNION ALL
        SELECT rejection_id, COALESCE(member_key, '') FROM quality_rejections
        """,
    )
    assert all("MEMBER-" not in identifier.upper() for row in identifiers for identifier in row)
    assert SECRET.encode() not in db_path.read_bytes()


def test_partial_validity_keeps_independent_valid_metric(tmp_path: Path) -> None:
    rows = """U001,2026-07-01T08:00:00+07:00,999,420
U002,2026-07-02T08:00:00+07:00,72,-1
,2026-07-03T08:00:00+07:00,72,420
U004,invalid,72,420
"""
    db_path, ingestion = _ingest(tmp_path, rows)

    result = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert (result.observation_count, result.rejection_count) == (2, 4)
    observations = _fetchall(
        db_path,
        "SELECT source_row_number, observation_type FROM silver_observations ORDER BY 1",
    )
    assert observations == [(1, "sleep_minutes"), (2, "heart_rate")]
    assert _fetchall(
        db_path,
        "SELECT COUNT(*) FROM silver_observations WHERE source_row_number IN (3, 4)",
    ) == [(0,)]


def test_exact_source_duplicate_excludes_metadata_and_preserves_bronze(
    tmp_path: Path,
) -> None:
    duplicate = "U001,2026-07-01T08:00:00+07:00,72,420\n"
    db_path, ingestion = _ingest(tmp_path, duplicate + duplicate)
    bronze_path = Path(ingestion.bronze_path)
    before_hash = compute_file_hash(bronze_path)

    result = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert (result.observation_count, result.rejection_count) == (2, 1)
    assert _fetchall(
        db_path,
        "SELECT source_row_number, rule_code FROM quality_rejections",
    ) == [(2, "DUPLICATE_SOURCE_ROW")]
    assert compute_file_hash(bronze_path) == before_hash


def test_observation_uniqueness_retains_earliest_then_source_row(tmp_path: Path) -> None:
    rows = """U001,2026-07-01T09:00:00+07:00,80,400
U001,2026-07-01T08:00:00+07:00,70,390
U002,2026-07-01T10:00:00+07:00,60,300
U002,2026-07-01T10:00:00+07:00,61,301
"""
    db_path, ingestion = _ingest(tmp_path, rows)

    result = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert (result.observation_count, result.rejection_count) == (4, 4)
    retained = _fetchall(
        db_path,
        """
        SELECT source_row_number, observation_type
        FROM silver_observations ORDER BY source_row_number, observation_type
        """,
    )
    assert retained == [
        (2, "heart_rate"),
        (2, "sleep_minutes"),
        (3, "heart_rate"),
        (3, "sleep_minutes"),
    ]
    assert _fetchall(
        db_path,
        "SELECT DISTINCT rule_code FROM quality_rejections",
    ) == [("DUPLICATE_OBSERVATION",)]


def test_completed_rerun_skips_without_changing_deterministic_ids(
    tmp_path: Path,
) -> None:
    db_path, ingestion = _ingest(
        tmp_path, "U001,2026-07-01T08:00:00+07:00,999,420\n"
    )
    first = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    before = _fetchall(
        db_path,
        """
        SELECT observation_id FROM silver_observations
        UNION ALL SELECT rejection_id FROM quality_rejections ORDER BY 1
        """,
    )

    second = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    after = _fetchall(
        db_path,
        """
        SELECT observation_id FROM silver_observations
        UNION ALL SELECT rejection_id FROM quality_rejections ORDER BY 1
        """,
    )

    assert first.status == "completed"
    assert second.status == "skipped"
    assert (second.observation_count, second.rejection_count) == (1, 1)
    assert before == after


def test_only_completed_ingestion_batches_are_transformable(tmp_path: Path) -> None:
    db_path, ingestion = _ingest(
        tmp_path, "U001,2026-07-01T08:00:00+07:00,72,420\n"
    )
    with database_connection(db_path) as connection:
        connection.execute(
            "UPDATE ingestion_files SET status = 'started' WHERE file_hash = ?",
            [ingestion.file_hash],
        )

    assert transform_completed_bronze(SECRET, db_path) == []
    with pytest.raises(ValueError, match="Only completed Bronze"):
        transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    assert _fetchall(db_path, "SELECT COUNT(*) FROM transformation_runs") == [(0,)]


def test_failure_rolls_back_all_rows_and_failed_batch_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path, ingestion = _ingest(
        tmp_path, "U001,2026-07-01T08:00:00+07:00,72,420\n"
    )
    original_insert = transform_module._insert_rejections

    def fail_after_observations(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected rejection failure")

    monkeypatch.setattr(transform_module, "_insert_rejections", fail_after_observations)
    with pytest.raises(RuntimeError, match="injected rejection failure"):
        transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert _fetchall(db_path, "SELECT COUNT(*) FROM silver_observations") == [(0,)]
    assert _fetchall(db_path, "SELECT COUNT(*) FROM quality_rejections") == [(0,)]
    assert _fetchall(
        db_path,
        "SELECT status, observation_count, rejection_count FROM transformation_runs",
    ) == [("failed", 0, 0)]

    monkeypatch.setattr(transform_module, "_insert_rejections", original_insert)
    retry = transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    assert (retry.status, retry.observation_count, retry.rejection_count) == (
        "completed",
        2,
        0,
    )


def test_invalid_bronze_schema_fails_without_partial_rows(tmp_path: Path) -> None:
    db_path, ingestion = _ingest(
        tmp_path, "U001,2026-07-01T08:00:00+07:00,72,420\n"
    )
    bronze_path = Path(ingestion.bronze_path)
    frame = pd.read_parquet(bronze_path).drop(columns=["sleep_minutes"])
    frame.to_parquet(bronze_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    assert _fetchall(db_path, "SELECT COUNT(*) FROM silver_observations") == [(0,)]
    assert _fetchall(db_path, "SELECT COUNT(*) FROM quality_rejections") == [(0,)]
    assert _fetchall(db_path, "SELECT status FROM transformation_runs") == [
        ("failed",)
    ]


def test_cross_batch_earlier_observation_replaces_later_candidate(tmp_path: Path) -> None:
    db_path, later = _ingest(
        tmp_path,
        "U001,2026-07-01T09:00:00+07:00,80,400\n",
        "later.csv",
    )
    _, earlier = _ingest(
        tmp_path,
        "U001,2026-07-01T08:00:00+07:00,70,390\n",
        "earlier.csv",
    )
    transform_bronze_batch(later.file_hash, SECRET, db_path)

    result = transform_bronze_batch(earlier.file_hash, SECRET, db_path)

    assert result.observation_count == 2
    assert _fetchall(
        db_path,
        "SELECT DISTINCT source_file_hash FROM silver_observations",
    ) == [(earlier.file_hash,)]
    assert _fetchall(
        db_path,
        "SELECT COUNT(*) FROM quality_rejections WHERE rule_code = 'DUPLICATE_OBSERVATION'",
    ) == [(2,)]


def test_identifiers_are_hex_digests_not_raw_member_ids(tmp_path: Path) -> None:
    db_path, ingestion = _ingest(
        tmp_path,
        "PRIVATE-MEMBER,2026-07-01T08:00:00+07:00,999,420\n",
    )
    transform_bronze_batch(ingestion.file_hash, SECRET, db_path)

    identifiers = [
        value
        for row in _fetchall(
            db_path,
            """
            SELECT observation_id FROM silver_observations
            UNION ALL SELECT rejection_id FROM quality_rejections
            """,
        )
        for value in row
    ]
    assert identifiers
    for identifier in identifiers:
        prefix, digest = identifier.split("_", 1)
        assert prefix in {"obs", "rej"}
        assert len(digest) == 64
        int(digest, 16)
        assert "PRIVATE-MEMBER" not in identifier
    assert hashlib.sha256(b"PRIVATE-MEMBER").hexdigest() not in identifiers
