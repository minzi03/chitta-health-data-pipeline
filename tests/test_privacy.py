"""End-to-end regressions for the platform's documented privacy boundary."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

import health_platform.ingest as ingest_module
import health_platform.transform as transform_module
from health_platform.consent import load_consents, read_member_observations
from health_platform.database import database_connection
from health_platform.ingest import ingest_wearable_csv
from health_platform.transform import transform_bronze_batch


RAW_MEMBER_ID = "PRIVACY-MEMBER-001"
SECRET = "privacy-regression-secret"


def _write_source(tmp_path: Path) -> Path:
    source = tmp_path / "input" / "wearable.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "user_id,timestamp,heart_rate,sleep_minutes\n"
        f"{RAW_MEMBER_ID},2026-07-01T08:00:00+07:00,999,613\n",
        encoding="utf-8",
    )
    return source


def _text_values(
    connection: duckdb.DuckDBPyConnection,
    table: str,
) -> list[str]:
    columns = connection.execute(f"PRAGMA table_info('{table}')").fetchall()
    text_columns = [row[1] for row in columns if str(row[2]).upper() == "VARCHAR"]
    values: list[str] = []
    for column in text_columns:
        values.extend(
            str(row[0])
            for row in connection.execute(
                f'SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL'
            ).fetchall()
        )
    return values


def test_raw_identifier_and_secret_boundaries_end_to_end(tmp_path: Path) -> None:
    source = _write_source(tmp_path)
    db_path = tmp_path / "database" / "health.duckdb"
    ingestion = ingest_wearable_csv(source, db_path, tmp_path / "bronze")
    transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    consent_file = tmp_path / "input" / "consent.csv"
    consent_file.write_text(
        "member_id,purpose,status\n" f"{RAW_MEMBER_ID},care,active\n",
        encoding="utf-8",
    )
    load_consents(consent_file, db_path)

    result = read_member_observations(RAW_MEMBER_ID, "care", db_path, SECRET)

    assert result.allowed is True
    assert result.observation_count == 1
    assert RAW_MEMBER_ID not in repr(result.observations)
    assert RAW_MEMBER_ID not in repr(result)
    assert SECRET not in repr(result)
    assert RAW_MEMBER_ID not in Path(ingestion.bronze_path or "").name.upper()
    assert SECRET.encode() not in db_path.read_bytes()

    with database_connection(db_path) as connection:
        bronze_ids = connection.execute(
            "SELECT requested_member_id FROM access_audit"
        ).fetchall()
        consent_ids = connection.execute("SELECT member_id FROM consents").fetchall()
        assert bronze_ids == [(RAW_MEMBER_ID,)]
        assert consent_ids == [(RAW_MEMBER_ID,)]

        for table in (
            "ingestion_files",
            "silver_observations",
            "quality_rejections",
            "transformation_runs",
        ):
            assert all(
                RAW_MEMBER_ID not in value.upper()
                for value in _text_values(connection, table)
            )

        identifiers = connection.execute(
            """
            SELECT observation_id FROM silver_observations
            UNION ALL SELECT rejection_id FROM quality_rejections
            """
        ).fetchall()
        assert all(RAW_MEMBER_ID not in row[0].upper() for row in identifiers)
        audit_values = _text_values(connection, "access_audit")
        assert "999" not in audit_values
        assert "613" not in audit_values

    log_files = [path for path in Path("logs").rglob("*") if path.is_file()]
    assert all(path.name == ".gitkeep" and path.stat().st_size == 0 for path in log_files)


def test_sensitive_values_are_redacted_from_failure_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_source(tmp_path)
    db_path = tmp_path / "database" / "health.duckdb"
    bronze_root = tmp_path / "bronze"
    original_writer = ingest_module.write_bronze_parquet

    def leaking_writer(*args: object, **kwargs: object) -> None:
        raise RuntimeError(f"write failed for {RAW_MEMBER_ID}")

    monkeypatch.setattr(ingest_module, "write_bronze_parquet", leaking_writer)
    with pytest.raises(RuntimeError) as ingestion_error:
        ingest_wearable_csv(source, db_path, bronze_root)
    assert RAW_MEMBER_ID not in str(ingestion_error.value).upper()
    with database_connection(db_path) as connection:
        stored_error = connection.execute(
            "SELECT error_message FROM ingestion_files"
        ).fetchone()[0]
    assert RAW_MEMBER_ID not in stored_error.upper()

    monkeypatch.setattr(ingest_module, "write_bronze_parquet", original_writer)
    ingestion = ingest_wearable_csv(source, db_path, bronze_root)
    original_rejection_insert = transform_module._insert_rejections

    def leaking_insert(*args: object, **kwargs: object) -> None:
        raise RuntimeError(f"transform failed for {RAW_MEMBER_ID} with {SECRET}")

    monkeypatch.setattr(transform_module, "_insert_rejections", leaking_insert)
    with pytest.raises(RuntimeError) as transformation_error:
        transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    message = str(transformation_error.value)
    assert RAW_MEMBER_ID not in message.upper()
    assert SECRET not in message
    with database_connection(db_path) as connection:
        stored_error = connection.execute(
            "SELECT error_message FROM transformation_runs"
        ).fetchone()[0]
    assert RAW_MEMBER_ID not in stored_error.upper()
    assert SECRET not in stored_error

    monkeypatch.setattr(
        transform_module,
        "_insert_rejections",
        original_rejection_insert,
    )
