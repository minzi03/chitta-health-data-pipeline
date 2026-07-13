"""Tests for DuckDB schema initialization."""

from pathlib import Path

import duckdb
import pytest

from health_platform.config import get_database_path
from health_platform.database import database_connection, initialize_database


REQUIRED_TABLES = {
    "access_audit",
    "consents",
    "ingestion_files",
    "quality_rejections",
    "silver_observations",
    "transformation_runs",
}


def _table_names(db_path: Path) -> list[str]:
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
            """
        ).fetchall()
    return [row[0] for row in rows]


def test_database_initialization_creates_required_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "health_platform.duckdb"

    initialize_database(db_path)

    assert set(_table_names(db_path)) == REQUIRED_TABLES


def test_database_initialization_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "health_platform.duckdb"

    initialize_database(db_path)
    initialize_database(db_path)

    table_names = _table_names(db_path)
    assert set(table_names) == REQUIRED_TABLES
    assert len(table_names) == len(REQUIRED_TABLES)


def test_ingestion_file_hash_primary_key_rejects_duplicates(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "health_platform.duckdb"
    initialize_database(db_path)
    insert_sql = """
        INSERT INTO ingestion_files (
            file_hash,
            file_name,
            file_path,
            ingestion_batch_id,
            ingested_at,
            row_count,
            bronze_path,
            status
        )
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
    """
    values = (
        "sha256-value",
        "wearable.csv",
        "/input/wearable.csv",
        "batch-1",
        1,
        "/bronze/wearable.parquet",
        "completed",
    )

    with database_connection(db_path) as connection:
        connection.execute(insert_sql, values)
        with pytest.raises(duckdb.ConstraintException):
            connection.execute(insert_sql, values)


def test_consent_and_audit_key_constraints_match_access_design(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "health_platform.duckdb"
    initialize_database(db_path)

    with database_connection(db_path) as connection:
        constraints = connection.execute(
            """
            SELECT table_name, constraint_type, constraint_column_names
            FROM duckdb_constraints()
            WHERE table_name IN ('consents', 'access_audit')
              AND constraint_type = 'PRIMARY KEY'
            ORDER BY table_name
            """
        ).fetchall()
        audit_columns = {
            row[1]: (row[2], row[3])
            for row in connection.execute(
                "PRAGMA table_info('access_audit')"
            ).fetchall()
        }

    assert constraints == [
        ("access_audit", "PRIMARY KEY", ["audit_id"]),
        ("consents", "PRIMARY KEY", ["member_id", "purpose"]),
    ]
    assert set(audit_columns) == {
        "audit_id",
        "requested_member_id",
        "member_key",
        "purpose",
        "decision",
        "reason",
        "observation_count",
        "requested_at",
    }
    assert audit_columns["member_key"][1] is False
    assert all(
        audit_columns[column][1] is True
        for column in set(audit_columns) - {"member_key"}
    )


def test_database_path_override_has_no_filesystem_side_effect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_path = tmp_path / "not-created" / "override.duckdb"
    monkeypatch.setenv("HEALTH_PLATFORM_DB_PATH", str(configured_path))

    resolved_path = get_database_path()

    assert resolved_path == configured_path.resolve()
    assert not configured_path.parent.exists()


def test_database_connection_closes_after_context(tmp_path: Path) -> None:
    db_path = tmp_path / "health_platform.duckdb"

    with database_connection(db_path) as connection:
        assert connection.execute("SELECT 1").fetchone() == (1,)

    with pytest.raises(duckdb.ConnectionException):
        connection.execute("SELECT 1")


def test_silver_member_day_type_unique_constraint_rejects_collision(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "health_platform.duckdb"
    initialize_database(db_path)
    insert_sql = """
        INSERT INTO silver_observations (
            observation_id,
            resource_type,
            fhir_status,
            member_key,
            observation_type,
            coding_system,
            coding_code,
            coding_display,
            effective_datetime_utc,
            effective_date,
            value_numeric,
            unit,
            unit_system,
            unit_code,
            source_system,
            source_file_hash,
            ingestion_batch_id,
            source_row_number,
            created_at
        )
        VALUES (
            ?, 'Observation', 'final', 'member-key', 'heart_rate',
            'http://loinc.org', '8867-4', 'Heart rate',
            TIMESTAMP '2026-07-10 01:00:00', DATE '2026-07-10', 72,
            'beats/minute', 'http://unitsofmeasure.org', '/min',
            'wearable_csv', 'file-hash', 'batch-id', 1, CURRENT_TIMESTAMP
        )
    """

    with database_connection(db_path) as connection:
        connection.execute(insert_sql, ["observation-1"])
        with pytest.raises(duckdb.ConstraintException):
            connection.execute(insert_sql, ["observation-2"])
