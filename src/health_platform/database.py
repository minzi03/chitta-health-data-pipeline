"""DuckDB connection and schema initialization helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from health_platform.config import (
    get_database_path,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ingestion_files (
    file_hash VARCHAR PRIMARY KEY,
    file_name VARCHAR NOT NULL,
    file_path VARCHAR NOT NULL,
    ingestion_batch_id VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    source_modified_at TIMESTAMP,
    row_count INTEGER NOT NULL,
    bronze_path VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    error_message VARCHAR
);

CREATE TABLE IF NOT EXISTS consents (
    member_id VARCHAR NOT NULL,
    purpose VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    source_file VARCHAR,
    loaded_at TIMESTAMP NOT NULL,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (member_id, purpose)
);

CREATE TABLE IF NOT EXISTS silver_observations (
    observation_id VARCHAR PRIMARY KEY,
    resource_type VARCHAR NOT NULL,
    fhir_status VARCHAR NOT NULL,
    member_key VARCHAR NOT NULL,
    observation_type VARCHAR NOT NULL,
    coding_system VARCHAR NOT NULL,
    coding_code VARCHAR NOT NULL,
    coding_display VARCHAR NOT NULL,
    effective_datetime_utc TIMESTAMP NOT NULL,
    effective_date DATE NOT NULL,
    value_numeric DOUBLE NOT NULL,
    unit VARCHAR NOT NULL,
    unit_system VARCHAR NOT NULL,
    unit_code VARCHAR NOT NULL,
    source_system VARCHAR NOT NULL,
    source_file_hash VARCHAR NOT NULL,
    ingestion_batch_id VARCHAR NOT NULL,
    source_row_number INTEGER NOT NULL,
    created_at TIMESTAMP NOT NULL,
    UNIQUE (member_key, effective_date, observation_type)
);

CREATE TABLE IF NOT EXISTS quality_rejections (
    rejection_id VARCHAR PRIMARY KEY,
    ingestion_batch_id VARCHAR NOT NULL,
    source_file_hash VARCHAR NOT NULL,
    source_row_number INTEGER NOT NULL,
    member_key VARCHAR,
    observation_type VARCHAR,
    raw_value VARCHAR,
    rule_code VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    rejected_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS transformation_runs (
    transformation_run_id VARCHAR PRIMARY KEY,
    source_file_hash VARCHAR NOT NULL UNIQUE,
    ingestion_batch_id VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    completed_at TIMESTAMP,
    observation_count INTEGER NOT NULL,
    rejection_count INTEGER NOT NULL,
    status VARCHAR NOT NULL,
    error_message VARCHAR
);

CREATE TABLE IF NOT EXISTS access_audit (
    audit_id VARCHAR PRIMARY KEY,
    requested_member_id VARCHAR NOT NULL,
    member_key VARCHAR,
    purpose VARCHAR NOT NULL,
    decision VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    observation_count INTEGER NOT NULL,
    requested_at TIMESTAMP NOT NULL
);
"""


def get_connection(db_path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Open a new DuckDB connection, creating its parent directory first."""
    path = get_database_path() if db_path is None else Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


@contextmanager
def database_connection(
    db_path: Path | str | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a DuckDB connection and close it reliably afterward."""
    connection = get_connection(db_path)
    try:
        yield connection
    finally:
        connection.close()


def initialize_database(db_path: Path | str | None = None) -> None:
    """Create all platform tables atomically when they do not exist."""
    with database_connection(db_path) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(SCHEMA_SQL)
        except Exception:
            connection.execute("ROLLBACK")
            raise
        else:
            connection.execute("COMMIT")
