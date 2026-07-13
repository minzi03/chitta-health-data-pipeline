"""Immutable Bronze ingestion for wearable CSV files."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import pandas as pd

from health_platform.config import BRONZE_DIR
from health_platform.database import database_connection, initialize_database
from health_platform.models import IngestionResult
from health_platform.normalization import to_utc_naive
from health_platform.privacy import redact_exception


REQUIRED_SOURCE_COLUMNS = (
    "user_id",
    "timestamp",
    "heart_rate",
    "sleep_minutes",
)
BRONZE_METADATA_COLUMNS = (
    "_source_file",
    "_source_file_path",
    "_source_file_hash",
    "_ingestion_batch_id",
    "_ingested_at",
    "_source_row_number",
)
HASH_CHUNK_SIZE = 1024 * 1024


def compute_file_hash(file_path: Path | str) -> str:
    """Return the lowercase SHA-256 content hash of a source file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as source:
        while chunk := source.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source_file(file_path: Path | str) -> Path:
    """Resolve and validate the basic filesystem contract for a source CSV."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError("Source file does not exist.")
    if not path.is_file():
        raise ValueError("Source path is not a regular file.")
    if path.suffix.lower() != ".csv":
        raise ValueError("Source file must use the .csv extension.")
    return path


def is_file_already_ingested(
    connection: duckdb.DuckDBPyConnection,
    file_hash: str,
) -> bool:
    """Return whether a content hash has a completed ingestion record."""
    row = connection.execute(
        "SELECT status FROM ingestion_files WHERE file_hash = ?",
        [file_hash],
    ).fetchone()
    return row is not None and row[0] == "completed"


def read_raw_csv(file_path: Path) -> pd.DataFrame:
    """Read source fields as nullable strings without business transformations."""
    dataframe = pd.read_csv(
        file_path,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )
    missing_columns = [
        column for column in REQUIRED_SOURCE_COLUMNS if column not in dataframe.columns
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Source CSV is missing required columns: {missing}")
    reserved_columns = [
        column for column in BRONZE_METADATA_COLUMNS if column in dataframe.columns
    ]
    if reserved_columns:
        reserved = ", ".join(reserved_columns)
        raise ValueError(f"Source CSV uses reserved Bronze columns: {reserved}")
    return dataframe


def build_bronze_dataframe(
    raw_df: pd.DataFrame,
    source_file: Path,
    file_hash: str,
    ingestion_batch_id: str,
    ingested_at: datetime,
) -> pd.DataFrame:
    """Append traceability metadata after all unchanged source columns."""
    bronze_df = raw_df.copy()
    bronze_df["_source_file"] = source_file.name
    bronze_df["_source_file_path"] = str(source_file)
    bronze_df["_source_file_hash"] = file_hash
    bronze_df["_ingestion_batch_id"] = ingestion_batch_id
    bronze_df["_ingested_at"] = ingested_at
    bronze_df["_source_row_number"] = range(1, len(bronze_df) + 1)
    return bronze_df


def build_bronze_output_path(
    file_hash: str,
    ingestion_batch_id: str,
    ingested_at: datetime,
    bronze_root: Path | str | None = None,
) -> Path:
    """Build a collision-resistant path in an ingestion-date partition."""
    root = BRONZE_DIR if bronze_root is None else Path(bronze_root).expanduser()
    partition = root / f"ingestion_date={ingested_at.date().isoformat()}"
    partition.mkdir(parents=True, exist_ok=True)
    file_name = f"wearable_{file_hash[:12]}_{ingestion_batch_id}.parquet"
    return partition / file_name


def write_bronze_parquet(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Write Parquet through a temporary file without replacing final output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Bronze output already exists: {output_path}")

    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp-{uuid4()}")
    try:
        dataframe.to_parquet(
            temporary_path,
            engine="pyarrow",
            compression="snappy",
            index=False,
        )
        os.link(temporary_path, output_path)
    except Exception as error:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove temporary output: {cleanup_error}")
        raise

    try:
        temporary_path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        try:
            output_path.unlink(missing_ok=True)
        except OSError as rollback_error:
            cleanup_error.add_note(
                f"Could not roll back published Bronze output: {rollback_error}"
            )
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as retry_error:
            cleanup_error.add_note(
                f"Could not remove temporary output on retry: {retry_error}"
            )
        raise


def _record_started(
    connection: duckdb.DuckDBPyConnection,
    *,
    file_hash: str,
    source_file: Path,
    ingestion_batch_id: str,
    ingested_at: datetime,
    source_modified_at: datetime,
    bronze_path: Path,
) -> None:
    """Insert a new attempt or reset a failed attempt to started."""
    existing = connection.execute(
        "SELECT status FROM ingestion_files WHERE file_hash = ?",
        [file_hash],
    ).fetchone()
    values = [
        source_file.name,
        str(source_file),
        ingestion_batch_id,
        to_utc_naive(ingested_at),
        to_utc_naive(source_modified_at),
        str(bronze_path),
        file_hash,
    ]
    if existing is None:
        connection.execute(
            """
            INSERT INTO ingestion_files (
                file_name,
                file_path,
                ingestion_batch_id,
                ingested_at,
                source_modified_at,
                row_count,
                bronze_path,
                status,
                error_message,
                file_hash
            )
            VALUES (?, ?, ?, ?, ?, 0, ?, 'started', NULL, ?)
            """,
            values,
        )
        return

    connection.execute(
        """
        UPDATE ingestion_files
        SET file_name = ?,
            file_path = ?,
            ingestion_batch_id = ?,
            ingested_at = ?,
            source_modified_at = ?,
            row_count = 0,
            bronze_path = ?,
            status = 'started',
            error_message = NULL
        WHERE file_hash = ?
        """,
        values,
    )


def _record_completed(
    connection: duckdb.DuckDBPyConnection,
    file_hash: str,
    row_count: int,
) -> None:
    """Mark an ingestion record completed after its final Parquet exists."""
    connection.execute(
        """
        UPDATE ingestion_files
        SET row_count = ?, status = 'completed', error_message = NULL
        WHERE file_hash = ?
        """,
        [row_count, file_hash],
    )


def _record_failed(
    connection: duckdb.DuckDBPyConnection,
    file_hash: str,
    error: Exception,
) -> None:
    """Mark a started ingestion failed with a bounded diagnostic message."""
    message = f"{type(error).__name__}: {error}"[:1000]
    connection.execute(
        """
        UPDATE ingestion_files
        SET status = 'failed', error_message = ?
        WHERE file_hash = ?
        """,
        [message, file_hash],
    )


def _completed_result(
    connection: duckdb.DuckDBPyConnection,
    file_hash: str,
    source_file: Path,
) -> IngestionResult:
    """Build the skipped result from existing completed metadata."""
    row = connection.execute(
        """
        SELECT ingestion_batch_id, bronze_path, row_count
        FROM ingestion_files
        WHERE file_hash = ?
        """,
        [file_hash],
    ).fetchone()
    if row is None:
        raise RuntimeError(f"Completed ingestion metadata disappeared: {file_hash}")
    bronze_path = Path(row[1])
    if not bronze_path.is_file():
        raise FileNotFoundError(
            "Completed ingestion metadata references a missing Bronze artifact."
        )
    return IngestionResult(
        status="skipped",
        file_hash=file_hash,
        ingestion_batch_id=row[0],
        source_file=str(source_file),
        bronze_path=str(bronze_path),
        row_count=row[2],
        message="Identical file content was already ingested.",
    )


def ingest_wearable_csv(
    file_path: Path | str,
    db_path: Path | str | None = None,
    bronze_root: Path | str | None = None,
) -> IngestionResult:
    """Ingest one wearable CSV into immutable Bronze storage."""
    source_file = validate_source_file(file_path)
    initialize_database(db_path)
    file_hash = compute_file_hash(source_file)

    with database_connection(db_path) as connection:
        if is_file_already_ingested(connection, file_hash):
            return _completed_result(connection, file_hash, source_file)

        ingestion_batch_id = str(uuid4())
        ingested_at = datetime.now(timezone.utc)
        source_modified_at = datetime.fromtimestamp(
            source_file.stat().st_mtime,
            tz=timezone.utc,
        )
        output_path = build_bronze_output_path(
            file_hash,
            ingestion_batch_id,
            ingested_at,
            bronze_root,
        )
        _record_started(
            connection,
            file_hash=file_hash,
            source_file=source_file,
            ingestion_batch_id=ingestion_batch_id,
            ingested_at=ingested_at,
            source_modified_at=source_modified_at,
            bronze_path=output_path,
        )

        output_written = False
        raw_df: pd.DataFrame | None = None
        try:
            raw_df = read_raw_csv(source_file)
            if compute_file_hash(source_file) != file_hash:
                raise RuntimeError(
                    "Source file changed during ingestion; retry the request."
                )
            bronze_df = build_bronze_dataframe(
                raw_df,
                source_file,
                file_hash,
                ingestion_batch_id,
                ingested_at,
            )
            write_bronze_parquet(bronze_df, output_path)
            output_written = True
            _record_completed(connection, file_hash, len(bronze_df))
        except Exception as error:
            sensitive_values = (
                raw_df["user_id"].dropna().tolist()
                if raw_df is not None and "user_id" in raw_df
                else []
            )
            redact_exception(error, sensitive_values)
            if output_written:
                try:
                    output_path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    error.add_note(
                        f"Could not remove incomplete output: {cleanup_error}"
                    )
            try:
                _record_failed(connection, file_hash, error)
            except Exception as metadata_error:
                error.add_note(f"Could not record failed status: {metadata_error}")
            raise

    return IngestionResult(
        status="completed",
        file_hash=file_hash,
        ingestion_batch_id=ingestion_batch_id,
        source_file=str(source_file),
        bronze_path=str(output_path),
        row_count=len(bronze_df),
        message="Wearable CSV was written to immutable Bronze storage.",
    )
