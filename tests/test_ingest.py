"""Tests for raw, immutable, and idempotent Bronze ingestion."""

from pathlib import Path

import pandas as pd
import pytest

import health_platform.ingest as ingest_module
from health_platform.database import database_connection
from health_platform.ingest import (
    compute_file_hash,
    ingest_wearable_csv,
    write_bronze_parquet,
)


SOURCE_COLUMNS = ["user_id", "timestamp", "heart_rate", "sleep_minutes"]
METADATA_COLUMNS = [
    "_source_file",
    "_source_file_path",
    "_source_file_hash",
    "_ingestion_batch_id",
    "_ingested_at",
    "_source_row_number",
]
RAW_ROWS = """user_id,timestamp,heart_rate,sleep_minutes
member-001,2026-07-01T07:30:00+07:00,72,420
member-002,invalid-timestamp,999,-10
member-003,2026-07-01T09:00:00+07:00,,480
member-001,2026-07-01T07:30:00+07:00,72,420
"""


def _write_csv(path: Path, contents: str = RAW_ROWS) -> Path:
    path.write_text(contents, encoding="utf-8")
    return path


def _count_rows(db_path: Path, table: str) -> int:
    with database_connection(db_path) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_successful_ingestion_writes_raw_bronze_parquet(tmp_path: Path) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "database" / "test.duckdb"
    bronze_root = tmp_path / "bronze"

    result = ingest_wearable_csv(source_file, db_path, bronze_root)

    assert result.status == "completed"
    assert result.row_count == 4
    output_path = Path(result.bronze_path or "")
    assert output_path.is_file()

    bronze_df = pd.read_parquet(output_path)
    assert list(bronze_df.columns) == SOURCE_COLUMNS + METADATA_COLUMNS
    assert len(bronze_df) == 4
    assert "999" in bronze_df["heart_rate"].tolist()
    assert bronze_df[SOURCE_COLUMNS].duplicated().sum() == 1
    assert bronze_df["_source_row_number"].tolist() == [1, 2, 3, 4]
    assert _count_rows(db_path, "silver_observations") == 0
    assert _count_rows(db_path, "quality_rejections") == 0
    assert _count_rows(db_path, "consents") == 0
    assert _count_rows(db_path, "access_audit") == 0


def test_same_file_content_is_skipped_without_duplicate_output(
    tmp_path: Path,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"

    first = ingest_wearable_csv(source_file, db_path, bronze_root)
    second = ingest_wearable_csv(source_file, db_path, bronze_root)

    assert first.status == "completed"
    assert second.status == "skipped"
    assert second.file_hash == first.file_hash
    assert second.ingestion_batch_id == first.ingestion_batch_id
    assert _count_rows(db_path, "ingestion_files") == 1
    assert len(list(bronze_root.rglob("*.parquet"))) == 1
    assert len(pd.read_parquet(first.bronze_path or "")) == first.row_count


def test_completed_ingestion_does_not_skip_when_bronze_artifact_is_missing(
    tmp_path: Path,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    first = ingest_wearable_csv(source_file, db_path, bronze_root)
    Path(first.bronze_path or "").unlink()

    with pytest.raises(FileNotFoundError, match="missing Bronze artifact"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        status = connection.execute(
            "SELECT status FROM ingestion_files WHERE file_hash = ?",
            [first.file_hash],
        ).fetchone()[0]
    assert status == "completed"
    assert not list(bronze_root.rglob("*.parquet"))


def test_changed_content_with_same_name_creates_new_ingestion(
    tmp_path: Path,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    first = ingest_wearable_csv(source_file, db_path, bronze_root)
    changed_rows = RAW_ROWS + "member-004,2026-07-02T10:00:00+07:00,68,450\n"
    _write_csv(source_file, changed_rows)

    second = ingest_wearable_csv(source_file, db_path, bronze_root)

    assert second.status == "completed"
    assert second.file_hash != first.file_hash
    assert _count_rows(db_path, "ingestion_files") == 2
    assert len(list(bronze_root.rglob("*.parquet"))) == 2


def test_missing_required_column_records_failure_without_final_parquet(
    tmp_path: Path,
) -> None:
    source_file = _write_csv(
        tmp_path / "wearable.csv",
        "user_id,timestamp,heart_rate\nmember-001,invalid,999\n",
    )
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    file_hash = compute_file_hash(source_file)

    with pytest.raises(ValueError, match="missing required columns"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT status, error_message FROM ingestion_files WHERE file_hash = ?",
            [file_hash],
        ).fetchone()
    assert row is not None
    assert row[0] == "failed"
    assert "sleep_minutes" in row[1]
    assert not list(bronze_root.rglob("*.parquet"))
    assert not list(bronze_root.rglob("*.tmp-*"))


def test_source_values_and_duplicate_rows_remain_raw(tmp_path: Path) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"

    result = ingest_wearable_csv(source_file, db_path, bronze_root)
    bronze_df = pd.read_parquet(result.bronze_path or "")

    assert result.status == "completed"
    assert len(bronze_df) == 4
    assert bronze_df.loc[1, "timestamp"] == "invalid-timestamp"
    assert bronze_df.loc[1, "heart_rate"] == "999"
    assert bronze_df.loc[1, "sleep_minutes"] == "-10"
    assert pd.isna(bronze_df.loc[2, "heart_rate"])
    assert bronze_df[SOURCE_COLUMNS].duplicated().sum() == 1


def test_failed_hash_can_retry_and_partial_temp_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    original_to_parquet = pd.DataFrame.to_parquet

    def fail_after_partial_write(
        dataframe: pd.DataFrame,
        path: Path,
        **_: object,
    ) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("simulated Parquet write failure")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated Parquet write failure"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        failed_row = connection.execute(
            "SELECT ingestion_batch_id, status FROM ingestion_files"
        ).fetchone()
    assert failed_row is not None
    assert failed_row[1] == "failed"
    assert not list(bronze_root.rglob("*.parquet"))
    assert not list(bronze_root.rglob("*.tmp-*"))

    monkeypatch.setattr(pd.DataFrame, "to_parquet", original_to_parquet)
    result = ingest_wearable_csv(source_file, db_path, bronze_root)

    assert result.status == "completed"
    assert result.ingestion_batch_id != failed_row[0]
    assert _count_rows(db_path, "ingestion_files") == 1
    assert len(list(bronze_root.rglob("*.parquet"))) == 1


def test_source_change_during_ingestion_fails_before_bronze_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    original_hash = compute_file_hash(source_file)
    original_read = ingest_module.read_raw_csv

    def read_then_change(path: Path) -> pd.DataFrame:
        dataframe = original_read(path)
        path.write_text(
            RAW_ROWS + "member-004,2026-07-02T10:00:00+07:00,68,450\n",
            encoding="utf-8",
        )
        return dataframe

    monkeypatch.setattr(ingest_module, "read_raw_csv", read_then_change)

    with pytest.raises(RuntimeError, match="changed during ingestion"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT file_hash, status FROM ingestion_files"
        ).fetchone()
    assert row == (original_hash, "failed")
    assert not list(bronze_root.rglob("*.parquet"))
    assert not list(bronze_root.rglob("*.tmp-*"))


def test_cleanup_failure_after_publish_rolls_back_final_bronze_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_file = _write_csv(tmp_path / "wearable.csv")
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"
    original_unlink = Path.unlink
    failed_once = False

    def fail_first_temporary_cleanup(
        path: Path,
        *args: object,
        **kwargs: object,
    ) -> None:
        nonlocal failed_once
        if ".tmp-" in path.name and not failed_once:
            failed_once = True
            raise OSError("simulated temporary cleanup failure")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_first_temporary_cleanup)

    with pytest.raises(OSError, match="simulated temporary cleanup failure"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        status = connection.execute(
            "SELECT status FROM ingestion_files"
        ).fetchone()[0]
    assert status == "failed"
    assert not list(bronze_root.rglob("*.parquet"))
    assert not list(bronze_root.rglob("*.tmp-*"))


def test_atomic_publish_never_replaces_existing_bronze_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_path = tmp_path / "existing.parquet"
    output_path.write_bytes(b"existing immutable content")
    dataframe = pd.DataFrame({"raw": ["value"]})
    monkeypatch.setattr(Path, "exists", lambda _: False)

    with pytest.raises(FileExistsError):
        write_bronze_parquet(dataframe, output_path)

    assert output_path.read_bytes() == b"existing immutable content"
    assert not list(tmp_path.glob("*.tmp-*"))


def test_reserved_metadata_column_fails_instead_of_overwriting_source(
    tmp_path: Path,
) -> None:
    source_file = _write_csv(
        tmp_path / "wearable.csv",
        (
            "user_id,timestamp,heart_rate,sleep_minutes,_source_file\n"
            "member-001,raw-timestamp,72,420,source-owned-value\n"
        ),
    )
    db_path = tmp_path / "test.duckdb"
    bronze_root = tmp_path / "bronze"

    with pytest.raises(ValueError, match="reserved Bronze columns"):
        ingest_wearable_csv(source_file, db_path, bronze_root)

    with database_connection(db_path) as connection:
        status = connection.execute(
            "SELECT status FROM ingestion_files"
        ).fetchone()[0]
    assert status == "failed"
    assert not list(bronze_root.rglob("*.parquet"))
