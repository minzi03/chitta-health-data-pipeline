"""Transactional Bronze-to-Silver observation transformation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from health_platform.database import database_connection, initialize_database
from health_platform.identity import pseudonymize_member_id
from health_platform.ingest import BRONZE_METADATA_COLUMNS, REQUIRED_SOURCE_COLUMNS
from health_platform.models import TransformationResult
from health_platform.normalization import is_missing, utc_now_naive
from health_platform.privacy import redact_exception
from health_platform.quality import (
    DUPLICATE_OBSERVATION,
    DUPLICATE_SOURCE_ROW,
    QualityValidationError,
    normalize_heart_rate,
    normalize_observation_timestamp,
    normalize_sleep_minutes,
    normalize_user_id,
)


FHIR_MAPPING = {
    "heart_rate": {
        "coding_system": "http://loinc.org",
        "coding_code": "8867-4",
        "coding_display": "Heart rate",
        "unit": "beats/minute",
        "unit_system": "http://unitsofmeasure.org",
        "unit_code": "/min",
    },
    "sleep_minutes": {
        "coding_system": "http://loinc.org",
        "coding_code": "93832-4",
        "coding_display": "Sleep duration",
        "unit": "minutes",
        "unit_system": "http://unitsofmeasure.org",
        "unit_code": "min",
    },
}


def _stable_id(prefix: str, *parts: object) -> str:
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest}"


def _safe_raw_metric(value: object) -> str | None:
    return None if is_missing(value) else str(value)


def _make_rejection(
    *,
    source_file_hash: str,
    ingestion_batch_id: str,
    source_row_number: int,
    member_key: str | None,
    observation_type: str | None,
    raw_value: str | None,
    rule_code: str,
    reason: str,
    rejected_at: datetime,
) -> dict[str, object]:
    return {
        "rejection_id": _stable_id(
            "rej",
            source_file_hash,
            source_row_number,
            observation_type,
            rule_code,
        ),
        "ingestion_batch_id": ingestion_batch_id,
        "source_file_hash": source_file_hash,
        "source_row_number": source_row_number,
        "member_key": member_key,
        "observation_type": observation_type,
        "raw_value": raw_value,
        "rule_code": rule_code,
        "reason": reason,
        "rejected_at": rejected_at,
    }


def _validate_bronze_frame(
    dataframe: pd.DataFrame,
    source_file_hash: str,
    ingestion_batch_id: str,
) -> pd.DataFrame:
    required = set(REQUIRED_SOURCE_COLUMNS) | set(BRONZE_METADATA_COLUMNS)
    missing = sorted(required - set(dataframe.columns))
    if missing:
        raise ValueError(f"Bronze Parquet is missing required columns: {', '.join(missing)}")

    if dataframe["_source_file_hash"].isna().any() or not dataframe[
        "_source_file_hash"
    ].astype(str).eq(source_file_hash).all():
        raise ValueError("Bronze source hash metadata is inconsistent.")
    if dataframe["_ingestion_batch_id"].isna().any() or not dataframe[
        "_ingestion_batch_id"
    ].astype(str).eq(ingestion_batch_id).all():
        raise ValueError("Bronze ingestion batch metadata is inconsistent.")

    try:
        row_numbers = pd.to_numeric(dataframe["_source_row_number"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("Bronze source row numbers must be integers.") from error
    if (
        row_numbers.isna().any()
        or (row_numbers % 1 != 0).any()
        or (row_numbers < 1).any()
        or row_numbers.duplicated().any()
    ):
        raise ValueError("Bronze source row numbers must be unique positive integers.")

    validated = dataframe.copy()
    validated["_source_row_number"] = row_numbers.astype("int64")
    return validated.sort_values("_source_row_number", kind="stable").reset_index(
        drop=True
    )


def _source_duplicate_key(row: pd.Series, columns: list[str]) -> tuple[object, ...]:
    return tuple(
        (0, "") if is_missing(row[column]) else (1, str(row[column]))
        for column in columns
    )


def _prepare_rows(
    dataframe: pd.DataFrame,
    *,
    source_file_hash: str,
    ingestion_batch_id: str,
    secret: str,
    event_time: datetime,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    source_columns = [
        column for column in dataframe.columns if column not in BRONZE_METADATA_COLUMNS
    ]
    seen_source_rows: set[tuple[object, ...]] = set()
    candidates: list[dict[str, object]] = []
    rejections: list[dict[str, object]] = []

    for _, row in dataframe.iterrows():
        row_number = int(row["_source_row_number"])
        source_key = _source_duplicate_key(row, source_columns)
        if source_key in seen_source_rows:
            rejections.append(
                _make_rejection(
                    source_file_hash=source_file_hash,
                    ingestion_batch_id=ingestion_batch_id,
                    source_row_number=row_number,
                    member_key=None,
                    observation_type=None,
                    raw_value=None,
                    rule_code=DUPLICATE_SOURCE_ROW,
                    reason="Source row is duplicated within the ingestion batch.",
                    rejected_at=event_time,
                )
            )
            continue
        seen_source_rows.add(source_key)

        try:
            normalized_user_id = normalize_user_id(row["user_id"])
        except QualityValidationError as error:
            rejections.append(
                _make_rejection(
                    source_file_hash=source_file_hash,
                    ingestion_batch_id=ingestion_batch_id,
                    source_row_number=row_number,
                    member_key=None,
                    observation_type=None,
                    raw_value=None,
                    rule_code=error.rule_code,
                    reason=str(error),
                    rejected_at=event_time,
                )
            )
            continue

        member_key = pseudonymize_member_id(normalized_user_id, secret)
        try:
            normalized_timestamp = normalize_observation_timestamp(row["timestamp"])
        except QualityValidationError as error:
            rejections.append(
                _make_rejection(
                    source_file_hash=source_file_hash,
                    ingestion_batch_id=ingestion_batch_id,
                    source_row_number=row_number,
                    member_key=member_key,
                    observation_type=None,
                    raw_value=None,
                    rule_code=error.rule_code,
                    reason=str(error),
                    rejected_at=event_time,
                )
            )
            continue

        metric_specs = (
            ("heart_rate", normalize_heart_rate),
            ("sleep_minutes", normalize_sleep_minutes),
        )
        for observation_type, normalizer in metric_specs:
            raw_metric = row[observation_type]
            try:
                value_numeric = normalizer(raw_metric)
            except QualityValidationError as error:
                rejections.append(
                    _make_rejection(
                        source_file_hash=source_file_hash,
                        ingestion_batch_id=ingestion_batch_id,
                        source_row_number=row_number,
                        member_key=member_key,
                        observation_type=observation_type,
                        raw_value=_safe_raw_metric(raw_metric),
                        rule_code=error.rule_code,
                        reason=str(error),
                        rejected_at=event_time,
                    )
                )
                continue

            mapping = FHIR_MAPPING[observation_type]
            candidates.append(
                {
                    "observation_id": _stable_id(
                        "obs", source_file_hash, row_number, observation_type
                    ),
                    "resource_type": "Observation",
                    "fhir_status": "final",
                    "member_key": member_key,
                    "observation_type": observation_type,
                    **mapping,
                    "effective_datetime_utc": normalized_timestamp.effective_datetime_utc.replace(
                        tzinfo=None
                    ),
                    "effective_date": normalized_timestamp.effective_date,
                    "value_numeric": value_numeric,
                    "source_system": "wearable_csv",
                    "source_file_hash": source_file_hash,
                    "ingestion_batch_id": ingestion_batch_id,
                    "source_row_number": row_number,
                    "created_at": event_time,
                    "raw_value": _safe_raw_metric(raw_metric),
                }
            )

    return _deduplicate_candidates(candidates, rejections, event_time)


def _deduplicate_candidates(
    candidates: list[dict[str, object]],
    rejections: list[dict[str, object]],
    event_time: datetime,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    candidates.sort(
        key=lambda row: (
            row["member_key"],
            row["effective_date"],
            row["observation_type"],
            row["effective_datetime_utc"],
            row["source_row_number"],
            row["source_file_hash"],
        )
    )
    winners: list[dict[str, object]] = []
    seen_keys: set[tuple[object, object, object]] = set()
    for candidate in candidates:
        logical_key = (
            candidate["member_key"],
            candidate["effective_date"],
            candidate["observation_type"],
        )
        if logical_key not in seen_keys:
            seen_keys.add(logical_key)
            winners.append(candidate)
            continue
        rejections.append(
            _duplicate_observation_rejection(candidate, event_time)
        )
    return winners, rejections


def _duplicate_observation_rejection(
    candidate: dict[str, object], event_time: datetime
) -> dict[str, object]:
    return _make_rejection(
        source_file_hash=str(candidate["source_file_hash"]),
        ingestion_batch_id=str(candidate["ingestion_batch_id"]),
        source_row_number=int(candidate["source_row_number"]),
        member_key=str(candidate["member_key"]),
        observation_type=str(candidate["observation_type"]),
        raw_value=candidate.get("raw_value"),
        rule_code=DUPLICATE_OBSERVATION,
        reason="Observation duplicates an earlier member/day/type observation.",
        rejected_at=event_time,
    )


OBSERVATION_COLUMNS = (
    "observation_id",
    "resource_type",
    "fhir_status",
    "member_key",
    "observation_type",
    "coding_system",
    "coding_code",
    "coding_display",
    "effective_datetime_utc",
    "effective_date",
    "value_numeric",
    "unit",
    "unit_system",
    "unit_code",
    "source_system",
    "source_file_hash",
    "ingestion_batch_id",
    "source_row_number",
    "created_at",
)

REJECTION_COLUMNS = (
    "rejection_id",
    "ingestion_batch_id",
    "source_file_hash",
    "source_row_number",
    "member_key",
    "observation_type",
    "raw_value",
    "rule_code",
    "reason",
    "rejected_at",
)


def _insert_observations(
    connection: duckdb.DuckDBPyConnection,
    observations: list[dict[str, object]],
    rejections: list[dict[str, object]],
    event_time: datetime,
) -> int:
    inserted = 0
    placeholders = ", ".join("?" for _ in OBSERVATION_COLUMNS)
    for candidate in observations:
        existing = connection.execute(
            """
            SELECT observation_id, member_key, observation_type,
                   effective_datetime_utc, effective_date, value_numeric,
                   source_file_hash, ingestion_batch_id, source_row_number
            FROM silver_observations
            WHERE member_key = ? AND effective_date = ? AND observation_type = ?
            """,
            [
                candidate["member_key"],
                candidate["effective_date"],
                candidate["observation_type"],
            ],
        ).fetchone()
        if existing is not None:
            candidate_order = (
                candidate["effective_datetime_utc"],
                candidate["source_row_number"],
                candidate["source_file_hash"],
            )
            existing_order = (existing[3], existing[8], existing[6])
            if existing_order <= candidate_order:
                rejections.append(
                    _duplicate_observation_rejection(candidate, event_time)
                )
                continue

            displaced = {
                "member_key": existing[1],
                "observation_type": existing[2],
                "effective_datetime_utc": existing[3],
                "effective_date": existing[4],
                "value_numeric": existing[5],
                "raw_value": str(existing[5]),
                "source_file_hash": existing[6],
                "ingestion_batch_id": existing[7],
                "source_row_number": existing[8],
            }
            rejections.append(_duplicate_observation_rejection(displaced, event_time))
            connection.execute(
                "DELETE FROM silver_observations WHERE observation_id = ?", [existing[0]]
            )

        connection.execute(
            f"INSERT INTO silver_observations ({', '.join(OBSERVATION_COLUMNS)}) "
            f"VALUES ({placeholders})",
            [candidate[column] for column in OBSERVATION_COLUMNS],
        )
        inserted += 1
    return inserted


def _insert_rejections(
    connection: duckdb.DuckDBPyConnection,
    rejections: list[dict[str, object]],
) -> None:
    if not rejections:
        return
    placeholders = ", ".join("?" for _ in REJECTION_COLUMNS)
    connection.executemany(
        f"INSERT INTO quality_rejections ({', '.join(REJECTION_COLUMNS)}) "
        f"VALUES ({placeholders})",
        [[rejection[column] for column in REJECTION_COLUMNS] for rejection in rejections],
    )


def _completed_result(
    source_file_hash: str,
    ingestion_batch_id: str,
    row: tuple[object, ...],
) -> TransformationResult:
    return TransformationResult(
        status="skipped",
        source_file_hash=source_file_hash,
        ingestion_batch_id=ingestion_batch_id,
        observation_count=int(row[1]),
        rejection_count=int(row[2]),
        message="Completed Bronze batch was already transformed.",
    )


def transform_bronze_batch(
    source_file_hash: str,
    secret: str,
    db_path: Path | str | None = None,
) -> TransformationResult:
    """Transform one completed Bronze batch atomically into Silver and rejections."""
    if secret is None or not secret.strip():
        raise ValueError("A non-empty pseudonymization secret is required.")
    initialize_database(db_path)
    event_time = utc_now_naive()
    run_id = _stable_id("run", source_file_hash)

    with database_connection(db_path) as connection:
        ingestion = connection.execute(
            """
            SELECT ingestion_batch_id, bronze_path, status
            FROM ingestion_files WHERE file_hash = ?
            """,
            [source_file_hash],
        ).fetchone()
        if ingestion is None:
            raise ValueError("Bronze ingestion metadata was not found.")
        ingestion_batch_id, bronze_path, ingestion_status = ingestion
        if ingestion_status != "completed":
            raise ValueError("Only completed Bronze batches can be transformed.")

        existing_run = connection.execute(
            """
            SELECT status, observation_count, rejection_count
            FROM transformation_runs WHERE source_file_hash = ?
            """,
            [source_file_hash],
        ).fetchone()
        if existing_run is not None and existing_run[0] == "completed":
            return _completed_result(
                source_file_hash, str(ingestion_batch_id), existing_run
            )

        connection.execute(
            """
            INSERT INTO transformation_runs (
                transformation_run_id, source_file_hash, ingestion_batch_id,
                started_at, completed_at, observation_count, rejection_count,
                status, error_message
            ) VALUES (?, ?, ?, ?, NULL, 0, 0, 'started', NULL)
            ON CONFLICT (source_file_hash) DO UPDATE SET
                ingestion_batch_id = excluded.ingestion_batch_id,
                started_at = excluded.started_at,
                completed_at = NULL,
                observation_count = 0,
                rejection_count = 0,
                status = 'started',
                error_message = NULL
            """,
            [run_id, source_file_hash, ingestion_batch_id, event_time],
        )

        transaction_started = False
        dataframe: pd.DataFrame | None = None
        try:
            path = Path(str(bronze_path))
            if not path.is_file():
                raise FileNotFoundError("Completed Bronze artifact is missing.")
            dataframe = _validate_bronze_frame(
                pd.read_parquet(path), source_file_hash, str(ingestion_batch_id)
            )
            observations, rejections = _prepare_rows(
                dataframe,
                source_file_hash=source_file_hash,
                ingestion_batch_id=str(ingestion_batch_id),
                secret=secret,
                event_time=event_time,
            )

            connection.execute("BEGIN TRANSACTION")
            transaction_started = True
            observation_count = _insert_observations(
                connection, observations, rejections, event_time
            )
            _insert_rejections(connection, rejections)
            connection.execute(
                """
                UPDATE transformation_runs
                SET completed_at = ?, observation_count = ?, rejection_count = ?,
                    status = 'completed', error_message = NULL
                WHERE source_file_hash = ?
                """,
                [event_time, observation_count, len(rejections), source_file_hash],
            )
            connection.execute("COMMIT")
            transaction_started = False
        except Exception as error:
            sensitive_values: list[object] = [secret]
            if dataframe is not None and "user_id" in dataframe:
                sensitive_values.extend(dataframe["user_id"].dropna().tolist())
            redact_exception(error, sensitive_values)
            if transaction_started:
                connection.execute("ROLLBACK")
            connection.execute(
                """
                UPDATE transformation_runs
                SET completed_at = NULL, observation_count = 0, rejection_count = 0,
                    status = 'failed', error_message = ?
                WHERE source_file_hash = ?
                """,
                [f"{type(error).__name__}: {error}"[:1000], source_file_hash],
            )
            raise

    return TransformationResult(
        status="completed",
        source_file_hash=source_file_hash,
        ingestion_batch_id=str(ingestion_batch_id),
        observation_count=observation_count,
        rejection_count=len(rejections),
        message="Completed Bronze batch was transformed into Silver.",
    )


def transform_completed_bronze(
    secret: str,
    db_path: Path | str | None = None,
) -> list[TransformationResult]:
    """Transform every completed Bronze batch without a completed run."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        hashes = [
            row[0]
            for row in connection.execute(
                """
                SELECT ingestion.file_hash
                FROM ingestion_files AS ingestion
                LEFT JOIN transformation_runs AS run
                  ON run.source_file_hash = ingestion.file_hash
                WHERE ingestion.status = 'completed'
                  AND (run.status IS NULL OR run.status <> 'completed')
                ORDER BY ingestion.ingested_at, ingestion.file_hash
                """
            ).fetchall()
        ]
    return [transform_bronze_batch(file_hash, secret, db_path) for file_hash in hashes]
