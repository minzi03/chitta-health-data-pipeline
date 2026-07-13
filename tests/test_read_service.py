"""Focused integration tests for consent-checked observation reads."""

from __future__ import annotations

from datetime import timezone
from pathlib import Path

import pytest

import health_platform.consent as consent_module
from health_platform.consent import load_consents, read_member_observations
from health_platform.database import database_connection
from health_platform.identity import pseudonymize_member_id
from health_platform.ingest import ingest_wearable_csv
from health_platform.transform import transform_bronze_batch


SECRET = "read-service-test-secret"
SAFE_FIELDS = {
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
}


def _write_csv(path: Path, header: str, rows: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + rows, encoding="utf-8")
    return path


def _build_platform(tmp_path: Path) -> Path:
    db_path = tmp_path / "database" / "health.duckdb"
    wearable = _write_csv(
        tmp_path / "input" / "wearable.csv",
        "user_id,timestamp,heart_rate,sleep_minutes\n",
        (
            "U001,2026-07-02T08:00:00+07:00,74,410\n"
            " u001 ,2026-07-01T08:00:00+07:00,72,420\n"
            "U999,2026-07-01T09:00:00+07:00,80,400\n"
        ),
    )
    ingestion = ingest_wearable_csv(wearable, db_path, tmp_path / "bronze")
    transform_bronze_batch(ingestion.file_hash, SECRET, db_path)
    consent = _write_csv(
        tmp_path / "input" / "consent.csv",
        "member_id,purpose,status\n",
        (
            "U001,care,active\n"
            "U002,care,inactive\n"
            "U003,research,active\n"
            "U004,care,active\n"
        ),
    )
    load_consents(consent, db_path)
    return db_path


def _pipeline_counts(db_path: Path) -> tuple[int, int, int]:
    with database_connection(db_path) as connection:
        return (
            connection.execute("SELECT COUNT(*) FROM silver_observations").fetchone()[0],
            connection.execute("SELECT COUNT(*) FROM quality_rejections").fetchone()[0],
            connection.execute("SELECT COUNT(*) FROM transformation_runs").fetchone()[0],
        )


def test_allowed_read_uses_transform_member_key_safe_projection_and_order(
    tmp_path: Path,
) -> None:
    db_path = _build_platform(tmp_path)
    before = _pipeline_counts(db_path)

    result = read_member_observations(" u001 ", " CARE ", db_path, SECRET)

    expected_key = pseudonymize_member_id("U001", SECRET)
    assert result.allowed is True
    assert result.decision == "allowed"
    assert result.member_key == expected_key
    assert result.observation_count == len(result.observations) == 4
    assert result.requested_at.tzinfo == timezone.utc
    assert all(set(observation) == SAFE_FIELDS for observation in result.observations)
    assert all("member_id" not in observation for observation in result.observations)
    assert all(
        field not in observation
        for observation in result.observations
        for field in (
            "source_file_hash",
            "ingestion_batch_id",
            "source_row_number",
            "created_at",
        )
    )
    ordering = [
        (
            observation["effective_datetime_utc"],
            observation["observation_type"],
            observation["observation_id"],
        )
        for observation in result.observations
    ]
    assert ordering == sorted(ordering)
    with database_connection(db_path) as connection:
        stored_keys = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT member_key FROM silver_observations"
            ).fetchall()
        }
    assert expected_key in stored_keys
    assert _pipeline_counts(db_path) == before


def test_active_consent_without_observations_is_allowed(tmp_path: Path) -> None:
    db_path = _build_platform(tmp_path)

    result = read_member_observations("U004", "care", db_path, SECRET)

    assert result.allowed is True
    assert result.decision == "allowed"
    assert result.reason_code == "CONSENT_ACTIVE_NO_DATA"
    assert result.observations == []
    assert result.observation_count == 0


@pytest.mark.parametrize(
    ("member_id", "purpose", "reason_code"),
    [
        ("U002", "care", "CONSENT_INACTIVE"),
        ("U003", "care", "CONSENT_NOT_FOUND"),
        ("U888", "care", "CONSENT_NOT_FOUND"),
        ("U001", "research", "PURPOSE_NOT_ALLOWED"),
        ("   ", "care", "INVALID_MEMBER_ID"),
    ],
)
def test_denied_reads_never_query_silver_or_expose_member_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    member_id: object,
    purpose: object,
    reason_code: str,
) -> None:
    db_path = _build_platform(tmp_path)
    before = _pipeline_counts(db_path)

    def forbidden_silver_query(*args: object, **kwargs: object) -> None:
        raise AssertionError("denied request queried Silver")

    monkeypatch.setattr(
        consent_module,
        "_query_safe_observations",
        forbidden_silver_query,
    )

    result = read_member_observations(member_id, purpose, db_path, SECRET)

    assert result.allowed is False
    assert result.decision == "denied"
    assert result.reason_code == reason_code
    assert result.member_key is None
    assert result.observations == []
    assert result.observation_count == 0
    assert _pipeline_counts(db_path) == before
