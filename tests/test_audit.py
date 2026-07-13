"""Tests for consent-checked reads and append-only access auditing."""

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pytest

from health_platform.audit import write_access_audit
from health_platform.consent import check_consent, load_consents, read_member_observations
from health_platform.database import database_connection, initialize_database
from health_platform.identity import pseudonymize_member_id


SECRET = "explicit-test-pseudonymization-secret"


def _write_consent(path: Path, rows: str) -> Path:
    path.write_text("member_id,purpose,status\n" + rows, encoding="utf-8")
    return path


def _insert_observation(db_path: Path, member_id: str = "U001") -> str:
    member_key = pseudonymize_member_id(member_id, SECRET)
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO silver_observations VALUES (
                'observation-1', 'Observation', 'final', ?, 'heart_rate',
                'http://loinc.org', '8867-4', 'Heart rate',
                TIMESTAMP '2026-07-09 17:30:00', DATE '2026-07-10', 72,
                'beats/minute', 'http://unitsofmeasure.org', '/min',
                'wearable_csv', 'file-hash', 'batch-1', 1,
                TIMESTAMP '2026-07-10 00:00:00'
            )
            """,
            [member_key],
        )
    return member_key


def _audit_rows(db_path: Path) -> list[tuple[object, ...]]:
    with database_connection(db_path) as connection:
        return connection.execute(
            """
            SELECT audit_id, requested_member_id, member_key, purpose,
                   decision, reason, observation_count
            FROM access_audit
            ORDER BY requested_at, audit_id
            """
        ).fetchall()


def test_write_access_audit_validates_event_fields(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    initialize_database(db_path)
    requested_at = datetime.now(timezone.utc)

    with database_connection(db_path) as connection:
        first = write_access_audit(
            connection,
            requested_member_id="U001",
            member_key=None,
            purpose="care",
            decision="denied",
            reason="CONSENT_NOT_FOUND",
            observation_count=0,
            requested_at=requested_at,
        )
        second = write_access_audit(
            connection,
            requested_member_id="U001",
            member_key=None,
            purpose="care",
            decision="denied",
            reason="CONSENT_NOT_FOUND",
            observation_count=0,
            requested_at=requested_at,
        )
        with pytest.raises(ValueError, match="decision"):
            write_access_audit(
                connection,
                requested_member_id="U001",
                member_key=None,
                purpose="care",
                decision="unknown",
                reason="invalid",
                observation_count=0,
                requested_at=requested_at,
            )
        with pytest.raises(ValueError, match="zero observations"):
            write_access_audit(
                connection,
                requested_member_id="U001",
                member_key=None,
                purpose="care",
                decision="denied",
                reason="CONSENT_NOT_FOUND",
                observation_count=1,
                requested_at=requested_at,
            )
        with pytest.raises(ValueError, match="timezone-aware"):
            write_access_audit(
                connection,
                requested_member_id="U001",
                member_key=None,
                purpose="care",
                decision="denied",
                reason="CONSENT_NOT_FOUND",
                observation_count=0,
                requested_at=datetime(2026, 7, 13, 12, 0),
            )

    assert first != second
    assert len(_audit_rows(db_path)) == 2


def test_active_care_read_returns_safe_silver_fields_and_one_audit(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    member_key = _insert_observation(db_path)
    load_consents(
        _write_consent(tmp_path / "consent.csv", " u001 , CARE , ACTIVE \n"),
        db_path,
    )

    result = read_member_observations(" u001 ", " CARE ", db_path, SECRET)

    assert result.allowed is True
    assert result.decision == "allowed"
    assert result.observation_count == 1
    assert result.member_key == member_key
    assert len(result.observations) == 1
    observation = result.observations[0]
    assert observation["member_key"] == member_key
    assert "user_id" not in observation
    assert "source_file_hash" not in observation
    assert "ingestion_batch_id" not in observation
    audit = _audit_rows(db_path)
    assert len(audit) == 1
    assert audit[0][1:] == (
        "U001",
        member_key,
        "care",
        "allowed",
        "CONSENT_ACTIVE",
        1,
    )


@pytest.mark.parametrize(
    ("consent_rows", "requested_member", "reason_code"),
    [
        ("U001,care,inactive\n", "U001", "CONSENT_INACTIVE"),
        ("U001,research,active\n", "U001", "CONSENT_NOT_FOUND"),
        ("U002,care,active\n", "U001", "CONSENT_NOT_FOUND"),
    ],
)
def test_denied_reads_return_no_data_and_are_audited(
    tmp_path: Path,
    consent_rows: str,
    requested_member: str,
    reason_code: str,
) -> None:
    db_path = tmp_path / "test.duckdb"
    _insert_observation(db_path)
    load_consents(_write_consent(tmp_path / "consent.csv", consent_rows), db_path)

    result = read_member_observations(
        requested_member,
        "care",
        db_path,
        SECRET,
    )

    assert result.allowed is False
    assert result.observations == []
    assert result.observation_count == 0
    assert result.reason_code == reason_code
    audit = _audit_rows(db_path)
    assert len(audit) == 1
    assert audit[0][4:] == ("denied", reason_code, 0)


def test_non_care_and_invalid_member_requests_are_denied_and_audited(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.duckdb"
    initialize_database(db_path)
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,active\n"),
        db_path,
    )

    non_care = read_member_observations("U001", "research", db_path, SECRET)
    invalid_member = read_member_observations("   ", "care", db_path, SECRET)

    assert non_care.reason_code == "PURPOSE_NOT_ALLOWED"
    assert invalid_member.reason_code == "INVALID_MEMBER_ID"
    assert non_care.observations == invalid_member.observations == []
    rows = _audit_rows(db_path)
    assert len(rows) == 2
    assert {row[4] for row in rows} == {"denied"}
    assert any(row[1] == "<INVALID>" for row in rows)


def test_active_consent_with_no_observations_is_allowed(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U009,care,active\n"),
        db_path,
    )

    result = read_member_observations("U009", "care", db_path, SECRET)

    assert result.allowed is True
    assert result.reason_code == "CONSENT_ACTIVE_NO_DATA"
    assert result.observations == []
    assert result.observation_count == 0
    assert _audit_rows(db_path)[0][4:] == (
        "allowed",
        "CONSENT_ACTIVE_NO_DATA",
        0,
    )


def test_repeated_reads_create_distinct_append_only_audits(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _insert_observation(db_path)
    load_consents(
        _write_consent(
            tmp_path / "consent.csv",
            "U001,care,active\nU002,care,inactive\n",
        ),
        db_path,
    )

    allowed = [
        read_member_observations("U001", "care", db_path, SECRET) for _ in range(2)
    ]
    denied = [
        read_member_observations("U002", "care", db_path, SECRET) for _ in range(2)
    ]

    rows = _audit_rows(db_path)
    assert len(rows) == 4
    assert len({row[0] for row in rows}) == 4
    assert len({result.audit_id for result in allowed + denied}) == 4
    assert [result.allowed for result in allowed + denied] == [True, True, False, False]


def test_denial_is_decided_before_silver_query(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,inactive\n"),
        db_path,
    )
    with database_connection(db_path) as connection:
        connection.execute("DROP TABLE silver_observations")

    result = read_member_observations("U001", "care", db_path, SECRET)

    assert result.allowed is False
    assert result.reason_code == "CONSENT_INACTIVE"
    assert len(_audit_rows(db_path)) == 1


def test_audit_failure_prevents_normal_read_result(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _insert_observation(db_path)
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,active\n"),
        db_path,
    )
    with database_connection(db_path) as connection:
        connection.execute("DROP TABLE access_audit")

    with pytest.raises(duckdb.CatalogException):
        read_member_observations("U001", "care", db_path, SECRET)


def test_denied_audit_failure_prevents_normal_denial_result(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,inactive\n"),
        db_path,
    )
    with database_connection(db_path) as connection:
        connection.execute("DROP TABLE access_audit")

    with pytest.raises(duckdb.CatalogException):
        read_member_observations("U001", "care", db_path, SECRET)


def test_check_consent_does_not_create_audit_event(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,active\n"),
        db_path,
    )

    decision = check_consent("U001", "care", db_path)

    assert decision.allowed is True
    assert _audit_rows(db_path) == []


def test_access_audit_schema_contains_metadata_only(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    initialize_database(db_path)

    with database_connection(db_path) as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info('access_audit')").fetchall()
        }

    assert columns == {
        "audit_id",
        "requested_member_id",
        "member_key",
        "purpose",
        "decision",
        "reason",
        "observation_count",
        "requested_at",
    }


def test_allowed_read_requires_secret_and_rolls_back_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "test.duckdb"
    _insert_observation(db_path)
    load_consents(
        _write_consent(tmp_path / "consent.csv", "U001,care,active\n"),
        db_path,
    )
    monkeypatch.delenv("PSEUDONYMIZATION_SECRET", raising=False)

    with pytest.raises(ValueError, match="PSEUDONYMIZATION_SECRET"):
        read_member_observations("U001", "care", db_path)

    assert _audit_rows(db_path) == []
