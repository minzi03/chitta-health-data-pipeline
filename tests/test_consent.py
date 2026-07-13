"""Tests for consent normalization, loading, and authorization."""

from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd
import pytest

import health_platform.consent as consent_module
from health_platform.consent import (
    CONSENT_ACTIVE,
    CONSENT_INACTIVE,
    CONSENT_NOT_FOUND,
    INVALID_MEMBER_ID,
    INVALID_PURPOSE,
    PURPOSE_NOT_ALLOWED,
    ConsentValidationError,
    check_consent,
    load_consents,
    normalize_consent_purpose,
    normalize_consent_status,
    prepare_consent_records,
)
from health_platform.database import database_connection, initialize_database
from health_platform.identity import normalize_member_id, pseudonymize_member_id


def _write_consent(path: Path, rows: str) -> Path:
    path.write_text("member_id,purpose,status\n" + rows, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" u001 ", "U001"), ("Member-Abc", "MEMBER-ABC")],
)
def test_member_id_normalization(value: str, expected: str) -> None:
    assert normalize_member_id(value) == expected


@pytest.mark.parametrize("value", [None, "", "   ", "nan", " NaN ", pd.NA])
def test_missing_member_id_is_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="required"):
        normalize_member_id(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" CARE ", "care"), ("Research", "research")],
)
def test_purpose_normalization(value: str, expected: str) -> None:
    assert normalize_consent_purpose(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" ACTIVE ", "active"), ("Inactive", "inactive")],
)
def test_status_normalization(value: str, expected: str) -> None:
    assert normalize_consent_status(value) == expected


def test_unsupported_purpose_and_status_are_rejected() -> None:
    with pytest.raises(ConsentValidationError) as purpose_error:
        normalize_consent_purpose("billing")
    with pytest.raises(ConsentValidationError) as status_error:
        normalize_consent_status("revoked")

    assert purpose_error.value.rule_code == "UNSUPPORTED_PURPOSE"
    assert status_error.value.rule_code == "UNSUPPORTED_STATUS"


@pytest.mark.parametrize(
    ("normalizer", "rule_code"),
    [
        (normalize_consent_purpose, "MISSING_PURPOSE"),
        (normalize_consent_status, "MISSING_STATUS"),
    ],
)
@pytest.mark.parametrize("value", [None, "", "   ", "nan", " NaN ", pd.NA])
def test_missing_purpose_and_status_are_classified_consistently(
    normalizer, rule_code: str, value: object
) -> None:
    with pytest.raises(ConsentValidationError) as raised:
        normalizer(value)
    assert raised.value.rule_code == rule_code


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            "member_id,purpose\nU001,care\n",
            "missing required columns: status",
        ),
        (
            "member_id,purpose,status,notes\nU001,care,active,ignored\n",
            "contains unexpected columns: notes",
        ),
    ],
)
def test_file_schema_failure_occurs_before_database_write(
    tmp_path: Path,
    content: str,
    message: str,
) -> None:
    source = tmp_path / "consent.csv"
    source.write_text(content, encoding="utf-8")
    db_path = tmp_path / "not-created" / "consent.duckdb"

    with pytest.raises(ValueError, match=message):
        load_consents(source, db_path)

    assert not db_path.exists()


def test_prepare_records_skips_invalid_rows_and_later_duplicate_wins() -> None:
    dataframe = pd.DataFrame(
        [
            {"member_id": "u001", "purpose": "care", "status": "inactive"},
            {"member_id": " U001 ", "purpose": " CARE ", "status": "active"},
            {"member_id": None, "purpose": "care", "status": "active"},
            {"member_id": "u002", "purpose": None, "status": "active"},
            {"member_id": "u003", "purpose": "care", "status": "unknown"},
            {"member_id": "u004", "purpose": "billing", "status": "active"},
        ]
    )

    prepared, summary = prepare_consent_records(dataframe)

    assert prepared.to_dict("records") == [
        {"member_id": "U001", "purpose": "care", "status": "active"}
    ]
    assert summary.valid_row_count == 2
    assert summary.rejected_count == 4
    assert summary.rejection_reasons == {
        "MISSING_MEMBER_ID": 1,
        "MISSING_PURPOSE": 1,
        "UNSUPPORTED_PURPOSE": 1,
        "UNSUPPORTED_STATUS": 1,
    }


def test_load_normalizes_valid_rows_and_reports_safe_rejections(
    tmp_path: Path,
) -> None:
    source = _write_consent(
        tmp_path / "consent.csv",
        (
            " u001 , CARE , ACTIVE \n"
            "U002,research,active\n"
            ",care,active\n"
            "U003,,active\n"
            "U004,care,revoked\n"
        ),
    )
    db_path = tmp_path / "test.duckdb"

    result = load_consents(source, db_path)

    assert result.status == "completed_with_rejections"
    assert result.source_row_count == 5
    assert result.valid_row_count == 2
    assert result.inserted_count == 2
    assert result.rejected_count == 3
    assert set(result.rejection_reasons) == {
        "MISSING_MEMBER_ID",
        "MISSING_PURPOSE",
        "UNSUPPORTED_STATUS",
    }
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT member_id, purpose, status FROM consents ORDER BY member_id"
        ).fetchall()
    assert rows == [("U001", "care", "active"), ("U002", "research", "active")]


def test_later_duplicate_wins_and_identical_reload_is_idempotent(
    tmp_path: Path,
) -> None:
    source = _write_consent(
        tmp_path / "consent.csv",
        "U001,care,inactive\nU001,care,active\n",
    )
    db_path = tmp_path / "test.duckdb"

    first = load_consents(source, db_path)
    with database_connection(db_path) as connection:
        before = connection.execute(
            "SELECT status, updated_at FROM consents"
        ).fetchone()
    second = load_consents(source, db_path)
    with database_connection(db_path) as connection:
        after = connection.execute(
            "SELECT status, updated_at FROM consents"
        ).fetchone()
        row_count = connection.execute("SELECT COUNT(*) FROM consents").fetchone()[0]

    assert first.valid_row_count == 2
    assert first.inserted_count == 1
    assert second.inserted_count == 0
    assert second.updated_count == 0
    assert before == after
    assert after[0] == "active"
    assert row_count == 1


def test_changed_status_updates_existing_current_state(tmp_path: Path) -> None:
    source = _write_consent(tmp_path / "consent.csv", "U001,care,inactive\n")
    db_path = tmp_path / "test.duckdb"
    load_consents(source, db_path)
    with database_connection(db_path) as connection:
        before = connection.execute(
            "SELECT loaded_at, updated_at FROM consents"
        ).fetchone()
    _write_consent(source, "U001,care,active\n")

    result = load_consents(source, db_path)

    assert result.inserted_count == 0
    assert result.updated_count == 1
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT status, loaded_at, updated_at, COUNT(*) OVER () FROM consents"
        ).fetchone()
    assert row[0] == "active"
    assert row[1] == before[0]
    assert row[2] > before[1]
    assert row[3] == 1


def test_consent_load_rolls_back_all_rows_after_mid_upsert_failure(
    tmp_path: Path,
) -> None:
    source = _write_consent(
        tmp_path / "consent.csv",
        "U001,care,active\nFAIL,care,active\n",
    )
    db_path = tmp_path / "test.duckdb"

    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute("DROP TABLE consents")
        connection.execute(
            """
            CREATE TABLE consents (
                member_id VARCHAR NOT NULL,
                purpose VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                source_file VARCHAR,
                loaded_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL,
                PRIMARY KEY (member_id, purpose),
                CHECK (member_id <> 'FAIL')
            )
            """
        )

    with pytest.raises(duckdb.ConstraintException, match="CHECK constraint"):
        load_consents(source, db_path)

    with database_connection(db_path) as connection:
        row_count = connection.execute("SELECT COUNT(*) FROM consents").fetchone()[0]
    assert row_count == 0


def test_authorization_decision_matrix(tmp_path: Path) -> None:
    source = _write_consent(
        tmp_path / "consent.csv",
        "U001,care,active\nU002,care,inactive\nU003,research,active\n",
    )
    db_path = tmp_path / "test.duckdb"
    load_consents(source, db_path)

    cases = [
        (" u001 ", " CARE ", True, CONSENT_ACTIVE, "U001", "care"),
        ("U002", "care", False, CONSENT_INACTIVE, "U002", "care"),
        ("U003", "care", False, CONSENT_NOT_FOUND, "U003", "care"),
        ("U999", "care", False, CONSENT_NOT_FOUND, "U999", "care"),
        ("U001", "research", False, PURPOSE_NOT_ALLOWED, "U001", "research"),
        (None, "care", False, INVALID_MEMBER_ID, None, "care"),
        ("U001", "billing", False, INVALID_PURPOSE, "U001", "billing"),
    ]
    for member_id, purpose, allowed, reason_code, normalized_member, normalized_purpose in cases:
        decision = check_consent(member_id, purpose, db_path)
        assert decision.allowed is allowed
        assert decision.reason_code == reason_code
        assert decision.normalized_member_id == normalized_member
        assert decision.purpose == normalized_purpose


def test_authorization_queries_only_consents_and_never_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "existing.duckdb"
    database_path.touch()
    statements: list[str] = []

    class ConsentOnlyConnection:
        def execute(self, statement: str, parameters=None):
            statements.append(" ".join(statement.split()).lower())
            return self

        def fetchone(self):
            return ("active",)

    @contextmanager
    def fake_connection(_path):
        yield ConsentOnlyConnection()

    def forbidden_audit(*args: object, **kwargs: object) -> None:
        raise AssertionError("authorization must not write audit")

    monkeypatch.setattr(consent_module, "database_connection", fake_connection)
    monkeypatch.setattr(consent_module, "write_access_audit", forbidden_audit)

    decision = check_consent(" u001 ", " CARE ", database_path)

    assert decision.allowed is True
    assert len(statements) == 1
    assert "from consents" in statements[0]
    assert "silver" not in statements[0]
    assert "audit" not in statements[0]
    assert not statements[0].startswith(("insert", "update", "delete"))


@pytest.mark.parametrize(
    ("member_id", "purpose", "reason_code"),
    [
        ("", "care", INVALID_MEMBER_ID),
        (None, "care", INVALID_MEMBER_ID),
        ("U001", "", INVALID_PURPOSE),
        ("U001", None, INVALID_PURPOSE),
        ("U001", "nan", INVALID_PURPOSE),
    ],
)
def test_normal_denials_do_not_raise(
    tmp_path: Path,
    member_id: object,
    purpose: object,
    reason_code: str,
) -> None:
    source = _write_consent(tmp_path / "consent.csv", "U001,care,active\n")
    db_path = tmp_path / "test.duckdb"
    load_consents(source, db_path)

    decision = check_consent(member_id, purpose, db_path)

    assert decision.allowed is False
    assert decision.reason_code == reason_code


def test_database_errors_are_not_converted_to_denials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "existing.duckdb"
    database_path.touch()

    @contextmanager
    def failing_connection(_path):
        raise duckdb.IOException("injected database failure")
        yield

    monkeypatch.setattr(consent_module, "database_connection", failing_connection)

    with pytest.raises(duckdb.IOException, match="injected database failure"):
        check_consent("U001", "care", database_path)


def test_hmac_is_stable_and_secret_scoped() -> None:
    first = pseudonymize_member_id(" u001 ", "test-secret-one")

    assert first == pseudonymize_member_id("U001", "test-secret-one")
    assert first != pseudonymize_member_id("U002", "test-secret-one")
    assert first != pseudonymize_member_id("U001", "test-secret-two")
