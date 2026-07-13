"""Consent loading, authorization, and consent-checked Silver reads."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from health_platform.audit import write_access_audit
from health_platform.config import get_database_path, get_pseudonymization_secret
from health_platform.database import database_connection, initialize_database
from health_platform.identity import normalize_member_id, pseudonymize_member_id
from health_platform.normalization import is_missing, utc_now_naive
from health_platform.privacy import redact_exception
from health_platform.models import (
    ConsentDecision,
    ConsentLoadResult,
    ObservationReadResult,
)


CONSENT_COLUMNS = ("member_id", "purpose", "status")
SUPPORTED_PURPOSES = frozenset({"care", "research"})
SUPPORTED_STATUSES = frozenset({"active", "inactive"})
INVALID_AUDIT_VALUE = "<INVALID>"
CONSENT_ACTIVE = "CONSENT_ACTIVE"
CONSENT_NOT_FOUND = "CONSENT_NOT_FOUND"
CONSENT_INACTIVE = "CONSENT_INACTIVE"
PURPOSE_NOT_ALLOWED = "PURPOSE_NOT_ALLOWED"
INVALID_MEMBER_ID = "INVALID_MEMBER_ID"
INVALID_PURPOSE = "INVALID_PURPOSE"
SAFE_OBSERVATION_COLUMNS = (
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
)


class ConsentValidationError(ValueError):
    """Represent one safely classified row-level consent error."""

    def __init__(self, rule_code: str, message: str) -> None:
        super().__init__(message)
        self.rule_code = rule_code


@dataclass(frozen=True)
class ConsentValidationSummary:
    """Summarize consent rows without retaining rejected raw values."""

    valid_row_count: int
    rejected_count: int
    rejection_reasons: dict[str, int]


def validate_consent_source_file(file_path: Path | str) -> Path:
    """Resolve and validate a consent CSV path."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError("Consent file does not exist.")
    if not path.is_file():
        raise ValueError("Consent path is not a regular file.")
    if path.suffix.lower() != ".csv":
        raise ValueError("Consent file must use the .csv extension.")
    return path


def read_consent_csv(file_path: Path) -> pd.DataFrame:
    """Read consent source values as nullable strings in source order."""
    dataframe = pd.read_csv(
        file_path,
        dtype="string",
        keep_default_na=False,
        na_values=[""],
    )
    missing = [column for column in CONSENT_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(
            "Consent CSV is missing required columns: " + ", ".join(missing)
        )
    unexpected = [
        column for column in dataframe.columns if column not in CONSENT_COLUMNS
    ]
    if unexpected:
        raise ValueError(
            "Consent CSV contains unexpected columns: " + ", ".join(unexpected)
        )
    return dataframe.loc[:, CONSENT_COLUMNS]


def _required_text(value: object, rule_code: str, label: str) -> str:
    if is_missing(value):
        raise ConsentValidationError(rule_code, f"{label} is required.")
    normalized = str(value).strip()
    if not normalized:
        raise ConsentValidationError(rule_code, f"{label} is required.")
    return normalized


def normalize_consent_purpose(value: object) -> str:
    """Normalize and validate a stored consent purpose."""
    normalized = _required_text(value, "MISSING_PURPOSE", "Consent purpose").lower()
    if normalized not in SUPPORTED_PURPOSES:
        raise ConsentValidationError(
            "UNSUPPORTED_PURPOSE", "Consent purpose is not supported."
        )
    return normalized


def normalize_consent_status(value: object) -> str:
    """Normalize and validate a stored consent status."""
    normalized = _required_text(value, "MISSING_STATUS", "Consent status").lower()
    if normalized not in SUPPORTED_STATUSES:
        raise ConsentValidationError(
            "UNSUPPORTED_STATUS", "Consent status is not supported."
        )
    return normalized


def prepare_consent_records(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, ConsentValidationSummary]:
    """Normalize valid rows and resolve duplicate keys with later-row-wins."""
    records: dict[tuple[str, str], dict[str, str]] = {}
    reasons: Counter[str] = Counter()
    valid_row_count = 0

    for _, row in dataframe.iterrows():
        try:
            try:
                member_id = normalize_member_id(row["member_id"])
            except ValueError as error:
                raise ConsentValidationError(
                    "MISSING_MEMBER_ID", "Member ID is required."
                ) from error
            purpose = normalize_consent_purpose(row["purpose"])
            status = normalize_consent_status(row["status"])
        except ConsentValidationError as error:
            reasons[error.rule_code] += 1
            continue

        valid_row_count += 1
        records[(member_id, purpose)] = {
            "member_id": member_id,
            "purpose": purpose,
            "status": status,
        }

    prepared = pd.DataFrame(
        records.values(),
        columns=["member_id", "purpose", "status"],
    )
    summary = ConsentValidationSummary(
        valid_row_count=valid_row_count,
        rejected_count=sum(reasons.values()),
        rejection_reasons=dict(sorted(reasons.items())),
    )
    return prepared, summary


def load_consents(
    file_path: Path | str,
    db_path: Path | str | None = None,
) -> ConsentLoadResult:
    """Load normalized current-state consent using an idempotent upsert."""
    source_file = validate_consent_source_file(file_path)
    dataframe = read_consent_csv(source_file)
    prepared, summary = prepare_consent_records(dataframe)
    initialize_database(db_path)
    loaded_at = utc_now_naive()
    inserted_count = 0
    updated_count = 0

    with database_connection(db_path) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            for record in prepared.itertuples(index=False):
                existing = connection.execute(
                    """
                    SELECT status
                    FROM consents
                    WHERE member_id = ? AND purpose = ?
                    """,
                    [record.member_id, record.purpose],
                ).fetchone()
                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO consents (
                            member_id, purpose, status, source_file,
                            loaded_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        [
                            record.member_id,
                            record.purpose,
                            record.status,
                            source_file.name,
                            loaded_at,
                            loaded_at,
                        ],
                    )
                    inserted_count += 1
                elif existing[0] != record.status:
                    connection.execute(
                        """
                        UPDATE consents
                        SET status = ?, source_file = ?, updated_at = ?
                        WHERE member_id = ? AND purpose = ?
                        """,
                        [
                            record.status,
                            source_file.name,
                            loaded_at,
                            record.member_id,
                            record.purpose,
                        ],
                    )
                    updated_count += 1
        except Exception as error:
            connection.execute("ROLLBACK")
            redact_exception(error, prepared["member_id"].tolist())
            raise
        else:
            connection.execute("COMMIT")

    status = "completed_with_rejections" if summary.rejected_count else "completed"
    return ConsentLoadResult(
        status=status,
        source_file=str(source_file),
        source_row_count=len(dataframe),
        valid_row_count=summary.valid_row_count,
        inserted_count=inserted_count,
        updated_count=updated_count,
        rejected_count=summary.rejected_count,
        rejection_reasons=summary.rejection_reasons,
        message="Consent current state was loaded with normalized values.",
    )


def _safe_purpose(value: object) -> str:
    if is_missing(value):
        return INVALID_AUDIT_VALUE
    normalized = str(value).strip().lower()
    return normalized or INVALID_AUDIT_VALUE


def _evaluate_consent(
    connection: duckdb.DuckDBPyConnection,
    member_id: object,
    purpose: object,
) -> ConsentDecision:
    try:
        normalized_member_id = normalize_member_id(member_id)
    except ValueError:
        return ConsentDecision(
            allowed=False,
            normalized_member_id=None,
            purpose=_safe_purpose(purpose),
            reason_code=INVALID_MEMBER_ID,
            reason="A non-blank member ID is required.",
        )

    try:
        normalized_purpose = normalize_consent_purpose(purpose)
    except ConsentValidationError:
        return ConsentDecision(
            allowed=False,
            normalized_member_id=normalized_member_id,
            purpose=_safe_purpose(purpose),
            reason_code=INVALID_PURPOSE,
            reason="The requested purpose is invalid.",
        )

    if normalized_purpose != "care":
        return ConsentDecision(
            allowed=False,
            normalized_member_id=normalized_member_id,
            purpose=normalized_purpose,
            reason_code=PURPOSE_NOT_ALLOWED,
            reason="Only care-purpose Observation reads are allowed.",
        )

    row = connection.execute(
        """
        SELECT status
        FROM consents
        WHERE member_id = ? AND purpose = ?
        """,
        [normalized_member_id, normalized_purpose],
    ).fetchone()
    if row is None:
        return ConsentDecision(
            allowed=False,
            normalized_member_id=normalized_member_id,
            purpose=normalized_purpose,
            reason_code=CONSENT_NOT_FOUND,
            reason="No matching care consent was found.",
        )
    if row[0] != "active":
        return ConsentDecision(
            allowed=False,
            normalized_member_id=normalized_member_id,
            purpose=normalized_purpose,
            reason_code=CONSENT_INACTIVE,
            reason="Care consent is not active.",
        )
    return ConsentDecision(
        allowed=True,
        normalized_member_id=normalized_member_id,
        purpose=normalized_purpose,
        reason_code=CONSENT_ACTIVE,
        reason="Active care consent permits the read.",
    )


def _require_database_path(db_path: Path | str | None) -> Path:
    path = get_database_path() if db_path is None else Path(db_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError("Health platform database does not exist.")
    return path


def check_consent(
    member_id: object,
    purpose: object,
    db_path: Path | str | None = None,
) -> ConsentDecision:
    """Evaluate care-read consent without querying Silver or writing audit."""
    path = _require_database_path(db_path)
    with database_connection(path) as connection:
        return _evaluate_consent(connection, member_id, purpose)


def _query_safe_observations(
    connection: duckdb.DuckDBPyConnection,
    member_key: str,
) -> list[dict[str, object]]:
    columns = ", ".join(SAFE_OBSERVATION_COLUMNS)
    cursor = connection.execute(
        f"""
        SELECT {columns}
        FROM silver_observations
        WHERE member_key = ?
        ORDER BY effective_datetime_utc, observation_type, observation_id
        """,
        [member_key],
    )
    return [dict(zip(SAFE_OBSERVATION_COLUMNS, row, strict=True)) for row in cursor.fetchall()]


def read_member_observations(
    member_id: object,
    purpose: object = "care",
    db_path: Path | str | None = None,
    pseudonymization_secret: str | None = None,
) -> ObservationReadResult:
    """Authorize first, then query safe Silver fields and commit one audit."""
    requested_at = datetime.now(timezone.utc)
    path = _require_database_path(db_path)

    with database_connection(path) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            consent = _evaluate_consent(connection, member_id, purpose)
            audit_member_id = consent.normalized_member_id or INVALID_AUDIT_VALUE

            if not consent.allowed:
                audit_id = write_access_audit(
                    connection,
                    requested_member_id=audit_member_id,
                    member_key=None,
                    purpose=consent.purpose,
                    decision="denied",
                    reason=consent.reason_code,
                    observation_count=0,
                    requested_at=requested_at,
                )
                result = ObservationReadResult(
                    allowed=False,
                    decision="denied",
                    reason_code=consent.reason_code,
                    reason=consent.reason,
                    purpose=consent.purpose,
                    member_key=None,
                    observation_count=0,
                    observations=[],
                    audit_id=audit_id,
                    requested_at=requested_at,
                )
            else:
                secret = get_pseudonymization_secret(pseudonymization_secret)
                member_key = pseudonymize_member_id(
                    consent.normalized_member_id,
                    secret,
                )
                observations = _query_safe_observations(connection, member_key)
                reason_code = (
                    "CONSENT_ACTIVE" if observations else "CONSENT_ACTIVE_NO_DATA"
                )
                reason = (
                    "Active care consent permits the read."
                    if observations
                    else "Active care consent permits the read; no observations matched."
                )
                audit_id = write_access_audit(
                    connection,
                    requested_member_id=audit_member_id,
                    member_key=member_key,
                    purpose=consent.purpose,
                    decision="allowed",
                    reason=reason_code,
                    observation_count=len(observations),
                    requested_at=requested_at,
                )
                result = ObservationReadResult(
                    allowed=True,
                    decision="allowed",
                    reason_code=reason_code,
                    reason=reason,
                    purpose=consent.purpose,
                    member_key=member_key,
                    observation_count=len(observations),
                    observations=observations,
                    audit_id=audit_id,
                    requested_at=requested_at,
                )
        except Exception as error:
            connection.execute("ROLLBACK")
            sensitive_values = [member_id, pseudonymization_secret]
            if "consent" in locals():
                sensitive_values.append(consent.normalized_member_id)
            redact_exception(error, sensitive_values)
            raise
        else:
            connection.execute("COMMIT")
            return result
