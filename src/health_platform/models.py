"""Small data models shared by platform modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class NormalizedTimestamp:
    """Hold a UTC instant and the corresponding source-local calendar date."""

    effective_datetime_utc: datetime
    effective_date: date


@dataclass(frozen=True)
class IngestionResult:
    """Describe the outcome of one source-file ingestion request."""

    status: str
    file_hash: str
    ingestion_batch_id: str | None
    source_file: str
    bronze_path: str | None
    row_count: int
    message: str


@dataclass(frozen=True)
class TransformationResult:
    """Describe the outcome of one Bronze batch transformation."""

    status: str
    source_file_hash: str
    ingestion_batch_id: str
    observation_count: int
    rejection_count: int
    message: str


@dataclass(frozen=True)
class ConsentLoadResult:
    """Describe a normalized current-state consent load."""

    status: str
    source_file: str
    source_row_count: int
    valid_row_count: int
    inserted_count: int
    updated_count: int
    rejected_count: int
    rejection_reasons: dict[str, int]
    message: str


@dataclass(frozen=True)
class ConsentDecision:
    """Describe the authorization decision for a member and purpose."""

    allowed: bool
    normalized_member_id: str | None
    purpose: str
    reason_code: str
    reason: str


@dataclass(frozen=True)
class ObservationReadResult:
    """Return a consent decision, safe observations, and committed audit ID."""

    allowed: bool
    decision: str
    reason_code: str
    reason: str
    purpose: str
    member_key: str | None
    observation_count: int
    observations: list[dict[str, object]]
    audit_id: str
    requested_at: datetime
