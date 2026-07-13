"""Append-only access audit helpers."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import duckdb

from health_platform.normalization import to_utc_naive


AUDIT_DECISIONS = frozenset({"allowed", "denied"})


def generate_audit_id() -> str:
    """Return a unique identifier for one distinct access attempt."""
    return str(uuid4())


def write_access_audit(
    connection: duckdb.DuckDBPyConnection,
    *,
    requested_member_id: str,
    member_key: str | None,
    purpose: str,
    decision: str,
    reason: str,
    observation_count: int,
    requested_at: datetime,
) -> str:
    """Insert exactly one access event using the caller's transaction."""
    if decision not in AUDIT_DECISIONS:
        raise ValueError("Audit decision must be 'allowed' or 'denied'.")
    if observation_count < 0:
        raise ValueError("Audit observation count cannot be negative.")
    if decision == "denied" and observation_count != 0:
        raise ValueError("Denied audit events must have zero observations.")
    if requested_at.tzinfo is None or requested_at.utcoffset() is None:
        raise ValueError("Audit request time must be timezone-aware.")

    audit_id = generate_audit_id()
    stored_at = to_utc_naive(requested_at)
    connection.execute(
        """
        INSERT INTO access_audit (
            audit_id,
            requested_member_id,
            member_key,
            purpose,
            decision,
            reason,
            observation_count,
            requested_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            audit_id,
            requested_member_id,
            member_key,
            purpose,
            decision,
            reason,
            observation_count,
            stored_at,
        ],
    )
    return audit_id
