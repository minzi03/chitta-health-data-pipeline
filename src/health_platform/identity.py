"""Shared member identity normalization and pseudonymization."""

from __future__ import annotations

import hashlib
import hmac

from health_platform.normalization import is_missing


def normalize_member_id(member_id: object) -> str:
    """Normalize a non-missing member identifier for matching and HMAC input."""
    if is_missing(member_id):
        raise ValueError("Member ID is required.")
    normalized = str(member_id).strip().upper()
    if not normalized:
        raise ValueError("Member ID is required.")
    return normalized


def pseudonymize_member_id(member_id: object, secret: str) -> str:
    """Return a stable HMAC-SHA256 member key for a normalized identifier."""
    if secret is None or not secret.strip():
        raise ValueError("A non-empty pseudonymization secret is required.")
    normalized = normalize_member_id(member_id)
    return hmac.new(
        secret.encode("utf-8"),
        normalized.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
