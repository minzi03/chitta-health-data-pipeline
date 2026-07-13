"""Filesystem configuration for the local health data platform."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
BRONZE_DIR = DATA_DIR / "bronze"
DATABASE_DIR = DATA_DIR / "database"
DEFAULT_DB_PATH = DATABASE_DIR / "health_platform.duckdb"
DEFAULT_SOURCE_TIMEZONE = "Asia/Ho_Chi_Minh"


def get_database_path() -> Path:
    """Return the configured database path, relative to the project if needed."""
    configured_path = os.getenv("HEALTH_PLATFORM_DB_PATH")
    if not configured_path:
        return DEFAULT_DB_PATH

    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def get_pseudonymization_secret(explicit_secret: str | None = None) -> str:
    """Return an explicit or environment-provided HMAC secret."""
    secret = explicit_secret if explicit_secret is not None else os.getenv(
        "PSEUDONYMIZATION_SECRET"
    )
    if secret is None or not secret.strip():
        raise ValueError("PSEUDONYMIZATION_SECRET is required for member-key access.")
    return secret
