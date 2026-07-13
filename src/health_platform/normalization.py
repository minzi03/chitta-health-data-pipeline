"""Shared scalar null and timestamp normalization helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.api.types import is_scalar

from health_platform.config import DEFAULT_SOURCE_TIMEZONE
from health_platform.models import NormalizedTimestamp


def to_utc_naive(value: datetime) -> datetime:
    """Convert an aware datetime to the UTC-naive DuckDB convention."""
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def utc_now_naive() -> datetime:
    """Return the current UTC instant using the DuckDB timestamp convention."""
    return to_utc_naive(datetime.now(timezone.utc))


def is_missing(value: object) -> bool:
    """Return whether a scalar is absent under the source-data contract."""
    if value is None:
        return True
    if isinstance(value, str):
        normalized = value.strip()
        return not normalized or normalized.casefold() == "nan"
    if not is_scalar(value):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_timestamp(
    value: object,
    source_timezone: str = DEFAULT_SOURCE_TIMEZONE,
) -> NormalizedTimestamp:
    """Normalize a source timestamp to UTC while retaining its local date."""
    if is_missing(value):
        raise ValueError("Timestamp is required and must be valid.")

    try:
        timestamp = pd.Timestamp(value)
        local_timezone = ZoneInfo(source_timezone)
        if timestamp.tzinfo is None:
            local_timestamp = timestamp.tz_localize(local_timezone)
        else:
            local_timestamp = timestamp
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Timestamp is required and must be valid.") from error

    utc_datetime: datetime = local_timestamp.tz_convert(timezone.utc).to_pydatetime()
    return NormalizedTimestamp(
        effective_datetime_utc=utc_datetime,
        effective_date=local_timestamp.date(),
    )
