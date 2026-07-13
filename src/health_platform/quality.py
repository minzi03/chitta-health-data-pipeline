"""Pure validation and normalization functions for observation source values."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from health_platform.identity import normalize_member_id
from health_platform.models import NormalizedTimestamp
from health_platform.normalization import is_missing, normalize_timestamp


REQUIRED_USER_ID = "REQUIRED_USER_ID"
INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
REQUIRED_HEART_RATE = "REQUIRED_HEART_RATE"
HEART_RATE_OUT_OF_RANGE = "HEART_RATE_OUT_OF_RANGE"
REQUIRED_SLEEP_MINUTES = "REQUIRED_SLEEP_MINUTES"
SLEEP_MINUTES_OUT_OF_RANGE = "SLEEP_MINUTES_OUT_OF_RANGE"
INVALID_NUMERIC_VALUE = "INVALID_NUMERIC_VALUE"
DUPLICATE_SOURCE_ROW = "DUPLICATE_SOURCE_ROW"
DUPLICATE_OBSERVATION = "DUPLICATE_OBSERVATION"

RULE_CODES = frozenset(
    {
        REQUIRED_USER_ID,
        INVALID_TIMESTAMP,
        REQUIRED_HEART_RATE,
        HEART_RATE_OUT_OF_RANGE,
        REQUIRED_SLEEP_MINUTES,
        SLEEP_MINUTES_OUT_OF_RANGE,
        INVALID_NUMERIC_VALUE,
        DUPLICATE_SOURCE_ROW,
        DUPLICATE_OBSERVATION,
    }
)


class QualityValidationError(ValueError):
    """Represent one quality rejection without retaining its raw value."""

    def __init__(self, rule_code: str, message: str) -> None:
        if rule_code not in RULE_CODES:
            raise ValueError(f"Unknown quality rule code: {rule_code}")
        self.rule_code = rule_code
        super().__init__(message)


def normalize_user_id(value: object) -> str:
    """Normalize a required source user ID or raise its quality rule."""
    try:
        return normalize_member_id(value)
    except ValueError as error:
        raise QualityValidationError(REQUIRED_USER_ID, "User ID is required.") from error


def normalize_observation_timestamp(value: object) -> NormalizedTimestamp:
    """Normalize an observation timestamp or raise its quality rule."""
    try:
        return normalize_timestamp(value)
    except ValueError as error:
        raise QualityValidationError(
            INVALID_TIMESTAMP,
            "Observation timestamp is invalid.",
        ) from error


def _normalize_bounded_numeric(
    value: object,
    *,
    required_rule: str,
    range_rule: str,
    minimum: Decimal,
    maximum: Decimal,
    field_name: str,
) -> float:
    if is_missing(value):
        raise QualityValidationError(required_rule, f"{field_name} is required.")

    try:
        numeric = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise QualityValidationError(
            INVALID_NUMERIC_VALUE,
            f"{field_name} must be numeric.",
        ) from None

    if not numeric.is_finite():
        raise QualityValidationError(
            INVALID_NUMERIC_VALUE,
            f"{field_name} must be numeric.",
        )
    if numeric < minimum or numeric > maximum:
        raise QualityValidationError(
            range_rule,
            f"{field_name} is outside the supported range.",
        )
    return float(numeric)


def normalize_heart_rate(value: object) -> float:
    """Normalize a required heart rate in the inclusive range 30 to 220."""
    return _normalize_bounded_numeric(
        value,
        required_rule=REQUIRED_HEART_RATE,
        range_rule=HEART_RATE_OUT_OF_RANGE,
        minimum=Decimal("30"),
        maximum=Decimal("220"),
        field_name="Heart rate",
    )


def normalize_sleep_minutes(value: object) -> float:
    """Normalize required sleep minutes in the inclusive range 0 to 1440."""
    return _normalize_bounded_numeric(
        value,
        required_rule=REQUIRED_SLEEP_MINUTES,
        range_rule=SLEEP_MINUTES_OUT_OF_RANGE,
        minimum=Decimal("0"),
        maximum=Decimal("1440"),
        field_name="Sleep minutes",
    )
