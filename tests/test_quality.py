from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable
from datetime import date, datetime, timezone

import pandas as pd
import pytest

from health_platform.identity import normalize_member_id, pseudonymize_member_id
from health_platform.normalization import is_missing
from health_platform.quality import (
    HEART_RATE_OUT_OF_RANGE,
    INVALID_NUMERIC_VALUE,
    INVALID_TIMESTAMP,
    REQUIRED_HEART_RATE,
    REQUIRED_SLEEP_MINUTES,
    REQUIRED_USER_ID,
    SLEEP_MINUTES_OUT_OF_RANGE,
    QualityValidationError,
    normalize_heart_rate,
    normalize_observation_timestamp,
    normalize_sleep_minutes,
    normalize_user_id,
)


def _assert_rule(
    rule_code: str,
    function: Callable[..., object],
    value: object,
) -> None:
    with pytest.raises(QualityValidationError) as raised:
        function(value)
    assert raised.value.rule_code == rule_code


@pytest.mark.parametrize("value", [None, float("nan"), "", "   ", "nan", " NaN "])
def test_missing_value_contract(value: object) -> None:
    assert is_missing(value)


@pytest.mark.parametrize("value", ["42", "42.5", 42, 42.5])
def test_non_missing_numeric_shapes(value: object) -> None:
    assert not is_missing(value)


@pytest.mark.parametrize("value", [None, float("nan"), "", " ", "nan"])
def test_missing_heart_rate_uses_required_rule(value: object) -> None:
    _assert_rule(REQUIRED_HEART_RATE, normalize_heart_rate, value)


@pytest.mark.parametrize("value", ["abc", "1.2.3", float("inf")])
def test_invalid_heart_rate_uses_numeric_rule(value: object) -> None:
    _assert_rule(INVALID_NUMERIC_VALUE, normalize_heart_rate, value)


@pytest.mark.parametrize("value", ["29.99", 221])
def test_out_of_range_heart_rate(value: object) -> None:
    _assert_rule(HEART_RATE_OUT_OF_RANGE, normalize_heart_rate, value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("30", 30.0), ("72", 72.0), (72.5, 72.5), ("220.0", 220.0)],
)
def test_valid_heart_rate_is_normalized(value: object, expected: float) -> None:
    assert normalize_heart_rate(value) == expected


@pytest.mark.parametrize("value", [None, float("nan"), "", " ", "nan"])
def test_missing_sleep_uses_required_rule(value: object) -> None:
    _assert_rule(REQUIRED_SLEEP_MINUTES, normalize_sleep_minutes, value)


@pytest.mark.parametrize("value", ["abc", "1.2.3", float("-inf")])
def test_invalid_sleep_uses_numeric_rule(value: object) -> None:
    _assert_rule(INVALID_NUMERIC_VALUE, normalize_sleep_minutes, value)


@pytest.mark.parametrize("value", [-0.01, "1440.01"])
def test_out_of_range_sleep(value: object) -> None:
    _assert_rule(SLEEP_MINUTES_OUT_OF_RANGE, normalize_sleep_minutes, value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("0", 0.0), ("480", 480.0), (480.5, 480.5), ("1440.0", 1440.0)],
)
def test_valid_sleep_is_normalized(value: object, expected: float) -> None:
    assert normalize_sleep_minutes(value) == expected


def test_timezone_aware_input_respects_offset_and_local_date() -> None:
    result = normalize_observation_timestamp("2025-01-01T23:30:00-05:00")
    assert result.effective_datetime_utc == datetime(
        2025, 1, 2, 4, 30, tzinfo=timezone.utc
    )
    assert result.effective_date == date(2025, 1, 1)


def test_timezone_naive_input_uses_ho_chi_minh_near_midnight() -> None:
    result = normalize_observation_timestamp("2025-01-02 00:30:00")
    assert result.effective_datetime_utc == datetime(
        2025, 1, 1, 17, 30, tzinfo=timezone.utc
    )
    assert result.effective_date == date(2025, 1, 2)


@pytest.mark.parametrize("value", [None, "", "not-a-timestamp"])
def test_invalid_timestamp_uses_rule(value: object) -> None:
    _assert_rule(INVALID_TIMESTAMP, normalize_observation_timestamp, value)


@pytest.mark.parametrize("value", [None, float("nan"), "", " ", "nan"])
def test_missing_user_id_uses_rule(value: object) -> None:
    _assert_rule(REQUIRED_USER_ID, normalize_user_id, value)


def test_identity_normalization_and_hmac_sha256_contract() -> None:
    secret = "quality-test-secret"
    assert normalize_member_id(" member-abc ") == "MEMBER-ABC"
    first = pseudonymize_member_id(" member-abc ", secret)
    assert first == pseudonymize_member_id("MEMBER-ABC", secret)
    assert first == hmac.new(
        secret.encode(), b"MEMBER-ABC", hashlib.sha256
    ).hexdigest()
    assert first != hashlib.sha256(b"MEMBER-ABC").hexdigest()
    assert first != pseudonymize_member_id("member-def", secret)
    assert first != pseudonymize_member_id("member-abc", "different-secret")


def test_quality_functions_do_not_mutate_inputs() -> None:
    value = pd.Series(["72"])
    original = value.copy()
    assert not is_missing(value)
    pd.testing.assert_series_equal(value, original)
