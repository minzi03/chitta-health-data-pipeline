"""Small privacy helpers for sanitizing boundary error messages."""

from __future__ import annotations


REDACTED = "<REDACTED>"


def redact_exception(error: Exception, sensitive_values: list[object]) -> Exception:
    """Remove known sensitive scalar values from an exception's public message."""
    message = str(error)
    values = sorted(
        {
            str(value).strip()
            for value in sensitive_values
            if value is not None and str(value).strip()
        },
        key=len,
        reverse=True,
    )
    for value in values:
        message = message.replace(value, REDACTED)
        message = message.replace(value.upper(), REDACTED)
        message = message.replace(value.lower(), REDACTED)
    if error.args:
        error.args = (message, *error.args[1:])
    else:
        error.args = (message,)
    return error
