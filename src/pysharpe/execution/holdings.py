"""Shared parsing for broker-supplied holdings payloads.

Both the ``pysharpe`` CLI and the standalone ``scripts/rebalance.py``
entry point accept a holdings mapping as inline JSON or as a path to a JSON
file.  The parsing rules (object shape, numeric coercion, non-negative
values) live here so the two entry points cannot drift apart.

The two entry points have always reported failures in their own words, and
that text is user-visible (the CLI prints ``Error: {message}``).  The wording
is therefore carried by :class:`HoldingsErrorMessages` and selected by the
caller, rather than being unified here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd

from pysharpe.exceptions import DataIngestionError, DataValidationError

__all__ = [
    "CLI_ERROR_MESSAGES",
    "DOMAIN_ERROR_MESSAGES",
    "HoldingsErrorMessages",
    "parse_holdings_mapping",
]


@dataclass(frozen=True)
class HoldingsErrorMessages:
    """The failure messages one entry point reports for a bad payload.

    Each template is formatted with the keywords shown in its docstring.

    Attributes
    ----------
    invalid_json :
        Reported when the payload is not valid JSON.  Formatted with
        ``exc`` — the underlying decoder's message.
    unreadable_file :
        Reported when a holdings file cannot be read.  Formatted with
        ``path`` and ``exc``.
    not_an_object :
        Reported when the payload is valid JSON but not an object.
    invalid_value :
        Reported when a ticker's value is not a number.  Formatted with
        ``ticker`` and ``value``.
    negative_value :
        Reported when a ticker's value is negative.  Formatted with
        ``ticker`` and ``value``.
    empty_payload :
        Reported when the payload holds no usable ticker entries.
    """

    invalid_json: str
    unreadable_file: str
    not_an_object: str
    invalid_value: str
    negative_value: str
    empty_payload: str


#: Wording used by the ``pysharpe rebalance`` subcommand.
CLI_ERROR_MESSAGES = HoldingsErrorMessages(
    invalid_json="{exc}",
    unreadable_file="{exc}",
    not_an_object="Holdings JSON must be an object mapping ticker to value.",
    invalid_value="Invalid holdings value for ticker {ticker}.",
    negative_value="Holdings value cannot be negative for ticker {ticker}.",
    empty_payload="Holdings JSON did not contain any valid ticker entries.",
)

#: Wording used by the execution layer (and the standalone rebalance script).
DOMAIN_ERROR_MESSAGES = HoldingsErrorMessages(
    invalid_json=(
        "Holdings JSON is not valid. Check for missing commas, "
        "trailing commas, or unquoted keys.\n"
        "Details: {exc}"
    ),
    unreadable_file="Cannot read holdings file: {path}\nDetails: {exc}",
    not_an_object="Holdings JSON must be an object mapping ticker to value.",
    invalid_value=(
        "Invalid holdings value for ticker '{ticker}'. "
        "Value must be a number, got: {value!r}"
    ),
    negative_value=(
        "Holdings value cannot be negative for ticker '{ticker}'. Got: {value}"
    ),
    empty_payload=(
        "Holdings JSON did not contain any valid ticker entries. "
        "Provide at least one ticker with a numeric value."
    ),
)


def parse_holdings_mapping(
    raw: str,
    *,
    messages: HoldingsErrorMessages = DOMAIN_ERROR_MESSAGES,
) -> dict[str, float]:
    """Parse inline JSON or a JSON file path into a holdings mapping.

    Parameters
    ----------
    raw :
        Either a JSON object string or a path to a JSON file.
    messages :
        The failure wording to report.  Defaults to the execution layer's
        wording; the CLI passes its own so that its user-visible messages
        are unchanged.

    Returns
    -------
    dict[str, float]
        Mapping of ticker symbol to current value or share count.

    Raises
    ------
    DataValidationError
        If the payload is not a valid non-empty ticker-to-number mapping.
    DataIngestionError
        If the holdings JSON file cannot be read.
    """

    candidate = Path(raw).expanduser()
    if candidate.exists():
        try:
            payload = candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise DataIngestionError(
                messages.unreadable_file.format(path=candidate, exc=exc)
            ) from exc
    else:
        payload = raw

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise DataValidationError(messages.invalid_json.format(exc=exc)) from exc

    if not isinstance(data, dict):
        raise DataValidationError(messages.not_an_object)

    parsed: dict[str, float] = {}
    for ticker, value in data.items():
        clean_ticker = str(ticker).strip()
        if not clean_ticker:
            continue

        # Keep the pandas scalar (not a float) so that the error message
        # renders the value the caller supplied — ``-1`` for an integer
        # payload, ``-1.0`` for a float one.
        coerced = cast("pd.Series", pd.to_numeric(pd.Series([value]), errors="coerce"))
        numeric = cast("Any", coerced.iloc[0])
        if pd.isna(numeric):
            raise DataValidationError(
                messages.invalid_value.format(ticker=clean_ticker, value=value)
            )
        if numeric < 0:
            raise DataValidationError(
                messages.negative_value.format(ticker=clean_ticker, value=numeric)
            )
        parsed[clean_ticker] = float(numeric)

    if not parsed:
        raise DataValidationError(messages.empty_payload)
    return parsed
