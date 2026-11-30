"""Domain-specific exception hierarchy for PySharpe.

These exceptions shield users from raw pandas, numpy, and yfinance stack
traces when inputs are missing, corrupted, or structurally flawed. Every
message is designed to be human-readable and actionable.
"""

from __future__ import annotations


class PySharpeError(Exception):
    """Base exception for all PySharpe domain errors.

    All custom exceptions in this package inherit from ``PySharpeError`` so
    that downstream code can catch a single type when guarding against
    expected failures.
    """

    def __init__(self, message: str, suggestion: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.suggestion = suggestion


class DataIngestionError(PySharpeError):
    """Raised when data cannot be loaded, parsed, or is missing entirely.

    Typical causes:

    * A required optimisation artefact (weights file, collated CSV) is absent.
    * A CSV or JSON file is empty, truncated, or unparseable.
    * A file exists but uses an unexpected encoding or delimiter.
    """


class DataValidationError(PySharpeError):
    """Raised when loaded data fails structural or type-validation checks.

    Typical causes:

    * A required column (``ticker``, ``weight``, ``current_value``) is missing.
    * A numeric column contains text, non-finite, or negative values.
    * A ticker list is empty after filtering out blank or duplicate entries.
    """


class ExecutionConfigError(PySharpeError):
    """Raised when execution or portfolio configuration is invalid.

    Typical causes:

    * ``portfolio_config.json`` is missing, malformed, or contains unexpected types.
    * ``proxy_map.json`` has entries with missing required fields.
    * MER / geography mappings reference tickers not present in the portfolio.
    """


def suggest_remedy(exc: BaseException) -> str:
    """Return an actionable suggestion for resolving the given exception."""
    custom = getattr(exc, "suggestion", None)
    if custom:
        return str(custom)

    if isinstance(exc, DataIngestionError):
        return (
            "Check that input files exist, are non-empty, and use a supported "
            "format (CSV/JSON) with valid column headers and encoding."
        )
    if isinstance(exc, DataValidationError):
        return (
            "Verify that required columns are present and numeric columns contain "
            "valid, finite, non-negative values."
        )
    if isinstance(exc, ExecutionConfigError):
        return (
            "Check that configuration files (e.g. portfolio_config.json, proxy_map.json) "
            "are valid JSON and define expected parameters."
        )
    if isinstance(exc, FileNotFoundError):
        return (
            "Verify that the file path exists and that PySharpe has read permissions "
            "for the target file or directory."
        )
    if isinstance(exc, OSError):
        return (
            "Check filesystem permissions and ensure the target paths and disks are "
            "accessible and writable."
        )
    if isinstance(exc, (ValueError, TypeError)):
        return (
            "Check input arguments, parameter types, and values against expected "
            "numerical bounds and formats."
        )
    if isinstance(exc, KeyError):
        return f"Ensure the expected key or column {exc} is provided in the input dataset or configuration."
    if isinstance(exc, PySharpeError):
        return "Review portfolio configuration, input datasets, and command options."

    return "Check application logs, verify input formats, and ensure required dependencies are installed."


def format_actionable_error(exc: BaseException, prefix: str | None = None) -> str:
    """Format an exception into a human-readable message with a suggested action."""
    msg = str(exc).strip()
    if not msg:
        msg = exc.__class__.__name__

    suggestion = suggest_remedy(exc)
    header = f"{prefix}: {msg}" if prefix else f"Error: {msg}"
    return f"{header}\nSuggested action: {suggestion}"


__all__ = [
    "DataIngestionError",
    "DataValidationError",
    "ExecutionConfigError",
    "PySharpeError",
    "format_actionable_error",
    "suggest_remedy",
]
