"""Tests for typed error UX and warning suppression in PySharpe CLI and Dashboard.

Verifies acceptance criteria for Issue #40:
1. Third-party startup noise (arviz.MigrationWarning, statsmodels warnings) suppressed.
2. Dashboard and CLI render actionable messages with a suggested next step, never raw tracebacks.
3. Each error class (DataIngestionError, DataValidationError, ExecutionConfigError,
   PySharpeError, ValueError, OSError/FileNotFoundError, KeyError) is driven through
   user-facing paths.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest

import app
from pysharpe import cli
from pysharpe.exceptions import (
    DataIngestionError,
    DataValidationError,
    ExecutionConfigError,
    PySharpeError,
    format_actionable_error,
    suggest_remedy,
)

# ---------------------------------------------------------------------------
# 1. Remedy Suggestion & Actionable Formatting Tests
# ---------------------------------------------------------------------------


def test_suggest_remedy_domain_errors():
    """Verify suggest_remedy returns domain-specific actionable steps."""
    ingest_err = DataIngestionError("Failed to fetch ticker VFV.TO")
    assert "input files" in suggest_remedy(ingest_err).lower()

    val_err = DataValidationError("Invalid date column in CSV")
    assert "columns" in suggest_remedy(val_err).lower()

    cfg_err = ExecutionConfigError("Invalid rebalance threshold")
    assert "configuration" in suggest_remedy(cfg_err).lower()

    custom_pysharpe_err = PySharpeError(
        "Custom failure", suggestion="Run diagnostics first."
    )
    assert suggest_remedy(custom_pysharpe_err) == "Run diagnostics first."

    default_pysharpe_err = PySharpeError("Generic library error")
    assert "review" in suggest_remedy(default_pysharpe_err).lower()


def test_suggest_remedy_standard_errors():
    """Verify suggest_remedy handles standard Python exceptions."""
    fnf = FileNotFoundError("Missing portfolio.csv")
    assert "file path exists" in suggest_remedy(fnf).lower()

    os_err = OSError("Permission denied")
    assert "permissions" in suggest_remedy(os_err).lower()

    val_err = ValueError("Expected float between 0 and 1")
    assert "input" in suggest_remedy(val_err).lower()

    key_err = KeyError("close_price")
    assert "key or column" in suggest_remedy(key_err).lower()

    type_err = TypeError("unsupported operand")
    assert "types" in suggest_remedy(type_err).lower()

    gen_err = RuntimeError("Unexpected issue")
    assert "logs" in suggest_remedy(gen_err).lower()


def test_format_actionable_error():
    """Verify format_actionable_error formats cleanly without tracebacks."""
    err = DataValidationError("Column 'Date' not found")
    formatted = format_actionable_error(err)

    assert formatted.startswith("Error: Column 'Date' not found")
    assert "Suggested action:" in formatted
    assert "Traceback" not in formatted

    # With prefix
    prefixed = format_actionable_error(err, prefix="Portfolio Import Failed")
    assert prefixed.startswith("Portfolio Import Failed: Column 'Date' not found")
    assert "Suggested action:" in prefixed


# ---------------------------------------------------------------------------
# 2. CLI User-Facing Paths: Driving Each Error Class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error_factory", "expected_remedy_keyword"),
    [
        (lambda: DataIngestionError("No price history for XEQT.TO"), "input files"),
        (lambda: DataValidationError("Header must contain 'Ticker'"), "columns"),
        (lambda: ExecutionConfigError("Tolerance cannot be negative"), "configuration"),
        (lambda: PySharpeError("Optimization solver failed to converge"), "review"),
        (
            lambda: ValueError("Contribution amount must be positive"),
            "numerical bounds",
        ),
        (
            lambda: FileNotFoundError("File does not exist: /tmp/missing.csv"),
            "file path exists",
        ),
        (lambda: OSError("Disk read error"), "permissions"),
        (lambda: KeyError("weights"), "key or column"),
    ],
)
def test_cli_handles_error_classes_without_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error_factory,
    expected_remedy_keyword: str,
):
    """Drive each error class through CLI execution and verify clean exit."""
    exc = error_factory()

    def raise_err(*_args, **_kwargs):
        raise exc

    # Intercept allocate handler
    monkeypatch.setattr(cli, "_handle_allocate", raise_err)

    exit_code = cli.main(["allocate", "--portfolio", "dummy.csv", "--amount", "1000.0"])

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert "Error:" in output
    assert str(exc) in output
    assert "Suggested action:" in output
    assert expected_remedy_keyword.lower() in output.lower()
    assert "Traceback (most recent call last)" not in output


def test_cli_debug_flag_raises_traceback(monkeypatch: pytest.MonkeyPatch):
    """When --debug is provided, the CLI should re-raise the exception."""

    def raise_err(*_args, **_kwargs):
        raise DataValidationError("Strict validation failure")

    monkeypatch.setattr(cli, "_handle_allocate", raise_err)

    with pytest.raises(DataValidationError, match="Strict validation failure"):
        cli.main(
            ["--debug", "allocate", "--portfolio", "dummy.csv", "--amount", "1000.0"]
        )


def test_cli_missing_portfolio_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """CLI allocate with nonexistent portfolio file prints clean error."""
    missing_file = tmp_path / "does_not_exist.csv"

    exit_code = cli.main(
        ["allocate", "--portfolio", str(missing_file), "--amount", "1000.0"]
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert "Error:" in output
    assert "Suggested action:" in output
    assert "Traceback" not in output
    assert "file path exists" in output.lower()


def test_cli_missing_plot_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """CLI plot with nonexistent results file prints clean error."""
    missing_file = tmp_path / "missing_results.csv"

    exit_code = cli.main(["plot", "--input", str(missing_file)])

    assert exit_code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert "Error:" in output
    assert "Suggested action:" in output
    assert "Traceback" not in output


def test_cli_startup_warnings_suppressed():
    """Verify running python -m pysharpe.cli --help emits zero startup warnings."""
    proc = subprocess.run(
        [sys.executable, "-m", "pysharpe.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    stderr = proc.stderr
    stdout = proc.stdout

    # Neither stdout nor stderr should contain arviz or statsmodels warnings
    assert "MigrationWarning" not in stderr
    assert "statsmodels" not in stderr.lower()
    assert "MigrationWarning" not in stdout


# ---------------------------------------------------------------------------
# 3. Dashboard User-Facing Paths: Driving Each Error Class
# ---------------------------------------------------------------------------


class MockStreamlit:
    """Mock Streamlit context for verifying render_app_error and dashboard flows."""

    def __init__(self) -> None:
        self.error_messages: list[str] = []
        self.exception_calls: list[BaseException] = []
        self.stopped = False

    def error(self, msg: str) -> None:
        self.error_messages.append(msg)

    def exception(self, exc: BaseException) -> None:
        self.exception_calls.append(exc)

    def stop(self) -> None:
        self.stopped = True


@pytest.mark.parametrize(
    ("error_factory", "expected_remedy_keyword"),
    [
        (lambda: DataIngestionError("YFinance API rate limit"), "input files"),
        (lambda: DataValidationError("Missing column 'Close'"), "columns"),
        (lambda: ExecutionConfigError("Invalid account type"), "configuration"),
        (lambda: PySharpeError("Matrix inversion singular"), "review"),
        (lambda: ValueError("Negative initial investment"), "numerical bounds"),
        (lambda: FileNotFoundError("Missing asset catalog"), "file path exists"),
        (lambda: KeyError("missing_key"), "key or column"),
    ],
)
def test_dashboard_render_app_error(
    monkeypatch: pytest.MonkeyPatch,
    error_factory,
    expected_remedy_keyword: str,
):
    """Drive each error class through render_app_error and verify st.error formatting."""
    mock_st = MockStreamlit()
    monkeypatch.setattr(app, "st", mock_st)

    exc = error_factory()
    app.render_app_error(exc, prefix="Dashboard Error")

    assert len(mock_st.error_messages) == 1
    msg = mock_st.error_messages[0]

    assert "Dashboard Error:" in msg
    assert str(exc) in msg
    assert "Suggested action:" in msg
    assert expected_remedy_keyword.lower() in msg.lower()

    # Never dump raw exceptions in the dashboard
    assert len(mock_st.exception_calls) == 0


def test_dashboard_build_upload_state_corrupt_csv(monkeypatch: pytest.MonkeyPatch):
    """Verify _build_upload_state catches corrupt CSVs and renders actionable error."""
    mock_st = MockStreamlit()
    monkeypatch.setattr(app, "st", mock_st)

    corrupt_file = io.StringIO("")  # Completely empty file
    state = app._build_upload_state(corrupt_file)

    assert state == ("", {})
    assert mock_st.stopped is True
    assert len(mock_st.error_messages) == 1
    assert "Suggested action:" in mock_st.error_messages[0]
    assert len(mock_st.exception_calls) == 0


def test_dashboard_build_upload_state_empty_columns(monkeypatch: pytest.MonkeyPatch):
    """Verify _build_upload_state catches CSVs without columns."""
    mock_st = MockStreamlit()
    monkeypatch.setattr(app, "st", mock_st)

    # Empty columns or whitespace
    bad_csv = io.StringIO("\n\n")
    state = app._build_upload_state(bad_csv)

    assert state == ("", {})
    assert mock_st.stopped is True
    assert len(mock_st.error_messages) == 1
    assert "Suggested action:" in mock_st.error_messages[0]
    assert len(mock_st.exception_calls) == 0
