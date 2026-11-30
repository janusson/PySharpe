"""Regression tests: the educational-use disclaimer appears on every surface.

See PySharpe issue #46. The wording is asserted against the shared constant so
that any drift between surfaces fails here.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from pysharpe import cli
from pysharpe.disclaimers import EDUCATIONAL_USE_DISCLAIMER

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "Educational and research use; not financial advice"


def test_constant_wording_is_exact():
    assert EDUCATIONAL_USE_DISCLAIMER == EXPECTED


def test_readme_contains_disclaimer():
    assert EXPECTED in (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_cli_help_epilog_contains_disclaimer(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    assert EXPECTED in capsys.readouterr().out


def test_dashboard_footer_renders_on_no_data_path(monkeypatch):
    """The footer must render even when the early no-data warning is shown."""

    calls: list[tuple[str, str]] = []

    def record(kind):
        return lambda message, *_a, **_k: calls.append((kind, message))

    stub = SimpleNamespace(
        set_page_config=lambda *a, **k: None,
        title=record("title"),
        write=record("write"),
        warning=record("warning"),
        caption=record("caption"),
    )
    empty = pd.DataFrame()
    monkeypatch.setattr(app, "st", stub)
    monkeypatch.setattr(app, "_sync_chart_stub", lambda: None)
    monkeypatch.setattr(
        app,
        "sidebar_controls",
        lambda: {"data": empty, "price_data": empty},
    )

    app.main()

    assert (
        "warning",
        "No valid price data available for the selected tickers or file. Please adjust your inputs.",
    ) in calls
    assert ("caption", EXPECTED) in calls


def test_demo_footer_renders():
    at = AppTest.from_file(str(REPO_ROOT / "demo.py"))
    at.run(timeout=60)
    assert not at.exception
    assert EXPECTED in [c.value for c in at.caption]
