"""End-to-end CLI tests for ``pysharpe portfolio``.

.. note::

    **Canadian TFSA Context** — Synthetic CAD holdings only.  The data root is
    redirected to a temp directory so no real portfolio store is touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pysharpe import cli
from pysharpe.config import get_settings


@pytest.fixture()
def isolated_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYSHARPE_DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _write_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    holdings = tmp_path / "holdings.csv"
    holdings.write_text(
        "ticker,current_value\nVFV.TO,6000\nVCN.TO,3000\nCASH,1000\n",
        encoding="utf-8",
    )
    metadata = tmp_path / "instruments.json"
    metadata.write_text(
        json.dumps(
            {
                "mer_mapping": {"VFV.TO": 0.0009, "VCN.TO": 0.0005},
                "geo_mapping": {"VFV.TO": "US", "VCN.TO": "CA"},
            }
        ),
        encoding="utf-8",
    )
    return holdings, metadata


def test_portfolio_import_show_and_costs(
    isolated_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    holdings, metadata = _write_fixtures(isolated_data)

    assert (
        cli.main(
            [
                "portfolio",
                "import",
                "--portfolio",
                "demo",
                "--holdings",
                str(holdings),
                "--instruments",
                str(metadata),
            ]
        )
        == 0
    )
    assert "Saved portfolio" in capsys.readouterr().out

    assert cli.main(["portfolio", "show", "--portfolio", "demo"]) == 0
    out = capsys.readouterr().out
    assert "region:" in out
    assert "US" in out and "CA" in out
    assert "Fund costs" in out
    assert "is_lower_bound" in out

    assert (
        cli.main(["portfolio", "show", "--portfolio", "demo", "--taxonomy", "region"])
        == 0
    )
    out = capsys.readouterr().out
    assert "region:" in out
    assert "asset_class:" not in out


def test_portfolio_costs_with_orders(
    isolated_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    holdings, metadata = _write_fixtures(isolated_data)
    cli.main(
        [
            "portfolio",
            "import",
            "--portfolio",
            "demo",
            "--holdings",
            str(holdings),
            "--instruments",
            str(metadata),
        ]
    )
    capsys.readouterr()

    orders = isolated_data / "orders.csv"
    orders.write_text("ticker,notional\nVFV.TO,10000\n", encoding="utf-8")

    assert (
        cli.main(
            [
                "portfolio",
                "costs",
                "--portfolio",
                "demo",
                "--orders",
                str(orders),
                "--commission",
                "4.95",
                "--spread-bps",
                "10",
                "--slippage-bps",
                "5",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "weighted_mer_known" in out
    assert "total estimated cost" in out
    # 10000 * (0.0005 + 0.0010/2) + 4.95 == 14.95
    assert "$14.95" in out


def test_portfolio_show_unknown_name_returns_error(
    isolated_data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["portfolio", "show", "--portfolio", "missing"]) == 1
    assert "Error" in capsys.readouterr().out
