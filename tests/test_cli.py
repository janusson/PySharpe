"""Tests for the PySharpe CLI.

.. note::

    **Canadian TFSA Context** — The CLI operates on CAD-denominated ETF
    portfolios.  Base currency defaults to CAD.  Max weight caps (0.20)
    and shrinkage floors (0.3) reflect Canadian ETF diversification norms.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from pysharpe import cli
from pysharpe.config import ExecutionConfig
from pysharpe.optimization.models import (
    OptimisationPerformance,
    OptimisationResult,
    PortfolioWeights,
)


def _write_portfolio(directory: Path, name: str, tickers: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.csv").write_text(tickers, encoding="utf-8")


def test_optimise_subcommand_invokes_workflows(monkeypatch, tmp_path, capsys):
    portfolio_dir = tmp_path / "portfolio"
    price_dir = tmp_path / "price_hist"
    export_dir = tmp_path / "exports"
    _write_portfolio(portfolio_dir, "demo", "AAA\n")

    captured: dict[str, Any] = {}

    def fake_download(*, portfolio_names, **kwargs):
        captured["download"] = {
            "portfolio_names": tuple(portfolio_names),
            "kwargs": kwargs,
        }
        return {name: pd.DataFrame({"AAA": [1.0]}) for name in portfolio_names}

    def fake_optimise(
        *,
        portfolio_names,
        collated_dir,
        output_dir,
        time_constraint,
        mer_mapping,
        max_portfolio_mer,
        geo_mapping,
        geo_lower_bounds,
        geo_upper_bounds,
        make_plot,
        category_map,
        include_unmapped_categories,
        return_model,
        base_currency,
        max_weight,
        shrinkage_floor,
        **kwargs,
    ):
        captured["optimise"] = {
            "portfolio_names": tuple(portfolio_names),
            "collated_dir": collated_dir,
            "output_dir": output_dir,
            "time_constraint": time_constraint,
            "make_plot": make_plot,
            "category_map": category_map,
            "include_unmapped": include_unmapped_categories,
            "return_model": return_model,
            "base_currency": base_currency,
            "max_weight": max_weight,
            "shrinkage_floor": shrinkage_floor,
        }
        return {
            "demo": OptimisationResult(
                name="demo",
                weights=PortfolioWeights({"AAA": 1.0}),
                performance=OptimisationPerformance(
                    0.1, 0.2, 1.2, "2020-01-01", "2021-01-01"
                ),
            )
        }

    monkeypatch.setattr(cli.workflows, "download_portfolios", fake_download)
    monkeypatch.setattr(cli.workflows, "optimise_portfolios", fake_optimise)

    exit_code = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(portfolio_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
        ]
    )

    assert exit_code == 0
    assert captured["download"]["portfolio_names"] == ("demo",)
    assert captured["optimise"]["portfolio_names"] == ("demo",)
    assert Path(captured["optimise"]["collated_dir"]).resolve() == export_dir.resolve()
    assert captured["optimise"]["category_map"] is None
    assert captured["optimise"]["include_unmapped"] is True
    assert captured["optimise"]["base_currency"] == "CAD"
    assert captured["optimise"]["max_weight"] == 1.0
    assert captured["optimise"]["shrinkage_floor"] == 0.3
    output = capsys.readouterr().out
    assert "Artefacts written" in output


def test_optimise_ignores_cwd_config_unless_explicit(monkeypatch, tmp_path):
    portfolio_dir = tmp_path / "portfolios"
    _write_portfolio(portfolio_dir, "demo", "ZAG.TO\n")
    (tmp_path / "portfolio_config.json").write_text(
        json.dumps(
            {
                "mer_mapping": {"VFV.TO": 0.0009},
                "geo_mapping": {"VFV.TO": "US"},
                "constraints": {"max_portfolio_mer": 1.0},
                "account_type": "TFSA",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.BayesianOptimizer, "warm_compilation_cache", lambda: None)
    captured: list[dict[str, Any]] = []

    def fake_optimise(**kwargs):
        captured.append(kwargs)
        return {
            "demo": OptimisationResult(
                name="demo",
                weights=PortfolioWeights({"ZAG.TO": 1.0}),
                performance=OptimisationPerformance(
                    0.1, 0.2, 1.2, "2020-01-01", "2021-01-01"
                ),
            )
        }

    monkeypatch.setattr(cli.workflows, "optimise_portfolios", fake_optimise)
    args = [
        "optimise",
        "--skip-download",
        "--portfolio-dir",
        str(portfolio_dir),
        "--price-dir",
        str(tmp_path / "prices"),
        "--export-dir",
        str(tmp_path / "exports"),
    ]
    assert cli.main(args) == 0
    assert captured[-1]["mer_mapping"] is None
    assert captured[-1]["geo_mapping"] is None
    assert captured[-1]["max_portfolio_mer"] is None
    assert captured[-1]["execution_config"] == ExecutionConfig()

    assert cli.main([*args, "--config", "portfolio_config.json"]) == 0
    assert captured[-1]["mer_mapping"] == {"VFV.TO": 0.0009}
    assert captured[-1]["max_portfolio_mer"] == 1.0
    assert captured[-1]["execution_config"].account_type == "TFSA"


def _settings_stub(base_dir: Path):
    class _Settings:
        def __init__(self) -> None:
            self.portfolio_dir = base_dir / "defaults" / "portfolios"
            self.price_history_dir = base_dir / "defaults" / "prices"
            self.export_dir = base_dir / "defaults" / "exports"
            self.proxy_map: dict = {}

        def ensure_directories(self) -> None:
            self.portfolio_dir.mkdir(parents=True, exist_ok=True)
            self.price_history_dir.mkdir(parents=True, exist_ok=True)
            self.export_dir.mkdir(parents=True, exist_ok=True)

    return _Settings()


def test_optimise_subcommand_handles_missing_portfolios(monkeypatch, tmp_path, capsys):
    portfolio_dir = tmp_path / "portfolios"
    price_dir = tmp_path / "prices"
    export_dir = tmp_path / "exports"

    monkeypatch.setattr(cli, "get_settings", lambda: _settings_stub(tmp_path))

    class _Repo:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def list_portfolios(self):
            return []

    monkeypatch.setattr(cli, "PortfolioRepository", _Repo)

    exit_code = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(portfolio_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
        ]
    )

    assert exit_code == 1
    assert "No portfolios discovered" in capsys.readouterr().out


def test_optimise_subcommand_reports_unknown_names(monkeypatch, tmp_path, capsys):
    portfolio_dir = tmp_path / "portfolios"
    price_dir = tmp_path / "prices"
    export_dir = tmp_path / "exports"

    monkeypatch.setattr(cli, "get_settings", lambda: _settings_stub(tmp_path))

    class _Repo:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def list_portfolios(self):
            return [
                type("Def", (), {"name": "demo"})(),
                type("Def", (), {"name": "alt"})(),
            ]

    monkeypatch.setattr(cli, "PortfolioRepository", _Repo)

    download_called = {}

    def fake_download(*, portfolio_names, **_kwargs):
        download_called["names"] = tuple(portfolio_names)

    monkeypatch.setattr(cli.workflows, "download_portfolios", fake_download)
    monkeypatch.setattr(
        cli.workflows,
        "optimise_portfolios",
        lambda **_kwargs: {
            "demo": OptimisationResult(
                name="demo",
                weights=PortfolioWeights({"AAPL": 1.0}),
                performance=OptimisationPerformance(
                    0.1, 0.2, 0.5, "2020-01-01", "2021-01-01"
                ),
            )
        },
    )
    exit_code = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(portfolio_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
            "--portfolio",
            "demo",
            "missing",
        ]
    )

    assert exit_code == 0
    assert download_called["names"] == ("demo",)
    output = capsys.readouterr().out
    assert "Unknown portfolio names" in output


def test_optimise_subcommand_handles_empty_results(monkeypatch, tmp_path, capsys):
    portfolio_dir = tmp_path / "portfolios"
    price_dir = tmp_path / "prices"
    export_dir = tmp_path / "exports"

    _write_portfolio(portfolio_dir, "demo", "AAA\n")

    monkeypatch.setattr(cli, "get_settings", lambda: _settings_stub(tmp_path))

    class _Repo:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def list_portfolios(self):
            return [type("Def", (), {"name": "demo"})()]

    monkeypatch.setattr(cli, "PortfolioRepository", _Repo)
    monkeypatch.setattr(cli.workflows, "download_portfolios", lambda **_kwargs: None)
    monkeypatch.setattr(cli.workflows, "optimise_portfolios", lambda **_kwargs: {})

    exit_code = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(portfolio_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
        ]
    )

    assert exit_code == 1
    assert "No optimisation results produced" in capsys.readouterr().out


def test_simulate_dca_subcommand_uses_projection(monkeypatch, capsys):
    class DummyProjection:
        def __init__(self) -> None:
            self.months = [0, 1]
            self.contributions = [100.0, 200.0]
            self.balances = [100.0, 220.0]

        def final_contribution(self) -> float:
            return 200.0

        def final_balance(self) -> float:
            return 220.0

    monkeypatch.setattr(cli, "simulate_dca", lambda **kwargs: DummyProjection())

    saved: dict[str, Path] = {}

    def fake_plot(projection):  # noqa: D401 - signature defined by CLI
        class _Axes:
            def __init__(self) -> None:
                self.figure = self

            def get_figure(self):
                return self

            def savefig(self, path):
                saved["path"] = Path(path)

            def clf(self):
                pass

        return _Axes()

    monkeypatch.setattr(cli, "plot_dca_projection", fake_plot)

    exit_code = cli.main(["simulate-dca", "--months", "2", "--output", "plot.png"])

    assert exit_code == 0
    assert saved["path"].name == "plot.png"
    out = capsys.readouterr().out
    assert "Final balance" in out


def test_simulate_dca_subcommand_deposit_timing_flag(monkeypatch, capsys):
    captured: dict[str, object] = {}

    class DummyProjection:
        months = [0, 1, 2]
        contributions = [100.0, 110.0, 120.0]
        balances = [100.0, 111.1, 122.2]

        def final_contribution(self) -> float:
            return 120.0

        def final_balance(self) -> float:
            return 122.2

    def fake_simulate_dca(**kwargs):
        captured.update(kwargs)
        return DummyProjection()

    monkeypatch.setattr(cli, "simulate_dca", fake_simulate_dca)

    exit_code = cli.main(["simulate-dca", "--months", "2", "--deposit-timing", "start"])
    assert exit_code == 0
    assert captured["deposit_timing"] == "start"
    capsys.readouterr()


def test_rebalance_subcommand_builds_buy_plan(tmp_path, capsys):
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "demo_weights.txt").write_text(
        "ticker,weight\nAAPL,0.60\nMSFT,0.40\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "AAPL": [100.0, 110.0],
            "MSFT": [200.0, 210.0],
        }
    ).to_csv(export_dir / "demo_collated.csv", index=False)

    exit_code = cli.main(
        [
            "rebalance",
            "--portfolio",
            "demo",
            "--holdings-json",
            '{"AAPL": 2}',
            "--holdings-kind",
            "shares",
            "--new-cash",
            "100",
            "--export-dir",
            str(export_dir),
            "--allow-fractional",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Rebalance plan for demo" in output
    assert "MSFT" in output
    assert "Buy Shares" in output


def test_simulate_dca_subcommand_shows_plot(monkeypatch, capsys):
    class DummyProjection:
        def __init__(self) -> None:
            self.months = [0, 1]
            self.contributions = [100.0, 200.0]
            self.balances = [100.0, 220.0]

        def final_contribution(self) -> float:
            return 200.0

        def final_balance(self) -> float:
            return 220.0

    monkeypatch.setattr(cli, "simulate_dca", lambda **kwargs: DummyProjection())

    class _Axes:
        def __init__(self) -> None:
            self.figure = self

        def get_figure(self):
            return self

        def savefig(self, *_args, **_kwargs):
            pass

        def clf(self):
            pass

    monkeypatch.setattr(cli, "plot_dca_projection", lambda projection: _Axes())

    showed: list[str] = []

    def fake_require():
        class _Matplotlib:
            def show(self):
                showed.append("called")

        return _Matplotlib()

    monkeypatch.setattr("pysharpe.visualization.utils.require_matplotlib", fake_require)

    exit_code = cli.main(["simulate-dca", "--months", "2", "--plot"])

    assert exit_code == 0
    assert showed == ["called"]
    assert "Final balance" in capsys.readouterr().out


def test_plot_subcommand_reads_csv(monkeypatch, tmp_path):
    csv_path = tmp_path / "metrics.csv"
    pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"], "value": [1.0, 1.2]}).to_csv(
        csv_path, index=False
    )

    saved: dict[str, Path] = {}

    class _Figure:
        def savefig(self, path, **kwargs):
            saved["path"] = Path(path)

        def clf(self):
            pass

    class _Axes:
        def __init__(self) -> None:
            self.figure = _Figure()

        def get_figure(self):
            return self.figure

        def set_title(self, *_args, **_kwargs):
            pass

        def set_ylabel(self, *_args, **_kwargs):
            pass

        def grid(self, *_args, **_kwargs):
            pass

    def fake_plot(self, *_, **__):  # noqa: D401 - pandas attaches bound method
        return _Axes()

    monkeypatch.setattr(pd.DataFrame, "plot", fake_plot, raising=False)

    exit_code = cli.main(
        [
            "plot",
            "--input",
            str(csv_path),
            "--date-column",
            "Date",
            "--output",
            str(tmp_path / "figure.png"),
        ]
    )

    assert exit_code == 0
    assert saved["path"].name == "figure.png"


def test_plot_subcommand_without_numeric_columns(tmp_path, capsys):
    csv_path = tmp_path / "metrics.csv"
    pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"], "label": ["A", "B"]}).to_csv(
        csv_path, index=False
    )

    exit_code = cli.main(
        [
            "plot",
            "--input",
            str(csv_path),
            "--date-column",
            "Date",
        ]
    )

    assert exit_code == 1
    assert "No numeric columns available to plot" in capsys.readouterr().out


def test_plot_subcommand_show_invokes_matplotlib(monkeypatch, tmp_path):
    csv_path = tmp_path / "metrics.csv"
    pd.DataFrame({"Date": ["2024-01-01", "2024-01-02"], "value": [1.0, 1.2]}).to_csv(
        csv_path, index=False
    )

    class _Figure:
        def clf(self):
            pass

    class _Axes:
        def __init__(self) -> None:
            self.figure = _Figure()

        def get_figure(self):
            return self.figure

        def set_title(self, *_args, **_kwargs):
            pass

        def set_ylabel(self, *_args, **_kwargs):
            pass

        def grid(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(
        pd.DataFrame, "plot", lambda self, *_, **__: _Axes(), raising=False
    )

    showed: list[str] = []

    def fake_require():
        class _Matplotlib:
            def show(self):
                showed.append("shown")

        return _Matplotlib()

    monkeypatch.setattr("pysharpe.visualization.utils.require_matplotlib", fake_require)

    exit_code = cli.main(
        [
            "plot",
            "--input",
            str(csv_path),
            "--date-column",
            "Date",
            "--show",
        ]
    )

    assert exit_code == 0
    assert showed == ["shown"]


def test_rebalance_subcommand_snapshot_csv_with_fx_and_inline_weights(tmp_path, capsys):
    broker_csv = tmp_path / "broker_positions.csv"
    broker_csv.write_text(
        "\n".join(
            [
                "Account,Symbol,Shares,Price,Currency",
                "TFSA,VFV.TSE,10,130.00,CAD",
                "RRSP,VOO.NYSE,2,400.00,USD",
            ]
        ),
        encoding="utf-8",
    )

    exit_code = cli.main(
        [
            "rebalance",
            "--snapshot-csv",
            str(broker_csv),
            "--fx",
            "USD=1.35",
            "--normalise-tickers",
            "--weights",
            '{"VFV.TO": 0.50, "VOO": 0.50}',
            "--new-cash",
            "1500",
            "--allow-fractional",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Rebalance plan for portfolio" in output
    assert "New cash: $1,500.00" in output
    assert "TFSA" in output
    assert "RRSP" in output
    assert "VFV.TO" in output


def test_rebalance_subcommand_deploy_existing_cash_without_new_cash(tmp_path, capsys):
    broker_csv = tmp_path / "broker_positions.csv"
    broker_csv.write_text(
        "\n".join(
            [
                "Account,Symbol,Shares,Price,Currency",
                "TFSA,VFV.TO,10,130.00,CAD",
                "RRSP,VCN.TO,20,50.00,CAD",
            ]
        ),
        encoding="utf-8",
    )

    exit_code = cli.main(
        [
            "rebalance",
            "--snapshot-csv",
            str(broker_csv),
            "--weights",
            '{"VFV.TO": 0.60, "VCN.TO": 0.40}',
            "--cash",
            '{"TFSA": 600, "RRSP": 400}',
            "--deploy-existing-cash",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "New cash: $1,000.00" in output


def test_rebalance_subcommand_missing_fx_returns_error(tmp_path, capsys):
    broker_csv = tmp_path / "broker_usd.csv"
    broker_csv.write_text(
        "Account,Symbol,Shares,Price,Currency\nRRSP,VOO,2,400.00,USD\n",
        encoding="utf-8",
    )

    exit_code = cli.main(
        [
            "rebalance",
            "--snapshot-csv",
            str(broker_csv),
            "--weights",
            '{"VOO": 1.0}',
            "--new-cash",
            "500",
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr().out
    assert output.startswith("Error:")
    assert "USD" in output


# ---------------------------------------------------------------------------
# allocate / rebalance: configured contribution room and unallocated cash
# ---------------------------------------------------------------------------


def _write_room_config(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _allocate_rows(output: str) -> dict[tuple[str, str], float]:
    """Map (ticker, target_account) -> recommended allocation from CLI output."""

    header: list[str] | None = None
    rows: dict[tuple[str, str], float] = {}
    for line in output.splitlines():
        tokens = line.split()
        if not tokens:
            continue
        if tokens[0] == "ticker":
            header = tokens
            continue
        if header is None or len(tokens) != len(header):
            continue
        if "target_account" not in header:
            continue
        record = dict(zip(header, tokens, strict=True))
        try:
            value = float(record["recommended_allocation"])
        except ValueError:
            continue
        rows[(record["ticker"], record["target_account"])] = value
    return rows


def test_allocate_subcommand_honours_config_account_room(tmp_path, capsys):
    portfolio = tmp_path / "state.csv"
    portfolio.write_text(
        "ticker,current_value,target_weight,target_account\n"
        "A,1000,0.5,TFSA\n"
        "B,1000,0.5,NON_REG\n",
        encoding="utf-8",
    )
    config = _write_room_config(
        tmp_path / "config.json", {"account_room": {"TFSA": 100.0}}
    )

    exit_code = cli.main(
        [
            "allocate",
            "--portfolio",
            str(portfolio),
            "--amount",
            "1000",
            "--config",
            str(config),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    rows = _allocate_rows(output)
    # $1,000 of equal needs: $100 fills the TFSA room exactly, $400 spills to
    # NON_REG, and the untouched NON_REG row keeps its $500.
    assert rows[("A", "TFSA")] == 100.0
    assert rows[("A", "NON_REG")] == 400.0
    assert rows[("B", "NON_REG")] == 500.0
    assert sum(rows.values()) == 1000.0
    assert "unallocated" not in output.lower()


def test_allocate_subcommand_reports_unallocated_below_minimum(tmp_path, capsys):
    portfolio = tmp_path / "state.csv"
    portfolio.write_text(
        "ticker,current_value,target_weight\nVFV.TO,1000,1.0\n",
        encoding="utf-8",
    )
    config = _write_room_config(
        tmp_path / "config.json",
        {"allocation_weights": {"min_allocation_dollars": 10_000.0}},
    )

    exit_code = cli.main(
        [
            "allocate",
            "--portfolio",
            str(portfolio),
            "--amount",
            "50",
            "--config",
            str(config),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "Allocated: $0.00; unallocated: $50.00" in output
    assert "$10,000.00 minimum allocation" in output


def test_rebalance_subcommand_honours_config_account_room(tmp_path, capsys):
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "demo_weights.txt").write_text(
        "ticker,weight\nVFV.TO,1.0\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "VFV.TO": [100.0, 100.0],
        }
    ).to_csv(export_dir / "demo_collated.csv", index=False)
    holdings = tmp_path / "holdings.csv"
    holdings.write_text(
        "ticker,account,current_value\nVFV.TO,TFSA,3000\nVFV.TO,RRSP,1000\n",
        encoding="utf-8",
    )
    config = _write_room_config(
        tmp_path / "config.json", {"account_room": {"TFSA": 200.0}}
    )

    exit_code = cli.main(
        [
            "rebalance",
            "--portfolio",
            "demo",
            "--holdings-csv",
            str(holdings),
            "--new-cash",
            "1000",
            "--export-dir",
            str(export_dir),
            "--config",
            str(config),
            "--allow-fractional",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out
    # $1,000 splits 75/25 by value; the $750 TFSA share is capped at $200.
    assert "\u2500\u2500 TFSA ($750.00) \u2500\u2500" in output
    assert "Unallocated (room or minimum order): $550.00" in output
    assert "Total unallocated: $550.00" in output
    assert (
        "Unallocated"
        not in output.split("\u2500\u2500 RRSP")[1].split("\u2500\u2500")[0]
    )


def test_allocate_subcommand_rejects_invalid_account_room(tmp_path, capsys):
    portfolio = tmp_path / "state.csv"
    portfolio.write_text(
        "ticker,current_value,target_weight,target_account\nA,1000,1.0,TFSA\n",
        encoding="utf-8",
    )
    config = _write_room_config(
        tmp_path / "config.json", {"account_room": {"TFS4": 100.0}}
    )

    exit_code = cli.main(
        [
            "allocate",
            "--portfolio",
            str(portfolio),
            "--amount",
            "1000",
            "--config",
            str(config),
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr().out
    assert output.startswith("Error: Failed to load config")


def test_allocate_subcommand_rejects_missing_config(tmp_path, capsys):
    portfolio = tmp_path / "state.csv"
    portfolio.write_text(
        "ticker,current_value,target_weight\nVFV.TO,1000,1.0\n",
        encoding="utf-8",
    )

    exit_code = cli.main(
        [
            "allocate",
            "--portfolio",
            str(portfolio),
            "--amount",
            "1000",
            "--config",
            str(tmp_path / "missing.json"),
        ]
    )

    assert exit_code == 1
    assert "allocation config file not found" in capsys.readouterr().out
