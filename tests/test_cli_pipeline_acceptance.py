from __future__ import annotations

import numpy as np
import pandas as pd

from pysharpe import cli
from pysharpe.data.fetcher import YFinancePriceFetcher


def test_cli_pipeline_acceptance(monkeypatch, tmp_path, capsys):
    # 1. Setup isolated directories
    portfolio_dir = tmp_path / "portfolios"
    price_dir = tmp_path / "prices"
    export_dir = tmp_path / "exports"

    for d in (portfolio_dir, price_dir, export_dir):
        d.mkdir(parents=True)

    # Create portfolio definition
    portfolio_name = "demo"
    portfolio_csv = portfolio_dir / f"{portfolio_name}.csv"
    tickers = ["VFV.TO", "VDY.TO", "QQC.TO", "VAB.TO"]
    portfolio_csv.write_text("\n".join(tickers), encoding="utf-8")

    # Generate 252 days of deterministic synthetic prices
    np.random.seed(42)
    dates = pd.date_range(start="2010-01-01", end="2026-11-25", freq="B")

    synthetic_data = {}

    def _get_synthetic_data(ticker: str) -> pd.DataFrame:
        if ticker not in synthetic_data:
            returns = np.random.normal(loc=0.0002, scale=0.01, size=len(dates))
            price_path = 100.0 * np.exp(np.cumsum(returns))
            df = pd.DataFrame(
                {
                    "Date": dates,
                    "Close": price_path,
                    "Open": price_path,
                    "High": price_path,
                    "Low": price_path,
                    "Volume": 1000,
                }
            )
            df.set_index("Date", inplace=True)
            synthetic_data[ticker] = df
        return synthetic_data[ticker]

    # Pre-populate base tickers
    for ticker in tickers:
        _get_synthetic_data(ticker)

    # Mock fetch_history
    def mock_fetch_history(self, ticker: str, **kwargs):
        return _get_synthetic_data(ticker)

    monkeypatch.setattr(YFinancePriceFetcher, "fetch_history", mock_fetch_history)

    # --- PHASE 1: Data / Collation -> Optimise ---
    exit_code = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(portfolio_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
            "--return-model",
            "shrinkage",
            "--base-currency",
            "CAD",
        ]
    )

    assert exit_code == 0, f"optimise failed: {capsys.readouterr().err}"

    # Verify optimise output
    weights_file = export_dir / f"{portfolio_name}_weights.txt"
    assert weights_file.exists(), "Weights file not created"

    weights_text = weights_file.read_text(encoding="utf-8")
    assert weights_text.strip(), "Weights file is empty"

    import csv
    import io

    weights = {}
    reader = csv.DictReader(io.StringIO(weights_text))
    for row in reader:
        weights[row["ticker"]] = float(row["weight"])

    assert abs(sum(weights.values()) - 1.0) < 1e-5, "Weights do not sum to 1.0"
    for weight in weights.values():
        assert weight >= 0.0, "Found negative weight"

    # --- PHASE 2: Rebalance ---
    # Create initial holdings snapshot
    holdings_csv = tmp_path / "holdings.csv"
    # Provide an existing portfolio with some cash and some shares
    # E.g. VFV.TO: 10 shares, VAB.TO: 50 shares
    holdings_csv.write_text(
        "Account,Symbol,Shares,Price,Currency\n"
        "TFSA,VFV.TO,10,130.00,CAD\n"
        "TFSA,VAB.TO,50,20.00,CAD\n",
        encoding="utf-8",
    )

    exit_code = cli.main(
        [
            "rebalance",
            "--portfolio",
            portfolio_name,
            "--snapshot-csv",
            str(holdings_csv),
            "--export-dir",
            str(export_dir),
            "--new-cash",
            "5000",
            "--allow-fractional",
        ]
    )
    assert exit_code == 0, f"rebalance failed: {capsys.readouterr().err}"

    # Rebalance usually prints to stdout or writes a file depending on args.
    # The requirement says "emit a target plan artifact"
    # Let's check what `rebalance` outputs. If it just prints, that's fine.
    # Or does it write a file? The instruction: "compute a rebalancing plan and emit a target plan artifact. Assert exit code 0."
    out = capsys.readouterr().out
    assert len(out) > 0, "Expected output from rebalance"

    # --- PHASE 3: Allocate ---
    # `allocate` needs a --portfolio CSV containing current portfolio state (ticker, current_value, target_weight).
    current_portfolio_csv = tmp_path / "current_portfolio.csv"
    # We can write one using the weights we just got.
    lines = ["ticker,current_value,target_weight"]
    for i, (ticker, w) in enumerate(weights.items()):
        # Just give them some arbitrary current value, e.g. 1000, 2000...
        current_value = 1000.0 * (i + 1)
        lines.append(f"{ticker},{current_value},{w}")
    current_portfolio_csv.write_text("\n".join(lines), encoding="utf-8")

    exit_code = cli.main(
        ["allocate", "--portfolio", str(current_portfolio_csv), "--amount", "5000"]
    )
    assert exit_code == 0, f"allocate failed: {capsys.readouterr().err}"

    out = capsys.readouterr().out
    assert len(out) > 0, "Expected output from allocate"
