from __future__ import annotations

import io
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yfinance

from pysharpe import cli
from pysharpe.config import get_settings
from pysharpe.data.fetcher import YFinancePriceFetcher


def test_cli_pipeline_acceptance_e2e(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    """Offline end-to-end acceptance test for the PySharpe CLI pipeline.

    Executes the standard investment lifecycle hermetically:
        pysharpe optimise -> pysharpe rebalance -> pysharpe allocate

    Guarantees zero network calls and deterministic behavior using synthetic data.
    """

    # -------------------------------------------------------------------------
    # 0. Sockets & Network Guard
    # -------------------------------------------------------------------------
    def _block_connect(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access forbidden in tests")

    monkeypatch.setattr(socket.socket, "connect", _block_connect)

    # -------------------------------------------------------------------------
    # 1. Directory Setup, Cache Isolation & Synthetic Data Preparation
    # -------------------------------------------------------------------------
    port_dir = tmp_path / "portfolios"
    price_dir = tmp_path / "prices"
    export_dir = tmp_path / "exports"
    cache_dir = tmp_path / "cache"
    port_dir.mkdir(parents=True)
    price_dir.mkdir(parents=True)
    export_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    # Isolate data directory & DuckDB write-through cache to tmp_path to avoid
    # polluting repo data/cache/ or relying on ambient uncommitted cache entries.
    monkeypatch.setenv("PYSHARPE_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    request.addfinalizer(get_settings.cache_clear)

    tickers = ["VFV.TO", "VDY.TO", "QQC.TO", "VAB.TO"]
    demo_csv = port_dir / "demo.csv"
    demo_csv.write_text("\n".join(tickers) + "\n", encoding="utf-8")

    # Generate 252 business days of deterministic synthetic prices
    np.random.seed(42)
    dates = pd.bdate_range(end="2026-11-25", periods=252)

    synthetic_frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        daily_returns = np.random.normal(loc=0.0005, scale=0.01, size=len(dates))
        price_path = 100.0 * np.exp(np.cumsum(daily_returns))
        frame = pd.DataFrame(
            {
                "Open": price_path,
                "High": price_path * 1.01,
                "Low": price_path * 0.99,
                "Close": price_path,
                "Volume": 10000,
            },
            index=dates,
        )
        frame.index.name = "Date"
        synthetic_frames[ticker] = frame

    def _mock_fetch_history(
        self: object, ticker: str, **kwargs: object
    ) -> pd.DataFrame:
        if ticker in synthetic_frames:
            return synthetic_frames[ticker]

        # Hermetic synthetic fallback for proxies (e.g. VOO, QQQ, VYM) or FX (USDCAD=X)
        # requested by HistoryLinker during portfolio collation.
        daily_returns = np.random.normal(loc=0.0005, scale=0.01, size=len(dates))
        base = 1.35 if "=X" in ticker else 100.0
        price_path = base * np.exp(np.cumsum(daily_returns))
        frame = pd.DataFrame(
            {
                "Open": price_path,
                "High": price_path * 1.01,
                "Low": price_path * 0.99,
                "Close": price_path,
                "Volume": 10000,
            },
            index=dates,
        )
        frame.index.name = "Date"
        synthetic_frames[ticker] = frame
        return frame

    class MockTicker:
        def __init__(self, ticker: str, session: object = None) -> None:
            self.ticker = ticker
            self.info = {"currency": "CAD"}

        def history(self, **kwargs: object) -> pd.DataFrame:
            return _mock_fetch_history(None, self.ticker, **kwargs)

    monkeypatch.setattr(yfinance, "Ticker", MockTicker)
    monkeypatch.setattr(YFinancePriceFetcher, "fetch_history", _mock_fetch_history)

    # -------------------------------------------------------------------------
    # 2. Phase 1 — pysharpe optimise
    # -------------------------------------------------------------------------
    optimise_exit = cli.main(
        [
            "optimise",
            "--portfolio-dir",
            str(port_dir),
            "--price-dir",
            str(price_dir),
            "--export-dir",
            str(export_dir),
            "--return-model",
            "shrinkage",
            "--base-currency",
            "CAD",
            "--no-plot",
        ]
    )
    assert optimise_exit == 0, f"optimise command failed: {capsys.readouterr().err}"

    # Verify weights artifact
    weights_file = export_dir / "demo_weights.txt"
    assert weights_file.exists(), f"Missing weights artifact: {weights_file}"

    weights_df = pd.read_csv(weights_file)
    assert list(weights_df.columns) == ["ticker", "weight"]
    assert set(weights_df["ticker"]) == set(tickers)
    assert pytest.approx(1.0, abs=1e-4) == float(weights_df["weight"].sum())
    assert (weights_df["weight"] >= 0.0).all()

    # Verify collated price CSV
    collated_file = export_dir / "demo_collated.csv"
    assert collated_file.exists(), f"Missing collated price artifact: {collated_file}"
    collated_df = pd.read_csv(collated_file)
    for ticker in tickers:
        assert ticker in collated_df.columns

    # Verify DuckDB cache was created in isolated tmp_path, not repo root
    isolated_db = cache_dir / "pysharpe_cache.db"
    assert isolated_db.exists(), f"Expected isolated DuckDB cache at {isolated_db}"

    # -------------------------------------------------------------------------
    # 3. Phase 2 — pysharpe rebalance
    # -------------------------------------------------------------------------
    holdings_csv = tmp_path / "holdings.csv"
    holdings_csv.write_text(
        "ticker,shares,price,account_type\n"
        "VFV.TO,50,100.0,NON_REG\n"
        "VDY.TO,100,40.0,NON_REG\n",
        encoding="utf-8",
    )

    rebalance_exit = cli.main(
        [
            "rebalance",
            "--portfolio",
            "demo",
            "--export-dir",
            str(export_dir),
            "--weights",
            str(weights_file),
            "--holdings-csv",
            str(holdings_csv),
            "--new-cash",
            "1000.0",
        ]
    )
    assert rebalance_exit == 0, f"rebalance command failed: {capsys.readouterr().err}"

    rebalance_out = capsys.readouterr().out
    assert "Rebalance plan for demo" in rebalance_out
    assert "New cash: $1,000.00" in rebalance_out
    assert "NON_REG" in rebalance_out
    assert "Buy $" in rebalance_out
    assert "Buy Shares" in rebalance_out

    # -------------------------------------------------------------------------
    # 4. Phase 3 — pysharpe allocate
    # -------------------------------------------------------------------------
    portfolio_state_csv = tmp_path / "portfolio_state.csv"
    weights_map = dict(zip(weights_df["ticker"], weights_df["weight"]))
    current_values = {
        "VFV.TO": 1000.0,
        "VDY.TO": 500.0,
        "QQC.TO": 500.0,
        "VAB.TO": 1000.0,
    }
    state_rows = ["ticker,current_value,target_weight"]
    for ticker in tickers:
        state_rows.append(f"{ticker},{current_values[ticker]},{weights_map[ticker]}")
    portfolio_state_csv.write_text("\n".join(state_rows) + "\n", encoding="utf-8")

    allocate_exit = cli.main(
        [
            "allocate",
            "--portfolio",
            str(portfolio_state_csv),
            "--amount",
            "1000.0",
        ]
    )
    assert allocate_exit == 0, f"allocate command failed: {capsys.readouterr().err}"

    allocate_out = capsys.readouterr().out
    assert "Allocation recommendation for $1,000.00:" in allocate_out

    # Parse and validate tabular output
    lines = [line.strip() for line in allocate_out.strip().splitlines() if line.strip()]
    header_idx = next(
        idx
        for idx, line in enumerate(lines)
        if "ticker" in line and "recommended_allocation" in line
    )
    table_text = "\n".join(lines[header_idx:])
    alloc_df = pd.read_csv(io.StringIO(table_text), sep=r"\s+", thousands=",")

    assert "recommended_allocation" in alloc_df.columns
    assert (alloc_df["recommended_allocation"] >= 0.0).all()
    assert (alloc_df["recommended_allocation"] > 0.0).any()
    assert float(alloc_df["recommended_allocation"].sum()) <= 1000.0 + 1e-5


def test_cli_pipeline_network_guard_blocks_sockets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure socket connection attempts raise RuntimeError when guarded."""

    def _block_connect(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access forbidden in tests")

    monkeypatch.setattr(socket.socket, "connect", _block_connect)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    with pytest.raises(RuntimeError, match="Network access forbidden in tests"):
        sock.connect(("1.1.1.1", 80))
    sock.close()
