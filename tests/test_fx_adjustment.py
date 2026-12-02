"""Tests for FX adjustment logic in portfolio optimization.

.. note::

    **Canadian FX Constraint** — All portfolios use CAD as the base currency.
    USD-denominated assets are converted using USDCAD=X exchange rates.
    Rows without FX rate coverage are excluded (never bfilled) to prevent
    lookahead bias — a future exchange rate must not be applied to a
    historical price.

    Foreign withholding tax drag (15% on US dividends in TFSA) is handled
    separately in the tax-location engine, not in FX conversion.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from pysharpe.data.fetcher import align_fx_rates, apply_fx_conversion


def test_apply_fx_conversion_no_conversion_needed(monkeypatch: pytest.MonkeyPatch):
    """Test that no conversion is applied when assets are already in the base currency."""
    import yfinance as yf

    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "CAD"}
    monkeypatch.setattr(yf, "Ticker", lambda _: mock_ticker)

    prices = pd.DataFrame(
        {"AAA": [100.0, 101.0]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )

    adjusted = apply_fx_conversion(prices, base_currency="CAD")

    pd.testing.assert_frame_equal(adjusted, prices)


def test_apply_fx_conversion_with_usd_to_cad(monkeypatch: pytest.MonkeyPatch):
    """Test successful conversion from USD to CAD."""
    import yfinance as yf

    def mock_ticker_init(ticker: str):
        m = MagicMock()
        if ticker == "USD_ASSET":
            m.info = {"currency": "USD"}
        else:
            m.info = {"currency": "CAD"}
        return m

    monkeypatch.setattr(yf, "Ticker", mock_ticker_init)

    # Mock YFinancePriceFetcher
    mock_fetcher = MagicMock()
    # FX rates: 1.35 on Jan 1, 1.36 on Jan 2
    fx_data = pd.DataFrame(
        {"Close": [1.35, 1.36]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )
    mock_fetcher.fetch_history.return_value = fx_data
    monkeypatch.setattr(
        "pysharpe.data.fetcher.YFinancePriceFetcher", lambda: mock_fetcher
    )

    prices = pd.DataFrame(
        {"USD_ASSET": [100.0, 100.0]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )

    adjusted = apply_fx_conversion(prices, base_currency="CAD")

    expected = pd.DataFrame(
        {"USD_ASSET": [135.0, 136.0]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )

    pd.testing.assert_frame_equal(adjusted, expected)


def test_apply_fx_conversion_fails_on_empty_fx(monkeypatch: pytest.MonkeyPatch):
    """Test that ValueError is raised if FX data is empty."""
    import yfinance as yf

    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr(yf, "Ticker", lambda _: mock_ticker)

    mock_fetcher = MagicMock()
    mock_fetcher.fetch_history.return_value = pd.DataFrame()
    monkeypatch.setattr(
        "pysharpe.data.fetcher.YFinancePriceFetcher", lambda: mock_fetcher
    )

    prices = pd.DataFrame(
        {"USD_ASSET": [100.0]},
        index=pd.to_datetime(["2023-01-01"]),
    )

    with pytest.raises(ValueError, match="FX data for USDCAD=X is empty"):
        apply_fx_conversion(prices, base_currency="CAD")


def test_apply_fx_conversion_excludes_rows_with_no_fx_data(
    monkeypatch: pytest.MonkeyPatch,
):
    """Rows where FX data is not yet available must be dropped, not bfilled.

    Using a future rate to convert a historical price (bfill) is lookahead bias.
    The correct fix is to trim the price history to start when FX data exists.
    """
    import yfinance as yf

    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr(yf, "Ticker", lambda _: mock_ticker)

    mock_fetcher = MagicMock()
    # FX data only available from Jan 2 — Jan 1 is genuinely unknown
    fx_data = pd.DataFrame(
        {"Close": [1.35]},
        index=pd.to_datetime(["2023-01-02"]),
    )
    mock_fetcher.fetch_history.return_value = fx_data
    monkeypatch.setattr(
        "pysharpe.data.fetcher.YFinancePriceFetcher", lambda: mock_fetcher
    )

    prices = pd.DataFrame(
        {"USD_ASSET": [100.0, 100.0]},
        index=pd.to_datetime(["2023-01-01", "2023-01-02"]),
    )

    adjusted = apply_fx_conversion(prices, base_currency="CAD")

    # Jan 1 must be excluded — its FX rate was unknown; Jan 2 is converted correctly
    assert pd.Timestamp("2023-01-01") not in adjusted.index, (
        "Jan 1 should be excluded because FX data was not yet available (bfill is lookahead bias)."
    )
    assert pd.Timestamp("2023-01-02") in adjusted.index
    assert adjusted.loc[pd.Timestamp("2023-01-02"), "USD_ASSET"] == pytest.approx(135.0)


def test_apply_fx_conversion_unsorted_prices_preserves_causal_prefix(
    monkeypatch: pytest.MonkeyPatch,
):
    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr("pysharpe.data.fetcher.yf.Ticker", lambda _: mock_ticker)

    fetcher = MagicMock()
    rates = pd.DataFrame(
        {"Close": [1.5, 3.0]},
        index=pd.to_datetime(["2023-01-02", "2023-01-04"]),
    )
    fetcher.fetch_history.side_effect = lambda ticker, **kwargs: rates.loc[
        : kwargs["end"]
    ]
    dates = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03", "2023-01-04"])
    prefix = pd.DataFrame({"USD_ASSET": [100.0] * 3}, index=dates[:3])
    full = pd.DataFrame({"USD_ASSET": [100.0] * 4}, index=dates).iloc[[3, 0, 2, 1]]

    prefix_result = apply_fx_conversion(prefix, fetcher=fetcher)
    full_result = apply_fx_conversion(full, fetcher=fetcher)

    assert list(full_result.index) == list(dates[[3, 2, 1]])
    pd.testing.assert_frame_equal(
        full_result.loc[full_result.index <= dates[2]].sort_index(), prefix_result
    )
    assert full_result.loc[dates[2], "USD_ASSET"] == pytest.approx(150.0)


def test_apply_fx_conversion_trims_to_common_fx_window(monkeypatch: pytest.MonkeyPatch):
    """When two foreign tickers have different FX start dates, the output is trimmed
    to the latest common start — ensuring no row uses a bfilled rate for any ticker."""
    import yfinance as yf

    def mock_ticker_init(ticker: str):
        m = MagicMock()
        m.info = {"currency": "USD"}  # both assets are USD
        return m

    monkeypatch.setattr(yf, "Ticker", mock_ticker_init)

    # Two sequential FX fetches for the same USDCAD=X ticker but with different data windows
    call_count = {"n": 0}

    def mock_fetch(ticker, *, period, interval, start, end):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # First call (for USD_A): FX available Jan 2 and Jan 3
            return pd.DataFrame(
                {"Close": [1.35, 1.36]},
                index=pd.to_datetime(["2023-01-02", "2023-01-03"]),
            )
        else:
            # Second call (for USD_B): FX only available Jan 3
            return pd.DataFrame(
                {"Close": [1.36]},
                index=pd.to_datetime(["2023-01-03"]),
            )

    mock_fetcher = MagicMock()
    mock_fetcher.fetch_history.side_effect = mock_fetch
    monkeypatch.setattr(
        "pysharpe.data.fetcher.YFinancePriceFetcher", lambda: mock_fetcher
    )

    prices = pd.DataFrame(
        {
            "USD_A": [100.0, 100.0, 100.0],
            "USD_B": [200.0, 200.0, 200.0],
        },
        index=pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"]),
    )

    adjusted = apply_fx_conversion(prices, base_currency="CAD")

    # Only Jan 3 is valid for both tickers — Jan 1 and Jan 2 must be excluded
    assert list(adjusted.index) == [pd.Timestamp("2023-01-03")], (
        f"Expected only Jan 3 in output, got {list(adjusted.index)}"
    )
    assert adjusted.loc[pd.Timestamp("2023-01-03"), "USD_A"] == pytest.approx(136.0)
    assert adjusted.loc[pd.Timestamp("2023-01-03"), "USD_B"] == pytest.approx(272.0)


def test_apply_fx_conversion_requests_inclusive_end_date(
    monkeypatch: pytest.MonkeyPatch,
):
    """FX requests advance end date by 1 day so exclusive-end providers include max date."""
    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr("pysharpe.data.fetcher.yf.Ticker", lambda _: mock_ticker)

    captured: dict[str, str | None] = {}
    dates = pd.to_datetime(["2023-01-01", "2023-01-02"])
    fx_df = pd.DataFrame({"Close": [1.35, 1.36]}, index=dates)

    def _fetch(ticker, *, period, interval, start=None, end=None):
        captured["start"] = start
        captured["end"] = end
        # Simulate exclusive-end slicing [start, end)
        return fx_df.loc[(fx_df.index >= start) & (fx_df.index < end)]

    fetcher = MagicMock()
    fetcher.fetch_history.side_effect = _fetch

    prices = pd.DataFrame({"USD_ASSET": [100.0, 100.0]}, index=dates)
    adjusted = apply_fx_conversion(prices, base_currency="CAD", fetcher=fetcher)

    assert captured == {"start": "2023-01-01", "end": "2023-01-03"}
    assert adjusted.loc[dates[1], "USD_ASSET"] == pytest.approx(136.0)


def test_apply_fx_conversion_excludes_stale_fx_beyond_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    """Rows whose carried FX quote exceeds max_fx_staleness_days are excluded."""
    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr("pysharpe.data.fetcher.yf.Ticker", lambda _: mock_ticker)

    dates = pd.to_datetime(
        ["2023-01-01", "2023-01-05", "2023-01-08", "2023-01-09", "2023-01-12"]
    )
    # Last FX quote is 2023-01-01 until 2023-01-12:
    # - 2023-01-05 (+4d) and 2023-01-08 (+7d) are within the 7-day guardrail.
    # - 2023-01-09 (+8d) exceeds the 7-day guardrail and must be excluded.
    # - 2023-01-12 has a fresh quote (0d) and resumes conversion cleanly.
    fx_df = pd.DataFrame(
        {"Close": [1.30, 1.40]},
        index=pd.to_datetime(["2023-01-01", "2023-01-12"]),
    )
    fetcher = MagicMock()
    fetcher.fetch_history.return_value = fx_df

    prices = pd.DataFrame({"USD_ASSET": [100.0] * len(dates)}, index=dates)
    adjusted = apply_fx_conversion(prices, base_currency="CAD", fetcher=fetcher)

    assert list(adjusted.index) == list(
        pd.to_datetime(["2023-01-01", "2023-01-05", "2023-01-08", "2023-01-12"])
    )
    assert adjusted.loc[pd.Timestamp("2023-01-08"), "USD_ASSET"] == pytest.approx(130.0)
    assert adjusted.loc[pd.Timestamp("2023-01-12"), "USD_ASSET"] == pytest.approx(140.0)


def test_apply_fx_conversion_staleness_opt_out_and_validation(
    monkeypatch: pytest.MonkeyPatch,
):
    """Passing max_fx_staleness_days=None allows unbounded carry; negative fails."""
    with pytest.raises(ValueError, match="non-negative"):
        apply_fx_conversion(
            pd.DataFrame({"USD_ASSET": [100.0]}, index=pd.to_datetime(["2023-01-01"])),
            max_fx_staleness_days=-1,
        )

    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr("pysharpe.data.fetcher.yf.Ticker", lambda _: mock_ticker)

    dates = pd.to_datetime(["2023-01-01", "2023-01-15"])
    fx_df = pd.DataFrame({"Close": [1.30]}, index=pd.to_datetime(["2023-01-01"]))
    fetcher = MagicMock()
    fetcher.fetch_history.return_value = fx_df

    prices = pd.DataFrame({"USD_ASSET": [100.0, 100.0]}, index=dates)
    adjusted = apply_fx_conversion(
        prices, base_currency="CAD", fetcher=fetcher, max_fx_staleness_days=None
    )

    assert len(adjusted) == 2
    assert adjusted.loc[pd.Timestamp("2023-01-15"), "USD_ASSET"] == pytest.approx(130.0)


def test_apply_fx_conversion_stale_fx_unsorted_preserves_prefix_invariance(
    monkeypatch: pytest.MonkeyPatch,
):
    """Unsorted rows must compute FX staleness chronologically without lookahead."""
    mock_ticker = MagicMock()
    mock_ticker.info = {"currency": "USD"}
    monkeypatch.setattr("pysharpe.data.fetcher.yf.Ticker", lambda _: mock_ticker)

    dates = pd.to_datetime(["2023-01-01", "2023-01-09", "2023-01-12"])
    rates = pd.DataFrame(
        {"Close": [1.30, 1.40]},
        index=pd.to_datetime(["2023-01-01", "2023-01-12"]),
    )
    fetcher = MagicMock()
    fetcher.fetch_history.side_effect = lambda ticker, **kwargs: rates.loc[
        : kwargs["end"]
    ]

    prefix = pd.DataFrame({"USD_ASSET": [100.0, 100.0]}, index=dates[:2])
    full_unsorted = pd.DataFrame(
        {"USD_ASSET": [100.0, 100.0, 100.0]}, index=dates
    ).iloc[[2, 0, 1]]

    prefix_result = apply_fx_conversion(prefix, fetcher=fetcher)
    full_result = apply_fx_conversion(full_unsorted, fetcher=fetcher)

    assert pd.Timestamp("2023-01-09") not in prefix_result.index
    assert pd.Timestamp("2023-01-09") not in full_result.index
    pd.testing.assert_frame_equal(
        full_result.loc[full_result.index <= dates[1]].sort_index(), prefix_result
    )


def test_align_fx_rates_preserves_intermediate_holiday_quotes():
    """HIGH-5: FX quotes on target exchange holidays must be retained and forward-filled."""
    # Target closed on Jan 3 (e.g. Canadian holiday)
    target_dates = pd.to_datetime(["2023-01-02", "2023-01-04"])
    # FX rates published on Jan 2 (1.30) and Jan 3 (1.35), but not Jan 4
    fx_series = pd.Series(
        [1.30, 1.35],
        index=pd.to_datetime(["2023-01-02", "2023-01-03"]),
    )

    aligned = align_fx_rates(fx_series, target_dates)

    # On Jan 2: 1.30
    assert aligned.loc[pd.Timestamp("2023-01-02")] == pytest.approx(1.30)
    # On Jan 4: must use the latest available rate (1.35 from Jan 3), NOT stale 1.30 from Jan 2
    assert aligned.loc[pd.Timestamp("2023-01-04")] == pytest.approx(1.35)
