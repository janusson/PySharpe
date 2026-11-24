"""Regression tests for Worker 4 (Software Reliability) verified defects.

Defect 1: DuckDB price cache schema mutation, fabricated 0.0s, and unnamed index crash.
Defect 2: Silent FX conversion bypass and leaked network call in apply_fx_conversion.
Defect 3: Public API registration inconsistencies, duplicate __all__, and missing core symbols.
"""

from __future__ import annotations

from collections import Counter
from unittest.mock import patch

import pandas as pd
import pytest

import pysharpe
from pysharpe.data.fetcher import (
    DuckDBCachedPriceFetcher,
    PriceFetcher,
    apply_fx_conversion,
)
from pysharpe.metrics import cagr as metrics_cagr
from pysharpe.metrics import maximum_drawdown as metrics_mdd
from pysharpe.optimization.base import PortfolioOptimizer as OptBase


class _SimpleCloseOnlyFetcher(PriceFetcher):
    def __init__(self, *, named_index: bool = False) -> None:
        self.call_count = 0
        self.named_index = named_index

    def fetch_history(
        self,
        ticker: str,
        *,
        period: str,
        interval: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        self.call_count += 1
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        if self.named_index:
            idx.name = "Date"
        df = pd.DataFrame({"Close": [10.0, 11.0, 12.0]}, index=idx)
        return df


class _MockFxFetcher(PriceFetcher):
    def fetch_history(
        self,
        ticker: str,
        *,
        period: str,
        interval: str,
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
        return pd.DataFrame({"Close": [1.35, 1.35, 1.35]}, index=idx)


# ===========================================================================
# Defect 1: DuckDBCachedPriceFetcher tests
# ===========================================================================


def test_duckdb_cache_unnamed_index_does_not_crash(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """An unnamed DatetimeIndex must not fail on INSERT with ConversionException."""
    db_file = str(tmp_path / "cache_unnamed.db")
    fetcher = DuckDBCachedPriceFetcher(
        _SimpleCloseOnlyFetcher(named_index=False), db_path=db_file
    )

    # Miss
    df1 = fetcher.fetch_history("TEST", period="1y", interval="1d")
    assert len(df1) == 3
    assert df1.index.name is None

    # Hit
    df2 = fetcher.fetch_history("TEST", period="1y", interval="1d")
    assert len(df2) == 3
    assert df2.index.name is None
    pd.testing.assert_frame_equal(df1, df2, check_freq=False)


def test_duckdb_cache_preserves_schema_without_fabricated_zeros(
    tmp_path: pytest.TempPathFactory,
) -> None:
    """A cache hit must return only the original columns and never fabricated 0.0s."""
    db_file = str(tmp_path / "cache_schema.db")
    inner = _SimpleCloseOnlyFetcher(named_index=True)
    fetcher = DuckDBCachedPriceFetcher(inner, db_path=db_file)

    # Cache miss
    df_miss = fetcher.fetch_history("XYZ", period="1mo", interval="1d")
    assert inner.call_count == 1
    assert list(df_miss.columns) == ["Close"]
    assert "Open" not in df_miss.columns

    # Cache hit
    df_hit = fetcher.fetch_history("XYZ", period="1mo", interval="1d")
    assert inner.call_count == 1
    assert list(df_hit.columns) == ["Close"]
    assert "Open" not in df_hit.columns
    pd.testing.assert_frame_equal(df_miss, df_hit, check_freq=False)


def test_duckdb_cache_memory_database_persists_across_calls() -> None:
    """:memory: database should remain accessible for multiple queries on the same instance."""
    inner = _SimpleCloseOnlyFetcher(named_index=True)
    fetcher = DuckDBCachedPriceFetcher(inner, db_path=":memory:")

    df1 = fetcher.fetch_history("MEM", period="1mo", interval="1d")
    assert inner.call_count == 1

    df2 = fetcher.fetch_history("MEM", period="1mo", interval="1d")
    assert inner.call_count == 1  # Hit without catalog error
    pd.testing.assert_frame_equal(df1, df2, check_freq=False)


# ===========================================================================
# Defect 2: apply_fx_conversion tests
# ===========================================================================


def test_apply_fx_conversion_offline_us_ticker_converts_correctly() -> None:
    """US asset VOO must not silently default to 1:1 CAD when network fails."""
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"VOO": [100.0, 100.0, 100.0]}, index=idx)

    with patch(
        "pysharpe.data.fetcher.yf.Ticker", side_effect=ConnectionError("Offline")
    ):
        converted = apply_fx_conversion(
            prices, base_currency="CAD", fetcher=_MockFxFetcher()
        )

    # Converted using 1.35 USDCAD rate -> 135.0 CAD
    assert pytest.approx(converted["VOO"].iloc[0], rel=1e-4) == 135.0


def test_apply_fx_conversion_canadian_suffix_offline_skips_conversion() -> None:
    """Canadian-suffixed ticker (.TO) resolves to CAD offline and requires no FX adjustment."""
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"VFV.TO": [100.0, 102.0, 104.0]}, index=idx)

    with patch(
        "pysharpe.data.fetcher.yf.Ticker",
        side_effect=AssertionError("Network accessed!"),
    ):
        converted = apply_fx_conversion(
            prices, base_currency="CAD", fetcher=_MockFxFetcher()
        )

    pd.testing.assert_frame_equal(converted, prices)


def test_apply_fx_conversion_unknown_ticker_offline_fails_closed() -> None:
    """An unknown non-CAD ticker must fail closed rather than silently assuming CAD."""
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"UNKNOWN.L": [50.0, 51.0, 52.0]}, index=idx)

    with patch(
        "pysharpe.data.fetcher.yf.Ticker", side_effect=ConnectionError("Offline")
    ):
        with pytest.raises(ValueError, match="Could not determine currency"):
            apply_fx_conversion(prices, base_currency="CAD", fetcher=_MockFxFetcher())


# ===========================================================================
# Defect 3: Public API registration tests
# ===========================================================================


def test_pysharpe_all_has_no_duplicates() -> None:
    """pysharpe.__all__ must not contain duplicate symbols."""
    duplicates = [sym for sym, count in Counter(pysharpe.__all__).items() if count > 1]
    assert not duplicates, f"Found duplicate exports in __all__: {duplicates}"


def test_pysharpe_advertises_and_resolves_all_public_symbols() -> None:
    """Every symbol in pysharpe.__all__ must be resolvable via getattr without error."""
    for symbol in pysharpe.__all__:
        assert hasattr(pysharpe, symbol), (
            f"pysharpe missing advertised symbol: {symbol}"
        )


def test_pysharpe_exports_missing_core_symbols() -> None:
    """cagr, maximum_drawdown, and PortfolioOptimizer must be importable from top-level pysharpe."""
    assert pysharpe.cagr is metrics_cagr
    assert pysharpe.maximum_drawdown is metrics_mdd
    assert pysharpe.PortfolioOptimizer is OptBase
