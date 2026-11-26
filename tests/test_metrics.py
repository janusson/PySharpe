"""Unit tests for the metrics helper module.

.. note::

    **Canadian Investment Context** — All metrics (Sharpe, Sortino, CAGR,
    maximum drawdown, etc.) are computed on CAD-denominated price series.
    Risk-free rate defaults to Canadian government bond yields.  Returns
    are annualized using 252 trading days (North American convention).
"""

from __future__ import annotations

from math import isfinite, log
from statistics import stdev

import numpy as np
import pandas as pd
import pytest

from pysharpe.metrics import (
    annualize_return,
    annualize_volatility,
    cagr,
    calmar_ratio,
    compute_realized_volatility,
    compute_returns,
    expected_return,
    max_drawdown_duration,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)


def test_compute_returns_simple_series(sample_price_series):
    returns = compute_returns(sample_price_series)
    assert isinstance(returns, pd.Series)
    assert len(returns) == len(sample_price_series) - 1
    np.testing.assert_allclose(
        returns.iloc[:3].to_numpy(dtype=float),
        np.array([0.02, -0.00980392, 0.01980198]),
        rtol=1e-6,
    )


def test_compute_returns_log_matches_manual(sample_price_series):
    log_returns = compute_returns(sample_price_series, method="log")
    manual = np.log(
        sample_price_series.iloc[1:].values / sample_price_series.iloc[:-1].values
    )
    np.testing.assert_allclose(log_returns.to_numpy(dtype=float), manual, rtol=1e-9)


def test_compute_returns_validates_method(sample_price_series):
    with pytest.raises(ValueError):
        compute_returns(sample_price_series, method="bogus")


def _adjacent_return_reference(prices: pd.Series, method: str) -> pd.Series:
    """Scalar oracle using only adjacent original observations, with no filling."""
    values = [np.nan]
    for previous, current in zip(prices.iloc[:-1], prices.iloc[1:], strict=True):
        if not (isfinite(previous) and isfinite(current)):
            values.append(np.nan)
        elif method == "simple":
            values.append(current / previous - 1.0)
        else:
            values.append(log(current / previous))
    return pd.Series(values, index=prices.index, name=prices.name)


@pytest.mark.parametrize("method", ["simple", "log"])
@pytest.mark.parametrize("dropna", [False, True])
@pytest.mark.parametrize("as_frame", [False, True])
def test_compute_returns_preserves_price_gaps(method, dropna, as_frame):
    prices = pd.Series(
        [np.nan, 100.0, np.nan, np.nan, 110.0, 99.0, 108.9, np.nan],
        index=pd.date_range("2024-01-01", periods=8, freq="B"),
        name="VFV.TO",
    )
    original = prices.copy()
    expected = _adjacent_return_reference(prices, method)
    if dropna:
        expected = expected.dropna()

    actual = compute_returns(
        prices.to_frame() if as_frame else prices, method=method, dropna=dropna
    )

    if as_frame:
        pd.testing.assert_frame_equal(actual, expected.to_frame())
    else:
        pd.testing.assert_series_equal(actual, expected)
    pd.testing.assert_series_equal(prices, original)


@pytest.mark.parametrize("method", ["simple", "log"])
def test_compute_returns_is_independent_of_other_assets(method):
    prices = pd.Series(
        [100.0, np.nan, 110.0, 99.0, 108.9],
        index=pd.date_range("2024-01-01", periods=5, freq="B"),
        name="VFV.TO",
    )
    expected = _adjacent_return_reference(prices, method)
    joint = prices.to_frame().assign(**{"VCN.TO": 100.0})

    alone = compute_returns(prices, method=method, dropna=False)
    together = compute_returns(joint, method=method, dropna=False)

    pd.testing.assert_series_equal(together["VFV.TO"], expected)
    pd.testing.assert_series_equal(alone, expected)


@pytest.mark.parametrize("method", ["simple", "log"])
@pytest.mark.parametrize("dropna", [False, True])
@pytest.mark.parametrize("duplicate_index", [False, True])
def test_compute_returns_sparse_frame_matches_reference(
    method, dropna, duplicate_index
):
    rng = np.random.default_rng(20261017)
    values = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, (32, 4)), axis=0))
    values[rng.random(values.shape) < 0.25] = np.nan
    values[[5, 17], :] = np.nan  # Include whole-frame gaps among partial gaps.
    dates = pd.date_range("2024-01-01", periods=32, freq="B")
    if duplicate_index:
        dates = dates[:16].repeat(2)
    prices = pd.DataFrame(
        values, index=dates, columns=["VFV.TO", "VCN.TO", "VIU.TO", "VEE.TO"]
    )
    original = prices.copy(deep=True)
    expected = pd.concat(
        [_adjacent_return_reference(prices[column], method) for column in prices],
        axis=1,
    )
    if dropna:
        expected = expected.dropna(how="all")

    actual = compute_returns(prices, method=method, dropna=dropna)

    pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(prices, original)


@pytest.mark.parametrize("method", ["simple", "log"])
@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf, "invalid"])
def test_compute_returns_treats_invalid_prices_as_gaps(method, missing):
    prices = pd.Series([100.0, missing, 110.0, 121.0], name="VFV.TO")
    finite_reference = pd.Series([100.0, np.nan, 110.0, 121.0], name="VFV.TO")

    actual = compute_returns(prices, method=method, dropna=False)

    pd.testing.assert_series_equal(
        actual, _adjacent_return_reference(finite_reference, method)
    )


@pytest.mark.parametrize("method", ["simple", "log"])
def test_compute_returns_without_adjacent_coverage_is_empty(method):
    prices = pd.Series([100.0, np.nan, 121.0], name="VFV.TO")

    actual = compute_returns(prices, method=method)

    pd.testing.assert_series_equal(actual, prices.iloc[:0])


@pytest.mark.parametrize("method", ["simple", "log"])
def test_compute_returns_rejects_fully_missing_input(method):
    with pytest.raises(ValueError, match="at least one finite observation"):
        compute_returns(pd.Series([np.nan, np.nan]), method=method, dropna=False)


def test_realized_volatility_preserves_gaps_and_recovers_after_coverage():
    prices = pd.Series(
        [100.0, 101.0, np.nan, 102.0, 104.0, 103.0],
        index=pd.date_range("2024-01-01", periods=6, freq="B"),
        name="VFV.TO",
    )
    # The final two log returns are the first complete two-period window
    # following the gap. No rolling window may bridge the missing observation.
    final_volatility = stdev([log(104.0 / 102.0), log(103.0 / 104.0)]) * np.sqrt(252)
    expected = pd.Series(
        [np.nan] * 5 + [final_volatility], index=prices.index, name=prices.name
    )

    actual = compute_realized_volatility(prices, window=2)

    pd.testing.assert_series_equal(actual, expected)


def test_compute_returns_missing_endpoint_does_not_fabricate_zero():
    """Missing price observations must yield NaN returns, never fabricated 0.0."""
    prices = pd.Series([100.0, np.nan, 110.0], dtype=float)
    simple = compute_returns(prices, method="simple", dropna=False)
    log_ret = compute_returns(prices, method="log", dropna=False)

    assert simple.isna().all()
    assert log_ret.isna().all()


def test_compute_returns_prefix_invariant_on_gaps():
    """Appending future prices must not change earlier return values across gaps."""
    short = pd.Series([100.0, 105.0, np.nan, 110.0], dtype=float)
    extended = pd.Series([100.0, 105.0, np.nan, 110.0, 115.0], dtype=float)

    pd.testing.assert_series_equal(
        compute_returns(short, method="simple", dropna=False),
        compute_returns(extended, method="simple", dropna=False).iloc[: len(short)],
    )


def test_annualize_return_series(sample_price_series):
    returns = compute_returns(sample_price_series)
    result = annualize_return(returns, periods_per_year=252)
    manual = (1 + returns).prod() ** (252 / len(returns)) - 1
    assert pytest.approx(manual, rel=1e-9) == result


def test_annualize_return_dataframe(sample_price_frame):
    returns = compute_returns(sample_price_frame)
    result = annualize_return(returns, periods_per_year=252)
    assert isinstance(result, pd.Series)
    assert set(result.index) == {"AAA", "BBB", "CCC"}


def test_annualize_volatility_requires_samples(sample_price_series):
    with pytest.raises(ValueError):
        annualize_volatility(sample_price_series.iloc[:1])


def test_expected_return_matches_mean(sample_price_frame):
    returns = compute_returns(sample_price_frame)
    observed = expected_return(returns, periods_per_year=252)
    manual = returns.mean() * 252
    pd.testing.assert_series_equal(observed, manual)


def test_sharpe_ratio_handles_risk_free_rate(sample_price_series):
    returns = compute_returns(sample_price_series)
    sharpe = sharpe_ratio(returns, risk_free_rate=0.02, periods_per_year=252)
    ann_return = expected_return(returns, periods_per_year=252)
    ann_vol = annualize_volatility(returns, periods_per_year=252)
    expected = (ann_return - 0.02) / ann_vol
    assert pytest.approx(expected, rel=1e-9) == sharpe

    geo_sharpe = sharpe_ratio(
        returns,
        risk_free_rate=0.02,
        periods_per_year=252,
        return_method="geometric",
    )
    geo_return = annualize_return(returns, periods_per_year=252)
    assert pytest.approx((geo_return - 0.02) / ann_vol, rel=1e-9) == geo_sharpe


def test_sharpe_ratio_zero_mean_symmetric_is_zero():
    """Arithmetic default gives exact zero Sharpe for a zero-mean symmetric stream."""
    returns = pd.Series([0.1, -0.1])
    assert sharpe_ratio(
        returns, risk_free_rate=0.0, periods_per_year=2
    ) == pytest.approx(0.0, abs=1e-12)
    assert (
        sharpe_ratio(
            returns,
            risk_free_rate=0.0,
            periods_per_year=2,
            return_method="geometric",
        )
        < 0.0
    )


def test_sharpe_ratio_dataframe_and_invalid_method():
    returns = pd.DataFrame(
        {"A": [0.02, 0.0, 0.01, -0.01], "B": [0.01, 0.02, -0.01, 0.0]}
    )
    result = sharpe_ratio(returns, risk_free_rate=0.02, periods_per_year=12)
    assert isinstance(result, pd.Series)
    for col in returns.columns:
        assert result[col] == pytest.approx(
            sharpe_ratio(returns[col], risk_free_rate=0.02, periods_per_year=12)
        )

    with pytest.raises(ValueError, match="Unsupported return_method"):
        sharpe_ratio(returns, return_method="cagr")  # type: ignore[arg-type]


def test_sharpe_ratio_raises_when_vol_zero():
    returns = pd.Series([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sharpe_ratio(returns)


def test_sharpe_ratio_zero_vol_handles_non_string_column_names():
    returns = pd.DataFrame({0: [0.01, -0.02, 0.03], 1: [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="1"):
        sharpe_ratio(returns)


def test_compute_realized_volatility_matches_manual(sample_price_series):
    window = 5
    result = compute_realized_volatility(
        sample_price_series, window=window, periods_per_year=252
    )

    # Manual calculation
    log_returns = np.log(sample_price_series / sample_price_series.shift(1))
    manual = log_returns.rolling(window=window).std() * np.sqrt(252)

    pd.testing.assert_series_equal(result, manual)


def test_compute_realized_volatility_validates_window(sample_price_series):
    with pytest.raises(ValueError):
        compute_realized_volatility(sample_price_series, window=1)


# ---------------------------------------------------------------------------
# CAGR
# ---------------------------------------------------------------------------


def test_cagr_positive_growth():
    """CAGR for a steadily growing 5-year portfolio."""
    dates = pd.date_range("2020-01-01", periods=5 * 252, freq="B")
    # 7% annual growth = daily return of ~1.07^(1/252) - 1
    daily_r = (1.07 ** (1 / 252)) - 1
    values = 100 * (1 + daily_r) ** np.arange(len(dates))
    series = pd.Series(values, index=dates)

    result = cagr(series)
    assert 0.065 < result < 0.075, f"Expected ~7%, got {result:.4f}"


def test_cagr_negative_growth():
    """CAGR for a declining portfolio."""
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    daily_r = (0.95 ** (1 / 252)) - 1  # -5% annual decline
    values = 100 * (1 + daily_r) ** np.arange(len(dates))
    series = pd.Series(values, index=dates)

    result = cagr(series)
    assert -0.06 < result < -0.04, f"Expected ~-5%, got {result:.4f}"


def test_cagr_flattens_to_zero():
    """When start and end values are identical, CAGR is zero."""
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    series = pd.Series([100.0] * 100, index=dates)

    assert cagr(series) == pytest.approx(0.0, abs=1e-12)


def test_cagr_empty_returns_zero():
    """Empty series returns 0.0."""
    series = pd.Series([], dtype=float)
    assert cagr(series) == 0.0


def test_cagr_single_day_zero():
    """Single-day series returns 0.0."""
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    series = pd.Series([100.0], index=dates)
    assert cagr(series) == 0.0


def test_cagr_requires_datetime_index():
    """CAGR raises TypeError for non-DatetimeIndex."""
    series = pd.Series([100, 105, 110])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        cagr(series)


def test_cagr_requires_positive_start():
    """CAGR raises ValueError when initial value ≤ 0."""
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    series = pd.Series([0.0, 10.0, 20.0], index=dates)
    with pytest.raises(ValueError, match="positive"):
        cagr(series)


def test_cagr_precision_with_exact_doubling():
    """Exact 2× over 1 year should give 100% CAGR."""
    dates = pd.date_range("2020-01-01", "2021-01-01", freq="B")
    # Linear interpolation from 100 to 200 over 252 trading days
    values = np.linspace(100, 200, len(dates))
    series = pd.Series(values, index=dates)

    result = cagr(series)
    # With linear growth, geometric return is approximately 2^(1/1) - 1 = 1.0
    # But the exact depends on the path. Let's approximate.
    assert 0.95 < result < 1.05, f"Expected ~100%, got {result:.4f}"


# ---------------------------------------------------------------------------
# Maximum Drawdown
# ---------------------------------------------------------------------------


def test_maximum_drawdown_negative():
    """Maximum drawdown returns a negative value for a declining series."""
    series = pd.Series([100, 95, 90, 85, 100])
    result = maximum_drawdown(series)
    # Peak is 100, trough is 85 → (85-100)/100 = -0.15
    assert result == pytest.approx(-0.15, abs=1e-10)


def test_maximum_drawdown_rising():
    """Continuously rising series has zero drawdown."""
    series = pd.Series([100, 101, 102, 103, 104])
    result = maximum_drawdown(series)
    assert result == 0.0


def test_maximum_drawdown_empty():
    """Empty series returns 0.0."""
    assert maximum_drawdown(pd.Series([], dtype=float)) == 0.0


def test_maximum_drawdown_multiple_peaks():
    """MDD correctly identifies the deepest drawdown across multiple peaks."""
    # Peak at 100 → trough at 70 (-30%), returns to 90 → trough at 50 (-44% from peak 90)
    # But the deepest is from 100 to 70: (70-100)/100 = -0.30
    series = pd.Series([100, 95, 70, 90, 80, 50, 95])
    result = maximum_drawdown(series)
    # Peak = 100, trough = 50 → (50-100)/100 = -0.50
    assert result == pytest.approx(-0.50, abs=1e-10)


def test_maximum_drawdown_recovery_then_bigger_drawdown():
    """After recovery to new high, a bigger drawdown is captured."""
    # 100 → 90 (-10%), back to 110 (new peak), then to 60 (-45.45%)
    series = pd.Series([100, 90, 110, 60, 110])
    # deepest: from 110 to 60 = (60-110)/110 = -0.4545...
    result = maximum_drawdown(series)
    assert result == pytest.approx(-0.454545, abs=1e-5)


def test_maximum_drawdown_single_value():
    """Single value has no drawdown."""
    series = pd.Series([100.0])
    assert maximum_drawdown(series) == 0.0


def test_maximum_drawdown_returns_float():
    """Result is a Python float, not numpy scalar."""
    series = pd.Series([100, 95, 90])
    result = maximum_drawdown(series)
    assert isinstance(result, float)


# ---------------------------------------------------------------------------
# Sortino Ratio
# ---------------------------------------------------------------------------


def test_sortino_ratio_positive_series():
    """Sortino of a return stream with mostly positive but some negative returns."""
    returns = pd.Series([0.01, 0.02, -0.005, 0.015, 0.01, -0.002, 0.03])
    result = sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    # CAGR should be positive, ratio > 0
    assert result > 0, f"Sortino should be positive for positive skew, got {result}"


def test_sortino_ratio_negative_series():
    """Sortino of a consistently negative return stream."""
    returns = pd.Series([-0.01, -0.02, -0.015, -0.01, -0.005])
    result = sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    assert result < 0, "Sortino should be negative for negative returns"


def test_sortino_ratio_handles_risk_free_rate():
    """Sortino ratio deducts risk-free rate from annualised return."""
    returns = pd.Series([0.01, 0.02, -0.005, 0.015, 0.01])
    rfr = 0.02  # 2% annual risk-free rate

    result = sortino_ratio(returns, risk_free_rate=rfr, periods_per_year=252)
    # Deducting RFR should reduce the ratio compared to RFR=0
    result_zero_rfr = sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    assert result < result_zero_rfr, (
        "Sortino with RFR should be lower than Sortino without RFR"
    )


def test_sortino_ratio_raises_on_zero_downside_deviation():
    """Sortino is undefined when all returns exceed the target."""
    returns = pd.Series([0.01, 0.02, 0.03, 0.04])
    with pytest.raises(ValueError, match="Downside deviation is zero"):
        sortino_ratio(returns, target_return=-1.0)  # No returns below target


def test_sortino_ratio_vs_sharpe_for_symmetric_returns():
    """For symmetric returns, Sortino ≈ Sharpe (same denominator)."""
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.001, 0.02, 252))

    shp = sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    srt = sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=252)

    # With symmetric returns and target=0, Sortino ≈ Sharpe
    # They won't be exactly equal due to downside vs total deviation
    assert abs(shp - srt) < 0.5, (
        f"Sortino ({srt:.4f}) should be close to Sharpe ({shp:.4f}) for symmetric returns"
    )


def test_sortino_ratio_larger_than_sharpe_for_asymmetric_upside():
    """Sortino > Sharpe when upside volatility dominates downside."""
    rng = np.random.default_rng(42)
    base = rng.normal(0.0002, 0.02, 120)
    # Rare, large upside moves: positive skew with a small mean.
    upside_spikes = np.where(rng.random(120) < 0.10, 0.04, 0.0)
    returns = pd.Series(base + upside_spikes)

    shp = sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=12)
    srt = sortino_ratio(returns, risk_free_rate=0.0, periods_per_year=12)

    assert srt > shp, (
        f"Sortino ({srt:.4f}) should exceed Sharpe ({shp:.4f}) with asymmetric upside"
    )


def test_sortino_ratio_with_target_return():
    """Sortino with a non-zero target return."""
    returns = pd.Series([0.01, 0.02, -0.005, 0.0, 0.03])
    # With a target above 0, more returns are "downside"
    result_low_target = sortino_ratio(returns, target_return=0.0, periods_per_year=252)
    # With target=0.02, the -0.005 and 0.0 are downside; downside deviation increases
    result_high_target = sortino_ratio(
        returns, target_return=0.02, periods_per_year=252
    )

    # Higher target → more downside → lower Sortino (for same numerator)
    assert result_high_target < result_low_target, (
        "Higher target return should reduce Sortino ratio"
    )


def test_sortino_ratio_dataframe():
    """Sortino ratio works with DataFrame input."""
    rng = np.random.default_rng(77)
    returns = pd.DataFrame(
        {
            "A": rng.normal(0.001, 0.02, 100),
            "B": rng.normal(0.0005, 0.01, 100),
        }
    )
    result = sortino_ratio(returns, periods_per_year=252)
    assert isinstance(result, pd.Series)
    assert set(result.index) == {"A", "B"}


def test_sortino_ratio_raises_on_zero_vol_specific_column():
    """If any column has zero downside deviation, raises ValueError."""
    returns = pd.DataFrame(
        {
            "A": [0.01, 0.02, 0.03],  # All positive — zero downside
            "B": [0.01, -0.02, 0.03],
        }
    )
    with pytest.raises(ValueError, match="Downside deviation is zero"):
        sortino_ratio(returns, target_return=-1.0, periods_per_year=252)


# -- Known-answer tests for the Sortino definition ---------------------------


def test_sortino_ratio_zero_mean_symmetric_is_zero():
    """A zero-mean stream has zero excess return over a zero MAR.

    Regression for the geometric numerator, which returned -0.1 here.
    """
    returns = pd.Series([0.1, -0.1])
    result = sortino_ratio(returns, periods_per_year=2)
    assert result == pytest.approx(0.0, abs=1e-12)


def test_sortino_ratio_matches_downside_moment_definition():
    """Numerator and denominator use one MAR, independently recomputed."""
    rng = np.random.default_rng(11)
    values = rng.normal(0.0004, 0.012, 60)
    returns = pd.Series(values)

    risk_free_rate = 0.03
    target_return = 0.0002
    periods_per_year = 12
    mar = target_return + risk_free_rate / periods_per_year

    expected_excess = (values.mean() - mar) * periods_per_year
    expected_downside = np.sqrt(np.mean(np.minimum(values - mar, 0.0) ** 2))
    expected = expected_excess / (expected_downside * np.sqrt(periods_per_year))

    result = sortino_ratio(
        returns,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        target_return=target_return,
    )
    assert result == pytest.approx(expected)


def test_sortino_ratio_hand_computed_known_answer():
    """Hand-computed value: (mean - MAR)/DD * sqrt(p) with MAR = 0.

    Returns [0.02, -0.01, 0.03], periods_per_year=1:
    mean = 0.04/3, DD = sqrt(0.01**2/3) = 0.01/sqrt(3), so the ratio is
    (0.04/3) / (0.01/sqrt(3)) = 4/sqrt(3) * sqrt(1).
    """
    returns = pd.Series([0.02, -0.01, 0.03])
    result = sortino_ratio(returns, periods_per_year=1)
    assert result == pytest.approx(4 / np.sqrt(3))


def test_sortino_ratio_annualises_by_sqrt_frequency():
    """The same periodic ratio scales with sqrt(periods_per_year)."""
    returns = pd.Series([0.02, -0.01, 0.03])
    monthly = sortino_ratio(returns, periods_per_year=12)
    daily = sortino_ratio(returns, periods_per_year=252)
    assert monthly / daily == pytest.approx(np.sqrt(12 / 252))
    assert monthly == pytest.approx(8.0)


def test_sortino_ratio_nonzero_mar_shifts_numerator_and_denominator():
    """A MAR above every return drives both legs of the ratio.

    Returns [0.01, 0.03], MAR 0.02, periods_per_year=1:
    mean equals the MAR so the excess return is zero.
    """
    returns = pd.Series([0.01, 0.03])
    assert sortino_ratio(returns, target_return=0.02, periods_per_year=1) == (
        pytest.approx(0.0)
    )

    # Returns [0.04, 0.00], MAR 0.01: excess = 0.01, DD = sqrt(0.01**2/2).
    returns = pd.Series([0.04, 0.00])
    result = sortino_ratio(returns, target_return=0.01, periods_per_year=1)
    expected = 0.01 / np.sqrt(0.01**2 / 2)
    assert result == pytest.approx(expected)
    assert result == pytest.approx(np.sqrt(2))


def test_sortino_ratio_converts_risk_free_rate_to_periodic_mar():
    """A 2% annual rate over two periods is a 1% periodic MAR.

    Returns [0.10, -0.10] with MAR 0.01: excess = -0.01, downside values
    [0, -0.11], so DD = 0.11/sqrt(2) and the ratio is -2/11 * sqrt(2)... i.e.
    (-0.01 / (0.11/sqrt(2))) * sqrt(2) = -2/11.
    """
    returns = pd.Series([0.10, -0.10])
    result = sortino_ratio(returns, risk_free_rate=0.02, periods_per_year=2)
    assert result == pytest.approx(-2 / 11)


def test_sortino_ratio_ignores_missing_observations_consistently():
    """NaN rows are skipped by both the mean and the downside moment."""
    with_nan = pd.Series([0.02, np.nan, -0.01, 0.03])
    without_nan = pd.Series([0.02, -0.01, 0.03])
    assert sortino_ratio(with_nan, periods_per_year=1) == pytest.approx(
        sortino_ratio(without_nan, periods_per_year=1)
    )


def test_sortino_ratio_dataframe_matches_series():
    """Per-column results equal the Series results."""
    series_a = pd.Series([0.02, -0.01, 0.03, -0.005])
    series_b = pd.Series([-0.01, 0.005, 0.02, 0.01])
    frame = pd.DataFrame({"A": series_a, "B": series_b})

    result = sortino_ratio(frame, periods_per_year=252)
    assert isinstance(result, pd.Series)
    assert result["A"] == pytest.approx(sortino_ratio(series_a, periods_per_year=252))
    assert result["B"] == pytest.approx(sortino_ratio(series_b, periods_per_year=252))


def test_sortino_ratio_requires_two_observations():
    """A single observation cannot define a downside deviation."""
    with pytest.raises(ValueError, match="at least two finite observations"):
        sortino_ratio(pd.Series([-0.02]), periods_per_year=252)


def test_sortino_ratio_insufficient_column_reports_error():
    """A DataFrame column with one observation fails explicitly."""
    frame = pd.DataFrame({"A": [0.01, -0.02, 0.03], "B": [-0.01, np.nan, np.nan]})
    with pytest.raises(ValueError, match="at least two finite observations"):
        sortino_ratio(frame, periods_per_year=252)


# ---------------------------------------------------------------------------
# Calmar Ratio
# ---------------------------------------------------------------------------


def test_calmar_ratio_basic():
    """Calmar ratio = CAGR / |max drawdown|."""
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    # Simple: CAGR ≈ 10%, MDD = -20% → Calmar ≈ 0.5
    values = np.linspace(100, 110, 252)
    # Insert a drawdown in the middle
    values[100:150] *= 0.8  # 20% drawdown
    series = pd.Series(values, index=dates)

    result = calmar_ratio(series)
    expected_cagr = cagr(series)
    expected_mdd = maximum_drawdown(series)
    manual = expected_cagr / abs(expected_mdd)
    assert result == pytest.approx(manual, rel=1e-9)


def test_calmar_ratio_no_drawdown_inf():
    """When MDD is zero and positive growth, Calmar = +inf."""
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    series = pd.Series(np.linspace(100, 110, 10), index=dates)
    assert calmar_ratio(series) == float("inf")


def test_calmar_ratio_no_drawdown_negative_inf():
    """When MDD is zero and CAGR is zero or negative, Calmar = -inf."""
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    # Flat series: no drawdown, zero CAGR → -inf
    series = pd.Series([100.0] * 10, index=dates)
    assert calmar_ratio(series) == float("-inf")


def test_calmar_ratio_negative_cagr_negative_mdd():
    """Negative CAGR with negative MDD gives negative Calmar."""
    dates = pd.date_range("2020-01-01", periods=100, freq="B")
    # Steady decline: -10% CAGR, -10% MDD
    daily_r = (0.90 ** (1 / 252)) - 1
    values = 100 * (1 + daily_r) ** np.arange(len(dates))
    series = pd.Series(values, index=dates)

    result = calmar_ratio(series)
    assert result < 0, f"Expected negative Calmar for declining portfolio, got {result}"


def test_calmar_ratio_requires_datetime_index():
    """Calmar delegates to CAGR which requires DatetimeIndex."""
    series = pd.Series([100, 90, 100])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        calmar_ratio(series)


# ---------------------------------------------------------------------------
# Tracking Error
# ---------------------------------------------------------------------------


def test_tracking_error_identical_series_zero():
    """Tracking error between identical return series is zero."""
    ra = pd.Series([0.01, -0.005, 0.02, 0.03, -0.01])
    rb = ra.copy()
    result = tracking_error(ra, rb, periods_per_year=252)
    assert result == pytest.approx(0.0, abs=1e-12)


def test_tracking_error_positive_for_different_series():
    """Tracking error must be > 0 when series differ."""
    ra = pd.Series([0.01, -0.005, 0.02, 0.03, -0.01])
    rb = pd.Series([0.005, 0.01, 0.015, 0.02, 0.025])  # Different pattern
    result = tracking_error(ra, rb, periods_per_year=252)
    assert result > 0


def test_tracking_error_matches_manual():
    """Tracking error equals std of differential × sqrt(periods)."""
    rng = np.random.default_rng(42)
    ra = pd.Series(rng.normal(0.001, 0.02, 100))
    rb = pd.Series(rng.normal(0.0005, 0.015, 100))

    result = tracking_error(ra, rb, periods_per_year=252)
    diff = ra - rb
    manual = float(diff.std(ddof=1) * np.sqrt(252))
    assert result == pytest.approx(manual, rel=1e-10)


def test_tracking_error_handles_different_lengths():
    """Tracking error raises ValueError for mismatched lengths."""
    ra = pd.Series([0.01, 0.02, 0.03])
    rb = pd.Series([0.01, 0.02])
    with pytest.raises(ValueError, match="same length"):
        tracking_error(ra, rb)


def test_tracking_error_monthly_frequency():
    """Tracking error scales correctly with monthly periods."""
    rng = np.random.default_rng(99)
    ra = pd.Series(rng.normal(0.005, 0.03, 36))
    rb = pd.Series(rng.normal(0.004, 0.025, 36))

    daily_result = tracking_error(ra, rb, periods_per_year=252)
    monthly_result = tracking_error(ra, rb, periods_per_year=12)
    # Daily-annualised TE ≈ Monthly TE × sqrt(252/12)
    ratio = daily_result / monthly_result
    expected_ratio = np.sqrt(252 / 12)
    assert ratio == pytest.approx(expected_ratio, rel=1e-10)


def test_tracking_error_with_nan():
    """Tracking error works when NaN values are handled upstream."""
    ra_clean = pd.Series([0.01, 0.02, 0.03, -0.01])
    rb_clean = pd.Series([0.005, 0.01, 0.02, 0.025])
    result = tracking_error(ra_clean, rb_clean, periods_per_year=252)
    assert result > 0


# ---------------------------------------------------------------------------
# Maximum Drawdown Duration
# ---------------------------------------------------------------------------


def test_max_drawdown_duration_basic():
    """Drawdown duration counts consecutive periods below peak."""
    series = pd.Series([100, 90, 95, 80, 105])
    # Drawdown starts at index 1 (90 < 100), continues through index 3 (80 < 100)
    # That's 3 consecutive periods: 90, 95, 80 (all below peak at each moment)
    # Actually: 90<100, 95<100, 80<100 → 3 periods below
    # Recovery at 105 >= 100
    result = max_drawdown_duration(series)
    assert result == 3


def test_max_drawdown_duration_empty():
    """Empty series returns 0."""
    assert max_drawdown_duration(pd.Series([], dtype=float)) == 0


def test_max_drawdown_duration_no_drawdown():
    """Constantly rising series has zero drawdown duration."""
    series = pd.Series([100, 101, 102, 103])
    assert max_drawdown_duration(series) == 0


def test_max_drawdown_duration_single_drawdown():
    """A single drop below peak counts as 1 period."""
    series = pd.Series([100, 99, 101])
    result = max_drawdown_duration(series)
    assert result == 1


def test_max_drawdown_duration_multiple_segments():
    """Identify the longest of multiple drawdown segments."""
    # Pattern: peak, 2 down, recover, 4 down, recover, 1 down
    series = pd.Series([100, 98, 97, 105, 104, 103, 102, 99, 110, 109, 111])
    # Drawdowns:
    # 98,97 (2 periods below 100)
    # 104,103,102,99 (4 periods below 105)
    # 109 (1 period below 110)
    result = max_drawdown_duration(series)
    assert result == 4, f"Expected 4, got {result}"


def test_max_drawdown_duration_long_decline():
    """Drawdown duration for a long steady decline."""
    n = 100
    series = pd.Series(np.linspace(100, 50, n))
    # From index 1 onwards, every value is below the previous peak (index 0)
    result = max_drawdown_duration(series)
    assert result == n - 1, f"Expected {n - 1}, got {result}"


def test_max_drawdown_duration_returns_int():
    """Result is a Python int."""
    series = pd.Series([100, 90, 100])
    result = max_drawdown_duration(series)
    assert isinstance(result, int)


def test_tracking_error_rejects_different_dates_with_same_length():
    dates = pd.date_range("2024-01-01", periods=3)
    asset = pd.Series([0.01, 0.02, 0.03], index=dates)
    benchmark = pd.Series([0.0, 0.0, 0.01], index=dates + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="index"):
        tracking_error(asset, benchmark)


def test_tracking_error_rejects_duplicate_dates():
    dates = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    returns = pd.Series([0.01, 0.02, 0.03], index=dates)
    with pytest.raises(ValueError, match="unique"):
        tracking_error(returns, returns)


def test_tracking_error_rejects_multi_column_input():
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]})
    with pytest.raises(ValueError, match="one column"):
        tracking_error(returns, returns)


def test_tracking_error_requires_two_finite_pairs():
    asset = pd.Series([0.01, float("nan"), 0.03])
    benchmark = pd.Series([0.0, 0.01, float("nan")])
    with pytest.raises(ValueError, match="two"):
        tracking_error(asset, benchmark)


def test_tracking_error_uses_only_finite_date_pairs():
    asset = pd.Series([0.01, float("nan"), 0.05, 0.02])
    benchmark = pd.Series([0.0, 0.04, 0.02, float("inf")])
    # Active returns 0.01 and 0.03 have sample standard deviation sqrt(0.0002).
    assert tracking_error(asset, benchmark, periods_per_year=1) == pytest.approx(
        0.01414213562373095
    )


@pytest.mark.parametrize("frequency", [0, -1])
def test_tracking_error_rejects_nonpositive_frequency(frequency):
    returns = pd.Series([0.01, 0.02])
    with pytest.raises(ValueError, match="periods_per_year"):
        tracking_error(returns, returns, periods_per_year=frequency)
