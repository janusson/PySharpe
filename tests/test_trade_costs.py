"""Tests for trade-cost estimation and the MER double-count guard.

.. note::

    **Canadian TFSA Context** — Synthetic notionals only; no broker fee
    schedule is hardcoded and no network access occurs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pysharpe.analysis.backtest_engine import HistoricalBacktester
from pysharpe.exceptions import DataValidationError
from pysharpe.execution.costs import (
    TradeCostModel,
    deduct_recurring_expense,
    estimate_order_costs,
    estimate_plan_costs,
)


def test_order_cost_single_side_notional() -> None:
    model = TradeCostModel(
        commission_per_order=4.95, spread_pct=0.0010, slippage_pct=0.0005
    )
    orders = pd.DataFrame({"ticker": ["VFV.TO"], "notional": [10_000.0]})

    report = estimate_order_costs(orders, model)

    # 10000 * (0.0005 + 0.0010/2) + 4.95 == 14.95 (matches backtest_engine.py)
    assert report.total_cost == pytest.approx(14.95, abs=1e-12)
    assert report.estimates[0].spread_cost == pytest.approx(5.0, abs=1e-12)
    assert report.estimates[0].slippage_cost == pytest.approx(5.0, abs=1e-12)
    assert report.basis == "estimated"


def test_zero_cost_is_flagged_as_an_assumption() -> None:
    model = TradeCostModel()
    orders = pd.DataFrame({"ticker": ["VFV.TO"], "notional": [10_000.0]})

    report = estimate_order_costs(orders, model)

    assert report.zero_cost_assumed is True
    assert report.total_cost == 0.0


def test_fx_fee_counted_once() -> None:
    model = TradeCostModel(fx_fee_bps=150.0)
    orders = pd.DataFrame({"ticker": ["VFV.TO"], "notional": [10_000.0]})

    report = estimate_order_costs(orders, model, fx_required={"VFV.TO": True})

    # notional * fx_fee_bps / 10000, charged exactly once.
    assert report.total_fx == pytest.approx(150.0, abs=1e-12)
    assert report.total_cost == pytest.approx(150.0, abs=1e-12)


def test_sell_side_flips_notional_sign() -> None:
    model = TradeCostModel(commission_per_order=4.95)
    orders = pd.DataFrame(
        {"ticker": ["VFV.TO"], "notional": [1_000.0], "side": ["sell"]}
    )
    report = estimate_order_costs(orders, model)
    assert report.estimates[0].notional == pytest.approx(-1000.0, abs=1e-12)


def test_notional_alias_and_plan_wrapper() -> None:
    model = TradeCostModel(commission_per_order=1.0)
    orders = pd.DataFrame({"ticker": ["VFV.TO"], "recommended_allocation": [500.0]})
    report = estimate_order_costs(orders, model)
    assert report.total_cost == pytest.approx(1.0, abs=1e-12)

    wrapped = estimate_plan_costs([{"ticker": "VFV.TO", "notional": 500.0}], model)
    assert wrapped.total_cost == pytest.approx(1.0, abs=1e-12)


def test_orders_missing_notional_raises() -> None:
    with pytest.raises(DataValidationError):
        estimate_order_costs(pd.DataFrame({"ticker": ["A"]}), TradeCostModel())


def test_negative_cost_assumption_rejected() -> None:
    with pytest.raises(DataValidationError):
        TradeCostModel(commission_per_order=-1.0)


# ---------------------------------------------------------------------------
# Recurring fund expense double-count guard
# ---------------------------------------------------------------------------


def test_mer_not_deducted_from_net_of_expense_series() -> None:
    returns = pd.Series([0.01, -0.005, 0.02])

    with pytest.raises(DataValidationError):
        deduct_recurring_expense(returns, annual_mer=0.002, basis="net_of_expenses")
    with pytest.raises(DataValidationError):
        deduct_recurring_expense(returns, annual_mer=0.002, basis="estimated_net")


def test_gross_series_deducted_exactly_once() -> None:
    returns = pd.Series([0.01, -0.005, 0.02])
    result = deduct_recurring_expense(
        returns,
        annual_mer=0.00252,
        basis="gross_of_expenses",
        periods_per_year=252,
    )
    expected = returns - (0.00252 / 252)
    assert np.allclose(result.to_numpy(), expected.to_numpy(), atol=1e-15)


def test_percentage_point_mer_rejected() -> None:
    returns = pd.Series([0.01])
    with pytest.raises(DataValidationError):
        deduct_recurring_expense(returns, annual_mer=0.25, basis="gross_of_expenses")


def test_backtester_does_not_deduct_a_mer_from_observed_prices() -> None:
    """A flat adjusted-price series must not lose value to a fund fee.

    Observed ETF adjusted prices are already net of recurring fund expenses, so
    the backtester must apply only trading costs — never a MER.
    """

    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = pd.DataFrame({"VFV.TO": [100.0] * 30}, index=dates)
    backtester = HistoricalBacktester(
        prices,
        target_weights={"VFV.TO": 1.0},
        initial_capital=10_000.0,
        rebalance_freq=None,
    )
    result = backtester.run()

    # With constant prices and no rebalance, value is unchanged: no fee drag.
    assert result.portfolio_value.iloc[-1] == pytest.approx(10_000.0, abs=1e-9)
