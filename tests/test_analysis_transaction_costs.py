"""Tests for transaction-cost modeling in backtests.

.. note::

    **Canadian TFSA Context** — Transaction costs (fixed fees + slippage)
    are modeled as portfolio drag.  In a TFSA, these costs cannot be
    deducted from taxable income.  Fee-per-trade and slippage percentages
    reflect Canadian discount brokerage rates.
"""

import numpy as np
import pandas as pd
import pytest

from pysharpe.analysis.backtest_engine import HistoricalBacktester


@pytest.fixture
def prices():
    dates = pd.date_range("2023-01-01", periods=3)
    # Simple prices: day 0: $10, day 1: $10 (drift), day 2: $20
    data = pd.DataFrame({"A": [10.0, 10.0, 20.0], "B": [10.0, 20.0, 20.0]}, index=dates)
    return data


def test_initial_fees(prices):
    targets = {"A": 0.5, "B": 0.5}
    initial_capital = 1000.0

    backtester = HistoricalBacktester(
        prices=prices,
        target_weights=targets,
        initial_capital=initial_capital,
        fee_per_trade=5.0,  # $5 fixed per asset traded
        slippage_pct=0.01,  # 1% variable
    )
    result = backtester.run()

    # Expected initial fees:
    # 2 assets traded > 0
    # fixed = 2 * 5.0 = 10.0
    # slippage = 1000.0 * 0.01 = 10.0
    # total fees = 20.0
    # starting value = 980.0
    assert pytest.approx(result.portfolio_value.iloc[0]) == 980.0


@pytest.mark.parametrize(
    ("slippage", "spread", "expected_equity"),
    [(0.0, 0.0, 9985.0), (0.01, 0.02, 9785.0)],
)
def test_carried_transition_counts_fee_financing_trades(
    slippage, spread, expected_equity
):
    prices = pd.DataFrame(
        {"A": [100.0], "B": [100.0], "C": [100.0]},
        index=pd.date_range("2024-01-01", periods=1),
    )
    result = HistoricalBacktester(
        prices,
        {"A": 0.5, "C": 0.5},
        initial_shares={"A": 50.0, "B": 50.0},
        fee_per_trade=5.0,
        slippage_pct=slippage,
        spread_pct=spread,
    ).run()

    # B is sold and C bought. Paying those fees also sells some A, so all
    # three assets trade. Final turnover is exactly 10,000 dollars: A's
    # extra sale offsets the reduction in C's purchase.
    assert result.portfolio_value.iloc[0] == pytest.approx(expected_equity)
    assert result.historical_weights.iloc[0].to_dict() == pytest.approx(
        {"A": 0.5, "B": 0.0, "C": 0.5}
    )


def test_carried_transition_variable_costs_use_final_holdings():
    prices = pd.DataFrame({"A": [100.0], "B": [100.0]})
    result = HistoricalBacktester(
        prices,
        {"A": 0.8, "B": 0.2},
        initial_shares={"A": 90.0, "B": 10.0},
        fee_per_trade=5.0,
        slippage_pct=0.01,
    ).run()

    # At final equity x, turnover is (9000 - .8x) + (.2x - 1000).
    # x + .01*(8000 - .6x) + 2*5 = 10000, hence .994x = 9910.
    assert result.portfolio_value.iloc[0] == pytest.approx(9910.0 / 0.994)


def test_carried_transition_unchanged_holdings_have_no_cost():
    result = HistoricalBacktester(
        pd.DataFrame({"A": [100.0], "B": [100.0]}),
        {"A": 0.5, "B": 0.5},
        initial_shares={"A": 50.0, "B": 50.0},
        fee_per_trade=5.0,
        slippage_pct=0.01,
        spread_pct=0.02,
    ).run()
    assert result.portfolio_value.iloc[0] == pytest.approx(10_000.0)


def test_carried_transition_rejects_inconsistent_fixed_fee_allocation():
    # Two orders imply equity 9990, where A is unchanged and only B trades.
    # One order implies equity 9995, where both A and B trade. There is no
    # self-financing, fully invested exact-target allocation for this input.
    backtester = HistoricalBacktester(
        pd.DataFrame({"A": [1.0], "B": [1.0]}),
        {"A": 0.5, "B": 0.5},
        initial_shares={"A": 4995.0, "B": 5005.0},
        fee_per_trade=5.0,
    )
    with pytest.raises(RuntimeError, match="self-financing"):
        backtester.run()


def test_carried_transition_infeasible_message_reports_nav_and_orders():
    # A $12.99 portfolio cannot reach a two-asset target with $5 per order:
    # three orders cost $15, so no fully invested exact-target equity exists.
    # The failure must name the inputs that made it infeasible, because it
    # aborts an entire walk-forward run.
    backtester = HistoricalBacktester(
        pd.DataFrame({"A": [1.0], "B": [1.0], "C": [1.0]}),
        {"B": 0.5, "C": 0.5},
        initial_shares={"A": 12.986335},
        fee_per_trade=5.0,
    )
    with pytest.raises(RuntimeError, match=r"NAV \$12\.9") as excinfo:
        backtester.run()
    message = str(excinfo.value)
    assert "2 target position(s)" in message
    assert "$5.00 per order" in message


def test_initial_shares_reject_missing_price_coverage():
    with pytest.raises(ValueError, match="missing from prices data: ZZZ"):
        HistoricalBacktester(
            pd.DataFrame({"A": [100.0]}),
            {"A": 1.0},
            initial_shares={"ZZZ": 1.0},
        )


@pytest.mark.parametrize("bad_shares", [-1.0, float("nan"), float("inf")])
def test_initial_shares_must_be_finite_and_non_negative(bad_shares):
    with pytest.raises(ValueError, match="finite and non-negative"):
        HistoricalBacktester(
            pd.DataFrame({"A": [100.0]}),
            {"A": 1.0},
            initial_shares={"A": bad_shares},
        )


def test_carried_transition_without_holdings_records_zero_equity():
    # Explicit all-zero holdings mean there is no capital to transition.
    result = HistoricalBacktester(
        pd.DataFrame({"A": [100.0], "B": [100.0]}),
        {"A": 0.5, "B": 0.5},
        initial_shares={"A": 0.0},
        fee_per_trade=5.0,
    ).run()
    assert result.portfolio_value.iloc[0] == 0.0
    assert (result.historical_weights.iloc[0] == 0.0).all()


def test_carried_transition_extreme_fees_exhaust_capital():
    result = HistoricalBacktester(
        pd.DataFrame({"A": [100.0], "B": [100.0]}),
        {"B": 1.0},
        initial_shares={"A": 1.0},
        fee_per_trade=100.0,
    ).run()
    assert result.portfolio_value.iloc[0] == 0.0
    assert (result.historical_weights.iloc[0] == 0.0).all()


def test_carried_transition_conserves_value_with_executed_costs():
    rng = np.random.default_rng(20261022)
    assets = ["A", "B", "C", "D"]
    for _ in range(32):
        old_values = rng.uniform(100.0, 10_000.0, len(assets))
        targets = rng.dirichlet(np.ones(len(assets)))
        result = HistoricalBacktester(
            pd.DataFrame({asset: [1.0] for asset in assets}),
            dict(zip(assets, targets)),
            initial_shares=dict(zip(assets, old_values)),
            fee_per_trade=5.0,
            slippage_pct=0.003,
            spread_pct=0.004,
        ).run()

        final_equity = result.portfolio_value.iloc[0]
        final_positions = result.historical_weights.iloc[0].to_numpy() * final_equity
        executed_dollars = np.abs(final_positions - old_values)
        # Independent conservation invariant, using the observable final
        # allocation rather than the solver's breakpoints or intermediate costs.
        paid_costs = 0.005 * executed_dollars.sum() + 5.0 * np.count_nonzero(
            executed_dollars > 1e-4
        )
        assert final_equity + paid_costs == pytest.approx(
            old_values.sum(), rel=1e-12, abs=1e-8
        )


def test_in_run_rebalance_conserves_value_with_exact_executed_costs():
    """Verify that mid-simulation rebalancing at t >= 1 strictly conserves cash:
    post-rebalance portfolio equity plus actual transaction costs equals pre-rebalance equity.
    """
    rng = np.random.default_rng(20261124)
    assets = ["VFV", "VDY", "QQC"]
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    fee_per_trade = 4.95
    slippage_pct = 0.002
    spread_pct = 0.003
    variable_rate = slippage_pct + 0.5 * spread_pct

    for _ in range(20):
        # Generate random price paths
        raw_prices = 100.0 * np.cumprod(
            1.0 + rng.normal(0.01, 0.05, size=(len(dates), len(assets))), axis=0
        )
        prices_df = pd.DataFrame(raw_prices, index=dates, columns=assets)
        targets = rng.dirichlet(np.array([2.0, 1.0, 1.0]))
        target_dict = dict(zip(assets, targets))

        backtester = HistoricalBacktester(
            prices=prices_df,
            target_weights=target_dict,
            initial_capital=50_000.0,
            fee_per_trade=fee_per_trade,
            slippage_pct=slippage_pct,
            spread_pct=spread_pct,
            rebalance_freq="D",  # Rebalance every day
        )
        result = backtester.run()

        # Re-simulate day by day to check conservation on each rebalance step
        price_matrix = prices_df[result.historical_weights.columns].values
        # Day 1..N
        for t in range(1, len(dates)):
            # Holdings entering day t are the shares from day t-1
            shares_prev = (
                result.portfolio_value.iloc[t - 1]
                * result.historical_weights.iloc[t - 1].values
            ) / price_matrix[t - 1]
            asset_values_before = shares_prev * price_matrix[t]
            pre_rebalance_equity = float(asset_values_before.sum())

            post_rebalance_equity = result.portfolio_value.iloc[t]
            post_positions = (
                post_rebalance_equity * result.historical_weights.iloc[t].values
            )
            executed_dollars = np.abs(post_positions - asset_values_before)
            paid_costs = variable_rate * float(
                executed_dollars.sum()
            ) + fee_per_trade * int(np.count_nonzero(executed_dollars > 1e-4))

            assert post_rebalance_equity + paid_costs == pytest.approx(
                pre_rebalance_equity, rel=1e-9, abs=1e-6
            ), (
                f"Cash conservation violated on day {t}: {post_rebalance_equity} + {paid_costs} != {pre_rebalance_equity}"
            )


def test_rebalance_fees(prices):
    targets = {"A": 0.5, "B": 0.5}
    initial_capital = 1000.0

    backtester = HistoricalBacktester(
        prices=prices,
        target_weights=targets,
        initial_capital=initial_capital,
        abs_band=0.01,  # Force rebalance easily
        fee_per_trade=2.0,
        slippage_pct=0.02,
    )
    result = backtester.run()

    # Day 0:
    # fixed: 2 * 2 = 4
    # slip: 1000 * 0.02 = 20
    # start value: 976.0
    # shares: A=488/10=48.8, B=488/10=48.8
    assert pytest.approx(result.portfolio_value.iloc[0]) == 976.0

    # Day 1:
    # A prices=10, B prices=20
    # value A = 488, value B = 976 -> total = 1464
    # Weights: A=33.3%, B=66.7%
    # This breaches abs_band (0.01).
    # Ideal target A: 1464 * 0.5 = 732 -> 73.2 shares
    # Ideal target B: 1464 * 0.5 = 732 -> 36.6 shares
    # Shares traded A = abs(73.2 - 48.8) = 24.4 -> $244
    # Shares traded B = abs(36.6 - 48.8) = 12.2 -> $244
    # dollars traded = 488
    # fixed: 2 trades * 2.0 = 4.0
    # slip: 488 * 0.02 = 9.76
    # total fees = 13.76
    # portfolio value day 1 = 1464 - 13.76 = 1450.24

    assert pytest.approx(result.portfolio_value.iloc[1]) == 1450.24


# ---------------------------------------------------------------------------
# Bid-ask spread modelling (half-spread on each side)
# ---------------------------------------------------------------------------


class TestSpreadCosts:
    def test_initial_fees_with_spread(self):
        """spread_pct charges half-spread on each side of the initial buy."""
        prices_df = pd.DataFrame(
            {"A": [10.0, 10.0], "B": [10.0, 10.0]},
            index=pd.date_range("2023-01-01", periods=2),
        )
        backtester = HistoricalBacktester(
            prices=prices_df,
            target_weights={"A": 0.5, "B": 0.5},
            initial_capital=1000.0,
            fee_per_trade=5.0,
            slippage_pct=0.01,
            spread_pct=0.02,  # full spread; cost = turnover * 0.01
        )
        result = backtester.run()

        # fixed = 2 * 5 = 10; slippage = 1000 * 0.01 = 10;
        # spread = 1000 * (0.02 / 2) = 10 → total 30 → start 970
        assert pytest.approx(result.portfolio_value.iloc[0]) == 970.0

    def test_rebalance_fees_with_spread(self):
        """Rebalancing cost includes the half-spread on turnover."""
        prices_df = pd.DataFrame(
            {"A": [10.0, 10.0, 20.0], "B": [10.0, 20.0, 20.0]},
            index=pd.date_range("2023-01-01", periods=3),
        )
        backtester = HistoricalBacktester(
            prices=prices_df,
            target_weights={"A": 0.5, "B": 0.5},
            initial_capital=1000.0,
            abs_band=0.01,
            fee_per_trade=2.0,
            slippage_pct=0.02,
            spread_pct=0.04,
        )
        result = backtester.run()

        # Day 0: fixed 2*2 = 4 + slippage 1000*0.02 = 20 + spread 1000*0.02 = 20
        # → start 956, shares A = B = 47.8
        assert pytest.approx(result.portfolio_value.iloc[0]) == 956.0

        # Day 1: A=10→478, B=20→956, total 1434; weights breach the band.
        # Turnover: |71.7−47.8|*10 + |35.85−47.8|*20 = 239 + 239 = 478
        # fixed = 2*2 = 4; slippage = 478*0.02 = 9.56; spread = 478*0.02 = 9.56
        # total fees = 23.12; value = 1434 − 23.12 = 1410.88
        assert pytest.approx(result.portfolio_value.iloc[1]) == 1410.88

    def test_negative_cost_parameter_raises(self):
        prices_df = pd.DataFrame(
            {"A": [10.0, 10.0], "B": [10.0, 10.0]},
            index=pd.date_range("2023-01-01", periods=2),
        )
        with pytest.raises(ValueError, match="non-negative"):
            HistoricalBacktester(
                prices=prices_df, target_weights={"A": 1.0}, spread_pct=-0.01
            )
        with pytest.raises(ValueError, match="non-negative"):
            HistoricalBacktester(
                prices=prices_df, target_weights={"A": 1.0}, fee_per_trade=-1.0
            )

    def test_fees_cannot_exceed_portfolio(self):
        """Costs exceeding the portfolio value must wipe it out, not create
        negative share positions."""
        prices_df = pd.DataFrame(
            {"A": [10.0, 10.0, 10.0], "B": [10.0, 20.0, 30.0]},
            index=pd.date_range("2023-01-01", periods=3),
        )
        backtester = HistoricalBacktester(
            prices=prices_df,
            target_weights={"A": 0.5, "B": 0.5},
            initial_capital=100.0,
            abs_band=1e-9,  # rebalance every day
            fee_per_trade=1000.0,  # fees dwarf the portfolio
            slippage_pct=0.0,
        )
        result = backtester.run()
        assert np.all(result.portfolio_value.values >= 0.0)
        assert np.all(np.isfinite(result.portfolio_value.values))


# ---------------------------------------------------------------------------
# Walk-forward transaction costs
# ---------------------------------------------------------------------------


class _FixedWeightsOptimizer:
    """Deterministic optimizer returning fixed weights."""

    def __init__(self, data):
        self.assets = data.columns.tolist()

    def optimize(self):
        from pysharpe.optimization.base import OptimizationResult

        n = len(self.assets)
        return OptimizationResult(
            weights={a: 1.0 / n for a in self.assets},
            expected_return=0.08,
            volatility=0.15,
            sharpe_ratio=0.5,
        )


@pytest.fixture
def wf_prices():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=90)
    return pd.DataFrame(
        {
            "A": np.exp(rng.normal(0.001, 0.02, 90).cumsum()),
            "B": np.exp(rng.normal(0.002, 0.03, 90).cumsum()),
        },
        index=dates,
    )


class TestWalkForwardCosts:
    def test_walk_forward_applies_transaction_costs(self, wf_prices):
        """Walk-forward results must be strictly worse with costs than without."""
        from pysharpe.analysis.backtest_engine import WalkForwardBacktester

        no_cost = WalkForwardBacktester(
            optimizer_factory=_FixedWeightsOptimizer,
            train_window_days=30,
            test_window_days=15,
            initial_capital=10000.0,
        ).run(wf_prices)

        with_cost = WalkForwardBacktester(
            optimizer_factory=_FixedWeightsOptimizer,
            train_window_days=30,
            test_window_days=15,
            initial_capital=10000.0,
            fee_per_trade=5.0,
            slippage_pct=0.001,
            spread_pct=0.001,
        ).run(wf_prices)

        assert with_cost.portfolio_value.iloc[-1] < no_cost.portfolio_value.iloc[-1]
        # Every window transition reduces the value by the exact transition cost.
        assert with_cost.portfolio_value.iloc[0] < 10000.0

    def test_no_future_cost_leakage(self):
        """Costs at day t must depend only on day-t prices.  Perturbing a
        future price must leave the day-t portfolio value untouched."""
        from pysharpe.analysis.backtest_engine import HistoricalBacktester

        dates = pd.date_range("2023-01-01", periods=4)
        base = pd.DataFrame(
            {"A": [10.0, 10.0, 20.0, 20.0], "B": [10.0, 20.0, 20.0, 20.0]},
            index=dates,
        )
        shocked = base.copy()
        shocked.loc[dates[3], "A"] = 200.0  # massive future move

        kwargs = dict(
            target_weights={"A": 0.5, "B": 0.5},
            initial_capital=1000.0,
            abs_band=0.01,
            fee_per_trade=2.0,
            slippage_pct=0.02,
        )
        base_result = HistoricalBacktester(prices=base, **kwargs).run()
        shocked_result = HistoricalBacktester(prices=shocked, **kwargs).run()

        # Values before the shocked date must be identical.
        pd.testing.assert_series_equal(
            base_result.portfolio_value.iloc[:3],
            shocked_result.portfolio_value.iloc[:3],
        )
