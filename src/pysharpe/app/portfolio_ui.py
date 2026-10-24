"""Portfolio analytics panel for the PySharpe Streamlit dashboard.

Renders a saved :class:`~pysharpe.data.portfolio.PortfolioRecord`: its holdings,
available classifications, aggregated exposures, weighted MER, estimated annual
fund expenses, and an estimated trading-cost line for a proportionally
allocated contribution.

The Holdings workspace renders this panel directly. ``streamlit`` and ``store``
are injectable so the same code path can be exercised headlessly in tests.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

try:  # pragma: no cover - import guard mirrors rebalance_ui
    import streamlit as st  # type: ignore[import]
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

from pysharpe.analysis.portfolio_analytics import (
    PortfolioAnalyticsReport,
    analyse_portfolio,
)
from pysharpe.config import load_execution_config
from pysharpe.data.portfolio import PortfolioStore
from pysharpe.exceptions import PySharpeError
from pysharpe.execution.costs import TradeCostModel, estimate_order_costs


def _format_money(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"${float(value):,.2f}"


def _default_fx_fee_bps() -> float:
    try:
        return float(load_execution_config().fx_fee_bps)
    except Exception:  # pragma: no cover - defensive against a bad config file
        return 0.0


def _exposure_frame(report: PortfolioAnalyticsReport, taxonomy: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for exposure in report.exposures.categories(taxonomy):
        rows.append(
            {
                "Category": exposure.category,
                "Weight": exposure.weight,
                "Value (CAD)": exposure.dollar_value,
                "Estimate": "yes" if exposure.is_estimate else "no",
                "Stale": "yes" if exposure.stale else "no",
                "Sources": ", ".join(exposure.sources) or "—",
            }
        )
    return pd.DataFrame(rows)


def _holdings_frame(report: PortfolioAnalyticsReport) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cost in report.fund_costs.holdings:
        rows.append(
            {
                "Ticker": cost.ticker,
                "Value (CAD)": cost.market_value,
                "Weight": cost.weight,
                "MER": "UNKNOWN" if cost.mer is None else f"{cost.mer:.4%}",
                "Est. annual expense (CAD)": cost.estimated_annual_expense,
            }
        )
    return pd.DataFrame(rows)


def _proportional_orders(
    report: PortfolioAnalyticsReport,
    contribution: float,
    *,
    fx_required: dict[str, bool] | None = None,
) -> pd.DataFrame:
    """Build weight-preserving buys for *contribution* dollars."""

    orders: list[dict[str, Any]] = []
    for row in report.fund_costs.holdings:
        if row.ticker.strip().upper() == "CASH":
            continue
        orders.append({"ticker": row.ticker, "notional": contribution * row.weight})
    return pd.DataFrame(orders)


def _render_trade_costs(
    report: PortfolioAnalyticsReport,
    st_module: Any,
    record_currency_map: dict[str, str],
) -> None:
    st_module.markdown("#### Estimated trading costs")
    st_module.caption(
        "Estimates are projections, not recorded charges. They exclude any "
        "commission already recorded on a broker statement."
    )
    col1, col2, col3, col4 = st_module.columns(4)
    with col1:
        contribution = st_module.number_input(
            "Contribution to deploy ($)", min_value=0.0, value=250.0, key="pa_cash"
        )
    with col2:
        commission = st_module.number_input(
            "Commission / order ($)", min_value=0.0, value=0.0, key="pa_comm"
        )
    with col3:
        fx_fee_bps = st_module.number_input(
            "FX fee (bps)",
            min_value=0.0,
            value=_default_fx_fee_bps(),
            key="pa_fx",
        )
    with col4:
        spread_bps = st_module.number_input(
            "Bid-ask spread (bps)", min_value=0.0, value=0.0, key="pa_spread"
        )
    slippage_bps = st_module.number_input(
        "Slippage (bps)", min_value=0.0, value=0.0, key="pa_slip"
    )

    model = TradeCostModel(
        commission_per_order=float(commission),
        fx_fee_bps=float(fx_fee_bps),
        spread_pct=float(spread_bps) / 10_000.0,
        slippage_pct=float(slippage_bps) / 10_000.0,
    )
    orders = _proportional_orders(report, float(contribution))
    if orders.empty or float(contribution) <= 0.0:
        st_module.caption("Enter a positive contribution to estimate trading costs.")
        return
    fx_required = {
        ticker: currency.upper() != report.base_currency.upper()
        for ticker, currency in record_currency_map.items()
    }
    cost_report = estimate_order_costs(orders, model, fx_required=fx_required)
    st_module.dataframe(
        pd.DataFrame(
            [
                {
                    "Ticker": estimate.ticker,
                    "Notional (CAD)": estimate.notional,
                    "Total cost (CAD)": estimate.total_cost,
                    "FX required": "yes" if estimate.fx_required else "no",
                }
                for estimate in cost_report.estimates
            ]
        )
    )
    st_module.caption(
        f"Total estimated cost: **{_format_money(cost_report.total_cost)}**"
        + (" (zero-cost assumption)" if cost_report.zero_cost_assumed else "")
    )


def render_portfolio_tab(
    selected: str | None = None,
    *,
    store: PortfolioStore | None = None,
    streamlit: Any = None,
    show_trade_costs: bool = True,
) -> PortfolioAnalyticsReport | None:
    """Render a saved portfolio's analytics; return the computed report.

    Args:
        selected: Portfolio name to render.  When ``None`` the panel offers a
            selection widget.
        store: Portfolio store to read from; defaults to the configured store.
        streamlit: Streamlit module override (used by tests); defaults to the
            imported ``streamlit``.
        show_trade_costs: Render the standalone cost controls. The workspace
            offers these separately under Contributions.

    Returns:
        The :class:`PortfolioAnalyticsReport`, or ``None`` when nothing was
        rendered (no saved portfolios, or a load/analysis error).
    """

    st_module = streamlit if streamlit is not None else st
    if st_module is None:  # pragma: no cover - streamlit is a hard dependency
        return None

    store = store or PortfolioStore()
    names = store.list_portfolios()
    if not names:
        st_module.info(
            "No saved portfolios yet. Import one with "
            "`pysharpe portfolio import --portfolio <name> --holdings <csv>`."
        )
        return None

    if selected is None:
        selected = st_module.selectbox("Saved portfolio", names, key="pa_select")
    if not selected:
        return None

    try:
        record = store.load(selected)
        report = analyse_portfolio(record)
    except (PySharpeError, FileNotFoundError) as exc:
        st_module.error(f"Could not analyse {selected!r}: {exc}")
        return None

    st_module.subheader(f"{record.name} · {record.base_currency}")
    st_module.caption(
        f"Snapshot as of {record.as_of.isoformat() if record.as_of else 'unspecified'} · "
        f"{len(record.holdings)} holdings · inputs hash {report.inputs_hash[:12]}"
    )

    st_module.markdown("#### Holdings")
    st_module.dataframe(_holdings_frame(report))

    for taxonomy in ("region", "asset_class", "currency"):
        if taxonomy not in report.exposures.by_taxonomy:
            continue
        st_module.markdown(f"#### {taxonomy.replace('_', ' ').title()} exposure")
        st_module.dataframe(_exposure_frame(report, taxonomy))
        coverage = report.exposures.coverage.get(taxonomy, 0.0)
        st_module.caption(
            f"Coverage: {coverage:.1%} in named categories · "
            "UNKNOWN / UNCLASSIFIED are shown explicitly, never renormalised."
        )

    costs = report.fund_costs
    col1, col2, col3 = st_module.columns(3)
    with col1:
        if costs.weighted_mer_known is None:
            st_module.metric("Weighted MER (known)", "UNKNOWN")
        elif costs.is_lower_bound:
            st_module.metric("Weighted MER (known)", f"{costs.weighted_mer_known:.4%}")
        else:
            st_module.metric("Portfolio MER", f"{costs.weighted_mer_known:.4%}")
    with col2:
        st_module.metric(
            "Estimated annual fund expense",
            _format_money(costs.estimated_expense_lower_bound),
        )
    with col3:
        st_module.metric("Unknown-fee weight", f"{costs.unknown_weight:.1%}")

    st_module.caption(
        "Fund expenses are an estimate from stated rates and stated portfolio "
        "values, not an invoice for a realised charge."
        + (
            " Coverage is partial, so the figures above are lower bounds."
            if costs.is_lower_bound
            else ""
        )
    )

    currency_map = {
        instrument.ticker: instrument.currency for instrument in record.instruments
    }
    if show_trade_costs:
        _render_trade_costs(report, st_module, currency_map)

    return report


__all__ = ["render_portfolio_tab"]
