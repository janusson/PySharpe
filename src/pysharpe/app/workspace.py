"""Presentation helpers for the portfolio-first Streamlit workspace.

Snapshot analytics come from ``analyse_portfolio``. Research curves are
explicitly hypothetical buy-and-hold mixes, never recorded account performance.
This module does not fetch prices or run an optimizer.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from pysharpe.analysis.portfolio_analytics import PortfolioAnalyticsReport
from pysharpe.data.portfolio import (
    PortfolioRecord,
)

_PAGES = ("Overview", "Holdings", "Contributions", "Research")
_PAGE_KEY = "ps_navigation"


def _apply_style() -> None:
    """Load local, presentation-only styles without remote assets."""
    css = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _navigate(page: str) -> None:
    st.session_state[_PAGE_KEY] = page


def _sidebar_navigation(names: list[str]) -> tuple[str, str | None]:
    st.sidebar.markdown(
        '<div class="ps-brand"><span class="ps-brand-mark">P</span>PySharpe</div>'
        '<p class="ps-brand-caption">A clearer view of your investments.</p>',
        unsafe_allow_html=True,
    )
    selected = None
    if names:
        selected = st.sidebar.selectbox("Your portfolio", names, key="ps_portfolio")
    else:
        st.sidebar.caption("PORTFOLIO WORKSPACE · CAD")
    page = st.sidebar.radio(
        "Workspace",
        _PAGES,
        key=_PAGE_KEY,
        label_visibility="collapsed",
        width="stretch",
    )
    st.sidebar.divider()
    return page, selected


def _page_header(page: str, record: PortfolioRecord | None) -> None:
    titles = {
        "Overview": "Portfolio overview",
        "Holdings": "Your holdings",
        "Contributions": "Contribution planning",
        "Research": "Research workspace",
    }
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        context = (
            f"{record.name} · {record.account_type} · {record.base_currency}"
            if record
            else "CAD ETF INVESTING · PORTFOLIO WORKSPACE"
        )
        st.markdown(
            f'<p class="ps-eyebrow">{escape(context)}</p>', unsafe_allow_html=True
        )
        st.title(titles[page])
        if record:
            date = record.as_of.isoformat() if record.as_of else "Date unspecified"
            st.caption(f"Holdings snapshot · {date} · Values in {record.base_currency}")
        else:
            st.caption("Performance, costs, and a plan for your next contribution.")
    with right:
        if page != "Contributions":
            st.button(
                "Plan a contribution",
                type="primary",
                width="stretch",
                on_click=_navigate,
                args=("Contributions",),
            )


def _snapshot_metrics(report: PortfolioAnalyticsReport) -> None:
    costs = report.fund_costs
    columns = st.columns(4)
    with columns[0]:
        st.metric(
            f"Portfolio value ({report.base_currency})", f"${costs.total_value:,.2f}"
        )
    with columns[1]:
        label = "Annual fund expense"
        prefix = ""
        if costs.is_lower_bound:
            label += " · lower bound"
            prefix = "≥ "
        st.metric(label, f"{prefix}${costs.estimated_expense_lower_bound:,.2f}")
    with columns[2]:
        label = "MER · known holdings" if costs.is_lower_bound else "Portfolio MER"
        value = (
            "Unknown"
            if costs.weighted_mer_known is None
            else f"{costs.weighted_mer_known:.4%}"
        )
        st.metric(label, value)
    with columns[3]:
        st.metric("Unknown-fee weight", f"{costs.unknown_weight:.1%}")
    st.caption(
        "Fund expenses are estimates from stated rates and snapshot values. "
        "Missing fees remain unknown; partial expense totals are lower bounds."
    )


def _research_growth(prices: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """Index a hypothetical buy-and-hold mix and 1/N baseline to 100.

    Only dates with complete, finite, strictly positive prices are used.
    Excluding uncovered dates avoids inventing prices or returns. The initial
    observation is retained, and the holdings drift naturally after inception;
    this is not a daily-rebalanced strategy or a cash-flow-adjusted account.
    """
    columns = [column for column in prices.columns if column in weights]
    if not columns:
        return pd.DataFrame()
    allocation = pd.Series(weights, dtype=float).reindex(columns)
    if not np.isfinite(allocation.to_numpy()).all() or (allocation < 0).any():
        raise ValueError("Research weights must be finite and non-negative.")
    if allocation.sum() <= 0:
        raise ValueError("Research weights must have a positive total.")
    allocation = allocation / allocation.sum()
    frame = prices.loc[:, columns].sort_index().astype(float)
    frame = frame.loc[np.isfinite(frame).all(axis=1) & (frame > 0).all(axis=1)]
    if frame.empty:
        return pd.DataFrame()
    indexed = frame.div(frame.iloc[0]) * 100.0
    return pd.DataFrame(
        {
            "Research mix": indexed.dot(allocation),
            "Equal-weight baseline": indexed.mean(axis=1),
        },
        index=frame.index,
    )


def _render_research_chart(prices: pd.DataFrame, weights: dict[str, float]) -> None:
    st.subheader("Research performance")
    st.caption("Hypothetical buy-and-hold mix · Growth of 100 · Before trading costs")
    period = st.segmented_control(
        "Chart period",
        ["3M", "6M", "1Y", "All"],
        default="All",
        key="ps_chart_period",
        selection_mode="single",
        label_visibility="collapsed",
    )
    months = {"3M": 3, "6M": 6, "1Y": 12}
    if period in months and not prices.empty:
        prices = prices.loc[
            prices.index >= prices.index.max() - pd.DateOffset(months=months[period])
        ]
    try:
        growth = _research_growth(prices, weights)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if len(growth) < 2:
        st.info("Choose a period with at least two complete price observations.")
        return
    change = float(growth["Research mix"].iloc[-1] / 100.0 - 1.0)
    st.markdown(
        f'<div class="ps-chart-value">{change:+.2%}'
        "<span> research mix · selected period</span></div>",
        unsafe_allow_html=True,
    )
    chart_data = (
        growth.rename_axis("Date")
        .reset_index()
        .melt("Date", var_name="Portfolio", value_name="Growth")
    )
    base = alt.Chart(chart_data).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Growth:Q", title="Growth of 100", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "Portfolio:N",
            scale=alt.Scale(
                domain=["Research mix", "Equal-weight baseline"],
                range=["#68d7bd", "#98aec9"],
            ),
            legend=alt.Legend(orient="bottom", title=None),
        ),
        strokeDash=alt.condition(
            alt.datum.Portfolio == "Research mix",
            alt.value([1, 0]),
            alt.value([5, 4]),
        ),
        tooltip=[
            alt.Tooltip("Date:T", format="%b %d, %Y"),
            alt.Tooltip("Portfolio:N"),
            alt.Tooltip("Growth:Q", format=".2f"),
        ],
    )
    lines = base.mark_line(strokeWidth=2.5)
    st.altair_chart(
        lines.properties(height=300).configure_view(stroke=None),
        width="stretch",
    )
    st.caption(
        f"{growth.index.min():%b %d, %Y} – {growth.index.max():%b %d, %Y} · "
        "Complete price observations only. This research curve is separate "
        "from your saved holdings and does not measure your account return."
    )


def _render_allocation(report: PortfolioAnalyticsReport) -> None:
    st.subheader("Your allocation")
    for holding in report.fund_costs.holdings:
        ticker = escape(holding.ticker)
        weight = max(0.0, min(1.0, holding.weight))
        st.markdown(
            f'<div class="ps-allocation-row"><span>{ticker}</span>'
            f'<div class="ps-track"><div style="width:{weight * 100:.4f}%">'
            f"</div></div><span>{holding.weight:.1%}</span></div>",
            unsafe_allow_html=True,
        )
    st.button("View holdings", on_click=_navigate, args=("Holdings",))


def _render_overview(
    report: PortfolioAnalyticsReport | None,
    prices: pd.DataFrame,
    weights: dict[str, float],
) -> None:
    if report:
        _snapshot_metrics(report)
    if not prices.empty:
        with st.container(border=True):
            _render_research_chart(prices, weights)
    else:
        with st.container(border=True, key="ps_performance_empty"):
            st.subheader("A clearer view of your portfolio")
            st.write(
                "Explore your ETF mix against an equal-weight baseline. "
                "Load a price CSV or choose your ETFs in Research to get started."
            )
            st.button("Explore performance", on_click=_navigate, args=("Research",))
            st.caption(
                "A holdings snapshot shows what you own today. "
                "Price history powers a separate hypothetical research view."
            )
    left, right = st.columns([1.15, 1])
    with left, st.container(border=True):
        if report:
            _render_allocation(report)
        else:
            st.subheader("Your holdings, in one place")
            st.write(
                "View saved positions, look-through exposures, "
                "and the fund costs behind your ETF mix."
            )
            st.button("Add a portfolio", on_click=_navigate, args=("Holdings",))
    with right, st.container(border=True):
        st.subheader("Stay on your value path")
        st.write(
            "Plan your next contribution, review target weights, "
            "and see estimated costs before allocating."
        )
        st.caption("Value averaging · CAD ETFs · Whole-share rounding and FX frictions")
        st.button(
            "Review contribution plan", on_click=_navigate, args=("Contributions",)
        )


def _holdings_download(report: PortfolioAnalyticsReport) -> None:
    """Export the same snapshot-based amounts shown by portfolio analytics."""
    from pysharpe.app.portfolio_ui import _holdings_frame

    st.download_button(
        "Export holdings CSV",
        data=_holdings_frame(report).to_csv(index=False).encode("utf-8"),
        file_name="pysharpe_holdings.csv",
        mime="text/csv",
    )
