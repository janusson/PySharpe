"""Reviewed imports of broker holdings and self-contained portfolio snapshots."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from pysharpe.data.portfolio import (
    PORTFOLIO_SCHEMA_VERSION,
    Holding,
    PortfolioRecord,
    PortfolioStore,
)
from pysharpe.exceptions import PySharpeError
from pysharpe.execution.rebalance import rename_holdings_columns


def _portfolio_from_upload(
    content: bytes, filename: str, name: str, as_of: date
) -> PortfolioRecord:
    """Adapt a broker value CSV or an existing snapshot to validated records.

    CSV values are explicitly base-currency CAD amounts. Prices, fees, and
    classifications are never inferred. JSON snapshots retain their metadata.
    Nothing is persisted until the user reviews and saves the parsed record.
    """
    if filename.lower().endswith(".json"):
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError("A snapshot must be a JSON object.")
        version = payload.get("schema_version", PORTFOLIO_SCHEMA_VERSION)
        if type(version) is not int or not 1 <= version <= PORTFOLIO_SCHEMA_VERSION:
            raise ValueError("This snapshot version is not supported by this build.")
        return replace(PortfolioRecord.from_dict(payload), name=name)

    frame = rename_holdings_columns(pd.read_csv(io.BytesIO(content)))
    if frame.columns.duplicated().any():
        raise ValueError("The CSV contains ambiguous duplicate columns.")
    if frame.empty or not {"ticker", "current_value"}.issubset(frame.columns):
        raise ValueError(
            "Include ticker and market value columns; values must be in CAD."
        )
    holdings = []
    for row in frame.to_dict(orient="records"):
        ticker = row["ticker"]
        if pd.isna(ticker) or not str(ticker).strip():
            raise ValueError("Every row needs a ticker.")
        ticker = str(ticker).strip().upper()
        value = float(row["current_value"])
        if not np.isfinite(value) or value < 0:
            raise ValueError(
                f"Market value for {ticker} must be finite and non-negative."
            )
        shares = row.get("shares")
        shares = None if pd.isna(shares) else float(shares)
        if shares is not None and (not np.isfinite(shares) or shares < 0):
            raise ValueError(
                f"Share count for {ticker} must be finite and non-negative."
            )
        account = row.get("account")
        account = None if pd.isna(account) else str(account).strip()
        holdings.append(Holding(ticker, value, shares, account, ticker == "CASH"))
    return PortfolioRecord(name=name, as_of=as_of, holdings=tuple(holdings))


def _render_import(store: PortfolioStore, *, expanded: bool = False) -> None:
    with st.expander("Import a portfolio", expanded=expanded):
        st.write(
            "Upload a holdings CSV with ticker and market value columns in CAD, "
            "or a PySharpe snapshot JSON with its saved classifications and fees."
        )
        uploaded = st.file_uploader(
            "Portfolio file", type=["csv", "json"], key="ps_holdings_upload"
        )
        name = st.text_input("Portfolio name", value="my-tfsa", key="ps_import_name")
        as_of = st.date_input("Holdings as of", key="ps_import_date")
        if uploaded is None:
            st.caption("CSV: ticker, market_value, and optionally shares and account.")
            return
        try:
            store.path_for(name)  # Validate the destination before any write.
            record = _portfolio_from_upload(
                uploaded.getvalue(), uploaded.name, name, as_of
            )
            from pysharpe.analysis.portfolio_analytics import analyse_portfolio

            report = analyse_portfolio(record)
        except (ValueError, TypeError, KeyError, PySharpeError, OSError) as exc:
            st.error(f"Could not import this file: {exc}")
            return
        st.dataframe(
            pd.DataFrame(
                {"Ticker": h.ticker, "Value": h.market_value, "Shares": h.shares}
                for h in record.holdings
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{len(record.holdings)} positions · {record.base_currency} "
            f"{report.fund_costs.total_value:,.2f} · "
            f"Unknown-fee weight {report.fund_costs.unknown_weight:.1%}. "
            "CSV imports leave fees and classifications unknown."
        )
        replace_existing = False
        if store.exists(name):
            replace_existing = st.checkbox(
                f"Replace the existing portfolio named {name}"
            )
        if st.button(
            "Save portfolio",
            type="primary",
            disabled=store.exists(name) and not replace_existing,
            key="ps_import_save",
        ):
            try:
                store.save(record)
            except OSError as exc:
                st.error(f"Could not save this portfolio: {exc}")
                return
            st.session_state["ps_import_complete"] = name
            st.rerun()
