"""Shared normalisation helpers for wide price frames.

A "wide" price frame has dates on the index and one column per instrument.
Several ingestion paths (dashboard cache, category aggregation, collated
artefacts) need the same gap-filling policy, so the rule lives here once
rather than being re-implemented per call site.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["ffill_within_observed_range", "latest_prices_from_frame"]


def ffill_within_observed_range(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill interior gaps without extrapolating before or after observations.

    Missing values are forward-filled only when the surrounding dates carry
    observations for the same instrument.  Leading and trailing gaps are
    left untouched, so no price is ever carried backwards in time (which
    would introduce lookahead bias) or forwards past the last known quote.

    Parameters
    ----------
    frame :
        Price frame indexed by date with one column per instrument.

    Returns
    -------
    pandas.DataFrame
        A new frame with interior gaps forward-filled.  The input is not
        modified.
    """

    observed = frame.notna()
    in_range = observed.cummax() & observed.iloc[::-1].cummax().iloc[::-1]
    return frame.ffill().where(in_range)


def latest_prices_from_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract the most recent non-null price for every ticker in *frame*.

    Only numeric columns are considered.  Gaps are forward-filled so an
    instrument that stopped quoting still reports its last known price,
    and tickers with no usable price at all are dropped.

    Parameters
    ----------
    frame :
        Price frame indexed by date with one column per ticker.

    Returns
    -------
    pandas.DataFrame
        Table with ``ticker`` and ``latest_price`` columns, sorted by the
        order the tickers appear in *frame*.  Empty when no price is
        available.
    """

    if frame.empty:
        return pd.DataFrame(columns=["ticker", "latest_price"])

    numeric = frame.select_dtypes("number")
    if numeric.empty:
        return pd.DataFrame(columns=["ticker", "latest_price"])

    latest = numeric.ffill().iloc[-1].dropna()
    result = latest.rename_axis("ticker").reset_index(name="latest_price")
    result["ticker"] = result["ticker"].astype(str).str.strip()
    return result
