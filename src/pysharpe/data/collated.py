"""Loading of collated portfolio price artefacts.

The collated CSV (``<portfolio>_collated.csv``) is the hand-off point
between the data pipeline and the computation layer: the collation service
writes it, and the optimiser, the rebalance workflow, and the plotting
workflows all read it back.  The read-and-align rules live here so every
consumer interprets the artefact the same way.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["load_collated_prices", "collated_csv_path"]


def collated_csv_path(export_dir: Path | str, portfolio_name: str) -> Path:
    """Return the path of the collated price CSV for *portfolio_name*.

    Parameters
    ----------
    export_dir :
        Directory holding the optimisation artefacts.
    portfolio_name :
        Portfolio identifier (the CSV stem without the ``_collated`` suffix).

    Returns
    -------
    pathlib.Path
        Path to ``<portfolio_name>_collated.csv``.
    """

    return Path(export_dir) / f"{portfolio_name}_collated.csv"


def load_collated_prices(
    csv_path: Path,
    *,
    time_constraint: str | None = None,
) -> pd.DataFrame:
    """Read a collated price CSV and align it to a date range.

    The date index is parsed and sorted, an optional *time_constraint*
    (an ISO date) trims the history from that date onward, and interior
    gaps are forward-filled so instruments quoted on different calendars
    line up.  Rows outside a column's observed range are left as ``NaN``.

    Callers are responsible for rejecting an empty result; the frame is
    empty when the CSV holds no rows for the requested range.

    Parameters
    ----------
    csv_path :
        Path to the collated CSV.
    time_constraint :
        Optional ISO date; when given, only observations from that date
        onward are returned.

    Returns
    -------
    pandas.DataFrame
        Price frame indexed by date with one column per ticker.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist.
    """

    frame = pd.read_csv(csv_path, parse_dates=True, index_col="Date")
    if time_constraint:
        frame = frame.sort_index()
        frame = frame.loc[time_constraint:]

    if frame.isnull().values.any():
        frame = frame.ffill()

    return frame
