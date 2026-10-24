"""Shared contract for the harmonized performance-comparison pipeline.

The dashboard's comparison table, the benchmark analytics, and the
optimiser must all report *comparable* numbers.  That requires three
things to be identical everywhere:

* the Bayes-Stein shrinkage floor (the estimator's shrinkage intensity),
* the risk-free rate used for the Sharpe ratio, and
* the MER + account-specific tax drag applied to shrunk expected returns.

The constants and the drag application live here so a change to one
consumer cannot silently break the equivalence the others depend on.
"""

from __future__ import annotations

import pandas as pd

from pysharpe.optimization.expected_returns import DEFAULT_SHRINKAGE_FLOOR
from pysharpe.optimization.tax_location import (
    AssetLocationEngine,
    AssetTaxCharacteristics,
    TaxProfile,
)

__all__ = [
    "DEFAULT_RISK_FREE_RATE",
    "DEFAULT_SHRINKAGE_FLOOR",
    "apply_account_drag",
]

#: Risk-free rate used by the harmonized comparison pipeline.  Matches
#: PyPortfolioOpt's ``portfolio_performance`` default so the optimized,
#: custom-mix, and benchmark rows are directly comparable.
DEFAULT_RISK_FREE_RATE: float = 0.02


def apply_account_drag(
    mu: pd.Series,
    *,
    tax_profile: TaxProfile | None,
    asset_characteristics: dict[str, AssetTaxCharacteristics] | None,
    account: str,
) -> pd.Series:
    """Subtract MER and account-specific tax drag from shrunk expected returns.

    Mirrors the optimiser's net-return path: each asset's pre-drag return
    is routed through
    :meth:`AssetLocationEngine.compute_tax_adjusted_return
    <pysharpe.optimization.tax_location.AssetLocationEngine.compute_tax_adjusted_return>`
    which deducts MER, foreign withholding tax, and income tax drag for
    the target account.  Assets without characteristics pass through
    unadjusted (no MER/tax information available), consistent with the
    optimiser's 1-D fallback.

    Parameters
    ----------
    mu :
        Shrunk (pre-drag) annualised expected returns.
    tax_profile :
        Investor's marginal tax profile.  When ``None`` no drag is applied.
    asset_characteristics :
        Ticker to tax characteristics used by the engine.  Assets missing
        from the mapping are left unadjusted.
    account :
        Account label for the drag calculation.

    Returns
    -------
    pandas.Series
        A new series with the drag applied.
    """

    if tax_profile is None:
        return mu.copy()

    engine = AssetLocationEngine(tax_profile)
    chars = asset_characteristics or {}
    adjusted = mu.copy()
    for ticker, ret in adjusted.items():
        char = chars.get(str(ticker))
        if char is not None:
            adjusted[ticker] = engine.compute_tax_adjusted_return(
                float(ret), char, account
            )
    return adjusted
