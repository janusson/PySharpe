"""Trade-cost estimation and the recurring-fund-expense double-count guard.

Two distinct families of cost live in PySharpe and must never be conflated:

* **Trading costs** — commissions, currency conversion, bid-ask spread and
  slippage — estimated here for *proposed* trades.  Actual recorded commission
  charges already exist as
  :attr:`pysharpe.guardrails.tax_compliance.TransactionRecord.commission` and
  must be read, never re-derived.
* **Recurring fund expenses** — a fund's MER.  The observed price series
  PySharpe downloads are already *net of fund expenses* (adjusted close), so a
  MER must **not** be subtracted again from such a series.

The units here deliberately mirror the existing dialects so a backtest and a
live plan agree about the same trade:

* ``fx_fee_bps`` matches :attr:`pysharpe.config.ExecutionConfig.fx_fee_bps`.
* ``spread_pct`` / ``slippage_pct`` match
  :class:`pysharpe.analysis.backtest_engine.HistoricalBacktester` and are
  charged identically: the *full* spread is paid as a half-spread per side.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from pysharpe.exceptions import DataValidationError

#: How a return series treats recurring fund expenses.
#:
#: * ``net_of_expenses`` — already net of fund fees (observed adjusted prices);
#:   a MER must never be deducted again.
#: * ``gross_of_expenses`` — a synthetic series built from underlying assets
#:   with no fund fee applied; a MER may be deducted exactly once.
#: * ``estimated_net`` — a series a fund fee has already been removed from.
FeeBasis = Literal["net_of_expenses", "gross_of_expenses", "estimated_net"]

_BASES_REJECTING_MER_DEDUCTION: frozenset[FeeBasis] = frozenset(
    {"net_of_expenses", "estimated_net"}
)

#: Default column aliases accepted for the traded notional.
_NOTIONAL_ALIASES = (
    "notional",
    "recommended_allocation",
    "market_value",
    "current_value",
    "value",
)

_INTEGRAL_BPS = 10_000.0
_UNIT_TOLERANCE = 1e-12


@dataclass(frozen=True)
class TradeCostModel:
    """Configurable trading-cost assumptions for a set of proposed orders.

    All defaults are neutral (``0.0``); a zero-cost projection must always be
    visible as an assumption rather than silently assumed to be free.

    Attributes:
        commission_per_order: Fixed commission in CAD per executed order.
        fx_fee_bps: Currency-conversion fee in basis points of converted
            notional.
        spread_pct: *Full* quoted bid-ask spread as a decimal fraction, charged
            as a half-spread per side.
        slippage_pct: One-way price impact as a decimal fraction of notional.
    """

    commission_per_order: float = 0.0
    fx_fee_bps: float = 0.0
    spread_pct: float = 0.0
    slippage_pct: float = 0.0

    def __post_init__(self) -> None:
        for label, value in (
            ("commission_per_order", self.commission_per_order),
            ("fx_fee_bps", self.fx_fee_bps),
            ("spread_pct", self.spread_pct),
            ("slippage_pct", self.slippage_pct),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise DataValidationError(
                    f"TradeCostModel.{label} must be a non-negative finite "
                    f"number; got {value}"
                )

    @property
    def is_zero_cost(self) -> bool:
        """Return ``True`` when every cost component is neutral/zero."""

        return (
            self.commission_per_order == 0.0
            and self.fx_fee_bps == 0.0
            and self.spread_pct == 0.0
            and self.slippage_pct == 0.0
        )


@dataclass(frozen=True)
class OrderCostEstimate:
    """Estimated cost breakdown for a single proposed order.

    Attributes:
        ticker: The instrument traded.
        notional: Signed traded notional in base currency (buys positive).
        commission: Fixed commission component.
        spread_cost: Half-spread component.
        slippage_cost: Slippage component.
        fx_cost: Currency-conversion component.
        total_cost: Sum of the four components.
        fx_required: Whether the order required a currency conversion.
    """

    ticker: str
    notional: float
    commission: float
    spread_cost: float
    slippage_cost: float
    fx_cost: float
    total_cost: float
    fx_required: bool


@dataclass(frozen=True)
class TradeCostReport:
    """Estimated trading costs for a batch of proposed orders.

    Attributes:
        estimates: Per-order cost estimates.
        total_cost: Sum of all per-order totals.
        total_commission: Sum of commission components.
        total_spread: Sum of spread components.
        total_slippage: Sum of slippage components.
        total_fx: Sum of FX-conversion components.
        zero_cost_assumed: ``True`` when the model assumes no cost at all.
        basis: Always ``"estimated"`` — these are projections, not recorded
            charges.
    """

    estimates: tuple[OrderCostEstimate, ...]
    total_cost: float
    total_commission: float
    total_spread: float
    total_slippage: float
    total_fx: float
    zero_cost_assumed: bool
    basis: Literal["estimated"] = "estimated"


def _resolve_notional_column(orders: pd.DataFrame, notional_column: str | None) -> str:
    if notional_column is not None:
        if notional_column not in orders.columns:
            raise DataValidationError(
                f"Orders are missing the requested notional column {notional_column!r}"
            )
        return notional_column
    for candidate in _NOTIONAL_ALIASES:
        if candidate in orders.columns:
            return candidate
    raise DataValidationError(
        f"Orders must include a notional column (one of {', '.join(_NOTIONAL_ALIASES)})"
    )


def estimate_order_costs(
    orders: pd.DataFrame,
    model: TradeCostModel,
    *,
    fx_required: Mapping[str, bool] | None = None,
    notional_column: str | None = None,
) -> TradeCostReport:
    """Estimate trading costs for *orders* under *model*.

    Args:
        orders: A frame with a ``ticker`` column and a traded-notional column.
            Positive notionals are buys; negative notionals are sells.  An
            optional ``side`` column (``"buy"``/``"sell"``) flips the sign of
            an otherwise-positive notional.
        model: The cost assumptions.
        fx_required: Optional per-ticker flag indicating a currency conversion
            is required for that order.
        notional_column: Explicit notional column name; auto-detected when
            omitted.

    Returns:
        A :class:`TradeCostReport` labelled ``estimated``.

    Raises:
        DataValidationError: If the frame lacks a ticker or notional column, or
            contains non-finite notionals.
    """

    if "ticker" not in orders.columns:
        raise DataValidationError("Orders must include a 'ticker' column")
    column = _resolve_notional_column(orders, notional_column)
    fx_flags = fx_required or {}
    has_side = "side" in orders.columns

    estimates: list[OrderCostEstimate] = []
    total_commission = 0.0
    total_spread = 0.0
    total_slippage = 0.0
    total_fx = 0.0
    for row_map in orders.to_dict(orient="records"):
        ticker = str(row_map["ticker"]).strip()
        raw_notional = float(row_map[column])
        if not math.isfinite(raw_notional):
            raise DataValidationError(
                f"Notional for {ticker!r} must be finite; got {raw_notional}"
            )
        if has_side:
            side = str(row_map["side"]).strip().lower()
            if side in ("sell", "s"):
                raw_notional = -abs(raw_notional)
            elif side in ("buy", "b"):
                raw_notional = abs(raw_notional)
        magnitude = abs(raw_notional)
        requires_fx = bool(fx_flags.get(ticker, False))

        commission = model.commission_per_order
        spread_cost = magnitude * (model.spread_pct / 2.0)
        slippage_cost = magnitude * model.slippage_pct
        fx_cost = magnitude * (model.fx_fee_bps / _INTEGRAL_BPS) if requires_fx else 0.0
        total = commission + spread_cost + slippage_cost + fx_cost

        total_commission += commission
        total_spread += spread_cost
        total_slippage += slippage_cost
        total_fx += fx_cost
        estimates.append(
            OrderCostEstimate(
                ticker=ticker,
                notional=raw_notional,
                commission=commission,
                spread_cost=spread_cost,
                slippage_cost=slippage_cost,
                fx_cost=fx_cost,
                total_cost=total,
                fx_required=requires_fx,
            )
        )

    return TradeCostReport(
        estimates=tuple(estimates),
        total_cost=total_commission + total_spread + total_slippage + total_fx,
        total_commission=total_commission,
        total_spread=total_spread,
        total_slippage=total_slippage,
        total_fx=total_fx,
        zero_cost_assumed=model.is_zero_cost,
    )


def estimate_plan_costs(
    orders: Sequence[Mapping[str, object]],
    model: TradeCostModel,
    *,
    fx_required: Mapping[str, bool] | None = None,
) -> TradeCostReport:
    """Estimate trading costs from a sequence of order mappings.

    A thin convenience wrapper over :func:`estimate_order_costs` for callers
    that already hold plain dicts (e.g. rows pulled from a plan).
    """

    return estimate_order_costs(pd.DataFrame(orders), model, fx_required=fx_required)


def deduct_recurring_expense(
    returns: pd.Series,
    *,
    annual_mer: float,
    basis: FeeBasis,
    periods_per_year: int = 252,
) -> pd.Series:
    """Deduct a recurring fund expense from a *gross* return series once.

    The convention: ``annual_mer`` is pro-rated uniformly across the periods in
    the series (``annual_mer / periods_per_year``) and subtracted exactly once.

    Args:
        returns: A periodic return series.
        annual_mer: The fund's decimal MER (``0.0009``), never percentage
            points.
        basis: The fee basis of ``returns``.  A ``net_of_expenses`` or
            ``estimated_net`` series already reflects fund fees and is rejected
            to prevent double-counting.
        periods_per_year: Periods per year used to pro-rate the fee.

    Returns:
        ``returns - annual_mer / periods_per_year``.

    Raises:
        DataValidationError: If ``basis`` already accounts for fund expenses,
            the MER is outside ``[0, 0.10)``, or ``periods_per_year`` is not
            positive.
    """

    if basis in _BASES_REJECTING_MER_DEDUCTION:
        raise DataValidationError(
            f"Cannot deduct a recurring fund expense from a {basis!r} return "
            "series: it already reflects fund fees (double-count). Observed "
            "adjusted-price series are 'net_of_expenses'."
        )
    if not math.isfinite(annual_mer) or not 0.0 <= annual_mer < 0.10:
        raise DataValidationError(
            f"annual_mer must be a decimal fraction in [0, 0.10); got {annual_mer}"
        )
    if periods_per_year <= 0:
        raise DataValidationError(
            f"periods_per_year must be positive; got {periods_per_year}"
        )
    return returns - (annual_mer / periods_per_year)


__all__ = [
    "FeeBasis",
    "OrderCostEstimate",
    "TradeCostModel",
    "TradeCostReport",
    "deduct_recurring_expense",
    "estimate_order_costs",
    "estimate_plan_costs",
]
