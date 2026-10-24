"""Read-only exposure and fund-cost analytics over a portfolio snapshot.

Every function here is a *pure function of a single* :class:`PortfolioRecord`.
No ``get_settings()``, no file I/O, and no network access happens inside the
calculations, mirroring the stateless contract of :mod:`pysharpe.metrics`.
That discipline is what makes a snapshot from March reproduce the March answer
after the live metadata changes in June.

Conventions (see ``docs/portfolio_analytics.md``):

* Exposures are computed in **value space**:
  ``E(c) = sum_i w_i * e(i, c)`` where ``w_i = V_i / sum_j max(V_j, 0)``.
* A missing taxonomy on an instrument is reported as ``UNKNOWN``; a fund whose
  look-through rows do not sum to 1.0 leaves the residual visible as
  ``UNCLASSIFIED``.  Neither is ever renormalised away.
* MERs are decimal fractions (``0.0009``), never percentage points.
* Fund expenses are an *estimate* derived from stated rates and stated
  portfolio values, not an invoice for a realised charge.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING

from pysharpe.exceptions import DataValidationError

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from pysharpe.data.portfolio import (
        ConstituentHolding,
        InstrumentRecord,
        PortfolioRecord,
        Provenance,
    )

logger = logging.getLogger(__name__)

#: The single explicit residual category for look-through gaps.
UNCLASSIFIED = "UNCLASSIFIED"
#: The single explicit category for an instrument whose taxonomy is missing.
UNKNOWN = "UNKNOWN"
#: The category cash and cash-like balances are reported under.
CASH_CATEGORY = "Cash"
#: Default exposure taxonomies available in the existing architecture.
DEFAULT_TAXONOMIES: tuple[str, ...] = ("region", "asset_class", "currency")

#: Categories excluded from the *coverage* ratio (cash is not an exposure and
#: the two residual buckets are not investable categories).
_COVERAGE_EXCLUDED = frozenset({UNKNOWN, UNCLASSIFIED, CASH_CATEGORY})

_UNIT_TOLERANCE = 1e-9
_SUM_TOLERANCE = 1e-12

# category -> (aggregated weight, contributing provenances)
_Contribution = dict[str, tuple[float, tuple["Provenance", ...]]]


@dataclass(frozen=True)
class CategoryExposure:
    """Aggregated portfolio exposure to a single category.

    Attributes:
        taxonomy: The exposure dimension.
        category: The category within that dimension.
        weight: Portfolio weight exposed to the category (``E(c)``).
        dollar_value: ``weight * total_value`` in base-currency dollars.
        is_estimate: ``True`` when any contributing fact is an estimate.
        stale: ``True`` when any contributing fact is older than the staleness
            horizon.
        oldest_retrieved_at: Earliest ``retrieved_at`` among contributors.
        sources: Distinct provenance sources contributing to the category.
    """

    taxonomy: str
    category: str
    weight: float
    dollar_value: float
    is_estimate: bool
    stale: bool
    oldest_retrieved_at: datetime | None
    sources: tuple[str, ...]


@dataclass(frozen=True)
class ExposureReport:
    """Portfolio exposures across one or more taxonomies.

    Attributes:
        total_value: Sum of non-negative holding market values (base currency).
        invested_weight: ``1 - E(Cash)``; never conflated with coverage.
        negative_value_excluded: Absolute value of any negative positions that
            were excluded from weights (shorts are out of scope).
        coverage: Per-taxonomy fraction in named, investable categories.
        by_taxonomy: Category exposures, keyed by taxonomy.
        as_of: Snapshot date used for staleness evaluation.
    """

    total_value: float
    invested_weight: float
    negative_value_excluded: float
    coverage: dict[str, float]
    by_taxonomy: dict[str, tuple[CategoryExposure, ...]]
    as_of: date | None

    def categories(self, taxonomy: str) -> tuple[CategoryExposure, ...]:
        """Return the aggregated categories for *taxonomy* (empty if unknown)."""

        return self.by_taxonomy.get(taxonomy, ())

    def weight_of(self, taxonomy: str, category: str) -> float:
        """Return ``E(category)`` for *taxonomy*, or ``0.0`` when absent."""

        for exposure in self.categories(taxonomy):
            if exposure.category == category:
                return exposure.weight
        return 0.0


@dataclass(frozen=True)
class HoldingCost:
    """Per-holding contribution to the estimated recurring fund expense.

    Attributes:
        ticker: Instrument ticker (or ``CASH``).
        market_value: Position value in base currency.
        weight: Position weight in the portfolio.
        mer: Decimal MER, or ``None`` when unknown.
        management_fee: Declared management-fee portion, if published.
        estimated_annual_expense: ``market_value * mer`` when known.
        non_management_residual: ``mer - management_fee`` when both are known.
        is_estimate: ``True`` when the expense figure is an estimate.
        stale: ``True`` when the expense fact is older than the horizon.
        provenance: Provenance of the expense figure.
    """

    ticker: str
    market_value: float
    weight: float
    mer: float | None
    management_fee: float | None
    estimated_annual_expense: float | None
    non_management_residual: float | None
    is_estimate: bool
    stale: bool
    provenance: Provenance | None


@dataclass(frozen=True)
class FundCostReport:
    """Recurring fund-cost figures, reported with explicit data coverage.

    The report deliberately exposes two MER figures and a lower-bound expense
    so that a missing fee can never masquerade as a silent zero.

    Attributes:
        total_value: Sum of non-negative holding market values.
        weighted_mer_known: ``sum w_i m_i / known_weight`` over known fees.
        weighted_mer_lower_bound: ``sum w_i m_i`` over known fees,
            un-renormalised (a portfolio-level lower bound).
        estimated_expense_lower_bound: ``sum V_i m_i`` in CAD/yr over known
            fees (a lower bound when coverage is partial).
        known_weight: Portfolio weight with a known MER.
        unknown_weight: ``1 - known_weight``.
        is_lower_bound: ``True`` when ``unknown_weight > 0``.
        holdings: Per-holding cost rows.
    """

    total_value: float
    weighted_mer_known: float | None
    weighted_mer_lower_bound: float
    estimated_expense_lower_bound: float
    known_weight: float
    unknown_weight: float
    is_lower_bound: bool
    holdings: tuple[HoldingCost, ...]


@dataclass(frozen=True)
class PortfolioAnalyticsReport:
    """Bundle of exposure and fund-cost analytics for one snapshot.

    Attributes:
        portfolio_name: Portfolio identifier.
        base_currency: Currency all dollar figures are expressed in.
        as_of: Snapshot date.
        exposures: The exposure report.
        fund_costs: The fund-cost report.
        inputs_hash: Deterministic hash of the snapshot inputs.
    """

    portfolio_name: str
    base_currency: str
    as_of: date | None
    exposures: ExposureReport
    fund_costs: FundCostReport
    inputs_hash: str


# ---------------------------------------------------------------------------
# Look-through resolution
# ---------------------------------------------------------------------------


def _is_stale(
    provenance: Provenance | None,
    evaluation_date: date | None,
    max_age_days: int,
) -> bool:
    if provenance is None or evaluation_date is None:
        return False
    return (evaluation_date - provenance.as_of).days > max_age_days


def _direct_classification(
    instrument: InstrumentRecord, taxonomy: str
) -> _Contribution:
    rows = [row for row in instrument.classifications if row.taxonomy == taxonomy]
    if not rows:
        return {UNKNOWN: (1.0, ())}
    result: _Contribution = {}
    for row in rows:
        existing = result.get(row.category)
        if existing is None:
            result[row.category] = (row.weight, (row.provenance,))
        else:
            result[row.category] = (
                existing[0] + row.weight,
                existing[1] + (row.provenance,),
            )
    return result


def _fund_provenance(
    instrument: InstrumentRecord | None,
    fund_rows: Sequence[ConstituentHolding],
) -> tuple[Provenance, ...]:
    provenances = [row.provenance for row in fund_rows]
    if instrument is not None:
        provenances.extend(row.provenance for row in instrument.classifications)
        if instrument.expense is not None:
            provenances.append(instrument.expense)
    return tuple(provenances)


def _resolve_instrument_exposure(
    ticker: str,
    taxonomy: str,
    *,
    instruments: Mapping[str, InstrumentRecord],
    constituents: Mapping[str, Sequence[ConstituentHolding]],
    depth: int,
    max_depth: int,
    visited: frozenset[str],
    as_constituent: bool = False,
) -> _Contribution:
    """Resolve ``e(ticker, .)`` for *taxonomy* via recursive look-through.

    An ETF's constituent row may name either another instrument (recursed into)
    or a declared exposure sleeve.  For the ``region`` taxonomy a constituent
    key with no instrument record — e.g. an ISO country code — is treated as a
    literal region label rather than ``UNKNOWN``; all other taxonomies fall back
    to ``UNKNOWN`` so a missing classification stays visible.
    """

    if ticker.strip().upper() == "CASH":
        return {CASH_CATEGORY: (1.0, ())}

    fund_rows = constituents.get(ticker, ())
    instrument = instruments.get(ticker)
    if not fund_rows:
        if instrument is None:
            if as_constituent and taxonomy == "region":
                return {ticker: (1.0, ())}
            return {UNKNOWN: (1.0, ())}
        return _direct_classification(instrument, taxonomy)

    if ticker in visited:
        raise DataValidationError(f"Circular ETF look-through detected at {ticker!r}")

    if depth >= max_depth:
        # Cannot recurse further; fall back to a direct classification if one
        # exists, otherwise the unresolved remainder is explicit.
        if instrument is not None:
            direct = _direct_classification(instrument, taxonomy)
            if UNKNOWN not in direct:
                return direct
        return {UNCLASSIFIED: (1.0, ())}

    total = sum(row.weight for row in fund_rows)
    if total > 1.0 + _UNIT_TOLERANCE:
        raise DataValidationError(
            f"Constituent weights for {ticker!r} sum to {total}, exceeding 1.0"
        )

    visited_next = visited | {ticker}
    result: _Contribution = {}
    for row in fund_rows:
        sub = _resolve_instrument_exposure(
            row.constituent_key,
            taxonomy,
            instruments=instruments,
            constituents=constituents,
            depth=depth + 1,
            max_depth=max_depth,
            visited=visited_next,
            as_constituent=True,
        )
        for category, (weight, provenances) in sub.items():
            add_weight = row.weight * weight
            add_prov = provenances + (row.provenance,)
            existing = result.get(category)
            if existing is None:
                result[category] = (add_weight, add_prov)
            else:
                result[category] = (
                    existing[0] + add_weight,
                    existing[1] + add_prov,
                )

    residual = 1.0 - total
    if residual > _UNIT_TOLERANCE:
        residual_prov = _fund_provenance(instrument, fund_rows)
        existing = result.get(UNCLASSIFIED)
        if existing is None:
            result[UNCLASSIFIED] = (residual, residual_prov)
        else:
            result[UNCLASSIFIED] = (
                existing[0] + residual,
                existing[1] + residual_prov,
            )
    return result


# ---------------------------------------------------------------------------
# Public analytics
# ---------------------------------------------------------------------------


def _positive_weights(
    record: PortfolioRecord,
) -> tuple[list[tuple[str, float, bool]], float, float]:
    """Return ``(holdings, total, excluded)`` over non-negative values.

    ``holdings`` is a list of ``(ticker, market_value, is_cash)`` tuples;
    negative market values are excluded from both the numerator and the
    denominator so that ``sum_i w_i == 1`` still holds.
    """

    entries: list[tuple[str, float, bool]] = []
    total = 0.0
    excluded = 0.0
    for holding in record.holdings:
        value = holding.market_value
        if value < 0.0:
            excluded += -value
            logger.warning(
                "Excluding negative market value for %s (%.2f) from weights",
                holding.ticker,
                value,
            )
            continue
        total += value
        entries.append((holding.ticker, value, holding.is_cash_position))
    return entries, total, excluded


def compute_exposures(
    record: PortfolioRecord,
    *,
    taxonomies: Sequence[str] = DEFAULT_TAXONOMIES,
    max_depth: int = 3,
    max_age_days: int = 400,
    as_of: date | None = None,
) -> ExposureReport:
    """Aggregate geographic / asset-class / currency exposures.

    Args:
        record: The portfolio snapshot to analyse.
        taxonomies: Exposure dimensions to compute.
        max_depth: Maximum ETF look-through recursion depth.
        max_age_days: Age beyond which a contributing fact is flagged stale.
        as_of: Evaluation date for staleness; defaults to ``record.as_of``.

    Returns:
        An :class:`ExposureReport` whose per-taxonomy exposures sum to 1.0.

    Raises:
        DataValidationError: If ``max_depth < 1``, the portfolio has no
            positive value, a classification does not sum to 1.0, an ETF
            look-through is circular, or a fund's constituents exceed 1.0.
    """

    if max_depth < 1:
        raise DataValidationError("max_depth must be >= 1")

    evaluation_date = as_of or record.as_of
    entries, total, excluded = _positive_weights(record)
    if total <= 0.0:
        raise DataValidationError("portfolio total value must be positive")

    instruments = {item.ticker: item for item in record.instruments}
    constituent_map: dict[str, list[ConstituentHolding]] = {}
    for row in record.constituents:
        constituent_map.setdefault(row.fund_ticker, []).append(row)
    constituents = {key: tuple(value) for key, value in constituent_map.items()}

    by_taxonomy: dict[str, tuple[CategoryExposure, ...]] = {}
    coverage: dict[str, float] = {}
    for taxonomy in taxonomies:
        weights: dict[str, float] = {}
        provenances: dict[str, list[Provenance]] = {}
        for ticker, value, _is_cash in entries:
            share = value / total
            contribution = _resolve_instrument_exposure(
                ticker,
                taxonomy,
                instruments=instruments,
                constituents=constituents,
                depth=0,
                max_depth=max_depth,
                visited=frozenset(),
            )
            for category, (fraction, provs) in contribution.items():
                weights[category] = weights.get(category, 0.0) + share * fraction
                provenances.setdefault(category, []).extend(provs)

        aggregate = sum(weights.values())
        if not math.isclose(aggregate, 1.0, abs_tol=_SUM_TOLERANCE):
            raise DataValidationError(
                f"Exposures for taxonomy {taxonomy!r} sum to {aggregate}, not 1.0"
            )

        exposures = tuple(
            _build_category_exposure(
                taxonomy,
                category,
                weights[category],
                total,
                provenances.get(category, []),
                evaluation_date=evaluation_date,
                max_age_days=max_age_days,
            )
            for category in sorted(weights)
        )
        by_taxonomy[taxonomy] = exposures
        coverage[taxonomy] = sum(
            exposure.weight
            for exposure in exposures
            if exposure.category not in _COVERAGE_EXCLUDED
        )

    cash_weight = sum(value for _ticker, value, is_cash in entries if is_cash) / total
    return ExposureReport(
        total_value=total,
        invested_weight=1.0 - cash_weight,
        negative_value_excluded=excluded,
        coverage=coverage,
        by_taxonomy=by_taxonomy,
        as_of=evaluation_date,
    )


def _build_category_exposure(
    taxonomy: str,
    category: str,
    weight: float,
    total: float,
    provenances: Sequence[Provenance],
    *,
    evaluation_date: date | None,
    max_age_days: int,
) -> CategoryExposure:
    oldest = min(
        (prov.retrieved_at for prov in provenances),
        default=None,
    )
    return CategoryExposure(
        taxonomy=taxonomy,
        category=category,
        weight=weight,
        dollar_value=weight * total,
        is_estimate=any(prov.is_estimate for prov in provenances),
        stale=any(
            _is_stale(prov, evaluation_date, max_age_days) for prov in provenances
        ),
        oldest_retrieved_at=oldest,
        sources=tuple(sorted({prov.source for prov in provenances})),
    )


def compute_fund_costs(
    record: PortfolioRecord,
    *,
    max_age_days: int = 400,
) -> FundCostReport:
    """Compute weighted-average MER and estimated annual fund expenses.

    Cash balances are treated as a known ``0.0`` MER; an instrument whose MER
    is absent contributes to ``unknown_weight`` and never to a fabricated zero.

    Raises:
        DataValidationError: If the portfolio has no positive value.
    """

    entries, total, _excluded = _positive_weights(record)
    if total <= 0.0:
        raise DataValidationError("portfolio total value must be positive")

    instruments = {item.ticker: item for item in record.instruments}
    evaluation_date = record.as_of

    rows: list[HoldingCost] = []
    weighted_known = 0.0
    known_weight = 0.0
    expense_lower = 0.0
    for ticker, value, is_cash in entries:
        weight = value / total
        instrument = instruments.get(ticker)
        if is_cash:
            mer: float | None = 0.0
            management_fee: float | None = None
            provenance: Provenance | None = None
        elif instrument is None:
            mer = None
            management_fee = None
            provenance = None
        else:
            mer, management_fee, provenance = instrument.effective_expense(
                evaluation_date
            )

        estimated = value * mer if mer is not None else None
        residual = (
            mer - management_fee
            if mer is not None and management_fee is not None
            else None
        )
        if mer is not None:
            weighted_known += weight * mer
            known_weight += weight
            expense_lower += value * mer

        rows.append(
            HoldingCost(
                ticker=ticker,
                market_value=value,
                weight=weight,
                mer=mer,
                management_fee=management_fee,
                estimated_annual_expense=estimated,
                non_management_residual=residual,
                is_estimate=provenance.is_estimate if provenance else False,
                stale=_is_stale(provenance, evaluation_date, max_age_days),
                provenance=provenance,
            )
        )

    unknown_weight = 1.0 - known_weight
    weighted_mer_known = weighted_known / known_weight if known_weight > 0.0 else None
    return FundCostReport(
        total_value=total,
        weighted_mer_known=weighted_mer_known,
        weighted_mer_lower_bound=weighted_known,
        estimated_expense_lower_bound=expense_lower,
        known_weight=known_weight,
        unknown_weight=unknown_weight,
        is_lower_bound=unknown_weight > _UNIT_TOLERANCE,
        holdings=tuple(rows),
    )


def compute_inputs_hash(
    record: PortfolioRecord, *, artifact_version: str = "v1"
) -> str:
    """Return a deterministic SHA-256 hash of the snapshot inputs.

    The hash covers the canonical JSON serialisation of the record plus the
    ``artifact_version``; two runs on the same snapshot must yield the same
    hash regardless of live metadata.
    """

    canonical = json.dumps(
        record.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    payload = f"{artifact_version}\n{canonical}".encode()
    return hashlib.sha256(payload).hexdigest()


def analyse_portfolio(
    record: PortfolioRecord,
    *,
    taxonomies: Sequence[str] = DEFAULT_TAXONOMIES,
    max_depth: int = 3,
    max_age_days: int = 400,
) -> PortfolioAnalyticsReport:
    """Compute exposures and fund costs for *record* as a single report."""

    return PortfolioAnalyticsReport(
        portfolio_name=record.name,
        base_currency=record.base_currency,
        as_of=record.as_of,
        exposures=compute_exposures(
            record,
            taxonomies=taxonomies,
            max_depth=max_depth,
            max_age_days=max_age_days,
        ),
        fund_costs=compute_fund_costs(record, max_age_days=max_age_days),
        inputs_hash=compute_inputs_hash(record),
    )


__all__ = [
    "CASH_CATEGORY",
    "DEFAULT_TAXONOMIES",
    "UNCLASSIFIED",
    "UNKNOWN",
    "CategoryExposure",
    "ExposureReport",
    "FundCostReport",
    "HoldingCost",
    "PortfolioAnalyticsReport",
    "analyse_portfolio",
    "compute_exposures",
    "compute_fund_costs",
    "compute_inputs_hash",
]
