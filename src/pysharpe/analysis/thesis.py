"""Falsifiable portfolio theses and their benchmark comparison.

A *thesis* states a dated research hypothesis about a caller-supplied ETF
basket relative to a named benchmark. This module validates the definition,
aligns the supplied price history once, and evaluates both legs through the
same estimator chain. The verdict is decided by a significance test that the
definition declares in advance, so a positive point estimate alone never counts
as support.

The module is pure: it fetches nothing, persists nothing, and recommends
nothing. Callers supply a price panel and receive a frozen record with a
versioned JSON contract. Definitions serialize to plain dictionaries so a
future portfolio store can persist them without this module inventing a
parallel file format.

Non-goals: security discovery, price or return forecasts, sentiment or news
inputs, expected-return narratives, trading signals, and allocation changes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..exceptions import DataValidationError
from ..metrics import (
    annualize_volatility,
    cagr,
    compute_returns,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)
from .tactical_momentum import MarketDataProvenance

SCHEMA_VERSION = "1.0"

#: Absolute tolerance for the declared basket weights. Definitions that do not
#: sum to one are rejected instead of being renormalised, because a residual
#: would be an unstated cash leg whose return is unknown.
WEIGHT_TOLERANCE = 1e-9

#: Fewest aligned observations that still permit volatility, Sharpe, and
#: tracking-error estimation. Below it, evaluation raises instead of returning
#: a plausible-looking statistic.
_MIN_ALIGNED_OBSERVATIONS = 3

THESIS_STATUSES: tuple[str, ...] = ("draft", "tested", "unsupported", "rejected")
EXPECTED_DIRECTIONS: tuple[str, ...] = ("outperform", "underperform", "diverge")

ThesisStatus = Literal["draft", "tested", "unsupported", "rejected"]
ExpectedDirection = Literal["outperform", "underperform", "diverge"]
ThesisVerdict = Literal["supported", "unsupported", "insufficient_evidence"]

#: Assumptions stated in every result so a reader can see what the comparison
#: holds constant across both legs.
_ASSUMPTIONS: tuple[str, ...] = (
    "basket_weights_held_constant_daily_rebalanced",
    "no_transaction_costs_applied",
    "no_expense_or_tax_adjustment_applied_series_used_as_supplied",
    "returns_from_listwise_complete_observations_never_filled",
    "estimator_chain_shared_by_both_legs",
)

#: Quantities this module cannot know from the inputs it accepts. They stay
#: unknown rather than being estimated, substituted, or assumed zero.
_UNKNOWNS: tuple[str, ...] = (
    "benchmark_constituent_concentration",
    "fund_expense_differential",
    "transaction_and_fx_costs",
    "withholding_tax_and_account_location",
)


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(
            f"{label} must be a non-empty string",
            suggestion=f"supply a human-readable value for {label}",
        )
    return value


@dataclass(frozen=True)
class ThesisDefinition:
    """A dated, testable hypothesis about a supplied ETF basket.

    Attributes:
        thesis_id (str): Stable identifier, e.g. ``"thesis-2025-01-ex-canada"``.
        name (str): Human-readable name.
        hypothesis (str): The falsifiable claim, stated in one or two sentences.
        benchmark_ticker (str): Benchmark identifier compared against the basket.
        constituents (tuple[tuple[str, float], ...]): Declared ``(ticker, weight)``
            pairs in declaration order. Weights are decimal fractions that must
            sum to 1.0 within :data:`WEIGHT_TOLERANCE`.
        base_currency (str): Currency in which both legs are expressed.
        as_of (date): Date the hypothesis was stated.
        basket_provenance (MarketDataProvenance): Source, vintage, currency, and
            price basis of the basket price history.
        benchmark_provenance (MarketDataProvenance): Provenance of the benchmark
            series.
        benchmark_rationale (str): Why this benchmark answers the hypothesis.
        expected_direction (ExpectedDirection): Declared outcome direction.
        confidence_level (float): One- or two-sided confidence level in (0.5, 1).
        min_observations (int): Aligned observations required for a verdict.
        start (date | None): Optional inclusive evaluation window start.
        end (date | None): Optional inclusive evaluation window end.
        status (ThesisStatus): Lifecycle status maintained by the researcher.
        notes (str | None): Optional free-text notes.

    The lifecycle ``status`` is the researcher's declaration and is never read
    to decide a verdict; verdicts come from :func:`evaluate_thesis` alone.

    Example:
        >>> from datetime import date
        >>> definition = ThesisDefinition(  # doctest: +SKIP
        ...     thesis_id="thesis-2025-01",
        ...     name="Ex-Canada tilt",
        ...     hypothesis="A CAD household basket ex-Canada outperforms VEQT.TO.",
        ...     benchmark_ticker="VEQT.TO",
        ...     constituents=(("VFV.TO", 0.6), ("VIU.TO", 0.4)),
        ...     base_currency="CAD",
        ...     as_of=date(2025, 1, 31),
        ...     basket_provenance=provenance,
        ...     benchmark_provenance=provenance,
        ...     benchmark_rationale="Global all-equity opportunity cost.",
        ... )
    """

    thesis_id: str
    name: str
    hypothesis: str
    benchmark_ticker: str
    constituents: tuple[tuple[str, float], ...]
    base_currency: str
    as_of: date
    basket_provenance: MarketDataProvenance
    benchmark_provenance: MarketDataProvenance
    benchmark_rationale: str
    expected_direction: ExpectedDirection = "outperform"
    confidence_level: float = 0.95
    min_observations: int = 252
    start: date | None = None
    end: date | None = None
    status: ThesisStatus = "draft"
    notes: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.thesis_id, "thesis_id")
        _require_text(self.name, "name")
        _require_text(self.hypothesis, "hypothesis")
        _require_text(self.benchmark_ticker, "benchmark_ticker")
        _require_text(self.base_currency, "base_currency")
        _require_text(self.benchmark_rationale, "benchmark_rationale")

        _check_currency(self.basket_provenance, "basket_provenance", self.base_currency)
        _check_currency(
            self.benchmark_provenance, "benchmark_provenance", self.base_currency
        )

        if self.expected_direction not in EXPECTED_DIRECTIONS:
            raise DataValidationError(
                f"expected_direction must be one of {EXPECTED_DIRECTIONS}; "
                f"got {self.expected_direction!r}",
                suggestion="declare the direction the hypothesis predicts",
            )
        if self.status not in THESIS_STATUSES:
            raise DataValidationError(
                f"status must be one of {THESIS_STATUSES}; got {self.status!r}"
            )

        level = self.confidence_level
        if (
            isinstance(level, bool)
            or not isinstance(level, (int, float))
            or not math.isfinite(float(level))
            or not 0.5 < float(level) < 1.0
        ):
            raise DataValidationError(
                f"confidence_level must be a finite decimal fraction in (0.5, 1.0); "
                f"got {level!r}"
            )

        observations = self.min_observations
        if (
            isinstance(observations, bool)
            or not isinstance(observations, int)
            or observations < _MIN_ALIGNED_OBSERVATIONS
        ):
            raise DataValidationError(
                "min_observations must be an integer of at least "
                f"{_MIN_ALIGNED_OBSERVATIONS}; got {observations!r}"
            )

        object.__setattr__(self, "as_of", _coerce_date(self.as_of, "as_of"))
        start = None if self.start is None else _coerce_date(self.start, "start")
        end = None if self.end is None else _coerce_date(self.end, "end")
        if start is not None and end is not None and start >= end:
            raise DataValidationError(
                f"start ({start.isoformat()}) must precede end ({end.isoformat()})"
            )
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

        if self.notes is not None and not isinstance(self.notes, str):
            raise DataValidationError("notes must be text when supplied")

        object.__setattr__(self, "constituents", _validated_constituents(self))

    @property
    def weights(self) -> dict[str, float]:
        """Return the declared basket weights keyed by ticker, in declared order."""

        return dict(self.constituents)

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned, JSON-compatible definition contract."""

        return {
            "schema_version": SCHEMA_VERSION,
            "thesis_id": self.thesis_id,
            "name": self.name,
            "hypothesis": self.hypothesis,
            "benchmark": {
                "ticker": self.benchmark_ticker,
                "rationale": self.benchmark_rationale,
                "provenance": _provenance_to_dict(self.benchmark_provenance),
            },
            "constituents": [
                {"ticker": ticker, "weight": weight}
                for ticker, weight in self.constituents
            ],
            "base_currency": self.base_currency,
            "as_of": self.as_of.isoformat(),
            "basket_provenance": _provenance_to_dict(self.basket_provenance),
            "expected_direction": self.expected_direction,
            "confidence_level": float(self.confidence_level),
            "min_observations": self.min_observations,
            "evaluation_window": {
                "start": None if self.start is None else self.start.isoformat(),
                "end": None if self.end is None else self.end.isoformat(),
            },
            "status": self.status,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ThesisDefinition:
        """Rebuild a definition from :meth:`to_dict` output.

        Args:
            payload (Mapping[str, Any]): Serialized definition contract.

        Returns:
            ThesisDefinition: Validated definition.

        Raises:
            DataValidationError: If a required field is missing or malformed.
        """

        if not isinstance(payload, Mapping):
            raise DataValidationError("thesis definition must be a mapping")
        version = payload.get("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise DataValidationError(
                f"unsupported thesis definition schema_version {version!r}; "
                f"this release reads {SCHEMA_VERSION!r}",
                suggestion="migrate the stored definition to the current schema",
            )
        benchmark = payload.get("benchmark")
        if not isinstance(benchmark, Mapping):
            raise DataValidationError(
                "thesis definition requires a 'benchmark' mapping with ticker and rationale"
            )
        window = payload.get("evaluation_window") or {}
        if not isinstance(window, Mapping):
            raise DataValidationError("evaluation_window must be a mapping")
        rows = payload.get("constituents")
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise DataValidationError(
                "constituents must be a sequence of {ticker, weight} rows"
            )
        constituents: list[tuple[str, float]] = []
        for row in rows:
            if not isinstance(row, Mapping) or set(row) != {"ticker", "weight"}:
                raise DataValidationError(
                    "each constituent row must contain exactly 'ticker' and 'weight'"
                )
            constituents.append((str(row["ticker"]), row["weight"]))

        return cls(
            thesis_id=_payload_text(payload, "thesis_id"),
            name=_payload_text(payload, "name"),
            hypothesis=_payload_text(payload, "hypothesis"),
            benchmark_ticker=_payload_text(benchmark, "ticker", "benchmark.ticker"),
            constituents=tuple(constituents),
            base_currency=_payload_text(payload, "base_currency"),
            as_of=_parse_date(payload.get("as_of"), "as_of"),
            basket_provenance=_provenance_from_dict(
                payload.get("basket_provenance"), "basket_provenance"
            ),
            benchmark_provenance=_provenance_from_dict(
                benchmark.get("provenance"), "benchmark.provenance"
            ),
            benchmark_rationale=_payload_text(
                benchmark, "rationale", "benchmark.rationale"
            ),
            expected_direction=payload.get("expected_direction", "outperform"),
            confidence_level=payload.get("confidence_level", 0.95),
            min_observations=payload.get("min_observations", 252),
            start=_parse_date(window.get("start"), "evaluation_window.start")
            if window.get("start") is not None
            else None,
            end=_parse_date(window.get("end"), "evaluation_window.end")
            if window.get("end") is not None
            else None,
            status=payload.get("status", "draft"),
            notes=payload.get("notes"),
        )


@dataclass(frozen=True)
class ThesisLegMetrics:
    """Risk and return of one side of the comparison.

    ``None`` marks a statistic the supplied data cannot support. It never means
    zero, and it is never replaced by a substitute estimate.

    Attributes:
        observations (int): Return observations used for this leg.
        cagr (float): Compound annual growth rate of the leg's value path.
        annualized_volatility (float): Annualised standard deviation of returns.
        maximum_drawdown (float): Deepest peak-to-trough decline, negative.
        sharpe_ratio (float | None): Annualised Sharpe ratio, ``None`` if undefined.
        sortino_ratio (float | None): Annualised Sortino ratio, ``None`` if undefined.
        largest_position_weight (float | None): Largest declared weight for the
            basket; ``None`` for a benchmark whose constituents are unknown.
        effective_holdings (float | None): ``1 / sum(w**2)`` for the basket;
            ``None`` for a benchmark whose constituents are unknown.
    """

    observations: int
    cagr: float
    annualized_volatility: float
    maximum_drawdown: float
    sharpe_ratio: float | None
    sortino_ratio: float | None
    largest_position_weight: float | None
    effective_holdings: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible leg contract."""

        return {
            "observations": self.observations,
            "cagr": _finite(self.cagr),
            "annualized_volatility": _finite(self.annualized_volatility),
            "maximum_drawdown": _finite(self.maximum_drawdown),
            "sharpe_ratio": _finite(self.sharpe_ratio),
            "sortino_ratio": _finite(self.sortino_ratio),
            "largest_position_weight": _finite(self.largest_position_weight),
            "effective_holdings": _finite(self.effective_holdings),
        }


@dataclass(frozen=True)
class ThesisSample:
    """Aligned observation window actually used by the evaluation.

    Attributes:
        first_observation (date): First aligned observation date.
        last_observation (date): Last aligned observation date.
        aligned_observations (int): Rows where every required series is present.
        excluded_observations (int): Rows in the requested window dropped for
            missing data. They are never filled.
        years (float): Calendar span between the first and last observation.
    """

    first_observation: date
    last_observation: date
    aligned_observations: int
    excluded_observations: int
    years: float

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible sample contract."""

        return {
            "first_observation": self.first_observation.isoformat(),
            "last_observation": self.last_observation.isoformat(),
            "aligned_observations": self.aligned_observations,
            "excluded_observations": self.excluded_observations,
            "years": _finite(self.years),
        }


@dataclass(frozen=True)
class ThesisComparison:
    """Basket-versus-benchmark difference and its uncertainty.

    Attributes:
        annualized_active_return (float): Arithmetic annualised mean of the
            periodic active return series (basket minus benchmark). This is the
            tested quantity.
        annualized_tracking_error (float): Annualised standard deviation of the
            same active return series.
        return_correlation (float | None): Pearson correlation of the periodic
            returns; ``None`` when either leg has no dispersion.
        t_statistic (float | None): Active-mean t statistic from a
            Newey-West standard error; ``None`` when dispersion is zero.
        p_value (float | None): One- or two-sided p value matching the declared
            direction.
        critical_value (float): Asymptotic critical value at the declared
            confidence level.
        alpha (float): ``1 - confidence_level``.
        test_metric (str): Metric the verdict was decided on.
        expected_direction (ExpectedDirection): Declared direction.
    """

    annualized_active_return: float
    annualized_tracking_error: float
    return_correlation: float | None
    t_statistic: float | None
    p_value: float | None
    critical_value: float
    alpha: float
    test_metric: str
    expected_direction: ExpectedDirection

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-compatible comparison contract."""

        return {
            "annualized_active_return": _finite(self.annualized_active_return),
            "annualized_tracking_error": _finite(self.annualized_tracking_error),
            "return_correlation": _finite(self.return_correlation),
            "t_statistic": _finite(self.t_statistic),
            "p_value": _finite(self.p_value),
            "critical_value": _finite(self.critical_value),
            "alpha": _finite(self.alpha),
            "test_metric": self.test_metric,
            "expected_direction": self.expected_direction,
        }


@dataclass(frozen=True)
class ThesisEvaluation:
    """Frozen evaluation record for one thesis against one price panel.

    Attributes:
        definition (ThesisDefinition): The evaluated definition.
        verdict (ThesisVerdict): ``supported``, ``unsupported``, or
            ``insufficient_evidence``.
        basket (ThesisLegMetrics): Basket-leg metrics.
        benchmark (ThesisLegMetrics): Benchmark-leg metrics.
        comparison (ThesisComparison): Difference, uncertainty, and the test
            that decided the verdict.
        sample (ThesisSample): Aligned observation window.
        warnings (tuple[str, ...]): ``"<code>: <detail>"`` entries in a fixed
            order. An empty tuple means none applied.
        assumptions (tuple[str, ...]): What the comparison holds constant.
        unknowns (tuple[str, ...]): Quantities this evaluation cannot know.
    """

    definition: ThesisDefinition
    verdict: ThesisVerdict
    basket: ThesisLegMetrics
    benchmark: ThesisLegMetrics
    comparison: ThesisComparison
    sample: ThesisSample
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...]
    unknowns: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the versioned, JSON-compatible evaluation contract."""

        return {
            "schema_version": SCHEMA_VERSION,
            "analysis": "thesis_evaluation",
            "thesis": self.definition.to_dict(),
            "verdict": self.verdict,
            "basket": self.basket.to_dict(),
            "benchmark": self.benchmark.to_dict(),
            "comparison": self.comparison.to_dict(),
            "sample": self.sample.to_dict(),
            "warnings": list(self.warnings),
            "assumptions": list(self.assumptions),
            "unknowns": list(self.unknowns),
        }

    def to_json(self) -> str:
        """Serialize deterministically with standard JSON values only."""

        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )


def evaluate_thesis(
    definition: ThesisDefinition,
    prices: pd.DataFrame,
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> ThesisEvaluation:
    """Compare a thesis basket with its benchmark on one harmonised chain.

    The basket value path is the weighted sum of constituent simple returns,
    compounded from a level of 1.0 at the first aligned observation. Holding
    the declared weights constant is equivalent to daily rebalancing with no
    trading cost; both assumptions are reported in ``assumptions``. The
    benchmark leg is built from its own return series through the identical
    path, so return basis, frequency, currency, and estimator chain match.

    Observations are intersected by listwise deletion across the declared
    constituents and the benchmark only. Missing values are never filled, so a
    truncated panel reproduces the same evaluation for the same window.

    Args:
        definition (ThesisDefinition): Validated thesis definition.
        prices (pd.DataFrame): Price levels with a timezone-naive
            ``DatetimeIndex``, one column per declared constituent plus the
            benchmark ticker. Extra columns are ignored.
        risk_free_rate (float): Annual risk-free rate as a decimal fraction.
        periods_per_year (int): Observation frequency used for annualisation.

    Returns:
        ThesisEvaluation: Frozen evaluation with a versioned JSON contract.

    Raises:
        DataValidationError: If the panel is malformed, a declared series is
            missing, the aligned window is too short to estimate, or the
            risk-free rate and frequency are invalid.
    """

    if not isinstance(definition, ThesisDefinition):
        raise DataValidationError(
            "definition must be a ThesisDefinition",
            suggestion="build and validate the thesis definition before evaluation",
        )
    if (
        isinstance(risk_free_rate, bool)
        or not isinstance(risk_free_rate, (int, float))
        or not math.isfinite(float(risk_free_rate))
    ):
        raise DataValidationError(
            f"risk_free_rate must be a finite decimal fraction; got {risk_free_rate!r}"
        )
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, int)
        or periods_per_year <= 0
    ):
        raise DataValidationError(
            f"periods_per_year must be a positive integer; got {periods_per_year!r}"
        )

    panel = _validate_price_panel(prices)
    constituent_tickers = [ticker for ticker, _ in definition.constituents]
    # A basket may legitimately be 100% of the benchmark ticker; deduplicate the
    # column selection without reordering so that case needs no special path.
    required = list(dict.fromkeys([*constituent_tickers, definition.benchmark_ticker]))
    _require_columns(panel, definition, constituent_tickers)

    window = _slice_window(panel.loc[:, required], definition)
    requested = len(window)
    aligned = window.dropna(how="any")
    excluded = requested - len(aligned)
    if len(aligned) < _MIN_ALIGNED_OBSERVATIONS:
        raise DataValidationError(
            "only "
            f"{len(aligned)} aligned observations remain for "
            f"{', '.join(required)}; at least {_MIN_ALIGNED_OBSERVATIONS} are "
            "required to estimate volatility, Sharpe, and tracking error",
            suggestion=(
                "widen the evaluation window or supply price histories that "
                "overlap; PySharpe does not fill missing observations"
            ),
        )

    returns = compute_returns(aligned, dropna=False)
    if not isinstance(returns, pd.DataFrame):
        raise DataValidationError(  # pragma: no cover - DataFrame in, DataFrame out
            "price panel must be two-dimensional"
        )
    periodic = returns.iloc[1:]
    weights = definition.weights
    basket_returns = (
        periodic.loc[:, constituent_tickers]
        .mul(pd.Series(weights, dtype=float))
        .sum(axis=1)
    )
    benchmark_returns = periodic.loc[:, definition.benchmark_ticker]
    basket_returns.name = "basket"
    benchmark_returns.name = "benchmark"

    basket_values = _value_path(basket_returns, aligned.index[0])
    benchmark_values = _value_path(benchmark_returns, aligned.index[0])

    warnings: list[str] = []
    if len(aligned) < definition.min_observations:
        warnings.append(
            "short_history: "
            f"{len(aligned)} aligned observations, below the declared minimum "
            f"of {definition.min_observations}"
        )

    weights_array = np.array([weight for _, weight in definition.constituents])
    effective_holdings = 1.0 / float(np.sum(weights_array**2))
    largest_weight = float(np.max(weights_array))

    basket = _leg_metrics(
        basket_returns,
        basket_values,
        label="basket",
        risk_free_rate=float(risk_free_rate),
        periods_per_year=periods_per_year,
        largest_position_weight=largest_weight,
        effective_holdings=effective_holdings,
        warnings=warnings,
    )
    benchmark = _leg_metrics(
        benchmark_returns,
        benchmark_values,
        label="benchmark",
        risk_free_rate=float(risk_free_rate),
        periods_per_year=periods_per_year,
        largest_position_weight=None,
        effective_holdings=None,
        warnings=warnings,
    )

    active = (basket_returns - benchmark_returns).to_numpy(dtype=float)
    annualized_active = float(np.mean(active) * periods_per_year)
    annualized_te = tracking_error(
        basket_returns, benchmark_returns, periods_per_year=periods_per_year
    )

    correlation: float | None = None
    if not (
        np.isclose(basket.annualized_volatility, 0.0)
        or np.isclose(benchmark.annualized_volatility, 0.0)
    ):
        raw_correlation = float(basket_returns.corr(benchmark_returns))
        correlation = raw_correlation if np.isfinite(raw_correlation) else None
        if correlation is None:
            warnings.append(
                "undefined_statistic: return correlation is undefined for the "
                "aligned window"
            )

    alpha = 1.0 - float(definition.confidence_level)
    critical_value = _critical_value(
        definition.expected_direction, definition.confidence_level
    )
    t_statistic = _active_return_t_statistic(active)
    if t_statistic is None:
        warnings.append(
            "zero_dispersion: active returns have no variation, so the "
            "difference cannot be tested"
        )
    p_value = (
        None
        if t_statistic is None
        else _p_value(t_statistic, definition.expected_direction)
    )

    verdict = _decide_verdict(
        definition=definition,
        observations=len(aligned),
        t_statistic=t_statistic,
        critical_value=critical_value,
    )

    first_observation = aligned.index[0].date()
    if first_observation < definition.as_of:
        warnings.append(
            "window_predates_thesis: the first evaluated observation "
            f"({first_observation.isoformat()}) precedes the thesis as-of date "
            f"({definition.as_of.isoformat()}), so the hypothesis was stated "
            "with knowledge of part of the evaluated window"
        )
    if excluded:
        warnings.append(
            "excluded_observations: "
            f"{excluded} of {requested} rows in the requested window lacked a "
            "declared series and were excluded without filling"
        )

    years = (aligned.index[-1] - aligned.index[0]).days / 365.25
    return ThesisEvaluation(
        definition=definition,
        verdict=verdict,
        basket=basket,
        benchmark=benchmark,
        comparison=ThesisComparison(
            annualized_active_return=annualized_active,
            annualized_tracking_error=annualized_te,
            return_correlation=correlation,
            t_statistic=t_statistic,
            p_value=p_value,
            critical_value=critical_value,
            alpha=alpha,
            test_metric="annualized_active_return",
            expected_direction=definition.expected_direction,
        ),
        sample=ThesisSample(
            first_observation=first_observation,
            last_observation=aligned.index[-1].date(),
            aligned_observations=len(aligned),
            excluded_observations=excluded,
            years=years,
        ),
        warnings=tuple(warnings),
        assumptions=_ASSUMPTIONS,
        unknowns=_UNKNOWNS,
    )


def _coerce_date(value: Any, label: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise DataValidationError(
        f"{label} must be a date; got {value!r}",
        suggestion="use a datetime.date (or ISO-8601 text when parsing a contract)",
    )


def _parse_date(value: Any, label: str) -> date:
    if isinstance(value, str) and value.strip():
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise DataValidationError(
                f"{label} must be an ISO-8601 date; got {value!r}"
            ) from exc
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    raise DataValidationError(
        f"{label} must be an ISO-8601 date; got {value!r}",
        suggestion="serialize dates with date.isoformat()",
    )


def _payload_text(
    payload: Mapping[str, Any], key: str, label: str | None = None
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(
            f"{label or key} must be a non-empty string in the thesis definition"
        )
    return value


def _check_currency(
    provenance: Any, label: str, base_currency: str
) -> MarketDataProvenance:
    if not isinstance(provenance, MarketDataProvenance):
        raise DataValidationError(
            f"{label} must be a MarketDataProvenance record",
            suggestion="declare the source, retrieval date, currency, and price basis",
        )
    if provenance.currency.strip().upper() != base_currency.strip().upper():
        raise DataValidationError(
            f"{label} currency {provenance.currency!r} does not match the thesis "
            f"base currency {base_currency!r}",
            suggestion=(
                "convert both legs to one currency before evaluation; this "
                "module does not convert and does not infer a rate"
            ),
        )
    return provenance


def _validated_constituents(
    definition: ThesisDefinition,
) -> tuple[tuple[str, float], ...]:
    rows = definition.constituents
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise DataValidationError(
            "constituents must be a sequence of (ticker, weight) pairs",
            suggestion="declare each constituent once with its target weight",
        )
    pairs: list[tuple[str, float]] = []
    seen: set[str] = set()
    total = 0.0
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise DataValidationError(
                f"constituent rows must be (ticker, weight) pairs; got {row!r}"
            )
        ticker, raw_weight = row
        _require_text(ticker, "constituent ticker")
        if ticker in seen:
            raise DataValidationError(
                f"duplicate constituent ticker {ticker!r}",
                suggestion="declare each ticker once and combine its weight",
            )
        if isinstance(raw_weight, bool) or not isinstance(
            raw_weight, (int, float, np.number)
        ):
            raise DataValidationError(
                f"weight for {ticker!r} must be a decimal fraction; got {raw_weight!r}"
            )
        weight = float(raw_weight)
        if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
            raise DataValidationError(
                f"weight for {ticker!r} must be a finite fraction in [0, 1]; "
                f"got {raw_weight!r}"
            )
        seen.add(ticker)
        pairs.append((ticker, weight))
        total += weight
    if not pairs:
        raise DataValidationError(
            "constituents must not be empty",
            suggestion="declare at least one ETF with its target weight",
        )
    if not math.isclose(total, 1.0, abs_tol=WEIGHT_TOLERANCE):
        raise DataValidationError(
            f"constituent weights sum to {total:.12g}, not 1.0",
            suggestion=(
                "restate the weights so they sum to exactly 1.0; an implicit "
                "cash residual has an unknown return and is not assumed here"
            ),
        )
    return tuple(pairs)


def _provenance_to_dict(provenance: MarketDataProvenance) -> dict[str, Any]:
    return {
        "source": provenance.source,
        "retrieved_at": provenance.retrieved_at.isoformat(),
        "currency": provenance.currency,
        "price_basis": provenance.price_basis,
        "max_staleness_days": provenance.max_staleness_days,
    }


def _provenance_from_dict(value: Any, label: str) -> MarketDataProvenance:
    if not isinstance(value, Mapping):
        raise DataValidationError(
            f"{label} must be a mapping with source, retrieved_at, currency, and "
            "price_basis"
        )
    try:
        retrieved_at = pd.Timestamp(value["retrieved_at"])
        return MarketDataProvenance(
            source=value["source"],
            retrieved_at=retrieved_at,
            currency=value["currency"],
            price_basis=value["price_basis"],
            max_staleness_days=value.get("max_staleness_days", 3),
        )
    except KeyError as exc:
        raise DataValidationError(
            f"{label} is missing {exc.args[0]!r}",
            suggestion="round-trip the record through MarketDataProvenance fields",
        ) from exc
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"{label} is not a valid provenance record: {exc}"
        ) from exc


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        raise DataValidationError(
            f"non-finite value {value!r} cannot be serialized",
            suggestion="report the statistic as unknown rather than infinite",
        )
    return float(value)


def _validate_price_panel(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise DataValidationError(
            "prices must be a non-empty DataFrame of price levels",
            suggestion="pass one column per declared constituent plus the benchmark",
        )
    if prices.columns.has_duplicates:
        raise DataValidationError("price panel columns must be unique")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise DataValidationError(
            "price panel must use a DatetimeIndex",
            suggestion="set the observation dates as the DataFrame index",
        )
    if prices.index.tz is not None:
        raise DataValidationError(
            "price panel timestamps must be timezone-naive",
            suggestion=(
                "convert both legs to one naive calendar before evaluation so "
                "date windows and alignment are unambiguous"
            ),
        )
    if (
        prices.index.hasnans
        or prices.index.has_duplicates
        or not prices.index.is_monotonic_increasing
    ):
        raise DataValidationError(
            "price panel timestamps must be unique and increasing"
        )
    numeric = prices.apply(pd.to_numeric, errors="coerce").astype(float)
    if (prices.notna() & numeric.isna()).any().any():
        raise DataValidationError("price panel contains non-numeric observations")
    if np.isinf(numeric.to_numpy()).any():
        raise DataValidationError("price panel contains infinite values")
    if (numeric <= 0.0).where(numeric.notna(), False).any().any():
        raise DataValidationError("price panel prices must be positive where present")
    return numeric


def _require_columns(
    panel: pd.DataFrame,
    definition: ThesisDefinition,
    constituent_tickers: list[str],
) -> None:
    missing_constituents = [t for t in constituent_tickers if t not in panel.columns]
    if missing_constituents:
        raise DataValidationError(
            "price panel is missing basket constituents: "
            f"{', '.join(missing_constituents)}",
            suggestion=(
                "supply a price history for every declared constituent, or "
                "restate the thesis so the basket matches the data available"
            ),
        )
    if definition.benchmark_ticker not in panel.columns:
        raise DataValidationError(
            f"price panel is missing the benchmark {definition.benchmark_ticker!r}",
            suggestion=(
                "a thesis cannot be tested without its benchmark; supply the "
                "declared benchmark series instead of substituting another one"
            ),
        )


def _slice_window(panel: pd.DataFrame, definition: ThesisDefinition) -> pd.DataFrame:
    calendar = pd.DatetimeIndex(panel.index).normalize()
    if definition.start is not None:
        panel = panel.loc[calendar >= pd.Timestamp(definition.start)]
        calendar = pd.DatetimeIndex(panel.index).normalize()
    if definition.end is not None:
        panel = panel.loc[calendar <= pd.Timestamp(definition.end)]
    if panel.empty:
        raise DataValidationError(
            "no observations fall inside the declared evaluation window",
            suggestion="check the start and end dates against the supplied history",
        )
    return panel


def _value_path(returns: pd.Series, first_index: pd.Timestamp) -> pd.Series:
    compounded = (1.0 + returns).cumprod()
    level = pd.concat([pd.Series([1.0], index=pd.Index([first_index])), compounded])
    return level.astype(float)


def _scalar(value: float | pd.Series, label: str) -> float:
    if isinstance(value, pd.Series):  # pragma: no cover - single series input only
        raise DataValidationError(f"{label} must be computed from a single series")
    return float(value)


def _leg_metrics(
    returns: pd.Series,
    values: pd.Series,
    *,
    label: str,
    risk_free_rate: float,
    periods_per_year: int,
    largest_position_weight: float | None,
    effective_holdings: float | None,
    warnings: list[str],
) -> ThesisLegMetrics:
    volatility = _scalar(
        annualize_volatility(returns, periods_per_year=periods_per_year),
        "annualized_volatility",
    )

    sharpe: float | None
    if np.isclose(volatility, 0.0):
        sharpe = None
        warnings.append(
            f"undefined_statistic: {label} Sharpe ratio is undefined because the "
            "series has no volatility"
        )
    else:
        sharpe = _scalar(
            sharpe_ratio(
                returns,
                risk_free_rate=risk_free_rate,
                periods_per_year=periods_per_year,
            ),
            "sharpe_ratio",
        )

    # The Sortino denominator is zero exactly when no observation falls below
    # the minimum acceptable return, which is the documented undefined case.
    mar = risk_free_rate / periods_per_year
    sortino: float | None
    if bool(np.all(np.minimum(returns.to_numpy(dtype=float) - mar, 0.0) == 0.0)):
        sortino = None
        warnings.append(
            f"undefined_statistic: {label} Sortino ratio is undefined because no "
            "observation falls below the minimum acceptable return"
        )
    else:
        sortino = _scalar(
            sortino_ratio(
                returns,
                risk_free_rate=risk_free_rate,
                periods_per_year=periods_per_year,
            ),
            "sortino_ratio",
        )

    return ThesisLegMetrics(
        observations=int(returns.size),
        cagr=cagr(values),
        annualized_volatility=volatility,
        maximum_drawdown=maximum_drawdown(values),
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        largest_position_weight=largest_position_weight,
        effective_holdings=effective_holdings,
    )


def _active_return_t_statistic(active: np.ndarray) -> float | None:
    """Return the t statistic of the mean active return.

    The standard error is Newey-West with the usual ``floor(4 (n/100)**(2/9))``
    bandwidth so autocorrelated daily active returns do not manufacture
    significance. ``None`` means the series has no dispersion and the statistic
    does not exist.
    """

    size = active.size
    if size < 2:
        return None
    centred = active - active.mean()
    lags = min(size - 1, int(np.floor(4.0 * (size / 100.0) ** (2.0 / 9.0))))
    variance = float(centred @ centred) / size
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        covariance = float(centred[lag:] @ centred[:-lag]) / size
        variance += 2.0 * weight * covariance
    if variance <= 0.0:
        return None
    standard_error = math.sqrt(variance) / math.sqrt(size)
    if not math.isfinite(standard_error) or standard_error <= 0.0:
        return None
    return float(active.mean() / standard_error)


def _critical_value(direction: ExpectedDirection, confidence_level: float) -> float:
    tails = 2.0 if direction == "diverge" else 1.0
    tail = (1.0 - float(confidence_level)) / tails
    return float(norm.ppf(1.0 - tail))


def _p_value(t_statistic: float, direction: ExpectedDirection) -> float:
    if direction == "diverge":
        return float(2.0 * norm.sf(abs(t_statistic)))
    if direction == "outperform":
        return float(norm.sf(t_statistic))
    return float(norm.cdf(t_statistic))


def _decide_verdict(
    *,
    definition: ThesisDefinition,
    observations: int,
    t_statistic: float | None,
    critical_value: float,
) -> ThesisVerdict:
    """Decide the verdict from the declared test, never from a point estimate.

    A hypothesis is supported only when the observed difference clears the
    declared confidence level in the predicted direction. The opposite verdict
    requires the opposite direction to clear the same threshold, so a positive
    point estimate with wide uncertainty stays ``insufficient_evidence``.
    """

    if t_statistic is None:
        return "insufficient_evidence"
    if observations < definition.min_observations:
        return "insufficient_evidence"
    if definition.expected_direction == "diverge":
        return (
            "supported"
            if abs(t_statistic) >= critical_value
            else ("insufficient_evidence")
        )
    oriented = (
        t_statistic if definition.expected_direction == "outperform" else (-t_statistic)
    )
    if oriented >= critical_value:
        return "supported"
    if -oriented >= critical_value:
        return "unsupported"
    return "insufficient_evidence"


__all__ = [
    "SCHEMA_VERSION",
    "ThesisComparison",
    "ThesisDefinition",
    "ThesisEvaluation",
    "ThesisLegMetrics",
    "ThesisSample",
    "evaluate_thesis",
]
