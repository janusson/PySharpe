"""Synthetic tests for falsifiable portfolio thesis evaluation.

All fixtures are hand-constructed or seeded with ``np.random.default_rng``; no
network access and no real ticker data.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pysharpe import ThesisDefinition as PublicThesisDefinition
from pysharpe import ThesisEvaluation as PublicThesisEvaluation
from pysharpe import evaluate_thesis as public_evaluate_thesis
from pysharpe.analysis.tactical_momentum import MarketDataProvenance
from pysharpe.analysis.thesis import (
    ThesisComparison,
    ThesisDefinition,
    ThesisEvaluation,
    ThesisLegMetrics,
    ThesisSample,
    evaluate_thesis,
)
from pysharpe.exceptions import DataValidationError


def _provenance(currency: str = "CAD") -> MarketDataProvenance:
    return MarketDataProvenance(
        source="synthetic-fixture",
        retrieved_at=pd.Timestamp("2025-02-01"),
        currency=currency,
        price_basis="total_return_index",
    )


def _definition(**overrides: object) -> ThesisDefinition:
    values: dict[str, object] = {
        "thesis_id": "thesis-synthetic-01",
        "name": "Synthetic basket",
        "hypothesis": "Basket A outearns benchmark B over the stated window.",
        "benchmark_ticker": "B",
        "constituents": (("A", 1.0),),
        "base_currency": "CAD",
        "as_of": date(2020, 1, 1),
        "basket_provenance": _provenance(),
        "benchmark_provenance": _provenance(),
        "benchmark_rationale": "B is the opportunity cost of the thesis.",
    }
    values.update(overrides)
    return ThesisDefinition(**values)  # type: ignore[arg-type]


def _seeded_panel(
    observations: int = 400,
    *,
    active_mean: float = 0.0009,
    seed: int = 20250131,
) -> pd.DataFrame:
    """Return a two-column panel whose active return has a known mean drift."""

    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2023-01-02", periods=observations)
    benchmark = rng.normal(0.0002, 0.008, observations)
    basket = benchmark + active_mean + rng.normal(0.0, 0.002, observations)
    return pd.DataFrame(
        {
            "A": 100.0 * np.cumprod(1.0 + basket),
            "B": 100.0 * np.cumprod(1.0 + benchmark),
        },
        index=index,
    )


def _hand_panel() -> pd.DataFrame:
    """Five monthly observations with exactly representable returns.

    Basket returns are ``+0.125, -0.25, +0.5, 0.0`` (mean ``0.09375``, sample
    standard deviation ``0.3125``). Benchmark returns are ``0, 0, 0, +0.0625``
    (mean ``0.015625``, sample standard deviation ``0.03125``).
    """

    index = pd.date_range("2025-01-31", periods=5, freq="ME")
    basket_returns = [0.125, -0.25, 0.5, 0.0]
    benchmark_returns = [0.0, 0.0, 0.0, 0.0625]
    return pd.DataFrame(
        {
            "A": 100.0 * np.cumprod([1.0, *[1.0 + r for r in basket_returns]]),
            "B": 100.0 * np.cumprod([1.0, *[1.0 + r for r in benchmark_returns]]),
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Definition validation
# ---------------------------------------------------------------------------


def test_valid_definition_exposes_declared_weights() -> None:
    definition = _definition(constituents=(("A", 0.75), ("C", 0.25)))
    assert definition.weights == {"A": 0.75, "C": 0.25}
    assert definition.status == "draft"


@pytest.mark.parametrize(
    "constituents",
    [
        (("A", 0.6), ("C", 0.3)),  # sums to 0.9
        (("A", 0.6), ("C", 0.6)),  # sums to 1.2
        (),  # empty
        (("A", -0.5), ("C", 1.5)),  # negative and out of range
        (("A", 0.0), ("C", 1.0)),  # zero weight
        (("A", -0.0), ("C", 1.0)),  # negative zero weight
        (("A", float("nan")), ("C", 1.0)),  # non-finite
        (("A", float("inf")), ("C", 0.0)),
        (("A", 0.5), ("A", 0.5)),  # duplicate ticker
        (("", 1.0),),  # blank ticker
        (("A", True), ("C", 0.0)),  # boolean weight
        (("A", 0.5, 0.5),),  # malformed row
    ],
)
def test_invalid_constituents_are_rejected(constituents: object) -> None:
    with pytest.raises(DataValidationError):
        _definition(constituents=constituents)


def test_zero_weight_constituent_is_rejected_with_an_actionable_message() -> None:
    with pytest.raises(DataValidationError) as excinfo:
        _definition(constituents=(("A", 1.0), ("C", 0.0)))

    assert "greater than zero" in excinfo.value.message
    assert "'C'" in excinfo.value.message
    assert "aligned sample" in (excinfo.value.suggestion or "")


def test_zero_weight_row_cannot_block_or_alter_an_evaluation() -> None:
    """A 0% constituent is rejected, so it can never act as a data dependency.

    Regression: accepting zero-weight rows made an economically irrelevant
    holding require a price column and shrink the listwise-aligned sample,
    which could flip a verdict.
    """

    panel = _seeded_panel(observations=300)
    # The panel holds no history for the 0% ticker at all.
    with pytest.raises(DataValidationError) as excinfo:
        evaluate_thesis(_definition(constituents=(("A", 1.0), ("C", 0.0))), panel)
    assert "weight for 'C'" in excinfo.value.message

    baseline = evaluate_thesis(_definition(), panel)
    assert baseline.sample.aligned_observations == 300
    assert baseline.sample.excluded_observations == 0
    assert baseline.basket.observations == 299


def test_shortfall_error_names_the_actual_total() -> None:
    with pytest.raises(DataValidationError) as excinfo:
        _definition(constituents=(("A", 0.6), ("C", 0.3)))
    assert "constituent weights sum to" in excinfo.value.message
    assert "0.9" in excinfo.value.message
    assert "sum to exactly 1.0" in (excinfo.value.suggestion or "")


def test_mismatched_currency_is_rejected_with_a_conversion_suggestion() -> None:
    with pytest.raises(DataValidationError, match="base currency"):
        _definition(benchmark_provenance=_provenance("USD"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"expected_direction": "outperform_forever"},
        {"status": "published"},
        {"confidence_level": 1.45},
        {"confidence_level": 0.5},
        {"confidence_level": float("nan")},
        {"min_observations": 2},
        {"min_observations": 252.0},
        {"min_observations": True},
        {"as_of": "2025-01-31"},
        {"start": date(2025, 6, 1), "end": date(2025, 1, 1)},
        {"notes": 42},
        {"hypothesis": "   "},
    ],
)
def test_invalid_definition_fields_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(DataValidationError):
        _definition(**overrides)


# ---------------------------------------------------------------------------
# Panel validation and alignment
# ---------------------------------------------------------------------------


def test_missing_benchmark_fails_explicitly() -> None:
    panel = _seeded_panel().drop(columns=["B"])
    with pytest.raises(DataValidationError, match="missing the benchmark 'B'"):
        evaluate_thesis(_definition(), panel)


def test_missing_constituent_fails_explicitly() -> None:
    panel = _seeded_panel().drop(columns=["A"])
    with pytest.raises(DataValidationError, match="missing basket constituents: A"):
        evaluate_thesis(_definition(), panel)


def test_fully_missing_benchmark_series_fails_instead_of_extrapolating() -> None:
    panel = _seeded_panel().assign(B=np.nan)
    with pytest.raises(DataValidationError, match="aligned observations"):
        evaluate_thesis(_definition(), panel)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda frame: frame.set_index(pd.Index(range(len(frame)))),
        lambda frame: frame.iloc[::-1],
        lambda frame: frame.assign(A=0.0),
        lambda frame: frame.assign(A=np.inf),
        lambda frame: frame.assign(A="text"),
        lambda frame: frame.iloc[0:0],
        lambda frame: frame.rename(columns={"A": "B"}),
    ],
)
def test_malformed_panels_are_rejected(mutate) -> None:
    with pytest.raises(DataValidationError):
        evaluate_thesis(_definition(), mutate(_seeded_panel(observations=20)))


def test_timezone_aware_index_is_rejected() -> None:
    panel = _seeded_panel(observations=20)
    panel.index = panel.index.tz_localize("UTC")
    with pytest.raises(DataValidationError, match="timezone-naive"):
        evaluate_thesis(_definition(), panel)


def test_both_legs_use_the_same_aligned_observations() -> None:
    panel = _seeded_panel(observations=300)
    panel.iloc[:40, panel.columns.get_loc("A")] = np.nan
    evaluation = evaluate_thesis(_definition(), panel)

    assert evaluation.sample.first_observation == panel.index[40].date()
    assert evaluation.sample.aligned_observations == 260
    assert evaluation.sample.excluded_observations == 40
    assert evaluation.basket.observations == evaluation.benchmark.observations == 259
    assert any(w.startswith("excluded_observations") for w in evaluation.warnings)


def test_unequal_histories_intersect_without_lookahead() -> None:
    panel = _seeded_panel(observations=300)
    panel.iloc[:60, panel.columns.get_loc("A")] = np.nan
    start = panel.index[60]

    from_full = evaluate_thesis(_definition(), panel)
    from_truncated = evaluate_thesis(_definition(), panel.loc[panel.index >= start])

    assert from_full.sample.first_observation == start.date()
    assert from_full.sample.first_observation == from_truncated.sample.first_observation
    assert from_full.basket == from_truncated.basket
    assert from_full.benchmark == from_truncated.benchmark
    assert from_full.comparison == from_truncated.comparison
    # Only the count of rows excluded before alignment differs by construction.
    assert from_full.sample.excluded_observations == 60
    assert from_truncated.sample.excluded_observations == 0


def test_prefix_invariance_ignores_future_rows() -> None:
    panel = _seeded_panel(observations=400)
    cutoff = panel.index[300]
    crashed = panel.copy()
    crashed.iloc[301:, crashed.columns.get_loc("A")] *= 0.5

    windowed = _definition(end=cutoff.date())
    from_future_panel = evaluate_thesis(windowed, crashed)
    from_truncated = evaluate_thesis(windowed, panel.loc[panel.index <= cutoff])

    assert from_future_panel.to_json() == from_truncated.to_json()
    assert from_future_panel.sample.last_observation == cutoff.date()


def test_declared_window_restricts_the_sample() -> None:
    panel = _seeded_panel(observations=400)
    windowed = _definition(start=panel.index[100].date(), end=panel.index[200].date())
    evaluation = evaluate_thesis(windowed, panel)

    assert evaluation.sample.first_observation == panel.index[100].date()
    assert evaluation.sample.last_observation == panel.index[200].date()
    assert evaluation.sample.aligned_observations == 101


def test_window_outside_the_panel_is_rejected() -> None:
    panel = _seeded_panel(observations=40)
    with pytest.raises(DataValidationError, match="no observations"):
        evaluate_thesis(_definition(start=date(2030, 1, 1)), panel)


# ---------------------------------------------------------------------------
# Hand-calculated metrics
# ---------------------------------------------------------------------------


def test_hand_calculated_metrics_match_exact_expectations() -> None:
    panel = _hand_panel()
    evaluation = evaluate_thesis(
        _definition(min_observations=3, confidence_level=0.95),
        panel,
        periods_per_year=12,
    )

    basket, benchmark = evaluation.basket, evaluation.benchmark

    # Basket: mean 0.09375, sample standard deviation 0.3125 over 4 returns.
    assert basket.observations == 4
    assert basket.annualized_volatility == pytest.approx(0.3125 * np.sqrt(12))
    assert basket.sharpe_ratio == pytest.approx((0.09375 * 12) / (0.3125 * np.sqrt(12)))
    # Downside deviation: only -0.25 falls below the zero MAR, so DD = 0.125.
    assert basket.sortino_ratio == pytest.approx((0.09375 * 12) / (0.125 * np.sqrt(12)))
    # Value path 1 -> 1.125 -> 0.84375 -> 1.265625 -> 1.265625.
    assert basket.maximum_drawdown == pytest.approx(-0.25)
    years = 120 / 365.25
    assert basket.cagr == pytest.approx(1.265625 ** (1.0 / years) - 1.0)

    # Benchmark: mean 0.015625, sample standard deviation 0.03125, no drawdown.
    assert benchmark.annualized_volatility == pytest.approx(0.03125 * np.sqrt(12))
    assert benchmark.sharpe_ratio == pytest.approx(np.sqrt(3.0))
    assert benchmark.maximum_drawdown == pytest.approx(0.0)

    # Active returns (+0.125, -0.25, +0.5, -0.0625): mean 0.078125, sample
    # variance 0.1025390625.
    comparison = evaluation.comparison
    assert comparison.annualized_active_return == pytest.approx(0.078125 * 12)
    assert comparison.annualized_tracking_error == pytest.approx(
        np.sqrt(0.1025390625 * 12)
    )
    # Covariance -0.001953125 over standard deviations 0.3125 and 0.03125.
    assert comparison.return_correlation == pytest.approx(-0.2)
    # Newey-West, bandwidth L = 2 for n = 4 (Newey-West 1994 rule), Bartlett
    # weights 2/3 and 1/3, 1/(n-1) normalisation at every lag:
    #   gamma0 = 0.1025390625, gamma1 = -0.071044921875,
    #   gamma2 = 0.02197265625
    #   lrv    = g0 + (4/3) g1 + (2/3) g2 = 0.0224609375
    assert comparison.t_statistic == pytest.approx(0.078125 / np.sqrt(0.0224609375 / 4))


def test_t_statistic_is_invariant_to_the_annualisation_frequency() -> None:
    panel = _hand_panel()
    monthly = evaluate_thesis(
        _definition(min_observations=3), panel, periods_per_year=12
    )
    daily = evaluate_thesis(
        _definition(min_observations=3), panel, periods_per_year=252
    )

    # The test uses periodic moments only; annualisation is a display factor.
    assert daily.comparison.t_statistic == pytest.approx(monthly.comparison.t_statistic)
    assert daily.comparison.annualized_active_return == pytest.approx(
        monthly.comparison.annualized_active_return * 21.0
    )
    assert daily.comparison.critical_value == pytest.approx(
        monthly.comparison.critical_value
    )


def test_concentration_uses_declared_weights_and_leaves_benchmark_unknown() -> None:
    definition = _definition(constituents=(("A", 0.75), ("C", 0.25)))
    panel = _seeded_panel(observations=300)
    panel["C"] = panel["A"] * 0.5
    evaluation = evaluate_thesis(definition, panel)

    assert evaluation.basket.largest_position_weight == pytest.approx(0.75)
    assert evaluation.basket.effective_holdings == pytest.approx(
        1.0 / (0.75**2 + 0.25**2)
    )
    assert evaluation.benchmark.largest_position_weight is None
    assert evaluation.benchmark.effective_holdings is None
    assert "benchmark_constituent_concentration" in evaluation.unknowns


# ---------------------------------------------------------------------------
# Statistical result and evidence context
# ---------------------------------------------------------------------------


def test_insufficient_sample_yields_an_inconclusive_result() -> None:
    evaluation = evaluate_thesis(_definition(), _seeded_panel(observations=120))

    assert evaluation.statistical_result == "inconclusive"
    assert evaluation.verdict == "insufficient_evidence"
    assert any(w.startswith("short_history") for w in evaluation.warnings)


def test_strong_outperformance_supports_a_prospective_hypothesis() -> None:
    evaluation = evaluate_thesis(_definition(), _seeded_panel())

    assert evaluation.comparison.t_statistic is not None
    assert evaluation.comparison.t_statistic > evaluation.comparison.critical_value
    assert evaluation.statistical_result == "positive"
    assert evaluation.evidence_context == "prospective"
    assert evaluation.verdict == "supported"


def test_strong_underperformance_contradicts_an_outperformance_claim() -> None:
    evaluation = evaluate_thesis(_definition(), _seeded_panel(active_mean=-0.0009))

    assert evaluation.comparison.annualized_active_return < 0.0
    assert evaluation.statistical_result == "negative"
    assert evaluation.verdict == "unsupported"


def test_underperformance_hypothesis_can_be_supported() -> None:
    evaluation = evaluate_thesis(
        _definition(expected_direction="underperform"),
        _seeded_panel(active_mean=-0.0009),
    )

    assert evaluation.statistical_result == "positive"
    assert evaluation.verdict == "supported"


def test_diverge_direction_uses_a_two_sided_test() -> None:
    supported = evaluate_thesis(
        _definition(expected_direction="diverge"), _seeded_panel()
    )
    unresolved = evaluate_thesis(
        _definition(expected_direction="diverge"), _seeded_panel(active_mean=0.0)
    )

    assert supported.statistical_result == "positive"
    assert supported.verdict == "supported"
    assert supported.comparison.critical_value > (
        evaluate_thesis(_definition(), _seeded_panel()).comparison.critical_value
    )
    assert unresolved.statistical_result == "inconclusive"
    assert unresolved.verdict == "insufficient_evidence"


def test_identical_basket_and_benchmark_produces_a_null_comparison() -> None:
    panel = _seeded_panel(observations=300)
    # Same ticker declared as both basket and benchmark.
    same_ticker = evaluate_thesis(
        _definition(constituents=(("B", 1.0),), benchmark_ticker="B"), panel
    )
    # Two distinct tickers holding identical histories.
    mirrored = panel.assign(A=panel["B"])
    twin = evaluate_thesis(_definition(), mirrored)

    for evaluation in (same_ticker, twin):
        assert evaluation.comparison.annualized_active_return == pytest.approx(0.0)
        assert evaluation.comparison.annualized_tracking_error == pytest.approx(0.0)
        assert evaluation.comparison.return_correlation == pytest.approx(1.0)
        assert evaluation.comparison.t_statistic is None
        assert evaluation.statistical_result == "inconclusive"
        assert evaluation.verdict == "insufficient_evidence"
        assert any(w.startswith("zero_dispersion") for w in evaluation.warnings)
        assert evaluation.basket.cagr == pytest.approx(evaluation.benchmark.cagr)


def test_undefined_risk_statistics_stay_unknown() -> None:
    index = pd.date_range("2024-01-31", periods=300, freq="ME")
    panel = pd.DataFrame(
        {"A": np.full(300, 100.0), "B": np.full(300, 100.0)}, index=index
    )
    evaluation = evaluate_thesis(_definition(), panel, periods_per_year=12)

    assert evaluation.basket.sharpe_ratio is None
    assert evaluation.basket.sortino_ratio is None
    assert evaluation.comparison.return_correlation is None
    assert evaluation.statistical_result == "inconclusive"
    assert evaluation.verdict == "insufficient_evidence"
    assert any(
        w.startswith("undefined_statistic: basket Sharpe ratio")
        for w in evaluation.warnings
    )


def test_multiple_testing_risk_is_declared_unknown() -> None:
    evaluation = evaluate_thesis(_definition(), _seeded_panel())

    assert "multiple_comparisons_not_adjusted" in evaluation.unknowns
    assert "multiple_comparisons_not_adjusted" in evaluation.to_dict()["unknowns"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("risk_free_rate", float("nan")), ("periods_per_year", 0)],
)
def test_invalid_evaluation_arguments_are_rejected(field: str, value: object) -> None:
    kwargs: dict[str, object] = {field: value}
    with pytest.raises(DataValidationError):
        evaluate_thesis(_definition(), _seeded_panel(), **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evidence context
# ---------------------------------------------------------------------------


def test_prospective_window_when_every_test_price_postdates_the_thesis() -> None:
    panel = _seeded_panel(observations=300)
    evaluation = evaluate_thesis(_definition(as_of=panel.index[0].date()), panel)

    assert evaluation.sample.first_observation == panel.index[0].date()
    assert evaluation.evidence_context == "prospective"
    assert evaluation.statistical_result == "positive"
    assert evaluation.verdict == "supported"


def test_fully_retrospective_window_cannot_be_reported_as_plain_support() -> None:
    panel = _seeded_panel(observations=300)
    evaluation = evaluate_thesis(_definition(as_of=panel.index[-1].date()), panel)

    assert evaluation.sample.first_observation < panel.index[-1].date()
    assert evaluation.evidence_context == "retrospective"
    # The quantitative outcome is retained, but the label is qualified.
    assert evaluation.statistical_result == "positive"
    assert evaluation.verdict == "retrospective_support"
    assert evaluation.to_dict()["verdict"] != "supported"


def test_retrospective_negative_result_is_also_qualified() -> None:
    evaluation = evaluate_thesis(
        _definition(as_of=date(2024, 1, 1)),
        _seeded_panel(active_mean=-0.0009),
    )

    assert evaluation.evidence_context == "retrospective"
    assert evaluation.statistical_result == "negative"
    assert evaluation.verdict == "retrospective_contradiction"


def test_window_crossing_the_as_of_date_is_retrospective() -> None:
    panel = _seeded_panel(observations=300)
    # Thesis stated inside the evaluated window: part of the data predates it.
    evaluation = evaluate_thesis(_definition(as_of=panel.index[150].date()), panel)

    assert evaluation.sample.first_observation < panel.index[150].date()
    assert evaluation.sample.last_observation > panel.index[150].date()
    assert evaluation.evidence_context == "retrospective"
    assert evaluation.verdict == "retrospective_support"


def test_evidence_context_serializes_deterministically() -> None:
    panel = _seeded_panel(observations=300)
    definition = _definition(as_of=panel.index[-1].date())

    first = evaluate_thesis(definition, panel)
    second = evaluate_thesis(definition, panel)
    payload = first.to_dict()

    assert payload["evidence_context"] == "retrospective"
    assert payload["statistical_result"] == "positive"
    assert payload["verdict"] == "retrospective_support"
    assert payload["thesis"]["as_of"] == panel.index[-1].date().isoformat()
    assert first.to_json() == second.to_json()


# ---------------------------------------------------------------------------
# Determinism and serialization
# ---------------------------------------------------------------------------


def test_repeated_evaluation_is_identical() -> None:
    definition = _definition()
    panel = _seeded_panel()

    first = evaluate_thesis(definition, panel)
    second = evaluate_thesis(definition, panel)

    assert first.to_json() == second.to_json()
    assert first == second


def test_definition_contract_round_trips() -> None:
    definition = _definition(
        constituents=(("A", 0.5), ("C", 0.5)),
        status="tested",
        notes="Drafted before the window closed.",
        start=date(2023, 1, 1),
    )

    restored = ThesisDefinition.from_dict(definition.to_dict())

    assert restored == definition
    assert restored.to_dict() == definition.to_dict()
    assert definition.to_dict()["schema_version"] == "1.0"


def test_evaluation_contract_serializes_without_non_finite_values() -> None:
    payload = evaluate_thesis(_definition(), _seeded_panel(observations=300)).to_dict()

    assert payload["analysis"] == "thesis_evaluation"
    assert payload["statistical_result"] in {
        "positive",
        "negative",
        "inconclusive",
    }
    assert payload["evidence_context"] in {"prospective", "retrospective"}
    assert payload["verdict"] in {
        "supported",
        "retrospective_support",
        "unsupported",
        "retrospective_contradiction",
        "insufficient_evidence",
    }
    assert payload["sample"]["aligned_observations"] == 300
    assert payload["unknowns"]
    assert "no_transaction_costs_applied" in payload["assumptions"]
    assert payload["thesis"]["constituents"] == [{"ticker": "A", "weight": 1.0}]


def test_evaluation_record_rejects_unknown_evidence_axes() -> None:
    evaluation = evaluate_thesis(_definition(), _seeded_panel(observations=300))

    fields = {
        "definition": evaluation.definition,
        "basket": evaluation.basket,
        "benchmark": evaluation.benchmark,
        "comparison": evaluation.comparison,
        "sample": evaluation.sample,
        "warnings": evaluation.warnings,
        "assumptions": evaluation.assumptions,
        "unknowns": evaluation.unknowns,
    }
    with pytest.raises(DataValidationError, match="statistical_result"):
        ThesisEvaluation(
            statistical_result="significant", evidence_context="prospective", **fields
        )  # type: ignore[arg-type]
    with pytest.raises(DataValidationError, match="evidence_context"):
        ThesisEvaluation(
            statistical_result="positive", evidence_context="hindsight", **fields
        )  # type: ignore[arg-type]


def test_definition_contract_rejects_malformed_payloads() -> None:
    payload = _definition().to_dict()

    broken = dict(payload)
    broken.pop("benchmark")
    with pytest.raises(DataValidationError, match="benchmark"):
        ThesisDefinition.from_dict(broken)

    missing_provenance = dict(payload)
    missing_provenance["basket_provenance"] = {"source": "x"}
    with pytest.raises(DataValidationError, match="basket_provenance"):
        ThesisDefinition.from_dict(missing_provenance)

    future_schema = dict(payload)
    future_schema["schema_version"] = "9.9"
    with pytest.raises(DataValidationError, match="schema_version"):
        ThesisDefinition.from_dict(future_schema)

    missing_weight = dict(payload)
    missing_weight["constituents"] = [{"ticker": "A"}]
    with pytest.raises(DataValidationError, match="ticker"):
        ThesisDefinition.from_dict(missing_weight)


def test_public_exports_follow_repository_conventions() -> None:
    assert PublicThesisDefinition is ThesisDefinition
    assert PublicThesisEvaluation is ThesisEvaluation
    assert public_evaluate_thesis is evaluate_thesis
    for symbol in (
        ThesisComparison,
        ThesisDefinition,
        ThesisEvaluation,
        ThesisLegMetrics,
        ThesisSample,
        evaluate_thesis,
    ):
        assert symbol is not None
