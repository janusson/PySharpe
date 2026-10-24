"""Tests for portfolio exposure and fund-cost analytics.

.. note::

    **Canadian TFSA Context** — All fixtures are synthetic CAD portfolios with
    fixed provenance dates.  No network access and no live ticker data.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from pysharpe.analysis.portfolio_analytics import (
    CASH_CATEGORY,
    UNCLASSIFIED,
    UNKNOWN,
    analyse_portfolio,
    compute_exposures,
    compute_fund_costs,
    compute_inputs_hash,
)
from pysharpe.data.portfolio import (
    ClassificationRecord,
    ConstituentHolding,
    ExpenseRate,
    Holding,
    InstrumentRecord,
    PortfolioRecord,
    Provenance,
)
from pysharpe.exceptions import DataValidationError


def _prov(as_of: date = date(2026, 1, 1), source: str = "fixture") -> Provenance:
    return Provenance(
        source=source,
        as_of=as_of,
        retrieved_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        is_estimate=True,
    )


def _instrument(
    ticker: str,
    *,
    mer: float | None = None,
    management_fee: float | None = None,
    classifications: tuple[ClassificationRecord, ...] = (),
    fee_history: tuple[ExpenseRate, ...] = (),
) -> InstrumentRecord:
    return InstrumentRecord(
        ticker=ticker,
        mer=mer,
        management_fee=management_fee,
        expense=_prov() if mer is not None else None,
        classifications=classifications,
        fee_history=fee_history,
    )


def _region(category: str, weight: float = 1.0) -> ClassificationRecord:
    return ClassificationRecord("region", category, weight, _prov())


# ---------------------------------------------------------------------------
# Fund costs
# ---------------------------------------------------------------------------


def test_fund_costs_exact_full_coverage() -> None:
    record = PortfolioRecord(
        name="t1",
        holdings=(
            Holding("A", 1000.0),
            Holding("B", 2000.0),
            Holding("C", 3000.0),
        ),
        instruments=(
            _instrument("A", mer=0.001),
            _instrument("B", mer=0.002),
            _instrument("C", mer=0.0),
        ),
    )

    report = compute_fund_costs(record)

    assert report.known_weight == pytest.approx(1.0, abs=1e-12)
    assert report.is_lower_bound is False
    expected = 0.001 / 6.0 + 0.002 * (2.0 / 6.0)
    assert report.weighted_mer_lower_bound == pytest.approx(expected, abs=1e-12)
    assert report.weighted_mer_known == pytest.approx(expected, abs=1e-12)
    assert report.estimated_expense_lower_bound == pytest.approx(5.0, abs=1e-12)


def test_missing_mer_is_explicit_not_zero() -> None:
    record = PortfolioRecord(
        name="t6",
        holdings=(
            Holding("A", 30000.0),
            Holding("B", 25000.0),
            Holding("C", 20000.0),
            Holding("D", 25000.0),
        ),
        instruments=(
            _instrument("A", mer=0.002),
            _instrument("B", mer=0.001),
            _instrument("C", mer=0.0),
            _instrument("D", mer=None),
        ),
    )

    report = compute_fund_costs(record)

    assert report.known_weight == pytest.approx(0.75, abs=1e-12)
    assert report.unknown_weight == pytest.approx(0.25, abs=1e-12)
    assert report.is_lower_bound is True
    assert report.weighted_mer_lower_bound == pytest.approx(0.00085, abs=1e-12)
    assert report.weighted_mer_known == pytest.approx(0.00085 / 0.75, abs=1e-12)
    assert report.estimated_expense_lower_bound == pytest.approx(85.0, abs=1e-12)

    # Unknown-fee holding contributes no fabricated zero.
    unknown_row = next(row for row in report.holdings if row.ticker == "D")
    assert unknown_row.mer is None
    assert unknown_row.estimated_annual_expense is None


def test_management_fee_residual_and_validation() -> None:
    record = PortfolioRecord(
        name="mgmt",
        holdings=(Holding("A", 10000.0),),
        instruments=(_instrument("A", mer=0.002, management_fee=0.0015),),
    )
    report = compute_fund_costs(record)
    row = report.holdings[0]
    assert row.non_management_residual == pytest.approx(0.0005, abs=1e-12)

    with pytest.raises(DataValidationError):
        _instrument("BAD", mer=0.001, management_fee=0.002)


def test_cash_mer_is_zero_not_unknown() -> None:
    record = PortfolioRecord(
        name="cash",
        holdings=(Holding("A", 5000.0), Holding("CASH", 5000.0, is_cash=True)),
        instruments=(_instrument("A", mer=0.001),),
    )
    report = compute_fund_costs(record)
    assert report.known_weight == pytest.approx(1.0, abs=1e-12)
    assert report.is_lower_bound is False
    cash_row = next(row for row in report.holdings if row.ticker == "CASH")
    assert cash_row.mer == 0.0


def test_effective_date_selects_historical_mer() -> None:
    history = (
        ExpenseRate(0.0020, provenance=_prov(date(2024, 1, 1))),
        ExpenseRate(0.0015, provenance=_prov(date(2025, 6, 1))),
    )
    instrument = InstrumentRecord(ticker="VFV.TO", mer=None, fee_history=history)

    def _record(as_of: date) -> PortfolioRecord:
        return PortfolioRecord(
            name="t7",
            as_of=as_of,
            holdings=(Holding("VFV.TO", 10000.0),),
            instruments=(instrument,),
        )

    march = compute_fund_costs(_record(date(2025, 3, 31)))
    assert march.holdings[0].mer == pytest.approx(0.0020, abs=1e-12)

    december = compute_fund_costs(_record(date(2025, 12, 31)))
    assert december.holdings[0].mer == pytest.approx(0.0015, abs=1e-12)

    before_history = compute_fund_costs(_record(date(2023, 12, 31)))
    assert before_history.holdings[0].mer is None
    assert before_history.is_lower_bound is True


# ---------------------------------------------------------------------------
# Exposures
# ---------------------------------------------------------------------------


def test_exposure_sums_to_one_including_cash() -> None:
    record = PortfolioRecord(
        name="t2",
        holdings=(
            Holding("A", 4000.0),
            Holding("B", 4000.0),
            Holding("C", 1000.0),
            Holding("CASH", 1000.0, is_cash=True),
        ),
        instruments=(
            _instrument("A", classifications=(_region("US"),)),
            _instrument("B", classifications=(_region("CA"),)),
            _instrument("C", classifications=(_region("US"),)),
        ),
    )
    report = compute_exposures(record)
    for taxonomy, exposures in report.by_taxonomy.items():
        assert sum(item.weight for item in exposures) == pytest.approx(
            1.0, abs=1e-12
        ), taxonomy
    assert report.weight_of("region", CASH_CATEGORY) == pytest.approx(0.10, abs=1e-12)
    assert report.invested_weight == pytest.approx(0.90, abs=1e-12)
    assert report.coverage["region"] == pytest.approx(0.90, abs=1e-12)


def test_lookthrough_direct_and_fund() -> None:
    record = PortfolioRecord(
        name="t3",
        holdings=(
            Holding("VFV.TO", 6000.0),
            Holding("VCN.TO", 3000.0),
            Holding("CASH", 1000.0, is_cash=True),
        ),
        instruments=(_instrument("VCN.TO", classifications=(_region("CA"),)),),
        constituents=(ConstituentHolding("VFV.TO", "US", 1.0, _prov()),),
    )
    report = compute_exposures(record, taxonomies=("region",))
    assert report.weight_of("region", "US") == pytest.approx(0.60, abs=1e-12)
    assert report.weight_of("region", "CA") == pytest.approx(0.30, abs=1e-12)
    assert report.weight_of("region", CASH_CATEGORY) == pytest.approx(0.10, abs=1e-12)


def test_lookthrough_residual_is_not_renormalised() -> None:
    record = PortfolioRecord(
        name="t4",
        holdings=(Holding("FUND", 5000.0), Holding("CASH", 5000.0, is_cash=True)),
        constituents=(ConstituentHolding("FUND", "US", 0.97, _prov()),),
    )
    report = compute_exposures(record, taxonomies=("region",))
    assert report.weight_of("region", "US") == pytest.approx(0.485, abs=1e-12)
    assert report.weight_of("region", UNCLASSIFIED) == pytest.approx(0.015, abs=1e-12)
    # The residual stays visible; it is not folded back into the named region.
    assert report.coverage["region"] == pytest.approx(0.485, abs=1e-12)


def test_missing_classification_is_unknown_not_renormalised() -> None:
    record = PortfolioRecord(
        name="unknown",
        holdings=(Holding("MYSTERY", 6000.0), Holding("CASH", 4000.0, is_cash=True)),
    )
    report = compute_exposures(record, taxonomies=("asset_class",))
    assert report.weight_of("asset_class", UNKNOWN) == pytest.approx(0.60, abs=1e-12)
    assert report.coverage["asset_class"] == pytest.approx(0.0, abs=1e-12)


def test_classification_weights_must_sum_to_one() -> None:
    with pytest.raises(DataValidationError):
        _instrument(
            "BROKEN",
            classifications=(_region("US", 0.6), _region("EM", 0.3)),
        )


def test_lookthrough_cycle_raises_and_depth_caps() -> None:
    cycle = PortfolioRecord(
        name="cycle",
        holdings=(Holding("A", 1000.0),),
        constituents=(
            ConstituentHolding("A", "B", 1.0, _prov()),
            ConstituentHolding("B", "A", 1.0, _prov()),
        ),
    )
    with pytest.raises(DataValidationError):
        compute_exposures(cycle, taxonomies=("region",))

    chain = PortfolioRecord(
        name="chain",
        holdings=(Holding("A", 1000.0),),
        constituents=(
            ConstituentHolding("A", "B", 1.0, _prov()),
            ConstituentHolding("B", "C", 1.0, _prov()),
            ConstituentHolding("C", "D", 1.0, _prov()),
            ConstituentHolding("D", "US", 1.0, _prov()),
        ),
    )
    report = compute_exposures(chain, taxonomies=("region",), max_depth=3)
    assert report.weight_of("region", UNCLASSIFIED) == pytest.approx(1.0, abs=1e-12)


def test_zero_total_value_raises() -> None:
    record = PortfolioRecord(
        name="t10",
        holdings=(Holding("A", 0.0), Holding("CASH", 0.0, is_cash=True)),
    )
    with pytest.raises(DataValidationError):
        compute_exposures(record)
    with pytest.raises(DataValidationError):
        compute_fund_costs(record)


def test_negative_market_value_is_excluded() -> None:
    record = PortfolioRecord(
        name="t11",
        holdings=(
            Holding("A", 1000.0),
            Holding("SHORT", -500.0),
            Holding("CASH", 1000.0, is_cash=True),
        ),
        instruments=(_instrument("A", classifications=(_region("US"),)),),
    )
    report = compute_exposures(record, taxonomies=("region",))
    assert report.negative_value_excluded == pytest.approx(500.0, abs=1e-12)
    assert report.weight_of("region", "US") == pytest.approx(0.5, abs=1e-12)
    assert sum(item.weight for item in report.categories("region")) == pytest.approx(
        1.0, abs=1e-12
    )


def test_invalid_constituent_weight_rejected() -> None:
    with pytest.raises(DataValidationError):
        ConstituentHolding("A", "B", 1.5, _prov())


# ---------------------------------------------------------------------------
# Reproducibility and cross-surface agreement
# ---------------------------------------------------------------------------


def test_snapshot_report_is_stable_after_metadata_change() -> None:
    snapshot = PortfolioRecord(
        name="stable",
        as_of=date(2026, 3, 31),
        holdings=(Holding("VFV.TO", 10000.0),),
        instruments=(
            _instrument("VFV.TO", mer=0.0009, classifications=(_region("US"),)),
        ),
    )

    first = analyse_portfolio(snapshot)
    first_hash = compute_inputs_hash(snapshot)

    # Live metadata changes: a new MER and a new classification appear.
    updated = PortfolioRecord(
        name="stable",
        as_of=date(2026, 3, 31),
        holdings=(Holding("VFV.TO", 10000.0),),
        instruments=(
            _instrument("VFV.TO", mer=0.0002, classifications=(_region("CA"),)),
        ),
    )
    updated_report = analyse_portfolio(updated)

    # Recomputing from the frozen snapshot is unchanged.
    assert analyse_portfolio(snapshot) == first
    assert compute_inputs_hash(snapshot) == first_hash
    assert updated_report != first


def test_cli_and_ui_share_one_report_object(tmp_path) -> None:
    """AC4: the CLI and the UI are backed by the same ``analyse_portfolio``."""

    from pysharpe.app.portfolio_ui import render_portfolio_tab
    from pysharpe.data.portfolio import PortfolioStore

    class _RecordingStub:
        def __init__(self) -> None:
            self.values: list[str] = []

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def selectbox(self, *_a, **_k):
            return None

        def info(self, message):
            self.values.append(message)

        def error(self, message):
            self.values.append(message)

        def subheader(self, message):
            self.values.append(message)

        def caption(self, message):
            self.values.append(message)

        def markdown(self, message, **_k):
            self.values.append(message)

        def dataframe(self, _value):
            return None

        def columns(self, spec):
            return [_RecordingStub() for _ in range(spec)]

        def metric(self, label, value):
            self.values.append(f"{label}={value}")

        def number_input(self, _label, **kwargs):
            return kwargs.get("value", 0.0)

    store = PortfolioStore(directory=tmp_path)
    record = PortfolioRecord(
        name="demo",
        as_of=date(2026, 3, 31),
        holdings=(Holding("VFV.TO", 10000.0),),
        instruments=(
            _instrument("VFV.TO", mer=0.0009, classifications=(_region("US"),)),
        ),
    )
    store.save(record)

    ui_report = render_portfolio_tab(
        selected="demo", store=store, streamlit=_RecordingStub()
    )
    assert ui_report == analyse_portfolio(record)

    # The CLI builds the exact same report object for the same snapshot.
    assert analyse_portfolio(store.load("demo")) == ui_report
