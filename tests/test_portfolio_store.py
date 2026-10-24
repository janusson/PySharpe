"""Tests for portfolio persistence (:mod:`pysharpe.data.portfolio`).

.. note::

    **Canadian TFSA Context** — Fixtures are synthetic CAD portfolios with a
    fixed distribution date.  No network access and no live ticker data.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from pysharpe.data.portfolio import (
    ClassificationRecord,
    ConstituentHolding,
    Holding,
    InstrumentRecord,
    PortfolioRecord,
    PortfolioRepository,
    PortfolioStore,
    Provenance,
    instruments_from_mappings,
    load_portfolio_metadata,
)
from pysharpe.exceptions import DataIngestionError, DataValidationError


def _provenance(source: str = "user", as_of: date = date(2026, 1, 1)) -> Provenance:
    return Provenance(
        source=source,
        as_of=as_of,
        retrieved_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        is_estimate=True,
    )


def _sample_record(name: str = "demo") -> PortfolioRecord:
    prov = _provenance()
    return PortfolioRecord(
        name=name,
        as_of=date(2026, 3, 31),
        holdings=(
            Holding(
                ticker="VFV.TO",
                market_value=6000.0,
                shares=40.0,
                account="TFSA",
            ),
            Holding(ticker="VCN.TO", market_value=3000.0),
            Holding(ticker="CASH", market_value=1000.0, is_cash=True),
        ),
        instruments=(
            InstrumentRecord(
                ticker="VFV.TO",
                mer=0.0009,
                expense=prov,
                classifications=(ClassificationRecord("region", "US", 1.0, prov),),
            ),
            InstrumentRecord(
                ticker="VCN.TO",
                mer=0.0005,
                expense=prov,
                classifications=(ClassificationRecord("region", "CA", 1.0, prov),),
            ),
        ),
        constituents=(ConstituentHolding("VFV.TO", "US", 1.0, prov),),
    )


def test_store_roundtrip(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path / "portfolios")
    record = _sample_record()

    path = store.save(record)
    assert path.name == "demo.json"
    assert store.exists("demo")
    assert store.list_portfolios() == ["demo"]

    loaded = store.load("demo")
    assert loaded == record
    assert loaded.holdings[0].shares == 40.0
    assert loaded.instruments[0].classifications[0].category == "US"


def test_store_writes_schema_and_artifact_version(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    store.save(_sample_record())
    payload = json.loads((tmp_path / "demo.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["artifact_version"] == "v1"
    assert payload["as_of"] == "2026-03-31"


def test_store_update_overwrites_and_preserves_unknown_keys(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    store.save(_sample_record())

    # Simulate a future version writing an unknown top-level key.
    path = tmp_path / "demo.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["future_extension"] = {"kept": True}
    path.write_text(json.dumps(payload), encoding="utf-8")

    updated = _sample_record()
    updated = PortfolioRecord(
        name=updated.name,
        holdings=(Holding("VFV.TO", market_value=7000.0),),
    )
    store.save(updated)

    reloaded = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded["future_extension"] == {"kept": True}
    assert reloaded["holdings"][0]["market_value"] == 7000.0


def test_store_rejects_invalid_name(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    with pytest.raises(DataValidationError):
        store.path_for("../escape")


def test_store_rejects_newer_schema_version(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    path = tmp_path / "future.json"
    path.write_text(
        json.dumps({"schema_version": 99, "name": "future"}), encoding="utf-8"
    )
    with pytest.raises(DataIngestionError):
        store.load("future")


def test_store_load_missing_raises(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load("absent")


def test_store_delete(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    store.save(_sample_record())
    store.delete("demo")
    assert store.list_portfolios() == []


def test_store_does_not_touch_portfolio_csv_repository(tmp_path: Path) -> None:
    """The JSON store must not interfere with the optimiser's CSV repository."""

    portfolio_dir = tmp_path / "portfolio"
    portfolio_dir.mkdir()
    (portfolio_dir / "cad_portfolio.csv").write_text(
        "VFV.TO\nVCN.TO\n", encoding="utf-8"
    )

    repo = PortfolioRepository(directory=portfolio_dir)
    names_before = [definition.name for definition in repo.list_portfolios()]
    assert names_before == ["cad_portfolio"]

    store = PortfolioStore(directory=tmp_path / "portfolios")
    store.save(_sample_record())

    # The CSV repository is unaffected and no CSV was written by the store.
    repo.refresh()
    assert [definition.name for definition in repo.list_portfolios()] == names_before
    assert {p.name for p in portfolio_dir.glob("*.csv")} == {"cad_portfolio.csv"}


def test_store_load_direct_path(tmp_path: Path) -> None:
    store = PortfolioStore(directory=tmp_path)
    path = store.save(_sample_record())
    assert store.load(str(path)).name == "demo"


def test_instruments_from_mappings() -> None:
    instruments = instruments_from_mappings(
        mer_mapping={"VFV.TO": 0.0009, "VCN.TO": 0.0005},
        region_mapping={"VFV.TO": "US", "VCN.TO": "CA"},
        management_fees={"VFV.TO": 0.0005},
        as_of=date(2026, 3, 31),
    )
    by_ticker = {item.ticker: item for item in instruments}
    assert by_ticker["VFV.TO"].mer == pytest.approx(0.0009)
    assert by_ticker["VFV.TO"].management_fee == pytest.approx(0.0005)
    region = by_ticker["VFV.TO"].classifications[0]
    assert region.taxonomy == "region" and region.category == "US"
    assert region.provenance.is_estimate is True
    assert by_ticker["VCN.TO"].expense is not None


def test_instruments_from_mappings_fee_history() -> None:
    instruments = instruments_from_mappings(
        fee_history={
            "VFV.TO": [
                {"as_of": "2024-01-01", "mer": 0.0020},
                {"as_of": "2025-06-01", "mer": 0.0015},
            ]
        },
        as_of=date(2025, 12, 31),
    )
    instrument = instruments[0]
    mer, _fee, prov = instrument.effective_expense(date(2025, 3, 31))
    assert mer == pytest.approx(0.0020)
    assert prov is not None and prov.as_of == date(2024, 1, 1)
    latest, _fee, _prov = instrument.effective_expense(date(2025, 12, 31))
    assert latest == pytest.approx(0.0015)


def test_load_portfolio_metadata_mapping_format(tmp_path: Path) -> None:
    path = tmp_path / "meta.json"
    path.write_text(
        json.dumps(
            {
                "mer_mapping": {"VFV.TO": 0.0009},
                "geo_mapping": {"VFV.TO": "US"},
                "constituents": {"VFV.TO": {"US": 0.97}},
            }
        ),
        encoding="utf-8",
    )
    instruments, constituents = load_portfolio_metadata(path, as_of=date(2026, 1, 1))
    assert instruments[0].ticker == "VFV.TO"
    assert len(constituents) == 1
    assert constituents[0].constituent_key == "US"
    assert constituents[0].weight == pytest.approx(0.97)


def test_load_portfolio_metadata_full_record_format(tmp_path: Path) -> None:
    prov = _provenance()
    payload = {
        "instruments": [
            InstrumentRecord(
                ticker="VFV.TO",
                mer=0.0009,
                expense=prov,
                classifications=(ClassificationRecord("region", "US", 1.0, prov),),
            ).to_dict()
        ],
        "constituents": [ConstituentHolding("VFV.TO", "US", 1.0, prov).to_dict()],
    }
    path = tmp_path / "full.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    instruments, constituents = load_portfolio_metadata(path)
    assert instruments[0].ticker == "VFV.TO"
    assert constituents[0].fund_ticker == "VFV.TO"


def test_load_portfolio_metadata_missing_file() -> None:
    with pytest.raises(DataIngestionError):
        load_portfolio_metadata("does-not-exist.json")


def test_holding_properties_and_validation() -> None:
    cash = Holding(ticker="cash", market_value=100.0)
    assert cash.is_cash_position is True
    with pytest.raises(DataValidationError):
        Holding(ticker="X", market_value=float("nan"))
    with pytest.raises(DataValidationError):
        Holding(ticker="", market_value=1.0)


def test_instrument_rejects_percentage_point_mer() -> None:
    with pytest.raises(DataValidationError):
        InstrumentRecord(ticker="VFV.TO", mer=0.15)


def test_portfolio_record_rejects_duplicate_instrument() -> None:
    with pytest.raises(DataValidationError):
        PortfolioRecord(
            name="dup",
            instruments=(InstrumentRecord(ticker="A"), InstrumentRecord(ticker="A")),
        )
