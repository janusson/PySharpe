"""Portfolio workspace behavior using synthetic snapshots and price history."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from pysharpe.config import get_settings
from pysharpe.data.portfolio import (
    Holding,
    InstrumentRecord,
    PortfolioRecord,
    PortfolioStore,
)
from pysharpe.exceptions import PySharpeError


@pytest.fixture
def workspace_store(tmp_path, monkeypatch):
    settings = replace(get_settings(), data_dir=tmp_path)
    monkeypatch.setattr("pysharpe.data.portfolio.get_settings", lambda: settings)

    def unexpected_download(*_args, **_kwargs):
        raise RuntimeError("Viewing a saved portfolio must not download market data")

    monkeypatch.setattr(app, "load_prices", unexpected_download)
    return PortfolioStore(settings)


def test_workspace_starts_without_downloading_prices(workspace_store):
    at = AppTest.from_string("import app; app.main()", default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Overview"
    assert not at.tabs
    assert not at.metric  # An empty portfolio must not display invented values.


def test_saved_holdings_and_partial_costs_work_without_price_history(workspace_store):
    workspace_store.save(
        PortfolioRecord(
            name="Synthetic TFSA",
            as_of=date(2026, 1, 1),
            holdings=(Holding("VFV.TO", 10000.0), Holding("VCN.TO", 10000.0)),
            instruments=(InstrumentRecord("VFV.TO", mer=0.001),),
        )
    )
    at = AppTest.from_string("import app; app.main()", default_timeout=30).run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Portfolio value (CAD)"] == "$20,000.00"
    assert values["Annual fund expense · lower bound"] == "≥ $10.00"
    assert values["Unknown-fee weight"] == "50.0%"
    # Navigation must work independently of the market data pipeline.
    at.sidebar.radio[0].set_value("Holdings").run()
    assert not at.exception
    assert any("Value (CAD)" in table.value.columns for table in at.dataframe)
    assert not at.session_state.filtered_state.get("data_state")
    at.sidebar.radio[0].set_value("Contributions").run()
    assert not at.exception
    assert any(widget.label == "Monthly contribution ($)" for widget in at.number_input)


def test_research_waits_for_explicit_load(workspace_store):
    at = AppTest.from_string("import app; app.main()", default_timeout=30).run()
    at.sidebar.radio[0].set_value("Research").run()
    assert not at.exception
    assert not at.session_state.filtered_state.get("data_state")
    assert any(button.label == "Load price history" for button in at.button)


def test_newly_imported_portfolio_is_selected_on_the_next_run(workspace_store):
    for name in ("first", "new"):
        workspace_store.save(PortfolioRecord(name, holdings=(Holding("VFV.TO", 100),)))
    at = AppTest.from_string("import app; app.main()", default_timeout=30).run()
    assert at.sidebar.selectbox[0].value == "first"
    at.session_state["ps_import_complete"] = "new"
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "new"


def test_research_growth_is_buy_and_hold_and_keeps_initial_observation():
    from pysharpe.app.workspace import _research_growth

    prices = pd.DataFrame(
        {"VFV.TO": [100.0, 110.0, 121.0], "VCN.TO": [100.0, 90.0, 81.0]},
        index=pd.date_range("2026-01-01", periods=3),
    )
    growth = _research_growth(prices, {"VFV.TO": 0.75, "VCN.TO": 0.25})
    assert growth["Research mix"].tolist() == pytest.approx([100.0, 105.0, 111.0])
    assert growth["Equal-weight baseline"].tolist() == pytest.approx([100, 100, 101])
    assert growth.index.equals(prices.index)


def test_research_growth_drops_uncovered_dates_instead_of_filling():
    from pysharpe.app.workspace import _research_growth

    prices = pd.DataFrame(
        {"VFV.TO": [np.nan, 100.0, 120.0], "VCN.TO": [50.0, 50.0, 50.0]},
        index=pd.date_range("2026-01-01", periods=3),
    )
    growth = _research_growth(prices, {"VFV.TO": 0.5, "VCN.TO": 0.5})
    assert growth.index.equals(prices.index[1:])
    assert growth["Research mix"].tolist() == pytest.approx([100, 110])


@pytest.mark.parametrize("weights", [{"VFV.TO": -1}, {"VFV.TO": np.nan}])
def test_research_growth_rejects_invalid_weights(weights):
    from pysharpe.app.workspace import _research_growth

    prices = pd.DataFrame(
        {"VFV.TO": [100, 105]}, index=pd.date_range("2026-01-01", periods=2)
    )
    with pytest.raises(ValueError):
        _research_growth(prices, weights)


def test_holdings_import_uses_broker_column_aliases_without_fetching_prices():
    from pysharpe.app.portfolio_import import _portfolio_from_upload

    record = _portfolio_from_upload(
        b"Symbol,Market Value,Shares\nVFV.TO,10000,50\nVCN.TO,5000,100\n",
        "holdings.csv",
        "my-tfsa",
        date(2026, 1, 1),
    )
    assert record.name == "my-tfsa"
    assert record.holdings == (
        Holding("VFV.TO", 10000, 50),
        Holding("VCN.TO", 5000, 100),
    )
    assert record.instruments == ()  # Missing rates must stay unknown.


@pytest.mark.parametrize(
    "payload",
    [
        b"ticker,market_value\n,100\n",
        b"ticker,market_value\nVFV.TO,inf\n",
        b"ticker,market_value\nVFV.TO,-1\n",
        b"ticker,market_value\nVFV.TO,100\nVFV.TO,200\n",
        b"ticker,shares\nVFV.TO,10\n",
    ],
)
def test_holdings_import_refuses_invalid_rows_instead_of_silently_dropping_them(
    payload,
):
    from pysharpe.app.portfolio_import import _portfolio_from_upload

    with pytest.raises((ValueError, PySharpeError)):
        _portfolio_from_upload(payload, "holdings.csv", "test", date(2026, 1, 1))


def test_snapshot_import_preserves_metadata_and_rejects_newer_schema():
    import json

    from pysharpe.app.portfolio_import import _portfolio_from_upload

    record = PortfolioRecord(
        "original",
        holdings=(Holding("VFV.TO", 10000),),
        instruments=(InstrumentRecord("VFV.TO", mer=0.001),),
    )
    imported = _portfolio_from_upload(
        json.dumps(record.to_dict()).encode(), "snapshot.json", "copy", date(2026, 1, 1)
    )
    assert imported.instruments == record.instruments
    assert imported.name == "copy"
    payload = dict(record.to_dict(), schema_version=999)
    with pytest.raises(ValueError):
        _portfolio_from_upload(
            json.dumps(payload).encode(), "snapshot.json", "copy", date(2026, 1, 1)
        )
