"""Tests for the Streamlit dashboard.

.. note::

    **Canadian TFSA Context** — The dashboard operates on CAD-denominated
    ETF portfolios.  All test data is synthetic.  No live market data,
    single-stock recommendations, or day-trading signals are used.
"""

import datetime as dt
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app
from pysharpe.optimization.models import (
    OptimisationPerformance,
    OptimisationResult,
    PortfolioWeights,
)
from pysharpe.optimization.tax_location import ReturnBasis

# Streamlit >= 1.66 resolves a relative ``AppTest.from_file`` path against the
# calling test module, not the working directory. Anchor the real dashboard
# script to the repository root so the harness works from any CWD.
APP_SCRIPT = Path(__file__).resolve().parents[1] / "app.py"


class ColumnContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ContainerContext:
    def __init__(self, owner: "StreamlitStub") -> None:
        self.owner = owner

    def __enter__(self) -> "StreamlitStub":
        return self.owner

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class ExpanderContext:
    def __init__(
        self, owner: "StreamlitStub", label: str, expanded: bool = False
    ) -> None:
        self.owner = owner
        self.label = label
        self.expanded = expanded

    def __enter__(self) -> "StreamlitStub":
        return self.owner

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class SpinnerContext:
    def __init__(self, owner: "StreamlitStub", text: str = "") -> None:
        self.owner = owner
        self.text = text

    def __enter__(self) -> "StreamlitStub":
        return self.owner

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class Placeholder:
    def __init__(self, owner: "StreamlitStub") -> None:
        self.owner = owner
        self.emptied = False

    def container(self) -> ContainerContext:
        return ContainerContext(self.owner)

    def empty(self) -> None:
        self.emptied = True


class SidebarAPI:
    def __init__(self, owner: "StreamlitStub") -> None:
        self.owner = owner
        self.uploaded_file: io.StringIO | None = None
        self.text_value = "AAPL,MSFT"
        self.start_date = dt.date(2024, 1, 1)
        self.end_date = dt.date(2024, 6, 1)
        self.date_defaults: list[tuple[str, object]] = []
        self.number_values = {
            "Initial Investment": 1000.0,
            "Monthly Contribution": 250.0,
        }
        self.slider_values = {
            "Months": 240,
            "Annual Return Rate": 0.08,
        }
        self.slider_calls: list[tuple[str, dict]] = []
        self.slider_defaults: dict[str, object] = {}
        self.keyed_values: dict[str, float] = {}
        self.checkbox_values = {}
        self.selectbox_values: dict[str, str] = {}

    def header(self, *_args, **_kwargs) -> None:
        return None

    def file_uploader(self, *_args, **_kwargs) -> io.StringIO | None:
        return self.uploaded_file

    def text_input(self, *_args, **_kwargs) -> str:
        return self.text_value

    def selectbox(self, label: str, options, index: int = 0, **_kwargs):
        return self.selectbox_values.get(label, options[index])

    def date_input(self, label: str, default: object = None, **_kwargs) -> dt.date:
        self.date_defaults.append((label, default))
        return self.start_date if label == "Start" else self.end_date

    def number_input(self, label: str, **kwargs) -> float:
        return self.number_values.get(label, kwargs.get("value", 0.0))

    def slider(self, label: str, *args, **kwargs):
        key = kwargs.get("key")
        if key is not None and key in self.keyed_values:
            self.slider_calls.append((label, kwargs))
            self.slider_defaults[label] = self.keyed_values[key]
            return self.keyed_values[key]
        default_val = kwargs.get("value")
        if default_val is None and len(args) >= 3:
            default_val = args[2]
        elif default_val is None:
            default_val = 0.0
        self.slider_calls.append((label, kwargs))
        self.slider_defaults[label] = default_val
        return self.slider_values.get(label, default_val)

    def checkbox(self, label: str, value: bool = False, **_kwargs) -> bool:
        return self.checkbox_values.get(label, value)

    def info(self, message: str) -> None:
        self.owner.info(message)

    def warning(self, message: str) -> None:
        self.owner.warning(message)

    def error(self, message: str) -> None:
        self.owner.warning(message)

    def caption(self, message: str) -> None:
        self.owner.write(message)

    def text(self, message: str) -> None:
        self.owner.write(message)


class StreamlitStub:
    def __init__(self) -> None:
        self.info_calls: list[str] = []
        self.warning_calls: list[str] = []
        self.success_calls: list[str] = []
        self.line_chart_calls: list[tuple[pd.DataFrame, dict]] = []
        self.bar_chart_calls: list[tuple[pd.Series, dict]] = []
        self.altair_chart_calls: list[tuple[object, dict]] = []
        self.metric_calls: list[tuple[str, str]] = []
        self.dataframe_calls: list[object] = []
        self.table_calls: list[object] = []
        self.pyplot_calls: list[object] = []
        self.download_button_calls: list[tuple[str, dict]] = []
        self.subheader_calls: list[str] = []
        self.title_calls: list[str] = []
        self.write_calls: list[str] = []
        self.page_config_calls: list[tuple[tuple, dict]] = []
        self.placeholder_calls: list[Placeholder] = []
        self.tabs_calls: list[list[str]] = []
        self.button_states: dict[str, bool] = {}
        self.sidebar = SidebarAPI(self)
        self.session_state: dict[str, object] = {}
        self.number_values: dict[str, float] = {
            "Initial Investment": 1000.0,
            "Monthly Contribution": 250.0,
        }
        self.slider_values: dict[str, float] = {
            "Months": 240,
            "Annual Return Rate": 0.08,
        }

    def cache_data(self, **_kwargs):
        def decorator(func):
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)

            wrapper.__wrapped__ = func  # type: ignore[attr-defined]
            return wrapper

        return decorator

    def info(self, message: str) -> None:
        self.info_calls.append(message)

    def warning(self, message: str) -> None:
        self.warning_calls.append(message)

    def success(self, message: str) -> None:
        self.success_calls.append(message)

    def error(self, message: str) -> None:
        self.warning_calls.append(message)

    def set_page_config(self, *args, **kwargs) -> None:
        self.page_config_calls.append((args, kwargs))

    def title(self, message: str) -> None:
        self.title_calls.append(message)

    def write(self, message: str) -> None:
        self.write_calls.append(message)

    def caption(self, message: str) -> None:
        self.write_calls.append(message)

    def markdown(self, message: str) -> None:
        self.write_calls.append(message)

    def subheader(self, message: str) -> None:
        self.subheader_calls.append(message)

    def line_chart(self, data: pd.DataFrame, **kwargs) -> None:
        self.line_chart_calls.append((data, kwargs))

    def bar_chart(self, data: pd.Series, **kwargs) -> None:
        self.bar_chart_calls.append((data, kwargs))

    def altair_chart(self, chart: object, **kwargs) -> None:
        self.altair_chart_calls.append((chart, kwargs))

    def metric(
        self, label: str, value: str, delta: str | None = None, help: str | None = None
    ) -> None:
        self.metric_calls.append((label, value, delta, help))

    def dataframe(self, value: object) -> None:
        self.dataframe_calls.append(value)

    def table(self, value: object) -> None:
        self.table_calls.append(value)

    def pyplot(self, fig: object, **kwargs) -> None:  # noqa: ARG002
        self.pyplot_calls.append(fig)

    def number_input(self, label: str, **kwargs) -> float:
        return self.number_values.get(label, float(kwargs.get("value", 0.0)))

    def slider(self, label: str, *args, **kwargs):
        default_val = kwargs.get("value")
        if default_val is None and len(args) >= 3:
            default_val = args[2]
        elif default_val is None:
            default_val = 0.0
        return self.slider_values.get(label, default_val)

    def download_button(self, label: str, **kwargs) -> None:
        self.download_button_calls.append((label, kwargs))

    def columns(self, spec: int) -> list[ColumnContext]:
        if isinstance(spec, (list, tuple)):
            return [ColumnContext() for _ in spec]
        return [ColumnContext() for _ in range(spec)]

    def tabs(self, labels: list[str]) -> list[ColumnContext]:
        self.tabs_calls.append(labels)
        return [ColumnContext() for _ in labels]

    def empty(self) -> Placeholder:
        placeholder = Placeholder(self)
        self.placeholder_calls.append(placeholder)
        return placeholder

    def button(self, label: str, **kwargs) -> bool:  # noqa: ARG002 - kwargs unused
        return self.button_states.get(label, False)

    def expander(self, label: str, expanded: bool = False) -> ExpanderContext:
        return ExpanderContext(self, label, expanded)

    def spinner(self, text: str = "") -> SpinnerContext:
        return SpinnerContext(self, text)

    def stop(self) -> None:
        raise StreamlitStop()

    def set_button_state(self, label: str, value: bool) -> None:
        self.button_states[label] = value


class StreamlitStop(Exception):
    """Raised by st.stop() to halt Streamlit execution."""


class DummyChart:
    def __init__(self, data: pd.DataFrame) -> None:
        self.data = data
        self.inner_radius: int | None = None
        self.encoding: dict | None = None
        self.properties_args: dict | None = None

    def mark_arc(self, innerRadius: int) -> "DummyChart":
        self.inner_radius = innerRadius
        return self

    def encode(self, **kwargs) -> "DummyChart":
        self.encoding = kwargs
        return self

    def properties(self, **kwargs) -> "DummyChart":
        self.properties_args = kwargs
        return self


class DummyAlt:
    def Chart(self, data: pd.DataFrame) -> DummyChart:  # noqa: N802
        return DummyChart(data)

    def Theta(self, field: str, type: str) -> tuple[str, str, str]:  # noqa: N802
        return ("theta", field, type)

    def Color(self, field: str, type: str) -> tuple[str, str, str]:  # noqa: N802
        return ("color", field, type)

    def Tooltip(
        self, field: str, title: str, format: str | None = None
    ) -> tuple[str, str, str, str | None]:  # noqa: N802
        return ("tooltip", field, title, format)


@pytest.fixture
def streamlit_stub(monkeypatch: pytest.MonkeyPatch) -> StreamlitStub:
    stub = StreamlitStub()
    monkeypatch.setattr(app, "st", stub)
    return stub


@pytest.fixture
def alt_stub(monkeypatch: pytest.MonkeyPatch) -> DummyAlt:
    stub = DummyAlt()
    monkeypatch.setattr(app, "alt", stub)
    return stub


def test_plot_cumulative_returns_empty_data(streamlit_stub: StreamlitStub) -> None:
    app.plot_cumulative_returns(pd.DataFrame())

    assert streamlit_stub.info_calls == [
        "No price data available to plot cumulative returns."
    ]
    assert not streamlit_stub.line_chart_calls


def test_plot_cumulative_returns_insufficient_history(
    streamlit_stub: StreamlitStub,
) -> None:
    price_frame = pd.DataFrame(
        {"AAPL": [100.0]}, index=pd.date_range("2023-01-01", periods=1)
    )

    app.plot_cumulative_returns(price_frame)

    assert (
        streamlit_stub.info_calls[-1]
        == "Not enough price history to compute cumulative returns."
    )


def test_plot_cumulative_returns_renders_chart(streamlit_stub: StreamlitStub) -> None:
    price_frame = pd.DataFrame(
        {
            "AAPL": [100.0, 101.0, 103.0],
            "MSFT": [200.0, 198.0, 202.0],
        },
        index=pd.date_range("2023-01-01", periods=3, freq="D"),
    )

    app.plot_cumulative_returns(price_frame)

    assert len(streamlit_stub.line_chart_calls) == 1
    chart_data, kwargs = streamlit_stub.line_chart_calls[0]
    assert not chart_data.empty
    assert "height" in kwargs and kwargs["height"] == 320


def test_plot_weights_with_positive_allocations(
    streamlit_stub: StreamlitStub, alt_stub: DummyAlt
) -> None:
    weights = SimpleNamespace(allocations={"AAPL": 0.6, "MSFT": 0.4})

    app.plot_weights(weights)

    assert len(streamlit_stub.bar_chart_calls) == 1
    assert len(streamlit_stub.altair_chart_calls) == 1
    chart, kwargs = streamlit_stub.altair_chart_calls[0]
    assert isinstance(chart, DummyChart)
    assert chart.data["Ticker"].tolist() == ["AAPL", "MSFT"]
    assert kwargs.get("width") == "stretch"


def test_plot_weights_no_positive_allocations(
    streamlit_stub: StreamlitStub, alt_stub: DummyAlt
) -> None:
    weights = SimpleNamespace(allocations={"AAPL": 0.0, "MSFT": -0.2})

    app.plot_weights(weights)

    assert streamlit_stub.info_calls[-1] == "No positive weights to display."
    assert not streamlit_stub.bar_chart_calls
    assert not streamlit_stub.altair_chart_calls


def test_plot_weights_altair_missing(
    streamlit_stub: StreamlitStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "alt", None)
    weights = SimpleNamespace(allocations={"AAPL": 0.7, "MSFT": 0.3})

    app.plot_weights(weights)

    assert "Install the 'altair' package" in streamlit_stub.info_calls[-1]
    assert len(streamlit_stub.bar_chart_calls) == 1


def test_render_metrics_table_returns_dataframe(streamlit_stub: StreamlitStub) -> None:
    results = app.MetricResults(
        returns=pd.DataFrame(),
        expected=pd.Series([0.1, 0.2], index=["AAPL", "MSFT"]),
        volatility=pd.Series([0.15, 0.25], index=["AAPL", "MSFT"]),
        sharpe=pd.Series([0.8, 0.9], index=["AAPL", "MSFT"]),
    )

    summary = app.render_metrics_table(results)

    assert isinstance(summary, pd.DataFrame)
    assert list(summary.columns) == [
        "expected_return",
        "annual_volatility",
        "sharpe_ratio",
    ]
    assert streamlit_stub.dataframe_calls  # Styler object recorded


def test_render_dca_projection_emits_metrics(
    monkeypatch: pytest.MonkeyPatch, streamlit_stub: StreamlitStub
) -> None:
    class FakeProjection:
        months = [0, 1, 2]
        balances = [1000.0, 1200.0, 1500.0]
        contributions = [1000.0, 1100.0, 1200.0]

        @staticmethod
        def final_balance() -> float:
            return 1500.0

        @staticmethod
        def final_contribution() -> float:
            return 1200.0

    monkeypatch.setattr(app, "simulate_dca", lambda **kwargs: FakeProjection())

    projection_df = app.render_dca_projection(3, 1000.0, 100.0, 0.08)

    assert list(projection_df.columns) == ["Months", "Balance", "Contributions"]
    assert len(streamlit_stub.line_chart_calls) == 1
    assert streamlit_stub.metric_calls[0][0:2] == ("Final Balance", "$1,500.00")
    assert streamlit_stub.metric_calls[1][0:2] == ("Total Contributions", "$1,200.00")
    assert streamlit_stub.metric_calls[2][0:3] == (
        "Net Investment Gain",
        "$300.00",
        "+25.00%",
    )


def test_sidebar_controls_download_flow(
    monkeypatch: pytest.MonkeyPatch, streamlit_stub: StreamlitStub, alt_stub: DummyAlt
) -> None:
    streamlit_stub.sidebar.text_value = "AAPL, MSFT"

    price_frame = pd.DataFrame(
        {
            "AAPL Close": [100.0, 101.0],
            "AAPL Volume": [1_000, 1_050],
            "MSFT Close": [200.0, 203.0],
        },
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    preview_frame = price_frame.drop(columns=["AAPL Volume"])
    metadata = pd.DataFrame(
        {
            "name": ["Apple", "Microsoft"],
            "exchange": ["NASDAQ", "NASDAQ"],
            "currency": ["USD", "USD"],
        },
        index=["AAPL", "MSFT"],
    )

    portfolio_data = app.PortfolioData(
        tickers=("AAPL", "MSFT"),
        prices=price_frame.drop(columns=["AAPL Volume"]).rename(
            columns={"AAPL Close": "AAPL", "MSFT Close": "MSFT"}
        ),
        collated=price_frame.drop(columns=["AAPL Volume"]).rename(
            columns={"AAPL Close": "AAPL", "MSFT Close": "MSFT"}
        ),
        price_history_dir=app.SETTINGS.price_history_dir,
        collated_path=app.SETTINGS.export_dir / "streamlit_test_collated.csv",
        start=price_frame.index.min(),
        end=price_frame.index.max(),
        warnings=(),
        used_cache=False,
    )

    monkeypatch.setattr(app, "load_prices", lambda tickers, start, end: portfolio_data)
    monkeypatch.setattr(
        app, "load_preview_data", lambda tickers, end_date: preview_frame.copy()
    )
    monkeypatch.setattr(app, "gather_metadata", lambda tickers: metadata.copy())

    controls = app.sidebar_controls()

    assert controls["source"] == "download"
    assert controls["return_basis"] is ReturnBasis.NET_OF_EXPENSES
    assert controls["tickers"] == ("AAPL", "MSFT")
    assert list(controls["price_data"].columns) == ["AAPL", "MSFT"]
    assert controls["metadata"].index.name == "Ticker"

    # Dynamic boundaries: fetched history drives the UI date defaults.
    assert controls["overlap"] == (
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    )
    date_defaults = dict(streamlit_stub.sidebar.date_defaults)
    assert date_defaults["Start"] == dt.date(2024, 1, 1)
    assert date_defaults["End"] == dt.date(2024, 1, 2)

    # Strict 1/N equal-weight defaults for the two-asset selection.
    assert controls["custom_weights"] == {"AAPL": 0.5, "MSFT": 0.5}
    assert streamlit_stub.sidebar.slider_defaults["Weight: AAPL"] == 0.5
    assert streamlit_stub.sidebar.slider_defaults["Weight: MSFT"] == 0.5

    assert controls["download_summary"]["tickers"] == ("AAPL", "MSFT")
    assert controls["download_summary"]["warnings"] == ()
    assert controls["download_summary"]["used_cache"] is False
    assert controls["download_summary"]["overlap_start"] == "2024-01-01"
    assert controls["download_summary"]["overlap_end"] == "2024-01-02"
    assert controls["portfolio_data"].collated_path == portfolio_data.collated_path
    assert controls["portfolio_data"].used_cache is False
    assert controls["portfolio_data"].warnings == ()


def test_sidebar_controls_upload_flow(
    monkeypatch: pytest.MonkeyPatch, streamlit_stub: StreamlitStub
) -> None:
    csv_data = io.StringIO("Date,AAPL\n2024-01-01,100\n2024-01-02,101\n")
    streamlit_stub.sidebar.uploaded_file = csv_data

    monkeypatch.setattr(
        app,
        "load_prices",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("load_prices not used")
        ),
    )
    monkeypatch.setattr(
        app,
        "load_preview_data",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("load_preview_data not used")
        ),
    )
    monkeypatch.setattr(
        app,
        "gather_metadata",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("gather_metadata not used")
        ),
    )

    controls = app.sidebar_controls()

    assert controls["source"] == "upload"
    assert controls["return_basis"] is None
    assert controls["tickers"] == ("AAPL",)
    assert controls["metadata"].loc["AAPL", "name"] == "Provided via CSV"
    assert controls["download_summary"] is None
    assert isinstance(controls["portfolio_data"], app.PortfolioData)
    assert controls["portfolio_data"].used_cache is False
    assert controls["overlap"] == (
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
    )
    # Single-asset selection is still a strict 1/N allocation (N=1).
    assert controls["custom_weights"] == {"AAPL": 1.0}

    csv_data.seek(0)
    streamlit_stub.sidebar.selectbox_values["Uploaded price return basis"] = (
        "Gross of fund expenses"
    )
    gross_controls = app.sidebar_controls()
    assert gross_controls["return_basis"] is ReturnBasis.GROSS_OF_EXPENSES


def test_sidebar_controls_removed_upload_stops_before_download_and_recovers(
    monkeypatch: pytest.MonkeyPatch, streamlit_stub: StreamlitStub
) -> None:
    """A missing upload must never silently change the source to live prices."""
    streamlit_stub.sidebar.uploaded_file = io.StringIO(
        "Date,VFV.TO\n2024-01-01,100\n2024-01-02,101\n"
    )

    def reject_download(*args, **kwargs):
        raise AssertionError("A removed upload must not download replacement data")

    monkeypatch.setattr(app, "load_prices", reject_download)
    monkeypatch.setattr(app, "load_preview_data", reject_download)
    monkeypatch.setattr(app, "gather_metadata", reject_download)

    first = app.sidebar_controls()
    assert first["source"] == "upload"
    streamlit_stub.sidebar.uploaded_file = None

    # Repeat the missing-upload rerun: neither run may replace session state.
    for _ in range(2):
        with pytest.raises(StreamlitStop):
            app.sidebar_controls()
        assert streamlit_stub.session_state[app._SS_DATA]["source"] == "upload"
        assert "re-upload" in streamlit_stub.warning_calls[-1].lower()

    streamlit_stub.sidebar.uploaded_file = io.StringIO(
        "Date,VCN.TO\n2024-01-01,200\n2024-01-02,201\n"
    )
    recovered = app.sidebar_controls()
    assert recovered["source"] == "upload"
    assert recovered["tickers"] == ("VCN.TO",)
    assert recovered["return_basis"] is None


def test_sidebar_controls_weights_reset_on_ticker_change(
    monkeypatch: pytest.MonkeyPatch,
    streamlit_stub: StreamlitStub,
    alt_stub: DummyAlt,
) -> None:
    """Adding/removing tickers resets weights to strict 1/N without stale state."""

    def make_portfolio_data(tickers: list[str]) -> app.PortfolioData:
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        frame = pd.DataFrame(
            {ticker: [100.0 + offset for offset in range(3)] for ticker in tickers},
            index=dates,
        )
        return app.PortfolioData(
            tickers=tuple(tickers),
            prices=frame,
            collated=frame,
            price_history_dir=app.SETTINGS.price_history_dir,
            collated_path=None,
            start=dates.min(),
            end=dates.max(),
            warnings=(),
            used_cache=False,
        )

    fetch_counts: dict[tuple[str, ...], int] = {}

    def fake_load_prices(tickers, start, end):
        key = tuple(tickers)
        fetch_counts[key] = fetch_counts.get(key, 0) + 1
        return make_portfolio_data(list(tickers))

    monkeypatch.setattr(app, "load_prices", fake_load_prices)
    monkeypatch.setattr(
        app, "load_preview_data", lambda tickers, end_date: pd.DataFrame()
    )
    monkeypatch.setattr(app, "gather_metadata", lambda tickers: pd.DataFrame())

    streamlit_stub.sidebar.text_value = "AAA, BBB"
    first = app.sidebar_controls()
    assert first["custom_weights"] == {"AAA": 0.5, "BBB": 0.5}

    # Simulate the user moving the OLD slider widgets before adding a ticker.
    streamlit_stub.sidebar.keyed_values["weight_AAA,BBB_AAA"] = 0.8
    streamlit_stub.sidebar.keyed_values["weight_AAA,BBB_BBB"] = 0.2

    # Adding a ticker: stale slider state must not leak; defaults are 1/3.
    streamlit_stub.sidebar.text_value = "AAA, BBB, CCC"
    second = app.sidebar_controls()
    assert set(second["tickers"]) == {"AAA", "BBB", "CCC"}
    assert second["custom_weights"] == pytest.approx(
        {"AAA": 1 / 3, "BBB": 1 / 3, "CCC": 1 / 3}
    )
    assert streamlit_stub.sidebar.slider_defaults["Weight: AAA"] == pytest.approx(1 / 3)
    assert streamlit_stub.sidebar.slider_defaults["Weight: BBB"] == pytest.approx(1 / 3)
    assert streamlit_stub.sidebar.slider_defaults["Weight: CCC"] == pytest.approx(1 / 3)

    # Removing a ticker: weights reset to 1/2 for the remaining pair.
    streamlit_stub.sidebar.text_value = "AAA, CCC"
    third = app.sidebar_controls()
    assert set(third["tickers"]) == {"AAA", "CCC"}
    assert third["custom_weights"] == pytest.approx({"AAA": 0.5, "CCC": 0.5})
    net_signature = app._analysis_signature(
        {"return_basis": ReturnBasis.NET_OF_EXPENSES}
    )
    gross_signature = app._analysis_signature(
        {"return_basis": ReturnBasis.GROSS_OF_EXPENSES}
    )
    assert net_signature != gross_signature
    assert fetch_counts[("AAA", "BBB")] == 1
    assert fetch_counts[("AAA", "BBB", "CCC")] == 1
    assert fetch_counts[("AAA", "CCC")] == 1


def test_streamlit_run_renders_dashboard_not_blank() -> None:
    """``streamlit run app.py`` must render the dashboard, not a blank page.

    Regression: app.py once defined ``main()`` without invoking it via the
    ``if __name__ == "__main__"`` guard, so running the script produced zero
    elements.  This test executes the real script through Streamlit's
    AppTest harness (with pre-seeded session state so no network is
    touched) and asserts the page actually renders.
    """
    price_frame = pd.DataFrame(
        {
            "VFV.TO": [100.0, 101.0, 102.0],
            "VCN.TO": [50.0, 51.0, 52.0],
            "VDY.TO": [30.0, 31.0, 32.0],
            "QQC.TO": [200.0, 201.0, 202.0],
        },
        index=pd.date_range("2024-01-01", periods=3, freq="D"),
    )
    # Seed the same ticker set as the sidebar default so the app skips the
    # (network-bound) download entirely.
    seed_state = {
        "ticker_sig": "QQC.TO,VCN.TO,VDY.TO,VFV.TO",
        "source": "download",
        "tickers": ("QQC.TO", "VCN.TO", "VDY.TO", "VFV.TO"),
        "portfolio_data": app.PortfolioData(
            tickers=("QQC.TO", "VCN.TO", "VDY.TO", "VFV.TO"),
            prices=price_frame,
            collated=price_frame,
            price_history_dir=app.SETTINGS.price_history_dir,
            collated_path=None,
            start=price_frame.index.min(),
            end=price_frame.index.max(),
            warnings=(),
            used_cache=False,
        ),
        "full_prices": price_frame,
        "overlap": (price_frame.index.min(), price_frame.index.max()),
        "preview": price_frame,
        "metadata": pd.DataFrame(),
        "download_summary": None,
    }

    at = AppTest.from_file(str(APP_SCRIPT), default_timeout=60)
    at.session_state["data_state"] = seed_state
    at.run()

    assert not at.exception
    assert at.title[0].value == "PySharpe Interactive Dashboard"
    assert len(at.tabs) == 4
    assert len(at.sidebar.date_input) == 2
    assert sorted(s.value for s in at.sidebar.slider) == [0.25, 0.25, 0.25, 0.25]


def test_main_renders_dashboard(
    monkeypatch: pytest.MonkeyPatch, streamlit_stub: StreamlitStub, alt_stub: DummyAlt
) -> None:
    price_frame = pd.DataFrame(
        {
            "AAPL": [100.0, 101.0, 102.0],
            "MSFT": [200.0, 202.0, 201.0],
        },
        index=pd.date_range("2024-01-01", periods=3, freq="D"),
    )
    metadata = pd.DataFrame(
        {
            "name": ["Apple", "Microsoft"],
            "exchange": ["NASDAQ", "NASDAQ"],
            "currency": ["USD", "USD"],
        },
        index=["AAPL", "MSFT"],
    )
    metric_result = app.MetricResults(
        returns=price_frame.pct_change().dropna(),
        expected=pd.Series({"AAPL": 0.1, "MSFT": 0.2}),
        volatility=pd.Series({"AAPL": 0.15, "MSFT": 0.25}),
        sharpe=pd.Series({"AAPL": 0.65, "MSFT": 0.80}),
    )

    streamlit_stub.set_button_state("Run Analytics & Optimization", True)

    portfolio_data = app.PortfolioData(
        tickers=("AAPL", "MSFT"),
        prices=price_frame,
        collated=price_frame,
        price_history_dir=app.SETTINGS.price_history_dir,
        collated_path=app.SETTINGS.export_dir / "streamlit_demo_collated.csv",
        start=price_frame.index.min(),
        end=price_frame.index.max(),
        warnings=(),
        used_cache=False,
    )

    def fake_sidebar_controls():
        return {
            "data": price_frame,
            "price_data": price_frame,
            "portfolio_data": portfolio_data,
            "tickers": ("AAPL", "MSFT"),
            "preview": price_frame,
            "metadata": metadata,
            "start": dt.date(2024, 1, 1),
            "end": dt.date(2024, 1, 3),
            "overlap": (price_frame.index.min(), price_frame.index.max()),
            "source": "download",
            "ticker_sig": "AAPL,MSFT",
            "custom_weights": {"AAPL": 0.5, "MSFT": 0.5},
            "equal_weights": {"AAPL": 0.5, "MSFT": 0.5},
            "download_summary": {
                "tickers": ("AAPL", "MSFT"),
                "price_history_dir": str(app.SETTINGS.price_history_dir),
                "collated_path": str(portfolio_data.collated_path),
                "start": price_frame.index.min().isoformat(),
                "end": price_frame.index.max().isoformat(),
                "overlap_start": price_frame.index.min().isoformat(),
                "overlap_end": price_frame.index.max().isoformat(),
                "rows": price_frame.shape[0],
                "columns": price_frame.shape[1],
                "warnings": (),
                "used_cache": False,
            },
        }

    plot_calls: dict[str, pd.DataFrame] = {}
    pie_calls: dict[str, dict[str, float]] = {}

    monkeypatch.setattr(app, "sidebar_controls", fake_sidebar_controls)
    monkeypatch.setattr(app, "compute_metrics", lambda _: metric_result)
    monkeypatch.setattr(
        app,
        "plot_cumulative_returns",
        lambda df: plot_calls.update({"returns": df.copy()}),
    )
    monkeypatch.setattr(
        app,
        "plot_weight_pies",
        lambda allocations: pie_calls.update(
            {name: dict(weights) for name, weights in allocations.items()}
        ),
    )
    fake_opt_result = OptimisationResult(
        name="PySharpe Optimized",
        weights=PortfolioWeights({"AAPL": 0.6, "MSFT": 0.4}),
        performance=OptimisationPerformance(0.1, 0.15, 0.8, "2024-01-01", "2024-01-03"),
    )
    equal_port = OptimisationResult(
        name="Equal-Weight (1/N)",
        weights=PortfolioWeights({"AAPL": 0.5, "MSFT": 0.5}),
        performance=OptimisationPerformance(
            0.09, 0.14, 0.64, "2024-01-01", "2024-01-03"
        ),
    )

    def fake_run_full_analysis(*args, **kwargs):
        return {
            "opt_result": fake_opt_result,
            "equal_port": equal_port,
            "user_port": fake_opt_result,
            "benchmarks_df": pd.DataFrame(
                {
                    "Ticker": ["VEQT.TO"],
                    "Annualized Return": [0.09],
                    "Annualized Volatility": [0.14],
                    "Sharpe Ratio": [0.64],
                }
            ),
            "frontier_rets": np.array([0.05, 0.10, 0.15]),
            "frontier_vols": np.array([0.08, 0.12, 0.18]),
        }

    monkeypatch.setattr(app, "run_full_analysis", fake_run_full_analysis)
    monkeypatch.setattr(
        app,
        "plot_weights",
        lambda weights: plot_calls.update({"weights": pd.Series(weights.allocations)}),
    )
    monkeypatch.setattr(
        app,
        "render_dca_projection",
        lambda *args, **kwargs: pd.DataFrame(
            {
                "Months": [0, 1],
                "Balance": [1000.0, 1100.0],
                "Contributions": [1000.0, 1250.0],
            }
        ),
    )

    app.main()

    assert streamlit_stub.title_calls[0] == "PySharpe Interactive Dashboard"
    assert any("Downloaded" in msg for msg in streamlit_stub.success_calls)
    assert "returns" in plot_calls and "weights" in plot_calls

    # Four-tab stepwise layout.
    assert len(streamlit_stub.tabs_calls) == 1
    tab_labels = streamlit_stub.tabs_calls[0]
    assert len(tab_labels) == 4
    assert "Portfolio Metrics & Comparison" in tab_labels[0]
    assert tab_labels[1] == "\U0001f4c8 Efficient Frontier"
    assert "DCA Simulation" in tab_labels[2]
    assert "Raw Data & Logs" in tab_labels[3]

    # Pie charts reflect the normalized 1/N baseline and custom mix.
    assert pie_calls["Equal-Weight (1/N)"] == {"AAPL": 0.5, "MSFT": 0.5}
    assert pie_calls["Custom Mix"] == {"AAPL": 0.5, "MSFT": 0.5}
    assert pie_calls["PySharpe Optimized"] == {"AAPL": 0.6, "MSFT": 0.4}

    # Equal-weight baseline appears first in the comparison table.
    assert streamlit_stub.table_calls
    comparison = streamlit_stub.table_calls[0]
    assert comparison["Portfolio"].tolist()[0] == "Equal-Weight (1/N)"

    assert len(streamlit_stub.download_button_calls) == 3
