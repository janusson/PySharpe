"""Command line interface for PySharpe."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from pysharpe import data_collector, workflows
from pysharpe.analysis import load_category_map
from pysharpe.analysis.portfolio_analytics import (
    PortfolioAnalyticsReport,
    analyse_portfolio,
    compute_fund_costs,
)
from pysharpe.config import ExecutionConfig, get_settings, load_execution_config
from pysharpe.data import PortfolioRepository
from pysharpe.data.portfolio import (
    ConstituentHolding,
    Holding,
    InstrumentRecord,
    PortfolioRecord,
    PortfolioStore,
    load_portfolio_metadata,
)
from pysharpe.exceptions import PySharpeError
from pysharpe.execution.allocator import (
    AllocationConfig,
    allocate_contribution,
    score_opportunities,
)
from pysharpe.execution.costs import (
    TradeCostModel,
    estimate_order_costs,
)
from pysharpe.execution.holdings import CLI_ERROR_MESSAGES, parse_holdings_mapping
from pysharpe.execution.rebalance import (
    add_rebalance_arguments,
    rename_holdings_columns,
    run_rebalance,
)
from pysharpe.optimization.bayesian import BayesianOptimizer
from pysharpe.optimization.models import OptimisationResult
from pysharpe.visualization import plot_dca_projection, simulate_dca
from pysharpe.visualization import utils as viz_utils


def _resolve(path: Path | str | None, default: Path) -> Path:
    """Expand user paths and fall back to a default when *path* is ``None``."""

    if path is None:
        return default
    return Path(path).expanduser().resolve()


def _load_execution_config_optional(args: argparse.Namespace) -> ExecutionConfig:
    """Load execution config from file, overriding with CLI flags when provided."""
    from dataclasses import replace

    config_path = None
    if hasattr(args, "config") and args.config:
        config_path = args.config
    config = load_execution_config(config_path)

    # Allow CLI override of allow_fractional
    if hasattr(args, "allow_fractional") and args.allow_fractional is not None:
        config = replace(config, allow_fractional=args.allow_fractional)
    return config


def _summarise_results(results: Iterable[OptimisationResult]) -> None:
    """Print optimisation summaries in a stable order."""

    for outcome in sorted(results, key=lambda item: item.name):
        perf = outcome.performance
        print(
            f"{outcome.name}: return {perf.expected_return:.2%}, "
            f"volatility {perf.volatility:.2%}, sharpe {perf.sharpe_ratio:.2f}"
        )


def _handle_optimise(args: argparse.Namespace) -> int:
    settings = get_settings()
    portfolio_dir = _resolve(args.portfolio_dir, settings.portfolio_dir)
    price_dir = _resolve(args.price_dir, settings.price_history_dir)
    export_dir = _resolve(args.export_dir, settings.export_dir)

    portfolio_dir.mkdir(parents=True, exist_ok=True)
    price_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Pre-warm the PyTensor compilation cache so that Bayesian estimation
    # does not pay the C-compilation latency on its first invocation.
    # This is a non-blocking diagnostic — failures are logged but never
    # halt the optimisation workflow.
    # ------------------------------------------------------------------
    try:
        BayesianOptimizer.warm_compilation_cache()
    except Exception:
        pass  # Non-blocking: never let a cache warm-up abort the workflow.

    try:
        if args.log_dir:
            data_collector.setup_logging(Path(args.log_dir))

        repo = PortfolioRepository(settings, directory=portfolio_dir)
        available = {
            definition.name: definition for definition in repo.list_portfolios()
        }
        if not available:
            print("No portfolios discovered. Add CSV files to the portfolio directory.")
            return 1

        if args.portfolios:
            missing = [name for name in args.portfolios if name not in available]
            if missing:
                print("Unknown portfolio names:")
                for item in missing:
                    print(f"  - {item}")
            targets = [available[name] for name in args.portfolios if name in available]
        else:
            targets = list(available.values())

        if not targets:
            print("No valid portfolios selected.")
            return 1

        target_names = [definition.name for definition in targets]

        if not args.skip_download:
            workflows.download_portfolios(
                portfolio_names=target_names,
                portfolio_dir=portfolio_dir,
                price_history_dir=price_dir,
                export_dir=export_dir,
                period=args.period,
                interval=args.interval,
                start=args.start,
                end=args.end,
            )

        # Optimization configuration
        mer_mapping: dict[str, float] | None = None
        geo_mapping: dict[str, str] | None = None
        max_portfolio_mer: float | None = None
        geo_upper_bounds: dict[str, float] | None = None
        geo_lower_bounds: dict[str, float] | None = None

        config_path = None
        if args.config:
            config_path = Path(args.config).expanduser()
            if not config_path.exists():
                print(f"Configuration file not found: {config_path}")
                return 1
        else:
            default_config = Path("portfolio_config.json")
            if default_config.exists():
                config_path = default_config

        if config_path:
            try:
                with config_path.open("r", encoding="utf-8") as f:
                    config_data = json.load(f)

                mer_mapping = config_data.get("mer_mapping")
                geo_mapping = config_data.get("geo_mapping")

                constraints = config_data.get("constraints", {})
                max_portfolio_mer = constraints.get("max_portfolio_mer")
                geo_upper_bounds = constraints.get("geo_upper_bounds")
                geo_lower_bounds = constraints.get("geo_lower_bounds")

            except json.JSONDecodeError as exc:
                print(f"Error parsing configuration file: {exc}")
                return 1
            except Exception as exc:
                print(f"Unexpected error loading configuration: {exc}")
                return 1
        include_unmapped = not args.drop_unmapped_categories
        category_map: dict[str, str] | None = None
        if args.category_map:
            try:
                category_map = load_category_map(args.category_map)
            except ValueError as exc:
                print(f"Unable to load category map: {exc}")
                return 1
        elif args.use_default_categories:
            category_map = load_category_map()

        execution_config = load_execution_config(config_path)
        proxy_map = get_settings().proxy_map

        results = workflows.optimise_portfolios(
            portfolio_names=target_names,
            collated_dir=export_dir,
            output_dir=export_dir,
            time_constraint=args.time_constraint,
            mer_mapping=mer_mapping,
            max_portfolio_mer=max_portfolio_mer,
            geo_mapping=geo_mapping,
            geo_lower_bounds=geo_lower_bounds,
            geo_upper_bounds=geo_upper_bounds,
            make_plot=not args.no_plot,
            category_map=category_map,
            include_unmapped_categories=include_unmapped,
            return_model=args.return_model,
            base_currency=args.base_currency,
            max_weight=args.max_weight,
            shrinkage_floor=args.shrinkage_floor,
            execution_config=execution_config,
            proxy_map=proxy_map,
        )

        if not results:
            print("No optimisation results produced. Ensure collated data exists.")
            return 1

        _summarise_results(results.values())
        print(f"Artefacts written to {export_dir}")

        if args.plot_holdings_history:
            from pysharpe.visualization import plot_holdings_history

            for name in target_names:
                collated_path = export_dir / f"{name}_collated.csv"
                if not collated_path.exists():
                    print(f"Collated data not found for '{name}', skipping.")
                    continue

                try:
                    frame = pd.read_csv(
                        collated_path, parse_dates=True, index_col="Date"
                    )
                    ax = plot_holdings_history(
                        frame,
                        min_trading_days=20,
                        show=args.holdings_history_output is None,
                    )
                    if args.holdings_history_output:
                        output = Path(args.holdings_history_output).expanduser()
                        output.parent.mkdir(parents=True, exist_ok=True)
                        fig = ax.get_figure()
                        assert fig is not None  # always set after plotting
                        fig.savefig(output, dpi=150, bbox_inches="tight")  # type: ignore[union-attr]
                        print(f"Holdings history plot saved to {output}")
                except PySharpeError as exc:
                    print(f"Error plotting holdings history for '{name}': {exc}")

        return 0
    except PySharpeError as exc:
        print(f"Error: {exc}")
        return 1


def _handle_allocate(args: argparse.Namespace) -> int:
    import numpy as np

    current_state_path = Path(args.portfolio).expanduser()
    if not current_state_path.exists():
        print(f"Error: Could not find portfolio state file at {current_state_path}")
        print("Please provide a CSV with columns: ticker, current_value, target_weight")
        return 1

    try:
        df = pd.read_csv(current_state_path)
    except Exception as exc:
        print(f"Error reading portfolio state: {exc}")
        return 1

    required_cols = {"ticker", "current_value", "target_weight"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        print(f"Error: Missing required columns in {current_state_path}: {missing}")
        return 1

    config = None
    if args.config:
        config_path = Path(args.config).expanduser()
        if config_path.exists():
            try:
                with config_path.open("r", encoding="utf-8") as f:
                    config_data = json.load(f)

                alloc_cfg_kwargs: dict = {
                    "weight_underweight": 0.0,
                    "weight_valuation": 0.0,
                }
                if "allocation_weights" in config_data:
                    weights = config_data["allocation_weights"]
                    alloc_cfg_kwargs.update(
                        {
                            k: v
                            for k, v in weights.items()
                            if hasattr(AllocationConfig, k)
                        }
                    )

                config = AllocationConfig(**alloc_cfg_kwargs)

                # Overlay fundamental data if present in config
                if "fundamentals" in config_data:
                    funds_df = pd.DataFrame.from_dict(
                        config_data["fundamentals"], orient="index"
                    )
                    funds_df.index.name = "ticker"
                    df = df.merge(funds_df, on="ticker", how="left")

            except Exception as exc:
                print(f"Warning: Failed to load config {config_path}: {exc}")
                print("Proceeding without allocation config.")

    # Ensure required valuation columns exist even if empty
    for col in ["pe_ratio", "pb_ratio", "div_yield", "momentum_6m"]:
        if col not in df.columns:
            df[col] = np.nan

    scored = score_opportunities(df, config=config)
    result = allocate_contribution(
        scored, contribution_dollars=args.amount, config=config
    )

    cols = [
        "ticker",
        "current_value",
        "target_weight",
        "current_weight",
        "underweight",
        "valuation_score",
        "opportunity_score",
        "recommended_allocation",
        "recommended_weight_increase",
    ]

    pd.options.display.float_format = "{:,.4f}".format
    print(f"\nAllocation recommendation for ${args.amount:,.2f}:\n")
    print(result[cols].to_string(index=False))

    return 0


def _handle_simulate_dca(args: argparse.Namespace) -> int:
    projection = simulate_dca(
        months=args.months,
        initial_investment=args.initial,
        monthly_contribution=args.monthly,
        annual_return_rate=args.rate,
    )

    total_contribution = projection.final_contribution()
    final_balance = projection.final_balance()
    print(f"Final contribution: ${total_contribution:,.2f}")
    print(f"Final balance:      ${final_balance:,.2f}")

    if args.plot or args.output:
        ax = plot_dca_projection(projection)
        if args.output:
            output_path = Path(args.output).expanduser()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig = ax.get_figure()
            assert fig is not None
            fig.savefig(output_path)  # type: ignore[union-attr]
            print(f"Plot saved to {output_path}")
        if args.plot:
            viz_utils.require_matplotlib().show()
        else:
            ax.figure.clf()

    return 0


def _handle_plot(args: argparse.Namespace) -> int:
    path = Path(args.input).expanduser()
    if not path.exists():
        print(f"Input file not found: {path}")
        return 1

    frame = pd.read_csv(path)
    if args.date_column and args.date_column in frame.columns:
        frame[args.date_column] = pd.to_datetime(
            frame[args.date_column], errors="coerce"
        )
        frame.set_index(args.date_column, inplace=True)

    columns = args.columns or frame.select_dtypes("number").columns.tolist()
    if not columns:
        print("No numeric columns available to plot.")
        return 1

    if args.type == "heatmap":
        from pysharpe.visualization.correlation import plot_correlation_heatmap

        subset: pd.DataFrame = frame[columns]  # type: ignore[assignment]
        ax = plot_correlation_heatmap(subset, title=args.title)
    else:
        ax = frame[columns].plot(figsize=(8, 4))
        ax.set_title(args.title or path.stem)
        ax.set_ylabel(args.ylabel)
        ax.grid(True)

    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        fig = ax.get_figure()
        assert fig is not None
        fig.savefig(output, dpi=300 if args.type == "heatmap" else None)  # type: ignore[union-attr]
        print(f"Plot saved to {output}")

    if args.show:
        viz_utils.require_matplotlib().show()
    else:
        ax.figure.clf()

    return 0


def _parse_holdings_json(raw: str) -> dict[str, float]:
    """Parse inline JSON or a JSON file path into a holdings mapping.

    Parameters
    ----------
    raw : str
        Either a JSON object string or a path to a JSON file.

    Returns
    -------
    dict[str, float]
        Mapping of ticker symbol to current value or share count.

    Raises
    ------
    DataValidationError
        If the payload is not a valid non-empty ticker-to-number mapping.
    DataIngestionError
        If the holdings JSON file cannot be read.
    """

    return parse_holdings_mapping(raw, messages=CLI_ERROR_MESSAGES)


def _handle_rebalance(args: argparse.Namespace) -> int:
    """Execute the user-facing rebalance CLI workflow.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments for the ``rebalance`` subcommand.

    Returns
    -------
    int
        Process exit code. Returns ``0`` on success and ``1`` for validation,
        parsing, or file errors.
    """

    holdings_mapping = None
    if args.holdings_json:
        try:
            holdings_mapping = _parse_holdings_json(args.holdings_json)
        except (OSError, PySharpeError) as exc:
            print(f"Error: {exc}")
            return 1

    execution_config = _load_execution_config_optional(args)
    proxy_map = get_settings().proxy_map

    try:
        rendered = run_rebalance(
            portfolio_name=args.portfolio,
            new_cash=args.new_cash,
            holdings_csv=args.holdings_csv,
            holdings_mapping=holdings_mapping,
            holdings_kind=args.holdings_kind,
            export_dir=args.export_dir,
            config_path=args.config,
            execution_config=execution_config,
            proxy_map=proxy_map,
            include_zero_buys=args.include_zero_buys,
        )
    except (FileNotFoundError, OSError, ValueError, PySharpeError) as exc:
        print(f"Error: {exc}")
        return 1

    print(rendered)
    return 0


def format_portfolio_report(
    report: PortfolioAnalyticsReport,
    *,
    taxonomies: Sequence[str] | None = None,
) -> str:
    """Render a :class:`PortfolioAnalyticsReport` as plain text."""

    exposures = report.exposures
    lines: list[str] = [
        f"Portfolio: {report.portfolio_name} ({report.base_currency})",
        f"As of: {report.as_of.isoformat() if report.as_of else 'unspecified'}",
        f"Total value: ${exposures.total_value:,.2f}",
    ]
    if exposures.negative_value_excluded:
        lines.append(
            f"Excluded negative value: ${exposures.negative_value_excluded:,.2f} "
            "(shorts are out of scope)"
        )
    lines.append(f"Inputs hash: {report.inputs_hash}")
    lines.append("")

    selected = list(taxonomies) if taxonomies else list(exposures.by_taxonomy)
    for taxonomy in selected:
        categories = exposures.categories(taxonomy)
        if not categories:
            continue
        lines.append(f"{taxonomy}:")
        lines.append(f"  {'Category':<22}{'Weight':>10}{'Value (CAD)':>16}  Flags")
        for exposure in categories:
            flags = []
            if exposure.is_estimate:
                flags.append("estimate")
            if exposure.stale:
                flags.append("stale")
            lines.append(
                f"  {exposure.category:<22}{exposure.weight:>10.4%}"
                f"{exposure.dollar_value:>16,.2f}  {','.join(flags)}"
            )
        lines.append(
            f"  coverage={exposures.coverage.get(taxonomy, 0.0):.2%}"
            f"  invested={exposures.invested_weight:.2%}"
        )
        lines.append("")

    costs = report.fund_costs
    mer_known = (
        "UNKNOWN"
        if costs.weighted_mer_known is None
        else f"{costs.weighted_mer_known:.6%}"
    )
    lines.append("Fund costs (estimate from stated rates and values):")
    lines.append(f"  weighted_mer_known:            {mer_known}")
    lines.append(
        f"  weighted_mer_lower_bound:      {costs.weighted_mer_lower_bound:.6%}"
    )
    lines.append(
        "  estimated_expense_lower_bound: "
        f"${costs.estimated_expense_lower_bound:,.2f}/yr"
    )
    lines.append(
        f"  known_weight={costs.known_weight:.2%}"
        f"  unknown_weight={costs.unknown_weight:.2%}"
        f"  is_lower_bound={costs.is_lower_bound}"
    )
    for row in costs.holdings:
        mer = "UNKNOWN" if row.mer is None else f"{row.mer:.4%}"
        expense = (
            "—"
            if row.estimated_annual_expense is None
            else f"${row.estimated_annual_expense:,.2f}"
        )
        lines.append(
            f"    {row.ticker:<12}{row.weight:>8.2%}  MER {mer:>9}  expense {expense}"
        )
    return "\n".join(lines)


def _holdings_from_frame(frame: pd.DataFrame) -> tuple[Holding, ...]:
    """Build :class:`Holding` rows from a canonicalised holdings frame."""

    frame = rename_holdings_columns(frame)
    if "current_value" not in frame.columns:
        raise PySharpeError(
            "Holdings must include a value column (current_value/value/market_value). "
            "Share-only exports are not supported by 'portfolio import' yet."
        )
    has_shares = "shares" in frame.columns
    has_account = "account" in frame.columns
    holdings: list[Holding] = []
    for row in frame.to_dict(orient="records"):
        ticker = str(row.get("ticker", "")).strip()
        if not ticker:
            raise PySharpeError("Holdings contain a row without a ticker")
        value = pd.to_numeric(pd.Series([row["current_value"]]), errors="coerce").iloc[
            0
        ]
        if pd.isna(value):
            raise PySharpeError(f"Invalid market value for {ticker!r}")
        shares: float | None = None
        if has_shares and not pd.isna(row.get("shares")):
            shares = float(row["shares"])
        account: str | None = None
        if has_account and row.get("account"):
            account = str(row["account"]).strip()
        holdings.append(
            Holding(
                ticker=ticker,
                market_value=float(value),
                shares=shares,
                account=account,
                is_cash=ticker.upper() == "CASH",
            )
        )
    return tuple(holdings)


def _handle_portfolio_import(args: argparse.Namespace) -> int:
    store = PortfolioStore()
    try:
        frame = pd.read_csv(Path(args.holdings).expanduser())
        holdings = _holdings_from_frame(frame)
    except (OSError, PySharpeError, pd.errors.EmptyDataError) as exc:
        print(f"Error: {exc}")
        return 1

    instruments: tuple[InstrumentRecord, ...] = ()
    constituents: tuple[ConstituentHolding, ...] = ()
    metadata_path = args.instruments
    if metadata_path is None:
        default_metadata = Path("portfolio_config.json")
        metadata_path = default_metadata if default_metadata.exists() else None
    if metadata_path is not None:
        try:
            instruments, constituents = load_portfolio_metadata(
                metadata_path, as_of=args.as_of
            )
        except PySharpeError as exc:
            print(f"Error: {exc}")
            return 1

    record = PortfolioRecord(
        name=args.portfolio,
        as_of=args.as_of,
        holdings=holdings,
        instruments=instruments,
        constituents=constituents,
    )
    path = store.save(record)
    print(
        f"Saved portfolio {record.name!r} with {len(record.holdings)} holdings "
        f"and {len(record.instruments)} instruments to {path}"
    )
    return 0


def _handle_portfolio_show(args: argparse.Namespace) -> int:
    store = PortfolioStore()
    try:
        record = store.load(args.portfolio)
        report = analyse_portfolio(record)
    except (FileNotFoundError, PySharpeError) as exc:
        print(f"Error: {exc}")
        return 1
    taxonomies = (args.taxonomy,) if args.taxonomy else None
    print(format_portfolio_report(report, taxonomies=taxonomies))
    return 0


def _handle_portfolio_costs(args: argparse.Namespace) -> int:
    store = PortfolioStore()
    try:
        record = store.load(args.portfolio)
    except (FileNotFoundError, PySharpeError) as exc:
        print(f"Error: {exc}")
        return 1

    costs = compute_fund_costs(record)
    mer_known = (
        "UNKNOWN"
        if costs.weighted_mer_known is None
        else f"{costs.weighted_mer_known:.6%}"
    )
    print(f"Fund costs for {record.name!r} ({record.base_currency}):")
    print(f"  weighted_mer_known:            {mer_known}")
    print(f"  weighted_mer_lower_bound:      {costs.weighted_mer_lower_bound:.6%}")
    print(
        "  estimated_annual_expense:      "
        f"${costs.estimated_expense_lower_bound:,.2f}/yr"
    )
    print(
        f"  known_weight={costs.known_weight:.2%} "
        f"unknown_weight={costs.unknown_weight:.2%} "
        f"is_lower_bound={costs.is_lower_bound}"
    )

    if args.orders:
        try:
            orders = pd.read_csv(Path(args.orders).expanduser())
        except OSError as exc:
            print(f"Error: {exc}")
            return 1
        model = TradeCostModel(
            commission_per_order=args.commission,
            fx_fee_bps=args.fx_fee_bps,
            spread_pct=args.spread_bps / 10_000.0,
            slippage_pct=args.slippage_bps / 10_000.0,
        )
        try:
            report = estimate_order_costs(orders, model)
        except PySharpeError as exc:
            print(f"Error: {exc}")
            return 1
        print("")
        print(
            "Estimated trading costs (projection, not recorded charges):"
            + ("  [zero-cost assumption]" if report.zero_cost_assumed else "")
        )
        for estimate in report.estimates:
            print(
                f"    {estimate.ticker:<12} notional ${estimate.notional:>12,.2f}"
                f"  cost ${estimate.total_cost:,.2f}"
            )
        print(f"  total estimated cost: ${report.total_cost:,.2f}")
    return 0


def _handle_portfolio(args: argparse.Namespace) -> int:
    action = args.portfolio_action
    if action == "import":
        return _handle_portfolio_import(args)
    if action == "show":
        return _handle_portfolio_show(args)
    if action == "costs":
        return _handle_portfolio_costs(args)
    print(f"Unknown portfolio action: {action}")
    return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysharpe",
        description="Portfolio analytics helpers for optimisation and simulations.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # allocate
    allocate = subparsers.add_parser(
        "allocate",
        help="Calculate optimal cash deployment based on drift and valuation.",
    )
    allocate.add_argument(
        "--portfolio",
        required=True,
        help=(
            "Path to CSV containing current portfolio state "
            "(ticker, current_value, target_weight)."
        ),
    )
    allocate.add_argument(
        "--amount",
        type=float,
        required=True,
        help="Dollar amount to contribute to the portfolio.",
    )
    allocate.add_argument(
        "--config",
        type=Path,
        help=(
            "Optional path to a JSON configuration file "
            "defining fundamental valuation mappings."
        ),
    )

    rebalance = subparsers.add_parser(
        "rebalance",
        help="Build buy orders from saved optimisation outputs and current holdings.",
    )
    add_rebalance_arguments(rebalance, include_allow_fractional=True)

    # optimise
    optimise = subparsers.add_parser(
        "optimise",
        help="Download (optional) data and run the optimisation pipeline.",
    )
    optimise.add_argument(
        "--portfolio", dest="portfolios", nargs="*", help="Portfolio names to target."
    )
    optimise.add_argument(
        "--portfolio-dir", type=Path, help="Directory containing portfolio CSV files."
    )
    optimise.add_argument(
        "--price-dir", type=Path, help="Directory for price history CSVs."
    )
    optimise.add_argument(
        "--export-dir", type=Path, help="Directory for collated data and outputs."
    )
    optimise.add_argument("--log-dir", type=Path, help="Optional logging directory.")
    optimise.add_argument(
        "--period",
        default="max",
        help="History period requested when start/end are omitted.",
    )
    optimise.add_argument(
        "--interval",
        default="1d",
        help="Sampling interval for downloads (default: 1d).",
    )
    optimise.add_argument("--start", help="ISO start date for downloads.")
    optimise.add_argument("--end", help="ISO end date for downloads.")
    optimise.add_argument(
        "--time-constraint",
        dest="time_constraint",
        help="ISO start date applied to collated data.",
    )
    optimise.add_argument(
        "--skip-download", action="store_true", help="Reuse previously downloaded data."
    )
    optimise.add_argument(
        "--no-plot", action="store_true", help="Skip allocation pie charts."
    )
    optimise.add_argument(
        "--category-map",
        type=Path,
        help="Optional path to a JSON mapping of ticker -> category.",
    )
    optimise.add_argument(
        "--use-default-categories",
        action="store_true",
        help="Load the default category mapping from the PySharpe info directory.",
    )
    optimise.add_argument(
        "--drop-unmapped-categories",
        action="store_true",
        help=(
            "Discard tickers missing a category instead of "
            "treating them as standalone categories."
        ),
    )
    optimise.add_argument(
        "--config",
        type=Path,
        help=(
            "Path to a JSON configuration file defining "
            "MER, geography, and constraints."
        ),
    )
    optimise.add_argument(
        "--return-model",
        choices=["ema", "mean", "shrinkage", "constant"],
        default="shrinkage",
        help="Expected return calculation method (default: shrinkage).",
    )
    optimise.add_argument(
        "--shrinkage-floor",
        type=float,
        default=0.3,
        help=(
            "Minimum shrinkage intensity for 'shrinkage' return model "
            "(0.0-1.0, default: 0.3)."
        ),
    )
    optimise.add_argument(
        "--base-currency",
        default="CAD",
        help="The target currency for all assets (default: CAD).",
    )
    optimise.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
        help="Maximum allowable weight for any single asset (default: 1.0).",
    )
    optimise.add_argument(
        "--plot-holdings-history",
        action="store_true",
        help="Plot cumulative returns of every holding from collated price data.",
    )
    optimise.add_argument(
        "--holdings-history-output",
        type=Path,
        help="Optional file path to save the holdings history plot.",
    )

    # simulate-dca
    simulate = subparsers.add_parser(
        "simulate-dca",
        help="Generate a dollar-cost averaging projection.",
    )
    simulate.add_argument(
        "--months",
        type=int,
        default=36,
        help="Number of months to simulate (default: 36).",
    )
    simulate.add_argument(
        "--initial", type=float, default=1000.0, help="Initial lump sum investment."
    )
    simulate.add_argument(
        "--monthly", type=float, default=250.0, help="Recurring contribution amount."
    )
    simulate.add_argument(
        "--rate",
        type=float,
        default=0.08,
        help="Annual return rate as a decimal (default: 0.08).",
    )
    simulate.add_argument("--output", help="Optional path to save the generated plot.")
    simulate.add_argument(
        "--plot", action="store_true", help="Display the plot interactively."
    )

    # plot
    plot = subparsers.add_parser(
        "plot",
        help="Plot numeric series from a CSV file (collated data or performance logs).",
    )
    plot.add_argument(
        "--type",
        choices=["line", "heatmap"],
        default="line",
        help="Type of plot to generate (default: line).",
    )
    plot.add_argument(
        "--input", required=True, help="Path to the CSV file to visualise."
    )
    plot.add_argument(
        "--columns",
        nargs="*",
        help="Specific column names to plot (defaults to numeric columns).",
    )
    plot.add_argument(
        "--date-column", help="Name of a column to use as the datetime index."
    )
    plot.add_argument("--title", help="Custom plot title.")
    plot.add_argument(
        "--ylabel", default="Value", help="Y axis label (default: Value)."
    )
    plot.add_argument("--output", help="Optional file path for saving the plot.")
    plot.add_argument(
        "--show", action="store_true", help="Display the plot interactively."
    )

    # portfolio (persistent records + analytics)
    portfolio = subparsers.add_parser(
        "portfolio",
        help="Persist, inspect, and cost a portfolio snapshot.",
    )
    portfolio_sub = portfolio.add_subparsers(dest="portfolio_action", required=True)

    portfolio_import = portfolio_sub.add_parser(
        "import", help="Import a holdings CSV and optional instrument metadata."
    )
    portfolio_import.add_argument(
        "--portfolio", required=True, help="Name for the saved portfolio."
    )
    portfolio_import.add_argument(
        "--holdings",
        type=Path,
        required=True,
        help="Holdings CSV with ticker and current_value/value columns.",
    )
    portfolio_import.add_argument(
        "--instruments",
        type=Path,
        help=(
            "Instrument metadata JSON (portfolio_config.json format or a full "
            "instruments/constituents document). Defaults to portfolio_config.json."
        ),
    )
    portfolio_import.add_argument(
        "--as-of",
        type=date.fromisoformat,
        dest="as_of",
        help="ISO-8601 snapshot date (defaults to today).",
    )

    portfolio_show = portfolio_sub.add_parser(
        "show", help="Show exposures, coverage, and fund costs."
    )
    portfolio_show.add_argument("--portfolio", required=True)
    portfolio_show.add_argument(
        "--taxonomy",
        choices=("region", "asset_class", "currency"),
        help="Limit the exposure table to a single taxonomy.",
    )

    portfolio_costs = portfolio_sub.add_parser(
        "costs", help="Show fund costs and optional trade-cost estimates."
    )
    portfolio_costs.add_argument("--portfolio", required=True)
    portfolio_costs.add_argument(
        "--orders",
        type=Path,
        help="CSV of proposed orders (ticker, notional) for a cost estimate.",
    )
    portfolio_costs.add_argument(
        "--commission", type=float, default=0.0, help="Commission per order (CAD)."
    )
    portfolio_costs.add_argument(
        "--fx-fee-bps", type=float, default=0.0, help="FX conversion fee (bps)."
    )
    portfolio_costs.add_argument(
        "--spread-bps", type=float, default=0.0, help="Full bid-ask spread (bps)."
    )
    portfolio_costs.add_argument(
        "--slippage-bps", type=float, default=0.0, help="One-way slippage (bps)."
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point used by ``python -m pysharpe.cli`` and console scripts."""

    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "optimise":
            return _handle_optimise(args)
        if args.command == "allocate":
            return _handle_allocate(args)
        if args.command == "rebalance":
            return _handle_rebalance(args)
        if args.command == "portfolio":
            return _handle_portfolio(args)
        if args.command == "simulate-dca":
            return _handle_simulate_dca(args)
        if args.command == "plot":
            return _handle_plot(args)

        parser.print_help()
        return 1
    except PySharpeError as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
