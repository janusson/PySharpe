# PySharpe Architecture & Development Guide

## Quick-Start Commands

```bash
# Install (recommended: uv — syncs project + the `dev` optional-dependency
# extra, which is where pytest/ruff live; plain `uv sync` omits it)
uv sync --locked --all-extras

# Run all tests
uv run pytest

# Run a single test file or test
uv run pytest tests/test_metrics.py
uv run pytest tests/test_metrics.py::test_sharpe_ratio

# Lint & format (ruff is authoritative)
uv run ruff check .
uv run ruff format .

# Run the Streamlit dashboard
uv run streamlit run app.py

# CLI entry point
uv run pysharpe --help
```

## Makefile Targets

All developer workflows are available via `make` (see `make help`):

| Target | Action |
| ------ | ------ |
| `install` | `uv sync --locked --all-extras` (project + every optional-dependency extra) |
| `lint` | ruff check + ruff format --check |
| `lint-fix` | ruff check --fix |
| `format` | ruff format (in place) |
| `typecheck` | pyright --warnings (whole repository; warnings are fatal) |
| `test` | pytest with coverage (fails below 75%) |
| `check` | Full pre-commit gate: lint + typecheck + test |
| `build_docs` | mkdocs build --strict (warnings are fatal) |
| `docs-serve` | mkdocs serve (live reload) |
| `build` | uv build (sdist + wheel) |
| `repomix` | Pack the codebase for AI analysis into `repomix-output.xml` |
| `all` | Full pipeline: format in place → lint → typecheck → test → build → build_docs → repomix |
| `clean` | Remove build artifacts, caches, coverage, `site/` |

Docs are built with **MkDocs Material + mkdocstrings** (`mkdocs.yml`). The
API reference (`docs/api.md`) is generated from module docstrings. Google-style
docstrings must use the griffe-compatible `name (type): description` form for
typed Returns sections — dotted types without a name are not parsed (see
`docs/GOTCHAS.md`).

CI (`.github/workflows/ci.yml`) enforces all three gates (`make lint`,
`make typecheck`, `make test`) plus a strict docs build, an installed-wheel smoke
test, and a gitleaks secret scan on every pull request.

## Architecture Overview

PySharpe follows a layered pipeline from data ingestion through computation to
execution and presentation.

```
Config Layer   →  config.py (LRU-cached singleton), portfolio_config.example.json (opt-in, never auto-loaded), proxy_map.json
Data Pipeline  →  YFinance → DuckDB cache → FX (CAD, no .bfill()) → CSV collation → DuckDB linkage
Computation    →  metrics.py (stateless) + optimization/ (pypfopt + PyMC) + analysis/ (backtests, tactical research, GARCH, VAR)
Execution      →  allocator.py (60/40 VA) + rebalance.py + tax_tracker.py + cash_flow_rebalance.py
Presentation   →  cli.py (5 subcommands) + app.py (Streamlit, 4 tabs: Metrics & Comparison, Efficient Frontier, DCA, Raw Data & Logs) + visualization/
```

See `docs/flowchart.md` for the full mermaid diagram with data-flow connections.

## Package Layout

```
src/pysharpe/
├── __init__.py              # Lazy __getattr__ public API
├── config.py                # PySharpeSettings, get_settings()
├── metrics.py               # Sharpe, Sortino, CAGR, max drawdown, etc.
├── portfolio_optimization.py # Top-level: collate → optimize → export
├── workflows.py             # download_portfolios(), optimise_portfolios()
├── cli.py                   # 5 subcommands: optimise, rebalance, allocate, simulate-dca, plot
├── data/
│   ├── fetcher.py           # YFinancePriceFetcher + DuckDBCachedPriceFetcher
│   ├── collation.py         # CSV collation into unified DataFrames
│   ├── linkage.py           # DuckDB cross-dataset joins + proxy stitching
│   ├── portfolio.py         # PortfolioDefinition, PortfolioRepository
│   └── workflows.py         # PortfolioDownloadWorkflow
├── optimization/
│   ├── sharpe_optimizer.py  # PyPortfolioOpt EfficientFrontier wrapper
│   ├── bayesian.py          # PyMC posterior return/covariance estimation
│   ├── black_litterman.py   # Black-Litterman model with investor views
│   ├── expected_returns.py  # EMA, mean, shrinkage, constant-return
│   ├── tax_location.py      # 2-D Asset Location Matrix (TFSA/FHSA/RRSP/NON_REG)
│   ├── models.py            # PortfolioWeights, OptimisationResult
│   └── weights.py           # Weight normalization utilities
├── execution/
│   ├── allocator.py         # score_opportunities(), allocate_contribution()
│   ├── rebalance.py         # build_rebalance_plan(), format_rebalance_plan()
│   ├── cash_flow_rebalance.py # Multi-account contribution routing
│   ├── tax_tracker.py       # ACB tracking (CRA weighted-average method)
│   └── brokerage.py         # Whole-share rounding, commissions, slippage
├── analysis/
│   ├── backtest_engine.py   # Calendar + drift-band rebalancing backtests
│   ├── time_series.py       # ADF, GARCH, VAR
│   ├── benchmarks.py        # Canadian ETF baselines (VEQT, XEQT, etc.)
│   ├── comparison.py        # Head-to-head fund comparison
│   ├── tactical_momentum.py # Provenance-checked momentum, trend, and breakout research
│   ├── tactical_walk_forward.py # Fixed-configuration OOS evaluation
│   ├── portfolio_overlap.py # Explicit-constituent portfolio overlap analysis
│   ├── thesis.py            # Falsifiable thesis vs benchmark evaluation
│   ├── scoring.py           # Strategy scoring utilities
│   └── visualization.py     # Backtest result visualization
├── validation/
│   ├── friction.py          # Transaction cost stress-testing
│   ├── ledger.py            # PBO computation
│   ├── resampling.py        # Purged cross-validation
│   └── metrics.py           # Statistical validation metrics
├── guardrails/
│   └── tax_compliance.py    # CRA rule enforcement
├── visualization/
│   ├── frontier.py          # Efficient frontier plots
│   ├── dca.py               # DCA projection plots
│   ├── equity_curve.py      # Portfolio equity curves
│   └── correlation.py       # Correlation heatmaps
└── app/
    ├── analytics.py         # Streamlit analytics page
    ├── backtest.py          # Streamlit backtest page
    ├── charts.py            # Shared chart helpers
    ├── data.py              # Data inspection page
    ├── dca.py               # DCA projection page
    └── rebalance_ui.py      # Rebalance UI helpers
```

## Key Conventions

- **ruff** is the sole formatter and linter (88-char line length, double quotes).
- **Tests** use synthetic data only with fixed seeds — no network calls.
- **Covariance estimators** (`optimization/estimators.py`) guarantee strictly
  positive-definite output (`ensure_strictly_psd` eigen-clip, floor
  `max(λ_max·1e-12, 1e-15)`), handle missing returns by listwise deletion
  (never backfilled), and raise `DataValidationError` for structural
  failures (not `ValueError` — `TypeError` only for non-DataFrame input).
- **Bayesian / Black-Litterman outputs** are hardened with the same
  eigen-clip before reaching any solver; `BayesianOptimizer.optimize_efficient_frontier`
  feeds `EfficientFrontier` the posterior (shrunk) covariance, never the raw
  sample covariance, and surfaces solver failures instead of falling back.
- **HRP** (`optimization/hrp.py`) floors cluster variances
  (`max(max_var·1e-12, 1e-15)`) in recursive bisection so zero-variance
  assets can never raise `ZeroDivisionError`; user-supplied covariance
  matrices are validated (finite, symmetric, PSD) via `DataValidationError`.
- **Validation resampling** (`validation/resampling.py`): `PurgedKFold`
  guarantees ≥ embargo observations between every adjacent test-fold pair
  (trailing remainders are excluded, never clamped).  Size the gaps from the
  asset's autocorrelation decay with `autocorrelation_decay_lag` or
  `PurgedKFold.from_returns`. Fold separation alone does not guarantee causal
  training, and gap estimation must not use future evaluation observations.
- **DSR** (`validation/metrics.py`): `compute_dsr(..., theta=1.0)` deflates
  the observed Sharpe by √θ (Lo 2002 autocorrelation variance-inflation
  factor) before deflation; `compute_validation_metrics` computes θ from the
  return series automatically.
- **Backtest transaction costs** (`analysis/backtest_engine.py`): cost =
  turnover × (slippage + spread/2) + orders × fee_per_trade, where
  `spread_pct` is the full bid-ask spread charged as a half-spread per side.
  `WalkForwardBacktester` forwards the same cost parameters to every
  sub-window; costs are computed only from execution-date prices and
  holdings (no future cost information).  Missing prices: all-NaN asset
  columns are dropped with a warning, then rows are listwise-deleted.
- **Tactical research** (`analysis/tactical_momentum.py`): monthly momentum,
  moving-average trend, and prior-high breakout rules share CAD/FX alignment,
  provenance checks, execution-date costs, benchmarks, and versioned JSON
  results. Fixed-configuration OOS folds are in
  `analysis/tactical_walk_forward.py`; no tuning is performed.
- **Portfolio overlap** (`analysis/portfolio_overlap.py`): calculations use
  caller-supplied portfolio weights and constituent fractions. Missing fund
  look-through and constituent residuals remain unknown; the pure function
  does not load or modify saved portfolio records.
- **Portfolio theses** (`analysis/thesis.py`): a `ThesisDefinition` states a
  dated hypothesis about a caller-supplied ETF basket against a named
  benchmark; `evaluate_thesis` aligns one price panel by listwise deletion
  (never filling), builds both legs through the same return/CAGR/volatility/
  drawdown/Sharpe/Sortino chain, and reports a statistical result
  (`positive`/`negative`/`inconclusive`) beside an evidence context
  (`prospective`/`retrospective`) from a Newey-West t statistic on the
  annualised active return. A retrospective positive result is labelled
  `retrospective_support`, never `supported`. Weights must each exceed zero and
  sum to 1.0; they are never renormalised. The module has no store and no CLI:
  persistence waits on the portfolio store (issue #79) and only dictionary/JSON
  contracts are provided.
- **PyMC test isolation**: tests that need the sampler use
  `pytest.MonkeyPatch` on `pm.sample` / `pytensor.function` — never a real
  MCMC run — so CI passes even when FAST_COMPILE is broken.
- **`get_settings()`** is LRU-cached; call `get_settings.cache_clear()` in tests
  that vary env vars.
- **`portfolio_config.json` is never auto-loaded.** Pass `--config PATH` to
  `optimise`, `rebalance`, or `allocate`, or use `load_execution_config(path)` /
  `build_settings(portfolio_config_path=path)` in library code. Start from
  `portfolio_config.example.json`; when constraints are enabled, supply MER/geo
  mappings for every ticker in the target portfolio.
- **`proxy_map.json`** maps tickers to proxy tickers with optional FX and weight
  adjustments.

## Public API Registration

The package uses lazy `__getattr__` in `src/pysharpe/__init__.py`. Heavyweight
submodules (PyMC, statsmodels, etc.) are imported on first access only.

**When adding a new public symbol, register it in three places:**

1. **`_EXPORT_MAP` dict** — Maps attribute name to `(module_path, symbol_name)`.
2. **`TYPE_CHECKING` block** — Static import so type-checkers can resolve it.
3. **`__all__` list** — So `from pysharpe import *` works correctly.

Missing any of these three means the symbol is inaccessible at runtime or
invisible to tooling.

## Asset Universe

PySharpe is tuned for **broad-market, CAD-denominated index ETFs**. Example
tickers: VFV.TO, VCN.TO, QQC.TO, VDY.TO, VIU.TO, VEE.TO, VMO.TO, VVL.TO.

Prohibited: single-stock models, sentiment analysis, options-pricing logic,
predictive ML, day-trading algorithms, gamified UI.

## Investment Philosophy

- **Primary objective:** Deterministic Value Averaging (VA), not Markowitz MPT.
- **Opportunity score:** 60% path drift + 40% valuation/mean-reversion (by default).
- **Canadian multi-account scope:** Supports `TFSA`, `FHSA`, `RRSP`, `LIRA`, `RRIF`, and `NON_REG` with CRA ACB & superficial-loss guardrails; automated tax-loss harvesting (TLH) remains prohibited.
- **Foreign withholding tax:** Modeled as strict yield reduction on US dividends.
- **MER values:** Always decimal fractions (< 0.10), never percentage points.

## Test Targeting

See `docs/TEST_MAP.md` for the complete test-to-module mapping table to run
only the relevant test subset instead of the full suite.
