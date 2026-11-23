# Architecture and system map

Snapshot: current working tree at 2026-11-10, including uncommitted and untracked files; see [AGENT_HANDOFF.md](AGENT_HANDOFF.md). This is a static orientation, not a runtime or correctness certification. `docs/flowchart.md` provides another visualization, but source is authoritative for actual behavior.

## Purpose and surfaces

PySharpe is a Python quantitative portfolio analytics tool oriented toward Canadian ETF investors: import historical prices, analyze risk and allocations, compare or optimize portfolios, and construct contribution/rebalance plans. It exposes a library, a command-line interface and a Streamlit UI. Research/optimization is distinct from the governing value-averaging allocation policy.

| Entry point | Control and outputs |
| --- | --- |
| `pysharpe` → `src/pysharpe/cli.py:main` | `optimise`, `allocate`, `rebalance`, `simulate-dca`, `plot`; dispatch to workflows or calculators. |
| `app.py` | Streamlit dashboard: metrics/comparison, efficient frontier, DCA, raw data/logs. Some imported helpers are not necessarily reachable as UI tabs. |
| `demo.py` | Separate synthetic offline Streamlit example in this checkout; it and `src/pysharpe/app/offline_example.py` are untracked. |
| `src/pysharpe/__init__.py` | Lazy public exports; package import also initializes settings and directory constants. |
| `scripts/`, `data_collector.py`, `portfolio_optimization.py` | Additional scripts/module entry points; not all are registered console commands. |

## Principal flows

```text
portfolio CSVs → PortfolioRepository → download workflow → CollationService
  → YFinancePriceFetcher [DuckDB cache for this concrete fetcher only]
  → proxy linkage / per-ticker histories → collated prices + metadata
  → optimise_from_prices → FX conversion → returns + covariance
  → EfficientFrontier.max_sharpe → weights / performance / optional plots

current-state CSV + optional explicit config → score_opportunities
  → allocate_contribution → contribution plan
holdings + saved target artifacts + explicit execution config
  → build_rebalance_plan → formatted plan

CSV upload or live market data → dashboard session state → metrics / analysis / charts
prices + strategy + costs → backtest / validation → research outputs
```

These are alternative entry paths, not a mandatory universal pipeline. `--skip-download` still requires appropriate existing collated prices. The optimization workflow uses `shrinkage` as its current default return model, and a maximum-Sharpe solver; this does not replace the separate VA allocator. `optimise_from_prices` is described as in-memory but invokes FX conversion, which can consult live yfinance metadata or prices. Unknown currency metadata can fall back to base currency: a successful result does not prove correct conversion.

## Components and dependencies

| Component | Key files | Responsibilities / integration |
| --- | --- | --- |
| Configuration | `config.py`, `portfolio_config.example.json`, `proxy_map.json` | Cached settings, paths and proxy mappings; portfolio config is explicitly supplied. Tests varying environment must clear `get_settings` cache. |
| Ingestion | `data/portfolio.py`, `data/workflows.py`, `data/collation.py`, `data/fetcher.py`, `data/linkage.py` | Portfolio definitions, yfinance downloads, DuckDB write-through cache, proxy stitching and CSV collation. Cache freshness is not historical vintage proof. |
| Computation | `metrics.py`, `optimization/`, `portfolio_optimization.py`, `workflows.py` | Metrics, return/covariance estimators, PyPortfolioOpt/CVXPY, PyMC Bayesian and Black-Litterman research, result models. |
| Execution | `execution/allocator.py`, `execution/rebalance.py`, `execution/brokerage.py`, `execution/tax_tracker.py` | VA scoring and contributions, plan construction, rounding/costs, tax helpers. Plans should not be assumed to submit brokerage orders. |
| Research | `analysis/`, `validation/`, `guardrails/` | Backtests, tactical studies, GARCH/VAR, benchmarks, statistical validation and existing tax guardrails. Temporal and scope qualifications apply. |
| Presentation | `cli.py`, root `app.py`, `app/`, `visualization/` | CLI, Streamlit state and charts. |

Base dependencies in `pyproject.toml` include NumPy, pandas, SciPy, yfinance, DuckDB, PyPortfolioOpt, CVXPY, scikit-learn, PyMC, statsmodels, arch, Matplotlib, seaborn and Streamlit. Optional extras add UI and developer tooling; `uv.lock` is the resolved lockfile. Base installation is not visualization-free despite a README claim.

## State, time, and side effects

`get_settings()` is LRU-cached. Collation caches must include file mtime in their keys; DuckDB caching must not wrap custom/test fetchers indiscriminately. Price/FX alignment must never backfill from future observations; chronological forward-fill alone does not define a staleness or execution policy. Current historical data can be revised and data dates may not reflect actual information availability. Proxy absolute history can depend on a later handover scale. Audit the complete data path before interpreting a backtest as a causal decision process.

## Build and deployment

`pyproject.toml` uses setuptools, discovers packages under `src`, and registers the CLI. `uv.lock` controls resolved versions. `Makefile` provides lint, typecheck, coverage tests, strict MkDocs build and wheel/sdist build; `.github/workflows/ci.yml` adds installed-wheel smoke and secret scanning. The root dashboard and demo are separate files; do not assume they are included in the wheel without inspecting the built artifact. No production hosting or deployment target was verified. `site/` and `dist/` are local generated artifacts, not authoritative source.
