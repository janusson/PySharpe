# Test-to-Module Map

Which test files cover which source modules. Run the right subset of tests for
your change instead of the full suite every time.

---

## `test_tax_location.py`
- `pysharpe.optimization.tax_location`
- `pysharpe.execution.rebalance` (tax-engine integration: `build_rebalance_plan` with `TaxProfile`/`AssetTaxCharacteristics`)

## `test_tax_tracker.py`
- `pysharpe.execution.tax_tracker`

## `test_2d_allocation.py`
- `pysharpe.config`
- `pysharpe.execution.allocator` (scoring, spillover loop, minimum-allocation
  policy, contribution-room caps and total-contribution conservation)
- `pysharpe.optimization.sharpe_optimizer`
- `pysharpe.optimization.tax_location`

## `test_allocation_invariants.py`
- `pysharpe.execution.allocator` (room-cap conservation, invalid/ambiguous room
  and account labels, minimum-order authority after spillover, deterministic
  row ordering, `unallocated_cash` reconciliation)
- `pysharpe.config` (`AllocationConfig` room normalisation)

## `test_brokerage.py`
- `pysharpe.execution.brokerage`
- `pysharpe.execution.rebalance`

## `test_execution_rebalance.py`
- `pysharpe.execution.rebalance` (artefact loaders, holdings parsing, account tax adjustment, single/multi-account plan building, configured account-room propagation, `unallocated_cash` reporting, rendering, `main()` exit codes)
- `pysharpe.execution.allocator` (via end-to-end contribution allocation)

## `test_execution_ledger.py`
- `pysharpe.execution.ledger` (account/transaction validation, USD-to-CAD FX conversion, Decimal rounding modes, chronological replay with atomic rollback, cash and book-cost conservation)
- `pysharpe.execution.cash_flow_rebalance` (snapshot reconciliation feeding rebalance invariants)
- Public lazy export registration (`pysharpe` top level)

## `test_rebalance_demo_example.py`
- `examples/rebalance_demo/` inputs pinned to the hand-derived buy plan in its README
- `pysharpe.execution.rebalance` single-account whole-share path and `cli.main(["rebalance", ...])` output

## `test_portfolio_repository.py`
- `pysharpe.data.portfolio` (ticker file parsing, repository refresh, by-name/by-path lookup)

## `test_metrics.py`
- `pysharpe.metrics`

## `test_optimization_base.py`
- `pysharpe.exceptions`
- `pysharpe.optimization.base`
- `pysharpe.optimization.bayesian`
- `pysharpe.optimization.sharpe_optimizer`

## `test_covariance_shrinkage.py`
- `pysharpe.optimization.estimators` (collinearity extremes: perfect / near-perfect correlation, rank-1 high-dim)
- `pysharpe.exceptions`

## `test_optimization_hrp.py`
- `pysharpe.optimization.hrp`
- `pysharpe.optimization.estimators` (shared `prepare_returns`)
- `pysharpe.exceptions`

## `test_optimization_bayesian.py`
- `pysharpe.optimization.bayesian`
- `pysharpe.optimization.estimators` (posterior eigen-clipping)
- PyPortfolioOpt `EfficientFrontier` integration (mocked trace, no MCMC)
- PyMC sampler isolated via `pytest.MonkeyPatch` — no C compilation needed

## `test_black_litterman.py`
- `pysharpe.optimization.black_litterman`
- `pysharpe.optimization.estimators` (strict-PSD hardening)
- `pysharpe.exceptions`

## `test_optimization_weights.py`
- `pysharpe.optimization.weights`
- `pysharpe.optimization` (result dataclasses: `PortfolioWeights`, `OptimisationResult`, `OptimisationPerformance`)

## `test_portfolio_optimization.py`
- `pysharpe.portfolio_optimization`
- `pysharpe.optimization.models`

## `test_fx_adjustment.py`
- `pysharpe.data.fetcher` (including unsorted FX prefix invariance)

## `test_data_fetcher_cache.py`
- `pysharpe.data.fetcher`

## `test_fetcher.py`
- `pysharpe.data.fetcher`

## `test_collation.py`
- `pysharpe.config`
- `pysharpe.data.collation`
- `pysharpe.data.fetcher`
- Proxy-map resolution (merged from the former `test_collation_proxy.py`)

## `test_data_linkage.py`
- `pysharpe.data.linkage`
- `pysharpe.data.fetcher`
- Stitched proxy-history coverage, including FX direction and unsorted FX prefix invariance (merged from the former `test_data_linkage_stitched.py`)

## `test_cli.py`
- `pysharpe.cli`
- `pysharpe.workflows`
- `pysharpe.optimization.models`
- Configured `account_room` and `unallocated_cash` rendering for `allocate` and
  `rebalance`

## `test_disclaimers.py`
- `pysharpe.disclaimers.EDUCATIONAL_USE_DISCLAIMER`
- README, CLI `--help` epilog, dashboard footer, and demo footer surfaces

## `test_error_ux.py`
- `pysharpe.exceptions` (`suggest_remedy`, `format_actionable_error`)
- `pysharpe.cli` (typed error handling without tracebacks, `--debug` flag, startup warning suppression)
- `app.py` (`render_app_error`, safe upload/download state error handling)

## `test_package_api.py`
- `pysharpe.__init__`

## `test_pytest_configure.py`
- `tests/conftest.py` collection-time Pyright gate and failure warning

## `test_security_hygiene.py`
- Git ignore rules for local credential files, MCP / agent configuration, Streamlit secrets, and generated Repomix output
- Keeps safe `.env` and MCP example templates available for tracking

## `test_skill_paths.py`
- `.agents/skills/*/SKILL.md` (every documented `tests/...` path must exist)

## `test_config.py`
- `pysharpe.config`
- `pysharpe.logging_utils`

## `test_analysis.py`
- `pysharpe.analysis.backtest`
- `pysharpe.analysis.benchmarks`
- `pysharpe.analysis.scoring`
- `pysharpe.analysis.visualization`

## `test_analysis_backtest_engine.py`
- `pysharpe.analysis.backtest_engine`
- `pysharpe.optimization.base`
- Missing-price (NaN) handling incl. fully-missing asset columns
- Calendar rebalance prefix invariance and first-observed-close boundary timing

## `test_tactical_momentum.py`
- `pysharpe.analysis.tactical_momentum` (momentum signals, portfolio simulation, CAD/FX handling, costs, benchmarks, JSON contract)
- `pysharpe.analysis.tactical_walk_forward` (chronological fixed-configuration OOS folds)
- `MarketDataProvenance` (basis, retrieval-age, completeness, and empty-series verification)
- `pysharpe.metrics` (risk metrics)
- `pysharpe.exceptions` (input and data-quality validation)

## `test_tactical_extensions.py`
- `pysharpe.analysis.tactical_momentum` (moving-average and breakout rules, cash exits, shared costs and benchmarks)
- `pysharpe.analysis.tactical_walk_forward` (fixed-configuration OOS folds for trend rules)
- `pysharpe.analysis.portfolio_overlap` (explicit look-through, residual unknown weight, and pairwise overlap)
- Public lazy API registration for new research symbols

## `test_analysis_time_series.py`
- `pysharpe.analysis.time_series`

## `test_analysis_transaction_costs.py`
- `pysharpe.analysis.backtest_engine` (spread/slippage/commission model, walk-forward costs, no-lookahead)

## `test_resampling.py`
- `pysharpe.validation.resampling` (PurgedKFold leakage guarantees, autocorrelation-decay gap sizing, regime bootstrapping)

## `test_validation_metrics.py`
- `pysharpe.validation.metrics` (DSR incl. Lo θ adjustment, effective trials)

## `test_categorization.py`
- `pysharpe.analysis.categorization`

## `test_analysis_comparison.py`
- `pysharpe.analysis.comparison`
- `pysharpe.metrics`

## `test_analysis_thesis.py`
- `pysharpe.analysis.thesis` (definition validation, weights each above zero
  summing to 1.0, listwise alignment across declared series only, explicit
  failure on a missing benchmark, hand-calculated metrics and Newey-West
  conventions, statistical result plus evidence context, retrospective labelling,
  prefix invariance, deterministic serialization)
- `pysharpe.analysis.tactical_momentum` (`MarketDataProvenance` as the thesis
  provenance record)
- `pysharpe.metrics` (return, CAGR, volatility, drawdown, Sharpe, Sortino, and
  tracking-error primitives consumed by the evaluator)
- Public lazy export registration (`pysharpe` top level)

## `test_cash_flow_rebalance.py`
- `pysharpe.execution.cash_flow_rebalance` (multi-account contribution routing, taxable-sale guardrails)

## `test_allocation_invariants.py`
- `pysharpe.execution.allocator` financial invariants (conservation, room caps, min order, determinism)

## `test_superficial_loss_reroute_integrity.py`
- `pysharpe.guardrails.tax_compliance` reroute cash conservation and account-label rejection

## `test_tax_compliance.py`
- `pysharpe.guardrails.tax_compliance` (ACB tracking, superficial-loss interlock, multi-account validation)

## `test_friction.py`
- `pysharpe.validation.friction` (stress-testing execution friction)

## `test_app_streamlit.py`
- `app`
- `pysharpe.optimization.models`
- Uploaded-CSV removal and re-upload lifecycle; stops before download fallback

## `test_app_helpers.py`
- `app` (including chronological dashboard fill prefix invariance)

## `test_app_analysis_cache.py`
- `app` (analysis cache invalidation when selected price data changes)

## `test_offline_example.py`
- `demo.py` and `pysharpe.app.offline_example` (offline first-run flow and synthetic price comparison)

## `test_backtest_page.py`
- `pysharpe.analysis.backtest_engine`
- `pysharpe.metrics`

## `test_visualization_frontier.py`
- `pysharpe.optimization.models`
- `pysharpe.visualization.dca`
- `pysharpe.visualization.frontier`

## `test_workflows.py`
- `pysharpe.workflows`
- `pysharpe.optimization.models`

## `test_visualization_charts.py`
- `pysharpe.visualization.equity_curve` (`plot_equity_curves`, common-inception `plot_comparative_returns`, `plot_holdings_history`, per-ticker failure handling)
- `pysharpe.visualization.correlation` (`plot_correlation_heatmap`)
- Headless `Agg` rendering on synthetic prices; no network calls

## `test_data_collector.py`
- `pysharpe.data_collector`

## `test_ledger.py`
- `pysharpe.validation.ledger`

## `test_sample_size.py`
- `pysharpe.validation.sample_size`

## `test_analysis_xray.py`
- `pysharpe.analysis.xray` (identical exposure, concentration, currency
  exposure, withholding and income drag in bps, explicit account typing,
  unassessed assets, deterministic rendering)
- `pysharpe.data.interop` (`HoldingsSnapshot` input)
- `pysharpe.optimization.tax_location` (drag engine consumed read-only)

## `test_interop.py`
- `pysharpe.data.interop` (snapshot import, FX coverage, duplicate and
  non-positive-row rejection, unknown cost basis, allocator/rebalance adapters)
- `pysharpe.execution.cash_flow_rebalance` (`current_balances` contract)

## `test_reference_example.py`
- `examples/canadian_portfolio_reference.py` (end-to-end account, CAD/USD cash,
  book-cost, and pooled tax-ACB reference example)
- `pysharpe.guardrails.tax_compliance.ACBTracker` as consumed by the example

## `test_test_map_coverage.py`
- `docs/TEST_MAP.md` (every `tests/test_*.py` module is mapped, and every mapped
  module exists)

## `test_canadian_etf_research_example.py`
- `examples/canadian_etf_research.py`
- `pysharpe.metrics`
- `pysharpe.analysis.backtest_engine`
- `pysharpe.execution.allocator`

## Installed-wheel smoke check
- `scripts/smoke_wheel.py` runs in CI from outside the checkout using a fresh
  wheel-only virtual environment. It imports all public package modules, resolves
  `_EXPORT_MAP`, exercises `pysharpe --help`, and allocates a synthetic portfolio
  offline. It is not a substitute for `tests/test_package_api.py` or
  `tests/test_cli.py`, which run against the checkout.

---

## Quick Reference — Run These For Your Change

| Changing this module | Run |
|---------------------|-----|
| `__init__.py` | `pytest tests/test_package_api.py` |
| `analysis/backtest.py`, `analysis/benchmarks.py`, `analysis/scoring.py`, `analysis/visualization.py` | `pytest tests/test_analysis.py` |
| `analysis/backtest_engine.py` | `pytest tests/test_analysis_backtest_engine.py tests/test_analysis_transaction_costs.py` |
| `analysis/categorization.py` | `pytest tests/test_categorization.py` |
| `analysis/comparison.py` | `pytest tests/test_analysis_comparison.py` |
| `analysis/thesis.py` | `pytest tests/test_analysis_thesis.py tests/test_package_api.py` |
| `analysis/xray.py` | `pytest tests/test_analysis_xray.py` |
| `analysis/time_series.py` | `pytest tests/test_analysis_time_series.py` |
| `analysis/tactical_momentum.py` | `pytest tests/test_tactical_momentum.py` |
| `analysis/tactical_walk_forward.py` | `pytest tests/test_tactical_momentum.py` |
| `analysis/tactical_momentum.py` trend rules | `pytest tests/test_tactical_extensions.py tests/test_tactical_momentum.py` |
| `analysis/portfolio_overlap.py` | `pytest tests/test_tactical_extensions.py` |
| `app.py`, `app/*.py`, `demo.py` | `pytest tests/test_app_streamlit.py tests/test_app_helpers.py tests/test_app_analysis_cache.py tests/test_offline_example.py tests/test_error_ux.py` |
| `cli.py` | `pytest tests/test_cli.py tests/test_error_ux.py` |
| `config.py` | `pytest tests/test_config.py tests/test_2d_allocation.py` |
| `data/collation.py` | `pytest tests/test_collation.py` |
| `data/fetcher.py` | `pytest tests/test_fetcher.py tests/test_fx_adjustment.py tests/test_data_fetcher_cache.py tests/test_collation.py` |
| `data/interop.py` | `pytest tests/test_interop.py` |
| `data/linkage.py` | `pytest tests/test_data_linkage.py` |
| `data/portfolio.py` | `pytest tests/test_portfolio_repository.py` |
| `data_collector.py` | `pytest tests/test_data_collector.py` |
| `examples/canadian_etf_research.py` | `pytest tests/test_canadian_etf_research_example.py` |
| `exceptions.py` | `pytest tests/test_error_ux.py tests/test_optimization_base.py tests/test_covariance_shrinkage.py tests/test_black_litterman.py tests/test_optimization_hrp.py` |
| `execution/allocator.py` | `pytest tests/test_2d_allocation.py tests/test_allocation_invariants.py tests/test_rebalance_demo_example.py` |
| `execution/brokerage.py` | `pytest tests/test_brokerage.py` |
| `execution/cash_flow_rebalance.py` | `pytest tests/test_cash_flow_rebalance.py` |
| `execution/ledger.py` | `pytest tests/test_execution_ledger.py` |
| `execution/rebalance.py` | `pytest tests/test_execution_rebalance.py tests/test_cli.py tests/test_brokerage.py tests/test_tax_location.py tests/test_rebalance_demo_example.py` |
| `examples/rebalance_demo/*` | `pytest tests/test_rebalance_demo_example.py` and `python examples/rebalance_demo/check_example.py` |
| `execution/tax_tracker.py` | `pytest tests/test_tax_tracker.py` |
| `examples/canadian_portfolio_reference.py` | `pytest tests/test_reference_example.py` |
| `guardrails/tax_compliance.py` | `pytest tests/test_tax_compliance.py` |
| `logging_utils.py` | `pytest tests/test_config.py` |
| `metrics.py` | `pytest tests/test_metrics.py tests/test_analysis_comparison.py` |
| `optimization/base.py` | `pytest tests/test_optimization_base.py tests/test_analysis_backtest_engine.py` |
| `optimization/bayesian.py` | `pytest tests/test_optimization_bayesian.py tests/test_optimization_base.py` |
| `optimization/black_litterman.py` | `pytest tests/test_black_litterman.py` |
| `optimization/estimators.py` | `pytest tests/test_covariance_shrinkage.py tests/test_optimization_hrp.py tests/test_optimization_bayesian.py tests/test_black_litterman.py` |
| `optimization/expected_returns.py` | `pytest tests/test_optimization_base.py` |
| `optimization/hrp.py` | `pytest tests/test_optimization_hrp.py` |
| `optimization/models.py` | `pytest tests/test_portfolio_optimization.py tests/test_workflows.py tests/test_cli.py tests/test_visualization_frontier.py tests/test_app_streamlit.py` |
| `optimization/sharpe_optimizer.py` | `pytest tests/test_optimization_base.py tests/test_portfolio_optimization.py` |
| `optimization/tax_location.py` | `pytest tests/test_tax_location.py tests/test_tax_tracker.py tests/test_2d_allocation.py` |
| `optimization/weights.py` | `pytest tests/test_optimization_weights.py` |
| `portfolio_optimization.py` | `pytest tests/test_portfolio_optimization.py` |
| `validation/friction.py` | `pytest tests/test_friction.py` |
| `validation/ledger.py` | `pytest tests/test_ledger.py` |
| `validation/metrics.py` | `pytest tests/test_validation_metrics.py` |
| `validation/resampling.py` | `pytest tests/test_resampling.py` |
| `validation/sample_size.py` | `pytest tests/test_sample_size.py` |
| `workflows.py` | `pytest tests/test_workflows.py` |
| `docs/TEST_MAP.md` | `pytest tests/test_test_map_coverage.py` |
| `.agents/skills/*/SKILL.md` | `pytest tests/test_skill_paths.py` |
