# Gotchas

### 2026 — Eager heavy dependencies in `optimization/__init__.py` and untyped error traces in CLI/dashboard

- **Symptom**: `pysharpe --help` or lightweight CLI commands suffered noticeable startup
  latency and leaked third-party migration/convergence warnings (`arviz.MigrationWarning`,
  statsmodels). On bad inputs, missing files, or validation failures, CLI and dashboard
  exposed raw Python tracebacks and Streamlit exception dumps instead of actionable
  remediation instructions.
- **Root cause**:
  1. `src/pysharpe/config.py` imports `tax_location` from `pysharpe.optimization`.
     `optimization/__init__.py` eagerly imported `BayesianOptimizer`, triggering imports of
     PyMC, ArviZ, and PyTensor C-compilation on every single `import pysharpe` or CLI command.
  2. CLI commands and Streamlit dashboard lacked centralized actionable error formatting
     and allowed uncaught domain exceptions and OS/value errors to dump raw tracebacks.
- **Fix**:
  1. Converted `BayesianOptimizer` to a lazy export via `__getattr__` in
     `pysharpe/optimization/__init__.py` and `pysharpe/cli.py`.
  2. Added early warning suppression filters for `arviz.*` and `statsmodels.*` in
     `pysharpe/__init__.py`, `pysharpe/cli.py`, and `app.py`.
  3. Added `suggest_remedy(exc)` and `format_actionable_error(exc, prefix=...)` in
     `pysharpe/exceptions.py` to map domain errors (`DataIngestionError`,
     `DataValidationError`, `ExecutionConfigError`, `PySharpeError`) and standard errors
     (`FileNotFoundError`, `OSError`, `ValueError`, `KeyError`, `TypeError`) into clear,
     human-readable suggestions (`Error: ...\nSuggested action: ...`).
  4. Wrapped CLI command execution in `main()` to print formatted actionable errors and
     return exit code 1 (with `--debug` flag to opt into tracebacks).
  5. Implemented `render_app_error()` in `app.py` using `st.error()` without raw exception dumps.
- **Regression tests**: `tests/test_error_ux.py`, `tests/test_cli.py`, `tests/test_app_streamlit.py`.

---
### 2026 — Convergence qualification of #148/#149/#150/#152

- Allocator: an unrecognised `target_account` or an unknown/negative/non-finite/
  duplicate `available_contribution_room` entry used to be treated as
  *unlimited NON_REG room* (or silently dropped).  Both now raise
  `DataValidationError` via the single `_normalize_account` classifier.
- Allocator: a room-split that leaves a registered or overflow fragment below
  `min_allocation_dollars` sends the whole amount to NON_REG (room untouched).
  A contribution below the minimum order is reported in
  `result.attrs["unallocated_cash"]`; `sum(recommended) + unallocated ==
  contribution`.  Ties in `opportunity_score` break on (ticker, account), not
  input order.
- Guardrail: the same frozen `TransactionRecord` object listed twice in a
  slate had only its first position blocked (cash duplicated); unknown
  account labels on a SELL skipped screening; unroutable blocked cash vanished.
  All positions are now blocked, unknown labels raise on
  `record_transaction(s)` / `validate_trade_slate`, and unrouted cash is
  exposed as `SuperficialLossGuardrail.last_unrouted_cash`.
- Scope: this is conservative transaction planning, not CRA adjudication
  (no ACB-based denial amounts, no affiliated-person or partial-loss rules).
- Tests: `tests/test_allocation_invariants.py`,
  `tests/test_superficial_loss_reroute_integrity.py`.
### 2026 — Contribution room is enforced in two places, on purpose

- `allocate_contribution` caps room per *row* (`target_account`) and spills the
  overflow to a synthetic `NON_REG` row. `build_rebalance_plan` allocates one
  account at a time and has no valid destination for overflow, so it caps that
  account's deployable cash at the room remaining for its tax classification
  and reports the residual. Accounts sharing one classification (two `TFSA`
  accounts) draw from a single budget in sorted account order.
- `account_room` must be read through `normalize_contribution_room` in both
  `rebalance._load_allocation_inputs` and the CLI `allocate` handler. Do not use
  `build_settings(...).account_room` for the cap: it warns and skips invalid
  entries, which would turn a typo into unlimited room. Parsing separately in
  either path lets the two workflows drift.
- Any terminal output for allocations must print the unallocated amount. A
  sink that shows buys without it conceals cash that was not deployed.
- Regression tests: `tests/test_cli.py`
  (`test_allocate_subcommand_honours_config_account_room`,
  `test_rebalance_subcommand_honours_config_account_room`) and
  `tests/test_execution_rebalance.py`
  (`test_build_rebalance_plan_caps_registered_accounts_at_config_room`,
  `test_configured_room_propagation_randomised`).

### 2026 — Minimum-allocation renormalisation refunded capped contribution room

- Symptom: `allocate_contribution` recommended more than a registered
  account's declared `available_contribution_room` (a $100 TFSA room received
  $2,012), and in another shape deployed $1,100 of a $1,000 contribution.
- Root cause: the account-aware branch (`_allocate_with_dynamic_reroute`)
  capped each wrapper first, then `_apply_min_allocation` re-normalised
  **`raw_allocation`** across every row at or above `min_allocation_dollars`
  and overwrote `recommended_allocation`.  That pass discarded the room caps
  *and* re-funded NON_REG spillover rows that had already been counted once,
  so the total could exceed the contribution.  Location and extent of the
  room caps must come from one funding vector, not from a post-hoc pass.
- Fix: `_deployable_needs()` applies the minimum-allocation policy to the raw
  need **before** any cap (rows below the threshold are unfunded and the rest
  re-normalised to the contribution), and both branches consume that single
  vector; the loop reads each row's budget from it rather than from the
  reporting column `raw_allocation`.
- Guard: any post-processing that rescales `recommended_allocation` must
  prove `sum(recommended) <= contribution_dollars` and
  `sum(recommended | account) <= room[account]`.  Never re-derive a capped
  allocation from the uncapped need vector.
- Regression tests: `tests/test_2d_allocation.py`
  (`TestAllocatorRoomCompliance::test_recommended_allocation_never_exceeds_account_room`,
  `::test_minimum_allocation_never_overspends_contribution`), plus the
  positional row-detection repair in `TestAllocatorOverflow` (see below).
- Related local artefact: `allocate_contribution` sorts its output, so an
  appended spillover row cannot be identified by `index >= len(original)`.
  `_overflow_rows()` in the test module detects them by the duplicated
  `(ticker, target_account)` pair instead; the positional check silently
  inspected the wrong rows (and made one test vacuous) once the sort order was
  corrected.
### 2026 — Superficial-loss guardrail skipped RRIF and taxable-label aliases

- Symptom: a Non-Registered sale at a loss followed by an identical-property
  purchase inside an **RRIF** produced no violation, even though a registered
  purchase denies the loss exactly like an RRSP purchase. A loss sale labelled
  `Taxable` or `Unregistered` was skipped the same way.
- Root cause: `TransactionRecord.is_tax_sheltered` / `is_non_reg` carried their
  own hand-written label sets. They had drifted from `AccountType` (RRIF, a
  first-class enum member since the income-tax work, was missing) and from the
  taxable aliases other modules accept (`_normalize_account`, `xray`,
  `cash_flow_rebalance._is_taxable`). An unclassified label is silently neither
  taxable nor sheltered, so the guardrail stops checking that account instead
  of failing loudly.
- Fix: `tax_location._classify_account` is the single classifier (aliases in
  `_ACCOUNT_LABEL_ALIASES`, non-raising, `None` for unknown); `_normalize_account`
  wraps it and raises. `config`, `analysis.xray`, `execution.rebalance`,
  `execution.cash_flow_rebalance`, and the guardrail all resolve through it.
- Guard: `tests/test_tax_location.py::TestAccountLabelAgreement` asserts the
  callers agree on every canonical label and taxable alias, and
  `tests/test_tax_compliance.py::TestTransactionRecord::test_account_classification_covers_every_account_type`
  asserts every `AccountType` member classifies as exactly one wrapper class, so
  adding an enum member fails the suite until it is classified deliberately.
  Any new module that classifies raw account labels must call
  `_classify_account` rather than defining another alias table.
- Regression tests: `test_superficial_loss_rrif_buy_after_loss_sale`,
  `test_taxable_alias_sell_is_checked_for_superficial_loss`,
  `test_every_registered_account_type_is_tax_sheltered`,
  `test_taxable_account_labels_are_non_registered`.

### 2026 — Carried walk-forward transitions must solve self-financing post-fee turnover

- Symptom: `HistoricalBacktester(..., initial_shares=...)` broke dollar
  conservation (`final_equity + paid_costs != pre_trade_value`) whenever fees
  forced additional sales or flipped an unchanged asset across the `$1e-4`
  order threshold.
- Root cause: computing transition turnover against `pre_trade_value * target`
  ignores that fees shrink ending equity and therefore change every target
  dollar position (and potentially the number of orders above `$1e-4`).
- Fix: `HistoricalBacktester._carried_starting_capital` enumerates the exact
  piecewise-linear intervals over sign changes and `$1e-4` thresholds, checks
  feasibility (`equity + fees == pre_trade_value`), and raises `RuntimeError` if
  fixed fees render an exact-target transition infeasible.
- Regression tests: `tests/test_analysis_transaction_costs.py`
  (`test_carried_transition_*`) and `tests/test_analysis_backtest_engine.py`
  (`test_walk_forward_charges_only_actual_transition_trades`).

### 2026 — Circular import between `execution.ledger` and `guardrails.tax_compliance`

- Symptom: importing `pysharpe.guardrails.tax_compliance` in a fresh Python
  process raised `ImportError: cannot import name 'ACBTracker' from partially
  initialized module 'pysharpe.guardrails.tax_compliance'`.
- Root cause: `guardrails.tax_compliance` imports `ACBPosition` from
  `execution.tax_tracker`, which evaluates `execution/__init__.py` ->
  `execution.ledger` -> back to `guardrails.tax_compliance.ACBTracker`.
- Fix: `execution.ledger` imports `guardrails.tax_compliance.ACBTracker` only
  under `TYPE_CHECKING` and inside `_new_non_reg_acb_tracker()`.
- Regression test: `tests/test_tax_compliance.py::test_importing_guardrails_before_execution_does_not_cycle`.

### 2026 — `PySharpeError` escaped the rebalance script entry point

- Symptom: running `uv run scripts/rebalance.py --portfolio nope` printed a raw
  traceback instead of a one-line `Error: ...` message with exit code 1.
- Root cause: `execution/rebalance.py::main()` caught only
  `(FileNotFoundError, OSError, ValueError)`, but every PySharpe domain error
  (`DataValidationError`, `ExecutionConfigError`, `DataIngestionError`)
  subclasses `PySharpeError(Exception)` — **not** `ValueError`.  `cli.py` already
  caught `PySharpeError`; the script path did not.
- Fix: add `PySharpeError` to both `except` tuples in `main()`.
- Guardrail: any new CLI/script entry point must catch `PySharpeError`
  alongside `OSError`/`ValueError`;
  `grep -rn "except (" scripts src/pysharpe/cli.py` should show no
  `ValueError`-only handler around pipeline calls.
- Regression tests: `tests/test_execution_rebalance.py`
  (`test_main_returns_error_when_artifacts_are_missing`,
  `test_main_returns_error_for_domain_validation_failure`).

### 2026 — Blank account labels divided the multi-account cash split by zero

- Symptom: `ZeroDivisionError: division by zero` from `build_rebalance_plan`
  when the holdings CSV carried an `account` column whose values were blank
  (for example trailing-comma rows).
- Root cause: `pandas.Series.unique()` on `["", "", ""]` yields one entry (the
  empty string), so the label set looked non-empty and the empty label was
  treated as a real account before the split arithmetic ran.  Blank labels are
  not accounts.
- Fix: `_load_holdings_frame` strips and validates account labels right after
  detecting the `account` column, raising `DataValidationError` that names the
  offending tickers instead of silently dropping them.
- Guardrail: never rely on `unique()` to prove that a label column is
  populated — validate for blank/NaN labels before grouping or dividing by
  `len(unique)`.
- Regression tests: `tests/test_execution_rebalance.py`
  (`test_load_holdings_frame_rejects_blank_account_labels`,
  `test_build_rebalance_plan_rejects_blank_accounts_end_to_end`).

### 2026 — Single-column portfolio CSV headers became phantom tickers

- Symptom: a portfolio file containing only `ticker` on the first line and
  symbols below produced a portfolio whose first symbol was literally
  `"ticker"`, which then failed price download and skewed weights.
- Root cause: `data/portfolio.py::read_tickers` only looked for a known
  `ticker`/`symbol`/`name` header inside the comma-delimited branch.  A
  one-column file has no comma, so it fell through to the newline-delimited
  branch where every line — header included — is a ticker.
- Fix: strip a leading `ticker`/`symbol`/`name` token (case-insensitive) from
  the newline-delimited branch as well; the header list is now the shared
  `_TICKER_HEADERS` constant.
- Regression tests: `tests/test_portfolio_repository.py`
  (`test_read_tickers_bare_column_header_is_not_a_ticker`,
  `test_read_tickers_bare_column_header_only_returns_empty`).

### 2026 — Account labels silently default to non-registered in tax drags

- Symptom: a report described a TFSA holding as non-registered, so its
  withholding drag was reported as zero and its income drag as taxable.
- Root cause: `pysharpe.optimization.tax_location._normalize_account` maps any
  unrecognised label to `AccountType.NON_REG`. That is a reasonable internal
  default for the engine, but a caller passing free-form account names
  (`"TFSA-A"`, `"RRSP-2"`) silently inherits it.
- Fix: callers that accept arbitrary account labels resolve them explicitly and
  raise on unknown values. `pysharpe.analysis.xray._resolve_account_type` does
  this, and `portfolio_xray` requires an `account_types` entry for every account
  in the snapshot.
- Guard: never pass a user-supplied account label straight into
  `AssetLocationEngine` without resolving it first.

### 2026 — Sortino mixed a geometric numerator with a periodic MAR

- Symptom: `sortino_ratio(pd.Series([0.1, -0.1]), periods_per_year=2)` returned
  about `-0.1`; every zero-mean return stream reported a non-zero ratio, and
  Sortino values in fund comparisons were not comparable across compounding
  rates.
- Root cause: the numerator annualised a **geometric** return
  (`annualize_return`) and subtracted only the annual `risk_free_rate`, while
  the denominator measured a periodic lower partial moment about
  `target_return + risk_free_rate / periods_per_year`. Numerator and
  denominator therefore used different excess-return definitions.
- Fix: one MAR (`target_return + risk_free_rate / periods_per_year`) drives both
  legs; the numerator is the arithmetic mean excess return, annualised
  linearly. Zero downside deviation and fewer than two finite observations
  raise `ValueError` instead of returning a degenerate ratio.
- Regression tests: `test_sortino_ratio_zero_mean_symmetric_is_zero`,
  `test_sortino_ratio_matches_downside_moment_definition`,
  `test_sortino_ratio_hand_computed_known_answer`.
- Grep guard: `rg -n "annualize_return\(" src/pysharpe/metrics.py` must not match
  inside `sortino_ratio` or the default `"arithmetic"` path of `sharpe_ratio`.
  Geometric compounding belongs to `annualize_return`/`cagr` (or explicit
  `sharpe_ratio(..., return_method="geometric")`) and must stay out of default
  arithmetic reward-to-risk ratios.

### 2026 — `sharpe_ratio` defaulted to geometric compounding instead of arithmetic excess return

- **Symptom:** `sharpe_ratio(pd.Series([0.1, -0.1]), risk_free_rate=0.0, periods_per_year=2)` returned a negative ratio instead of `0.0`, diverging from `sortino_ratio`, `expected_return`, `SharpeOptimizer`, and `app/analytics.py`.
- **Root cause:** `sharpe_ratio` unconditionally fed `annualize_return` (geometric CAGR) into its excess-return numerator.
- **Fix:** Default `sharpe_ratio` to `return_method="arithmetic"` (`expected_return(returns) - risk_free_rate`), while preserving explicit `return_method="geometric"` for callers that want compound CAGR comparisons.
- **Regression tests:** `test_sharpe_ratio_handles_risk_free_rate`, `test_sharpe_ratio_zero_mean_symmetric_is_zero`, and `test_sharpe_ratio_dataframe_and_invalid_method` in `tests/test_metrics.py`.

### 2026 — Implicit `pct_change()` forward-fill fabricated zero returns across missing prices

- **Symptom:** `compute_returns(..., method="simple")`, `plot_correlation_heatmap`,
  and optimizer/app return loaders called `.pct_change()` without
  `fill_method=None`. Pandas' default `fill_method="pad"` silently forward-filled
  missing price observations before dividing, manufacturing `0.0` returns on
  missing dates (inconsistent with `method="log"`, distorting correlation and
  volatility).
- **Fix:** Passed `fill_method=None` at all `.pct_change()` call sites so
  missing endpoints produce `NaN` rather than fabricated `0.0` returns.
- **Regression tests:** `test_compute_returns_missing_endpoint_does_not_fabricate_zero`
  in `tests/test_metrics.py` and
  `test_plot_correlation_heatmap_internal_gap_does_not_fabricate_zero_returns` in
  `tests/test_visualization_charts.py`.

### 2026 — Walk-forward backtest dropped transition-day returns and overcharged fees

- **Symptom:** `WalkForwardBacktester` handed `initial_capital` cash (ignoring
  held shares) to each new test fold's `HistoricalBacktester`, losing overnight
  market returns across window boundaries and charging 100%-turnover entry
  costs at every fold even when holdings barely changed.
- **Fix:** Carry `initial_shares` / `ending_shares_` across fold transitions so
  boundary closes mark held positions to market, liquidate dropped holdings, and
  charge costs strictly on executed turnover.
- **Regression tests:** `test_walk_forward_preserves_transition_return_and_turnover_costs`
  and `test_walk_forward_rotates_and_liquidates_dropped_asset` in
  `tests/test_analysis_backtest_engine.py`.

### 2026 — HistoryLinker divided USD proxies by USDCAD=X instead of multiplying

- **Symptom:** `HistoryLinker.get_stitched_series` with `fx_adjust=True`
  computed `proxy_price * (1.0 / fx_price)` using `USDCAD=X` (CAD per 1 USD),
  inverting currency movements relative to `apply_fx_conversion` (`USD * USDCAD=X`).
  Constant-FX unit tests masked the direction bug because the handover scalar
  cancelled constant FX factors.
- **Fix:** Multiplied USD proxies by `fx_price` (`USD * CAD/USD = CAD`) and
  added a time-varying `USDCAD=X` regression test.
- **Regression test:** `test_stitched_series_fx_direction_with_varying_usdcad`
  in `tests/test_data_linkage.py`.

### 2026 — Unbounded chronological `.ffill()` carried arbitrarily stale FX quotes

- **Symptom:** Chronological forward-fill in `apply_fx_conversion` and
  `HistoryLinker` carried an old `USDCAD=X` observation indefinitely across
  multi-week FX feed outages or holidays.
- **Fix:** Extracted shared `align_fx_rates` helper (`src/pysharpe/data/fetcher.py`)
  enforcing a configurable `max_fx_staleness_days: int | None = 7` calendar-day
  age limit chronologically before un-sorting, excluding stale rows cleanly across
  both `apply_fx_conversion` and `HistoryLinker`.
- **Regression tests:** `test_apply_fx_conversion_excludes_stale_fx_beyond_limit`,
  `test_apply_fx_conversion_staleness_opt_out_and_validation`, and
  `test_apply_fx_conversion_stale_fx_unsorted_preserves_prefix_invariance` in
  `tests/test_fx_adjustment.py`;
  `test_stitched_series_excludes_stale_fx_rows_beyond_limit` in
  `tests/test_data_linkage.py`.

### 2026 — `simulate_dca` truncated month `N` and compounded end-of-month deposits immediately

- **Symptom:** `simulate_dca(months=N, ...)` previously emitted `months=0..N-1` (`N` points stopping short of month `N`) and grew each deposit by `(1 + monthly_rate)` even though its docstring promised end-of-month contributions (`$111.10` at month 1 instead of `$111.00` for `$100` initial, `$10` monthly, 1% effective monthly rate).
- **Fix:** Project `0..months` inclusive (`months + 1` points covering `months` elapsed months) and default to `deposit_timing="end"` (`monthly_contribution * (powers - 1) / monthly_rate`), while supporting explicit `deposit_timing="start"` (annuity due) across `simulate_dca`, `pysharpe simulate-dca --deposit-timing`, and `render_dca_projection`.
- **Regression tests:** `test_simulate_dca_returns_expected_series`, `test_simulate_dca_deposit_timing_end_vs_start`, and `test_simulate_dca_zero_rate_and_invalid_timing` in `tests/test_visualization_frontier.py`.

### 2026 — Dashboard analysis cache omitted price contents

- Symptom: replacing an uploaded price history with different values but the
  same tickers, dates, weights, and return basis reused the previous analysis,
  even when the user requested analysis again.
- Root cause: the session cache compared control values but not the actual
  selected price frame. Mutating that frame in place had the same effect.
- Fix: compare the current price frame with an independent snapshot before
  reusing the cached analysis. This does not refresh upstream data or verify
  its freshness, source vintage, or point-in-time availability.
- Regression tests: `tests/test_app_analysis_cache.py` exercises replacement,
  in-place mutation, frame-structure changes, and unchanged-frame reuse.

### 2026 — Chronological filling and calendar boundaries

- Forward-fill in input row order is unsafe when timestamps are unsorted: a
  future observation can fill an earlier row. FX conversion and dashboard
  cleaning now fill chronologically before restoring row order. Synthetic prefix
  regressions are in `tests/test_fx_adjustment.py`, `tests/test_data_linkage.py`,
  and `tests/test_app_helpers.py`. Other forward-fill sites require their own
  ordering and staleness review; a search alone cannot establish causality.
- Treating the final input row as a period end made calendar rebalance events
  and fees change when future data was appended. Calendar rebalances now run
  at the first observed close in a new period, after marking existing holdings.
  `tests/test_analysis_backtest_engine.py` checks prefix invariance and exact
  values across monthly, quarterly and annual boundaries.
- See [temporal leakage](temporal_leakage.md) for unresolved issues, assumptions,
  and the distinction between retrospective and point-in-time calculations.
### 2026 — Removed uploads silently switched the dashboard to downloaded data

- Symptom: removing a previously uploaded CSV downloaded the default ticker
  history instead of displaying the intended re-upload message.
- Root cause: the download fallback replaced the session's upload source before
  the missing-upload guard checked it, making that guard unreachable.
- Fix: check the previous source immediately after reading session state, before
  selecting or building any replacement data. Stop until a CSV is re-uploaded.
- Regression: `test_sidebar_controls_removed_upload_stops_before_download_and_recovers`
  uploads a synthetic CSV, removes it for two reruns with downloads forbidden,
  and verifies that a replacement upload resumes with an unknown return basis.
- Related-pattern search: `source`, `_build_download_state`, and
  `uploaded_file is None` in `app.py` and `src/pysharpe/app` identified this one
  source replacement path.

### 2026 — Empty market-data series cannot prove freshness

- Symptom: a caller supplied provenance metadata for an all-missing price or FX
  series, and the result reported provenance complete and signal freshness
  verified because no latest observation existed to calculate an age from.
- Root cause: missing observations were treated like a non-stale observation
  rather than an unknown freshness state.
- Fix: report declared empty series in `unverified_series` with
  `latest_observation: null`; keep `unattributed_series` for absent metadata.
  Either condition makes provenance completeness and signal-freshness
  verification false.
- Regression test: `test_provenance_with_no_series_observations_is_not_verified`.

### 2026 — Walk-forward folds must preserve boundary NAV for fixed fees

- Symptom: a walk-forward fold's equity path did not match the same dates in
  the full simulated path when fixed dollar-per-order fees had changed NAV
  during training.
- Root cause: every fold restarted at configured initial capital, which
  changed the effective return impact of fixed-dollar fees in its test window.
- Fix: anchor each strategy and benchmark fold at the strategy's actual NAV at
  the training boundary.
- Regression test:
  `test_walk_forward_fold_preserves_fixed_fees_at_actual_boundary_nav`.
### 2026 — pytest 9 removed `Config.warn` from the Pyright collection hook

- Symptom: `make check` reached pytest collection and failed with an internal
  error when the collection-time Pyright subprocess exceeded its timeout.
- Root cause: the hook's documented fallback used `config.warn`, removed in
  pytest 9, so a non-fatal Pyright runner failure became a fatal test startup
  error.
- Fix: emit `pytest.PytestWarning` through `warnings.warn`; a Pyright runner
  failure remains visible without blocking tests, while the separate Makefile
  typecheck remains authoritative.
- Regression test: `tests/test_pytest_configure.py` exercises the fallback.
- Grep guard: `rg -n "config\\.warn" tests/conftest.py` must be empty.

### 2026 — CWD portfolio config silently constrains unrelated optimisations

- Symptom: `pysharpe optimise` run from the checkout failed for any portfolio
  with tickers absent from the shipped maintainer MER/geo maps, or silently
  applied its geographic floors and TFSA account settings. The shipped
  `max_portfolio_mer: 1.0` was a vacuous 100% cap.
- Root cause: the CLI and library config loaders inferred a live
  `portfolio_config.json` from the process working directory. Merely changing
  directories changed financial constraints.
- Fix: ship a template with a decimal 0.005 (0.5%) cap and require an
  explicit `--config` / library path. No portfolio config is loaded by default.
- Regression tests: `test_optimise_ignores_cwd_config_unless_explicit` and
  `test_cwd_portfolio_config_does_not_change_library_defaults`.
- Grep guard: `src/pysharpe/cli.py` and `src/pysharpe/config.py` must not
  construct `Path("portfolio_config.json")` as a default loader path.

### 2026 — `ax.lines` includes the `axhline` reference line

- Symptom: a test asserting "one line per series" fails with an off-by-one
  (`assert 3 == 2`) on any chart that draws a reference line.
- Root cause: `ax.axhline(...)` adds a `Line2D` to `Axes.lines`, so
  `len(ax.lines)` counts the reference line alongside the plotted series.
  `visualization.plot_comparative_returns`, `visualization.plot_holdings_history`,
  and `workflows.plot_holdings_history` all draw a zero/one reference line.
- Fix: filter by label before counting — e.g.
  `[line for line in ax.lines if line.get_label() in {"AAA", "BBB"}]` — instead
  of asserting on `len(ax.lines)`.
- Seen in: `tests/test_visualization_charts.py`, `tests/test_workflows.py`.

### 2026 — Plot titles report the first *return* date, not the first price date

- Symptom: a test expecting "…from 2024-01-01" sees "…from 2024-01-02" — off
  by exactly one day.
- Root cause: cumulative-return plots title themselves from the *return* series,
  which always starts one observation after the price series because
  `pct_change()` drops the first row.  Affects
  `visualization.plot_comparative_returns`, `visualization.plot_holdings_history`,
  and `workflows.plot_holdings_history`.
- Fix: assert against the first return date (or compute it as
  `prices.index[1]`); never assume the title equals the first price date.

### 2026 — The two `ACBTracker` classes are intentional; do not merge them

- Trap: `pysharpe.execution.tax_tracker.ACBTracker` and
  `pysharpe.guardrails.tax_compliance.ACBTracker` look like copy-paste
  duplication, so a tidy-up refactor may try to collapse them into one class.
- Why they differ: the execution ledger books the TFSA/registered side
  (buy / sell / **return of capital** / `summary`), while the guardrails ledger
  is the Non-Registered **compliance** ledger — it records **commissions** in
  the cost base, stores the **account wrapper**, keeps the realized gain/loss on
  each `TransactionRecord`, and escalates to the superficial-loss interlock.
  Their `record_buy`/`record_sell` gain arithmetic genuinely differs (commission
  included vs excluded), and so do `TradeRecord` vs `TransactionRecord` and
  `get_acb` vs `get_total_acb`.
- What *is* shared: only the `ACBPosition` value type, defined once in
  `execution.tax_tracker` and re-exported by `guardrails.tax_compliance`
  (guarded by `tests/test_tax_compliance.py::test_acb_position_type_is_shared_with_execution_ledger`).
  Merging the trackers would change both public APIs and the tax treatment of
  commissions — a behaviour change, not a refactor.
- Grep guard: `grep -rn "class ACBPosition" src/pysharpe/` must return exactly
  one match.


### 2026 — Optimiser tests silently distorted by environment-dependent FX lookups

- Symptom: `tests/test_portfolio_optimization.py` failed with
  `pypfopt.exceptions.OptimizationError: Solver status: infeasible` (or
  "at least one of the assets must have an expected return exceeding the
  risk-free rate") for `return_model="constant"`, `asset_constraints={"min_weight": 0.25}`,
  and the TFSA tax-drag cases — but only on some machines, and never in a way
  that pointed at the real cause.
- Root cause: `optimise_from_prices` calls `apply_fx_conversion` on every run.
  That helper queries `yf.Ticker(ticker).info` to discover each ticker's
  currency; for the synthetic tickers (`"AAA"`, `"BBB"`, …) the lookup is
  environment-dependent (network, yfinance metadata, local DuckDB cache).
  When it resolved to USD it multiplied the prices by a fabricated USDCAD
  series, turning a deliberately **+30 %/yr** synthetic asset into **−47 %/yr**
  — after which the solver quite correctly reported that no asset beat the
  risk-free rate.
- Fix: an autouse `_neutralise_fx` fixture in the test module patches
  `pysharpe.portfolio_optimization.apply_fx_conversion` to the identity
  function, so the optimiser tests are offline and deterministic.  Tests that
  exercise the FX path (e.g. the FX-empty guard) re-patch it inside the test
  body, which wins because it is applied later.
- Second lesson: synthetic price series must have a **de-meaned** drift term
  (`noise -= noise.mean()`) so the realised expected return equals the intended
  annual drift regardless of the seed.  A purely random drift leaves the sample
  mean at the mercy of sampling error (annualised SE ≈ daily_vol · √252), which
  for a 0.30 drift and 0.010 daily vol is ±0.16/yr — enough to flip the sign.
- Regression tests: the module's optimiser suite in
  `tests/test_portfolio_optimization.py` (notably the return-model variants and
  the TFSA drag test) now run identically on every machine.
- Grep guard: `grep -n "apply_fx_conversion" tests/test_portfolio_optimization.py`
  must show the autouse fixture neutralising it.

### 2026 — HistoryLinker FX `.bfill()`: stitched proxy history priced with future exchange rates

- Symptom: `HistoryLinker.get_stitched_series`
  (`src/pysharpe/data/linkage.py`) reindexed the USDCAD=X series to the proxy
  dates and applied `.ffill().bfill()`, so proxy rows before the first
  available FX rate were priced with a *future* exchange rate (lookahead
  bias).  When the FX window did not overlap the proxy window at all, the
  entire proxy portion silently became NaN while the handover scalar was
  computed from NaN.
- Root cause: the FX guardrail ("never `.bfill()` FX-aligned time series;
  exclude rows without rate coverage instead of backfilling") was enforced in
  `apply_fx_conversion` but not in the `HistoryLinker` stitching path — the
  same anti-pattern existed in two places.
- Fix: forward-fill only, then drop rows without FX rate coverage (with a
  warning naming the excluded row count); a zero-overlap FX window now
  returns the raw target series instead of NaN-laced output.
- Regression tests: `tests/test_data_linkage.py::TestHistoryLinkerStitched` —
  `test_stitched_series_fx_gap_excludes_uncovered_rows` (fails before the
  fix: returns 10 rows starting 2020-01-01 instead of 6 starting at the
  first FX-covered date) and `test_stitched_series_fx_no_overlap_returns_target`
  (fails before the fix: NaN proxy portion).  The formerly deleted stitched
  tests (`test_stitched_series_no_fx`, `test_stitched_series_with_fx`,
  `test_stitched_series_no_proxy_defined`) were restored in the same class —
  they were lost in commit 963360f when `test_data_linkage_stitched.py` was
  removed without merging, which left the TEST_MAP's "stitched proxy-history
  coverage" claim inaccurate.
- Grep guard: `grep -rn 'bfill()' src/pysharpe/data/ --include='*.py'` must
  be empty (the FX guardrail now holds in every data-pipeline path).

### 2026 — Streamlit `use_container_width` deprecated: use `width="stretch"`

- Symptom: `StreamlitDeprecationWarning: use_container_width is deprecated and
  will be removed in a future release` from streamlit ≥ 1.49 (removal is
  documented in the 1.57 docstrings) on every dashboard element call.
- Root cause: streamlit deprecated `use_container_width=True` in favour of the
  `width` parameter (`"stretch"` / `"content"` / int) across `st.button`,
  `st.dataframe`, `st.altair_chart`, `st.plotly_chart`, `st.line_chart`, and
  `st.download_button`.
- Fix: replace `use_container_width=True` with `width="stretch"` in `app.py`
  and `src/pysharpe/app/` (charts.py, backtest.py, rebalance_ui.py); update any
  test asserting on the kwarg (e.g. `test_app_streamlit.py::test_plot_weights_with_positive_allocations`).
- Grep guard: `grep -rn "use_container_width" app.py src/pysharpe/app/ tests/`
  must be empty.

### 2026 — `uv run pyright` fails to spawn: legacy `dev` extra no longer installed by default

- Symptom: `make all` aborts at typecheck with
  `error: Failed to spawn: `pyright` / Caused by: No such file or directory (os error 2)`.
  `uv run ruff ...` still succeeds if ruff happens to be installed globally on
  the shell PATH.
- Root cause: uv >= 0.10 no longer installs the legacy `dev` extra
  (`[project.optional-dependencies] dev`) during `uv run`/`uv sync`; the venv
  only receives runtime packages. Dev tooling must be declared in a PEP 735
  `[dependency-groups] dev` table, which uv syncs by default.
- Fix: declare dev tooling in `[dependency-groups]` (keep published extras
  like `cli`/`gui`/`all` for consumers), regenerate `uv.lock`, and install via
  `uv sync` instead of `uv pip install -e ".[dev]"`.
- Guardrail: never declare dev tooling as a `dev` extra. After a fresh
  `uv sync`, verify the tool is present (`ls .venv/bin/`); a bare runtime-only
  venv is the tell-tale sign.

### 2026 — Apples-to-oranges dashboard comparison: raw benchmark/custom-mix returns

- Symptom: The Performance Comparison table showed the PySharpe Optimized
  portfolio on Bayes-Stein shrunk expected returns while the Custom Mix and
  benchmark rows displayed raw historical means and unadjusted Sharpe
  ratios — the same data evaluated with two different estimators, making the
  comparison mathematically invalid.
- Root cause: ``compute_metrics`` (``src/pysharpe/app/analytics.py``) and
  ``fetch_benchmark_metrics`` (``src/pysharpe/analysis/benchmarks.py``) used
  ``metrics.expected_return`` (raw arithmetic mean) and
  ``metrics.sharpe_ratio`` (geometric, 0 % rf), while the optimizer used
  ``shrinkage_expected_return`` plus MER/tax drags.
- **Fix**: all comparison rows share Bayes-Stein shrunk expected returns
  (benchmarks shrink jointly with the asset universe) and use an explicit
  expense basis. Observed ETF market prices are net of embedded MER, so only
  account-specific tax drag is applied; a separate MER deduction is allowed
  only for explicitly gross inputs. Sharpe is recomputed at the 2 % risk-free
  rate. Benchmark rows default to Non-Registered placement; the assumption is
  stated in the UI caption.
- Regression tests:
  ``tests/test_analysis.py::test_fetch_benchmark_metrics_harmonized_joint_shrinkage_and_drag``,
  ``tests/test_analysis.py::test_fetch_benchmark_metrics_shrinks_toward_joint_grand_mean``,
  ``tests/test_app_helpers.py::test_compute_adjusted_metrics_applies_shrinkage_and_tax_drag``,
  ``tests/test_app_helpers.py::test_evaluate_adjusted_performance_uses_net_of_drag_returns``
- Grep guard: ``grep -rn 'shrinkage_expected_return' src/pysharpe/app/analytics.py src/pysharpe/analysis/benchmarks.py``
  must match in both files (the harmonized estimator is mandatory);
  ``fetch_benchmark_metrics`` must keep its ``tax_profile is None`` legacy gate.

### 2026 — Streamlit blank page: `main()` defined but never invoked

- Symptom: `uv run streamlit run app.py` opens the browser to a completely
  blank page — no title, no sidebar, no error message.  The unit tests still
  pass because they call `app.main()` directly.
- Root cause: app.py defined `main()` but dropped the
  `if __name__ == "__main__": main()` entry-point guard (lost during a
  full-file rewrite).  Streamlit executes the script top-to-bottom with
  `__name__ == "__main__"`; with no guard, the module-level code only
  *defines* functions and renders nothing.
- Fix: always terminate app.py with the `__main__` guard invoking `main()`,
  and render `st.title` *before* the first data fetch so the header appears
  immediately even while full price history downloads.
- Regression test: `tests/test_app_streamlit.py::test_streamlit_run_renders_dashboard_not_blank`
  executes the real script through `streamlit.testing.v1.AppTest` (seeded
  session state, no network) and asserts the title, tabs, and sliders render.
- Grep guard: `grep -n "__main__" app.py` must show the `main()` invocation.

### 2026 — Streamlit stale weights and hard-coded dates across ticker edits

- Symptom: adding/removing tickers kept old slider values (e.g. a two-asset
  50/50 split) and pie charts / performance comparisons silently reflected
  stale allocations; the date widgets were anchored to fixed defaults
  instead of the data.
- Root cause: weight sliders were keyed only by ticker name and
  ``session_state`` was never invalidated when the ticker set changed;
  date boundaries were hard-coded rather than derived from the fetched
  history.
- Fix: every date/weight widget is keyed by the ticker-set signature
  (comma-joined sorted tickers) so Streamlit creates fresh widgets on any
  ticker change.  The app fetches full history first, computes the maximum
  overlapping date range via ``compute_overlapping_date_range``
  (``src/pysharpe/app/data.py``), and uses those dates as the UI defaults.
  Stored weights reset to a strict 1/N allocation
  (``equal_weight_allocation`` in ``src/pysharpe/app/charts.py``), and
  ``run_full_analysis`` always re-normalizes user weights over the
  optimizer's asset list, falling back to 1/N on a zero-sum input.
- Regression tests: ``tests/test_app_streamlit.py::test_sidebar_controls_weights_reset_on_ticker_change``
  and ``tests/test_app_helpers.py`` (overlap + 1/N helpers).
- Grep guard: ``grep -rn "2015" app.py src/pysharpe/app/`` must be empty;
  weight/date widgets must carry ``key=f"..._{sig}"`` where ``sig`` is the
  ticker-set signature.

### 2026 — Walk-forward NaN handling: fully-missing columns vs row gaps

- Symptom: a permanently-missing ticker in the price frame wiped out the
  whole backtest (row-wise ``dropna()`` removed every observation), while
  occasional NaN gaps silently shifted window boundaries.
- Fix: ``WalkForwardBacktester.run`` drops columns that are all-NaN with a
  warning (they cannot be traded), then applies listwise row deletion.  All
  columns missing → ``ValueError("No usable price data…")``.
- Regression tests: ``tests/test_analysis_backtest_engine.py::TestWalkForwardMissingData``.

### 2026 — pytest-cov dotted module form breaks the duckdb shim

- Symptom: ``pytest --cov=pysharpe.validation.metrics`` (module-dotted form)
  fails at collection with ``ModuleNotFoundError: No module named
  '_duckdb._sqltypes'`` even though ``import duckdb`` works standalone.
- Root cause: pytest-cov eagerly imports the coverage target; importing the
  ``pysharpe.validation`` package pulls ``duckdb`` through
  ``validation/ledger.py`` while coverage's import tracing is active, which
  trips duckdb's shim/extension handoff.
- Fix/workaround: always use the path form ``--cov=src/pysharpe`` (as in the
  Makefile); do not use ``--cov=pysharpe.<module>`` dotted targets.

### 2026 — PurgedKFold last fold bled into the previous fold's embargo

- Symptom: when the series length did not divide evenly into folds, the
  final test fold was clamped to the series end, overlapping or abutting
  the embargo zone that separates it from the previous test fold — leaking
  serially correlated information between adjacent test folds.
- Root cause: `test_end_idx >= n` clamping recalculated the fold boundaries
  without re-enforcing the embargo gap.
- Fix: fold size is computed exactly as
  `(n − (n_splits−1)·embargo) // n_splits`; trailing remainder observations
  are excluded rather than clamped.  Every adjacent test-fold pair is now
  separated by ≥ embargo observations by construction.
- Regression tests: `tests/test_resampling.py::TestPurgedKFoldLeakagePrevention`
- Grep guard: `grep -rn "test_end_idx >= n" src/pysharpe/validation/resampling.py`
  must be empty.

### 2026 — Walk-forward backtests silently ignored transaction costs

- Symptom: `WalkForwardBacktester` constructed `HistoricalBacktester`
  sub-windows with default (zero) cost parameters, so every window
  transition traded from old weights to newly optimized weights for free.
- Fix: `fee_per_trade`, `slippage_pct`, and `spread_pct` are now
  constructor parameters of `WalkForwardBacktester` and are forwarded to
  each sub-backtester.  The transition trade executes at the first close
  of the test window — costs never use future prices.
- Regression tests: `tests/test_analysis_transaction_costs.py::TestWalkForwardCosts`

### 2026 — DSR now deflates the observed Sharpe by the Lo θ factor

- Symptom: `compute_dsr` ignored return autocorrelation, so serially
  correlated strategies (e.g. smoothed/leveraged return streams) received
  inflated Deflated Sharpe Ratios.
- Fix: `compute_dsr(..., theta=1.0)` deflates the observed Sharpe by √θ
  (Lo 2002 Newey–West variance-inflation factor) before deflation;
  `compute_validation_metrics` computes θ from the return series
  automatically.  θ = 1 recovers the IID formula exactly.
- Regression tests: `tests/test_validation_metrics.py::TestDSRLoAdjustment`

### 2026 — Estimator validation now raises `DataValidationError`, not `ValueError`

- Symptom: callers catching `ValueError` around `compute_linear_shrinkage` /
  `compute_nonlinear_shrinkage` broke when structural validation (empty data,
  too few observations, non-numeric/infinite values, fully-missing assets)
  was migrated to `DataValidationError`.
- Root cause: `DataValidationError` subclasses `PySharpeError`, not
  `ValueError`, so legacy `except ValueError` blocks no longer intercept it.
- Fix: catch `DataValidationError` (or `PySharpeError`) at call sites.
  `TypeError` is still raised for non-DataFrame inputs.
- Guardrail: `grep -rn "except ValueError" src/pysharpe | grep -i -E "shrink|cov"`
  should be empty.

### 2026 — Zero-variance assets in HRP bisection

- Symptom: HRP crashed with `ZeroDivisionError` (or silently produced NaN
  weights) when a cluster contained a zero-variance asset whose covariance
  was exactly zero without triggering the correlation-ridge path.
- Root cause: `1.0 / np.diag(sub_cov)` divides by an exact zero when ridge
  regularisation did not fire (e.g. user-supplied covariance with a zero
  diagonal entry but finite off-diagonals).
- Fix: `_get_cluster_variance` floors each cluster variance at
  `max(max_var · 1e-12, 1e-15)` before inversion, and `_recursive_bisection`
  treats non-finite cluster variances as degenerate (equal split).
  User-supplied covariance matrices are additionally validated (finite,
  symmetric, PSD) up front via `DataValidationError`.
- Regression tests: `tests/test_optimization_hrp.py::TestZeroVarianceAssets`,
  `TestCovMatrixValidation`.

### 2026 — PyMC posterior covariance must be eigen-clipped before solvers

- Symptom: a near-singular posterior covariance (e.g. two nearly identical
  ETFs sampled by PyMC) crashed convex solvers, or silently produced
  nonsense when fed to `EfficientFrontier`.
- Root cause: the posterior covariance is the mean over MCMC draws of the
  LKJ-prior covariance — PSD in exact arithmetic, but numerically singular
  for collinear assets.
- Fix: `BayesianOptimizer.get_posterior_estimates()` symmetrises and
  eigen-clips the posterior covariance via `ensure_strictly_psd` (floor
  `max(λ_max · 1e-12, 1e-15)`).  `blend_views` applies the same hardening to
  its input and to Σ_p.  The `EfficientFrontier` integration
  (`BayesianOptimizer.optimize_efficient_frontier`) receives this hardened
  posterior covariance — never the raw sample covariance — and surfaces
  solver failures as `RuntimeError` instead of falling back to equal weights.
- Regression tests: `tests/test_optimization_bayesian.py::TestEfficientFrontierIntegration`,
  `tests/test_black_litterman.py::TestHardeningStrictPSD`.
- Grep guard: `grep -rn "sample" src/pysharpe/optimization/bayesian.py` must
  not appear in the frontier path.

### 2026 — Linear Ledoit-Wolf shrinkage is analytical, not sklearn

- Symptom: sklearn's `LedoitWolf` (previously wrapped by
  `compute_linear_shrinkage`) behaves opaquely on degenerate inputs —
  zero-variance columns and T < N regimes — and offered no strict-PSD
  guarantee.
- Fix: `compute_linear_shrinkage` now implements Ledoit & Wolf (2004)
  directly (π̂ / ρ̂ / γ̂ estimators, constant-correlation target, vectorised
  inner loop).  The diagonal exactly preserves sample variances; zero-
  variance assets are treated with zero correlation toward the target.
- Guardrail: `grep -rn "LedoitWolf" src/pysharpe/optimization/estimators.py`
  must be empty; sklearn may still be used elsewhere (pypfopt's
  `CovarianceShrinkage` in `portfolio_optimization.py`).

### 2026 — ruff `target-version` must match `requires-python`

- Symptom: raising ruff `target-version` from `py39` to `py312` (to match
  `requires-python = ">=3.12"`) surfaced ~20 findings (`B905`, `UP007`,
  `UP017`, `UP035`, `UP045`) in previously green files.
- Root cause: pyupgrade only suggests 3.10+/3.12 syntax once the target is
  raised; the codebase still carries pre-3.10 typing idioms.
- Fix: keep `target-version = "py312"` (correct metadata) and ignore those
  codes with a comment; remove the ignores when the code is modernized.
- Guardrail: new rule families (`C4`, `SIM`, `RET`, `RUF`, `PERF`, `TCH`,
  `PT`, `S`, `DTZ`, ...) all have dozens-to-hundreds of existing findings.
  Do not enable them without a dedicated cleanup phase.

### 2026 — `uv sync --locked` fails after any pyproject dependency edit

- Symptom: `uv lock --check` reports the lockfile needs updating after any
  `dependencies`/`optional-dependencies` change in `pyproject.toml`.
- Fix: run `uv lock && uv sync --all-extras` locally and commit `uv.lock` in
  the same change as the `pyproject.toml` edit.
- Guardrail: CI installs with `--locked`; never merge a dependency change
  without the regenerated lockfile.

### 2026 — mkdocs `--strict` aborts on griffe docstring warnings

- Symptom: `make build_docs` fails with "No type or annotation for returned
  value" / "No type or annotation for parameter '**kwargs'" / "Confusing
  indentation" warnings from griffe.
- Root cause: griffe's Google parser only accepts
  `name (type): description` (or a `\w+`-only type) in `Returns:` sections;
  dotted types like `matplotlib.axes.Axes: ...` fall through to the
  description and trigger the missing-annotation warning. `**kwargs:`
  without a parenthesized type fails likewise.
- Fix: write `axes (matplotlib.axes.Axes): ...` and `**kwargs (dict): ...`.
  Avoid bulleted lists with em-dash separators in `Returns:` sections.
- Guardrail: `mkdocs build --strict` is part of CI; any new docstring must
  parse cleanly under griffe.

Known failure patterns discovered during development. Every entry represents a
bug that shipped and was later fixed — the goal is to prevent recurrence.

---

### 2026 — Equal-weight collapse from near-singular sample covariance
- **Symptom**: VFV.TO, VDY.TO, and VIU.TO all received identical optimized
  weights (e.g. all 0.20 or all 0.25) despite different risk profiles.
- **Root cause**: Sample covariance matrices for highly correlated broad-market
  ETFs become near-singular (rank-deficient).  Two cascading failures result:
  1. ``shrinkage_expected_return()`` used sample covariance for the Bayes-Stein
     computation.  The near-singular matrix caused a ``LinAlgError``, which fell
     back to the grand mean for every asset — producing identical expected
     returns and robbing the optimizer of any differentiation signal.
  2. The global ``max_weight`` ceiling (default 0.20) further constrained the
     feasible region.  With ``max_weight * n_assets ≈ 1.0``, the simplex
     collapsed to a single equal-weight point, leaving zero degrees of freedom
     even after the covariance issue was resolved.
- **Fix**:
  1. Replaced sample covariance with **Ledoit-Wolf shrunk covariance** for the
     shrinkage-intensity matrix inside ``shrinkage_expected_return()``.  The
     shrunk estimate is guaranteed positive-definite, preventing the
     ``LinAlgError`` and eliminating the grand-mean fallback.
  2. Removed the global ``max_weight`` artificial ceiling entirely (default now
     ``1.0`` / 100%).  The optimizer operates with full degrees of freedom inside
     the weight simplex.  Concentration risk is handled natively by the
     Ledoit-Wolf shrinkage already applied to the covariance.
  3. Removed the ``1/(n-2) + 0.01`` slack heuristic — it was mathematically
     unsafe for small portfolios (N=2 → ``ZeroDivisionError``) and
     philosophically wrong: an optimizer should not silently override the
     user's stated constraints.
- **Regression test**: ``test_optimise_from_prices_converges_on_differentiated_weights``
- **Grep guard**: ``grep -rn 'shrinkage_expected_return\|LedoitWolf' src/pysharpe/portfolio_optimization.py``

### 2026 — int object has no attribute 'date' in HistoryLinker
- **Symptom**: ``AttributeError: 'int' object has no attribute 'date'`` in
  ``linkage.py:357`` when stitching proxy data. Crashed the
  `process_all_portfolios` workflow.
- **Root cause**: ``common_dates.min()`` returns an ``int`` when the index is
  integer-based (e.g. in tests with stub fetchers).  ``t0.date()`` was called
  unconditionally assuming ``t0`` would always be a ``pd.Timestamp``.
- **Fix**: Guard ``t0.date()`` with ``hasattr(t0, "date")``, falling back to
  ``str(t0)`` for display.
- **Regression test**: ``test_process_all_portfolios_uses_repository``
- **Grep guard**: ``grep -rn '\.date()' src/pysharpe/data/linkage.py``

### 2026 — Silent equal-weight fallbacks in optimizer execution paths
- **Symptom**: When `scipy.optimize.minimize` or `EfficientFrontier` failed
  (singular covariance, infeasible constraints, solver non-convergence), the
  optimizer silently returned equal-weight allocations.  Users saw plausible-looking
  weights with normal Sharpe ratios, masking the underlying failure.
- **Root cause**: Both `SharpeOptimizer.optimize()` and `BayesianOptimizer.optimize()`
  had `if not result.success: return _fallback_result()` patterns.  The
  `validate_custom_allocation.py` script had its own `if not result.success: w_opt = x0`
  branch.  `optimise_from_prices` silently fell back to sample covariance when
  scikit-learn was missing.
- **Fix**:
  1. All `scipy` failure paths now raise ``RuntimeError`` with ``result.message``.
  2. `SharpeOptimizer._estimate_covariance()` now uses ``sklearn.covariance.LedoitWolf``
     to guarantee PSD covariance estimates.
  3. `optimise_from_prices` raises ``RuntimeError`` when Ledoit-Wolf fails
     (no sample-covariance fallback).
  4. ``_fallback_result()`` was removed entirely.
- **Regression test**: ``test_sharpe_optimizer_optimize_raises_on_failure``
- **Grep guard**: ``grep -rn '_fallback_result\|if not result.success' src/pysharpe/ --include='*.py'``

### 2026 — MER deduction requires an explicit return basis

- Observed ETF market/NAV histories are net of expenses embedded in the fund.
  `auto_adjust=True` adjusts distributions and splits; it does not remove MER.
- `ReturnBasis.NET_OF_EXPENSES` never deducts MER again. A MER deduction is
  permitted only with `ReturnBasis.GROSS_OF_EXPENSES`. `None` means unknown;
  nonzero MER metadata with unknown basis raises `DataValidationError` rather
  than inferring a basis or silently applying a fee.
- MER remains independent metadata: it can still be reported or used in a
  portfolio-MER constraint without changing expected returns. The yfinance app
  path is explicitly net; uploaded price CSVs require an explicit basis before
  MER-bearing tax adjustments can run.
- `SharpeOptimizer` keeps its existing positional constructor arguments and
  adds a keyword-only `return_basis`. Existing no-MER calls remain compatible;
  callers supplying nonzero MER must now identify the input basis. Regression
  coverage: `tests/test_optimization_base.py`,
  `tests/test_portfolio_optimization.py`, `tests/test_tax_location.py`, and
  `tests/test_app_streamlit.py`.

### 2024 — MER double-division
- **Symptom**: Reported portfolio MER was 100× smaller than intended. An ETF
  with a 0.17% MER showed as 0.0017%.
- **Root cause**: MER values already stored as decimal fractions (0.0017) were
  divided by 100 a second time inside `SharpeOptimizer` and
  `optimise_portfolio_for_sharpe`.
- **Fix**: Removed the redundant `/ 100` division. Default VEQT MER corrected
  from `0.17` (percentage point) to `0.0017` (decimal fraction).
- **Regression test**: `test_sharpe_optimizer_mer_deduction_is_decimal_not_percentage`
- **Grep guard**: `grep -rn '/ 100' src/pysharpe/ --include='*.py' | grep -i mer`

### 2024 — FX lookahead bias from bfill
- **Symptom**: Future exchange rates were applied to historical prices,
  inflating backtest returns with information that wasn't available at the time.
- **Root cause**: `apply_fx_conversion` called `.bfill()` after `.ffill()` on
  aligned exchange-rate series.
- **Fix**: Removed `.bfill()`. Leading rows without FX coverage are now
  detected and excluded with a warning. If all rows are excluded, a
  `ValueError` is raised.
- **Regression test**: `test_apply_fx_conversion_excludes_rows_with_no_fx_data`
- **Grep guard**: `grep -rn 'bfill()' src/pysharpe/ --include='*.py'`

### 2024 — Stale LRU cache on collated CSVs
- **Symptom**: After re-downloading prices, the optimizer silently used the old
  collated data because the LRU cache key didn't include file modification time.
- **Root cause**: `_cached_collated_prices` was keyed on `(portfolio_name,
  collated_dir, time_constraint)` only.
- **Fix**: Added `csv_path.stat().st_mtime` as a fourth cache key, forcing a
  cache miss whenever the file is overwritten.
- **Regression test**: `test_load_collated_prices_reflects_updated_file`
- **Grep guard**: `grep -rn '@lru_cache' src/pysharpe/ --include='*.py'`

### 2024 — DuckDB wrapping custom fetchers
- **Symptom**: Test stubs were silently bypassed because the DuckDB cache
  already held data for the requested ticker from a previous session.
- **Root cause**: `CollationService` wrapped every non-`DuckDBCachedPriceFetcher`
  fetcher in the write-through cache, including test stubs and custom
  implementations.
- **Fix**: DuckDB wrapping is now applied only to `YFinancePriceFetcher`
  instances. Custom fetchers pass through directly.
- **Regression test**: `test_collation_service_uses_settings_cache_dir` (verifies
  wrapping is conditional)
- **Grep guard**: `grep -rn 'DuckDBCachedPriceFetcher' src/pysharpe/ --include='*.py'`

### 2024 — Infeasible geo constraint on missing regions
- **Symptom**: `"infeasible solver"` crash when a portfolio had no assets mapped
  to a region with a lower-bound constraint.
- **Root cause**: Geographic lower-bound constraints were applied blindly to all
  configured regions, even those absent from the portfolio.
- **Fix**: The optimizer now drops lower-bound constraints for regions that
  contain no mapped assets.
- **Regression test**: `test_optimise_portfolio_respects_constraints` (in
  `test_portfolio_optimization.py`)
- **Grep guard**: `grep -rn 'lower_bound' src/pysharpe/ --include='*.py'`

### 2025 — Hard-coded three-pillar blend overwriting 60/40 baseline
- **Symptom**: When tax characteristics were omitted or all assets targeted the
  same account, the composite score still included a 0.2-weight tax-efficiency
  pillar, diluting the core 60/40 investment-heuristic signal.
- **Root cause**: `score_opportunities` always blended using the three config
  weights (`weight_underweight`, `weight_valuation`, `weight_tax_efficiency`)
  without checking whether tax location was differentiable.
- **Fix**: Added `_is_tax_location_differentiable()` guard. When tax
  characteristics are empty or all rows share a single `target_account`,
  the blend collapses to the authoritative 60/40 (`_CORE_UNDERWEIGHT_WEIGHT` /
  `_CORE_VALUATION_WEIGHT`) bypassing tax entirely.
- **Regression test**: `test_tax_neutral_scales_to_60_40`,
  `test_uniform_account_scales_to_60_40`, `test_mixed_accounts_uses_three_pillar_blend`
- **Grep guard**: `grep -rn '_CORE_UNDERWEIGHT_WEIGHT\|_CORE_VALUATION_WEIGHT\|_is_tax_location_differentiable' src/pysharpe/execution/allocator.py`

### 2024 — pandas 2.2+ groupby(axis=1) deprecation
- **Symptom**: Warning/crash in the collation layer on pandas ≥ 2.2.
- **Root cause**: `groupby(axis=1)` was deprecated in newer pandas versions.
- **Fix**: Replaced with transposed operations or column-wise iteration.
- **Regression test**: Covered by existing collation tests.
- **Grep guard**: `grep -rn 'groupby.*axis=1' src/pysharpe/ --include='*.py'`

### 2024 (superseded) — max_weight too restrictive for small portfolios
- **Symptom**: `ValueError: The max_weight constraint (0.2) is too restrictive
  for 4 assets to sum to 1.0.` Small portfolios (≤ 4 assets) with the default
  `max_weight=0.20` were infeasible because 4 × 0.20 = 0.80 < 1.0.
- **Root cause**: Both `optimise_from_prices` and
  `optimise_portfolio_for_sharpe` raised a hard `ValueError` when
  `max_weight * n_assets < 1.0` instead of auto-adjusting.
- **Historical fix (2024)**: Replaced `ValueError` with a `logger.warning` and
  auto-adjusted `max_weight` to `1.0 / n_assets`.
- **Final fix (2026)**: The auto-adjust was an artificial hack that masked the
  deeper problem (see **2026 — Equal-weight collapse** above).  The default
  `max_weight` is now ``1.0`` (unconstrained) across the entire pipeline, and
  the auto-adjust logic — including the unsafe ``1/(n-2) + 0.01`` variant — has
  been removed entirely.  Concentration risk is handled natively by
  Ledoit-Wolf covariance shrinkage.

### 2026 — Multi-account cash-flow rebalance sell-sizing, zero-cash & whole-share FX bugs
- **Symptoms**:
  1. `evaluate_taxable_rebalance` under-sized sell amounts by `frac_in_acct` when an
     asset was split across multiple accounts (multiplying `acct_val * (sell_weight / current_w)`
     by `acct_val / total_asset_val` a second time).
  2. `allocate_contribution_cash_flow` overwrote duplicate `(ticker, account)` rows when
     constructing `current_values_nested`, appended duplicate account labels to
     `acct_types_list[t]`, and omitted post-buy `buy_orders` amounts from `current_values_nested`.
  3. `build_rebalance_plan` crashed on multi-account portfolios whenever one account had
     `$0` current equity (`account_cash[acct] == 0.0` passed to `allocate_contribution`),
     did not round `total_value == 0` splits to cents, and deducted an FX fee even when
     `allow_fractional=False` floored purchases to `0` whole shares.
- **Fix**:
  1. Removed double `frac_in_acct` scaling in `evaluate_taxable_rebalance`; aggregated
     duplicate `(ticker, account)` rows and post-buy amounts in `allocate_contribution_cash_flow`.
  2. Extracted `_apply_fx_and_share_rounding` and `_zero_allocation_frame` in `rebalance.py`,
     preserving full pre-fee cash in `leftover_cash` when `floored == 0`, rounding empty-account
     splits to cents with exact remainder conservation, and skipping `allocate_contribution`
     when an account's apportioned cash is `$0`.
- **Regression tests**:
  - `TestMultiAccountAndDuplicateRowsRegressions` in `tests/test_cash_flow_rebalance.py`
  - `test_build_rebalance_plan_multi_account_zero_equity_account_does_not_crash`,
    `test_build_rebalance_plan_three_empty_accounts_rounds_cash_to_cents`, and
    `test_build_rebalance_plan_zero_whole_shares_does_not_burn_fx_fee` in
    `tests/test_execution_rebalance.py`
- **Grep guard**: `grep -rn 'frac_in_acct' src/pysharpe/execution/` (must return 0 matches)

---

## Pre-commit verification checklist

Before declaring any change "done", verify:

- [ ] All MER values are decimal fractions (< 0.10)?
- [ ] No future-dependent filling of historical time-series data? Test prefix invariance as well as searching for `.bfill()`; chronological forward-fill also requires an explicit staleness policy.
- [ ] FX conversion excludes rows without rate coverage instead of backfilling?
- [ ] `AssetTaxCharacteristics` income fractions sum to 1.0?
- [ ] Caches invalidated properly (mtime keys, `cache_clear()` in tests)?
- [ ] New public symbols registered in `_EXPORT_MAP`, `TYPE_CHECKING`, AND `__all__`?
- [ ] Tests use synthetic data only, with fixed seeds?
- [ ] No new dependencies on network calls, day-trading, or price prediction?

### Annual income-tax drag uses distributed cash flow

For taxable accounts, supply `distribution_yield` as annual gross taxable
distributions divided by opening position NAV. The four character fractions
partition those distributions, including distributed gains. Exclude unrealized
appreciation. Supply zero for known zero distributions. Missing yield is unknown.
Keep `dividend_yield` separate for the withholding model. Benchmark presets
use scenario yield estimates. An 8% total return already includes distributions.
On CAD 100,000, a 1% entirely foreign distribution taxed at 45% costs CAD 450
(45 basis points), leaving CAD 7,550. X-ray scales position tax by total NAV
including cash. Directly held US securities assume investor-level withholding
credit in taxable accounts; Canadian wrappers retain fund-level withholding drag
in every account. Verify whether fund-level costs are already embedded in the
return series before interpreting estimates.

### 2026 — Tracking error silently aligned mismatched return dates

- Equal-length return inputs could have different date indexes. Pandas then
  silently aligned only overlapping labels, producing a plausible statistic
  for a different sample; multi-column inputs also silently used column one.
- `tracking_error` requires matching, unique indexes in the same order and
  exactly one column per input. It excludes non-finite observations pairwise,
  requires two finite pairs, and rejects nonpositive annualization frequency.
  Callers must align dates explicitly before invoking it.
- Regression tests: `tests/test_metrics.py` tracking-error alignment and
  boundary cases. Related subtraction search: `rg 'returns_a\s*-\s*returns_b|iloc\[:,\s*0\].*[-+]' src/pysharpe`.
  The rolling comparison path aligns prices upstream; its missing-price
  temporal semantics are a separate investigation.

### 2026 — Superficial-loss re-routing rewrote account wrapper and trade date

- `SuperficialLossGuardrail.validate_trade_slate` removed blocked purchases by
  matching a `(ticker, date, account_type)` key, so a same-day SELL of the
  blocked ticker was dropped from the slate along with its cash proceeds. The
  replacement order it created then hard-coded `account_type="TFSA"` and
  `date=date.today()`, so cash blocked for an RRSP/LIRA/FHSA/RESP purchase
  reappeared in a TFSA row dated the wall clock — a different wrapper, a
  different ±30-day window, and a non-deterministic plan.
- Blocked purchases are now selected by position in the caller's slate, and the
  replacement order inherits the blocked purchase's account wrapper and trade
  date. Cash blocked for the same ticker is still aggregated into one order.
- Regression tests: `TestValidateTradeSlate::test_rerouted_order_keeps_blocked_account_wrapper`,
  `::test_rerouted_order_keeps_blocked_trade_date`,
  `::test_blocking_drops_only_the_violating_purchase`, and
  `::test_reroute_aggregates_blocked_cash_per_ticker` in
  `tests/test_tax_compliance.py`.
- Grep guard: `grep -rn 'account_type="TFSA"' src/pysharpe/` must return 0
  matches. `date.today()` is legitimate only where a user-facing default
  snapshot date is parsed (`execution/rebalance.py::_parse_as_of`); it must
  never stamp a generated order inside a pure decision path.
