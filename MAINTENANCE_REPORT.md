# PySharpe Maintenance Report

**Audit date:** 2026-10-13  
**Checkout:** `chore/share-acb-position` (non-`main`; 19 commits behind `origin/main` at audit start)  
**Repository:** `janusson/PySharpe`

## 1. Repository health assessment

- The checkout was already on a topic branch, not `main`. It had extensive pre-existing unstaged and untracked work when the audit began. That work was preserved; no branch switch, commit, push, merge, or GitHub issue/PR mutation was performed.
- The pre-existing work includes a portfolio persistence, exposure, and cost-report implementation spread across CLI, UI, data, execution, and tests. This was present before this audit and overlaps the open #79–#81 work; it was not removed or represented as maintenance work here. It needs its own review against the repository's no-expansion scope.
- The audit checkout is behind current `origin/main`; its tests establish the state of this working tree, not the latest default branch. Reconcile the branch and its uncommitted work before proposing integration.
- At the audit snapshot, six Dependabot PRs were open. PRs #82–#86 had successful checks; PR #87 (Streamlit 1.65.0) had a failing coverage job. The failure was `AppTest.from_file("app.py")` resolving to nonexistent `tests/app.py`. The test now uses an absolute path in this checkout; the remote PR remains unchanged.
- The latest observed CI run on `main` was successful. No CI run has tested these local, uncommitted changes.
- Open technical-debt issues include #63 (no-`.bfill()` rule), #65 (documentation completeness), and #79–#81 (portfolio store/analytics/cost work). #89–#90 are additional queued portfolio tasks. These issues were read but not modified.
- Architecture and contributor guidance, `docs/TEST_MAP.md`, and `docs/GOTCHAS.md` were consulted. The test map identifies targeted coverage for the data, categorization, tax-location, and Streamlit changes below.
- The TODO/FIXME scan found no active `TODO` or `FIXME` markers in `src/` or `tests/`. `PriceFetcher.fetch_history` raising `NotImplementedError` is the abstract interface's intended behavior; `pass` uses found were exception/class bodies or deliberately non-blocking handling, not identified unfinished features.
- `uv lock --check` and `uv build` pass. The `dev` tools are packaged as the `dev` optional extra, not as a default install group. `make install` previously ran plain `uv sync`, which omitted test/docs/stub tooling in a fresh environment; it now uses `uv sync --extra dev`. The current uncommitted `pyproject.toml` also places `pyright` in runtime dependencies as well as the dev extra; consider moving it to development-only when reviewing that pre-existing change.
- `docs/architecture.md` reported a 990+ test suite; it now says 1,100+ to reflect the current suite. The separate, broader docs/API issues in #65 remain open.

## 2. Verified bugs and technical debt

### Fixed in this checkout

- **P1 — Historical price lookahead / fabricated price coverage.** Five `.bfill()` operations remained in the categorization and Streamlit price paths. They could assign a later observed price to an earlier date; subsequent normalization could also force an invented first-row value. All five were removed. The UI and category paths now forward-fill only within each instrument's observed interval, preserving leading and trailing missing values. Category normalization uses each instrument's first actual observation.
- **P1 — FX data was extended beyond its observed end date.** `apply_fx_conversion` previously forward-filled the last known FX rate across later price dates. It now excludes price rows before the first or after the last valid FX observation (while retaining forward alignment inside the observed FX window). A warning reports excluded rows. No rate or return formula changed.
- **P1 — Tax input invariants were incomplete.** `AssetTaxCharacteristics` accepted negative or greater-than-one income fractions if they summed to one, and accepted MERs at/above `0.10` or non-finite values. It now requires finite income fractions in `[0, 1]`, their existing sum-to-one condition, a finite non-negative dividend yield, and a finite decimal MER in `[0, 0.10)`. This tightens validation only; tax calculations are unchanged.
- **P1 — Streamlit test path was runner-dependent.** The AppTest now resolves the dashboard script from `__file__`, fixing the observed CI path failure without changing app behavior.
- **P2 — Fresh developer setup omitted its declared dev extra.** `make install` now installs `--extra dev`; the lock file required no update.
- **P2 — Test-count documentation was stale.** Updated the count in `docs/architecture.md`.

### Quantitative areas reviewed without changing formulas

- `normalize_weights` validates finite, positive total weights and normalizes to one. Existing behavior was not changed.
- The backtest transaction-cost convention is documented and covered by tests: turnover × (slippage + half the full quoted spread) + per-order commission. It was not changed.
- Metrics use the project's daily annualization convention (252 periods) and have fixed synthetic reference tests. DCA/contribution timing, dividend-return construction, tax-rate assumptions, and optimizer expected-return formulas were not independently rederived in this maintenance patch.

## 3. Fixes implemented

- `src/pysharpe/data/fetcher.py`: enforce both start and end FX coverage and keep timezone-aware date alignment typed and sortable.
- `src/pysharpe/app/data.py`: preserve uncovered leading/trailing price rows for downloaded and cached dashboard data; retain only interior forward-fills.
- `src/pysharpe/analysis/categorization.py`: same boundary-preserving fill policy; normalize on first actual price per instrument.
- `src/pysharpe/optimization/tax_location.py`: reject invalid/non-finite income fractions, yields, and out-of-contract MER inputs.
- `tests/test_fx_adjustment.py`, `tests/test_app_helpers.py`, `tests/test_categorization.py`, `tests/test_tax_location.py`: deterministic regressions for boundary coverage, FX conversion, category normalization, and validation.
- `tests/test_app_streamlit.py`: use an absolute dashboard path for `AppTest`.
- `Makefile`: install the declared `dev` extra during `make install`.
- `docs/architecture.md`: update the stale suite-size statement.
- `MAINTENANCE_REPORT.md`: this audit record.

## 4. Tests and numerical validation

- Regression tests were run before their corresponding fixes and failed on the old behavior (stale end FX, category/UI boundary backfills, and invalid tax inputs).
- Independent synthetic arithmetic checks:
  - USD 100 × FX 1.35 = CAD 135 and USD 100 × FX 1.36 = CAD 136; a later price date after the final FX observation is excluded rather than converted using 1.36.
  - A category price path from 50 to 55 normalizes to 1.00 then 1.10, while dates before inception and after the final observation remain missing.
- Targeted data, FX, category, tax-location, and AppTest regressions pass.
- Final `make install && make check`: **passed**.
  - Ruff check and format: passed.
  - Pyright: **0 errors, 0 warnings**.
  - Full test suite: **1,113 passed, 3 skipped**, 83.86% coverage (75% required).
- `uv run --extra dev mkdocs build --strict`: passed. MkDocs Material printed its upstream MkDocs 2.0 compatibility announcement; it was informational and did not fail the strict build.
- `uv lock --check`: passed.
- `uv build`: passed for sdist and wheel.
- Source guard: `src/pysharpe/` now has zero `.bfill()` or `backfill()` calls.

## 5. Remaining unresolved concerns

1. **MER basis in optimization needs a modeling decision.** The optimizer subtracts configured MER from expected returns (`optimization/sharpe_optimizer.py`), while the standard fetched adjusted-price path and project docs describe observed ETF returns as already net of fund expenses. Whether optimizer input is net or gross is not represented by a sufficiently clear input contract. This may double-count expenses for observed net-of-expense ETF returns. No formula was changed; resolve issue #81 decision D1 with an authoritative data/return-basis definition and independent example first.
2. **Other historical `ffill()` paths need end-coverage review.** `portfolio_optimization.py` and `workflows.py` still forward-fill collated price frames before subsequent calculations. Unlike the dashboard path fixed here, those calls can carry an instrument's last quote through another instrument's later dates. Confirm intended market-calendar semantics and add terminal-gap tests before changing those paths. Forward-fill inside the observed window is retained for calendar alignment; it is not itself a backward-looking fill.
3. **FX interior gaps and provider semantics.** The corrected FX rule uses forward alignment within the observed first/last rate window to accommodate date-calendar differences. It does not distinguish a legitimate holiday from a missing provider observation inside that window. Establish a maximum permitted staleness/calendar policy if that distinction matters to the data source.
4. **Scope and review ownership.** The large pre-existing portfolio analytics changes were not authored by this audit and remain uncommitted. The complete local test suite passes with them present, but that is not a quantitative/design review of every new surface. Do not treat this report as approval to merge that feature work.
5. **Remote state remains open.** Issue #63 is addressed in this local checkout but remains open on GitHub; PR #87 still has its recorded remote test failure until the path fix is applied to that PR. No remote state was changed.
6. **Dependency placement.** The active uncommitted `pyproject.toml` lists `pyright` as a runtime dependency although the `dev` extra already includes it. Confirm that this is intentional before that change is integrated.

## 6. Three recommended next actions

1. Reconcile the stale topic branch with `origin/main` only after preserving/reviewing its existing uncommitted work; apply the absolute-path AppTest fix to the affected Streamlit dependency PR and rerun its remote CI.
2. Resolve the optimizer's gross/net return-basis contract for MER (issue #81) and independently validate one known ETF-return example before changing any expected-return formula.
3. Add synthetic trailing-gap tests for `portfolio_optimization.py` and `workflows.py`, decide the allowed FX staleness policy, and reconcile the guard/documentation sources for issues #63 and #65.
