# PySharpe Product Coherence Audit

**Author:** `@product`  
**Date:** 2026-11-28  
**Scope:** End-to-end user journey (`INSTALL -> FIRST RUN -> INPUT HOLDINGS -> VALIDATE -> ANALYZE -> COMPARE -> DECIDE -> EXPORT / REPRODUCE`), README promises vs reality, CLI subcommands, Streamlit app, examples, configuration, and Canadian investor fit.

---

## Executive Summary

PySharpe currently suffers from a fundamental product identity split:
1. **The Stated Product (Canadian Investor Execution Tool):** A deterministic, Value Averaging (VA) rebalancer tailored for Canadian retail investors holding broad-market CAD/USD ETFs across TFSA, RRSP, and Non-Registered accounts, modeling Foreign Withholding Tax (FWT) drag, CRA Adjusted Cost Base (ACB), and superficial loss guardrails.
2. **The Exposed Surface (Quant Research Sandbox):** An academic portfolio theory dashboard featuring PyMC Bayesian MCMC sampling, Ledoit-Wolf shrinkage, Markowitz Efficient Frontier curves with risk-tolerance sliders, synthetic constant-rate compound interest curves, and raw price downloads.

Crucially, the features that genuinely solve the Canadian retail investor's problem—`HoldingsSnapshot`, `portfolio_xray` (cross-account tax drag, concentration, currency exposure, identical property detection), whole-share contribution rebalancing across TFSA/RRSP, and multi-currency cash ledger—are either buried in collapsed UI expanders, split into contradictory CLI commands (`allocate` vs `rebalance`), or completely dead-ended (e.g., `portfolio_xray` has 22 passing unit tests but is not called anywhere in `cli.py` or `app.py`).

---

## 1. Trace of the Current User Journey

| Journey Stage | Current Implementation | Friction / Failure Mode |
|---|---|---|
| **INSTALL** | `uv pip install -e ".[all]"` | Installs heavyweight quant packages (PyMC, PyTensor, ArviZ, cvxpy). PyTensor requires a C toolchain or emits fallback warnings. Retail investors just wanting to rebalance 4 ETFs must download compiler toolchains. |
| **FIRST RUN** | `demo.py` & `pysharpe --help` | `demo.py` runs a synthetic 2-asset offline demo disconnected from user holdings. `pysharpe --help` takes 2–5s to run due to top-level `BayesianOptimizer` imports and emits `arviz` migration warnings. |
| **INPUT HOLDINGS** | 6 incompatible schemas across the repo | `data/portfolio/*.csv` (ticker list, no header), `current_state.csv` (`ticker,current_value,target_weight`), `holdings.csv` (`ticker,shares/value`), `snapshot_csv` (`account,ticker,asset_class,units,price,currency`), and Streamlit sidebar text input. |
| **VALIDATE** | Fragmented validation | `rebalance --snapshot-csv` validates currencies and requires `--fx`. `allocate` assumes CAD, ignores prices, and allows ungrounded crypto assets (`FBTC`). |
| **ANALYZE** | Tab 1 in `app.py` & `metrics.py` | Shows Sharpe, Sortino, volatility, cumulative returns. Does **not** run or display `portfolio_xray` (tax drag, identical exposure, currency breakdown). |
| **COMPARE** | Tab 1 vs 1/N baseline | Compares against equal-weight and Max-Sharpe MPT. Does not compare against standard Canadian all-in-one asset allocation ETFs (`XEQT.TO`, `VEQT.TO`). |
| **DECIDE** | `allocate` vs `rebalance` | `allocate` outputs fractional dollars to 4 decimal places (e.g. `$153.8462`) with no share counts. `rebalance` computes whole shares and leftover cash. Having both confuses the user. |
| **EXPORT / REPRODUCE** | Fragmented exports | `optimise` exports to `data/exports/`. `rebalance` prints to stdout with no `--output` flag. Streamlit provides CSV buttons for metrics/weights and rebalance plans. |

---

## 2. Standard-Format Findings

### Finding 1: Phantom "Simultaneous 2-D Asset Location Solver" in README vs Heuristic Drag Layer
- **CLAIM:** README claims a "2-D Asset Location Engine simultaneously solves the asset allocation and the account placement problem across TFSA, RRSP, FHSA, LIRA, RRIF, and Non-Registered accounts", but no joint 2-D optimization solver exists in the codebase.
- **LOCATION:** `README.md:86-94`, `src/pysharpe/optimization/tax_location.py:271-340`, `src/pysharpe/execution/cash_flow_rebalance.py`
- **EVIDENCE:**
  `README.md:88-93`: "Simultaneously solves the asset allocation **and** the account placement problem across TFSA, RRSP, FHSA, LIRA, RRIF, and Non-Registered accounts... so US equities land in the RRSP... while Canadian dividends stay in the TFSA".
  `src/pysharpe/optimization/tax_location.py`: `AssetLocationEngine` only computes scalar drag per asset/account (`compute_fwt_drag`, `compute_income_tax_drag`, `score_account_suitability`).
  `src/pysharpe/execution/cash_flow_rebalance.py`: cash contributions are allocated across accounts using a greedy heuristic loop based on suitabilities and room, not an analytical or convex joint 2-D optimization solver.
- **USER CONSEQUENCE:** Misleads Canadian investors into believing PySharpe runs a mathematical joint global optimizer across all accounts and assets. In reality, target weights are computed independently (or user-supplied), and tax location is a post-hoc heuristic during contribution allocation.
- **REPRODUCTION:** Inspect `src/pysharpe/optimization/tax_location.py` — search for joint solver or convex optimization formulation: none exists.
- **EXISTING TEST COVERAGE:** Tests in `tests/test_tax_location.py` verify scalar tax drag formulas and suitability scoring, not a simultaneous 2-D optimization solver.
- **SEVERITY:** High
- **RECOMMENDED DISPOSITION:** Fix documentation. Accurately describe the engine as a "Tax-Aware Asset Location & Yield Drag Evaluation Layer" that feeds into cash-flow rebalancing.

---

### Finding 2: Contradictory & Broken Contribution Allocation Entrypoints (`pysharpe allocate` vs `pysharpe rebalance`)
- **CLAIM:** PySharpe exposes two competing, contradictory CLI subcommands for cash contribution (`allocate` vs `rebalance`). `pysharpe allocate` produces unusable fractional dollar outputs to 4 decimal places without prices, whole-share rounding, cash conservation, or account support, whereas `pysharpe rebalance` provides full whole-share execution planning.
- **LOCATION:** `src/pysharpe/cli.py:234-317`, `src/pysharpe/cli.py:428-454`, `src/pysharpe/execution/rebalance.py:1870-2093`
- **EVIDENCE:**
  Running `pysharpe allocate --portfolio data/portfolio/current_state.csv --amount 2000` prints:
  ```
  ticker  current_value  target_weight  current_weight  underweight  valuation_score  opportunity_score  recommended_allocation  recommended_weight_increase
  VFV.TO    15,000.0000         0.4000          0.4839      -0.0839           0.5085             0.1534                153.8462                       0.0048
  ...
  ```
  `recommended_allocation` is `$153.8462`. No price lookup occurs, no share counts are computed, no whole-share rounding is performed, no account routing is supported, and a user cannot execute this at a Canadian broker.
  In contrast, `pysharpe rebalance` computes exact whole shares, price multiplied cost, remaining unallocated cash buffer, and multi-account splits.
- **USER CONSEQUENCE:** New users trying the CLI follow `pysharpe allocate` (promoted in `--help` and README line 369) and receive raw unexecutable floating-point dollar numbers, believing PySharpe cannot size real broker orders.
- **REPRODUCTION:**
  `uv run pysharpe allocate --portfolio data/portfolio/current_state.csv --amount 2000`
- **EXISTING TEST COVERAGE:** `tests/test_cli.py` tests that `allocate` exits 0 and prints strings, but tests do not assert that the output is executable or integer-rounded.
- **SEVERITY:** High
- **RECOMMENDED DISPOSITION:** Deprecate/merge `pysharpe allocate` into `pysharpe rebalance`. Establish `pysharpe rebalance` as the sole canonical contribution allocation command.

---

### Finding 3: Dead-Ended Canadian Portfolio Audit Engine (`portfolio_xray` Missing from CLI and Streamlit UI)
- **CLAIM:** `portfolio_xray` provides the most comprehensive Canadian portfolio audit in the repository (concentration, identical property across accounts, CAD/foreign currency split, FWT drag in TFSA/FHSA, and income drag in Non-Reg), but is completely omitted from both the CLI (`cli.py`) and Streamlit application (`app.py`).
- **LOCATION:** `src/pysharpe/analysis/xray.py:1-580`, `src/pysharpe/cli.py`, `app.py`
- **EVIDENCE:**
  Running `grep -rn "portfolio_xray" src/pysharpe/cli.py app.py src/pysharpe/app/` returns 0 hits.
  `portfolio_xray` exists exclusively as a library function covered by unit tests (`tests/test_analysis_xray.py`), but no CLI subcommand (`pysharpe audit` or `pysharpe xray`) exists, and no tab in the Streamlit app displays its flags or drag calculations.
- **USER CONSEQUENCE:** Canadian retail investors using the CLI or GUI cannot access the core value proposition of PySharpe: auditing existing brokerage holdings for FWT tax drag, currency exposure, and identical property conflicts.
- **REPRODUCTION:** Run `uv run pysharpe --help` — notice no audit/xray subcommand. Run `uv run streamlit run app.py` — notice no X-ray tab or display.
- **EXISTING TEST COVERAGE:** Fully covered in `tests/test_analysis_xray.py` (22 passing tests), but has zero integration with user interfaces.
- **SEVERITY:** High
- **RECOMMENDED DISPOSITION:** Promote `portfolio_xray` to a first-class citizen: add a `pysharpe audit` CLI subcommand that accepts `--snapshot-csv`, and integrate X-ray diagnostics directly into the primary dashboard tab.

---

### Finding 4: Streamlit UI Misaligns with Canadian Investor Journey (Core Rebalancing Buried in Expander)
- **CLAIM:** Streamlit `app.py` is architected as an academic MPT sandbox (Tab 1: Metrics & Comparison, Tab 2: Efficient Frontier, Tab 3: Constant-Rate DCA, Tab 4: Raw Logs) where the actual Canadian investor execution tool (`render_execution_tab`) is buried inside a collapsed expander at the bottom of Tab 1.
- **LOCATION:** `app.py:654-659`, `app.py:787-804`, `src/pysharpe/app/rebalance_ui.py:400-450`
- **EVIDENCE:**
  In `app.py` lines 654-659:
  ```python
  with st.expander("Portfolio Backtesting", expanded=False):
      render_backtest_tab(cast(pd.DataFrame, controls["data"]))
  with st.expander("Execution & Rebalancing", expanded=False):
      render_execution_tab(price_data, default_cash=250.0)
  ```
  Meanwhile, Tab 3 is dedicated to `simulate_dca` (a generic monthly compound-interest formula completely decoupled from portfolio holdings or market data).
  Furthermore, `rebalance_ui.py` lines 400-449 creates a temporary directory and fakes `{portfolio_name}_weights.txt` and `{portfolio_name}_collated.csv` on disk to interface with `build_rebalance_plan`.
- **USER CONSEQUENCE:** An investor seeking to rebalance their Canadian portfolio is greeted by MPT frontiers and synthetic DCA curves, and might never discover that PySharpe can compute their whole-share buy orders.
- **REPRODUCTION:** Launch `uv run streamlit run app.py`. Notice the 4 tabs and that Rebalance is hidden in a collapsed expander below the fold in Tab 1.
- **EXISTING TEST COVERAGE:** Tests in `tests/test_app.py` verify tab rendering and component existence, but accept the legacy 4-tab layout.
- **SEVERITY:** Medium
- **RECOMMENDED DISPOSITION:** Realign the dashboard tabs around the canonical user journey:
  - Tab 1: Portfolio Holdings & Audit (Holdings Snapshot + X-ray)
  - Tab 2: Baseline Comparison & Analytics (vs XEQT/VEQT and 1/N)
  - Tab 3: Contribution & Rebalance Plan (Whole-share orders, cash allocation, leftover banner)
  - Tab 4: Research & Sandbox (Frontier, backtest, historical data)

---

### Finding 5: Outdated Architecture Claims in Public Examples (`canadian_portfolio_reference.py` Denies Package Ledger)
- **CLAIM:** `examples/canadian_portfolio_reference.py` asserts that "The package has no account-level cash ledger, so one is implemented here rather than in src/", directly contradicting `src/pysharpe/execution/ledger.py` which provides a production-grade multi-currency cash ledger (`PortfolioLedger`).
- **LOCATION:** `examples/canadian_portfolio_reference.py:8-10`, `src/pysharpe/execution/ledger.py:1-50`
- **EVIDENCE:**
  `examples/canadian_portfolio_reference.py` lines 8-10:
  ```python
  # The package has no account-level cash ledger, so one is implemented here
  # rather than in src/: the example is meant to be read end to end, and its
  # only borrowed implementation detail is the CRA pooled ACB ledger.
  ```
  `src/pysharpe/execution/ledger.py` lines 1-25:
  ```python
  """Multi-currency Canadian portfolio ledger and accounting reconciliation.
  Provides a deterministic, append-and-replay transaction ledger for Canadian
  multi-account portfolios holding CAD and USD cash balances..."""
  ```
- **USER CONSEQUENCE:** Users and downstream developers reading the examples conclude that PySharpe cannot track cash balances across Canadian accounts and write redundant local ledgers.
- **REPRODUCTION:** Read `examples/canadian_portfolio_reference.py` lines 8-10.
- **EXISTING TEST COVERAGE:** None guarding documentation consistency.
- **SEVERITY:** Medium
- **RECOMMENDED DISPOSITION:** Update `examples/canadian_portfolio_reference.py` to use `PortfolioLedger` from `pysharpe.execution.ledger`, or update its docstring to clarify that `PortfolioLedger` now exists in `src/pysharpe/execution/ledger.py`.

---

### Finding 6: Prohibited Asset Class (Cryptocurrency `FBTC`) in Sample Data Violating Project Mandate
- **CLAIM:** `data/portfolio/current_state.csv` includes `FBTC` (Fidelity Bitcoin ETF), violating the project's strict mandate to focus exclusively on broad-market index ETFs, and causes `NaN` valuation outputs in opportunity scoring.
- **LOCATION:** `data/portfolio/current_state.csv:4`, `AGENTS.md:52-53`
- **EVIDENCE:**
  `AGENTS.md:52`: "Asset Universe: The tool is explicitly tuned for broad-market, CAD-denominated index ETFs (e.g., VFV, VDY, QQC). Do not introduce single-stock idiosyncratic volatility models...".
  `data/portfolio/current_state.csv`:
  ```csv
  ticker,current_value,target_weight,pe_ratio,pb_ratio,div_yield,momentum_6m
  VFV.TO,15000.0,0.40,22.0,3.5,0.015,0.10
  VMO.TO,5000.0,0.20,18.0,1.2,0.055,0.03
  FBTC,8000.0,0.25,,,0.0,0.50
  INAI.TO,3000.0,0.15,35.0,6.0,0.0,0.20
  ```
  When evaluated by `score_opportunities`, missing PE and PB for FBTC produce ungrounded valuation scores.
- **USER CONSEQUENCE:** Contaminates sample portfolio data with crypto assets, setting an incorrect user expectation and generating NaN valuation scores.
- **REPRODUCTION:** Run `uv run pysharpe allocate --portfolio data/portfolio/current_state.csv --amount 2000`. Note FBTC valuation score.
- **EXISTING TEST COVERAGE:** Tested in `tests/test_cli.py` using `current_state.csv`.
- **SEVERITY:** Low
- **RECOMMENDED DISPOSITION:** Replace `FBTC` with a canonical Canadian index ETF (e.g. `XIC.TO` or `VIU.TO`) in `data/portfolio/current_state.csv`.

---

### Finding 7: Heavy Bayesian Dependency Chain Causes CLI Startup Latency and Font-Cache Failures
- **CLAIM:** `src/pysharpe/cli.py` unconditionally imports `BayesianOptimizer` at module level, forcing heavy imports of PyMC, ArviZ, Matplotlib, and PyTensor for every single CLI invocation (even `pysharpe --help` or `pysharpe rebalance`), causing 2–5+ second startup latency and font-cache write errors in restricted environments.
- **LOCATION:** `src/pysharpe/cli.py:24`, `src/pysharpe/cli.py:80-84`
- **EVIDENCE:**
  `src/pysharpe/cli.py` line 24:
  `from pysharpe.optimization.bayesian import BayesianOptimizer`
  Running `pysharpe --help` triggers:
  ```
  /Users/ericjanusson/.venv/lib/python3.12/site-packages/arviz/__init__.py:110: MigrationWarning: arviz.InferenceData is no longer available on the arviz package...
  Matplotlib is building the font cache...
  ```
  and takes >2.1 seconds on local hardware (and >5s in sandboxes).
- **USER CONSEQUENCE:** Running quick terminal commands feels sluggish and emits noisy, confusing warnings about `arviz` and matplotlib font caches.
- **REPRODUCTION:** Run `uv run python -c "import time; t0 = time.time(); import pysharpe.cli; print(f'cli import: {time.time()-t0:.2f}s')"`
- **EXISTING TEST COVERAGE:** None for CLI import latency.
- **SEVERITY:** Low
- **RECOMMENDED DISPOSITION:** Defer `from pysharpe.optimization.bayesian import BayesianOptimizer` inside `_handle_optimise()`.

---

## 3. The Canonical v1 Workflow

PySharpe must recommend and enforce **exactly ONE canonical workflow**:

```mermaid
flowchart LR
    A["1. HOLDINGS\n(Snapshot CSV)"] --> B["2. VALIDATION\n(Integrity & FX)"]
    B --> C["3. PORTFOLIO AUDIT\n(X-Ray & Tax Drag)"]
    C --> D["4. BASELINE COMP\n(vs XEQT/VEQT & 1/N)"]
    D --> E["5. TAX ASSUMPTIONS\n(TFSA/RRSP/Non-Reg)"]
    E --> F["6. CONTRIBUTION PLAN\n(VA Whole Shares)"]
    F --> G["7. REPRODUCIBLE REPORT\n(Orders & Leftover Cash)"]
```

### Stage 1: HOLDINGS (Brokerage Ingestion)
- **Contract:** Unified ingestion via `HoldingsSnapshot` (`account, ticker, units, price, currency` with optional cash balances).
- **CLI:** `pysharpe rebalance --snapshot-csv <path>`
- **GUI:** Primary upload dropzone on Tab 1 with structured column validation.

### Stage 2: VALIDATION (Integrity & Currency Guardrails)
- Verifies ticker symbols, ensures positive units and finite prices.
- Enforces explicit exchange rates for non-CAD holdings (`--fx USD=1.35`); no silent forward/backfills.
- Validates cash balances (negative cash prohibited unless explicit margin permitted).

### Stage 3: PORTFOLIO AUDIT (Portfolio X-Ray)
- Invokes `portfolio_xray(snapshot)`:
  - **Identical Exposure:** Flags identical index bets across accounts (e.g., VFV in TFSA vs VOO in RRSP).
  - **Concentration:** Reports largest holding and effective number of holdings (Herfindahl).
  - **Currency Split:** Calculates net CAD vs foreign currency exposure in CAD equivalent.
  - **Tax Location Drag:** Quantifies annual FWT drag in TFSA/FHSA (in bps) and taxable income drag in Non-Reg.

### Stage 4: BASELINE COMPARISON
- Compares user portfolio risk/return and MER against:
  - 1/N equal-weight baseline
  - Canadian asset allocation all-in-one ETF benchmark (`XEQT.TO` or `VEQT.TO`)
- Displays metrics: Annualized return, volatility, Sharpe, Sortino, Max Drawdown, and weighted average MER.

### Stage 5: ACCOUNT & TAX ASSUMPTIONS
- Inputs:
  - Fresh capital deployment amount ($ CAD)
  - Target allocation weights (from asset allocation model or user policy)
  - Investor tax profile (marginal tax rate) and account registrations (TFSA, RRSP, Non-Reg)
  - Execution mode: Whole shares (default, `allow_fractional=False`) or fractional shares.

### Stage 6: CONTRIBUTION OR REBALANCE PLAN
- Invokes `build_rebalance_plan` using the Value Averaging engine:
  - Scores assets based on 60% path drift + 40% valuation/mean-reversion.
  - Incorporates tax-suitability adjustments from `AssetLocationEngine`.
  - Sizes orders to whole units, accounts for brokerage commissions and slippage.
  - Computes remaining unallocated cash buffer.

### Stage 7: REPRODUCIBLE REPORT
- Outputs actionable, unambiguous broker buy instructions:
  - Account, Ticker, Buy Units, Execution Price, Total Spend.
  - Clear leftover cash banner.
  - Before vs After allocation weights vs Target weights.
  - Exportable to CSV / JSON / Markdown summary.
