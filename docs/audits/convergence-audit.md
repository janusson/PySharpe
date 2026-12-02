# PySharpe Forensic Convergence Audit

**Date:** 2026-11-28  
**Branch:** `audit/canadian-investor-convergence`  
**Baseline Git State:** Working tree based on `origin/main` at `4211047`  
**Baseline Verification Status:**
- `ruff check .` & `ruff format --check .`: Passed (0 errors, 1,122 files clean)
- `pyright --warnings src/`: Passed (0 errors, 0 warnings, 0 informations)
- `pytest`: Passed (1,498 passed, 3 skipped, 86 warnings in 14.18s)
- `mkdocs build --strict`: Passed (0 warnings)

---

## 1. Executive Conclusion

PySharpe possesses exceptional mathematical and financial foundations—including high-performance vectorized metric routines, robust CRA Adjusted Cost Base (ACB) arithmetic, rigorous look-through tax-drag models, and sophisticated cross-validation protocols.

However, the forensic audit revealed a severe **identity split and correctness divide**:
1. **Critical Quantitative & Statistical Errors:** Bayes-Stein expected-return shrinkage intensity is deflated by ~130× due to dimensional inconsistency, rendering the repository's default return model a dead no-op. The Minimum Backtest Length (`calculate_min_btl`) formula double-divides variance by 252, certifying 4 trading days as statistically sufficient for institutional validation. Standard error in the Deflated Sharpe Ratio (`compute_dsr`) omits annualization, inflating z-scores by 15.9×.
2. **Critical Canadian Execution & Currency Smuggling:** Multi-currency rebalancing divides USD share prices directly into CAD cash without FX conversion, causing order sizing to overrun available budgets by 30–40%. A room overflow exception in `allocate_contribution` crashes with an uncaught `DataValidationError`.
3. **Data Integrity & Temporal Leakage:** `HistoryLinker` silently deletes pre-handover target price history when proxy data begins after target inception. `align_fx_rates` drops intermediate FX quotes across target exchange holidays, fabricating stale FX quotes.
4. **Product Coherence & Buried Value:** The product's most valuable Canadian retail feature—`portfolio_xray` (cross-account FWT drag in TFSA/FHSA vs RRSP, currency exposure, concentration, and identical ETF detection)—has 22 passing tests but is completely absent from CLI and GUI. Meanwhile, the Streamlit app buries whole-share rebalancing in a collapsed expander below the fold, giving pride of place to an academic MPT sandbox and a synthetic constant-rate compound interest formula.

The repository must converge into a focused, local-first portfolio audit and decision-support workspace for technically sophisticated Canadian investors.

---

## 2. What PySharpe Actually Is Today

PySharpe today is a hybrid consisting of three distinct layers:
- **Layer A (The Canadian Retail Portfolio Engine):** A deterministic Value Averaging (VA) contribution allocator (`allocator.py`), multi-account whole-share rebalancing logic (`rebalance.py`), CRA ACB transaction tracking (`tax_tracker.py`), and a rich multi-account portfolio audit module (`xray.py`).
- **Layer B (The Quantitative Research Sandbox):** An academic sandbox wrapping PyPortfolioOpt, PyMC Bayesian MCMC sampling, Ledoit-Wolf shrinkage, GARCH/VAR volatility forecasting, and Combinatorial Purged Cross-Validation.
- **Layer C (The User-Facing Layer):** A 5-subcommand CLI (`cli.py`), a 4-tab Streamlit dashboard (`app.py`), and a standalone offline demo (`demo.py`).

The primary architectural defect is that Layer B dominates the presentation and documentation, while Layer A (the actual core value proposition) is fragmented, partially disconnected, or exposed through contradictory CLI commands (`allocate` vs `rebalance`).

---

## 3. Baseline Verification Results

All existing gates were executed prior to code modifications:
- `uv run ruff check .`: Clean.
- `uv run ruff format --check .`: Clean.
- `uv run pyright --warnings src/`: 0 errors, 0 warnings.
- `uv run pytest`: 1,498 passed, 3 skipped, 86 warnings.
- `uv run mkdocs build --strict`: Clean.

---

## 4. Verified Strengths

1. **Vectorized Metrics Engine (`metrics.py`):** High-performance, exact vectorized computation of arithmetic and geometric Sharpe ratios, Sortino ratios with a single Minimum Acceptable Return (MAR), Calmar ratios, and maximum drawdown.
2. **CRA ACB Ledger & Tracking (`execution/tax_tracker.py`, `guardrails/tax_compliance.py`):** Precise adherence to CRA ITA s. 47(1) weighted-average cost basis accounting, accounting for buy commissions and return-of-capital (ROC).
3. **Look-Through Portfolio X-Ray (`analysis/xray.py`):** Thorough decomposition of multi-account holdings across currency exposure, concentration risk, FWT leakage (unrecoverable fund-level FWT in TFSA/FHSA vs treaty-exempt US-domiciled ETFs in RRSP), and identical-property conflicts.
4. **Strict Typing & Engineering Standards:** Pyright in standard mode with fatal warnings across library and UI modules; extensive synthetic test fixtures with fixed seeds.

---

## 5. Critical Findings

### CRIT-1: Unhandled `DataValidationError` Crash in `_append_overflow_row` on Room Overflow
- **STATUS:** VERIFIED
- **SEVERITY:** Critical
- **OWNER:** `@redteam` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/execution/allocator.py:555-573`, `src/pysharpe/optimization/tax_location.py:378-380`
- **CLAIM:** When a registered account contribution exceeds available room, `allocate_contribution` attempts to re-score the overflow row for `NON_REG` via `engine.compute_tax_efficiency_score`. Because `AssetTaxCharacteristics` defaults `distribution_yield=None`, `compute_income_tax_drag` raises `DataValidationError`. `allocator.py` only catches `(ValueError, KeyError)`, allowing `DataValidationError` to escape and crash the allocation pipeline.
- **EVIDENCE:**
  ```python
  # tax_location.py:378
  if characteristics.distribution_yield is None:
      raise DataValidationError(
          f"Asset '{characteristics.ticker}' missing distribution_yield..."
      )
  ```
  ```python
  # allocator.py:568
  except (ValueError, KeyError):
      tax_score = 0.5
  ```
- **USER CONSEQUENCE:** Any retail investor with a modest contribution room in TFSA/RRSP attempting to allocate cash encounters a hard pipeline crash instead of clean overflow to a taxable account.
- **REPRODUCTION:**
  ```python
  from pysharpe.config import AccountType
  from pysharpe.execution.allocator import (
      AllocationConfig,
      allocate_contribution,
      score_opportunities,
  )
  from pysharpe.optimization.tax_location import AssetTaxCharacteristics
  import pandas as pd

  df = pd.DataFrame(
      [
          {
              "ticker": "VFV.TO",
              "current_value": 5000.0,
              "target_weight": 1.0,
              "target_account": "TFSA",
          }
      ]
  )
  cfg = AllocationConfig(
      available_contribution_room={AccountType.TFSA: 100.0},
      asset_characteristics={
          "VFV.TO": AssetTaxCharacteristics("VFV.TO", dividend_yield=0.015)
      },
  )
  allocate_contribution(
      score_opportunities(df, cfg), contribution_dollars=1000.0, config=cfg
  )
  # Raises DataValidationError: Asset 'VFV.TO' missing distribution_yield
  ```
- **TEST COVERAGE:** `tests/test_2d_allocation.py` passed `distribution_yield` explicitly in test fixtures, masking the default `None` behavior.
- **DISPOSITION:** Fix. Catch `(ValueError, KeyError, DataValidationError)` and handle `distribution_yield=None` gracefully.

---

### CRIT-2: `HistoryLinker` Silently Truncates Target History Prior to Proxy Inception
- **STATUS:** VERIFIED
- **SEVERITY:** Critical
- **OWNER:** `@temporal-data` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/data/linkage.py:381-401`
- **CLAIM:** `HistoryLinker.get_stitched_series` sets handover date $t_0 = \text{common\_dates.min()}$. If proxy data begins after target data (e.g. target inception 2015, proxy begins 2018), `target_portion` ($\ge t_0$) drops all 2015–2018 target history, silently discarding real historical data.
- **EVIDENCE:**
  ```python
  # linkage.py:381
  t0 = common_dates.min()
  proxy_portion = aligned_proxy.loc[aligned_proxy.index < t0]
  target_portion = aligned_target.loc[aligned_target.index >= t0]
  ```
- **USER CONSEQUENCE:** Stitching an ETF with a late proxy silently truncates the primary asset's earliest and most valuable historical return history without warning.
- **REPRODUCTION:** Pass a target series spanning 2015–2020 and a proxy series spanning 2018–2020 to `get_stitched_series`. The resulting series starts in 2018 instead of 2015.
- **TEST COVERAGE:** Existing tests in `tests/test_data_linkage.py` only tested scenarios where the proxy predated the target.
- **DISPOSITION:** Fix. Set $t_0 = \text{target\_series.index.min()}$ and return the unchanged target series whenever the proxy does not precede the target.

---

### CRIT-3: Bayes-Stein Shrinkage Intensity Deflated by ~130× Due to Dimensional Inconsistency
- **STATUS:** VERIFIED
- **SEVERITY:** Critical
- **OWNER:** `@quant` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/optimization/expected_returns.py:112-120`
- **CLAIM:** Bayes-Stein shrinkage intensity ($\phi$) is deflated by a factor of 252 (annualization factor) because the annualized Mahalanobis distance ($\delta^2_{\text{ann}} = 252 \times \delta^2_{\text{daily}}$) is multiplied by the daily observation count $T$. Shrinkage becomes a complete no-op ($\phi \approx 0$).
- **EVIDENCE:**
  ```python
  deviation = mu_sample - mu_grand
  delta_sq = float(deviation @ inv_cov @ deviation)  # Annualized, scales with 252
  phi = (n_assets + 2) / ((n_assets + 2) + n_periods * delta_sq)  # Multiplied by T_daily
  ```
  In Jorion (1986), the sample size $T$ scales with the daily precision of the mean vector. Multiplying $T_{\text{daily}}$ by $\delta^2_{\text{ann}}$ inflates the denominator by 252, driving $\phi \to 0$.
- **USER CONSEQUENCE:** PySharpe's default expected-return model (Bayes-Stein shrinkage) produces raw historical sample means instead of shrunk returns, causing portfolio optimization to overfit to historical noise.
- **REPRODUCTION:**
  ```python
  import numpy as np, pandas as pd
  from pysharpe.optimization.expected_returns import shrinkage_expected_return

  np.random.seed(42)
  T = 500
  prices = pd.DataFrame(
      100 * np.cumprod(1 + np.random.normal(0.0004, 0.01, (T, 3)), axis=0),
      columns=["A", "B", "C"],
  )
  # Computed phi is 0.0038 vs theoretical daily phi 0.4903 (128.9x deflation)
  ```
- **TEST COVERAGE:** `tests/test_portfolio_optimization.py` only asserted that shrunk variance $\le$ raw variance, which passes trivially for any $\phi > 0$.
- **DISPOSITION:** Fix. Calculate $\delta^2$ from daily parameters or scale $T$ by $252$.

---

### CRIT-4: Minimum Backtest Length (`calculate_min_btl`) Double-Divides Variance by 252
- **STATUS:** VERIFIED
- **SEVERITY:** Critical
- **OWNER:** `@quant` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/validation/sample_size.py:217-227, 327`
- **CLAIM:** `calculate_min_btl` divides variance by 252 twice, returning 4.1 trading days instead of 4.06 years for a strategy with Sharpe ratio 1.0 vs benchmark 0.0.
- **EVIDENCE:**
  ```python
  variance_per_obs = (
      1.0 + 0.5 * sharpe**2 - skewness * sharpe + (excess_kurtosis / 4.0) * sharpe**2
  )
  variance_per_year = variance_per_obs / periods_per_year  # First division by 252
  se_per_sqrt_year = math.sqrt(variance_per_year)
  min_btl = (
      z_crit * se_per_sqrt_year / sharpe_diff
  ) ** 2  # Squared: second division by 252
  ```
  In Bailey & López de Prado (2014) eq (12), $(z / \Delta\text{SR}_{\text{ann}})^2 \times \text{Var}$ directly yields the required sample size in years.
- **USER CONSEQUENCE:** Backtest validation gates certify severely under-sampled backtests (4 trading days) as statistically robust.
- **REPRODUCTION:**
  ```python
  from pysharpe.validation.sample_size import calculate_min_btl

  btl = calculate_min_btl(1.0, 0.0, 0.0, 0.0, 1)
  print(btl * 252)  # Prints 4.06 trading days!
  ```
- **TEST COVERAGE:** `tests/test_sample_size.py` tested directional monotonicity only, never verifying analytical magnitude.
- **DISPOSITION:** Fix. Remove redundant division by `periods_per_year`.

---

## 6. High Findings

### HIGH-1: Silent Currency Smuggling in `build_rebalance_plan` & `_apply_fx_and_share_rounding`
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@redteam` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/execution/rebalance.py:980, 1156-1175`
- **CLAIM:** When allocating CAD cash to a US-denominated holding (e.g. VOO @ $500 USD), `_apply_fx_and_share_rounding` divides CAD cash directly by the USD share price without applying FX conversion.
- **EVIDENCE:**
  ```python
  share_price = float(row.get("latest_price", 0.0))
  # row["recommended_allocation"] is CAD; share_price is USD!
  recommended_shares = math.floor(avail_dollars / share_price)
  ```
  For $5,000 CAD allocated to VOO @ $500 USD (exchange rate 1.40 CAD/USD), it orders $\lfloor 5000 / 500 \rfloor = 10$ shares. 10 shares @ $500 USD cost $5,000 USD = $7,000 CAD, exceeding the investor's budget by $2,000 CAD.
- **USER CONSEQUENCE:** Investors following PySharpe rebalance plans overdraw their brokerage accounts or incur margin interest.
- **DISPOSITION:** Fix. Multiply USD price by CAD/USD exchange rate to obtain CAD share cost before integer division.

---

### HIGH-2: TSX/NYSE Exchange Calendar Mismatch Destroys Return History via Listwise `dropna()`
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@redteam` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/metrics.py:80-104`, `src/pysharpe/analysis/backtest_engine.py:113`
- **CLAIM:** Mixing Canadian-listed ETFs (e.g. VFV.TO) and US-listed ETFs (e.g. VOO) in `compute_returns()` causes listwise `.dropna()` to eliminate both the holiday date and the subsequent trading day. A week with one Canadian holiday (Canada Day) and one US holiday (July 4) loses 4 out of 5 trading days.
- **EVIDENCE:** `pct_change(fill_method=None)` generates `NaN` on the holiday and `NaN` on the following day (because $P_{t-1}$ is missing). A subsequent `.dropna()` drops both days.
- **USER CONSEQUENCE:** Backtesting or optimizing a mixed CAD/USD portfolio discards up to 20–40% of legitimate trading observations across holiday seasons.
- **DISPOSITION:** Fix. Align asset series using calendar-aware forward-fill marks on non-trading days prior to computing returns, or use pairwise covariance estimators.

---

### HIGH-3: Standard Error in `compute_dsr` Omits Annualization Scaling
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@quant` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/validation/metrics.py:188-205`
- **CLAIM:** `compute_dsr` computes the standard error of an annualized Sharpe ratio using daily sample size $T_{\text{daily}}$ without annualization scaling, deflating the standard error by $\sqrt{252} \approx 15.9\times$ and corrupting Deflated Sharpe Ratios.
- **EVIDENCE:** `variance = (1.0 - skew * sr_adj + (excess_kurtosis / 4.0) * sr_adj**2) / (t_obs - 1)`. When `sr_adj` is annualized, the variance formula requires dividing by $T_{\text{years}} = T_{\text{daily}} / 252$.
- **USER CONSEQUENCE:** Deflated Sharpe Ratios are severely distorted (e.g. 0.000099 instead of 0.408), rejecting legitimate strategies.
- **DISPOSITION:** Fix. Scale $t_{\text{obs}}$ to years or scale daily variance appropriately.

---

### HIGH-4: `PurgedKFold` Fold 0 Suffers from Future Lookahead; Subsequent Folds Discard Post-Test Data
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@quant` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/validation/resampling.py:882-901`
- **CLAIM:** In `PurgedKFold`, Fold 0 sets its training indices to the future partition $[t_{\text{test\_end}} + \text{embargo} + 1, n - 1]$, creating temporal inversion. Folds 1..K-1 discard all post-test data, starving early folds.
- **USER CONSEQUENCE:** Cross-validation estimates are statistically invalid and biased.
- **DISPOSITION:** Fix. Implement canonical Combinatorial Purged Cross-Validation (CPCV) or chronological expanding/rolling walk-forward folds without lookahead.

---

### HIGH-5: `align_fx_rates` Drops Intermediate FX Quotes via Premature Reindexing
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@temporal-data` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/data/fetcher.py:41-44`
- **CLAIM:** `aligned = fx_series.reindex(target_index).ffill(...)`. Reindexing before `.ffill()` drops FX rates that occurred on dates when the target exchange was closed, propagating stale rates or triggering false staleness rejections.
- **USER CONSEQUENCE:** False FX staleness warnings or rejected data downloads for legitimate holiday sequences.
- **DISPOSITION:** Fix. Union dates, forward-fill FX rates on the continuous calendar, then reindex to target dates.

---

### HIGH-6: `download_portfolio_prices` Hardcodes Proxy Dates and Leaks Future Data
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@temporal-data` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/data/collation.py:172-195`, `src/pysharpe/data/linkage.py:286-300`
- **CLAIM:** Caller `history_kwargs` (`start`, `end`, `period`) are ignored for proxy-mapped tickers; proxy prices are fetched from hardcoded `proxy_config.start_date` to wall-clock today, leaking future prices into historical backtests.
- **USER CONSEQUENCE:** Backtests using historical proxies look ahead to the current date.
- **DISPOSITION:** Fix. Pass caller bounds to proxy fetchers and clip proxy history to $[start, end]$.

---

### HIGH-7: `proxy_map.json` Invalid FX Configuration for `FETH.TO`
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@temporal-data` (Verified by `@verifier`)
- **LOCATION:** `proxy_map.json:86-92`
- **CLAIM:** `FETH.TO` (CAD TSX ETF) has `fx_adjust: false` and `is_cad_denominated: false` against USD proxy `ETH-USD`, equating $1 USD to $1 CAD (30–40% pricing error).
- **USER CONSEQUENCE:** Spliced historical price levels for FETH are corrupted.
- **DISPOSITION:** Fix. Correct `proxy_map.json` entry to `fx_adjust: true`, `is_cad_denominated: true`.

---

### HIGH-8: `apply_fx_conversion` Makes Live Network Calls and Silently Defaults to CAD
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@temporal-data` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/data/fetcher.py:110-124`
- **CLAIM:** `apply_fx_conversion` calls `yf.Ticker(ticker).info`. In offline environments or on network failure, currency defaults silently to CAD without converting USD ETFs (VOO, QQQ).
- **USER CONSEQUENCE:** Offline analysis silently corrupts USD-denominated assets by treating them as CAD.
- **DISPOSITION:** Fix. Decouple currency resolution from live network calls; use explicit symbol conventions (`.TO` -> CAD, otherwise USD) or local portfolio metadata.

---

### HIGH-9: ACB Trackers Do Not Record Deferred Superficial Losses under CRA ITA s. 53(1)(f)
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@canada` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/guardrails/tax_compliance.py:281`, `src/pysharpe/execution/tax_tracker.py:100`
- **CLAIM:** When a superficial loss occurs in a non-registered account, the CRA legally mandates that the disallowed loss be added to the ACB of the replacement property (ITA s. 53(1)(f)). Neither `ACBTracker` adds this deferred loss, understating the investor's ACB and subjecting them to double taxation.
- **USER CONSEQUENCE:** Retail investors following PySharpe's ACB calculations pay excess capital gains tax on subsequent sales.
- **DISPOSITION:** Fix. Track disallowed superficial losses and add them to the replacement position's ACB.

---

### HIGH-10: `AssetLocationEngine.compute_fwt_drag` Crashes on `AccountType` Enum
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@canada` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/optimization/tax_location.py:93-115, 320`
- **CLAIM:** `_normalize_account` calls `account.upper().strip()` without checking `isinstance(account, AccountType)`, crashing with `AttributeError` when passed a typed enum.
- **USER CONSEQUENCE:** Typed calls to `compute_fwt_drag` crash at runtime.
- **DISPOSITION:** Fix. Handle `AccountType` enum instances in `_normalize_account`.

---

### HIGH-11: Collection-Time Pyright Gate Bypassed on Real Type Errors
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@engineering` (Verified by `@verifier`)
- **LOCATION:** `tests/conftest.py:100, 118-127`
- **CLAIM:** `_run_pyright()` checks `if result.returncode == 0:`. When pyright detects type errors, it exits with returncode 1. The function falls through to `return -1, -1, detail`, which pytest treats as an execution failure and issues a soft warning instead of failing the suite.
- **USER CONSEQUENCE:** Type regressions pass pytest completely undetected.
- **DISPOSITION:** Fix. Parse JSON summary whenever `result.returncode in (0, 1)`.

---

### HIGH-12: CLI `main()` Leaks Raw Tracebacks on Standard Python Exceptions
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@engineering` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/cli.py:653-656`
- **CLAIM:** `src/pysharpe/cli.py:main` catches only `PySharpeError`, letting `ValueError`, `KeyError`, and `FileNotFoundError` print raw stack traces to stderr.
- **USER CONSEQUENCE:** Poor CLI usability and broken automation scripts.
- **DISPOSITION:** Fix. Catch standard domain and argument exceptions cleanly.

---

### HIGH-13: Overclaims "Simultaneous 2-D Joint Asset Location Solver" in Documentation
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@product` (Verified by `@verifier`)
- **LOCATION:** `README.md:86-94`
- **CLAIM:** README claims a mathematical 2-D joint optimization solver simultaneously places assets and solves target weights across accounts. In reality, weights are solved first, and account placement is a heuristic contribution loop.
- **USER CONSEQUENCE:** Misleads technically sophisticated investors regarding the optimization methodology.
- **DISPOSITION:** Fix. Reclassify in README and docs as a "Tax-Aware Asset Location & Yield Drag Evaluation Layer".

---

### HIGH-14: Contradictory Contribution Commands (`pysharpe allocate` vs `pysharpe rebalance`)
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@product` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/cli.py:234-317, 428-454`
- **CLAIM:** `pysharpe allocate` prints unexecutable fractional dollars to 4 decimal places (e.g. `$153.8462`) without share prices or whole-share rounding, while `pysharpe rebalance` provides full whole-share order sizing.
- **USER CONSEQUENCE:** Confusing user experience; new users receive unexecutable order plans.
- **DISPOSITION:** Fix. Deprecate/merge `pysharpe allocate` into `pysharpe rebalance`, making `rebalance` the sole canonical execution CLI.

---

### HIGH-15: Dead-Ended Canadian Portfolio Audit Engine (`portfolio_xray` Missing from CLI and GUI)
- **STATUS:** VERIFIED
- **SEVERITY:** High
- **OWNER:** `@product` (Verified by `@verifier`)
- **LOCATION:** `src/pysharpe/analysis/xray.py:1-580`, `cli.py`, `app.py`
- **CLAIM:** `portfolio_xray` computes exact cross-account tax drag, currency exposure, concentration, and identical-property conflicts, but has 0 call sites in CLI or GUI.
- **USER CONSEQUENCE:** Users cannot access PySharpe's most powerful Canadian portfolio audit features without writing custom Python scripts.
- **DISPOSITION:** Fix. Expose `pysharpe audit` in `cli.py` and integrate X-ray diagnostics into Tab 1 of `app.py`.

---

## 7. Medium Findings

1. **MED-1 (`engineering`):** Exception hierarchy fragmentation (`PriceHistoryError` inherits from `RuntimeError` and `ConfigurationError` inherits from `ValueError`, bypassing `PySharpeError`).
2. **MED-2 (`quant`):** `compute_pbo` uses logit of Spearman rank correlation surrogate instead of published CSCV algorithm while citing Bailey & López de Prado (2014).
3. **MED-3 (`quant`):** `max_drawdown_duration` resets streak counter to 0 on interior NaNs, truncating multi-month drawdowns.
4. **MED-4 (`quant`):** `BayesianOptimizer` hardcodes 252 annualization factor regardless of series frequency.
5. **MED-5 (`temporal-data`):** `_cached_collated_prices` applies forward-fill without sorting index chronologically.
6. **MED-6 (`temporal-data`):** `DuckDBCachedPriceFetcher` cache keys omit fetcher kwargs; index timezone mutability.
7. **MED-7 (`temporal-data`):** Ambiguous Total Return vs Unadjusted Price semantics in CSV ingestion.
8. **MED-8 (`product`):** Core rebalancer buried in collapsed expander at bottom of Tab 1 in Streamlit; Tab 3 dedicated to disconnected DCA formula.
9. **MED-9 (`canada`):** Permanent 15% FWT drag penalizes Canadian-wrapped US ETFs in taxable accounts, ignoring T3 Box 34 foreign tax credits under ITA s. 126.
10. **MED-10 (`canada`):** Dual diverging `ACBTracker` implementations (`execution.tax_tracker` vs `guardrails.tax_compliance`).
11. **MED-11 (`canada`):** Identical property equivalence hardcoded across distinct providers (VFV vs ZSP) presented as statutory law rather than internal heuristic.

---

## 8. Low Findings

1. **LOW-1 (`canada`):** Contribution room tracking lacks temporal awareness (Jan 1 tax-year boundary, 60-day RRSP rule).
2. **LOW-2 (`canada`):** TFSA TLH docstring misattributes domestic ITA rules to cross-border tax treaties.
3. **LOW-3 (`quant`):** `WalkForwardBacktester.compare_to_benchmark` deducts initial entry friction from strategy curve at $t=0$ while benchmark starts at $t=0$ friction-free.
4. **LOW-4 (`product`):** FBTC (crypto ETF) in `data/portfolio/current_state.csv` violates project broad-market equity mandate.
5. **LOW-5 (`redteam`):** Silent generation of NON_REG overflow rows when registered room is exhausted (downgraded from High by `@verifier` because PySharpe strictly caps registered accounts and prevents CRA overcontributions).

---

## 9. Blocked & Rejected Findings

- **REJECTED: Canada C1 (Proposed rewrite of `SuperficialLossGuardrail` to block Non-Reg repurchases)**
  - **VERDICT BY `@verifier`:** REJECTED. Under ITA s. 40(2)(g)(i) and s. 53(1)(f), repurchasing identical property in a taxable (Non-Reg) account within 30 days is completely legal. The loss is merely deferred and added to the replacement property's ACB. The guardrail was intentionally designed to block repurchases in *Registered* accounts (where the loss is extinguished forever). Blocking Non-Reg buys would cripple normal taxable portfolio adjustments and break existing test `test_non_reg_buyback_does_not_trigger_guardrail`. The correct fix is **HIGH-9** (tracking deferred losses in ACB), not breaking the guardrail.

---

## 10. Recommended v1 Product Boundary

To converge into an exceptional Canadian-investor research tool, PySharpe v1 should standardize on **exactly ONE canonical workflow**:

```
HOLDINGS (HoldingsSnapshot CSV / Streamlit)
  ↓
VALIDATION & DIAGNOSTICS (currency, calendars, room, provenance)
  ↓
PORTFOLIO AUDIT (X-Ray: FWT drag, identical property, currency, concentration)
  ↓
CANADIAN BASELINE COMPARISON (vs XEQT / VEQT / 1/N)
  ↓
CONTRIBUTION OR REBALANCE PLAN (whole-share orders, multi-account routing, leftover cash buffer)
  ↓
REPRODUCIBLE REPORT (audit summary, order manifest, assumptions, provenance)
```

---

## 11. Explicit Not-For-v1 List

The following features must be quarantined, deferred, or marked experimental:
1. **PyMC Bayesian MCMC Optimizer:** Too heavyweight, requires C compiler/PyTensor toolchains, and introduces slow startup times. Keep isolated under optional extras.
2. **Tactical Momentum & Trend-Following Research:** Keep as separate research scripts; do not expose as primary portfolio recommendations.
3. **GARCH & VAR Time-Series Modeling:** Academic exploratory tools; isolate from primary retail investor journey.
4. **Automated Tax-Loss Harvesting (TLH):** Explicitly prohibited by project charter.
5. **Predictive Machine Learning / Day-Trading Signals:** Strictly prohibited.
