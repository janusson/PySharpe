# PySharpe Convergence Plan

**Date:** 2026-11-28  
**Scope:** Minimal coherent path to make PySharpe an exceptional, local-first portfolio audit and decision-support workspace for technically sophisticated Canadian investors.

---

## 1. Guiding Question

> **"What is the smallest PySharpe that would already be genuinely excellent for a Canadian investor?"**

A Canadian investor does not need a fragile approximation of an institutional quantitative hedge fund. They need a **trustworthy, transparent, local-first portfolio intelligence tool** that answers:
1. **What exactly do I own?** (Decomposed across Canadian vs US wrappers, currency exposure, concentration, and identical holdings).
2. **Where is it held and what are the true costs?** (MER drag, FWT leakage in TFSA/FHSA vs RRSP, taxable drag, and CRA ACB tracking).
3. **How does it compare with simple defensible baselines?** (Against all-in-one Canadian asset allocation ETFs like `XEQT.TO`, `VEQT.TO`, and 1/N).
4. **How should I deploy new savings or rebalance?** (Deterministic Value Averaging contribution plans with whole shares, CAD/USD FX fee accounting, registered room caps, and leftover cash buffers).
5. **What assumptions make this analysis wrong?** (Explicit diagnostics for stale prices, holiday gaps, tax rules, and data provenance).

---

## 2. Prioritization Formula & Ranking

Every proposed task is ranked by:
$$\text{Priority Score} = \frac{\text{Expected User Value} \times \text{Correctness / Risk Reduction}}{\text{Implementation Complexity}}$$
*(Scores on a 1–5 scale; higher score wins)*

| Rank | Task ID | Description | User Value | Risk Reduction | Complexity | Score | Category |
|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **1** | **FIX-1** | Fix room overflow crash (`CRIT-1`) in `allocator.py` | 5 | 5 | 1 | **25.0** | **MUST FIX** |
| **2** | **FIX-2** | Fix silent currency smuggling (`HIGH-1`) in rebalance share rounding | 5 | 5 | 1 | **25.0** | **MUST FIX** |
| **3** | **FIX-3** | Fix Bayes-Stein shrinkage annualization ($252\times$) deflation (`CRIT-3`) | 5 | 5 | 1 | **25.0** | **MUST FIX** |
| **4** | **PROD-1** | Expose `portfolio_xray` as `pysharpe audit` CLI subcommand (`HIGH-15`) | 5 | 4 | 1 | **20.0** | **MUST FIX** |
| **5** | **FIX-4** | Fix MinBTL double-division by 252 (`CRIT-4`) | 4 | 5 | 1 | **20.0** | **MUST FIX** |
| **6** | **DATA-1** | Fix `HistoryLinker` pre-handover truncation (`CRIT-2`) | 4 | 5 | 1 | **20.0** | **MUST FIX** |
| **7** | **ENG-1** | Fix collection-time Pyright gate bug (`HIGH-11`) | 4 | 5 | 1 | **20.0** | **MUST FIX** |
| **8** | **TAX-1** | Fix `AssetLocationEngine.compute_fwt_drag` enum crash (`HIGH-10`) | 4 | 4 | 1 | **16.0** | **MUST FIX** |
| **9** | **DATA-2** | Fix `proxy_map.json` `FETH.TO` FX configuration (`HIGH-7`) | 3 | 5 | 1 | **15.0** | **MUST FIX** |
| **10** | **ENG-2** | Clean CLI exception handling (`HIGH-12`) | 4 | 3 | 1 | **12.0** | **MUST FIX** |
| **11** | **PROD-2** | Deprecate/merge `pysharpe allocate` into `pysharpe rebalance` (`HIGH-14`) | 4 | 3 | 1 | **12.0** | **MUST FIX** |
| **12** | **DOC-1** | Correct README joint-solver & tax claims (`HIGH-13`) | 4 | 3 | 1 | **12.0** | **MUST FIX** |
| **13** | **DATA-3** | Fix `align_fx_rates` holiday calendar reindexing (`HIGH-5`) | 4 | 4 | 2 | **8.0** | **SHOULD FIX** |
| **14** | **STAT-1** | Fix DSR annualization standard error (`HIGH-3`) | 3 | 4 | 2 | **6.0** | **SHOULD FIX** |
| **15** | **DATA-4** | Decouple `apply_fx_conversion` from live network info (`HIGH-8`) | 4 | 4 | 3 | **5.3** | **SHOULD FIX** |
| **16** | **TAX-2** | Track deferred superficial loss additions in ACB (`HIGH-9`) | 4 | 4 | 3 | **5.3** | **SHOULD FIX** |
| **17** | **DATA-5** | Pass bounds to proxy fetchers in `CollationService` (`HIGH-6`) | 3 | 4 | 2 | **6.0** | **SHOULD FIX** |
| **18** | **STAT-2** | Fix `PurgedKFold` temporal lookahead in Fold 0 (`HIGH-4`) | 3 | 4 | 3 | **4.0** | **SHOULD FIX** |
| **19** | **CALC-1** | Fix calendar mismatch listwise dropna in `compute_returns` (`HIGH-2`) | 4 | 4 | 3 | **5.3** | **SHOULD FIX** |
| **20** | **PROD-3** | Surface X-Ray audit in Streamlit Tab 1 (`MED-8`) | 5 | 3 | 3 | **5.0** | **SHOULD FIX** |

---

## 3. The Canonical v1 Workflow

PySharpe v1 focuses on a single, bulletproof, reproducible end-to-end user path:

```
Step 1: INPUT HOLDINGS
  - Load via HoldingsSnapshot CSV or Streamlit input (account, ticker, units, price, currency)

Step 2: VALIDATION & DIAGNOSTICS
  - Verify currency consistency (CAD vs USD)
  - Verify calendar alignment & report data staleness/missing quotes
  - Validate registered room constraints

Step 3: PORTFOLIO AUDIT (X-Ray)
  - Asset concentration analysis
  - Currency exposure (CAD vs USD unhedged)
  - FWT leakage analysis (unrecoverable FWT in TFSA/FHSA vs treaty exemption in RRSP)
  - Identical-property cross-account conflict detection

Step 4: BASELINE COMPARISON
  - Side-by-side risk, return, cost, and asset allocation comparison against:
    * Canadian all-in-one ETF baseline (XEQT.TO / VEQT.TO)
    * Equal-weight 1/N baseline

Step 5: CONTRIBUTION & REBALANCE EXECUTION
  - Value Averaging (60% drift + 40% valuation) cash deployment
  - Registered account room cap enforcement with clean taxable spillover
  - FX conversion on USD-listed assets (including brokerage FX fee modeling)
  - Whole-share rounding with leftover cash buffer preservation

Step 6: REPRODUCIBLE REPORT & EXPORT
  - Plaintext order manifest formatted for broker execution
  - Structured audit summary with explicit assumptions and provenance
```

---

## 4. Phase 1 Gate Decision Board

### MUST FIX (Blockers for v1 Correctness & Trust)
1. **CRIT-1:** Unhandled `DataValidationError` crash in `allocator.py` room overflow.
2. **CRIT-2:** `HistoryLinker` pre-handover target data deletion.
3. **CRIT-3:** Bayes-Stein shrinkage $252\times$ intensity deflation in `expected_returns.py`.
4. **CRIT-4:** MinBTL double-division by 252 in `sample_size.py`.
5. **HIGH-1:** Silent currency smuggling in `rebalance.py` share calculation.
6. **HIGH-7:** `proxy_map.json` missing FX adjustment for `FETH.TO`.
7. **HIGH-10:** `AssetLocationEngine.compute_fwt_drag` enum crash.
8. **HIGH-11:** Pyright gate bypass bug in `tests/conftest.py`.
9. **HIGH-12:** CLI `main()` raw exception traceback leakage.
10. **HIGH-14:** Merge/deprecate `pysharpe allocate` into `pysharpe rebalance`.
11. **HIGH-15:** Expose `portfolio_xray` via `pysharpe audit` CLI subcommand.
12. **HIGH-13:** Correct README claims regarding 2-D joint optimization.

### SHOULD FIX (High-Value Polish for v1)
1. **HIGH-3:** DSR standard error unannualized scaling.
2. **HIGH-5:** `align_fx_rates` continuous calendar forward-fill.
3. **HIGH-6:** Pass date bounds to proxy price downloads in `collation.py`.
4. **HIGH-8:** Decouple `apply_fx_conversion` from live network info calls.
5. **HIGH-9:** Deferred superficial loss tracking in `tax_tracker.py`.
6. **HIGH-2:** Calendar-aware return computation across Canadian/US holidays.
7. **HIGH-4:** `PurgedKFold` temporal lookahead in Fold 0.
8. **MED-8:** Realign Streamlit layout to feature X-Ray and Rebalancing prominently.

### DEFER (Post-v1 Research Backlog)
1. Combinatorial Symmetric Cross-Validation (true CSCV PBO vs rank correlation).
2. GARCH & VAR multi-asset forecasting improvements.
3. PyMC Bayesian MCMC sampling enhancements.
4. Annualized 60-day RRSP temporal contribution room windowing.

### REMOVE / HIDE / ISOLATE
1. Remove `FBTC` from sample portfolio `current_state.csv` (strictly broad-market index ETFs).
2. Hide/deprecate `pysharpe allocate` CLI subcommand (superseded by `pysharpe rebalance`).
3. Isolate Bayesian optimizer behind optional dependency group.

### REJECTED FINDINGS (Do Not Implement)
- **Canada C1 (Superficial loss guardrail rewrite):** Rejected by `@verifier`. Under CRA ITA s. 40(2)(g)(i) and s. 53(1)(f), repurchasing in a taxable account is legal; the loss is deferred to replacement ACB. Blocking non-reg buys breaks legitimate investor rebalancing and existing verified tests.
