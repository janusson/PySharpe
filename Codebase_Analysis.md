# PySharpe Codebase Analysis & Recommendations

## Overview
PySharpe is an impressive quantitative finance tool heavily customized for the Canadian investment landscape. Its structural adherence to mathematical rigor (Value Averaging, exact vectorized operations) and its deep awareness of retail investment frictions (withholding taxes, CAD/USD FX fee frictions, superficial loss guardrails) sets it apart from generic portfolio optimizers.

Based on a full scan of the codebase architecture, dependencies, test suite, and module borders, here is an analysis of its current state and concrete, highly-scoped recommendations to improve developer experience (DX), robustness, and maintainability—without ballooning the project into "endless development."

---

## What’s Working Well (Strengths to Preserve)

### 1. Architectural Modularity
The codebase exhibits a strong separation of concerns:
- **`data/`**: Fetching, collation, and linkage (incorporates a neat `DuckDBCachedPriceFetcher`).
- **`optimization/`**: Bayesian estimation, Black-Litterman, HRP, shrinkage estimators, and tax location modeling.
- **`execution/`**: Allocator, ledger, brokerage, cash flow tracking, tax tracking.
- **`validation/`**: Robust logic for testing assumptions (e.g. friction, ledger, resampling).

### 2. High-Quality Test Infrastructure
- With over **1,500 tests running in ~20 seconds** and yielding **88% overall line coverage** across `~9,300` LoC, the testing culture here is elite.
- The `docs/TEST_MAP.md` acts as a developer accelerator.
- Deterministic, zero-network, random-seeded testing requirements ensure no flaky pipeline runs.

### 3. Financial Mechanics Abstraction
Handling multi-account constraints (TFSA, RRSP, FHSA, Non-Reg), tax drags, fractional shares, and strict rules around MER inputs requires deep domain knowledge, all of which are modeled natively rather than bolted on. 

---

## Opportunities for Improvement (Scoped Actionables)

Below are prioritized, bounded recommendations focusing on structural robustness.

### 1. Tighten the Type Safety Guarantee (`pyright` Strict Mode)
**Current State:** 
The project uses `pyright`, but runtime data manipulation with `pandas` often yields high numbers of `Any` or `Unknown` types in data pipelines. This causes edge cases at module boundaries.
**Recommendation:**
- **Scoped Action:** Enable `typeCheckingMode = "strict"` in `pyrightconfig.json` *selectively* for critical infrastructure (e.g., `src/pysharpe/optimization/models.py` and `src/pysharpe/execution/`).
- **DataFrames:** Consider introducing [`pandera`](https://pandera.readthedocs.io/) decorators for runtime DataFrame schema validation at pipeline boundaries (e.g. ensuring `DataFrames` passed into `shrinkage_expected_return` actually contain float columns). *Keep it lightweight: validate at the entrypoint of the optimizer, not every intermediate function.*

### 2. Isolate the Data Provider Dependency (yfinance)
**Current State:** 
The pipeline uses `YFinancePriceFetcher` and patches over inconsistencies using `DuckDBCachedPriceFetcher` and the `linkage.py` logic. `yfinance` is notoriously brittle as Yahoo changes its undocumented API.
**Recommendation:**
- **Scoped Action:** Do *not* build out 5 different data providers right now (that would be endless development). Instead, harden `YFinancePriceFetcher` with a robust backoff/retry decorator using the `tenacity` library. 
- Ensure that `PriceHistoryError` explicitly traps `yfinance`-specific HTTP errors and rate limits, returning clean diagnostic messages to the user ("Yahoo Finance rate limit reached" vs a cryptic stack trace).

### 3. Simplify the CLI Developer Experience (DX)
**Current State:** 
Running the pipeline locally via CLI involves passing several directory paths (`--portfolio-dir`, `--price-dir`, `--export-dir`).
**Recommendation:**
- **Scoped Action:** Introduce a `pysharpe init` command that scaffolds a standard workspace directory structure (creates `portfolios/`, `prices/`, `exports/`, and a `portfolio_config.example.json` in the current working directory). 
- Update `pysharpe optimise` and `rebalance` to automatically default to these relative directories if they exist, eliminating the need to pass massive path flags every time.

### 4. Configuration Schema Validation
**Current State:**
The `AllocationConfig` logic heavily relies on parsing `kwargs` from JSON (e.g., `weight_underweight`, `weight_valuation`).
**Recommendation:**
- **Scoped Action:** Adopt `pydantic` (or standard library `dataclasses` with explicit post-init validation) for `AllocationConfig` and `ExecutionConfig`. 
- This would enforce boundaries instantly (e.g. rejecting an MER of `1.0` when it should be `0.01`) before the data reaches deep into the optimization stack. 

### 5. DuckDB Lifecycle Management
**Current State:**
`DuckDBCachedPriceFetcher` acts as an embedded caching layer.
**Recommendation:**
- **Scoped Action:** Ensure DuckDB handles concurrency/locks gracefully if a user decides to run multiple `pysharpe optimise` jobs in parallel processes. Adding a CLI command to explicitly purge the cache (`pysharpe cache --clear`) would be a great DX win for when users suspect they fetched corrupted upstream data.

---

## Conclusion
PySharpe is a highly mature codebase. Its immediate needs are not new features or complex algorithmic pivots, but rather **defensive programming enhancements**: schema validation, provider fault-tolerance, and streamlining the CLI onboarding path. Implementing `pydantic` configurations and a `pysharpe init` command are low-effort, high-impact targets for the next milestone.