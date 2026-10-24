# PySharpe — improvement plan

**Prepared:** 2026-10-22 · **Checkout:** `chore/share-acb-position` @ `17e1954` (27 commits behind `origin/main`)
**Method:** source reading + independent recomputation (throwaway probe scripts, since removed). Every number below was produced in-session, not copied from the existing 2026-10-02 audit.

---

## 0. Where the platform actually stands

The good news first: the platform is in far better shape than the working tree suggests.

- **The test suite is green.** `1128 passed, 3 skipped` on the current tree (run with a one-line shim — see B1).
- **The new portfolio-analytics engine works end to end.** `pysharpe portfolio import → show` ran against a synthetic book shaped like yours (VFV/VDY/QQC/ZGLD/NVDA/RY/cash, $113,000) and produced correct exposure and fund-cost figures:

  ```
  region:  US 61.95% | CA 21.24% | GOLD 1.77% | Cash 8.85% | UNKNOWN 6.19% | coverage 84.96%
  weighted_mer_known 0.120189%  |  lower bound 0.112743%  |  $127.40/yr  |  known 93.81%
  ```
  The `UNKNOWN` bucket is honest — it's the two direct stocks with no MER on file. The two-MER-figure design (known vs. lower bound) is right, and the `UNKNOWN`/`UNCLASSIFIED` residuals are never silently renormalised. This is a well-built module.

**But the working tree is in a state that should be fixed before anything else is added:**

| Problem | State |
|---|---|
| Uncommitted work | 31 modified + 27 untracked files, ~1,900 insertions, never reviewed as a unit |
| `MassFlow/` and `MSMCP/` | Two **entire other repos cloned inside PySharpe** (4.6M + 3.5M), each with its own `.git`, **not gitignored** |
| Branch divergence | 27 commits behind `origin/main`; `origin/main` has work (trend strategies #105, tactical research #98) this branch lacks |
| Concurrent writers | **Three files changed mid-session** (`acb_pool.py`, `holdings.py`, `frames.py` appeared; `app.py` grew 736→816 lines) |

`git add MassFlow` emits `warning: adding embedded git repository`. One `git add -A` commits two unrelated repos as submodules.

---

## 1. Tier 1 — Correctness bugs that reach your decisions

Ordered by consequence for a portfolio conclusion, not by effort.

### A1. Proxy FX adjustment is applied backwards 🔴 **highest impact**

`src/pysharpe/data/linkage.py:354`

```python
# Multiply proxy price by 1 / USDCAD as requested
proxy_price = proxy_price * (1.0 / fx_price)
```

`USDCAD=X` is **CAD per USD**. Converting a USD-denominated proxy into a CAD series requires multiplying *by* USDCAD — which is exactly what `data/fetcher.py` does. The proxy path divides instead.

Verified arithmetic (USDCAD 1.00 → 1.20, flat USD proxy):

| Convention | Levels | Total return |
|---|---|---|
| repo `× 1/USDCAD` | 100, 90.91, 83.33 | **−16.67%** |
| fetcher `× USDCAD` | 100, 110, 120 | **+20.00%** |

A CAD investor holding a USD asset while CAD weakens **earns** an FX gain. The code books a loss of the same magnitude.

**Why this one matters most:** `proxy_map.json` sets `fx_adjust: true` on **VFV.TO, VDY.TO, QQC.TO, ZGLD.TO** — your core holdings, plus VIU/VEE/VMO/VVL/FCUQ/FCUV. The T0 level normalisation hides the level error but *not* the return error in the pre-inception window. Any Sharpe, volatility, CAGR, or covariance estimated on that stitched history is contaminated.

**Caveat to check first:** the comment says "as requested", so a contrary external spec is conceivable. The fix is to make both paths call one shared function — but confirm the intent before changing behaviour.

### A2. Value-averaging allocator destroys its own account-room cap 🔴

`src/pysharpe/execution/allocator.py:523` calls `_apply_min_allocation(...)` with the default `source_col="raw_allocation"`, which re-derives `recommended_allocation` from the *pre-cap* raw need and overwrites the room-capped values.

Reproduced live (TFSA room capped at $100, contribution $1,000):

```
TFSA room cap        = 100.00
TFSA recommended     = 357.14   ← 3.6× the cap
spillover_allocation = 400.0    ← stale, contradicts the recommended figure
```

The account-routing logic the module exists to perform is destroyed on the final pass. **Reachability:** `allocate_contribution` is called from `rebalance.py:848` and `rebalance.py:998`, but `build_rebalance_plan` never produces a `target_account` column, so today this is *latent in the primary path* while being a *live defect of the public API* — which is exactly what a future multi-account workflow would hit.

### A3. Taxable sell amount double-counts the account share 🟠

`src/pysharpe/execution/cash_flow_rebalance.py:280`

```python
sell_amount = acct_val * (sell_weight / current_w) * frac_in_acct
```

`acct_val` is *already* the account-level value, so applying `frac_in_acct` again squares the discount. Reproduced: asset $1,000 split 60% NON_REG / 40% TFSA, drift 300bps, ceiling 175bps → code returns **$45.00** where the proportional sell is **$75.00**. The sell is undersized by the account fraction, so post-trade drift never reaches the soft ceiling and the reported tax consequence is understated for any ticker held in more than one account.

### A4. Sharpe-maximising optimiser is not reproducible 🟠

`src/pysharpe/optimization/sharpe_optimizer.py:349` — `np.random.random(self._num_vars)` on the **unseeded global RNG**, 10,000 draws, best-of used as the SLSQP start. There is no `seed` field on `SharpeOptimizerConfig`.

Three runs, identical inputs and config:

```
run 0: [0.349752 0.237964 0. 0. 0.150248 0.262036 0. 0.]
run 1: [0.395044 0.193085 0. 0. 0.104956 0.306915 0. 0.]
run 2: [0.238237 0.349550 0. 0. 0.261763 0.150450 0. 0.]
max drift = 11.16 percentage points
```

The same book produces different recommended share counts on every run. A purchase plan that changes between runs is not a plan.

### A5. `max_weight` bounds the wrong thing 🟠

`sharpe_optimizer.py:382` — `bounds = tuple((0.0, self.config.max_weight) for _ in range(self._num_vars))` bounds each **(asset, account) cell**, not each asset. The config docstring says "applied across all accounts for that asset."

Reproduced with `max_weight=0.5` across 2 accounts: per-asset totals came out `[0.5877, 0.0, 0.4123, 0.0]` — **58.8% in one asset against a 50% cap**. In the 2-D path the concentration limit you set is silently ~doubled.

### A6. Head-to-head fund comparison raises on its own data path 🟠

`analysis/comparison.py` → `metrics.cagr` requires a `DatetimeIndex`; `collation.py:81` builds the index with `strftime("%Y-%m-%d")` → **string** index. Reproduced end-to-end through the real `CollationService`:

```
compare_two_funds RAISED: TypeError: Input series must have a DatetimeIndex.
collated index dtype: str
```

The test suite only calls the private `_compute_comparison` with a hand-built `DatetimeIndex`, so the fetch path is untested. The feature is advertised in the README and cannot run.

### A7. Two different "Sharpe ratio" definitions, both on screen 🟡

| Path | Definition | rf |
|---|---|---|
| `metrics.sharpe_ratio` | geometric annualised return ÷ annualised vol | 0.0 |
| `optimization/sharpe_optimizer.py:326` | arithmetic, annualised | 0.025 |
| `portfolio_optimization.py` (PyPortfolioOpt) | arithmetic | 0.02 |
| `app/analytics.py` (shrunk, tax-adjusted) | arithmetic | 0.02 |

Same synthetic series: `metrics.sharpe_ratio = −0.196382` vs arithmetic `−0.122099` — a **60.8%** relative difference. The dashboard shows the historical number next to the shrunk, tax-adjusted one without labelling which is which.

### A8. DSR, MinBTL and "PBO" don't compute the statistics they name 🟡

Verified against the Bailey & López de Prado (2014) formulations, independently recomputed:

**DSR** (`validation/metrics.py`) — code vs paper:

| SR | N | T | code DSR | paper DSR |
|---|---|---|---|---|
| 1.0 | 10 | 1000 | **0.0000** | 0.3021 |
| 2.0 | 10 | 1000 | **0.0195** | 0.3366 |
| 2.5 | 10 | 1000 | **1.0000** | 0.3541 |

Three independent defects: (i) `SR_0` collapses to exactly `√(2 ln N)` whenever `sr_std=1.0` (the default) — the trial-dispersion term cancels; (ii) the SE uses **excess** kurtosis where the paper uses **raw** (`excess/4` vs `(raw−1)/4`, a factor-of-2 error on that term); (iii) the `σ_SR → 0` limit is rejected by validation, so the case the paper treats as the no-dispersion case cannot be expressed. Net effect: the reported DSR is essentially a step function of whether annualised SR exceeds `√(2 ln N) = 2.146` (SR 2.10 → 0.07, SR 2.15 → 0.55, SR 2.30 → 1.00).

**MinBTL** (`validation/sample_size.py`) — code vs published MinTRL:

| SR | code | published | ratio |
|---|---|---|---|
| 1.0 | 0.0161 yr (**4.1 obs**) | 684.3 obs | **169× understated** |
| 0.5 | 0.0483 yr (12.2 obs) | 2730 obs | **224×** |
| 1.5 | 0.0101 yr (2.6 obs) | 305.4 obs | **120×** |

The module answers "is my backtest long enough?" on **four trading days** of data where the published method requires years.

**PBO** (`validation/ledger.py:456-457`) — `pbo = 1/(1+exp(arctanh(ρ)))`. Verified to machine precision: the output is a **deterministic monotone transform of Spearman ρ alone** (0.298935084425 = 0.298935084425 across seeds). The cited statistic is the CSCV frequency over a trial×observation performance matrix; this function never sees one. It is reported to users as "Probability of Backtest Overfitting."

**Reachability:** all three are **public API** (`__init__.py` exports) and **advertised in the README**, but none has a non-test caller in `src/`. The one script that calls `compute_pbo` (`scripts/validate_custom_allocation.py:609`) feeds it one IS/OOS pair per time fold — fold-level rank stability, not selection bias. So this is a *naming-and-contract* problem, not a live-wrong-number problem — which is exactly why it should be fixed deliberately rather than hastily.

---

## 2. Tier 2 — The build gate is not actually a gate 🔴

### B1. The type-safety gate can never fail, and the test suite crashes when it should warn

`tests/conftest.py:110-135` — two independent defects.

**(a) The fatal branch is unreachable.** `_run_pyright()` only parses the JSON when `returncode == 0`, but **pyright exits 1 whenever it reports errors**. Verified: pyright returned 1 with 101 errors in the JSON payload, so the conftest took the `detail` branch and reported "pyright failed to run" — never "pyright found N errors". The `if errors > 0:` block, the only path to `pytest.exit(...)`, is dead code. A real type error can never fail the suite.

**(b) `config.warn` was removed in pytest 8.** The locked pytest is 9.0.3; the installed one is 9.1.1. `pytest.Config.warn` no longer exists. When pyright *does* fail to run, the conftest calls `config.warn(...)` → `AttributeError` inside `pytest_configure` → **INTERNALERROR that aborts the entire session**, not one test.

Reproduced both ways:

```
# (a) with a deliberate type error injected into src/:
rc = 3
INTERNALERROR> AttributeError: 'Config' object has no attribute 'warn'
```

```
# (b) the advertised bypass does not exist:
conftest.py:129 says "Or bypass with: PYSHARPE_SKIP_PYRIGHT=1 pytest ..."
grep across the repo: PYSHARPE_SKIP_PYRIGHT appears ONLY in that message string
                          PYSHARPE_REQUIRE_PYRIGHT is the only var actually read
```

**This is why the suite appears green.** I had to shim `Config.warn` to run the tests at all. On a machine where pyright resolves its interpreter, `make check` may pass — but the type gate is inert either way, and on a machine where it doesn't, `make test` dies with a stack trace instead of a result.

The fix is small: parse the JSON regardless of exit code, and use `warnings.warn` (or a `pytest.Stash`) instead of `config.warn`.

### B2. `pyright` is a runtime dependency, not a dev dependency 🟠

`pyproject.toml:43` lists `pyright>=1.1.411` under `[project] dependencies` **and** at `:65` under the `dev` extra. It ships to every consumer of the package. The MAINTENANCE_REPORT already flagged this; it's still there.

### B3. 329 pyright warnings, concentrated in `execution/rebalance.py` 🟡

With the venv resolved: **0 errors, 329 warnings** — and `make typecheck` runs `pyright --warnings src/`, where warnings are fatal. 141 of the 329 are in `execution/rebalance.py` alone. The CLAUDE.md claim of "0 errors, 0 warnings" no longer holds on the current tree.

### B4. `ruff` is absent from the environment 🔴 (environment, not code)

`make lint` and `make format` invoke `uv run ruff`, and `ruff` is not installed in `.venv` (`No module named ruff`). `uv` itself is present at `/usr/local/bin/uv`. **Fix: `uv sync --extra dev`** — this is the recorded `eric-pairing-protocol` gotcha, not a regression.

---

## 3. Tier 3 — Structural hygiene

### C1. Two whole repos are nested inside PySharpe 🔴

`MassFlow/` (4.6M) and `MSMCP/` (3.5M) are untracked, **not** gitignored, each with its own `.git`. `git add` warns "adding embedded git repository". They arrived as clones of your other projects.

**Fix:** add to `.gitignore` and delete the working copies (the originals live at `~/Programming/MassFlow` and `~/Programming/msmcp`).

### C2. The branch is 27 commits behind `origin/main` 🟠

`origin/main` carries #105 (trend strategies, portfolio overlap analysis) and #98 (tactical research validation) that this branch lacks. Reconciling after reviewing the uncommitted work is the natural order — but the uncommitted work is large and unreviewed, so **review first, reconcile second**.

### C3. Untracked helper scripts in `scripts/` 🟡

`scripts/_clonedetect.py`, `_cloneranges.py`, `_selfdup.py` — one-off analysis helpers. Either commit them properly or delete them.

### C4. `data/portfolios/` is gitignored 🟡

The store is user data by design (matching `data/portfolio/*.csv`), so this is correct — but it means **your portfolio snapshots are not backed up by git**. Worth knowing.

---

## 4. Proposed sequence

Each step is independently shippable and keeps the gate green.

| # | Step | Size | Why first |
|---|---|---|---|
| **1** | **B1** — repair the type gate (parse JSON on any exit code; replace `config.warn`) | S | The gate must be able to fail before anything else is verified. Also unblocks `make test` on machines where pyright can't resolve its interpreter. |
| **2** | **C1** — gitignore + remove `MassFlow/`, `MSMCP/` | XS | Prevents a bad commit. Trivially reversible. |
| **3** | **B4** — `uv sync --extra dev` so `make lint`/`make format` run | XS | Restores the full gate. |
| **4** | **A1** — fix the proxy FX direction; make both paths share one function | M | Your core holdings are affected. Needs a fixture test asserting `linkage` and `apply_fx_conversion` agree on the same USD series. |
| **5** | **A2** + **A3** — allocator room cap; taxable sell amount | M | Both are wrong *dollar amounts* in the execution path. Add the invariant assertions: `Σ recommended ≤ room` per account; post-sell drift equals the soft ceiling. |
| **6** | **A4** + **A5** — seed the optimiser; bound `max_weight` per asset | M | Makes the tool reproducible and makes the concentration limit mean what it says. Pair them: a seeded run also makes the `max_weight` test deterministic. |
| **7** | **A6** — fix the collation index; add an end-to-end `compare_two_funds` test | S | Un-breaks an advertised feature. |
| **8** | **B2** + **B3** — move `pyright` to dev; work down the 329 warnings | M → L | Packaging correctness first; the warning sweep is mechanical but large. |
| **9** | **A7** + **A8** — label the Sharpe conventions; decide what DSR/MinBTL/PBO *are* | M | Needs a naming decision from you (see below), not just code. |
| **10** | **C2** — review the uncommitted feature work, then reconcile with `origin/main` | L | Blocked on 1–9, since it needs a stable tree to diff against. |

### Decisions I need from you before steps 9 and 10

1. **DSR / MinBTL / PBO** — three options:
   - **(a) Implement the cited statistics properly.** Highest fidelity; the DSR needs per-period units, the raw-vs-excess kurtosis fix, and a shared SE helper across `validation/metrics.py` and `sample_size.py`. MinTRL needs de-annualisation and a published fixture (MinTRL(SR=1.0, SR*=0, 95%) ≈ 685 obs). PBO needs CSCV over a trial×observation matrix — a real rewrite of the ledger API.
   - **(b) Rename to what they compute** — `rank_stability` instead of "PBO", and demote DSR/MinBTL from advertised features. Cheapest, honest, and immediately stops the README from overclaiming.
   - **(c) Do both**: implement (a) where the payoff is clear, rename the rest.

   My read: **(a) for MinBTL and DSR** (both are wrong numbers advertised as features, and the fix is bounded), **(b) for PBO** (CSCV is a bigger build, and the rename is the honest interim). But this is your call.

2. **D1 — the MER double-count**, still open from the plan doc and now *more* pressing. The optimiser subtracts MER from expected returns computed off auto-adjusted prices, which are already net of fund fees. So optimiser and backtest disagree on "after costs". The new `deduct_recurring_expense` guard exists and is correct, but the optimiser doesn't use it. **This needs a decision before any "after costs" claim is made to you.**

3. **Is the review-and-reconcile step in scope for me at all?** The uncommitted work is ~1,900 lines across 58 files, written by at least two agents, landing while we spoke. I'd want a branch and a clear mandate before touching it.

---

## Appendix — what I ran

| Probe | Result |
|---|---|
| Full test suite (shimmed `Config.warn`) | **1128 passed, 3 skipped** |
| `pysharpe portfolio import` + `show` on a synthetic $113k book | correct exposures, MERs, coverage |
| DSR / MinBTL / PBO recomputed vs. Bailey & López de Prado (2014) | A8 |
| Proxy FX arithmetic (USDCAD 1.00→1.20) | A1 |
| Allocator room cap ($100 cap, $1,000 contribution) | A2 |
| Taxable sell (60/40 split, 300bps drift) | A3 |
| Optimiser, 3 identical runs | A4 |
| `max_weight=0.5` across 2 accounts | A5 |
| `compare_two_funds` through the real `CollationService` | A6 |
| `metrics.sharpe_ratio` vs arithmetic annualised | A7 |
| `pyright` exit code + JSON on a type error; `pytest.Config.warn` presence | B1 |
| `git add -An MassFlow` | C1 |

All probe scripts were written under `scripts/_hermes_*.py` and **deleted**; `git status` shows no residue. The tree contains only the concurrent agents' work.
