# PySharpe Roadmap

This is a **maintenance-mode roadmap**, not a feature roadmap. It exists to answer
one question: *what must be true before PySharpe can be considered stable, and what
is explicitly out of scope?*

The short answer: PySharpe is close. The core analytics, optimization, validation,
and backtesting layers are correct and well-tested. What remains is a small number
of correctness confirmations, a few documentation gaps, and a deliberate decision
to stop expanding scope.

**Guiding principle:** every open enhancement issue is *not* required for a usable
project. The list below separates "must fix to trust the numbers" from "nice to
have" from "do not build."

---

## 1. Correctness blockers (fix before calling it stable)

These change what the tool reports. None require new features.

| Item | Status | Notes |
|------|--------|-------|
| **#102 — Sortino arithmetic numerator + MAR semantics** | ✅ Fixed | Numerator is now arithmetic annualised excess return; MAR (`target_return`) is separated from the risk-free rate and expressed in the same periodicity as returns. Regression tests in `test_metrics.py`. |
| **#103 — Historical Sharpe correction** | ✅ Merged | Arithmetic excess-return convention. Was on `codex/correct-historical-sharpe`; now on `main`. |
| **#101 / PR #104 — walk-forward holdings continuity** | ✅ Merged | Folds now carry fractional shares across price boundaries, mark them at the new close, and charge costs on actual share changes. Exact self-financing transition solver added. 12 regression tests. |
| **#100 — missing price observations** | ✅ On `main` | Returns preserve gaps; no backfill. See `test_metrics.py` / collation tests. |
| **#95 — unexpected fallback data downloads** | Audited — no silent fallback found | Downloads are explicit: `optimise` respects `--skip-download`; `_load_price_frame` returns `None` on a cache miss (never downloads); proxy stitching only runs when `proxy_map.json` explicitly defines a proxy. One forward-fill policy remains in `workflows.py` (a comparison/plot helper, not the return path) and should be documented, not removed. |
| **#63 — lookahead / backfilling concerns** | Mostly closed | `.bfill()` is gone from the data pipeline (grep guard in GOTCHAS). Remaining: confirm no other future-information leak in backtest/optimization paths. |

**Exit criterion:** every row above is either ✅ or explicitly documented as a known
limitation. Specifically, close #95 before declaring the data layer trustworthy.

---

## 2. Security & data-integrity

| Item | Status |
|------|--------|
| No credentials, keys, or real portfolio data in the repo | ✅ `.gitleaks.toml` + no committed secrets |
| No silent FX backfill / lookahead | ✅ Guarded in `data/` |
| Missing prices handled without inventing data | ✅ Column-drop + listwise deletion, warned |
| Synthetic tests only, fixed seeds, no network | ✅ Enforced across the suite |
| `portfolio_config.json` never auto-loaded | ✅ Explicit `--config` only |
| MER unit consistency (decimal fractions) | ✅ Guarded |

No open security blockers. The data-integrity posture is sound; the one caveat is
the *correctness* audit of #95 above (a fallback download is a data-provenance
issue, not a security one).

---

## 3. Essential user workflow

Everything a single user needs to go from tickers to a rebalance plan already works:

- **Install**: `uv sync` (or `uv pip install -e ".[all]"`), Python 3.12.
- **CLI**: `optimise`, `rebalance`, `allocate`, `simulate-dca`, `plot`.
- **Dashboard**: 4-tab Streamlit workspace (metrics/comparison, frontier, DCA, raw data).
- **Data**: YFinance → DuckDB cache → CAD FX (no backfill) → collated CSV → linkage.
- **Offline**: cached data works without network; tests never hit the network.

**Gap to close for a first-run user:** a short "what can go wrong" troubleshooting
section (missing ticker, empty FX window, all-NaN column) in the README or a
`docs/troubleshooting.md`. This is documentation, not code.

---

## 4. Documentation & reproducibility gaps

| Gap | Action |
|-----|--------|
| No `ROADMAP.md` (this file) | ✅ Added |
| GOTCHAS missing Sortino + walk-forward entries | ✅ Added |
| TEST_MAP missing walk-forward / transition-cost coverage | ✅ Added |
| No single "assumptions" page (return basis, rF convention, annualization) | **Worth adding** — one page consolidating the conventions the math relies on |
| `comparison.py` Sortino row now follows arithmetic convention | Note in its docstring (minor) |

---

## 5. Optional features (build only if a real user asks)

These are legitimate but **not required for a usable tool**. Treat as backlog, not
commitments:

- **#79 — persistent portfolio store**: DuckDB-backed saved portfolios. Nice, but
  CSV/JSON round-trips already work.
- **#80 — ETF look-through and cost reporting**: constituent-level overlap exists
  (`analysis/portfolio_overlap.py`); deeper look-through is an enhancement.
- **#81 — trade costs and expense double-count guards**: partly addressed by the
  MER return-basis work; confirm and document rather than rebuild.

---

## 6. Deferred indefinitely (do not build without an explicit owner decision)

These appeared in historical notes or ambitious planning. They are **out of scope**
for a stable portfolio-analytics tool and should not be resurrected simply because
they were once discussed:

- **Northstar branding / rename** — any major rename requires an explicit owner
  decision and is not a stabilization task.
- **Hosted service / SaaS** — PySharpe is local-first by design.
- **Brokerage / financial-account integration** — explicitly prohibited.
- **Automated trading / execution** — explicitly prohibited.
- **Predictive ML / price forecasting** — explicitly prohibited by `AGENTS.md`.
- **Generative-music or other unrelated product surfaces** — belong in a different
  repository, not here.
- **General trading platform / day-trading logic / gamified UI** — prohibited.

---

## 7. Maintenance-mode recommendation

**Verdict: PySharpe can enter maintenance mode after closing #95.**

The library is scientifically defensible: metrics use explicit arithmetic
conventions, covariance estimators guarantee PSD, cross-validation prevents
leakage, backtests conserve equity and carry holdings correctly, and every
financial friction (MER, FX, withholding tax, commissions) is modeled explicitly
rather than approximated. The test suite (1140 tests, synthetic data, fixed seeds)
is a real regression net.

**What "maintenance mode" means here:**

1. **Bug fixes only** for the correctness categories above.
2. **No new asset classes, no new product surfaces, no renames.**
3. **Keep the quality gates** (`make check`: lint + typecheck + tests + strict docs).
4. **Close the loop on #95**, then tag a `0.5.0` release marking the stabilized core.
5. Treat the optional backlog (#79–#81) as "if a user asks," not "planned."

**What must remain true** for the tool to stay trustworthy:

- No `.bfill()` on time series; FX excludes uncovered rows.
- MER stays decimal fractions; return basis is explicit.
- Sharpe/Sortino use arithmetic excess return; rF only in the numerator.
- Walk-forward folds carry holdings and charge real transition costs.
- All tests use synthetic data with fixed seeds; no silent network calls.

If those invariants hold, PySharpe is a finished analytical instrument — and the
right move is to stop adding to it, not to keep expanding.
