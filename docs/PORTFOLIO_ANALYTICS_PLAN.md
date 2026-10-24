# Portfolio Analytics — Implementation Contract

> **Status: design contract, not implemented.**
> Location: `docs/PORTFOLIO_ANALYTICS_PLAN.md` (tracked, excluded from the published
> MkDocs site — see §12).
> Baseline: `make check` green on `chore/share-acb-position` @ `17e1954`
> (see §11). No source change accompanies this document.

This document specifies the smallest defensible extension to PySharpe that turns
it from an *optimiser over price series* into a *persistent record of what an
investor owns, what it is exposed to, and what it costs*. A coding agent should
be able to implement §10 Slice 1 end-to-end without inventing architecture.

Everything in §1–§3 is a **verified repository fact** with a `file:line`
citation. Everything from §4 onward is a **design recommendation**. Where a
claim is an inference rather than a fact it is marked *[inference]*. Open
questions are collected in §13.

---

## 1. Verified current architecture

Layering (from `CLAUDE.md:61-67`, confirmed against the tree):

```
Config   → config.py (PySharpeSettings, get_settings()) + portfolio_config.json + proxy_map.json
Data     → YFinance → DuckDB cache → FX (CAD) → CSV collation → DuckDB linkage
Compute  → metrics.py + optimization/ + analysis/
Execute  → execution/allocator.py + rebalance.py + tax_tracker.py + cash_flow_rebalance.py
Present  → cli.py (5 subcommands) + app.py (4 tabs) + visualization/
```

### 1.1 What already exists and is directly reusable

| Capability | Where | Shape |
|---|---|---|
| Named portfolio identity | `src/pysharpe/data/portfolio.py:16-52` | `PortfolioDefinition(name, tickers, path)`; frozen dataclass |
| Portfolio discovery / loading | `src/pysharpe/data/portfolio.py:130-263` | `PortfolioRepository` scans `settings.portfolio_dir` for `*.csv`, `read_tickers()` tolerates a `ticker`/`symbol` column |
| Ticker metadata (listing, not exposure) | `proxy_map.json`; `src/pysharpe/config.py:199-239` | `get_ticker_metadata()` → `is_us_domiciled`, `is_cad_denominated` |
| Per-ticker classification | `portfolio_config.json:18-35` (`geo_mapping`) | one **single** label per ticker (`"US"`, `"CA"`, `"INT"`, `"EM"`, `"GOLD"`) |
| Per-ticker MER | `portfolio_config.json:2-17` (`mer_mapping`); `PySharpeSettings.mer_by_ticker` (`config.py:273`) | decimal fractions, e.g. `0.0009` |
| MER + income fractions per asset | `src/pysharpe/optimization/tax_location.py:155-216` | `AssetTaxCharacteristics(…, mer, income_frac_*)`; four income fractions must sum to 1.0 |
| Holdings ingest (CSV or mapping) | `src/pysharpe/execution/rebalance.py:405-627` | canonical columns `ticker` + `current_value`/`shares`, optional `account`; aliases in `_VALUE_ALIASES` / `_SHARE_ALIASES` / `_ACCOUNT_ALIASES` (`rebalance.py:40-50`) |
| Holdings UI (upload → preview → plan) | `src/pysharpe/app/rebalance_ui.py:165-384`, `:385-513` | `render_execution_tab()` mounts the CSV uploader and preview and calls `_execute_rebalance()` at `:372`; the write to `export_dir/holdings.csv` is at `:458` |
| Cash handling | `rebalance.py:919-933` (`leftover_cash`), `RebalancePlan.account_cash` (`rebalance.py:77-88`) | cash is a plan by-product, not a first-class balance |
| Transaction costs in backtests | `src/pysharpe/analysis/backtest_engine.py:138-152` | `cost = turnover·(slippage_pct + spread_pct/2) + n_orders·fee_per_trade` |
| FX fee on purchases | `src/pysharpe/config.py:39-65` (`ExecutionConfig.fx_fee_bps`, `.fx_fee_decimal`); applied at `rebalance.py:892-910` by scaling the allocation `× (1 − fee)` |
| Cost stress-testing | `src/pysharpe/validation/friction.py:83-111` | `FrictionProfile` sweeps execution cost in bps |
| Actual commissions on record | `src/pysharpe/guardrails/tax_compliance.py:93-121` | `TransactionRecord.commission` (actual, non-negative) |
| Brokerage order export | `src/pysharpe/execution/brokerage.py:19-351` | Questrade / Wealthsimple / IBKR CSV formats |
| Provenance pattern | `src/pysharpe/data/collation.py:362-387` | `<name>_metadata.json` with `generated_at` + `artifact_version` |
| Durable local storage (available) | DuckDB — core dependency (`pyproject.toml:39`), used at `data/fetcher.py:16-24`, `data/linkage.py:19-29`, `validation/ledger.py:192-199` | — |
| Public-API registration | `src/pysharpe/__init__.py:64,326,328,356` | `_EXPORT_MAP` + `TYPE_CHECKING` + `__all__`, all three required |

### 1.2 What does **not** exist

- No persistence of *holdings*: `PortfolioDefinition` stores a ticker list only
  (`data/portfolio.py:33-35`). Quantities, market values, and cash live in ad-hoc
  CSVs such as `data/portfolio/current_state.csv` (`ticker,current_value,target_weight,pe_ratio,pb_ratio,div_yield,momentum_6m`),
  which mixes holdings, target weights, and valuation inputs in one file.
- No dated snapshots and no run history.
- No look-through: no ETF constituent weights anywhere in `src/`.
- No exposure aggregation over *values*: `analysis/categorization.py:75-154`
  groups *price series* by category (`apply_category_mapping`), which is
  return-space, not weight-space.
- No dollar cost accounting: MER enters only as a return deduction
  (`sharpe_optimizer.py:197,213`; `tax_location.py:369`) and as a return
  constraint (`sharpe_optimizer.py:398-420`). Nothing computes annual fund
  expense in dollars.
- No conversion-cost model outside the single `fx_fee_bps` scalar.
- No ETF-constituent data provider. `data_collector.py:507-542` `get_summary()`
  exposes yfinance `.info` keys (`country`, `sector`, `industry`) — issuer/listing
  metadata for a single instrument, **not** fund look-through.

---

## 2. Findings that constrain the design

**F1 — `proxy_map.json` is not exposure metadata.** It is a price-history
backfill map. An existing audit already recorded the consequence of misreading it
(`notes/audit_pysharpe/AUDIT_pysharpe_scientific_2026-10-02.md`, F15:
"the `proxy` field is a **price-history backfill** proxy … not a statement about
the fund's underlying exposure"). **The exposure engine must never derive
geography or asset class from `proxy_map.json`.**

**F2 — the observed price series is already net of fund expenses.** The fetcher
defaults to `auto_adjust=True` (`data/fetcher.py:370-374`: "the returned `Close`
column is already adjusted for dividends and stock splits"), and
`data/collation.py:52` prefers `Adj Close` when present. An ETF's adjusted price
series tracks its NAV, and a fund's NAV is struck *after* the management fee is
accrued. **Any code that subtracts a MER from such a series double-counts the
fee.**

**F3 — the existing optimiser path already does exactly that.** *[inference, from
code]* `_gross_returns = returns.mean() · periods_per_year`
(`sharpe_optimizer.py:153-155`) is computed from the auto-adjusted series, and
`_build_net_return_matrix()` then subtracts `mer` from it
(`sharpe_optimizer.py:197`, `:213`; and via the tax engine,
`tax_location.py:369` `expected_return − asset.mer − drag`). The deduction is
**deliberate and test-locked** —
`tests/test_optimization_base.py:56 test_sharpe_optimizer_mer_deduction_is_decimal_not_percentage`
asserts it. So this is a *decision*, not an oversight, and it directly conflicts
with §5's requirement that the same MER must not be subtracted twice. **This
document does not change it** (source changes are out of scope; `AGENTS.md` §1
and the pairing contract forbid unilateral behaviour changes). It is raised as
decision **D1** in §13 and as risk **R1**.

**F4 — the backtest engine is already on the correct side of the line.**
`HistoricalBacktester` consumes the observed price frame
(`backtest_engine.py:109-136`, `:172-174`) and deducts only *trading* costs
(`:138-152`), never a MER. No change is needed there; the risk is a *new* module
adding one.

**F5 — `geo_mapping` is consumed by the optimiser's sector constraints.**
`src/pysharpe/portfolio_optimization.py:434-454` (**top-level** module, not under `optimization/`) builds `available_sectors` from
`geo_mapping` and feeds `EfficientFrontier.add_sector_constraints`. A new
taxonomy must not silently change the meaning of that key, or the
"infeasible geo constraint" gotcha returns (`docs/GOTCHAS.md`, "Infeasible geo
constraint on missing regions").

**F6 — holdings identity is column-alias based, not schema-based.**
`rebalance.py:40-50` defines **16** aliases in four sets (`_TICKER_ALIASES` 2,
`_VALUE_ALIASES` 6, `_SHARE_ALIASES` 4, `_ACCOUNT_ALIASES` 4) and
`_rename_known_columns` (`:135-163`) maps them onto **four** canonical names —
`ticker`, `current_value`, `shares`, `account` — passing the four
`_VALUATION_COLUMNS` through unchanged. Any new store must emit those four
canonical names, or every downstream consumer breaks.

**F7 — `data/portfolio.py` has no test mapping and 60% coverage.**
`docs/TEST_MAP.md` has no row for `src/pysharpe/data/portfolio.py`; the gate
reports 60% line coverage for it (§11). Any extension of that module starts from
a weakly tested base.

**F8 — `docs/superpowers/plans/` is not a committable home for this document.**
`.gitignore:76` ignores `docs/superpowers/plans/`; the two files there are local
working notes. `mkdocs.yml:9-10` also excludes `superpowers/**` from the build.
Hence `docs/PORTFOLIO_ANALYTICS_PLAN.md`.

---

## 3. Terminology (used precisely below)

| Term | Meaning | Unit |
|---|---|---|
| **Market value** `V_i` | shares × price, in the portfolio's base currency (CAD) | CAD |
| **Weight** `w_i` | `V_i / Σ_j V_j` over all positions *including cash* | fraction, `Σ w_i = 1` |
| **Exposure** `e(i,c)` | fraction of instrument `i`'s value attributable to category `c` in taxonomy `t` | fraction, `Σ_c e(i,c) = 1` |
| **Look-through** | deriving `e(i,c)` for a fund from its constituents' weights rather than asserting it by hand | — |
| **MER** | total management expense ratio of a fund, per its issuer | decimal fraction (< 0.10) |
| **Management fee** | the fee portion of the MER | decimal fraction |
| **Estimated fund expense** | `Σ_i V_i · m_i`, a forward-looking estimate in CAD | CAD/yr |
| **Commission** | per-order brokerage charge | CAD/order |
| **FX fee** | currency-conversion charge | bps of converted notional |
| **Spread cost** | half the quoted bid-ask spread, per side | bps of traded notional |
| **Slippage** | one-way price impact | bps of traded notional |
| **Snapshot** | an immutable, dated, self-contained record of one portfolio's holdings + valuations + the metadata versions used | JSON |

---

## 4. Domain model — the smallest extension

**Recommendation: extend two existing modules; add one. No new package, no new
dependency, no database.**

### 4.1 Extend `src/pysharpe/data/portfolio.py`

This module already owns "a named portfolio discovered on disk", and
`PortfolioRepository.list_portfolios()` / `.get_portfolio()` are consumed by
`workflows.py` and `cli.py`. Add records and a store; do not touch
`PortfolioDefinition`, `read_tickers`, or the CSV glob.

```python
# proposed additions to src/pysharpe/data/portfolio.py

@dataclass(frozen=True)
class Provenance:
    source: str            # "user" | "issuer" | "lookthrough:<fund>@<as_of>" | "broker_statement"
    as_of: date            # date the fact was true (effective date)
    retrieved_at: datetime # when PySharpe obtained it (UTC)
    is_estimate: bool = True

@dataclass(frozen=True)
class ClassificationRecord:
    taxonomy: str          # "region" | "asset_class" | "currency" | "sector"
    category: str          # "US" | "equity" | "USD" | "Information Technology"
    weight: float          # 0..1; Σ over categories == 1.0 for a direct instrument
    provenance: Provenance

@dataclass(frozen=True)
class InstrumentRecord:
    ticker: str                     # canonical, e.g. "VFV.TO"
    name: str = ""
    currency: str = "CAD"           # denomination
    domicile: str = "CA"            # fund/security domicile (tax-relevant, distinct from exposure)
    mer: float | None = None        # total MER, decimal; None = UNKNOWN (never 0)
    management_fee: float | None = None
    expense: Provenance | None = None
    classifications: tuple[ClassificationRecord, ...] = ()

@dataclass(frozen=True)
class ConstituentHolding:      # one ETF look-through row
    fund_ticker: str
    constituent_key: str       # ticker, or an ISO country code for a country sleeve
    weight: float              # Σ over rows <= 1.0; residual is UNCLASSIFIED
    provenance: Provenance

@dataclass(frozen=True)
class Holding:
    ticker: str
    shares: float | None = None
    market_value: float | None = None   # exactly one of the two is required
    account: str | None = None          # "TFSA" | "RRSP" | "NON_REG" | None
    is_cash: bool = False               # ticker == "CASH" convention

@dataclass(frozen=True)
class PortfolioRecord:
    name: str
    base_currency: str = "CAD"
    account_type: str = "TFSA"
    holdings: tuple[Holding, ...] = ()
    instruments: tuple[InstrumentRecord, ...] = ()
    constituents: tuple[ConstituentHolding, ...] = ()
```

`PortfolioStore` (same module) reads/writes one JSON document per portfolio:

```
settings.data_dir / "portfolios" / "<name>.json"
```

- **Format:** JSON, ISO-8601 dates, full-precision floats (`json.dumps` default
  `repr` round-trip is exact for float64). No pickle, no custom encoder state.
- **Schema version** field `"schema_version": 1`, plus
  `"artifact_version": settings.artifact_version` mirroring
  `collation.py:379`. Unknown future keys are preserved on rewrite.
- **Why JSON rather than DuckDB:** the record set is small (tens of rows), the
  content is user-owned and should be diffable/backup-able as text, and the repo
  already persists provenance as JSON (`collation.py:362-387`). DuckDB is already
  a core dependency and is the right answer *if* snapshot volume grows
  (§13, D2) — but adding tables now buys nothing. Issue #43 explicitly allows
  "SQLite or JSON".
- **New settings field:** `PySharpeSettings.portfolio_store_dir` following the
  existing `field(init=False)` + `__post_init__` pattern (`config.py:264-294`),
  added to `ensure_directories()` (`:296-313`), and to `.gitignore` as
  `data/portfolios/*` + `!data/portfolios/.gitkeep` (matching the existing
  `data/portfolio/*` rules).

### 4.2 Add `src/pysharpe/analysis/portfolio_analytics.py`

Read-only analytics over a `PortfolioRecord`. `analysis/` already hosts the
closest sibling, `categorization.py`. Proposed public surface:

```python
def compute_exposures(record, *, taxonomies=("region","asset_class","currency"),
                      max_depth=3, max_age_days=400) -> ExposureReport
def compute_fund_costs(record) -> FundCostReport   # both MER figures, §6.2
def analyse_portfolio(record) -> PortfolioAnalyticsReport   # bundles the above
```

`PortfolioAnalyticsReport` carries the exposure table, the cost table, the
coverage/uncertainty fields, and an `inputs_hash` (§8).

### 4.3 Add `src/pysharpe/execution/costs.py` (Slice 2 only)

`execution/` owns everything that touches orders (`brokerage.py`,
`rebalance.py`). Trade-cost estimation belongs there, not in `analysis/`:

```python
@dataclass(frozen=True)
class TradeCostModel:
    commission_per_order: float = 0.0   # CAD, per executed order
    fx_fee_bps: float = 0.0             # bps of converted notional
    spread_pct: float = 0.0             # FULL quoted bid-ask spread, decimal
    slippage_pct: float = 0.0           # one-way price impact, decimal

def estimate_order_costs(orders: pd.DataFrame, model, *,
                         fx_required: Mapping[str, bool]) -> pd.DataFrame
```

Field names and units deliberately mirror `ExecutionConfig.fx_fee_bps`
(`config.py:39-65`) and `HistoricalBacktester(fee_per_trade, slippage_pct,
spread_pct)` (`backtest_engine.py:56-58`) so there is one dialect, not three.

### 4.4 What is deliberately *not* modelled

No accounts/positions ledger, no FX revaluation of historical cost bases, no
tax-bracket routing, no TLH (prohibited in a TFSA — `AGENTS.md` §6 and
`tax_tracker.py:6-7`), no options, no shorts/leverage. Cash is one `Holding` with
`is_cash=True` and instrument `ticker="CASH"`, `mer=0.0`.

---

## 5. Exposure calculation

### 5.1 Definition

For holdings with market values `V_i` and weights `w_i = V_i / Σ_j V_j`:

```
E(c) = Σ_i  w_i · e(i,c)
```

with `e(i,c)` the fraction of instrument `i`'s value in category `c`. Cash is an
instrument with `e(CASH, "Cash") = 1`.

### 5.2 `e(i,c)` by instrument type

**Direct security.** Taken from `InstrumentRecord.classifications`:
`e(i,c) = weight of the ClassificationRecord with category c`. The weights for a
taxonomy must sum to `1.0 ± 1e-9`; otherwise raise `DataValidationError`
(mirroring the existing `AssetTaxCharacteristics.__post_init__` convention at
`tax_location.py:200-211` and the estimator convention recorded in
`docs/GOTCHAS.md`, "Estimator validation now raises `DataValidationError`").

**ETF / fund.** Recursive look-through with the fund's `ConstituentHolding` rows:

```
e_fund(i,c) = Σ_k  θ(i,k) · e(k,c)
```

where `Σ_k θ(i,k) ≤ 1`. The residual
`r(i) = 1 − Σ_k θ(i,k)` is assigned to a single explicit category
**`UNCLASSIFIED`** for every taxonomy — it is **never renormalised away**.
Recursion depth is capped (`max_depth=3`); a cycle (`A → B → A`) raises
`DataValidationError`, and a `fund_ticker` equal to a constituent key is
self-reference and likewise raises.

**Cash.** `e(CASH, "Cash") = 1.0`, `mer = 0.0`, never look-through.

**Unknown classification.** An instrument with no `classifications` for a
taxonomy gets `e(·, UNKNOWN) = 1.0` for that taxonomy. `UNKNOWN` and
`UNCLASSIFIED` are separate, both explicit, and both must appear in the report.

### 5.3 Normalisation and invariants

1. The weight denominator is `D = Σ_i max(V_i, 0)` — the sum of **non-negative**
   market values — and requires `D > 0`; otherwise
   `DataValidationError("portfolio total value must be positive")`.
2. `V_i < 0` → excluded from the numerator **and** from `D`, with a
   `logger.warning` naming the ticker; shorts are out of scope for this product
   (`AGENTS.md` §6). Excluding it from both is what keeps `Σ_i w_i == 1`; the
   excluded amount is returned as `negative_value_excluded` so the omission is
   visible rather than silent.
3. `Σ_c E(c) == 1.0 ± 1e-12` for every taxonomy in the output. This is an
   assertion in the function, not a hope.
4. Coverage is reported, not enforced:
   `coverage(t) = Σ_{c ∉ {UNKNOWN, UNCLASSIFIED, Cash}} E(c)` — over *investable*
   categories only. Cash is not a regional or asset-class exposure and must not
   inflate the ratio; the report also carries `invested_weight = 1 − E(Cash)` so
   the two are never conflated. A report with `coverage("region") = 0.83` is
   *valid* and must say so.
5. Never renormalise `UNCLASSIFIED` into the named categories. Exposures are
   reported as `E(c)` with the residual visible, so a user can see that 17% of
   their regional exposure is unaccounted for.

### 5.4 Staleness and provenance

Each `e(i,c)` inherits the `Provenance` of the classification row that produced
it. Aggregate provenance per category:

- `retrieved_at` — the **oldest** contributing `retrieved_at`. *[inference:
  the conservative choice; the newest would hide stale sleeves]*
- `is_estimate` — `True` if any contributor is an estimate.
- `stale` — `True` when `snapshot.as_of − retrieved_at > max_age_days`.
  Staleness is reported; it never silently invalidates or renormalises a number.

### 5.5 Target vs actual

Target weights are a separate axis and must not be mixed into `E(c)`.

- Actual: `w_i` from market values, above.
- Target: `TargetWeight(portfolio, ticker, weight, as_of)`.
- Drift: `d_i = w_i − target_i`, and category drift
  `D(c) = Σ_i d_i · e(i,c)` (using actual weights' classifications).

`allocator.score_opportunities()`'s 60/40 blend (`allocator.py:131`,
`_CORE_UNDERWEIGHT_WEIGHT`/`_CORE_VALUATION_WEIGHT`) is the *opportunity* signal
for contributions and stays untouched (`AGENTS.md` §6). Drift as defined here is
presentation, not a replacement for that score.

---

## 6. Recurring fund costs

### 6.1 Conventions

- MERs are **decimal fractions** (`0.0009`, never `0.09`). This is the repo's
  hard convention (`CLAUDE.md:200`; `docs/GOTCHAS.md`, "MER double-division").
  Every parse-and-validate entry point must reject values `≥ 0.10`.
- Cash and any instrument with `mer is None` never contribute a fabricated 0.
- All dollar outputs are in the portfolio's base currency (CAD). A non-CAD
  holding's `V_i` must already have been converted by the caller
  (`data/fetcher.apply_fx_conversion`) using the snapshot's FX rate, stamped in
  the snapshot's provenance.

### 6.2 Formulas

Two MER figures are reported, because they answer different questions — and
collapsing them is how a missing fee becomes a silent zero:

```
known_weight                  =  Σ_i w_i          over m_i known
weighted_mer_lower_bound      =  Σ_i w_i · m_i    over m_i known, w un-renormalised
weighted_mer_known            =  weighted_mer_lower_bound / known_weight
estimated_expense_lower_bound =  Σ_i V_i · m_i    CAD/yr, over m_i known
```

`weighted_mer_lower_bound` is a portfolio-level **lower bound** on the true MER
(missing fees can only add). `weighted_mer_known` is the MER *of the instruments
whose fee is known*, so portfolios with different data coverage stay comparable.
With full coverage (`known_weight == 1`) the two coincide, and only then may a
single "portfolio MER" be quoted.

These are **estimates from stated rates and stated portfolio values, not
invoices and not realised expenses.** The report must label them as such in both
CLI and UI output.

### 6.3 Missing expense information — mandatory reporting

When some holdings lack an MER, the report returns six fields and never a bare
scalar:

| Field | Definition |
|---|---|
| `weighted_mer_known` | `Σ w_i m_i / known_weight`, over `m_i` known |
| `weighted_mer_lower_bound` | `Σ w_i m_i` over `m_i` known, un-renormalised |
| `estimated_expense_lower_bound` | `Σ V_i m_i` over `m_i` known |
| `known_weight` | `Σ w_i` over `m_i` known |
| `unknown_weight` | `1 − known_weight` |
| `is_lower_bound` | `unknown_weight > 0` |

When `is_lower_bound` is `True` the report must show both MER figures alongside
`unknown_weight`; a single scalar "portfolio MER" is only valid when
`unknown_weight == 0`.

`estimated_annual_expense` is reported the same way. Nothing is assumed to be
zero-fee; that is exactly the class of error that produced the original MER
gotcha.

### 6.4 Management fee vs MER

`InstrumentRecord.management_fee` is an independent input. Rules:

1. `MER = management_fee + other_fund_costs` (HST on the fee, operating
   expenses). The report may show `mer − management_fee` as the non-management
   residual **only when both are known**.
2. Never derive one from the other. Never back-solve `management_fee = 0.75 · MER`
   or similar. If the issuer does not publish it, leave it `None`.
3. `management_fee > mer` (beyond tolerance) raises `DataValidationError` — an
   impossible pair is a data error, not a display quirk.

### 6.5 Historical effective dates

Every expense value carries `Provenance.as_of` (its effective date). Semantics:

- A snapshot dated `S` uses, for each instrument, the expense row with the
  **greatest** `as_of ≤ S` for which a row exists.
- No row with `as_of ≤ S` → the expense is `UNKNOWN` for that snapshot. It is
  **never** extrapolated backwards from a later row.
- Updating an expense rate **appends** a new row; it never mutates the existing
  one. This is what makes §8 reproducible.

### 6.6 The double-count rule (correctness-critical)

Every return series in the system must carry an explicit basis tag:

```python
FeeBasis = Literal["net_of_expenses", "gross_of_expenses", "estimated_net"]
```

| Producer | Basis | May a MER be deducted again? |
|---|---|---|
| `YFinancePriceFetcher` / `collation.parse_records` (auto-adjusted close) | `net_of_expenses` | **No** |
| `HistoricalBacktester` (consumes the above) | `net_of_expenses` | **No** |
| A simulation built from *underlying* constituents plus explicit fund costs | `gross_of_expenses` | **Yes, exactly once** |
| A simulation that already applied `m_i` | `estimated_net` | **No** |

**Enforcement:** any function that deducts a MER takes a series tagged with its
basis and raises `DataValidationError` on `net_of_expenses`/`estimated_net`. A
grep guard and a regression test belong in the change that implements it
(§10, AC6).

**Verified current state (F3):** the default yfinance fetcher requests
`auto_adjust=True`, which adjusts distributions and splits; it does not itself
remove the MER. The standard ETF price history is nevertheless
`net_of_expenses` because fund expenses are charged inside the fund and are
reflected in its observed market/NAV history. The regular workflow passes those
observed prices into `SharpeOptimizer`; it computes returns from them and then
subtracts configured MER. That default path therefore deducts MER twice. The
optimizer also accepts arbitrary, untagged price frames, including potentially
gross synthetic inputs, so the basis cannot safely be inferred for every call.

**Contract recommendation:** observed ETF price histories are
`net_of_expenses`; report MER alongside them but do not deduct it again. A
synthetic series built from underlying constituents may be `gross_of_expenses`,
but must declare that basis before a MER deduction. Decision **D1** remains open
for the compatibility/API policy and any formula change; no formula is changed
in this plan update.

**Consequence for the new module:** the fund-expense figures in §6.2 are a
*report*, not a return adjustment. They must never be fed into
`HistoricalBacktester`, `sharpe_optimizer`, or `tax_location` as an additional
deduction. The correct way to show "what would MER cost me" is the dollars line,
reported alongside — not subtracted from a net-of-fee equity curve.

---

## 7. Transaction-cost accounting (Slice 2)

### 7.1 Model

`TradeCostModel` (§4.3), with the existing unit conventions:

```
estimated_cost(orders) = Σ_orders [ commission_per_order
                    + |notional_cad| · (slippage_pct + spread_pct/2)
                    + fx_converted_notional · fx_fee_bps/10_000 ]
```

`spread_pct` is the **full** quoted bid-ask spread and is charged as a
half-spread per side — identical to `HistoricalBacktester._transaction_costs`
(`backtest_engine.py:143-152`). Consistency here is not cosmetic: a second
dialect would make a backtest and a live plan disagree about the same trade.

### 7.2 Actual vs assumed

`CostRecord(value, basis: Literal["actual","estimated"], provenance)`.
Actual commissions already exist as `TransactionRecord.commission`
(`guardrails/tax_compliance.py:110-121`) and must be read, never re-derived.

### 7.3 Rules

1. **Do not hardcode "commission-free means free".** `commission_per_order`
   defaults to `0.0` only as a *neutral* default; FX, spread, and slippage
   components are independently configurable, and the report shows a
   `zero_cost_assumed: bool` flag when every component is zero, so a zero-cost
   projection is always visibly an assumption.
2. **Do not invent fees.** No brokerage schedule is hardcoded. Defaults are
   either `0.0` or sourced from `portfolio_config.json`
   (`"fx_fee_bps": 150` already ships there) or from the user.
3. **Counted once.** Costs enter at exactly one place per path:
   - *Backtest* — `HistoricalBacktester._transaction_costs` (existing; unchanged).
   - *Proposed trades* — the new `estimate_order_costs`; labelled estimated.
   - *Contributions* — `build_rebalance_plan` already applies the FX fee by
     scaling the allocation (`rebalance.py:892-910`). The estimator must **read**
     that result, not apply the fee a second time.
   - *Snapshot recording* — the cost is stored as a `CostRecord`, not recomputed
     later from different assumptions.
4. **Fund fees are not trading costs.** MER never appears in a trade-cost line,
   and trading costs never appear in §6.2.
5. **Canadian scope.** Model TFSA mechanics only: no tax-loss harvesting, no
   capital-gains optimisation, no tax-bracket routing (`AGENTS.md` §6). FX fees
   and withholding-tax drag already exist (`ExecutionConfig`,
   `AssetLocationEngine`) and are not re-implemented.

---

## 8. Persistence and historical reproducibility

**Requirement:** re-running an analysis on a snapshot taken in March must produce
the March answer after the instrument metadata changes in June.

Design:

1. **Snapshots store inputs, not outputs.** A snapshot contains `as_of`,
   `base_currency`, holdings with `V_i` and shares, the *full text* of every
   referenced `InstrumentRecord`, `ClassificationRecord`, and
   `ConstituentHolding` row (not just their ids), the FX rate used, and the
   `Provenance` of each.
2. **Metadata is append-only.** A corrected MER is a new row with a later
   `as_of`; the old row survives (§6.5).
3. **`inputs_hash`.** `sha256` over a canonical JSON serialisation of the
   snapshot inputs plus `settings.artifact_version`. Two runs on the same
   snapshot must produce the same hash. A mismatch means the code changed, not
   the data — the report prints both.
4. **Analysis is a pure function of the snapshot.** `compute_exposures` /
   `compute_fund_costs` take a `PortfolioRecord` (a decoded snapshot) and read
   no other state: no `get_settings()` inside the calculation, no file I/O, no
   network. This mirrors `metrics.py`'s stateless contract.
5. **Cache invalidation, if any caching is added, keys on the hash** — the same
   discipline as the mtime-keyed collation cache (`docs/GOTCHAS.md`, "Stale LRU
   cache on collated CSVs").
6. **No `.bfill()` anywhere in this path.** Missing metadata is `None`/`UNKNOWN`
   and is reported — never forward- or back-filled (`AGENTS.md` §4 checklist
   items 2–3; `docs/GOTCHAS.md`, "FX lookahead bias from bfill").

---

## 9. Integration points

### 9.1 CLI (`src/pysharpe/cli.py`)

Existing subcommands: `allocate`, `rebalance`, `optimise`, `simulate`, `plot`
(`cli.py:498-731`, `dest="command"`, `required=True`). Add one:

```
pysharpe portfolio show   --portfolio <name> [--taxonomy region|asset_class|currency|sector]
pysharpe portfolio import --portfolio <name> --holdings <csv> [--instruments <json>]
pysharpe portfolio costs  --portfolio <name>
```

`portfolio import` must accept the canonical holdings columns already understood
by `rebalance.py:40-50` (`ticker`, `current_value`/`value`, `shares`/`quantity`,
`account`) so an existing user CSV — including
`data/portfolio/current_state.csv` — imports without editing.

### 9.2 Streamlit (`app.py` + `src/pysharpe/app/`)

`app.py` renders exactly four tabs (`app.py:716-736`) and
`tests/test_app_streamlit.py::test_streamlit_run_renders_dashboard_not_blank`
asserts the title and tabs render. The holdings workflow already lives in a
**collapsed expander inside the metrics tab** (`app.py:585-587` →
`render_execution_tab`). Follow that pattern: add `render_portfolio_tab()` in
`src/pysharpe/app/portfolio_ui.py`, mounted as a new expander next to
"Execution & Rebalancing", and leave the four-tab layout alone. Reuse the
upload → preview → run shape of `rebalance_ui.py:188-380`.

### 9.3 Public API (`src/pysharpe/__init__.py`)

Every new public symbol must be registered in all three places
(`CLAUDE.md:172-184`, `__init__.py:64,326,328,356`): `_EXPORT_MAP` entry,
`TYPE_CHECKING` import, `__all__`. `tests/test_package_api.py` must be extended
accordingly.

### 9.4 Docs and tracking

- `docs/TEST_MAP.md`: add rows for the new test files **in the same change that
  adds them** (not before — `docs/GOTCHAS.md` records an inaccurate TEST_MAP
  claim as a defect).
- `docs/GOTCHAS.md`: add the "double-counted MER on a net-of-expense series"
  failure pattern together with its regression test and grep guard, when AC6
  lands.
- `CLAUDE.md` §"Key Conventions": add the decimal-MER / adjusted-price
  interaction rule in the same PR. ⚠️ `CLAUDE.md` is an agent-instruction file
  and may be approval-guarded in unattended runs — a refusal there is
  authoritative, not an obstacle to route around; carry the wording in the PR
  body instead.

---

## 10. First vertical slice and acceptance criteria

The seven provisional capabilities are too large for one pass. Two of them
(items 2 and 3/4) consume exactly the same inputs, so splitting them would build
the instrument metadata table twice. Recommended split:

| Slice | Content | Why here |
|---|---|---|
| **Slice 1 (first)** | Items **1, 2, 3, 4, 6, 7** — persistent portfolio + holdings → instrument classifications & expense assumptions → exposure report → weighted MER + annual $ expense → CLI + UI → deterministic tests | Every calculation is a pure function of one snapshot; no policy decision required to start |
| **Slice 2** | Item **5** — `TradeCostModel` + `estimate_order_costs` for proposed buys/sells | Depends on a fee-policy decision (D3) and on the double-count guard (AC6) existing first |
| **Slice 3** | Dated snapshots + drift/report over time | Small once Slice 1's store is append-only |
| **Slice 4** | Benchmark vs active after costs and risk | Needs Slice 1+2 and `analysis/benchmarks.py`'s harmonisation discipline |

**Smallest complete end-to-end deliverable for Slice 1:**

> `pysharpe portfolio import --portfolio demo --holdings data/portfolio/current_state.csv`
> → `pysharpe portfolio show --portfolio demo` prints a region / asset-class /
> currency exposure table with explicit `UNKNOWN`/`UNCLASSIFIED` rows and a
> coverage ratio, plus a weighted-MER and estimated-annual-expense block with its
> unknown-fee weight — and the same numbers appear in the dashboard panel.

Look-through in Slice 1 is **user-supplied constituent files only** (there is no
provider — §1.2). A fund with no constituent file is classified by its explicit
`ClassificationRecord` or falls to `UNKNOWN`; it is never guessed.

### Acceptance criteria

- **AC1 — persistence round-trips.** `PortfolioStore.save()` then `.load()`
  returns an equal `PortfolioRecord` for a fixture with ≥ 2 equity holdings, a
  cash balance, MERs, and classifications. `PortfolioRepository.list_portfolios()`
  behaviour on `data/portfolio/*.csv` is unchanged, and no existing CSV is
  written.
- **AC2 — exposures are complete and honest.** For every taxonomy,
  `Σ_c E(c) = 1.0 ± 1e-12`. `UNCLASSIFIED` appears whenever
  `Σ_k θ(i,k) < 1` and is **not** renormalised into named categories. `UNKNOWN`
  appears for every unclassified instrument. `coverage` is reported.
- **AC3 — cost figures are exact and partial.** `weighted_mer_known`,
  `weighted_mer_lower_bound`, and `estimated_expense_lower_bound` match the
  golden fixture to `1e-12`; a fixture with one MER-less holding returns
  `is_lower_bound=True`, `unknown_weight` equal to that holding's weight exactly,
  and **both** MER figures (they differ by `1/known_weight`).
- **AC4 — surfaces agree.** The CLI report and the UI panel build the same
  report object (`analyse_portfolio`) and produce identical numbers on the same
  snapshot; asserted by one cross-surface equality test. (Same discipline as the
  harmonised benchmark pipeline, `docs/GOTCHAS.md`, "Apples-to-oranges dashboard
  comparison".)
- **AC5 — gate and registration.** `uv sync --extra dev && make check` green;
  `uv run mkdocs build --strict` green; every new public symbol registered in
  `_EXPORT_MAP`, `TYPE_CHECKING`, and `__all__`; `docs/TEST_MAP.md` row added;
  new modules ≥ 90% line coverage (assert it, don't rely on the global 75%
  floor — see R5).
- **AC6 — (Slice 2) double-count guard.** A function that deducts a MER rejects a
  `net_of_expenses`- or `estimated_net`-tagged series with
  `DataValidationError`, and deducts exactly once from a `gross_of_expenses`
  series. Plus a grep guard and a `docs/GOTCHAS.md` entry.
- **AC7 — no new dependency.** Nothing added to `pyproject.toml`; `uv.lock`
  untouched (`docs/GOTCHAS.md`, "`uv sync --locked` fails after any pyproject
  dependency edit").

### Deterministic test cases (synthetic, fixed seed, no network)

New files `tests/test_portfolio_store.py` and `tests/test_portfolio_analytics.py`,
mirroring the `test_<module>.py` naming used throughout `tests/`.

| # | Test | Fixture and expected value |
|---|---|---|
| T1 | `test_fund_costs_exact_full_coverage` | `V = {A:1000, B:2000, C:3000}`, `m = {A:0.001, B:0.002, C:0.0}`. `Σw·m = 0.001/6 + 0.004/6 = 0.000833333…`; `known_weight == 1.0`, so `weighted_mer_known == weighted_mer_lower_bound`; assert both to `1e-12`. `estimated_expense_lower_bound = 1000·0.001 + 2000·0.002 = 5.0` CAD exactly |
| T2 | `test_exposure_sums_to_one_including_cash` | 3 holdings + cash; assert `Σ_c E(c) == 1.0 ± 1e-12` in each taxonomy and `E("Cash") == cash_value / total` exactly |
| T3 | `test_lookthrough_direct_and_fund` | VFV.TO `V=6000` with constituent `{US: 1.0}`; VCN.TO `V=3000` classified `{CA: 1.0}`; cash `V=1000` → `US=0.60`, `CA=0.30`, `Cash=0.10` exactly |
| T4 | `test_lookthrough_residual_is_not_renormalised` | fund `V=0.5` of the portfolio, constituents sum to `0.97` → `UNCLASSIFIED = 0.5·0.03 = 0.015`, and `US == 0.485` (not `0.5`) |
| T5 | `test_classification_weights_must_sum_to_one` | direct instrument with `{US: 0.6, EM: 0.3}` → `DataValidationError` (0.9 ≠ 1.0) |
| T6 | `test_missing_mer_is_explicit_not_zero` | total `V = 100,000`; `A 30,000/0.002`, `B 25,000/0.001`, `C 20,000/0.0`, `D 25,000/None` → `known_weight == 0.75`, `unknown_weight == 0.25`, `is_lower_bound is True`, `weighted_mer_lower_bound == 0.00085`, `weighted_mer_known == 0.0011333…` (`0.00085/0.75`), `estimated_expense_lower_bound == 85.0` CAD. Assert no scalar "portfolio MER" is exposed while coverage is partial |
| T7 | `test_effective_date_selects_historical_mer` | MER row `as_of 2024-01-01 = 0.0020`, second row `as_of 2025-06-01 = 0.0015`. Snapshot `2025-03-31` → `0.0020`; snapshot `2025-12-31` → `0.0015`; snapshot `2023-12-31` → `UNKNOWN`, no extrapolation |
| T8 | `test_snapshot_report_is_stable_after_metadata_change` | Build a report from a frozen snapshot; append a new MER row and a new classification to live metadata; recompute from the snapshot → identical numbers and identical `inputs_hash` |
| T9 | `test_lookthrough_cycle_and_depth` | `A → B → A` raises `DataValidationError`; a 4-deep chain with `max_depth=3` reports the remainder as `UNCLASSIFIED` instead of recursing |
| T10 | `test_zero_total_value_raises` | all `V_i = 0` → `DataValidationError`, never a division-by-zero or a NaN table |
| T11 | `test_negative_market_value_is_excluded` | one `V_i = −500` → treated as zero weight with a warning; `Σ_c E(c)` still `1.0` |
| T12 | `test_store_roundtrip_and_csv_path_unchanged` | save/load equality; `PortfolioRepository` still returns the same `PortfolioDefinition` list from the existing CSV fixtures |
| T13 | `test_cli_and_ui_report_agree` | AC4's cross-surface equality test |
| T14 *(Slice 2)* | `test_order_cost_single_side_notional` | notional 10,000 CAD, `spread_pct=0.0010`, `slippage_pct=0.0005`, `commission_per_order=4.95` → `10000·(0.0005 + 0.0005) + 4.95 = 14.95` exactly (matches `backtest_engine.py:150`) |
| T15 *(Slice 2)* | `test_fx_fee_counted_once` | plan-level FX scaling (`rebalance.py:892-910`) + `estimate_order_costs` on the same order → total FX charge equals `notional · fx_fee_bps/10000`, not twice that |
| T16 *(Slice 2)* | `test_mer_not_deducted_from_net_of_expense_series` | AC6: `DataValidationError` on `net_of_expenses`; exactly one deduction on `gross_of_expenses` |

### Implementation order (each step keeps the gate green)

1. `Provenance`, `InstrumentRecord`, `ClassificationRecord`, `Holding`,
   `PortfolioRecord` + `PortfolioStore` + `portfolio_store_dir` setting and
   `.gitignore` rule. Test T12.
2. `compute_exposures` + `ExposureReport`. Tests T2–T5, T9–T11.
3. `compute_fund_costs` + `FundCostReport` (§6.2's two MER figures and the
   lower-bound expense). Tests T1, T6, T7.
4. `inputs_hash` + snapshot decode/encode. Test T8.
5. `pysharpe portfolio` CLI subcommand. Test T13 (CLI half).
6. `src/pysharpe/app/portfolio_ui.py` expander. Test T13 (UI half).
7. Registration (`_EXPORT_MAP` / `TYPE_CHECKING` / `__all__`), `docs/TEST_MAP.md`
   rows, `CLAUDE.md` convention line, `CHANGELOG.md` entry.

Slice 2 (trade costs) only starts after step 7 is merged.

---

## 11. Validation baseline

Measured on this working tree, 2026-10-10, branch `chore/share-acb-position` @
`17e1954`, one untracked file (`.github/dependabot.yml`, another session's work —
untouched):

| Command | Result |
|---|---|
| `make check` (bare) | **FAILS** — `error: Failed to spawn: 'pyright'` at the typecheck step (dev extra not installed) |
| `uv sync --extra dev && make check` | **PASS**, exit 0 — `ruff check` clean, `ruff format --check` 117 files, `pyright --warnings src/` 0 errors / 0 warnings, `pytest` **1060 passed, 3 skipped**, coverage **83.35%** (floor 75%) |

The bare failure is the recorded environment gotcha (`eric-pairing-protocol`), not
a code regression. Note it is **stale**: `pyproject.toml:57-68` still declares dev
tooling as the legacy `dev` *extra*, and CI installs with
`uv sync --locked --all-extras`, so the extra *is* present in CI. The
`docs/GOTCHAS.md` entry claims `[dependency-groups] dev` is required — that
remediation has not been applied. *[inference: either the pyproject edit was
reverted, or the gotcha entry was written against a different revision.]*

Coverage context for this work: `data/portfolio.py` is at **60%** and
`execution/rebalance.py` at **63%** — the two modules this design extends — so
AC5's per-module assertion matters more than usual.

---

## 12. Documentation placement

`docs/PORTFOLIO_ANALYTICS_PLAN.md` is tracked but added to `mkdocs.yml`'s
`exclude_docs` (`mkdocs.yml:9-10`, alongside `superpowers/**`), with a comment.

Rationale: the CI `docs` job runs `make build_docs` = `mkdocs build --strict`
(`.github/workflows/ci.yml`), and a page present in `docs/` but absent from `nav`
is a strict-mode warning → build failure. The two alternatives are worse:
publishing an unimplemented roadmap page in the public nav invites exactly the
doc-drift class that issues #30 and #65 exist to eliminate, and
`docs/superpowers/plans/` is gitignored (`.gitignore:76`) so the contract could
not be committed at all.

If Eric prefers it published, the change is one line: move it into `nav`.
Decision **D4**.

---

## 13. Risks, open decisions, deferred work

### Risks

| # | Risk | Mitigation |
|---|---|---|
| R1 | The optimiser's expected-return path deducts a MER from an already net-of-expense series (§2 F3), so "after costs" numbers can disagree between the optimiser and a backtest | Not changed here. Decision **D1**. Keep the new module's output explicitly a *report*, never a return adjustment (§6.6) |
| R2 | No ETF-constituent provider exists | Slice 1 is manual-file look-through; nothing claims provider look-through |
| R3 | `proxy_map.json` misread as exposure metadata (audit F15) | The exposure engine reads `InstrumentRecord.classifications` / constituents only; a fixture should include a `proxy_map` entry that would give the wrong answer if consulted |
| R4 | Breaking `geo_mapping` consumers (`portfolio_optimization.py:434-454`) | New taxonomies are additive; `geo_mapping` semantics unchanged; run `tests/test_portfolio_optimization.py` |
| R5 | A large new module passes the global 75% floor while being thinly tested | Per-module coverage assertion in AC5; issue #34 is the systemic fix |
| R6 | Breaking the 4-tab dashboard contract | New UI lands in a collapsed expander, like `app.py:585-587`; `tests/test_app_streamlit.py` must stay green |
| R7 | Parallel agents: 13 PySharpe worktrees exist (`git worktree list`), and the main checkout holds another session's untracked file | Implement in a fresh `git worktree`; never move HEAD in the main checkout |
| R8 | JSON round-trip precision | ISO-8601 dates, full-precision floats, no `%.6f` formatting on values that AC3 asserts to `1e-12` |
| R9 | `data/` inputs are gitignored, so a user's portfolio store is not backed up by git | Out of scope; the store is user data by design (same as `data/portfolio/*.csv` today) |

### Decisions required from Eric

- **D1** — Is the MER deduction in `SharpeOptimizer` / `AssetLocationEngine`
  intentional (i.e. the observed price series is assumed *gross* of fees) or a
  double count to fix? Evidence: §2 F3. This determines the wording of every
  "after costs" claim the product makes.
- **D2** — Persistence home: new `data/portfolios/*.json` (recommended) vs
  extending `data/portfolio/*.csv` vs a DuckDB table.
- **D3** — Which non-zero defaults are legitimate for `TradeCostModel`, and which
  must be user-entered? (`portfolio_config.json:53` already ships
  `"fx_fee_bps": 150`; that value's provenance is undocumented.)
- **D4** — Publish this plan in the MkDocs nav, or keep it excluded (§12)?

### Explicitly deferred

Sector look-through at scale; currency-hedging analysis; factor exposure
(issue #58); Monte Carlo simulation (#54); inflation/real returns (#55);
withdrawal modelling (#57); hosted multi-user persistence (#60); any tax
optimisation, tax-bracket routing, or tax-loss harvesting (prohibited —
`AGENTS.md` §6); predictive or day-trading features (prohibited — `AGENTS.md`
§3).
