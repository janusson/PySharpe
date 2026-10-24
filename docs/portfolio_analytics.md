# Portfolio Analytics

PySharpe can persist a named portfolio — its holdings plus the instrument
metadata and ETF look-through rows needed to reproduce an analysis — and report
what it is *exposed to* and what it *costs*. This page documents the
conventions and the deliberate limitations of that engine.

The implementation lives in:

- `src/pysharpe/data/portfolio.py` — the domain records and `PortfolioStore`.
- `src/pysharpe/analysis/portfolio_analytics.py` — the pure exposure/cost engine.
- `src/pysharpe/execution/costs.py` — trade-cost estimation and the
  recurring-expense double-count guard.
- `src/pysharpe/app/portfolio_ui.py` — the Streamlit panel.
- `pysharpe portfolio import | show | costs` — the CLI.

## Persistence

A `PortfolioRecord` is a self-contained, dated snapshot:

```
data/portfolios/<name>.json
```

```json
{
  "schema_version": 1,
  "artifact_version": "v1",
  "name": "demo",
  "base_currency": "CAD",
  "account_type": "TFSA",
  "as_of": "2026-03-31",
  "holdings": [{ "ticker": "VFV.TO", "market_value": 6000.0, "is_cash": false }],
  "instruments": [{ "ticker": "VFV.TO", "mer": 0.0009, "classifications": [] }],
  "constituents": [{ "fund_ticker": "VFV.TO", "constituent_key": "US", "weight": 1.0 }]
}
```

Key rules:

- **Snapshots store inputs, not outputs.** Re-running an analysis on a March
  snapshot reproduces the March answer even after the live metadata changes in
  June. `compute_inputs_hash` is a `sha256` over the canonical record.
- **Analysis is a pure function of the snapshot.** `compute_exposures` /
  `compute_fund_costs` read no other state — no `get_settings()`, no file I/O,
  no network. This mirrors `pysharpe.metrics`.
- **Metadata is append-only.** A corrected MER is a new dated
  `fee_history`/`InstrumentRecord` row; recompute the snapshot to pick it up.
- **Unknown top-level JSON keys are preserved** when a record is rewritten, so
  a future schema can add fields without losing them on a round-trip.

`PortfolioStore` is deliberately separate from `PortfolioRepository` (the
optimiser's ticker-list CSV loader). The CSV contract is unchanged; the JSON
store never writes a CSV.

## Exposure conventions

For holdings with market values `V_i` and weights `w_i = V_i / Σ_j max(V_j, 0)`:

```
E(c) = Σ_i w_i · e(i, c)
```

where `e(i, c)` is the fraction of instrument `i` attributable to category `c`.

- **Weights** use the sum of **non-negative** market values. A negative value
  is excluded from both the numerator and the denominator, logged as a warning,
  and reported in `negative_value_excluded` — shorts are out of scope.
- **Direct instruments** use their `ClassificationRecord` rows. If a taxonomy is
  present it must sum to `1.0 ± 1e-9` (else `DataValidationError`); a *missing*
  taxonomy becomes `UNKNOWN`.
- **ETFs** use recursive look-through of their `ConstituentHolding` rows
  (`e_fund(i, c) = Σ_k θ(i,k) · e(k, c)`). A row whose key names another
  instrument is recursed into; for the `region` taxonomy, a key with no
  instrument record (e.g. an ISO country code) is treated as a literal country
  sleeve. Recursion is depth-capped (`max_depth`, default 3); a cycle raises
  `DataValidationError`; a self-referential constituent is rejected at
  construction.
- **Residuals are explicit.** If `Σ_k θ(i,k) < 1`, the remainder is reported as
  `UNCLASSIFIED`. It is **never** renormalised into named categories.
- **Cash** (`is_cash`, or ticker `CASH`) is reported under the `Cash` category
  in every taxonomy with a `0` MER.
- **Every exposure sums to 1.0** (`± 1e-12`) per taxonomy — asserted, not hoped.
- **Coverage is reported, not enforced:**
  `coverage(t) = Σ_{c ∉ {UNKNOWN, UNCLASSIFIED, Cash}} E(c)`.
  `invested_weight = 1 − E(Cash)` is reported separately and never conflated
  with coverage.
- **Provenance** is aggregated per category: `is_estimate` is true if any
  contributor is an estimate, `stale` is true when any contributor is older
  than `max_age_days` (from the snapshot's `as_of`), and `oldest_retrieved_at`
  is the most conservative (earliest) timestamp.

## Fund-cost conventions

- **MERs are decimal fractions** (`0.0009`), never percentage points. Values
  `≥ 0.10` are rejected at construction and at every parse entry point.
- **Two MER figures are reported**, because a missing fee must never become a
  silent zero:

  | Field | Definition |
  |---|---|
  | `weighted_mer_known` | `Σ w_i m_i / known_weight` (over known fees) |
  | `weighted_mer_lower_bound` | `Σ w_i m_i` (un-renormalised lower bound) |
  | `estimated_expense_lower_bound` | `Σ V_i m_i` CAD/yr (over known fees) |
  | `known_weight` / `unknown_weight` | weights with / without a known MER |
  | `is_lower_bound` | `unknown_weight > 0` |

  With full coverage the two MER figures coincide and a single "portfolio MER"
  may be quoted.
- **Management fee vs MER:** `mer − management_fee` is shown **only when both
  are known**. One is never derived from the other, and `management_fee > mer`
  raises `DataValidationError`.
- **Effective dates:** an instrument may carry a dated `fee_history`. A snapshot
  dated `S` uses the row with the greatest `as_of ≤ S`; if `S` precedes every
  row the expense is `UNKNOWN` and is **never** extrapolated backwards.
- **These are estimates** from stated rates and stated portfolio values, not
  invoices for a realised charge. Cash and missing fees never contribute a
  fabricated zero.

## Trading-cost conventions

`TradeCostModel` and `estimate_order_costs` estimate costs for *proposed*
orders:

```
cost = Σ_orders [ commission_per_order
                + |notional| · (slippage_pct + spread_pct/2)
                + fx_converted_notional · fx_fee_bps/10_000 ]
```

- Units mirror the backtest engine: `spread_pct` is the **full** quoted bid-ask
  spread, charged as a half-spread per side.
- **Actual recorded charges** (e.g. a broker statement's commission) are read
  from `TransactionRecord.commission`, never re-derived here.
- A `zero_cost_assumed` flag marks a projection where every component is zero —
  a commission-free trade is not assumed to be cost-free.
- No broker fee schedule is hardcoded; defaults are `0.0` or sourced from
  `portfolio_config.json` / the user.
- **FX is counted once.** `build_rebalance_plan` already applies the FX fee by
  scaling the allocation; the estimator reads that result rather than applying
  the fee a second time.

## The recurring-expense double-count rule (correctness-critical)

Observed ETF adjusted-close series are **already net of fund expenses**. Any
code that subtracts a MER from such a series double-counts the fee. Every
return series therefore carries an explicit basis:

| Basis | Meaning | May a MER be deducted? |
|---|---|---|
| `net_of_expenses` | observed adjusted prices | **No** |
| `gross_of_expenses` | synthetic, built from underlying assets | **Yes, once** |
| `estimated_net` | a fund fee already removed | **No** |

`deduct_recurring_expense(returns, annual_mer=..., basis=...)` enforces this:
it raises `DataValidationError` for `net_of_expenses` / `estimated_net` series
and pro-rates a single deduction (`annual_mer / periods_per_year`) for a
`gross_of_expenses` series. The `HistoricalBacktester` applies only *trading*
costs to observed prices — never a MER. The fund-cost figures produced by
`compute_fund_costs` are a **report**, not a return adjustment, and must never
be fed back into the backtester or optimiser as an extra deduction.

## Data limitations (honest scope)

- **No ETF-constituent provider exists.** Look-through is *user-supplied*
  `constituent` files only. A fund with no constituent rows is classified by its
  declared `ClassificationRecord` or falls to `UNKNOWN`; it is never guessed.
- **`proxy_map.json` is not exposure metadata.** It is a price-history backfill
  map; the exposure engine never reads it.
- **`portfolio import` requires a value column.** Share-only exports need a
  value; share→value resolution via latest prices is deferred.
- **Cash currency, FX revaluation of cost bases, sector look-through at scale,
  drift-over-time reporting, and tax optimisation are out of scope** (TFSA: no
  tax-loss harvesting, no capital-gains optimisation — see `AGENTS.md`).

## Usage

```bash
pysharpe portfolio import --portfolio demo --holdings data/portfolio/current_state.csv
pysharpe portfolio show   --portfolio demo --taxonomy region
pysharpe portfolio costs  --portfolio demo --orders orders.csv --commission 4.95
```

The same report object (`analyse_portfolio`) backs the CLI and the
**Portfolio Analytics** expander in the dashboard, so the numbers agree by
construction.
