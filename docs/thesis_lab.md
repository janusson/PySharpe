# Portfolio Thesis Lab

A *thesis* is a dated, falsifiable statement about a user-supplied ETF basket
relative to a named benchmark. `pysharpe.analysis.thesis` validates the
definition, aligns one price panel, evaluates both legs through a single
estimator chain, and reports a test outcome that the definition declared in
advance together with the standing of the evidence behind it.

The feature answers five questions and stops there:

1. What is the stated hypothesis? (`ThesisDefinition.hypothesis`)
2. Against which benchmark? (`ThesisDefinition.benchmark_ticker` and
   `benchmark_rationale`)
3. Did the basket behave differently historically? (`ThesisComparison`)
4. Is the difference large relative to uncertainty? (`t_statistic`, `p_value`,
   `critical_value`, `annualized_tracking_error`)
5. Does the evidence support, fail to support, or fail to resolve the
   hypothesis? (`statistical_result` and `evidence_context`, summarised by the
   derived `verdict`)

Those answers are never converted into advice. The module is pure: it fetches
nothing, persists nothing, and recommends nothing.

## Verified current architecture

Facts below were read from `main` at commit `e4a6be1` with a clean working tree.

| Area | What exists | What it does not do |
| --- | --- | --- |
| Comparison | `analysis/comparison.py::compare_two_funds` | Two single tickers only; fetches through `CollationService`; reports no uncertainty, no verdict, no basket |
| Backtest | `analysis/backtest_engine.py::HistoricalBacktester`, `WalkForwardBacktester` | Simulates a trading strategy with rebalancing and costs; no hypothesis record, no benchmark verdict |
| Tactical research | `analysis/tactical_momentum.py` | Provenance-checked strategy simulation with a versioned JSON contract; no thesis record |
| Overlap | `analysis/portfolio_overlap.py` | Pure weight-space overlap from caller-supplied constituents; no prices, no performance |
| X-ray | `analysis/xray.py` | Holdings-snapshot risk and tax drag; no benchmark comparison |
| Persistence | `data/portfolio.py::PortfolioDefinition`, `PortfolioRepository` | A ticker list per CSV file. No store, no saved weights, no hashes |
| Validation | `validation/sample_size.py`, `validation/metrics.py`, `validation/resampling.py` | Trade-count adequacy and trial accounting; nothing that ranks a basket against a benchmark |
| Presentation | `cli.py` (`optimise`, `rebalance`, `allocate`, `simulate-dca`, `plot`), `app.py` + `app/analytics.py` | No thesis entry point, no saved-model browser |

There was no pre-existing thesis, hypothesis, or evidence-tier code in the tree,
and the only open pull request (#155) is a Dependabot bump.

## Reusable components

| Need | Source of truth | How it is used |
| --- | --- | --- |
| Simple returns | `metrics.compute_returns` | Constituent and benchmark returns, one code path for both legs |
| CAGR | `metrics.cagr` | Geometric annual return of each leg's value path |
| Volatility | `metrics.annualize_volatility` | Both legs, same `periods_per_year` |
| Drawdown | `metrics.maximum_drawdown` | Both legs, from the same value-path construction |
| Sharpe, Sortino | `metrics.sharpe_ratio`, `metrics.sortino_ratio` | Both legs, same risk-free rate |
| Tracking error | `metrics.tracking_error` | Active-return dispersion under its strict index contract |
| Provenance | `analysis.tactical_momentum.MarketDataProvenance` | Declares source, retrieval date, currency, price basis |
| JSON contract | `analysis.portfolio_overlap.py` `to_dict`/`to_json` convention | `schema_version`, `sort_keys`, `allow_nan=False` |
| Errors | `exceptions.DataValidationError` | Actionable message plus `suggestion` |

## Conflicts with repository rules, and their resolution

- `metrics.tracking_error` rejects mismatched or duplicated indexes rather than
aligning them, because silent label alignment previously produced plausible
statistics for a different sample (`docs/GOTCHAS.md`, 2026). **Resolution:** the
thesis module aligns explicitly before calling it and never forwards unaligned
series.
- Forward- and backward-filling are prohibited for historical time series.
**Resolution:** alignment is listwise deletion across the declared series only;
no fill of any kind exists in the module. A caller must supply real observations.
- New public symbols must be registered in `_EXPORT_MAP`, `TYPE_CHECKING`, and
`__all__` in `src/pysharpe/__init__.py`. **Resolution:** all six symbols are
registered; `__all__` is derived from `_EXPORT_MAP`.
- `mkdocs build --strict` fails on any page missing from `mkdocs.yml`. A strict
build also requires every module to appear in the generated `docs/api.md`, which
`scripts/generate_api_docs.py` produces from the source tree. **Resolution:** the
module is picked up automatically and this page is added to the navigation.
- `tests/test_test_map_coverage.py` requires a `docs/TEST_MAP.md` row for every
test module. **Resolution:** added.
- The allocator, the 60/40 opportunity blend, and the value-averaging strategy
are authoritative (`AGENTS.md` §6). **Resolution:** this feature reads none of
them and changes none of them.

## Data model

Immutable frozen records, in the style of `PortfolioOverlapResult`:

- `ThesisDefinition` — `thesis_id`, `name`, `hypothesis`, `benchmark_ticker`,
  `constituents` (ordered `(ticker, weight)` pairs), `base_currency`, `as_of`,
  `basket_provenance`, `benchmark_provenance`, `benchmark_rationale`,
  `expected_direction`, `confidence_level`, `min_observations`, `start`, `end`,
  `status`, `notes`.
- `ThesisEvaluation` — the definition, `statistical_result`, `evidence_context`,
  the derived `verdict` label, `basket`, `benchmark`, `comparison`, `sample`,
  `warnings`, `assumptions`, `unknowns`.
- `ThesisLegMetrics` — `observations`, `cagr`, `annualized_volatility`,
  `maximum_drawdown`, `sharpe_ratio`, `sortino_ratio`,
  `largest_position_weight`, `effective_holdings`.
- `ThesisComparison` — `annualized_active_return`, `annualized_tracking_error`,
  `return_correlation`, `t_statistic`, `p_value`, `critical_value`, `alpha`,
  `test_metric`, `expected_direction`.
- `ThesisSample` — `first_observation`, `last_observation`,
  `aligned_observations`, `excluded_observations`, `years`.

Two statuses are deliberately separate. `ThesisDefinition.status`
(`draft`/`tested`/`unsupported`/`rejected`) is the researcher's own lifecycle
declaration. It is never read to decide an evaluation outcome, and never
influenced by one.

`None` in `ThesisLegMetrics` means *unknown*, never zero. The benchmark's
`largest_position_weight` and `effective_holdings` are `None` because no
constituent data is supplied for the benchmark and none is invented.

## Public API

```python
from datetime import date
import pandas as pd
from pysharpe import MarketDataProvenance, ThesisDefinition, evaluate_thesis

provenance = MarketDataProvenance(
    source="collated_prices_cad.csv",
    retrieved_at=pd.Timestamp("2025-02-01"),
    currency="CAD",
    price_basis="total_return_index",
)

thesis = ThesisDefinition(
    thesis_id="thesis-2025-01-ex-canada",
    name="Ex-Canada equity tilt",
    hypothesis="A 60/40 VFV/VIU basket outearns VEQT.TO over the stated window.",
    benchmark_ticker="VEQT.TO",
    constituents=(("VFV.TO", 0.6), ("VIU.TO", 0.4)),
    base_currency="CAD",
    as_of=date(2024, 12, 31),
    basket_provenance=provenance,
    benchmark_provenance=provenance,
    benchmark_rationale="VEQT.TO is the all-equity opportunity cost for a CAD holder.",
    expected_direction="outperform",
    confidence_level=0.95,
    min_observations=252,
)

evaluation = evaluate_thesis(thesis, prices)  # prices: DataFrame of levels
print(evaluation.statistical_result, evaluation.evidence_context)
print(evaluation.verdict, evaluation.comparison.t_statistic)
payload = evaluation.to_dict()  # versioned, JSON-compatible
serialized = evaluation.to_json()
```

`ThesisDefinition.to_dict()` / `ThesisDefinition.from_dict()` round-trip the
definition contract. They are a serialization boundary, not a store.

## Metric and alignment policy

1. **One panel, one index.** Only the declared constituents and the benchmark
   ticker are read; other columns are ignored. The index must be timezone-naive,
   unique, increasing, and the prices positive where present.
2. **Explicit window.** `start` and `end` are inclusive calendar dates compared
   against the normalized index. Observations outside are not read.
3. **Listwise alignment.** Rows missing any declared series are dropped, never
   filled. Both legs therefore share one observation set; the count is reported
   as `sample.aligned_observations` and the dropped rows as
   `sample.excluded_observations`.
4. **Basket path.** Constituent simple returns are weighted by the declared
   weights and compounded from a level of 1.0. Constant weights are equivalent
   to costless daily rebalancing; this is stated in `assumptions` rather than
   being left implicit.
5. **Benchmark path.** Built from its own returns through the identical code
   path, so return basis, frequency, currency, and compounding match.
6. **Annualisation.** One `periods_per_year` and one `risk_free_rate` serve both
   legs. CAGR uses the same `365.25`-day year as `metrics.cagr`.
7. **Definitions with unknown returns are rejected.** Every declared weight must
   be greater than zero and at most one, and the weights must sum to 1.0 within
   `WEIGHT_TOLERANCE`. A shortfall is not renormalised and not treated as a cash
   leg, because cash has no supplied return.
8. **Zero-weight constituents are rejected.** A 0% row has no economic effect but
   would still demand a price column, shrink the listwise-aligned sample, and so
   be able to flip a result. Rejecting it during definition validation keeps the
   declaration honest: every constituent is a funded position and every declared
   series is one the hypothesis actually tests.
9. **Costs.** No transaction, FX, withholding-tax, or MER adjustment is applied.
   Both legs are used as supplied; the declared `price_basis` metadata says what
   that basis is. Every unmodelable quantity is listed in `unknowns`.

## Uncertainty and statistical policy

The tested quantity is `annualized_active_return`: the arithmetic annualised
mean of the periodic active return series (basket minus benchmark). It is
deliberately not a geometric difference, which would mix bases with the Sharpe
numerator; the geometric view is visible as the two legs' CAGR. Annualisation
is a display transformation only — the statistic is computed on periodic
moments and is therefore invariant to `periods_per_year`.

### Newey-West conventions, stated rather than assumed

| Choice | Value |
| --- | --- |
| Autocovariance | `gamma_k = sum(e[t] e[t-k]) / (n - 1)`, the same divisor at every lag, so `gamma_0` is the unbiased sample variance |
| Kernel | Bartlett, `w_k = 1 - k / (L + 1)` |
| Bandwidth | `L = min(n - 1, ceil(4 (n / 100) ** (2 / 9)))`, the Newey-West (1994) automatic rule |
| Standard error | `sqrt(lrv / n)` |
| Finite-sample correction | none |
| Reference value | `p_value` and `critical_value` use the standard normal distribution |

These are choices, not the only defensible ones. The bandwidth is the
Newey-West (1994) rule at `ceil`, the same rule `statsmodels` uses; the divisor
is `n - 1` at every lag, which makes the estimate reproduce `statsmodels`'
`cov_hac` exactly at the same bandwidth (`1/n` would differ by a factor
`sqrt(n / (n - 1))`). The normal reference is an asymptotic approximation: no
finite-sample `t` correction is applied, and small samples are flagged through
`min_observations` instead.

Critical values are one-sided for `outperform` and `underperform`, two-sided for
`diverge`.

### Multiple theses are not corrected for

Searching many theses for one that clears 95% inflates the false-positive rate,
and this module does not adjust for it. That risk is exported in `unknowns` as
`multiple_comparisons_not_adjusted`; `validation/metrics.py` owns trial
accounting (DSR) for strategy trials and is deliberately not applied to a single
thesis claim.

## Statistical result and evidence context

The test outcome and the standing of the evidence are reported separately.
Neither is complete alone, and presentation layers must show both.

| Field | Values | Meaning |
| --- | --- | --- |
| `statistical_result` | `positive`, `negative`, `inconclusive` | The declared test cleared its threshold in the predicted direction, against it, or neither |
| `evidence_context` | `prospective`, `retrospective` | `prospective` when the first price observation used is on or after `definition.as_of`; otherwise `retrospective` |
| `verdict` | derived label | The two fields combined for display |

| `statistical_result` | `evidence_context` | `verdict` |
| --- | --- | --- |
| `positive` | `prospective` | `supported` |
| `positive` | `retrospective` | `retrospective_support` |
| `negative` | `prospective` | `unsupported` |
| `negative` | `retrospective` | `retrospective_contradiction` |
| `inconclusive` | either | `insufficient_evidence` |

A hypothesis formulated with knowledge of the data it is tested on has not been
confirmed, and the contract never says it has: a retrospective positive result
is `retrospective_support`, not `supported`. The rule is calendar-based and
conservative — if any price observation used predates `as_of`, the whole
result is retrospective.

`inconclusive` also covers the case where aligned observations fall below
`min_observations` and the case where active returns have no dispersion. Under
`expected_direction="diverge"` a `positive` result is a two-sided rejection; a
non-rejection stays `inconclusive` rather than claiming equivalence, which would
need a formal equivalence test.

## Failure modes

Rejected with `DataValidationError` and an actionable `suggestion`:

- empty, non-numeric, non-positive, infinite, non-`DatetimeIndex`, duplicated,
  unsorted, or timezone-aware price panels
- a missing benchmark column, or a missing constituent column
- a window that leaves fewer than three aligned observations
- weights that are zero, negative, non-finite, duplicated, blank, boolean, or do
  not sum to 1.0
- provenance whose currency differs from `base_currency`, a non-finite
  risk-free rate, or a non-positive frequency

Reported instead of raised:

- `short_history`, `excluded_observations`, `zero_dispersion`, and
  `undefined_statistic: <name>` for a Sharpe, Sortino, or correlation that the
  data cannot support
- `evidence_context="retrospective"` when any tested price predates `as_of`

## Persistence strategy

**Blocked, and not invented here.** There is no portfolio store yet: issue #79
(`PortfolioStore`, `schema_version`/`artifact_version`, `portfolio_store_dir`)
and its queue record #89 are unimplemented, and no branch or pull request owns
them. A second on-disk format written only for theses would create the duplicate
persistence layer those issues exist to prevent.

What this slice provides instead is the stable shape such a store needs:
deterministic dictionary and JSON contracts with an explicit `schema_version`,
JSON-safe values only, ISO-8601 dates, and full-precision floats. When #79 lands,
`ThesisDefinition.to_dict()` becomes the record body and `from_dict()` its reader.

The existing on-disk convention it will join is
`data/collation.py::CollationService._write_metadata`, which writes
`artifact_version` from settings next to an ISO-8601 `generated_at`.

## CLI and UI

**Deferred with a stated reason.** A `pysharpe thesis` subcommand would have to
answer three questions this slice deliberately leaves open: where a thesis file
lives, how price panels are selected for a caller, and how `status` transitions
when an evaluation runs. Each answer is a persistence decision owned by #79. For
the same reason there is no Streamlit page: the project rule is that a UI appears
only once the underlying API is complete and tested, and the API's persistence
half is not.

The intended thin command, once the store exists:

```
pysharpe thesis evaluate --thesis theses/ex-canada.json --prices data/exports/cad_prices.csv
```

It would print `statistical_result`, `evidence_context`, `verdict`, the two
legs, `comparison`, and `warnings` from `ThesisEvaluation.to_dict()` without
recomputing anything. A command that prints only `verdict` would be rejected in
review: the two axes are the contractual fields and the label only summarises
them.

## Dependencies and sequencing

| Dependency | State | Effect on this slice |
| --- | --- | --- |
| `metrics` primitives | Present and tested | Reused directly |
| `MarketDataProvenance` | Present | Reused as the provenance record |
| `PortfolioStore` (#79) | Absent | Persistence and CLI blocked; serialization contracts provided |
| Exposure/cost report (#80) | Absent | Benchmark cost differences stay `unknown` |
| Uncertainty in comparison (#39) | Absent | This module reports its own intervals; the dashboard is untouched |
| N-portfolio comparison (#59) | Absent, post-1.0 | Two-leg thesis only |

## Implementation slices

**Slice 1 (this change).** Definition and result records, deterministic
validation, a pure evaluation over a supplied price panel, benchmark comparison
on existing metric primitives, a two-axis outcome (statistical result plus
evidence context) with a derived label, a versioned JSON contract, and focused
tests. No CLI, no UI, no store.

**Slice 2 (recommended next).** Once #79 lands, persist definitions through the
portfolio store and add `pysharpe thesis evaluate` as a thin reader of the same
contract. Prefix-invariance and round-trip tests extend to the stored artefact.

**Slice 3 (optional, only if justified).** Rolling subperiod behaviour or a
Sharpe-difference test. Both need their own uncertainty treatment; adding them
without one would reintroduce the point-estimate problem this slice removes.

## Non-goals

No security discovery, individual-stock analysis, news or sentiment ingestion,
LLM-generated exposures, narrative expected returns, price forecasting, trading
signals, opaque theme scores, automated recommendations, changes to the
value-averaging allocator or its 60/40 score blend, network tests, new databases
or dependencies (`scipy` is already a core dependency), and no unrelated cleanup.

## Verification

```bash
uv run pytest tests/test_analysis_thesis.py tests/test_package_api.py
uv run ruff check . && uv run ruff format --check .
uv run pyright --warnings
uv run mkdocs build --strict
```
