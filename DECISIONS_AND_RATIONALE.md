# Decisions, constraints and rationale

This is an evidence-based register, not a claim to recover every historical conversation. Labels distinguish project instructions, observed implementation, and open decisions. Where original intent is unknown, the rationale is a stated inference rather than an invented decision record.

## Binding project constraints (`AGENTS.md`)

| Constraint | Rationale / consequence |
| --- | --- |
| Deterministic value averaging is authoritative for the contribution allocator; preserve default opportunity blend of 60% path drift and 40% valuation/mean reversion. | Do not replace the allocator with Markowitz, minimum variance or risk parity, or silently change weights. Separate optimization research already exists; coexistence is not authorization to change the allocator. |
| Broad-market CAD-denominated ETFs; TFSA assumption; no tax-loss harvesting. | Avoid single-stock, options, sentiment, predictive day-trading and gamified features. Apply foreign withholding as yield drag; do not introduce capital-gains/tax-bracket routing under the current rules. Existing broader code is a scope conflict to resolve, not an implicit exception. |
| Financial calculations should be mathematically precise, vectorized and tested; MER is a decimal fraction below 0.10. | Avoid heuristic substitutions and double division by 100. Check tax income fractions sum to one and avoid double counting expenses. |
| No future-dependent fill of historical series; FX rows without coverage are excluded. | Backfill creates lookahead bias. Forward fill must be chronological, but availability, age, tradability and vintage policies still require explicit design. |
| Fixed synthetic test data, no network; bug fixes need a failing regression, same-pattern search and gotcha entry. | Reproducibility and prevention of repeated defects; execute targeted tests before broader gates. |

## Observed design choices

- **Separate layers and paths:** `data/`, `optimization/`, `analysis/`, `execution/` and UI are decoupled but not perfectly pure. For example, `optimise_from_prices` can invoke live FX metadata. Treat in-memory inputs as insufficient to guarantee offline operation.
- **Explicit portfolio config:** current `load_execution_config(None)` and CLI paths use defaults rather than implicitly loading working-directory `portfolio_config.json`. The documented reason in `docs/GOTCHAS.md` is that ambient configuration silently constrained unrelated optimizations. The development skill's contrary statement is stale.
- **Lazy public exports:** `_EXPORT_MAP`, `TYPE_CHECKING`, and `__all__` are all required to make runtime and static public APIs agree. Heavy imports are deferred; settings initialization is not completely lazy.
- **FX and caches are separate:** DuckDB caches yfinance histories; FX conversion occurs separately. Only the concrete yfinance fetcher is wrapped, preserving custom fetcher semantics. CSV collation invalidation must include mtime. Neither TTL nor mtime proves point-in-time market-data provenance.
- **Covariance robustness:** `CLAUDE.md` records eigenvalue clipping, strict PSD validation and explicit solver errors rather than silently substituting equal weights. Confirm the active implementation and its tests before changing numerical floors.
- **Transaction costs:** the documented backtest model charges turnover times slippage plus half the full bid-ask spread, plus order fees. Changing this convention changes results and requires known-answer and walk-forward tests.
- **Bayesian test isolation:** many sampler tests mock PyMC to avoid compiler/environment failures. This provides deterministic unit coverage but is not evidence that real MCMC works; keep integration testing separate and visibly reported.
- **Separate research from allocation:** the optimization workflow uses `EfficientFrontier.max_sharpe` with a shrinkage return default; the VA allocator is a separate path. Current instructions reject using that optimizer as a substitute for the allocator, not the existence of historical optimization code.

## Important unresolved decisions

1. **Historical time contract:** exchange calendars/time zones, availability timestamps, staleness, adjusted-price vintages, missing endpoints, listing/delisting, execution and FX direction all need explicit semantics. See `docs/temporal_leakage.md` when present. Prefix invariance is necessary but alone cannot establish investability.
2. **Supported product/tax scope:** choose whether legacy multi-account/taxable features are research-only or supported, and reconcile them with governing TFSA rules. Until then follow `AGENTS.md` for changes and do not present a legal/tax conclusion as independently verified.
3. **Sharpe and DCA definitions:** arithmetic vs geometric and annualization semantics, and month horizon/deposit timing respectively, need a deliberate compatibility decision with worked examples. Existing tests may encode old behavior.
4. **Dependency model:** base dependencies currently include GUI/plotting and heavy scientific packages; whether to slim base or keep compatibility is undecided. `dev` is an extra, not the group claimed by some guides.
5. **Offline/reproducibility boundary:** clarify whether unknown currency should error or use a base-currency fallback and how to inject metadata and historical FX into optimization.
6. **Document ownership:** README, MkDocs index, architecture documents and skills duplicate guidance; select canonical sources before removing content. Historical audit snapshots and ignored notes are evidence, not live project plans.

## Knowledge limits

The repository and current working tree are the evidence. The reasons for many older implementations, rejected alternatives, priorities and unpublished changes are not recoverable here. Do not infer consensus from implementation, an old PR reference, an ignored local plan, or a changelog entry. Where a policy conflicts with observed capability, record both and seek an explicit product decision rather than silently deleting functionality.
