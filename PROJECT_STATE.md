# Project state and audit

Snapshot 2026-11-10: local HEAD `82b5891` plus a dirty working tree. See [AGENT_HANDOFF.md](AGENT_HANDOFF.md) for the exact pre-handoff status. This is a static audit of project structure and selected critical paths, not exhaustive line-by-line verification. No new feature, empirical performance, tax compliance, hosted CI, external provider, or release-readiness claim follows from this inventory.

## What exists and maturity

PySharpe provides Canadian-investor portfolio data collection, mathematical analytics, optimization, deterministic value-averaging contributions, rebalance planning, research backtesting, and CLI/dashboard surfaces. Its likely users include ETF investors and quantitative developers; this is inferred from `README.md`, metadata and code, not verified user research. The implementation and test suite are broad, but the evidence reviewed does not establish point-in-time correctness or independent financial validation. `pyproject.toml` labels the project Production/Stable; that classifier is stronger than this audit can substantiate.

| Subsystem | State and degree of completion | Known limitations / next step |
| --- | --- | --- |
| Config and portfolio definitions | Implemented; tests mapped in `docs/TEST_MAP.md`. | Explicit config semantics contradict stale skill guidance; verify paths, cache invalidation and examples on fresh install. |
| Data, cache, FX and proxies | Functional implementation and targeted tests; temporal fixes currently uncommitted. | Provider vintages, quote/FX availability, staleness, proxy bounds/handover and an audit-reported FX direction discrepancy remain unresolved. Establish contract and verify with hand fixtures. |
| Metrics and statistical estimators | Broad metrics and numerical edge-case coverage; Sortino correction in recent history. | Return gaps and Sharpe annualization/mean convention need explicit review; passing tests are not independent mathematical validation. |
| Optimization | Multiple implemented models and covariance hardening; max-Sharpe path is distinct from VA. | Point-in-time and external-FX dependencies complicate in-memory reproducibility. Real PyMC sampling coverage may be mocked or skipped; validate separately. |
| VA allocation and execution | Contribution scoring, whole-share and rebalance planning implemented and tested. | Do not change 60/40 baseline. Audit stale marks, friction, FX and withholding assumptions before operational use. |
| Tax and account features | Existing broader multi-account and tax-related implementation. | TFSA-only instructions conflict with advertised broader functionality; owner must settle supported scope and obtain qualified domain review. Do not infer that existing guardrails themselves constitute harvesting. |
| Backtesting and validation | Costs, calendar/drift paths, walk-forward and statistical tests exist; calendar changes are uncommitted. | Whole-frame filtering, holdings continuity, causal training, signal availability and missing-price policies remain audit concerns; reconcile historical PRs and run prefix-invariance tests. |
| Tactical research | Bounded research prototype with explicit provenance/cost contracts and synthetic tests. | `docs/tactical_research.md` limits claims; vendor verification, market impact and statistical selection effects are not fully covered. |
| CLI/dashboard and DCA | Five CLI commands and four main dashboard tabs; offline demo and cache work are untracked/unstaged. | DCA horizon and contribution timing are a documented unresolved mismatch in `docs/GOTCHAS.md`; validate end-to-end semantics and compatibility. |
| Tests, CI, packaging and docs | Substantial test mapping; CI defines lint, typecheck, coverage, docs, wheel smoke and secret scanning. | Coverage floor is aggregate; real integrations may be mocked. Packaging and onboarding claims drift. No hosted status verified for this checkout. |

## Contradictions and documentary debt

1. `.agents/skills/pysharpe-development/SKILL.md` says portfolio config auto-loads and that Black is a dev dependency; `CLAUDE.md` and inspected config/CLI paths indicate explicit config, while `pyproject.toml` has no Black dependency.
2. `README.md` calls a base installation visualization-free and `.[all]` a development install, while the metadata puts plotting and Streamlit in base dependencies and development tools in the separate `dev` extra. `uv sync` is described as installing a dev group despite no declared dependency group; `docs/GOTCHAS.md` discusses the missing dev extra.
3. `CONTRIBUTING.md` still refers to Black and implies plain pytest mirrors coverage CI; `Makefile` defines Ruff and explicit coverage. README and `docs/index.md` duplicate content and differ in onboarding; example portfolios mentioned in README may be ignored local files and absent from fresh clones.
4. `AGENTS.md` requires TFSA-focused VA policy and prohibits harvesting; README and existing modules describe broader tax and optimization research. Existing capability, advertised support and permitted future development need explicit separation.
5. `docs/architecture.md` describes components as planned and calls `CLAUDE.md` always current; neither statement is a reliable freshness guarantee. Development-skill architecture incorrectly puts FX conversion inside the DuckDB cache. `workflows.py` has a return-model docstring that disagrees with its signature.
6. `docs/GOTCHAS.md` includes duplicate sections for rebalance exceptions, blank account labels and portfolio CSV headers. Preserve until carefully consolidated; duplicated history can contain distinct details.

## Repository artifact inventory

`src/`, `tests/`, `.github/`, `docs/`, `scripts/`, `examples/` and root configuration are the active source and operational areas. `original_program/` is legacy material; its continued necessity was not assessed. Ignored `notes/` and `docs/superpowers/plans/` contain local investigations/plans that are not shared through a normal checkout; review before deciding whether to promote, archive or delete. `site/`, `dist/`, `repomix-output.xml`, coverage outputs, `.venv`, caches and editor/agent histories are local generated or auxiliary artifacts and may be stale. Do not assume files in `data/` are expendable. `make clean` deletes runtime data in several subdirectories.

## Validation and unknowns

The preceding temporal audit reports 1,125 passing, 3 skipped and 83.70% coverage for its historical checkpoint; these are not results independently reproduced here or proof for the current tree. The parallel audits did not run tests, fetch GitHub state, inspect historical credentials, validate tax law, or assess every implementation. This documentation-only handoff does not alter application behavior. Check the final session response for any commands actually run after writing this file. No information outside the accessible repository and present conversation can be reconstructed; absence of prior agent memory is not evidence that no other decisions existed.
