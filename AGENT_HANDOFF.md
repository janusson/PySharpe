# Agent handoff

## Checkpoint and scope

Audit date: 2026-11-10. Local `main` HEAD was `82b5891` ("test: cover critical rebalance, config, and portfolio paths (#119)"); `origin/main` is only the local remote-tracking ref, not freshly fetched. This handoff describes the **working tree**, not a released or clean commit. It was assembled from static inspection and parallel independent audits; not every file or financial formula was independently verified. Git status changes immediately after this handoff as the six new documents are created.

## Critical continuity: preserve the checkout

Before this handoff, `docs/GOTCHAS.md` and `docs/TEST_MAP.md` were staged. Unstaged tracked changes existed in `AGENTS.md`, `CLAUDE.md`, `README.md`, `app.py`, `docs/index.md`, `mkdocs.yml`, `src/pysharpe/analysis/backtest_engine.py`, `src/pysharpe/app/data.py`, `src/pysharpe/data/fetcher.py`, `src/pysharpe/data/linkage.py`, and four associated test files (`tests/test_analysis_backtest_engine.py`, `tests/test_app_helpers.py`, `tests/test_data_linkage.py`, `tests/test_fx_adjustment.py`). Untracked work comprised `demo.py`, `docs/temporal_leakage.md`, `src/pysharpe/app/offline_example.py`, `tests/test_app_analysis_cache.py`, and `tests/test_offline_example.py`.

These are user work, not disposable scratch. The README's offline quickstart and `mkdocs.yml`'s temporal audit reference depend on untracked files. A commit or fresh checkout omitting them may break documentation or onboarding. Review staged and unstaged diffs separately; do not reset, clean, overwrite, stage, commit, or publish without appropriate instruction. `docs/temporal_leakage.md` records an earlier `4211047` checkpoint and previous session claims, not current CI or live PR status. It reports overlap with historical draft PRs #100, #103 and #104; verify their current status and code before integrating. Do not assume historical PR descriptions remain accurate.

## What the next owner must know

- PySharpe combines a deterministic value-averaging (VA) contribution allocator with separate portfolio-optimization and research features. `AGENTS.md` makes VA authoritative for the allocator, preserves its default 60/40 scoring and imposes a TFSA-focused boundary. Existing tax-location, taxable-account and max-Sharpe features are broader; their presence is not authorization to expand them. See [DECISIONS_AND_RATIONALE.md](DECISIONS_AND_RATIONALE.md).
- Historical outputs are not certified point-in-time or investable. Chronological fill is necessary but does not establish price/FX availability, freshness, tradability, vintage correctness, or unbiased universe selection. See `docs/temporal_leakage.md` where available and [BACKLOG.md](BACKLOG.md).
- A CI workflow comment records a historical credential exposure tracked separately. Revocation and current exposure were not verified. Escalate privately to the owner; do not reproduce the credential or treat history rewriting as a substitute for rotation.
- User-facing docs, developer skill instructions and code contradict each other on config autoload, packaging and scope. Prefer `AGENTS.md` for constraints, current source for behavior, `pyproject.toml` and `Makefile` for commands; see [PROJECT_STATE.md](PROJECT_STATE.md).
- Existing full-test figures in the temporal audit are prior-session self-reports for a different checkpoint, not validation for this handoff. See the validation note in [PROJECT_STATE.md](PROJECT_STATE.md).

## Recommended first action

Read [START_HERE.md](START_HERE.md), inspect current status and both diffs, then validate the intended working-tree changes with focused tests and appropriate full gates. Resolve preservation/publication and integration questions before treating this state as a baseline. Do not delete ignored `notes/`, `docs/superpowers/`, `data/`, caches or generated outputs without checking their contents and ownership; local ignored plans and scientific notes may contain otherwise unshared context.

## Documentation map and maintenance

- [START_HERE.md](START_HERE.md): bootstrapping and contribution route.
- [ARCHITECTURE.md](ARCHITECTURE.md): actual entry points, flows and dependencies.
- [PROJECT_STATE.md](PROJECT_STATE.md): maturity, evidence and unresolved contradictions.
- [DECISIONS_AND_RATIONALE.md](DECISIONS_AND_RATIONALE.md): constraints, tradeoffs and non-decisions.
- [BACKLOG.md](BACKLOG.md): prioritized, dependency-aware work.
- `docs/TEST_MAP.md`, `docs/GOTCHAS.md`: detailed operational test and failure records; `CHANGELOG.md` and Git history: historical changes, not proof of present behavior.

Update these snapshot documents when their claims change; do not multiply duplicate canonical guides. Existing published docs were not moved or deleted because their intended ownership and the dirty worktree are unresolved.
