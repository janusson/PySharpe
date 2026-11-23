# Start here: PySharpe

This guide is an orientation, not a substitute for reading the code. Snapshot: 2026-11-10, local checkout at `82b5891` plus substantial staged, unstaged and untracked changes. See [AGENT_HANDOFF.md](AGENT_HANDOFF.md) before touching them. A fresh checkout of that commit will not contain all features described here.

## First 15 minutes

1. Read `AGENTS.md` for binding project constraints, then `CLAUDE.md`, `docs/TEST_MAP.md`, and `docs/GOTCHAS.md` for architecture, test selection and failure patterns. These documents can drift; verify behavior in code.
2. Read [PROJECT_STATE.md](PROJECT_STATE.md) for status and contradictions and [ARCHITECTURE.md](ARCHITECTURE.md) for entry points and data flow. Use [DECISIONS_AND_RATIONALE.md](DECISIONS_AND_RATIONALE.md) before changing financial semantics.
3. Run `git --no-optional-locks status --short` and inspect both `git --no-pager diff` and `git --no-pager diff --cached`. Preserve all existing changes. Do not assume ignored files are disposable.
4. Select a bounded item from [BACKLOG.md](BACKLOG.md), inspect its call sites and tests, and use fixed synthetic fixtures with no network access.

## Set up and run

Python >=3.12 and `uv` are required. `pyproject.toml` defines development tools as an optional **extra**, not a dependency group. Use `uv sync --extra dev` for a development environment; `uv.lock` pins the dependency resolution. Existing `uv sync` guidance claiming it installs a dev group conflicts with the metadata; verify the resulting environment if using that command.

```sh
uv sync --extra dev
uv run pysharpe --help
uv run streamlit run app.py
# In this working tree only, the untracked offline example:
uv run streamlit run demo.py
```

The main dashboard may use live yfinance data; a CSV upload is another input. `demo.py` and its helper are currently untracked and are not available in a fresh checkout until included in a future commit. CLI commands are `optimise`, `allocate`, `rebalance`, `simulate-dca`, and `plot`; use each command's `--help`. Portfolio configuration is **explicit**, not automatically loaded: pass `--config PATH` where supported. See `portfolio_config.example.json` and `proxy_map.json`.

## Test and build

```sh
uv run pytest tests/test_metrics.py  # example; select actual files via docs/TEST_MAP.md
make lint
make typecheck
make test                            # full suite; 75% aggregate coverage floor
make build_docs                      # strict MkDocs build
make build                           # sdist and wheel
```

Run targeted tests first, then appropriate broader gates. CI definitions in `.github/workflows/ci.yml` also include installed-wheel smoke and secret scanning. Mocking PyMC or a passing aggregate coverage floor is not proof of real sampler integration or financial correctness. The pytest Pyright hook is not a substitute for `make typecheck`.

**Do not run `make clean` casually:** it removes files from local data/cache, exports, info, logs and price history as well as build artifacts. `make all` formats source in place.

## Where to work

- Data, prices, FX and proxies: `src/pysharpe/data/`; review `docs/temporal_leakage.md` if present and [BACKLOG.md](BACKLOG.md).
- Metrics and optimization: `metrics.py`, `optimization/`, `portfolio_optimization.py`.
- VA contribution allocation and rebalance: `execution/allocator.py`, `execution/rebalance.py`.
- Historical simulations: `analysis/backtest_engine.py`, `analysis/tactical_momentum.py`, `validation/`.
- User interfaces: `cli.py`, root `app.py`, `src/pysharpe/app/`.

Avoid changing price/FX alignment, return conventions, holdings timing, optimizer defaults, taxes, or allocator score weights without investigating their tests and downstream users. Public lazy exports require updates to `_EXPORT_MAP`, `TYPE_CHECKING`, and `__all__` in `src/pysharpe/__init__.py`. Bug fixes require a failing-then-passing regression, an anti-pattern search, and a `docs/GOTCHAS.md` entry per `AGENTS.md`.
