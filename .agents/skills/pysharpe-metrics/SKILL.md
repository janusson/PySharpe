---
name: pysharpe-metrics
description: >-
  Financial performance metrics for PySharpe portfolio analytics. Invoke when
  implementing, auditing, or testing: Sharpe ratio, Sortino ratio, tracking
  error, maximum drawdown, Calmar ratio, covariance/correlation matrices,
  annualized return/volatility from pandas DataFrames of daily price series,
  risk-free rate adjustments, rolling window metrics, and excess return
  calculations. All operations must use vectorized NumPy/pandas, never
  heuristic approximations. Do NOT invoke for optimization solver logic or
  backtest orchestration — those are separate skill domains.
---

# PySharpe Financial Metrics

This skill covers **stateless, vectorized array and DataFrame evaluations**.
Given one or more return series as input (typically daily log or simple returns
in a `pandas.DataFrame` or `numpy.ndarray`), output scalar metrics or rolling
window series. This skill does NOT perform temporal orchestration, walk-forward
loops, or rebalancing state machines — those belong to `pysharpe-backtesting`.

## Module Location

All metric functions are in `src/pysharpe/metrics.py`.

## Core Metrics

### Sharpe Ratio

$$\text{Sharpe} = \frac{\bar{R} - R_f}{\sigma_R}$$

- Input: Periodic returns; the function annualizes the return and subtracts the annual risk-free rate.
- Annualization: Multiply mean by 252, std by sqrt(252) for daily data.
- Vectorized: `(mean * 252) / (std * sqrt(252))` on a 1-D `numpy.ndarray`.
- `risk_free_rate` is an **annual** decimal (e.g. `0.05` for 5% annual).

### Sortino Ratio

- **`sortino_ratio(returns, risk_free_rate, periods_per_year, target_return)`**

$$\text{Sortino} = \frac{\bar{R} - R_f}{\sigma_{\text{downside}}}$$

- Numerator: arithmetic annualised excess return `mean(returns) * periods_per_year - risk_free_rate`.
- Denominator: annualised downside deviation computed against `target_return` (the MAR), expressed in the same periodicity as the input returns.
- The MAR (`target_return`) is **not** conflated with the risk-free rate; `risk_free_rate` appears only in the numerator as excess return.
- Vectorized: `sqrt(mean(min(0, r - target)^2)) * sqrt(periods_per_year)`.

### Calmar Ratio

- **`calmar_ratio(value_series)`**

$$\text{Calmar} = \frac{\text{Annualized Return}}{\lvert \text{Max Drawdown} \rvert}$$

- Takes a DatetimeIndex-ed price series. Returns `inf` when there is no drawdown.

### Tracking Error

- **`tracking_error(returns_a, returns_b, periods_per_year)`**

$$\text{TE} = \sigma(R_{\text{a}} - R_{\text{b}})$$

- Annualized: multiply daily tracking error by sqrt(252).
- Validates that both return series have equal length.

### Covariance & Correlation Matrices

- `numpy.cov(returns.T)` for covariance, `numpy.corrcoef(returns.T)` for
  correlation on transposed DataFrames where rows are time and columns are
  assets.

## Constraints

- **All operations must be vectorized.** No Python `for` loops over time steps
  in metric calculations.
- **Annualization factor is 252** for daily data (trading days).
- **Risk-free rate is an annual decimal**; `sharpe_ratio` subtracts it from annualized return. `sortino_ratio` uses it only in the numerator as excess return; the downside deviation uses `target_return` (MAR) without adding the risk-free rate.
- **Returns are simple or log returns** — the calling code decides. All
  metrics accept the pre-computed return series.
- **NaN handling**: Metrics should use `np.nanmean`, `np.nanstd` or explicitly
  drop NaN periods. Document the behavior per function.

## Scope Boundary

This skill covers ONLY stateless metric computation. It does NOT cover:

- Backtest loops or walk-forward windows → use `pysharpe-backtesting`.
- Portfolio optimization or efficient frontier → use `pysharpe-optimization`.
- Allocation or rebalancing logic → use `pysharpe-allocation`.

## Testing

Run: `uv run pytest tests/test_metrics.py tests/test_analysis_comparison.py`

Tests must use synthetic return data with fixed `numpy.random` seeds. No
network calls. Test edge cases: zero-variance assets, all-negative returns,
single-period series, identical series, and extreme drawdowns.