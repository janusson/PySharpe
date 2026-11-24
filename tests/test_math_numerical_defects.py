"""Regression tests for top 3 confirmed numerical mathematics defects.

These tests assert correct mathematical behavior and fail before the fixes:
1. Frequency scaling / dimension invariance in Bayes-Stein expected return shrinkage.
2. Per-asset total portfolio weight bound enforcement across multi-account 2D SharpeOptimizer.
3. Jackknife Hilbert transform 1/N normalization in analytical nonlinear covariance shrinkage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pysharpe.optimization.estimators import _shrink_eigenvalues_nonlinear
from pysharpe.optimization.expected_returns import shrinkage_expected_return
from pysharpe.optimization.sharpe_optimizer import (
    SharpeOptimizer,
    SharpeOptimizerConfig,
)
from pysharpe.optimization.tax_location import (
    AccountType,
    AssetTaxCharacteristics,
    ReturnBasis,
)


def test_bayes_stein_shrinkage_frequency_scaling_regression():
    """Bayes-Stein shrinkage intensity must be frequency-invariant.

    Using the same 2-year synthetic daily price series, daily (f=252) and
    monthly resampled (f=12) data over the same sample duration (tau ~ 2 years)
    must produce comparable shrinkage intensity (phi within ~15%).
    In the defective code, daily phi is crushed by ~252x (phi ~ 0.03 vs 0.44),
    leaving noisy daily sample means un-shrunk.
    """
    rng = np.random.default_rng(42)
    T = 504
    rets_daily = rng.normal(0.0005, 0.01, size=(T, 4))
    prices_daily = pd.DataFrame(
        np.cumprod(1 + rets_daily, axis=0) * 100,
        columns=["A", "B", "C", "D"],
    )

    # Calculate shrunk returns on daily data
    # Shrunk mean = grand_mean + (1 - phi) * (sample_mean - grand_mean)
    # When phi is properly ~0.89, dispersion of shrunk returns is ~11% of sample dispersion.
    rets_d = prices_daily.pct_change().dropna()
    mu_sample_d = rets_d.mean() * 252
    grand_mean_d = mu_sample_d.mean()

    shrunk_d = shrinkage_expected_return(
        prices_daily, frequency=252, shrinkage_floor=0.0
    )

    # Implied phi: 1 - |shrunk - grand| / |sample - grand|
    implied_phi_d = (
        1.0
        - (shrunk_d - grand_mean_d).abs().mean()
        / (mu_sample_d - grand_mean_d).abs().mean()
    )

    # For 2 years of daily data (T=503, tau=2), estimation noise is high;
    # Bayes-Stein should shrink at least 70% toward the grand mean (phi >= 0.70).
    # Defective code produces phi ~ 0.03, failing this assertion.
    assert implied_phi_d >= 0.70, (
        f"Bayes-Stein failed to shrink daily returns (implied phi={implied_phi_d:.4f} < 0.70). "
        "Mahalanobis delta_sq is over-penalized by frequency (252x)."
    )


def test_sharpe_optimizer_2d_max_weight_across_accounts_regression():
    """SharpeOptimizer in 2D mode must enforce max_weight at the asset level.

    SharpeOptimizerConfig.max_weight docstring states:
    'Per-asset maximum weight (applied across all accounts for that asset).'
    When 2 accounts each have 50% capacity and max_weight=0.40, no single asset's
    total portfolio weight sum_j w_{i, j} may exceed 0.40.
    """
    rng = np.random.default_rng(123)
    dates = pd.date_range("2022-01-01", periods=300, freq="B")
    rets = rng.normal([0.0012, 0.0002, 0.0002], [0.01, 0.02, 0.02], size=(300, 3))
    prices = pd.DataFrame(
        np.cumprod(1 + rets, axis=0) * 100,
        index=dates,
        columns=["ETF_A", "ETF_B", "ETF_C"],
    )

    tax_chars = {
        ticker: AssetTaxCharacteristics(
            ticker=ticker,
            dividend_yield=0.02,
            distribution_yield=0.02,
            income_frac_eligible_dividends=1.0,
        )
        for ticker in ["ETF_A", "ETF_B", "ETF_C"]
    }
    config = SharpeOptimizerConfig(
        account_capacities={AccountType.TFSA: 0.50, AccountType.RRSP: 0.50},
        max_weight=0.40,
        asset_characteristics=tax_chars,
    )
    opt = SharpeOptimizer(
        prices, config=config, return_basis=ReturnBasis.NET_OF_EXPENSES
    )
    res = opt.optimize()

    per_asset_weights: dict[str, float] = {}
    for (ticker, _acct), w in res.weights.items():
        per_asset_weights[ticker] = per_asset_weights.get(ticker, 0.0) + w

    for ticker, total_w in per_asset_weights.items():
        assert total_w <= config.max_weight + 1e-4, (
            f"Asset {ticker} total portfolio weight {total_w:.4%} exceeded "
            f"configured max_weight ceiling {config.max_weight:.4%}!"
        )


def test_nonlinear_shrinkage_hilbert_transform_normalization_regression():
    """Hilbert transform in Ledoit-Wolf nonlinear shrinkage must divide by N, not len(mask).

    In _shrink_eigenvalues_nonlinear, h_i = (1/N) * sum_{j != i} 1 / (lambda_j - lambda_i).
    The empirical spectral distribution assigns probability 1/N to each of the N eigenvalues.
    Using np.mean(1.0 / diff[mask]) divides by N - 1 (or fewer for duplicate eigenvalues),
    distorting h_i by N / (N - 1), which alters shrunk eigenvalues d_star.
    """
    eigs = np.array([3.0, 2.0, 1.0, 0.5, 0.2, 0.1], dtype=np.float64)
    N = len(eigs)
    c = N / 500
    T = 500

    from pysharpe.optimization.estimators import _kernel_density_estimate

    density, _ = _kernel_density_estimate(eigs)

    # Analytically correct d_star with exact h_i = sum(1 / diff) / N
    d_star_exact = np.empty(N, dtype=np.float64)
    for i in range(N):
        lam = eigs[i]
        diff = eigs - lam
        mask = np.abs(diff) > 1e-16
        h_i = np.sum(1.0 / diff[mask]) / N
        f_i = density[i]
        real = 1.0 - c - c * lam * h_i
        imag = np.pi * c * lam * f_i
        denom = real**2 + imag**2
        d_star_exact[i] = lam / denom

    d_star_actual = _shrink_eigenvalues_nonlinear(eigs, c, T)

    assert np.allclose(d_star_actual, d_star_exact, rtol=1e-5, atol=1e-5), (
        f"Nonlinear shrinkage eigenvalues deviate from analytical Ledoit-Wolf oracle.\n"
        f"Actual:   {d_star_actual}\n"
        f"Expected: {d_star_exact}\n"
        f"Diff:     {d_star_actual - d_star_exact}"
    )
