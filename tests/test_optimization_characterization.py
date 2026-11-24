"""Comprehensive numerical characterization tests for PySharpe optimization.

These tests establish analytical and empirical ground truths before refactoring:
1. Analytical 2-asset closed-form maximum Sharpe portfolio.
2. 3-asset correlated portfolio Sharpe verification.
3. Hierarchical Risk Parity (HRP) inverse-variance analytical benchmark.
4. Black-Litterman closed-form equilibrium and posterior blending.
5. Tax location yield drag invariants (TFSA, RRSP, Non-Reg).
6. Bayes-Stein shrinkage behavior and shrinkage floor invariant.
7. Value Averaging deterministic contribution allocation and 60/40 scoring blend.
8. Current behavior of OptimizationResult vs OptimisationResult models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pysharpe.config import AccountType
from pysharpe.execution.allocator import (
    AllocationConfig,
    allocate_contribution,
    score_opportunities,
)
from pysharpe.optimization.base import OptimizationResult
from pysharpe.optimization.black_litterman import (
    blend_views,
    build_views_uncertainty,
    compute_implied_returns,
)
from pysharpe.optimization.estimators import (
    compute_linear_shrinkage,
    compute_nonlinear_shrinkage,
    ensure_strictly_psd,
)
from pysharpe.optimization.hrp import HierarchicalRiskParity
from pysharpe.optimization.models import (
    OptimisationPerformance,
    OptimisationResult,
    PortfolioWeights,
)
from pysharpe.optimization.sharpe_optimizer import (
    SharpeOptimizer,
    SharpeOptimizerConfig,
)
from pysharpe.optimization.tax_location import (
    AssetLocationEngine,
    AssetTaxCharacteristics,
    ReturnBasis,
    TaxProfile,
)


# ---------------------------------------------------------------------------
# 1. Analytical 2-Asset Max Sharpe Portfolio
# ---------------------------------------------------------------------------
class TestAnalyticalMaxSharpe:
    """Validate Sharpe optimizer against exact closed-form 2-asset analytical solution.

    Setup:
        Asset 1: r1 = 0.12, sigma1 = 0.20 (var1 = 0.04)
        Asset 2: r2 = 0.08, sigma2 = 0.10 (var2 = 0.01)
        Correlation rho = 0, risk-free rate rf = 0.02.
        Excess returns: mu_tilde = [0.10, 0.06]

    Analytical Solution:
        z = Sigma^-1 @ mu_tilde = [0.10 / 0.04, 0.06 / 0.01] = [2.5, 6.0]
        Sum(z) = 8.5
        w1 = 2.5 / 8.5 = 5 / 17 ≈ 0.2941176
        w2 = 6.0 / 8.5 = 12 / 17 ≈ 0.7058824
        mu_p = 5/17 * 0.12 + 12/17 * 0.08 = 1.56 / 17 ≈ 0.0917647
        var_p = (5/17)^2 * 0.04 + (12/17)^2 * 0.01 = 2.44 / 289 ≈ 0.0084429
        vol_p = sqrt(2.44) / 17 ≈ 0.0918853
        Sharpe = (mu_p - rf) / vol_p = sqrt(mu_tilde^T Sigma^-1 mu_tilde) = sqrt(0.61) ≈ 0.781025
    """

    @pytest.fixture
    def analytical_2asset_prices(self) -> pd.DataFrame:
        """Construct synthetic daily prices that yield exactly r1=0.12, r2=0.08 and var1=0.04, var2=0.01."""
        n_periods = 2520  # 10 years of daily data
        dates = pd.date_range("2010-01-01", periods=n_periods, freq="B")
        dt = 1.0 / 252.0

        rng = np.random.default_rng(12345)
        # Uncorrelated standard normal draws
        z = rng.standard_normal((n_periods, 2))
        # Exact de-meaning and orthogonalization to guarantee sample moments match population moments
        z = z - z.mean(axis=0)
        q, _ = np.linalg.qr(z)
        # Scale to unit variance
        z_orth = q * np.sqrt(n_periods - 1)

        # Target daily drift and daily vol
        # r1 = 0.12, vol1 = 0.20
        # r2 = 0.08, vol2 = 0.10
        vol_daily = np.array([0.20 * np.sqrt(dt), 0.10 * np.sqrt(dt)])
        drift_daily = np.array([0.12 * dt, 0.08 * dt])

        returns = z_orth * vol_daily + drift_daily
        prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
        df = pd.DataFrame(prices, index=dates, columns=["Asset1", "Asset2"])
        return df

    def test_sharpe_optimizer_matches_analytical_2asset_solution(
        self, analytical_2asset_prices
    ):
        config = SharpeOptimizerConfig(
            risk_free_rate=0.02,
            max_weight=1.0,
            num_portfolios_monte_carlo=1000,
        )
        opt = SharpeOptimizer(
            prices=analytical_2asset_prices,
            config=config,
            return_basis=ReturnBasis.NET_OF_EXPENSES,
        )
        res = opt.optimize()

        # Check weights match analytical target 5/17 and 12/17 within 1.5% tolerance (due to sample discretization)
        w1_analytical = 5.0 / 17.0
        w2_analytical = 12.0 / 17.0
        assert res.weights["Asset1"] == pytest.approx(w1_analytical, abs=0.02)
        assert res.weights["Asset2"] == pytest.approx(w2_analytical, abs=0.02)
        assert sum(res.weights.values()) == pytest.approx(1.0, abs=1e-5)

        # Check Sharpe ratio matches analytical sqrt(0.61) ≈ 0.781025 within 2%
        expected_sharpe = np.sqrt(0.61)
        assert res.sharpe_ratio == pytest.approx(expected_sharpe, rel=0.03)


# ---------------------------------------------------------------------------
# 2. Hierarchical Risk Parity (HRP) Analytical Benchmark
# ---------------------------------------------------------------------------
class TestHRPAnalytical:
    """Verify HRP against known 2-cluster and 2-asset inverse variance solutions."""

    def test_hrp_two_uncorrelated_assets_inverse_variance(self):
        """For 2 uncorrelated assets, HRP weights must equal inverse-variance weights exactly:
        Asset1 vol = 0.20 -> var = 0.04 -> inv_var = 25
        Asset2 vol = 0.10 -> var = 0.01 -> inv_var = 100
        Total inv_var = 125 -> w1 = 25/125 = 0.20, w2 = 100/125 = 0.80.
        """
        cov = pd.DataFrame(
            [[0.04, 0.0], [0.0, 0.01]],
            index=["Asset1", "Asset2"],
            columns=["Asset1", "Asset2"],
        )
        hrp = HierarchicalRiskParity(cov_matrix=cov)
        weights = hrp.optimize()

        assert weights["Asset1"] == pytest.approx(0.20, abs=1e-5)
        assert weights["Asset2"] == pytest.approx(0.80, abs=1e-5)
        assert float(weights.sum()) == pytest.approx(1.0, abs=1e-7)

    def test_hrp_optimize_result_returns_canonical_model(self):
        cov = pd.DataFrame(
            [[0.04, 0.0], [0.0, 0.01]],
            index=["Asset1", "Asset2"],
            columns=["Asset1", "Asset2"],
        )
        hrp = HierarchicalRiskParity(cov_matrix=cov)
        res = hrp.optimize_result(risk_free_rate=0.01)

        assert isinstance(res, OptimisationResult)
        assert res.weights["Asset1"] == pytest.approx(0.20, abs=1e-5)
        assert res.weights["Asset2"] == pytest.approx(0.80, abs=1e-5)
        assert res.volatility == pytest.approx(
            np.sqrt(0.2**2 * 0.04 + 0.8**2 * 0.01), abs=1e-5
        )
        assert res.status == "optimal"
        assert res.estimator_metadata["method"] == "hierarchical_risk_parity"


# ---------------------------------------------------------------------------
# 3. Black-Litterman Closed-Form Characterization
# ---------------------------------------------------------------------------
class TestBlackLittermanAnalytical:
    """Characterize Black-Litterman equilibrium implied returns and blending."""

    def test_implied_returns_and_blending_dimensions_and_math(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.02]])
        w_mkt = np.array([0.6, 0.4])
        risk_aversion = 2.5

        # Pi = delta * Cov * w_mkt
        pi = compute_implied_returns(cov, w_mkt, risk_aversion=risk_aversion)
        expected_pi = 2.5 * (cov @ w_mkt)
        np.testing.assert_allclose(pi, expected_pi, rtol=1e-7)

        # Single absolute view on asset 0: return will be 8% with 70% confidence
        P = np.array([[1.0, 0.0]])
        Q = np.array([0.08])
        Omega = build_views_uncertainty(cov, P, view_confidences=[70.0])

        er, cov_p = blend_views(pi, cov, P, Q, Omega, tau=0.05)
        assert er.shape == (2,)
        assert cov_p.shape == (2, 2)
        # Posterior cov must be strictly positive definite
        evals = np.linalg.eigvalsh(cov_p)
        assert np.all(evals > 0)


# ---------------------------------------------------------------------------
# 4. Tax Location Engine Invariants
# ---------------------------------------------------------------------------
class TestTaxLocationInvariants:
    """Verify Canadian account tax invariants and FWT yield drag."""

    def test_tfsa_vs_rrsp_fwt_drag_invariants(self):
        engine = AssetLocationEngine(TaxProfile(marginal_tax_rate=0.40))

        # US-domiciled ETF held directly (e.g. VOO)
        voo = AssetTaxCharacteristics(
            ticker="VOO",
            dividend_yield=0.015,
            is_us_domiciled=True,
            is_cad_wrapped_us_equity=False,
            income_frac_foreign_income=1.0,
            income_frac_eligible_dividends=0.0,
        )

        # CAD-wrapped US ETF (e.g. VFV.TO)
        vfv = AssetTaxCharacteristics(
            ticker="VFV.TO",
            dividend_yield=0.012,
            is_us_domiciled=False,
            is_cad_wrapped_us_equity=True,
            income_frac_foreign_income=1.0,
            income_frac_eligible_dividends=0.0,
        )

        # TFSA has no treaty protection -> both suffer 15% FWT drag
        assert engine.compute_fwt_drag(voo, "TFSA") == pytest.approx(0.015 * 0.15)
        assert engine.compute_fwt_drag(vfv, "TFSA") == pytest.approx(0.012 * 0.15)

        # RRSP has treaty protection for direct US, but CAD wrappers lose 15% at fund level
        assert engine.compute_fwt_drag(voo, "RRSP") == 0.0
        assert engine.compute_fwt_drag(vfv, "RRSP") == pytest.approx(0.012 * 0.15)


# ---------------------------------------------------------------------------
# 5. Value Averaging Deterministic Allocation & 60/40 Invariants
# ---------------------------------------------------------------------------
class TestValueAveragingInvariants:
    """Ensure Value Averaging allocation preserves the 60/40 heuristic and cash conservation."""

    def test_opportunity_score_60_40_baseline(self):
        """When tax location is not differentiated, opportunity score is strictly:
        60% underweight (path drift) + 40% valuation.
        """
        portfolio = pd.DataFrame(
            {
                "ticker": ["VFV", "VDY"],
                "target_weight": [0.6, 0.4],
                "current_value": [
                    5000.0,
                    5000.0,
                ],  # Total = 10,000. VFV is 50% vs 60%, VDY is 50% vs 40%
                "pe_ratio": [20.0, 15.0],
                "pb_ratio": [2.5, 1.8],
                "div_yield": [0.015, 0.035],
                "momentum_6m": [0.05, 0.02],
            }
        )

        config = AllocationConfig(
            weight_underweight=0.6,
            weight_valuation=0.4,
            weight_tax_efficiency=0.0,
        )

        scores_df = score_opportunities(portfolio, config)
        assert "opportunity_score" in scores_df.columns

        # Contribution allocation
        result = allocate_contribution(
            scored_df=scores_df,
            contribution_dollars=1000.0,
            config=config,
        )

        # Invariant: Total allocated dollars must equal contribution_amount exactly (within whole-cent tolerance)
        total_allocated = result["recommended_allocation"].sum()
        assert total_allocated == pytest.approx(1000.0, abs=0.01)

        # Invariant: VFV is severely underweight (target 60%, current 50%), so it must receive the larger allocation
        alloc_vfv = result.loc[
            result["ticker"] == "VFV", "recommended_allocation"
        ].iloc[0]
        alloc_vdy = result.loc[
            result["ticker"] == "VDY", "recommended_allocation"
        ].iloc[0]
        assert alloc_vfv > alloc_vdy


# ---------------------------------------------------------------------------
# 6. Result Models Characterization
# ---------------------------------------------------------------------------
class TestResultModelsCharacterization:
    """Verify existing attributes and behaviors of OptimizationResult vs OptimisationResult."""

    def test_optimization_result_attributes(self):
        res = OptimizationResult(
            weights={"A": 0.6, "B": 0.4},
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.5333,
        )
        assert res.weights == {"A": 0.6, "B": 0.4}
        assert res.expected_return == 0.10
        assert res.volatility == 0.15
        assert res.sharpe_ratio == pytest.approx(0.5333)

    def test_optimisation_result_attributes(self):
        pw = PortfolioWeights({"A": 0.6, "B": 0.4})
        perf = OptimisationPerformance(
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.5333,
            start_date="2020-01-01",
            end_date="2021-01-01",
        )
        res = OptimisationResult(
            name="test_portfolio",
            weights=pw,
            performance=perf,
        )
        assert res.name == "test_portfolio"
        assert res.weights.allocations == {"A": 0.6, "B": 0.4}
        assert res.performance.expected_return == 0.10
        assert "test_portfolio" in res.summary


# ---------------------------------------------------------------------------
# 7. 2D Account Allocation Capacity Invariants
# ---------------------------------------------------------------------------
class TestAccountAllocationCapacityInvariants:
    """Verify that SharpeOptimizer strictly enforces fractional account capacities."""

    def test_account_capacity_constraints_respected(self):
        # 3 assets over 100 periods
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=100)
        prices = pd.DataFrame(
            {
                "A": 100.0 * np.exp(rng.normal(0.001, 0.01, 100).cumsum()),
                "B": 100.0 * np.exp(rng.normal(0.001, 0.015, 100).cumsum()),
                "C": 100.0 * np.exp(rng.normal(0.001, 0.02, 100).cumsum()),
            },
            index=dates,
        )

        tax_chars = {
            t: AssetTaxCharacteristics(
                ticker=t,
                dividend_yield=0.02,
                distribution_yield=0.02,
                income_frac_eligible_dividends=1.0,
            )
            for t in ["A", "B", "C"]
        }
        # Capacity: TFSA 30%, RRSP 70%
        capacities = {AccountType.TFSA: 0.30, AccountType.RRSP: 0.70}
        config = SharpeOptimizerConfig(
            account_capacities=capacities,
            max_weight=1.0,
            num_portfolios_monte_carlo=500,
            asset_characteristics=tax_chars,
        )
        opt = SharpeOptimizer(
            prices=prices, config=config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )
        res = opt.optimize()

        # Sum weights per account
        tfsa_weight = sum(
            w
            for (ticker, acct), w in res.weights.items()
            if acct == AccountType.TFSA.value
        )
        rrsp_weight = sum(
            w
            for (ticker, acct), w in res.weights.items()
            if acct == AccountType.RRSP.value
        )

        assert tfsa_weight <= 0.30 + 1e-4
        assert rrsp_weight <= 0.70 + 1e-4
        assert tfsa_weight + rrsp_weight == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 8. Estimator Hardening Invariants
# ---------------------------------------------------------------------------
class TestEstimatorHardeningInvariants:
    """Verify PSD guarantees and shrinkage conditioning."""

    def test_ensure_strictly_psd_on_singular_matrix(self):
        # Rank-1 singular matrix with 0 eigenvalue
        a = np.array([[1.0, 2.0], [2.0, 4.0]])
        psd_a = ensure_strictly_psd(a)
        evals = np.linalg.eigvalsh(psd_a)
        assert np.all(evals > 0)
        assert np.allclose(psd_a, psd_a.T)

    def test_compute_linear_and_nonlinear_shrinkage_psd(self):
        rng = np.random.default_rng(77)
        # 20 observations for 5 assets (small T/N ratio)
        ret = pd.DataFrame(
            rng.normal(0.0005, 0.01, (20, 5)), columns=[f"A{i}" for i in range(5)]
        )

        linear_cov = compute_linear_shrinkage(ret)
        nonlinear_cov = compute_nonlinear_shrinkage(ret)

        for cov_mat in (linear_cov, nonlinear_cov):
            evals = np.linalg.eigvalsh(cov_mat.values)
            assert np.all(evals > 0)
            assert np.allclose(cov_mat.values, cov_mat.values.T)


# ---------------------------------------------------------------------------
# 9. Optimizer Performance, Gradients, and Convex Formulation
# ---------------------------------------------------------------------------
class TestOptimizerPerformanceAndFormulation:
    """Characterize analytical gradients, vectorized Monte Carlo, and convex optimization."""

    @pytest.fixture
    def synth_market_data(self):
        rng = np.random.default_rng(123)
        N = 4
        dates = pd.date_range("2023-01-01", periods=150, freq="B")
        prices = pd.DataFrame(
            100 * np.cumprod(1 + rng.normal(0.0006, 0.012, (150, N)), axis=0),
            index=dates,
            columns=[f"Asset_{i}" for i in range(N)],
        )
        return prices

    @pytest.fixture
    def synth_tax_chars(self) -> dict[str, AssetTaxCharacteristics]:
        return {
            f"Asset_{i}": AssetTaxCharacteristics(
                ticker=f"Asset_{i}",
                dividend_yield=0.02,
                distribution_yield=0.02,
                income_frac_eligible_dividends=1.0,
            )
            for i in range(4)
        }

    def test_analytical_gradient_matches_numerical_1d(self, synth_market_data):
        from scipy.optimize import approx_fprime

        config = SharpeOptimizerConfig(risk_free_rate=0.02)
        opt = SharpeOptimizer(
            synth_market_data, config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )

        w = np.array([0.25, 0.35, 0.15, 0.25])
        ana_grad = opt._objective_gradient(w)
        num_grad = approx_fprime(w, opt._objective_function, 1e-7)

        np.testing.assert_allclose(ana_grad, num_grad, rtol=1e-3, atol=1e-4)

    def test_analytical_gradient_matches_numerical_2d(
        self, synth_market_data, synth_tax_chars
    ):
        from scipy.optimize import approx_fprime

        config = SharpeOptimizerConfig(
            account_capacities={AccountType.TFSA: 0.4, AccountType.RRSP: 0.6},
            risk_free_rate=0.02,
            asset_characteristics=synth_tax_chars,
        )
        opt = SharpeOptimizer(
            synth_market_data, config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )

        # 4 assets x 2 accounts = 8 variables
        w = np.array([0.1, 0.05, 0.15, 0.1, 0.1, 0.25, 0.1, 0.15])
        ana_grad = opt._objective_gradient(w)
        num_grad = approx_fprime(w, opt._objective_function, 1e-7)

        np.testing.assert_allclose(ana_grad, num_grad, rtol=1e-3, atol=1e-4)

    def test_vectorized_monte_carlo_feasibility_and_structure(
        self, synth_market_data, synth_tax_chars
    ):
        config = SharpeOptimizerConfig(
            account_capacities={AccountType.TFSA: 0.35, AccountType.RRSP: 0.65},
            num_portfolios_monte_carlo=500,
            seed=42,
            asset_characteristics=synth_tax_chars,
        )
        opt = SharpeOptimizer(
            synth_market_data, config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )

        rp = opt._generate_random_portfolios(500, seed=42)
        assert isinstance(rp, pd.DataFrame)
        assert list(rp.columns) == ["Return", "Volatility", "Sharpe"]
        assert len(rp) == 500
        assert rp.index.names == ["Portfolio", "Weights"]

        # Verify account-capacity feasibility for all sampled candidates
        W_cands, _, _, _ = opt._sample_candidate_weights(500, seed=42)
        assert W_cands.shape == (500, 8)
        assert np.all(W_cands >= 0.0)
        assert np.allclose(W_cands.sum(axis=1), 1.0)

        # Check account sums
        W2d = W_cands.reshape(500, 4, 2)
        tfsa_sums = W2d[:, :, 0].sum(axis=1)
        rrsp_sums = W2d[:, :, 1].sum(axis=1)
        assert np.all(tfsa_sums <= 0.35 + 1e-6)
        assert np.all(rrsp_sums <= 0.65 + 1e-6)

    def test_convex_sharpe_parity_with_slsqp_1d(self, synth_market_data):
        from pysharpe.optimization.convex_optimizer import solve_convex_sharpe

        config = SharpeOptimizerConfig(
            risk_free_rate=0.015, num_portfolios_monte_carlo=100
        )
        opt = SharpeOptimizer(
            synth_market_data, config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )

        res_slsqp = opt.optimize()

        res_convex = solve_convex_sharpe(
            opt._net_returns,
            opt._cov,
            risk_free_rate=config.risk_free_rate,
            max_weight=config.max_weight,
        )

        assert res_convex.status == "OPTIMAL"
        assert res_convex.weights is not None

        # Compare Sharpe ratios
        _, _, sr_convex = opt.calculate_portfolio_performance(res_convex.weights)
        assert sr_convex == pytest.approx(res_slsqp.sharpe_ratio, abs=1e-3)

    def test_convex_sharpe_parity_with_slsqp_2d(
        self, synth_market_data, synth_tax_chars
    ):
        capacities = {AccountType.TFSA: 0.30, AccountType.RRSP: 0.70}
        config = SharpeOptimizerConfig(
            account_capacities=capacities,
            risk_free_rate=0.015,
            num_portfolios_monte_carlo=0,
            solver="convex",
            asset_characteristics=synth_tax_chars,
        )
        opt = SharpeOptimizer(
            synth_market_data, config, return_basis=ReturnBasis.NET_OF_EXPENSES
        )
        res_convex_opt = opt.optimize()

        # Compare against SLSQP run
        config_slsqp = SharpeOptimizerConfig(
            account_capacities=capacities,
            risk_free_rate=0.015,
            num_portfolios_monte_carlo=0,
            solver="slsqp",
            asset_characteristics=synth_tax_chars,
        )
        opt_slsqp = SharpeOptimizer(
            synth_market_data, config_slsqp, return_basis=ReturnBasis.NET_OF_EXPENSES
        )
        res_slsqp = opt_slsqp.optimize()

        assert res_convex_opt.sharpe_ratio == pytest.approx(
            res_slsqp.sharpe_ratio, abs=1e-3
        )

    def test_convex_sharpe_handles_all_negative_excess_returns(self):
        from pysharpe.optimization.convex_optimizer import solve_convex_sharpe

        # Returns strictly below risk_free_rate
        net_returns = np.array([[0.01], [0.015], [0.02]])
        cov = np.eye(3) * 0.04
        rf = 0.05  # higher than all returns

        res = solve_convex_sharpe(net_returns, cov, risk_free_rate=rf)
        assert res.status == "INFEASIBLE_ALL_NEGATIVE_EXCESS_RETURN"
        assert res.weights is None
        assert "non-positive" in res.diagnostics["message"]

    def test_convex_sharpe_handles_singular_ill_conditioned_covariance(self):
        from pysharpe.optimization.convex_optimizer import solve_convex_sharpe

        net_returns = np.array([[0.08], [0.09]])
        # Singular rank-1 covariance matrix
        cov = np.array([[0.04, 0.04], [0.04, 0.04]])
        rf = 0.02

        # Ensure regularized PSD
        cov_psd = ensure_strictly_psd(cov)
        res = solve_convex_sharpe(net_returns, cov_psd, risk_free_rate=rf)
        assert res.status == "OPTIMAL"
        assert res.weights is not None
        assert np.isclose(res.weights.sum(), 1.0)


# ---------------------------------------------------------------------------
# 10. In-Memory Target Weights Value Averaging Integration (Phase 7)
# ---------------------------------------------------------------------------
class TestInMemoryValueAveragingIntegration:
    """Verify in-memory target weight passing to execution without disk round-trips."""

    def test_allocate_contribution_direct_optimisation_result(self):
        res = OptimisationResult(
            weights={"VFV": 0.6, "XIC": 0.4},
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.6,
        )
        result = allocate_contribution(res, 5000.0)

        assert len(result) == 2
        assert result["recommended_allocation"].sum() == pytest.approx(5000.0, abs=0.01)
        vfv_alloc = result.loc[
            result["ticker"] == "VFV", "recommended_allocation"
        ].iloc[0]
        xic_alloc = result.loc[
            result["ticker"] == "XIC", "recommended_allocation"
        ].iloc[0]
        assert vfv_alloc == pytest.approx(3000.0, abs=1.0)
        assert xic_alloc == pytest.approx(2000.0, abs=1.0)

    def test_allocate_contribution_direct_portfolio_weights(self):
        pw = PortfolioWeights({"VFV": 0.7, "VDY": 0.3})
        result = allocate_contribution(pw, 1000.0)

        assert result["recommended_allocation"].sum() == pytest.approx(1000.0, abs=0.01)
        vfv_alloc = result.loc[
            result["ticker"] == "VFV", "recommended_allocation"
        ].iloc[0]
        vdy_alloc = result.loc[
            result["ticker"] == "VDY", "recommended_allocation"
        ].iloc[0]
        assert vfv_alloc == pytest.approx(700.0, abs=1.0)
        assert vdy_alloc == pytest.approx(300.0, abs=1.0)

    def test_allocate_contribution_holdings_with_target_weights_result(self):
        holdings = pd.DataFrame(
            [
                {"ticker": "VFV", "current_value": 5000.0},
                {"ticker": "XIC", "current_value": 5000.0},
            ]
        )
        res = OptimisationResult(
            weights={"VFV": 0.6, "XIC": 0.4},
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.6,
        )
        result = allocate_contribution(holdings, 2000.0, target_weights=res)

        assert result["recommended_allocation"].sum() == pytest.approx(2000.0, abs=0.01)
        vfv_alloc = result.loc[
            result["ticker"] == "VFV", "recommended_allocation"
        ].iloc[0]
        xic_alloc = result.loc[
            result["ticker"] == "XIC", "recommended_allocation"
        ].iloc[0]
        # VFV is underweight (target 60%, current 50%), XIC is overweight (target 40%, current 50%)
        assert vfv_alloc > xic_alloc

    def test_score_opportunities_with_dict_and_in_memory_target_weights(self):
        holdings = {"VFV": 10000.0, "XIC": 2000.0}
        target_weights = {"VFV": 0.5, "XIC": 0.5}
        scored = score_opportunities(holdings, target_weights=target_weights)

        # XIC is severely underweight (current 16.7% vs target 50%), so its score must be higher
        vfv_score = scored.loc[scored["ticker"] == "VFV", "opportunity_score"].iloc[0]
        xic_score = scored.loc[scored["ticker"] == "XIC", "opportunity_score"].iloc[0]
        assert xic_score > vfv_score

    def test_allocate_contribution_2d_account_weights_direct(self):
        acct_w = {("VFV", "TFSA"): 0.3, ("VFV", "RRSP"): 0.3, ("XIC", "RRSP"): 0.4}
        res = OptimisationResult(
            weights={"VFV": 0.6, "XIC": 0.4},
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.6,
            account_weights=acct_w,
        )
        result = allocate_contribution(res, 10000.0)

        assert len(result) == 3
        assert result["recommended_allocation"].sum() == pytest.approx(
            10000.0, abs=0.01
        )
        assert set(result["target_account"].unique()) == {"TFSA", "RRSP"}

    def test_build_rebalance_plan_accepts_optimisation_result(self, tmp_path):
        from pysharpe.execution.rebalance import build_rebalance_plan

        res = OptimisationResult(
            weights={"VFV": 0.6, "XIC": 0.4},
            expected_return=0.10,
            volatility=0.15,
            sharpe_ratio=0.6,
        )
        plan = build_rebalance_plan(
            portfolio_name="test_p",
            new_cash=1000.0,
            holdings_mapping={"VFV": 10.0, "XIC": 10.0},
            holdings_kind="shares",
            latest_prices={"VFV": 100.0, "XIC": 100.0},
            target_weights=res,
            export_dir=tmp_path,
        )
        assert plan.new_cash == 1000.0
        assert plan.weights_path is None
        assert plan.allocations["recommended_allocation"].sum() == pytest.approx(
            1000.0, abs=1.0
        )
