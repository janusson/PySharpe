"""Module for Sharpe ratio portfolio optimization with asset-location awareness.

Optimises across an N-asset × M-account matrix, using tax-adjusted expected
returns from the :class:`AssetLocationEngine` to simultaneously solve the
asset allocation **and** asset location problems.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pysharpe.exceptions import DataValidationError, ExecutionConfigError
from pysharpe.optimization.estimators import compute_linear_shrinkage
from pysharpe.optimization.tax_location import (
    AccountType,
    AssetLocationEngine,
    AssetTaxCharacteristics,
    ReturnBasis,
    TaxProfile,
)

from .base import OptimizationResult

logger = logging.getLogger(__name__)

# Sentinel for "no net-return difference across accounts" (backward compat).
_UNCONSTRAINED_ACCOUNT = "__unconstrained__"


@dataclass
class SharpeOptimizerConfig:
    """Configuration for the SharpeOptimizer with 2D asset-location support.

    Attributes
    ----------
    risk_free_rate : float
        Annual risk-free rate. Default is 0.025 (2.5 %).
    mer_by_ticker : dict[str, float]
        Ticker → annual MER decimal (e.g. ``0.0017``). MER is metadata;
        ``return_basis`` determines whether it is deducted from expected returns.
        When both sources provide MER, ``asset_characteristics`` takes precedence.
    max_portfolio_mer : float or None
        Maximum allowable weighted MER for the entire portfolio.
    tax_profile : TaxProfile
        Investor's marginal tax profile for the :class:`AssetLocationEngine`.
    asset_characteristics : dict[str, AssetTaxCharacteristics]
        Ticker → detailed tax characteristics (domicile, income fractions,
        MER, dividend yield).  Used by the engine to compute tax-adjusted
        returns per (asset, account) pair.
    account_capacities : dict[AccountType, float]
        Fractional capacity per account (e.g. ``{TFSA: 0.20, RRSP: 0.50,
        NON_REG: 0.30}``).  Must sum to ≤ 1.0.  When empty the optimiser
        falls back to classic 1-D (asset-only) behaviour.
    num_portfolios_monte_carlo : int
        Random portfolios to generate for the initial guess. Default 10 000.
    max_weight : float
        Per-asset maximum weight (applied across all accounts for that
        asset).  Default 1.0.
    """

    risk_free_rate: float = 0.025
    mer_by_ticker: dict[str, float] = field(default_factory=dict)
    max_portfolio_mer: float | None = None
    tax_profile: TaxProfile = field(
        default_factory=lambda: TaxProfile(marginal_tax_rate=0.40)
    )
    asset_characteristics: dict[str, AssetTaxCharacteristics] = field(
        default_factory=dict
    )
    account_capacities: dict[AccountType, float] = field(default_factory=dict)
    num_portfolios_monte_carlo: int = 10000
    max_weight: float = 1.0
    seed: int | None = None
    solver: str = "slsqp"


class SharpeOptimizer:
    """Optimizes (asset × account) weights to maximise the Sharpe ratio.

    When ``account_capacities`` is non-empty the solver operates on an
    **N × M** variable space — one weight per (asset, account) pair — and
    enforces per-account capacity constraints.  Tax-adjusted net returns
    are computed by the :class:`AssetLocationEngine` for each pair.

    With an empty ``account_capacities`` the optimiser delegates to the
    classic 1-D path for backward compatibility.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        config: SharpeOptimizerConfig | None = None,
        *,
        return_basis: ReturnBasis | str | None = None,
    ) -> None:
        """Build the optimizer with an explicit basis when MER metadata is nonzero.

        Existing positional ``prices`` and ``config`` arguments are unchanged.
        ``net_of_expenses`` never deducts MER; ``gross_of_expenses`` deducts it
        once. ``None`` means unknown and is accepted only when no nonzero MER
        applies.
        """
        if prices.empty:
            raise ValueError("Prices DataFrame cannot be empty.")
        if not isinstance(prices.index, pd.DatetimeIndex):
            raise ValueError("Prices DataFrame must have a DatetimeIndex.")

        self.prices = prices.dropna()
        self.assets = self.prices.columns.tolist()
        self.config = config if config is not None else SharpeOptimizerConfig()
        try:
            self.return_basis = (
                None if return_basis is None else ReturnBasis(return_basis)
            )
        except (TypeError, ValueError) as exc:
            choices = ", ".join(basis.value for basis in ReturnBasis)
            raise DataValidationError(
                f"return_basis must be one of {choices}, or None when unknown; "
                f"got {return_basis!r}"
            ) from exc

        if not self.assets:
            raise ValueError("No assets found in the prices DataFrame.")

        self.returns = self.prices.pct_change(fill_method=None).dropna()
        if self.returns.empty:
            raise ValueError(
                "Insufficient data to calculate returns after dropping NaNs."
            )

        self.num_periods_per_year = self._estimate_periods_per_year(
            cast(pd.DatetimeIndex, self.prices.index)
        )
        self._rf_period = self.config.risk_free_rate / self.num_periods_per_year

        # ------------------------------------------------------------------
        # Build the 2-D variable layout
        # ------------------------------------------------------------------
        capacities = self.config.account_capacities
        if capacities:
            # Validate capacities
            total_cap = sum(capacities.values())
            if total_cap > 1.0 + 1e-9:
                raise ValueError(
                    f"Account capacities sum to {total_cap:.4f} (> 1.0). "
                    "They must be fractional and sum to ≤ 1.0."
                )
            self._accounts: list[AccountType] = list(capacities.keys())
            self._account_values: list[str] = [a.value for a in self._accounts]
            self._capacity_array = np.array(
                [capacities[a] for a in self._accounts], dtype=float
            )
        else:
            # Backward-compat: single synthetic account
            self._accounts = []
            self._account_values = [_UNCONSTRAINED_ACCOUNT]
            self._capacity_array = np.array([1.0])

        self._num_assets = len(self.assets)
        self._num_accounts = len(self._account_values)
        self._num_vars = self._num_assets * self._num_accounts

        # ------------------------------------------------------------------
        # Annualized returns measured from the supplied price history. Their
        # expense basis is declared separately by ``return_basis``.
        self._annualized_price_returns = np.array(
            self.returns.mean() * self.num_periods_per_year
        )  # shape (N,)
        self._validate_return_basis()

        # ------------------------------------------------------------------
        # 2-D net-return matrix  (N × M)
        # ------------------------------------------------------------------
        self._net_returns = self._build_net_return_matrix()

        # ------------------------------------------------------------------
        # Asset-level covariance (N × N) with Ledoit-Wolf shrinkage
        # ------------------------------------------------------------------
        self._cov = self._estimate_covariance()

        logger.info(
            "SharpeOptimizer initialised: %d assets × %d accounts = %d variables. "
            "Risk-free rate: %.2f%%. Periods/year: %.0f.",
            self._num_assets,
            self._num_accounts,
            self._num_vars,
            self.config.risk_free_rate * 100,
            self.num_periods_per_year,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _mer_for(self, ticker: str) -> float:
        char = self.config.asset_characteristics.get(ticker)
        return (
            char.mer if char is not None else self.config.mer_by_ticker.get(ticker, 0.0)
        )

    def _validate_return_basis(self) -> None:
        if self.return_basis is None:
            unknown_mer = [
                ticker for ticker in self.assets if self._mer_for(ticker) > 0.0
            ]
            if unknown_mer:
                tickers = ", ".join(unknown_mer)
                raise DataValidationError(
                    "return_basis is required when non-zero MER metadata is present "
                    f"for {tickers}; MER metadata does not imply a deduction."
                )

    def _mer_deduction(self, ticker: str) -> float:
        mer = self._mer_for(ticker)
        if mer == 0.0 or self.return_basis is ReturnBasis.NET_OF_EXPENSES:
            return 0.0
        if self.return_basis is ReturnBasis.GROSS_OF_EXPENSES:
            return mer
        raise DataValidationError(
            f"return_basis is required to apply MER for {ticker!r}."
        )

    def _build_net_return_matrix(self) -> np.ndarray:
        """Build (N × M) matrix of tax-adjusted annualized returns.

        MER is deducted exactly once, and only when the supplied prices are
        explicitly identified as gross of expenses.
        """
        engine = AssetLocationEngine(self.config.tax_profile)

        if not self._accounts:
            net = np.zeros((self._num_assets, 1))
            for i, ticker in enumerate(self.assets):
                net[i, 0] = self._annualized_price_returns[i] - self._mer_deduction(
                    ticker
                )
            return net

        # 2-D path — use AssetLocationEngine
        net = np.zeros((self._num_assets, self._num_accounts))
        for i, ticker in enumerate(self.assets):
            char = self.config.asset_characteristics.get(ticker)
            observed_return = self._annualized_price_returns[i]
            for j, acct in enumerate(self._accounts):
                if char is not None:
                    net[i, j] = engine.compute_tax_adjusted_return(
                        observed_return,
                        char,
                        acct.value,
                        return_basis=self.return_basis,
                    )
                else:
                    raise DataValidationError(
                        f"Missing tax characteristics for {ticker}"
                    )
        return net

    @staticmethod
    def _estimate_periods_per_year(index: pd.DatetimeIndex) -> float:
        if len(index) < 2:
            return 252.0
        diffs = index.to_series().diff().dropna().dt.days
        median_days = diffs.median()
        if median_days <= 1.05:
            return 252.0
        elif median_days <= 7.05:
            return 52.0
        elif median_days <= 31.05:
            return 12.0
        elif median_days <= 92.05:
            return 4.0
        elif median_days <= 366.05:
            return 1.0
        logger.warning(
            "Could not reliably determine data frequency. Assuming 252 periods/year."
        )
        return 252.0

    # ------------------------------------------------------------------
    # 2-D → asset-level aggregation
    # ------------------------------------------------------------------

    def _estimate_covariance(self) -> np.ndarray:
        """Estimate the annualised asset covariance matrix using Ledoit-Wolf shrinkage.

        Ledoit-Wolf shrinkage guarantees a strictly positive-definite estimator
        even when the sample covariance is singular (e.g. fewer observations
        than assets). This prevents ``scipy.optimize`` from encountering
        matrix-inversion or non-PSD failures inside SLSQP.

        Returns
        -------
        np.ndarray
            (N × N) annualised, shrunk covariance matrix.
        """
        cov_daily = compute_linear_shrinkage(self.returns, target="spherical").values
        return cov_daily * self.num_periods_per_year

    def _asset_weights_from_2d(self, weights_2d: np.ndarray) -> np.ndarray:
        """Sum 2-D weights across accounts to get per-asset weights.  (N,)"""
        return weights_2d.reshape(self._num_assets, self._num_accounts).sum(axis=1)

    # ------------------------------------------------------------------
    # Performance calculation
    # ------------------------------------------------------------------

    def calculate_portfolio_performance(
        self, weights: np.ndarray
    ) -> tuple[float, float, float]:
        """Compute (return, volatility, Sharpe) for a 2-D weight vector.

        Parameters
        ----------
        weights : np.ndarray
            Flat array of length *N* × *M* (or *N* for classic 1-D).

        Returns
        -------
        tuple[float, float, float]
            (annualized_return, annualized_volatility, sharpe_ratio)
        """
        weights = np.asarray(weights, dtype=float)

        # Normalise if needed
        total = weights.sum()
        if not np.isclose(total, 1.0) and total > 0:
            logger.debug("Weights sum to %.6f; normalising.", total)
            weights = weights / total

        # --- Expected return (sum-product of 2-D weights × net returns) ---
        if weights.size == self._num_vars:
            # 2-D path
            w2d = weights.reshape(self._num_assets, self._num_accounts)
            portfolio_return = float(np.sum(w2d * self._net_returns))
        else:
            # 1-D fallback
            portfolio_return = float(np.dot(weights, self._annualized_price_returns))
            for i, ticker in enumerate(self.assets):
                portfolio_return -= weights[i] * self._mer_deduction(ticker)

        # --- Volatility (asset-level covariance) ---
        if weights.size == self._num_vars:
            asset_w = self._asset_weights_from_2d(weights)
        else:
            asset_w = weights
        var = float(asset_w @ self._cov @ asset_w)
        portfolio_volatility = float(np.sqrt(max(var, 0.0)))

        if portfolio_volatility == 0:
            sharpe_ratio = 0.0
        else:
            sharpe_ratio = (
                portfolio_return - self.config.risk_free_rate
            ) / portfolio_volatility

        return portfolio_return, portfolio_volatility, sharpe_ratio

    # ------------------------------------------------------------------
    # Objective
    # ------------------------------------------------------------------

    def _objective_function(self, weights: np.ndarray) -> float:
        _, _, sr = self.calculate_portfolio_performance(weights)
        return -sr

    def _objective_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Analytical gradient of the negative Sharpe ratio with respect to weights."""
        p_ret, p_vol, _ = self.calculate_portfolio_performance(weights)
        if p_vol <= 1e-12:
            return np.zeros_like(weights)

        mu = self._net_returns.flatten()
        rf = self.config.risk_free_rate

        if weights.size == self._num_vars and self._accounts:
            w2d = weights.reshape(self._num_assets, self._num_accounts)
            w_asset = w2d.sum(axis=1)
            cov_w_asset = self._cov @ w_asset
            cov_w = np.repeat(
                cov_w_asset[:, np.newaxis], self._num_accounts, axis=1
            ).flatten()
        else:
            cov_w = self._cov @ weights

        # Quotient rule: -grad(SR) = -mu / vol + (ret - rf) / vol^3 * (cov @ w)
        return -mu / p_vol + (p_ret - rf) / (p_vol**3) * cov_w

    # ------------------------------------------------------------------
    # Monte Carlo candidate generation
    # ------------------------------------------------------------------

    def _sample_candidate_weights(
        self,
        num_portfolios: int,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized generation of random candidate portfolios and performance.

        Returns (W, p_returns, p_vol, p_sr) where W has shape (num_portfolios, num_vars).
        """
        if num_portfolios <= 0:
            return (
                np.empty((0, self._num_vars)),
                np.empty(0),
                np.empty(0),
                np.empty(0),
            )

        rng = np.random.default_rng(seed)

        if not self._accounts:
            # 1D: Dirichlet distribution on the unit simplex
            W = rng.dirichlet(np.ones(self._num_assets), size=num_portfolios)
            if self.config.max_weight < 1.0:
                W = np.clip(W, 0.0, self.config.max_weight)
                sums = W.sum(axis=1, keepdims=True)
                W = np.where(sums > 0, W / sums, 1.0 / self._num_assets)
            W_asset = W
            mu_flat = self._net_returns.flatten()
            p_returns = W @ mu_flat
        else:
            # 2D: Generate account-capacity feasible portfolios
            W2d = np.zeros((num_portfolios, self._num_assets, self._num_accounts))
            for j in range(self._num_accounts):
                w_in_acct = rng.dirichlet(
                    np.ones(self._num_assets), size=num_portfolios
                )
                W2d[:, :, j] = w_in_acct * self._capacity_array[j]
            W = W2d.reshape(num_portfolios, self._num_vars)
            W_asset = W2d.sum(axis=2)
            mu_flat = self._net_returns.flatten()
            p_returns = W @ mu_flat

        Z = W_asset @ self._cov
        p_var = np.sum(Z * W_asset, axis=1)
        p_vol = np.sqrt(np.maximum(p_var, 0.0))
        rf = self.config.risk_free_rate
        p_sr = np.where(p_vol > 1e-12, (p_returns - rf) / p_vol, 0.0)

        # Invalidate candidates violating max_portfolio_mer
        if self.config.max_portfolio_mer is not None and self.config.mer_by_ticker:
            mer_array = np.array(
                [self.config.mer_by_ticker.get(a, 0.0) for a in self.assets]
            )
            for i, ticker in enumerate(self.assets):
                char = self.config.asset_characteristics.get(ticker)
                if char is not None:
                    mer_array[i] = char.mer
            p_mer = W_asset @ mer_array
            infeasible = p_mer > self.config.max_portfolio_mer + 1e-6
            p_sr = np.where(infeasible, -np.inf, p_sr)

        # Invalidate candidates violating max_weight in 2D
        if self._accounts and self.config.max_weight < 1.0:
            infeasible_mw = np.any(W_asset > self.config.max_weight + 1e-6, axis=1)
            p_sr = np.where(infeasible_mw, -np.inf, p_sr)

        return W, p_returns, p_vol, p_sr

    def _generate_random_portfolios(
        self,
        num_portfolios: int,
        seed: int | None = None,
    ) -> pd.DataFrame:
        W, p_returns, p_vol, p_sr = self._sample_candidate_weights(
            num_portfolios, seed=seed
        )
        weights_record = [tuple(row) for row in W]

        return pd.DataFrame(
            {"Return": p_returns, "Volatility": p_vol, "Sharpe": p_sr},
            index=pd.MultiIndex.from_arrays(
                [range(num_portfolios), weights_record],
                names=["Portfolio", "Weights"],
            ),
        )

    # ------------------------------------------------------------------
    # Optimize
    # ------------------------------------------------------------------

    def optimize(self) -> OptimizationResult:
        """Run the 2-D (or classic 1-D) Sharpe-maximisation.

        Returns
        -------
        OptimizationResult
            Weights keyed by ``(ticker, account_value)`` tuples in 2-D mode,
            or by plain ticker in 1-D mode.
        """
        if self._num_assets == 0:
            return OptimizationResult({}, 0.0, 0.0, 0.0)

        # --- Optional Convex Solver Fast-Path ---
        if self.config.solver == "convex":
            from pysharpe.optimization.convex_optimizer import solve_convex_sharpe

            mer_array = None
            if self.config.max_portfolio_mer is not None and self.config.mer_by_ticker:
                mer_array = np.array(
                    [self.config.mer_by_ticker.get(a, 0.0) for a in self.assets]
                )
                for i, ticker in enumerate(self.assets):
                    char = self.config.asset_characteristics.get(ticker)
                    if char is not None:
                        mer_array[i] = char.mer

            convex_res = solve_convex_sharpe(
                self._net_returns,
                self._cov,
                self.config.risk_free_rate,
                capacities=self._capacity_array if self._accounts else None,
                mer_array=mer_array,
                max_portfolio_mer=self.config.max_portfolio_mer,
                max_weight=self.config.max_weight,
            )
            if convex_res.status == "OPTIMAL" and convex_res.weights is not None:
                w_opt = convex_res.weights
                w_opt /= w_opt.sum()
                p_ret, p_vol, p_sr = self.calculate_portfolio_performance(w_opt)
                if self._accounts:
                    w2d = w_opt.reshape(self._num_assets, self._num_accounts)
                    weights_map: dict = {}
                    for i, ticker in enumerate(self.assets):
                        for j, acct_val in enumerate(self._account_values):
                            w = float(w2d[i, j])
                            if w > 1e-8:
                                weights_map[(ticker, acct_val)] = w
                else:
                    weights_map = {
                        t: float(w)
                        for t, w in zip(self.assets, w_opt.tolist())
                        if w > 1e-8
                    }
                return OptimizationResult(
                    weights=weights_map,
                    expected_return=float(p_ret),
                    volatility=float(p_vol),
                    sharpe_ratio=float(p_sr),
                )
            logger.info(
                "Convex solver status: %s. Falling back to SLSQP.",
                convex_res.status,
            )

        # --- Bounds ---
        bounds = tuple((0.0, self.config.max_weight) for _ in range(self._num_vars))

        # --- Constraints ---
        constraints: list[dict] = [{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}]

        # Account capacity constraints (only in 2-D mode)
        if self._accounts:
            for j in range(self._num_accounts):
                # Sum of weights for account j across all assets ≤ capacity[j]
                def _account_constraint(x: np.ndarray, _j: int = j) -> float:
                    w2d = x.reshape(self._num_assets, self._num_accounts)
                    return self._capacity_array[_j] - w2d[:, _j].sum()

                constraints.append({"type": "ineq", "fun": _account_constraint})

            # Asset-level maximum weight constraints: sum_j w_{i, j} <= max_weight
            if self.config.max_weight < 1.0:
                for i in range(self._num_assets):

                    def _asset_max_weight_constraint(
                        x: np.ndarray, _i: int = i
                    ) -> float:
                        w2d = x.reshape(self._num_assets, self._num_accounts)
                        return self.config.max_weight - w2d[_i, :].sum()

                    constraints.append(
                        {"type": "ineq", "fun": _asset_max_weight_constraint}
                    )

        # --- Aggregate MER constraint (applied to asset-level weights) ---
        if self.config.max_portfolio_mer is not None and self.config.mer_by_ticker:
            mer_array = np.array(
                [self.config.mer_by_ticker.get(a, 0.0) for a in self.assets]
            )
            # Override with characteristics MER when available
            for i, ticker in enumerate(self.assets):
                char = self.config.asset_characteristics.get(ticker)
                if char is not None:
                    mer_array[i] = char.mer

            min_mer = float(mer_array.min())
            if min_mer > self.config.max_portfolio_mer:
                raise ExecutionConfigError(
                    f"max_portfolio_mer ({self.config.max_portfolio_mer:.4%}) "
                    f"infeasible: lowest individual MER is {min_mer:.4%}."
                )

            def _mer_constraint(x: np.ndarray) -> float:
                if x.size == self._num_vars and self._accounts:
                    asset_w = self._asset_weights_from_2d(x)
                else:
                    asset_w = x
                return self.config.max_portfolio_mer - np.dot(asset_w, mer_array)

            constraints.append({"type": "ineq", "fun": _mer_constraint})

        # --- Initial guess ---
        if self._accounts:
            init_2d = np.zeros((self._num_assets, self._num_accounts))
            for j in range(self._num_accounts):
                init_2d[:, j] = self._capacity_array[j] / self._num_assets
            initial_guess = init_2d.flatten()
        else:
            initial_guess = np.full(self._num_vars, 1.0 / self._num_vars)

        if self.config.num_portfolios_monte_carlo > 0:
            try:
                W_cands, _, _, p_srs = self._sample_candidate_weights(
                    self.config.num_portfolios_monte_carlo,
                    seed=self.config.seed,
                )
                best_cand_idx = int(np.argmax(p_srs))
                if p_srs[best_cand_idx] > -np.inf:
                    initial_guess = W_cands[best_cand_idx]
            except Exception:
                logger.debug("Monte Carlo initial-guess failed; using equal weights.")

        # --- Solve ---
        try:
            result = minimize(
                self._objective_function,
                initial_guess,
                method="SLSQP",
                jac=self._objective_gradient,
                bounds=bounds,
                constraints=constraints,
            )
        except Exception as exc:
            logger.debug(
                "SLSQP with analytical gradient failed (%s); retrying with numerical gradient.",
                exc,
            )
            try:
                result = minimize(
                    self._objective_function,
                    initial_guess,
                    method="SLSQP",
                    jac=None,
                    bounds=bounds,
                    constraints=constraints,
                )
            except np.linalg.LinAlgError as linalg_exc:
                raise RuntimeError(
                    f"Linear-algebra error during SLSQP optimisation: {linalg_exc}"
                ) from linalg_exc

        if not result.success:
            raise RuntimeError(f"SLSQP optimisation failed: {result.message}")

        w_opt = result.x
        w_opt /= w_opt.sum()  # guard against float drift
        p_ret, p_vol, p_sr = self.calculate_portfolio_performance(w_opt)

        # --- Format weights (drop near-zero entries) ---
        if self._accounts:
            w2d = w_opt.reshape(self._num_assets, self._num_accounts)
            weights_map: dict = {}
            for i, ticker in enumerate(self.assets):
                for j, acct_val in enumerate(self._account_values):
                    w = float(w2d[i, j])
                    if w > 1e-8:
                        weights_map[(ticker, acct_val)] = w
        else:
            weights_map = {
                t: float(w) for t, w in zip(self.assets, w_opt.tolist()) if w > 1e-8
            }

        logger.info(
            "Optimisation complete. Sharpe=%.4f, return=%.4f%%, vol=%.4f%%.",
            p_sr,
            p_ret * 100,
            p_vol * 100,
        )
        return OptimizationResult(
            weights=weights_map,
            expected_return=float(p_ret),
            volatility=float(p_vol),
            sharpe_ratio=float(p_sr),
        )
