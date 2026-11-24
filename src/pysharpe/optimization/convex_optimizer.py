r"""Convex Sharpe ratio portfolio optimization via Stutzer transformation.

Mathematical Formulation
-------------------------
The standard Sharpe ratio maximization problem seeks portfolio weights $w \in \mathbb{R}^V$
(where $V = N$ assets in 1D, or $V = N \times M$ asset-account pairs in 2D) that maximize:

    maximize   (mu^T w - r_f) / sqrt(w^T Sigma_{2d} w)
    subject to 1^T w = 1,
               w >= 0,
               w_{asset, i} <= w_{max}    for all assets i,
               sum_i w_{i, j} <= C_j       for all accounts j (in 2D),
               w_{asset}^T mer <= mer_{max} (optional MER cap).

where:
- mu in R^V is the vector of tax-adjusted net annualized returns.
- Sigma_{2d} = A^T Sigma A is the positive semidefinite covariance matrix, where
  Sigma is the (N x N) asset-level annualized covariance and A is the (N x V)
  aggregation matrix summing across accounts.
- r_f is the annualized risk-free rate.
- C_j is the capacity fraction of account j.

Stutzer / Schaible Fractional Programming Transformation
---------------------------------------------------------
Let tilde{mu} = mu - r_f * 1 be the excess return vector.
If there exists a feasible portfolio with strictly positive excess return (tilde{mu}^T w > 0),
we define the scaling parameter:

    kappa = 1 / (tilde{mu}^T w) > 0

and the scaled variable:

    y = kappa * w >= 0.

Under this substitution:
1. Excess return normalization:
       tilde{mu}^T y = kappa * (tilde{mu}^T w) = 1.0.
2. Budget scaling:
       1^T w = 1  ==>  1^T y = kappa.
3. The objective:
       maximize (tilde{mu}^T w) / sqrt(w^T Sigma_{2d} w)
       <==> minimize w^T Sigma_{2d} w / (tilde{mu}^T w)^2
       <==> minimize y^T Sigma_{2d} y.
4. Homogeneous linear inequality constraints:
       - Asset bounds: w_{asset, i} <= w_{max}  ==>  y_{asset, i} <= w_{max} * kappa.
       - Account capacities: sum_i w_{i, j} <= C_j  ==>  sum_i y_{i, j} <= C_j * kappa.
       - Aggregate MER: w_{asset}^T mer <= mer_{max}  ==>  y_{asset}^T mer <= mer_{max} * kappa.
       - Non-negativity: y >= 0.

Recovering Portfolio Weights
-----------------------------
Upon obtaining the optimal scaled vector y^*:
    w^* = y^* / (1^T y^*) = y^* / kappa^*.

Theoretical Requirements & Inherent Limitations
------------------------------------------------
1. Positive Achievable Excess Return:
   If all assets have expected return below the risk-free rate (mu_i <= r_f for all i),
   tilde{mu}^T w <= 0 for all feasible w. In this regime, kappa <= 0, which would reverse
   inequality directions and invalidate the transformation. The problem is reported as
   INFEASIBLE (or non-positive achievable excess return).
2. Covariance Positive Semidefiniteness:
   Sigma must be PSD for y^T Sigma_{2d} y to be a convex quadratic form. PySharpe's
   estimators (via compute_linear_shrinkage or ensure_strictly_psd) guarantee this.
3. Homogeneity of Constraints:
   Only constraints that scale linearly with kappa (i.e. of the form A_ineq w <= b * 1^T w)
   can be transformed without introducing non-linearities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, cast

import cvxpy as cp
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConvexOptimizationResult:
    """Detailed result from the convex Sharpe ratio solver."""

    weights: np.ndarray | None
    status: str
    optimal_value: float | None
    diagnostics: dict[str, Any]


def solve_convex_sharpe(
    net_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
    *,
    capacities: np.ndarray | None = None,
    mer_array: np.ndarray | None = None,
    max_portfolio_mer: float | None = None,
    max_weight: float = 1.0,
    solver: Any = None,
) -> ConvexOptimizationResult:
    """Solve the maximum Sharpe ratio problem using the Stutzer convex transformation.

    Parameters
    ----------
    net_returns : np.ndarray
        (N, M) matrix of net annualized returns (N assets, M accounts).
        In 1D mode, M=1.
    cov : np.ndarray
        (N, N) annualized covariance matrix. Must be positive semidefinite.
    risk_free_rate : float
        Annual risk-free rate.
    capacities : np.ndarray or None, optional
        (M,) vector of account capacities summing to <= 1.0.
    mer_array : np.ndarray or None, optional
        (N,) vector of asset MER decimals.
    max_portfolio_mer : float or None, optional
        Maximum allowable weighted portfolio MER.
    max_weight : float, optional
        Maximum weight per asset (default 1.0).
    solver : Any, optional
        CVXPY solver to use. Defaults to cp.CLARABEL.

    Returns
    -------
    ConvexOptimizationResult
        Contains optimal weights w (flattened or None if infeasible), status string,
        and solver diagnostics.
    """
    net_returns = np.asarray(net_returns, dtype=float)
    cov = np.asarray(cov, dtype=float)

    if net_returns.ndim == 1:
        net_returns = net_returns[:, np.newaxis]

    N, M = net_returns.shape

    # Check excess returns: at least one asset/account must exceed risk-free rate
    excess_returns = net_returns - risk_free_rate
    if np.all(excess_returns <= 0.0):
        return ConvexOptimizationResult(
            weights=None,
            status="INFEASIBLE_ALL_NEGATIVE_EXCESS_RETURN",
            optimal_value=None,
            diagnostics={
                "message": (
                    "All achievable excess returns are non-positive. "
                    "The Stutzer convex transformation requires max(mu - rf) > 0."
                ),
                "max_excess_return": float(np.max(excess_returns)),
            },
        )

    # Decision variable: Y has shape (N, M)
    Y = cp.Variable((N, M), nonneg=True)
    kappa = cp.sum(Y)

    # Asset-level scaled weights: sum across accounts (columns) -> shape (N,)
    y_asset = cp.sum(Y, axis=1)

    # Objective: minimize scaled portfolio variance y_asset^T Sigma y_asset
    obj = cp.Minimize(cp.quad_form(y_asset, cov))

    # Constraints:
    # 1. Scaled excess return normalization
    constraints = [
        cp.sum(cp.multiply(excess_returns, Y)) == 1.0,
        kappa >= 1e-7,
    ]

    # 2. Asset upper bounds: y_asset[i] <= max_weight * kappa
    if max_weight < 1.0:
        constraints.append(y_asset <= max_weight * kappa)

    # 3. Account capacity constraints: sum_i Y[i, j] <= C_j * kappa
    if capacities is not None and M > 1:
        for j in range(M):
            constraints.append(cp.sum(Y[:, j]) <= capacities[j] * kappa)

    # 4. Portfolio MER constraint: y_asset^T mer <= max_portfolio_mer * kappa
    if max_portfolio_mer is not None and mer_array is not None:
        constraints.append(y_asset @ mer_array <= max_portfolio_mer * kappa)

    prob = cp.Problem(obj, constraints)

    chosen_solver = solver if solver is not None else cp.CLARABEL
    try:
        prob.solve(solver=chosen_solver)
    except Exception as exc:
        logger.warning("Convex solver '%s' failed: %s", chosen_solver, exc)
        return ConvexOptimizationResult(
            weights=None,
            status="SOLVER_ERROR",
            optimal_value=None,
            diagnostics={"error": str(exc)},
        )

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return ConvexOptimizationResult(
            weights=None,
            status=str(prob.status),
            optimal_value=None,
            diagnostics={"solver_status": prob.status},
        )

    Y_val = Y.value
    if Y_val is None:
        return ConvexOptimizationResult(
            weights=None,
            status="EMPTY_SOLUTION",
            optimal_value=None,
            diagnostics={"solver_status": prob.status},
        )

    # Recover normalized weights: w = Y / kappa
    sum_y = float(np.sum(Y_val))
    if sum_y <= 0:
        return ConvexOptimizationResult(
            weights=None,
            status="DEGENERATE_SCALE",
            optimal_value=None,
            diagnostics={"sum_y": sum_y},
        )

    w_opt = Y_val / sum_y
    # Clip negative rounding artifacts from interior-point solvers
    w_opt = np.maximum(w_opt, 0.0)
    w_opt /= np.sum(w_opt)

    return ConvexOptimizationResult(
        weights=w_opt.flatten(),
        status="OPTIMAL",
        optimal_value=float(cast(float, prob.value))
        if prob.value is not None
        else None,
        diagnostics={
            "solver_status": prob.status,
            "kappa": sum_y,
            "solver": str(chosen_solver),
        },
    )
