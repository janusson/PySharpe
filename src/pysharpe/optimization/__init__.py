"""Optimisation helpers."""

from typing import TYPE_CHECKING, Any

from .base import OptimizationResult, PortfolioOptimizer
from .black_litterman import (
    blend_views,
    build_views_uncertainty,
    compute_implied_returns,
)
from .estimators import (
    compute_linear_shrinkage,
    compute_nonlinear_shrinkage,
    ensure_strictly_psd,
    prepare_returns,
)
from .hrp import HierarchicalRiskParity
from .models import OptimisationPerformance, OptimisationResult, PortfolioWeights
from .sharpe_optimizer import SharpeOptimizer, SharpeOptimizerConfig
from .tax_location import (
    AccountType,
    AssetLocationEngine,
    AssetTaxCharacteristics,
    ReturnBasis,
    TaxProfile,
    build_asset_characteristics,
    build_asset_characteristics_batch,
)
from .weights import normalize_weights

if TYPE_CHECKING:
    from .bayesian import BayesianOptimizer


def __getattr__(name: str) -> Any:
    if name == "BayesianOptimizer":
        from .bayesian import BayesianOptimizer

        return BayesianOptimizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PortfolioWeights",
    "OptimisationPerformance",
    "OptimisationResult",
    "OptimizationResult",
    "PortfolioOptimizer",
    "normalize_weights",
    "BayesianOptimizer",
    "HierarchicalRiskParity",
    "SharpeOptimizer",
    "SharpeOptimizerConfig",
    "AccountType",
    "AssetLocationEngine",
    "AssetTaxCharacteristics",
    "ReturnBasis",
    "TaxProfile",
    "build_asset_characteristics",
    "build_asset_characteristics_batch",
    "blend_views",
    "build_views_uncertainty",
    "compute_implied_returns",
    "compute_linear_shrinkage",
    "compute_nonlinear_shrinkage",
    "ensure_strictly_psd",
    "prepare_returns",
]
