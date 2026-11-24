"""Data structures for optimisation outputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from .weights import normalize_weights


@dataclass(frozen=True, eq=False)
class PortfolioWeights(Mapping[str, float]):
    """Container for portfolio allocations keyed by ticker.

    Implements the Mapping protocol for dict-like access while preserving
    domain helper methods (`non_zero`, `normalized`).

    Attributes:
        allocations: Mapping of ticker symbol to weight (fractions sum to ~1).

    Example:
        >>> from pysharpe.optimization.models import PortfolioWeights
        >>> weights = PortfolioWeights({"VFV.TO": 0.6, "VCN.TO": 0.4})
        >>> weights["VFV.TO"]
        0.6
        >>> weights.non_zero()
        {'VFV.TO': 0.6, 'VCN.TO': 0.4}
    """

    allocations: dict[str, float]

    def __getitem__(self, key: str) -> float:
        return self.allocations[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.allocations)

    def __len__(self) -> int:
        return len(self.allocations)

    def __contains__(self, key: object) -> bool:
        return key in self.allocations

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PortfolioWeights):
            return self.allocations == other.allocations
        if isinstance(other, Mapping):
            return self.allocations == dict(other)
        return False

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.allocations.items())))

    def get(self, key: str, default: float | None = None) -> float | None:  # type: ignore[override]
        return self.allocations.get(key, default)

    def keys(self) -> Any:
        return self.allocations.keys()

    def values(self) -> Any:
        return self.allocations.values()

    def items(self) -> Any:
        return self.allocations.items()

    def copy(self) -> dict[str, float]:
        """Return a shallow copy of the allocations dictionary."""
        return self.allocations.copy()

    def to_dict(self) -> dict[str, float]:
        """Convert allocations to a plain dictionary."""
        return dict(self.allocations)

    def non_zero(self) -> dict[str, float]:
        """Return strictly positive allocations."""
        return {
            ticker: weight for ticker, weight in self.allocations.items() if weight > 0
        }

    def normalized(self) -> dict[str, float]:
        """Return a normalized copy of the allocations."""
        return normalize_weights(self.allocations)


@dataclass(frozen=True)
class OptimisationPerformance:
    """Performance metrics captured after optimisation.

    Example:
        >>> from pysharpe.optimization.models import OptimisationPerformance
        >>> perf = OptimisationPerformance(0.1, 0.15, 0.9, "2020-01-01", "2021-01-01")
        >>> perf.sharpe_ratio
        0.9
    """

    expected_return: float
    volatility: float
    sharpe_ratio: float
    start_date: str = ""
    end_date: str = ""
    limiting_ticker: str | None = None
    portfolio_mer: float | None = None


@dataclass(frozen=True, init=False)
class OptimisationResult:
    """Canonical representation of portfolio optimisation outputs.

    Unifies the former `OptimizationResult` and `OptimisationResult` models into
    a single typed dataclass supporting asset weights, performance metrics,
    2D asset-by-account allocations, solver diagnostics, and return-basis metadata.

    Attributes:
        name: Name of the portfolio.
        weights: Container of optimized asset weights.
        performance: Detailed performance metrics container.
        expected_return: Annualized expected return.
        volatility: Annualized volatility (standard deviation).
        sharpe_ratio: Annualized Sharpe ratio.
        account_weights: Optional 2D allocation mapping (ticker, account) -> weight.
        status: Solver status string ('optimal', 'suboptimal', etc.).
        diagnostics: Solver diagnostic details.
        estimator_metadata: Metadata regarding return/covariance estimation.
    """

    name: str
    weights: PortfolioWeights
    performance: OptimisationPerformance
    expected_return: float
    volatility: float
    sharpe_ratio: float
    account_weights: dict[tuple[str, str], float] | None
    status: str
    diagnostics: dict[str, Any]
    estimator_metadata: dict[str, Any]

    def __init__(
        self,
        *args: Any,
        name: str = "portfolio",
        weights: PortfolioWeights | dict[str, float] | None = None,
        performance: OptimisationPerformance | None = None,
        expected_return: float | None = None,
        volatility: float | None = None,
        sharpe_ratio: float | None = None,
        account_weights: dict[tuple[str, str], float] | None = None,
        status: str = "optimal",
        diagnostics: dict[str, Any] | None = None,
        estimator_metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize an OptimisationResult supporting both legacy signatures.

        Supports:
        - `OptimisationResult(name, weights, performance)`
        - `OptimizationResult(weights, expected_return, volatility, sharpe_ratio)`
        - Keyword argument initialization.
        """
        # Positional argument disambiguation
        if len(args) == 4:
            # Legacy OptimizationResult signature: (weights, expected_return, volatility, sharpe_ratio)
            weights = args[0]
            expected_return = args[1]
            volatility = args[2]
            sharpe_ratio = args[3]
        elif len(args) == 3:
            # Legacy OptimisationResult signature: (name, weights, performance)
            name = str(args[0])
            weights = args[1]
            performance = args[2]
        elif len(args) == 2:
            if isinstance(args[0], str):
                name = args[0]
                weights = args[1]
            else:
                weights = args[0]
                expected_return = args[1]
        elif len(args) == 1:
            if isinstance(args[0], (dict, PortfolioWeights)):
                weights = args[0]
            else:
                name = str(args[0])

        # Normalize weights into PortfolioWeights
        if isinstance(weights, PortfolioWeights):
            pw = weights
        elif isinstance(weights, dict):
            pw = PortfolioWeights(weights)
        elif weights is None:
            pw = PortfolioWeights({})
        else:
            # If iterable of pairs or mapping-like
            pw = PortfolioWeights(dict(weights))

        # Reconcile performance vs top-level metrics
        if performance is not None:
            perf = performance
            er = (
                perf.expected_return
                if expected_return is None
                else float(expected_return)
            )
            vol = perf.volatility if volatility is None else float(volatility)
            sr = perf.sharpe_ratio if sharpe_ratio is None else float(sharpe_ratio)
        else:
            er = float(expected_return if expected_return is not None else 0.0)
            vol = float(volatility if volatility is not None else 0.0)
            sr = float(sharpe_ratio if sharpe_ratio is not None else 0.0)
            perf = OptimisationPerformance(
                expected_return=er,
                volatility=vol,
                sharpe_ratio=sr,
                start_date=kwargs.get("start_date", ""),
                end_date=kwargs.get("end_date", ""),
                limiting_ticker=kwargs.get("limiting_ticker"),
                portfolio_mer=kwargs.get("portfolio_mer"),
            )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "weights", pw)
        object.__setattr__(self, "performance", perf)
        object.__setattr__(self, "expected_return", er)
        object.__setattr__(self, "volatility", vol)
        object.__setattr__(self, "sharpe_ratio", sr)
        object.__setattr__(self, "account_weights", account_weights)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "diagnostics", diagnostics or {})
        object.__setattr__(self, "estimator_metadata", estimator_metadata or {})

    @property
    def summary(self) -> str:
        """Return a human-readable summary of key metrics."""
        return (
            f"{self.name}: expected {self.performance.expected_return:.2%}, "
            f"volatility {self.performance.volatility:.2%}, "
            f"sharpe {self.performance.sharpe_ratio:.2f}"
        )

    def weights_dict(self) -> dict[str, float]:
        """Return weights as a plain dictionary."""
        return self.weights.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a dictionary representation."""
        return {
            "name": self.name,
            "weights": self.weights.to_dict(),
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "account_weights": self.account_weights,
            "status": self.status,
            "diagnostics": self.diagnostics,
            "estimator_metadata": self.estimator_metadata,
        }


# Canonical alias ensuring seamless interoperability between US and CAD spellings
OptimizationResult = OptimisationResult

__all__ = [
    "OptimisationPerformance",
    "OptimisationResult",
    "OptimizationResult",
    "PortfolioWeights",
]
