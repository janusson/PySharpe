"""Base classes and protocols for portfolio optimization."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import OptimisationResult, OptimizationResult


@runtime_checkable
class PortfolioOptimizer(Protocol):
    """Protocol for portfolio optimization strategies."""

    def optimize(self) -> OptimizationResult:
        """Perform portfolio optimization and return the results.

        Returns:
            OptimizationResult: The result containing weights and performance metrics.
        """
        ...


__all__ = [
    "OptimisationResult",
    "OptimizationResult",
    "PortfolioOptimizer",
]
