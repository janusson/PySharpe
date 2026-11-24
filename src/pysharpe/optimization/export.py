"""Result serialization and artifact export for portfolio optimisation."""

from __future__ import annotations

from pathlib import Path

from .models import OptimisationResult


def prepare_output_dir(path: Path | str) -> Path:
    """Ensure the target directory exists and return the resolved Path."""
    target = Path(path).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_weights(result: OptimisationResult, output_dir: Path | str) -> Path:
    """Save optimized asset weights to a CSV-style text artifact.

    Args:
        result: The optimization result containing asset weights.
        output_dir: Directory where the weights file is written.

    Returns:
        Path: Path to the generated weights artifact.
    """
    target_dir = prepare_output_dir(output_dir)
    output_path = target_dir / f"{result.name}_weights.txt"

    lines = ["ticker,weight"]
    for ticker, weight in result.weights.allocations.items():
        lines.append(f"{ticker},{weight:.8f}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def save_performance(result: OptimisationResult, output_dir: Path | str) -> Path:
    """Save performance statistics to a human-readable text artifact.

    Args:
        result: The optimization result containing performance statistics.
        output_dir: Directory where the performance file is written.

    Returns:
        Path: Path to the generated performance artifact.
    """
    target_dir = prepare_output_dir(output_dir)
    output_path = target_dir / f"{result.name}_performance.txt"

    perf = result.performance
    lines = [
        f"Expected annual return: {perf.expected_return * 100:.2f}%",
        f"Annual volatility: {perf.volatility * 100:.2f}%",
        f"Sharpe Ratio: {perf.sharpe_ratio:.2f}",
    ]
    if perf.portfolio_mer is not None:
        lines.append(f"Portfolio MER: {perf.portfolio_mer * 100:.3f}%")

    lines.append(f"Optimization Window: {perf.start_date} to {perf.end_date}")
    if perf.limiting_ticker:
        lines.append(f"Limiting Ticker: {perf.limiting_ticker}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


__all__ = [
    "prepare_output_dir",
    "save_performance",
    "save_weights",
]
