"""Portfolio asset allocation visualization."""

from __future__ import annotations

import logging
from pathlib import Path

from pysharpe.optimization.export import prepare_output_dir
from pysharpe.optimization.models import OptimisationResult
from pysharpe.visualization.utils import require_matplotlib

logger = logging.getLogger(__name__)


def plot_allocation(result: OptimisationResult, output_dir: Path | str) -> Path:
    """Generate and save an allocation pie chart for an OptimisationResult.

    Args:
        result: OptimisationResult containing weights and portfolio name.
        output_dir: Directory where the output image should be saved.

    Returns:
        Path: Path to the generated allocation image file.

    Raises:
        ValueError: If there are no positive weights to plot.
    """
    weights = result.weights.non_zero()
    if not weights:
        raise ValueError("No positive weights to plot")

    plt = require_matplotlib()
    target_dir = prepare_output_dir(output_dir)
    output_path = target_dir / f"{result.name}_allocation.png"

    fig, ax = plt.subplots()
    ax.pie(
        list(weights.values()),
        labels=list(weights.keys()),
        autopct="%1.1f%%",
        startangle=90,
    )
    ax.axis("equal")
    ax.set_title(f"{result.name} Allocation")
    plt.savefig(output_path)
    plt.close(fig)
    return output_path


__all__ = ["plot_allocation"]
