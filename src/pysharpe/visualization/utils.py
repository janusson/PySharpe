"""Shared helpers for optional visualisation dependencies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - type checking aide
    from matplotlib.axes import Axes

__all__ = ["require_matplotlib", "resolve_axes"]


def require_matplotlib() -> Any:
    """Return the ``matplotlib.pyplot`` module, raising a friendly error if missing."""

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:  # pragma: no cover - handled by callers
        raise RuntimeError("matplotlib must be installed to render charts.") from exc
    return plt


def resolve_axes(
    ax: Axes | None,
    *,
    figsize: tuple[float, float] | None = None,
) -> tuple[Axes, Any]:
    """Return *ax*, creating a new figure and axes when it is ``None``.

    Every plotting helper in this package accepts an optional ``ax`` so
    callers can compose several charts on one figure.  This resolves that
    argument in one place instead of repeating the same branch in each
    plotting function.

    Parameters
    ----------
    ax :
        The axes supplied by the caller, or ``None`` to create a new one.
    figsize :
        Figure size used when a new figure is created.  ``None`` uses
        matplotlib's default.

    Returns
    -------
    tuple
        The resolved axes and the ``matplotlib.pyplot`` module.
    """

    plt = require_matplotlib()
    if ax is None:
        if figsize is None:
            _, created = plt.subplots()
        else:
            _, created = plt.subplots(figsize=figsize)
        return created, plt
    return ax, plt
