"""Weighted-average cost-base pool arithmetic shared by the ACB ledgers.

The CRA weighted-average method (ITA s. 47(1)) has one arithmetic core:
acquisitions add shares and cost to the pool, dispositions remove the
sold shares' proportional slice of that pool, and the cost base never
falls below zero once the position is fully closed.

Two ledgers book that arithmetic — the TFSA/registered ledger in
:mod:`pysharpe.execution.tax_tracker` and the Non-Registered compliance
ledger in :mod:`pysharpe.guardrails.tax_compliance`.  They differ in what
they record (commissions, account wrappers, realized gain/loss) and in
their public APIs, so they remain separate classes; only the pool
arithmetic below is shared, so the two can never disagree on how a cost
base is maintained.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - type checking aide
    from .tax_tracker import ACBPosition

__all__ = [
    "add_to_pool",
    "ensure_sellable",
    "reduce_pool_for_sale",
    "unrealized_gain_loss",
    "validate_initial_position",
]

#: Share counts below this threshold are treated as a fully closed position.
#: The guard absorbs floating-point drift when the last fractional share is
#: sold, which would otherwise leave a sliver of cost base behind.
_CLOSED_POSITION_EPSILON = 1e-12


def validate_initial_position(ticker: str, shares: float, cost: float) -> None:
    """Validate a seeded position before it enters the cost-base pool.

    Both ACB ledgers seed themselves from the same
    ``{ticker: (total_shares, total_cost)}`` mapping and must reject the
    same malformed entries.  (After the ``cost < 0`` check below, ``cost == 0``
    and ``cost <= 0`` are equivalent, so the two ledgers agree here.)

    Parameters
    ----------
    ticker :
        Ticker being seeded.
    shares :
        Total shares held.
    cost :
        Total cost base in dollars.

    Raises
    ------
    ValueError
        If *shares* or *cost* is negative, or if a position holds shares
        without any cost base.
    """

    if shares < 0:
        raise ValueError(
            f"Initial shares for '{ticker}' must be non-negative; got {shares}."
        )
    if cost < 0:
        raise ValueError(
            f"Initial cost for '{ticker}' must be non-negative; got {cost}."
        )
    if shares > 0 and cost == 0:
        raise ValueError(
            f"Initial cost for '{ticker}' must be positive when shares > 0; "
            f"got cost={cost} for {shares} shares."
        )


def ensure_sellable(
    position: ACBPosition,
    ticker: str,
    shares: float,
    *,
    no_position_detail: str = "no shares held",
) -> None:
    """Validate that *shares* can be sold from *position*.

    Parameters
    ----------
    position :
        The position being sold from.
    ticker :
        Ticker being sold.
    shares :
        Number of shares to sell.
    no_position_detail :
        Text describing the empty-position condition, used in the error
        message.

    Raises
    ------
    ValueError
        If the position holds no cost base, or if *shares* exceeds the
        position's share count.
    """

    if position.total_shares <= 0 or position.total_cost <= 0:
        raise ValueError(
            f"Cannot sell '{ticker}': {no_position_detail} "
            f"(shares={position.total_shares}, total_cost={position.total_cost})."
        )
    if shares > position.total_shares:
        raise ValueError(
            f"Cannot sell {shares} shares of '{ticker}'; only "
            f"{position.total_shares} held."
        )


def add_to_pool(position: ACBPosition, shares: float, cost: float) -> None:
    """Add an acquisition to the weighted-average cost pool.

    Parameters
    ----------
    position :
        The position to update in place.
    shares :
        Number of shares acquired.  Must be positive.
    cost :
        Total acquisition cost added to the pool, in dollars.  For the
        Non-Registered ledger this includes the commission paid.
    """

    position.total_shares += shares
    position.total_cost += cost


def reduce_pool_for_sale(position: ACBPosition, shares: float) -> float:
    """Remove the proportional cost-base slice of *shares* from the pool.

    The per-share cost basis is unchanged by a disposition: only the share
    count and the total cost are reduced, by the same proportion.

    Parameters
    ----------
    position :
        The position to update in place.
    shares :
        Number of shares being sold.  Must be positive and no greater than
        the position's share count.

    Returns
    -------
    float
        The cost base attributable to the sold shares, in dollars.
    """

    acb_of_sold = shares * position.acb_per_share

    position.total_shares -= shares
    position.total_cost -= acb_of_sold

    # Guard against floating-point drift pushing cost below zero when
    # all shares are sold.
    if position.total_shares < _CLOSED_POSITION_EPSILON:
        position.total_shares = 0.0
        position.total_cost = 0.0

    return acb_of_sold


def unrealized_gain_loss(position: ACBPosition, current_price: float) -> float:
    """Compute the unrealized capital gain or loss for a position.

    Parameters
    ----------
    position :
        The position to value.
    current_price :
        Current market price per share.  Must be non-negative.

    Returns
    -------
    float
        Unrealized gain/loss in dollars; ``0.0`` when no shares are held.
    """

    if current_price < 0:
        raise ValueError(f"current_price must be non-negative; got {current_price}.")
    if position.total_shares <= 0:
        return 0.0
    return position.total_shares * current_price - position.total_cost
