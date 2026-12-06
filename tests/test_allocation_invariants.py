"""Financial invariants for ``allocate_contribution`` (synthetic data only).

Adapted from the Antigravity ``test_allocation_invariants`` draft (preserved at
``preserve/worktree-pysharpe-pr-148``) and extended with the invariants the
convergence review required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pysharpe.config import AccountType
from pysharpe.exceptions import DataValidationError
from pysharpe.execution.allocator import AllocationConfig, allocate_contribution

REGISTERED = {"TFSA", "RRSP", "FHSA"}


def _row(ticker: str, account: str, score: float = 0.5, under: float = 0.1) -> dict:
    return {
        "ticker": ticker,
        "current_value": 1000.0,
        "target_account": account,
        "underweight": under,
        "valuation_score": 0.5,
        "opportunity_score": score,
    }


def _check_invariants(result: pd.DataFrame, contribution: float, room: dict) -> None:
    total = result["recommended_allocation"].sum()
    unallocated = result.attrs["unallocated_cash"]
    assert total <= contribution + 1e-9
    assert unallocated >= -1e-9
    assert np.isclose(total + unallocated, contribution)
    for acct, cap in room.items():
        spent = result.loc[
            result["target_account"].str.upper() == acct.value, "recommended_allocation"
        ].sum()
        assert spent <= cap + 1e-9, f"{acct} exceeded room"


def test_zero_contribution_raises():
    with pytest.raises(ValueError, match="contribution_dollars must be positive"):
        allocate_contribution(pd.DataFrame([_row("A", "TFSA")]), 0.0)


def test_conservation_and_room_caps_with_spillover():
    df = pd.DataFrame([_row("A", "TFSA"), _row("B", "RRSP"), _row("C", "FHSA")])
    room = {AccountType.TFSA: 100.0, AccountType.RRSP: 200.0, AccountType.FHSA: 300.0}
    result = allocate_contribution(df, 3000.0, AllocationConfig(account_room=room))
    _check_invariants(result, 3000.0, room)
    reg = result[result["target_account"].isin(REGISTERED)].set_index("ticker")
    assert np.isclose(reg.loc["A", "recommended_allocation"], 100.0)
    assert np.isclose(reg.loc["B", "recommended_allocation"], 200.0)
    assert np.isclose(reg.loc["C", "recommended_allocation"], 300.0)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)


def test_competing_assets_share_one_room():
    df = pd.DataFrame([_row("A", "TFSA"), _row("B", "TFSA")])
    room = {AccountType.TFSA: 500.0}
    result = allocate_contribution(df, 1000.0, AllocationConfig(account_room=room))
    _check_invariants(result, 1000.0, room)
    assert np.isclose(
        result.loc[result["target_account"] == "TFSA", "recommended_allocation"].sum(),
        500.0,
    )


def test_json_string_keys_resolve_and_are_enforced():
    df = pd.DataFrame([_row("A", "TFSA")])
    config = AllocationConfig(**{"available_contribution_room": {"tfsa": 500.0}})
    result = allocate_contribution(df, 1000.0, config)
    tfsa = result[result["target_account"] == "TFSA"].iloc[0]
    assert np.isclose(tfsa["recommended_allocation"], 500.0)
    _check_invariants(result, 1000.0, {AccountType.TFSA: 500.0})


@pytest.mark.parametrize(
    "room",
    [
        {"TFS4": 500.0},  # unknown label
        {"TFSA": -1.0},  # negative
        {"TFSA": float("nan")},  # non-finite
        {"TFSA": float("inf")},
        {"TFSA": 100.0, "tfsa": 900.0},  # duplicates after normalisation
    ],
)
def test_invalid_or_ambiguous_room_is_rejected(room):
    with pytest.raises(DataValidationError):
        AllocationConfig(available_contribution_room=room)


def test_unknown_target_account_label_is_rejected_not_unlimited():
    df = pd.DataFrame([_row("A", "TFS4")])
    config = AllocationConfig(account_room={AccountType.TFSA: 100.0})
    with pytest.raises(DataValidationError, match="TFS4"):
        allocate_contribution(df, 1000.0, config)


def test_enum_account_labels_are_capped_by_room():
    """An ``AccountType`` cell is a label, not a ``str(AccountType.X)`` string."""
    df = pd.DataFrame([_row("A", AccountType.TFSA)])
    room = {AccountType.TFSA: 100.0}
    result = allocate_contribution(df, 1000.0, AllocationConfig(account_room=room))
    registered = result.loc[
        result["target_account"] == AccountType.TFSA, "recommended_allocation"
    ]
    assert registered.sum() == pytest.approx(100.0)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)
    assert result["recommended_allocation"].sum() == pytest.approx(1000.0)


def test_contribution_below_min_order_is_reported_unallocated():
    df = pd.DataFrame([_row("A", "TFSA"), _row("B", "RRSP")])
    config = AllocationConfig(
        account_room={AccountType.TFSA: 1e6, AccountType.RRSP: 1e6},
        min_allocation_dollars=10_000.0,
    )
    result = allocate_contribution(df, 50.0, config)
    assert result["recommended_allocation"].sum() == 0.0
    assert result.attrs["unallocated_cash"] == pytest.approx(50.0)


def test_min_order_authoritative_after_spillover():
    """Room leaves a $10 fragment; with a $25 minimum nothing may be < $25."""
    df = pd.DataFrame([_row("A", "TFSA")])
    room = {AccountType.TFSA: 10.0}
    config = AllocationConfig(account_room=room, min_allocation_dollars=25.0)
    result = allocate_contribution(df, 1000.0, config)
    funded = result.loc[result["recommended_allocation"] > 0, "recommended_allocation"]
    assert (funded >= 25.0 - 1e-9).all()
    _check_invariants(result, 1000.0, room)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)


def test_min_order_authoritative_when_overflow_is_a_small_fragment():
    """Room covers all but $10: the $10 overflow must not become a sub-min order."""
    df = pd.DataFrame([_row("A", "TFSA")])
    room = {AccountType.TFSA: 990.0}
    config = AllocationConfig(account_room=room, min_allocation_dollars=25.0)
    result = allocate_contribution(df, 1000.0, config)
    funded = result.loc[result["recommended_allocation"] > 0, "recommended_allocation"]
    assert (funded >= 25.0 - 1e-9).all()
    _check_invariants(result, 1000.0, room)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)


def test_equal_scores_are_deterministic_under_row_permutation():
    rows = [_row("A", "TFSA"), _row("B", "TFSA"), _row("C", "TFSA")]
    config = AllocationConfig(account_room={AccountType.TFSA: 500.0})
    forward = allocate_contribution(pd.DataFrame(rows), 900.0, config)
    reverse = allocate_contribution(pd.DataFrame(rows[::-1]), 900.0, config)

    def key(frame: pd.DataFrame) -> pd.DataFrame:
        cols = ["ticker", "target_account", "recommended_allocation"]
        return frame[cols].sort_values(cols[:2]).reset_index(drop=True)

    pd.testing.assert_frame_equal(key(forward), key(reverse))


def test_repeat_call_is_identical():
    df = pd.DataFrame([_row("A", "TFSA"), _row("B", "TFSA")])
    config = AllocationConfig(account_room={AccountType.TFSA: 500.0})
    first = allocate_contribution(df, 1000.0, config)
    second = allocate_contribution(df, 1000.0, config)
    pd.testing.assert_frame_equal(first, second)


# ---------------------------------------------------------------------------
# Hand-computed fixtures (SYNTHETIC).  Expected values are literals derived
# on paper, not by calling the code under test.
#
# need_i = underweight_i * (valuation_epsilon[0.1] + valuation_i)
#   A: 0.2 * (0.1 + 0.4) = 0.10     B: 0.1 * (0.1 + 0.4) = 0.05
#   C: 0.1 * (0.1 + 0.9) = 0.10     total 0.25
# On a $1,000 contribution: A $400, B $200, C $400.
# ---------------------------------------------------------------------------


def _hand_df() -> pd.DataFrame:
    def r(t, acct, under, val, score):
        return {
            "ticker": t,
            "current_value": 1000.0,
            "target_account": acct,
            "underweight": under,
            "valuation_score": val,
            "opportunity_score": score,
        }

    return pd.DataFrame(
        [
            r("A", "TFSA", 0.2, 0.4, 0.9),
            r("B", "RRSP", 0.1, 0.4, 0.8),
            r("C", "NON_REG", 0.1, 0.9, 0.7),
        ]
    )


def _by_ticker_account(result: pd.DataFrame) -> dict[tuple[str, str], float]:
    grouped = result.groupby(["ticker", "target_account"])["recommended_allocation"]
    return {k: float(v) for k, v in grouped.sum().items()}


def test_hand_computed_spillover_split():
    # A: $400 need, TFSA room $150 -> $150 TFSA + $250 NON_REG (both >= $25).
    config = AllocationConfig(
        account_room={AccountType.TFSA: 150.0, AccountType.RRSP: 500.0}
    )
    result = allocate_contribution(_hand_df(), 1000.0, config)
    got = _by_ticker_account(result)
    assert got[("A", "TFSA")] == pytest.approx(150.0)
    assert got[("A", "NON_REG")] == pytest.approx(250.0)
    assert got[("B", "RRSP")] == pytest.approx(200.0)
    assert got[("C", "NON_REG")] == pytest.approx(400.0)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)


def test_hand_computed_minimum_filter_then_whole_order_spillover():
    # min $250: B ($200) is dropped; A and C re-normalise 400:400 -> $500 each.
    # A's TFSA room $150 < $250 minimum, so A's whole $500 goes to NON_REG.
    config = AllocationConfig(
        account_room={AccountType.TFSA: 150.0, AccountType.RRSP: 500.0},
        min_allocation_dollars=250.0,
    )
    result = allocate_contribution(_hand_df(), 1000.0, config)
    got = _by_ticker_account(result)
    assert got.get(("A", "TFSA"), 0.0) == pytest.approx(0.0)
    assert got[("A", "NON_REG")] == pytest.approx(500.0)
    assert got.get(("B", "RRSP"), 0.0) == pytest.approx(0.0)
    assert got[("C", "NON_REG")] == pytest.approx(500.0)
    assert result.attrs["unallocated_cash"] == pytest.approx(0.0)
