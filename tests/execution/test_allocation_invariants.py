import numpy as np
import pandas as pd
import pytest

from pysharpe.config import AccountType
from pysharpe.execution.allocator import AllocationConfig, allocate_contribution


@pytest.fixture
def base_scored_df():
    return pd.DataFrame(
        [
            {
                "ticker": "VFV",
                "current_value": 1000.0,
                "target_weight": 0.5,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "XIC",
                "current_value": 1000.0,
                "target_weight": 0.5,
                "target_account": "RRSP",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
        ]
    )


def test_zero_contribution_raises(base_scored_df):
    config = AllocationConfig()
    with pytest.raises(ValueError, match="contribution_dollars must be positive"):
        allocate_contribution(base_scored_df, 0.0, config)


def test_zero_room(base_scored_df):
    config = AllocationConfig(
        account_room={AccountType.TFSA: 0.0, AccountType.RRSP: 0.0}
    )
    result = allocate_contribution(base_scored_df, 1000.0, config)
    assert np.isclose(result["recommended_allocation"].sum(), 1000.0)
    orig_rows = result[result["target_account"].isin(["TFSA", "RRSP"])]
    assert orig_rows["recommended_allocation"].sum() == 0.0
    assert orig_rows["spillover_allocation"].sum() == 1000.0
    assert (orig_rows["spillover_account"] == "NON_REG").all()


def test_smaller_than_min_order(base_scored_df):
    config = AllocationConfig(min_allocation_dollars=10000.0)
    result = allocate_contribution(base_scored_df, 50.0, config)
    # The entire contribution is UNALLOCATED
    assert np.isclose(result["recommended_allocation"].sum(), 0.0)


def test_multiple_assets_competing_same_room():
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "current_value": 1000,
                "target_weight": 0.5,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "B",
                "current_value": 1000,
                "target_weight": 0.5,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
        ]
    )
    config = AllocationConfig(account_room={AccountType.TFSA: 500.0})
    result = allocate_contribution(df, 1000.0, config)
    tfsa_mask = result["target_account"] == "TFSA"
    assert np.isclose(result.loc[tfsa_mask, "recommended_allocation"].sum(), 500.0)
    assert np.isclose(result.loc[tfsa_mask, "spillover_allocation"].sum(), 500.0)
    assert np.isclose(result["recommended_allocation"].sum(), 1000.0)


def test_multiple_registered_accounts_different_capacities():
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "current_value": 1000,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "B",
                "current_value": 1000,
                "target_account": "RRSP",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "C",
                "current_value": 1000,
                "target_account": "FHSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
        ]
    )
    config = AllocationConfig(
        account_room={
            AccountType.TFSA: 100.0,
            AccountType.RRSP: 200.0,
            AccountType.FHSA: 300.0,
        }
    )
    result = allocate_contribution(df, 3000.0, config)
    orig = result[result["target_account"].isin(["TFSA", "RRSP", "FHSA"])].set_index(
        "ticker"
    )
    assert np.isclose(orig.loc["A", "recommended_allocation"], 100.0)
    assert np.isclose(orig.loc["B", "recommended_allocation"], 200.0)
    assert np.isclose(orig.loc["C", "recommended_allocation"], 300.0)
    assert np.isclose(result["recommended_allocation"].sum(), 3000.0)


def test_json_boundary_parsing():
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "target_account": "TFSA",
                "current_value": 1000,
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            }
        ]
    )
    # config created with string keys, simulating JSON parse
    config = AllocationConfig(**{"available_contribution_room": {"TFSA": 500.0}})
    result = allocate_contribution(df, 1000.0, config)
    tfsa_row = result[result["target_account"] == "TFSA"].iloc[0]
    # If string keys are parsed correctly, it should respect the 500 room!
    assert np.isclose(tfsa_row["recommended_allocation"], 500.0)


def test_duplicate_ticker_rows():
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "current_value": 1000,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "A",
                "current_value": 1000,
                "target_account": "RRSP",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
        ]
    )
    config = AllocationConfig(
        account_room={AccountType.TFSA: 100.0, AccountType.RRSP: 100.0}
    )
    result = allocate_contribution(df, 1000.0, config)
    assert np.isclose(result["recommended_allocation"].sum(), 1000.0)


def test_deterministic_identical_inputs():
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "current_value": 1000,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
            {
                "ticker": "B",
                "current_value": 1000,
                "target_account": "TFSA",
                "underweight": 0.1,
                "valuation_score": 0.5,
                "opportunity_score": 0.5,
            },
        ]
    )
    config = AllocationConfig(account_room={AccountType.TFSA: 500.0})
    res1 = allocate_contribution(df, 1000.0, config)
    res2 = allocate_contribution(df, 1000.0, config)
    pd.testing.assert_frame_equal(res1, res2)
