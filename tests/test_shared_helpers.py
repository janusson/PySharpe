"""Tests for the shared modules extracted during the duplication refactor.

.. note::

    **Canadian ETF Context** — These modules carry the rules that several
    pipelines depend on: the interior-only gap-filling policy, the ACB
    pool arithmetic, the broker holdings grammar, and the harmonized
    comparison contract.  Each is asserted here directly so a change to a
    shared helper cannot silently move the behaviour of a single consumer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pysharpe.analysis.harmonized import (
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_SHRINKAGE_FLOOR,
    apply_account_drag,
)
from pysharpe.data.collated import collated_csv_path, load_collated_prices
from pysharpe.data.frames import ffill_within_observed_range, latest_prices_from_frame
from pysharpe.exceptions import DataIngestionError, DataValidationError
from pysharpe.execution.acb_pool import (
    add_to_pool,
    ensure_sellable,
    reduce_pool_for_sale,
    unrealized_gain_loss,
    validate_initial_position,
)
from pysharpe.execution.holdings import (
    CLI_ERROR_MESSAGES,
    DOMAIN_ERROR_MESSAGES,
    parse_holdings_mapping,
)
from pysharpe.optimization.tax_location import (
    AccountType,
    AssetLocationEngine,
    AssetTaxCharacteristics,
    TaxProfile,
)

# ---------------------------------------------------------------------------
# data.frames — interior-only gap filling
# ---------------------------------------------------------------------------


def test_ffill_fills_interior_gaps_only():
    frame = pd.DataFrame(
        {
            "A": [1.0, np.nan, 3.0, np.nan, 5.0],
            "B": [np.nan, np.nan, 3.0, 4.0, 5.0],
        }
    )

    result = ffill_within_observed_range(frame)

    # Interior gap in A is forward-filled.
    assert result.loc[1, "A"] == 1.0
    # Leading gap in B stays missing — no backward fill (lookahead bias).
    assert pd.isna(result.loc[0, "B"])
    assert pd.isna(result.loc[1, "B"])
    # A's gap at index 3 is interior (A is observed again at index 4),
    # so it is forward-filled rather than left missing.
    assert result.loc[3, "A"] == 3.0
    # The input frame is not modified.
    assert pd.isna(frame.loc[1, "A"])


def test_ffill_never_fills_before_the_first_observation():
    frame = pd.DataFrame({"A": [np.nan, np.nan, 3.0, 4.0]})

    result = ffill_within_observed_range(frame)

    assert pd.isna(result.loc[0, "A"])
    assert pd.isna(result.loc[1, "A"])
    assert result.loc[2, "A"] == 3.0


def test_ffill_never_fills_after_the_last_observation():
    frame = pd.DataFrame({"A": [1.0, 2.0, np.nan, np.nan]})

    result = ffill_within_observed_range(frame)

    assert result.loc[1, "A"] == 2.0
    assert pd.isna(result.loc[2, "A"])
    assert pd.isna(result.loc[3, "A"])


def test_ffill_on_a_gap_free_frame_is_a_no_op():
    frame = pd.DataFrame({"A": [1.0, 2.0, 3.0]})

    result = ffill_within_observed_range(frame)

    pd.testing.assert_frame_equal(result, frame)


def test_ffill_handles_an_all_missing_column():
    frame = pd.DataFrame({"A": [1.0, 2.0], "B": [np.nan, np.nan]})

    result = ffill_within_observed_range(frame)

    assert result["B"].isna().all()


# ---------------------------------------------------------------------------
# data.frames — latest price extraction
# ---------------------------------------------------------------------------


def test_latest_prices_returns_most_recent_observation():
    frame = pd.DataFrame(
        {
            "VEQT.TO": [10.0, 11.0, 12.0],
            "XEQT.TO": [20.0, 21.0, 22.0],
        }
    )

    result = latest_prices_from_frame(frame)

    assert list(result.columns) == ["ticker", "latest_price"]
    assert list(result["ticker"]) == ["VEQT.TO", "XEQT.TO"]
    assert list(result["latest_price"]) == [12.0, 22.0]


def test_latest_prices_uses_last_known_quote_for_gaps():
    frame = pd.DataFrame({"A": [10.0, 11.0, np.nan]})

    result = latest_prices_from_frame(frame)

    assert result["latest_price"].iloc[0] == 11.0


def test_latest_prices_drops_tickers_without_any_price():
    frame = pd.DataFrame({"A": [10.0, 11.0], "B": [np.nan, np.nan]})

    result = latest_prices_from_frame(frame)

    assert list(result["ticker"]) == ["A"]


def test_latest_prices_strips_ticker_whitespace_and_preserves_order():
    frame = pd.DataFrame({"  VEQT.TO ": [10.0], "XEQT.TO": [20.0]})

    result = latest_prices_from_frame(frame)

    assert list(result["ticker"]) == ["VEQT.TO", "XEQT.TO"]


def test_latest_prices_on_empty_frame_returns_empty_table():
    result = latest_prices_from_frame(pd.DataFrame())

    assert result.empty
    assert list(result.columns) == ["ticker", "latest_price"]


def test_latest_prices_ignores_non_numeric_columns():
    frame = pd.DataFrame({"A": [10.0, 11.0], "label": ["x", "y"]})

    result = latest_prices_from_frame(frame)

    assert list(result["ticker"]) == ["A"]


# ---------------------------------------------------------------------------
# data.collated — collated artefact paths and loading
# ---------------------------------------------------------------------------


def test_collated_csv_path_uses_the_portfolio_stem(tmp_path: Path):
    path = collated_csv_path(tmp_path, "my_portfolio")

    assert path == tmp_path / "my_portfolio_collated.csv"


def test_load_collated_prices_reads_and_parses_dates(tmp_path: Path):
    path = tmp_path / "demo_collated.csv"
    path.write_text(
        "Date,VEQT.TO,XEQT.TO\n2024-01-01,9.0,19.0\n2024-01-02,10.0,20.0\n",
        encoding="utf-8",
    )

    frame = load_collated_prices(path)

    assert list(frame.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert frame.loc["2024-01-01", "VEQT.TO"] == 9.0


def test_load_collated_prices_trims_to_time_constraint(tmp_path: Path):
    path = tmp_path / "demo_collated.csv"
    path.write_text(
        "Date,VEQT.TO\n2024-01-01,9.0\n2024-01-02,10.0\n2024-01-03,11.0\n",
        encoding="utf-8",
    )

    frame = load_collated_prices(path, time_constraint="2024-01-02")

    assert list(frame.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_load_collated_prices_forward_fills_interior_gaps(tmp_path: Path):
    path = tmp_path / "demo_collated.csv"
    path.write_text(
        "Date,VEQT.TO,XEQT.TO\n2024-01-01,9.0,19.0\n2024-01-02,10.0,\n",
        encoding="utf-8",
    )

    frame = load_collated_prices(path)

    # The interior gap carries the last known quote forward.
    assert frame.loc["2024-01-02", "XEQT.TO"] == 19.0


def test_load_collated_prices_leaves_leading_gaps_missing(tmp_path: Path):
    path = tmp_path / "demo_collated.csv"
    path.write_text(
        "Date,VEQT.TO,XEQT.TO\n2024-01-01,9.0,\n2024-01-02,10.0,20.0\n",
        encoding="utf-8",
    )

    frame = load_collated_prices(path)

    # No backward fill — a leading gap has no prior quote to carry.
    assert pd.isna(frame.loc["2024-01-01", "XEQT.TO"])


def test_load_collated_prices_raises_for_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_collated_prices(tmp_path / "absent_collated.csv")


# ---------------------------------------------------------------------------
# execution.holdings — broker holdings grammar
# ---------------------------------------------------------------------------


def test_parse_holdings_mapping_accepts_inline_json():
    parsed = parse_holdings_mapping('{"VEQT.TO": 100.5, "XEQT.TO": 50}')

    assert parsed == {"VEQT.TO": 100.5, "XEQT.TO": 50.0}


def test_parse_holdings_mapping_accepts_a_file_path(tmp_path: Path):
    path = tmp_path / "holdings.json"
    path.write_text(json.dumps({"VEQT.TO": 100.0}), encoding="utf-8")

    parsed = parse_holdings_mapping(str(path))

    assert parsed == {"VEQT.TO": 100.0}


def test_parse_holdings_mapping_strips_ticker_whitespace():
    parsed = parse_holdings_mapping('{"  VEQT.TO  ": 100.0}')

    assert parsed == {"VEQT.TO": 100.0}


def test_parse_holdings_mapping_coerces_numeric_strings():
    parsed = parse_holdings_mapping('{"VEQT.TO": "100.25"}')

    assert parsed == {"VEQT.TO": 100.25}


def test_parse_holdings_mapping_accepts_zero():
    parsed = parse_holdings_mapping('{"VEQT.TO": 0}')

    assert parsed == {"VEQT.TO": 0.0}


def test_parse_holdings_mapping_rejects_negative_values():
    with pytest.raises(DataValidationError, match="cannot be negative"):
        parse_holdings_mapping('{"VEQT.TO": -1.0}')


def test_parse_holdings_mapping_rejects_non_numeric_values():
    with pytest.raises(DataValidationError, match="Invalid holdings value"):
        parse_holdings_mapping('{"VEQT.TO": "not-a-number"}')


def test_parse_holdings_mapping_rejects_malformed_json():
    with pytest.raises(DataValidationError, match="not valid"):
        parse_holdings_mapping('{"VEQT.TO": 100.0,}')


def test_parse_holdings_mapping_rejects_non_object_payloads():
    with pytest.raises(DataValidationError, match="must be an object"):
        parse_holdings_mapping("[1, 2, 3]")


def test_parse_holdings_mapping_rejects_an_empty_payload():
    with pytest.raises(DataValidationError, match="did not contain any valid"):
        parse_holdings_mapping("{}")


def test_parse_holdings_mapping_raises_data_ingestion_error_for_unreadable_file(
    tmp_path: Path,
):
    directory = tmp_path / "holdings.json"
    directory.mkdir()

    with pytest.raises(DataIngestionError, match="Cannot read holdings file"):
        parse_holdings_mapping(str(directory))


def test_parse_holdings_mapping_reports_an_integer_negative_value_unadorned():
    """An integer payload renders as ``-1``, not ``-1.0``."""
    with pytest.raises(DataValidationError) as exc:
        parse_holdings_mapping('{"VEQT.TO": -1}')

    assert "Got: -1" in str(exc.value)
    assert "Got: -1.0" not in str(exc.value)


def test_parse_holdings_mapping_reports_a_float_negative_value():
    with pytest.raises(DataValidationError) as exc:
        parse_holdings_mapping('{"VEQT.TO": -1.5}')

    assert "Got: -1.5" in str(exc.value)


def test_parse_holdings_mapping_accepts_alternate_message_set():
    parsed = parse_holdings_mapping(
        '{"VEQT.TO": 100.0}',
        messages=CLI_ERROR_MESSAGES,
    )

    assert parsed == {"VEQT.TO": 100.0}


def test_cli_message_set_uses_the_cli_wording():
    with pytest.raises(DataValidationError) as exc:
        parse_holdings_mapping('{"VEQT.TO": "abc"}', messages=CLI_ERROR_MESSAGES)

    assert str(exc.value) == "Invalid holdings value for ticker VEQT.TO."


def test_domain_message_set_uses_the_domain_wording():
    with pytest.raises(DataValidationError) as exc:
        parse_holdings_mapping(
            '{"VEQT.TO": "abc"}',
            messages=DOMAIN_ERROR_MESSAGES,
        )

    assert str(exc.value) == (
        "Invalid holdings value for ticker 'VEQT.TO'. "
        "Value must be a number, got: 'abc'"
    )


# ---------------------------------------------------------------------------
# execution.acb_pool — CRA weighted-average cost base arithmetic
# ---------------------------------------------------------------------------


def _position(shares: float, cost: float):
    from pysharpe.execution.tax_tracker import ACBPosition

    return ACBPosition(ticker="VEQT.TO", total_shares=shares, total_cost=cost)


def test_add_to_pool_accumulates_shares_and_cost():
    position = _position(10.0, 100.0)

    add_to_pool(position, 5.0, 60.0)

    assert position.total_shares == 15.0
    assert position.total_cost == 160.0
    assert position.acb_per_share == pytest.approx(160.0 / 15.0)


def test_reduce_pool_for_sale_removes_the_proportional_slice():
    position = _position(10.0, 100.0)

    sold_cost = reduce_pool_for_sale(position, 4.0)

    assert sold_cost == pytest.approx(40.0)
    assert position.total_shares == pytest.approx(6.0)
    assert position.total_cost == pytest.approx(60.0)
    # The per-share basis is unchanged by a disposition.
    assert position.acb_per_share == pytest.approx(10.0)


def test_reduce_pool_for_sale_closes_the_position_exactly():
    position = _position(3.0, 300.0)

    reduce_pool_for_sale(position, 3.0)

    assert position.total_shares == 0.0
    assert position.total_cost == 0.0


def test_reduce_pool_for_sale_absorbs_floating_point_drift():
    position = _position(0.1 + 0.2, 30.0)

    reduce_pool_for_sale(position, 0.3)

    assert position.total_shares == 0.0
    assert position.total_cost == 0.0


def test_unrealized_gain_loss_is_positive_for_a_gain():
    position = _position(10.0, 100.0)

    assert unrealized_gain_loss(position, 15.0) == pytest.approx(50.0)


def test_unrealized_gain_loss_is_negative_for_a_loss():
    position = _position(10.0, 100.0)

    assert unrealized_gain_loss(position, 5.0) == pytest.approx(-50.0)


def test_unrealized_gain_loss_is_zero_without_shares():
    position = _position(0.0, 0.0)

    assert unrealized_gain_loss(position, 15.0) == 0.0


def test_unrealized_gain_loss_rejects_a_negative_price():
    position = _position(10.0, 100.0)

    with pytest.raises(ValueError, match="current_price must be non-negative"):
        unrealized_gain_loss(position, -1.0)


def test_validate_initial_position_accepts_a_consistent_position():
    validate_initial_position("VEQT.TO", 10.0, 100.0)
    validate_initial_position("VEQT.TO", 0.0, 0.0)


def test_validate_initial_position_rejects_negative_shares():
    with pytest.raises(ValueError, match="shares for 'VEQT.TO' must be non-negative"):
        validate_initial_position("VEQT.TO", -1.0, 100.0)


def test_validate_initial_position_rejects_negative_cost():
    with pytest.raises(ValueError, match="cost for 'VEQT.TO' must be non-negative"):
        validate_initial_position("VEQT.TO", 10.0, -1.0)


def test_validate_initial_position_rejects_shares_without_a_cost_base():
    with pytest.raises(ValueError, match="must be positive when shares > 0"):
        validate_initial_position("VEQT.TO", 10.0, 0.0)


def test_ensure_sellable_accepts_a_sale_within_the_position():
    position = _position(10.0, 100.0)

    ensure_sellable(position, "VEQT.TO", 4.0)


def test_ensure_sellable_rejects_an_empty_position():
    position = _position(0.0, 0.0)

    with pytest.raises(ValueError, match="no shares held"):
        ensure_sellable(position, "VEQT.TO", 1.0)


def test_ensure_sellable_accepts_a_custom_empty_position_detail():
    position = _position(0.0, 0.0)

    with pytest.raises(ValueError, match="no shares or zero cost basis"):
        ensure_sellable(
            position,
            "VEQT.TO",
            1.0,
            no_position_detail="no shares or zero cost basis",
        )


def test_ensure_sellable_rejects_an_oversell():
    position = _position(5.0, 50.0)

    with pytest.raises(ValueError, match="only 5.0 held"):
        ensure_sellable(position, "VEQT.TO", 9.0)


# ---------------------------------------------------------------------------
# analysis.harmonized — the comparison-pipeline contract
# ---------------------------------------------------------------------------


def _characteristics() -> dict[str, AssetTaxCharacteristics]:
    return {
        "VEQT.TO": AssetTaxCharacteristics(
            ticker="VEQT.TO",
            dividend_yield=0.03,
            is_us_domiciled=False,
            mer=0.0025,
        ),
        "VOO": AssetTaxCharacteristics(
            ticker="VOO",
            dividend_yield=0.013,
            is_us_domiciled=True,
            income_frac_eligible_dividends=0.0,
            income_frac_foreign_income=1.0,
            mer=0.0003,
        ),
    }


def test_harmonized_defaults_match_the_documented_contract():
    assert DEFAULT_RISK_FREE_RATE == 0.02
    assert DEFAULT_SHRINKAGE_FLOOR == 0.3


def test_apply_account_drag_matches_the_asset_location_engine():
    profile = TaxProfile(marginal_tax_rate=0.45, capital_gains_inclusion_rate=0.5)
    chars = _characteristics()
    account = AccountType.NON_REG.value
    mu = pd.Series({"VEQT.TO": 0.08, "VOO": 0.09, "UNMAPPED": 0.07})

    engine = AssetLocationEngine(profile)
    expected = {}
    for ticker, ret in mu.items():
        char = chars.get(ticker)
        expected[ticker] = (
            engine.compute_tax_adjusted_return(float(ret), char, account)
            if char is not None
            else float(ret)
        )

    result = apply_account_drag(
        mu,
        tax_profile=profile,
        asset_characteristics=chars,
        account=account,
    )

    for ticker in mu.index:
        assert result[ticker] == pytest.approx(expected[ticker])


def test_apply_account_drag_without_a_tax_profile_is_a_no_op():
    mu = pd.Series({"VEQT.TO": 0.08})

    result = apply_account_drag(
        mu,
        tax_profile=None,
        asset_characteristics=_characteristics(),
        account=AccountType.NON_REG.value,
    )

    pd.testing.assert_series_equal(result, mu)


def test_apply_account_drag_leaves_assets_without_characteristics_untouched():
    profile = TaxProfile(marginal_tax_rate=0.45)
    mu = pd.Series({"UNMAPPED": 0.07})

    result = apply_account_drag(
        mu,
        tax_profile=profile,
        asset_characteristics=_characteristics(),
        account=AccountType.NON_REG.value,
    )

    assert result["UNMAPPED"] == pytest.approx(0.07)


def test_apply_account_drag_does_not_mutate_the_input():
    profile = TaxProfile(marginal_tax_rate=0.45)
    mu = pd.Series({"VEQT.TO": 0.08})

    apply_account_drag(
        mu,
        tax_profile=profile,
        asset_characteristics=_characteristics(),
        account=AccountType.NON_REG.value,
    )

    assert mu["VEQT.TO"] == pytest.approx(0.08)


def test_apply_account_drag_accounts_differ_in_tax_treatment():
    profile = TaxProfile(marginal_tax_rate=0.45)
    chars = _characteristics()
    mu = pd.Series({"VOO": 0.09})

    dragged = {
        account: apply_account_drag(
            mu,
            tax_profile=profile,
            asset_characteristics=chars,
            account=account.value,
        )["VOO"]
        for account in (AccountType.TFSA, AccountType.RRSP, AccountType.NON_REG)
    }

    # Every account drags the return below the pre-tax figure.
    for value in dragged.values():
        assert value < 0.09
        assert math.isfinite(float(value))
    # The registered accounts shelter capital gains; the non-registered
    # account pays the marginal rate on its capital-gains fraction.
    assert dragged[AccountType.TFSA] > dragged[AccountType.NON_REG]
    assert dragged[AccountType.RRSP] > dragged[AccountType.NON_REG]


def test_apply_account_drag_applies_us_withholding_in_a_tfsa():
    """A TFSA loses the 15 % US withholding tax on a US-domiciled ETF."""
    profile = TaxProfile(marginal_tax_rate=0.45)
    us_asset = AssetTaxCharacteristics(
        ticker="VOO",
        dividend_yield=0.02,
        is_us_domiciled=True,
        income_frac_eligible_dividends=0.0,
        income_frac_foreign_income=1.0,
        mer=0.0003,
    )
    mu = pd.Series({"VOO": 0.08})

    tfsa = apply_account_drag(
        mu,
        tax_profile=profile,
        asset_characteristics={"VOO": us_asset},
        account=AccountType.TFSA.value,
    )
    rrsp = apply_account_drag(
        mu,
        tax_profile=profile,
        asset_characteristics={"VOO": us_asset},
        account=AccountType.RRSP.value,
    )

    # R_net = R - MER - drag.  The TFSA pays 15 % of the 2 % dividend
    # yield as unrecoverable withholding tax; the RRSP is treaty-protected
    # and so carries only the MER.
    assert tfsa["VOO"] == pytest.approx(0.08 - 0.0003 - 0.15 * 0.02)
    assert rrsp["VOO"] == pytest.approx(0.08 - 0.0003)
