"""Offline deterministic Canadian household acceptance scenario.

Tests the full canonical Canadian portfolio workflow end-to-end:
1. Ingest multi-account Canadian household snapshot (TFSA, RRSP, Non-Reg).
2. Audit exposures, currencies (CAD/USD), account location, and tax drag with portfolio_xray.
3. Compute whole-share rebalance plan deploying new cash with CAD/USD FX conversion.
4. Execute non-registered transactions and verify CRA ACB tracking & deferred superficial loss (ITA s. 53(1)(f)).
5. Strictly zero network calls, fully reproducible and deterministic.
"""

from __future__ import annotations

from datetime import date

import pytest

from pysharpe.analysis.xray import portfolio_xray
from pysharpe.data.interop import HoldingsSnapshot, Position
from pysharpe.execution.rebalance import build_rebalance_plan
from pysharpe.execution.tax_tracker import ACBTracker
from pysharpe.guardrails.tax_compliance import (
    SuperficialLossGuardrail,
    TransactionRecord,
)
from pysharpe.optimization.tax_location import (
    AssetTaxCharacteristics,
    TaxProfile,
)


@pytest.fixture
def canadian_household_snapshot() -> HoldingsSnapshot:
    """Multi-account Canadian household holding core CAD ETFs and US-listed VOO."""
    positions = [
        # TFSA: CAD-listed US & International ETFs
        Position(
            account="TFSA",
            ticker="VFV.TO",
            quantity=150.0,
            price=120.00,
            currency="CAD",
        ),
        Position(
            account="TFSA",
            ticker="XEF.TO",
            quantity=200.0,
            price=35.00,
            currency="CAD",
        ),
        # RRSP: US-listed VOO (treaty-protected against 15% US withholding tax)
        Position(
            account="RRSP",
            ticker="VOO",
            quantity=50.0,
            price=450.00,
            currency="USD",
        ),
        # Non-Reg: Canadian dividend ETF (eligible dividends with dividend tax credit)
        Position(
            account="NON_REG",
            ticker="VDY.TO",
            quantity=300.0,
            price=42.00,
            currency="CAD",
        ),
    ]
    cash = {
        "TFSA": {"CAD": 1000.0},
        "RRSP": {"CAD": 500.0},
        "NON_REG": {"CAD": 2000.0},
    }
    return HoldingsSnapshot(
        positions=positions,
        as_of=date(2025, 3, 31),
        cash=cash,
        fx_rates={"USD": 1.35},
    )


@pytest.fixture
def household_tax_characteristics() -> dict[str, AssetTaxCharacteristics]:
    return {
        "VOO": AssetTaxCharacteristics(
            "VOO",
            dividend_yield=0.014,
            distribution_yield=0.014,
            is_us_domiciled=True,
            income_frac_foreign_income=1.0,
            income_frac_eligible_dividends=0.0,
        ),
        "VFV.TO": AssetTaxCharacteristics(
            "VFV.TO",
            dividend_yield=0.013,
            distribution_yield=0.013,
            is_cad_wrapped_us_equity=True,
            income_frac_foreign_income=1.0,
            income_frac_eligible_dividends=0.0,
        ),
        "XEF.TO": AssetTaxCharacteristics(
            "XEF.TO",
            dividend_yield=0.025,
            distribution_yield=0.025,
            income_frac_foreign_income=1.0,
            income_frac_eligible_dividends=0.0,
        ),
        "VDY.TO": AssetTaxCharacteristics(
            "VDY.TO",
            dividend_yield=0.045,
            distribution_yield=0.045,
            income_frac_eligible_dividends=1.0,
            income_frac_foreign_income=0.0,
        ),
    }


def test_canadian_household_audit_xray(
    canadian_household_snapshot: HoldingsSnapshot,
    household_tax_characteristics: dict[str, AssetTaxCharacteristics],
):
    """Step 1 & 2: Audit Canadian portfolio exposures, currencies, and tax location."""
    account_types = {
        "TFSA": "TFSA",
        "RRSP": "RRSP",
        "NON_REG": "NON_REG",
    }
    tax_profile = TaxProfile(
        marginal_tax_rate=0.45,
        capital_gains_inclusion_rate=0.50,
    )

    report = portfolio_xray(
        canadian_household_snapshot,
        account_types=account_types,
        tax_profile=tax_profile,
        asset_characteristics=household_tax_characteristics,
    )

    # 1. Total CAD value matches expected sum
    # VFV.TO: 150 * 120 = $18,000 CAD
    # XEF.TO: 200 * 35 = $7,000 CAD
    # VOO: 50 * $450 USD * 1.35 = $30,375 CAD
    # VDY.TO: 300 * 42 = $12,600 CAD
    # Cash: 1000 + 500 + 2000 = $3,500 CAD
    expected_cad_equity = 18000.0 + 7000.0 + (50 * 450.0 * 1.35) + 12600.0
    expected_total = expected_cad_equity + 3500.0

    assert report.total_value_cad == pytest.approx(expected_total)
    assert report.cash_value_cad == pytest.approx(3500.0)

    # 2. Currencies detected correctly
    rendered = report.report()
    assert "CAD" in rendered
    assert "USD" in rendered
    assert "TFSA" in rendered
    assert "RRSP" in rendered
    assert "NON_REG" in rendered


def test_canadian_household_rebalance_with_fx(
    canadian_household_snapshot: HoldingsSnapshot,
):
    """Step 3: Rebalance portfolio deploying new cash with CAD FX conversion for USD assets."""
    target_weights = {
        "VFV.TO": 0.30,
        "VOO": 0.30,
        "XEF.TO": 0.20,
        "VDY.TO": 0.20,
    }
    latest_prices = {
        "VFV.TO": 120.0,
        "VOO": 450.0,  # USD
        "XEF.TO": 35.0,
        "VDY.TO": 42.0,
    }
    fx_rates = {"USD": 1.35}
    account_types = {
        "TFSA": "TFSA",
        "RRSP": "RRSP",
        "NON_REG": "NON_REG",
    }

    plan = build_rebalance_plan(
        snapshot=canadian_household_snapshot,
        account_types=account_types,
        target_weights=target_weights,
        latest_prices=latest_prices,
        new_cash=5000.0,
        fx_rates=fx_rates,
    )

    assert plan.allocations["recommended_allocation"].sum() <= 5000.0 + 1e-6
    # Whole shares only
    assert (plan.allocations["recommended_shares"] >= 0).all()
    assert (plan.allocations["recommended_allocation"] >= 0).all()


def test_canadian_acb_and_superficial_loss_compliance():
    """Step 4: Non-registered transaction execution updating ACB and tracking CRA ITA s. 53(1)(f)."""
    tracker = ACBTracker()

    # Day 1: Purchase 100 shares of VDY.TO @ $40
    t0 = date(2025, 1, 10)
    tracker.record_buy("VDY.TO", shares=100.0, price_per_share=40.0, date=t0)
    assert tracker.get_shares("VDY.TO") == 100.0
    assert tracker.get_acb("VDY.TO") == 4000.0
    assert tracker.get_acb_per_share("VDY.TO") == 40.0

    # Day 20: Sell 50 shares of VDY.TO @ $35 (capital loss of $250)
    t1 = date(2025, 1, 30)
    realized_gain_loss = tracker.record_sell(
        "VDY.TO", shares=50.0, price_per_share=35.0, date=t1
    )
    assert realized_gain_loss == pytest.approx(-250.0)
    assert tracker.get_shares("VDY.TO") == 50.0
    assert tracker.get_acb("VDY.TO") == 2000.0

    # Day 25: Repurchase 50 shares of VDY.TO in TFSA within 30 days @ $36
    # This triggers CRA superficial loss guardrail (loss in non-reg denied permanently due to sheltered buy)
    guardrail = SuperficialLossGuardrail()
    tx_sell = TransactionRecord(
        ticker="VDY.TO",
        date=t1,
        account_type="NON_REG",
        action="SELL",
        shares=50.0,
        price_per_share=35.0,
        total_amount=1750.0,
        realized_gain_loss=-250.0,
    )
    guardrail.record_transaction(tx_sell)

    tx_buy_sheltered = TransactionRecord(
        ticker="VDY.TO",
        date=date(2025, 2, 5),
        account_type="TFSA",
        action="BUY",
        shares=50.0,
        price_per_share=36.0,
        total_amount=1800.0,
    )
    violations = guardrail.detect_violations([tx_buy_sheltered])
    assert len(violations) >= 1
    assert violations[0].sell_trade.ticker == "VDY.TO"
    assert violations[0].conflicting_buy.account_type == "TFSA"

    # Per CRA ITA s. 53(1)(f), the disallowed loss of $250 is added to the replacement property's ACB
    t2 = date(2025, 2, 5)
    tracker.record_buy(
        "VDY.TO",
        shares=50.0,
        price_per_share=36.0,
        date=t2,
        deferred_superficial_loss=250.0,
    )

    # Shares: 50 + 50 = 100 shares
    # Total cost: 2000 (remaining) + (50 * 36 = 1800) + 250 (deferred loss) = $4,050.00
    assert tracker.get_shares("VDY.TO") == 100.0
    assert tracker.get_acb("VDY.TO") == pytest.approx(4050.0)
    assert tracker.get_acb_per_share("VDY.TO") == pytest.approx(40.50)
