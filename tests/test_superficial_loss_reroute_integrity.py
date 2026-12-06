"""Cash-conservation and identity fixtures for superficial-loss rerouting.

All data is synthetic (labelled below); no network, no randomness.  Each test
reproduces one failure mode from the independent review of PRs #149/#150/#152.
The guardrail is conservative transaction planning, not CRA adjudication.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

import pytest

from pysharpe.exceptions import DataValidationError
from pysharpe.guardrails.tax_compliance import (
    SuperficialLossGuardrail,
    TransactionRecord,
)

D = date(2026, 3, 2)
RANKING = {"VFV.TO": 0.9, "XEQT.TO": 0.8, "VCN.TO": 0.7, "ZAG.TO": 0.6}


def _sell_loss(ticker: str = "VFV.TO", when: date = D, account: str = "NON_REG"):
    return TransactionRecord(
        ticker, when, account, "SELL", 10, 90.0, -900.0, 0.0, -100.0
    )


def _buy(ticker: str, amount: float, account: str = "TFSA", when: date = D):
    return TransactionRecord(ticker, when, account, "BUY", 0.0, 0.0, amount)


def _cash_by_wrapper(trades):
    out: dict[tuple[str, date], float] = defaultdict(float)
    for t in trades:
        if t.is_buy:
            out[(t.account_type, t.date)] += t.total_amount
    return dict(out)


def _guardrail() -> SuperficialLossGuardrail:
    return SuperficialLossGuardrail()


def test_two_loss_sales_one_purchase_reroutes_cash_once():
    g = _guardrail()
    g.record_transactions([_sell_loss(when=date(2026, 2, 20))])
    slate = [_sell_loss(when=D), _buy("VFV.TO", 1000.0)]
    validated, violations = g.validate_trade_slate(slate, RANKING)
    assert len(violations) == 2  # both sales are in conflict
    assert _cash_by_wrapper(validated) == {("TFSA", D): 1000.0}


def test_distinct_purchases_same_ticker_date_account_are_all_blocked():
    g = _guardrail()
    slate = [_sell_loss(), _buy("VFV.TO", 400.0), _buy("VFV.TO", 600.0)]
    validated, violations = g.validate_trade_slate(slate, RANKING)
    assert len(violations) == 2
    assert not [t for t in validated if t.ticker == "VFV.TO" and t.is_buy]
    assert _cash_by_wrapper(validated) == {("TFSA", D): 1000.0}


def test_same_object_listed_twice_blocks_both_positions():
    g = _guardrail()
    buy = _buy("VFV.TO", 500.0)
    validated, _ = g.validate_trade_slate([_sell_loss(), buy, buy], RANKING)
    assert not [t for t in validated if t.ticker == "VFV.TO" and t.is_buy]
    assert _cash_by_wrapper(validated) == {("TFSA", D): 1000.0}


def test_reroute_never_moves_cash_between_wrappers_or_dates():
    g = _guardrail()
    d2 = date(2026, 3, 3)
    slate = [
        _sell_loss(),
        _buy("VFV.TO", 300.0, "TFSA", D),
        _buy("VFV.TO", 200.0, "RRSP", D),
        _buy("VFV.TO", 100.0, "TFSA", d2),
        _buy("XEQT.TO", 50.0, "TFSA", D),  # pre-existing replacement order
    ]
    validated, _ = g.validate_trade_slate(slate, RANKING)
    assert _cash_by_wrapper(validated) == {
        ("TFSA", D): 350.0,
        ("RRSP", D): 200.0,
        ("TFSA", d2): 100.0,
    }


def test_existing_replacement_order_is_not_left_with_stale_share_math():
    g = _guardrail()
    existing = TransactionRecord("XEQT.TO", D, "TFSA", "BUY", 5.0, 30.0, 150.0)
    validated, _ = g.validate_trade_slate(
        [_sell_loss(), _buy("VFV.TO", 350.0), existing], RANKING
    )
    merged = [t for t in validated if t.ticker == "XEQT.TO"]
    assert len(merged) == 1
    assert merged[0].total_amount == pytest.approx(500.0)
    # shares/price from the original $150 order must not survive on $500
    assert merged[0].shares * merged[0].price_per_share in (0.0, 500.0)


def test_replacement_does_not_land_on_a_second_conflicted_security():
    g = _guardrail()
    # XEQT also sold at a loss in the window, so it must not receive the cash.
    slate = [_sell_loss("VFV.TO"), _sell_loss("XEQT.TO"), _buy("VFV.TO", 500.0)]
    validated, _ = g.validate_trade_slate(slate, RANKING)
    receivers = {t.ticker for t in validated if t.is_buy}
    assert receivers == {"VCN.TO"}


def test_unroutable_cash_is_reported_not_silently_dropped():
    g = _guardrail()
    validated, _ = g.validate_trade_slate(
        [_sell_loss(), _buy("VFV.TO", 500.0)], {"VFV.TO": 0.9}
    )
    assert not [t for t in validated if t.is_buy]
    assert g.last_unrouted_cash == [("TFSA", D, "VFV.TO", 500.0)]


def test_repeated_validation_is_idempotent_and_leaves_inputs_untouched():
    g = _guardrail()
    history = [_sell_loss(when=date(2026, 2, 20))]
    g.record_transactions(history)
    slate = [_buy("VFV.TO", 700.0), _buy("ZAG.TO", 100.0)]
    snapshot = list(slate)
    first, _ = g.validate_trade_slate(slate, RANKING)
    second, _ = g.validate_trade_slate(slate, RANKING)
    assert first == second
    assert slate == snapshot
    assert g.history == history
    assert sum(t.total_amount for t in first) == pytest.approx(800.0)


def test_unknown_account_label_on_sale_is_rejected_not_skipped():
    g = _guardrail()
    slate = [_sell_loss(account="Taxable Brokerage"), _buy("VFV.TO", 500.0)]
    with pytest.raises(DataValidationError, match="Taxable Brokerage"):
        g.validate_trade_slate(slate, RANKING)


def test_unknown_account_label_in_history_is_rejected_on_record():
    g = _guardrail()
    with pytest.raises(DataValidationError, match="MYSTERY"):
        g.record_transaction(_sell_loss(account="MYSTERY"))
