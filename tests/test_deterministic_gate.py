"""Regression tests for the active Plan API, with no exchange or live account.

The proposed SQLite tracker and geometry-based API in the design guide
are not implemented here. The current gate reads an in-memory fraction.
"""
from dataclasses import replace

import pytest

from adan_trading_bot.policy.deterministic_gate import DeterministicGate, OCOParams, Plan


@pytest.fixture
def plan():
    return Plan("fixture", 0.02, 1.5, 144, 0.15, 50000, 49000, 51500)


@pytest.fixture
def gate():
    return DeterministicGate()


def reject(result, prefix):
    execute, order, reason = result
    assert not execute and order is None
    assert reason.startswith(prefix), reason


@pytest.mark.parametrize("count", [0, 1, 3])
def test_hold_is_after_last_plan(gate, plan, count):
    reject(gate.validate_decision(count, [plan] * count, {}, 100), "HOLD")


@pytest.mark.parametrize("index", [-2, -1, 2, 5])
def test_invalid_index_never_trades(gate, plan, index):
    reject(gate.validate_decision(index, [plan], {}, 100), "ACTION_INVALID")


@pytest.mark.parametrize("ev", [-0.2, 0, 0.04999])
def test_net_expectation_below_floor(gate, plan, ev):
    reject(gate.validate_decision(0, [replace(plan, net_r_expected=ev)], {}, 100), "EV_TOO_LOW")


@pytest.mark.parametrize("balance", [-1, 0, 19.99])
def test_insufficient_balance(gate, plan, balance):
    reject(gate.validate_decision(0, [plan], {}, balance), "CAPITAL_TOO_LOW")


@pytest.mark.parametrize("dd", [0.02, 0.03])
def test_daily_limit_inclusive(gate, plan, dd):
    gate._daily_drawdown = dd
    reject(gate.validate_decision(0, [plan], {}, 100), "MAX_DD_REACHED")


def test_drawdown_below_limit_is_not_a_veto(gate, plan):
    gate._daily_drawdown = 0.01999
    assert gate.validate_decision(0, [plan], {}, 100)[0]


def test_sl_above_support_is_rejected(gate, plan):
    reject(gate.validate_decision(0, [plan], {}, 100, 48999, 52000), "SL_NOT_STRUCTURAL")


@pytest.mark.parametrize("resistance", [51499, 51500])
def test_tp_must_be_below_resistance(gate, plan, resistance):
    reject(gate.validate_decision(0, [plan], {}, 100, 49000, resistance), "TP_NOT_STRUCTURAL")


@pytest.mark.parametrize("balance,expected", [(20, 10), (20.5, 10.25), (1000, 500)])
def test_selected_plan_and_sizing(gate, plan, balance, expected):
    chosen = replace(plan, plan_id="second", net_r_expected=0.05)
    execute, order, reason = gate.validate_decision(1, [plan, chosen], {}, balance, 49000, 52000)
    assert execute and reason.startswith("APPROVED")
    assert order == OCOParams(50000, 49000, 51500, expected, 144, "second")


def test_no_pivots_use_existing_optional_contract(gate, plan):
    assert gate.validate_decision(0, [plan], {}, 100)[0]


def test_limits_are_per_instance(plan):
    strict = DeterministicGate(min_ev_r=0.2)
    reject(strict.validate_decision(0, [plan], {}, 100), "EV_TOO_LOW")
    assert DeterministicGate().validate_decision(0, [plan], {}, 100)[0]
