import numpy as np
import pandas as pd

from scripts.validation.check_72h_asym_baseline import (
    HORIZON_BARS,
    map_closed_hourly_atr,
    simulate_year,
    sl_fraction,
)


def _frame():
    index = pd.date_range("2021-12-31 00:00", periods=216, freq="5min")
    frame = pd.DataFrame({
        "open": 100.0,
        "high": 100.5,
        "low": 99.5,
        "close": 100.0,
    }, index=index)
    return frame


def test_hourly_atr_is_available_only_after_fourteen_complete_hours():
    frame = _frame()
    atr = map_closed_hourly_atr(frame)
    index = frame.index

    assert np.isnan(atr[index.get_loc("2021-12-31 12:55")])
    assert np.isfinite(atr[index.get_loc("2021-12-31 13:55")])
    assert np.isfinite(atr[index.get_loc("2021-12-31 14:00")])


def test_sl_clips_at_contract_bounds_and_horizon_is_three_days():
    assert sl_fraction(0.001) == 0.017
    assert sl_fraction(0.05) == 0.025
    assert HORIZON_BARS == 864


def test_break_even_stop_activates_after_close_and_exits_next_bar():
    frame = _frame()
    entry_pos = frame.index.get_loc("2021-12-31 14:00")
    frame.iloc[entry_pos, frame.columns.get_loc("close")] = 102.0
    frame.iloc[entry_pos, frame.columns.get_loc("high")] = 102.2
    frame.iloc[entry_pos + 1, frame.columns.get_loc("open")] = 100.8
    frame.iloc[entry_pos + 1, frame.columns.get_loc("low")] = 100.5

    result = simulate_year(frame, 2021)
    trades = result["trades"]

    assert trades.iloc[0]["reason"] == "BREAK_EVEN"
    assert np.isclose(trades.iloc[0]["exit_price"], 100.6)


def test_gap_censors_open_trade_instead_of_scoring_the_next_bar():
    frame = _frame()
    missing = pd.Timestamp("2021-12-31 14:05")
    frame = frame.drop(index=missing)

    result = simulate_year(frame, 2021)

    assert result["censored_gap"] >= 1
    assert result["trades"].empty
