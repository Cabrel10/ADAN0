import numpy as np
import pandas as pd

from scripts.validation.swing_macro_probe import (
    Geometry,
    map_available,
    simulate_trades,
    summarize_trades,
)


def _market(index):
    open_ = np.full(len(index), 100.0)
    high = np.full(len(index), 100.5)
    low = np.full(len(index), 99.5)
    return open_, high, low


def test_macro_values_are_not_available_before_candle_close():
    available = pd.Series(
        [10.0, 20.0],
        index=pd.DatetimeIndex(["2022-01-01 04:00", "2022-01-01 08:00"]),
    )
    decisions = pd.DatetimeIndex([
        "2022-01-01 03:55", "2022-01-01 04:00",
        "2022-01-01 07:55", "2022-01-01 08:00",
    ])

    mapped = map_available(available, decisions)

    assert np.isnan(mapped[0])
    assert mapped[1] == 10.0
    assert mapped[2] == 10.0
    assert mapped[3] == 20.0


def test_ambiguous_stop_and_target_bar_is_stop_first():
    index = pd.date_range("2022-01-01", periods=10, freq="5min")
    open_, high, low = _market(index)
    high[2], low[2] = 102.0, 96.0
    geometry = Geometry("G1_TEST", horizon=3, stop_pct=0.025, target_pct=0.015)

    result = simulate_trades(
        index, open_, high, low, np.array([0]), len(index), geometry
    )

    trade = result["trades"].iloc[0]
    assert trade["reason"] == "STOP"
    assert np.isclose(trade["exit_price"], 97.5)


def test_gap_censors_open_trade_and_does_not_score_later_price():
    index = pd.date_range("2022-01-01", periods=10, freq="5min")
    index = index.where(index < index[3], index + pd.Timedelta(minutes=5))
    open_, high, low = _market(index)
    geometry = Geometry("G1_TEST", horizon=5, stop_pct=0.025, target_pct=0.015)

    result = simulate_trades(
        index, open_, high, low, np.array([0]), len(index), geometry
    )

    assert result["trades"].empty
    assert result["censored_gap"] == 1


def test_trailing_stop_uses_only_post_entry_completed_hour_closes():
    index = pd.date_range("2022-01-01", periods=12, freq="5min")
    open_, high, low = _market(index)
    low[2] = 100.0
    low[3] = 99.8
    geometry = Geometry(
        "G3_TEST", horizon=6, stop_pct=0.03,
        trail_pct=0.03, trail_activate_pct=0.03,
    )
    event_map = np.full(len(index), -1, dtype=np.int64)
    event_map[2:] = 0

    result = simulate_trades(
        index, open_, high, low, np.array([0]), len(index), geometry,
        h1_available_ns=np.array([index[2].value]),
        h1_close_values=np.array([103.0]),
        h1_event_by_bar=event_map,
    )

    trade = result["trades"].iloc[0]
    assert trade["reason"] == "TRAIL_STOP"
    assert np.isclose(trade["exit_price"], 103.0 * 0.97)


def test_year_end_timeout_is_censored():
    index = pd.date_range("2022-12-31 23:00", periods=8, freq="5min")
    open_, high, low = _market(index)
    geometry = Geometry("G2_TEST", horizon=6, stop_pct=0.03, target_pct=0.06)

    result = simulate_trades(
        index, open_, high, low, np.array([0]), year_end_pos=5,
        geometry=geometry,
    )

    assert result["trades"].empty
    assert result["censored_year_end"] == 1
    summary = summarize_trades(result, year_seconds=365 * 86400)
    assert summary["trades_executed"] == 0
    assert summary["return_index_100_0_5pct"] == 100.0
