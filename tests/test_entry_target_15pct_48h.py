import numpy as np
import pandas as pd

from scripts.validation.entry_target_15pct_48h import label_candidates


def _bars(index):
    open_ = np.full(len(index), 100.0)
    high = np.full(len(index), 100.5)
    low = np.full(len(index), 99.0)
    close = np.full(len(index), 100.0)
    return open_, high, low, close


def test_target_close_and_high_contact_are_distinguished():
    index = pd.date_range("2022-01-01", periods=8, freq="5min")
    open_, high, low, close = _bars(index)
    high[1] = 102.0
    close[1] = 100.9
    close[2] = 101.2
    close[3] = 101.5
    open_[4] = 102.0

    result = label_candidates(
        index, open_, high, low, close, np.array([0]), horizon=3,
        round_trip_fees=(0.0, 0.0), slippage=0.0,
    ).iloc[0]

    assert result["path_complete"]
    assert result["high_contact"] == 1
    assert result["first_high_contact_step"] == 1
    assert result["Y_TARGET_CLOSE"] == 1
    assert result["first_close_hit_step"] == 3
    assert result["exit_pos"] == 4
    assert result["exit_price"] == 102.0
    assert np.isclose(result["net_return_0_5pct_rt"], 0.02)
    assert np.isclose(result["MAE_before_target"], -0.01)


def test_gap_and_tail_windows_are_censored_not_failed():
    index = pd.date_range("2022-01-01", periods=8, freq="5min")
    index = index.where(index < index[3], index + pd.Timedelta(minutes=5))
    open_, high, low, close = _bars(index)

    result = label_candidates(
        index, open_, high, low, close, np.array([0, 5]), horizon=3,
        round_trip_fees=(0.0, 0.0), slippage=0.0,
    )

    gap_row, tail_row = result.iloc[0], result.iloc[1]
    assert gap_row["censored_gap"]
    assert not gap_row["path_complete"]
    assert np.isnan(gap_row["Y_TARGET_CLOSE"])
    assert tail_row["censored_tail"]
    assert not tail_row["path_complete"]
    assert np.isnan(tail_row["Y_TARGET_CLOSE"])
