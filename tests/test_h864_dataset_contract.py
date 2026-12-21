import sys
import types

try:
    import pandas_ta  # noqa: F401
except ModuleNotFoundError:
    sys.modules["pandas_ta"] = types.ModuleType("pandas_ta")

import numpy as np
import pandas as pd

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.offline.h864_plan_contract import (
    H864_BARS,
    H864_FEES_R_MAX,
    H864_SL_MAX,
    H864_SL_MIN,
    H864_TP_R,
    h864_geometry,
    read_authorized_parquet,
)
from adan_trading_bot.offline.labeler_mfe_mae import compute_plan_outcomes
from adan_trading_bot.policy.geometry_engine import PlanCandidate


def _frame(rows=1400):
    return pd.DataFrame(
        {
            "open": np.full(rows, 100.0),
            "high": np.full(rows, 100.2),
            "low": np.full(rows, 99.8),
            "close": np.full(rows, 100.0),
            "volume": np.ones(rows),
        },
        index=pd.date_range("2020-01-01", periods=rows, freq="5min"),
    )


def test_arrow_filter_excludes_test_before_pandas_read(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        {"close": [10.0, 20.0, 30.0]},
        index=pd.to_datetime(["2023-12-31 23:55", "2024-01-01 00:00", "2024-01-01 00:05"]),
    )
    path = tmp_path / "synthetic.parquet"
    frame.to_parquet(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("unfiltered pandas parquet read is forbidden")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    val = read_authorized_parquet(path, "val")
    assert val.index.tolist() == [pd.Timestamp("2023-12-31 23:55")]
    assert val.index.max() < pd.Timestamp("2024-01-01")


def test_h864_geometry_is_clipped_and_fixed():
    assert h864_geometry(0.001) == (H864_SL_MIN, H864_TP_R, H864_BARS)
    sl, tp_r, horizon = h864_geometry(0.015)
    assert sl == 0.0225
    assert tp_r == 2.0 and horizon == 864
    assert h864_geometry(0.03) == (H864_SL_MAX, H864_TP_R, H864_BARS)
    assert H864_SL_MIN <= sl <= H864_SL_MAX
    assert H864_FEES_R_MAX == 0.30


def test_h864_mae_is_censored_at_exit_and_features_ignore_future_mutation():
    frame = _frame()
    decision = 400
    plan = PlanCandidate(
        "LONG", 0.02, 2.0, horizon=H864_BARS,
        execution_mode="CONDITIONAL_FILLED_NEXT_OPEN",
    )
    frame.iloc[decision + 1, frame.columns.get_loc("low")] = 98.0
    frame.iloc[decision + 10, frame.columns.get_loc("high")] = 150.0
    baseline_snapshot = NestedStateBuilder(frame).snapshot(decision)
    outcomes = compute_plan_outcomes(
        NestedStateBuilder(frame), [decision], [plan], fees_rt=0.001
    )[0]
    assert outcomes["Y_SL_FIRST"] == 1
    assert outcomes["TIME_TO_SL"] == 1
    assert np.isclose(outcomes["MAE_TRADE"], 0.02, atol=1e-12, rtol=0)
    assert np.isclose(outcomes["MFE_TRADE"], 0.002, atol=1e-12, rtol=0)
    assert np.isclose(outcomes["MFE_48H"], 0.5, atol=1e-12, rtol=0)

    mutated = frame.copy()
    mutated.iloc[decision + 1:, mutated.columns.get_loc("open")] *= 1.01
    mutated.iloc[decision + 1:, mutated.columns.get_loc("high")] *= 1.01
    mutated.iloc[decision + 1:, mutated.columns.get_loc("low")] *= 1.01
    mutated.iloc[decision + 1:, mutated.columns.get_loc("close")] *= 1.01
    mutated_snapshot = NestedStateBuilder(mutated).snapshot(decision)
    np.testing.assert_array_equal(baseline_snapshot.bar_5m, mutated_snapshot.bar_5m)
    np.testing.assert_array_equal(baseline_snapshot.seq_5m, mutated_snapshot.seq_5m)
