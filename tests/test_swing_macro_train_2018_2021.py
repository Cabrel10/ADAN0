import numpy as np
import pandas as pd

from scripts.validation.swing_macro_train_2018_2021 import (
    FEATURE_COLUMNS,
    _classifier_rows,
    _year_bounds,
    _walk_forward_folds,
    build_entry_features,
)


def _features_frame(index):
    x = np.arange(len(index), dtype=np.float64)
    return pd.DataFrame({
        "open": 100.0 + x * 0.001,
        "high": 101.0 + x * 0.001,
        "low": 99.0 + x * 0.001,
        "close": 100.0 + x * 0.001,
        "rsi_14": 50.0 + np.sin(x),
        "macdh_12_26_9": np.cos(x),
        "adx_14": 20.0 + np.sin(x / 2),
        "atr_pct": np.full(len(index), 0.01),
    }, index=index)


def test_entry_features_do_not_change_when_future_bars_change():
    index = pd.date_range("2021-01-01", periods=600, freq="5min")
    frame = _features_frame(index)
    baseline = build_entry_features(frame)

    changed = frame.copy()
    changed.loc[index[300]:, ["high", "low", "close", "rsi_14",
                              "macdh_12_26_9", "adx_14", "atr_pct"]] *= 3
    revised = build_entry_features(changed)

    np.testing.assert_allclose(
        baseline.loc[index[200], FEATURE_COLUMNS].to_numpy(dtype=float),
        revised.loc[index[200], FEATURE_COLUMNS].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_classifier_excludes_timeouts_and_labels_only_resolved_barriers():
    index = pd.date_range("2021-01-01", periods=3, freq="5min")
    trades = pd.DataFrame({
        "signal_pos": [0, 1, 2],
        "reason": ["TARGET", "STOP", "TIMEOUT"],
        "exit_time": index + pd.Timedelta(hours=1),
    })
    entry_features = pd.DataFrame(
        np.ones((3, len(FEATURE_COLUMNS))),
        index=index,
        columns=FEATURE_COLUMNS,
    )

    rows, counts = _classifier_rows(trades, entry_features, index)

    assert rows["label"].tolist() == [1, 0]
    assert counts == {
        "target": 1,
        "stop": 1,
        "timeout_excluded": 1,
        "invalid_feature_excluded": 0,
    }


def test_walk_forward_fold_purges_training_outcomes_through_embargo():
    signals = list(pd.date_range("2018-01-01", periods=40, freq="20D"))
    signals += list(pd.date_range("2019-01-01", periods=4, freq="20D"))
    rows = pd.DataFrame({
        **{feature: np.arange(len(signals), dtype=float)
           for feature in FEATURE_COLUMNS},
        "label": np.arange(len(signals)) % 2,
        "signal_time": signals,
        "exit_time": [time + pd.Timedelta(days=2) for time in signals],
    })

    folds = _walk_forward_folds(rows)
    fold_2019 = next(fold for fold in folds if fold["test_year"] == 2019)

    assert fold_2019["status"] == "evaluated"
    assert fold_2019["latest_train_exit"] <= (
        pd.Timestamp("2019-01-01") - pd.Timedelta(days=10)
    ).isoformat()
    assert fold_2019["earliest_test_signal"] == "2019-01-01T00:00:00"


def test_year_bounds_respect_timestamp_units():
    index = pd.date_range("2017-09-01", "2022-01-01", freq="5min", inclusive="left")

    start, end, _ = _year_bounds(index, 2018)

    assert index[start] == pd.Timestamp("2018-01-01")
    assert index[end - 1] == pd.Timestamp("2018-12-31 23:55")
