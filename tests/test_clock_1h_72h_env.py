import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ENV_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/adan_trading_bot/environment/clock_1h_72h_env.py"
)
SPEC = importlib.util.spec_from_file_location("clock_1h_72h_env_test", ENV_PATH)
ENV_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENV_MODULE)
Clock1h72hEnv = ENV_MODULE.Clock1h72hEnv


@pytest.fixture(scope="module")
def train_frame():
    index = pd.date_range("2017-09-01", "2018-01-10", freq="5min", inclusive="left")
    close = 100.0 + np.arange(len(index), dtype=np.float64) * 0.0001
    return pd.DataFrame({
        "open": close,
        "high": close + 0.2,
        "low": close - 0.2,
        "close": close,
    }, index=index)


def test_environment_requires_explicit_opt_in(train_frame, monkeypatch):
    monkeypatch.delenv("ADAN_CLOCK_1H_72H", raising=False)

    with pytest.raises(RuntimeError, match="ADAN_CLOCK_1H_72H=1"):
        Clock1h72hEnv(frame=train_frame)


def test_market_features_at_decision_are_unchanged_by_future_rows(train_frame):
    original = ENV_MODULE._market_features(train_frame)
    changed = train_frame.copy()
    future = pd.Timestamp("2018-01-03")
    changed.loc[future:, ["high", "low", "close"]] *= 2.0
    revised = ENV_MODULE._market_features(changed)
    decision_pos = train_frame.index.get_loc("2018-01-02 00:55")

    np.testing.assert_allclose(
        original[decision_pos], revised[decision_pos], rtol=0, atol=1e-7
    )


def test_h4_return_is_last_completed_return_until_next_h4_close(train_frame):
    features = ENV_MODULE._market_features(train_frame)
    first_decision_after_h4 = train_frame.index.get_loc("2018-01-02 03:55")
    next_hourly_decision = train_frame.index.get_loc("2018-01-02 04:55")

    h4_return = features[first_decision_after_h4, 8]
    assert h4_return != 0.0
    assert features[next_hourly_decision, 8] == h4_return


def test_masks_and_raw_reward_follow_state_and_realized_equity(train_frame, monkeypatch):
    monkeypatch.setenv("ADAN_CLOCK_1H_72H", "1")
    env = Clock1h72hEnv(frame=train_frame, seed=7)
    start = train_frame.index.get_loc("2018-01-02 00:55")
    try:
        _, _ = env.reset(options={"start_pos": start})
        assert env.action_masks().tolist() == [True, True, False, False]

        _, reward, terminated, truncated, info = env.step(ENV_MODULE.ENTER)
        assert not terminated and not truncated
        assert info["entry_status"] == "entered"
        assert reward == 0.0
        assert env.action_masks().tolist() == [False, False, True, False]

        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(ENV_MODULE.HOLD)
            assert not terminated and not truncated
        assert env.action_masks().tolist() == [False, False, True, True]

        before = env.equity
        _, reward, _, _, info = env.step(ENV_MODULE.EXIT)
        assert reward == env.equity - before
        assert info["reward_is_delta_equity"]
        assert env.action_masks().tolist() == [True, True, False, False]
    finally:
        env.close()


def test_reset_can_preserve_equity_only_without_an_open_position(train_frame, monkeypatch):
    monkeypatch.setenv("ADAN_CLOCK_1H_72H", "1")
    env = Clock1h72hEnv(frame=train_frame, seed=7)
    start = train_frame.index.get_loc("2018-01-02 00:55")
    try:
        env.reset(options={"start_pos": start})
        env.equity -= 0.25
        carried_equity = env.equity
        env.reset(options={"start_pos": start + 12, "preserve_equity": True})
        assert env.equity == carried_equity

        env.step(ENV_MODULE.ENTER)
        with pytest.raises(ValueError, match="position is open"):
            env.reset(options={"start_pos": start, "preserve_equity": True})
    finally:
        env.close()


def test_system_one_scores_are_aligned_and_part_of_market_observation(
    train_frame, monkeypatch, tmp_path
):
    monkeypatch.setenv("ADAN_CLOCK_1H_72H", "1")
    positions = np.flatnonzero(
        ((train_frame.index + pd.Timedelta(minutes=5)).minute == 0)
    )
    selected = positions[10:12]
    score_path = tmp_path / "scores.npz"
    expected = np.asarray([
        [0.2, 0.3, -0.01, 0.025],
        [0.4, 0.1, 0.02, 0.015],
    ], dtype=np.float32)
    np.savez(
        score_path,
        timestamps_ns=train_frame.index.as_unit("ns").asi8[selected],
        scores=expected,
        score_names=np.asarray([
            "p_tp_72h", "p_sl_72h", "ev_net_pred_72h", "mae_pred_72h",
        ]),
        manifest_json=np.asarray(json.dumps({
            "asset": "BTCUSDT", "split": "train_oof", "test_touched": False,
        })),
    )

    env = Clock1h72hEnv(
        frame=train_frame, seed=7, s1_scores_path=score_path,
    )
    try:
        observation, _ = env.reset(options={"start_pos": int(selected[0])})
        assert observation["market"].shape == (13,)
        np.testing.assert_array_equal(observation["market"][-4:], expected[0])
        with pytest.raises(ValueError, match="no causal System One score"):
            env.reset(options={"start_pos": int(selected[1] + 12)})
    finally:
        env.close()


def test_fee_sensitivity_and_exposure_are_reported_for_closed_trade(
    train_frame, monkeypatch
):
    monkeypatch.setenv("ADAN_CLOCK_1H_72H", "1")
    start = train_frame.index.get_loc("2018-01-02 00:55")
    prepared = train_frame.copy()
    entry_pos = start + 1
    prepared.iloc[
        entry_pos, prepared.columns.get_loc("high")
    ] = prepared.iloc[entry_pos]["open"] * 1.1

    returns = []
    for fee in (0.005, 0.002):
        env = Clock1h72hEnv(
            frame=prepared, seed=7, fee_rt=fee,
        )
        try:
            env.reset(options={"start_pos": start})
            _, reward, terminated, truncated, info = env.step(ENV_MODULE.ENTER)
            assert not terminated and not truncated
            assert info["exit_reason"] == "TARGET"
            assert info["exposure_bars"] == 1
            assert info["reward_is_delta_equity"]
            returns.append(info["trade_net_return"])
        finally:
            env.close()
    assert returns[0] < returns[1]
