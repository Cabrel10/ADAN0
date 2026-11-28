import numpy as np
import pytest
import torch
import gymnasium as gym
import sys
import types

try:
    import pandas_ta  # noqa: F401
except ModuleNotFoundError:
    sys.modules["pandas_ta"] = types.ModuleType("pandas_ta")

from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor
from adan_trading_bot.environment.hourly_decision_wrapper import HourlyDecisionWrapper


class _FakePortfolioManager:
    def __init__(self):
        self.positions = {"BTCUSDT": type("Position", (), {"is_open": False})()}


class _FakeEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.MultiDiscrete([4])
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
        )
        self.portfolio_manager = _FakePortfolioManager()
        self.equity = 100.0
        self.calls = []

    def reset(self, **kwargs):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        action = int(np.asarray(action).reshape(-1)[0])
        self.calls.append(action)
        reward = 0.25
        if action == 1:
            self.portfolio_manager.positions["BTCUSDT"].is_open = True
        elif action == 3:
            self.portfolio_manager.positions["BTCUSDT"].is_open = False
        return np.array([float(len(self.calls))], dtype=np.float32), reward, False, False, {}

    def action_masks(self):
        if self._fake_has_position():
            return np.array([False, False, True, True], dtype=np.int8)
        return np.array([True, True, False, False], dtype=np.int8)

    def _fake_has_position(self):
        return self.portfolio_manager.positions["BTCUSDT"].is_open


def test_hourly_wrapper_uses_one_policy_action_then_hold_wait():
    env = HourlyDecisionWrapper(_FakeEnv())
    env.reset()

    obs, reward, terminated, truncated, info = env.step(np.array([1]))

    assert env.unwrapped.calls == [1] + [2] * 11
    assert reward == pytest.approx(12 * 0.25)
    assert info["inner_5m_bars"] == 12
    assert info["reward_is_sum_inner_pure_rewards"]
    assert not terminated and not truncated


def test_hourly_wrapper_wait_when_flat():
    base = _FakeEnv()
    env = HourlyDecisionWrapper(base)
    env.reset()

    _, _, _, _, info = env.step(np.array([0]))

    assert base.calls == [0] * 12
    assert info["inner_action_sequence"] == [0] * 12


def test_contextual_extractor_s1_projection_changes_features_and_gradients():
    observation_space = gym.spaces.Dict({
        "5m": gym.spaces.Box(low=-1, high=1, shape=(24, 21), dtype=np.float32),
        "1h": gym.spaces.Box(low=-1, high=1, shape=(24, 21), dtype=np.float32),
        "4h": gym.spaces.Box(low=-1, high=1, shape=(24, 21), dtype=np.float32),
        "portfolio_state": gym.spaces.Box(low=-1, high=1, shape=(32,), dtype=np.float32),
        "context_vector": gym.spaces.Box(low=-1, high=1, shape=(17,), dtype=np.float32),
        "s1_plan_scores": gym.spaces.Box(low=-10, high=10, shape=(6,), dtype=np.float32),
    })
    extractor = ContextualTemporalFusionExtractor(
        observation_space,
        features_dim=256,
        use_temporal_lstm=True,
        lstm_hidden=128,
        s1_dim=6,
    )
    obs1 = {
        "5m": torch.ones((2, 24, 21)),
        "1h": torch.ones((2, 24, 21)),
        "4h": torch.ones((2, 24, 21)),
        "portfolio_state": torch.zeros((2, 32)),
        "context_vector": torch.zeros((2, 17)),
        "s1_plan_scores": torch.zeros((2, 6)),
    }
    obs2 = {key: value.clone() for key, value in obs1.items()}
    obs2["s1_plan_scores"] = torch.tensor([[1.0, -1.0, 0.5, 0.25, -0.5, 0.75],
                                           [-0.5, 1.0, -0.25, 0.75, 0.5, -1.0]])

    z1 = extractor(obs1)
    z2 = extractor(obs2)
    max_delta = float((z2 - z1).abs().max().detach())
    assert max_delta > 0.0

    loss = z2.square().sum()
    loss.backward()
    s1_grad = extractor.s1_proj[0].weight.grad
    assert s1_grad is not None
    assert float(s1_grad.abs().max()) > 0.0
