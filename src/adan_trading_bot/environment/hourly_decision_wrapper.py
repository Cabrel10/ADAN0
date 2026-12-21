"""Hourly decision wrapper for the real 5m multi-asset trading environment."""

from __future__ import annotations

import numpy as np
import gymnasium as gym


WAIT = 0
ENTER = 1
HOLD = 2
EXIT = 3


class HourlyDecisionWrapper(gym.Wrapper):
    """Apply one PPO decision per 12 five-minute bars.

    The wrapper repeats HOLD while a position is open and WAIT while flat.
    The base environment remains responsible for fills, barriers, sizing,
    portfolio accounting and the pure realized-equity reward.
    """

    def __init__(self, env: gym.Env, decision_interval: int = 12):
        super().__init__(env)
        if decision_interval <= 0:
            raise ValueError("decision_interval must be positive")
        self.decision_interval = int(decision_interval)
        self.last_decisions = 0
        self.last_inner_rewards = []

    @property
    def spec(self):
        return None

    def reset(self, **kwargs):
        self.last_decisions = 0
        self.last_inner_rewards = []
        observation, _ = self.env.reset(**kwargs)
        return observation, {}

    def action_masks(self) -> np.ndarray:
        if hasattr(self.env, "action_masks"):
            return np.asarray(self.env.action_masks(), dtype=np.int8).reshape(-1)
        mask = np.ones(int(np.asarray(self.action_space.nvec).sum()), dtype=np.int8)
        return mask

    def _base_has_position(self) -> bool:
        pm = getattr(self.env, "portfolio_manager", None)
        if pm is None:
            return False
        positions = getattr(pm, "positions", {}) or {}
        return any(bool(getattr(p, "is_open", False)) for p in positions.values())

    def step(self, action):
        action_array = np.asarray(action).reshape(-1)
        first_action = int(action_array[0]) if action_array.size else int(action)

        rewards = []
        inner_actions = []
        infos = {}
        observation = None
        terminated = False
        truncated = False

        for bar in range(self.decision_interval):
            if bar == 0:
                inner_action = first_action
            else:
                inner_action = HOLD if self._base_has_position() else WAIT

            observation, reward, terminated, truncated, info = self.env.step(
                np.asarray([inner_action], dtype=np.int64)
            )
            inner_actions.append(int(inner_action))
            rewards.append(float(reward))
            infos = {}
            if terminated or truncated:
                break

        reward_sum = float(sum(rewards))
        self.last_decisions += 1
        self.last_inner_rewards = rewards
        infos["hourly_decision"] = True
        infos["inner_5m_bars"] = len(rewards)
        infos["decision_action"] = first_action
        infos["inner_action_sequence"] = inner_actions
        infos["reward_is_sum_inner_pure_rewards"] = True
        infos["reward_sum_inner"] = reward_sum

        return observation, reward_sum, terminated, truncated, infos
