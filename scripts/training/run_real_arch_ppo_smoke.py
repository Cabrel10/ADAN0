#!/usr/bin/env python3
"""Smoke test for the complete real ADAN PPO architecture.

This opt-in runner uses MultiAssetChunkedEnv, an hourly 12x5m wrapper,
MaskablePPO, and ContextualTemporalFusionExtractor with CNN + LSTM + FiLM
and S1-plan projection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

try:
    import pandas_ta  # noqa: F401
except ModuleNotFoundError:
    sys.modules["pandas_ta"] = types.ModuleType("pandas_ta")

REPO = Path(__file__).resolve().parents[2]
WORKTREE = Path("/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core")
sys.path.insert(0, str(WORKTREE / "src"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def build_base_env(s1_path: Path):
    os.environ["ADAN_REWARD_PURE"] = "1"
    os.environ["ADAN_PLAN_HORIZON_72H"] = "1"
    os.environ["ADAN_TRAINING_SILENT"] = "1"

    from adan_trading_bot.common.config_loader import ConfigLoader
    from adan_trading_bot.data_processing.data_loader import ChunkedDataLoader
    from adan_trading_bot.environment.multi_asset_chunked_env import (
        MultiAssetChunkedEnv,
    )

    cfg = ConfigLoader.load_config(str(WORKTREE / "config" / "config.yaml"))
    cfg.setdefault("environment", {})["rich_display_interval"] = 999999
    cfg["environment"]["action_space"] = "discrete4"
    wc = dict(cfg.get("workers", {}).get("w1", {}))
    wc.update({
        "worker_id": 0,
        "data_split": "train",
        "data_split_override": "train",
        "timeframes": ["5m", "1h", "4h"],
        "assets": ["BTCUSDT"],
        "quiet": True,
        "env_seed": 1729,
        "s1_scores_path": str(s1_path),
        "plan_window_thesis": True,
        "plan_horizon_72h": True,
    })
    data = ChunkedDataLoader(config=cfg, worker_config=wc, worker_id=0).load_chunk(0)
    return MultiAssetChunkedEnv(
        data=data,
        config=cfg,
        worker_config=wc,
        worker_id=0,
        live_mode=False,
    )


def s1_perturbation_test(extractor, observation_space, observations):
    import torch

    extractor.eval()
    with torch.no_grad():
        z1 = extractor(observations)
        perturbed = {k: v.clone() for k, v in observations.items()}
        perturbed["s1_plan_scores"] = (
            perturbed["s1_plan_scores"] + torch.tensor(
                [1.0, -1.0, 0.5, -0.5, 0.25, -0.25],
                dtype=perturbed["s1_plan_scores"].dtype,
            ).to(perturbed["s1_plan_scores"].device)
        )
        z2 = extractor(perturbed)
    return float((z2 - z1).abs().max().item())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--out", default="models/ppo_real_arch_1h_72h_btc_smoke")
    parser.add_argument(
        "--s1-scores",
        default="data/s1_scores/s1_train_s1729_72h.npz",
    )
    args = parser.parse_args()

    os.environ["ADAN_REWARD_PURE"] = "1"
    s1_path = (REPO / args.s1_scores).resolve()
    if not s1_path.exists():
        raise SystemExit(f"S1 table missing: {s1_path}")

    import torch
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_contrib import MaskablePPO
    from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor
    from adan_trading_bot.environment.hourly_decision_wrapper import HourlyDecisionWrapper

    base = build_base_env(s1_path)
    if getattr(base.action_space, "nvec", None) is None:
        raise SystemExit(
            f"Smoke blocked: expected MaskablePPO MultiDiscrete([4]), "
            f"got {base.action_space}"
        )
    if tuple(int(x) for x in base.action_space.nvec) != (4,):
        raise SystemExit(
            f"Smoke blocked: unexpected action space {base.action_space}"
        )
    if "s1_plan_scores" not in base.observation_space.spaces:
        raise SystemExit("Smoke blocked: s1_plan_scores absent from observation")
    s1_dim = int(base.observation_space.spaces["s1_plan_scores"].shape[0])
    if s1_dim != 6:
        raise SystemExit(
            f"Smoke blocked: S1 table has {s1_dim} dims; 72h mandate requires 6"
        )
    if s1_path.name == "s1_train_s2718.npz" or "s2718" in s1_path.name:
        out_dir = (REPO / args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        blocked = {
            "smoke_pass": False,
            "block_reason": "s2718_48h_576bar_incompatible_with_72h_864bar",
            "s1_scores_sha256": sha256(s1_path),
            "training_started": False,
            "real_500k_started": False,
        }
        (out_dir / "smoke_blocked.json").write_text(json.dumps(blocked, indent=2))
        raise SystemExit(
            "Smoke blocked: s2718 is a 48h/576-bar System One artifact "
            "and is semantically incompatible with the 72h/864-bar target"
        )
    wrapped = HourlyDecisionWrapper(base, decision_interval=12)
    check_env(wrapped, warn=True)

    monitored = Monitor(wrapped)
    vec = DummyVecEnv([lambda: monitored])
    vec = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

    policy_kwargs = {
        "features_extractor_class": ContextualTemporalFusionExtractor,
        "features_extractor_kwargs": {
            "features_dim": 256,
            "context_dim": 17,
            "cnn_hidden": 128,
            "use_temporal_lstm": True,
            "lstm_hidden": 128,
            "s1_dim": 6,
            "dropout": 0.2,
        },
        "share_features_extractor": True,
        "net_arch": dict(pi=[128, 64], shared=[256], vf=[128, 64]),
    }

    torch.set_num_threads(int(os.environ.get("ADAN_PPO_TORCH_THREADS", "4")))
    model = MaskablePPO(
        "MultiInputPolicy",
        vec,
        seed=args.seed,
        verbose=1,
        n_steps=500,
        batch_size=125,
        learning_rate=3e-4,
        ent_coef=0.01,
        gamma=0.998,
        gae_lambda=0.95,
        n_epochs=10,
        device="cpu",
        policy_kwargs=policy_kwargs,
    )

    policy = model.policy
    param_count = sum(p.numel() for p in model.policy.parameters())
    extractor = getattr(policy, "features_extractor", None)
    class_name = f"{policy.__class__.__module__}.{policy.__class__.__name__}"
    extractor_name = (
        f"{extractor.__class__.__module__}.{extractor.__class__.__name__}"
        if extractor is not None else None
    )

    obs = vec.reset()
    s1_obs = np.asarray(obs[0]["s1_plan_scores"], dtype=np.float32)
    torch_obs = {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32)
        for k, v in obs[0].items()
    }
    max_delta = s1_perturbation_test(extractor, vec.observation_space, torch_obs)
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise SystemExit(
            f"Smoke blocked: S1 perturbation max|dz|={max_delta}"
        )

    masks = vec.env_method("action_masks")
    valid_masks = all(
        np.asarray(mask).dtype == np.int8
        and np.asarray(mask).size == 4
        for mask in masks
    )

    out_dir = (REPO / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model.learn(total_timesteps=args.steps, reset_num_timesteps=True)
    wall = time.monotonic() - started
    transitions_per_second = args.steps / wall if wall > 0 else 0.0

    model_path = out_dir / "maskable_real_arch_smoke"
    vec_path = out_dir / "vecnormalize.pkl"
    model.save(str(model_path))
    vec.save(str(vec_path))

    replay = VecNormalize.load(
        str(vec_path),
        DummyVecEnv([
            lambda: HourlyDecisionWrapper(build_base_env(s1_path), 12)
        ]),
    )
    replay.training = False
    replay.norm_reward = False
    reloaded = MaskablePPO.load(str(model_path) + ".zip", env=replay, device="cpu")
    replay_obs = replay.reset()
    replay_masks = replay.env_method("action_masks")
    action, _ = reloaded.predict(replay_obs, action_masks=replay_masks[0], deterministic=True)

    report = {
        "architecture": "CNN+LSTM+cross_attention+FiLM+S1_projection+MaskablePPO",
        "policy_class": class_name,
        "extractor_class": extractor_name,
        "parameter_count_policy": param_count,
        "parameter_count_extractor": sum(p.numel() for p in extractor.parameters()) if extractor else None,
        "steps_requested": args.steps,
        "steps_completed": int(model.num_timesteps),
        "wall_seconds": round(wall, 3),
        "transitions_per_second": round(transitions_per_second, 3),
        "eta_500k_hours": round(500000 / transitions_per_second / 3600, 3) if transitions_per_second else None,
        "s1_max_feature_delta": max_delta,
        "action_masks_valid": valid_masks,
        "reload_predict": True,
        "reloaded_action": int(np.asarray(action).reshape(-1)[0]),
        "model_sha256": sha256(Path(str(model_path) + ".zip")),
        "vecnormalize_sha256": sha256(vec_path),
        "s1_scores_sha256": sha256(s1_path),
        "adan_reward_pure": os.environ["ADAN_REWARD_PURE"],
        "plan_horizon_steps": 864,
        "inner_decision_interval": 12,
    }
    report_path = out_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
