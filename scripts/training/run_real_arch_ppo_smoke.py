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
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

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


def build_base_env(
    s1_path: Path | None,
    chunk_index: int = 2,
    chunk_size_5m: int = 140000,
):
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
        "strict_timestamp_filter": True,
        "chunk_sizes": {
            "5m": chunk_size_5m,
            "1h": max(1, chunk_size_5m // 12),
            "4h": max(1, chunk_size_5m // 48),
        },
        "plan_window_thesis": True,
        "plan_horizon_72h": True,
    })
    if s1_path is not None:
        wc["s1_scores_path"] = str(s1_path)
    data = ChunkedDataLoader(config=cfg, worker_config=wc, worker_id=0).load_chunk(
        chunk_index
    )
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


def s1_policy_perturbation_test(policy, observations):
    import torch

    extractor = policy.features_extractor
    perturbed = {key: value.clone() for key, value in observations.items()}
    perturbed["s1_plan_scores"] = perturbed["s1_plan_scores"] + torch.tensor(
        [1.0, -1.0, 0.5, -0.5, 0.25, -0.25],
        dtype=perturbed["s1_plan_scores"].dtype,
        device=perturbed["s1_plan_scores"].device,
    )
    policy.eval()
    with torch.no_grad():
        features = extractor(observations)
        perturbed_features = extractor(perturbed)
        latent_pi, latent_vf = policy.mlp_extractor(features)
        perturbed_pi, perturbed_vf = policy.mlp_extractor(perturbed_features)
        logits = policy.action_net(latent_pi)
        perturbed_logits = policy.action_net(perturbed_pi)
        values = policy.value_net(latent_vf)
        perturbed_values = policy.value_net(perturbed_vf)
    return {
        "actor_logits_max_delta": float((perturbed_logits - logits).abs().max().item()),
        "critic_value_max_delta": float((perturbed_values - values).abs().max().item()),
    }


def action_mask_contract_probes(base, wrapped):
    current_ts = int(base._current_bar_ts_ns())
    original_ts = base._s1_ts_ns
    try:
        base._s1_ts_ns = np.asarray([current_ts + 86400 * 10**9], dtype=np.int64)
        flat_mask = [int(value) for value in wrapped.action_masks()]
    finally:
        base._s1_ts_ns = original_ts

    positions = base.portfolio_manager.positions
    probe_key = "__smoke_mask_probe__"
    if probe_key in positions:
        raise RuntimeError("Reserved action-mask probe key already exists")
    try:
        positions[probe_key] = types.SimpleNamespace(is_open=True)
        position_mask = [int(value) for value in wrapped.action_masks()]
    finally:
        positions.pop(probe_key, None)
    return {
        "flat_no_active_s1": flat_mask,
        "in_position": position_mask,
        "pass": flat_mask == [1, 0, 0, 0]
        and position_mask == [0, 0, 1, 1],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--out", default="models/ppo_real_arch_1h_72h_btc_smoke")
    parser.add_argument("--chunk-index", type=int, default=2)
    parser.add_argument("--chunk-size-5m", type=int, default=140000)
    parser.add_argument("--reload-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--s1-scores",
        default="data/s1_scores/s1_train_s1729_72h.npz",
    )
    args = parser.parse_args()

    if (
        args.steps <= 0
        or args.chunk_index < 0
        or args.chunk_size_5m < args.steps * 12
    ):
        raise SystemExit(
            "Smoke requires positive steps and a chunk with at least 12 bars per step"
        )
    os.environ["ADAN_REWARD_PURE"] = "1"
    s1_path = (REPO / args.s1_scores).resolve()
    if not s1_path.exists():
        raise SystemExit(f"S1 table missing: {s1_path}")
    score_table = np.load(s1_path)
    s1_ts = np.asarray(score_table["ts_ns"], dtype=np.int64)
    s1_vals = np.asarray(score_table["scores"], dtype=np.float32)
    if s1_vals.ndim != 2 or s1_vals.shape != (len(s1_ts), 6):
        raise SystemExit("S1 score table must have shape (N, 6) aligned with ts_ns")
    if not np.isfinite(s1_vals).all() or not np.all(np.diff(s1_ts) > 0):
        raise SystemExit("S1 score table contains nonfinite values or unordered timestamps")

    import torch
    from gymnasium.utils.env_checker import check_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_contrib import MaskablePPO
    from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor
    from adan_trading_bot.environment.hourly_decision_wrapper import HourlyDecisionWrapper

    base = build_base_env(s1_path, args.chunk_index, args.chunk_size_5m)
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
    monitored = Monitor(wrapped)
    dummy_vec = DummyVecEnv([lambda: monitored])
    out_dir = (REPO / args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reload_only:
        vec_path = out_dir / "vecnormalize.pkl"
        model_path = out_dir / "maskable_real_arch_smoke.zip"
        replay = VecNormalize.load(str(vec_path), dummy_vec)
        replay.training = False
        replay.norm_reward = False
        reloaded = MaskablePPO.load(str(model_path), env=replay, device="cpu")
        replay_obs = replay.reset()
        replay_masks = replay.env_method("action_masks")
        action, _ = reloaded.predict(
            replay_obs, action_masks=replay_masks[0], deterministic=True
        )
        report = {
            "reload_pass": True,
            "reload_process_id": os.getpid(),
            "action": int(np.asarray(action).reshape(-1)[0]),
            "model_sha256": sha256(model_path),
            "vecnormalize_sha256": sha256(vec_path),
        }
        (out_dir / "reload_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return 0

    check_env(wrapped, warn=True)
    check_env_pass = True
    wrapped.reset()
    frame = base.current_data["BTCUSDT"]["5m"]
    if (
        len(frame) < args.steps * 12
        or pd.Timestamp(frame.index.max()) >= pd.Timestamp("2024-01-01")
    ):
        raise SystemExit("TRAIN chunk is too short or crosses the sealed TEST boundary")
    frame_start_ns = int(pd.Timestamp(frame.index.min()).value)
    frame_end_ns = int(pd.Timestamp(frame.index.max()).value)
    s1_rows_in_chunk = int(((s1_ts >= frame_start_ns) & (s1_ts <= frame_end_ns)).sum())
    if s1_rows_in_chunk == 0:
        raise SystemExit("TRAIN chunk has no causal S1 score coverage")
    mask_probes = action_mask_contract_probes(base, wrapped)
    if not mask_probes["pass"]:
        raise SystemExit(f"Action-mask contract probe failed: {mask_probes}")
    if not wrapped.action_masks()[0]:
        raise SystemExit("WAIT must remain valid in the initial flat state")
    preflight_reward = wrapped.step(np.asarray([0]))[1]
    preflight_deltas = list(wrapped.last_inner_equity_deltas)
    if (
        len(preflight_deltas) != 12
        or not np.isclose(preflight_reward, sum(preflight_deltas), rtol=0, atol=1e-8)
        or wrapped.reward_equity_max_abs_error > 1e-6
    ):
        raise SystemExit("Pure reward != sum of the 12 inner equity deltas")
    wrapped.reset()
    wrapped.reset_smoke_counters()
    vec = VecNormalize(dummy_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)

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
    s1_obs = np.asarray(obs["s1_plan_scores"][0], dtype=np.float32)
    if not np.isfinite(s1_obs).all() or not np.any(s1_obs):
        raise SystemExit("S1 observation is empty at the selected TRAIN chunk start")
    torch_obs = {
        k: torch.as_tensor(np.asarray(v), dtype=torch.float32)
        for k, v in obs.items()
    }
    max_delta = s1_perturbation_test(extractor, vec.observation_space, torch_obs)
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise SystemExit(
            f"Smoke blocked: S1 perturbation max|dz|={max_delta}"
        )
    policy.zero_grad(set_to_none=True)
    features = extractor(torch_obs)
    latent_pi, latent_vf = policy.mlp_extractor(features)
    (policy.action_net(latent_pi).square().mean()
     + policy.value_net(latent_vf).square().mean()).backward()
    lstm_grad = sum(
        float(parameter.grad.norm().item())
        for parameter in extractor.temporal_lstm.parameters()
        if parameter.grad is not None
    )
    s1_grad = sum(
        float(parameter.grad.norm().item())
        for parameter in extractor.s1_proj.parameters()
        if parameter.grad is not None
    )
    lstm_gradient_pass = bool(
        extractor.use_temporal_lstm and np.isfinite(lstm_grad) and lstm_grad > 0
    )
    s1_gradient_pass = bool(np.isfinite(s1_grad) and s1_grad > 0)
    if not lstm_gradient_pass or not s1_gradient_pass:
        raise SystemExit(f"Extractor gradient gate failed: LSTM={lstm_grad}, S1={s1_grad}")
    policy_perturbation = s1_policy_perturbation_test(policy, torch_obs)
    if (
        policy_perturbation["actor_logits_max_delta"] <= 0
        or policy_perturbation["critic_value_max_delta"] <= 0
    ):
        raise SystemExit(f"S1 does not affect both policy heads: {policy_perturbation}")
    initial_lstm = {
        name: parameter.detach().clone()
        for name, parameter in extractor.temporal_lstm.named_parameters()
    }
    initial_s1_proj = {
        name: parameter.detach().clone()
        for name, parameter in extractor.s1_proj.named_parameters()
    }

    masks = vec.env_method("action_masks")
    valid_masks = all(
        np.asarray(mask).dtype == np.int8
        and np.asarray(mask).size == 4
        for mask in masks
    )

    started = time.monotonic()
    model.learn(total_timesteps=args.steps, reset_num_timesteps=True)
    wall = time.monotonic() - started
    transitions_per_second = args.steps / wall if wall > 0 else 0.0
    lstm_weight_delta = max(
        float((parameter.detach() - initial_lstm[name]).abs().max().item())
        for name, parameter in extractor.temporal_lstm.named_parameters()
    )
    s1_weight_delta = max(
        float((parameter.detach() - initial_s1_proj[name]).abs().max().item())
        for name, parameter in extractor.s1_proj.named_parameters()
    )

    model_path = out_dir / "maskable_real_arch_smoke"
    vec_path = out_dir / "vecnormalize.pkl"
    model.save(str(model_path))
    vec.save(str(vec_path))

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(WORKTREE / "src") + os.pathsep + child_env.get("PYTHONPATH", "")
    reload_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--reload-only",
        "--steps",
        str(args.steps),
        "--out",
        str(out_dir),
        "--s1-scores",
        str(s1_path),
        "--chunk-index",
        str(args.chunk_index),
        "--chunk-size-5m",
        str(args.chunk_size_5m),
    ]
    reload_proc = subprocess.run(
        reload_cmd,
        env=child_env,
        text=True,
        capture_output=True,
        timeout=600,
        check=False,
    )
    reload_report_path = out_dir / "reload_report.json"
    if reload_proc.returncode != 0 or not reload_report_path.exists():
        raise RuntimeError(
            "Fresh-process reload failed: "
            + (reload_proc.stderr[-2000:] or reload_proc.stdout[-2000:])
        )
    reload_report = json.loads(reload_report_path.read_text())
    reload_pass = (
        reload_report.get("reload_pass") is True
        and reload_report.get("reload_process_id") != os.getpid()
    )
    if not reload_pass:
        raise RuntimeError("Reload report did not prove a successful fresh process")

    action_counts = wrapped.decision_action_counts.tolist()
    seen_masks = sorted([list(mask) for mask in wrapped.seen_action_masks])
    mask_contract_pass = (
        mask_probes["pass"]
        and wrapped.invalid_decision_actions == 0
        and wrapped.invalid_inner_actions == 0
        and wrapped.executed_enter_count > 0
    )
    reward_conservation_pass = (
        wrapped.inner_5m_bars_total == args.steps * 12
        and wrapped.reward_equity_checks == wrapped.inner_5m_bars_total
        and wrapped.reward_equity_max_abs_error <= 1e-6
    )
    smoke_pass = (
        model.num_timesteps == args.steps
        and check_env_pass
        and valid_masks
        and mask_contract_pass
        and reward_conservation_pass
        and reload_pass
        and max_delta > 0
        and lstm_gradient_pass
        and s1_gradient_pass
        and lstm_weight_delta > 0
        and s1_weight_delta > 0
        and policy_perturbation["actor_logits_max_delta"] > 0
        and policy_perturbation["critic_value_max_delta"] > 0
        and s1_rows_in_chunk > 0
    )

    report = {
        "smoke_pass": smoke_pass,
        "architecture": "CNN+LSTM+cross_attention+FiLM+S1_projection+MaskablePPO",
        "policy_class": class_name,
        "extractor_class": extractor_name,
        "parameter_count_policy": param_count,
        "parameter_count_extractor": sum(p.numel() for p in extractor.parameters()) if extractor else None,
        "temporal_lstm_gradient_norm": lstm_grad,
        "s1_projection_gradient_norm": s1_grad,
        "temporal_lstm_max_weight_delta": lstm_weight_delta,
        "s1_projection_max_weight_delta": s1_weight_delta,
        "s1_policy_perturbation": policy_perturbation,
        "steps_requested": args.steps,
        "steps_completed": int(model.num_timesteps),
        "check_env_pass": check_env_pass,
        "internal_5m_bars": wrapped.inner_5m_bars_total,
        "train_chunk_index": args.chunk_index,
        "train_chunk_start": str(pd.Timestamp(frame.index.min())),
        "train_chunk_end": str(pd.Timestamp(frame.index.max())),
        "s1_rows_in_train_chunk": s1_rows_in_chunk,
        "wall_seconds": round(wall, 3),
        "transitions_per_second": round(transitions_per_second, 3),
        "eta_500k_hours": round(500000 / transitions_per_second / 3600, 3) if transitions_per_second else None,
        "s1_max_feature_delta": max_delta,
        "action_masks_valid": valid_masks,
        "action_mask_contract_probes": mask_probes,
        "action_masks_seen": seen_masks,
        "decision_action_counts": action_counts,
        "invalid_decision_actions": wrapped.invalid_decision_actions,
        "invalid_inner_actions": wrapped.invalid_inner_actions,
        "executed_enter_count": wrapped.executed_enter_count,
        "reward_equity_conservation_max_abs_error": wrapped.reward_equity_max_abs_error,
        "reward_equity_checks": wrapped.reward_equity_checks,
        "reward_conservation_pass": reward_conservation_pass,
        "reload_predict_new_process": reload_pass,
        "reload_report": reload_report,
        "model_sha256": sha256(Path(str(model_path) + ".zip")),
        "vecnormalize_sha256": sha256(vec_path),
        "s1_scores_sha256": sha256(s1_path),
        "test_evaluated": False,
        "test_procedurally_sealed": False,
        "test_seal_note": (
            "This smoke reads the filtered TRAIN split only; prior session history "
            "records TEST access, so no end-to-end procedural-seal claim is made."
        ),
        "real_500k_started": False,
        "live_orders_enabled": False,
        "adan_reward_pure": os.environ["ADAN_REWARD_PURE"],
        "plan_horizon_steps": 864,
        "inner_decision_interval": 12,
    }
    report_path = out_dir / "smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if smoke_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
