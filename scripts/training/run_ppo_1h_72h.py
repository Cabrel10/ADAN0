#!/usr/bin/env python
"""PPO on the opt-in 1h clock and 5m 72h barrier environment."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import subprocess
import time
from pathlib import Path

os.environ["ADAN_CLOCK_1H_72H"] = "1"
os.environ["ADAN_REWARD_PURE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / "src/adan_trading_bot/environment/clock_1h_72h_env.py"


def load_env_class():
    spec = importlib.util.spec_from_file_location("clock_1h_72h_env", ENV_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load environment module from {ENV_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Clock1h72hEnv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=("BTCUSDT", "DOGEUSDT"), default="BTCUSDT")
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--run-dir", type=Path, default=None
    )
    parser.add_argument(
        "--s1-scores",
        type=Path,
        default=None,
        help="Causal TRAIN OOF System One scores for this asset",
    )
    parser.add_argument(
        "--val-s1-scores",
        type=Path,
        default=None,
        help="Causal VAL System One scores for fresh-process checkpoint evaluation",
    )
    parser.add_argument("--checkpoint-every", type=int, default=25_000)
    parser.add_argument("--skip-check-env", action="store_true")
    args = parser.parse_args()
    asset_slug = args.asset.removesuffix("USDT").lower()
    if args.run_dir is None:
        if args.asset == "BTCUSDT":
            args.run_dir = ROOT / "models/ppo_1h_72h_v1"
        else:
            args.run_dir = ROOT / f"models/ppo_1h_72h_{asset_slug}_v1"
        if args.steps < 200_000:
            args.run_dir = args.run_dir / "smoke_10k"
    if args.steps <= 0 or args.checkpoint_every <= 0:
        parser.error("--steps and --checkpoint-every must be positive")
    if bool(args.s1_scores) != bool(args.val_s1_scores):
        parser.error("--s1-scores and --val-s1-scores must be provided together")
    if args.steps >= 200_000 and args.s1_scores is None:
        parser.error("Full PPO runs require causal TRAIN and VAL System One scores")
    if args.steps % 500:
        parser.error("--steps must be a multiple of 500 for exact rollout accounting")
    if args.checkpoint_every % 500:
        parser.error("--checkpoint-every must be a multiple of 500")

    import torch
    from gymnasium.utils.env_checker import check_env
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import explained_variance
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    Clock1h72hEnv = load_env_class()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    is_smoke = args.steps < 200_000
    report_path = args.run_dir / (
        "smoke_report.json" if is_smoke else "training_report.json"
    )
    run_id = f"{asset_slug}_{args.seed}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    progress_root = ROOT / "reports/final_run"
    checkpoint_eval_dir = args.run_dir / f"val_checkpoints_{run_id}"
    progress_jsonl = progress_root / "progress_eval.jsonl"
    progress_md = progress_root / "progress_eval.md"
    if args.s1_scores:
        checkpoint_eval_dir.mkdir(parents=True, exist_ok=False)
    if not args.skip_check_env:
        checker_env = Clock1h72hEnv(seed=args.seed)
        try:
            check_env(checker_env, skip_render_check=True)
        finally:
            checker_env.close()

    class RunCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_checkpoint = args.checkpoint_every
            self.executed_entries = 0
            self.exit_counts = {}
            self.invalid_masked = 0
            self.best_val_score = float("-inf")
            self.best_val_checkpoint = None

        def _evaluate_checkpoint(self, stem: Path) -> None:
            eval_output = checkpoint_eval_dir / f"checkpoint_{self.num_timesteps}.json"
            command = [
                sys.executable,
                str(ROOT / "scripts/evaluation/eval_ppo_1h_72h.py"),
                "--asset", args.asset,
                "--model", str(stem) + ".zip",
                "--vecnormalize", str(stem) + "_vecnormalize.pkl",
                "--s1-scores", str(args.val_s1_scores),
                "--output", str(eval_output),
            ]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(
                    "Fresh-process VAL evaluation failed at "
                    f"{self.num_timesteps}: {result.stderr[-4000:]}"
                )
            metrics = json.loads(eval_output.read_text(encoding="utf-8"))
            per_fee = metrics["results_by_fee"]
            yearly = [
                (fee_name, year, per_fee[fee_name][year]["ppo"])
                for fee_name in ("0_5pct", "0_2pct")
                for year in ("2022", "2023")
            ]
            activity_pass = all(row["closed_trades"] >= 15 for _, _, row in yearly)
            selection_score = (
                float(np.mean([
                    row["return_pct"] + row["ev_net_per_trade_pct"]
                    for _, _, row in yearly
                    if row["ev_net_per_trade_pct"] is not None
                ]))
                if all(row["ev_net_per_trade_pct"] is not None for _, _, row in yearly)
                else None
            )
            raw_ev = explained_variance(
                np.asarray(self.model.rollout_buffer.values).reshape(-1),
                np.asarray(self.model.rollout_buffer.returns).reshape(-1),
            )
            alert_years = sorted({
                year for fee_name in ("0_5pct", "0_2pct")
                for year in ("2022", "2023")
                if per_fee[fee_name][year]["ppo"]["closed_trades"] < 10
            })
            if (activity_pass and selection_score is not None
                    and selection_score > self.best_val_score):
                self.best_val_score = selection_score
                self.best_val_checkpoint = str(stem)
                shutil.copy2(str(stem) + ".zip", args.run_dir / "best_val.zip")
                shutil.copy2(
                    str(stem) + "_vecnormalize.pkl",
                    args.run_dir / "best_val_vecnormalize.pkl",
                )
                shutil.copy2(eval_output, args.run_dir / "best_val_report.json")
            record = {
                "run_id": run_id,
                "asset": args.asset,
                "timesteps": int(self.num_timesteps),
                "critic_explained_variance": float(raw_ev),
                "activity_gate_15_trades_each_year_fee": activity_pass,
                "alert_years_below_10_trades": alert_years,
                "selection_score": selection_score,
                "selection_score_formula": (
                    "mean of annual return_pct + EV_net_per_trade_pct across "
                    "2022/2023 and 0.5%/0.2% RT, eligible only when each has >=15 trades"
                ),
                "best_checkpoint": self.best_val_checkpoint,
                "evaluation": metrics,
            }
            progress_root.mkdir(parents=True, exist_ok=True)
            with progress_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
            with progress_md.open("a", encoding="utf-8") as handle:
                if handle.tell() == 0:
                    handle.write(
                        "# PPO 1h/72h checkpoint evaluation\n\n"
                        "| Run | Asset | Steps | Critic EV | Trades 2022/2023 "
                        "(0.5% RT) | Trades 2022/2023 (0.2% RT) | "
                        "Activity gate | Selection score | Alert |\n"
                        "|---|---|---:|---:|---:|---:|---|---:|---|\n"
                    )
                counts_05 = [
                    str(per_fee["0_5pct"][year]["ppo"]["closed_trades"])
                    for year in ("2022", "2023")
                ]
                counts_02 = [
                    str(per_fee["0_2pct"][year]["ppo"]["closed_trades"])
                    for year in ("2022", "2023")
                ]
                handle.write(
                    f"| {run_id} | {args.asset} | {self.num_timesteps} | "
                    f"{float(raw_ev):.6f} | {'/'.join(counts_05)} | "
                    f"{'/'.join(counts_02)} | {activity_pass} | "
                    f"{selection_score if selection_score is not None else 'n/a'} | "
                    f"{','.join(alert_years) if alert_years else 'none'} |\n"
                )
            print(json.dumps({
                "checkpoint_eval": str(eval_output),
                "timesteps": self.num_timesteps,
                "alert_years_below_10_trades": alert_years,
                "activity_gate_15_trades_each_year_fee": activity_pass,
                "selection_score": selection_score,
            }), flush=True)

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                if info.get("entry_status") == "entered":
                    self.executed_entries += 1
                reason = info.get("exit_reason")
                if reason:
                    self.exit_counts[reason] = self.exit_counts.get(reason, 0) + 1
                if info.get("invalid_action_masked"):
                    self.invalid_masked += 1
            self.model.ent_coef = max(
                0.002,
                0.01 - 0.008 * min(
                    self.num_timesteps / max(args.steps, 1), 1.0
                ),
            )
            return True

        def _on_rollout_end(self) -> None:
            if self.num_timesteps >= self.next_checkpoint:
                stem = args.run_dir / f"checkpoint_{self.num_timesteps}"
                self.model.save(stem)
                self.training_env.save(str(stem) + "_vecnormalize.pkl")
                if args.s1_scores:
                    self._evaluate_checkpoint(stem)
                self.next_checkpoint += args.checkpoint_every

    def make_base_env():
        return Monitor(Clock1h72hEnv(
            asset=args.asset, seed=args.seed, s1_scores_path=args.s1_scores
        ))

    base_vec = DummyVecEnv([make_base_env])
    vec = VecNormalize(
        base_vec, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99
    )
    callback = RunCallback()
    started = time.monotonic()
    model = MaskablePPO(
        "MultiInputPolicy",
        vec,
        seed=args.seed,
        n_steps=500,
        batch_size=125,
        gamma=0.99,
        gae_lambda=0.92,
        ent_coef=0.01,
        learning_rate=3e-4,
        policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [256, 256]}},
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=args.steps, callback=callback, progress_bar=False)
    actual_steps = int(model.num_timesteps)
    raw_ev = explained_variance(
        np.asarray(model.rollout_buffer.values).reshape(-1),
        np.asarray(model.rollout_buffer.returns).reshape(-1),
    )
    final_model = args.run_dir / "ppo_1h_72h_final"
    final_vec = args.run_dir / "vecnormalize.pkl"
    model.save(final_model)
    vec.save(final_vec)

    # Reload both policy and normalizer in a fresh model instance before reporting.
    eval_base = DummyVecEnv([make_base_env])
    eval_vec = VecNormalize.load(str(final_vec), eval_base)
    eval_vec.training = False
    eval_vec.norm_reward = False
    reloaded = MaskablePPO.load(str(final_model) + ".zip", env=eval_vec, device="cpu")
    obs = eval_vec.reset()
    masks = eval_vec.env_method("action_masks")
    action, _ = reloaded.predict(
        obs, deterministic=True, action_masks=np.asarray(masks, dtype=bool)
    )
    _, _, _, _ = eval_vec.step(action)

    report = {
        "schema": f"{args.asset}_PPO_1H_72H_RUN_v1",
        "run_kind": "smoke" if is_smoke else "full_training",
        "asset": args.asset,
        "s1_scores": str(args.s1_scores) if args.s1_scores else None,
        "data_split": (
            "TRAIN only through 2021-12-31; source begins 2019-07-05"
            if args.asset == "DOGEUSDT"
            else "TRAIN 2018-01-01 through 2021-12-31 only"
        ),
        "opt_in": {
            "ADAN_CLOCK_1H_72H": os.environ["ADAN_CLOCK_1H_72H"],
            "ADAN_REWARD_PURE": os.environ["ADAN_REWARD_PURE"],
        },
        "check_env": not args.skip_check_env,
        "requested_steps": args.steps,
        "actual_steps": actual_steps,
        "checkpoint_interval": args.checkpoint_every,
        "executed_entries": callback.executed_entries,
        "exit_counts": callback.exit_counts,
        "invalid_actions_masked": callback.invalid_masked,
        "critic_explained_variance": (
            float(raw_ev) if np.isfinite(raw_ev) else None
        ),
        "checkpoint_reload_and_predict": True,
        "policy": "MaskablePPO MultiInputPolicy; pi=[128,128], vf=[256,256]",
        "hyperparameters": {
            "gamma": 0.99, "gae_lambda": 0.92, "n_steps": 500,
            "batch_size": 125, "ent_coef_schedule": "0.01 -> 0.002",
            "vecnormalize_obs": True, "vecnormalize_reward": True,
        },
        "raw_reward_contract": "reward equals exact realized equity delta including fees/slippage",
        "elapsed_seconds": time.monotonic() - started,
        "model": str(final_model) + ".zip",
        "vecnormalize": str(final_vec),
        "smoke_pass": (
            bool(
                callback.executed_entries > 0
                and raw_ev is not None
                and np.isfinite(raw_ev)
                and raw_ev > 0
            ) if is_smoke else None
        ),
        "training_complete": actual_steps >= args.steps,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    vec.close()
    eval_vec.close()
    return 0 if args.steps >= 200_000 or report["smoke_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
