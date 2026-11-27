#!/usr/bin/env python
"""PPO smoke run — Phase 2 (mandat 2026-11-08, exécution directe).

Critères pré-enregistrés (AUCUN critère de performance) :
  C1 : le run termine sans crash
  C2 : le checkpoint est sauvegardé ET rechargé dans un PROCES NEUF ;
       actions déterministes identiques sur le replay
  C3 : les 4 types d'action (WAIT/ENTER/HOLD/EXIT) sont produits par la
       politique dans l'env (via la smoke, complétés par probes si besoin)
  C4 : l'entropie moyenne des 100 dernières mesures après 1 000 pas
       steps ne s'effondre pas (< 0.05 nats = collapse)

Cadre : TRAIN uniquement (jamais VAL, jamais TEST) ; reward MTM
(ADAN_MTM_REWARD=1, GAP 3) ; frais 1× ; journal causal JSONL (GAP 7).
TEST scellé; VAL n'est JAMAIS touchée par PPO.

Sortie : models/ppo_smoke_tau/... + data/observability/ppo_smoke_report_<ts>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_ROOT = "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"


def sha256_of(p: Path):
    if not Path(p).exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_env(root: Path):
    """Env chantier B identique au harnais des S-tests (config workers/w1)."""
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "tests"))
    from test_step_causal_chain import _make_env

    return _make_env(force_split="train") if "force_split" in _make_env.__code__.co_varnames else _make_env_with_train_split(root)


def _make_env_with_train_split(root: Path):
    """Build the real TRAIN-only environment with the 4-action policy API."""
    import copy
    from adan_trading_bot.common.config_loader import ConfigLoader
    from adan_trading_bot.data_processing.data_loader import ChunkedDataLoader
    from adan_trading_bot.environment.multi_asset_chunked_env import MultiAssetChunkedEnv

    cfg = ConfigLoader.load_config(str(root / "config" / "config.yaml"))
    cfg.setdefault("environment", {})["rich_display_interval"] = 999999
    cfg["environment"]["action_space"] = "discrete4"
    wc = copy.deepcopy(cfg.get("workers", {}).get("w1", {}))
    wc.update({
        "worker_id": 0, "data_split": "train", "data_split_override": "train",
        "timeframes": ["5m", "1h", "4h"], "assets": ["BTCUSDT"],
        "quiet": True, "env_seed": 1729,
    })
    data = ChunkedDataLoader(
        config=cfg,
        worker_config=wc,
        worker_id=0,
    ).load_chunk(0)
    return MultiAssetChunkedEnv(
        data=data,
        config=cfg,
        worker_config=wc,
        worker_id=0,
        live_mode=False,
    )


def replay_deterministic_in_new_process(root: Path, ckpt: Path, n: int, seed: int):
    """Charge le checkpoint dans un process NEUF, rejoue les premières steps,
    retourne les actions (liste)."""
    smoke_dir = Path(__file__).resolve().parent
    execution_cwd = Path.cwd()
    code = f"""
import sys, json, os, numpy as np
os.environ["ADAN_MTM_REWARD"] = "1"
os.environ["ADAN_TRAINING_SILENT"] = "1"
root = {str(root)!r}
smoke_dir = {str(smoke_dir)!r}
replay_steps = {int(n)!r}
sys.path.insert(0, root + "/src")
sys.path.insert(0, smoke_dir)
import importlib
smoke = importlib.import_module("run_ppo_smoke")
env = smoke._make_env_with_train_split(smoke.Path(root))
from stable_baselines3 import PPO
model = PPO.load({str(ckpt)!r}, env=env)
obs, _ = env.reset(seed={seed})
acts = []
for _ in range(replay_steps):
    a, _ = model.predict(obs, deterministic=True)
    obs, *_ = env.step(a)
    acts.append(np.asarray(a).reshape(-1).tolist())
print(json.dumps(acts))
"""
    env = {**os.environ, "ADAN_TRAINING_SILENT": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=1200, env=env,
                       cwd=str(execution_cwd))
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "no subprocess output")[-3000:]
        raise RuntimeError(
            f"[C2] reload subprocess exited {r.returncode}:\n{detail}"
        )
    try:
        return json.loads((r.stdout.strip().splitlines() or [None])[-1])
    except (json.JSONDecodeError, TypeError) as exc:
        detail = (r.stdout or "")[-1000:]
        raise RuntimeError(f"[C2] reload subprocess did not return JSON: {detail}") from exc


def load_policy_counts(env) -> dict:
    apc = getattr(env, "action_pipeline_counts", {}) or {}
    return {
        "policy": int(apc.get("policy", 0)),
        "enter": int(apc.get("enter_executed", 0)),
        "hold": int(apc.get("hold_executed", 0)),
        "exit": int(apc.get("exit_executed", 0)),
        "wait": int(apc.get("wait_executed", 0)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--run-dir",
        default=None,
        help="Directory for checkpoints and causal telemetry (default: models/ppo_smoke_tau).",
    )
    args = ap.parse_args()
    root = Path(args.root)
    t0 = time.time()

    out_dir = Path(args.run_dir) if args.run_dir else root / "models" / "ppo_smoke_tau"
    report_path = (Path(args.out) if args.out else
                   root / "data" / "observability" / "ppo_smoke_report_20261108.json")
    causal_path = out_dir / "causal.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    env_vars = {
        "ADAN_MTM_REWARD": "1",       # GAP 3
        "ADAN_TRAINING_SILENT": "1",
        "ADAN_STEP_CAUSAL_PATH": str(causal_path) + "",  # GAP 7 (jsonl journal)
    }
    prev_env = {k: os.environ.get(k) for k in env_vars}
    os.environ.update(env_vars)

    model = None
    c1 = c2 = c3 = c4 = False
    policy_action_counts = {}
    err = ""
    counts = {}
    total = 0
    entropy_tail_avg = None
    acts_a = None
    final_ckpt = None
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        import torch as th
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.utils import obs_as_tensor

        base_env = build_env(root)
        class SmokeCB(BaseCallback):
            def __init__(self, every: int, path: Path):
                super().__init__()
                self.every = every
                self.save_path = path
                self.entropy_series = []
                self.policy_action_counts = {name: 0 for name in ("wait", "enter", "hold", "exit")}
                self.last_save = False

            def _on_step(self):
                actions = self.locals.get("actions")
                if actions is not None:
                    values, counts = np.unique(np.asarray(actions).reshape(-1), return_counts=True)
                    labels = {0: "wait", 1: "enter", 2: "hold", 3: "exit"}
                    for value, count in zip(values, counts):
                        label = labels.get(int(value))
                        if label is not None:
                            self.policy_action_counts[label] += int(count)
                if self.num_timesteps >= 1000:
                    obs = self.locals.get("new_obs")
                    if obs is not None:
                        with th.no_grad():
                            distribution = self.model.policy.get_distribution(
                                obs_as_tensor(obs, self.model.device)
                            )
                            entropy = distribution.entropy().mean()
                        self.entropy_series.append(float(entropy.cpu().item()))
                if self.num_timesteps >= self.every and not self.last_save:
                    self.model.save(str(self.save_path).replace(".zip", ""))
                    self.last_save = True
                return True

        ckpt_path = out_dir / "ppo_smoke_ckpt_5000"
        cb = SmokeCB(every=5000, path=ckpt_path.with_suffix(".zip"))
        env = Monitor(base_env, str(out_dir))
        model = PPO("MultiInputPolicy", env, seed=args.seed, verbose=0,
                    n_steps=256, batch_size=64, learning_rate=3e-4,
                    device="cpu")
        total = 0
        while total < args.steps:
            chunk = min(args.steps - total, 5000)
            model.learn(total_timesteps=chunk, callback=cb,
                        reset_num_timesteps=(total == 0))
            total = model.num_timesteps
        c1 = True

        series = cb.entropy_series
        if len(series) >= 100:
            tail = series[-100:]
            entropy_tail_avg = float(sum(tail) / max(1, len(tail)))
            c4 = entropy_tail_avg >= 0.05

        counts = load_policy_counts(base_env)
        policy_action_counts = cb.policy_action_counts
        c3 = all(policy_action_counts[name] > 0 for name in ("wait", "enter", "hold", "exit"))

        final_ckpt = out_dir / "ppo_smoke_final"
        model.save(str(final_ckpt))
        replay_env = _make_env_with_train_split(root)
        acts_a = []
        try:
            obs, _ = replay_env.reset(seed=args.seed)
            for _ in range(100):
                a, _ = model.predict(obs, deterministic=True)
                obs, *_ = replay_env.step(a)
                acts_a.append(np.asarray(a).reshape(-1).tolist())
        finally:
            replay_env.close()
        acts_b = replay_deterministic_in_new_process(root, Path(str(final_ckpt) + ".zip"),
                                                     n=100, seed=args.seed)
        c2 = bool(acts_b) and (acts_a == acts_b)
        if not c2:
            err = "C2: deterministic actions differ between the training and reload processes"
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        print("SMOKE ERROR:", err)
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        try:
            if env is not None:
                env.close()
        except Exception:
            pass

    report = {
        "schema": "PPO_SMOKE_REPORT_v1",
        "criteria": {
            "C1_run_no_crash": bool(c1),
            "C2_ckpt_reload_new_process_actions_identical": bool(c2),
            "C3_four_action_types_present": bool(c3),
            "C4_entropy_no_collapse_after_1k": bool(c4),
        },
        "action_pipeline_counts": counts,
        "policy_action_counts": policy_action_counts,
        "entropy_samples_after_1k": len(series) if model is not None else 0,
        "entropy_tail_avg": entropy_tail_avg,
        "total_timesteps": int(total),
        "error": err,
        "causal_jsonl_sha256": sha256_of(causal_path),
        "ckpt_final_sha256": (sha256_of(Path(str(final_ckpt) + ".zip"))
                              if final_ckpt else None),
        "started_wall_one_off": round(time.time() - t0, 1),
    }
    report_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0 if all(report["criteria"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
