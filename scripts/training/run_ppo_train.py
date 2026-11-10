#!/usr/bin/env python
"""VRAI entraînement PPO 500 000 transitions TRAIN-only — Trader Policy Core.

Mandat patron 2026-11-10 :
  1. S1–S16 + check_env PASS (worktree 32975a — à revalider en fin de session)
  2. Checkpoint System One réellement chargé, sorties dans les observations
     (s1_scores.npz précalculé en processus neuf + clé obs `s1_plan_scores`
     + preuve de non-constance dans le rapport ci-dessous)
  3. 500 000 transitions, TRAIN uniquement, checkpoints tous les 50 000,
     métriques par éval, journal d'entraînement JSONL
  4. Reload du checkpoint final en processus NEUF, preuve des 4 types de
     décisions WAIT/ENTER/HOLD/EXIT (verbose=1 du sous-processus)
  5. Branchement paper strictement virtuel (hors script)

Reddition exacte : `total_timesteps` SB3 est un minimum. Ici n_steps=500 ×
n_envs=1 → rollouts de 500 pas ; on apprend par bloc `done_t + 500` jusqu'à
500 000, et le rapport consigne `num_timesteps_at_end` — s'il diffère de la
cible, le rapport le déclare explicitement (échec de reddition exacte).

Usage :
  PYTHONPATH=src python scripts/training/run_ppo_train.py \
      --steps 500000 --seed 1729 \
      --s1-scores data/s1_scores/s1_scores_train.npz \
      --out models/ppo500k_s1729 [--resume]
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

REPO = Path(__file__).resolve().parents[2]
WORKTREE = "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"


def sha256_of(p):
    if not Path(p).exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_env(s1_scores_path):
    """Env réel TRAIN-only avec la clé s1_plan_scores si fournie."""
    import logging
    logging.getLogger("adan_trading_bot").setLevel(logging.WARNING)
    for _name in list(logging.getLogger("adan_trading_bot").manager.loggerDict or {}):
        if _name.startswith("adan_trading_bot"):
            logging.getLogger(_name).setLevel(logging.WARNING)
    sys.path.insert(0, WORKTREE + "/src")
    from adan_trading_bot.common.config_loader import ConfigLoader
    from adan_trading_bot.data_processing.data_loader import ChunkedDataLoader
    from adan_trading_bot.environment.multi_asset_chunked_env import (
        MultiAssetChunkedEnv,
    )

    root = Path(WORKTREE)
    cfg = ConfigLoader.load_config(str(root / "config" / "config.yaml"))
    cfg.setdefault("environment", {})["rich_display_interval"] = 999999
    cfg["environment"]["action_space"] = "discrete4"
    wc = dict(cfg.get("workers", {}).get("w1", {}))
    wc.update({
        "worker_id": 0, "data_split": "train", "data_split_override": "train",
        "timeframes": ["5m", "1h", "4h"], "assets": ["BTCUSDT"],
        "quiet": True, "env_seed": 1729,
        "s1_scores_path": s1_scores_path or "",
        # OPT-IN sizing contractuel (barème 5 paliers, ENGAGÉ≠RISQUÉ) :
        # False → mode OFF bit-exact (S1–S16) ; True → N=min(R/d, plafond).
        # Passé via ADAN_CAPITAL_TIERS_SIZING pour survivre au processus NEUF
        # du reload-final (preuve greedy dans les mêmes conditions).
        "capital_tiers": bool(os.environ.get("ADAN_CAPITAL_TIERS_SIZING")),
    })
    data = ChunkedDataLoader(config=cfg, worker_config=wc, worker_id=0).load_chunk(0)
    return MultiAssetChunkedEnv(data=data, config=cfg, worker_config=wc,
                                worker_id=0, live_mode=False)


def replay_final_in_new_process(ckpt, s1_scores_path, n=400, seed=1729):
    """Processus NEUF : PPO.load du checkpoint final, rollout déterministe
    TRAIN, comptage WAIT/ENTER/HOLD/EXIT. Preuve n°4 du mandat."""
    code = f"""
import sys, json, os, numpy as np
os.environ["ADAN_MTM_REWARD"] = "1"
os.environ["ADAN_TRAINING_SILENT"] = "1"
sys.path.insert(0, {WORKTREE!r} + "/src")
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import run_ppo_train as rpt
env = rpt.build_env({s1_scores_path!r})
from stable_baselines3 import PPO
model = PPO.load({ckpt!r}, env=env)
obs, _ = env.reset(seed={int(seed)})
counts = {{0: 0, 1: 0, 2: 0, 3: 0}}
trades_opened = []
for _ in range({int(n)}):
    a, _ = model.predict(obs, deterministic=True)
    ia = int(np.asarray(a).reshape(-1)[0])
    counts[ia] += 1
    obs, r, term, trunc, info = env.step(a)
    if info and info.get("executed_trades_opened"):
        trades_opened.append(int(info["executed_trades_opened"]))
print(json.dumps({{"intent_counts": counts,
                   "executed_trades_opened": int(sum(trades_opened) or 0)}}))
"""
    env = {**os.environ, "ADAN_MTM_REWARD": "1", "ADAN_TRAINING_SILENT": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=3600, env=env,
                       cwd=str(Path(__file__).resolve().parent))
    if r.returncode != 0:
        detail = (r.stderr or r.stdout or "")[-3000:]
        raise RuntimeError(
            f"[reload] subprocess exited {r.returncode}:\n{detail}")
    return json.loads((r.stdout.strip().splitlines() or ["{}"])[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500000)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--n-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=125)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.01,
                    help="Coefficient d'entropie PPO (instruction n°3 : 0.01 "
                         "constant — l'entropie stochastique seule ne prouve "
                         "rien, c'est l'argmax qui est surveillé)")
    ap.add_argument("--capital-tiers-sizing", action="store_true",
                    help="Sizing contractuel capital_tiers (ENGAGÉ≠RISQUÉ, "
                         "N = min(R/d, plafond×equity)) dans l'env. "
                         "Sans ce drapeau : comportement OFF bit-exact S1–S16.")
    ap.add_argument("--ckpt-every", type=int, default=50000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--s1-scores", default=os.environ.get("S1_SCORES_PATH", ""))
    ap.add_argument("--out", default=str(REPO / "models" / "ppo500k_s1729"))
    ap.add_argument("--skip-reload-proof", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from stable_baselines3.common.callbacks import BaseCallback

    if args.steps % args.n_steps != 0:
        raise SystemExit(
            f"--steps {args.steps} doit être multiple du rollout {args.n_steps} "
            "(reddition exacte des transitions)")
    if args.batch_size > args.n_steps or args.n_steps % args.batch_size != 0:
        raise SystemExit("--batch-size doit diviser --n-steps")
    if args.capital_tiers_sizing:
        os.environ["ADAN_CAPITAL_TIERS_SIZING"] = "1"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics_eval.jsonl"

    s1_path = args.s1_scores if args.s1_scores and Path(args.s1_scores).exists() else None
    if args.s1_scores and not s1_path:
        raise SystemExit(f"--s1-scores {args.s1_scores} introuvable")

    t0 = time.time()
    report = {
        "schema": "PPO_500K_TRAIN_V1",
        "args": {k: str(v) for k, v in vars(args).items()},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "s1_scores_path": s1_path,
        "s1_scores_sha256": sha256_of(Path(s1_path)) if s1_path else None,
        "ckpt_lst": [], "evals": [], "error": "", "wait_pct_alert": False,
    }

    class TrainMetrics(BaseCallback):
        """Métriques par fenêtre d'éval : épisodes / entropie / % 4 actions /
        EV / drawdown — alimentées UNIQUEMENT par les objets réels SB3/ENV."""

        def __init__(self, eval_every, ckpt_every):
            super().__init__()
            self.eval_every = eval_every
            self.ckpt_every = ckpt_every
            self.next_eval, self.next_ckpt = eval_every, ckpt_every
            self.ep_rewards, self.ep_lens = [], []
            self.entropy, self.ev = [], []
            self.action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            self.pv_min = self.pv_max = None
            self.dd_max = 0.0
            self.n_wait_heavy = 0
            # SONDE ARGMAX (instruction n°3) : l'entropie stochastique ne prouve
            # rien — c'est l'argmax déterministe qui définissait le HOLD-lock.
            self.argmax_last = None
            self.argmax_streak = 0
            self.argmax_hist_win = {0: 0, 1: 0, 2: 0, 3: 0}
            self.argmax_hist_all = {0: 0, 1: 0, 2: 0, 3: 0}
            self.argmax_probe_errors = 0
            self.argmax_probe_err_last = None
            # Porte 20k : cumuls jamais réinitialisés
            self.pv_min_all = self.pv_max_all = None
            self.dd_max_all = 0.0
            self.enter_filled_seen = 0
            self.gate20k_checked = False
            self.pv_baseline = None  # pv au premier pas = capital de départ

        def snapshot(self, step, env_counts, wall):
            total = max(1, sum(self.action_counts.values()))
            metrics = {
                "step": step,
                "ep_rew_mean": float(np.mean(self.ep_rewards)) if self.ep_rewards else None,
                "ep_rew_std": float(np.std(self.ep_rewards)) if self.ep_rewards else None,
                "n_episodes": len(self.ep_rewards),
                "ep_len_mean": float(np.mean(self.ep_lens)) if self.ep_lens else None,
                "entropy_avg": float(np.mean(self.entropy)) if self.entropy else None,
                "action_pct": {k: round(100 * v / total, 2)
                               for k, v in self.action_counts.items()},
                "explained_variance": float(np.mean(self.ev)) if self.ev else None,
                "trades_total_env": int(env_counts.get("enter_executed", 0)),
                "pv_min": self.pv_min, "pv_max": self.pv_max,
                "intra_eval_drawdown": self.dd_max,
                "argmax_pct": {k: round(100 * v / max(1, sum(self.argmax_hist_win.values())), 2)
                               for k, v in self.argmax_hist_win.items()},
                "argmax_probe_errors": int(self.argmax_probe_errors),
                "argmax_probe_err_last": self.argmax_probe_err_last,
                "wall_s_total": round(wall, 1),
            }
            return metrics

        def reset(self):
            self.ep_rewards, self.ep_lens, self.entropy, self.ev = [], [], [], []
            self.action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            self.pv_min = self.pv_max = None
            self.dd_max = 0.0
            self.argmax_hist_win = {0: 0, 1: 0, 2: 0, 3: 0}

        def _on_step(self):
            actions = self.locals.get("actions")
            if actions is not None:
                vals, counts = np.unique(np.asarray(actions).reshape(-1), return_counts=True)
                for v, c in zip(vals, counts):
                    self.action_counts[int(v)] += int(c)
            infos = self.locals.get("infos") or []
            if infos:
                info = infos[0]
                pv = info.get("portfolio_value")
                if isinstance(pv, (int, float)) and pv > 0:
                    if self.pv_baseline is None:
                        self.pv_baseline = float(pv)
                    self.pv_min = pv if self.pv_min is None else min(self.pv_min, pv)
                    self.pv_max = pv if self.pv_max is None else max(self.pv_max, pv)
                    self.pv_min_all = pv if self.pv_min_all is None else min(self.pv_min_all, pv)
                    self.pv_max_all = pv if self.pv_max_all is None else max(self.pv_max_all, pv)
                dd = info.get("drawdown")
                if isinstance(dd, (int, float)) and np.isfinite(dd):
                    self.dd_max = max(self.dd_max, float(dd))
                    self.dd_max_all = max(self.dd_max_all, float(dd))
                eto = info.get("executed_trades_opened")
                if isinstance(eto, (int, float)) and eto > 0:
                    self.enter_filled_seen = max(self.enter_filled_seen, int(eto))
            for entry in list(self.model.ep_info_buffer)[-64:]:
                try:
                    er, _ln, _t = entry
                    if isinstance(er, (int, float)):
                        self.ep_rewards.append(float(er))
                    if isinstance(_ln, (int, float)):
                        self.ep_lens.append(float(_ln))
                except (ValueError, TypeError):
                    continue  # jamais l'en-tête CSV ; entries numériques seules
            new_obs = self.locals.get("new_obs")
            if new_obs is not None and self.num_timesteps % 50 == 0:
                import torch as th
                from stable_baselines3.common.utils import obs_as_tensor
                with th.no_grad():
                    dist = self.model.policy.get_distribution(
                        obs_as_tensor(new_obs, self.model.device))
                    self.entropy.append(float(dist.entropy().mean().item()))
                    # SONDE ARGMAX : intention déterministe (argmax), 1 sondage
                    # tous les 50 pas. Alerte = MÊME intention > 10 000 pas
                    # consécutifs (200 sondages) → RUN ARRÊTÉ avec erreur
                    # explicite — couvre HOLD-lock ET WAIT-lock (l'ancienne
                    # sonde WAIT>99% était aveugle au HOLD).
                    try:
                        _torch_dist = getattr(dist.distribution, "distribution",
                                              dist.distribution)
                        if isinstance(_torch_dist, (list, tuple)):
                            # MultiCategorical (N actifs) : intention de l'actif 0
                            _torch_dist = _torch_dist[0]
                        _proba = (_torch_dist.logits if hasattr(_torch_dist, "logits")
                                  else _torch_dist.probs)
                        _am = int(th.argmax(_proba, dim=-1).reshape(-1)[0].item())
                        self.argmax_hist_win[_am] += 1
                        self.argmax_hist_all[_am] += 1
                        if _am == self.argmax_last:
                            self.argmax_streak += 1
                        else:
                            self.argmax_last = _am
                            self.argmax_streak = 1
                        if self.argmax_streak >= 200:
                            raise RuntimeError(
                                f"ARGMAX_LOCK: intention {self.argmax_last} = "
                                f"argmax sur {self.argmax_streak * 50} pas "
                                f"consécutifs — politique effondrée, run "
                                f"arrêté (instruction n°3, sonde argmax)")
                    except RuntimeError:
                        raise
                    except Exception as _pe:
                        self.argmax_probe_errors += 1
                        self.argmax_probe_err_last = (
                            f"{type(_pe).__name__}: {_pe}"[:200])
            hist = getattr(self.model.logger, "history", {}) or {}
            evl = hist.get("explained_variance") or []
            if evl:
                _ev_last = evl[-1]
                ev_val = _ev_last[1] if isinstance(_ev_last, (tuple, list)) else _ev_last
                self.ev.append(float(ev_val))
            if self.num_timesteps >= self.next_eval:
                o = self.model.env
                while hasattr(o, "envs") and not hasattr(o, "action_pipeline_counts"):
                    o = o.envs[0]      # DummyVecEnv → Monitor/env réel
                while hasattr(o, "env") and not hasattr(o, "action_pipeline_counts"):
                    o = o.env  #unwrap Monitor/Monitor → env réel avec compteurs
                counts = getattr(o, "action_pipeline_counts", {}) or {}
                m = self.snapshot(int(self.model.num_timesteps), counts,
                                  time.time() - t0)
                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps(m) + "\n")
                print(json.dumps(m), flush=True)
                if m.get("action_pct", {}).get(0, 0) > 99.0:
                    self.n_wait_heavy += 1
                # ── PORTE ~20k PAS (instruction n°3) ────────────────────
                # Une seule porte violée → STOP immédiat + diagnostic.
                # On ne brûle plus 12 h de CPU sur un run mort.
                _gate_step = int(self.model.num_timesteps)
                if _gate_step >= 20000 and not self.gate20k_checked:
                    self.gate20k_checked = True
                    _enter_cum = int(m.get("trades_total_env") or 0)
                    _am_n = sum(self.argmax_hist_all.values())
                    _am_max = (100.0 * max(self.argmax_hist_all.values()) / _am_n
                               if _am_n else 0.0)
                    _pv_mobile = (self.pv_max_all or 0.0) - (self.pv_min_all
                                 if self.pv_min_all is not None else 1e18) > 1e-6
                    _fails = []
                    if _enter_cum == 0 and self.enter_filled_seen == 0:
                        _fails.append(
                            f"ENTER exécuté = 0 (router cum={_enter_cum}, "
                            f"fills info={self.enter_filled_seen})")
                    if _am_n == 0:
                        _fails.append("sonde argmax inopérante (0 échantillon)")
                    elif self.argmax_hist_all.get(2, 0) / max(1, _am_n) > 0.995:
                        _fails.append(
                            f"argmax HOLD {100.0*self.argmax_hist_all[2]/_am_n:.2f}%"
                            f" > 99.5% (hist {self.argmax_hist_all})")
                    if not _pv_mobile:
                        _fails.append("equity figée depuis le début")
                    if self.pv_baseline:
                        _dd_struct = 1.0 - (self.pv_min_all
                                            if self.pv_min_all is not None
                                            else self.pv_baseline) / self.pv_baseline
                    else:
                        _dd_struct = 0.0
                    if _dd_struct > 0.30:
                        _fails.append(
                            f"drawdown structurel {_dd_struct:.1%} > 30% "
                            f"(pv_min_all={self.pv_min_all}, baseline={self.pv_baseline})")
                    if _fails:
                        raise RuntimeError(
                            f"GATE20K VIOLÉE à step {_gate_step}: " + " | ".join(_fails))
                    if _am_max > 99.5:
                        print(f"[ALERT_ARGMAX] argmax {max(self.argmax_hist_all, key=self.argmax_hist_all.get)}"
                              f"={_am_max:.2f}% depuis le début — suivi renforcé "
                              f"(hist {self.argmax_hist_all})", flush=True)
                    print(f"[GATE20K] PASS step {_gate_step} | enter_cum={_enter_cum} "
                          f"| argmax_max={_am_max:.2f}% | pv=[{self.pv_min_all}, "
                          f"{self.pv_max_all}] | dd_struct={_dd_struct:.1%}",
                          flush=True)
                self.reset()
                self.next_eval += self.eval_every
            if self.num_timesteps >= self.next_ckpt:
                path = out_dir / f"ppo500k_step_{int(self.model.num_timesteps)}"
                self.model.save(str(path))
                sig = sha256_of(str(path) + ".zip")
                report["ckpt_lst"].append(
                    {"step": int(self.model.num_timesteps), "sha256": sig})
                print(f"[ckpt] {int(self.model.num_timesteps)} sha={sig}", flush=True)
                self.next_ckpt += self.ckpt_every
            return True

    try:
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor

        torch.set_num_threads(int(os.environ.get("ADAN_PPO_TORCH_THREADS", "4")))
        base_env = build_env(s1_path)
        env = Monitor(base_env, str(out_dir))

        # PREUVE branchement System One : clé obs présente + série non constante
        report["s1_obs_key_present"] = "s1_plan_scores" in env.observation_space.spaces
        if s1_path:
            obs, _ = env.reset(seed=args.seed)
            series = []
            for _ in range(50):
                a = env.action_space.sample()
                obs, _r, term, trunc, _info = env.step(a)
                if isinstance(obs, dict) and "s1_plan_scores" in obs:
                    series.append(obs["s1_plan_scores"].copy())
                if term or trunc:
                    obs, _ = env.reset(seed=args.seed + 7)
            if series:
                arr = np.stack(series)
                report["s1_obs_shape"] = list(arr.shape[-1:]) if arr.ndim == 2 else list(arr.shape[1:])
                report["s1_obs_non_constant"] = bool(
                    arr.reshape(len(series), -1).std(axis=0).sum() > 1e-9)
        if s1_path and not report.get("s1_obs_non_constant"):
            raise SystemExit(
                "Branchement System One non prouvé (obs s1_plan_scores absente "
                "ou constante) — l'entraînement est REFUSÉ : ne pas présenter "
                "un 500k sans branchement comme celui qui est demandé")

        cb = TrainMetrics(args.eval_every, args.ckpt_every)
        model = None
        if args.resume:
            prior = sorted(out_dir.glob("ppo500k_step_*.zip"),
                           key=lambda p: int(p.stem.split("_")[-1]))
            if prior:
                model = PPO.load(str(prior[-1]), env=env)
                print(f"[resume] {prior[-1]} @ {model.num_timesteps}", flush=True)
        if model is None:
            model = PPO("MultiInputPolicy", env, seed=args.seed, verbose=0,
                        n_steps=args.n_steps, batch_size=args.batch_size,
                        learning_rate=args.lr, ent_coef=args.ent_coef,
                        device="cpu")
        report["hyperparams"] = {
            "ent_coef": args.ent_coef,
            "capital_tiers_sizing": bool(args.capital_tiers_sizing),
            "lr": args.lr, "n_steps": args.n_steps, "batch_size": args.batch_size,
            "sizing_formula": "N = min(risk_per_trade_pct*equity/sl_pct, "
                              "max_position_size_pct*equity) — ENGAGÉ≠RISQUÉ",
        }
        while model.num_timesteps < args.steps:
            model.learn(total_timesteps=model.num_timesteps + args.n_steps,
                        callback=cb, reset_num_timesteps=False)
        done_t = int(model.num_timesteps)
        report["num_timesteps_at_end"] = done_t
        report["target_timesteps"] = int(args.steps)
        report["exact_count_verified"] = bool(done_t == args.steps)
        if "ppo500k_step_500000" not in [f.stem for f in out_dir.glob("*.zip")]:
            model.save(str(out_dir / f"ppo500k_step_{done_t}"))
            report["ckpt_lst"].append(
                {"step": done_t,
                 "sha256": sha256_of(str(out_dir / f"ppo500k_step_{done_t}.zip"))})
        counts_env = getattr(base_env, "action_pipeline_counts", {}) or {}
        report["env_action_pipeline_counts"] = {k: int(v) for k, v in counts_env.items()}
        report["wall_s"] = round(time.time() - t0, 1)
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception as exc:
        report["num_timesteps_at_end"] = None
        report["error"] = f"{type(exc).__name__}: {exc}"
        (REPO / "data" / "observability" / "ppo500k_last_error.json").write_text(
            json.dumps(report, indent=1))
        import traceback
        report["traceback"] = traceback.format_exc()[-4000:]
        (out_dir / "report_failed.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))
        return 1

    if not args.skip_reload_proof:
        try:
            final_zip = str(out_dir / f"ppo500k_step_{done_t}.zip")
            proof = replay_final_in_new_process(final_zip, s1_path, n=400,
                                                seed=args.seed)
            report["reload_proof"] = {
                "intent_counts": proof.get("intent_counts"),
                "executed_trades_opened": proof.get("executed_trades_opened"),
                "four_decision_types_present":
                    all((proof.get("intent_counts") or {}).get(k, 0) > 0
                        for k in (0, 1, 2, 3)),
            }
        except Exception as exc:
            report["error"] = f"reload_proof_failed: {type(exc).__name__}: {exc}"

    half = out_dir / f"ppo500k_step_{done_t}.zip"
    report.pop("traceback", None)
    (out_dir / f"report_{done_t}.json").write_text(json.dumps(report, indent=1))
    (REPO / "data" / "observability" / f"ppo500k_report_{done_t}.json").write_text(
        json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in
                      ("num_timesteps_at_end", "exact_count_verified", "wall_s",
                       "reload_proof", "error", "env_action_pipeline_counts")
                      if k in report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
