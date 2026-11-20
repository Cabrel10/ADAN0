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
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque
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


def build_env(s1_scores_path, split="train"):
    """Env réel avec la clé s1_plan_scores si fournie.

    split="train" (défaut) : TRAIN 2017-2021 aligné (§15) ;
    split="val" : VAL 2022-2023 alignée (reconstruite du featured parquet,
    sha consigné) + table s1_val — pour l'éval VAL de fin de run.
    """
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
        "worker_id": 0, "data_split": split, "data_split_override": split,
        "timeframes": ["5m", "1h", "4h"], "assets": ["BTCUSDT"],
        "quiet": True, "env_seed": 1729,
        "s1_scores_path": s1_scores_path or "",
        # OPT-IN sizing contractuel (barème 5 paliers, ENGAGÉ≠RISQUÉ) :
        # False → mode OFF bit-exact (S1–S16) ; True → N=min(R/d, plafond).
        # Passé via ADAN_CAPITAL_TIERS_SIZING pour survivre au processus NEUF
        # du reload-final (preuve greedy dans les mêmes conditions).
        "capital_tiers": bool(os.environ.get("ADAN_CAPITAL_TIERS_SIZING")),
        # INSTRUCTION N°5 (thèse spot 48h) : fenêtre de trade = horizon du
        # plan (576 pas = 48 h) au lieu du kill profil scalper (20 pas).
        # ADAN_THESIS_48H pour survivre au processus NEUF du reload-final.
        "plan_window_thesis": bool(os.environ.get("ADAN_THESIS_48H")),
    })
    data = ChunkedDataLoader(config=cfg, worker_config=wc, worker_id=0).load_chunk(0)
    return MultiAssetChunkedEnv(data=data, config=cfg, worker_config=wc,
                                worker_id=0, live_mode=False)


def _read_initial_capital() -> float:
    """Ancre G4 = sandbox.initial_capital de la config GELÉE (20,50 $).

    PAS la première éval observée (20,43 $) — instruction n°4 : l'ancre
    vient de la config, pas d'une mesure.
    """
    try:
        import yaml
        cfg = yaml.safe_load(open(Path(WORKTREE) / "config" / "config.yaml"))
        return float(cfg.get("sandbox", {}).get("initial_capital", 20.50))
    except Exception:
        return 20.50


def replay_final_in_new_process(ckpt, s1_scores_path, n=400, seed=1729,
                                split="train"):
    """Processus NEUF : PPO.load du checkpoint final, rollout déterministe
    TRAIN (ou VAL avec split="val"), comptage WAIT/ENTER/HOLD/EXIT."""
    code = f"""
import sys, json, os, numpy as np
os.environ["ADAN_MTM_REWARD"] = "1"
os.environ["ADAN_TRAINING_SILENT"] = "1"
sys.path.insert(0, {WORKTREE!r} + "/src")
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
import run_ppo_train as rpt
env = rpt.build_env({s1_scores_path!r}, split={split!r})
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


def critic_diagnostics_rollout(model, env, steps=512, gamma=0.998,
                               seed=1729, n_bins=10, policy="critic_policy",
                               min_nonzero_frac=0.05, checkpoint_step=None,
                               split="val"):
    """§7 — mesure du critic sur un env dédié, avec coverage et policy séparés.

    ``masked_random`` est uniquement un coverage probe. ``critic_policy``
    échantillonne la distribution stochastique PPO conditionnée par le masque
    et constitue le seul échantillon admissible pour C6.
    """
    import numpy as np
    from adan_trading_bot.evaluation.critic_diagnostics import (
        critic_report_from_trajectory,
        critic_reliability_verdict,
    )
    values, rewards, dones = [], [], []
    actions_taken = {0: 0, 1: 0, 2: 0, 3: 0}
    n_resets = 0
    rng = np.random.default_rng(int(seed))
    policy_rng = None
    try:
        import torch as th
        obs, _ = env.reset(seed=seed)
        for _ in range(int(steps)):
            # `obs_to_tensor` (et PAS `obs_as_tensor`) : seule cette voie
            # ajoute la dimension de batch attendue par les extracteurs
            # Dict (sans elle : « Dimension out of range ... got 1 »).
            obs_t, _vec = model.policy.obs_to_tensor(obs)
            with th.no_grad():
                v = model.policy.predict_values(obs_t)
            values.append(float(np.asarray(v.detach().cpu().numpy()).reshape(-1)[0]))
            mask = np.asarray(env.action_masks(), dtype=np.int8).reshape(-1)
            allowed = np.flatnonzero(mask > 0)
            if not allowed.size:
                raise RuntimeError("action mask has no valid actions")
            if policy == "masked_random":
                a = int(rng.choice(allowed))
            elif policy == "critic_policy":
                with th.no_grad():
                    distribution = model.policy.get_distribution(
                        obs_t).distribution
                    if len(distribution) != 1:
                        raise ValueError("expected one categorical action head")
                    probs = distribution[0].probs.reshape(-1)
                    action_mask = th.as_tensor(mask > 0, device=probs.device)
                    if probs.numel() != action_mask.numel():
                        raise ValueError(
                            "policy action dimension and mask differ")
                    probs = probs * action_mask
                    mass = probs.sum()
                    if not bool(th.isfinite(mass)) or float(mass) <= 0.0:
                        raise RuntimeError(
                            "policy assigns no probability to valid actions")
                    if policy_rng is None:
                        policy_rng = th.Generator(device=probs.device)
                        policy_rng.manual_seed(int(seed))
                    a = int(th.multinomial(
                        probs / mass, 1, generator=policy_rng).item())
            else:
                raise ValueError(f"unknown critic diagnostic policy: {policy}")
            action = np.asarray([a], dtype=np.int64)
            actions_taken[a] += 1
            obs, r, term, trunc, _info = env.step(action)
            rewards.append(float(r))
            dones.append(bool(term or trunc))
            if term or trunc:
                n_resets += 1
                obs, _ = env.reset(seed=seed)
        arr_r = np.asarray(rewards, dtype=np.float64)
        n_nonzero = int(np.count_nonzero(np.abs(arr_r) > 1e-12))
        frac_nonzero = (n_nonzero / arr_r.size) if arr_r.size else 0.0
        last_bootstrap = 0.0
        if values and not dones[-1]:
            next_obs_t, _vec = model.policy.obs_to_tensor(obs)
            with th.no_grad():
                next_value = model.policy.predict_values(next_obs_t)
            last_bootstrap = float(
                np.asarray(next_value.detach().cpu().numpy()).reshape(-1)[0])
        diag = critic_report_from_trajectory(values, rewards, dones,
                                             float(gamma),
                                             last_bootstrap=last_bootstrap,
                                             n_bins=n_bins)
        out = diag.as_dict()
        out.update({
            "steps": len(values), "n_resets": n_resets,
            "gamma": float(gamma), "seed": int(seed), "policy": policy,
            "sampling": ("uniform_under_mask" if policy == "masked_random"
                         else "ppo_stochastic_distribution_conditioned_on_mask"),
            "checkpoint_step": checkpoint_step,
            "checkpoint": f"in_memory_step_{checkpoint_step}",
            "mdp_version": "v4",
            "split": split,
            "n_nonzero_rewards": n_nonzero,
            "nonzero_reward_frac": round(frac_nonzero, 6),
            "reward_std": float(np.std(arr_r)) if arr_r.size else 0.0,
            "n_degenerate_observations_dropped": 0,
            "actions_taken": actions_taken,
            # Une trajectoire sans signal n'est PAS un verdict sur le critic.
            "degenerate": bool(frac_nonzero < float(min_nonzero_frac)
                               or diag.degenerate_targets),
            "error": None,
        })
        if policy == "critic_policy":
            out["c6_verdict"] = critic_reliability_verdict(out)
        return out
    except Exception as exc:  # pragma: no cover - défensif
        return {
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "steps": len(values), "n": len(values), "n_total": len(values),
            "n_dropped": 0, "n_degenerate_observations_dropped": 0,
            "policy": policy, "seed": int(seed), "split": split,
            "mdp_version": "v4", "checkpoint_step": checkpoint_step,
            "checkpoint": f"in_memory_step_{checkpoint_step}",
            "degenerate": True,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500000)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--n-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=125)
    ap.add_argument("--lr", type=float, default=3e-4)
    # MANDAT PATRON (point 1-2, relance 48h) : horizon trade = 576 pas →
    # gamma 0.998 (0.99 par défaut SB3 ≈ horizon effectif 100 pas = 8 h,
    # incohérent avec un trade de 576 pas), gae_lambda 0.95, n_steps ≥ 2048.
    # Contrainte 500k EXACTES : n_steps doit diviser 500 000 → 2500 retenu
    # (≥ 2048, 500 000 = 2500 × 200 rollouts, batch 125 divise 2500).
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--n-epochs", type=int, default=10)
    ap.add_argument("--ent-coef", type=float, default=0.01,
                    help="Coefficient d'entropie PPO (instruction n°3 : 0.01 "
                         "constant — l'entropie stochastique seule ne prouve "
                         "rien, c'est l'argmax qui est surveillé)")
    ap.add_argument("--capital-tiers-sizing", action="store_true",
                    help="Sizing contractuel capital_tiers (ENGAGÉ≠RISQUÉ, "
                         "N = min(R/d, plafond×equity)) dans l'env. "
                         "Sans ce drapeau : comportement OFF bit-exact S1–S16.")
    ap.add_argument("--thesis-48h", action="store_true",
                    help="INSTRUCTION N°5 : fenêtre de trade = horizon plan "
                         "576 pas (48h) au lieu du kill profil scalper "
                         "(20 pas) — ENTER plan-gated, long-only.")
    ap.add_argument("--ckpt-every", type=int, default=50000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--critic-diag-steps", type=int, default=0,
                    help="§7 : deux rollouts bornés (coverage et policy PPO, "
                         "VAL) à chaque éval pour mesurer EV + calibration. "
                         "0 = OFF "
                         "(aucun coût, comportement inchangé).")
    ap.add_argument("--critic-diag-split", default="val",
                    help="split de l'env dédié au diagnostic critic (jamais "
                         "l'env d'entraînement)")
    ap.add_argument("--critic-diag-bins", type=int, default=10)
    ap.add_argument("--s1-scores", default=os.environ.get("S1_SCORES_PATH", ""))
    ap.add_argument("--s1-scores-val", default=os.environ.get(
        "S1_SCORES_VAL_PATH", "data/s1_scores/s1_val_s2718.npz"),
        help="Table S1 VAL (checkpoint scellé, split val 2022-2023) pour "
             "l'éval VAL de fin de run (désactivé si chemin absent)")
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
    if args.thesis_48h:
        os.environ["ADAN_THESIS_48H"] = "1"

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
        # ── CRITÈRES DE SUCCÈS PRÉ-ENREGISTRÉS (instruction n°4 §4) ──────
        # Run d'APPRENTISSAGE, pas de rentabilité. Consigné AVANT lancement —
        # aucune rationalisation post-hoc.
        "success_criteria": {
            "steps_exact_500000_exit0": True,
            "all_gates_green_G1_G6": True,
            "reload_new_process_4_intents_proof": True,
            "val_eval_produced": True,
            "no_argmax_collapse": True,
            "enter_trajectory_documented": True,
            "NOT_success": ["rentabilité", "equity>25$", "drawdown borné — "
                            "le mur de frais rend la dérive HOLD optimale "
                            "dans le jeu de la thèse ; la valeur du run = "
                            "l'artefact politique + les données"],
        },
    }

    # ── INSTRUCTION N°4/N°5 : portes CONTINUES G1–G6 ─────────────────────
    # Ancres: capital initial config (gelée) 20.50 $; fenêtre glissante 10k.
    INITIAL_CAPITAL = 20.50
    G4_FLOOR = 0.50 * INITIAL_CAPITAL   # 10.25 $ — inatteignable si kill
    # −40 % + BANKRUPT 11.50 $ fonctionnent (calibrage consigné dev.md §14).
    GATE_WINDOW = 10000
    # ── G6 v3 (instr. n°8) — règle ÉCRITE AVANT le run ──────────────────
    G6_MIN_TRADES = 20          # sous ce compte : INSUFFICIENT_SAMPLE
    G6_ALERT_FROM = 100_000     # 100k : ALERTE seulement (jamais de stop)
    G6_BLOCK_FROM = 250_000     # 250k : BLOQUANTE (argmax < 50 pas)
    G6_BLOCK_ARGMAX_STEPS = 50  # médiane argmax < 50 pas → échec de thèse
    G6_ALERT_ARGMAX_STEPS = 12  # alerte 100k : argmax < 12 pas ET 0 TP/SL
    FEE_WALL_ALERT_STEPS = 20   # critère patron : échantillonné < 20 pas
    THESIS_HORIZON_STEPS = 576  # 48 h — la fenêtre contractuelle
    DISK_MIN_FREE_GB = 2.0

    class TrainMetrics(BaseCallback):
        """Métriques + portes continues à CHAQUE éval (instruction n°4 §2).

        G1 ENTER>0 (fenêtre 10k avec plans actifs) ; G2 argmax <99,5 % ;
        G3 equity mobile ; G4 intégrité mécanisme (min equity ≥ 50 % du
        capital config) ; G5 disque ≥ 2 Go ; G6 thèse 48h (holding).
        Une seule porte violée → STOP immédiat + diagnostic.
        """

        def __init__(self, eval_every, ckpt_every, initial_capital=None,
                     ent0=0.01, steps_total=500000, critic_diag_steps=0,
                     critic_env_factory=None, critic_diag_gamma=0.998,
                     critic_diag_bins=10, critic_diag_split="val"):
            super().__init__()
            self.eval_every = eval_every
            self.ckpt_every = ckpt_every
            self.ent0 = float(ent0)          # décroissance ent_coef (instr. n°6)
            self.steps_total = max(1, int(steps_total))
            # ── §7 : diagnostic critic (OFF par défaut) ──
            self.critic_diag_steps = int(critic_diag_steps or 0)
            self.critic_env_factory = critic_env_factory
            self.critic_diag_gamma = float(critic_diag_gamma)
            self.critic_diag_bins = int(critic_diag_bins)
            self.critic_diag_split = str(critic_diag_split)
            self._coverage_env = None
            self._critic_env = None
            self.next_eval, self.next_ckpt = eval_every, ckpt_every
            self.ep_rewards, self.ep_lens = [], []
            self.entropy, self.ev = [], []
            self.action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            self.pv_min = self.pv_max = None
            self.dd_max = 0.0
            self.n_wait_heavy = 0
            self.initial_capital = float(
                initial_capital if initial_capital else INITIAL_CAPITAL)
            self.g4_floor = 0.50 * self.initial_capital
            # SONDE ARGMAX (instruction n°3) : l'entropie stochastique ne prouve
            # rien — c'est l'argmax déterministe qui définissait le HOLD-lock.
            self.argmax_last = None
            self.argmax_streak = 0
            self.argmax_hist_win = {0: 0, 1: 0, 2: 0, 3: 0}
            self.argmax_samples = deque()   # (step, intent) — fenêtre glissante G2
            self.argmax_hist_all = {0: 0, 1: 0, 2: 0, 3: 0}
            self.argmax_probe_errors = 0
            self.argmax_probe_err_last = None
            # HISTORIQUE ARGMAX COMPLET (instr. n°6, G6 classifiée) :
            # (step, intent) de chaque pas sondé — pour la médiane de holding
            # argmax par trade (premier EXIT argmax pendant le trade).
            self.argmax_hist_full = []
            # Cumuls jamais réinitialisés (ancre = capital config, PAS 1re éval)
            self.pv_min_all = self.pv_max_all = None
            self.dd_max_all = 0.0
            self.pv_gt22_count = 0
            # Fenêtre glissante : (step, enter_cum, plans_cum, opens_cum,
            # kill_cum, life_cum, pv_min, pv_max)
            self.hist = deque()
            # Instr. n°9 : snapshots sélectivité (fenêtre = cum − snapshot).
            self._sel_base_hist = None
            self._sel_base_open = None
            self.trades_read = 0            # drain de _closed_trades_global
            self.trades = []                # dicts duration_h/reason/pnl/tier/step
            self.term_events = deque(maxlen=200)  # (step, termination_reason)
            self.gate_fails = 0

        def snapshot(self, step, env_counts, wall, extra):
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
            metrics.update(extra)
            return metrics

        def reset(self):
            self.ep_rewards, self.ep_lens, self.entropy, self.ev = [], [], [], []
            self.action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
            self.pv_min = self.pv_max = None
            self.dd_max = 0.0
            self.argmax_hist_win = {0: 0, 1: 0, 2: 0, 3: 0}

        def _window(self, step):
            """Retire les entrées plus vieilles que la fenêtre, renvoie la base."""
            while len(self.hist) > 1 and self.hist[1][0] <= step - GATE_WINDOW:
                self.hist.popleft()
            while (len(self.argmax_samples) > 1
                   and self.argmax_samples[1][0] <= step - GATE_WINDOW):
                self.argmax_samples.popleft()
            return self.hist[0] if self.hist else None

        def _on_step(self):
            # INSTR. N°6 §2a : décroissance LINÉAIRE ent_coef (0,01 → 0,002
            # sur steps_total). SB3 lit self.ent_coef à CHAQUE update
            # (ppo.py train() : loss += self.ent_coef * entropy_loss) —
            # la mutation par pas est donc effective au rollout suivant.
            try:
                self.model.ent_coef = max(
                    0.002, self.ent0 - 0.008 * self.num_timesteps
                    / self.steps_total)
            except Exception:
                pass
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
                    self.pv_min = pv if self.pv_min is None else min(self.pv_min, pv)
                    self.pv_max = pv if self.pv_max is None else max(self.pv_max, pv)
                    self.pv_min_all = pv if self.pv_min_all is None else min(self.pv_min_all, pv)
                    self.pv_max_all = pv if self.pv_max_all is None else max(self.pv_max_all, pv)
                    if pv > 22.0:  # instruction patron : comptage equity > 22 $
                        self.pv_gt22_count += 1
                dd = info.get("drawdown")
                if isinstance(dd, (int, float)) and np.isfinite(dd):
                    self.dd_max = max(self.dd_max, float(dd))
                    self.dd_max_all = max(self.dd_max_all, float(dd))
                _tr = info.get("termination_reason")
                if _tr:
                    self.term_events.append(
                        (int(self.num_timesteps), str(_tr)))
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
                        self.argmax_samples.append(
                            (int(self.num_timesteps), _am))  # fenêtre G2
                        self.argmax_hist_full.append(
                            (int(self.num_timesteps), _am))  # G6 classifiée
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
                step = int(self.model.num_timesteps)
                # ── Drain du registre global des clôtures (G6 / rapport) ──
                _ct = list(getattr(o, "_closed_trades_global", []) or [])
                while self.trades_read < len(_ct):
                    self.trades.append(_ct[self.trades_read])
                    self.trades_read += 1
                # ── Cumuls env pour fenêtres glissantes ──
                enter_cum = int(counts.get("enter_executed", 0))
                plans_cum = int(getattr(o, "_plan_active_steps_total", 0) or 0)
                opens_cum = int(getattr(o, "_opens_total", 0) or 0)
                kill_cum = int(getattr(o, "_kill_count", 0) or 0)
                life_cum = int(getattr(getattr(o, "portfolio_manager", None),
                                       "portfolio_lifetime_id", 0) or 0)
                _pv_base = self.hist[0] if self.hist else None
                _cur = (step, enter_cum, plans_cum, opens_cum, kill_cum,
                        life_cum,
                        self.pv_min if self.pv_min is not None else 1e18,
                        self.pv_max if self.pv_max is not None else -1e18)
                self.hist.append(_cur)
                base = self._window(step)
                _w_enter = _w_plans = _w_opens = _w_kills = _w_life = 0
                _w_pvmin, _w_pvmax = 1e18, -1e18
                if base is not None:
                    _w_enter = enter_cum - base[1]
                    _w_plans = plans_cum - base[2]
                    _w_opens = opens_cum - base[3]
                    _w_kills = kill_cum - base[4]
                    _w_life = life_cum - base[5]
                for _h in list(self.hist):
                    _w_pvmin = min(_w_pvmin, _h[6])
                    _w_pvmax = max(_w_pvmax, _h[7])
                # ── Trades fermés : EV/trade (20k) + holding (G6) + tiers ──
                _pnls_20k = [t["pnl"] for t in self.trades
                             if t.get("step", 1 << 60) <= 20000]
                _durs = [t["duration_h"] for t in self.trades
                         if t.get("duration_h") is not None]
                _med_h = float(np.median(_durs)) if _durs else None
                _frac48 = (float(np.mean([d >= 48.0 for d in _durs]))
                           if _durs else None)
                _tier_counts = dict(getattr(o, "_trade_tier_counts", {}) or {})
                # ── G6 CLASSIFIÉE (instr. n°6 §2b) : médiane de holding
                # ARGMAX — premier pas où l'argmax est EXIT (intent 3)
                # pendant le trade ; sinon close du trade. Mesure la
                # PATIENCE de la politique gourmande, hors bruit
                # d'échantillonnage entropique.
                try:
                    _am_steps = np.array([s for s, _ in self.argmax_hist_full],
                                         dtype=np.int64)
                    _am_ints = np.array([a for _, a in self.argmax_hist_full],
                                        dtype=np.int64)
                except Exception:
                    _am_steps = _am_ints = None
                # INSTR. N°8 — sonde G6 v3 : ARGMAX DUR, censure à droite.
                #   Observé    : EXIT argmax pendant [open, close) → durée
                #                = premier EXIT argmax − open.
                #   Censuré    : aucun EXIT argmax dans la fenêtre → la
                #                durée vaut AU MOINS (close − open) — on ne
                #                l'emprunte JAMAIS à la clôture échantillonnée
                #                (défaut v2 corrigé) ; elle alimente
                #                holding_argmax_censored_n seulement.
                _amdurs = []          # durées OBSERVÉES (EXIT argmax)
                _am_cens = 0          # trades censurés à droite
                if _am_steps is not None and _am_steps.size:
                    for t in self.trades:
                        _os_, _cs_ = t.get("open_step"), t.get("step")
                        if _os_ is None or _cs_ is None or _cs_ <= _os_:
                            continue
                        _lo = int(np.searchsorted(_am_steps, _os_))
                        _hi = int(np.searchsorted(_am_steps, _cs_,
                                                  side="right"))
                        _idx = np.flatnonzero(_am_ints[_lo:_hi] == 3)
                        if _idx.size:
                            _amdurs.append(
                                (int(_am_steps[_lo + int(_idx[0])]) - _os_)
                                * 5.0 / 60.0)
                        else:
                            _am_cens += 1
                _am_med_h = float(np.median(_amdurs)) if _amdurs else None
                # ── EV par quartile de p_tp (patron : le seul graphique
                # qui compte — la politique apprend-elle à n'entrer que
                # quand le score S1 implique une EV conditionnelle > 0 ?)
                _ptp_arr = [t.get("p_tp_first") for t in self.trades
                            if t.get("p_tp_first") is not None]
                _evq = None
                if len(_ptp_arr) >= 8:
                    _pnl_ptp = [t["pnl"] for t in self.trades
                                if t.get("p_tp_first") is not None]
                    _q = np.quantile(np.asarray(_ptp_arr), [0.25, 0.5, 0.75])
                    _evq = {}
                    for _nm, _lo_, _hi_ in (("q1", None, float(_q[0])),
                                            ("q2", float(_q[0]), float(_q[1])),
                                            ("q3", float(_q[1]), float(_q[2])),
                                            ("q4", float(_q[2]), None)):
                        _sel = [p for p, v in zip(_pnl_ptp, _ptp_arr)
                                if (_lo_ is None or v >= _lo_)
                                and (_hi_ is None or v < _hi_)]
                        _evq[_nm] = {"n": len(_sel),
                                     "ev": (float(np.mean(_sel))
                                            if _sel else None)}
                # ── INSTR. n°9 : SÉLECTIVITÉ — les entrées se concentrent-
                # elles sur les plans à haut p_tp ? Bornes de quartiles
                # gélées sur la POPULATION TRAIN (env) ; lift_q4 = part des
                # entrées (opens) en q4 ÷ part des plans ACTIFS en q4
                # (> 1 = gradient de sélection naissant ; ≈ 1 = entrées non
                # discriminantes ; le silence trivial est exclu par G1).
                _hist = getattr(o, "_plan_active_ptp_hist", None) or {}
                _obq = getattr(o, "_opened_by_quartile_cum", None) or {}
                _edges = getattr(o, "_plan_ptp_quartile_edges", None)
                _sel = {"entered_by_quartile": None, "lift_q4": None,
                        "p_tp_median_entered": None, "n_entered": 0}
                if _edges and _hist and _obq:
                    _a_tot = sum(_hist.values()) or 1
                    _o_tot = sum(_obq.values())
                    _ha = self._sel_base_hist or {"q1": 0, "q2": 0,
                                                  "q3": 0, "q4": 0}
                    _oa = self._sel_base_open or {"q1": 0, "q2": 0,
                                                  "q3": 0, "q4": 0}
                    _wa = {k: max(0, _hist.get(k, 0) - _ha.get(k, 0))
                           for k in ("q1", "q2", "q3", "q4")}
                    _wo = {k: max(0, _obq.get(k, 0) - _oa.get(k, 0))
                           for k in ("q1", "q2", "q3", "q4")}
                    _wa_tot = sum(_wa.values()) or 1
                    _wo_tot = sum(_wo.values())
                    _shares = {k: round(_wo[k] / _wo_tot, 4)
                               if _wo_tot else None
                               for k in ("q1", "q2", "q3", "q4")}
                    _lift_q4 = None
                    if _wo_tot and _wa.get("q4", 0) > 0:
                        _lift_q4 = round(
                            (_wo["q4"] / _wo_tot)
                            / (_wa["q4"] / _wa_tot), 4)
                    _w_cl = [t.get("p_tp_first") for t in self.trades
                             if t.get("step", 0) > (base[0] if base else 0)
                             and t.get("p_tp_first") is not None]
                    _sel = {
                        "entered_by_quartile": _shares,
                        "entered_by_quartile_n": _wo,
                        "active_by_quartile_n": _wa,
                        "lift_q4": _lift_q4,
                        "p_tp_median_entered": (
                            float(np.median(_w_cl)) if _w_cl else None),
                        "n_entered": _wo_tot,
                        "p_tp_quartile_edges": [round(float(e), 6)
                                                for e in _edges],
                    }
                    self._sel_base_hist = dict(_hist)
                    self._sel_base_open = dict(_obq)
                elif not hasattr(self, "_sel_base_hist"):
                    self._sel_base_hist = dict(_hist) or None
                    self._sel_base_open = dict(_obq) or None
                # ── Classification G6 v3 (instr. n°8) — règle ÉCRITE AVANT
                # le run, AVANT l'écriture JSONL pour que la ligne porte le
                # flag même si la porte tire ensuite.
                #   ENV_HORIZON_INVALID : cap effectif != 576 en mode thèse
                #     (détecteur de régression — le fusible PM est revenu) ;
                #   INSUFFICIENT_SAMPLE : < G6_MIN_TRADES trades fermés ;
                #   POLICY_CHURN  : les DEUX politiques sortent tôt alors
                #     que l'env offre réellement les 48 h ;
                #   ENTROPY_CHURN : l'échantillonnée sort tôt, la
                #     déterministe conserve (argmax dur observé ≥ 24 h OU
                #     censuré = jamais d'EXIT argmax) ;
                # Chronologie : 100k ALERTE seulement (FEE_WALL_CHURN
                # échantillonné < 20 pas ; argmax < 12 pas ET zéro TP/SL
                # sur le dernier tiers) ; 250k BLOQUANTE (argmax < 50 pas) ;
                # 500k lecture finale. Aucun stop à 100k ni à 500k.
                _g6_flag = None
                _mh_eff = None
                try:
                    _mh_eff = o._effective_max_duration_steps()
                except Exception:
                    _mh_eff = None
                if args.thesis_48h and _mh_eff != THESIS_HORIZON_STEPS:
                    _g6_flag = "ENV_HORIZON_INVALID"
                    print(f"[G6] ENV_HORIZON_INVALID step {step}: cap "
                          f"effectif {_mh_eff} != {THESIS_HORIZON_STEPS} "
                          f"en mode thèse — horizon contractuel non offert, "
                          f"G6 non évaluable (régression fusible PM ?)",
                          flush=True)
                elif len(_durs) < G6_MIN_TRADES:
                    _g6_flag = "INSUFFICIENT_SAMPLE"
                elif step >= G6_ALERT_FROM:
                    _steps_per_h = 12.0
                    _med_steps = (_med_h * _steps_per_h) if _med_h is not None else None
                    _am_steps_med = (_am_med_h * _steps_per_h) if _am_med_h is not None else None
                    _greedy_patient = (
                        _am_med_h is None            # 100 % censuré : jamais d'EXIT argmax
                        or _am_med_h >= 24.0)
                    _sampled_early = _med_h is not None and _med_h < 24.0
                    if _sampled_early and not _greedy_patient:
                        _g6_flag = "POLICY_CHURN"
                    elif _sampled_early and _greedy_patient:
                        _g6_flag = "ENTROPY_CHURN"
                    # ── 250k : BLOQUANTE ──
                    if step >= G6_BLOCK_FROM and not _greedy_patient and (
                            _am_steps_med is None
                            or _am_steps_med < G6_BLOCK_ARGMAX_STEPS):
                        _fails.append(
                            f"G6 v3 250k BLOQUANT: médiane argmax "
                            f"{_am_med_h if _am_med_h is not None else 'n/a'} h "
                            f"(< {G6_BLOCK_ARGMAX_STEPS} pas) — la politique "
                            f"déterministe sort trop tôt: échec de thèse "
                            f"48h (diagnostic: reward MTM, coût de sortie, "
                            f"sélection des entrées)")
                    # ── 100k : ALERTE seulement ──
                    if step < G6_BLOCK_FROM:
                        if (_med_steps is not None
                                and _med_steps < FEE_WALL_ALERT_STEPS):
                            print(f"[G6] FEE_WALL_CHURN (alerte) step {step}: "
                                  f"médiane échantillonnée {_med_steps:.0f} "
                                  f"pas < {FEE_WALL_ALERT_STEPS} — churn "
                                  f"d'exécution sous frais (argmax: "
                                  f"{_am_med_h if _am_med_h is not None else 'censuré'} h)",
                                  flush=True)
                        _n3 = max(1, len(self.trades) // 3)
                        _tpsl_last3 = sum(
                            1 for t in self.trades[-_n3:]
                            if t.get("reason") in ("take_profit", "stop_loss"))
                        if (_am_steps_med is not None
                                and _am_steps_med < G6_ALERT_ARGMAX_STEPS
                                and _tpsl_last3 == 0):
                            print(f"[G6] ALERTE 100k step {step}: argmax "
                                  f"{_am_steps_med:.0f} pas < "
                                  f"{G6_ALERT_ARGMAX_STEPS} ET zéro TP/SL "
                                  f"sur le dernier tiers ({len(self.trades)} "
                                  f"trades) — pas de stop (instr. n°8)",
                                  flush=True)
                # ── Crêtes d'equity par épisode (instruction n°5) ──
                _crests = list(getattr(o, "_ep_pv_crests", []) or [])
                _ep_cur = float(getattr(o, "_ep_pv_max", 0.0) or 0.0)
                _crest_all = _crests + ([_ep_cur] if _ep_cur > 0 else [])
                _crest_gt25 = (float(np.mean([c > 25.0 for c in _crest_all]))
                               if _crest_all else 0.0)
                _crest_med = (float(np.median(_crest_all))
                              if _crest_all else None)
                extra = {
                    "equity_max": self.pv_max_all,
                    "n_pv_gt22": int(self.pv_gt22_count),
                    "ev_per_trade_20k": (float(np.mean(_pnls_20k))
                                         if _pnls_20k else None),
                    "trades_closed_n": len(self.trades),
                    "holding_median_h": _med_h,
                    "holding_frac_ge_48h": _frac48,
                    "holding_argmax_median_h": _am_med_h,
                    "holding_argmax_observed_n": len(_amdurs),
                    "holding_argmax_censored_n": _am_cens,
                    "max_hold_effective_steps": _mh_eff,
                    "g6_flag": _g6_flag,
                    "ent_coef_effective": float(
                        getattr(self.model, "ent_coef", self.ent0)),
                    "ev_by_p_tp_quartile": _evq,
                    "tier_counts": _tier_counts,
                    "opens_total": opens_cum,
                    "plan_active_steps": plans_cum,
                    "kills": kill_cum, "resets": life_cum,
                    "ep_crests_median": _crest_med,
                    "ep_crests_gt25_share": _crest_gt25,
                    "window_enter": _w_enter, "window_plans": _w_plans,
                    "window_opens": _w_opens,
                    # Instr. n°9 : sélectivité (lift_q4 vs quartiles
                    # POPULATION gélés ; entered_by_quartile par fenêtre).
                    "selectivity": _sel,
                }
                # ── §7 : critic (EV + calibration) sur env DÉDIÉ (VAL) ──
                # Jamais l'env d'entraînement : un rollout de diagnostic ne
                # doit pas perturber le buffer/épisode en cours. OFF par
                # défaut (critic_diag_steps = 0 → champ absent, run inchangé).
                if self.critic_diag_steps > 0 and self.critic_env_factory:
                    try:
                        if self._coverage_env is None:
                            self._coverage_env = self.critic_env_factory()
                        if self._critic_env is None:
                            self._critic_env = self.critic_env_factory()
                        extra["coverage_probe"] = critic_diagnostics_rollout(
                            self.model, self._coverage_env,
                            steps=self.critic_diag_steps,
                            gamma=self.critic_diag_gamma,
                            seed=1729, n_bins=self.critic_diag_bins,
                            policy="masked_random",
                            checkpoint_step=step,
                            split=self.critic_diag_split)
                        extra["critic_diag"] = critic_diagnostics_rollout(
                            self.model, self._critic_env,
                            steps=self.critic_diag_steps,
                            gamma=self.critic_diag_gamma,
                            seed=1729, n_bins=self.critic_diag_bins,
                            policy="critic_policy",
                            checkpoint_step=step,
                            split=self.critic_diag_split)
                    except Exception as _ce:  # pragma: no cover - défensif
                        extra["critic_diag"] = {
                            "error": f"{type(_ce).__name__}: {_ce}"[:300]}
                m = self.snapshot(step, counts, time.time() - t0, extra)
                with open(metrics_path, "a") as mf:
                    mf.write(json.dumps(m) + "\n")
                print(json.dumps(m), flush=True)
                if m.get("action_pct", {}).get(0, 0) > 99.0:
                    self.n_wait_heavy += 1
                # ── G2 v2 (instr. n°9, réécrite 16 nov AVANT tout run) ──
                # L'argmax n'est PAS la politique (STOP 55k = faux positif :
                # distribution diffuse, HOLD = mode de queue ; HOLD à plat
                # est un no-op ≡ WAIT). G2 juge désormais la DISTRIBUTION
                # ÉCHANTILLONNÉE + l'entropie, jamais l'argmax seul :
                #   VERROU DE DISTRIBUTION (stop) : max(p_i) > 0,90 ET
                #   entropie normalisée < 0,30 sur fenêtre ≥ 200 pas.
                #   Faux positif impossible v2 : argmax 100 % avec
                #   max(p_i) ≈ 0,50 (distribution diffuse) → PAS un stop.
                _ap = m.get("action_pct", {})
                _n_ap = sum(_ap.values())
                _pmax = max(_ap.values()) if _ap else 0.0
                _probs = [v / _n_ap for v in _ap.values()] if _n_ap else []
                _ent_n = (float(-sum(p * math.log(p) for p in _probs
                                     if p > 0) / math.log(len(_probs)))
                          if len(_probs) > 1 else 0.0)
                extra["entropy_norm_sampled"] = round(_ent_n, 4)
                extra["p_max_sampled"] = round(_pmax, 4)
                if _n_ap >= 200:
                    if _pmax > 0.90 and _ent_n < 0.30:
                        raise RuntimeError(
                            f"PORTES VIOLÉES à step {step} (G2 v2, instr. n°9): "
                            f"VERROU DE DISTRIBUTION: max(p_i)={_pmax:.2%} "
                            f"ET entropie normalisée {_ent_n:.3f} < 0,30 "
                            f"sur fenêtre (n={_n_ap}) — politique réellement "
                            f"dégénérée (plus l'argmax de queue)")
                    if _pmax > 0.90 and _ent_n >= 0.30:
                        print(f"[G2v2] argmax de queue {_pmax:.0%} mais "
                              f"entropie {_ent_n:.3f} ≥ 0,30 — politique "
                              f"diffuse, PAS un verrou (faux positif 55k "
                              f"corrrigé)", flush=True)
                # ── PORTES CONTINUES G1–G6 (instructions n°4/n°5) ────────
                # Une seule porte violée → STOP immédiat + diagnostic.
                _fails = []
                # G4 — intégrité mécanisme : min equity ≥ 50 % du capital
                # config (10,25 $). Ancre = 20,50 $ config, PAS 1re éval.
                if self.pv_min_all is not None and self.pv_min_all < self.g4_floor:
                    _fails.append(
                        f"G4 intégrité: min equity ${self.pv_min_all:.2f} < "
                        f"plancher ${self.g4_floor:.2f} (50%×capital config "
                        f"{self.initial_capital:.2f}$) — kill/BANKRUPT "
                        f"défaillants (dernières terminaisons: "
                        f"{list(self.term_events)[-6:]})")
                # kills == resets (porte patron instruction n°4 §1)
                if base is not None and _w_kills != _w_life:
                    _fails.append(
                        f"kills {_w_kills} != resets {_w_life} sur la "
                        f"fenêtre — ECONOMIC_RESET défaillant")
                # G1 — ENTER>0 si la fenêtre contient des plans actifs
                if _w_plans > 0 and _w_enter == 0 and _w_opens == 0:
                    _am_n_w = len(self.argmax_samples)
                    _am_hold_w = sum(1 for _, a in self.argmax_samples
                                     if a == 2) / max(1, _am_n_w)
                    if _am_n_w and _am_hold_w >= 0.995:
                        _fails.append("G1: ENTER=0 sur fenêtre avec plans "
                                      "actifs — HOLD_LOCK (argmax HOLD "
                                      f"{100*_am_hold_w:.1f}%)")
                    elif m["action_pct"].get(2, 0) > 99.0:
                        _fails.append("G1: ENTER=0 sur fenêtre avec plans "
                                      "actifs — FEE_WALL_CONVERGED "
                                      "(distribution stochastique HOLD>99%)")
                    else:
                        _fails.append("G1: ENTER=0 sur fenêtre avec plans "
                                      f"actifs (plans={_w_plans})")
                # G2 — argmax d'UNE intention <99,5 % (fenêtre), seulement
                # si la fenêtre contient des plans/positions (marché mort
                # → WAIT dominant = sain)
                _am_n_w = len(self.argmax_samples)
                if _am_n_w and (_w_plans > 0 or _w_opens > 0):
                    _counts_w = {}
                    for _, a in self.argmax_samples:
                        _counts_w[a] = _counts_w.get(a, 0) + 1
                    _am_max_w = max(_counts_w.values()) / _am_n_w
                    if _am_max_w > 0.995:
                        _fails.append(
                            f"G2: argmax {max(_counts_w, key=_counts_w.get)} "
                            f"= {100*_am_max_w:.2f}% sur fenêtre "
                            f"(n={_am_n_w}) > 99,5 %")
                # G3 — equity mobile (fenêtre avec activité)
                if (_w_plans > 0 or _w_opens > 0) and _w_pvmax <= _w_pvmin:
                    _fails.append("G3: equity figée sur la fenêtre")
                # G5 — disque ≥ 2 Go libre
                try:
                    _free_gb = shutil.disk_usage(str(out_dir)).free / 2**30
                    if _free_gb < DISK_MIN_FREE_GB:
                        _fails.append(f"G5: disque {_free_gb:.2f} Go < 2 Go")
                except Exception:
                    pass
                # G6 v3 — CONSOMMATION (instr. n°8) : les stops viennent du
                # bloc de classification (250k bloquant) ; POLICY_CHURN et
                # ENTROPY_CHURN sont des FLAGS (consignés JSONL), jamais un
                # stop à 100k/500k. Aucun repli v2 (stop à 100k = faux
                # positif structurel, acté dev.md §17).
                if _g6_flag in ("POLICY_CHURN", "ENTROPY_CHURN"):
                    print(f"[G6] {_g6_flag} step {step}: échantillonné "
                          f"{_med_h:.1f} h | argmax "
                          f"{_am_med_h if _am_med_h is not None else 'censuré'} "
                          f"h ({_am_cens} censurés) — flag JSONL, "
                          f"{'STOP uniquement si ≥250k bloquant' if step < G6_BLOCK_FROM else 'lecture finale'}",
                          flush=True)
                elif _g6_flag == "INSUFFICIENT_SAMPLE" and len(_durs):
                    print(f"[G6] accumulation {len(_durs)}/{G6_MIN_TRADES} "
                          f"trades fermés — porte non applicable encore",
                          flush=True)
                if _fails:
                    self.gate_fails += 1
                    raise RuntimeError(
                        f"PORTES VIOLÉES à step {step} (G1–G6, instruction "
                        f"n°4): " + " | ".join(_fails))
                print(f"[GATES] PASS step {step} | enter_w={_w_enter} "
                      f"opens={_w_opens} plans_w={_w_plans} "
                      f"pv=[{self.pv_min_all}, {self.pv_max_all}] "
                      f"| equity_max={self.pv_max_all} | trades={len(self.trades)}",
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

        # BANNIÈRE INSTR. N°8 — source de vérité du plafond de holding,
        # imprimée et consignée au démarrage (détecteur de régression).
        try:
            _mh = base_env._effective_max_duration_steps()
        except Exception:
            _mh = None
        print(f"[INSTR8] BANNIÈRE: thesis_48h={bool(args.thesis_48h)} | "
              f"max_hold_effective_steps={_mh} "
              f"({'48h OK' if _mh == THESIS_HORIZON_STEPS else ('historique (non-thèse)' if _mh is None else '!!! RÉGRESSION FUSIBLE PM !!!')})",
              flush=True)

        # PREUVE branchement System One : clé obs présente + série non constante.
        # CORRECTIF 18 nov (constaté en probe §7) : fenêtre de 50 pas TROP
        # COURTE — la table S1 décide en médiane toutes les 280 min (~56
        # barres 5m) et la table TRAIN commence à 20:50 alors que le chunk
        # démarre à 04:00 → 50 pas peuvent tomber entièrement dans UNE ligne
        # (ou avant la table) et faire échouer à tort la preuve. On échantillonne
        # jusqu'à observer ≥ 3 lignes distinctes (borne dure 1 200 pas), et on
        # consigne la mesure (pas de seuil caché).
        report["s1_obs_key_present"] = "s1_plan_scores" in env.observation_space.spaces
        if s1_path:
            obs, _ = env.reset(seed=args.seed)
            series = []
            distinct = set()
            for _ in range(1200):
                if isinstance(obs, dict) and "s1_plan_scores" in obs:
                    row = np.asarray(obs["s1_plan_scores"],
                                     dtype=np.float64).reshape(-1)
                    series.append(row.copy())
                    distinct.add(row.tobytes())
                a = env.action_space.sample()
                obs, _r, term, trunc, _info = env.step(a)
                if term or trunc:
                    obs, _ = env.reset(seed=args.seed + 7)
                if len(distinct) >= 3:
                    break
            if series:
                arr = np.stack(series)
                report["s1_obs_shape"] = list(arr.shape[-1:]) if arr.ndim == 2 else list(arr.shape[1:])
                report["s1_obs_sampling"] = {
                    "steps_sampled": int(len(series)),
                    "distinct_rows": int(len(distinct)),
                    "window_note": "échantillonnage jusqu'à 3 lignes distinctes "
                                   "(≤1200 pas) — cadence S1 médiane ~56 barres",
                }
                report["s1_obs_non_constant"] = bool(len(distinct) >= 2)
        if s1_path and not report.get("s1_obs_non_constant"):
            raise SystemExit(
                "Branchement System One non prouvé (obs s1_plan_scores absente "
                "ou constante sur 1200 pas) — l'entraînement est REFUSÉ : ne "
                "pas présenter un 500k sans branchement comme celui qui est "
                f"demandé (mesure: {report.get('s1_obs_sampling')})")

        cb = TrainMetrics(args.eval_every, args.ckpt_every,
                          initial_capital=_read_initial_capital(),
                          ent0=args.ent_coef, steps_total=args.steps,
                          critic_diag_steps=args.critic_diag_steps,
                          critic_env_factory=(
                              (lambda: build_env(
                                  args.s1_scores_val,
                                  split=args.critic_diag_split))
                              if (args.critic_diag_steps > 0
                                  and args.s1_scores_val
                                  and Path(args.s1_scores_val).exists())
                              else None),
                          critic_diag_gamma=args.gamma,
                          critic_diag_bins=args.critic_diag_bins,
                          critic_diag_split=args.critic_diag_split)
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
                        gamma=args.gamma, gae_lambda=args.gae_lambda,
                        n_epochs=args.n_epochs, device="cpu")
        report["hyperparams"] = {
            "ent_coef": args.ent_coef,
            "capital_tiers_sizing": bool(args.capital_tiers_sizing),
            "thesis_48h": bool(args.thesis_48h),
            "gates": "G1 ENTER>0(10k+plans) G2 argmax<99,5% G3 equity mobile "
                     "G4 integrite 50%(10.25$) G5 disque 2Go G6 holding 48h",
            "lr": args.lr, "n_steps": args.n_steps, "batch_size": args.batch_size,
            "gamma": args.gamma, "gae_lambda": args.gae_lambda,
            "n_epochs": args.n_epochs,
            "horizon_note": "trade 576 pas (48h) → gamma 0.998 / n_steps "
                            "2500 ≥ horizon (mandat patron point 1-2)",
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
            # Fix 13 nov (re-smoke v3) : chemin ABSOLU obligatoire — le
            # sous-processus de preuve tourne avec cwd=scripts/training ;
            # un chemin relatif y est introuvable et SB3 rajoute '.zip'
            # (FileNotFoundError '....zip.zip', preuve reload faussement
            # échouée). Même traitement pour la table S1.
            final_zip = str((out_dir / f"ppo500k_step_{done_t}.zip").resolve())
            s1_abs = str(Path(s1_path).resolve()) if s1_path else s1_path
            proof = replay_final_in_new_process(final_zip, s1_abs, n=400,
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

        # ── ÉVAL VAL (instr. n°6 §7) : rollout déterministe en processus
        # NEUF sur le split VAL 2022-2023 ALIGNÉ (indicators/val reconstruits
        # du featured parquet, sha consignés) + table S1 VAL précalculée
        # avec le checkpoint scellé s2718 (inférence seule — aucune fuite
        # dans le training PPO, qui ne voit que TRAIN 2017-2021).
        try:
            _val_s1 = (args.s1_scores_val
                       if args.s1_scores_val and Path(args.s1_scores_val).exists()
                       else None)
            if _val_s1:
                _vp = replay_final_in_new_process(
                    final_zip, str(Path(_val_s1).resolve()), n=400,
                    seed=args.seed, split="val")
                report["val_eval"] = {
                    "s1_scores_path": _val_s1,
                    "split": "val",
                    "intent_counts": _vp.get("intent_counts"),
                    "executed_trades_opened":
                        _vp.get("executed_trades_opened"),
                }
            else:
                report["val_eval"] = {"skipped": "s1_scores_val absent"}
        except Exception as exc:
            report["val_eval"] = {"error": f"{type(exc).__name__}: {exc}"}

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
