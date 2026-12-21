#!/usr/bin/env python
"""Pré-vol §8 — rejoue les portes MÉCANIQUES sur un rollout réel borné.

Ce runner ne décide RIEN : il collecte des mesures sur l'env réel (VAL par
défaut) puis délègue chaque verdict à `evaluation/preflight_checks`. Sortie :
JSON (verdicts détaillés) + tableau console + code de sortie 0 ssi toutes les
portes évaluées passent.

Portes couvertes ici (celles qui exigent un env vivant) :
    C1 chaîne d'action cohérente      C5 état de position évolutif
    C3 comptabilité reward            C7 contrat de masque
    C4 obs S1 (variabilité+causalité) C8 compteur de détention
    C12 croissance géométrique (identité + resets)

Hors de ce runner (mesures déjà produites ailleurs) :
    C2 rejeu déterministe  → scripts/validation/replay_check.py
    C6 critic fiable       → `critic_diag` dans metrics_eval.jsonl (§7)
    C9 couverture          → sweep v3 (`coverage_frac`)
    C10 sélectivité / KL   → rapport v3
    C11 portes G1–G6 30k   → JSONL de `TrainMetrics`

La politique de rollout est ALÉATOIRE SOUS MASQUE (seed fixe) : le but est
d'exercer tous les états, pas de juger une qualité de trading. Aucune action
hors masque n'est jamais tirée — le non-respect du masque par l'ENV est
contrôlé séparément par C7 (contrat par état observé).

Usage:
    PYTHONPATH=src python scripts/validation/preflight_gates.py \
        --steps 2000 --split val --out /tmp/opencode/preflight_val.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORKTREE = "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"


def _worktree() -> Path:
    return Path(os.environ.get("ADAN_WORKTREE", DEFAULT_WORKTREE))


def _load_modules():
    for key in ("ADAN_MTM_REWARD", "ADAN_REWARD_PURE", "ADAN_S1_ENRICHED",
                "ADAN_TRAINING_SILENT", "ADAN_THESIS_48H",
                "ADAN_CAPITAL_TIERS_SIZING"):
        os.environ[key] = "1"
    os.environ.pop("ADAN_EVAL_SKIP_OBS", None)
    wt = _worktree()
    sys.path.insert(0, str(wt / "src"))
    sys.path.insert(0, str(REPO / "scripts" / "training"))
    from adan_trading_bot.evaluation import preflight_checks as pc
    import run_ppo_train as rpt
    return pc, rpt


def _pv(env) -> float:
    try:
        return float(env.portfolio_manager.get_portfolio_value())
    except Exception:
        try:
            return float(env.portfolio_manager._update_equity(
                env._get_current_prices()))
        except Exception:
            return float("nan")


def rollout(env, steps: int, seed: int = 1729):
    """Rollout borné, aléatoire SOUS MASQUE, avec capture par pas."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    rows, chains, accounting, masks, trace = [], [], [], [], []
    s1_eligible = s1_associated = 0
    causal_pairs, enriched_rows = [], []
    pending_reset = False
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    off_mask = 0

    for _t in range(int(steps)):
        # ── état AVANT le pas (celui que voit le masque) ──
        try:
            mask = np.asarray(env.action_masks(), dtype=np.int8).reshape(-1)
        except Exception as exc:
            raise RuntimeError(f"action_masks failed at step {_t}: {exc}") from exc
        positions = getattr(env.portfolio_manager, "positions", {}) or {}
        in_pos_before = any(getattr(p, "is_open", False)
                            for p in positions.values())
        try:
            plan = bool(env._enter_plan_active())
            gates_ok = bool(env._hard_enter_gates_ok())
        except Exception:
            plan = gates_ok = False
        allowed = np.flatnonzero(mask > 0)
        action = int(rng.choice(allowed)) if allowed.size else 0
        if mask[action] <= 0:
            off_mask += 1
        action_counts[action] = action_counts.get(action, 0) + 1
        equity_before = _pv(env)

        obs, reward, term, trunc, info = env.step(
            np.asarray([action], dtype=np.int64))

        chain = info.get("action_chain")
        is_kill = bool(isinstance(chain, dict)
                       and str(chain.get("result")) == "kill_switch_terminal")
        chains.append(chain if isinstance(chain, dict) else None)

        rc = info.get("reward_components") or {}
        accounting.append({
            "reward": float(reward),
            "delta_equity_net": float(rc.get("net_equity_delta", float("nan"))),
            "kill": is_kill,
        })

        masks.append({
            "mask": [int(x) for x in mask], "in_pos": in_pos_before,
            "plan": plan, "gates_ok": gates_ok,
        })

        # ── état APRÈS le pas ──
        positions = getattr(env.portfolio_manager, "positions", {}) or {}
        open_pos = [p for p in positions.values()
                    if getattr(p, "is_open", False)]
        in_pos = bool(open_pos)
        entry = None
        if in_pos:
            try:
                entry = float(getattr(open_pos[0], "entry_price", 0.0) or 0.0)
            except Exception:
                entry = None
        plan_ts = bar_ts = None
        plan_valid = True
        try:
            bar_ts, idx, plan_ts = env._s1_enriched_index_ts()
            plan_valid = idx is not None
        except Exception:
            pass
        s1_ts = getattr(env, "_s1_ts_ns", None)
        s1_vals = getattr(env, "_s1_vals", None)
        if s1_ts is not None and s1_vals is not None and bar_ts is not None:
            latest = int(np.searchsorted(s1_ts, int(bar_ts), side="right") - 1)
            if latest >= 0:
                s1_eligible += 1
                if isinstance(obs, dict) and "s1_plan_scores" in obs:
                    emitted = np.asarray(obs["s1_plan_scores"], dtype=np.float64)
                    expected = np.asarray(s1_vals[latest], dtype=np.float64)
                    expected = np.where(np.isfinite(expected), expected, 0.0)
                    if (emitted.shape == expected.shape
                            and np.all(np.isfinite(emitted))
                            and np.allclose(emitted, expected,
                                            rtol=0.0, atol=1e-7)):
                        s1_associated += 1
                        causal_pairs.append((int(s1_ts[latest]), int(bar_ts)))
        if isinstance(obs, dict) and "plan_state" in obs:
            rows.append({"plan_state": np.asarray(obs["plan_state"],
                                                  dtype=np.float64),
                         "in_pos": in_pos, "entry": entry,
                         "plan_valid": plan_valid})
        if (isinstance(obs, dict) and "s1_plan_scores" in obs
                and "plan_state" in obs):
            enriched_rows.append({
                "s1_scores": np.asarray(obs["s1_plan_scores"], dtype=np.float64),
                "plan_state": np.asarray(obs["plan_state"], dtype=np.float64),
                "state_active": bool(in_pos or plan_valid),
            })

        # ── trace de croissance (kill = équité RÉELLE pré-reset ; reset =
        #    premier pas de la nouvelle vie, facteur 1) ──
        if is_kill:
            eq = float(info.get("kill_real_equity_pre_reset", equity_before))
            kind = "kill"
        elif pending_reset:
            eq, kind = _pv(env), "reset"
        else:
            eq, kind = _pv(env), "step"
        trace.append({"equity": eq, "kill": kind == "kill",
                      "reset": kind == "reset", "in_market": in_pos})
        pending_reset = is_kill

        if term or trunc:
            obs, _ = env.reset(seed=seed + 7)

    receipts = list(getattr(env, "_closed_trades_global", []) or [])
    return {
        "rows": rows, "chains": chains, "accounting": accounting,
        "masks": masks, "trace": trace,
        "s1_eligible": s1_eligible, "s1_associated": s1_associated,
        "causal_pairs": causal_pairs, "enriched_rows": enriched_rows,
        "receipts": receipts,
        "action_counts": action_counts,
        "off_mask_taken": off_mask,
        "steps": len(chains),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--split", default="val")
    ap.add_argument("--s1-scores", default="")
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--out", default=str(
        REPO / "reports" / "adan_v3" / "preflight_val.json"))
    args = ap.parse_args()

    pc, rpt = _load_modules()
    s1_path = args.s1_scores or str(
        REPO / "data" / "s1_scores" /
        ("s1_val_s2718.npz" if args.split == "val" else "s1_train_s2718.npz"))
    if not Path(s1_path).is_absolute():
        raise SystemExit("--s1-scores doit être un chemin ABSOLU")

    env = rpt.build_env(s1_path, split=args.split)
    data = rollout(env, args.steps, args.seed)

    reports = [
        pc.check_action_chain(data["chains"]),
        pc.check_reward_accounting(data["accounting"]),
        pc.check_s1_coverage(data["s1_eligible"], data["s1_associated"],
                             data["causal_pairs"]),
        pc.check_enriched_state_evolution(data["enriched_rows"]),
        pc.check_position_state(data["rows"]),
        pc.check_action_masks(data["masks"]),
        pc.check_holding_consistency(data["receipts"]),
        pc.check_growth_identity(data["trace"]),
    ]
    # Une chaîne absente est une violation C1, jamais un silence.
    n_missing_chain = sum(1 for c in data["chains"] if c is None)

    summary = pc.summarize(reports)
    summary["n_missing_action_chains"] = n_missing_chain
    summary["off_mask_taken"] = data["off_mask_taken"]
    summary["action_counts"] = data["action_counts"]
    summary["steps"] = data["steps"]
    summary["split"] = args.split
    summary["s1_scores"] = s1_path
    try:
        summary["worktree_commit"] = subprocess.check_output(
            ["git", "-C", str(_worktree()), "rev-parse", "HEAD"],
            text=True).strip()
    except subprocess.CalledProcessError:
        summary["worktree_commit"] = "unknown"
    try:
        summary["runner_commit"] = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True).strip()
    except subprocess.CalledProcessError:
        summary["runner_commit"] = "unknown"
    summary["mdp_flags"] = {
        key: os.environ.get(key) for key in (
            "ADAN_MTM_REWARD", "ADAN_REWARD_PURE", "ADAN_S1_ENRICHED",
            "ADAN_TRAINING_SILENT", "ADAN_THESIS_48H",
            "ADAN_CAPITAL_TIERS_SIZING")
    }
    summary["ADAN_EVAL_SKIP_OBS"] = os.environ.get(
        "ADAN_EVAL_SKIP_OBS", "0")
    if n_missing_chain or data["off_mask_taken"]:
        summary["PASS"] = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=1))
    tmp.replace(out)

    print(f"== PRÉ-VOL §8 — {args.split} / {data['steps']} pas ==")
    print(f"actions {data['action_counts']} | hors masque tirées "
          f"{data['off_mask_taken']} | chaînes absentes {n_missing_chain}")
    for r in reports:
        flag = "PASS" if r.get("PASS") else "FAIL"
        extra = ""
        if r.get("gate") == "C5_position_state":
            extra = (f" (en position {r.get('n_in_pos')}, plan échu "
                     f"{r.get('n_plan_expired_in_pos')})")
        elif r.get("gate") == "C8_holding_counter":
            extra = f" ({r.get('n')} clôtures)"
        elif r.get("gate") == "C4_obs_variability":
            extra = f" ({r.get('distinct')}/{r.get('n')} lignes distinctes)"
        elif r.get("gate") == "C1_action_chain":
            extra = (f" ({r.get('n')} pas, {r.get('n_kill_terminals')} kill, "
                     f"{r.get('visible_refusals')} refus visibles)")
        print(f"  [{flag}] {r.get('gate')}{extra}")
        if not r.get("PASS"):
            print(f"         détails: {json.dumps(r)[:400]}")
    print(f"=> {'PASS' if summary['PASS'] else 'NO-GO'} | rapport {out}")
    return 0 if summary["PASS"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
