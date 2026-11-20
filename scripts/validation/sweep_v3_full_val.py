#!/usr/bin/env python
"""Durable lockstep R0-R5 sweep over the five chronological VAL chunks."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORKTREE = Path(os.environ.get(
    "ADAN_WORKTREE",
    "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"))
S1_VAL = (REPO / "data" / "s1_scores" / "s1_val_s2718.npz").resolve()
OUT = REPO / "reports" / "adan_v3"
AGGREGATE = OUT / "sweep_v3_val.json"
REPORT = OUT / "sweep_v3_report.md"
RULES = ("R0_all_admissible", "R1_ptp_q4", "R2_ptp_p90",
         "R3_nrp_q75", "R4_ptp_q4_mae_ok", "R5_pwin_q75")
THRESHOLDS = {
    "ptp_q4": 0.631989,
    "ptp_p90": 0.635697,
    "nrp_q75": -0.056286,
    "pwin_q75": 0.613693,
    "mae_median": 0.640364,
    "fee_cost": 0.004,
}
BAR_NS = 300_000_000_000
sys.path.insert(0, str(WORKTREE / "src"))
sys.path.insert(0, str(REPO / "scripts" / "training"))
from adan_trading_bot.evaluation.preflight_checks import (  # noqa: E402
    check_growth_identity,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _timestamp(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).isoformat()


def _current_equity(env) -> float:
    return float(env.portfolio_manager.get_portfolio_value())


def _rule_admits(rule: str, scores: np.ndarray) -> bool:
    if rule == "R0_all_admissible":
        return True
    if scores.size < 6:
        raise ValueError(f"S1 row has {scores.size} scores, expected at least 6")
    if rule == "R1_ptp_q4":
        return float(scores[0]) >= THRESHOLDS["ptp_q4"]
    if rule == "R2_ptp_p90":
        return float(scores[0]) >= THRESHOLDS["ptp_p90"]
    if rule == "R3_nrp_q75":
        return float(scores[4]) >= THRESHOLDS["nrp_q75"]
    if rule == "R4_ptp_q4_mae_ok":
        return (float(scores[0]) >= THRESHOLDS["ptp_q4"]
                and float(scores[5]) <= THRESHOLDS["mae_median"])
    if rule == "R5_pwin_q75":
        return float(scores[3]) >= THRESHOLDS["pwin_q75"]
    raise ValueError(f"unknown rule: {rule}")


def _empty_rule():
    return {
        "seen_plan_ts": set(), "admissible_plan_ts": set(),
        "trade_records": [], "equity_trace": [], "fees_usd": 0.0,
        "enter_requests": 0, "opens": 0, "action_counts": [0, 0, 0, 0],
        "visited_timestamps": set(), "closed_cursor": 0,
        "pending_reset": False,
    }


def _record_closures(env, state: dict, ts_ns: int) -> None:
    receipts = list(getattr(env, "_closed_trades_global", []) or [])
    for receipt in receipts[state["closed_cursor"]:]:
        pnl = float(receipt.get("pnl", 0.0) or 0.0)
        reason = str(receipt.get("reason", "UNKNOWN")).upper()
        duration_h = float(receipt.get("duration_h", 0.0) or 0.0)
        if "TP" in reason:
            category = "TP"
        elif "SL" in reason:
            category = "SL"
        elif duration_h >= 48.0 - 1.0 / 12.0 or "48H" in reason:
            category = "48h"
        else:
            category = "EXIT"
        state["trade_records"].append({
            "pnl_net_usd": pnl,
            "reason": reason,
            "category": category,
            "duration_h": duration_h,
            "year": datetime.fromtimestamp(
                ts_ns / 1e9, timezone.utc).year,
            "close_ts": _timestamp(ts_ns),
        })
    state["closed_cursor"] = len(receipts)


def _make_envs(chunk: int, seed: int):
    import run_ppo_train as rpt

    envs, observations, expected_ts = [], [], None
    for rule_id, _rule in enumerate(RULES):
        env = rpt.build_env(str(S1_VAL), split="val")
        inner = env.env if hasattr(env, "env") else env
        inner.max_chunks_per_episode = 1
        inner.config.setdefault("environment", {})[
            "max_chunks_per_episode"] = 1
        inner.config["environment"]["start_chunk_index"] = int(chunk)
        obs, _ = env.reset(seed=seed)
        tfs = next(iter(inner.current_data.values()))
        frame = tfs.get("5m")
        if frame is None or frame.empty:
            raise RuntimeError(f"chunk {chunk}: 5m dataset unavailable")
        ts = np.asarray(frame.index.asi8, dtype=np.int64)
        if expected_ts is None:
            expected_ts = ts
        elif not np.array_equal(expected_ts, ts):
            raise RuntimeError("rules do not share identical chunk timestamps")
        envs.append(inner)
        observations.append(obs)
    return envs, observations, expected_ts


def _coverage(chunk: int, expected_ts: np.ndarray,
              visited: set[int], visits: int) -> dict:
    ordered = np.asarray(sorted(visited), dtype=np.int64)
    expected_set = set(int(x) for x in expected_ts)
    missing = expected_set.difference(visited)
    holes = int(sum(
        max(0, int((right - left) // BAR_NS) - 1)
        for left, right in zip(ordered, ordered[1:])))
    first = int(ordered[0]) if ordered.size else None
    last = int(ordered[-1]) if ordered.size else None
    return {
        "chunk": int(chunk),
        "expected_bars": int(expected_ts.size),
        "visited_bars": int(ordered.size),
        "coverage_frac": float(ordered.size / expected_ts.size),
        "duplicate_visits": max(0, int(visits) - int(ordered.size)),
        "missing_expected_bars": len(missing),
        "holes_5m": holes,
        "start_ts": int(expected_ts[0]),
        "end_ts": int(expected_ts[-1]),
        "first_ts": _timestamp(first) if first is not None else None,
        "last_ts": _timestamp(last) if last is not None else None,
        "first_ts_ns": first,
        "last_ts_ns": last,
        "unique_timestamps": int(ordered.size),
    }


def _rule_summary(state: dict, steps: int, expected_ts: np.ndarray,
                  chunk: int):
    trades = state["trade_records"]
    n = len(trades)
    pnl = [float(t["pnl_net_usd"]) for t in trades]
    wins = sum(x > 0.0 for x in pnl)
    exits = {name: sum(t["category"] == name for t in trades)
             for name in ("TP", "SL", "EXIT", "48h")}
    tp_sl = exits["TP"] + exits["SL"]
    growth = check_growth_identity(state["equity_trace"])
    visited = state["visited_timestamps"]
    coverage = _coverage(chunk, expected_ts, visited, steps)
    return {
        "plans_seen": len(state["seen_plan_ts"]),
        "plans_admissible": len(state["admissible_plan_ts"]),
        "enter_requests": state["enter_requests"],
        "opens": state["opens"],
        "trades": n,
        "winrate": wins / n if n else None,
        "p_tp_before_sl": exits["TP"] / tp_sl if tp_sl else None,
        "ev_net_per_trade": sum(pnl) / n if n else None,
        "net_pnl_usd": sum(pnl),
        "fees_usd": state["fees_usd"],
        "slippage_bps_per_fill": 2.0,
        "slippage_usd": None,
        "slippage_note": "2 bps/fill embedded in execution prices; no separate USD ledger",
        "max_drawdown": float(growth.get("max_drawdown", 0.0)),
        "mean_duration_h": sum(t["duration_h"] for t in trades) / n if n else None,
        "median_duration_h": float(np.median(
            [t["duration_h"] for t in trades])) if n else None,
        "exits": exits,
        "trade_records": trades,
        "action_counts": state["action_counts"],
        "unique_bars": coverage["visited_bars"],
        "coverage_frac": coverage["coverage_frac"],
        "growth_check": growth,
        "steps_including_replays": steps,
    }


def run_chunk(chunk: int, seed: int) -> dict:
    envs, observations, expected_ts = _make_envs(chunk, seed)
    states = [_empty_rule() for _ in RULES]
    visited_union: set[int] = set()
    steps = 0
    collective_resets = 0
    while True:
        timestamps = [int(env._current_bar_ts_ns()) for env in envs]
        if len(set(timestamps)) != 1:
            raise RuntimeError(
                f"lockstep timestamp mismatch at step {steps}: {timestamps}")
        ts_ns = timestamps[0]
        terminal_flags = []
        for i, (rule, env, state) in enumerate(zip(RULES, envs, states)):
            visited_union.add(ts_ns)
            state["visited_timestamps"].add(ts_ns)
            mask = np.asarray(env.action_masks(), dtype=np.int8).reshape(-1)
            if mask.size != 4 or not np.any(mask > 0):
                raise RuntimeError(f"{rule}: invalid action mask at {ts_ns}")
            positions = getattr(env.portfolio_manager, "positions", {}) or {}
            in_pos = any(getattr(p, "is_open", False)
                         for p in positions.values())
            active = bool(env._enter_plan_active())
            gates_ok = bool(env._hard_enter_gates_ok())
            score_idx = None
            plan_ts = None
            scores = None
            if active:
                _bar, score_idx, plan_ts = env._s1_enriched_index_ts()
                if score_idx is None:
                    raise RuntimeError(
                        f"{rule}: active plan has no causal S1 row at {ts_ns}")
                scores = np.asarray(env._s1_vals[score_idx], dtype=np.float64)
                state["seen_plan_ts"].add(int(plan_ts))
            admits = bool(active and gates_ok and scores is not None
                          and _rule_admits(rule, scores))
            if admits and plan_ts is not None:
                state["admissible_plan_ts"].add(int(plan_ts))

            if in_pos:
                if mask[2] > 0:
                    action = 2
                elif mask[3] > 0:
                    action = 3
                else:
                    raise RuntimeError(f"{rule}: open position has no HOLD/EXIT")
            elif admits and mask[1] > 0:
                action = 1
                state["enter_requests"] += 1
            elif mask[0] > 0:
                action = 0
            else:
                raise RuntimeError(f"{rule}: flat state has no WAIT action")
            if mask[action] <= 0:
                raise RuntimeError(f"{rule}: attempted action outside mask")
            state["action_counts"][action] += 1
            obs, _reward, terminated, truncated, info = env.step(
                np.asarray([action], dtype=np.int64))
            observations[i] = obs
            info = info or {}
            state["opens"] += int(info.get("executed_trades_opened", 0) or 0)
            components = info.get("reward_components") or {}
            state["fees_usd"] += float(components.get("entry_fee", 0.0) or 0.0)
            state["fees_usd"] += float(components.get("exit_fee", 0.0) or 0.0)
            chain = info.get("action_chain") or {}
            is_kill = str(chain.get("result")) == "kill_switch_terminal"
            eq = (float(info.get("kill_real_equity_pre_reset",
                                 _current_equity(env)))
                  if is_kill else _current_equity(env))
            kind = "kill" if is_kill else (
                "reset" if state["pending_reset"] else "step")
            state["pending_reset"] = False
            state["equity_trace"].append({
                "equity": eq, "kill": kind == "kill",
                "reset": kind == "reset",
                "in_market": in_pos,
            })
            _record_closures(env, state, ts_ns)
            terminal_flags.append(bool(terminated or truncated))

        steps += 1
        visited_union.add(ts_ns)
        coverage_frac = len(visited_union) / expected_ts.size
        if coverage_frac >= 1.0:
            break
        if any(terminal_flags):
            collective_resets += 1
            for i, env in enumerate(envs):
                obs, _ = env.reset(seed=seed + collective_resets)
                observations[i] = obs
                _record_closures(env, states[i], ts_ns)
                states[i]["pending_reset"] = True
        if steps > expected_ts.size * 100:
            raise RuntimeError(
                f"chunk {chunk}: runaway resets prevented ≥99% coverage")

    per_rule_coverage = {
        rule: _coverage(chunk, expected_ts, state["visited_timestamps"], steps)
        for rule, state in zip(RULES, states)
    }
    coverage = _coverage(chunk, expected_ts, visited_union, steps)
    coverage.update({
        "collective_resets": collective_resets,
        "per_rule": per_rule_coverage,
    })
    rules = {
        rule: _rule_summary(state, steps, expected_ts, chunk)
        for rule, state in zip(RULES, states)
    }
    for env in envs:
        env.close()
    return {
        "chunk": chunk,
        "coverage": coverage,
        "rules": rules,
        "lockstep_steps": steps,
        "collective_resets": collective_resets,
        "duration_seconds": None,
    }


def _manifest(seed: int) -> dict:
    try:
        worktree_commit = subprocess.check_output(
            ["git", "-C", str(WORKTREE), "rev-parse", "HEAD"],
            text=True).strip()
        runner_commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True).strip()
    except subprocess.CalledProcessError:
        worktree_commit = runner_commit = "unknown"
    return {
        "protocol": "VAL v3 lockstep R0-R5",
        "seed": int(seed),
        "split": "val",
        "mdp_version": "v4",
        "rules": list(RULES),
        "thresholds_train_only": THRESHOLDS,
        "s1_scores": str(S1_VAL),
        "s1_scores_sha256": _sha256(S1_VAL),
        "worktree_commit": worktree_commit,
        "runner_commit": runner_commit,
        "config_sha256": _sha256(WORKTREE / "config" / "config.yaml"),
        "python": sys.version.split()[0],
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("stable-baselines3", "numpy", "torch", "gymnasium")
        },
        "flags": {
            "ADAN_MTM_REWARD": "1", "ADAN_REWARD_PURE": "1",
            "ADAN_S1_ENRICHED": "1", "ADAN_TRAINING_SILENT": "1",
            "ADAN_THESIS_48H": "1", "ADAN_CAPITAL_TIERS_SIZING": "1",
            "ADAN_EVAL_SKIP_OBS": "1",
        },
        "fee_cost_threshold": 0.004,
        "slippage": "2 bps per side in fill prices",
    }


def _append_dev(chunk: dict) -> None:
    dev = REPO / "dev.md"
    marker = f"<!-- sweep-v3-chunk-{chunk['chunk']} -->"
    text = dev.read_text(encoding="utf-8")
    if marker in text:
        raise RuntimeError(f"dev.md already contains chunk {chunk['chunk']}")
    cov = chunk["coverage"]
    lines = [
        "",
        marker,
        f"### Sweep v3 — CHUNK_DONE {chunk['chunk']}/5",
        "",
        f"Couverture : {cov['visited_bars']}/{cov['expected_bars']} "
        f"({cov['coverage_frac']:.4%}), {cov['unique_timestamps']} timestamps "
        f"uniques, {cov['duplicate_visits']} revisites, {cov['holes_5m']} trous "
        f"5m ; {cov['first_ts']} → {cov['last_ts']}.",
        "",
        "| règle | plans vus | admissibles | demandes ENTER | ouvertures | clôtures | WR | P(TP avant SL) | EV nette/trade ($) | frais ($) | DD max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rule in RULES:
        row = chunk["rules"][rule]
        wr = "—" if row["winrate"] is None else f"{row['winrate']:.3f}"
        tp = ("—" if row["p_tp_before_sl"] is None
              else f"{row['p_tp_before_sl']:.3f}")
        ev = "—" if row["ev_net_per_trade"] is None else f"{row['ev_net_per_trade']:.6f}"
        lines.append(
            f"| {rule} | {row['plans_seen']} | {row['plans_admissible']} | "
            f"{row['enter_requests']} | {row['opens']} | {row['trades']} | "
            f"{wr} | {tp} | {ev} | {row['fees_usd']:.6f} | "
            f"{row['max_drawdown']:.4%} |")
    if chunk["chunk"] < 4:
        lines.extend(["", "Verdict global : **EN ATTENTE** — exigence 5/5 non atteinte."])
    else:
        lines.extend([
            "",
            "Les cinq chunks sont terminés ; le rapport agrégé ci-dessus "
            "contient les contrôles C9/C10.",
        ])
    tmp = dev.with_suffix(".md.tmp")
    tmp.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(dev)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--from-chunk", type=int, default=None)
    ap.add_argument("--max-chunks", type=int, default=5,
                    help="chunks à traiter lors de cette invocation (max 5)")
    args = ap.parse_args()
    if not S1_VAL.is_absolute() or not S1_VAL.exists():
        raise SystemExit(f"S1 VAL absolu manquant: {S1_VAL}")
    if not 1 <= args.max_chunks <= 5:
        raise SystemExit("--max-chunks doit être dans [1,5]")

    for key in ("ADAN_MTM_REWARD", "ADAN_REWARD_PURE", "ADAN_S1_ENRICHED",
                "ADAN_TRAINING_SILENT", "ADAN_THESIS_48H",
                "ADAN_CAPITAL_TIERS_SIZING"):
        os.environ[key] = "1"
    os.environ["ADAN_EVAL_SKIP_OBS"] = "1"
    os.environ.setdefault("ADAN_RICH_STEP_EVERY", "1000000")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/adan-numba2")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/adan-mpl")
    logging.disable(logging.CRITICAL)
    OUT.mkdir(parents=True, exist_ok=True)

    if AGGREGATE.exists():
        data = json.loads(AGGREGATE.read_text(encoding="utf-8"))
    else:
        data = {"manifest": _manifest(args.seed),
                "completed_chunks": [], "chunks": {}}
        _atomic_json(AGGREGATE, data)
    if data["manifest"] != _manifest(args.seed):
        raise SystemExit("manifest mismatch; refusing to mix sweep configurations")
    completed = sorted(int(x) for x in data.get("completed_chunks", []))
    expected_next = len(completed)
    if completed != list(range(expected_next)):
        raise SystemExit(f"non-contiguous completed chunks: {completed}")
    if args.from_chunk is not None and args.from_chunk != expected_next:
        raise SystemExit(
            f"--from-chunk {args.from_chunk} is not next chunk {expected_next}")

    for chunk_id in range(expected_next, min(5, expected_next + args.max_chunks)):
        artifact = OUT / f"sweep_v3_chunk_{chunk_id}.json"
        if str(chunk_id) in data["chunks"] or artifact.exists():
            raise SystemExit(f"chunk {chunk_id} already processed")
        if chunk_id != len(data["completed_chunks"]):
            raise SystemExit("refusing to skip an unprocessed chunk")
        started = time.monotonic()
        print(f"CHUNK_START {chunk_id}/5", flush=True)
        chunk = run_chunk(chunk_id, args.seed)
        chunk["duration_seconds"] = time.monotonic() - started
        _atomic_json(artifact, chunk)
        data["chunks"][str(chunk_id)] = chunk
        data["completed_chunks"].append(chunk_id)
        _atomic_json(AGGREGATE, data)
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "validation" /
                                 "v3_report.py"), str(AGGREGATE), str(REPORT)],
            check=True, env=os.environ.copy(), cwd=REPO)
        _append_dev(chunk)
        saved = json.loads(artifact.read_text(encoding="utf-8"))
        merged = json.loads(AGGREGATE.read_text(encoding="utf-8"))
        if saved != merged["chunks"][str(chunk_id)]:
            raise RuntimeError(f"chunk {chunk_id} integrity check failed")
        next_id = chunk_id + 1
        if next_id < 5 and str(next_id) in merged["chunks"]:
            raise RuntimeError(f"next chunk {next_id} already treated")
        print(f"CHUNK_DONE {chunk_id}/5 "
              f"coverage={chunk['coverage']['coverage_frac']:.4%} "
              f"seconds={chunk['duration_seconds']:.1f}", flush=True)
    print(f"SWEEP_PROGRESS {len(data['completed_chunks'])}/5 "
          f"aggregate={AGGREGATE} report={REPORT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
