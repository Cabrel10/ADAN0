#!/usr/bin/env python
"""Durable R0-R5 sweep over the five chronological VAL chunks.

Les règles sont exécutées séquentiellement (une à la fois) sur la MÊME
fenêtre de chunk : six envs simultanés coûtent ≈ 3,5 Go et ont été tués par
l'OOM killer le 20 nov 2026. Le protocole économique (fenêtre identique,
seuils TRAIN gelés, seed 1729) est inchangé.
"""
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
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
WORKTREE = Path(os.environ.get(
    "ADAN_WORKTREE",
    "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"))
S1_VAL = (REPO / "data" / "s1_scores" / "s1_val_s2718.npz").resolve()
RESUME_VAL = os.environ.get("ADAN_V3_RESUME_VAL") == "1"
OUT = REPO / "reports" / "adan_v3"
if RESUME_VAL:
    OUT = OUT / "chronology_v3"
    from v3_source import REV, SOURCE, prepare, verify_windows
    WORKTREE = SOURCE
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
        "pending_reset": False, "left_window": False,
        "opens_cumulative": 0,
        "timestamp_visit_counts": {}, "timestamp_first_episode": {},
        "repeated_timestamp_events": [], "kill_events": [],
        "portfolio_episode_id": 0,
    }


def _record_timestamp_visit(state: dict, ts_ns: int, chunk: int,
                            step: int) -> int:
    state.setdefault("visit_order_ns", []).append(int(ts_ns))
    count = state["timestamp_visit_counts"].get(ts_ns, 0) + 1
    state["timestamp_visit_counts"][ts_ns] = count
    episode_id = int(state["portfolio_episode_id"])
    if count == 1:
        state["timestamp_first_episode"][ts_ns] = episode_id
    else:
        state["repeated_timestamp_events"].append({
            "chunk_id": int(chunk),
            "timestamp_ns": int(ts_ns),
            "visit_number": count,
            "first_portfolio_episode_id":
                state["timestamp_first_episode"][ts_ns],
            "portfolio_episode_id": episode_id,
            "step": int(step),
        })
    return episode_id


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


def _make_env(chunk: int, seed: int):
    """Build ONE env on the requested chunk (peak RSS ≈ 0.6 Go).

    FIX 21 nov : les six règles sont exécutées SÉQUENTIELLEMENT, un env à la
    fois. Le run du 20 nov 22:03 construisait les six envs simultanément
    (≈ 3,5 Go) et a été tué par l'OOM killer après le 3e chargement, sans
    traceback. Chaque règle parcourt la MÊME fenêtre de chunk (assertion
    d'égalité des timestamps dans `run_chunk`), donc la comparaison
    économique par règle est inchangée ; seul le mode d'exécution diffère.
    """
    import run_ppo_train as rpt
    import adan_trading_bot.environment.multi_asset_chunked_env as _envmod

    # RewardCollector = outil de debug : il écrit un JSONL par pas (~1,9 Go/h)
    # ET conserve tous les dicts en mémoire (RSS 4,3 Go après 6 h de sweep).
    # Le désactiver ne change ni reward, ni action, ni comptabilité : c'est
    # uniquement de la télémétrie. Mesuré : 14 pas/s avec, ~70-100 sans.
    _envmod.REWARD_COLLECTOR_AVAILABLE = False

    if RESUME_VAL:
        # Keep the data loader and environment on the same validated source.
        rpt.WORKTREE = str(WORKTREE)
        if not Path(_envmod.__file__).resolve().is_relative_to((WORKTREE/"src").resolve()):
            raise RuntimeError("VAL environment source mismatch")
    env = rpt.build_env(str(S1_VAL), split="val")
    inner = env.env if hasattr(env, "env") else env
    inner.max_chunks_per_episode = 1
    inner.config.setdefault("environment", {})[
        "max_chunks_per_episode"] = 1
    inner.config["environment"]["start_chunk_index"] = int(chunk)
    env.reset(seed=seed)
    tfs = next(iter(inner.current_data.values()))
    frame = tfs.get("5m")
    if frame is None or frame.empty:
        raise RuntimeError(f"chunk {chunk}: 5m dataset unavailable")
    # L'index peut être datetime64[us] (pandas récent) : `asi8` ne donne alors
    # pas des nanosecondes. On normalise en ns pour coller à
    # `_current_bar_ts_ns()` (pd.Timestamp(...).value).
    ts = pd.DatetimeIndex(frame.index).as_unit("ns").asi8.astype(np.int64)
    # L'env démarre après `warmup_steps` (50) barres : la fenêtre couvrable
    # commence là, sinon la couverture ne peut jamais atteindre 100 %.
    start = int(getattr(inner, "step_in_chunk", 0))
    # L'env tronque quand `step_in_chunk >= data_length - 1`
    # (multi_asset_chunked_env.py) : la barre d'indice `data_length - 1`
    # n'est JAMAIS stepée. `expected_ts` doit donc s'arrêter à
    # `data_length - 2`, sinon la couverture plafonne à (n-1)/n et la boucle
    # de `_run_rule` ne peut jamais sortir. Run du 23 nov : 2 x 49 901 pas
    # puis reset, à l'infini (120 000 pas pour 49 902 attendus).
    data_length = int(len(frame))
    # `max_steps` (config = 25 000) tronque l'épisode au milieu d'une fenêtre
    # de 49 901 barres. Le sweep parcourt une fenêtre, il n'entraîne pas :
    # on cale l'horizon sur la fenêtre pour éviter une troncature artificielle.
    inner.max_steps = data_length + int(start) + 1
    return inner, _expected_window(ts, start, data_length)


def _expected_window(ts: np.ndarray, start: int, data_length: int) -> np.ndarray:
    """Barres réellement stepables par l'env : indices `start`..`data_length-2`.

    `multi_asset_chunked_env.step()` incrémente `step_in_chunk` puis tronque
    dès `step_in_chunk >= data_length - 1` : la barre `data_length - 1` n'est
    jamais observée. Inclure cette barre dans la fenêtre attendue rend la
    couverture plafonnée à (n-1)/n et fait boucler `_run_rule` à l'infini.
    """
    stop = min(int(data_length) - 1, int(ts.size))
    if start < 0 or start >= stop:
        raise ValueError(f"invalid window start={start} stop={stop}")
    return ts[start:stop]


def _coverage(chunk: int, expected_ts: np.ndarray,
              visited: set[int], visits: int) -> dict:
    expected_set = set(int(x) for x in expected_ts)
    covered = visited & expected_set
    ordered = np.asarray(sorted(covered), dtype=np.int64)
    missing = expected_set.difference(covered)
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
        "extra_bars_outside_window": int(len(visited) - len(covered)),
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
    from adan_trading_bot.evaluation.preflight_checks import check_growth_identity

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
        "kills": int(state.get("kills", 0)),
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
        "visit_order_ns": state.get("visit_order_ns", []),
        "timestamp_visit_counts": state["timestamp_visit_counts"],
        "repeated_timestamp_events": state["repeated_timestamp_events"],
        "kill_events": state["kill_events"],
        "left_window": bool(state["left_window"]),
    }


def _boundary_decision(is_kill: bool, visited_now: int,
                       last_visited: int) -> str:
    """Que faire quand l'env rend `terminated`/`truncated` en cours de chunk.

    - `stop_terminal_kill` : Gymnasium episode boundary. The runner must not
      call step() again until an explicit market-preserving reset exists.
    - `stop_no_progress` : une passe entière n'a rien ajouté → boucle à vide.
    - `stop_unrecoverable` : autre terminaison (troncature, échec) → on
      publie la couverture réelle.
    """
    if is_kill:
        return "stop_terminal_kill"
    if visited_now <= last_visited:
        return "stop_no_progress"
    return "stop_unrecoverable"


def _run_rule(rule: str, chunk: int, seed: int):
    """Walk ONE rule over the chunk with a single env (RSS ≈ 0.6 Go)."""
    import gc

    env, expected_ts = _make_env(chunk, seed)
    if RESUME_VAL:
        digest = hashlib.sha256(np.asarray(expected_ts, dtype="<i8").tobytes()).hexdigest()
        if digest != VAL_INPUTS["windows"][chunk]["order_sha256"]:
            env.close()
            raise RuntimeError("VAL input window mismatch")
    expected_set = set(int(x) for x in expected_ts)
    smoke_steps = int(os.environ.get("ADAN_SWEEP_SMOKE_STEPS", "0") or 0)
    t0 = time.monotonic()
    state = _empty_rule()
    if RESUME_VAL:
        state["equity_trace"].append(dict(equity=_current_equity(env),
                                          kill=False, reset=False, in_market=False))
    steps = 0
    resets = 0
    last_visited = -1
    try:
        while True:
            ts_ns = int(env._current_bar_ts_ns())
            if ts_ns not in expected_set:
                # The env crossed the chunk boundary (last bar not stepped).
                state["left_window"] = True
                break
            if RESUME_VAL and (steps >= len(expected_ts) or ts_ns != int(expected_ts[steps])):
                raise RuntimeError("VAL repeated or skipped market timestamp")
            state["visited_timestamps"].add(ts_ns)
            episode_id = _record_timestamp_visit(
                state, ts_ns, chunk, steps + 1)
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
            kill_count_before = int(getattr(env, "_kill_count", 0))
            _obs, _reward, terminated, truncated, info = env.step(
                np.asarray([action], dtype=np.int64))
            info = info or {}
            # `executed_trades_opened` est un COMPTEUR CUMULÉ (metrics.py) :
            # l'ajouter tel quel gonflait `opens` (4269 pour 3 ENTER).
            opens_cum = int(info.get("executed_trades_opened", 0) or 0)
            state["opens"] += max(0, opens_cum - state["opens_cumulative"])
            state["opens_cumulative"] = opens_cum
            components = info.get("reward_components") or {}
            state["fees_usd"] += float(components.get("entry_fee", 0.0) or 0.0)
            state["fees_usd"] += float(components.get("exit_fee", 0.0) or 0.0)
            chain = info.get("action_chain") or {}
            is_kill = str(chain.get("result")) == "kill_switch_terminal"
            if RESUME_VAL and is_kill:
                if (not terminated or truncated or env._kill_count != kill_count_before + 1
                        or not np.isfinite(float(info.get("kill_real_equity_pre_reset", np.nan)))):
                    raise RuntimeError("invalid VAL economic reset evidence")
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

            steps += 1
            if steps % 5000 == 0:
                rss = 0.0
                try:
                    with open("/proc/self/status", encoding="ascii") as fh:
                        for line in fh:
                            if line.startswith("VmRSS:"):
                                rss = int(line.split()[1]) / 1024 / 1024
                                break
                except OSError:
                    pass
                elapsed = time.monotonic() - t0
                print(f"RULE_PROGRESS chunk={chunk} rule={rule} "
                      f"steps={steps}/{expected_ts.size} "
                      f"visited={len(state['visited_timestamps'])} "
                      f"resets={resets} "
                      f"rate={steps / max(elapsed, 1e-9):.1f}/s "
                      f"rss={rss:.2f}Go", flush=True)
                if steps % 20000 == 0:
                    gc.collect()
            if terminated or truncated:
                visited_now = len(state["visited_timestamps"])
                decision = _boundary_decision(is_kill, visited_now, last_visited)
                if decision == "stop_no_progress":
                    # Une passe complète n'ajoute plus aucun timestamp :
                    # insister ne peut que tourner à vide (bug de frontière
                    # de chunk du 23 nov).
                    state["left_window"] = True
                    break
                if decision == "stop_terminal_kill":
                    if int(getattr(env, "_kill_count", 0)) <= kill_count_before:
                        raise RuntimeError(
                            f"{rule}: terminal kill did not confirm economic_reset")
                    state["kills"] = int(state.get("kills", 0)) + 1
                    state["kill_events"].append({
                        "chunk_id": int(chunk),
                        "timestamp_ns": ts_ns,
                        "portfolio_episode_id": episode_id,
                        "step": int(steps),
                        "reason": str(info.get("termination_reason", "?")),
                        "equity_pre_reset": eq,
                    })
                    state["equity_trace"].append({
                        "equity": _current_equity(env), "kill": False,
                        "reset": True, "in_market": False,
                    })
                    resets += 1
                    state["portfolio_episode_id"] = episode_id + 1
                    if RESUME_VAL:
                        event = state["kill_events"][-1]
                        event["equity_post_reset"] = _current_equity(env)
                        if steps == len(expected_ts):
                            event["last_bar"] = True
                            break
                        from v3_reset import resume_val
                        event.update(resume_val(
                            env, chunk=chunk, terminal_ns=ts_ns,
                            next_ns=int(expected_ts[steps]),
                            kill_before=kill_count_before, seed=seed))
                        state["opens_cumulative"] = 0
                        print(f"KILL_RESUME chunk={chunk} rule={rule} step={steps} "
                              f"next={event['resume_ns']}", flush=True)
                        if smoke_steps and steps >= smoke_steps:
                            break
                        continue
                    state["left_window"] = True
                    print(f"KILL_STOP chunk={chunk} rule={rule} step={steps} "
                          f"ts={_timestamp(ts_ns)} "
                          "reason=Gymnasium episode boundary; "
                          "no post-terminal step", flush=True)
                    break
                if decision == "stop_unrecoverable":
                    # Troncature/terminal hors kill et couverture incomplète :
                    # on publie la couverture réelle, sans rejouer la fenêtre.
                    state["left_window"] = True
                    break
            if smoke_steps and steps >= smoke_steps:
                break
            if len(state["visited_timestamps"]) >= expected_ts.size:
                break
            if steps > expected_ts.size * 100:
                raise RuntimeError(
                    f"chunk {chunk} rule {rule}: runaway resets prevented "
                    "≥99% coverage")
    finally:
        env.close()
        gc.collect()
    return state, expected_ts, steps, resets


def run_chunk(chunk: int, seed: int) -> dict:
    states: dict[str, dict] = {}
    steps_per_rule: dict[str, int] = {}
    resets_per_rule: dict[str, int] = {}
    expected_ts = None
    visited_union: set[int] = set()
    total_env_steps = 0
    for rule in RULES:
        state, ts, steps, resets = _run_rule(rule, chunk, seed)
        if expected_ts is None:
            expected_ts = ts
        elif not np.array_equal(expected_ts, ts):
            raise RuntimeError(
                f"chunk {chunk}: rules do not share identical window")
        states[rule] = state
        steps_per_rule[rule] = steps
        resets_per_rule[rule] = resets
        visited_union |= state["visited_timestamps"]
        total_env_steps += steps

    duplicates = sum(
        max(0, steps_per_rule[rule] - len(states[rule]["visited_timestamps"]))
        for rule in RULES)
    per_rule_coverage = {
        rule: _coverage(chunk, expected_ts,
                        states[rule]["visited_timestamps"],
                        steps_per_rule[rule])
        for rule in RULES
    }
    coverage = _coverage(chunk, expected_ts, visited_union,
                         len(visited_union) + duplicates)
    coverage.update({
        "collective_resets": sum(resets_per_rule.values()),
        "resets_per_rule": resets_per_rule,
        "per_rule": per_rule_coverage,
    })
    rules = {
        rule: _rule_summary(states[rule], steps_per_rule[rule],
                            expected_ts, chunk)
        for rule in RULES
    }
    return {
        "chunk": chunk,
        "expected_order_ns": [int(t) for t in expected_ts],
        "coverage": coverage,
        "rules": rules,
        "execution_mode": "sequential_rules_identical_window",
        "steps_per_rule": steps_per_rule,
        "total_env_steps": total_env_steps,
        "collective_resets": sum(resets_per_rule.values()),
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
        "trace_schema": 3 if RESUME_VAL else 2,
        "reset_sha256": _sha256(Path(__file__).with_name("v3_reset.py")) if RESUME_VAL else None,
        "env_sha256": _sha256(WORKTREE / "src/adan_trading_bot/environment/multi_asset_chunked_env.py"),
        "report_sha256": _sha256(Path(__file__).with_name("v3_report.py")),
        "runner_sha256": _sha256(Path(__file__)),
        "protocol": "VAL v3 identical-window sequential rules R0-R5 "
                    "(memory-bounded: one env at a time)",
        "seed": int(seed),
        "split": "val",
        "mdp_version": "v4",
        "rules": list(RULES),
        "thresholds_train_only": THRESHOLDS,
        "s1_scores": str(S1_VAL),
        "s1_scores_sha256": _sha256(S1_VAL),
        "worktree_commit": REV if RESUME_VAL else worktree_commit,
        "val_inputs": VAL_INPUTS if RESUME_VAL else None,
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
        "reward_collector": "disabled (debug JSONL: 1.9 Go/h + RSS 4.3 Go)",
        "slippage": "2 bps per side in fill prices",
    }


def _append_dev(chunk: dict) -> None:
    dev = OUT / "progress.md" if RESUME_VAL else REPO / "dev.md"
    if RESUME_VAL and not dev.exists():
        dev.touch(exist_ok=False)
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
            "Les cinq chunks sont traités ; C9/C10 ne peuvent être certifiés "
            "qu'après validation des journaux chronologiques par v3_report.py.",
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
    if RESUME_VAL:
        import fcntl
        global VAL_INPUTS
        OUT.mkdir(parents=True, exist_ok=True)
        run_lock = (OUT / "sweep.lock").open("a")
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        VAL_INPUTS = verify_windows()
        if args.seed != 1729 or int(os.environ.get("ADAN_SWEEP_SMOKE_STEPS", "0") or 0):
            raise SystemExit("frozen VAL seed and full windows required")
        old = json.loads((OUT.parent/"sweep_v3_val.json").read_text())["manifest"]
        if (_sha256(S1_VAL) != old["s1_scores_sha256"]
                or _sha256(WORKTREE / "config/config.yaml") != old["config_sha256"]
                or _sha256(WORKTREE / "src/adan_trading_bot/environment/multi_asset_chunked_env.py")
                != "4f0ada5aa360d4a2ad0f4eff4597835085aa24fbc18cb3e24bb17673d2c1aba4"):
            raise SystemExit("frozen VAL source or input mismatch")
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
        if RESUME_VAL and (verify_windows() != VAL_INPUTS or data["manifest"] != _manifest(args.seed)):
            raise RuntimeError("VAL source or inputs changed while computing")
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
