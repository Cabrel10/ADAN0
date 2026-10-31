#!/usr/bin/env python
"""Decisive A/B test: does 1h/4h context *modulate* the 5m reading?

Same learner (LightGBM), same rows, same splits, same hyperparameters. Only one
thing changes: whether a tree may mix 5m features with 1h/4h features.

  A (constrained)   : allowed feature groups = {5m + plan}, {1h + plan}, {4h + plan}
                      -> no tree branch can combine 5m with 1h/4h.
  B (free)          : no interaction constraint.

If B beats A (day-block CI of the per-row NLL difference < 0, and/or selection
EV in R improves), the context carries information *through interaction* with
the 5m trigger. If B == A, the 1h/4h columns only add a main effect / noise.

Also reports the locked intra-state selection protocol (TP=1.5R, TRAIN-locked
gates, 200 random draws, day-block bootstrap, 2022 / 2023, fees 0.5% / 0.2% RT)
for A and B, plus the paired per-state economic delta B - A.

TRAIN fits. VAL evaluates. TEST is never read. No order is placed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.models.grouped_perception import build_layout

from challenger_benchmark import (  # noqa: E402
    bootstrap_days,
    compute_cross_tf_interactions,
    evaluate_selection_protocol,
    extract_plan_features,
    normalize_state_matrix,
)

ROWS = 50_000
PARAMS = dict(
    n_estimators=250,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=6,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    n_jobs=2,
    verbose=-1,
)


def build_X(s_df: pd.DataFrame, p_df: pd.DataFrame, s_idx: np.ndarray, scols: list[str], pcols: list[str]) -> np.ndarray:
    s_mat = s_df[scols].to_numpy(np.float32)[s_idx]
    p_mat = p_df[pcols].to_numpy(np.float32)
    return np.hstack([s_mat, p_mat])


def nll_multiclass(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-7, 1 - 1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.log(p[np.arange(len(y)), y])


def calibrate_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature fitted on the inner TRAIN calibration block."""
    z = np.log(np.clip(logits, 1e-12, 1.0))
    best_t, best_nll = 1.0, np.inf
    for t in np.linspace(0.5, 3.0, 51):
        p = np.exp(z / t)
        p /= p.sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/plan_dataset/train_v2_stride7")
    ap.add_argument("--val", default="data/plan_dataset/val_v2_stride7")
    ap.add_argument("--out", default="data/observability/interaction_ab.json")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()

    t0 = time.time()
    train_dir = ROOT / args.train
    val_dir = ROOT / args.val

    registry = get_feature_registry()
    contract = FeatureAvailabilityContract(registry)
    layout = build_layout(contract.eligible_names(), contract)
    all_state_cols = list(layout.names)

    s_tr = pq.read_table(train_dir / "states.parquet").to_pandas()
    p_tr = pq.read_table(train_dir / "plans.parquet").to_pandas()
    s_va = pq.read_table(val_dir / "states.parquet").to_pandas()
    p_va = pq.read_table(val_dir / "plans.parquet").to_pandas()

    tr_map = {sid: i for i, sid in enumerate(s_tr["state_id"])}
    va_map = {sid: i for i, sid in enumerate(s_va["state_id"])}
    p_tr["state_idx"] = p_tr["state_id"].map(tr_map).to_numpy(np.int32)
    p_va["state_idx"] = p_va["state_id"].map(va_map).to_numpy(np.int32)

    norm_s_tr = normalize_state_matrix(s_tr, all_state_cols)
    norm_s_va = normalize_state_matrix(s_va, all_state_cols)

    plan_f_tr = extract_plan_features(p_tr)
    plan_f_va = extract_plan_features(p_va)
    plan_cols = list(plan_f_tr.columns)

    seq_key_lags = [c for c in layout.seq if any(f"lag_{k}." in c for k in (1, 2, 3, 6, 12, 24, 35))]
    cols_5m = list(layout.bar) + seq_key_lags
    cols_1h = list(layout.c1h)
    cols_4h = list(layout.c4h)
    scols = cols_5m + cols_1h + cols_4h
    feat_names = scols + plan_cols

    y_out_tr = np.where(p_tr["Y_TP_FIRST"] == 1, 0, np.where(p_tr["Y_SL_FIRST"] == 1, 1, 2)).astype(np.int32)
    y_out_va = np.where(p_va["Y_TP_FIRST"] == 1, 0, np.where(p_va["Y_SL_FIRST"] == 1, 1, 2)).astype(np.int32)
    y_win_tr = p_tr["Y_WIN"].to_numpy(np.float32)
    y_win_va = p_va["Y_WIN"].to_numpy(np.float32)

    ts_tr = pd.to_datetime(p_tr["decision_timestamp"])
    fit_mask = (ts_tr < "2021-03-01").to_numpy()
    cal_mask = (ts_tr >= "2021-03-01").to_numpy()

    X_tr = build_X(norm_s_tr, plan_f_tr, p_tr["state_idx"].to_numpy(), scols, plan_cols)
    X_va = build_X(norm_s_va, plan_f_va, p_va["state_idx"].to_numpy(), scols, plan_cols)

    n5, n1, n4, np_ = len(cols_5m), len(cols_1h), len(cols_4h), len(plan_cols)
    i5 = list(range(0, n5))
    i1 = list(range(n5, n5 + n1))
    i4 = list(range(n5 + n1, n5 + n1 + n4))
    ip = list(range(n5 + n1 + n4, n5 + n1 + n4 + np_))

    constraints = {
        "A_constrained": [i5 + ip, i1 + ip, i4 + ip],
        "B_free": None,
    }

    subset_50k = np.linspace(0, len(p_va) - 1, ROWS, dtype=np.int64)
    days_va = pd.to_datetime(s_va["decision_open_ts"]).dt.floor("D").to_numpy()
    days_rows = days_va[p_va["state_idx"].to_numpy()]

    results: dict[str, dict] = {}
    models: dict[str, lgb.LGBMClassifier] = {}
    val_proba: dict[str, np.ndarray] = {}

    for name, cons in constraints.items():
        print(f"=== fitting {name} ===", flush=True)
        t_fit = time.time()
        model = lgb.LGBMClassifier(
            objective="multiclass", num_class=3,
            random_state=args.seed,
            interaction_constraints=cons,
            **PARAMS,
        )
        model.fit(
            X_tr[fit_mask], y_out_tr[fit_mask],
            eval_set=[(X_tr[cal_mask], y_out_tr[cal_mask])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        proba = model.predict_proba(X_va)
        # Inner-TRAIN temperature, then apply the same T on VAL.
        t_temp = calibrate_temperature(model.predict_proba(X_tr[cal_mask]), y_out_tr[cal_mask])
        p_cal = np.clip(proba, 1e-12, 1.0) ** (1.0 / t_temp)
        p_cal /= p_cal.sum(axis=1, keepdims=True)
        nll_rows = nll_multiclass(p_cal[subset_50k], y_out_va[subset_50k])
        results[name] = {
            "interaction_constraints": "none" if cons is None else "5m+plan | 1h+plan | 4h+plan",
            "best_iteration": int(model.best_iteration_ or 0),
            "n_features": int(X_tr.shape[1]),
            "temperature": t_temp,
            "wall_s": round(time.time() - t_fit, 2),
            "nll_outcome_50k": float(nll_rows.mean()),
            "nll_outcome_full_val": float(nll_multiclass(p_cal, y_out_va).mean()),
        }
        models[name] = model
        val_proba[name] = p_cal
        print(name, results[name], flush=True)

    # Paired per-row NLL delta B - A, day-block bootstrap over independent days.
    nll_A = nll_multiclass(val_proba["A_constrained"][subset_50k], y_out_va[subset_50k])
    nll_B = nll_multiclass(val_proba["B_free"][subset_50k], y_out_va[subset_50k])
    diff = nll_B - nll_A
    d_days = days_rows[subset_50k]
    lo, hi, mean_boot, n_days = bootstrap_days(d_days, diff, draws=args.boot)

    # ---- Economic layer: locked intra-state selection protocol, TP=1.5R ----
    base_cols = [
        "plan_id", "state_idx", "tp_r", "horizon", "sl_pct", "NET_RETURN",
        "MFE", "MAE", "TIME_TO_TP", "TIME_TO_SL", "Y_TP_FIRST", "Y_SL_FIRST",
    ]
    p_va_tp15 = p_va.loc[(p_va["tp_r"] == 1.5).to_numpy(), base_cols].reset_index(drop=True)
    p_tr_tp15 = p_tr.loc[(p_tr["tp_r"] == 1.5).to_numpy(), base_cols].reset_index(drop=True)

    # Conditional timeout mean return, learned on TRAIN only.
    timeout_mean = {}
    for (tp, h), g in p_tr[p_tr["TIMEOUT"] == 1].groupby(["tp_r", "horizon"]):
        timeout_mean[(float(tp), int(h))] = float(g["NET_RETURN"].mean())

    def analytical_ev(proba: np.ndarray, plans: pd.DataFrame) -> np.ndarray:
        tp_r = plans["tp_r"].to_numpy(np.float32)
        sl_pct = plans["sl_pct"].to_numpy(np.float32)
        fee_r = 0.005 / sl_pct
        to_r = np.array(
            [timeout_mean.get((float(t), int(h)), -0.15) for t, h in zip(plans["tp_r"], plans["horizon"])],
            dtype=np.float32,
        )
        return (
            proba[:, 0] * (tp_r - fee_r)
            + proba[:, 1] * (-1.0 - fee_r)
            + proba[:, 2] * (to_r - fee_r)
        )

    va_meta = s_va[["state_id", "decision_open_ts"]].copy().reset_index(drop=True)
    va_meta["day"] = pd.to_datetime(va_meta["decision_open_ts"]).dt.floor("D")
    va_meta["year"] = pd.to_datetime(va_meta["decision_open_ts"]).dt.year

    tp15_va_idx = np.flatnonzero((p_va["tp_r"] == 1.5).to_numpy())
    tp15_tr_idx = np.flatnonzero((p_tr["tp_r"] == 1.5).to_numpy())

    econ: dict[str, dict] = {}
    chosen_net: dict[str, dict[int, float]] = {}
    for name in ("A_constrained", "B_free"):
        tr_scores = analytical_ev(models[name].predict_proba(X_tr[tp15_tr_idx]), p_tr_tp15)
        va_scores = analytical_ev(val_proba[name][tp15_va_idx], p_va_tp15)
        econ[name] = evaluate_selection_protocol(
            name,
            tr_scores,
            p_tr.loc[tp15_tr_idx, "state_idx"].to_numpy(np.int64),
            len(s_tr),
            va_scores,
            p_va_tp15,
            va_meta,
            draws=args.draws,
        )
        # realised net at 0.5% for the chosen plan of each state, for paired delta
        n_states = len(va_meta)
        groups: dict[int, list[int]] = {}
        for i, s in enumerate(p_va_tp15["state_idx"].to_numpy(int)):
            groups.setdefault(int(s), []).append(i)
        pick = {}
        for s, idx in groups.items():
            idx = np.array(idx)
            pick[s] = float(p_va_tp15["NET_RETURN"].to_numpy()[idx[int(np.argmax(va_scores[idx]))]])
        chosen_net[name] = pick

    # Paired economic delta B - A on the states selected by both.
    common = sorted(set(chosen_net["A_constrained"]) & set(chosen_net["B_free"]))
    d_econ = np.array([chosen_net["B_free"][s] - chosen_net["A_constrained"][s] for s in common])
    e_days = va_meta.loc[common, "day"].to_numpy()
    e_lo, e_hi, e_mean, e_ndays = bootstrap_days(e_days, d_econ, draws=args.boot)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": "Does the 1h/4h context modulate the 5m reading, or only add a main effect?",
        "design": {
            "seed": args.seed,
            "learner": f"LightGBM multiclass (same hyperparameters, seed {args.seed})",
            "features": "same columns in A and B: 5m compact + 1h + 4h + plan",
            "A_constrained": "trees may not mix 5m with 1h/4h (plan allowed with every scale)",
            "B_free": "no interaction constraint",
            "fit": "TRAIN < 2021-03-01",
            "early_stop_and_temperature": "TRAIN >= 2021-03-01 only",
            "eval": "exact 50k VAL rows + full VAL; selection on TP=1.5R",
            "test_split_touched": False,
        },
        "nll": {
            "A_constrained": results["A_constrained"],
            "B_free": results["B_free"],
            "delta_B_minus_A_50k": float(diff.mean()),
            "delta_B_minus_A_ci95": [lo, hi],
            "delta_B_minus_A_days": n_days,
            "fraction_rows_B_better": float((diff < 0).mean()),
            "verdict": (
                "context interacts with 5m" if hi < 0
                else "no measurable interaction" if lo <= 0 <= hi
                else "context interaction goes the wrong way"
            ),
        },
        "economics": {
            "A_constrained": econ["A_constrained"],
            "B_free": econ["B_free"],
            "paired_delta_B_minus_A_r": float(d_econ.mean()) if len(d_econ) else None,
            "paired_delta_ci95": [e_lo, e_hi],
            "paired_delta_days": e_ndays,
        },
        "wall_s": round(time.time() - t0, 2),
        "fee_verified": False,
        "note": "0.5% / 0.2% RT are reference scenarios, not broker-verified fees.",
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("nll", "wall_s")}, indent=1), flush=True)
    print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
