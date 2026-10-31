#!/usr/bin/env python
"""Directional metric: TP before SL, among plans that actually resolved.

Why this metric: the 3-class NLL (TP / SL / TIMEOUT) is dominated by plan
geometry and volatility, and TIMEOUT is ~70% of the mass. A higher-timeframe
context that informs *direction* is diluted in that average.

Here we keep only resolved plans (Y_TP_FIRST + Y_SL_FIRST == 1) and ask the
clean question: given a plan that will be resolved, does the model rank TP
before SL better when 1h/4h are available, and better when 5m x 1h/4h
interactions are allowed?

Variants (same learner, same rows, same splits, same hyperparameters):
  - 5m_only
  - 5m_plus_1h
  - 5m_plus_4h
  - full_free            (5m + 1h + 4h, unconstrained)
  - full_constrained     (5m + 1h + 4h, no cross-timeframe interaction)

Reports AUC, NLL, Brier globally and per year (2022 / 2023), plus a day-block
bootstrap CI of each difference vs 5m_only.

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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.models.grouped_perception import build_layout

from challenger_benchmark import (  # noqa: E402
    bootstrap_days,
    extract_plan_features,
    normalize_state_matrix,
)

PARAMS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=6,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    n_jobs=2,
    verbose=-1,
)


def build_X(s_df, p_df, s_idx, scols, pcols):
    s_mat = s_df[scols].to_numpy(np.float32)[s_idx]
    p_mat = p_df[pcols].to_numpy(np.float32)
    return np.hstack([s_mat, p_mat])


def binary_nll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc_by_year(p, y, years):
    out = {}
    for yr in (2022, 2023):
        m = years == yr
        out[str(yr)] = float(roc_auc_score(y[m], p[m])) if m.sum() and len(np.unique(y[m])) > 1 else None
    out["ALL_VAL"] = float(roc_auc_score(y, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/plan_dataset/train_v2_stride7")
    ap.add_argument("--val", default="data/plan_dataset/val_v2_stride7")
    ap.add_argument("--out", default="data/observability/directional_metric.json")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1729)
    args = ap.parse_args()

    t0 = time.time()
    train_dir, val_dir = ROOT / args.train, ROOT / args.val

    registry = get_feature_registry()
    contract = FeatureAvailabilityContract(registry)
    layout = build_layout(contract.eligible_names(), contract)
    all_state_cols = list(layout.names)

    s_tr = pq.read_table(train_dir / "states.parquet").to_pandas()
    p_tr = pq.read_table(train_dir / "plans.parquet").to_pandas()
    s_va = pq.read_table(val_dir / "states.parquet").to_pandas()
    p_va = pq.read_table(val_dir / "plans.parquet").to_pandas()

    p_tr["state_idx"] = p_tr["state_id"].map({s: i for i, s in enumerate(s_tr["state_id"])}).to_numpy(np.int32)
    p_va["state_idx"] = p_va["state_id"].map({s: i for i, s in enumerate(s_va["state_id"])}).to_numpy(np.int32)

    norm_s_tr = normalize_state_matrix(s_tr, all_state_cols)
    norm_s_va = normalize_state_matrix(s_va, all_state_cols)
    plan_f_tr = extract_plan_features(p_tr)
    plan_f_va = extract_plan_features(p_va)
    plan_cols = list(plan_f_tr.columns)

    seq_key_lags = [c for c in layout.seq if any(f"lag_{k}." in c for k in (1, 2, 3, 6, 12, 24, 35))]
    cols_5m = list(layout.bar) + seq_key_lags
    cols_1h = list(layout.c1h)
    cols_4h = list(layout.c4h)

    feature_sets = {
        "5m_only": cols_5m,
        "5m_plus_1h": cols_5m + cols_1h,
        "5m_plus_4h": cols_5m + cols_4h,
        "full_free": cols_5m + cols_1h + cols_4h,
        "full_constrained": cols_5m + cols_1h + cols_4h,
    }

    resolved_tr = (p_tr["Y_TP_FIRST"].to_numpy() + p_tr["Y_SL_FIRST"].to_numpy()) == 1
    resolved_va = (p_va["Y_TP_FIRST"].to_numpy() + p_va["Y_SL_FIRST"].to_numpy()) == 1
    y_tr = p_tr["Y_TP_FIRST"].to_numpy(np.int32)
    y_va = p_va["Y_TP_FIRST"].to_numpy(np.int32)

    ts_tr = pd.to_datetime(p_tr["decision_timestamp"])
    fit_mask = (ts_tr < "2021-03-01").to_numpy() & resolved_tr
    cal_mask = (ts_tr >= "2021-03-01").to_numpy() & resolved_tr

    years_va = pd.to_datetime(s_va["decision_open_ts"]).dt.year.to_numpy()[p_va["state_idx"].to_numpy()]
    days_va = pd.to_datetime(s_va["decision_open_ts"]).dt.floor("D").to_numpy()[p_va["state_idx"].to_numpy()]

    # Reference predictions, for paired cI on resolved VAL rows.
    results: dict[str, dict] = {}
    preds: dict[str, np.ndarray] = {}

    for name, scols in feature_sets.items():
        print(f"=== {name} ({len(scols)} state cols) ===", flush=True)
        t_fit = time.time()
        X_tr = build_X(norm_s_tr, plan_f_tr, p_tr["state_idx"].to_numpy(), scols, plan_cols)
        X_va = build_X(norm_s_va, plan_f_va, p_va["state_idx"].to_numpy(), scols, plan_cols)

        constraints = None
        if name == "full_constrained":
            n5, n1, n4, npl = len(cols_5m), len(cols_1h), len(cols_4h), len(plan_cols)
            i5 = list(range(0, n5))
            i1 = list(range(n5, n5 + n1))
            i4 = list(range(n5 + n1, n5 + n1 + n4))
            ip = list(range(n5 + n1 + n4, n5 + n1 + n4 + npl))
            constraints = [i5 + ip, i1 + ip, i4 + ip]

        model = lgb.LGBMClassifier(
            objective="binary",
            random_state=args.seed,
            interaction_constraints=constraints,
            **PARAMS,
        )
        model.fit(
            X_tr[fit_mask], y_tr[fit_mask],
            eval_set=[(X_tr[cal_mask], y_tr[cal_mask])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        pv = model.predict_proba(X_va[resolved_va])[:, 1]
        preds[name] = pv
        yv = y_va[resolved_va]
        results[name] = {
            "n_state_cols": len(scols),
            "n_resolved_val": int(resolved_va.sum()),
            "best_iteration": int(model.best_iteration_ or 0),
            "auc": auc_by_year(pv, yv, years_va[resolved_va]),
            "nll": float(binary_nll(pv, yv).mean()),
            "brier": float(np.mean((pv - yv) ** 2)),
            "wall_s": round(time.time() - t_fit, 2),
        }
        print(name, json.dumps(results[name], default=str), flush=True)

    # Paired day-block bootstrap vs 5m_only, on resolved VAL rows.
    yv = y_va[resolved_va]
    dv = days_va[resolved_va]
    ref = preds["5m_only"]
    nll_ref = binary_nll(ref, yv)

    comparisons = {}
    rng = np.random.default_rng(1729)
    unique_days = np.unique(dv)
    day_index = {d: np.flatnonzero(dv == d) for d in unique_days}
    for name in feature_sets:
        if name == "5m_only":
            continue
        p = preds[name]
        dnll = binary_nll(p, yv) - nll_ref
        # Row-weighted day-block bootstrap matches the row-weighted point estimate dnll.mean()
        lo, hi, mean_boot, nd = bootstrap_days(dv, dnll, draws=args.boot, weighted=True)
        lo_unw, hi_unw, mean_unw, _ = bootstrap_days(dv, dnll, draws=args.boot, weighted=False)
        day_mean_est = float(pd.DataFrame({"d": dv, "v": dnll}).groupby("d")["v"].mean().mean())
        # AUC delta by resampling days
        aucs = []
        for _ in range(min(args.boot, 400)):
            pick = rng.choice(unique_days, size=len(unique_days), replace=True)
            idx = np.concatenate([day_index[d] for d in pick])
            yb = yv[idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs.append(roc_auc_score(yb, p[idx]) - roc_auc_score(yb, ref[idx]))
        aucs = np.array(aucs)
        comparisons[name] = {
            "subtraction_convention": "variant_minus_5m_only (negative delta_nll = improvement over 5m_only)",
            "delta_nll_vs_5m_only": float(dnll.mean()),
            "delta_nll_boot_mean": float(mean_boot),
            "delta_nll_ci95": [lo, hi],
            "delta_nll_day_equal_point": day_mean_est,
            "delta_nll_day_equal_ci95": [lo_unw, hi_unw],
            "delta_auc_vs_5m_only": float(roc_auc_score(yv, p) - roc_auc_score(yv, ref)),
            "delta_auc_ci95": [float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))] if len(aucs) else [None, None],
            "days": int(nd),
            "fraction_rows_better_nll": float((dnll < 0).mean()),
        }
        print(name, json.dumps(comparisons[name]), flush=True)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": "Among resolved plans, does 1h/4h context improve TP-before-SL ranking?",
        "design": {
            "target": "Y_TP_FIRST on plans with Y_TP_FIRST + Y_SL_FIRST == 1",
            "fit": "TRAIN < 2021-03-01, resolved plans only",
            "early_stop": "TRAIN >= 2021-03-01, resolved plans only",
            "eval": "VAL resolved plans, 2022 and 2023 separated",
            "seed": args.seed,
            "test_split_touched": False,
        },
        "variants": results,
        "comparisons_vs_5m_only": comparisons,
        "wall_s": round(time.time() - t0, 2),
        "fee_note": "Directional metric is pre-fee; economic consequences are reported by the selection test.",
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
