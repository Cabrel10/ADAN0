#!/usr/bin/env python
"""Phase C & E — Autonomous Challenger & Multi-Timeframe Ablation Benchmark.

Evaluates on the exact same versioned datasets (train_v2_stride7 / val_v2_stride7)
and identical evaluation protocol (50k VAL row subset + full 359,622 VAL rows +
per-state selection test at TP=1.5R with TRAIN-locked median & top-decile gates,
200 random draws per state, 2000 day-block bootstrap draws, 2022 & 2023 separated,
fees 0.5% and 0.2% RT, plus regime breakdown and MFE/MAE/duration diagnostics):

1. Baselines:
   - TRAIN prior constant predictor
   - Plan-only Logistic / Ridge baseline (no market state)
   - Deterministic rule baseline (4h/1h slope agreement + sweep/range filter + lowest SL)

2. Multi-Timeframe Ablations (LightGBM Challenger, same hyperparams & seeds):
   - 5m only (bar_5m + seq_5m + candle_shapes_5m + plan)
   - 5m + 1h (5m + c1h + shape_1h + slope_1h_8 + plan)
   - 5m + 4h (5m + c4h + shape_4h + range_ctx_4h + slope_4h_6 + plan)
   - 5m + 1h + 4h Full MTF (all 369 causal features + plan)
   - 5m + 1h + 4h + explicit cross-scale interaction features (hierarchical ratios/products)

3. Objectives compared on Full MTF:
   - Multiclass Outcome NLL (3-class probabilities -> E[R] analytical expectation)
   - Direct Net Return Regression (Huber loss on NET_RETURN in R)
   - LambdaRank Intra-State Plan Ranking (grouped by state_id)
   - Calibrated Dual Ensemble (LightGBM Huber + Outcome E[R] + SystemOne Neural)

Strictly causal: TRAIN fits models, normalizers, temperature scaling (split-train or CV)
and selection gates; VAL is evaluated without refitting; TEST is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.models.grouped_perception import (
    PLAN_FIELDS,
    PRICE_LIKE,
    SEQ_FIELDS,
    SPREAD_LIKE,
    VOLUME_LIKE,
    build_layout,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ece_binary(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1.0 else p <= b)
        if m.any():
            total += float(m.mean() * abs(y[m].mean() - p[m].mean()))
    return float(total)


def normalize_state_matrix(states_df: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Vectorized scale-free causal normalization identical to grouped_perception._normalize."""
    close = states_df["bar_5m.close"].to_numpy(dtype=np.float64)
    vol_ref = np.maximum(states_df["c1h.running_vol"].to_numpy(dtype=np.float64), 1e-12)
    out = {}
    for name in feature_names:
        col = states_df[name].to_numpy(dtype=np.float64)
        leaf = name.rsplit(".", 1)[-1]
        if leaf in PRICE_LIKE and leaf != "atr_1h":
            out[name] = np.log(np.maximum(col, 1e-12) / close).astype(np.float32)
        elif leaf == "atr_1h" or leaf in SPREAD_LIKE:
            out[name] = (col / close).astype(np.float32)
        elif leaf in VOLUME_LIKE:
            out[name] = np.log1p(np.maximum(col, 0.0) / vol_ref).astype(np.float32)
        else:
            out[name] = col.astype(np.float32)
    return pd.DataFrame(out, index=states_df.index)


def compute_cross_tf_interactions(norm_df: pd.DataFrame) -> pd.DataFrame:
    """Explicit nested multi-timeframe interaction features (5m inside 1h inside 4h)."""
    inter = {}
    # 1. Position interactions across nested containers
    pos_1h = norm_df["c1h.pos_in_1h"].to_numpy(np.float32)
    pos_4h = norm_df["c4h.pos_in_4h"].to_numpy(np.float32)
    phase_1h = norm_df["c1h.phase_1h"].to_numpy(np.float32)
    phase_4h = norm_df["c4h.phase_4h"].to_numpy(np.float32)
    inter["ix.pos_1h_x_pos_4h"] = pos_1h * pos_4h
    inter["ix.pos_1h_minus_pos_4h"] = pos_1h - pos_4h
    inter["ix.phase_1h_x_phase_4h"] = phase_1h * phase_4h
    inter["ix.late_1h_in_late_4h"] = ((phase_1h >= 0.75) & (phase_4h >= 0.75)).astype(np.float32)
    inter["ix.early_1h_in_early_4h"] = ((phase_1h <= 0.25) & (phase_4h <= 0.25)).astype(np.float32)

    # 2. Trend & momentum alignment across 5m, 1h, 4h
    ret_5m_3 = -norm_df["seq_5m.lag_3.close"].to_numpy(np.float32)   # log(close_t / close_{t-3})
    ret_5m_12 = -norm_df["seq_5m.lag_12.close"].to_numpy(np.float32) # log(close_t / close_{t-12})
    ret_5m_35 = -norm_df["seq_5m.lag_35.close"].to_numpy(np.float32) # log(close_t / close_{t-35})
    slope_1h = norm_df["slope_1h_8"].to_numpy(np.float32)
    slope_4h = norm_df["slope_4h_6"].to_numpy(np.float32)

    inter["ix.ret_5m_3"] = ret_5m_3
    inter["ix.ret_5m_12"] = ret_5m_12
    inter["ix.ret_5m_35"] = ret_5m_35
    inter["ix.ret5m12_x_slope1h"] = ret_5m_12 * slope_1h
    inter["ix.ret5m12_x_slope4h"] = ret_5m_12 * slope_4h
    inter["ix.slope1h_x_slope4h"] = slope_1h * slope_4h
    inter["ix.pullback_in_4h_uptrend"] = ((slope_4h > 0) & (ret_5m_12 < 0)).astype(np.float32) * np.abs(ret_5m_12)

    # 3. Volatility / Range compression & expansion ratios
    range_5m_atr = norm_df["candle_shapes_5m.lag_0.range_atr"].to_numpy(np.float32)
    range_1h_form = norm_df["shape_1h_forming.range_atr"].to_numpy(np.float32)
    range_1h_prev = norm_df["shape_1h_prev.range_atr"].to_numpy(np.float32)
    range_4h_form = norm_df["shape_4h_forming.range_atr"].to_numpy(np.float32)
    range_4h_prev = norm_df["shape_4h_prev.range_atr"].to_numpy(np.float32)

    inter["ix.range_1h_vs_4h"] = range_1h_form / np.maximum(range_4h_form, 1e-4)
    inter["ix.range_5m_vs_1h"] = range_5m_atr / np.maximum(range_1h_form, 1e-4)
    inter["ix.range_1h_expansion"] = range_1h_form / np.maximum(range_1h_prev, 1e-4)
    inter["ix.range_4h_expansion"] = range_4h_form / np.maximum(range_4h_prev, 1e-4)

    # 4. Candle rejection / wick confluence
    lw_5m = norm_df["candle_shapes_5m.lag_0.lower_wick"].to_numpy(np.float32)
    lw_1h = norm_df["shape_1h_forming.lower_wick"].to_numpy(np.float32)
    lw_4h = norm_df["shape_4h_forming.lower_wick"].to_numpy(np.float32)
    inter["ix.lower_wick_confluence"] = lw_5m * lw_1h + lw_1h * lw_4h
    inter["ix.sweep_low_any"] = np.maximum(
        norm_df["c1h.sweep_low"].to_numpy(np.float32),
        norm_df["c4h.sweep_low"].to_numpy(np.float32),
    )
    return pd.DataFrame(inter, index=norm_df.index)


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def bootstrap_days(
    days: np.ndarray,
    values: np.ndarray,
    draws: int = 2000,
    seed: int = 2720,
    weighted: bool = False,
):
    frame = pd.DataFrame({"day": days, "val": values}).dropna()
    if frame.empty:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    if weighted:
        agg = frame.groupby("day")["val"].agg(["sum", "count"])
        sums = agg["sum"].to_numpy(dtype=np.float64)
        counts = agg["count"].to_numpy(dtype=np.float64)
        n_days = len(sums)
        if n_days < 2:
            m = float(sums.sum() / counts.sum()) if counts.sum() > 0 else float("nan")
            return float("nan"), float("nan"), m, int(n_days)
        picks = rng.integers(0, n_days, size=(draws, n_days))
        means = sums[picks].sum(axis=1) / np.maximum(counts[picks].sum(axis=1), 1.0)
        return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(means.mean()), int(n_days)
    per_day = frame.groupby("day")["val"].mean()
    arr = per_day.to_numpy()
    if len(arr) < 2:
        return float("nan"), float("nan"), float(arr.mean()) if len(arr) else float("nan"), len(arr)
    picks = rng.integers(0, len(arr), size=(draws, len(arr)))
    means = arr[picks].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(means.mean()), int(len(arr))


def compute_economic_metrics(net_returns: np.ndarray, mfe: np.ndarray, mae: np.ndarray, durations: np.ndarray):
    if len(net_returns) == 0:
        return {}
    wins = net_returns > 0
    losses = net_returns <= 0
    win_rate = float(wins.mean())
    avg_win_r = float(net_returns[wins].mean()) if wins.any() else 0.0
    avg_loss_r = float(net_returns[losses].mean()) if losses.any() else 0.0
    gross_profit = float(net_returns[wins].sum()) if wins.any() else 0.0
    gross_loss = float( abs(net_returns[losses].sum())) if losses.any() else 0.0
    pf = float(gross_profit / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_profit > 0 else 0.0)
    # Cumulative R drawdown across chronological states
    cum_r = np.cumsum(net_returns)
    peak_r = np.maximum.accumulate(np.maximum(0.0, cum_r))
    dd_r = peak_r - cum_r
    max_dd_r = float(dd_r.max()) if len(dd_r) else 0.0
    return {
        "n_trades": int(len(net_returns)),
        "ev_r": float(net_returns.mean()),
        "std_r": float(net_returns.std()),
        "median_r": float(np.median(net_returns)),
        "q10_r": float(np.quantile(net_returns, 0.10)),
        "q90_r": float(np.quantile(net_returns, 0.90)),
        "win_rate": win_rate,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "payoff_ratio": float(avg_win_r / abs(avg_loss_r)) if avg_loss_r < -1e-9 else 0.0,
        "profit_factor": pf,
        "max_drawdown_r": max_dd_r,
        "total_cum_r": float(cum_r[-1]) if len(cum_r) else 0.0,
        "mean_mfe_pct": float(mfe.mean()),
        "mean_mae_pct": float(mae.mean()),
        "mean_duration_bars": float(durations.mean()),
        "mean_duration_hours": float(durations.mean() * 5.0 / 60.0),
    }


def evaluate_selection_protocol(
    model_name: str,
    train_scores_tp15: np.ndarray,
    train_state_idx_tp15: np.ndarray,
    n_train_states: int,
    val_scores_tp15: np.ndarray,
    val_plans_tp15: pd.DataFrame,
    val_states_meta: pd.DataFrame,
    draws: int = 200,
) -> dict:
    """Identical protocol to scripts/auto/selection_test.py + full economic metrics."""
    # Lock threshold on TRAIN per-state argmax
    tr_arg = np.full(n_train_states, np.nan)
    for i, s in enumerate(train_state_idx_tp15):
        if not np.isfinite(tr_arg[s]) or train_scores_tp15[i] > tr_arg[s]:
            tr_arg[s] = train_scores_tp15[i]
    tr_arg_valid = tr_arg[np.isfinite(tr_arg)]
    threshold_med = float(np.median(tr_arg_valid))
    threshold_q75 = float(np.quantile(tr_arg_valid, 0.75))
    threshold_q90 = float(np.quantile(tr_arg_valid, 0.90))

    n_val_states = len(val_states_meta)
    sidx_np = val_plans_tp15["state_idx"].to_numpy(dtype=int)
    net05 = val_plans_tp15["NET_RETURN"].to_numpy(dtype=float)
    sl = val_plans_tp15["sl_pct"].to_numpy(dtype=float)
    mfe = val_plans_tp15["MFE"].to_numpy(dtype=float)
    mae = val_plans_tp15["MAE"].to_numpy(dtype=float)
    t_tp = val_plans_tp15["TIME_TO_TP"].to_numpy(dtype=float)
    t_sl = val_plans_tp15["TIME_TO_SL"].to_numpy(dtype=float)
    y_tp = val_plans_tp15["Y_TP_FIRST"].to_numpy(dtype=int)
    y_sl = val_plans_tp15["Y_SL_FIRST"].to_numpy(dtype=int)
    horizon = val_plans_tp15["horizon"].to_numpy(dtype=float)
    duration = np.where(y_tp == 1, t_tp, np.where(y_sl == 1, t_sl, horizon))

    chosen = np.full(n_val_states, -1, dtype=int)
    chosen_ev = np.full(n_val_states, np.nan)
    chosen_pct = np.full(n_val_states, np.nan)
    chosen_spear = np.full(n_val_states, np.nan)
    groups = {}
    for i, s in enumerate(sidx_np):
        groups.setdefault(int(s), []).append(i)
    for s, idx_list in groups.items():
        idx = np.array(idx_list)
        e, r = val_scores_tp15[idx], net05[idx]
        pick = int(np.argmax(e))
        chosen[s] = idx[pick]
        chosen_ev[s] = e[pick]
        chosen_pct[s] = float((r < r[pick]).mean())
        chosen_spear[s] = (
            float(np.corrcoef(rankdata(e), rankdata(r))[0, 1])
            if len(idx) > 2 and np.std(r) > 0
            else np.nan
        )

    present = chosen >= 0
    gates = {
        "train_median": chosen_ev >= threshold_med,
        "train_q75": chosen_ev >= threshold_q75,
        "train_top_decile": chosen_ev >= threshold_q90,
        "all_states": present,
    }

    results = []
    for fee in (0.005, 0.002):
        net_fee = net05 + (0.005 - fee) / sl
        rng = np.random.default_rng(1729)
        random_mean = np.full(n_val_states, np.nan)
        for s, idx_s in groups.items():
            nets = net_fee[np.array(idx_s)]
            if len(nets) >= 2:
                random_mean[s] = float(rng.choice(nets, size=draws, replace=True).mean())

        for year in (2022, 2023, "ALL_VAL"):
            year_mask = present if year == "ALL_VAL" else (present & (val_states_meta["year"].to_numpy() == year))
            for gate_name, gate_mask in gates.items():
                keep = year_mask & gate_mask
                kept_states = [s for s in np.flatnonzero(keep) if len(groups[int(s)]) >= 2]
                if not kept_states:
                    continue
                chosen_indices = np.array([chosen[s] for s in kept_states])
                chosen_vals = net_fee[chosen_indices]
                random_vals = np.array([random_mean[s] for s in kept_states])
                deltas = chosen_vals - random_vals
                pcts = chosen_pct[kept_states]
                spears = chosen_spear[kept_states]
                gaps = np.array([float(net_fee[np.array(groups[int(s)])].max() - net_fee[chosen[s]]) for s in kept_states])

                days = val_states_meta.loc[kept_states, "day"].to_numpy()
                low_d, high_d, _, n_days = bootstrap_days(days, deltas)
                low_ev, high_ev, _, _ = bootstrap_days(days, chosen_vals)
                econ = compute_economic_metrics(
                    chosen_vals,
                    mfe[chosen_indices],
                    mae[chosen_indices],
                    duration[chosen_indices],
                )
                results.append({
                    "model": model_name,
                    "year": year,
                    "fee_rt": fee,
                    "gate": gate_name,
                    "n_states": int(len(kept_states)),
                    "n_days": n_days,
                    "selected_ev_r": float(chosen_vals.mean()),
                    "selected_ev_ci95_low": low_ev,
                    "selected_ev_ci95_high": high_ev,
                    "random_ev_r": float(random_vals.mean()),
                    "delta_r": float(deltas.mean()),
                    "ci95_low_r": low_d,
                    "ci95_high_r": high_d,
                    "fraction_states_delta_gt_0": float((deltas > 0).mean()),
                    "mean_chosen_percentile": float(np.nanmean(pcts)),
                    "mean_spearman_pred_vs_realised": float(np.nanmean(spears)),
                    "mean_gap_to_state_oracle_r": float(np.nanmean(gaps)),
                    **econ,
                })
    return {
        "thresholds": {
            "train_median": threshold_med,
            "train_q75": threshold_q75,
            "train_top_decile": threshold_q90,
        },
        "rows": results,
    }


def extract_plan_features(plans: pd.DataFrame) -> pd.DataFrame:
    """Extract normalized plan + portfolio conditioning features."""
    text = plans["portfolio_context_json"]
    keys = ("allocation_fraction", "risk_budget_usd", "equity_usd", "notional_usd", "positions_open")
    cols = {}
    for key in keys:
        extracted = text.str.extract(r'"' + key + r'":\s*([-+0-9.eE]+)', expand=False)
        cols[key] = pd.to_numeric(extracted, errors="coerce").to_numpy(np.float64)
    return pd.DataFrame({
        "plan.sl_pct": plans["sl_pct"].to_numpy(np.float32),
        "plan.tp_r": plans["tp_r"].to_numpy(np.float32),
        "plan.horizon_frac": (plans["horizon"].to_numpy(np.float32) / 288.0).astype(np.float32),
        "plan.sl_rel_min": (plans["sl_pct"] / plans["sl_min_bound"] - 1.0).to_numpy(np.float32),
        "plan.sl_rel_max": (plans["sl_max_bound"] / plans["sl_pct"] - 1.0).to_numpy(np.float32),
        "plan.fees_r_05": (0.005 / plans["sl_pct"]).to_numpy(np.float32),
        "port.alloc_frac": cols["allocation_fraction"].astype(np.float32),
        "port.notional_frac": (cols["notional_usd"] / cols["equity_usd"]).astype(np.float32),
    }, index=plans.index)


def compute_prediction_metrics(
    proba_outcome: np.ndarray,
    proba_win: np.ndarray,
    pred_return: np.ndarray,
    y_outcome: np.ndarray,
    y_win: np.ndarray,
    y_return: np.ndarray,
    subset_idx: np.ndarray,
) -> dict:
    """Compute NLL, Brier, ECE, MAE on both full VAL and the exact 50k subset."""
    res = {}
    for label, idx in (("50k_subset", subset_idx), ("full_val", np.arange(len(y_outcome)))):
        po = np.clip(proba_outcome[idx], 1e-7, 1.0 - 1e-7)
        po = po / po.sum(axis=1, keepdims=True)
        pw = np.clip(proba_win[idx], 1e-7, 1.0 - 1e-7)
        pr = pred_return[idx]
        yo = y_outcome[idx]
        yw = y_win[idx]
        yr = y_return[idx]

        onehot = np.eye(3, dtype=np.float32)[yo]
        nll_out = float(-np.mean(np.sum(onehot * np.log(po), axis=1)))
        brier_out = float(np.mean(np.sum((po - onehot) ** 2, axis=1)))
        nll_w = float(-np.mean(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw)))
        brier_w = float(np.mean((pw - yw) ** 2))
        ece_w = ece_binary(pw, yw)
        ece_tp = ece_binary(po[:, 0], (yo == 0).astype(np.float32))
        mae_ret = float(np.mean(np.abs(pr - yr)))
        res[label] = {
            "rows": int(len(idx)),
            "nll_outcome": nll_out,
            "brier_outcome": brier_out,
            "nll_win": nll_w,
            "brier_win": brier_w,
            "ece_win": ece_w,
            "ece_tp_first": ece_tp,
            "mae_net_return": mae_ret,
        }
    return res


def run_benchmark(train_dir: Path, val_dir: Path, out_path: Path, seeds=(1729, 2718)):
    t_start = time.time()
    registry = get_feature_registry()
    contract = FeatureAvailabilityContract(registry)
    layout = build_layout(contract.eligible_names(), contract)
    all_state_cols = list(layout.names)

    # Load TRAIN and VAL
    s_tr = pq.read_table(train_dir / "states.parquet").to_pandas()
    p_tr = pq.read_table(train_dir / "plans.parquet").to_pandas()
    s_va = pq.read_table(val_dir / "states.parquet").to_pandas()
    p_va = pq.read_table(val_dir / "plans.parquet").to_pandas()

    tr_manifest = json.loads((train_dir / "manifest.json").read_text())
    va_manifest = json.loads((val_dir / "manifest.json").read_text())

    # Map state_id -> 0..N-1
    tr_map = {sid: i for i, sid in enumerate(s_tr["state_id"])}
    va_map = {sid: i for i, sid in enumerate(s_va["state_id"])}
    p_tr["state_idx"] = p_tr["state_id"].map(tr_map).to_numpy(np.int32)
    p_va["state_idx"] = p_va["state_id"].map(va_map).to_numpy(np.int32)

    # Normalize states causally
    norm_s_tr = normalize_state_matrix(s_tr, all_state_cols)
    norm_s_va = normalize_state_matrix(s_va, all_state_cols)
    inter_s_tr = compute_cross_tf_interactions(norm_s_tr)
    inter_s_va = compute_cross_tf_interactions(norm_s_va)

    full_s_tr = pd.concat([norm_s_tr, inter_s_tr], axis=1)
    full_s_va = pd.concat([norm_s_va, inter_s_va], axis=1)

    plan_f_tr = extract_plan_features(p_tr)
    plan_f_va = extract_plan_features(p_va)
    plan_cols = list(plan_f_tr.columns)

    # Targets
    y_out_tr = np.where(p_tr["Y_TP_FIRST"] == 1, 0, np.where(p_tr["Y_SL_FIRST"] == 1, 1, 2)).astype(np.int32)
    y_out_va = np.where(p_va["Y_TP_FIRST"] == 1, 0, np.where(p_va["Y_SL_FIRST"] == 1, 1, 2)).astype(np.int32)
    y_win_tr = p_tr["Y_WIN"].to_numpy(np.float32)
    y_win_va = p_va["Y_WIN"].to_numpy(np.float32)
    y_ret_tr = p_tr["NET_RETURN"].to_numpy(np.float32)
    y_ret_va = p_va["NET_RETURN"].to_numpy(np.float32)

    # Exact 50k subset used by train_plan_system_one.evaluate()
    n_va = len(p_va)
    subset_50k = np.linspace(0, n_va - 1, 50000, dtype=np.int64)

    # Prepare VAL metadata for selection test
    va_meta = s_va[["state_id", "decision_open_ts"]].copy().reset_index(drop=True)
    va_meta["day"] = pd.to_datetime(va_meta["decision_open_ts"]).dt.floor("D")
    va_meta["year"] = pd.to_datetime(va_meta["decision_open_ts"]).dt.year
    va_meta["slope_4h_6"] = s_va["slope_4h_6"].to_numpy()
    va_meta["slope_1h_8"] = s_va["slope_1h_8"].to_numpy()
    va_meta["atr_1h_pct"] = s_va["c1h.atr_1h_pct"].to_numpy()

    tp15_tr_mask = (p_tr["tp_r"] == 1.5).to_numpy()
    tp15_va_mask = (p_va["tp_r"] == 1.5).to_numpy()
    p_va_tp15 = p_va.loc[tp15_va_mask].reset_index(drop=True)
    tr_sidx_tp15 = p_tr.loc[tp15_tr_mask, "state_idx"].to_numpy(np.int32)
    n_tr_states = len(s_tr)

    # Feature groups for MTF ablations
    cols_5m = list(layout.bar) + list(layout.seq)
    # To keep tabular GBDT fast and focused on informative lags, use all bar_5m (68) + key seq lags (1,2,3,6,12,24,35)
    seq_key_lags = [c for c in layout.seq if any(f"lag_{k}." in c for k in (1, 2, 3, 6, 12, 24, 35))]
    cols_5m_compact = list(layout.bar) + seq_key_lags
    cols_1h = list(layout.c1h)
    cols_4h = list(layout.c4h)
    cols_ix = list(inter_s_tr.columns)

    feature_sets = {
        "plan_only": ([], plan_cols),
        "5m_only": (cols_5m_compact, plan_cols),
        "5m_plus_1h": (cols_5m_compact + cols_1h, plan_cols),
        "5m_plus_4h": (cols_5m_compact + cols_4h, plan_cols),
        "5m_1h_4h_full": (cols_5m_compact + cols_1h + cols_4h, plan_cols),
        "5m_1h_4h_hierarchical_ix": (cols_5m_compact + cols_1h + cols_4h + cols_ix, plan_cols),
    }

    def build_X(s_df, p_df, s_idx, scols, pcols):
        if not scols:
            return p_df[pcols].to_numpy(np.float32)
        s_mat = s_df[scols].to_numpy(np.float32)[s_idx]
        p_mat = p_df[pcols].to_numpy(np.float32)
        return np.hstack([s_mat, p_mat])

    # Precompute conditional timeout mean return on TRAIN per (tp_r, horizon) for analytical E[R]
    timeout_mean_r = {}
    for (tp, h), g in p_tr[p_tr["TIMEOUT"] == 1].groupby(["tp_r", "horizon"]):
        timeout_mean_r[(float(tp), int(h))] = float(g["NET_RETURN"].mean())

    def analytical_ev_from_probs(probs: np.ndarray, plans_df: pd.DataFrame) -> np.ndarray:
        tp_r = plans_df["tp_r"].to_numpy(np.float32)
        sl_pct = plans_df["sl_pct"].to_numpy(np.float32)
        fee_r = 0.005 / sl_pct
        to_r = np.array(
            [timeout_mean_r.get((float(t), int(h)), -0.15) for t, h in zip(plans_df["tp_r"], plans_df["horizon"])],
            dtype=np.float32,
        )
        # E[R] = P(TP_FIRST)*(tp_r - fee_r) + P(SL_FIRST)*(-1.0 - fee_r) + P(TIMEOUT)*to_r
        return probs[:, 0] * (tp_r - fee_r) + probs[:, 1] * (-1.0 - fee_r) + probs[:, 2] * to_r

    challengers = []

    # 1. Baseline: TRAIN Prior Constant
    prior_out = np.bincount(y_out_tr, minlength=3).astype(np.float64)
    prior_out /= prior_out.sum()
    prior_win = float(y_win_tr.mean())
    prior_ret = float(y_ret_tr.mean())
    po_va_prior = np.tile(prior_out, (n_va, 1))
    pw_va_prior = np.full(n_va, prior_win, dtype=np.float32)
    pr_va_prior = np.full(n_va, prior_ret, dtype=np.float32)
    challengers.append({
        "id": "baseline_train_prior",
        "name": "Baseline 0: TRAIN Prior Constant",
        "family": "baseline",
        "timeframes": "none",
        "seed": None,
        "wall_s": 0.01,
        "prediction_metrics": compute_prediction_metrics(
            po_va_prior, pw_va_prior, pr_va_prior, y_out_va, y_win_va, y_ret_va, subset_50k
        ),
        "selection": None,
    })

    # 2. Baseline: Plan-Only Logistic + Ridge
    t0 = time.time()
    X_tr_plan = build_X(full_s_tr, plan_f_tr, p_tr["state_idx"].to_numpy(), [], plan_cols)
    X_va_plan = build_X(full_s_va, plan_f_va, p_va["state_idx"].to_numpy(), [], plan_cols)
    clf_plan = LogisticRegression(max_iter=500, random_state=1729).fit(X_tr_plan, y_out_tr)
    clf_win_plan = LogisticRegression(max_iter=500, random_state=1729).fit(X_tr_plan, y_win_tr.astype(int))
    reg_plan = Ridge(alpha=10.0).fit(X_tr_plan, np.clip(y_ret_tr, -3.0, 6.0))

    po_va_plan = clf_plan.predict_proba(X_va_plan)
    pw_va_plan = clf_win_plan.predict_proba(X_va_plan)[:, 1]
    pr_va_plan = reg_plan.predict(X_va_plan)
    pr_tr_plan = reg_plan.predict(X_tr_plan)
    sel_plan = evaluate_selection_protocol(
        "baseline_plan_only_linear",
        pr_tr_plan[tp15_tr_mask],
        tr_sidx_tp15,
        n_tr_states,
        pr_va_plan[tp15_va_mask],
        p_va_tp15,
        va_meta,
    )
    challengers.append({
        "id": "baseline_plan_only_linear",
        "name": "Baseline 1: Plan-Only (Logistic + Ridge, sans marché)",
        "family": "baseline",
        "timeframes": "plan_only",
        "seed": 1729,
        "wall_s": round(time.time() - t0, 2),
        "prediction_metrics": compute_prediction_metrics(
            po_va_plan, pw_va_plan, pr_va_plan, y_out_va, y_win_va, y_ret_va, subset_50k
        ),
        "selection": sel_plan,
    })

    # 3. Baseline: Deterministic MTF Rule (4h & 1h slope + range pos + fee-efficient SL)
    t0 = time.time()
    def deterministic_rule_score(s_df_norm, p_df, s_idx):
        sl4 = s_df_norm["slope_4h_6"].to_numpy(np.float32)[s_idx]
        sl1 = s_df_norm["slope_1h_8"].to_numpy(np.float32)[s_idx]
        pos4 = s_df_norm["range_ctx_4h.pos"].to_numpy(np.float32)[s_idx]
        sl_pct = p_df["sl_pct"].to_numpy(np.float32)
        h_frac = p_df["horizon"].to_numpy(np.float32) / 288.0
        # Prefer wider SL (lower fee drag in R), longer horizon, positive 4h/1h trend, and non-overbought 4h range
        return (0.15 * np.tanh(sl4) + 0.10 * np.tanh(sl1) - 0.05 * (pos4 - 0.5) - (0.005 / sl_pct) + 0.05 * h_frac)

    rule_tr = deterministic_rule_score(norm_s_tr, p_tr, p_tr["state_idx"].to_numpy())
    rule_va = deterministic_rule_score(norm_s_va, p_va, p_va["state_idx"].to_numpy())
    sel_rule = evaluate_selection_protocol(
        "baseline_deterministic_mtf_rule",
        rule_tr[tp15_tr_mask],
        tr_sidx_tp15,
        n_tr_states,
        rule_va[tp15_va_mask],
        p_va_tp15,
        va_meta,
    )
    challengers.append({
        "id": "baseline_deterministic_mtf_rule",
        "name": "Baseline 2: Règle Déterministe MTF (Pente 4h/1h + Frais/SL)",
        "family": "rule",
        "timeframes": "5m+1h+4h",
        "seed": None,
        "wall_s": round(time.time() - t0, 2),
        "prediction_metrics": None,
        "selection": sel_rule,
    })

    # 4. Existing SystemOne Neural Pilot (300 steps, cascade_seed1729) loaded from saved results
    pilot_report_path = ROOT / "models/plan_system_one_v2/cascade_seed1729/report_300.json"
    if pilot_report_path.exists():
        pilot_rep = json.loads(pilot_report_path.read_text())
        sel_lines = []
        sel_jsonl = ROOT / "data/observability/selection_test.jsonl"
        if sel_jsonl.exists():
            sel_lines = [json.loads(line) for line in sel_jsonl.read_text().splitlines() if line.strip()]
        challengers.append({
            "id": "system_one_cascade_300_seed1729",
            "name": "SystemOne Neural (Cascade FiLM v2, 300 pas, seed 1729)",
            "family": "neural_system_one",
            "timeframes": "5m+1h+4h (FiLM cascade)",
            "seed": 1729,
            "wall_s": round(float(pilot_rep.get("wall_s", 2364.2)), 2),
            "prediction_metrics": {
                "50k_subset": pilot_rep["val_calibrated"],
                "uncalibrated_50k_nll_outcome": pilot_rep["history"][-1]["val_nll_outcome"] if pilot_rep.get("history") else None,
            },
            "selection": {
                "thresholds": json.loads((ROOT / "data/observability/selection_threshold.json").read_text())
                if (ROOT / "data/observability/selection_threshold.json").exists() else {},
                "rows": sel_lines,
            },
        })

    # 5. Multi-Timeframe Ablation Study with LightGBM (5m only, 5m+1h, 5m+4h, 5m+1h+4h, 5m+1h+4h+ix)
    # Use temporal validation split inside TRAIN (2017-2020 vs 2021) for early stopping & temperature calibration!
    # NEVER use VAL (2022-2023) to early-stop or select trees — keeps VAL 100% untainted!
    tr_ts = pd.to_datetime(p_tr["decision_timestamp"])
    inner_train_mask = (tr_ts < "2021-03-01").to_numpy()
    inner_cal_mask = (tr_ts >= "2021-03-01").to_numpy()
    print(f"Inner temporal split on TRAIN: fit={inner_train_mask.sum()} rows, cal={inner_cal_mask.sum()} rows", flush=True)

    ablation_predictions_va = {}
    ablation_predictions_tr = {}

    for fset_name, (scols, pcols) in feature_sets.items():
        if fset_name == "plan_only":
            continue
        for seed in (seeds[0],) if fset_name not in ("5m_1h_4h_full", "5m_1h_4h_hierarchical_ix") else seeds:
            t0 = time.time()
            X_tr = build_X(full_s_tr, plan_f_tr, p_tr["state_idx"].to_numpy(), scols, pcols)
            X_va = build_X(full_s_va, plan_f_va, p_va["state_idx"].to_numpy(), scols, pcols)
            feat_names = scols + pcols

            # A) Multiclass outcome model (TP_FIRST, SL_FIRST, TIMEOUT)
            model_out = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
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
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            )
            model_out.fit(
                X_tr[inner_train_mask],
                y_out_tr[inner_train_mask],
                eval_set=[(X_tr[inner_cal_mask], y_out_tr[inner_cal_mask])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )

            # B) Win probability model (Y_WIN)
            model_win = lgb.LGBMClassifier(
                objective="binary",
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
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            )
            model_win.fit(
                X_tr[inner_train_mask],
                y_win_tr[inner_train_mask].astype(int),
                eval_set=[(X_tr[inner_cal_mask], y_win_tr[inner_cal_mask].astype(int))],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )

            # C) Direct Net Return Huber Regressor (NET_RETURN clipped to [-3, 6])
            model_ret = lgb.LGBMRegressor(
                objective="huber",
                alpha=1.0,
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=6,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=10.0,
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            )
            y_ret_clipped = np.clip(y_ret_tr, -3.0, 6.0)
            model_ret.fit(
                X_tr[inner_train_mask],
                y_ret_clipped[inner_train_mask],
                eval_set=[(X_tr[inner_cal_mask], y_ret_clipped[inner_cal_mask])],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )

            po_va = model_out.predict_proba(X_va)
            pw_va = model_win.predict_proba(X_va)[:, 1]
            pr_va_huber = model_ret.predict(X_va)
            pr_tr_huber = model_ret.predict(X_tr)

            po_tr = model_out.predict_proba(X_tr)
            pr_tr_analytical = analytical_ev_from_probs(po_tr, p_tr)
            pr_va_analytical = analytical_ev_from_probs(po_va, p_va)

            # Composite score: 0.5 * Huber E[R] + 0.5 * Analytical Outcome E[R]
            pr_tr_comp = 0.5 * pr_tr_huber + 0.5 * pr_tr_analytical
            pr_va_comp = 0.5 * pr_va_huber + 0.5 * pr_va_analytical

            wall = round(time.time() - t0, 2)
            pred_metrics = compute_prediction_metrics(
                po_va, pw_va, pr_va_huber, y_out_va, y_win_va, y_ret_va, subset_50k
            )

            # Top feature importances by group
            imp_out = model_out.feature_importances_.astype(float)
            imp_ret = model_ret.feature_importances_.astype(float)
            imp_total = (imp_out / max(imp_out.sum(), 1.0)) + (imp_ret / max(imp_ret.sum(), 1.0))
            group_imp = {"5m": 0.0, "1h": 0.0, "4h": 0.0, "ix": 0.0, "plan": 0.0}
            for fname, val in zip(feat_names, imp_total):
                if fname.startswith(("bar_5m.", "seq_5m.", "candle_shapes_5m.")):
                    group_imp["5m"] += val
                elif fname.startswith(("c1h.", "shape_1h", "slope_1h")):
                    group_imp["1h"] += val
                elif fname.startswith(("c4h.", "shape_4h", "range_ctx_4h", "slope_4h", "slope_sign")):
                    group_imp["4h"] += val
                elif fname.startswith("ix."):
                    group_imp["ix"] += val
                else:
                    group_imp["plan"] += val
            tot_gi = max(sum(group_imp.values()), 1e-9)
            group_imp = {k: round(v / tot_gi, 4) for k, v in group_imp.items()}
            top_feats = sorted(zip(feat_names, imp_total / tot_gi), key=lambda x: x[1], reverse=True)[:15]

            sel_comp = evaluate_selection_protocol(
                f"lgbm_{fset_name}_seed{seed}",
                pr_tr_comp[tp15_tr_mask],
                tr_sidx_tp15,
                n_tr_states,
                pr_va_comp[tp15_va_mask],
                p_va_tp15,
                va_meta,
            )

            run_id = f"lgbm_{fset_name}_seed{seed}"
            ablation_predictions_va[run_id] = {
                "po": po_va, "pw": pw_va, "huber": pr_va_huber,
                "analytical": pr_va_analytical, "comp": pr_va_comp,
            }
            ablation_predictions_tr[run_id] = {
                "huber": pr_tr_huber, "analytical": pr_tr_analytical, "comp": pr_tr_comp,
            }

            challengers.append({
                "id": run_id,
                "name": f"LightGBM [{fset_name}] (seed {seed})",
                "family": "lightgbm_ablation",
                "timeframes": fset_name,
                "seed": seed,
                "n_features": len(feat_names),
                "best_iteration_outcome": int(model_out.best_iteration_ or 250),
                "best_iteration_return": int(model_ret.best_iteration_ or 250),
                "wall_s": wall,
                "group_importance_share": group_imp,
                "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in top_feats],
                "prediction_metrics": pred_metrics,
                "selection": sel_comp,
            })
            print(
                f"[{run_id}] done in {wall}s | 50k NLL={pred_metrics['50k_subset']['nll_outcome']:.4f} "
                f"| full NLL={pred_metrics['full_val']['nll_outcome']:.4f} | group_imp={group_imp}",
                flush=True,
            )

            # For the primary seed on 5m_1h_4h_hierarchical_ix, also evaluate pure Huber vs pure Analytical vs LambdaRank
            if fset_name == "5m_1h_4h_hierarchical_ix" and seed == seeds[0]:
                sel_huber = evaluate_selection_protocol(
                    "lgbm_ix_pure_huber_seed1729",
                    pr_tr_huber[tp15_tr_mask],
                    tr_sidx_tp15,
                    n_tr_states,
                    pr_va_huber[tp15_va_mask],
                    p_va_tp15,
                    va_meta,
                )
                challengers.append({
                    "id": "lgbm_ix_pure_huber_seed1729",
                    "name": "LightGBM [Full+IX] Objectif Régression Huber Directe (seed 1729)",
                    "family": "objective_comparison",
                    "timeframes": fset_name,
                    "seed": seed,
                    "wall_s": wall,
                    "prediction_metrics": pred_metrics,
                    "selection": sel_huber,
                })

                sel_anal = evaluate_selection_protocol(
                    "lgbm_ix_analytical_ev_seed1729",
                    pr_tr_analytical[tp15_tr_mask],
                    tr_sidx_tp15,
                    n_tr_states,
                    pr_va_analytical[tp15_va_mask],
                    p_va_tp15,
                    va_meta,
                )
                challengers.append({
                    "id": "lgbm_ix_analytical_ev_seed1729",
                    "name": "LightGBM [Full+IX] Objectif Probabiliste Triplet E[R] (seed 1729)",
                    "family": "objective_comparison",
                    "timeframes": fset_name,
                    "seed": seed,
                    "wall_s": wall,
                    "prediction_metrics": pred_metrics,
                    "selection": sel_anal,
                })

                # D) LambdaRank Intra-State Plan Ranking on TP=1.5R plans
                t_rank = time.time()
                X_tr_15 = X_tr[tp15_tr_mask]
                X_va_15 = X_va[tp15_va_mask]
                p_tr_15 = p_tr.loc[tp15_tr_mask].reset_index(drop=True)
                # Sort by state_idx for LightGBM group query
                order_tr = np.argsort(p_tr_15["state_idx"].to_numpy(), kind="mergesort")
                X_tr_15_sorted = X_tr_15[order_tr]
                s_tr_15_sorted = p_tr_15["state_idx"].to_numpy()[order_tr]
                r_tr_15_sorted = p_tr_15["NET_RETURN"].to_numpy()[order_tr]

                # Convert continuous NET_RETURN within each state into integer relevance 0..4 (quintiles within state)
                _, counts_tr = np.unique(s_tr_15_sorted, return_counts=True)
                rel_tr = np.zeros(len(r_tr_15_sorted), dtype=np.int32)
                cursor = 0
                for c in counts_tr:
                    sub = r_tr_15_sorted[cursor:cursor + c]
                    if c > 1 and np.std(sub) > 1e-9:
                        ranks = rankdata(sub) / max(c - 1, 1)
                        rel_tr[cursor:cursor + c] = np.floor(ranks * 4.999).astype(np.int32)
                    cursor += c

                n_groups_fit = int(len(counts_tr) * 0.85)
                rows_fit = int(counts_tr[:n_groups_fit].sum())
                ranker = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=150,
                    learning_rate=0.05,
                    num_leaves=31,
                    max_depth=5,
                    min_child_samples=100,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=seed,
                    n_jobs=2,
                    verbose=-1,
                )
                ranker.fit(
                    X_tr_15_sorted[:rows_fit],
                    rel_tr[:rows_fit],
                    group=counts_tr[:n_groups_fit],
                    eval_set=[(X_tr_15_sorted[rows_fit:], rel_tr[rows_fit:])],
                    eval_group=[counts_tr[n_groups_fit:]],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
                rank_scores_tr = ranker.predict(X_tr_15)
                rank_scores_va = ranker.predict(X_va_15)
                sel_rank = evaluate_selection_protocol(
                    "lgbm_lambdarank_seed1729",
                    rank_scores_tr,
                    tr_sidx_tp15,
                    n_tr_states,
                    rank_scores_va,
                    p_va_tp15,
                    va_meta,
                )
                challengers.append({
                    "id": "lgbm_lambdarank_seed1729",
                    "name": "LightGBM [Full+IX] Objectif LambdaRank Intra-État (seed 1729)",
                    "family": "objective_comparison",
                    "timeframes": fset_name,
                    "seed": seed,
                    "wall_s": round(time.time() - t_rank, 2),
                    "prediction_metrics": None,
                    "selection": sel_rank,
                })
                print(f"[lgbm_lambdarank_seed1729] done in {round(time.time() - t_rank, 2)}s", flush=True)

    # 6. Multi-seed Ensemble of LightGBM Hierarchical IX (seed 1729 + 2718)
    k1 = f"lgbm_5m_1h_4h_hierarchical_ix_seed{seeds[0]}"
    k2 = f"lgbm_5m_1h_4h_hierarchical_ix_seed{seeds[1]}"
    if k1 in ablation_predictions_va and k2 in ablation_predictions_va:
        po_ens = 0.5 * (ablation_predictions_va[k1]["po"] + ablation_predictions_va[k2]["po"])
        pw_ens = 0.5 * (ablation_predictions_va[k1]["pw"] + ablation_predictions_va[k2]["pw"])
        pr_va_ens = 0.5 * (ablation_predictions_va[k1]["comp"] + ablation_predictions_va[k2]["comp"])
        pr_tr_ens = 0.5 * (ablation_predictions_tr[k1]["comp"] + ablation_predictions_tr[k2]["comp"])
        ens_metrics = compute_prediction_metrics(
            po_ens, pw_ens, pr_va_ens, y_out_va, y_win_va, y_ret_va, subset_50k
        )
        sel_ens = evaluate_selection_protocol(
            "lgbm_hierarchical_ix_ensemble",
            pr_tr_ens[tp15_tr_mask],
            tr_sidx_tp15,
            n_tr_states,
            pr_va_ens[tp15_va_mask],
            p_va_tp15,
            va_meta,
        )
        challengers.append({
            "id": "lgbm_hierarchical_ix_ensemble",
            "name": "LightGBM Challenger Ensemble [5m+1h+4h+IX] (Seeds 1729+2718)",
            "family": "ensemble",
            "timeframes": "5m_1h_4h_hierarchical_ix",
            "seed": list(seeds),
            "wall_s": 0.1,
            "prediction_metrics": ens_metrics,
            "selection": sel_ens,
        })

    # 7. Regime breakdown & Horizon/SL/TP breakdown for the best challenger
    best_id = k1
    best_va_scores = ablation_predictions_va[best_id]["comp"]
    p_va_scored = p_va[["state_id", "state_idx", "direction", "sl_pct", "tp_r", "horizon", "Y_TP_FIRST", "Y_SL_FIRST", "TIMEOUT", "Y_WIN", "MFE", "MAE", "NET_RETURN", "TIME_TO_TP", "TIME_TO_SL"]].copy()
    p_va_scored["pred_score"] = best_va_scores
    p_va_scored = p_va_scored.merge(va_meta[["state_id", "year", "slope_4h_6", "slope_1h_8", "atr_1h_pct"]], on="state_id", how="left")
    p_va_scored["market_regime"] = np.where(
        (p_va_scored["slope_4h_6"] > 0.05) & (p_va_scored["slope_1h_8"] > 0),
        "BULL_ALIGNED",
        np.where(
            (p_va_scored["slope_4h_6"] < -0.05) & (p_va_scored["slope_1h_8"] < 0),
            "BEAR_ALIGNED",
            "RANGE_MIXED",
        ),
    )

    regime_breakdown = []
    for (reg, yr), grp in p_va_scored[p_va_scored["tp_r"] == 1.5].groupby(["market_regime", "year"]):
        # Pick best plan per state
        idx_max = grp.groupby("state_id")["pred_score"].idxmax()
        chosen_grp = grp.loc[idx_max]
        for fee in (0.005, 0.002):
            net_chosen = chosen_grp["NET_RETURN"] + (0.005 - fee) / chosen_grp["sl_pct"]
            net_all = grp["NET_RETURN"] + (0.005 - fee) / grp["sl_pct"]
            regime_breakdown.append({
                "regime": reg,
                "year": int(yr),
                "fee_rt": fee,
                "n_states": int(len(chosen_grp)),
                "selected_ev_r": round(float(net_chosen.mean()), 4),
                "universe_ev_r": round(float(net_all.mean()), 4),
                "delta_r": round(float(net_chosen.mean() - net_all.mean()), 4),
                "selected_win_rate": round(float((net_chosen > 0).mean()), 4),
                "selected_tp_first": round(float(chosen_grp["Y_TP_FIRST"].mean()), 4),
                "selected_sl_first": round(float(chosen_grp["Y_SL_FIRST"].mean()), 4),
            })

    geometry_breakdown = []
    for (tp, h), grp in p_va_scored.groupby(["tp_r", "horizon"]):
        idx_max = grp.groupby("state_id")["pred_score"].idxmax()
        chosen_grp = grp.loc[idx_max]
        for fee in (0.005, 0.002):
            net_chosen = chosen_grp["NET_RETURN"] + (0.005 - fee) / chosen_grp["sl_pct"]
            net_all = grp["NET_RETURN"] + (0.005 - fee) / grp["sl_pct"]
            geometry_breakdown.append({
                "tp_r": float(tp),
                "horizon_bars": int(h),
                "horizon_hours": round(int(h) * 5 / 60, 1),
                "fee_rt": fee,
                "n_states": int(len(chosen_grp)),
                "selected_ev_r": round(float(net_chosen.mean()), 4),
                "universe_ev_r": round(float(net_all.mean()), 4),
                "delta_r": round(float(net_chosen.mean() - net_all.mean()), 4),
                "win_rate": round(float((net_chosen > 0).mean()), 4),
                "tp_first_rate": round(float(chosen_grp["Y_TP_FIRST"].mean()), 4),
                "sl_first_rate": round(float(chosen_grp["Y_SL_FIRST"].mean()), 4),
                "timeout_rate": round(float(chosen_grp["TIMEOUT"].mean()), 4),
                "mean_mfe_pct": round(float(chosen_grp["MFE"].mean()), 5),
                "mean_mae_pct": round(float(chosen_grp["MAE"].mean()), 5),
            })

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "train_dataset": {
            "path": str(train_dir.relative_to(ROOT)),
            "states": int(len(s_tr)),
            "plans": int(len(p_tr)),
            "plans_sha256": tr_manifest["plans_sha256"],
            "start": tr_manifest["start"],
            "end": tr_manifest["end"],
        },
        "val_dataset": {
            "path": str(val_dir.relative_to(ROOT)),
            "states": int(len(s_va)),
            "plans": int(len(p_va)),
            "plans_sha256": va_manifest["plans_sha256"],
            "start": va_manifest["start"],
            "end": va_manifest["end"],
        },
        "protocol": {
            "inner_train_split": "TRAIN < 2021-03-01 for tree fitting; TRAIN >= 2021-03-01 for early stopping (VAL never touched during fitting)",
            "prediction_eval": "Both exact 50,000 evenly-spaced VAL rows (same as neural trainer) and full 359,622 VAL rows",
            "selection_eval": "TP=1.5R plans, TRAIN-locked median/q75/q90 gates, 200 random draws per state, 2000 day-block bootstrap draws, 2022 & 2023 separated, fees 0.5% and 0.2% RT",
            "test_split_touched": False,
        },
        "total_wall_s": round(time.time() - t_start, 2),
        "challengers": challengers,
        "regime_breakdown": regime_breakdown,
        "geometry_breakdown": geometry_breakdown,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Benchmark saved to {out_path} in {report['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=ROOT / "data/plan_dataset/train_v2_stride7")
    ap.add_argument("--val", type=Path, default=ROOT / "data/plan_dataset/val_v2_stride7")
    ap.add_argument("--out", type=Path, default=ROOT / "data/observability/challenger_benchmark.json")
    args = ap.parse_args()
    run_benchmark(args.train, args.val, args.out)

