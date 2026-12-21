#!/usr/bin/env python
"""M1 — unicité / N_eff des plans ; M2 — baseline géométrique sur TP_FIRST.

Deux mesures préalables au sweep C9/C10 (revue du 21 nov) :

M1. Chevauchement des labels. Les plans durent `horizon` barres 5m (576 = 48 h)
    et les états sont espacés de quelques heures : combien de plans se
    recouvrent, quelle est l'unicité moyenne u_i et le nombre EFFECTIF
    d'observations indépendantes N_eff ?

M2. Part de la géométrie dans la prédiction. Une régression logistique sur
    (sl_pct, tp_pct) ajustée sur TRAIN, évaluée sur VAL 2022 puis 2023,
    donne l'AUC atteignable SANS aucun signal de marché. C'est la référence
    à soustraire de l'AUC System One rapportée (0,57).

Sorties durables : reports/adan_v3/signal_baseline.json + .md
Aucun entraînement lourd, aucun accès au TEST.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports" / "adan_v3"
BAR_NS = 300_000_000_000  # 5 minutes
SPLITS = {
    "train": REPO / "data" / "plan_dataset" / "train_v3_mae_trade_h576_tp15_20",
    "val": REPO / "data" / "plan_dataset" / "val_v3_mae_trade_h576_tp15_20",
}


def _load(split: str) -> pd.DataFrame:
    df = pd.read_parquet(SPLITS[split] / "plans.parquet")
    df["ts_ns"] = df["decision_timestamp"].values.astype("datetime64[ns]").astype(np.int64)
    df["year"] = df["decision_timestamp"].dt.year
    df["tp_pct"] = df["tp_r"] * df["sl_pct"]
    return df


def unicity(df: pd.DataFrame) -> dict:
    """Concurrence κ_t, unicité u_i et N_eff (López de Prado, AFML ch. 4)."""
    horizon = int(df["horizon"].iloc[0])
    starts = (df["ts_ns"].values // BAR_NS).astype(np.int64)
    ends = starts + horizon
    lo, hi = int(starts.min()), int(ends.max())
    diff = np.zeros(hi - lo + 2, dtype=np.int32)
    np.add.at(diff, starts - lo, 1)
    np.add.at(diff, ends - lo, -1)
    kappa = np.cumsum(diff)[: hi - lo + 1]
    covered = kappa > 0
    inv = np.zeros_like(kappa, dtype=np.float64)
    inv[covered] = 1.0 / kappa[covered]
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    u = (csum[ends - lo] - csum[starts - lo]) / horizon
    u = np.clip(u, 0.0, 1.0)
    n = int(len(df))
    return {
        "n_plans": n,
        "n_states": int(df["state_id"].nunique()),
        "plans_per_state": n / df["state_id"].nunique(),
        "horizon_bars": horizon,
        "horizon_hours": horizon * 5 / 60,
        "span_days": float((df["ts_ns"].max() - df["ts_ns"].min()) / 86_400e9),
        "kappa_mean_covered": float(kappa[covered].mean()),
        "kappa_max": int(kappa.max()),
        "kappa_p95": float(np.percentile(kappa[covered], 95)),
        "median_state_spacing_min": float(
            np.median(np.diff(np.sort(df["ts_ns"].unique()))) / 60e9),
        "mean_uniqueness": float(u.mean()),
        "n_eff_mean_uniqueness": float(n * u.mean()),
        "n_eff_sum_sq": float(u.sum() ** 2 / (u ** 2).sum()),
        "disjoint_48h_windows": float(
            (df["ts_ns"].max() - df["ts_ns"].min()) / (horizon * BAR_NS)),
    }


def _fit_geometry(train: pd.DataFrame) -> tuple[LogisticRegression, dict]:
    X = train[["sl_pct", "tp_pct"]].to_numpy(np.float64)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    model = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
    model.fit((X - mu) / sd, train["Y_TP_FIRST"].to_numpy(np.int64))
    return model, {"mu": mu.tolist(), "sd": sd.tolist(),
                   "coef_standardized": model.coef_[0].tolist(),
                   "intercept": float(model.intercept_[0])}


def _auc_block(y: np.ndarray, score: np.ndarray, days: np.ndarray,
               n_boot: int = 400, seed: int = 1729) -> dict:
    base = float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else float("nan")
    rng = np.random.default_rng(seed)
    uniq = np.unique(days)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([np.flatnonzero(days == d) for d in pick])
        yy, ss = y[idx], score[idx]
        if len(np.unique(yy)) > 1:
            boots.append(roc_auc_score(yy, ss))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots
              else [float("nan"), float("nan")])
    return {"auc": base, "auc_ci95_day_blocks": [float(lo), float(hi)],
            "n": int(len(y)), "positives": int(y.sum()),
            "n_day_blocks": int(uniq.size)}


def geometry_baseline(train: pd.DataFrame, val: pd.DataFrame) -> dict:
    model, meta = _fit_geometry(train)
    Xv = val[["sl_pct", "tp_pct"]].to_numpy(np.float64)
    score = model.predict_proba((Xv - meta["mu"]) / meta["sd"])[:, 1]
    days = val["ts_ns"].values // 86_400_000_000_000
    y = val["Y_TP_FIRST"].to_numpy(np.int64)

    out = {"model": "logistic(sl_pct, tp_pct) fit on TRAIN", **meta, "blocks": {}}
    out["blocks"]["val_all"] = _auc_block(y, score, days)
    for year in (2022, 2023):
        m = val["year"].to_numpy() == year
        out["blocks"][f"val_{year}"] = _auc_block(y[m], score[m], days[m])
    out["blocks"]["train_in_sample"] = _auc_block(
        train["Y_TP_FIRST"].to_numpy(np.int64),
        model.predict_proba(
            (train[["sl_pct", "tp_pct"]].to_numpy(np.float64) - meta["mu"])
            / meta["sd"])[:, 1],
        train["ts_ns"].values // 86_400_000_000_000)

    # Baselines mécaniques sans modèle : ranger par géométrie seule.
    out["mechanical"] = {
        "auc_val_minus_sl_pct": float(roc_auc_score(y, -val["sl_pct"])),
        "auc_val_minus_tp_r": float(roc_auc_score(y, -val["tp_r"])),
        "auc_val_minus_tp_pct": float(roc_auc_score(y, -val["tp_pct"])),
    }

    # EV nette (en R) par quintile du score géométrique, par année.
    ev = {}
    for year in (2022, 2023):
        m = val["year"].to_numpy() == year
        s, r = score[m], val.loc[m, "NET_RETURN"].to_numpy(np.float64)
        q = pd.qcut(s, 5, labels=False, duplicates="drop")
        ev[str(year)] = {
            "mean_R_by_quintile": [float(r[q == k].mean()) for k in range(5)],
            "n_by_quintile": [int((q == k).sum()) for k in range(5)],
            "mean_R_all": float(r.mean()),
            "mean_R_top_quintile": float(r[q == 4].mean()),
            "tp_first_rate_top_quintile": float(
                val.loc[m, "Y_TP_FIRST"].to_numpy()[q == 4].mean()),
        }
    out["ev_net_R_by_geometry_quintile"] = ev
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    train = _load("train")
    val = _load("val")
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {k: str(v) for k, v in SPLITS.items()},
        "m1_unicity": {
            "train": unicity(train),
            "val": unicity(val),
        },
        "m2_geometry_baseline": geometry_baseline(train, val),
        "reference_s1": {
            "note": "AUC System One rapportée dans le fil d'audit ; "
                    "à recalculer sur la même population pour comparaison stricte.",
            "reported_auc_tp_first": 0.57,
        },
    }
    (OUT / "signal_baseline.json").write_text(
        json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")

    m1t, m1v = report["m1_unicity"]["train"], report["m1_unicity"]["val"]
    g = report["m2_geometry_baseline"]
    lines = [
        "# M1/M2 — unicité des plans et baseline géométrique",
        "",
        f"Généré : {report['generated_utc']}",
        "",
        "## M1 — chevauchement des labels (horizon 48 h)",
        "",
        "| split | plans | états | plans/état | espacement médian | κ moyen | κ max | u moyen | N_eff (n·ū) | N_eff (Σu)²/Σu² | fenêtres 48 h disjointes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in (("TRAIN", m1t), ("VAL", m1v)):
        lines.append(
            f"| {name} | {m['n_plans']} | {m['n_states']} | "
            f"{m['plans_per_state']:.2f} | {m['median_state_spacing_min']:.0f} min | "
            f"{m['kappa_mean_covered']:.2f} | {m['kappa_max']} | "
            f"{m['mean_uniqueness']:.4f} | {m['n_eff_mean_uniqueness']:.0f} | "
            f"{m['n_eff_sum_sq']:.0f} | {m['disjoint_48h_windows']:.0f} |")
    lines += [
        "",
        "## M2 — AUC géométrie seule (sl_pct, tp_pct), ajustée sur TRAIN",
        "",
        "| bloc | AUC | IC95 (blocs de jours) | n | positifs |",
        "|---|---:|---|---:|---:|",
    ]
    for name, b in g["blocks"].items():
        lines.append(
            f"| {name} | {b['auc']:.4f} | "
            f"[{b['auc_ci95_day_blocks'][0]:.4f}; {b['auc_ci95_day_blocks'][1]:.4f}] | "
            f"{b['n']} | {b['positives']} |")
    mech = g["mechanical"]
    lines += [
        "",
        "Baselines mécaniques (VAL, sans modèle) : "
        f"AUC(−sl_pct) = {mech['auc_val_minus_sl_pct']:.4f}, "
        f"AUC(−tp_r) = {mech['auc_val_minus_tp_r']:.4f}, "
        f"AUC(−tp_pct) = {mech['auc_val_minus_tp_pct']:.4f}.",
        "",
        "## EV nette (R) par quintile de score géométrique",
        "",
        "| année | moyenne R | top quintile R | P(TP first) top quintile | n top |",
        "|---|---:|---:|---:|---:|",
    ]
    for year, e in g["ev_net_R_by_geometry_quintile"].items():
        lines.append(
            f"| {year} | {e['mean_R_all']:.4f} | {e['mean_R_top_quintile']:.4f} | "
            f"{e['tp_first_rate_top_quintile']:.4f} | {e['n_by_quintile'][-1]} |")
    lines += [
        "",
        "Lecture : si l'AUC géométrie ≈ l'AUC S1 rapportée (0,57), alors "
        "System One n'ajoute presque rien au-delà de la forme du plan. "
        "Aucune conclusion économique n'est tirée ici : le sweep C9/C10 reste "
        "nécessaire, mais il doit être lu APRÈS cette référence.",
        "",
    ]
    (OUT / "signal_baseline.md").write_text("\n".join(lines), encoding="utf-8")
    print("M1M2_OK", OUT / "signal_baseline.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
