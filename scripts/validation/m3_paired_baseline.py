#!/usr/bin/env python
"""M3 — comparaison appariée M0 (géométrie) / M1 (marché) / M2 (les deux).

Répond à la question laissée ouverte par M2 : System One ajoute-t-il de
l'information de marché AU-DELÀ de la géométrie des barrières ?

Protocole (gelé avant exécution) :
  - mêmes lignes (plans VAL), même cible Y_TP_FIRST, mêmes splits ;
  - M0 = (sl_pct, tp_r, tp_pct) ;
  - M1 = features de marché au moment de la décision, SANS géométrie ;
  - M2 = M0 + M1 ;
  - régression logistique standardisée, fit TRAIN uniquement ;
  - métriques VAL : AUC, log-loss, Brier, par année ;
  - ΔAUC apparié avec bootstrap par BLOCS DE JOURS (pas i.i.d.) et, en
    second, par GROUPES D'ÉTAT (les 8 plans d'un état partagent le même
    chemin de prix : ils ne sont pas indépendants) ;
  - EV nette en R à couverture fixe (top 10 % et top 25 %) par année.

Sortie durable : reports/adan_v3/paired_baseline.{json,md}
Aucun entraînement lourd, TEST non ouvert.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "reports" / "adan_v3"
SPLITS = {
    "train": REPO / "data" / "plan_dataset" / "train_v3_mae_trade_h576_tp15_20",
    "val": REPO / "data" / "plan_dataset" / "val_v3_mae_trade_h576_tp15_20",
}

GEOMETRY = ["sl_pct", "tp_r", "tp_pct"]
MARKET = [
    # 5m — forme et momentum récents (causaux, au moment de la décision)
    "candle_shapes_5m.lag_0.body_signed",
    "candle_shapes_5m.lag_0.upper_wick",
    "candle_shapes_5m.lag_0.lower_wick",
    "candle_shapes_5m.lag_0.close_pos",
    "candle_shapes_5m.lag_0.range_atr",
    "ind_5m.rsi_14",
    "ind_5m.macdh_12_26_9",
    "ind_5m.ema_20_ratio",
    "ind_5m.atr_pct",
    "ind_5m.adx_14",
    "ind_5m.di_delta",
    "ind_5m.volatility_ratio_14_50",
    # 1h / 4h — contexte supérieur
    "c1h.pos_in_1h",
    "c1h.running_vol",
    "c4h.pos_in_4h",
    "c4h.running_vol",
    "slope_1h_8",
    "slope_4h_6",
    "slope_sign_agreement",
    "range_ctx_4h.pos",
    "range_ctx_4h.dist_hi_atr",
    "range_ctx_4h.dist_lo_atr",
    "shape_1h_forming.close_pos",
    "shape_4h_forming.close_pos",
]


def _load(split: str) -> pd.DataFrame:
    plans = pd.read_parquet(SPLITS[split] / "plans.parquet")
    states = pd.read_parquet(SPLITS[split] / "states.parquet")
    cols = [c for c in MARKET if c in states.columns]
    missing = [c for c in MARKET if c not in states.columns]
    if missing:
        raise RuntimeError(f"market features absentes: {missing}")
    df = plans.merge(states[["state_id", *cols]], on="state_id",
                     how="left", validate="many_to_one")
    df["ts_ns"] = df["decision_timestamp"].values.astype("datetime64[ns]").astype(np.int64)
    df["year"] = df["decision_timestamp"].dt.year
    df["day"] = df["ts_ns"] // 86_400_000_000_000
    df["tp_pct"] = df["tp_r"] * df["sl_pct"]
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    return df, cols


def _fit(train: pd.DataFrame, features: list[str]):
    X = train[features].to_numpy(np.float64)
    mu = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, mu)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    model = LogisticRegression(C=0.5, max_iter=3000, solver="lbfgs")
    model.fit((X - mu) / sd, train["Y_TP_FIRST"].to_numpy(np.int64))
    return model, mu, sd


def _score(model, mu, sd, df: pd.DataFrame, features: list[str]):
    X = df[features].to_numpy(np.float64)
    X = np.where(np.isfinite(X), X, mu)
    return model.predict_proba((X - mu) / sd)[:, 1]


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))),
        "brier": float(brier_score_loss(y, p)),
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
    }


def _bootstrap_delta(y, pa, pb, groups, n_boot=400, seed=1729) -> dict:
    """ΔAUC = AUC(b) − AUC(a), bootstrap par blocs de groupes."""
    point = roc_auc_score(y, pb) - roc_auc_score(y, pa)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([index[g] for g in pick])
        yy, aa, bb = y[idx], pa[idx], pb[idx]
        if len(np.unique(yy)) < 2:
            continue
        deltas.append(roc_auc_score(yy, bb) - roc_auc_score(yy, aa))
    lo, hi = np.percentile(deltas, [2.5, 97.5]) if deltas else [np.nan, np.nan]
    return {
        "delta_auc": float(point),
        "ci95": [float(lo), float(hi)],
        "p_delta_le_0": float(np.mean(np.asarray(deltas) <= 0.0)) if deltas else None,
        "n_boot_valid": len(deltas),
    }


def _ev_at_coverage(df: pd.DataFrame, score: np.ndarray, coverage: float) -> dict:
    out = {}
    for year in (2022, 2023):
        m = df["year"].to_numpy() == year
        s = score[m]
        r = df.loc[m, "NET_RETURN"].to_numpy(np.float64)
        if s.size == 0:
            continue
        k = max(1, int(round(coverage * s.size)))
        top = np.argsort(-s)[:k]
        out[str(year)] = {
            "coverage": coverage,
            "n_selected": int(k),
            "mean_R_selected": float(r[top].mean()),
            "mean_R_all": float(r.mean()),
            "tp_first_rate_selected": float(
                df.loc[m, "Y_TP_FIRST"].to_numpy()[top].mean()),
        }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    train, market_cols = _load("train")
    val, _ = _load("val")
    sets = {
        "M0_geometry": GEOMETRY,
        "M1_market": market_cols,
        "M2_geometry_market": GEOMETRY + market_cols,
    }
    models, scores, blocks = {}, {}, {}
    y_val = val["Y_TP_FIRST"].to_numpy(np.int64)
    for name, feats in sets.items():
        model, mu, sd = _fit(train, feats)
        models[name] = {"features": feats,
                        "coef_standardized": model.coef_[0].tolist()}
        scores[name] = _score(model, mu, sd, val, feats)
        blocks[name] = {"val_all": _metrics(y_val, scores[name])}
        for year in (2022, 2023):
            m = val["year"].to_numpy() == year
            blocks[name][f"val_{year}"] = _metrics(y_val[m], scores[name][m])

    days = val["day"].to_numpy()
    states = pd.factorize(val["state_id"])[0]
    deltas = {
        "M2_minus_M0": _bootstrap_delta(y_val, scores["M0_geometry"],
                                        scores["M2_geometry_market"], days),
        "M2_minus_M1": _bootstrap_delta(y_val, scores["M1_market"],
                                        scores["M2_geometry_market"], days),
        "M2_minus_M0_by_state": _bootstrap_delta(
            y_val, scores["M0_geometry"], scores["M2_geometry_market"], states),
    }
    ev = {
        name: {f"top{int(c * 100)}": _ev_at_coverage(val, scores[name], c)
               for c in (0.10, 0.25)}
        for name in sets
    }
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "target": "Y_TP_FIRST",
            "fit": "TRAIN only, logistic C=0.5, standardized, median impute",
            "eval": "VAL 2022/2023, same rows for all models",
            "bootstrap": "400 resamples of day blocks (and state groups)",
        },
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_states_val": int(val["state_id"].nunique()),
        "models": models,
        "metrics": blocks,
        "paired_deltas": deltas,
        "ev_net_R_at_coverage": ev,
        "reference_s1": {"reported_auc_tp_first": 0.57,
                         "note": "à recalculer sur la même population pour "
                                 "une comparaison stricte"},
    }
    (OUT / "paired_baseline.json").write_text(
        json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")

    lines = [
        "# M3 — comparaison appariée géométrie / marché / les deux",
        "",
        f"Généré : {report['generated_utc']}",
        f"TRAIN {report['n_train']} plans ; VAL {report['n_val']} plans "
        f"({report['n_states_val']} états).",
        "",
        "## AUC (mêmes lignes VAL)",
        "",
        "| modèle | VAL 2022 | VAL 2023 | VAL complet | log-loss | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in sets:
        b = blocks[name]
        lines.append(
            f"| {name} | {b['val_2022']['auc']:.4f} | {b['val_2023']['auc']:.4f} | "
            f"{b['val_all']['auc']:.4f} | {b['val_all']['log_loss']:.4f} | "
            f"{b['val_all']['brier']:.4f} |")
    lines += [
        "",
        "## ΔAUC apparié (bootstrap)",
        "",
        "| comparaison | ΔAUC | IC95 | P(Δ ≤ 0) |",
        "|---|---:|---|---:|",
    ]
    for name, d in deltas.items():
        lines.append(
            f"| {name} | {d['delta_auc']:+.4f} | "
            f"[{d['ci95'][0]:+.4f} ; {d['ci95'][1]:+.4f}] | "
            f"{d['p_delta_le_0']:.3f} |")
    lines += [
        "",
        "## EV nette en R à couverture fixe",
        "",
        "| modèle | année | top 10 % | top 25 % | moyenne tous plans |",
        "|---|---|---:|---:|---:|",
    ]
    for name in sets:
        for year in ("2022", "2023"):
            e10 = ev[name]["top10"][year]
            e25 = ev[name]["top25"][year]
            lines.append(
                f"| {name} | {year} | {e10['mean_R_selected']:+.4f} | "
                f"{e25['mean_R_selected']:+.4f} | {e10['mean_R_all']:+.4f} |")
    lines += [
        "",
        "Lecture gelée : si ΔAUC(M2−M0) a un IC95 qui contient 0, l'ajout de "
        "features de marché ne démontre aucun gain prédictif au-delà de la "
        "géométrie. Un ΔAUC positif mais une EV nette négative signifie que "
        "le gain statistique ne franchit pas les frais. Aucune décision de "
        "refonte n'est prise ici : c'est la mesure qui manquait.",
        "",
    ]
    (OUT / "paired_baseline.md").write_text("\n".join(lines), encoding="utf-8")
    print("M3_OK", OUT / "paired_baseline.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
