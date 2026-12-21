#!/usr/bin/env python3
"""GATE VETO — diagnostic tête MAE + double filtre anti-chute (mandat 2026-11-04).

ÉCOSYSTÈME: AUCUN entraînement, AUCUN nouveau dataset, PPO gelé, TEST scellé.
On réutilise les prédictions qu System One OBTIENT DÉJÀ sur VAL (v4
best_calibrated) pour répondre à trois questions :
  ÉTAPE 1 — la tête MAE est-elle morte (Cause A: redondante avec P(SL_FIRST),
            Cause B: cible impossible) ? quantiles de MAE_R réel par issue,
            Spearman contre P(SL)/P(TP)/MAE_R prédit.
  ÉTAPE 2 — le rejet des plans à forte P(SL_FIRST) (veto anti-chute:
            P(SL)<thr, ratio P(TP)/P(SL)>=r, P(TP)>=médiane) fait-il passer
            le winrate TP/(TP+SL) au-dessus du seuil de rentabilité ?
            Plus filtres combinés S2-S4 et filtres MAE S5-S6.
  ÉTAPE 3 — verdict: limite arithmétique vs stratégie actionable.
Les probabilités sont calibrées (températures embarquées dans le checkpoint).
EV re-priced en R post-hoc: base cost_rt 0.005 (contrat vérifié) et
optimiste 0.002 (taker 0.1%/côté); issues TP/SL/TIMEOUT jamais touchées.
Sortie: JSON + tableaux console.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adan_trading_bot.models.plan_inference import PlanModel                      # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import load_split             # noqa: E402
from masking_test import plan_logits                                              # noqa: E402

FEE_BASE_RT = 0.005
FEE_OPT_RT = 0.002          # taker 0.1%/côté — scénario de mesure post-hoc
N_BOOT = 2000
MAE_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def day_bootstrap_ci(values: np.ndarray, days: np.ndarray, rng):
    uniq, inv = np.unique(days, return_inverse=True)
    day_means = np.array([values[inv == k].mean() for k in range(len(uniq))])
    idx = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
    boots = day_means[idx].mean(axis=1)
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))], int(len(uniq))


def score_split(model: PlanModel, split_dir: Path):
    tensors, data, _ = load_split(str(split_dir), model.layout)
    std = model.norm(tensors)
    rows = torch.arange(len(data["outcome"]))
    pooled = []
    with torch.no_grad():
        for chunk in rows.split(512):
            s = data["state_idx"][chunk]
            pooled.append(model.perception.state_z(std["bar"][s], std["seq"][s], std["c1h"][s],
                                                   std["c4h"][s], std["ind"][s]))
    pooled = torch.cat(pooled)
    logits = {"outcome": [], "net_return": [], "mae_r": []}
    with torch.no_grad():
        for start in range(0, len(data["outcome"]), 8192):
            sl = slice(start, start + 8192)
            g, b = model.perception.film(torch.cat([data["plan"][sl], data["portfolio"][sl]], dim=-1)).chunk(2, dim=-1)
            lg = model.core(model.perception.head((1.0 + g) * pooled[data["state_idx"][sl]] + b))
            for k in logits:
                logits[k].append(lg[k])
    logits = {k: torch.cat(v) for k, v in logits.items()}
    pc = F.softmax(logits["outcome"] / model.core.temp_outcome, dim=-1).numpy()
    plans = pd.read_parquet(split_dir / "plans.parquet", columns=[
        "NET_RETURN", "sl_pct", "tp_pct", "fees_rt", "MAE_R"])
    fee_rt = float(plans.fees_rt.iloc[0])
    sl = plans.sl_pct.to_numpy(dtype=np.float64)
    net_base = plans.NET_RETURN.to_numpy(dtype=np.float64)
    net_opt = (net_base * sl + fee_rt - FEE_OPT_RT) / sl
    return dict(p_tp=pc[:, 0], p_sl=pc[:, 1], p_to=pc[:, 2],
                mae_pred=logits["mae_r"].squeeze(-1).numpy(),
                outcome=data["outcome"].numpy(),
                days=pd.to_datetime(data["decision_ts"]).tz_localize(None).normalize().to_numpy(),
                net_base=net_base, net_opt=net_opt, sl=sl, tp=plans.tp_pct.to_numpy(dtype=np.float64),
                mae_r=plans.MAE_R.to_numpy(dtype=np.float64), fee_rt=fee_rt)


def case_metrics(S, mask, rng):
    tc = S["outcome"] == 0; sc = S["outcome"] == 1
    den = int((tc | sc)[mask].sum())
    ci_b, ndays = day_bootstrap_ci(S["net_base"][mask], S["days"][mask], rng)
    ci_o, _ = day_bootstrap_ci(S["net_opt"][mask], S["days"][mask], rng)
    be_b = float(np.median((S["sl"][mask] + S["fee_rt"]) / (S["sl"][mask] + S["tp"][mask]))) if mask.any() else None
    return dict(n_plans=int(mask.sum()), n_days=ndays,
                tp_rate_strict=float(tc[mask].sum() / den) if den else None,
                timeout_share=float((S["outcome"][mask] == 2).mean()),
                ev_base_R=float(S["net_base"][mask].mean()), ev_opt_R=float(S["net_opt"][mask].mean()),
                ci95_base=ci_b, ci95_opt=ci_o, breakeven_median=be_b)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="models/plan_system_one_v4_relaunch_seed1729/best_calibrated.pt")
    ap.add_argument("--splits", default="BTC:data/plan_dataset/val_v3_h576_tp15_20,DOGE:data/plan_dataset/val_doge_h576_tp15_20")
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--out", default="data/observability/veto_anticrash_gate.json")
    args = ap.parse_args()

    model = PlanModel(args.checkpoint)
    out = {"checkpoint": args.checkpoint, "checkpoint_sha256": sha(Path(args.checkpoint)),
           "fee_base_rt": FEE_BASE_RT, "fee_opt_rt_posthoc": FEE_OPT_RT, "bootstrap": N_BOOT,
           "splits": {}}
    for tag, split in (s.split(":", 1) for s in args.splits.split(",")):
        S = score_split(model, Path(split))
        rng = np.random.default_rng(args.seed)
        n = len(S["p_tp"])
        res = {"n_plans": n}

        # ---------- ÉTAPE 1 : diagnostic tête MAE ----------
        by_issue = {}
        for issue, name in ((0, "TP_FIRST"), (1, "SL_FIRST"), (2, "TIMEOUT")):
            m = S["outcome"] == issue
            by_issue[name] = dict(n=int(m.sum()),
                                  mae_r_mean=float(np.nanmean(S["mae_r"][m])),
                                  mae_r_std=float(np.nanstd(S["mae_r"][m])))
        from scipy.stats import spearmanr
        sp = {"vs_p_sl_first": float(spearmanr(S["mae_r"], S["p_sl"]).statistic),
              "vs_p_tp_first": float(spearmanr(S["mae_r"], S["p_tp"]).statistic),
              "vs_mae_r_pred": float(spearmanr(S["mae_r"], S["mae_pred"]).statistic)}
        sp_ps = {"vs_p_sl_first": float(spearmanr(S["mae_pred"], S["p_sl"]).statistic)}
        res["etape1_mae"] = dict(
            quantiles={f"q{int(q*100)}": float(np.nanquantile(S["mae_r"], q)) for q in MAE_QUANTILES},
            std=float(np.nanstd(S["mae_r"])), by_issue=by_issue, spearman_real=sp,
            spearman_pred_vs_p_sl=sp_ps)
        print(f"\n=== {tag} — ÉTAPE 1 MAE_R réel : q10/25/50/75/90 = "
              f"{[round(float(np.nanquantile(S['mae_r'], q)), 2) for q in MAE_QUANTILES]} "
              f"(std {res['etape1_mae']['std']:.2f})")
        for name, d in by_issue.items():
            print(f"    issue {name:>8}: n={d['n']:>6} MAE_R moyen {d['mae_r_mean']:.3f} ± {d['mae_r_std']:.3f}")
        print(f"    Spearman MAE_R réel vs P(SL)={sp['vs_p_sl_first']:.3f} "
              f"vs P(TP)={sp['vs_p_tp_first']:.3f} vs MAE_R prédit={sp['vs_mae_r_pred']:.3f} "
              f"| MAE_R prédit vs P(SL)={sp_ps['vs_p_sl_first']:.3f}")

        # ---------- ÉTAPE 2 : filtres anti-chute ----------
        med_p_tp = float(np.median(S["p_tp"]))
        top_mask = np.zeros(n, bool); top_mask[np.argsort(-S["p_tp"])[:n // 10]] = True
        filters = [("S1_top10_p_tp", top_mask)]
        for thr in (0.25, 0.20, 0.15):
            filters.append((f"VETO_sl<{thr:.2f}_r>=2.5",
                            (S["p_sl"] < thr) & (S["p_tp"] / np.maximum(S["p_sl"], 1e-9) >= 2.5) & (S["p_tp"] >= med_p_tp)))
        for ratio in (2.0, 3.0):
            filters.append((f"VETO_sl<0.25_r>={ratio}",
                            (S["p_sl"] < 0.25) & (S["p_tp"] / np.maximum(S["p_sl"], 1e-9) >= ratio) & (S["p_tp"] >= med_p_tp)))
        filters += [
            ("S2_ptp>.55_psl<.35", (S["p_tp"] > 0.55) & (S["p_sl"] < 0.35)),
            ("S3_ptp>.60_psl<.30", (S["p_tp"] > 0.60) & (S["p_sl"] < 0.30)),
            ("S4_ptp>.65_psl<.25", (S["p_tp"] > 0.65) & (S["p_sl"] < 0.25)),
            ("S5_maeR_pred<0.5", S["mae_pred"] < 0.5),
            ("S6_maeR_pred<0.3", S["mae_pred"] < 0.3),
            # strates par QUANTILES: le veto dans la dispersion réellement
            # produite par le modèle (les seuils absolu sont hors calibrage)
            ("V1_top10+p_sl<p25", top_mask & (S["p_sl"] < np.quantile(S["p_sl"], .25))),
            ("V2_top10+p_sl<p10", top_mask & (S["p_sl"] < np.quantile(S["p_sl"], .10))),
            ("V3_top10+p_sl<p05", top_mask & (S["p_sl"] < np.quantile(S["p_sl"], .05))),
            ("V4_top10+ratio>q75", top_mask & (S["p_tp"] / np.maximum(S["p_sl"], 1e-9) > np.quantile(S["p_tp"] / np.maximum(S["p_sl"], 1e-9), .75))),
            ("V5_top10+ratio>q90", top_mask & (S["p_tp"] / np.maximum(S["p_sl"], 1e-9) > np.quantile(S["p_tp"] / np.maximum(S["p_sl"], 1e-9), .90))),
            ("V6_top10+mae<p25", top_mask & (S["mae_pred"] < np.quantile(S["mae_pred"], .25))),
            ("V7_top10+mae<p10", top_mask & (S["mae_pred"] < np.quantile(S["mae_pred"], .10))),
        ]
        rows = []
        print(f"{'filtre':>20} | {'n':>6} {'jours':>5} | {'TP/(TP+SL)':>10} {'BE':>6} {'to%':>5} | "
              f"{'EV .005':>15} | {'EV .002':>15}")
        for name, mask in filters:
            if mask.sum() == 0:
                print(f"{name:>20} | AUCUN plan sélectionné"); rows.append({"filter": name, "n_plans": 0}); continue
            c = case_metrics(S, mask, np.random.default_rng(args.seed))
            c["filter"] = name
            rows.append(c)
            print(f"{name:>20} | {c['n_plans']:>6} {c['n_days']:>5} | "
                  f"{100*c['tp_rate_strict']:>9.1f}% {100*c['breakeven_median']:>5.1f}% {100*c['timeout_share']:>4.1f}% | "
                  f"{c['ev_base_R']:>+6.3f} [{c['ci95_base'][0]:+.3f},{c['ci95_base'][1]:+.3f}] | "
                  f"{c['ev_opt_R']:>+6.3f} [{c['ci95_opt'][0]:+.3f},{c['ci95_opt'][1]:+.3f}]")
        res["etape2_filters"] = rows
        out["splits"][tag] = res

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nJSON -> {args.out}")


if __name__ == "__main__":
    main()
