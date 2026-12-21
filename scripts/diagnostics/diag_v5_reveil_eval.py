#!/usr/bin/env python3
"""GATE v5 — évaluation comparative "réveil chute" (mandat 2026-11-04).

AUCUN entraînement ici: éval best_calibrated (v4 référence vs v5 crash-boosté)
sur les mêmes splits VAL. Deux conditions du verdict:
  C1 non-dégradation TP : AUC TP_FIRST >= 0.57
  C2 réveil chute       : AUC P(MAE>2.5%) > 0.60 ET std(prédit MAE_R) > 0.6
(Critères annexes du mandat: plage P(SL) élargie, filtre mae_pred<q25,
 veto crash dans le top-10% P(TP) avec n_jours>=100 et EV CI95 à 0.005.)
Fraude jamais commitée: fees re-priced post-hoc seulement (0.005 / 0.002).
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adan_trading_bot.models.plan_inference import PlanModel                   # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import load_split         # noqa: E402

FEE_OPT_RT = 0.002
FEE_STRESS_RT = 0.00875     # stress du mandat (RT) — repricing POST-HOC uniquement


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(model: PlanModel, split_dir: Path):
    tensors, data, _ = load_split(str(split_dir), model.layout)
    std = model.norm(tensors)
    pooled = []
    with torch.no_grad():
        for chunk in torch.arange(len(data["outcome"])).split(512):
            s = data["state_idx"][chunk]
            pooled.append(model.perception.state_z(std["bar"][s], std["seq"][s], std["c1h"][s],
                                                   std["c4h"][s], std["ind"][s]))
    pooled = torch.cat(pooled)
    keys = ("outcome", "mae_r", "mae_gt_2p5pct")
    logits = {k: [] for k in keys}
    with torch.no_grad():
        for start in range(0, len(data["outcome"]), 8192):
            sl = slice(start, start + 8192)
            g, b = model.perception.film(torch.cat([data["plan"][sl], data["portfolio"][sl]], dim=-1)).chunk(2, dim=-1)
            lg = model.core(model.perception.head((1.0 + g) * pooled[data["state_idx"][sl]] + b))
            for k in keys:
                logits[k].append(lg[k].float())
    logits = {k: torch.cat(v) for k, v in logits.items()}
    S = {}
    S["p"] = F.softmax(logits["outcome"] / model.core.temp_outcome, dim=-1).numpy()
    S["p_crash"] = torch.sigmoid(logits["mae_gt_2p5pct"]).numpy()
    S["mae_pred"] = logits["mae_r"].numpy()
    S["outcome"] = data["outcome"].numpy()
    S["days"] = pd.to_datetime(data["decision_ts"]).tz_localize(None).normalize().to_numpy()
    plans_cols = ["NET_RETURN", "sl_pct", "tp_pct", "fees_rt"]
    full_cols = pd.read_parquet(split_dir / "plans.parquet", columns=None).columns
    if "MAE_TRADE_R" in full_cols:                      # schéma relabel Phase 1B
        mae_col, flag_col, schema = "MAE_TRADE_R", "FLAG_MAE_TRADE_GT_2P5PCT", "MAE_TRADE_censored"
        plans_cols += [mae_col, flag_col]
    else:                                               # datasets legacy (bug audit A)
        mae_col, flag_col, schema = "MAE_R", "FLAG_MAE_GT_2P5PCT", "MAE_full_window_48h_LEGACY"
        plans_cols += [mae_col, flag_col]
    rel_flags = [c for c in ("FLAG_MAE_TRADE_GT_2PCT", "FLAG_MAE_TRADE_GT_3PCT",
                             "FLAG_MAE_TRADE_R_GT_050", "FLAG_MAE_TRADE_R_GT_075")
                 if c in full_cols]                     # absent du schéma legacy
    plans = pd.read_parquet(split_dir / "plans.parquet", columns=plans_cols + rel_flags)
    S["schema"] = schema
    S["flag_crash"] = plans[flag_col].to_numpy(np.float64)
    S["extra_flags"] = {c: plans[c].to_numpy(np.float64) for c in rel_flags}
    S["sl"] = plans.sl_pct.to_numpy(np.float64); S["tp"] = plans.tp_pct.to_numpy(np.float64)
    S["fee"] = float(plans.fees_rt.iloc[0])
    S["net_dir"] = plans.NET_RETURN.to_numpy(np.float64)
    S["net_opt"] = (S["net_dir"] * S["sl"] + S["fee"] - FEE_OPT_RT) / S["sl"]
    S["mae_r"] = plans[mae_col].to_numpy(np.float64)
    S["mae_r_target_semantics"] = schema
    S["gross"] = S["net_dir"] + S["fee"] / S["sl"]     # NET_RETURN charge fees_rt/sl (contrat labeler)
    S["nll_cal"] = float(F.cross_entropy(torch.log(torch.from_numpy(S["p"].clip(1e-9, None))), torch.from_numpy(data["outcome"].numpy().copy())))
    S["brier_cal"] = float(((S["p"] - np.eye(3)[data["outcome"].numpy()]) ** 2).sum(-1).mean())
    return S


def case(S, mask, rng_seed=1729, n_boot=2000):
    out = {"n_plans": int(mask.sum())}
    if mask.sum() == 0:
        return {**out, "empty": True}
    tc = (S["outcome"] == 0)[mask]; sc = (S["outcome"] == 1)[mask]
    den = int(tc.sum() + sc.sum())
    days = S["days"][mask]; vals = S["net_dir"][mask]; vals2 = S["net_opt"][mask]
    gross = S["gross"][mask]; slm = S["sl"][mask]
    vals3 = gross - FEE_STRESS_RT / slm                # stress 0.00875 RT post-hoc
    uniq, inv = np.unique(days, return_inverse=True)
    dmean = np.array([vals[inv == k].mean() for k in range(len(uniq))])
    dmean2 = np.array([vals2[inv == k].mean() for k in range(len(uniq))])
    dmean3 = np.array([vals3[inv == k].mean() for k in range(len(uniq))])
    ri = np.random.default_rng(rng_seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    ci = [float(np.quantile(dmean[ri].mean(1), 0.025)), float(np.quantile(dmean[ri].mean(1), 0.975))]
    ci2 = [float(np.quantile(dmean2[ri].mean(1), 0.025)), float(np.quantile(dmean2[ri].mean(1), 0.975))]
    ci3 = [float(np.quantile(dmean3[ri].mean(1), 0.025)), float(np.quantile(dmean3[ri].mean(1), 0.975))]
    out.update(dict(n_days=int(len(uniq)),
                    tp_rate_strict=float(tc.sum() / den) if den else None,
                    timeout=float((S["outcome"][mask] == 2).mean()),
                    ev_base_R=float(vals.mean()), ev_opt_R=float(vals2.mean()),
                    ev_stress_00875_R=float(vals3.mean()), ci95_stress=ci3,
                    ci95_base=ci, ci95_opt=ci2,
                    breakeven=float(np.median((S["sl"][mask] + S["fee"]) / (S["sl"][mask] + S["tp"][mask])))))
    return out


def evaluate(model, splits):
    res = {"sha256": sha(Path(model.ckpt_path).resolve()) if hasattr(model, "ckpt_path") else None}
    primary = list(splits.items())[0]
    for tag, split in splits.items():
        S = score(model, Path(split))
        n = len(S["outcome"])
        y = S["outcome"]; r = S["mae_r"]; mp = S["mae_pred"]
        top = np.zeros(n, bool); top[np.argsort(-S["p"][:, 0])[:n // 10]] = True
        q50, q25 = np.quantile(S["p_crash"], .5), np.quantile(S["p_crash"], .25)
        mq25 = np.quantile(mp, .25)
        filters = [
            ("S1_top10_p_tp", case(S, top)),
            ("Fc25_tous+crash<q25", case(S, S["p_crash"] < q25)),      # filtre crash PUR (mandat)
            ("Vc50_top10+crash<q50", case(S, top & (S["p_crash"] < q50))),
            ("Vc25_top10+crash<q25", case(S, top & (S["p_crash"] < q25))),
            ("Vm25_top10+mae<q25", case(S, top & (mp < mq25))),
            ("S3_ptp>.55_psl<.35", case(S, (S["p"][:, 0] > 0.55) & (S["p"][:, 1] < 0.35))),
        ]
        qs = S["p"][:, 1]
        # Ordonnancement : winrate TP strict par quartile de risque (risk head ET crash head)
        tpsl = (y == 0) | (y == 1)
        def quartile_table(qvals):
            qs4 = np.quantile(qvals, [.25, .5, .75])
            qid = np.searchsorted(qs4, qvals, side="right")
            rows = []
            for k in range(4):
                m = qid == k
                rows.append(dict(q=k + 1, n=int(m.sum()),
                                 tp_rate_strict=float((y[m] == 0).sum() / max(tpsl[m].sum(), 1)),
                                 mean_mae_true=float(r[m].mean())))
            return rows
        exc_flags = {("auc_" + c.lower().replace("flag_mae_trade_", "").replace("flag_mae_", "")):
                     float(roc_auc_score(v, S["p_crash"]))
                     for c, v in S["extra_flags"].items() if len(np.unique(v)) > 1}
        from sklearn.metrics import average_precision_score
        ae = np.abs(mp - r)
        res[tag] = dict(kpis=dict(n=n, nll_cal=S["nll_cal"], brier_cal=S["brier_cal"],
                                  target_semantics=S["mae_r_target_semantics"],
                                  mae_r_true_std=float(r.std()),
                                  auc_tp=float(roc_auc_score(y == 0, S["p"][:, 0])),
                                  auc_sl=float(roc_auc_score(y == 1, S["p"][:, 1])),
                                  auc_crash=float(roc_auc_score(S["flag_crash"], S["p_crash"])),
                                  **exc_flags,
                                  rmse_mae_r=float(np.sqrt(((mp - r) ** 2).mean())),
                                  mae_abs_mae_r=float(ae.mean()),
                                  corr_pearson=float(np.corrcoef(mp, r)[0, 1]),
                                  r2_mae_r=float(1 - ((mp - r) ** 2).sum() / ((r - r.mean()) ** 2).sum()),
                                  mae_pred_std=float(mp.std()),
                                  std_pred_over_true=float(mp.std() / max(r.std(), 1e-9)),
                                  mae_pred_range=[float(mp.min()), float(mp.max())],
                                  preval_crash_val=float(S["flag_crash"].mean()),
                                  pr_auc_crash=float(average_precision_score(S["flag_crash"], S["p_crash"])),
                                  p_sl_q1_q99=[float(np.quantile(qs, .01)), float(np.quantile(qs, .99))],
                                  p_crash_q05_q95=[float(np.quantile(S["p_crash"], .05)), float(np.quantile(S["p_crash"], .95))],
                                  quartiles_mae_pred=quartile_table(mp),
                                  quartiles_p_crash=quartile_table(S["p_crash"])),
                         filters=filters)
        print(f"\n--- {tag} [{res[tag]['kpis']['target_semantics']}] ---")
        k2 = res[tag]["kpis"]
        print(f"nll_cal {k2['nll_cal']:.4f} | AUC TP {k2['auc_tp']:.4f} SL {k2['auc_sl']:.4f} crash {k2['auc_crash']:.4f} "
              f"(PR {k2['pr_auc_crash']:.4f}, préval VAL {100*k2['preval_crash_val']:.1f}%)")
        if exc_flags:
            print("  AUC crash-head vs flags: " + " | ".join(f"{k2_.replace('auc_', '')}={v:.4f}" for k2_, v in k2.items() if k2_.startswith("auc_") and k2_ not in ("auc_tp", "auc_sl", "auc_crash")))
        print(f"  R2 {k2['r2_mae_r']:.4f} | RMSE {k2['rmse_mae_r']:.4f} | MAE abs {k2['mae_abs_mae_r']:.4f} | "
              f"corr {k2['corr_pearson']:.4f} | std mae_pred {k2['mae_pred_std']:.3f} "
              f"(cible std {k2['mae_r_true_std']:.3f}, ratio {k2['std_pred_over_true']:.2f}) "
              f"range [{k2['mae_pred_range'][0]:.2f},{k2['mae_pred_range'][1]:.2f}]")
        for label, qt in (("mae_pred", k2["quartiles_mae_pred"]), ("p_crash", k2["quartiles_p_crash"])):
            print("  quartiles " + label + ": " + " | ".join(
                f"Q{d['q']} TP_strict={100*d['tp_rate_strict']:.1f}% (MAE_true {d['mean_mae_true']:.2f})" for d in qt))
        print(f"p_sl q1/q99 = {k2['p_sl_q1_q99'][0]:.3f} / {k2['p_sl_q1_q99'][1]:.3f}")
        for name, c in filters:
            if c.get("empty"):
                print(f"{name:>22}: 0 plans"); continue
            print(f"{name:>22}: n={c['n_plans']:>5} j={c['n_days']:>4} TP/(TP+SL)={100*c['tp_rate_strict']:5.1f}% "
                  f"to={100*c['timeout']:4.1f}% | EV .005 {c['ev_base_R']:+.3f} [{c['ci95_base'][0]:+.3f},{c['ci95_base'][1]:+.3f}] "
                  f"| .00875 {c['ev_stress_00875_R']:+.3f} [{c['ci95_stress'][0]:+.3f},{c['ci95_stress'][1]:+.3f}] "
                  f"| .002 {c['ev_opt_R']:+.3f} [{c['ci95_opt'][0]:+.3f},{c['ci95_opt'][1]:+.3f}] | BE {100*c['breakeven']:.1f}%")
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", default="BTC:data/plan_dataset/val_v3_mae_trade_h576_tp15_20,DOGE:data/plan_dataset/val_doge_mae_trade_h576_tp15_20")
    ap.add_argument("--models", default="v4:models/plan_system_one_v4_relaunch_seed1729/best_calibrated.pt,"
                                      "v5:models/plan_system_one_v5_active_chute/best_calibrated.pt,"
                                      "v6a:models/plan_system_one_v6a_clean_mae/best_calibrated.pt")
    ap.add_argument("--out", default="data/observability/v6a_gate.json")
    args = ap.parse_args()
    splits = dict(s.split(":", 1) for s in args.splits.split(","))
    models = dict(m.split(":", 1) for m in args.models.split(","))
    out = {}
    for name, ck in models.items():
        print(f"\n########## {name} = {ck}")
        model = PlanModel(ck)
        res = evaluate(model, splits)
        res["checkpoint"] = ck
        res["checkpoint_sha256"] = sha(Path(ck))
        out[name] = res
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nJSON -> {args.out}")


if __name__ == "__main__":
    main()
