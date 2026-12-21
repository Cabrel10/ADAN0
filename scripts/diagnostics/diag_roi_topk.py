#!/usr/bin/env python3
"""GATE ROI — "P(TP)>50% et chute>50%, est-ce qu'on gagne ?" (mandat 2026-11-04).

Ce diagnostic ne fait AUCUN entraînement, ne lit jamais TEST, ne modifie aucun
dataset ni contrat. Les frais sontacles au contrat vérifié (sha d50d4cb14f53,
cost_rt 0.005) ; le scenario 0.00875 est une RE-PRICING post-hoc des plans
(issues TP/SL/TIMEOUT intactes : seulement NET_RETURN est recalculé).

Pour chaque split (dataset de plans) et le checkpoint fourni :
  1. scorer tous les plans VAL (P(TP_FIRST) calibrée + EV prédite en R) ;
  2. tops {20,10,5,2,1}% selon chaque ranking : n plans, n jours distincts,
     TP/(TP+SL) réalisé, % timeout, EV nette en R aux deux paliers, IC95 par
     bootstrap de blocs de JOURS (2000 tirages) ;
  3. seuil de rentabilité exact (SL%+coût)/(TP%+SL%) avec les SL réels, et le
     TP/(TP+SL) de base ; l'EV en R moyenne reste l'arbitre global (timeouts
     inclus, chaque plan a son propre TP%/SL%/frais) ;
  4. placebo : même procédure sur scores permutés (200 tirages) → l'écart
     réel-placebo mesure ce que le TRI du modèle apporte, pas seulement les
     taux de base ;
  5. présence/variance de MAE_R et des flags MAE dans le dataset.
Sortie : un JSON + un tableau console.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adan_trading_bot.models.plan_inference import PlanModel                      # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import load_split             # noqa: E402
from masking_test import plan_logits                                              # noqa: E402

FEE_STRESS_RT = 0.00875          # +75% sur 0.005 — scénario de MESURE, pas de contrat
DAYS_MIN_EDGE = 100              # règle patron: >=100 jours indépendants


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def day_block_bootstrap(values: np.ndarray, days: np.ndarray, n_boot: int, rng: np.random.Generator):
    """Resample DAYS with replacement; statistic = mean over selected day-means."""
    uniq, inv = np.unique(days, return_inverse=True)
    day_means = np.array([values[inv == k].mean() for k in range(len(uniq))])
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boots = day_means[idx].mean(axis=1)
    return (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))), len(uniq), day_means.mean()


def score_split(model: PlanModel, split_dir: Path):
    tensors, data, _manifest = load_split(str(split_dir), model.layout)
    std = model.norm(tensors)
    rows = torch.arange(len(data["outcome"]))
    # 1) état poolé une fois par état (source unique perception.state_z)
    pooled = []
    with torch.no_grad():
        for chunk in rows.split(512):
            s = data["state_idx"][chunk]
            pooled.append(model.perception.state_z(std["bar"][s], std["seq"][s], std["c1h"][s],
                                                   std["c4h"][s], std["ind"][s]))
    pooled = torch.cat(pooled)
    # 2) tête plan-conditionnée par plan (calibrée : temps embarqués dans le ckpt)
    logits = plan_logits(model, pooled, data["plan"], data["portfolio"], data["state_idx"])
    p_tp = torch.softmax(logits["outcome"], dim=-1)[:, 0].numpy()
    ev_pred = logits["net_return"].squeeze(-1).numpy()

    plans = pd.read_parquet(split_dir / "plans.parquet", columns=[
        "NET_RETURN", "sl_pct", "tp_pct", "fees_rt", "TIMEOUT",
        "MAE", "MAE_R", "FLAG_MAE_GT_2PCT", "FLAG_MAE_GT_2P5PCT", "FLAG_MAE_GT_3PCT"])
    outcome = data["outcome"].numpy()
    days = pd.to_datetime(data["decision_ts"]).tz_localize(None).normalize().to_numpy()
    fee_rt = plans.fees_rt.to_numpy(dtype=np.float64)
    assert np.allclose(fee_rt, fee_rt[0]), "fee_RT non homogène dans le split — contrat rompu"
    sl = plans.sl_pct.to_numpy(dtype=np.float64)
    tp = plans.tp_pct.to_numpy(dtype=np.float64)
    net_base = plans.NET_RETURN.to_numpy(dtype=np.float64)          # R, cost_rt 0.005
    net_stress = (net_base * sl + fee_rt[0] - FEE_STRESS_RT) / sl   # R, re-pricing post-hoc
    return dict(p_tp=p_tp, ev_pred=ev_pred, outcome=outcome, days=days,
                net_base=net_base, net_stress=net_stress, sl=sl, tp=tp, fee_rt=fee_rt[0],
                mae_r=plans.MAE_R.to_numpy(), mae_flags=plans[[
                    "FLAG_MAE_GT_2PCT", "FLAG_MAE_GT_2P5PCT", "FLAG_MAE_GT_3PCT"]].to_numpy())


def evaluate_case(S, mask, rng, n_boot):
    tc, sc = S["outcome"] == 0, S["outcome"] == 1
    tp_sl = int(tc[mask].sum() + sc[mask].sum())
    out = dict(n_plans=int(mask.sum()), timeout_share=float((S["outcome"][mask] == 2).mean()),
               tp_rate_strict=float(tc[mask].sum() / tp_sl) if tp_sl else None,
               ev_base_R=float(S["net_base"][mask].mean()), ev_stress_R=float(S["net_stress"][mask].mean()),
               median_breakeven=float(np.median((S["sl"][mask] + S["fee_rt"]) / (S["sl"][mask] + S["tp"][mask]))))
    lo_hi, nday, _ = day_block_bootstrap(S["net_stress"][mask], S["days"][mask], n_boot, rng)
    lo_b, _, _ = day_block_bootstrap(S["net_base"][mask], S["days"][mask], n_boot, rng)
    out.update(ci95_stress_R=list(lo_hi), ci95_base_R=list(lo_b), n_days=int(nday))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="models/plan_system_one_v4_relaunch_seed1729/best_calibrated.pt")
    ap.add_argument("--splits", default="BTC:data/plan_dataset/val_v3_h576_tp15_20")
    ap.add_argument("--tops", default="20,10,5,2,1", help="percent, comma-separated")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--placebo", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--out", default="data/observability/roi_topk_gate.json")
    args = ap.parse_args()

    model = PlanModel(args.checkpoint)
    ck_hash = sha(Path(args.checkpoint))
    tops = [int(t) for t in args.tops.split(",")]
    out = {"checkpoint": args.checkpoint, "checkpoint_sha256": ck_hash,
           "fee_base_rt": None, "fee_stress_rt_posthoc": FEE_STRESS_RT,
           "market_contract_sha256": model.market_contract_sha256() if callable(getattr(model, "market_contract_sha256", None)) else model.market.sha256(),
           "bootstrap_days": args.bootstrap, "placebo_draws": args.placebo,
           "splits": {}}
    for tag, split in (s.split(":", 1) for s in args.splits.split(",")):
        S = score_split(model, Path(split))
        rng = np.random.default_rng(args.seed)
        n = len(S["net_base"])
        # --- statistiques de base (mandat point 3) ---
        base = dict(n_plans=n,
                    base_tp_rate_strict=float((S["outcome"] == 0).sum() / max(1, (S["outcome"] != 2).sum())),
                    base_ev_R=float(S["net_base"].mean()), base_ev_stress_R=float(S["net_stress"].mean()),
                    breakeven_median_all=float(np.median((S["sl"] + S["fee_rt"]) / (S["sl"] + S["tp"]))),
                    mae_R_present=bool(np.isfinite(S["mae_r"]).all()),
                    mae_R_std=float(np.std(S["mae_r"])), mae_R_var=float(np.var(S["mae_r"])),
                    mae_flag_base={c: float(f.mean()) for c, f in zip(
                        ("gt_2pct", "gt_2p5pct", "gt_3pct"), S["mae_flags"].T)})
        cases = []
        for rname, ranks in (("p_tp_first", S["p_tp"]), ("ev_pred", S["ev_pred"])):
            order = np.argsort(-ranks)
            for top in tops:
                mask = np.zeros(n, dtype=bool); mask[order[:n * top // 100]] = True
                c = evaluate_case(S, mask, rng, args.bootstrap)
                # placebo: scores permutés (le rank NE porte AUCUNE information)
                pdo = []
                prng = np.random.default_rng(args.seed + top)
                for _ in range(args.placebo):
                    m = np.zeros(n, dtype=bool)
                    m[prng.permutation(n)[:n * top // 100]] = True
                    pdo.append(S["net_stress"][m].mean())
                po = np.array(pdo)
                c.update(rank=rname, top_pct=top,
                         placebo_mean_stress=float(po.mean()), placebo_sd_stress=float(po.std()),
                         placebo_p_real=float((po >= c["ev_stress_R"]).mean()))
                cases.append(c)
        out["splits"][tag] = dict(split_dir=split, base=base, cases=cases)

        # --- tableau console (10 lignes par split) ---
        b = S["outcome"] == 0; sl_ = S["outcome"] == 1; to = S["outcome"] == 2
        den = (b | sl_).sum()
        print(f"\n=== {tag} ({split}) n={n} plans | base TP/(TP+SL)={100*b.sum()/den:.1f}% "
              f"(n={den}) | timeout={100*to.mean():.1f}% | EV base {S['net_base'].mean():+.3f}R "
              f"stress {S['net_stress'].mean():+.3f}R | breakeven médian {100*base['breakeven_median_all']:.1f}%")
        print(f"{'rank':>11} {'top%':>4} | {'n':>6} {'jours':>5} | {'TP/(TP+SL)':>10} {'seuilBE':>7} | "
              f"{'EV .005':>8} {'IC95':>15} | {'EV .00875':>9} {'IC95':>15} | {'placebo':>8} {'p_real':>6}")
        for c in cases:
            print(f"{c['rank']:>11} {c['top_pct']:>4} | {c['n_plans']:>6} {c['n_days']:>5} | "
                  f"{100*c['tp_rate_strict']:>9.1f}% {100*c['median_breakeven']:>6.1f}% | "
                  f"{c['ev_base_R']:>+8.3f} [{c['ci95_base_R'][0]:+.3f},{c['ci95_base_R'][1]:+.3f}] | "
                  f"{c['ev_stress_R']:>+9.3f} [{c['ci95_stress_R'][0]:+.3f},{c['ci95_stress_R'][1]:+.3f}] | "
                  f"{c['placebo_mean_stress']:>+8.3f} {c['placebo_p_real']:>6.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nJSON -> {args.out}")


if __name__ == "__main__":
    main()
