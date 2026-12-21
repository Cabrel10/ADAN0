#!/usr/bin/env python3
"""GATE v6B-R — évaluation supervision RELATIVE (mandat 2026-11-05, zéro entraînement).

Mapping des têtes du run v6br (trainer --crash-policy relative_slfrac) :
  head 'mae_gt_2pct'   → p(SLFRAC >= 0.50)  [crash dédié pw auto 0.579]
  head 'mae_gt_3pct'   → p(SLFRAC >= 0.75)  [crash dédié pw auto 0.924]
  head 'mae_gt_2p5pct' → p(flag absolu 2.5 %) = DIAGNOSTIC seul

Sorties par (checkpoint, split) :
  * baselines sur les DEUX cibles relatives : sl_pct seul, tp_pct seul, sl+tp
    (géométrie additive sans fit), fréquences TRAIN par décile sl (sans fuite) ;
  * ROC-AUC, PR-AUC + PR-baseline (prévalence), Brier, log-loss ;
  * régression MAE_TRADE_R : R², RMSE, corr, std_ratio ;
  * winrate TP par quartile mae_pred, IC95 blocs 7 j/14 j DISJOINTS, diff
    APARIÉE Q1−Q4 (mêmes blocs bootstrap) ;
  * conditionnels TP_FIRST / TIMEOUT / TP∪TO (AUC f75 hors-SL) ;
  * EV net 0.005 / 0.00875 (repricing post-hoc depuis gross) sur filtres.
Artéfact : data/observability/v6br_gate.json
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from adan_trading_bot.models.plan_inference import PlanModel                   # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import load_split          # noqa: E402
from adan_trading_bot.policy.market_contract import load_market_contract       # noqa: E402

# Bloque évaluation : la preuve de frais signée est expirée (retrieved_at 2026-11-04T10:36,
# limite 24h ; clé API absente du poste ⇒ renouvellement impossible). Éval POST-HOC lecture
# seule : fenêtre élargie via fee_max_age_s (fees = MÊMES octets que ceux validés au
# lancement du run 2026-11-05 09:03 → sha contrat identique). require_verified_fees()
# reste NO-GO pour tout usage décisionnel. Aucun fichier contractuel modifié.
import warnings  # noqa: E402
_eval_market = load_market_contract(fee_max_age_s=30 * 86400)  # 30 j, warning explicite au chargement

SPLITS = {"BTC": ROOT / "data/plan_dataset/val_v3_mae_trade_h576_tp15_20",
          "DOGE": ROOT / "data/plan_dataset/val_doge_mae_trade_h576_tp15_20"}
TRAIN = ROOT / "data/plan_dataset/train_v3_mae_trade_h576_tp15_20"
RUN = ROOT / "models/plan_system_one_v6br_relative_mae"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def scores_ckpt(model, split_dir):
    tensors, data, _ = load_split(str(split_dir), model.layout, market=_eval_market)
    std = model.norm(tensors)
    s = data["state_idx"]; N = len(data["outcome"])
    pooled = []
    with torch.no_grad():
        for c in torch.arange(N).split(512):
            pooled.append(model.perception.state_z(std["bar"][s[c]], std["seq"][s[c]],
                                                   std["c1h"][s[c]], std["c4h"][s[c]], std["ind"][s[c]]))
    pooled = torch.cat(pooled)
    keys = ("outcome", "mae_r", "mae_gt_2pct", "mae_gt_3pct", "mae_gt_2p5pct")
    ac = {k: [] for k in keys}
    with torch.no_grad():
        for a in range(0, N, 8192):
            sl = slice(a, a + 8192)
            g, b = model.perception.film(torch.cat([data["plan"][sl], data["portfolio"][sl]], -1)).chunk(2, -1)
            lg = model.core(model.perception.head((1.0 + g) * pooled[s[sl]] + b))
            for k in ac:
                ac[k].append(lg[k].float())
    ac = {k: torch.cat(v) for k, v in ac.items()}
    return dict(p50=torch.sigmoid(ac["mae_gt_2pct"]).numpy(),
                p75=torch.sigmoid(ac["mae_gt_3pct"]).numpy(),
                pabs=torch.sigmoid(ac["mae_gt_2p5pct"]).numpy(),
                mp=ac["mae_r"].numpy(),
                p_out=torch.softmax(ac["outcome"], -1).numpy(),
                days=pd.to_datetime(pd.Series(data["decision_ts"])).to_numpy().astype("datetime64[D]"))


def block_rates(days, mask1, mask2, n_boot=2000, rng=None):
    """Pooled rate mask1/(mask1+mask2) par échantillonnage de blocs disjoints (7 j / 14 j)."""
    udays = np.unique(days)
    a1 = (days[None, :] == udays[:, None]) @ mask1
    a2 = (days[None, :] == udays[:, None]) @ mask2
    cis = {}
    for bl in (7, 14):
        nblk = int(np.ceil(len(udays) / bl))
        bidx = [np.arange(i * bl, min((i + 1) * bl, len(udays))) for i in range(nblk)]
        num = np.empty(n_boot); den = np.empty(n_boot)
        r = rng if rng is not None else np.random.default_rng(1729)
        for bb in range(n_boot):
            sd = np.unique(np.concatenate([bidx[j] for j in r.integers(0, nblk, nblk)]))
            num[bb] = a1[sd].sum(); den[bb] = (a1[sd] + a2[sd]).sum()
        cis[bl] = num / np.maximum(den, 1)
    return cis


def main():
    out = {"phase": "GATE v6B-R évaluation (zéro entraînement)",
           "mapping": {"mae_gt_2pct": "p(SLFRAC>=0.50)", "mae_gt_3pct": "p(SLFRAC>=0.75)",
                       "mae_gt_2p5pct": "p(absolu 2.5%) = DIAGNOSTIC"}}
    plans, train_rng_dec = {}, {}
    for tag, d in SPLITS.items():
        plans[tag] = pd.read_parquet(d / "plans.parquet",
                                     columns=["sl_pct", "tp_pct", "MAE_TRADE_R",
                                              "FLAG_MAE_TRADE_R_GT_050", "FLAG_MAE_TRADE_R_GT_075",
                                              "NET_RETURN", "fees_rt", "Y_TP_FIRST", "Y_SL_FIRST"])
    tr_pl = pd.read_parquet(TRAIN / "plans.parquet",
                            columns=["sl_pct", "FLAG_MAE_TRADE_R_GT_050", "FLAG_MAE_TRADE_R_GT_075"])
    dec_t = pd.qcut(tr_pl.sl_pct, 10, labels=False, duplicates="drop")
    rate50 = tr_pl.groupby(dec_t).FLAG_MAE_TRADE_R_GT_050.mean().to_numpy()
    rate75 = tr_pl.groupby(dec_t).FLAG_MAE_TRADE_R_GT_075.mean().to_numpy()
    train_rates = {"050": float(tr_pl.FLAG_MAE_TRADE_R_GT_050.mean()), "075": float(tr_pl.FLAG_MAE_TRADE_R_GT_075.mean())}
    out["train_rates_pos_weight_context"] = {**train_rates, "pw50": 0.5789, "pw75": 0.9241}

    ckpts = {p.stem: p for p in sorted(RUN.glob("step_*.pt"))}
    if (RUN / "best.pt").exists(): ckpts["best_nll(step1000)"] = RUN / "best.pt"
    if (RUN / "best_risk.pt").exists(): ckpts["best_risk(moyAUC+R2)"] = RUN / "best_risk.pt"
    if (RUN / "best_calibrated.pt").exists(): ckpts["best_calibrated"] = RUN / "best_calibrated.pt"

    for ck_tag, path in ckpts.items():
        model = PlanModel(path, market=_eval_market)
        out.setdefault("checkpoints", {})[ck_tag] = dict(path=str(path.relative_to(ROOT)), sha256=sha(path))
        for tag, split_dir in SPLITS.items():
            sc = scores_ckpt(model, split_dir)
            pl = plans[tag]
            y50 = pl.FLAG_MAE_TRADE_R_GT_050.values; y75 = pl.FLAG_MAE_TRADE_R_GT_075.values
            r = pl.MAE_TRADE_R.values; sl = pl.sl_pct.values
            net = pl.NET_RETURN.values; fee = float(pl.fees_rt.iloc[0])
            y_out = np.where(pl.Y_TP_FIRST.values == 1, 0, np.where(pl.Y_SL_FIRST.values == 1, 1, 2))
            y_lbl = np.where(pl.Y_TP_FIRST.values == 1, "TP", np.where(pl.Y_SL_FIRST.values == 1, "SL", "TO"))
            days = sc["days"]
            mtp = (y_out == 0).astype(np.int64); msl = (y_out == 1).astype(np.int64)

            dec = pd.qcut(sl, 10, labels=False, duplicates="drop")
            emp = {"050": rate50[dec], "075": rate75[dec]}
            base = {}
            for tgt, lab, p in ((y50, "050", sc["p50"]), (y75, "075", sc["p75"])):
                base[lab] = dict(rate=float(tgt.mean()),
                                 auc_slpct=float(roc_auc_score(tgt, sl)),
                                 auc_tppct=float(roc_auc_score(tgt, pl.tp_pct.values)),
                                 auc_slpct_plus_tppct=float(roc_auc_score(tgt, sl + pl.tp_pct.values)),
                                 auc_trainfreq=float(roc_auc_score(tgt, emp[lab])),
                                 auc_model=float(roc_auc_score(tgt, p)),
                                 pr_auc=float(average_precision_score(tgt, p)),
                                 pr_baseline=float(tgt.mean()),
                                 brier_model=float(((p - tgt) ** 2).mean()),
                                 brier_trainfreq=float(((emp[lab] - tgt) ** 2).mean()),
                                 logloss_model=float(F.binary_cross_entropy(
                                     torch.as_tensor(np.clip(p, 1e-6, 1 - 1e-6).astype(np.float32)),
                                     torch.as_tensor(tgt.astype(np.float32))).item()))

            quart = pd.qcut(sc["mp"], 4, labels=False, duplicates="drop")
            qt = []
            for q in range(4):
                mq = quart == q
                cis = block_rates(days, ((mtp == 1) & mq).astype(np.int64),
                                  ((msl == 1) & mq).astype(np.int64), rng=np.random.default_rng(1729))
                qt.append(dict(q=q + 1, n=int(mq.sum()), mp_mean=float(sc["mp"][mq].mean()),
                               maer_true=float(((r[mq]).mean())),
                               tp_rate7=float(mtp[mq].sum() / max(mtp[mq].sum() + msl[mq].sum(), 1)),
                               ci7=[float(np.quantile(cis[7], .025)), float(np.quantile(cis[7], .975))]))
            rng2 = np.random.default_rng(1729)
            diffs = {}
            udays = np.unique(days)
            for bl in (7, 14):
                nblk = int(np.ceil(len(udays) / bl))
                bidx = [np.arange(i * bl, min((i + 1) * bl, len(udays))) for i in range(nblk)]
                dd = []
                for bb in range(2000):
                    sd = np.unique(np.concatenate([bidx[j] for j in rng2.integers(0, nblk, nblk)]))
                    mind = np.isin(days, udays[sd])
                    d1 = mtp[mind & (quart == 0)].sum() / max((mtp + msl)[mind & (quart == 0)].sum(), 1)
                    d4 = mtp[mind & (quart == 3)].sum() / max((mtp + msl)[mind & (quart == 3)].sum(), 1)
                    dd.append(float(d1 - d4))
                diffs[bl] = dict(mean=float(np.mean(dd)), ci95=[float(np.quantile(dd, .025)), float(np.quantile(dd, .975))])

            conds = {}
            for nm, m in (("TP_only", y_lbl == "TP"), ("TO_only", y_lbl == "TO"), ("TP_TO", (y_lbl == "TP") | (y_lbl == "TO"))):
                if m.sum() and len(np.unique(y75[m])) > 1:
                    conds[nm] = dict(n=int(m.sum()),
                                     auc75=float(roc_auc_score(y75[m], sc["p75"][m])),
                                     auc50=float(roc_auc_score(y50[m], sc["p50"][m])),
                                     preval75=float(y75[m].mean()))

            top = np.zeros(len(y_out), bool); top[np.argsort(-sc["p_out"][:, 0])[: len(y_out) // 10]] = True
            q75thr = np.quantile(sc["p75"], .25)
            masks = {"S1_top10_p_tp": top, "F75q25_tous": sc["p75"] < q75thr,
                     "S1+f75<q25": top & (sc["p75"] < q75thr)}
            gross = net + fee / sl
            def ev(mask, fee_rt):
                v = (gross - fee_rt / sl)[mask]
                dd = pd.to_datetime(pd.Series(days[mask])).to_numpy().astype("datetime64[D]")
                uu, inv = np.unique(dd, return_inverse=True)
                dm = np.array([v[inv == k].mean() for k in range(len(uu))])
                return dict(n=int(mask.sum()), tp_rate_strict=float(mtp[mask].sum() / max(mtp[mask].sum() + msl[mask].sum(), 1)),
                            ev=float(v.mean()), ev_daily=float(dm.mean()))
            filt = {nm: dict(immune=None, x5=ev(m, 0.005), x875=ev(m, 0.00875)) for nm, m in masks.items()}

            out["checkpoints"][ck_tag][tag] = dict(
                n=int(len(y_out)),
                prevalence={"050": float(y50.mean()), "075": float(y75.mean())},
                baselines=base, quartiles=qt, diff_q1_q4=diffs,
                mae_regression=dict(r2=float(1 - ((sc["mp"] - r) ** 2).sum() / ((r - r.mean()) ** 2).sum()),
                                    rmse=float(np.sqrt(((sc["mp"] - r) ** 2).mean())),
                                    corr=float(np.corrcoef(sc["mp"], r)[0, 1]),
                                    std_ratio=float(sc["mp"].std() / r.std())),
                conditionals=conds, filters=filt)
            b75 = base["075"]
            print(f"{ck_tag:>22} {tag:>4}: AUC f75 modèle {b75['auc_model']:.4f} "
                  f"(sl {b75['auc_slpct']:.4f}, freq {b75['auc_trainfreq']:.4f}) | PR {b75['pr_auc']:.4f} "
                  f"(base {b75['pr_baseline']:.3f}) | R² {out['checkpoints'][ck_tag][tag]['mae_regression']['r2']:.3f}")
    outp = ROOT / "data/observability/v6br_gate.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1))
    print("JSON ->", outp)


if __name__ == "__main__":
    main()
