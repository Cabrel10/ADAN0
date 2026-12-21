#!/usr/bin/env python3
"""PHASE 0 — audit ciblé v6A (mandat 2026-11-05, ZÉRO entraînement).

Items couverts :
  1-3. Mapping des cibles crash (documenté dans le code du trainer ; ce script
       ne fait que référencer) + orientation des scores (AUC(y, score), score
       orienté « plus grand = plus de crash », classe positive = flag 1).
  4.   Baselines sur VAL BTC/DOGE : sl_pct seul, tp_pct seul, table de
       fréquences TRAIN P(flag | décile sl), et ablations APPARIÉES du
       checkpoint v6A (géométrie seule / marché seul / complet) — même poids,
       aucun réentraînement.
  5.   Prévalences flags absolus/relatifs par issue (TP/SL/TIMEOUT) et par
       décile sl_pct ; tableaux croisés p_crash × MAE_true × sl_pct × issue.
  6.   Sensibilité checkpoint : best_calibrated (step 1000, critère NLL)
       vs last (step 3000, raw). NOTE : ckpt_every=50k ⇒ steps 500..2500 non
       persistés ; historique outcome par 500 pas dans report_3000.json.
  7.   IC95 par blocs temporels de 7 jours (fenêtres 576 barres = 2 j : les
       jours ne sont pas indépendants) pour le winrate TP par quartile de
       mae_pred.

Artéfact : data/observability/v6a_phase0_audit.json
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
from adan_trading_bot.models.plan_inference import PlanModel                    # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import load_split           # noqa: E402

SPLITS = {"BTC": ROOT / "data/plan_dataset/val_v3_mae_trade_h576_tp15_20",
          "DOGE": ROOT / "data/plan_dataset/val_doge_mae_trade_h576_tp15_20"}
TRAIN = ROOT / "data/plan_dataset/train_v3_mae_trade_h576_tp15_20"
CKPTS = {"v6a_best(step1000,calibré)": "models/plan_system_one_v6a_clean_mae/best_calibrated.pt",
         "v6a_last(step3000,raw)": "models/plan_system_one_v6a_clean_mae/last.pt"}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def pooled_of(std, state_idx, neutral=False):
    """state_z par ligne (neutral=True → tensors marché remplacés par leur moyenne)."""
    if neutral:
        def neut(t):
            dims = (len(state_idx),) + (-1,) * (t.ndim - 1)
            return t.mean(0, keepdim=True).expand(dims)
        return (neut(std["bar"]), neut(std["seq"]), neut(std["c1h"]),
                neut(std["c4h"]), neut(std["ind"]))
    return std["bar"], std["seq"], std["c1h"], std["c4h"], std["ind"]


def scores(model, tensors, data):
    """Rend p_crash pour : complet / géométrie seule / marché seul (mêmes poids)."""
    std = model.norm(tensors)
    s = data["state_idx"]
    N = len(data["outcome"])
    pooled_full = []
    with torch.no_grad():
        for c in torch.arange(N).split(512):
            pooled_full.append(model.perception.state_z(*[x[s[c]] for x in pooled_of(std, s)]))
    pooled_full = torch.cat(pooled_full)
    neutral = []
    with torch.no_grad():
        for c in torch.arange(N).split(512):
            neutral.append(model.perception.state_z(*pooled_of(std, s[c], neutral=True)))
    pooled_geo = torch.cat(neutral)                     # constante (marché neutralisé)
    plan_mean = data["plan"].mean(0, keepdim=True).expand(N, -1)
    port_mean = data["portfolio"].mean(0, keepdim=True).expand(N, -1)

    def head_pass(plan_in, port_in, pooled_in):
        out, mps = [], []
        with torch.no_grad():
            for a in range(0, N, 8192):
                sl = slice(a, a + 8192)
                g, b = model.perception.film(torch.cat([plan_in[sl], port_in[sl]], -1)).chunk(2, -1)
                lg = model.core(model.perception.head((1.0 + g) * pooled_in[s[sl]] + b))
                out.append(torch.sigmoid(lg["mae_gt_2p5pct"]).float())
                mps.append(lg["mae_r"].float())
        return dict(p=torch.cat(out).numpy(), mp=torch.cat(mps).numpy())

    return dict(full=head_pass(data["plan"], data["portfolio"], pooled_full),
                geo_only=head_pass(data["plan"], data["portfolio"], pooled_geo),
                market_only=head_pass(plan_mean, port_mean, pooled_full))


def main():
    out = {"phase": "PHASE 0 audit v6A (zéro entraînement ; ablations appariées du même checkpoint)",
           "mapping_hypotheses": {
               "supervised_crash_heads": ("mae_gt_2pct, mae_gt_2p5pct, mae_gt_3pct — TOUTES ABSOLUES sur "
                                          "MAE_TRADE censorié; la loss crash dédiée (pos_weight auto 4.462) "
                                          "s'applique UNIQUEMENT à mae_gt_2p5pct"),
               "relative_flags_supervised": False,
               "note_item2_3": ("AUC(p_crash, FLAG_MAE_TRADE_R_GT_*) < 0.5 = référence CROSS-TÂCHE (le score "
                                "manifeste appris pour la classe positive MAE_TRADE>2.5%) ; PAS un rang inversé "
                                "d'une tâche apprise. Orientation du score : plus grand = plus de crash."),
               "ckpt_evidence": ("ckpt_every=50000 ⇒ step_500..2500 NON persistés ; sensibilité checkpoint mesurée "
                                 "sur best.pt(step1000) vs last.pt(step3000) ; historique VAL outcome par 500 pas "
                                 "dans report_3000.json ; evaluate() ne calcule AUCUNE métrique risque VAL.")}}

    train_plans = pd.read_parquet(TRAIN / "plans.parquet",
                                  columns=["sl_pct", "FLAG_MAE_TRADE_GT_2P5PCT"])

    for tag, ck in CKPTS.items():
        model = PlanModel(ROOT / ck)
        out.setdefault("checkpoints", {})[tag] = dict(path=ck, sha256=sha(ROOT / ck))
        for stg, split_dir in SPLITS.items():
            tensors, data, _ = load_split(str(split_dir), model.layout)
            plans = pd.read_parquet(split_dir / "plans.parquet",
                                    columns=["sl_pct", "tp_pct", "MAE_TRADE_R",
                                             "FLAG_MAE_TRADE_GT_2P5PCT", "FLAG_MAE_TRADE_R_GT_050",
                                             "FLAG_MAE_TRADE_R_GT_075", "Y_TP_FIRST", "Y_SL_FIRST",
                                             "NET_RETURN", "decision_timestamp"])
            y_tp = plans.Y_TP_FIRST.values; y_sl = plans.Y_SL_FIRST.values
            y_out = np.where(y_tp == 1, "TP", np.where(y_sl == 1, "SL", "TO"))
            f25 = plans.FLAG_MAE_TRADE_GT_2P5PCT.values
            f50 = plans.FLAG_MAE_TRADE_R_GT_050.values
            f75 = plans.FLAG_MAE_TRADE_R_GT_075.values
            r = plans.MAE_TRADE_R.values; sl = plans.sl_pct.values
            days = pd.to_datetime(plans.decision_timestamp).values.astype("datetime64[D]")

            # ── item 5 : prévalences par issue et par décile sl_pct ──
            prev_by_issue = {iss: dict(n=int(m.sum()),
                                       f25=float((f25[m]).mean()), f50=float((f50[m]).mean()),
                                       f75=float((f75[m]).mean()),
                                       mae_r_mean=float(r[m].mean()),
                                       sl_mean=float(sl[m].mean()))
                             for iss, m in (("TP", y_tp == 1), ("SL", y_sl == 1), ("TO", 1 - y_tp - y_sl == 1))}
            dec = pd.qcut(sl, 10, labels=False, duplicates="drop")
            prev_by_sl_decile = [float((f25[dec == k]).mean()) for k in range(dec.max() + 1)]

            sc = scores(model, tensors, data)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            empl = pd.qcut(train_plans.sl_pct, 10, labels=False, duplicates="drop")
            rate_by_dec = train_plans.groupby(empl).FLAG_MAE_TRADE_GT_2P5PCT.mean().to_numpy()
            emp = rate_by_dec[dec]                             # table TRAIN, pas de fit

            # ── item 4 : baselines + ablations appariées (tâche : FLAG_MAE_TRADE_GT_2P5PCT) ──
            base = dict(sl_pct_alone=float(roc_auc_score(f25, sl)),
                        tp_pct_alone=float(roc_auc_score(f25, plans.tp_pct.values)),
                        train_freq_by_sl_decile=float(roc_auc_score(f25, emp)),
                        model_full=float(roc_auc_score(f25, sc["full"]["p"])),
                        model_geo_only=float(roc_auc_score(f25, sc["geo_only"]["p"])),
                        model_market_only=float(roc_auc_score(f25, sc["market_only"]["p"])),
                        cross_task_ref_f75=float(roc_auc_score(f75, sc["full"]["p"])))

            mp = sc["full"]["mp"]
            # ── tableau croisé : déciles p_crash × MAE_true / sl_pct / mix issue ──
            dc = pd.qcut(sc["full"]["p"], 10, labels=False, duplicates="drop")
            cross = [dict(p_crash_decile=k + 1, n=int((dc == k).sum()),
                          mae_r_true_mean=float(r[dc == k].mean()),
                          sl_mean=float(sl[dc == k].mean()),
                          tp_rate=float((y_out[dc == k] == "TP").mean()),
                          sl_rate=float((y_out[dc == k] == "SL").mean()),
                          f50_rate=float((f50[dc == k]).mean()))
                     for k in range(dc.max() + 1)]

            # ── item 7 : IC95 blocs 7 jours pour le winrate TP par quartile MAE_PRÉDIT
            #    (quartiles de la PRÉDICTION, point-estimate TP/(TP+SL) ; blocs de 7 jours
            #     consécutifs car fenêtres 576 barres = 2 j chevauchantes : jours non indépendants)
            udays = np.unique(days)
            ab, tb = (y_out == "TP").astype(np.int64), (y_out == "SL").astype(np.int64)
            quart = pd.qcut(mp, 4, labels=False, duplicates="drop")
            rng = np.random.default_rng(1729)
            mday_all = (days[None, :] == udays[:, None])
            if mday_all.shape[1] != len(plans):
                raise RuntimeError("matrice jours×plans désalignée")
            qt = []
            for q in range(4):
                mq = quart == q
                mday = mday_all & mq[None, :]                             # (n_days, n_plans) bool
                tp_d = mday @ ab                                          # TP par jour, dans le quartile
                sl_d = mday @ tb                                          # SL par jour, dans le quartile
                boot = {}
                for bl in (7, 14):                     # blocs DISJOINTS consécutifs, resample avec remise
                    nblk = int(np.ceil(len(udays) / bl))
                    bidx = [np.arange(i * bl, min((i + 1) * bl, len(udays))) for i in range(nblk)]
                    num = np.empty(2000); den = np.empty(2000)
                    for bb in range(2000):
                        sel = rng.integers(0, nblk, nblk)
                        sd = np.unique(np.concatenate([bidx[j] for j in sel]))
                        num[bb] = tp_d[sd].sum()
                        den[bb] = (tp_d[sd] + sl_d[sd]).sum()
                    rr = num / np.maximum(den, 1)
                    boot[bl] = [float(np.quantile(rr, .025)), float(np.quantile(rr, .975))]
                qt.append(dict(q=q + 1, n=int(mq.sum()),
                               tp_rate_strict=float(ab[mq].sum() / max((ab[mq].sum() + tb[mq].sum()), 1)),
                               mean_mae_pred=float(mp[mq].mean()),
                               mae_r_true_mean=float(r[mq].mean()),
                               ci95_block7=boot[7], ci95_block14=boot[14]))

            out["checkpoints"][tag][stg] = dict(
                n=len(plans), prevalences=dict(overall=dict(f25=float(f25.mean()),
                                                            f50=float(f50.mean()), f75=float(f75.mean())),
                                               by_issue=prev_by_issue, f25_by_sl_decile=prev_by_sl_decile),
                baselines=base, cross_table_p_crash=cross, quartiles_mae_pred=qt)

    outp = ROOT / "data/observability/v6a_phase0_audit.json"
    outp.write_text(json.dumps(out, indent=1))
    print("JSON ->", outp)


if __name__ == "__main__":
    main()
