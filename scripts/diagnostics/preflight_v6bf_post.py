#!/usr/bin/env python3
"""Post-exécution du test v6B-F : IC95 des différences d'AUC APPARIÉES (blocs 7j),
sous-classes TP_FIRST (MAE_R>0.5 vs <0.5), comparaison aux probabilités RÉELLES du
System One v6B-R best_risk (forward, pas un score proxy), double pondération EV.
Lecture seule ; artéfact final data/observability/v6bf_preflight.json
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
warnings.filterwarnings('ignore')

import preflight_v6bf_features as PF
from preflight_v6bf_features import CHOICES, block_auc_ci
from adan_trading_bot.models.plan_inference import PlanModel
from adan_trading_bot.policy.market_contract import load_market_contract
from adan_trading_bot.offline.train_plan_system_one import load_split

SPLITS = {'val_btc': ROOT / 'data/plan_dataset/val_v3_mae_trade_h576_tp15_20',
          'val_doge': ROOT / 'data/plan_dataset/val_doge_mae_trade_h576_tp15_20'}

mkt = load_market_contract(fee_max_age_s=30 * 86400)   # warning enregistré au chargement


def s1_probs(split_dir):
    cache = ROOT / f"data/observability/_v6bf_s1p_{Path(split_dir).name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return dict(p75=z['p75'], p_out=z['p_out'], mp=z['mp']), z['ts']
    model = PlanModel(ROOT / 'models/plan_system_one_v6br_relative_mae/best_risk.pt', market=mkt)
    import torch, torch.nn.functional as F
    tensors, data, _ = load_split(str(split_dir), model.layout, market=mkt)
    std = model.norm(tensors)
    s = data['state_idx']; N = len(data['outcome'])
    pooled = []
    import torch
    with torch.no_grad():
        for c in torch.arange(N).split(512):
            pooled.append(model.perception.state_z(std['bar'][s[c]], std['seq'][s[c]],
                                                   std['c1h'][s[c]], std['c4h'][s[c]], std['ind'][s[c]]))
    pooled = torch.cat(pooled)
    keys = ('outcome', 'mae_gt_3pct', 'mae_r')
    ac = {k: [] for k in keys}
    with torch.no_grad():
        for a in range(0, N, 8192):
            sl = slice(a, a + 8192)
            g, b = model.perception.film(torch.cat([data['plan'][sl], data['portfolio'][sl]], -1)).chunk(2, -1)
            lg = model.core(model.perception.head((1.0 + g) * pooled[s[sl]] + b))
            for k in keys:
                ac[k].append(lg[k].float())
    ac = {k: torch.cat(v) for k, v in ac.items()}
    import torch.nn.functional as F
    p75 = torch.sigmoid(ac['mae_gt_3pct']).numpy()
    p_out = torch.softmax(ac['outcome'], -1).numpy()
    mp = ac['mae_r'].numpy()
    np.savez(cache, p75=p75, p_out=p_out, mp=mp, ts=data['decision_ts'])
    return dict(p75=p75, p_out=p_out, mp=mp), data['decision_ts']


def main():
    print('post v6bf : chargements...')
    tr = PF.build_features('train_btc')
    vals = {k: PF.build_features(k) for k in SPLITS}
    s1 = {k: s1_probs(SPLITS[k]) for k in SPLITS}
    print('S1 probs ok')
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score as auc

    out = {}
    pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(max_iter=1000))
    Xc = CHOICES['GM']

    def probs_group(df):
        return pipe.predict_proba(df[Xc].astype(float).values)[:, 1]

    # digest des groupes (f50/f75) + CIs appariés (les scores appariés S1 sur les mêmes plans)
    for tgt_col, tgt_name in (('FLAG_MAE_TRADE_R_GT_050', 'f50'),
                              ('FLAG_MAE_TRADE_R_GT_075', 'f75')):
        pipe.fit(tr[Xc].astype(float).values, tr[tgt_col].values)
        for vk, vdf in vals.items():
            y = vdf[tgt_col].values
            pgm = probs_group(vdf)
            s1p75 = s1[vk][0]['p75']
            minus_sl = -vdf.sl_pct.values
            days = vdf.decision_timestamp.values
            lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP',
                           np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
            rows = {}
            for scope, smask in (('full', np.ones(len(y), bool)),
                                 ('TPunionTO', (lbl == 'TP') | (lbl == 'TO'))):
                yy = y[smask]
                base_auc_gm = float(auc(yy, pgm[smask]))
                d_s1, lo_s1, hi_s1 = block_auc_ci(yy, pgm[smask], s1p75[smask], days[smask])
                d_msl, lo_msl, hi_msl = block_auc_ci(yy, pgm[smask], minus_sl[smask], days[smask])
                rows[scope] = dict(n=int(smask.sum()),
                                   auc_gm=base_auc_gm,
                                   dauc_gm_minus_s1=dict(d=d_s1, ci=[lo_s1, hi_s1]),
                                   dauc_gm_minus_moins_sl=dict(d=d_msl, ci=[lo_msl, hi_msl]),
                                   auc_s1=float(auc(yy, s1p75[smask])),
                                   auc_moins_sl=float(auc(yy, minus_sl[smask])))
            out[f'{tgt_name}_{vk}_paired_ci'] = rows
            r = rows['full']
            print(f"{tgt_name} {vk}: GM {r['auc_gm']:.4f} | ΔvsS1 {r['dauc_gm_minus_s1']['d']:+.4f} "
                  f"[{r['dauc_gm_minus_s1']['ci'][0]:+.4f},{r['dauc_gm_minus_s1']['ci'][1]:+.4f}] "
                  f"| TP∪TO GM {rows['TPunionTO']['auc_gm']:.4f} Δ{rows['TPunionTO']['dauc_gm_minus_s1']['d']:+.4f}")

    # Sous-classes TP_FIRST : MAE_R>0.5 vs <0.5 (l'information 'parcours' est-elle présente ?)
    for vk, vdf in vals.items():
        ptr = tr[tr.Y_TP_FIRST.values == 1]
        ytr = (ptr.MAE_TRADE_R.values > 0.5).astype(int)
        pipe.fit(ptr[Xc].astype(float).values, ytr)
        v = vdf[vdf.Y_TP_FIRST.values == 1]
        psub = probs_group(v)
        ysub = (v.MAE_TRADE_R.values > 0.5).astype(int)
        out[f'TPsubclasses_{vk}'] = dict(n=int(len(v)), prevalence=float(ysub.mean()),
                                         auc_gm=float(auc(ysub, psub)),
                                         auc_s1=float(auc(ysub, s1[vk][0]['p75'][vdf.Y_TP_FIRST.values == 1])))
        print(f"TPsub {vk}: auc GM {out[f'TPsubclasses_{vk}']['auc_gm']:.4f} "
              f"(S1 {out[f'TPsubclasses_{vk}']['auc_s1']:.4f}, prév {ysub.mean():.3f}, n={len(v)})")

    # Double pondération EV : GM p75 bas ∩ S1 top10% P(TP) vs S1 seul
    for vk, vdf in vals.items():
        s1pr = s1[vk][0]; pgm = probs_group(vdf)
        fee = float(vdf.fees_rt.iloc[0])
        gross = vdf.NET_RETURN.values + fee / vdf.sl_pct.values
        top = np.zeros(len(vdf), bool); top[np.argsort(-s1pr['p_out'][:, 0])[: len(vdf) // 10]] = True
        q25 = np.quantile(pgm, .25)
        masks = {'S1_top10': top, 'S1top10_GMf75q25': top & (pgm < q25)}
        rows = {}
        for nm, mk in masks.items():
            for c in (0.005, 0.00875):
                v = (gross - c / vdf.sl_pct.values)[mk]
                rows[f'{nm}@{c}'] = dict(n=int(mk.sum()), ev=float(v.mean()))
        out[f'EV_{vk}'] = rows
        print(f"EV {vk}: S1top10 {rows['S1_top10@0.005']['ev']:+.4f} | "
              f"+GMf75q25 {rows['S1top10_GMf75q25@0.005']['ev']:+.4f} (n {rows['S1top10_GMf75q25@0.005']['n']})")
    json.dump(out, open(ROOT / 'data/observability/v6bf_preflight_post.json', 'w'), indent=1, default=str)
    print('POST -> data/observability/v6bf_preflight_post.json')


if __name__ == '__main__':
    main()
