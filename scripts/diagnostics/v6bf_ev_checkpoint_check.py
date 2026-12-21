#!/usr/bin/env python3
"""Vérification EV v6B-F préflight (mandat patron 4 points, 2026-11-07).

Reproduit EXACTEMENT le filtre gelé de preflight_v6bf_post.py (LR G-M f75 fit
TRAIN, top-10 % S1 p_out[:,0], GM p75 < q25 VAL) à partir des CACHES, puis :
  * EV par année 2022 / 2023 / combinée (fenêtre VAL BTC = 2022-01-03 →
    2023-12-29), paliers RT 0.005 et 0.00875 ;
  * moyenne par trade (R ET % du compte via ×sl_pct) vs somme cumulée ;
  * n trades, n jours distincts ;
  * décomposition TP_FIRST / SL_FIRST / TIMEOUT dans le sous-ensemble ;
  * contrôle TIMEOUT : NET_RETURN « wild » (statistiques réelles, sorti au
    close horizon, frais censurés au contrat) ;
  * IC95 bootstrap par blocs temporels 7j ET 14j sur la série des PnL filtrés
    (rééchantillonnage de jours entiers avec remise, 2000 tirages, seed 1729).
Lecture seule, <1 min. Artéfact : data/observability/v6bf_ev_check.json
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, 'scripts/diagnostics')
rng = np.random.default_rng(1729)

SPLITS = {'val_btc': 'val_v3_mae_trade_h576_tp15_20',
          'val_doge': 'val_doge_mae_trade_h576_tp15_20'}
GM = ['sl_pct', 'tp_pct', 'range_pos_4h', 'range_pos_24h',
      'upper_wick_rejection_count_24h', 'lower_wick_rejection_count_24h']
# Variante A : LR GM fit TRAIN sur f75 full (FLAG_MAE_TRADE_R_GT_075).
# Variante B : reproduction EXACTE de preflight_v6bf_post.py — le pipe de la
# section EV y était en réalité le dernier fit = sous-classe TP_FIRST
# (MAE_TRADE_R>0.5). Le +4.03 % annoncé provient de la variante B.
VARIANTS = {'A_f75_full': ('FLAG_MAE_TRADE_R_GT_075', None),
            'B_exact_post': (None, 'tp_sub_mae_gt_50')}


def block_ci(days_d, x, block_days, n_boot=2000):
    udays = np.unique(days_d)
    idx_by_day = {d: np.where(days_d == d)[0] for d in udays}
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(len(udays), size=max(1, int(np.ceil(len(udays) / block_days))), replace=True)
        chunks, k = [], 0
        for p in pick:
            if k >= block_days:
                break
            chunks.append(idx_by_day[udays[p]])
            k += 1
        means[i] = np.concatenate(chunks).dot(0) if False else x[np.concatenate(chunks)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    out = {'filter_frozen': 'preflight_v6bf_post.py reproduit (LR GM f75 TRAIN, '
           'top-10% S1 p_out[:,0] des softmax outcome, GM p75 < q25 VAL)',
           'net_return_unit': 'R (labeler_mfe_mae.py ligne 437: net = gross - fees_rt/sl_pct ; '
           'return_unit=R) ; pct_compte = NET_RETURN * sl_pct',
           'note_exploratoire': 'seuils top10%/q25 choisis APRÈS exploration VAL -> '
           'résultat EXPLORATOIRE VAL, pas confirmation indépendante'}
    for sk, split in SPLITS.items():
        vdf = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_{sk}.parquet')
        z = np.load(ROOT / f'data/observability/_v6bf_s1p_{split}.npz', allow_pickle=True)
        tr = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_train_btc.parquet')
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(max_iter=1000, C=1.0))
        ptr = tr[tr.Y_TP_FIRST.values == 1]
        pipe.fit(ptr[GM].astype(float).values, (ptr.MAE_TRADE_R.values > 0.5).astype(int))
        pgm_B = pipe.predict_proba(vdf[GM].astype(float).values)[:, 1]
        pipe.fit(tr[GM].astype(float).values, tr.FLAG_MAE_TRADE_R_GT_075.values)
        pgm_A = pipe.predict_proba(vdf[GM].astype(float).values)[:, 1]
        s1pr = z['p_out']
        fee = float(vdf.fees_rt.iloc[0])
        # série nette reproduite : (NET_RETURN + fee/sl) - palier/sl  [R]
        gross = vdf.NET_RETURN.values + fee / vdf.sl_pct.values
        ts = pd.to_datetime(pd.Series(list(z['ts'])))
        years = ts.dt.year.values
        lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP',
                       np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
        res = {}
        for vn, (tgt, _) in VARIANTS.items():
            pgm = pgm_B if vn == 'B_exact_post' else pgm_A
            top = np.zeros(len(vdf), bool)
            top[np.argsort(-s1pr[:, 0])[: len(vdf) // 10]] = True
            q25 = np.quantile(pgm, .25)
            mk_base = top & (pgm < q25)
            for c in (0.005, 0.00875):
                v = (gross - c / vdf.sl_pct.values)
                for scope, smk in (('2022', mk_base & (years == 2022)),
                                   ('2023', mk_base & (years == 2023)),
                                   ('2022+2023', mk_base)):
                    if smk.sum() == 0:
                        continue
                    d = ts.dt.date.astype('str').values[smk]
                    r = dict(n=int(smk.sum()), n_days=int(len(set(d))),
                             ev_R=float(v[smk].mean()),
                             ev_pct=float((v * vdf.sl_pct.values)[smk].mean()),
                             sum_pct=float((v * vdf.sl_pct.values)[smk].sum()))
                    lo7, hi7 = block_ci(d, (v * vdf.sl_pct.values)[smk], 7)
                    lo14, hi14 = block_ci(d, (v * vdf.sl_pct.values)[smk], 14)
                    r['ci95_pct_blocks7j'] = [lo7, hi7]
                    r['ci95_pct_blocks14j'] = [lo14, hi14]
                    res[f'{vn}_S1top10_GMf75q25@{c}_{scope}'] = r
            # composition + contrôle TIMEOUT sur le masque EXACT variante B (celui du +4.03 %)
            if vn == 'B_exact_post':
                sub, v = mk_base, (gross - 0.005 / vdf.sl_pct.values)
                res['composition'] = {o: dict(n=int((lbl[sub] == o).sum()),
                                              mean_net_R=float(vdf.NET_RETURN.values[sub & (lbl == o)].mean()))
                                      for o in ('TP', 'SL', 'TO')}
                to = sub & (lbl == 'TO')
                if to.sum():
                    nr = vdf.NET_RETURN.values[to]
                    res['timeout_wild_check'] = dict(n=int(to.sum()), mean_R=float(nr.mean()),
                                                     std_R=float(nr.std()), min_R=float(nr.min()),
                                                     max_R=float(nr.max()),
                                                     n_unique=int(pd.unique(np.round(nr, 6)).size))
                res['window'] = dict(first=str(ts.min().date()), last=str(ts.max().date()),
                                     paliers_rt=[0.005, 0.00875], fee_contrat_rt=fee,
                                     q25_B=float(np.quantile(pgm_B, .25)),
                                     n_top10_S1=int(top.sum()))
        out[sk] = res
        print(f'== {sk} ==')
        for k in sorted(res):
            if '2023' in k and 'GM' in k and '@0.005' in k:
                r = res[k]
                print(f"{k:>34}: n={r['n']:5d} j={r['n_days']:3d} EV {r['ev_R']:+.4f} R = "
                      f"{r['ev_pct']*100:+.3f} %/trade | IC95 7j [{r['ci95_pct_blocks7j'][0]*100:+.2f},"
                      f"{r['ci95_pct_blocks7j'][1]*100:+.2f}] 14j [{r['ci95_pct_blocks14j'][0]*100:+.2f},"
                      f"{r['ci95_pct_blocks14j'][1]*100:+.2f}]")
        print(json.dumps(res.get('composition', {}), indent=1))
        if 'timeout_wild_check' in res:
            print('TIMEOUT:', json.dumps(res['timeout_wild_check']))
    (ROOT / 'data/observability/v6bf_ev_check.json').write_text(json.dumps(out, indent=1))
    print('-> data/observability/v6bf_ev_check.json')


if __name__ == '__main__':
    main()
