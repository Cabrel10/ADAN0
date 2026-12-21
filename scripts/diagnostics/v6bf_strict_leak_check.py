#!/usr/bin/env python3
"""QUANTIFICATION FUITE PRÉFLIGHT v6B-F + PARITÉ BUILDER (mandat 2026-11-07).

Découverte : raw 4h/1h indexés par temps d'OUVERTURE (04:00, 08:00 UTC...).
preflight_v6bf_features.py l.86-113 sélectionne la dernière bougie tf avec
open_ts <= decision_open_ts - 5m  =  CONTENANT EN FORMATION à l'instant de
décision, dont H/L/C FINAUX ne sont connus qu'a posteriori — fuite relative
au clock de décision (~98 % des décisions 5m pour fpos_4h, ~92 % fpos_24h).

Trois conventions recomptées par décision (ts = decision_open_ts) :
  A. BUILDER (définition tracée, = nested_state_builder._rolling_range_pos) :
     contenants FERMÉS de close <= close-barre-décision  ->  e = dernier
     open <= ts - period ; fenêtre {e-N+1..e}, ref close = c[e].
  C. STRICT (-5m, lecture littérale « ancres -5m + bougies clôturées ») :
     e = dernier open <= ts - 5m - period.
  P. PREFLIGHT tel quel (fuyant) : e = dernier open <= ts - 5m (contenant
     en formation inclus, valeurs finales a posteriori).

Livré : (1) contrôle de reproduction des colonnes préflight du cache ;
(2) écarts P vs A/C par convention ; (3) AUC micro-LR (fit TRAIN population
complète, VAL BTC + VAL DOGE OOD) par convention ; (4) EV avec le filtre
GELÉ de v6bf_ev_checkpoint_check.py (top-10 % S1 p_out[:,0], GM p75 < q25
VAL ; EV = (NET_RETURN + fees_rt/sl) - palier/sl) recalculé par convention,
variante A (fit full) référence + variante B (fit TP_FIRST, MAE_R>0.5)
en diagnostic rétrospectif. HGB interdit (freeze harnais) — LR seulement.

Artéfacts : data/observability/v6bf_leak_check.json
            data/observability/_v6bf_feats_cv_*.parquet
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, 'scripts/diagnostics')

RAWN = {}
for sym in ('BTCUSDT', 'DOGEUSDT'):
    RAWN[sym] = {}
    for tf in ('5m', '1h', '4h'):
        df = pd.read_parquet(f'data/raw/{sym}_binance/{tf}/{sym}_{tf}_raw.parquet')
        RAWN[sym][tf] = dict(
            ts=df.index.values.astype('datetime64[m]').astype(np.int64),
            h=df.high.to_numpy(np.float64), l=df.low.to_numpy(np.float64),
            c=df.close.to_numpy(np.float64))

PERIOD = {'1h': 60, '4h': 240}
NWIN = {'1h': 24, '4h': 6}


def to_min(anchor):
    return int(np.datetime64(anchor, 'm').astype(np.int64))


def range_pos(sym, tf, anchor, mode):
    """pos = (c[e] - min l fenêtre) / (max h - min l fenêtre), fenêtre = N
    dernières bougies d'index e-N+1..e ; e dépend de la convention."""
    d = RAWN[sym][tf]
    period, n = PERIOD[tf], NWIN[tf]
    ts = d['ts']
    t = to_min(anchor)
    if mode == 'builder':
        hi = t - period
    elif mode == 'strict5':
        hi = t - 5 - period
    elif mode == 'preflight':
        hi = t - 5
    else:
        raise ValueError(mode)
    e = int(np.searchsorted(ts, hi, 'right') - 1)
    if e < n - 1:
        return np.nan
    s = e - n + 1
    seg = ts[s:e + 1]
    # builder/strict : fenêtre = contenants complets consécutifs (pas de gap)
    if mode != 'preflight' and (np.diff(seg) != period).any():
        return np.nan
    lo = d['l'][s:e + 1].min()
    hi_ = d['h'][s:e + 1].max()
    rng = hi_ - lo
    return float((d['c'][e] - lo) / rng) if rng > 0 else np.nan


def compute_all(anchors, sym):
    anchors = np.asarray(anchors)
    out = {}
    for tf in ('4h', '1h'):
        for mode in ('builder', 'strict5', 'preflight'):
            out[f'rp_{tf}_{mode}'] = np.fromiter(
                (range_pos(sym, tf, a, mode) for a in anchors), float, len(anchors))
    return out


def block_ci(days_d, x, block_days, n_boot=2000, seed=1729):
    rng = np.random.default_rng(seed)
    udays, idx = np.unique(days_d), None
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
        means[i] = x[np.concatenate(chunks)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    out = {'warning': 'mode preflight inclut le contenant EN FORMATION (open_ts<=t-5m'
           ' sur index temps d OUVERTURE) -> valeurs finales a posteriori = fuite ;'
           ' conventions A(builder)/C(strict5) = contenants fermés uniquement',
           'filter_frozen': 'v6bf_ev_checkpoint_check.py : LR GM TRAIN, top-10% '
           'S1 p_out[:,0], GM p75<q25 VAL, EV=(NET_RETURN+fees/sl)-palier/sl'}
    splits = {'val_btc': 'val_v3_mae_trade_h576_tp15_20',
              'val_doge': 'val_doge_mae_trade_h576_tp15_20'}
    # ── 1. recomputation + écarts par convention ────────────────────────────
    for sk, sym in (('val_btc', 'BTCUSDT'), ('val_doge', 'DOGEUSDT'),
                    ('train_btc', 'BTCUSDT')):
        F = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_{sk}.parquet')
        anchors = pd.to_datetime(F.decision_timestamp).values
        cols = compute_all(anchors, sym)
        # contrôle de reproduction : préflight recomputé == cache préflight
        for tf, cached_col in (('4h', 'range_pos_4h'), ('1h', 'range_pos_24h')):
            cached = F[cached_col].values
            ok = np.isfinite(cols[f'rp_{tf}_preflight']) & np.isfinite(cached)
            if ok.sum():
                eq = float(np.isclose(cols[f'rp_{tf}_preflight'][ok], cached[ok],
                                      atol=1e-9, rtol=0).mean())
                out.setdefault('reproduction_preflight', {})[f'{sk}_{tf}'] = dict(
                    n=int(ok.sum()), frac_equal_1e9=round(eq, 6),
                    max_abs_delta=float(np.abs(cols[f'rp_{tf}_preflight'][ok] - cached[ok]).max()))
                print(f'REPRO {sk} {tf}: equal@1e-9 {eq:.4f} maxΔ '
                      f'{out["reproduction_preflight"][f"{sk}_{tf}"]["max_abs_delta"]:.2e}', flush=True)
        for k, v in cols.items():
            F[k] = v
        F.to_parquet(ROOT / f'data/observability/_v6bf_feats_cv_{sk}.parquet', index=False)
        if sk in ('val_btc', 'val_doge'):
            for tf, short in (('4h', '4h'), ('1h', '24h')):
                a, b = F[f'rp_{tf}_builder'].values, F[f'rp_{tf}_preflight'].values
                c = F[f'rp_{tf}_strict5'].values
                oka = np.isfinite(a) & np.isfinite(b)
                okc = np.isfinite(c) & np.isfinite(b)
                da = np.abs(a[oka] - b[oka])
                dc = np.abs(c[okc] - b[okc])
                out[f'leak_{sk}_{short}'] = dict(
                    n=int(oka.sum()),
                    builder_eq_preflight=float(np.isclose(a[oka], b[oka], atol=1e-9).mean()),
                    corr_builder_preflight=float(np.corrcoef(a[oka], b[oka])[0, 1]),
                    mean_abs_delta_builder=float(da.mean()),
                    p95_abs_delta_builder=float(np.quantile(da, .95)),
                    strict5_eq_preflight=float(np.isclose(c[okc], b[okc], atol=1e-9).mean()),
                    mean_abs_delta_strict5=float(dc.mean()),
                    nan_frac_builder=float(np.isnan(a).mean()),
                    nan_frac_preflight=float(np.isnan(b).mean()))
                r = out[f'leak_{sk}_{short}']
                print(f'LEAK {sk} {short}: eq_builder {r["builder_eq_preflight"]:.3f} '
                      f'corr {r["corr_builder_preflight"]:.4f} |Δb|mean {r["mean_abs_delta_builder"]:.4f} '
                      f'|Δc|mean {r["mean_abs_delta_strict5"]:.4f}', flush=True)
    # ── 2. micro-baselines AUC par convention (fit TRAIN full = variante A) ──
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score as AUC, average_precision_score as PR
    tr = pd.read_parquet(ROOT / 'data/observability/_v6bf_feats_cv_train_btc.parquet')
    GROUPS = {'G': ['sl_pct', 'tp_pct'],
              'R_4h': ['rp_4h_builder', 'rp_4h_strict5', 'rp_4h_preflight'],
              'R_1h': ['rp_1h_builder', 'rp_1h_strict5', 'rp_1h_preflight']}
    # AUC 1-feature-per-convention : séparé par convention propre
    SINGLE = {'R4h_builder': ['sl_pct', 'tp_pct', 'rp_4h_builder'],
              'R4h_strict': ['sl_pct', 'tp_pct', 'rp_4h_strict5'],
              'R4h_pfl': ['sl_pct', 'tp_pct', 'rp_4h_preflight'],
              'R1h_builder': ['sl_pct', 'tp_pct', 'rp_1h_builder'],
              'R1h_strict': ['sl_pct', 'tp_pct', 'rp_1h_strict5'],
              'R1h_pfl': ['sl_pct', 'tp_pct', 'rp_1h_preflight'],
              'GM_builder': ['sl_pct', 'tp_pct', 'rp_4h_builder', 'rp_1h_builder'],
              'GM_strict': ['sl_pct', 'tp_pct', 'rp_4h_strict5', 'rp_1h_strict5'],
              'GM_pfl': ['sl_pct', 'tp_pct', 'rp_4h_preflight', 'rp_1h_preflight']}
    for vn, Xc in {**SINGLE}.items():
        for tgt, col in (('f75', 'FLAG_MAE_TRADE_R_GT_075'), ('f50', 'FLAG_MAE_TRADE_R_GT_050')):
            pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                 LogisticRegression(max_iter=1000, C=1.0))
            pipe.fit(tr[Xc].astype(float).values, tr[col].values)
            for vk in ('val_btc', 'val_doge'):
                vdf = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_cv_{vk}.parquet')
                y = vdf[col].values
                p = pipe.predict_proba(vdf[Xc].astype(float).values)[:, 1]
                lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP',
                               np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
                m = (lbl == 'TP') | (lbl == 'TO')
                out[f'auc_{vn}_{tgt}_{vk}'] = dict(
                    auc=round(float(AUC(y, p)), 4), pr=round(float(PR(y, p)), 4),
                    tputo=round(float(AUC(y[m], p[m])), 4),
                    tputo_pr=round(float(PR(y[m], p[m])), 4))
                print(f'{vn}_{tgt}_{vk}: auc {out[f"auc_{vn}_{tgt}_{vk}"]["auc"]:.4f} '
                      f'TP∪TO {out[f"auc_{vn}_{tgt}_{vk}"]["tputo"]:.4f}', flush=True)
    # par convention seule (sans geometry) : 4h seul / 24h seul / les deux
    for nm, Xc in (('R4hseul_builder', ['rp_4h_builder']),
                   ('R4hseul_pfl', ['rp_4h_preflight']),
                   ('R24hseul_builder', ['rp_1h_builder']),
                   ('R24hseul_pfl', ['rp_1h_preflight']),
                   ('RGMseul_builder', ['rp_4h_builder', 'rp_1h_builder']),
                   ('RGMseul_pfl', ['rp_4h_preflight', 'rp_1h_preflight'])):
        for tgt, col in (('f75', 'FLAG_MAE_TRADE_R_GT_075'),):
            pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                 LogisticRegression(max_iter=1000, C=1.0))
            pipe.fit(tr[Xc].astype(float).values, tr[col].values)
            for vk in ('val_btc', 'val_doge'):
                vdf = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_cv_{vk}.parquet')
                y = vdf[col].values
                p = pipe.predict_proba(vdf[Xc].astype(float).values)[:, 1]
                lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP',
                               np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
                m = (lbl == 'TP') | (lbl == 'TO')
                out[f'auc_{nm}_{tgt}_{vk}'] = dict(
                    auc=round(float(AUC(y, p)), 4), pr=round(float(PR(y, p)), 4),
                    tputo=round(float(AUC(y[m], p[m])), 4))
                print(f'{nm}_{tgt}_{vk}: auc {out[f"auc_{nm}_{tgt}_{vk}"]["auc"]:.4f} '
                      f'TP∪TO {out[f"auc_{nm}_{tgt}_{vk}"]["tputo"]:.4f}', flush=True)
    # ── 3. EV filtre gelé par convention (variante A + B) ────────────────────
    ev = {}
    for vk, split in splits.items():
        vdf = pd.read_parquet(ROOT / f'data/observability/_v6bf_feats_cv_{vk}.parquet')
        z = np.load(ROOT / f'data/observability/_v6bf_s1p_{split}.npz', allow_pickle=True)
        s1pr = z['p_out']
        fee = float(vdf.fees_rt.iloc[0])
        gross = vdf.NET_RETURN.values + fee / vdf.sl_pct.values
        ts = pd.to_datetime(pd.Series(list(z['ts'])))
        years = ts.dt.year.values
        lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP',
                       np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
        base_X = ['sl_pct', 'tp_pct', 'upper_wick_rejection_count_24h',
                  'lower_wick_rejection_count_24h']
        for conv, tag in (('preflight', 'pfl'), ('builder', 'builder'),
                          ('strict5', 'strict')):
            Xc = base_X + [f'rp_4h_{conv}', f'rp_1h_{conv}']
            top = np.zeros(len(vdf), bool)
            top[np.argsort(-s1pr[:, 0])[: len(vdf) // 10]] = True
            for vn, tgt in (('A_f75_full', 'FLAG_MAE_TRADE_R_GT_075'),
                            ('B_tp_sub', '__tp_sub__')):
                pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                                     LogisticRegression(max_iter=1000, C=1.0))
                if vn == 'B_tp_sub':
                    ptr = tr[tr.Y_TP_FIRST.values == 1]
                    pipe.fit(ptr[Xc].astype(float).values, (ptr.MAE_TRADE_R.values > 0.5).astype(int))
                else:
                    pipe.fit(tr[Xc].astype(float).values, tr[tgt].values)
                pgm = pipe.predict_proba(vdf[Xc].astype(float).values)[:, 1]
                mk = top & (pgm < np.quantile(pgm, .25))
                for c in (0.005, 0.00875):
                    v = gross - c / vdf.sl_pct.values
                    vp = v * vdf.sl_pct.values
                    for scope, smk in (('2022', mk & (years == 2022)),
                                       ('2023', mk & (years == 2023)),
                                       ('2022+2023', mk)):
                        if smk.sum() == 0:
                            continue
                        key = f'{vk}_{tag}_{vn}@{c}_{scope}'
                        ev[key] = dict(n=int(smk.sum()), n_days=int(len(set(
                            ts.dt.date.astype('str').values[smk]))),
                            ev_R=round(float(v[smk].mean()), 4),
                            ev_pct=round(float(vp[smk].mean()), 6))
                        if scope == '2022+2023' and smk.sum() > 5:
                            lo7, hi7 = block_ci(ts.dt.date.astype('str').values[smk],
                                                vp[smk], 7)
                            lo14, hi14 = block_ci(ts.dt.date.astype('str').values[smk],
                                                  vp[smk], 14)
                            ev[key]['ci95_pct_7j'] = [round(lo7, 5), round(hi7, 5)]
                            ev[key]['ci95_pct_14j'] = [round(lo14, 5), round(hi14, 5)]
                print(f'EV {vk} {tag} {vn}: 0.005 comb {ev[f"{vk}_{tag}_{vn}@0.005_2022+2023"]["ev_R"]:+.4f} R '
                      f'(n {ev[f"{vk}_{tag}_{vn}@0.005_2022+2023"]["n"]})', flush=True)
    out['EV'] = ev
    (ROOT / 'data/observability/v6bf_leak_check.json').write_text(json.dumps(out, indent=1))
    print('-> data/observability/v6bf_leak_check.json')


if __name__ == '__main__':
    main()
