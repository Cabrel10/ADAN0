#!/usr/bin/env python3
"""PREFLIGHT v6B-F (mandat 2026-11-06, lecture seule, zéro entraînement ADAN).

Six features candidates, calculées UNIQUEMENT sur bougies clôturées avant la
décision (open_ts <= decision_open_ts - 5m, même convention que les états v6A
où seq_5m.lag_1 = barre qui a fermé exactement à l'instant d'ancrage) :

1. dist_to_sl_atr  = sl_pct / atr_frac_5m(t)      [atr = ind_5m.atr_pct/100 du DATASET]
2. dist_to_tp_atr  = tp_pct / atr_frac_5m(t)
3. range_pos_4h    = pos du close de la dernière bougie 4h CLÔTURÉE dans le range
                     (min low / max high) des 6 dernières bougies 4h clôturées.
4. range_pos_24h   = idem sur les 24 dernières bougies 1h clôturées.
5. upper_wick_rejection_count_24h : nb de bougies 5m clôturées (fenêtre 288 = 24h)
                     avec upper_wick/range >= 0.60 et range > 0.
6. lower_wick_rejection_count_24h : idem lower_wick.

Unités : distances en multiples d'ATR (sans dimension) ; positions dans [0,1]
(clippées, hors-range noté allant au-delà via clip) ; compteurs entiers.
Disponibilité : instant decision_open_ts (aucune bougie en cours incluse).
NaN : fenêtre historique incomplète (début de série) -> NaN, jamais 0.
Fuite : bar_5m (bougie de décision, en cours) JAMAIS utilisée.

Micro-baselines (lecture seule, entraînées sur TRAIN BTC, évaluées VAL BTC in-dist.
et VAL DOGE out-of-dist. — même statut que S1) :
  G  = LR(sl_pct, tp_pct)                       [géométrie entraînée]
  R  = LR(range_pos_4h, range_pos_24h)
  Rd = LR(range_ctx_4h.pos [dataset], shape_aggs)  [équivalent existant]
  W  = LR(2 compteurs de rejets)
  Wd = LR(moyennes wick 12 lags [dataset])         [équivalent existant]
  M  = R + W ;  GM = G + M ;  HGB = HistGradientBoosting s/ toutes 6
Cibles : f50/f75 (VAL complète) + conditionnels TP / TO / TP∪TO (labels exacts
Y_TP_FIRST|TIMEOUT, aucune reconstruction) + sous-populations TP_FIRST
MAE_R>0.5 vs <0.5 (séparable ?). IC95 des différences d'AUC APPARIÉES par blocs
7 j disjoints. + sl_pct mono et -sl_pct (AUC exacte par inversion de rangs).
Artéfact : data/observability/v6bf_preflight.json
"""
from __future__ import annotations
import json, sys, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings('ignore')

SPLITS = {
    'train_btc': ROOT / 'data/plan_dataset/train_v3_mae_trade_h576_tp15_20',
    'val_btc':   ROOT / 'data/plan_dataset/val_v3_mae_trade_h576_tp15_20',
    'val_doge':  ROOT / 'data/plan_dataset/val_doge_mae_trade_h576_tp15_20',
}
RAW = {}
for sym in ('BTCUSDT', 'DOGEUSDT'):
    RAW[sym] = {tf: pd.read_parquet(f'data/raw/{sym}_binance/{tf}/{sym}_{tf}_raw.parquet')
                for tf in ('5m', '1h', '4h')}

WICK_FRAC = 0.60          # définition du rejet : mèche >= 60 % du range
WICK_WINDOW_5M = 288      # 24 h de bougies 5m clôturées
HOURS_1H = 24             # 24 bougies 1h
BARS_4H = 6               # 24 h de bougies 4h


RAWN = {}
for sym in ('BTCUSDT', 'DOGEUSDT'):
    RAWN[sym] = {}
    for tf in ('5m', '1h', '4h'):
        df = RAW[sym][tf]
        h = df['high'].to_numpy(np.float64); l = df['low'].to_numpy(np.float64)
        c = df['close'].to_numpy(np.float64)
        cp = np.roll(c, 1); cp[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - cp), np.abs(l - cp)))
        tr[0] = h[0] - l[0]
        atr14 = pd.Series(tr).rolling(14).mean().to_numpy()
        RAWN[sym][tf] = dict(
            ts=df.index.values.astype('datetime64[m]').astype('int64'),
            o=df['open'].to_numpy(np.float64), h=h, l=l, c=c,
            atr14=atr14)


def closed_idx_n(ts64, anchor):
    a = np.int64((np.datetime64(anchor, 'm') - np.timedelta64(5, 'm')).astype('datetime64[m]').astype('int64'))
    prev = anchor - pd.Timedelta(minutes=5)
    a = np.searchsorted(ts64, np.datetime64(prev, 'm').astype('int64'), side='right') - 1
    return int(a)


def rolling_last(n, ts64, anchor):
    i = closed_idx_n(ts64, anchor)
    if i < 0 or i + 1 < n:
        return None
    return i - n + 1, i


def state_features(sym, anchor_ts, atr_frac):
    """6 features candidates pour un état (retour dict, NaN si indisponible)."""
    d5, d1, d4 = RAWN[sym]['5m'], RAWN[sym]['1h'], RAWN[sym]['4h']
    out = {}
    out['_atr_frac'] = float(atr_frac) if atr_frac is not None and np.isfinite(atr_frac) else np.nan
    # 3 : range 4h (6 bougies 4h clôturées)
    w = rolling_last(BARS_4H, d4['ts'], anchor_ts)
    if w:
        s, e = w
        rng = d4['h'][s:e + 1].max() - d4['l'][s:e + 1].min()
        out['range_pos_4h'] = float((d4['c'][e] - d4['l'][s:e + 1].min()) / rng) if rng > 0 else np.nan
    else:
        out['range_pos_4h'] = np.nan
    # 4 : range 24h (24 bougies 1h clôturées)
    w = rolling_last(HOURS_1H, d1['ts'], anchor_ts)
    if w:
        s, e = w
        rng = d1['h'][s:e + 1].max() - d1['l'][s:e + 1].min()
        out['range_pos_24h'] = float((d1['c'][e] - d1['l'][s:e + 1].min()) / rng) if rng > 0 else np.nan
    else:
        out['range_pos_24h'] = np.nan
    # 5-6 : compteurs de rejets 24h sur 288 bougies 5m clôturées
    w = rolling_last(WICK_WINDOW_5M, d5['ts'], anchor_ts)
    if w:
        s, e = w
        h, l, o, c = d5['h'][s:e + 1], d5['l'][s:e + 1], d5['o'][s:e + 1], d5['c'][s:e + 1]
        rng = h - l
        up = h - np.maximum(o, c)
        dn = np.minimum(o, c) - l
        ok = (rng > 0) & (rng >= 0.10 * d5['atr14'][s:e + 1])   # range minimal significatif
        out['upper_wick_rejection_count_24h'] = int(((up[ok] / rng[ok]) >= WICK_FRAC).sum())
        out['lower_wick_rejection_count_24h'] = int(((dn[ok] / rng[ok]) >= WICK_FRAC).sum())
        out['_n_candles_avail'] = int(len(h))
    else:
        out['upper_wick_rejection_count_24h'] = np.nan
        out['lower_wick_rejection_count_24h'] = np.nan
        out['_n_candles_avail'] = 0
    return out


def block_auc_ci(y, s_a, s_b, days, n_boot=800, seed=1729):
    """IC95 apparié de AUC(s_a) - AUC(s_b) : mêmes plans, jours regroupés en
    blocs consécutifs de 7 jours disjoints, resélection de blocs (2000 tirages)."""
    from sklearn.metrics import roc_auc_score as auc
    dd = pd.to_datetime(pd.Series(list(days))).to_numpy().astype('datetime64[D]')
    udays = np.unique(dd)
    all_d = float(auc(y, s_a) - auc(y, s_b))
    diffs = []
    rng = np.random.default_rng(seed)
    nb = len(udays) // 7
    for _ in range(n_boot):
        sel = rng.integers(0, nb, nb)
        sd = np.unique(np.concatenate([udays[k * 7:(k + 1) * 7] for k in sel]))
        m = np.isin(dd, sd)
        if len(np.unique(y[m])) < 2:
            continue
        diffs.append(float(auc(y[m], s_a[m]) - auc(y[m], s_b[m])))
    diffs = np.array(diffs)
    return all_d, float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))


def build_features(split_key):
    cache = ROOT / f'data/observability/_v6bf_feats_{split_key}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    t0 = __import__('time').time()
    d = SPLITS[split_key]
    sym = 'DOGEUSDT' if 'doge' in split_key else 'BTCUSDT'
    st = pd.read_parquet(d / 'states.parquet')
    pl = pd.read_parquet(d / 'plans.parquet')
    st_idx = st.set_index('state_id')
    names = {sid: state_features(sym, row.decision_open_ts,
                                 row['ind_5m.atr_pct'] / 100.0)
             for sid, row in st_idx.iterrows()}
    F = pd.DataFrame.from_dict(names, orient='index')
    F = F[F._n_candles_avail >= 250]  # fenêtre 24h quasi complète sinon NaN
    F = F.join(st_idx[['range_ctx_4h.pos']], how='left')
    # équivalents EXISTANTS pour wicks (12 lags disponibles dans le dataset)
    s2 = st_idx.filter(regex=r'candle_shapes_5m\.lag_\d+\.(upper_wick|lower_wick)$')
    upw = [c for c in s2.columns if 'upper' in c]; lww = [c for c in s2.columns if 'lower' in c]
    F['dataset_mean_upper_wick_12lags'] = s2[upw].mean(axis=1)
    F['dataset_mean_lower_wick_12lags'] = s2[lww].mean(axis=1)
    F['dataset_sweep_high'] = st_idx['c1h.sweep_high'] if 'c1h.sweep_high' in st_idx else np.nan
    vals = pl.merge(F, left_on='state_id', right_index=True, how='left')
    # distances ATR depuis la cible du plan et l'atr de l'état
    vals['dist_to_sl_atr'] = vals.sl_pct / vals._atr_frac
    vals['dist_to_tp_atr'] = (vals.tp_r * vals.sl_pct) / vals._atr_frac
    keep = (['dist_to_sl_atr', 'dist_to_tp_atr', 'range_pos_4h', 'range_pos_24h',
             'upper_wick_rejection_count_24h', 'lower_wick_rejection_count_24h',
             'range_ctx_4h.pos', 'dataset_mean_upper_wick_12lags', 'dataset_mean_lower_wick_12lags',
             'sl_pct', 'tp_pct', '_atr_frac', '_n_candles_avail']
            + [c for c in vals.columns if c.startswith('FLAG_MAE') or c in
               ('Y_TP_FIRST', 'Y_SL_FIRST', 'TIMEOUT', 'MAE_TRADE_R', 'MAE_TRADE', 'NET_RETURN',
                'fees_rt', 'Y_WIN', 'MFE_TRADE', 'decision_timestamp', 'state_id')])
    vals = vals[keep]
    vals.to_parquet(cache, index=False)
    print(f'build_features {split_key}: {time.time()-t0:.1f}s -> {cache.name}', flush=True)
    return vals


CHOICES = {
    'G':  ['sl_pct', 'tp_pct'],
    'R':  ['range_pos_4h', 'range_pos_24h'],
    'Rd': ['range_ctx_4h.pos'],
    'W':  ['upper_wick_rejection_count_24h', 'lower_wick_rejection_count_24h'],
    'Wd': ['dataset_mean_upper_wick_12lags', 'dataset_mean_lower_wick_12lags'],
}
CHOICES['M'] = CHOICES['R'] + CHOICES['W']
CHOICES['GM'] = CHOICES['G'] + CHOICES['M']
CHOICES['GMd'] = CHOICES['G'] + CHOICES['Rd'] + CHOICES['Wd'] + CHOICES['M']


def run_group(group, tr_df, val_dfs, targets, model='lr'):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, average_precision_score
    Xc = CHOICES[group]
    trX = tr_df[Xc].astype(float).values
    res = {}
    if model == 'lr':
        pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(max_iter=1000, C=1.0))
    else:
        pipe = HistGradientBoostingClassifier(max_depth=4, max_iter=150,
                                              learning_rate=0.06, random_state=1729)
    for tgt_name, mask_tr, col in targets:
        ytr = tr_df[col][mask_tr].values
        pipe.fit(trX[mask_tr], ytr)
        res[tgt_name] = {}
        for vk, vdf in val_dfs.items():
            yv = vdf[col].values
            pv = pipe.predict_proba(vdf[Xc].astype(float).values)[:, 1]
            cond = {}
            lbl = np.where(vdf.Y_TP_FIRST.values == 1, 'TP', np.where(vdf.Y_SL_FIRST.values == 1, 'SL', 'TO'))
            for cnm, cmask in (('TP_only', lbl == 'TP'), ('TO_only', lbl == 'TO'),
                               ('TPunionTO', (lbl == 'TP') | (lbl == 'TO'))):
                if len(np.unique(yv[cmask])) > 1 and cmask.sum() > 50:
                    cond[cnm] = dict(n=int(cmask.sum()), auc=float(roc_auc_score(yv[cmask], pv[cmask])),
                                     pr=float(average_precision_score(yv[cmask], pv[cmask])),
                                     prev=float(yv[cmask].mean()))
            res[tgt_name][vk] = dict(n=len(yv), prevalence=float(yv.mean()),
                                     auc=float(roc_auc_score(yv, pv)),
                                     pr=float(average_precision_score(yv, pv)),
                                     brier=float(((pv - yv) ** 2).mean()),
                                     logloss=float(-np.mean(yv * np.log(np.clip(pv, 1e-6, 1 - 1e-6))
                                                            + (1 - yv) * np.log(np.clip(1 - pv, 1e-6, 1 - 1e-6)))),
                                     conditionals=cond, probs=pv, days=vdf.decision_timestamp.values)
    return res


def main():
    T0 = time.time()
    print('PREFLIGHT v6B-F — lectures seule, calcul features, micro-baselines entraînées TRAIN', flush=True)
    tr = build_features('train_btc')
    vb = build_features('val_btc')
    vd = build_features('val_doge')
    out = {}
    print(f"rows: train {len(tr)}, val_btc {len(vb)}, val_doge {len(vd)}")
    print('NaN rate candidates (VAL BTC):', {c: float(vb[c].isna().mean()) for c in
          CHOICES['M'] + ['range_ctx_4h.pos']})
    out['nan_rates_val_btc'] = {c: float(vb[c].isna().mean()) for c in CHOICES['M'] + ['range_ctx_4h.pos']}

    # doublons / corrélations candidates vs existants (TRAIN BTC)
    corr = {}
    for c in CHOICES['M'] + ['range_ctx_4h.pos']:
        corrs = tr[CHOICES['M'] + ['range_ctx_4h.pos', 'dataset_mean_upper_wick_12lags',
                                   'dataset_mean_lower_wick_12lags'] + CHOICES['G']].corr(numeric_only=True)[c]
        corr[c] = {k: (None if pd.isna(v) else round(float(v), 3))
                   for k, v in corrs.items() if k != c}
    out['correlations'] = corr

    targets = [('f50', tr.FLAG_MAE_TRADE_R_GT_050.notna().values, 'FLAG_MAE_TRADE_R_GT_050'),
               ('f75', tr.FLAG_MAE_TRADE_R_GT_075.notna().values, 'FLAG_MAE_TRADE_R_GT_075')]
    val_dfs = {'val_btc': vb, 'val_doge': vd}
    for grp in ('Rd', 'Wd', 'R', 'W', 'G', 'M', 'GM', 'GMd'):
        for mdl in ('lr',):
            r = run_group(grp, tr, val_dfs, targets, model=mdl)
            key = f'{grp}@{mdl}'
            out[key] = {t: {k: {kk: vv for kk, vv in d.items() if kk not in ('probs', 'days')}
                            for k, d in v.items()} for t, v in r.items()}
            b = out[key]['f75']['val_btc']
            print(f"{key:>8} [{time.time()-T0:.0f}s]: f75 val_btc auc {b['auc']:.4f} pr {b['pr']:.4f} | "
                  f"TP∪TO {b['conditionals']['TPunionTO']['auc']:.4f} (n={b['conditionals']['TPunionTO']['n']}) | "
                  f"val_doge auc {out[key]['f75']['val_doge']['auc']:.4f}", flush=True)
    json.dump(out, open(ROOT / 'data/observability/v6bf_preflight_raw.json', 'w'),
              indent=1, default=str)
    print('RAW -> data/observability/v6bf_preflight_raw.json')


if __name__ == '__main__':
    main()
