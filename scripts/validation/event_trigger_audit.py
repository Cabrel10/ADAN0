#!/usr/bin/env python
"""ADAN — Brique A/B : Event Trigger → baseline 1-D → méta-modèle.

Audit de recherche, lecture seule, post-sweep v3. Répond à une seule
question : un déclencheur causal + les features de marché actuelles
contiennent-ils un signal résiduel AU-DESSUS de la géométrie des barrières ?

Décisions de protocole (dev.md §37/§38, gelées avant exécution) :
  - une seule géométrie ATR-bornée par événement, TP_r CONSTANT par
    configuration (le raccourci -tp_r disparaît par construction) ;
  - SL = clip(1,5 × ATR_1h canonique, 1,667 %, 3,0 %) ; le plancher vient de
    FEES_R_MAX = 0,30 à 0,5 % RT. ATR_5m est rejeté : 1,5 × ATR_5m a une
    médiane de 0,40 %, donc tout serait écrêté et la géométrie constante ;
  - E1 séparé par signe (E1_down = flush, E1_up = impulsion) ; CUSUM non
    signé interdit ;
  - unité d'inférence = event_id ; splits purgés + embargo 576 barres ;
  - densité recevable [0,5 ; 15] événements/jour, calculée sur TRAIN seul ;
  - BH 5 % sur la famille déclarée ; TEST scellé (données coupées < 2024).

Ce module ne modifie ni le sizing, ni les paliers, ni le contrat de frais.
Aucun PPO, aucun réentraînement de s2718.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = REPO / "data" / "processed" / "BTCUSDT_binance"
PLAN_DATA = REPO / "data" / "plan_dataset"
OUT = REPO / "reports" / "adan_event_research"

# ── Contrat gelé ────────────────────────────────────────────────────────────
HORIZON = 576                 # 48 h de barres 5m
FEES_RT_MAIN = 0.005          # contrat ADAN (RT)
FEES_RT_REF = 0.002           # référence maker
FEES_R_MAX = 0.30             # contrainte de contrat
SL_FLOOR = FEES_RT_MAIN / FEES_R_MAX   # 0,016666…
SL_CAP = 0.03
SL_ATR_MULT = 1.5
TP_R_GRID = (1.0, 1.5)
MIN_SPACING_BARS = 48         # 4 h : borne la concurrence
DENSITY_MIN, DENSITY_MAX = 0.5, 15.0
EMBARGO_BARS = HORIZON
N_FOLDS = 5
BOOTSTRAP = 400
SEED = 1729
BH_FDR = 0.05
DATA_CUT = "2024-01-01"       # TEST scellé : rien au-delà

RANGES = {
    "train": ("2017-08-20", "2022-01-01"),
    "val2022": ("2022-01-01", "2023-01-01"),
    "val2023": ("2023-01-01", "2024-01-01"),
}

# ── Features (causales, au moment de la décision) ───────────────────────────
COLS_5M = ["ema_20_ratio", "macdh_12_26_9", "rsi_14", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
COLS_1H = ["ema_50_ratio", "macdh_21_42_9", "rsi_21", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
COLS_4H = ["ema_100_ratio", "macdh_26_52_18", "rsi_28", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
# `atr_pct` et `bb_width_20_2` sont exclus de M1 : ce sont des NIVEAUX de
# volatilité, et SL = f(ATR_1h). Les laisser dans M1 permettrait de
# reconstruire la géométrie et fausserait le test d'identification.
EXCLUDE_M1 = ("atr_pct", "bb_width")


@dataclass
class Bars:
    idx: pd.DatetimeIndex
    ts: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    atr_frac: np.ndarray
    feats: pd.DataFrame

    def __len__(self) -> int:
        return self.ts.size


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _load_context(tf: str, index: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    """Features du timeframe supérieur, uniquement barres CLÔTURÉES.

    Une barre 1h d'horodatage t couvre [t, t+1h) : elle n'est disponible
    qu'à t+1h. On décale l'index de la durée du timeframe avant ffill, donc
    aucune barre en formation n'entre dans les features.
    """
    path = DATA / f"BTCUSDT_{tf}_featured.parquet"
    frame = pd.read_parquet(path, columns=cols)
    frame = frame[frame.index < DATA_CUT]
    delta = pd.Timedelta(hours=1) if tf == "1h" else pd.Timedelta(hours=4)
    frame = frame.set_axis(frame.index + delta)
    out = frame.reindex(index, method="ffill")
    out.columns = [f"{tf}.{c}" for c in out.columns]
    return out


def load_bars(limit_bars: int | None = None) -> tuple[Bars, list[str]]:
    from adan_trading_bot.data.canonical_atr import canonical_atr_1h

    path = DATA / "BTCUSDT_5m_featured.parquet"
    cols = ["open", "high", "low", "close", "volume", *COLS_5M]
    frame = pd.read_parquet(path, columns=cols)
    frame = frame[(frame.index >= RANGES["train"][0]) & (frame.index < DATA_CUT)]
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise RuntimeError("clock 5m non unique ou non ordonnée")
    if limit_bars:
        frame = frame.iloc[:limit_bars]

    o = frame["open"].to_numpy(np.float64)
    h = frame["high"].to_numpy(np.float64)
    l = frame["low"].to_numpy(np.float64)
    c = frame["close"].to_numpy(np.float64)
    v = frame["volume"].to_numpy(np.float64)
    ts = frame.index.to_numpy("datetime64[ns]").astype(np.int64)

    adapter = SimpleNamespace(ts=pd.Series(frame.index), o=o, h=h, l=l, c=c, v=v,
                              n=len(frame))
    atr = canonical_atr_1h(adapter)
    with np.errstate(invalid="ignore", divide="ignore"):
        atr_frac = atr.values / c

    feats = frame[COLS_5M].copy()
    feats.columns = [f"5m.{col}" for col in feats.columns]
    ctx = [_load_context("1h", frame.index, COLS_1H),
           _load_context("4h", frame.index, COLS_4H)]
    feats = pd.concat([feats, *ctx], axis=1)

    logc = np.log(c)
    for name, lag in (("ret_1h", 12), ("ret_4h", 48), ("ret_24h", 288), ("ret_7d", 2016)):
        feats[name] = np.r_[np.full(lag, np.nan), logc[lag:] - logc[:-lag]]
    don_hi = pd.Series(h).rolling(96).max().shift(1).to_numpy()
    don_lo = pd.Series(l).rolling(96).min().shift(1).to_numpy()
    atr_abs = atr_frac * c
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["dist_don_hi_atr"] = (don_hi - c) / atr_abs
        feats["dist_don_lo_atr"] = (c - don_lo) / atr_abs
        feats["atr_ratio_50"] = atr_abs / pd.Series(atr_abs).rolling(50).mean().to_numpy()
    feats = feats.replace([np.inf, -np.inf], np.nan)

    market_cols = [col for col in feats.columns
                   if not any(tok in col for tok in EXCLUDE_M1)]
    return Bars(frame.index, ts, o, h, l, c, v, atr_frac, feats), market_cols


# ── Déclencheurs ────────────────────────────────────────────────────────────
def _spaced(candidates: np.ndarray, spacing: int) -> np.ndarray:
    kept: list[int] = []
    last = -(10 ** 12)
    for i in candidates:
        if i - last >= spacing:
            kept.append(int(i))
            last = int(i)
    return np.asarray(kept, dtype=np.int64)


def cusum_events(bars: Bars, h: float, vol_bars: int, direction: str) -> np.ndarray:
    """CUSUM signé, normalisé par la volatilité réalisée causale."""
    logc = np.log(bars.c)
    r = np.r_[np.nan, np.diff(logc)]
    sigma = pd.Series(r).rolling(vol_bars, min_periods=vol_bars).std().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = r / sigma
    s = 0.0
    hits: list[int] = []
    for i in range(z.size):
        if not np.isfinite(z[i]):
            continue
        if direction == "up":
            s = max(0.0, s + float(z[i]))
        else:
            s = min(0.0, s + float(z[i]))
        if abs(s) >= h:
            hits.append(i)
            s = 0.0
    return _spaced(np.asarray(hits, dtype=np.int64), MIN_SPACING_BARS)


def structure_events(bars: Bars, direction: str, expansion_q: float) -> np.ndarray:
    """Cassure Donchian(96) confirmée par expansion d'ATR (seuil TRAIN gelé)."""
    high = pd.Series(bars.h)
    low = pd.Series(bars.l)
    close = pd.Series(bars.c)
    don_hi = high.rolling(96).max().shift(1).to_numpy()
    don_lo = low.rolling(96).min().shift(1).to_numpy()
    atr_abs = bars.atr_frac * bars.c
    ratio = atr_abs / pd.Series(atr_abs).rolling(50).mean().to_numpy()
    expand = ratio >= expansion_q
    if direction == "up":
        raw = np.flatnonzero((close.to_numpy() > don_hi) & expand)
    else:
        raw = np.flatnonzero((close.to_numpy() < don_lo) & expand)
    return _spaced(raw, MIN_SPACING_BARS)


def grid_events(bars: Bars, timestamps: pd.DatetimeIndex) -> np.ndarray:
    """E0 : horloge historique de référence (timestamps du plan_dataset)."""
    pos = bars.idx.get_indexer(timestamps)
    pos = pos[pos >= 0]
    return np.unique(pos.astype(np.int64))


def _density(n_events: int, index: pd.DatetimeIndex, lo: str, hi: str) -> float:
    days = max((pd.Timestamp(hi) - pd.Timestamp(lo)).total_seconds() / 86400.0, 1e-9)
    return float(n_events / days)


# ── Labellisation (mêmes conventions que labeler_mfe_mae) ───────────────────
def sl_pct_from_atr(atr_frac: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.clip(SL_ATR_MULT * atr_frac, SL_FLOOR, SL_CAP)


def label_events(bars: Bars, positions: np.ndarray, tp_r: float,
                 fees_rt: float) -> pd.DataFrame:
    """Barrières symétriques en R, entrée à l'open(t+1), SL-first si ambigu.

    Sémantique identique à compute_plan_outcomes : TP au target, SL au pire
    de (stop, open) en cas de gap, timeout au close de la barre horizon,
    NET_RETURN en R net de fees_rt / sl_pct.
    """
    n = len(bars)
    ok = positions[(positions + 1 + HORIZON) <= n]
    if ok.size == 0:
        return pd.DataFrame(columns=["pos", "sl_pct", "tp_r", "Y_TP_FIRST",
                                     "Y_SL_FIRST", "TIMEOUT", "NET_RETURN",
                                     "label_start", "label_end"])
    sl = sl_pct_from_atr(bars.atr_frac[ok])
    entry = bars.o[ok + 1]
    risk = entry * sl
    stop = entry - risk
    target = entry + risk * tp_r

    hi_win = np.lib.stride_tricks.sliding_window_view(bars.h, HORIZON)[ok + 1]
    lo_win = np.lib.stride_tricks.sliding_window_view(bars.l, HORIZON)[ok + 1]
    hit_tp = hi_win >= target[:, None]
    hit_sl = lo_win <= stop[:, None]

    any_tp = hit_tp.any(axis=1)
    any_sl = hit_sl.any(axis=1)
    t_tp = np.where(any_tp, hit_tp.argmax(axis=1) + 1, 0)
    t_sl = np.where(any_sl, hit_sl.argmax(axis=1) + 1, 0)
    tp_first = (t_tp > 0) & ((t_sl == 0) | (t_tp < t_sl))
    sl_first = (t_sl > 0) & ((t_tp == 0) | (t_sl <= t_tp))
    timeout = ~(tp_first | sl_first)

    exit_price = np.empty_like(entry)
    exit_price[timeout] = bars.c[ok[timeout] + HORIZON]
    exit_price[tp_first] = target[tp_first]
    rows_sl = np.flatnonzero(sl_first)
    exit_open = bars.o[ok[rows_sl] + t_sl[rows_sl]]
    exit_price[rows_sl] = np.minimum(stop[rows_sl], exit_open)

    gross = (exit_price - entry) / risk
    net = gross - fees_rt / sl

    return pd.DataFrame({
        "pos": ok,
        "sl_pct": sl,
        "tp_r": float(tp_r),
        "Y_TP_FIRST": tp_first.astype(np.int8),
        "Y_SL_FIRST": sl_first.astype(np.int8),
        "TIMEOUT": timeout.astype(np.int8),
        "NET_RETURN": net,
        "label_start": ok + 1,
        "label_end": ok + 1 + HORIZON,
    })


def uniqueness(positions: np.ndarray, n_bars: int) -> dict:
    """Concurrence κ, unicité u_i, N_eff (López de Prado, AFML ch. 4)."""
    starts = positions + 1
    ends = np.minimum(starts + HORIZON, n_bars)
    diff = np.zeros(n_bars + 2, dtype=np.int64)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    conc = np.cumsum(diff)[:n_bars]
    inv = np.zeros(n_bars, dtype=np.float64)
    covered = conc > 0
    inv[covered] = 1.0 / conc[covered]
    cs = np.r_[0.0, np.cumsum(inv)]
    u = (cs[ends] - cs[starts]) / np.maximum(ends - starts, 1)
    kappa = (np.r_[0, np.cumsum(conc)][ends] - np.r_[0, np.cumsum(conc)][starts]) \
        / np.maximum(ends - starts, 1)
    return {
        "n_events": int(positions.size),
        "kappa_mean": float(kappa.mean()) if kappa.size else 0.0,
        "kappa_max": int(conc.max()) if conc.size else 0,
        "mean_uniqueness": float(u.mean()) if u.size else 0.0,
        "n_eff": float(u.sum()),
        "u": u,
    }


# ── Modèles ─────────────────────────────────────────────────────────────────
def _fit_logit(Xtr, ytr, wtr, Xte, C=0.5):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    if np.unique(ytr).size < 2:
        return np.full(Xte.shape[0], float(ytr.mean()))
    model = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
    model.fit(Xtr, ytr, sample_weight=wtr)
    return model.predict_proba(Xte)[:, 1]


def _fit_gbdt(Xtr, ytr, wtr, Xte):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if np.unique(ytr).size < 2:
        return np.full(Xte.shape[0], float(ytr.mean()))
    model = HistGradientBoostingClassifier(
        max_depth=3, max_iter=200, learning_rate=0.05,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)
    model.fit(Xtr, ytr, sample_weight=wtr)
    return model.predict_proba(Xte)[:, 1]


def _metrics(y, p) -> dict:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "auc": float("nan"),
                "log_loss": float("nan"), "brier": float("nan")}
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))),
            "brier": float(brier_score_loss(y, p))}


def walk_forward(train: pd.DataFrame, val: pd.DataFrame, feats: list[str],
                 kind: str) -> tuple[np.ndarray, np.ndarray]:
    """OOF purgé/embargo sur TRAIN, puis fit TRAIN complet → VAL."""
    y = train["Y_TP_FIRST"].to_numpy(np.int64)
    w = train["u"].to_numpy(np.float64)
    oof = np.full(len(train), np.nan)
    starts = train["label_start"].to_numpy()
    ends = train["label_end"].to_numpy()
    bounds = np.linspace(0, len(train), N_FOLDS + 1).astype(int)
    fit = _fit_logit if kind == "logit" else _fit_gbdt
    for k in range(1, N_FOLDS):
        fold_start = starts[bounds[k]]
        fold_stop = starts[bounds[k + 1]] if k + 1 < bounds.size else None
        tr = np.flatnonzero(ends < fold_start - EMBARGO_BARS)
        te_mask = starts >= fold_start
        if fold_stop is not None:
            te_mask &= starts < fold_stop
        te = np.flatnonzero(te_mask)
        if tr.size < 200 or te.size == 0 or np.unique(y[tr]).size < 2:
            continue
        oof[te] = fit(train[feats].to_numpy()[tr], y[tr], w[tr],
                      train[feats].to_numpy()[te])
    pv = fit(train[feats].to_numpy(), y, w, val[feats].to_numpy())
    return oof, pv


def _boot_delta(y, pa, pb, blocks, n_boot=BOOTSTRAP, seed=SEED) -> dict:
    point = float(roc_auc_score(y, pb) - roc_auc_score(y, pa))
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    index = {g: np.flatnonzero(blocks == g) for g in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([index[g] for g in pick])
        if np.unique(y[idx]).size < 2:
            continue
        deltas.append(roc_auc_score(y[idx], pb[idx]) - roc_auc_score(y[idx], pa[idx]))
    arr = np.asarray(deltas)
    lo, hi = np.percentile(arr, [2.5, 97.5]) if arr.size else (np.nan, np.nan)
    return {"delta_auc": point,
            "ci95": [float(lo), float(hi)],
            "p_delta_le_0": float(np.mean(arr <= 0)) if arr.size else None,
            "n_boot": int(arr.size)}


def _boot_mean(values: np.ndarray, blocks: np.ndarray, n_boot=BOOTSTRAP,
               seed=SEED) -> dict:
    if values.size == 0:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    rng = np.random.default_rng(seed)
    uniq = np.unique(blocks)
    index = {g: np.flatnonzero(blocks == g) for g in uniq}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([index[g] for g in pick])
        if idx.size:
            means.append(float(values[idx].mean()))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)],
            "n_boot": n_boot, "n": int(values.size)}


def bh(pvals: list[float], fdr: float = BH_FDR) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out.tolist()
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = order.size
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adjusted[rank - 1] = running
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


# ── Pipeline ────────────────────────────────────────────────────────────────
def _split_events(events: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    mask = (events["ts"] >= pd.Timestamp(lo, tz="UTC").tz_localize(None)) & \
           (events["ts"] < pd.Timestamp(hi, tz="UTC").tz_localize(None))
    return events.loc[mask].reset_index(drop=True)


def build_configs(bars: Bars, market_cols: list[str]) -> list[dict]:
    """Famille DÉCLARÉE avant tout résultat (N_hyp explicite)."""
    configs = []
    for tp_r in TP_R_GRID:
        configs.append({"trigger": "E0_grid", "tp_r": tp_r, "params": {}})
        for direction in ("down", "up"):
            for h in (1.0, 1.5, 2.0, 2.5):
                for vol_bars in (48, 288):
                    configs.append({
                        "trigger": f"E1_{direction}", "tp_r": tp_r,
                        "params": {"h": h, "vol_bars": vol_bars}})
        for direction in ("down", "up"):
            configs.append({"trigger": f"E2_{direction}", "tp_r": tp_r,
                            "params": {"donchian": 96, "expansion_q": 0.75}})
    for c in configs:
        c["name"] = (f"{c['trigger']}|tp{c['tp_r']:.1f}|"
                     + "|".join(f"{k}={v}" for k, v in c["params"].items()))
    return configs


def generate_events(bars: Bars, config: dict, e0_ts: pd.DatetimeIndex,
                    expansion_q: float) -> np.ndarray:
    trig = config["trigger"]
    p = config["params"]
    if trig == "E0_grid":
        return grid_events(bars, e0_ts)
    if trig.startswith("E1_"):
        return cusum_events(bars, p["h"], p["vol_bars"], trig.split("_")[1])
    if trig.startswith("E2_"):
        return structure_events(bars, trig.split("_")[1], expansion_q)
    raise ValueError(trig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-bars", type=int, default=0)
    ap.add_argument("--skip-gbdt", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    bars, market_cols = load_bars(args.limit_bars or None)
    print(f"BARRES {len(bars)} {bars.idx[0]} → {bars.idx[-1]} | "
          f"features marché={len(market_cols)}", flush=True)

    train_lo, train_hi = RANGES["train"]
    train_mask = (bars.idx >= train_lo) & (bars.idx < train_hi)
    atr_abs = bars.atr_frac * bars.c
    ratio = atr_abs / pd.Series(atr_abs).rolling(50).mean().to_numpy()
    expansion_q = float(np.nanpercentile(ratio[train_mask], 75))
    print(f"EXPANSION_Q75_TRAIN {expansion_q:.4f}", flush=True)

    plans_train = pd.read_parquet(
        PLAN_DATA / "train_v3_mae_trade_h576_tp15_20" / "plans.parquet",
        columns=["decision_timestamp"])
    plans_val = pd.read_parquet(
        PLAN_DATA / "val_v3_mae_trade_h576_tp15_20" / "plans.parquet",
        columns=["decision_timestamp"])
    e0_ts = pd.DatetimeIndex(sorted(set(plans_train["decision_timestamp"])
                                    | set(plans_val["decision_timestamp"])))

    configs = build_configs(bars, market_cols)
    print(f"CONFIGS_DECLAREES {len(configs)}", flush=True)

    results, events_out = [], []
    for cfg in configs:
        pos = generate_events(bars, cfg, e0_ts, expansion_q)
        labelled = label_events(bars, pos, cfg["tp_r"], FEES_RT_MAIN)
        if labelled.empty:
            continue
        labelled["ts"] = bars.idx[labelled["pos"].to_numpy()]
        labelled["year"] = labelled["ts"].dt.year
        tr = labelled[(labelled["ts"] >= train_lo) & (labelled["ts"] < train_hi)]
        density = _density(len(tr), bars.idx, train_lo, train_hi)
        cfg["density_train"] = density
        cfg["n_train_raw"] = int(len(tr))
        cfg["admissible"] = bool(DENSITY_MIN <= density <= DENSITY_MAX)
        if not cfg["admissible"]:
            results.append({"config": cfg["name"], "admissible": False,
                            "density_train": density, "n_train": int(len(tr))})
            print(f"REJET {cfg['name']} densité={density:.2f}/j", flush=True)
            continue

        uni = uniqueness(labelled["pos"].to_numpy(), len(bars))
        labelled["u"] = uni["u"]
        labelled["event_id"] = [f"{cfg['name']}#{int(p)}" for p in labelled["pos"]]
        events_out.append(labelled.assign(config=cfg["name"]))
        # N_eff / unicité rapportés sur TRAIN seul (l'unité d'inférence reste
        # l'event_id ; les fenêtres qui se chevauchent ne comptent pas double).
        uni_tr = uniqueness(tr["pos"].to_numpy(), len(bars))

        row = {"config": cfg["name"], "admissible": True, "trigger": cfg["trigger"],
               "tp_r": cfg["tp_r"], "params": cfg["params"],
               "density_train": density,
               "n_train": int(len(tr)),
               "kappa_mean": uni_tr["kappa_mean"], "kappa_max": uni_tr["kappa_max"],
               "mean_uniqueness": uni_tr["mean_uniqueness"],
               "n_eff": uni_tr["n_eff"],
               "tp_first_rate_train": float(tr["Y_TP_FIRST"].mean()),
               "ev_train_gross": float(
                   (tr["NET_RETURN"] + FEES_RT_MAIN / tr["sl_pct"]).mean()),
               "ev_train_net_005": float(tr["NET_RETURN"].mean()),
               "sl_pct_median": float(tr["sl_pct"].median()),
               "models": {}}

        sets = {"M0": ["sl_pct"], "M1": market_cols, "M2": ["sl_pct", *market_cols]}
        train = tr.reset_index(drop=True)
        val = labelled[(labelled["ts"] >= RANGES["val2022"][0])
                       & (labelled["ts"] < RANGES["val2023"][1])].reset_index(drop=True)
        y_val = val["Y_TP_FIRST"].to_numpy(np.int64)
        blocks_val = (val["ts"].to_numpy("datetime64[ns]").astype(np.int64)
                      // 86_400_000_000_000)
        blocks_train = (train["ts"].to_numpy("datetime64[ns]").astype(np.int64)
                        // 86_400_000_000_000)

        preds = {}
        for mname, feats in sets.items():
            kinds = ["logit"] if args.skip_gbdt else ["logit", "gbdt"]
            for kind in kinds:
                oof, pv = walk_forward(train, val, feats, kind)
                preds[(mname, kind)] = (oof, pv)
                tr_m = _metrics(train["Y_TP_FIRST"].to_numpy(np.int64), oof) \
                    if np.isfinite(oof).sum() > 100 else {}
                row["models"][f"{mname}_{kind}"] = {
                    "train_oof": tr_m,
                    "val_all": _metrics(y_val, pv),
                    "val_2022": _metrics(y_val[val["year"].to_numpy() == 2022],
                                         pv[val["year"].to_numpy() == 2022]),
                    "val_2023": _metrics(y_val[val["year"].to_numpy() == 2023],
                                         pv[val["year"].to_numpy() == 2023]),
                }
                if mname == "M2" and kind == "logit":
                    oof2, pv2 = oof, pv
                if mname == "M0" and kind == "logit":
                    oof0, pv0 = oof, pv

        delta = _boot_delta(y_val, pv0, pv2, blocks_val)
        row["delta_auc_M2_M0_val"] = delta
        oof_ok = np.isfinite(preds[("M0", "logit")][0]) & np.isfinite(preds[("M2", "logit")][0])
        if oof_ok.sum() > 100:
            row["delta_auc_M2_M0_train"] = _boot_delta(
                train["Y_TP_FIRST"].to_numpy(np.int64)[oof_ok],
                preds[("M0", "logit")][0][oof_ok],
                preds[("M2", "logit")][0][oof_ok],
                blocks_train[oof_ok])
        else:
            row["delta_auc_M2_M0_train"] = {"delta_auc": float("nan"),
                                            "ci95": [float("nan")] * 2,
                                            "p_delta_le_0": None, "n_boot": 0}

        # ── Économie : p_TP, p_SL calibrés, EV nette, abstention ────────────
        y_sl = train["Y_SL_FIRST"].to_numpy(np.int64)
        oof_sl = np.full(len(train), np.nan)
        bounds = np.linspace(0, len(train), N_FOLDS + 1).astype(int)
        for k in range(1, N_FOLDS):
            fold_start = train["label_start"].to_numpy()[bounds[k]]
            trn = np.flatnonzero(train["label_end"].to_numpy() < fold_start - EMBARGO_BARS)
            ten = np.flatnonzero(train["label_start"].to_numpy() >= fold_start)
            if trn.size < 200 or ten.size == 0 or np.unique(y_sl[trn]).size < 2:
                continue
            oof_sl[ten] = _fit_logit(train[sets["M2"]].to_numpy()[trn], y_sl[trn],
                                     train["u"].to_numpy()[trn],
                                     train[sets["M2"]].to_numpy()[ten])
        p_sl_raw = _fit_logit(train[sets["M2"]].to_numpy(), y_sl,
                              train["u"].to_numpy(), val[sets["M2"]].to_numpy())

        iso_tp = IsotonicRegression(out_of_bounds="clip")
        ok_oof = np.isfinite(oof2)
        if ok_oof.sum() > 100:
            iso_tp.fit(oof2[ok_oof], train["Y_TP_FIRST"].to_numpy()[ok_oof])
            p_tp = iso_tp.predict(pv2)
        else:
            p_tp = pv2
        iso_sl = IsotonicRegression(out_of_bounds="clip")
        ok_sl = np.isfinite(oof_sl)
        if ok_sl.sum() > 100:
            iso_sl.fit(oof_sl[ok_sl], y_sl[ok_sl])
            p_sl = iso_sl.predict(p_sl_raw)
        else:
            p_sl = p_sl_raw
        p_sl = np.clip(p_sl, 1e-6, 1 - 1e-6)
        p_tp = np.clip(p_tp, 1e-6, 1 - 1e-6)
        p_to = np.clip(1.0 - p_tp - p_sl, 1e-6, 1.0)
        timeout_train = train[train["TIMEOUT"] == 1]
        e_to = (float((timeout_train["NET_RETURN"]
                       + FEES_RT_MAIN / timeout_train["sl_pct"]).mean())
                if len(timeout_train) else 0.0)

        ev_pred = (p_tp * cfg["tp_r"] - p_sl
                   + p_to * e_to - FEES_RT_MAIN / val["sl_pct"].to_numpy())
        sel = ev_pred > 0.0
        ev_005 = val.loc[sel, "NET_RETURN"].to_numpy()
        ev_002 = ev_005 + (FEES_RT_MAIN - FEES_RT_REF) / val.loc[sel, "sl_pct"].to_numpy()
        blocks_sel = blocks_val[sel]
        row["economics"] = {
            "e_to_train": e_to,
            "coverage_val": float(sel.mean()),
            "n_selected_val": int(sel.sum()),
            "ev_selected_val_005": _boot_mean(ev_005, blocks_sel),
            "ev_selected_val_002": _boot_mean(ev_002, blocks_sel),
            "ev_all_val_005": float(val["NET_RETURN"].mean()),
            "by_year": {
                str(year): {
                    "n_selected": int(((val["year"] == year) & sel).sum()),
                    "ev_005": float(val.loc[(val["year"] == year) & sel, "NET_RETURN"].mean())
                    if ((val["year"] == year) & sel).any() else float("nan"),
                    "ev_002": float(
                        (val.loc[(val["year"] == year) & sel, "NET_RETURN"]
                         + (FEES_RT_MAIN - FEES_RT_REF) / val.loc[(val["year"] == year) & sel, "sl_pct"]).mean())
                    if ((val["year"] == year) & sel).any() else float("nan"),
                } for year in (2022, 2023)
            },
        }
        results.append(row)
        print(f"OK {cfg['name']} n={len(tr)} dens={density:.2f} "
              f"dAUC={delta['delta_auc']:+.4f} "
              f"[{delta['ci95'][0]:+.4f};{delta['ci95'][1]:+.4f}] "
              f"EV={row['economics']['ev_selected_val_005']['mean']:+.4f} "
              f"nsel={int(sel.sum())}", flush=True)

    # ── BH sur la famille déclarée ──────────────────────────────────────────
    family = [r for r in results if r.get("admissible")]
    pvals = [(r["delta_auc_M2_M0_val"] or {}).get("p_delta_le_0") for r in family]
    adjusted = bh([p if p is not None else np.nan for p in pvals])
    for r, q in zip(family, adjusted):
        r["bh_q"] = q
        r["bh_pass"] = bool(q is not None and np.isfinite(q) and q < BH_FDR)

    for r in family:
        d = r["delta_auc_M2_M0_val"]
        e = r["economics"]
        by = e["by_year"]
        r["success"] = {
            "auc_residual": bool(d["delta_auc"] > 0 and d["ci95"][0] > 0),
            "bh_pass": r["bh_pass"],
            "ev_positive_005": bool(e["ev_selected_val_005"]["mean"] > 0),
            "n_trades": bool(e["n_selected_val"] >= 100),
            "same_sign_years": bool(
                np.isfinite(by["2022"]["ev_005"]) and np.isfinite(by["2023"]["ev_005"])
                and by["2022"]["ev_005"] > 0 and by["2023"]["ev_005"] > 0),
        }
        r["success"]["all"] = all(r["success"].values())

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "horizon": HORIZON, "sl_atr_mult": SL_ATR_MULT,
            "sl_floor": SL_FLOOR, "sl_cap": SL_CAP,
            "tp_r_grid": list(TP_R_GRID), "fees_rt_main": FEES_RT_MAIN,
            "fees_rt_ref": FEES_RT_REF, "min_spacing_bars": MIN_SPACING_BARS,
            "density_range": [DENSITY_MIN, DENSITY_MAX],
            "n_folds": N_FOLDS, "embargo_bars": EMBARGO_BARS,
            "bootstrap": BOOTSTRAP, "seed": SEED, "bh_fdr": BH_FDR,
            "n_hypotheses_declared": len(configs),
            "n_hypotheses_tested": len(family),
            "test_sealed": True, "data_cut": DATA_CUT,
        },
        "expansion_q75_train": expansion_q,
        "market_features": market_cols,
        "results": results,
        "verdict": {
            "n_success": sum(1 for r in family if r["success"]["all"]),
            "any_success": any(r["success"]["all"] for r in family),
        },
    }
    _atomic_json(OUT / "event_trigger_audit.json", summary)
    _atomic_json(OUT / "manifest.json", {
        "generated_utc": summary["generated_utc"],
        "inputs": {
            str(p.relative_to(REPO)): _sha256(p) for p in [
                DATA / "BTCUSDT_5m_featured.parquet",
                DATA / "BTCUSDT_1h_featured.parquet",
                DATA / "BTCUSDT_4h_featured.parquet",
                PLAN_DATA / "train_v3_mae_trade_h576_tp15_20" / "plans.parquet",
                PLAN_DATA / "val_v3_mae_trade_h576_tp15_20" / "plans.parquet",
            ] if p.exists()
        },
    })
    if events_out:
        pd.concat(events_out, ignore_index=True).to_parquet(
            OUT / "events.parquet", index=False)

    lines = ["# Audit Event Trigger / baseline 1-D / méta-modèle", "",
             f"Généré : {summary['generated_utc']}", "",
             f"Hypothèses déclarées : {len(configs)} ; testées : {len(family)} ; "
             f"succès complets : {summary['verdict']['n_success']}", "",
             "| config | densité/j | n TRAIN | κ | u | N_eff | ΔAUC VAL | IC95 | q(BH) | EV 0,5% | n sel |",
             "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in family:
        d = r["delta_auc_M2_M0_val"]
        e = r["economics"]
        lines.append(
            f"| {r['config']} | {r['density_train']:.2f} | {r['n_train']} | "
            f"{r['kappa_mean']:.1f} | {r['mean_uniqueness']:.3f} | {r['n_eff']:.0f} | "
            f"{d['delta_auc']:+.4f} | [{d['ci95'][0]:+.4f};{d['ci95'][1]:+.4f}] | "
            f"{r['bh_q']:.3f} | {e['ev_selected_val_005']['mean']:+.4f} | "
            f"{e['n_selected_val']} |")
    lines += ["", "## Lecture", "",
              "Un ΔAUC positif sans EV nette positive ne franchit pas les frais.",
              "Un succès exige les quatre conditions simultanément (voir JSON).", ""]
    (OUT / "event_trigger_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"DONE {OUT / 'event_trigger_audit.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
