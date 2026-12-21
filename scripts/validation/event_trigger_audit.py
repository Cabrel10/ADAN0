#!/usr/bin/env python
"""ADAN — Brique A/B : niveau d'entrée, TP fixe +1,5 %, vue trader.

Problème posé (mandat du 23 nov) : ADAN choisit OÙ poser une ligne d'entrée,
puis laisse le marché jusqu'à 48 h pour clôturer au moins 1,5 % au-dessus.

    TP_PRICE = ENTRY_PRICE × 1,015        (fixe, en prix)
    SL       = clip(1,5 × ATR_1h, 1,667 %, 3,0 %)   (variable distincte)
    HORIZON  = 576 barres 5m

Le SL ne définit plus le TP : `tp_r = 1,5 % / sl_pct` varie donc de 0,5 à 0,9.
Ce n'est ni 1R ni 1,5R, et ce n'est pas un problème de prédiction
directionnelle : c'est la probabilité qu'une ligne placée à un endroit donné
produise +1,5 % avant le stop.

Sorties :
  - JSON/MD techniques (identification M0/M1/M2, ΔAUC, BH) ;
  - vue « Trader » : tableau Naïf vs Sélectionné (%, $), échantillon aléatoire
    de même taille, et 2 PNG (courbe + MAE/MFE ; bougies de trades réels).

Aucune fuite : signal à close(t), entrée à open(t+1), features des timeframes
supérieurs uniquement sur barres clôturées. TEST scellé (< 2024-01-01).
Aucun PPO, aucun Kelly, aucun changement de sizing.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = REPO / "data" / "processed" / "BTCUSDT_binance"
PLAN_DATA = REPO / "data" / "plan_dataset"
OUT = REPO / "reports" / "adan_event_research"

# ── Contrat gelé ────────────────────────────────────────────────────────────
TP_PCT = 0.015                # objectif FIXE en prix
HORIZON = 576                 # 48 h
FEES_RT_MAIN = 0.005          # contrat ADAN
FEES_RT_REF = 0.002           # référence maker
FEES_R_MAX = 0.30
SL_FLOOR = FEES_RT_MAIN / FEES_R_MAX      # 1,6667 %
SL_CAP = 0.03
SL_ATR_MULT = 1.5
MIN_SPACING_BARS = 48
DENSITY_MIN, DENSITY_MAX = 0.5, 15.0
EMBARGO_BARS = HORIZON
N_FOLDS = 5
BOOTSTRAP = 400
RANDOM_REPS = 200
SEED = 1729
BH_FDR = 0.05
DATA_CUT = "2024-01-01"
CAPITAL = 100.0               # base trader, notionnel fixe

RANGES = {
    "train": ("2017-08-20", "2022-01-01"),
    "val2022": ("2022-01-01", "2023-01-01"),
    "val2023": ("2023-01-01", "2024-01-01"),
}

COLS_5M = ["ema_20_ratio", "macdh_12_26_9", "rsi_14", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
COLS_1H = ["ema_50_ratio", "macdh_21_42_9", "rsi_21", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
COLS_4H = ["ema_100_ratio", "macdh_26_52_18", "rsi_28", "adx_14", "di_delta",
           "bb_percent_b_20_2", "obv_slope", "volume_ratio_20",
           "volatility_ratio_14_50", "vwap_ratio", "log_return"]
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
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=_jsonify),
                   encoding="utf-8")
    tmp.replace(path)


def _jsonify(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(type(obj))


# ── Données ─────────────────────────────────────────────────────────────────
def _load_context(tf: str, index: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    """Features du timeframe supérieur, uniquement barres CLÔTURÉES."""
    frame = pd.read_parquet(DATA / f"BTCUSDT_{tf}_featured.parquet", columns=cols)
    frame = frame[frame.index < DATA_CUT]
    delta = pd.Timedelta(hours=1) if tf == "1h" else pd.Timedelta(hours=4)
    frame = frame.set_axis(frame.index + delta)
    out = frame.reindex(index, method="ffill")
    out.columns = [f"{tf}.{c}" for c in out.columns]
    return out


def load_bars(limit_bars: int | None = None) -> tuple[Bars, list[str]]:
    from adan_trading_bot.data.canonical_atr import canonical_atr_1h

    cols = ["open", "high", "low", "close", "volume", *COLS_5M]
    frame = pd.read_parquet(DATA / "BTCUSDT_5m_featured.parquet", columns=cols)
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
    feats = pd.concat([feats,
                       _load_context("1h", frame.index, COLS_1H),
                       _load_context("4h", frame.index, COLS_4H)], axis=1)

    logc = np.log(c)
    for name, lag in (("ret_1h", 12), ("ret_4h", 48), ("ret_24h", 288),
                      ("ret_7d", 2016)):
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
    kept, last = [], -(10 ** 12)
    for i in candidates:
        if i - last >= spacing:
            kept.append(int(i))
            last = int(i)
    return np.asarray(kept, dtype=np.int64)


def cusum_events(bars: Bars, h: float, vol_bars: int, direction: str) -> np.ndarray:
    logc = np.log(bars.c)
    r = np.r_[np.nan, np.diff(logc)]
    sigma = pd.Series(r).rolling(vol_bars, min_periods=vol_bars).std().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = r / sigma
    s, hits = 0.0, []
    for i in range(z.size):
        if not np.isfinite(z[i]):
            continue
        s = max(0.0, s + float(z[i])) if direction == "up" else min(0.0, s + float(z[i]))
        if abs(s) >= h:
            hits.append(i)
            s = 0.0
    return _spaced(np.asarray(hits, dtype=np.int64), MIN_SPACING_BARS)


def structure_events(bars: Bars, direction: str, expansion_q: float) -> np.ndarray:
    high, low, close = pd.Series(bars.h), pd.Series(bars.l), pd.Series(bars.c)
    don_hi = high.rolling(96).max().shift(1).to_numpy()
    don_lo = low.rolling(96).min().shift(1).to_numpy()
    atr_abs = bars.atr_frac * bars.c
    ratio = atr_abs / pd.Series(atr_abs).rolling(50).mean().to_numpy()
    expand = ratio >= expansion_q
    raw = (np.flatnonzero((close.to_numpy() > don_hi) & expand)
           if direction == "up"
           else np.flatnonzero((close.to_numpy() < don_lo) & expand))
    return _spaced(raw, MIN_SPACING_BARS)


def grid_events(bars: Bars, timestamps: pd.DatetimeIndex) -> np.ndarray:
    pos = bars.idx.get_indexer(timestamps)
    return np.unique(pos[pos >= 0].astype(np.int64))


# ── Labellisation TP fixe ───────────────────────────────────────────────────
def sl_pct_from_atr(atr_frac: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.clip(SL_ATR_MULT * atr_frac, SL_FLOOR, SL_CAP)


def _excursions(hi, lo, entry, k_end):
    """MAE/MFE censurés à la sortie effective (barre de sortie incluse)."""
    cum_min = np.minimum.accumulate(lo, axis=1)
    cum_max = np.maximum.accumulate(hi, axis=1)
    idx = np.clip(k_end, 0, hi.shape[1] - 1)[:, None]
    mae = (entry - np.take_along_axis(cum_min, idx, axis=1)[:, 0]) / entry
    mfe = (np.take_along_axis(cum_max, idx, axis=1)[:, 0] - entry) / entry
    return np.maximum(mae, 0.0), np.maximum(mfe, 0.0)


def label_fixed_tp(bars: Bars, positions: np.ndarray, fees_rt: float,
                   horizon: int | None = None) -> pd.DataFrame:
    """TP = entrée × 1,015 ; SL = clip(1,5 × ATR_1h) ; entrée à open(t+1).

    Sépare explicitement :
      - `t_contact` : première barre dont le HIGH atteint le TP (exécutable
        par un ordre limite de vente) ;
      - `t_close`   : première barre qui CLÔTURE au-dessus du TP (confirmation).
    L'issue exécutable est TP-first si le contact précède le SL ; ambiguïté
    intrabougie → SL-first (convention prudente déjà retenue).
    """
    horizon = HORIZON if horizon is None else horizon
    n = len(bars)
    ok = positions[(positions + 1 + horizon) <= n]
    if ok.size == 0:
        return pd.DataFrame()
    sl = sl_pct_from_atr(bars.atr_frac[ok])
    entry = bars.o[ok + 1]
    target = entry * (1.0 + TP_PCT)
    stop = entry * (1.0 - sl)
    valid = (np.isfinite(sl) & np.isfinite(entry) & np.isfinite(target)
             & np.isfinite(stop) & (entry > 0))
    if not valid.all():
        ok, sl, entry, target, stop = (ok[valid], sl[valid], entry[valid],
                                       target[valid], stop[valid])
    if ok.size == 0:
        return pd.DataFrame()

    hi = np.lib.stride_tricks.sliding_window_view(bars.h, horizon)[ok + 1]
    lo = np.lib.stride_tricks.sliding_window_view(bars.l, horizon)[ok + 1]
    cl = np.lib.stride_tricks.sliding_window_view(bars.c, horizon)[ok + 1]

    hit_tp = hi >= target[:, None]
    hit_cl = cl >= target[:, None]
    hit_sl = lo <= stop[:, None]
    t_contact = np.where(hit_tp.any(1), hit_tp.argmax(1) + 1, 0)
    t_close = np.where(hit_cl.any(1), hit_cl.argmax(1) + 1, 0)
    t_sl = np.where(hit_sl.any(1), hit_sl.argmax(1) + 1, 0)

    tp_first = (t_contact > 0) & ((t_sl == 0) | (t_contact < t_sl))
    sl_first = (t_sl > 0) & ((t_contact == 0) | (t_sl <= t_contact))
    timeout = ~(tp_first | sl_first)
    close_first = (t_close > 0) & ((t_sl == 0) | (t_close < t_sl))
    close_exit_pos = ok + t_close + 1
    close_executable = (close_first & (t_close < horizon)
                        & (close_exit_pos < n))

    exit_price = np.empty_like(entry)
    exit_price[timeout] = bars.c[ok[timeout] + horizon]
    exit_price[tp_first] = target[tp_first]
    rows_sl = np.flatnonzero(sl_first)
    exit_open = bars.o[ok[rows_sl] + t_sl[rows_sl]]
    exit_price[rows_sl] = np.minimum(stop[rows_sl], exit_open)

    gross = exit_price / entry - 1.0
    net = gross - fees_rt
    k_end = np.where(tp_first, t_contact, np.where(sl_first, t_sl, horizon)) - 1
    mae, mfe = _excursions(hi, lo, entry, k_end)
    mfe_high_48h = (hi.max(axis=1) - entry) / entry
    mfe_close_48h = (cl.max(axis=1) - entry) / entry
    mae_48h = (lo.min(axis=1) - entry) / entry
    endpoint_return_48h = cl[:, -1] / entry - 1.0
    close_exit_price = np.full_like(entry, np.nan)
    close_exit_price[close_executable] = bars.o[close_exit_pos[close_executable]]
    close_exit_net = close_exit_price / entry - 1.0 - fees_rt
    exit_pos = np.where(tp_first, ok + 1 + t_contact,
                        np.where(sl_first, ok + 1 + t_sl, ok + 1 + horizon))

    return pd.DataFrame({
        "pos": ok,
        "ts": bars.idx[ok],
        "entry_ts": bars.idx[ok + 1],
        "entry": entry,
        "target": target,
        "stop": stop,
        "sl_pct": sl,
        "tp_r": TP_PCT / sl,
        "Y_TARGET_CLOSE": (t_close > 0).astype(np.int8),
        "Y_TP_FIRST": tp_first.astype(np.int8),
        "Y_SL_FIRST": sl_first.astype(np.int8),
        "TIMEOUT": timeout.astype(np.int8),
        "Y_CLOSE_FIRST": close_first.astype(np.int8),
        "TP_CONTACT": (t_contact > 0).astype(np.int8),
        "TP_CLOSE": (t_close > 0).astype(np.int8),
        "CLOSE_TP_EXECUTABLE": close_executable.astype(np.int8),
        "TIME_TO_TP": t_contact,
        "TIME_TO_TP_CLOSE": t_close,
        "TIME_TO_SL": t_sl,
        "MAE_PCT": mae,
        "MFE_PCT": mfe,
        "MAE_48H": mae_48h,
        "MFE_HIGH_48H": mfe_high_48h,
        "MFE_CLOSE_48H": mfe_close_48h,
        "ENDPOINT_RETURN_48H": endpoint_return_48h,
        "GROSS_PCT": gross,
        "NET_PCT": net,
        "NET_R": gross / sl - fees_rt / sl,
        "EXIT_PRICE": exit_price,
        "EXIT_POS": exit_pos,
        "CLOSE_TP_EXIT_POS": np.where(close_executable, close_exit_pos, -1),
        "CLOSE_TP_EXIT_PRICE": close_exit_price,
        "CLOSE_TP_NET_PCT": close_exit_net,
        "LABEL_START": ok + 1,
        "LABEL_END": ok + 1 + horizon,
    })


def uniqueness(positions: np.ndarray, n_bars: int) -> dict:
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
    csum = np.r_[0, np.cumsum(conc)]
    kappa = (csum[ends] - csum[starts]) / np.maximum(ends - starts, 1)
    return {"n_events": int(positions.size),
            "kappa_mean": float(kappa.mean()) if kappa.size else 0.0,
            "kappa_max": int(conc.max()) if conc.size else 0,
            "mean_uniqueness": float(u.mean()) if u.size else 0.0,
            "n_eff": float(u.sum()),
            "u": u}


# ── Statistiques trader ─────────────────────────────────────────────────────
def executable_sequence(df: pd.DataFrame) -> pd.DataFrame:
    """Une seule position à la fois : saute toute entrée avant la sortie."""
    if df.empty:
        return df
    d = df.sort_values("pos").reset_index(drop=True)
    keep, last_exit = [], -1
    for i in range(len(d)):
        if int(d.at[i, "pos"]) + 1 <= last_exit:
            continue
        keep.append(i)
        last_exit = int(d.at[i, "EXIT_POS"])
    return d.iloc[keep]


def trade_stats(df: pd.DataFrame, days: float) -> dict:
    if df.empty:
        return {"n": 0}
    n = len(df)
    timeout = df["TIMEOUT"] == 1
    to_above = int(((df["EXIT_PRICE"] > df["entry"]) & timeout).sum())
    return {
        "n": int(n),
        "trades_per_day": float(n / max(days, 1e-9)),
        "tp_first_rate": float(df["Y_TP_FIRST"].mean()),
        "tp_contact_rate": float(df["TP_CONTACT"].mean()),
        "tp_close_rate": float(df["TP_CLOSE"].mean()),
        "target_close_rate": float(df["Y_TARGET_CLOSE"].mean()),
        "close_first_rate": float(df["Y_CLOSE_FIRST"].mean()),
        "close_tp_executable_rate": float(df["CLOSE_TP_EXECUTABLE"].mean()),
        "sl_rate": float(df["Y_SL_FIRST"].mean()),
        "timeout_rate": float(df["TIMEOUT"].mean()),
        "timeout_above_entry_rate": float(to_above / max(int(timeout.sum()), 1)),
        "time_to_tp_h_median": float(df.loc[df["TIME_TO_TP"] > 0, "TIME_TO_TP"].median() / 12.0)
        if (df["TIME_TO_TP"] > 0).any() else float("nan"),
        "time_to_tp_h_mean": float(df.loc[df["TIME_TO_TP"] > 0, "TIME_TO_TP"].mean() / 12.0)
        if (df["TIME_TO_TP"] > 0).any() else float("nan"),
        "mae_pct_mean": float(df["MAE_PCT"].mean()),
        "mae_pct_median": float(df["MAE_PCT"].median()),
        "mfe_pct_mean": float(df["MFE_PCT"].mean()),
        "mfe_pct_median": float(df["MFE_PCT"].median()),
        "mae_48h_mean": float(df["MAE_48H"].mean()),
        "mfe_close_48h_mean": float(df["MFE_CLOSE_48H"].mean()),
        "mfe_high_48h_mean": float(df["MFE_HIGH_48H"].mean()),
        "endpoint_return_48h_mean": float(df["ENDPOINT_RETURN_48H"].mean()),
        "close_tp_net_pct_mean": float(
            df.loc[df["CLOSE_TP_EXECUTABLE"] == 1, "CLOSE_TP_NET_PCT"].mean())
        if (df["CLOSE_TP_EXECUTABLE"] == 1).any() else float("nan"),
        "net_pct_mean": float(df["NET_PCT"].mean()),
        "net_pct_median": float(df["NET_PCT"].median()),
        "net_pct_mean_ref": float((df["GROSS_PCT"] - FEES_RT_REF).mean()),
        "pnl_per_100_mean_ref": float((df["GROSS_PCT"] - FEES_RT_REF).mean() * CAPITAL),
        "net_r_mean": float(df["NET_R"].mean()),
        "pnl_per_100_mean": float(df["NET_PCT"].mean() * CAPITAL),
        "pnl_total_fixed_notional_usd": float(df["NET_PCT"].sum() * CAPITAL),
        "sl_pct_median": float(df["sl_pct"].median()),
        "tp_r_median": float(df["tp_r"].median()),
    }


def _period_days(lo: str, hi: str) -> float:
    return (pd.Timestamp(hi) - pd.Timestamp(lo)).total_seconds() / 86400.0


def _nonoverlap_pool(candidates: pd.DataFrame) -> pd.DataFrame:
    """Maximum-cardinality one-position schedule from candidate trades."""
    if candidates.empty:
        return candidates.copy()
    ordered = candidates.sort_values(["EXIT_POS", "pos"], kind="stable")
    keep, last_exit = [], -1
    for row_index, row in ordered.iterrows():
        if int(row["pos"]) + 1 > last_exit:
            keep.append(row_index)
            last_exit = int(row["EXIT_POS"])
    return candidates.loc[keep].sort_values("pos").reset_index(drop=True)


def _random_executable_sample(candidates: pd.DataFrame, n_draw: int,
                              rng: np.random.Generator) -> pd.DataFrame:
    pool = _nonoverlap_pool(candidates)
    if n_draw < 0 or len(pool) < n_draw:
        raise ValueError(
            f"cannot sample {n_draw} nonoverlapping trades from {len(pool)}")
    if n_draw == 0:
        return pool.iloc[:0].copy()
    chosen = rng.choice(len(pool), size=n_draw, replace=False)
    return pool.iloc[chosen].sort_values("pos").reset_index(drop=True)


def random_baseline(candidates: pd.DataFrame, n_draw: int, days: float,
                    reps: int = RANDOM_REPS, seed: int = SEED) -> dict:
    """Same-n random subset of E0 trades, constrained to one open position."""
    pool = _nonoverlap_pool(candidates)
    if n_draw <= 0:
        return {}
    if len(pool) < n_draw:
        raise ValueError(
            f"random control has only {len(pool)} executable E0 trades; "
            f"selection requires {n_draw}")
    rng = np.random.default_rng(seed)
    keys = ["tp_first_rate", "tp_contact_rate", "tp_close_rate",
            "target_close_rate", "close_first_rate",
            "close_tp_executable_rate", "sl_rate", "timeout_rate",
            "mae_pct_mean", "mfe_pct_mean", "mae_48h_mean",
            "mfe_close_48h_mean", "endpoint_return_48h_mean",
            "net_pct_mean", "net_pct_median", "pnl_per_100_mean"]
    draws = {k: [] for k in keys}
    for _ in range(reps):
        sample = _random_executable_sample(pool, n_draw, rng)
        st = trade_stats(sample, days)
        for k in keys:
            draws[k].append(st.get(k, np.nan))
    return {"n_executable": n_draw,
            **{k: {"mean": float(np.nanmean(v)),
                "ci95": [float(np.nanpercentile(v, 2.5)),
                         float(np.nanpercentile(v, 97.5))]}
               for k, v in draws.items()}}


# ── Modèles d'identification ────────────────────────────────────────────────
def _fit_logit(Xtr, ytr, wtr, Xte, C=0.5):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    if np.unique(ytr).size < 2:
        return np.full(Xte.shape[0], float(ytr.mean()))
    model = LogisticRegression(C=C, max_iter=3000, solver="lbfgs")
    model.fit((Xtr - mu) / sd, ytr, sample_weight=wtr)
    return model.predict_proba((Xte - mu) / sd)[:, 1]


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


def _calibrate_predictions(oof, y, raw):
    iso = IsotonicRegression(out_of_bounds="clip")
    fit_mask = np.isfinite(oof)
    if fit_mask.sum() <= 100 or len(np.unique(y[fit_mask])) < 2:
        return raw
    iso.fit(oof[fit_mask], y[fit_mask])
    calibrated = np.asarray(raw, dtype=np.float64).copy()
    predict_mask = np.isfinite(calibrated)
    calibrated[predict_mask] = iso.predict(calibrated[predict_mask])
    return calibrated


def walk_forward(train: pd.DataFrame, val: pd.DataFrame, feats: list[str],
                 kind: str, target: str = "Y_TP_FIRST"
                 ) -> tuple[np.ndarray, np.ndarray]:
    y = train[target].to_numpy(np.int64)
    w = train["u"].to_numpy(np.float64)
    oof = np.full(len(train), np.nan)
    starts, ends = train["LABEL_START"].to_numpy(), train["LABEL_END"].to_numpy()
    bounds = np.linspace(0, len(train), N_FOLDS + 1).astype(int)
    fit = _fit_logit if kind == "logit" else _fit_gbdt
    for k in range(1, N_FOLDS):
        fold_start = starts[bounds[k]]
        fold_stop = starts[bounds[k + 1]] if k + 1 < N_FOLDS else None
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
    return {"delta_auc": point, "ci95": [float(lo), float(hi)],
            "p_delta_le_0": float(np.mean(arr <= 0)) if arr.size else None,
            "n_boot": int(arr.size)}


def bh(pvals, fdr: float = BH_FDR) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out.tolist()
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = order.size
    adjusted, running = np.empty(m), 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adjusted[rank - 1] = running
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


# ── Famille déclarée ────────────────────────────────────────────────────────
def build_configs() -> list[dict]:
    configs = [{"trigger": "E0_grid", "params": {}}]
    for direction in ("down", "up"):
        for h in (1.0, 1.5, 2.0, 2.5):
            for vol_bars in (48, 288):
                configs.append({"trigger": f"E1_{direction}",
                                "params": {"h": h, "vol_bars": vol_bars}})
    for direction in ("down", "up"):
        configs.append({"trigger": f"E2_{direction}",
                        "params": {"donchian": 96, "expansion_q": 0.75}})
    for c in configs:
        c["name"] = (c["trigger"] + "|"
                     + "|".join(f"{k}={v}" for k, v in c["params"].items()))
    return configs


def generate_events(bars: Bars, config: dict, e0_ts: pd.DatetimeIndex,
                    expansion_q: float) -> np.ndarray:
    trig, p = config["trigger"], config["params"]
    if trig == "E0_grid":
        return grid_events(bars, e0_ts)
    if trig.startswith("E1_"):
        return cusum_events(bars, p["h"], p["vol_bars"], trig.split("_")[1])
    if trig.startswith("E2_"):
        return structure_events(bars, trig.split("_")[1], expansion_q)
    raise ValueError(trig)


def _subset(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return df[(df["ts"] >= pd.Timestamp(lo)) & (df["ts"] < pd.Timestamp(hi))].copy()


# ── Graphiques ──────────────────────────────────────────────────────────────
def _plot_overview(path: Path, naive: pd.DataFrame, selected: pd.DataFrame,
                   label_sel: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axes[0]
    for df, lab, color in ((naive, "Naïf (E0)", "#7f7f7f"),
                           (selected, f"Sélectionné ({label_sel})", "#1f77b4")):
        ex = executable_sequence(df)
        if ex.empty:
            continue
        equity = CAPITAL + np.cumsum(ex["NET_PCT"].to_numpy() * CAPITAL)
        ax.plot(pd.to_datetime(ex["ts"]), equity, label=f"{lab} — n={len(ex)}",
                color=color, lw=1.6)
    ax.axhline(CAPITAL, color="black", lw=0.8, ls="--")
    ax.set_title("Capital cumulé, notionnel 100 $ (frais 0,5 % RT)")
    ax.set_ylabel("Capital ($)")
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", rotation=30, labelsize=8)

    ax = axes[1]
    for df, lab, color in ((naive, "Naïf (E0)", "#7f7f7f"),
                           (selected, "Sélectionné", "#1f77b4")):
        if df.empty:
            continue
        ax.scatter(df["MAE_PCT"] * 100, df["MFE_PCT"] * 100, s=9, alpha=0.28,
                   color=color, label=f"{lab} (n={len(df)})")
        ax.scatter([df["MAE_PCT"].mean() * 100], [df["MFE_PCT"].mean() * 100],
                   s=140, marker="X", color=color, edgecolor="black")
    ax.axhline(TP_PCT * 100, color="green", lw=0.9, ls="--", label="TP +1,5 %")
    ax.set_xlabel("MAE — creux sous la ligne (%)")
    ax.set_ylabel("MFE — pic au-dessus de la ligne (%)")
    ax.set_title("Creux subi vs pic atteint (croix = moyenne)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _candles(ax, o, h, l, c, start=0, stop=None):
    stop = len(o) if stop is None else stop
    xs = np.arange(start, stop)
    ax.vlines(xs, l[start:stop], h[start:stop], color="#444", lw=0.5)
    up = c[start:stop] >= o[start:stop]
    ax.bar(xs[up], (c - o)[start:stop][up], bottom=o[start:stop][up],
           width=0.8, color="#2ca02c")
    ax.bar(xs[~up], (c - o)[start:stop][~up], bottom=o[start:stop][~up],
           width=0.8, color="#d62728")


def _plot_trade(ax, bars: Bars, row, title: str) -> None:
    p = int(row["pos"])
    end = min(int(row["EXIT_POS"]) + 30, p + HORIZON)
    start = max(p - 15, 0)
    _candles(ax, bars.o, bars.h, bars.l, bars.c, start, end)
    ax.axhline(row["entry"], color="black", lw=1.1, label="entrée")
    ax.axhline(row["target"], color="#2ca02c", lw=1.1, ls="--", label="TP +1,5 %")
    ax.axhline(row["stop"], color="#d62728", lw=1.1, ls="--", label="SL")
    ax.axvspan(p + 1, p + HORIZON, color="#1f77b4", alpha=0.06)
    ax.scatter([int(row["EXIT_POS"])], [row["EXIT_PRICE"]], marker="o",
               s=45, color="#1f77b4", zorder=5, label="sortie")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper left")


def _plot_candles(path: Path, bars: Bars, naive: pd.DataFrame,
                  selected: pd.DataFrame) -> None:
    picks = []
    if len(naive) >= 2:
        picks += [(naive.iloc[i], "Naïf")
                  for i in np.linspace(0, len(naive) - 1, 2).astype(int)]
    for kind, mask in (("Sélection TP", selected["Y_TP_FIRST"] == 1),
                       ("Sélection SL", selected["Y_SL_FIRST"] == 1),
                       ("Sélection timeout", selected["TIMEOUT"] == 1)):
        sub = selected[mask]
        if not sub.empty:
            picks.append((sub.iloc[0], kind))
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 1, figsize=(12, 2.6 * len(picks)),
                             squeeze=False)
    for ax, (row, lab) in zip(axes[:, 0], picks):
        _plot_trade(ax, bars, row,
                    f"{lab} — {pd.Timestamp(row['ts'])} | "
                    f"SL {row['sl_pct']*100:.2f} % | "
                    f"net {row['NET_PCT']*100:+.2f} %")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Pipeline ────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-bars", type=int, default=0)
    ap.add_argument("--skip-gbdt", action="store_true")
    ap.add_argument("--no-random", action="store_true")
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

    e0_ts = pd.DatetimeIndex(sorted(set(
        pd.read_parquet(PLAN_DATA / "train_v3_mae_trade_h576_tp15_20" / "plans.parquet",
                        columns=["decision_timestamp"])["decision_timestamp"])
        | set(pd.read_parquet(PLAN_DATA / "val_v3_mae_trade_h576_tp15_20" / "plans.parquet",
                              columns=["decision_timestamp"])["decision_timestamp"])))

    configs = build_configs()
    print(f"CONFIGS_DECLAREES {len(configs)} (TP fixe +{TP_PCT*100:.1f} %)", flush=True)

    labelled = {}
    meta = {}
    for cfg in configs:
        pos = generate_events(bars, cfg, e0_ts, expansion_q)
        df = label_fixed_tp(bars, pos, FEES_RT_MAIN)
        if df.empty:
            continue
        df = df.join(bars.feats.iloc[df["pos"].to_numpy()].reset_index(drop=True))
        tr = _subset(df, train_lo, train_hi)
        density = len(tr) / _period_days(train_lo, train_hi)
        cfg["density_train"] = density
        cfg["admissible"] = bool(DENSITY_MIN <= density <= DENSITY_MAX)
        print(f"{'OK ' if cfg['admissible'] else 'REJ'} {cfg['name']} "
              f"n_train={len(tr)} dens={density:.2f}/j", flush=True)
        if not cfg["admissible"]:
            meta[cfg["name"]] = {"config": cfg["name"], "admissible": False,
                                 "density_train": density}
            continue
        uni = uniqueness(df["pos"].to_numpy(), len(bars))
        df = df.assign(u=uni["u"], config=cfg["name"],
                       event_id=[f"{cfg['name']}#{int(p)}" for p in df["pos"]])
        labelled[cfg["name"]] = df
        meta[cfg["name"]] = {"config": cfg["name"], "admissible": True,
                             "density_train": density, "n_train": int(len(tr)),
                             "n_val": int(len(df) - len(tr)),
                             "kappa_mean": uniqueness(tr["pos"].to_numpy(), len(bars))["kappa_mean"],
                             "n_eff": uniqueness(tr["pos"].to_numpy(), len(bars))["n_eff"],
                             "sl_pct_median": float(tr["sl_pct"].median()),
                             "tp_r_median": float(tr["tp_r"].median())}

    if not labelled:
        print("AUCUNE CONFIG ADMISSIBLE", flush=True)
        return 1

    # ── Naïf E0 (référence de placement) ───────────────────────────────────
    e0_name = next(c["name"] for c in configs if c["trigger"] == "E0_grid")
    if e0_name not in labelled:
        fallback = next(iter(labelled))
        print(f"WARN E0 non admissible → référence naïve = {fallback}", flush=True)
        naive_all = labelled[fallback]
    else:
        naive_all = labelled[e0_name]
    naive_val = pd.concat([_subset(naive_all, *RANGES["val2022"]),
                           _subset(naive_all, *RANGES["val2023"])],
                          ignore_index=True)
    naive_stats = {
        "val_all": trade_stats(naive_val, _period_days(*RANGES["val2022"]) + _period_days(*RANGES["val2023"])),
        "val_2022": trade_stats(_subset(naive_all, *RANGES["val2022"]), _period_days(*RANGES["val2022"])),
        "val_2023": trade_stats(_subset(naive_all, *RANGES["val2023"]), _period_days(*RANGES["val2023"])),
        "executable_val_all": trade_stats(executable_sequence(naive_val),
                                          _period_days(*RANGES["val2022"]) + _period_days(*RANGES["val2023"])),
        "exec_2022": trade_stats(
            executable_sequence(_subset(naive_all, *RANGES["val2022"])),
            _period_days(*RANGES["val2022"])),
        "exec_2023": trade_stats(
            executable_sequence(_subset(naive_all, *RANGES["val2023"])),
            _period_days(*RANGES["val2023"])),
    }

    # ── Identification M0/M1/M2 + sélection M2, par config ─────────────────
    sets = {"M0": ["sl_pct"], "M1": market_cols, "M2": ["sl_pct", *market_cols]}
    for cfg in configs:
        if not cfg.get("admissible") or cfg["name"] not in labelled:
            continue
        df = labelled[cfg["name"]]
        train = _subset(df, train_lo, train_hi).reset_index(drop=True)
        val = pd.concat([_subset(df, *RANGES["val2022"]),
                         _subset(df, *RANGES["val2023"])]).reset_index(drop=True)
        val["year"] = val["ts"].dt.year
        y_val = val["Y_TP_FIRST"].to_numpy(np.int64)
        blocks_val = val["ts"].to_numpy("datetime64[ns]").astype(np.int64) // 86_400_000_000_000

        preds = {}
        models = {}
        for mname, feats in sets.items():
            for kind in (["logit"] if args.skip_gbdt else ["logit", "gbdt"]):
                oof, pv = walk_forward(train, val, feats, kind)
                preds[(mname, kind)] = (oof, pv)
                models[f"{mname}_{kind}"] = {
                    "val_all": _metrics(y_val, pv),
                    "val_2022": _metrics(y_val[val["year"] == 2022], pv[val["year"] == 2022]),
                    "val_2023": _metrics(y_val[val["year"] == 2023], pv[val["year"] == 2023]),
                }
        delta = _boot_delta(y_val, preds[("M0", "logit")][1],
                            preds[("M2", "logit")][1], blocks_val)
        meta[cfg["name"]].update({"models": models,
                                  "delta_auc_M2_M0_val": delta,
                                  "sl_pct_median": float(train["sl_pct"].median()),
                                  "tp_r_median": float(train["tp_r"].median())})

        # Sélection économique M2 (seuils gelés TRAIN)
        oof2, pv2 = preds[("M2", "logit")]
        oof_sl, p_sl_val = walk_forward(
            train, val, sets["M2"], "logit", target="Y_SL_FIRST")
        y_sl = train["Y_SL_FIRST"].to_numpy(np.int64)

        p_tp = np.clip(_calibrate_predictions(
            oof2, train["Y_TP_FIRST"].to_numpy(), pv2), 1e-6, 1 - 1e-6)
        p_sl = np.clip(_calibrate_predictions(oof_sl, y_sl, p_sl_val), 1e-6, 1 - 1e-6)
        p_to = np.clip(1 - p_tp - p_sl, 1e-6, 1.0)
        sl_mask = train["Y_SL_FIRST"] == 1
        loss_gross = float((-train.loc[sl_mask, "GROSS_PCT"]).mean()) if sl_mask.any() else 0.02
        to_mask = train["TIMEOUT"] == 1
        to_gross = float(train.loc[to_mask, "GROSS_PCT"].mean()) if to_mask.any() else 0.0
        ev_net = p_tp * TP_PCT - p_sl * loss_gross + p_to * to_gross - FEES_RT_MAIN

        # seuil gelé sur TRAIN : EV nette prédite > 0 (OOF)
        ev_oof = None
        if np.isfinite(oof2).sum() > 100:
            p_tp_oof = _calibrate_predictions(
                oof2, train["Y_TP_FIRST"].to_numpy(), oof2)
            p_sl_oof = _calibrate_predictions(oof_sl, y_sl, oof_sl)
            p_to_oof = np.clip(1 - p_tp_oof - p_sl_oof, 1e-6, 1.0)
            ev_oof = (p_tp_oof * TP_PCT - p_sl_oof * loss_gross
                      + p_to_oof * to_gross - FEES_RT_MAIN)
        sel_train = (ev_oof > 0) if ev_oof is not None else np.zeros(len(train), bool)
        sel_val = ev_net > 0
        meta[cfg["name"]]["selection"] = {
            "coverage_train": float(sel_train.mean()),
            "coverage_val": float(sel_val.mean()),
            "n_selected_train": int(sel_train.sum()),
            "n_selected_val": int(sel_val.sum()),
            "ev_pred_mean_val": float(ev_net.mean()),
            "loss_gross_train": loss_gross,
            "to_gross_train": to_gross,
            "ev_selected_train": float(train.loc[sel_train, "NET_PCT"].mean())
            if sel_train.any() else float("nan"),
            "ev_selected_val_005": float(val.loc[sel_val, "NET_PCT"].mean())
            if sel_val.any() else float("nan"),
        }
        meta[cfg["name"]]["_sel_val_mask"] = sel_val
        meta[cfg["name"]]["_val_year"] = val["year"].to_numpy()

    # ── BH sur la famille ───────────────────────────────────────────────────
    tested = [c["name"] for c in configs
              if c.get("admissible") and "delta_auc_M2_M0_val" in meta[c["name"]]]
    q = bh([meta[n]["delta_auc_M2_M0_val"]["p_delta_le_0"] for n in tested])
    for name, qq in zip(tested, q):
        meta[name]["bh_q"] = qq
        meta[name]["bh_pass"] = bool(np.isfinite(qq) and qq < BH_FDR)

    # ── Choix gelé sur TRAIN : meilleure sélection M2 ──────────────────────
    ranked = sorted(
        [n for n in tested
         if meta[n]["selection"]["n_selected_train"] >= 100
         and np.isfinite(meta[n]["selection"]["ev_selected_train"])],
        key=lambda n: meta[n]["selection"]["ev_selected_train"], reverse=True)
    best = ranked[0] if ranked else (tested[0] if tested else None)
    print(f"BEST_TRAIN {best}", flush=True)

    # ── Vue trader : Naïf vs Sélectionné ───────────────────────────────────
    trader = {"naive": naive_stats, "best_config": best}
    if best:
        df = labelled[best]
        val = pd.concat([_subset(df, *RANGES["val2022"]),
                         _subset(df, *RANGES["val2023"])]).reset_index(drop=True)
        val["year"] = val["ts"].dt.year
        sel_mask = meta[best]["_sel_val_mask"]
        sel = val[sel_mask].copy()
        for year, (lo, hi) in (("2022", RANGES["val2022"]),
                               ("2023", RANGES["val2023"])):
            mask_y = val["year"].to_numpy() == int(year)
            raw_y = val[mask_y]
            sel_y = val[mask_y & sel_mask]
            trader[f"selected_raw_{year}"] = trade_stats(raw_y, _period_days(lo, hi))
            trader[f"selected_m2_{year}"] = trade_stats(sel_y, _period_days(lo, hi))
            trader[f"selected_m2_{year}_exec"] = trade_stats(
                executable_sequence(sel_y), _period_days(lo, hi))
            if not args.no_random and len(sel_y):
                selected_exec = executable_sequence(sel_y)
                e0_candidates = _subset(naive_all, lo, hi)
                trader[f"random_same_n_{year}"] = random_baseline(
                    e0_candidates, len(selected_exec),
                    _period_days(lo, hi))
        trader["selected_m2_all"] = trade_stats(sel, _period_days(*RANGES["val2022"])
                                                + _period_days(*RANGES["val2023"]))
        trader["selected_m2_all_exec"] = trade_stats(
            executable_sequence(sel),
            _period_days(*RANGES["val2022"]) + _period_days(*RANGES["val2023"]))

        try:
            _plot_overview(OUT / "naive_vs_selected_overview.png",
                           naive_val, sel, best)
            _plot_candles(OUT / "sample_trades_candles.png", bars,
                          naive_val, sel)
            trader["plots"] = ["naive_vs_selected_overview.png",
                               "sample_trades_candles.png"]
        except Exception as exc:  # pragma: no cover - rendu best-effort
            trader["plot_error"] = str(exc)

    # ── Sorties ─────────────────────────────────────────────────────────────
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "tp_pct_fixed": TP_PCT, "horizon": HORIZON,
            "sl_atr_mult": SL_ATR_MULT, "sl_floor": SL_FLOOR, "sl_cap": SL_CAP,
            "fees_rt_main": FEES_RT_MAIN, "fees_rt_ref": FEES_RT_REF,
            "min_spacing_bars": MIN_SPACING_BARS,
            "density_range": [DENSITY_MIN, DENSITY_MAX],
            "n_folds": N_FOLDS, "embargo_bars": EMBARGO_BARS,
            "bootstrap": BOOTSTRAP, "seed": SEED, "bh_fdr": BH_FDR,
            "n_hypotheses_declared": len(configs), "n_hypotheses_tested": len(tested),
            "test_sealed": True, "data_cut": DATA_CUT,
            "random_reps": RANDOM_REPS,
        },
        "expansion_q75_train": expansion_q,
        "market_features": market_cols,
        "configs": [meta[c["name"]] for c in configs if c["name"] in meta],
        "trader": trader,
        "verdict": {
            "best_train_config": best,
            "n_bh_pass": int(sum(1 for n in tested if meta[n]["bh_pass"])),
            "any_residual_auc": bool(any(
                meta[n]["delta_auc_M2_M0_val"]["delta_auc"] > 0
                and meta[n]["delta_auc_M2_M0_val"]["ci95"][0] > 0 for n in tested)),
        },
    }
    for name in list(meta):
        meta[name].pop("_sel_val_mask", None)
        meta[name].pop("_val_year", None)
    _atomic_json(OUT / "event_trigger_audit.json", summary)
    _atomic_json(OUT / "manifest.json", {
        "generated_utc": summary["generated_utc"],
        "inputs": {str(p.relative_to(REPO)): _sha256(p) for p in [
            DATA / "BTCUSDT_5m_featured.parquet",
            DATA / "BTCUSDT_1h_featured.parquet",
            DATA / "BTCUSDT_4h_featured.parquet",
            PLAN_DATA / "train_v3_mae_trade_h576_tp15_20" / "plans.parquet",
            PLAN_DATA / "val_v3_mae_trade_h576_tp15_20" / "plans.parquet",
        ] if p.exists()},
    })

    _write_markdown(summary, trader, best, naive_stats)
    print(f"DONE {OUT / 'event_trigger_audit.json'}", flush=True)
    return 0


def _fmt_pct(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x*100:+.2f} %"


def _write_markdown(summary, trader, best, naive_stats) -> None:
    lines = ["# ADAN — Naïf vs Sélectionné (TP fixe +1,5 %)", "",
             f"Généré : {summary['generated_utc']}", "",
             "TP = entrée × 1,015 ; SL = clip(1,5 × ATR_1h, 1,667 %, 3 %) ; "
             "horizon 576 barres. Frais 0,5 % RT. Base 100 $, notionnel fixe.",
             "", f"Meilleure config sur TRAIN (gelée) : **{best}**", ""]

    def cell(d, key):
        if not d:
            return "—"
        v = d.get(key)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "—"
        if key == "n":
            return str(int(v))
        if key.endswith("_rate"):
            return f"{v*100:.1f} %"
        if "pct" in key and key.endswith("_mean"):
            return f"{v*100:+.2f} %"
        if key == "pnl_per_100_mean":
            return f"{v:+.2f} $"
        if key == "pnl_total_fixed_notional_usd":
            return f"{v:.2f} $"
        if key.endswith("_h_median"):
            return f"{v:.1f} h"
        return f"{v:.2f}"

    def rcell(rnd, key):
        d = (rnd or {}).get(key)
        if not d:
            return "—"
        v, lo, hi = d["mean"], d["ci95"][0], d["ci95"][1]
        if not np.isfinite(v):
            return "—"
        if key.endswith("_rate"):
            return f"{v*100:.1f} % [{lo*100:.1f} ; {hi*100:.1f}]"
        if "pct" in key:
            return f"{v*100:+.2f} % [{lo*100:+.2f} ; {hi*100:+.2f}]"
        return f"{v:.2f}"

    rows = [("Nombre de lignes", "n"),
            ("Gain net moyen (0,2 % RT)", "net_pct_mean_ref"),
            ("TP-first (contact avant SL)", "tp_first_rate"),
            ("Contact +1,5 % (brut)", "tp_contact_rate"),
            ("Clôture au-dessus de +1,5 % dans les 48 h", "target_close_rate"),
            ("Close confirmé avant SL", "close_first_rate"),
            ("Sortie au prochain open après close TP", "close_tp_executable_rate"),
            ("MFE close maximal sur 48 h", "mfe_close_48h_mean"),
            ("MAE bas sur 48 h", "mae_48h_mean"),
            ("Rendement endpoint 48 h", "endpoint_return_48h_mean"),
            ("Net moyen après close confirmé", "close_tp_net_pct_mean"),
            ("Clôture +1,5 %", "tp_close_rate"),
            ("SL", "sl_rate"),
            ("Timeout", "timeout_rate"),
            ("Timeout clôturé au-dessus de l'entrée", "timeout_above_entry_rate"),
            ("Temps médian TP", "time_to_tp_h_median"),
            ("MAE moyenne", "mae_pct_mean"),
            ("MFE moyenne", "mfe_pct_mean"),
            ("Gain net moyen / trade", "net_pct_mean"),
            ("Gain net / 100 $", "pnl_per_100_mean"),
            ("P&L cumulée (100 $ de notionnel/trade)", "pnl_total_fixed_notional_usd"),
            ("Trades / jour", "trades_per_day")]

    for year in ("2022", "2023"):
        naive = trader["naive"].get(f"val_{year}")
        raw = trader.get(f"selected_raw_{year}")
        sel = trader.get(f"selected_m2_{year}")
        ex = trader.get(f"selected_m2_{year}_exec")
        rnd = trader.get(f"random_same_n_{year}")
        naive_ex = trader["naive"].get(f"exec_{year}")
        n_raw = (raw or {}).get("n", 0)
        n_sel = (sel or {}).get("n", 0)
        n_ex = (ex or {}).get("n", 0)
        cov = (n_sel / n_raw * 100) if n_raw else float("nan")
        lines += [f"## {year} — Naïf vs Sélectionné", "",
                  f"Occasions : {n_raw} disponibles, {n_sel} sélectionnées "
                  f"({cov:.1f} %), {n_ex} exécutables en une seule position.",
                  "",
                  "| Indicateur | Naïf E0 | Naïf exécutable | Sélection brute | Sélection M2 | M2 exécutable (1 position) | Aléatoire même n |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for lab, key in rows:
            lines.append(f"| {lab} | {cell(naive, key)} | {cell(naive_ex, key)} | "
                         f"{cell(raw, key)} | {cell(sel, key)} | {cell(ex, key)} | "
                         f"{rcell(rnd, key)} |")
        lines.append("")

    lines += ["## Identification (résiduel marché au-dessus de la géométrie)", "",
              "| config | ΔAUC(M2−M0) | IC95 | q(BH) |", "|---|---:|---|---:|"]
    for c in summary["configs"]:
        if "delta_auc_M2_M0_val" not in c:
            continue
        d = c["delta_auc_M2_M0_val"]
        lines.append(f"| {c['config']} | {d['delta_auc']:+.4f} | "
                     f"[{d['ci95'][0]:+.4f};{d['ci95'][1]:+.4f}] | "
                     f"{c.get('bh_q', float('nan')):.3f} |")
    lines += ["", "Graphiques : `naive_vs_selected_overview.png`, "
              "`sample_trades_candles.png`.", ""]
    (OUT / "event_trigger_audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
