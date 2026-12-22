"""Causal chart-geometry features for ADAN (catalogue v1 primitives).

Contract: every output row t uses only bars closed at or before t.
Fractal pivots become known only k bars after the pivot bar (confirmation
lag). Williams Alligator lines are computed UNSHIFTED (the classic chart
shifts them forward, which would be lookahead if used as features).

Input: DataFrame with columns open, high, low, close, volume indexed by
bar close time, ascending. Output: per-bar feature DataFrame.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def smma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def fractal_pivots(high: np.ndarray, low: np.ndarray, k: int = 2):
    """Return (pivot_high_idx, pivot_low_idx) as CONFIRMED bar indices.

    A pivot at bar i is only emitted at i+k (known from bar i+k onwards).
    """
    ph, pl = [], []
    n = len(high)
    for i in range(k, n - k):
        w_h, w_l = high[i - k:i + k + 1], low[i - k:i + k + 1]
        if high[i] == w_h.max() and (w_h > high[i]).sum() == 0:
            ph.append((i, i + k))
        if low[i] == w_l.min() and (w_l < low[i]).sum() == 0:
            pl.append((i, i + k))
    return ph, pl


def _confirmed_levels(high, low, atr_s, k, cluster_atr=0.3):
    """SR levels known at each bar: list per bar of (level, touches)."""
    ph, pl = fractal_pivots(high, low, k)
    events = sorted([(c, high[i]) for i, c in ph] + [(c, low[i]) for i, c in pl])
    out, levels = [], []
    ei = 0
    for t in range(len(high)):
        while ei < len(events) and events[ei][0] <= t:
            lvl = events[ei][1]
            band = cluster_atr * float(atr_s.iloc[events[ei][0]]) if np.isfinite(atr_s.iloc[events[ei][0]]) else 0.0
            hit = None
            for j, (lv, touches) in enumerate(levels):
                if abs(lv - lvl) <= max(band, 1e-12):
                    hit = j
                    break
            if hit is None:
                levels.append([lvl, 1])
            else:
                levels[hit][1] += 1
                levels[hit][0] = 0.5 * (levels[hit][0] + lvl)
            ei += 1
        out.append([list(x) for x in levels])  # deep copy: snapshots must not alias live clusters
    return out, ph, pl


def fib_levels(swing_low: float, swing_high: float) -> dict:
    r = swing_high - swing_low
    return {x: swing_high - x * r for x in (0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.272, 1.618)}


from numba import njit


@njit
def level_stream(high, low, close, widths, k=2, cluster_atr=.3):
    """First-match SR clustering, same ordering as _confirmed_levels, linear memory."""
    n = len(close)
    lv, hits = np.empty(2*n), np.empty(2*n)
    sup, res, touches = np.full(n,np.nan),np.full(n,np.nan),np.zeros(n)
    m = 0
    for t in range(2*k,n):
        i = t-k
        top, bottom = True, True
        for j in range(t-2*k,t+1):
            if high[j]>high[i]:
                top=False
            if low[j]<low[i]:
                bottom=False
        width = max(cluster_atr * widths[t], 1.e-12)
        # The original sorts simultaneous events by price.
        for price in (low[i] if bottom else np.nan, high[i] if top else np.nan):
            if not np.isfinite(price):
                continue
            for j in range(m):
                if abs(lv[j]-price)<=width:
                    hits[j]+=1
                    lv[j]=(lv[j]+price)*.5
                    break
            else:
                hits[m],lv[m] = 1.,price
                m+=1
        below, above = -np.inf, np.inf
        for j in range(m):
            if below < lv[j] <= close[t]:
                below,touches[t] = lv[j],hits[j]
            if above > lv[j] >= close[t]:
                above = lv[j]
        if widths[t]>0:
            if np.isfinite(below):
                sup[t]=(close[t]-below)/widths[t]
            if np.isfinite(above):
                res[t]=(above-close[t])/widths[t]
    return sup,res,touches

def compute_chart_features(df: pd.DataFrame, k: int = 2, atr_n: int = 14, *, streaming=False) -> pd.DataFrame:
    d = df.copy()
    a = atr(d, atr_n)
    hl_cash = (d["high"] + d["low"]) / 2.0
    jaw, teeth, lips = smma(hl_cash, 13), smma(hl_cash, 8), smma(hl_cash, 5)
    mid = d["close"].rolling(20).mean()
    sd = d["close"].rolling(20).std()
    bb_up, bb_lo = mid + 2 * sd, mid - 2 * sd
    kc_mid = hl_cash.ewm(span=20, adjust=False).mean()
    kc_up = kc_mid + 1.5 * a
    kc_lo = kc_mid - 1.5 * a
    if not streaming:
        levels_per_bar, ph, pl = _confirmed_levels(d["high"].to_numpy(), d["low"].to_numpy(), a, k)
    body = (d["close"] - d["open"]).abs()
    rng = (d["high"] - d["low"]).replace(0, np.nan)
    lower_wick = np.minimum(d["open"], d["close"]) - d["low"]
    upper_wick = d["high"] - np.maximum(d["open"], d["close"])
    prev_high, prev_low = d["high"].shift(1), d["low"].shift(1)
    close = d["close"].to_numpy()
    if streaming:
        dist_sup, dist_res, sup_touch = level_stream(d.high.to_numpy(), d.low.to_numpy(), close, a.to_numpy(), k)
    else:
        dist_sup = np.full(len(d), np.nan); dist_res = np.full(len(d), np.nan)
        sup_touch = np.zeros(len(d))
        for t, levels in enumerate(levels_per_bar):
            if not levels:
                continue
            lv = np.array([x[0] for x in levels]); tc = np.array([x[1] for x in levels], float)
            below = lv[lv <= close[t]]; above = lv[lv >= close[t]]
            at = a.iloc[t]
            if len(below): dist_sup[t] = (close[t] - below.max()) / at if at > 0 else np.nan; sup_touch[t] = tc[lv == below.max()][0]
            if len(above): dist_res[t] = (above.min() - close[t]) / at if at > 0 else np.nan
    out = pd.DataFrame({
        "atr": a,
        "dist_nearest_support_atr": dist_sup, "dist_nearest_resistance_atr": dist_res,
        "support_touch_count": sup_touch,
        "alligator_lips_gt_teeth": (lips > teeth).astype(float),
        "alligator_teeth_gt_jaw": (teeth > jaw).astype(float),
        "alligator_spread_atr": (lips - teeth).abs() / a,
        "bb_percent_b": (d["close"] - bb_lo) / (bb_up - bb_lo).replace(0, np.nan),
        "bb_width": (bb_up - bb_lo) / mid,
        "ttm_squeeze_on": ((bb_up < kc_up) & (bb_lo > kc_lo)).astype(float),
        "pin_bar_bullish": ((lower_wick >= 0.6 * rng) & (d["close"] > d["open"])).astype(float),
        "pin_bar_bearish": ((upper_wick >= 0.6 * rng) & (d["close"] < d["open"])).astype(float),
        "engulfing_bullish": ((d["close"] > d["open"].shift(1)) & (d["open"] <= d["close"].shift(1)) & (d["close"] > d["open"])).astype(float),
        "inside_bar": ((d["high"] < prev_high) & (d["low"] > prev_low)).astype(float),
        "body_ratio": (body / rng).fillna(0.0),
    }, index=d.index)
    return out


def compute_inter_timeframe_features(feat_by_tf: dict) -> pd.DataFrame:
    """Combine per-TF feature frames into general + inter-TF features.

    Input frames must already be aligned on the SAME decision timestamps
    (ADAN provides per-TF windows as of the decision bar; each TF used its
    last CLOSED bar). Row-local only: intersection of indexes, no fill,
    no future value can enter a row. Prefix-invariant by construction.
    """
    tfs = sorted(feat_by_tf)
    idx = None
    for tf in tfs:
        idx = feat_by_tf[tf].index if idx is None else idx.intersection(feat_by_tf[tf].index)
    shared = set(feat_by_tf[tfs[0]].columns)
    for tf in tfs:
        shared &= set(feat_by_tf[tf].columns)
    out = pd.DataFrame(index=idx)
    for col in sorted(shared):
        stack = pd.concat([feat_by_tf[tf][col].reindex(idx) for tf in tfs], axis=1)
        out[f"inter_{col}_mean"] = stack.mean(axis=1)
        out[f"inter_{col}_count_positive"] = (stack > 0).sum(axis=1).astype(float)
        out[f"inter_{col}_all_positive"] = ((stack > 0).all(axis=1)).astype(float)
        out[f"general_{col}_mean"] = stack.mean(axis=1)  # TF-invariant aggregate alias
    if "alligator_lips_gt_teeth" in shared and "alligator_teeth_gt_jaw" in shared:
        lips = pd.concat([feat_by_tf[tf]["alligator_lips_gt_teeth"].reindex(idx) for tf in tfs], axis=1)
        teeth = pd.concat([feat_by_tf[tf]["alligator_teeth_gt_jaw"].reindex(idx) for tf in tfs], axis=1)
        out["inter_alligator_aligned_bullish"] = ((lips > 0) & (teeth > 0)).all(axis=1).astype(float)
    out["inter_n_timeframes"] = float(len(tfs))
    return out


__all__ = ["atr", "smma", "fractal_pivots", "fib_levels", "compute_chart_features",
           "compute_inter_timeframe_features"]
