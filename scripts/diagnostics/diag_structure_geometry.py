#!/usr/bin/env python
"""Structure geometry of the scan states — the 5 exact numbers the visual audit asked.

For the best scan cell (TP 2.5% / h360 / SL [4.2%, 5.01%) / LONG, VAL tppct_v1)
and a random sample of its plans, measured on REAL 1h and 5m OHLCV:

  1. wick/body ratio on the 1h bar that made the MFE (rejection evidence);
  2. distance entry -> last CONFIRMED swing high (resistance) before entry, %;
  3. distance entry -> last CONFIRMED swing low (support) before entry, %;
  4. structural R:R = dist_resistance / dist_support;
  5. number of times the plan path crossed the entry line (chop), 1h and 5m.

Aggregate placement tests over the whole sample:
  * pct of plans whose TP sits ABOVE the structural wall (TP needs a breakout);
  * pct whose SL sits BEYOND the structural support (SL "in the void");
plus TP_FIRST vs SL_FIRST vs TIMEOUT pre-resolution structure comparison.

Discipline:
  * swing high at bar i: quantified pivot, k=4 bars each side, and the full
    right window must lie among bars CLOSED before the entry (confirmed only);
    history window = 7 days of 1h bars strictly closed before entry.
  * TP price = entry * (1 + tp_pct)   (canon PRICE_PCT, as _plan_tp);
    SL distance = sl_pct (entry-relative), as in the dataset contract.
  * All levels come from real OHLCV; no synthetic data. TEST never read.
    Observability aggregate only — no order, no live call.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT

K = 4          # pivot half-window (1h bars)
HIST_DAYS = 7  # structure memory


def confirmed_pivots(highs, lows, k):
    """Indexes of strict local extrema with a full k-bar right side (confirmed)."""
    out_hi, out_lo = [], []
    n = len(highs)
    for i in range(k, n - k):
        w_hi = highs[i - k: i + k + 1]
        w_lo = lows[i - k: i + k + 1]
        if highs[i] == max(w_hi) and int((w_hi == highs[i]).sum()) == 1:
            out_hi.append(i)
        if lows[i] == min(w_lo) and int((w_lo == lows[i]).sum()) == 1:
            out_lo.append(i)
    return out_hi, out_lo


def crossings(closes, entry):
    """Net number of times the close path crossed the entry line."""
    if len(closes) < 2:
        return 0
    s = np.sign(np.asarray(closes, dtype=float) - entry)
    s = s[s != 0]
    return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0


def agg(rows):
    if not rows:
        return {}
    d = pd.DataFrame(rows)
    return {
        "n": int(len(d)),
        "dist_resistance_pct": {"mean": float(d.dist_res.mean()), "median": float(d.dist_res.median())},
        "dist_support_pct": {"mean": float(d.dist_sup.mean()), "median": float(d.dist_sup.median())},
        "structural_rr": {"mean": float(d.struct_rr.mean()), "median": float(d.struct_rr.median())},
        "pct_tp_above_wall": float(d.tp_above_res.mean() * 100.0),
        "pct_sl_beyond_support": float(d.sl_beyond_sup.mean() * 100.0),
        "chop_crossings_1h": {"mean": float(d.chop_1h.mean()), "median": float(d.chop_1h.median())},
        "chop_crossings_5m": {"mean": float(d.chop_5m.mean()), "median": float(d.chop_5m.median())},
        "mfe_bar_wick_body": {
            "mean": float(d.wick_body_mfe.mean()), "median": float(d.wick_body_mfe.median()),
            "pct_rejection_gt2_5": float((d.wick_body_mfe > 2.5).mean() * 100.0)},
        "mfe_pct": {"mean": float(d.mfe_pct.mean()), "median": float(d.mfe_pct.median())},
        "outcome_counts": {k: int(v) for k, v in d.outcome.value_counts().items()},
    }


def compare_by_outcome(rows):
    d = pd.DataFrame(rows)
    out = {}
    for grp in ("TP_FIRST", "SL_FIRST", "TIMEOUT"):
        sel = d[d.outcome == grp]
        if len(sel):
            out[grp] = {
                "n": int(len(sel)),
                "dist_resistance_med": float(sel.dist_res.median()),
                "dist_support_med": float(sel.dist_sup.median()),
                "struct_rr_med": float(sel.struct_rr.median()),
                "tp_above_wall_pct": float(sel.tp_above_res.mean() * 100.0),
                "sl_beyond_support_pct": float(sel.sl_beyond_sup.mean() * 100.0),
                "chop_1h_med": float(sel.chop_1h.median()),
                "mfe_wick_body_med": float(sel.wick_body_mfe.median()),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="val_tppct_v1",
                    help="plan dataset split folder under data/plan_dataset (VAL only)")
    cell = {"tp_pct": 0.025, "horizon": 360, "sl_lo": 0.042, "sl_hi": 0.0501}
    ap.add_argument("--cell-tp-pct", type=float, default=cell["tp_pct"])
    ap.add_argument("--cell-horizon", type=int, default=cell["horizon"])
    ap.add_argument("--cell-sl-lo", type=float, default=cell["sl_lo"])
    ap.add_argument("--cell-sl-hi", type=float, default=cell["sl_hi"])
    ap.add_argument("--random-n", type=int, default=300)
    ap.add_argument("--out", default="data/observability/structure_geometry_scan.json")
    args = ap.parse_args()
    if "test" in args.folder.lower():
        raise SystemExit("TEST split forbidden — VAL only")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plans = pd.read_parquet(REPO / "data/plan_dataset" / args.folder / "plans.parquet",
                            columns=["plan_id", "state_id", "direction", "sl_pct", "tp_pct", "tp_r",
                                     "horizon", "entry_timestamp", "entry", "outcome_end_ts",
                                     "Y_TP_FIRST", "Y_SL_FIRST", "MFE", "MAE"])
    if "tp_pct" not in plans.columns or plans["tp_pct"].notna().sum() == 0:
        raise SystemExit("Canon PRICE_PCT required for this scan (tp_pct column)")
    c = plans[(plans.tp_pct == args.cell_tp_pct) & (plans.horizon == args.cell_horizon)
              & (plans.sl_pct >= args.cell_sl_lo) & (plans.sl_pct < args.cell_sl_hi)
              & (plans.direction == "LONG")]
    if len(c) == 0:
        raise SystemExit("Empty cell — check the scan JSON for the exact cell bounds")
    c = c.reset_index(drop=True)
    c["year"] = pd.to_datetime(c.entry_timestamp).dt.year

    # échantillon figure (6/année, mêmes picks que reports/adan/figures/scan_bestcell_1h_sample)
    fig_idx = []
    for yr in sorted(c.year.unique()):
        sel = c.index[c.year == yr].to_numpy()
        fig_idx += list(sel[np.linspace(0, len(sel) - 1, 6).astype(int)]) if len(sel) else []
    rng = np.random.default_rng(1729)
    rand_idx = list(rng.choice(len(c), size=min(args.random_n, len(c)), replace=False))

    h1 = pd.read_parquet(REPO / "data/processed/BTCUSDT_binance/BTCUSDT_1h_featured.parquet",
                         columns=["open", "high", "low", "close"])
    m5 = pd.read_parquet(REPO / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
                         columns=["close"])
    h1.index = pd.to_datetime(h1.index)
    m5.index = pd.to_datetime(m5.index)
    h1v, m5v = h1.sort_index(), m5.sort_index()
    h1_hi, h1_lo = h1v["high"].to_numpy(), h1v["low"].to_numpy()
    h1_cl, m5_cl = h1v["close"].to_numpy(), m5v["close"].to_numpy()

    out = {"protocol": {
        "split_folder": args.folder, "direction": "LONG",
        "cell": {"tp_pct": args.cell_tp_pct, "horizon_h_from": args.cell_horizon,
                 "sl_lo": args.cell_sl_lo, "sl_hi": args.cell_sl_hi,
                 "n_cell_plans": int(len(c))},
        "fig_sample": "mêmes picks que reports/adan/figures/scan_bestcell_1h_sample.png (+ fig rows)",
        "random_sample_n": int(len(rand_idx)), "rng_seed": 1729,
        "pivot_k_bars_1h": K, "history_days_1h": HIST_DAYS,
        "pivot_rule": "swing confirmé: plein voisinage k parmi barres 1h ENTIÈREMENT fermées avant entry",
        "tp_price_rule": "entry * (1 + tp_pct) — canon PRICE_PCT (_plan_tp)",
        "test_split_read": False}}

    fig_rows_detail = []
    for tag, idxs in (("fig_sample", fig_idx), ("random_sample", rand_idx)):
        rows = []
        for i in idxs:
            r = c.iloc[i]
            entry_ts, exit_ts = pd.Timestamp(r.entry_timestamp), pd.Timestamp(r.outcome_end_ts)
            entry = float(r.entry)

            # 1) dernière barre 1h entièfermée avant l'entrée: open <= entry_ts - 1h
            di = h1v.index.searchsorted(entry_ts - pd.Timedelta(hours=1), side="right") - 1
            base = h1v.index.searchsorted(entry_ts - pd.Timedelta(days=HIST_DAYS))
            hist_hi, hist_lo = h1_hi[base:di + 1], h1_lo[base:di + 1]
            piv_hi, piv_lo = confirmed_pivots(hist_hi, hist_lo, K)
            # obstacle au-dessus: dernier swing confirmé AVANT l'entrée dont le
            # high est AU-DESSUS de l'entrée (un pivot sous l'entrée n'est pas un mur)
            piv_above = [p for p in piv_hi if hist_hi[p] > entry]
            piv_below = [p for p in piv_lo if hist_lo[p] < entry]
            no_wall_above = not piv_above       # "air" — pas de swing au-dessus dans 7j
            no_floor_below = not piv_below      # pas de plancher confirmé dans 7j
            res_dist = sup_dist = struct_rr = np.nan
            tp_above = sl_void = False
            tp_dist = args.cell_tp_pct * 100.0  # TP dist in % of entry (canon)
            if piv_above:
                res_dist = (hist_hi[piv_above[-1]] - entry) / entry * 100.0
                tp_above = tp_dist > res_dist
            if piv_below:
                sup_dist = (entry - hist_lo[piv_below[-1]]) / entry * 100.0
                sl_void = float(r.sl_pct) * 100.0 > sup_dist
            if np.isfinite(res_dist) and np.isfinite(sup_dist) and sup_dist > 0:
                struct_rr = res_dist / sup_dist
            # 2/5) chemin du plan [entry, outcome_end]: croisements de la ligne d'entrée
            s1 = h1v.index.searchsorted(entry_ts, side="left")
            e1 = h1v.index.searchsorted(exit_ts, side="right")
            chop_1h = crossings(h1_cl[s1:e1], entry)
            s5 = m5v.index.searchsorted(entry_ts, side="left")
            e5 = m5v.index.searchsorted(exit_ts, side="right")
            chop_5m = crossings(m5_cl[s5:e5], entry)

            # 1) bougie MFE: la barre 1h qui fait le plus haut du chemin
            wick_body = np.nan
            if e1 > s1:
                path_hi = h1_hi[s1:e1]
                mi = int(np.argmax(path_hi))
                body = abs(h1_cl[s1 + mi] - h1["open"].to_numpy()[s1 + mi])
                wick = path_hi[mi] - max(h1_cl[s1 + mi], h1["open"].to_numpy()[s1 + mi])
                wick_body = float(wick / max(body, 1e-9))

            oc = "TP_FIRST" if r.Y_TP_FIRST == 1 else ("SL_FIRST" if r.Y_SL_FIRST == 1 else "TIMEOUT")
            rows.append({
                "state_id": str(r.state_id), "year": int(r.year),
                "entry_ts": str(entry_ts), "outcome": oc, "entry": entry,
                "sl_pct": float(r.sl_pct), "tp_pct": float(r.tp_pct),
                "dist_res": None if not np.isfinite(res_dist) else float(res_dist),
                "dist_sup": None if not np.isfinite(sup_dist) else float(sup_dist),
                "struct_rr": None if not np.isfinite(struct_rr) else float(struct_rr),
                "tp_above_res": bool(tp_above), "sl_beyond_sup": bool(sl_void),
                "chop_1h": chop_1h, "chop_5m": chop_5m, "wick_body_mfe": wick_body,
                "mfe_pct": float(r.MFE), "mae_pct": float(r.MAE)})
        out[tag] = {"n_plans": int(len(idxs)), "aggregate": agg(rows), "by_outcome": compare_by_outcome(rows)}
        if tag == "fig_sample":
            fig_rows_detail = rows

    out["fig_sample"]["rows"] = fig_rows_detail
    out_path.write_text(json.dumps(out, indent=1, default=float))
    print("SAVED", out_path)
    for tag in ("fig_sample", "random_sample"):
        a = out[tag]["aggregate"]
        if not a:
            print(tag, ": EMPTY")
            continue
        print(tag, "n=%d | res med %.2f%% | sup med %.2f%% | structRR med %.2f | TP>wall %.0f%% | SL>beyond-supp %.0f%% | chop1h med %d | chop5m med %d | wick/body MFE >2.5: %.0f%%"
              % (a["n"], a["dist_resistance_pct"]["median"], a["dist_support_pct"]["median"],
                 a["structural_rr"]["median"], a["pct_tp_above_wall"], a["pct_sl_beyond_support"],
                 a["chop_crossings_1h"]["median"], a["chop_crossings_5m"]["median"],
                 a["mfe_bar_wick_body"]["pct_rejection_gt2_5"]))
        print("   par issue:", json.dumps(out[tag]["by_outcome"]))


if __name__ == "__main__":
    main()
