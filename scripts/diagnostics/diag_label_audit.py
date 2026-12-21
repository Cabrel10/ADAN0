#!/usr/bin/env python3
"""AUDIT A/B — votrit terrain MAE: censurée à la sortie vs fenêtre 48h complète.

MANDAT patron 2026-11-04 (lecture seule): "la MAE s'arrête-t-elle à la sortie
effective ou continue-t-elle jusqu'à la fin des 576 bougies ?"

MÉTHODE: compute_plan_outcomes() (labeler_mfe_mae.py:366) fournit MAE sur
b.h[i+1 : i+1+plan.horizon] (ligne 400) SANS censure — docstring L374
"uncensored excursion". Ici on RE-CALCULE, sans modifier aucun dataset
ni label, la MAE censurée à la barrière de sortie (MAE_TRADE), depuis les
mêmes OHLC 5m utilisés par le builder, et on quantifie l'écart.
Validation de reconstruction: MAE_full recalculée doit égaler la colonne MAE
stockée (contrôle de convention strict).
Sortie: JSON + tableaux; AUCUNE écriture hors data/observability.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

OHLC = {"BTCUSDT": "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
        "DOGEUSDT": "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet"}
SPLITS = {"BTC_val": ("BTCUSDT", "data/plan_dataset/val_v3_h576_tp15_20"),
          "DOGE_val": ("DOGEUSDT", "data/plan_dataset/val_doge_h576_tp15_20"),
          "BTC_train": ("BTCUSDT", "data/plan_dataset/train_v3_h576_tp15_20")}


def q(x, p):
    return float(np.quantile(x, p))


def audit_split(asset: str, split: str) -> dict:
    ohlc = pd.read_parquet(OHLC[asset], columns=["open", "high", "low", "close"])
    ts = ohlc.index.values.astype("datetime64[ns]")
    o, h, l = ohlc.open.to_numpy(), ohlc.high.to_numpy(), ohlc.low.to_numpy()
    plans = pd.read_parquet(split / "plans.parquet")
    dts = pd.to_datetime(plans.decision_timestamp).values.astype("datetime64[ns]")
    ets = pd.to_datetime(plans.entry_timestamp).values.astype("datetime64[ns]")
    i_dec = np.searchsorted(ts, dts, side="right") - 1   # barre décision i (close)
    i_ent = np.searchsorted(ts, ets, side="left")
    assert np.array_equal(i_ent, i_dec + 1), "entry/décalage incohérent avec builder"
    hz = plans.horizon.to_numpy(np.int64)
    assert (hz == 576).all()
    keep = i_ent + hz < len(ts)
    plans, i_dec, i_ent, hz = plans[keep], i_dec[keep], i_ent[keep], hz[keep]
    entry = plans.entry.to_numpy(np.float64)
    sl = plans.sl_pct.to_numpy(np.float64)
    is_long = (plans.direction == "LONG").to_numpy()
    assert is_long.all(), mixed_direction_exception_text()

    mae_full_r, mae_trade, mae_trade_r, flag_t25, mae_post_only = [], [], [], [], []
    tie_plans, tie_bars_tot, gap_frac_sl = [], [], []
    rec_err_max, rec_n = 0.0, 0
    arms = plans.outcome_end_ts  # noqa: F841 (documentation only)

    # police mixed_direction check text
    # (helper volontairement explicite pour l'audit bien qu'inaccessible en SPOT)
    for row_lab, (pd_, i_d, i_e, H) in enumerate(zip(plans.itertuples(), i_dec, i_ent, hz)):
        hh, ll = h[i_e:i_e + H], l[i_e:i_e + H]
        target = entry[row_lab] * (1 + pd_.tp_pct)
        stop = entry[row_lab] * (1 - pd_.sl_pct)
        hit_tp, hit_sl = hh >= target, ll <= stop
        ttp, tsl = plans.TIME_TO_TP.iat[row_lab], plans.TIME_TO_SL.iat[row_lab]
        # reconstruction de la fenêtre complète (convention du builder)
        adv_full = (entry[row_lab] - ll) / entry[row_lab]
        rec_err_max = max(rec_err_max, abs(adv_full.max() - pd_.MAE))
        rec_n += 1
        exit_k = (ttp - 1) if pd_.Y_TP_FIRST else ((tsl - 1) if pd_.Y_SL_FIRST else H - 1)
        adv_trade = adv_full[: exit_k + 1]
        mae_trade.append(float(adv_trade.max()))
        mae_trade_r.append(float(adv_trade.max() / pd_.sl_pct))
        flag_t25.append(int(adv_trade.max() > 0.025))
        mae_post_only.append(float(adv_full[exit_k + 1:].max()) if exit_k + 1 < H else 0.0)
        mae_full_r.append(float(adv_full.max() / pd_.sl_pct))
        ties = int((hit_tp[: exit_k + 1] & hit_sl[: exit_k + 1]).sum())
        tie_bars_tot.append(ties)
        if ties > 0 or (pd_.Y_SL_FIRST and tsl == ttp and ttp > 0):
            tie_plans.append(1)
        else:
            tie_plans.append(0)
        if pd_.Y_SL_FIRST and tsl > 0:
            gap_frac_sl.append(float((stop - o[i_e + tsl - 1]) / entry[row_lab]))  # LONG gap down
        if row_lab >= 60000:   # garde-fou budget
            break
    res = dict(asset=asset, split=str(split), n=int(rec_n),
               reconstruction_max_abs_err=float(rec_err_max))
    P = plans.iloc[: rec_n]
    for issue, mask_txt in (("TP_FIRST", P.Y_TP_FIRST == 1), ("SL_FIRST", P.Y_SL_FIRST == 1),
                            ("TIMEOUT", P.TIMEOUT == 1)):
        m = mask_txt.to_numpy()
        outf = np.array(mae_full_r)[m]; tr = np.array(mae_trade_r)[m]
        f_t = np.sum(np.array(flag_t25)[m]) / max(m.sum(), 1)
        f_full = float(P.FLAG_MAE_GT_2P5PCT.to_numpy()[m].mean())
        post = np.array(mae_post_only)[m]
        res[f"{issue}"] = {
            "n": int(m.sum()),
            "mae_r_full_q10/50/90": [q(outf, .1), q(outf, .5), q(outf, .9)],
            "mae_r_trade_q10/50/90": [q(tr, .1), q(tr, .5), q(tr, .9)],
            "mae_r_trade_mean": float(np.mean(tr)), "mae_r_trade_std": float(np.std(tr)),
            "flag_gt_2p5_rate_full_window": f_full,
            "flag_mae_TRADE_gt_2p5_rate": float(f_t),
            "share_trade_r_over_1": float((tr > 1.0 + 1e-9).mean()),
            "mae_post_exit_only_mean": float(np.mean(post)),
        }
    all_t25 = float(np.mean(flag_t25)); all_full = float(P.FLAG_MAE_GT_2P5PCT.mean())
    m = P.Y_TP_FIRST.to_numpy() == 1
    crim = float(((np.array(mae_full_r)[m] * P.sl_pct.to_numpy()[m])
                  > P.sl_pct.to_numpy()[m]).mean())
    res["summary"] = {
        "flag_rate_all_full": all_full, "flag_rate_all_trade": all_t25,
        "tie_plans_share": float(np.mean(tie_plans)), "tie_bars_per_plan_mean": float(np.mean(tie_bars_tot)),
        "sl_gap_frac_mean_when_SL_FIRST": float(np.mean(gap_frac_sl)) if gap_frac_sl else None,
        "tp_first_with_full_mae_r_over1": crim,
    }
    return res


def mixed_direction_exception_text() -> str:
    return "audit assumes LONG-only SPOT geometry v3"


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/observability/label_audit_ab.json")
    args = ap.parse_args()
    out = {"method": "recompute censored MAE_TRADE from raw 5m OHLC; read-only",
           "fee_contract": "présente dans datasets (0.005 RT), jamais modifiée ici",
           "splits": {}}
    for tag, (a, s) in SPLITS.items():
        out["splits"][tag] = audit_split(a, Path(s))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    # tableau console
    for tag, r in out["splits"].items():
        print(f"\n=== {tag} (n={r['n']}, reconstruction |ΔMAE|max={r['reconstruction_max_abs_err']:.2e})")
        for issue in ("TP_FIRST", "SL_FIRST", "TIMEOUT"):
            d = r[issue]
            print(f"  {issue:>8}: MAE_R full q10/50/90={d['mae_r_full_q10/50/90']} "
                  f"| TRADE q10/50/90={d['mae_r_trade_q10/50/90']} "
                  f"(mean {d['mae_r_trade_mean']:.3f}±{d['mae_r_trade_std']:.3f})")
            print(f"            flux TRADE>1R share={100*d['share_trade_r_over_1']:.1f}% "
                  f"| flag 2.5% : full {100*d['flag_gt_2p5_rate_full_window']:.1f}% "
                  f"vs TRADE {100*d['flag_mae_TRADE_gt_2p5_rate']:.1f}% "
                  f"| MAE post-exit seule {d['mae_post_exit_only_mean']:.3f}")
        s = r["summary"]
        print(f"  ties: {100*s['tie_plans_share']:.2f}% plans (bars/plan {s['tie_bars_per_plan_mean']:.3f}) "
              f"| SL gap frac: {s['sl_gap_frac_mean_when_SL_FIRST']} "
              f"| TP_FIRST flagged-crash par post-exit: {s['tp_first_with_full_mae_r_over1']:.3f}")
    print(f"\nJSON -> {args.out}")


if __name__ == "__main__":
    main()
