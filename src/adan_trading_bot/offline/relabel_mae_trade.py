"""relabel_mae_trade.py — Phase 1B (mandat patron 2026-11-05).

Reconstruit les colonnes MAE des datasets plan v3 avec la sémantique CENSURÉE
au risque du trade, via compute_plan_outcomes comme source de contrat :
excursion entre l'entrée et la sortie effective (index de sortie canonique
1-based TIME_TO_TP/TIME_TO_SL stockés par le moteur de barrières), barre de
sortie INCLUSE ; TIMEOUT = fenêtre complète 576.

Règles du mandat :
  * nouveaux RÉPERTOIRES train_v3_mae_trade_* / val_* ; les anciens datasets
    ne sont JAMAIS modifiés ;
  * mêmes plans (plan_id, portfolio_context, timestamps, splits, purges),
    mêmes états (states.parquet copié à l'octet → states_sha256 inchangé),
    mêmes labels outcome (Y_*/NET_RETURN jamais recalculés) ;
  * MAE recalculée DEPUIS LES OHLC (pas recopiée) ; contrôle de convention
    strict : le recalcul pleine fenêtre doit égaler l'ancienne MAE stockée
    (reconstruction |Δ| = 0 exigée, cf. diag_label_audit) ;
  * anciennes colonnes plefenêtre renommées DRAWDOWN_48H_* (+ MFE_48H) ;
    nouvelles Flag relatifs à la distance SL réelle (0.5 / 0.75) ;
  * contrôle physique : TP_FIRST ⇒ MAE_TRADE_R < 1.0 STRICTEMENT (barrière) ;
  * ambiguïté intrabougie dénombrée (N_TP_SL_SAME_BAR), jamais résolue.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

OHLC = {
    "BTCUSDT": ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
    "DOGEUSDT": ROOT / "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet",
}
JOBS = [  # (asset, old_dataset_dir, new_dataset_dir)
    ("BTCUSDT", "data/plan_dataset/train_v3_h576_tp15_20",
     "data/plan_dataset/train_v3_mae_trade_h576_tp15_20"),
    ("BTCUSDT", "data/plan_dataset/val_v3_h576_tp15_20",
     "data/plan_dataset/val_v3_mae_trade_h576_tp15_20"),
    ("DOGEUSDT", "data/plan_dataset/val_doge_h576_tp15_20",
     "data/plan_dataset/val_doge_mae_trade_h576_tp15_20"),
]

OLD_DROP = ["MFE", "MAE", "MAE_R", "TIME_TO_MAE",
            "FLAG_MAE_GT_2PCT", "FLAG_MAE_GT_2P5PCT", "FLAG_MAE_GT_3PCT"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def relabel(asset: str, old_dir: Path, new_dir: Path) -> dict:
    ohlc = pd.read_parquet(OHLC[asset], columns=["open", "high", "low", "close"])
    ts = ohlc.index.values.astype("datetime64[ns]")
    o, h, l = (ohlc[c].to_numpy(np.float64) for c in ("open", "high", "low"))
    plans = pd.read_parquet(old_dir / "plans.parquet")

    dts = pd.to_datetime(plans.decision_timestamp).values.astype("datetime64[ns]")
    ets = pd.to_datetime(plans.entry_timestamp).values.astype("datetime64[ns]")
    i_ent = np.searchsorted(ts, ets, side="left")
    ref = np.searchsorted(ts, dts, side="right") - 1
    assert (i_ent == ref + 1).all(), "entrée ≠ décision+1 : convention builder rompue"
    H = plans.horizon.to_numpy(np.int64)
    assert (H == 576).all(), "horizon inattendu dans un dataset v3"
    assert (i_ent + H < len(ts)).all(), "horizon incomplet : dataset corrompu"

    entry = plans.entry.to_numpy(np.float64)
    sl = plans.sl_pct.to_numpy(np.float64)
    ttp = plans.TIME_TO_TP.to_numpy(np.int64)
    tsl = plans.TIME_TO_SL.to_numpy(np.int64)
    y_tp = plans.Y_TP_FIRST.to_numpy(np.int64)
    y_sl = plans.Y_SL_FIRST.to_numpy(np.int64)
    old_mae = plans.MAE.to_numpy(np.float64)
    tp_pct = plans.tp_pct.to_numpy(np.float64)

    n = len(plans)
    mae_tr = np.empty(n); mfe_tr = np.empty(n); dd48 = np.empty(n)
    mfe48 = np.empty(n); t_mae_tr = np.empty(n, np.int64); t_dd = np.empty(n, np.int64)
    same_bar = np.empty(n, np.int64); rec_err = np.zeros(n)

    for k in range(n):
        i0 = i_ent[k]
        e = entry[k]
        hw, lw = h[i0:i0 + H[k]], l[i0:i0 + H[k]]
        adv = (e - lw) / e                    # LONG-only (SPOT)
        fav = (hw - e) / e
        full_mae, full_mfe = adv.max(), fav.max()
        rec_err[k] = abs(full_mae - old_mae[k])          # contrôle de convention
        k_end = (ttp[k] if y_tp[k] else (tsl[k] if y_sl[k] else H[k])) - 1
        a_tr = adv[:k_end + 1]
        mae_tr[k] = max(0.0, a_tr.max())
        mfe_tr[k] = max(0.0, fav[:k_end + 1].max())
        dd48[k] = max(0.0, full_mae); mfe48[k] = max(0.0, full_mfe)
        t_mae_tr[k] = int(np.argmax(a_tr)) + 1
        t_dd[k] = int(np.argmax(adv)) + 1
        hit_tp = (hw >= e * (1.0 + tp_pct[k]))     # TP en PRICE_PCT (contrat v3)
        hit_sl = (lw <= e * (1.0 - sl[k]))
        same_bar[k] = int((hit_tp[:k_end + 1] & hit_sl[:k_end + 1]).sum())

    max_rec_err = float(rec_err.max())
    assert max_rec_err < 1e-12, f"convention reconstructure rompue |ΔMAE|max={max_rec_err}"

    out = plans.copy()
    # contrôle physique (barrière) : TP_FIRST ⇒ pire excursion < 1.0 × SL
    tp_r_val = mae_tr[y_tp == 1] / sl[y_tp == 1]
    assert tp_r_val.size == 0 or tp_r_val.max() < 1.0, \
        f"TP_FIRST avec MAE_TRADE_R ≥ 1.0 : max={tp_r_val.max():.4f}"
    mae_tr_r = mae_tr / sl

    pos = [out.columns.get_loc(c) for c in OLD_DROP]
    out = out.drop(columns=OLD_DROP)
    insert = min(pos)
    new_cols = pd.DataFrame({
        "MFE_TRADE": mfe_tr, "MAE_TRADE": mae_tr, "MAE_TRADE_R": mae_tr_r,
        "TIME_TO_MAE_TRADE": t_mae_tr,
        "FLAG_MAE_TRADE_GT_2PCT": (mae_tr > 0.02).astype(np.int64),
        "FLAG_MAE_TRADE_GT_2P5PCT": (mae_tr > 0.025).astype(np.int64),
        "FLAG_MAE_TRADE_GT_3PCT": (mae_tr > 0.03).astype(np.int64),
        "FLAG_MAE_TRADE_R_GT_050": (mae_tr_r > 0.5).astype(np.int64),
        "FLAG_MAE_TRADE_R_GT_075": (mae_tr_r > 0.75).astype(np.int64),
        "N_TP_SL_SAME_BAR": same_bar,
        "MFE_48H": mfe48, "DRAWDOWN_48H": dd48, "DRAWDOWN_48H_R": dd48 / sl,
        "TIME_TO_DRAWDOWN_48H": t_dd,
        "FLAG_DRAWDOWN_48H_GT_2PCT": (dd48 > 0.02).astype(np.int64),
        "FLAG_DRAWDOWN_48H_GT_2P5PCT": (dd48 > 0.025).astype(np.int64),
        "FLAG_DRAWDOWN_48H_GT_3PCT": (dd48 > 0.03).astype(np.int64),
    }, index=out.index)
    out = pd.concat([out.iloc[:, :insert], new_cols, out.iloc[:, insert:]], axis=1)

    # invariants : plans/labels/timestamps identiques
    for col in ("decision_timestamp", "entry_timestamp", "exit_price", "NET_RETURN",
                "Y_WIN", "Y_TP_FIRST", "Y_SL_FIRST", "TIMEOUT", "plan_id", "state_id"):
        assert out[col].equals(plans[col]), f"colonne protégée modifiée : {col}"

    new_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old_dir / "states.parquet", new_dir / "states.parquet")
    out.to_parquet(new_dir / "plans.parquet", index=False)

    # manifest = ancien + provenance relabel + nouveaux sha (états inchangés)
    man = json.loads((old_dir / "manifest.json").read_text())
    ss, ps = sha256_file(new_dir / "states.parquet"), sha256_file(new_dir / "plans.parquet")
    assert ss == man["states_sha256"], "states.parquet a changé : interdit"
    man.update({
        "relabel": ("Phase 1B mandat 2026-11-05 : MAE/MFE censurés à la sortie "
                    "effective (compute_plan_outcomes fix + tests "
                    "tests/unit/offline/test_mae_trade_censoring.py) ; plans/états/"
                    "timestamps/outcomes IDENTIQUES ; MAE recalculées depuis les "
                    "OHLC, convention contrôlée |ΔMAE|max<1e-12"),
        "parent_dataset_dir": str(old_dir), "parent_plans_sha256": man["plans_sha256"],
        "parent_states_sha256": man["states_sha256"],
        "plans_sha256": ps, "states_sha256": ss,
        "outcome_function_sha256": hashlib.sha256(
            inspect.getsource(
                __import__("adan_trading_bot.offline.labeler_mfe_mae",
                           fromlist=["compute_plan_outcomes"]).compute_plan_outcomes
            ).encode()).hexdigest(),
    })
    (new_dir / "manifest.json").write_text(json.dumps(man, indent=1))

    stats = {"n": n, "max_rec_err": max_rec_err,
             "tp_first_max_mae_trade_r": float(tp_r_val.max()) if tp_r_val.size else None,
             "flag_mae_trade_gt_2p5_rate": float((mae_tr > 0.025).mean()),
             "flag_dd48_gt_2p5_rate_old": float(plans.FLAG_MAE_GT_2P5PCT.mean()),
             "flag_mae_trade_r_gt_075_rate": float((mae_tr_r > 0.75).mean()),
             "n_tp_sl_same_bar_total": int(same_bar.sum()),
             "plans_sha256": ps, "states_sha256": ss}
    dist = {}
    for issue, m in (("TP_FIRST", y_tp == 1), ("SL_FIRST", y_sl == 1),
                     ("TIMEOUT", (1 - y_tp - y_sl) == 1)):
        r_ = mae_tr[m] / sl[m]
        dist[issue] = {"n": int(m.sum()),
                       "mae_trade_r_q10/50/90": [float(np.quantile(r_, .1)),
                                                 float(np.quantile(r_, .5)),
                                                 float(np.quantile(r_, .9))]}
    stats["distribution"] = dist
    return stats


def main() -> None:
    out_all = {}
    for asset, old, new in JOBS:
        s = relabel(asset, Path(old), Path(new))
        out_all[f"{asset}:{new.split('/')[-1]}"] = s
        d = s["distribution"]
        print(f"\n=== {new} (n={s['n']}, |ΔMAE|max={s['max_rec_err']:.1e}, "
              f"ties={s['n_tp_sl_same_bar_total']})")
        for issue, v in d.items():
            print(f"  {issue:>8}: MAE_TRADE_R q10/50/90="
                  f"[{v['mae_trade_r_q10/50/90'][0]:.3f},{v['mae_trade_r_q10/50/90'][1]:.3f},"
                  f"{v['mae_trade_r_q10/50/90'][2]:.3f}]")
        print(f"  flag MAE_TRADE>2.5% : {100*s['flag_mae_trade_gt_2p5_rate']:.1f}% "
              f"(ancien DD48 : {100*s['flag_dd48_gt_2p5_rate_old']:.1f}%) | "
              f"MAE_TRADE_R>0.75 : {100*s['flag_mae_trade_r_gt_075_rate']:.1f}% | "
              f"TP_FIRST max MAE_TRADE_R = {s['tp_first_max_mae_trade_r']:.4f} (<1.0)")
        out_all[f"{asset}:{new.split('/')[-1]}"]["plans_parquet"] = new + "/plans.parquet"
    out_p = ROOT / "data/observability/relabel_mae_trade.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_all, indent=1))
    print(f"\nJSON -> {out_p}")


if __name__ == "__main__":
    sys.exit(main())
