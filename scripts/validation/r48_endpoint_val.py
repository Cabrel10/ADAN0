#!/usr/bin/env python
"""ADAN — endpoint trader : rendement à 48 h (r48), VAL 2022-2023.

Question du mandat : « si j'achète ici et je ne touche à rien pendant 48 h,
à combien je vends ? » Ce n'est ni le MFE ni le MAE : c'est un point,

    r48[t] = close[t + 576] / close[t] - 1

Mesuré naïvement sur toutes les barres 5m, puis conditionné par régime.
Lecture seule, aucune AUC, aucun IC, aucun bootstrap : des comptes bruts.

Règles :
  - conditions calculées uniquement avec l'information disponible à t
    (fenêtres glissantes se terminant à t) ;
  - entrées VAL seulement, et fenêtre de 48 h entièrement contenue dans VAL
    (donc dernières 576 barres de 2023 écartées : TEST reste scellé) ;
  - n < 1000 → « n insuffisant ».

Sorties : reports/adan_event_research/r48_endpoint_val.{json,md}
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "processed" / "BTCUSDT_binance" / "BTCUSDT_5m_featured.parquet"
OUT = REPO / "reports" / "adan_event_research"

HORIZON = 576                      # 48 h en barres 5m
VAL_LO = pd.Timestamp("2022-01-01")
VAL_HI = pd.Timestamp("2024-01-01")
MIN_N = 1000
THRESHOLDS = (0.015, 0.010, 0.005, 0.0)


def _rolling_pos(frame: pd.DataFrame, window: int) -> pd.Series:
    hi = frame["high"].rolling(window, min_periods=window).max()
    lo = frame["low"].rolling(window, min_periods=window).min()
    span = (hi - lo).replace(0.0, np.nan)
    return (frame["close"] - lo) / span


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Toutes les conditions sont causales : elles n'utilisent que t et avant."""
    f = pd.DataFrame(index=frame.index)
    close = frame["close"]
    f["ma200"] = close.rolling(200, min_periods=200).mean()
    f["range_pos_4h"] = _rolling_pos(frame, 48)
    f["range_pos_24h"] = _rolling_pos(frame, 288)
    f["drawdown_24h"] = close / close.rolling(288, min_periods=288).max() - 1.0

    prev_close = close.shift(1)
    tr = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - prev_close).abs(),
        (frame["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_1h = tr.rolling(12, min_periods=12).mean()
    atr_24h = tr.rolling(288, min_periods=288).mean()
    f["atr_ratio_1h_24h"] = atr_1h / atr_24h.replace(0.0, np.nan)

    f["bull"] = close > f["ma200"]
    f["bear"] = close < f["ma200"]
    f["r48"] = close.shift(-HORIZON) / close - 1.0
    return f


def conditions(f: pd.DataFrame) -> dict[str, pd.Series]:
    """A..J du mandat, plus les intersections G/H et quelques variantes utiles."""
    lo4, hi4 = f["range_pos_4h"] < 0.25, f["range_pos_4h"] > 0.75
    lo24, hi24 = f["range_pos_24h"] < 0.25, f["range_pos_24h"] > 0.75
    bull, bear = f["bull"].fillna(False), f["bear"].fillna(False)
    return {
        "A_bull": bull,
        "B_bear": bear,
        "C_range4h_bas": lo4,
        "D_range4h_haut": hi4,
        "E_range24h_bas": lo24,
        "F_range24h_haut": hi24,
        "G_range4h_bas_bull": lo4 & bull,
        "H_range24h_bas_bull": lo24 & bull,
        "I_drawdown24h_m3": f["drawdown_24h"] < -0.03,
        "J_compression": f["atr_ratio_1h_24h"] < 0.7,
        # variantes de lecture (mêmes données, pas de nouvelle hypothèse)
        "E_range24h_bas_bear": lo24 & bear,
        "G_range4h_bas_bear": lo4 & bear,
        "I_drawdown24h_m3_bull": (f["drawdown_24h"] < -0.03) & bull,
        "J_compression_bull": (f["atr_ratio_1h_24h"] < 0.7) & bull,
    }


def describe(r48: pd.Series) -> dict:
    x = r48.dropna().to_numpy(np.float64)
    n = int(x.size)
    if n == 0:
        return {"n": 0, "insufficient": True}
    out = {"n": n, "insufficient": bool(n < MIN_N)}
    for thr in THRESHOLDS:
        out[f"p_ge_{thr:+.3f}"] = float(np.mean(x >= thr))
    out.update({
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "q25": float(np.percentile(x, 25)),
        "q75": float(np.percentile(x, 75)),
        "std": float(np.std(x, ddof=1)) if n > 1 else 0.0,
    })
    return out


def _jsonify(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


def _pct(x, signed: bool = False) -> str:
    return f"{x*100:+.2f} %" if signed else f"{x*100:.2f} %"


def write_markdown(path: Path, naive: dict, table: list[dict], meta: dict) -> None:
    lines = [
        "# ADAN — endpoint 48 h (r48), VAL 2022-2023",
        "",
        f"Généré : {meta['generated_utc']}",
        "",
        "`r48[t] = close[t+576] / close[t] - 1` — point de sortie à 48 h, "
        "ni MFE ni MAE. Aucune AUC, aucun IC, aucun bootstrap.",
        "",
        f"Entrées VAL `{meta['val_lo']}` → `{meta['val_hi']}`, fenêtre 48 h "
        f"entièrement contenue dans VAL (dernières {HORIZON} barres écartées). "
        f"n < {MIN_N} = « n insuffisant ».",
        "",
        "## Naïf — toutes les barres",
        "",
        "| n | P(r48 ≥ +1,5 %) | P(r48 ≥ +1,0 %) | P(r48 ≥ +0,5 %) | P(r48 ≥ 0) | Moyenne | Médiane | q25 | q75 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {naive['n']} | {_pct(naive['p_ge_+0.015'])} | {_pct(naive['p_ge_+0.010'])} | "
        f"{_pct(naive['p_ge_+0.005'])} | {_pct(naive['p_ge_+0.000'])} | "
        f"{_pct(naive['mean'], True)} | {_pct(naive['median'], True)} | "
        f"{_pct(naive['q25'], True)} | {_pct(naive['q75'], True)} |",
        "",
        "## Tableau demandé",
        "",
        "| Condition | n | %r48 ≥ +1,5 % | %r48 ≥ 0 | Moyenne r48 | Médiane r48 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        d = row["stats"]
        if d["n"] == 0:
            continue
        if d["insufficient"]:
            lines.append(f"| {row['label']} | {d['n']} | n insuffisant | n insuffisant | n insuffisant | n insuffisant |")
        else:
            lines.append(
                f"| {row['label']} | {d['n']} | {_pct(d['p_ge_+0.015'])} | "
                f"{_pct(d['p_ge_+0.000'])} | {_pct(d['mean'], True)} | {_pct(d['median'], True)} |")
    lines += [
        "",
        "## Par année",
        "",
        "| Année | Condition | n | %r48 ≥ +1,5 % | %r48 ≥ 0 | Moyenne | Médiane |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for year, rows in meta["by_year"].items():
        for row in rows:
            d = row["stats"]
            if d["n"] == 0:
                continue
            if d["insufficient"]:
                lines.append(f"| {year} | {row['label']} | {d['n']} | n insuffisant | n insuffisant | n insuffisant | n insuffisant |")
            else:
                lines.append(
                    f"| {year} | {row['label']} | {d['n']} | {_pct(d['p_ge_+0.015'])} | "
                    f"{_pct(d['p_ge_+0.000'])} | {_pct(d['mean'], True)} | {_pct(d['median'], True)} |")
    lines += ["", "## Définitions", "",
              "- `MA200` : moyenne mobile 200 barres 5m, `bull` = close > MA200, `bear` = close < MA200.",
              "- `range_pos_4h` / `range_pos_24h` : (close − plus-bas) / (plus-haut − plus-bas) sur 48 / 288 barres.",
              "- `drawdown_24h` : close / plus-haut des closes sur 288 barres − 1.",
              "- `ATR_1h` / `ATR_24h` : moyenne du true range sur 12 / 288 barres 5m (même définition des deux côtés, ratio auto-cohérent).",
              "- Toutes les conditions n'utilisent que l'information ≤ t ; `r48` est la seule quantité future.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--min-n", type=int, default=MIN_N)
    args = ap.parse_args()

    frame = pd.read_parquet(DATA, columns=["open", "high", "low", "close"])
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise RuntimeError("clock 5m non unique ou non ordonnée")

    feats = build_features(frame)
    conds = conditions(feats)

    # Entrées VAL, sortie 48 h entièrement dans VAL.
    end_ok = feats.index + pd.Timedelta(minutes=5 * HORIZON)
    in_val = (feats.index >= VAL_LO) & (feats.index < VAL_HI) & (end_ok < VAL_HI)
    base = feats.loc[in_val]
    r48 = base["r48"]

    naive = describe(r48)
    table = [{"label": "Naïf (toutes barres)", "stats": naive}]
    for name, mask in conds.items():
        table.append({"label": name, "stats": describe(base.loc[mask.loc[in_val].fillna(False), "r48"])})

    by_year = {}
    for year in ("2022", "2023"):
        ylo, yhi = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{int(year)+1}-01-01")
        ymask = (base.index >= ylo) & (base.index < yhi)
        rows = [{"label": "Naïf (toutes barres)", "stats": describe(base.loc[ymask, "r48"])}]
        for name, mask in conds.items():
            m = mask.loc[in_val] & ymask
            rows.append({"label": name, "stats": describe(base.loc[m.fillna(False), "r48"])})
        by_year[year] = rows

    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "val_lo": str(VAL_LO), "val_hi": str(VAL_HI),
        "horizon_bars": HORIZON, "min_n": args.min_n,
        "by_year": by_year,
    }
    payload = {
        "generated_utc": meta["generated_utc"],
        "protocol": {"r48": "close[t+576]/close[t]-1", "val_lo": str(VAL_LO),
                     "val_hi": str(VAL_HI), "horizon_bars": HORIZON,
                     "min_n": args.min_n, "thresholds": list(THRESHOLDS),
                     "test_sealed": True},
        "naive": naive,
        "conditions": table,
        "by_year": {y: rows for y, rows in by_year.items()},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = args.out_dir / "r48_endpoint_val.json.tmp"
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True, default=_jsonify), encoding="utf-8")
    tmp.replace(args.out_dir / "r48_endpoint_val.json")
    write_markdown(args.out_dir / "r48_endpoint_val.md", naive, table, meta)

    print(f"NAIF n={naive['n']} P(+1.5%)={naive['p_ge_+0.015']*100:.2f}% "
          f"P(>=0)={naive['p_ge_+0.000']*100:.2f}% mean={naive['mean']*100:+.2f}% "
          f"median={naive['median']*100:+.2f}%", flush=True)
    print(f"{'condition':28s} {'n':>8s} {'P+1.5':>8s} {'P>=0':>8s} {'mean':>8s} {'median':>8s}", flush=True)
    for row in table[1:]:
        d = row["stats"]
        if d["n"] == 0:
            continue
        tag = "INSUF" if d["insufficient"] else ""
        print(f"{row['label']:28s} {d['n']:8d} {d['p_ge_+0.015']*100:7.2f}% "
              f"{d['p_ge_+0.000']*100:7.2f}% {d['mean']*100:+7.2f}% "
              f"{d['median']*100:+7.2f}% {tag}", flush=True)
    print(f"DONE {args.out_dir / 'r48_endpoint_val.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
