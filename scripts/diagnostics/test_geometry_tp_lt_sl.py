#!/usr/bin/env python3
"""TEST GÉOMÉTRIE TP < SL (décision utilisateur 2026-11-06) — lecture seule.

MISSION 1 : cellules = filtres sur les plans v3 RELABELÉS (tps 1.5/2.0 % × sl
grid {2.0, 2.5} ±0.1 %) — Y_TP_FIRST/Y_SL_FIRST/TIMEOUT h576 DÉJÀ labelisés dans
le dataset (aucun re-labelling, aucun rebuild, aucun fichier existant modifié).
Équivalence val_tp15_sl20_h576 etc. = tables filtrées écrites dans de NOUVEAUX
répertoires data/observability/geometry_cells/.
MISSION 2 : base rates par (géométrie × actif × année 2022/2023).
MISSION 3 : verdict binaire vs break-even p = (SL%+cost)/(TP%+SL%).
Artéfact : data/observability/geometry_inverse_test.json
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = {'BTC': ROOT / 'data/plan_dataset/val_v3_mae_trade_h576_tp15_20',
          'DOGE': ROOT / 'data/plan_dataset/val_doge_mae_trade_h576_tp15_20'}
GEOMS = {'tp15_sl20': (0.015, 0.020), 'tp15_sl25': (0.015, 0.025),
         'tp20_sl20': (0.020, 0.020), 'tp20_sl25': (0.020, 0.025)}
YEARS = (2022, 2023)
TOL = 0.001
COSTS = (0.005, 0.002)


def main():
    out = {'mission1_filter': 'plans v3 relabelés, geometry ±0.001 (lecture seule, h576 labels déjà produits)',
           'rows': []}
    cells_dir = ROOT / 'data/observability/geometry_cells'
    cells_dir.mkdir(parents=True, exist_ok=True)
    hits005 = hits002 = 0
    for asset, d in SPLITS.items():
        pl = pd.read_parquet(d / 'plans.parquet', columns=[
            'decision_timestamp', 'sl_pct', 'tp_pct', 'Y_TP_FIRST', 'Y_SL_FIRST',
            'TIMEOUT', 'state_id', 'NET_RETURN'])
        ts = pd.to_datetime(pl.decision_timestamp)
        for gname, (tp, sl) in GEOMS.items():
            m = ((pl.tp_pct - tp).abs() <= TOL) & ((pl.sl_pct - sl).abs() <= TOL)
            n_tot = int(m.sum())
            #mission1 : table filtrée (nouveau répertoire, lecture seule ailleurs)
            sub = pl[m]
            cell_dir = cells_dir / f'val_{gname}_h576_{asset.lower()}'
            if not (cell_dir / 'plans_filtered.parquet').exists():
                cell_dir.mkdir(parents=True, exist_ok=True)
                sub.to_parquet(cell_dir / 'plans_filtered.parquet', index=False)
            by_year = {}
            for yr in YEARS:
                my = m & (ts.dt.year == yr)
                p = pl[my]
                n = len(p)
                row = dict(asset=asset, geometry=gname, tp=tp, sl=sl, year=yr, n_plans=n,
                           n_states=int(p.state_id.nunique()) if n else 0,
                           n_days=int(pd.to_datetime(p.decision_timestamp).dt.date.nunique()) if n else 0)
                if n:
                    ytp, ysl, yto = p.Y_TP_FIRST.values, p.Y_SL_FIRST.values, p.TIMEOUT.values
                    tp_rate = float(ytp.mean()); sl_rate = float(ysl.mean()); to_rate = float(yto.mean())
                    den = tp_rate + sl_rate
                    wr = tp_rate / den if den > 0 else np.nan
                    row.update(tp_rate=tp_rate, sl_rate=sl_rate, timeout_rate=to_rate,
                               tp_over_tp_sl=wr, tp_over_tp_sl_pct=100 * wr)
                    for c in COSTS:
                        be = (sl + c) / (tp + sl)
                        key = f'break_even_{str(c).replace("0.", "0p")}'
                        row[key] = be
                        row[f'pass_{str(c).replace("0.", "0p")}'] = bool(wr > be + 0.03)
                        row[f'margin_{str(c).replace("0.", "0p")}'] = wr - be
                        if row[f'pass_{str(c).replace("0.", "0p")}']:
                            if c == 0.005: hits005 += 1
                            else: hits002 += 1
                    by_year[yr] = wr
                out['rows'].append(row)
    out['summary'] = dict(rows_passing_cost_0p005=hits005, rows_passing_cost_0p002=hits002,
                          total_rows=len(out['rows']))
    (ROOT / 'data/observability/geometry_inverse_test.json').write_text(
        json.dumps(out, indent=1, default=str))
    print(f"RESULT : {hits005}/16 passent à cost 0.005 | {hits002}/16 à 0.002")
    hdr = f"{'geom':>10} {'asset':>5} {'year':>5} {'n':>6} | {'TP%':>6} {'SL%':>6} {'TO%':>6} | {'TP/(TP+SL)':>10} {'BE005':>6} {'BE002':>6} | verdict005 verdict002"
    print(hdr)
    for r in out['rows']:
        if not r.get('n_plans'):
            print(f"{r['geometry']:>10} {r['asset']:>5} {r['year']:>5} {0:>6} | VIDE")
            continue
        print(f"{r['geometry']:>10} {r['asset']:>5} {r['year']:>5} {r['n_plans']:>6} | "
              f"{r['tp_rate']*100:6.2f} {r['sl_rate']*100:6.2f} {r['timeout_rate']*100:6.2f} | "
              f"{r['tp_over_tp_sl_pct']:10.2f} {r['break_even_0p005']*100:6.2f} {r['break_even_0p002']*100:6.2f} | "
              f"{'PASS' if r['pass_0p005'] else 'no':>8} {'PASS' if r['pass_0p002'] else 'no':>8}")


if __name__ == '__main__':
    main()
