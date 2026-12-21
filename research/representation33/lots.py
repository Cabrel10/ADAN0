"""Independent sizing sensitivity. Today's public filters are not historical rules."""

import json

import numpy as np
import pandas as pd

from dataset import load
from settings import OUT
from study import admissible, run


def rounded():
    snap = OUT / "spot-check.json"
    if not snap.exists():
        snap = OUT / "spot.json"
    spot = json.loads(snap.read_text())
    data = load()
    rules = []
    for s in data.names:
        p = spot["symbols"][s]
        f = {v["filterType"]: v for v in p["filters"]}
        lot = f["LOT_SIZE"]
        market = f.get("MARKET_LOT_SIZE", lot)
        step = max(float(lot["stepSize"]), float(market["stepSize"]))
        maxqty = min(
            float(j["maxQty"]) for j in (lot, market) if float(j["maxQty"]) > 0
        )
        minqty = max(float(j["minQty"]) for j in (lot, market))
        minimum = float(
            f.get("NOTIONAL", f.get("MIN_NOTIONAL", {})).get("minNotional", 0)
        )
        rules.append((s, p["status"], step, minimum, maxqty, minqty))
    df = pd.DataFrame(
        rules, columns=["asset", "status", "step", "minimum", "maxqty", "minqty"]
    )
    df.to_csv(OUT / "lot_rules.csv", index=False)
    print(df.to_string(index=False))
    reported = []
    for btc in [True, False]:
        orders = admissible(data, btc)
        for rt in (0.24, 0.44, 0.60, 0.80):
            trial = run(
                data,
                btc,
                orders,
                61,
                len(orders),
                rt=rt,
                rules=df[["step", "minimum", "maxqty"]].to_numpy(),
            )
            t = trial.trades
            m = df.iloc[t.symbol.astype(int)].reset_index(drop=True)
            assert (t.quantity >= m.minqty - 1.0e-10).all() and (
                t.quantity <= m.maxqty
            ).all()
            units = t.quantity / m.step
            assert np.allclose(units, units.round(), rtol=0, atol=1e-5)
            assert (t.quantity * t.entry >= 11 - 1.0e-8).all()
            # Testing only mechanical lot sizes. Never remove inactive symbols ex post.
            reported.append(
                dict(
                    name="BTC" if btc else "Multi",
                    rt=rt,
                    **trial.stats,
                    halted_today=(m.status != "TRADING").sum(),
                    small_sale=(t.quantity * t.sale < m.minimum).sum(),
                    min_buy=(t.quantity * t.entry).min(),
                    small_exit=(t.quantity * t.sale < 11).sum(),
                )
            )
    z = pd.DataFrame(reported)
    print(
        z[
            [
                "name",
                "rt",
                "capital",
                "n",
                "dd",
                "halted_today",
                "small_sale",
                "min_buy",
                "small_exit",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    z.to_csv(OUT / "lots.csv", index=False)
    print("DONE")


if __name__ == "__main__":
    rounded()
