"""Single-date counterfactuals for BTC. No account writes, no re-optimization."""

import numpy as np
import pandas as pd

from dataset import load
from replay import DAY, DECISION
from settings import OLD, OUT
from study import admissible, run


def held_value(data, day, hours):
    start = day * DAY + 1
    end = start + hours * 12
    if end >= len(data.op) or not np.isfinite(data.op[start : end + 1, 0]).all():
        return np.nan
    buy = data.op[start, 0] * 1.0002
    stop = 0.96 * buy
    hit = np.flatnonzero(data.low[start:end, 0] <= stop)
    price = min(stop, data.op[start + hit[0], 0]) if len(hit) else data.op[end, 0]
    return 100 * (price * 0.9998 * 0.998 / (buy * 1.002) - 1)


def counterfactuals():
    data = load()
    prices = pd.read_csv(OLD / "btc_daily.csv", index_col=0, parse_dates=True).loc[
        data.days
    ]
    gap = (1 - prices["4"].shift(1) / prices["2"].shift(2).rolling(20).max()).to_numpy()
    a, b = 61, len(prices)
    orders = admissible(data, True)
    baseline = run(data, True, orders, a, b)
    rows = []
    for d in range(a, b):
        action = DECISION[baseline.decisions[d - a]]
        if action == "enter":
            continue
        diff = np.nan
        category = action
        if action == "no_signal":
            assert gap[d] >= -1e-12
            # A single change today. No subsequent trades are prescribed.
            variant = orders.copy()
            variant[d, 0] = 0
            trial = run(data, True, variant, a, b)
            action = DECISION[trial.decisions[d - a]]
            if action == "enter":
                diff = trial.stats["capital"] - baseline.stats["capital"]
                category = (
                    "near" if gap[d] <= 0.02 else "mid" if gap[d] <= 0.05 else "far"
                )
            else:
                category = "unavailable_" + action
        else:
            category = "breakout_" + action
        rows.append(
            {
                "date": data.days[d],
                "reason": category,
                "gap": gap[d],
                "delta": diff,
                "net48": held_value(data, d, 48),
                "net72": held_value(data, d, 72),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rejected.csv", index=False)
    tbl = df.groupby("reason").agg(
        days=("date", "size"),
        eligible=("delta", "count"),
        better=("delta", lambda x: sum(x > 1.0e-7)),
        mean_delta=("delta", "mean"),
        median_delta=("delta", "median"),
        n48=("net48", "count"),
        mean48=("net48", "mean"),
        n72=("net72", "count"),
        mean72=("net72", "mean"),
    )
    print(tbl.round(4).to_string())
    tbl.to_csv(OUT / "rejection_groups.csv")
    print("DONE")


if __name__ == "__main__":
    counterfactuals()
