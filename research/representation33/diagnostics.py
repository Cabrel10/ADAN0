"""Secondary checks. No sweep is used to select or promote a live strategy."""

import numpy as np
import pandas as pd

from dataset import load
from replay import INITIAL
from settings import OUT
from study import admissible, gates, periods, run


def sensitivity(data):
    full = np.load(OUT / "score_daily.npy")
    orig = np.load(OUT / "score.npy")
    same = np.isfinite(orig)
    assert np.array_equal(orig[same], full[same])
    btc = pd.read_csv(OUT / "BTC_trades.csv")
    dates = data.days.get_indexer(pd.to_datetime(btc.entry_utc).dt.normalize())
    btc["E48_completed"] = full[dates, 0]
    btc.to_csv(OUT / "BTC_decomposition.csv", index=False)
    print("scores with closed daily", btc.E48_completed.notna().sum())
    print(
        btc.nlargest(1, "profit")[
            ["entry_utc", "net_pct", "profit", "E48_completed", "regime", "hours"]
        ]
        .round(4)
        .to_string(index=False)
    )
    orders = admissible(data, True)
    for name, gate in gates(data, full)[0].items():
        stats = run(data, True, orders, 61, len(data.days), gate=gate).stats
        print(name, "repaired scores", stats["capital"], stats["n"], stats["dd"])
    rows = []
    for btc in (True, False):
        orders = admissible(data, btc)
        baseline = run(data, btc, orders, 61, len(data.days))
        t = baseline.trades
        for rt in (0.24, 0.44, 0.60, 0.80):
            fee = rt / 200 - 0.0002
            locked = INITIAL + sum(
                t.quantity * (t.sale * (1 - fee) - t.entry * (1 + fee))
            )
            trial = run(data, btc, orders, 61, len(data.days), rt=rt)
            ids = np.flatnonzero(baseline.decisions != trial.decisions)
            rows.append(
                {
                    "asset": "BTC" if btc else "Multi",
                    "rt": rt,
                    "locked": locked,
                    "capital": trial.stats["capital"],
                    "first_different": str(data.days[61 + ids[0]].date())
                    if len(ids) > 0
                    else "same",
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "friction.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def stress(data, early):
    base = admissible(data, False)
    rows = []
    for window, (start, end) in periods(data, early).items():
        for distance in (0.04, 0.025):
            for slots in (1, 2):
                for rate in (0.24, 0.44, 0.60, 0.80):
                    trial = run(
                        data,
                        False,
                        base,
                        start,
                        end,
                        split=True,
                        slots=slots,
                        sl=distance,
                        rt=rate,
                    )
                    rows.append(
                        dict(
                            window=window,
                            distance=distance,
                            slots=slots,
                            rt=rate,
                            **trial.stats,
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("early_slots.csv" if early else "slots.csv"), index=False)
    print(
        df.query("slots==2 and distance==.025 and (rt==.44 or window=='full')")[
            ["window", "rt", "capital", "n", "dd", "monthly", "both"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    import sys

    early = "--early" in sys.argv
    d = load(early)
    if not early:
        sensitivity(d)
    stress(d, early)
    print("DONE")
