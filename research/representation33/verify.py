"""Final checks on local simulation outputs. Never imports live code."""

import numpy as np
import pandas as pd

from replay import INITIAL
from settings import OUT


def csv(name):
    return pd.read_csv(OUT / f"{name}.csv")


def check(name, results):
    tr = csv(f"{name}_trades")
    ctrl = csv(f"{name}_controls")
    base = results.query(
        'model == @name and rt==.44 and period=="full" and code=="S0"'
    ).iloc[0]
    assert np.isclose(tr.profit.sum() + INITIAL, base.capital)
    assert len(tr) == base.n
    assert np.isclose(tr.share_pct.sum(), 100.0)
    assert np.allclose(tr.cost / 1.002 * tr.net_pct / 100 * 1.002, tr.profit)
    assert (tr.net_trough <= tr.profit + 1e-8).all() and (
        tr.profit <= tr.net_peak + 1e-8
    ).all()
    decisions = csv(name + "_daily")
    assert len(decisions) == 731 and decisions.day.is_unique
    assert np.isclose(decisions.equity.iloc[-1], base.capital)
    assert sorted(ctrl[ctrl.control == "R32"].seed.tolist()) == list(
        range(32000, 32100)
    )
    assert sorted(ctrl[ctrl.control == "S4"].seed.tolist()) == list(range(33000, 33100))
    for model, ref in [("S0", "R32"), ("S1", "S4")]:
        x = results[
            (results.model == name)
            & (results.rt == 0.44)
            & (results.period == "full")
            & (results.code == model)
        ].iloc[0]
        group = ctrl[ctrl.control == ref]
        for metric in ["capital", "sharpe", "calmar", "dd"]:
            diff = (x[metric] - group[metric]) * (-1 if metric == "dd" else 1)
            assert diff.notna().all()
            yield {
                "asset": name,
                "model": model,
                "reference": ref,
                "metric": metric,
                "measured": x[metric],
                "reference_median": group[metric].median(),
                "beaten": int(sum(diff > 1e-10)),
                "equal": int(sum(abs(diff) <= 1e-10)),
            }
    for k in (1, 3, 5):
        ledger = csv(name + "_drop" + str(k))
        target = results[
            (results.model == name) & (results.code == "drop" + str(k))
        ].iloc[0]
        assert np.isclose(INITIAL + ledger.net.sum(), target.capital)
        assert len(ledger) == target.n
    for path in (OUT / "friction.csv",):
        costs = pd.read_csv(path)
        assert (np.diff(costs[costs.asset == name].sort_values("rt").locked) < 0).all()


def validate():
    r = csv("results")
    assert not r.duplicated(["model", "period", "code", "rt"]).any()
    comparisons = pd.DataFrame(
        [row for name in ("BTC", "Multi") for row in check(name, r)]
    )
    comparisons.to_csv(OUT / "comparisons.csv", index=False)
    print(comparisons.round(4).to_string(index=False))
    t = csv("small_2_0.025")
    both = []
    for x in t.itertuples():
        overlap = t[(t["first"] < x.first) & (t["last"] > x.first)]
        if len(overlap):
            assert (
                len(overlap) == 1 and x.symbol != overlap.iloc[0].symbol and x.tier == 1
            )
            both.append((x.first, x.last, x.net))
    assert len(both) == int(r.query("code=='small_2_0.025'").iloc[0].both)
    print("simultaneous", len(both), "incremental legs", both)
    for f in ["early_results", "early_slots", "slots", "results", "lots"]:
        frame = csv(f)
        assert np.isfinite(frame.capital).all()
        print(
            f,
            "monthly drawdown violations",
            sum(frame.monthly > 0.4),
            "worst monthly",
            round(frame.monthly.max(), 4),
        )
    print("BTC available", csv("BTC_decomposition").E48_completed.notna().sum())
    print("PASS")


if __name__ == "__main__":
    validate()
