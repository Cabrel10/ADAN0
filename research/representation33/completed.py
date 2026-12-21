"""BTC sensitivity after restoring official bars. Shuffle seven valid days at a time."""

import numpy as np
import pandas as pd

from dataset import load
from settings import OUT
from study import admissible, gates, run


def check_completed():
    d = load()
    flag, ok = gates(d, np.load(OUT / "score_daily.npy"))
    s = flag["S1"]
    o = admissible(d, True)

    def simulate(g):
        return run(d, True, o, 61, len(d.days), gate=g).stats

    base = simulate(s)
    valid = np.flatnonzero(ok[61:, 0]) + 61
    chunks = np.array_split(s[valid, 0][: len(valid) // 7 * 7], len(valid) // 7)
    ctrl = []
    for i in range(33000, 33100):
        gate = s.copy()
        rng = np.random.default_rng(i)
        gate[valid[: len(chunks) * 7], 0] = np.concatenate(
            [chunks[j] for j in rng.permutation(len(chunks))]
        )
        assert gate[:, 0].sum() == s[:, 0].sum()
        ctrl.append(dict(seed=i, **simulate(gate)))
    v = pd.DataFrame(ctrl)
    v.to_csv(OUT / "BTC_completed_placebo.csv", index=False)
    print(
        "sensitivity BTC fixed calendar observed veto",
        base["capital"],
        "median",
        v.capital.median(),
        "beaten",
        sum(v.capital < base["capital"] - 1e-10),
    )
    assert np.isclose(base["capital"], 29.965317743272795)
    assert sum(v.capital < base["capital"] - 1e-10) == 15


if __name__ == "__main__":
    check_completed()
