"""Input dates always refer to UTC. Outcome prices never enter the ranking."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from replay import DAY
from settings import ALPHA, OLD, OUT

DAYS = pd.date_range("2018-01-01", "2021-12-31")
LIVE_START = DAYS.get_loc("2020-01-01")


@dataclass
class Market:
    names: np.ndarray
    days: pd.DatetimeIndex
    op: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    orders: np.ndarray
    corr: np.ndarray
    btc_up: np.ndarray
    btc_down: np.ndarray
    returns: np.ndarray


def candidates(logr, pool):
    if len(pool) < 5:
        return []
    z = logr[:, pool]
    if np.median(z, axis=1)[-7:].sum() <= 0:
        return []
    rank = {}
    for j, s in enumerate(pool):
        u = z[:, j]
        m = np.median(np.delete(z, j, axis=1), axis=1)
        if m[:30].var(ddof=1) <= 0:
            continue
        beta = np.cov(u[:30], m[:30])[0, 1] / m[:30].var(ddof=1)
        val = (u[-7:].sum() - beta * m[-7:].sum()) / max(1.0e-12, u[:30].std())
        if val > 0:
            rank[s] = val
    return sorted(rank, key=rank.get, reverse=True)


def load(early=False):
    path = OUT / ("early.npz" if early else "main.npz")
    with np.load(path, allow_pickle=False) as a:
        op, high, low, close, names, pools = [
            a[k] for k in ("op", "high", "low", "close", "names", "pools")
        ]
    days = DAYS[:LIVE_START] if early else DAYS[LIVE_START - 61 :]
    assert names[0] == "BTCUSDT" and op.shape == (DAY * len(days), len(names))
    daily = pd.read_csv(OLD / "btc_daily.csv", index_col=0, parse_dates=True).loc[days]
    assert daily.notna().all().all()
    up = (
        (daily["4"] > daily["2"].shift().rolling(20).max())
        .shift(1, fill_value=False)
        .to_numpy()
    )
    down = (
        (daily["4"] < daily["3"].shift().rolling(10).min())
        .shift(1, fill_value=False)
        .to_numpy()
    )
    r = np.diff(np.log(close[DAY - 1 :: DAY]), axis=0, prepend=np.nan)
    orders = np.full((len(days), 15), -1, dtype=np.int64)
    corr = np.full((len(days), len(names), len(names)), np.nan, dtype=np.float32)
    if not early:
        with np.load(ALPHA / "base.npz", allow_pickle=False) as base:
            x = base["X"]
    for d in range(38, len(days)):
        pool = pools[d, pools[d] >= 0]
        if not len(pool):
            continue
        assert np.isfinite(r[d - 37 : d, pool]).all()
        choices = candidates(r[d - 37 : d], pool)
        if not early:
            expected = sorted(
                [i for i in pool if x[d, i, 2] > 0 and x[d, i, 4] > 0],
                key=lambda i: -x[d, i, 2] / x[d, i, 3],
            )
            assert choices == expected
        orders[d, : len(choices)] = choices
        if choices:
            ok = np.flatnonzero(np.isfinite(r[d - 30 : d]).all(0))
            corr[d][np.ix_(ok, ok)] = np.corrcoef(r[d - 30 : d, ok].T)
    return Market(names, days, op, high, low, close, orders, corr, up, down, r)
