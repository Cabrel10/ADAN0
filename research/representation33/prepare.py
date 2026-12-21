"""Build a frozen execution grid, with separate pre-2020 membership."""

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from acquire import archive
from dataset import DAYS, LIVE_START
from replay import DAY
from settings import ALPHA, OUT


def raw(files, days, *, early=False):
    parts = [pd.read_csv(p, header=None, usecols=[0, 1, 2, 3, 4, 7]) for p in files]
    frame = pd.concat(parts, ignore_index=True)
    frame.index = pd.to_datetime(frame.pop(0), unit="ms")
    timeline = pd.date_range(days[0], periods=len(days) * DAY, freq="5min")
    if early:
        # Quarantine ambiguous instants, never pick the more convenient print.
        aligned = frame.index.isin(timeline)
        duplicate = frame.index.duplicated(keep=False)
        if (
            not aligned.all()
            or duplicate.any()
            or not frame.index.is_monotonic_increasing
        ):
            print(
                "quarantine",
                files[0].name,
                "off-grid",
                sum(~aligned),
                "repeated",
                sum(duplicate),
                "ordered",
                frame.index.is_monotonic_increasing,
                flush=True,
            )
            frame = frame.loc[aligned & ~duplicate].sort_index()
    assert (
        frame.index.is_unique
        and frame.index.is_monotonic_increasing
        and frame.index.isin(timeline).all()
    )
    frame = frame.reindex(timeline)
    frame = frame.where(
        (frame[3] > 0)
        & (frame[2] >= frame[[1, 4]].max(axis=1))
        & (frame[3] <= frame[[1, 4]].min(axis=1))
        & (frame[7] >= 0)
    )
    return frame.to_numpy()


def snapshot():
    days = DAYS[LIVE_START - 61 :]
    files = {
        k.split("/")[-1]: digest
        for digest, k in (
            line.split() for line in (ALPHA / "hashes.txt").read_text().splitlines()
        )
    }
    with np.load(ALPHA / "base.npz", allow_pickle=False) as base:
        names = base["pairs"]
        assert np.array_equal(days.values, base["days"])
        pools = np.full((len(days), 15), -1)
        for d, mask in enumerate(np.isfinite(base["X"][:, :, 2])):
            pools[d, : mask.sum()] = np.flatnonzero(mask)
        values = np.empty((len(days) * DAY, len(names), 5))
        for j, s in enumerate(names):
            paths = sorted((ALPHA / "raw").glob(str(s) + "-5m-*.zip"))
            assert paths and all(
                hashlib.sha256(p.read_bytes()).hexdigest() == files[p.name]
                for p in paths
            )
            values[:, j] = raw(paths, days)
        for code, i in [("o", 0), ("l", 2), ("c", 3)]:
            assert np.array_equal(base[code], values[:, :, i], equal_nan=True)
    save("main", names, pools, values)
    np.save(OUT / "volume.npy", values[:, :, 4])


def save(tag, names, pools, values):
    np.savez(
        OUT / (tag + ".npz"),
        op=values[:, :, 0],
        high=values[:, :, 1],
        low=values[:, :, 2],
        close=values[:, :, 3],
        names=names,
        pools=pools,
    )
    print(
        tag, values.shape, "days >=5", np.sum((pools >= 0).sum(axis=1) >= 5), flush=True
    )


def historical():
    rows = json.loads((OUT / "months.json").read_text())
    assert all(len(code) == 64 or code == "absent" for _, _, code in rows)
    days = DAYS[:LIVE_START]
    available = sorted({s for s, m, c in rows if len(c) == 64})
    names = ["BTCUSDT"] + [s for s in available if s != "BTCUSDT"]
    shape = (len(days), len(names))
    eligible = np.zeros(shape, dtype=bool)
    volume = np.zeros(shape)
    for idx, s in enumerate(names):
        files = [archive(p, m) for p, m, c in rows if p == s and len(c) == 64]
        v = raw(files, days, early=True)
        close = v[:, 3].reshape(-1, DAY)
        eligible[:, idx] = (np.isfinite(close).sum(axis=1) >= 260) & np.isfinite(
            close[:, -1]
        )
        volume[:, idx] = np.nansum(v[:, 4].reshape(-1, DAY), axis=1)
    pools = np.full((len(days), 15), -1)
    for d in range(38, len(days)):
        ok = np.flatnonzero(eligible[d - 38 : d].all(axis=0) & (volume[d - 1] >= 1e6))
        top = ok[np.argsort(-volume[d - 30 : d, ok].sum(axis=0), kind="stable")[:15]]
        pools[d, : len(top)] = top
    keep = np.unique(np.r_[0, pools[pools >= 0]])
    remap = np.full(len(names) + 1, -1)
    remap[keep] = np.arange(len(keep))
    pools = remap[pools]
    names = np.array(names)[keep]
    values = np.empty((len(days) * DAY, len(names), 5))
    for j, s in enumerate(names):
        values[:, j] = raw(
            [archive(p, m) for p, m, c in rows if p == s and len(c) == 64],
            days,
            early=True,
        )
    save("early", names, pools, values)
    pd.DataFrame(np.append(names, "")[pools], index=days).to_csv(OUT / "membership.csv")


if __name__ == "__main__":
    if sys.argv[1] == "main":
        snapshot()
    elif sys.argv[1] == "early":
        historical()
    else:
        raise ValueError("main or early")
