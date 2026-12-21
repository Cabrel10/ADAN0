"""Inference only, network E. The first head predicts a 48-hour trade return."""

from hashlib import sha256

import numpy as np
import pandas as pd
import torch
from torch import nn

from dataset import DAYS, LIVE_START, load
from replay import DAY
from settings import OLD, OUT, STRUCTURE


class FrozenE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(6, 16, batch_first=True)
        self.scale = nn.Parameter(torch.zeros(4, 16))
        self.att = nn.Sequential(nn.Linear(16, 12), nn.Tanh(), nn.Linear(12, 1))
        self.market = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 2))
        self.close = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        u = (
            self.encoder(x.reshape(-1, 10, 6))[1][-1].reshape(len(x), 4, 16)
            + self.scale
        )
        return self.market((self.att(u).softmax(1) * u).sum(1))[:, 0]


def tokens(data, volume, idx):
    parts = []
    for interval in (1, 12, 48, 288):

        def blocks(v, interval=interval):
            return v.reshape(-1, interval, v.shape[1])

        o = data.op[::interval]
        c = data.close[interval - 1 :: interval]
        h = blocks(data.high).max(1)
        l = blocks(data.low).min(1)
        q = blocks(volume).sum(1)
        recent = idx[:, None] * DAY // interval + np.arange(-10, 0)
        candles = np.stack(
            [
                np.log(c / o),
                np.log(h / l),
                np.log(h / c),
                np.log(c / l),
                (c - l) / np.maximum(h - l, 1e-10),
                np.log1p(q),
            ],
            axis=-1,
        )
        parts.append(candles[recent].transpose(0, 2, 1, 3))
    return np.stack(parts, axis=2).astype("f")


def restore_btc_days(x, data, ix):
    # Use daily bars downloaded and verified by R32. Do not patch intraday gaps.
    frames = []
    for p in sorted((OLD / "daily_btc").glob("*.zip")):
        assert (
            sha256(p.read_bytes()).hexdigest()
            == p.with_suffix(".sha").read_text().strip()
        )
        frames.append(pd.read_csv(p, header=None))
    bars = pd.concat(frames)
    bars.index = pd.to_datetime(bars[0], unit="ms")
    assert bars.index.equals(DAYS)
    o, h, l, c, q = bars.loc[data.days, [1, 2, 3, 4, 7]].values.T
    levels = np.stack(
        [
            np.log(c / o),
            np.log(h / l),
            np.log(h / c),
            np.log(c / l),
            (c - l) / np.maximum(h - l, 1e-10),
            np.log1p(q),
        ],
        axis=-1,
    )
    values = levels[ix[:, None] + np.arange(-10, 0)]
    daily = x[:, 0, 3]
    replace = ~np.isfinite(daily).all(axis=-1)
    daily[replace] = values[replace]


def predict():
    torch.set_num_threads(1)
    data = load()
    v = np.load(OUT / "volume.npy", allow_pickle=False)
    manifest = STRUCTURE / "representation31.0wWg" / "inputs.sha256"
    hashes = {f: d for d, f in (x.split() for x in manifest.read_text().splitlines())}
    for f in ("stats.npz", "E1729.pt", "E2718.pt", "pred.npz"):
        assert hashes[f] == sha256((STRUCTURE / f).read_bytes()).hexdigest()
    ix = np.arange(10, len(data.days))
    x = tokens(data, v, ix)
    ok = np.isfinite(x).all((2, 3, 4))
    original = ok.copy()
    restore_btc_days(x, data, ix)
    from supplement import augment

    augment(x, data, ix)
    ok = np.isfinite(x).all((2, 3, 4))
    st = np.load(STRUCTURE / "stats.npz", allow_pickle=False)
    batch = torch.from_numpy(((x[ok] - st["mu"]) / (st["sd"] + 1e-6)).clip(-6, 6))
    results = []
    record = np.load(STRUCTURE / "pred.npz", allow_pickle=False)
    t = record["z"][:, 0].astype(int)
    checks = (record["s"] == "BTC") & (t % DAY == 0)
    locations = t[checks] // DAY - (LIVE_START - 61)
    assert checks.sum() > 100
    for model in ("E1729", "E2718"):
        net = FrozenE()
        net.load_state_dict(
            torch.load(
                STRUCTURE / (model + ".pt"), map_location="cpu", weights_only=True
            )
        )
        net.eval()
        with torch.inference_mode():
            local = np.full(ok.shape, np.nan)
            local[ok] = torch.cat([net(b) for b in batch.split(512)]).numpy()
            out = np.full((len(data.days), len(data.names)), np.nan)
            out[ix] = local
            err = np.max(abs(out[locations, 0] - record[model][checks, 0]))
            print(model, "control observations", len(locations), "max difference", err)
            assert err < 2e-6
            results.append(out)
    score = np.mean(results, axis=0)
    np.save(OUT / "score_daily.npy", score)
    score[ix] = np.where(original, score[ix], np.nan)
    np.save(OUT / "score.npy", score)
    print("BTC available", ok[61 - 10 :, 0].sum(), "of", len(data.days) - 61)


if __name__ == "__main__":
    predict()
