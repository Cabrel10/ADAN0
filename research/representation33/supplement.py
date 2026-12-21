"""Independent sensitivity using only closed, checksum-verified BTC archive bars."""

import hashlib

import numpy as np
import pandas as pd
import requests

from settings import OUT


def get(interval, month):
    assert "2019-11" <= month <= "2021-12" and interval in ("1h", "4h")
    name = f"BTCUSDT-{interval}-{month}.zip"
    path = OUT / name
    if not path.exists():
        base = f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/{interval}/{name}"
        resp = requests.get(base, timeout=9)
        resp.raise_for_status()
        digest = requests.get(base + ".CHECKSUM", timeout=9)
        digest.raise_for_status()
        checksum = digest.text.split()[0]
        assert checksum == hashlib.sha256(resp.content).hexdigest()
        path.with_suffix(".sha").write_text(checksum)
        path.write_bytes(resp.content)
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == path.with_suffix(".sha").read_text()
    )
    table = pd.read_csv(path, header=None)
    table.index = pd.to_datetime(table[0], unit="ms")
    assert table.index.is_unique and (table.index.strftime("%Y-%m") == month).all()
    return table


def augment(x, data, ix):
    cache = {}
    for k, hour in [(1, 1), (2, 4)]:
        for row, slot in np.argwhere(~np.isfinite(x[:, 0, k]).all(axis=-1)):
            date = data.days[ix[row]]
            ts = date - pd.Timedelta(hours=int((10 - slot) * hour))
            key = (f"{hour}h", ts.strftime("%Y-%m"))
            if key not in cache:
                cache[key] = get(*key)
            bars = cache[key]
            if ts not in bars.index:
                continue
            o, h, l, c, close_time, v = bars.loc[ts, [1, 2, 3, 4, 6, 7]]
            assert pd.to_datetime(int(close_time), unit="ms") < date
            x[row, 0, k, slot] = [
                np.log(c / o),
                np.log(h / l),
                np.log(h / c),
                np.log(c / l),
                (c - l) / max(h - l, 1.0e-10),
                np.log1p(v),
            ]
    print("additional official months", len(cache))
