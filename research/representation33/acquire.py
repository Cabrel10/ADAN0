"""Public, bounded historical downloads. No keys, clients or order calls."""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import requests

from settings import ALPHA, OUT, STRUCTURE

CACHE = OUT / "raw"
STABLE = {
    "USDC",
    "USDS",
    "TUSD",
    "BUSD",
    "USDSB",
    "PAX",
    "DAI",
    "BIDR",
    "GBP",
    "TRY",
    "RUB",
    "EUR",
    "NGN",
    "AUD",
    "BKRW",
    "USDCB",
    "IDRT",
}


def inventory():
    for line in (ALPHA / "universe.log").read_text().splitlines():
        cols = line.split()
        if len(cols) != 4:
            continue
        pair, first, last, _ = cols
        if not re.fullmatch("[A-Z0-9]+USDT", pair) or pair[:-4] in STABLE:
            continue
        for year in (2018, 2019):
            for mo in range(1, 13):
                m = f"{year}-{mo:02d}"
                if first <= m <= last:
                    yield pair, m


def archive(pair, m):
    if not re.fullmatch("201[89]-[01][0-9]", m):
        raise ValueError(m)
    name = f"{pair}-5m-{m}.zip"
    return next(
        (
            p / name
            for p in (STRUCTURE / "raw", ALPHA / "raw", CACHE)
            if (p / name).is_file()
        ),
        CACHE / name,
    )


def fetch(item):
    pair, m = item
    path = archive(pair, m)
    url = f"https://data.binance.vision/data/spot/monthly/klines/{pair}/5m/{path.name}"
    for attempt in range(3):
        try:
            if not path.exists():
                response = requests.get(url, timeout=12)
                if response.status_code == 404:
                    return (pair, m, "absent")
                response.raise_for_status()
                data = response.content
                checksum = requests.get(url + ".CHECKSUM", timeout=12)
                checksum.raise_for_status()
                if hashlib.sha256(data).hexdigest() != checksum.text.split()[0]:
                    raise ValueError("checksum")
                path.write_bytes(data)
            with ZipFile(path) as z:
                assert (
                    len(z.infolist()) == 1
                    and z.infolist()[0].file_size < 5_000_000
                    and z.testzip() is None
                )
            return pair, m, hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError) as e:
            if attempt == 2:
                return pair, m, type(e).__name__
            time.sleep(1 + attempt)


def exchange():
    data = requests.get(
        "https://data-api.binance.vision/api/v3/exchangeInfo", timeout=20
    )
    data.raise_for_status()
    j = data.json()
    pairs = {
        x.split(",")[0] for x in (ALPHA / "rank.csv").read_text().splitlines()[1:16]
    }
    info = {
        s["symbol"]: {k: s[k] for k in ("status", "isSpotTradingAllowed", "filters")}
        for s in j["symbols"]
        if s["symbol"] in pairs
    }
    assert "BTCUSDT" in info
    (OUT / "spot.json").write_text(
        json.dumps({"time": j["serverTime"], "symbols": info}, indent=2)
    )
    print("Spot", sorted(info), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    from collections import Counter

    with ThreadPoolExecutor(3) as pool:
        files = list(inventory())
        print("inventory", len(files), len({p for p, m in files}), flush=True)
        rows = list(pool.map(fetch, files))
    (OUT / "months.json").write_text(json.dumps(rows))
    print(
        "archive anomalies", Counter(v for _, _, v in rows if len(v) != 64), flush=True
    )
    exchange()
