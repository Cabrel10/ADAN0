"""Single canonical completed-hour ATR source shared by snapshot and labeler.

Retains GATE1 arithmetic SMA14/TR/lag1. Initial TR after a missing previous
close is H-L (GATE1 bootstrap convention); its provenance explicitly records
that bootstrap. Four-hour ATR is deliberately NOT implemented or certified.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

ATR_DEFINITION = "systemone-1h-sma14-tr-lag1-v1"


@dataclass(frozen=True)
class ATRHour:
    start: pd.Timestamp
    high: float
    low: float
    close: float
    previous_close: float
    true_range: float
    bootstrap: bool


@dataclass(frozen=True)
class ATR1hObservation:
    value: float
    fraction: float
    available: bool
    available_at: pd.Timestamp | None
    source_hours: tuple[ATRHour, ...]
    unit: str = "quote_price"
    fraction_unit: str = "fraction_ATR_div_close_t"
    lag_containers: int = 1
    definition: str = ATR_DEFINITION
    reason: str = ""


class CanonicalATR1h:
    def __init__(self, values, ids, candles):
        self.values, self.ids, self.candles = values, ids, candles
        # The hourly provenance tuple depends ONLY on hour_id, while close (and
        # therefore `fraction`) changes per 5m bar. Rebuilding 14 dataclasses via
        # iterrows() cost ~2 ms per observation; cache by hour and read contiguous
        # arrays instead. Purely a speed change: same values, same provenance.
        self._id_min = int(candles.index[0])
        self._id_max = int(candles.index[-1])
        self._size = len(candles)
        self._h = candles["h"].to_numpy(np.float64)
        self._l = candles["l"].to_numpy(np.float64)
        self._c = candles["c"].to_numpy(np.float64)
        self._prev_c = candles["prev_c"].to_numpy(np.float64)
        self._tr = candles["tr"].to_numpy(np.float64)
        self._bootstrap = candles["bootstrap"].to_numpy(bool)
        self._hours_cache: dict[int, tuple[ATRHour, ...]] = {}

    def _provenance(self, hour_id: int) -> tuple[ATRHour, ...]:
        cached = self._hours_cache.get(hour_id)
        if cached is not None:
            return cached
        start = hour_id - 14 - self._id_min
        stop = hour_id - 1 - self._id_min
        if start < 0 or stop >= self._size or stop < start + 13:
            raise ValueError("Canonical ATR provenance must have 14 source hours")
        hours = tuple(
            ATRHour(pd.Timestamp(hour_id_ * 3600 * 10**9),
                    float(self._h[j]), float(self._l[j]), float(self._c[j]),
                    float(self._prev_c[j]), float(self._tr[j]), bool(self._bootstrap[j]))
            for hour_id_, j in zip(range(hour_id - 14, hour_id), range(start, stop + 1))
        )
        self._hours_cache[hour_id] = hours
        return hours

    def observation(self, i, close):
        hour_id = int(self.ids[i])
        value = float(self.values[i])
        valid = bool(np.isfinite(value) and np.isfinite(close) and close > 0)
        hours = ()
        if valid:
            hours = self._provenance(hour_id)
        return ATR1hObservation(value, value / close if valid else float("nan"), valid,
                                pd.Timestamp(hour_id * 3600 * 10**9) if valid else None,
                                hours, reason="" if valid else "warmup_or_incomplete_invalid_hour_or_price")


def canonical_atr_1h(b):
    """Aggregate UTC/open-timestamp 5m bars; never use a running container.

    Count alone is insufficient: every hour must have 12 unique grid-aligned,
    finite, coherent OHLCV bars. Missing/invalid hours reset SMA14 warmup.
    """
    ts = b.ts.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    if b.n == 0 or b.ts.hasnans or (np.diff(ts) <= 0).any():
        raise ValueError("ATR source requires nonempty unique ordered timestamps")
    ids = ts // (3600 * 10**9)
    finite = np.isfinite(np.column_stack([b.o, b.h, b.l, b.c, b.v])).all(axis=1)
    valid = (finite & (b.o > 0) & (b.l > 0) & (b.c > 0) & (b.v >= 0)
             & (b.h >= np.maximum(b.o, b.c)) & (b.l <= np.minimum(b.o, b.c))
             & (ts % (300 * 10**9) == 0))
    bars = pd.DataFrame({"id": ids, "h": b.h, "l": b.l, "c": b.c, "valid": valid})
    candles = bars.groupby("id").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"),
                                      count=("c", "count"), valid=("valid", "all"))
    candles = candles.reindex(np.arange(ids.min(), ids.max() + 1))
    complete = candles['count'].eq(12) & candles['valid'].eq(True)
    candles.loc[~complete, ['h', 'l', 'c']] = np.nan
    candles['prev_c'] = candles.c.shift(1)
    candles['bootstrap'] = complete & candles.prev_c.isna()
    tr = pd.concat([candles.h - candles.l, (candles.h - candles.prev_c).abs(),
                    (candles.l - candles.prev_c).abs()], axis=1).max(axis=1)
    tr[~complete] = np.nan
    candles['tr'] = tr
    atr = tr.rolling(14, min_periods=14).mean().shift(1)
    return CanonicalATR1h(atr.reindex(ids).to_numpy(), ids, candles)


def compute_true_atr_1h(b):
    """Public labeler-compatible API; single runtime implementation."""
    return canonical_atr_1h(b).values
