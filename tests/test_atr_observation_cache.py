"""The cached ATR provenance must be byte-for-byte the naive recomputation.

canonical_atr observation used to slice candles and build 14 ATRHour dataclasses
per call (~2 ms). It now caches the provenance by hour_id. This test compares the
fast path against the original logic on real TRAIN bars, so the speed change
cannot silently alter value, fraction, source_hours or availability.
"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from adan_trading_bot.data.canonical_atr import ATRHour
from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.offline.labeler_mfe_mae import PARQUET


def naive_observation(atr, i, close):
    """Exact pre-optimization implementation (kept as the oracle)."""
    hour_id = int(atr.ids[i])
    value = float(atr.values[i])
    valid = bool(np.isfinite(value) and np.isfinite(close) and close > 0)
    hours = ()
    if valid:
        records = atr.candles.loc[hour_id - 14:hour_id - 1]
        hours = tuple(ATRHour(pd.Timestamp(int(k) * 3600 * 10**9),
                              float(r.h), float(r.l), float(r.c), float(r.prev_c),
                              float(r.tr), bool(r.bootstrap)) for k, r in records.iterrows())
        if len(hours) != 14:
            raise ValueError("provenance")
    return value, value / close if valid else float("nan"), hours


@unittest.skipUnless(Path(PARQUET).exists(), "real BTCUSDT parquet unavailable")
class CachedObservationEquivalenceTest(unittest.TestCase):
    def test_real_train_sample_matches_naive_recomputation(self):
        raw = pd.read_parquet(PARQUET, columns=['open', 'high', 'low', 'close', 'volume'],
                              filters=[('timestamp', '>=', pd.Timestamp('2018-01-01')),
                                       ('timestamp', '<', pd.Timestamp('2018-01-06'))])
        b = NestedStateBuilder(raw.iloc[:1200])
        atr = b.canonical_atr_1h
        for i in (340, 341, 350, 400, 511, 700, 901, 1100, 1199):
            for _ in range(2):  # second call exercises the cache
                fast = atr.observation(i, b.c[i])
                value, fraction, hours = naive_observation(atr, i, b.c[i])
                np.testing.assert_allclose([fast.value], [value], rtol=0, atol=0, equal_nan=True)
                self.assertEqual(len(fast.source_hours), len(hours))
                for got, want in zip(fast.source_hours, hours):
                    self.assertEqual(got.start, want.start)
                    self.assertEqual(got.bootstrap, want.bootstrap)
                    np.testing.assert_allclose(
                        [got.high, got.low, got.close, got.previous_close, got.true_range],
                        [want.high, want.low, want.close, want.previous_close, want.true_range],
                        rtol=0, atol=0, equal_nan=True)
                if np.isfinite(fraction):
                    self.assertEqual(fast.fraction, fraction)
                else:
                    self.assertTrue(np.isnan(fast.fraction))


if __name__ == '__main__':
    unittest.main(verbosity=2)
