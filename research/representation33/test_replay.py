"""Offline regression tests. Synthetic invariants and replay reconciliation."""

import unittest

import numpy as np
import pandas as pd

from dataset import Market, load
from replay import DAY, INITIAL, size_for, tier
from settings import OUT
from study import admissible, gates, reproduce, run


def fixture(n=6):
    op = np.full((n * DAY, 2), 100.0)
    return Market(
        np.array(["BTC", "X"]),
        pd.date_range("2020-01-30", periods=n),
        op,
        op.copy(),
        op.copy(),
        op.copy(),
        np.full((n, 1), -1, dtype=np.int64),
        np.zeros((n, 2, 2), dtype=np.float32),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
        np.zeros((n, 2)),
    )


class Accounting(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(
            [tier(x) for x in (29.99, 30, 100, 300, 1000)], [0, 1, 2, 3, 4]
        )
        self.assertGreater(2 * 11, 0.65 * 30)
        self.assertAlmostEqual(size_for(30.0, 1, True, 0.0, 1.0, 0.0), 11.0)

    def test_no_forced_entries(self):
        m = fixture()
        t = run(m, False, m.orders, 0, 6)
        self.assertEqual(t.stats["n"], 0)
        self.assertTrue((t.curve == INITIAL).all())

    def test_stop_and_costs(self):
        m = fixture()
        m.orders[0, 0] = 0
        m.low[1, 0] = 90.0
        t = run(m, True, m.orders, 0, 6)
        self.assertEqual(t.trades.exit_code.tolist(), [6])
        self.assertAlmostEqual(
            t.stats["capital"],
            INITIAL + INITIAL * 0.70 * (0.96 * 0.9998 * 0.998 - 1.002),
        )

    def test_small_rejects_excess(self):
        self.assertGreater(0.65 * (1.002 - 0.96 * 0.9998 * 0.998), 0.02)
        self.assertLess(0.65 * (1.002 - 0.975 * 0.9998 * 0.998), 0.02)

    def test_closed_decision(self):
        m = fixture()
        m.orders[:, 0] = 0
        m.btc_down[1] = True
        t = run(m, True, m.orders, 0, 6)
        self.assertEqual(t.trades.exit_code.tolist(), [5, 7])
        self.assertEqual(t.decisions[1], 2)

    def test_no_future_in_gate(self):
        m = fixture(120)
        a = np.random.default_rng(33).normal(size=(120, 2))
        first = gates(m, a)[0]
        a[95:] = 10000
        m.returns[95:] = 10000
        second = gates(m, a)[0]
        for key in first:
            np.testing.assert_array_equal(first[key][:95], second[key][:95])

    def test_no_missing_scores_as_veto(self):
        m = fixture(100)
        v = np.ones((100, 2))
        v[-1] = np.nan
        flags, valid = gates(m, v)
        self.assertFalse(valid[-1].any())
        for b in flags.values():
            self.assertFalse(b[-1].any())


@unittest.skipUnless(
    (OUT / "main.npz").exists(), "run prepare.py main on the research host"
)
class Reproduction(unittest.TestCase):
    def test_four_ledgers(self):
        data = load()
        for name, btc in [("BTC", True), ("Multi", False)]:
            for rt in (0.44, 0.24):
                t = run(data, btc, admissible(data, btc), 61, len(data.days), rt=rt)
                reproduce(t, name, data, rt)
                self.assertLessEqual(t.stats["monthly"], 0.4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
