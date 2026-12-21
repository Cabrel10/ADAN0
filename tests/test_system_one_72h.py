import numpy as np

from scripts.training.train_system_one_72h import (
    HORIZON_BARS,
    _simulate_barrier,
    _uniqueness_weights,
)


def test_uniqueness_weights_discount_overlapping_events():
    weights = _uniqueness_weights(
        np.asarray([0, 2]), np.asarray([3, 5]), n_bars=6
    )

    np.testing.assert_allclose(weights, [0.75, 0.75])


def test_72h_labeler_uses_break_even_barrier_after_plus_one_r():
    size = HORIZON_BARS + 2
    opens = np.full(size, 100.0)
    highs = np.full(size, 100.2)
    lows = np.full(size, 99.8)
    closes = np.full(size, 100.0)
    highs[1] = 102.2
    closes[1] = 102.0
    opens[2] = 100.8
    lows[2] = 100.5
    gap_prefix = np.zeros(size, dtype=np.int32)

    result = _simulate_barrier(
        1, opens, highs, lows, closes, gap_prefix, sl_fraction=0.02
    )

    assert result is not None
    outcome, exit_pos, exit_price, mae = result
    assert outcome == 2
    assert exit_pos == 2
    assert np.isclose(exit_price, 100.6)
    assert np.isclose(mae, 0.002)


def test_72h_labeler_censors_a_missing_market_path():
    size = HORIZON_BARS + 2
    opens = np.full(size, 100.0)
    highs = np.full(size, 100.2)
    lows = np.full(size, 99.8)
    closes = np.full(size, 100.0)
    gap_prefix = np.zeros(size, dtype=np.int32)
    gap_prefix[5:] = 1

    result = _simulate_barrier(
        1, opens, highs, lows, closes, gap_prefix, sl_fraction=0.02
    )

    assert result is None
