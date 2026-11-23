"""Tests de l'endpoint r48 : causalité des conditions, définition du rendement."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))

import r48_endpoint_val as r48  # noqa: E402


def _frame(n=1200, seed=7):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    idx = pd.date_range("2021-06-01", periods=n, freq="5min")
    return pd.DataFrame({
        "open": close, "high": close * 1.002, "low": close * 0.998,
        "close": close,
    }, index=idx)


def test_r48_is_point_return_at_horizon():
    frame = _frame(1000)
    f = r48.build_features(frame)
    t = 400
    expected = frame["close"].iloc[t + r48.HORIZON] / frame["close"].iloc[t] - 1.0
    assert f.loc[f.index[t], "r48"] == pytest.approx(expected)
    assert f["r48"].iloc[-r48.HORIZON:].isna().all()


def test_conditions_have_no_lookahead():
    frame = _frame()
    base = r48.conditions(r48.build_features(frame))
    tampered = frame.copy()
    cut = len(frame) // 2
    tampered.iloc[cut:, tampered.columns.get_loc("close")] *= 1.5
    tampered.iloc[cut:, tampered.columns.get_loc("high")] *= 1.5
    tampered.iloc[cut:, tampered.columns.get_loc("low")] *= 1.5
    alt = r48.conditions(r48.build_features(tampered))
    for name in base:
        pd.testing.assert_series_equal(base[name].iloc[:cut], alt[name].iloc[:cut])


def test_range_pos_bounds_and_atr_ratio():
    f = r48.build_features(_frame())
    pos = f["range_pos_4h"].dropna()
    assert pos.between(-1e-9, 1 + 1e-9).all()
    assert f["drawdown_24h"].dropna().le(0).all()
    ratio = f["atr_ratio_1h_24h"].dropna()
    assert (ratio > 0).all()


def test_describe_flags_small_sample():
    out = r48.describe(pd.Series(np.linspace(-0.02, 0.02, 50)))
    assert out["n"] == 50 and out["insufficient"] is True
    big = r48.describe(pd.Series(np.linspace(-0.02, 0.02, 5000)))
    assert big["insufficient"] is False
    assert big["p_ge_+0.015"] == pytest.approx(np.mean(np.linspace(-0.02, 0.02, 5000) >= 0.015))
