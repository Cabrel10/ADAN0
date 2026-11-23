"""Verrouille la frontière de chunk du sweep v3 (bug de boucle du 23 nov).

L'env tronque à `step_in_chunk >= data_length - 1`, donc la dernière barre
n'est jamais stepée. Si la fenêtre attendue l'inclut, la couverture plafonne à
(n-1)/n et `_run_rule` ne peut jamais sortir.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))

import sweep_v3_full_val as sweep  # noqa: E402


def test_expected_window_excludes_unsteppable_last_bar():
    ts = np.arange(10, 20, dtype=np.int64)   # data_length = 10, start = 2
    win = sweep._expected_window(ts, start=2, data_length=10)
    # indices stepables : 2 .. 8 (la barre 9 est la barre de troncature)
    assert win.tolist() == [12, 13, 14, 15, 16, 17, 18]


def test_expected_window_matches_one_pass_count():
    ts = np.arange(49_952, dtype=np.int64)
    win = sweep._expected_window(ts, start=50, data_length=49_952)
    assert win.size == 49_901
    # 2 passes de 49 901 + 10 198 = 110 000 : l'ancien run tournait à vide.
    assert 2 * win.size + 10_198 == 110_000


def test_expected_window_rejects_empty_window():
    ts = np.arange(10, dtype=np.int64)
    with pytest.raises(ValueError):
        sweep._expected_window(ts, start=9, data_length=10)
    with pytest.raises(ValueError):
        sweep._expected_window(ts, start=-1, data_length=10)


def test_coverage_is_full_on_expected_window():
    ts = np.arange(100, 110, dtype=np.int64)
    win = sweep._expected_window(ts, start=0, data_length=10)
    cov = sweep._coverage(0, win, set(int(x) for x in win), win.size)
    assert cov["coverage_frac"] == 1.0
    assert cov["missing_expected_bars"] == 0
    assert cov["duplicate_visits"] == 0
