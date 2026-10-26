"""Contract tests for the phase-conditional scan in scripts/auto/pipeline.py.

The scan is the only gate that can authorise a policy, so it must (a) run on a
plain frame without shape errors and (b) actually detect an injected edge. Both
are checked on a synthetic frame with a known, deterministic answer.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_pipeline():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'auto' / 'pipeline.py'
    spec = importlib.util.spec_from_file_location('adan_pipeline_scan', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def pipeline():
    return _load_pipeline()


def _frame(edge_phase: int = 1) -> pd.DataFrame:
    """120 independent states, 4 cells each, 2 plans per state-cell.

    Phase ``edge_phase`` wins +2R in every cell; all other phases lose -1R.
    The phase-pooled mean is 0, so the phase excess is exactly +2R.
    """
    rows = []
    for state in range(120):
        phase = state % 3 + 1
        day = pd.Timestamp('2022-01-01') + pd.Timedelta(days=state % 20)
        value = 2.0 if phase == edge_phase else -1.0
        for tp_r in (1.5, 3.5):
            for horizon in (48, 288):
                for plan in range(2):
                    rows.append({
                        'state_id': f's{state}', 'day': day, 'phase': phase,
                        'tp_r': tp_r, 'horizon': horizon, 'sl_bucket': '[0.018, 0.022)',
                        'net': value, 'NET_RETURN': value,
                        'Y_TP_FIRST': int(value > 0), 'Y_SL_FIRST': int(value < 0),
                        'TIMEOUT': 0, 'Y_WIN': int(value > 0),
                    })
    return pd.DataFrame(rows)


def test_scan_detects_injected_edge(pipeline, monkeypatch):
    monkeypatch.setitem(pipeline.CONFIG, 'scan_bootstrap', 200)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_permutations', 40)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_min_states', 20)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_min_plans', 20)
    frame = _frame()

    report = pipeline._scan_split(frame, label='synthetic', value='net')
    assert report['cells'] == 12
    assert report['eligible_cells'] == 12
    assert report['passing_cells'] == 4  # one per (tp, horizon) cell
    assert all(row['excess'] > 1.9 for row in report['top'][:4])

    null = pipeline._permutation_null(frame, 'net', 2.0)
    assert null['permutations'] == 40
    assert 0.0 < null['p_value'] <= 0.1
    assert null['null_max_quantile_95'] < 2.0


def test_scan_without_edge_passes_nothing(pipeline, monkeypatch):
    monkeypatch.setitem(pipeline.CONFIG, 'scan_bootstrap', 200)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_permutations', 40)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_min_states', 20)
    monkeypatch.setitem(pipeline.CONFIG, 'scan_min_plans', 20)
    frame = _frame(edge_phase=-1)  # every phase has the same -1R payoff

    report = pipeline._scan_split(frame, label='synthetic', value='net')
    assert report['eligible_cells'] == 12
    assert report['passing_cells'] == 0

    # The permutation helper must not raise when no cell ever wins.
    null = pipeline._permutation_null(frame, 'net', 0.0)
    assert null['p_value'] == 1.0
