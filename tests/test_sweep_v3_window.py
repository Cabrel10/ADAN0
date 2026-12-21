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
import v3_report  # noqa: E402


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


def test_boundary_decision_kill_stops_at_gymnasium_boundary():
    # A terminated Gymnasium episode cannot be stepped again to continue time.
    assert sweep._boundary_decision(True, visited_now=14_384,
                                    last_visited=-1) == "stop_terminal_kill"


def test_boundary_decision_no_progress_stops():
    # Une passe entière sans nouveau timestamp : boucle à vide, on sort.
    assert sweep._boundary_decision(False, visited_now=14_384,
                                    last_visited=14_384) == "stop_no_progress"
    assert sweep._boundary_decision(False, visited_now=0,
                                    last_visited=0) == "stop_no_progress"


def test_boundary_decision_truncation_stops():
    # Troncature qui n'est pas un kill : on publie la couverture réelle.
    assert sweep._boundary_decision(False, visited_now=25_000,
                                    last_visited=-1) == "stop_unrecoverable"


def test_timestamp_visits_keep_duplicate_and_portfolio_episode_ids():
    state = sweep._empty_rule()
    ts = 1_641_024_600_000_000_000
    assert sweep._record_timestamp_visit(state, ts, chunk=2, step=1) == 0
    state["portfolio_episode_id"] = 1
    assert sweep._record_timestamp_visit(state, ts, chunk=2, step=2) == 1
    assert state["timestamp_visit_counts"][ts] == 2
    assert state["repeated_timestamp_events"] == [{
        "chunk_id": 2,
        "timestamp_ns": ts,
        "visit_number": 2,
        "first_portfolio_episode_id": 0,
        "portfolio_episode_id": 1,
        "step": 2,
    }]


def test_c9_chronology_requires_complete_single_visit_counts():
    chunks = {
        str(i): {"rules": {
            name: {
                "timestamp_visit_counts": {"100": 1, "200": 1},
                "steps_including_replays": 2,
                "unique_bars": 2,
                "repeated_timestamp_events": [],
                "kill_events": [],
                "growth_check": {"n_kills": 0, "n_resets": 0},
            }
            for name in sweep.RULES
        }}
        for i in range(5)
    }
    assert v3_report._chronology_audit(chunks, list(range(5)))["PASS"]

    kill_row = chunks["1"]["rules"][sweep.RULES[0]]
    kill_row["growth_check"] = {"n_kills": 1, "n_resets": 1}
    kill_row["kill_events"] = [{
        "chunk_id": 1, "timestamp_ns": 100, "portfolio_episode_id": 0,
    }]
    assert v3_report._chronology_audit(chunks, list(range(5)))["PASS"]

    chunks["0"]["rules"][sweep.RULES[0]]["timestamp_visit_counts"]["100"] = 2
    chunks["0"]["rules"][sweep.RULES[0]]["repeated_timestamp_events"] = [
        {"timestamp_ns": 100, "chunk_id": 0, "portfolio_episode_id": 1}
    ]
    assert not v3_report._chronology_audit(chunks, list(range(5)))["PASS"]


def test_c9_chronology_rejects_legacy_coverage_without_timestamp_trace():
    chunks = {str(i): {"rules": {}} for i in range(5)}
    result = v3_report._chronology_audit(chunks, list(range(5)))
    assert not result["PASS"]
    assert len(result["missing_trace"]) == 5 * len(sweep.RULES)
