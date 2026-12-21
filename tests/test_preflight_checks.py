"""Tests des portes §8 — CHAQUE porte est testée dans les DEUX sens.

Un vérificateur qui ne sait pas dire NON ne prouve rien : pour chaque porte,
un cas PASS (mesure conforme) et un CONTRÔLE NÉGATIF (artefact connu mauvais)
qui DOIT échouer. C'est l'exigence écrite dans dev.md §33.
"""
import math

import numpy as np
import pytest

from adan_trading_bot.evaluation.preflight_checks import (
    ENTER,
    EXIT,
    HOLD,
    WAIT,
    check_action_chain,
    check_action_masks,
    check_causality,
    check_chunk_coverage,
    check_enriched_state_evolution,
    check_growth_identity,
    check_holding_consistency,
    check_position_state,
    check_reward_accounting,
    check_selectivity_qualification,
    check_s1_coverage,
    check_training_gates,
    summarize,
)


def _mask(*idx):
    m = np.zeros(4, dtype=np.int8)
    for i in idx:
        m[i] = 1
    return m


# ---------------------------------------------------------------------------
# C1 — chaîne d'action
# ---------------------------------------------------------------------------
def _chain(validated=2, result="no_op", **kw):
    c = {"sampled": 2, "validated": validated, "routed": 2,
         "attempted": 2, "result": result}
    c.update(kw)
    return c


def test_c1_pass_valid_chains():
    rep = check_action_chain([_chain(0), _chain(1, "opened"),
                              _chain(2), _chain(3, "closed")])
    assert rep["PASS"] is True
    assert rep["missing"] == [] and rep["bad_validated"] == []


def test_c1_negative_missing_field():
    bad = _chain()
    del bad["routed"]
    rep = check_action_chain([_chain(), bad])
    assert rep["PASS"] is False
    assert rep["missing"]


def test_c1_negative_raw_box5_validated():
    # défaut pre-§3 : validated = −1 / 0 brut d'un Box5
    rep = check_action_chain([_chain(-1), _chain(0.35)])
    assert rep["PASS"] is False
    assert len(rep["bad_validated"]) == 2
    # un booléen n'est pas une intention sémantique
    assert check_action_chain([_chain(True)])["PASS"] is False
    # 2.0 reste une intention ENTIÈRE valide (float entier, pas tronqué)
    assert check_action_chain([_chain(2.0)])["PASS"] is True


def test_c1_kill_terminal_is_exempt_but_counted():
    """Un kill n'a pas de route : exempt des 5 champs mais COMPTÉ (jamais
    silencieux)."""
    rep = check_action_chain([_chain(), {"result": "kill_switch_terminal"}])
    assert rep["PASS"] is True
    assert rep["n_kill_terminals"] == 1


def test_c1_empty_is_failure():
    assert check_action_chain([])["PASS"] is False


# ---------------------------------------------------------------------------
# C3 — comptabilité
# ---------------------------------------------------------------------------
def test_c3_pass_exact_accounting():
    recs = [{"reward": 0.1, "delta_equity_net": 0.1},
            {"reward": -0.2, "delta_equity_net": -0.2},
            {"reward": 0.0, "delta_equity_net": 0.0}]
    rep = check_reward_accounting(recs)
    assert rep["PASS"] is True
    assert rep["conservation_gap"] == pytest.approx(0.0, abs=1e-15)


def test_c3_negative_shaping_leak():
    # défaut pré-§4 : closure_bonus +0,5 non compté dans l'équité
    recs = [{"reward": 0.0, "delta_equity_net": 0.0},
            {"reward": 0.5, "delta_equity_net": 0.0}]
    rep = check_reward_accounting(recs)
    assert rep["PASS"] is False
    assert rep["violations"]


def test_c3_kill_excluded_but_counted():
    recs = [{"reward": 0.2, "delta_equity_net": 0.2},
            {"reward": -10.0, "delta_equity_net": 8.23, "kill": True},
            {"reward": -0.1, "delta_equity_net": -0.1}]
    rep = check_reward_accounting(recs)
    assert rep["PASS"] is True
    assert rep["kills_excluded"] == 1


def test_c3_empty_is_failure():
    assert check_reward_accounting([])["PASS"] is False


# ---------------------------------------------------------------------------
# C4 — couverture/causalité et évolution enrichie
# ---------------------------------------------------------------------------
def test_c4_repeated_s1_rows_pass_with_full_coverage():
    rep = check_s1_coverage(200, 200, [(10, 10)] * 200)
    assert rep["PASS"] is True
    assert rep["coverage_frac"] == 1.0


def test_c4_negative_insufficient_coverage():
    rep = check_s1_coverage(200, 197, [(10, 10)] * 197)
    assert rep["PASS"] is False
    assert rep["coverage_frac"] == pytest.approx(0.985)


def test_c4_negative_future_s1_row():
    rep = check_s1_coverage(2, 2, [(10, 10), (11, 10)])
    assert rep["PASS"] is False
    assert rep["causality_violations"]


def test_c4_enriched_state_changes_when_scores_repeat():
    rows = [
        {"s1_scores": np.ones(6), "plan_state": np.zeros(8)},
        {"s1_scores": np.ones(6), "plan_state": np.ones(8)},
    ]
    assert check_enriched_state_evolution(rows)["PASS"] is True


def test_c4_negative_enriched_state_is_constant():
    rows = [
        {"s1_scores": np.ones(6), "plan_state": np.zeros(8)},
        {"s1_scores": np.ones(6), "plan_state": np.zeros(8)},
    ]
    assert check_enriched_state_evolution(rows)["PASS"] is False


def test_causality_pass_and_negative():
    ok = check_causality([(10, 10), (5, 10), (0, 1)])
    assert ok["PASS"] is True
    bad = check_causality([(10, 10), (11, 10)])   # plan futur
    assert bad["PASS"] is False
    assert bad["violations"]
    assert check_causality([])["PASS"] is False


# ---------------------------------------------------------------------------
# C7 — masque d'action
# ---------------------------------------------------------------------------
def test_c7_pass_all_states():
    states = [
        {"mask": _mask(WAIT, ENTER), "in_pos": False, "plan": True,
         "gates_ok": True},
        {"mask": _mask(WAIT), "in_pos": False, "plan": False,
         "gates_ok": True},
        {"mask": _mask(WAIT), "in_pos": False, "plan": True,
         "gates_ok": False},
        {"mask": _mask(HOLD, EXIT), "in_pos": True},
    ]
    rep = check_action_masks(states)
    assert rep["PASS"] is True, rep["violations"]


def test_c7_negative_long_allows_enter():
    rep = check_action_masks([{"mask": _mask(WAIT, ENTER), "in_pos": True}])
    assert rep["PASS"] is False


def test_c7_negative_flat_without_plan_allows_enter():
    rep = check_action_masks([{"mask": _mask(WAIT, ENTER), "in_pos": False,
                               "plan": False, "gates_ok": True}])
    assert rep["PASS"] is False


def test_c7_negative_enter_removed_by_cooldown():
    # un masque qui retire ENTER à cause d'un cooldown viole le contrat §3
    rep = check_action_masks([{"mask": _mask(WAIT), "in_pos": False,
                               "plan": True, "gates_ok": True}])
    assert rep["PASS"] is False


def test_c7_empty_is_failure():
    assert check_action_masks([])["PASS"] is False


# ---------------------------------------------------------------------------
# C12 — croissance géométrique
# ---------------------------------------------------------------------------
def test_c12_pass_with_reset():
    trace = [{"equity": 100.0}, {"equity": 120.0},
             {"equity": 80.0, "kill": True},
             {"equity": 20.5, "reset": True},
             {"equity": 22.0}]
    rep = check_growth_identity(trace)
    assert rep["PASS"] is True, rep
    assert rep["n_resets"] == 1 and rep["n_kills"] == 1


def test_c12_negative_missing_reset_marker_is_detected():
    """Sans marqueur reset, 80 → 20,5 est compté comme −74 % : le contrôle
    différentiel doit voir un effondrement que le reset n'a pas créé.

    Avec le marqueur : seule la perte RÉELLE 100 → 80 est comptée
    (log 0,8 ≈ −0,223) ; la restauration 80 → 20,5 vaut facteur 1.
    Sans le marqueur : 80 → 20,5 devient une perte de marché (−1,362) et
    le total s'effondre à ≈ −1,585. C'est exactement le piège que le
    contrôle négatif doit rendre visible.
    """
    with_reset = check_growth_identity(
        [{"equity": 100.0}, {"equity": 80.0, "kill": True},
         {"equity": 20.5, "reset": True}, {"equity": 20.5}])
    without = check_growth_identity(
        [{"equity": 100.0}, {"equity": 80.0, "kill": True},
         {"equity": 20.5}])
    assert with_reset["PASS"] and not without["PASS"]
    assert with_reset["n_resets"] == 1 and without["n_resets"] == 0
    # perte réelle seule = log(80/100), la restauration ne crée rien
    assert with_reset["log_total"] == pytest.approx(math.log(0.8), abs=1e-12)
    # sans le marqueur, l'effondrement artificiel est bien compté
    assert without["log_total"] < with_reset["log_total"] - 0.5
    assert without["log_total"] == pytest.approx(
        math.log(0.8) + math.log(20.5 / 80.0), abs=1e-12)


def test_c12_empty_is_failure():
    assert check_growth_identity([])["PASS"] is False


# ---------------------------------------------------------------------------
# C5 — état de position évolutif
# ---------------------------------------------------------------------------
def _ps(age=0.1, ret=0.01, r=1.0, dsl=-0.01, dtp=0.01, mfe=1.2, mae=-0.3,
        horizon=0.9):
    return np.array([age, ret, r, dsl, dtp, mfe, mae, horizon], dtype=float)


def test_c5_pass_evolving_position():
    rows = [
        {"plan_state": _ps(mfe=0.0, mae=0.0, r=0.0), "in_pos": True,
         "entry": 100.0, "plan_valid": True},
        {"plan_state": _ps(mfe=1.2, mae=-0.3, r=0.9), "in_pos": True,
         "entry": 100.0, "plan_valid": True},
        {"plan_state": _ps(mfe=1.5, mae=-0.3, r=1.4), "in_pos": True,
         "entry": 100.0, "plan_valid": True},
        # plan échu : dims 0..4 + horizon à 0, excursions CONSERVÉES
        {"plan_state": np.array([0, 0, 0, 0, 0, 1.5, -0.3, 0.0]),
         "in_pos": True, "entry": 100.0, "plan_valid": False},
        {"plan_state": _ps(mfe=0.0, mae=0.0), "in_pos": False,
         "entry": None, "plan_valid": True},
    ]
    rep = check_position_state(rows)
    assert rep["PASS"] is True, rep["violations"]
    assert rep["n_in_pos"] == 4 and rep["n_plan_expired_in_pos"] == 1


def test_c5_negative_mfe_regression():
    rows = [
        {"plan_state": _ps(mfe=1.5, r=1.4), "in_pos": True, "entry": 100.0},
        {"plan_state": _ps(mfe=0.2, r=0.1), "in_pos": True, "entry": 100.0},
    ]
    assert check_position_state(rows)["PASS"] is False


def test_c5_negative_expired_plan_wipes_excursions():
    rows = [
        {"plan_state": _ps(mfe=1.5, mae=-0.3, r=1.4), "in_pos": True,
         "entry": 100.0, "plan_valid": True},
        {"plan_state": np.zeros(8), "in_pos": True, "entry": 100.0,
         "plan_valid": False},
    ]
    rep = check_position_state(rows)
    assert rep["PASS"] is False   # détecte la perte d'information du §6


def test_c5_negative_excursion_while_flat():
    rows = [{"plan_state": _ps(mfe=1.0), "in_pos": False, "entry": None}]
    assert check_position_state(rows)["PASS"] is False


def test_c5_negative_bad_shape():
    rows = [{"plan_state": np.zeros(5), "in_pos": True, "entry": 1.0}]
    assert check_position_state(rows)["PASS"] is False


# ---------------------------------------------------------------------------
# C8 — compteur de détention
# ---------------------------------------------------------------------------
def test_c8_pass_per_trade_duration():
    # 576 barres de 5 min = 48 h exactement
    rep = check_holding_consistency([
        {"open_step": 10, "step": 586, "duration_h": 48.0}])
    assert rep["PASS"] is True


def test_c8_negative_cumulative_counter():
    # bug du 16 nov : la durée cumule deux trades (96 h pour 576 barres)
    rep = check_holding_consistency([
        {"open_step": 10, "step": 586, "duration_h": 96.0}])
    assert rep["PASS"] is False


def test_c8_negative_open_after_close():
    rep = check_holding_consistency([
        {"open_step": 600, "step": 586, "duration_h": 0.0}])
    assert rep["PASS"] is False


def test_c8_empty_is_failure():
    assert check_holding_consistency([])["PASS"] is False


# ---------------------------------------------------------------------------
# C9-C11 — contrôles synthétiques préenregistrés
# ---------------------------------------------------------------------------
def _chunks():
    return [
        {"chunk": k, "expected_bars": 100, "visited_bars": 100,
         "start_ts": k * 100, "end_ts": k * 100 + 99}
        for k in range(5)
    ]


def test_c9_pass_complete_non_overlapping_chunks():
    assert check_chunk_coverage(_chunks())["PASS"] is True


@pytest.mark.parametrize("mutate", [
    lambda rows: rows.pop(),
    lambda rows: rows[1].update(start_ts=rows[0]["end_ts"]),
    lambda rows: rows[2].update(visited_bars=98),
])
def test_c9_negative_missing_overlap_or_low_coverage(mutate):
    rows = _chunks()
    mutate(rows)
    assert check_chunk_coverage(rows)["PASS"] is False


def test_c10_pass_and_negative_qualification():
    good = {"ev_net": 0.005, "trades": 100,
            "ev_2022": 0.01, "ev_2023": 0.006}
    bad = {"ev_net": -0.2029, "trades": 29,
           "ev_2022": -0.1, "ev_2023": 0.01}
    assert check_selectivity_qualification(good)["PASS"] is True
    result = check_selectivity_qualification(bad)
    assert result["PASS"] is False
    assert result["checks"]["net_ev_gt_0_004"] is False


def test_c11_pass_and_negative_g_criteria():
    good = {
        "enter_count": 1, "distribution_locked": False,
        "equity_mobile": True, "integrity_frac": 0.5,
        "disk_free_gb": 2.0, "median_holding_h": 24.0,
        "holding_48h_frac": 0.01,
    }
    bad = {**good, "distribution_locked": True, "integrity_frac": 0.49}
    assert check_training_gates(good)["PASS"] is True
    result = check_training_gates(bad)
    assert result["PASS"] is False
    assert result["checks"]["G2_distribution_unlocked"] is False


# ---------------------------------------------------------------------------
# Agrégation
# ---------------------------------------------------------------------------
def test_summarize_one_red_is_no_go():
    good = check_action_chain([_chain(0)])
    bad = check_s1_coverage(100, 98, [(10, 10)] * 98)
    rep = summarize([good, bad])
    assert rep["PASS"] is False
    assert rep["failed"] == ["C4_s1_coverage_causality"]
    assert summarize([good])["PASS"] is True
    assert summarize([])["PASS"] is False
