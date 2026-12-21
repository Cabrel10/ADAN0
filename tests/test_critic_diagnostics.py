"""Tests de l'instrumentation critic (§7) — module pur, aucune dépendance SB3.

Points couverts :
  T1 EV : parfaite = 1, moyenne = 0, anti-corrélée < 0, variance nulle = 0 ;
  T2 cibles actualisées : identité géométrique, coupure aux frontières
     d'épisode (aucune valeur ne traverse un done), bootstrap final ;
  T3 calibration : pente/biais/MAE/accord de signe sur des cas construits ;
  T4 bins : effectifs ~égaux, biais localisé détecté (queue surestimée),
     prédictions constantes → pas de faux découpage ;
  T5 robustesse : NaN/inf écartés, tailles incohérentes → ValueError.
"""
import math

import numpy as np
import pytest

from adan_trading_bot.evaluation.critic_diagnostics import (
    CalibrationBin,
    CriticDiag,
    calibration_report,
    critic_report_from_trajectory,
    critic_reliability_verdict,
    explained_variance,
    returns_to_go,
)


# ---------------------------------------------------------------------------
# T1 — variance expliquée
# ---------------------------------------------------------------------------
def test_ev_perfect_prediction_is_one():
    y = np.array([1.0, -2.0, 3.0, 0.5])
    assert explained_variance(y, y) == pytest.approx(1.0, abs=1e-12)


def test_ev_constant_prediction_is_zero():
    y = np.array([1.0, -2.0, 3.0, 0.5])
    assert explained_variance(y, np.full(4, y.mean())) == pytest.approx(
        0.0, abs=1e-12)


def test_ev_anticorrelated_is_negative():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert explained_variance(y, -y) < -1.0


def test_ev_degenerate_cases():
    assert explained_variance([], []) == 0.0
    assert explained_variance([1.0], [2.0]) == 0.0
    assert explained_variance([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) == 0.0
    # non finis écartés
    ev = explained_variance([1.0, np.nan, 3.0], [1.0, 5.0, 3.0])
    assert ev == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# T2 — retours actualisés
# ---------------------------------------------------------------------------
def test_g_identity_one_step():
    g = returns_to_go([1.0, 2.0, 3.0], [0.0] * 3, [False] * 3, gamma=0.5,
                      last_bootstrap=0.0)
    # G2=3 ; G1=2+0.5*3=3.5 ; G0=1+0.5*3.5=2.75
    assert np.allclose(g, [2.75, 3.5, 3.0])


def test_g_cut_at_episode_boundary():
    # done au pas 1 : G1 = r1 (pas de continuation), G0 = r0 + γ·G1
    g = returns_to_go([1.0, 100.0, 1.0], [0.0] * 3, [False, True, False],
                      gamma=0.9)
    assert g[1] == pytest.approx(100.0)
    assert g[0] == pytest.approx(1.0 + 0.9 * 100.0)
    assert g[2] == pytest.approx(1.0)


def test_g_uses_last_bootstrap_only():
    g = returns_to_go([1.0, 1.0], [7.0, 9.0], [False, False], gamma=0.5,
                      last_bootstrap=10.0)
    # dernier pas : 1 + 0.5*10 = 6 ; premier : 1 + 0.5*6 = 4
    assert np.allclose(g, [4.0, 6.0])


def test_g_size_mismatch_raises():
    with pytest.raises(ValueError):
        returns_to_go([1.0, 2.0], [1.0], [False, False], 0.9)


# ---------------------------------------------------------------------------
# T3 — calibration
# ---------------------------------------------------------------------------
def test_calibration_perfect():
    real = np.array([-2.0, -1.0, 0.5, 1.0, 3.0])
    diag = calibration_report(real, real)
    assert isinstance(diag, CriticDiag)
    assert diag.n == 5
    assert diag.mae == pytest.approx(0.0, abs=1e-12)
    assert diag.bias == pytest.approx(0.0, abs=1e-12)
    assert diag.slope == pytest.approx(1.0, abs=1e-9)
    assert diag.pearson == pytest.approx(1.0, abs=1e-9)
    assert diag.spearman == pytest.approx(1.0, abs=1e-9)
    assert diag.sign_agreement == pytest.approx(1.0, abs=1e-12)
    assert diag.critic_explained_variance == pytest.approx(1.0, abs=1e-12)


def test_calibration_optimistic_bias_and_slope():
    real = np.array([-2.0, -1.0, 1.0, 2.0])
    pred = real + 0.5            # toujours optimiste de +0,5
    diag = calibration_report(pred, real)
    assert diag.bias == pytest.approx(0.5, abs=1e-12)
    assert diag.mae == pytest.approx(0.5, abs=1e-12)
    assert diag.slope == pytest.approx(1.0, abs=1e-9)   # pente intacte
    # +0,5 ne franchit aucun zéro ici → signe préservé
    assert diag.sign_agreement == pytest.approx(1.0)


def test_sign_agreement_detects_inverted_critic():
    real = np.array([-2.0, -1.0, 1.0, 2.0])
    pred = -real                  # critic inversé
    diag = calibration_report(pred, real)
    assert diag.sign_agreement == pytest.approx(0.0)
    assert diag.pearson == pytest.approx(-1.0, abs=1e-9)
    assert diag.slope == pytest.approx(-1.0, abs=1e-9)
    assert diag.explained_variance < 0.0


def test_calibration_attenuated_slope():
    # prédit la moitié de l'amplitude réelle → pente OLS réelle ~ prédit = 2
    real = np.array([-4.0, -2.0, 2.0, 4.0])
    pred = real / 2.0
    diag = calibration_report(pred, real)
    assert diag.slope == pytest.approx(2.0, abs=1e-9)
    assert diag.pearson == pytest.approx(1.0, abs=1e-9)


def test_calibration_constant_prediction():
    real = np.array([-1.0, 0.0, 1.0, 2.0])
    diag = calibration_report(np.zeros(4), real)
    assert diag.explained_variance <= 0.0
    assert diag.slope == 0.0
    assert diag.sign_agreement == 0.0   # aucun signe prédit
    assert len(diag.bins) == 0


def test_calibration_empty():
    diag = calibration_report([], [])
    assert diag.n == 0
    assert diag.bins == []


# ---------------------------------------------------------------------------
# T4 — bins
# ---------------------------------------------------------------------------
def test_bins_detect_upper_tail_overestimate():
    real = np.linspace(-3.0, 3.0, 100)
    pred = real.copy()
    pred[-10:] += 5.0          # queue haute surestimée de +5
    diag = calibration_report(pred, real, n_bins=10)
    assert len(diag.bins) >= 5
    assert all(isinstance(b, CalibrationBin) for b in diag.bins)
    upper = diag.bins[-1]
    assert upper.bias > 4.0
    assert upper.real_mean < upper.pred_mean
    mid = diag.bins[len(diag.bins) // 2]
    assert abs(mid.bias) < 0.5
    # effectifs ~égaux (quantiles), tolérance 2×
    counts = [b.n for b in diag.bins]
    assert max(counts) <= 2 * min(counts)
    assert sum(counts) == 100


def test_bins_constant_prediction_no_split():
    diag = calibration_report([2.0, 2.0, 2.0], [1.0, 2.0, 3.0], n_bins=10)
    assert diag.bins == []


def test_bins_near_constant_prediction_no_split():
    """Un critic non entraîné prédit ~constant à 1e-12 : ce n'est pas une
    calibration, dix bins sur du bruit numérique seraient un faux signal."""
    pred = np.full(50, 1.1415) + np.linspace(-1e-13, 1e-13, 50)
    diag = calibration_report(pred, np.linspace(-1.0, 1.0, 50), n_bins=10)
    assert diag.bins == []
    assert diag.slope == 0.0        # pas de pente 1e13 sur du bruit
    assert diag.pearson == 0.0 and diag.spearman == 0.0
    assert diag.explained_variance <= 1e-9


# ---------------------------------------------------------------------------
# T5 — robustesse
# ---------------------------------------------------------------------------
def test_nan_and_inf_are_dropped():
    diag = calibration_report([1.0, 2.0, 3.0, 4.0],
                              [1.0, np.nan, 3.0, np.inf])
    assert diag.n == 2
    assert diag.n_total == 4 and diag.n_dropped == 2
    assert diag.mae == pytest.approx(0.0, abs=1e-12)


def test_size_mismatch_raises():
    with pytest.raises(ValueError):
        calibration_report([1.0, 2.0], [1.0])


def test_trajectory_report_end_to_end():
    # politique parfaite : V(s_t) = G_t → EV 1, MAE 0, pente 1
    rewards = [1.0, 0.5, -0.2, 2.0]
    g = returns_to_go(rewards, [0.0] * 4, [False] * 4, gamma=0.9)
    diag = critic_report_from_trajectory(g, rewards, [False] * 4, gamma=0.9)
    assert diag.n == 4
    assert diag.explained_variance == pytest.approx(1.0, abs=1e-12)
    assert diag.mae == pytest.approx(0.0, abs=1e-12)
    d = diag.as_dict()
    assert set(d) >= {"n", "critic_explained_variance", "mae", "bias",
                      "slope", "intercept", "n_total", "n_dropped",
                      "pearson", "spearman", "sign_agreement", "bins"}
    assert "explained_variance" not in d
    assert math.isfinite(d["spearman"])


def test_c6_verdict_uses_frozen_thresholds_and_rejects_bad_critic():
    good = {
        "critic_explained_variance": 0.8, "n": 100,
        "real_std": 1.0, "bias": 0.1, "slope": 1.0,
        "sign_agreement": 0.7,
    }
    assert critic_reliability_verdict(good)["PASS"] is True
    bad = {**good, "critic_explained_variance": -2.78,
           "slope": 2.1, "sign_agreement": 0.4}
    verdict = critic_reliability_verdict(bad)
    assert verdict["status"] == "FAIL"
    assert verdict["checks"]["critic_explained_variance_gt_0"] is False


def test_c6_degenerate_probe_is_not_a_pass_or_fail_verdict():
    report = {
        "critic_explained_variance": 0.0, "n": 512, "real_std": 0.0,
        "bias": 0.0, "slope": 0.0, "sign_agreement": 0.0,
        "degenerate_targets": True,
    }
    verdict = critic_reliability_verdict(report)
    assert verdict["status"] == "NOT_MEASURABLE"
    assert verdict["PASS"] is None
