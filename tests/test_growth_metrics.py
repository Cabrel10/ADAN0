"""Tests du module de croissance géométrique (évaluation offline, resets exclus).

Décision patron du 18 nov : Kelly ne touche PAS le sizing ; la croissance
composée est une MÉTRIQUE. Points testés ici :
  1. identité Σ ln(facteur) == ln(S_final / S_0) sans reset ;
  2. un RESET économique ne crée AUCUNE richesse (facteur 1, rebase) ;
  3. un KILL compte la perte réelle pré-reset, puis le reset rebase ;
  4. drawdown shadow et temps en marché ;
  5. cas dégénérés (trajectoire vide, équité nulle/négative, NaN).
"""
import math

import pytest

from adan_trading_bot.evaluation.growth import (
    GrowthResult,
    growth_metrics,
    trajectory_from_trace,
)


def _steps(equities, in_market=False):
    return [(float(e), "step", in_market) for e in equities]


# ---------------------------------------------------------------------------
# 1. Identité comptable sans reset
# ---------------------------------------------------------------------------
def test_identity_no_reset():
    eqs = [100.0, 110.0, 99.0, 120.0, 60.0]
    res = growth_metrics(_steps(eqs))

    assert isinstance(res, GrowthResult)
    assert res.n_kills == 0 and res.n_resets == 0
    # Σ ln = ln(S_final / S_0) exactement
    assert res.log_growth_total == pytest.approx(math.log(60.0 / 100.0), abs=1e-12)
    assert res.shadow_initial == 100.0
    assert res.shadow_final == pytest.approx(60.0, rel=1e-12)
    assert res.total_return == pytest.approx(-0.40, abs=1e-12)
    # moyenne par pas = total / (n_points - 1)
    assert res.log_growth_per_step == pytest.approx(
        math.log(0.6) / 4.0, abs=1e-12
    )
    # 4 rendements, pas 5 : le premier point est la base
    assert res.geometric_mean_per_step == pytest.approx(
        math.expm1(math.log(0.6) / 4.0), abs=1e-12
    )


def test_compound_vs_arithmetic():
    """+50 % puis −50 % : cumul −25 %, moyenne géométrique −13,4 %."""
    res = growth_metrics(_steps([100.0, 150.0, 75.0]))

    assert res.total_return == pytest.approx(-0.25, abs=1e-12)
    assert res.geometric_mean_per_step == pytest.approx(
        math.sqrt(1.5 * 0.5) - 1.0, abs=1e-12
    )
    assert res.max_drawdown == pytest.approx(0.50, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Reset : aucune création de richesse
# ---------------------------------------------------------------------------
def test_reset_creates_no_wealth():
    # Vie 1 : +20 %. Kill à 80 (perte réelle). Reset restaure 20,5.
    path = [
        (100.0, "step", False),
        (120.0, "step", True),
        (80.0, "kill", True),
        (20.5, "reset", False),
        (22.0, "step", True),
    ]
    res = growth_metrics(path)

    assert res.n_kills == 1 and res.n_resets == 1
    assert res.kill_equities == [80.0]
    expected = 100.0 * (120.0 / 100.0) * (80.0 / 120.0) * 1.0 * (22.0 / 20.5)
    assert res.shadow_final == pytest.approx(expected, rel=1e-12)
    assert res.log_growth_total == pytest.approx(
        math.log(expected / 100.0), abs=1e-12
    )
    # Le reset n'est PAS compté comme un pas de rendement (3 rendements réels :
    # 120/100, 80/120, 22/20.5).
    assert res.log_growth_per_step == pytest.approx(
        res.log_growth_total / 3.0, abs=1e-12
    )
    # Et surtout : pas de saut multiplicatif 80 → 20,5 (qui serait une perte
    # de 74 % purement artificielle).
    naive = growth_metrics(
        [
            (100.0, "step", False),
            (120.0, "step", True),
            (80.0, "kill", True),
            (22.0, "step", True),
        ]
    )
    assert naive.shadow_final == pytest.approx(100.0 * 1.2 * (80.0 / 120.0) * (22.0 / 80.0))
    assert naive.shadow_final < res.shadow_final


def test_reset_of_equal_equity_is_flat():
    res = growth_metrics([(100.0, "step", False), (100.0, "reset", False)])
    assert res.log_growth_total == pytest.approx(0.0, abs=1e-12)
    assert res.total_return == pytest.approx(0.0, abs=1e-12)
    assert res.n_resets == 1


def test_reset_does_not_reset_drawdown():
    """Le drawdown shadow traverse les resets (pas de remise à zéro)."""
    path = [
        (100.0, "step", False),
        (70.0, "kill", False),
        (100.0, "reset", False),
        (100.0, "step", False),
    ]
    res = growth_metrics(path)
    assert res.max_drawdown == pytest.approx(0.30, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Drawdown / temps en marché
# ---------------------------------------------------------------------------
def test_drawdown_peak_to_trough():
    res = growth_metrics(_steps([100.0, 110.0, 77.0, 120.0, 60.0]))
    assert res.max_drawdown == pytest.approx((120.0 - 60.0) / 120.0, abs=1e-12)


def test_time_in_market_ratio():
    path = [
        (100.0, "step", False),
        (101.0, "step", True),
        (102.0, "step", True),
        (103.0, "step", False),
    ]
    res = growth_metrics(path)
    assert res.time_in_market == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Cas dégénérés
# ---------------------------------------------------------------------------
def test_empty_path_raises():
    with pytest.raises(ValueError):
        growth_metrics([])


def test_zero_and_negative_equity_are_floored():
    res = growth_metrics(
        [(100.0, "step", False), (0.0, "step", False), (-5.0, "step", False)]
    )
    assert math.isfinite(res.log_growth_total)
    assert res.log_growth_total < math.log(1e-6)  # très négatif, jamais +inf
    assert res.shadow_final > 0


def test_nan_step_is_noop():
    clean = growth_metrics(_steps([100.0, 110.0, 121.0]))
    dirty = growth_metrics(
        [(100.0, "step", False), (110.0, "step", False),
         (float("nan"), "step", False), (121.0, "step", False)]
    )
    assert dirty.log_growth_total == pytest.approx(clean.log_growth_total, abs=1e-12)
    assert dirty.shadow_final == pytest.approx(clean.shadow_final, rel=1e-12)


def test_kill_as_first_point_is_base():
    res = growth_metrics([(50.0, "kill", False), (55.0, "step", False)])
    assert res.n_kills == 1
    assert res.kill_equities == [50.0]
    assert res.log_growth_total == pytest.approx(math.log(1.1), abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Conversion de trace env
# ---------------------------------------------------------------------------
def test_trajectory_from_trace_mapping():
    trace = [
        {"equity": 100.0},
        {"equity": 90.0, "kill": True},
        {"equity": 20.0, "reset": True},
        {"equity": 21.0, "in_market": True},
        "bruit",
        {"equity": "n/a"},
    ]
    path = trajectory_from_trace(trace)
    assert path == [
        (100.0, "step", False),
        (90.0, "kill", False),
        (20.0, "reset", False),
        (21.0, "step", True),
    ]
    res = growth_metrics(path)
    assert res.shadow_final == pytest.approx(90.0 * (21.0 / 20.0), rel=1e-12)
    assert res.n_kills == 1 and res.n_resets == 1


def test_growth_result_as_dict_roundtrip():
    res = growth_metrics(_steps([100.0, 105.0]))
    d = res.as_dict()
    assert set(d) == {
        "n_steps",
        "shadow_initial",
        "shadow_final",
        "log_growth_total",
        "log_growth_per_step",
        "geometric_mean_per_step",
        "total_return",
        "max_drawdown",
        "time_in_market",
        "n_kills",
        "n_resets",
        "kill_equities",
    }
    assert d["shadow_final"] == pytest.approx(res.shadow_final, rel=1e-12)
