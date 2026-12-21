"""Tests déterministes du fix sémantique MAE_TRADE (mandat patron 2026-11-05, Phase 1).

Contrat vérifié : MAE/MFE censurés à la SORTIE EFFECTIVE du plan, barre de sortie
INCLUSE, via l'index de sortie canonique 1-based produit par le moteur de
barrières (t_tp / t_sl) — jamais recalculé. Les excursions pleine fenêtre 48h
restent disponibles sous DRAWDOWN_48H_* (diagnostic marché, jamais cible).

Cas imposés (ordre patron) :
  T1 TP à la bougie 5, chute à la bougie 35 : la chute post-TP est EXCLUE.
  T2 SL à la bougie 7 : MAE_TRADE s'arrête à la sortie (incluse).
  T3 TIMEOUT : MAE_TRADE couvre les 576 bougies (fenêtre complète).
  T4 TP et SL dans la MÊME bougie : convention SL-first conservatrice,
     ambiguïté COMPTRÉE (N_TP_SL_SAME_BAR), jamais inventée.
  T5 Index / unités / signes / gap : gap-down SL → exit_price = open (pire
     de stop/open) ; MAE_TRADE_R < 1.0 STRICTEMENT pour tout TP_FIRST
     (physique de barrière) ; colonnes DRAWDOWN_48H_* présentes.
"""
import numpy as np
import pandas as pd

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.offline.labeler_mfe_mae import compute_plan_outcomes
from types import SimpleNamespace

SL, TP_R, HOR = 0.025, 0.6, 80     # TP = 1.5 %, SL = 2.5 %, horizon court
FEES = 0.005


def make_df(n, h_arr, l_arr, o_arr, c_arr):
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    return pd.DataFrame({"open": o_arr, "high": h_arr, "low": l_arr,
                         "close": c_arr, "volume": np.full(n, 10.0)}, index=idx)


def make_plan():
    return SimpleNamespace(direction="LONG", sl_pct=SL, tp_r=TP_R, horizon=HOR,
                           execution_mode="CONDITIONAL_FILLED_NEXT_OPEN",
                           portfolio_state=None)


def run(h_arr, l_arr, o_arr, c_arr=None):
    n = len(h_arr)
    b = NestedStateBuilder(make_df(n, h_arr, l_arr, o_arr,
                                   c_arr if c_arr is not None else (o_arr + h_arr) / 2))
    return compute_plan_outcomes(b, [10], [make_plan()], fees_rt=FEES)[0]


def base_arrays(n):
    o = np.full(n, 100.0); h = np.full(n, 100.5); l = np.full(n, 99.5)
    c = np.full(n, 100.0)
    return o, h, l, c


def test_t1_tp_at_bar5_crash_at_bar35_excluded():
    n = 200
    o, h, l, c = base_arrays(n)
    l[11:15] = 99.0                       # barres pré-TP, jamais sous le SL (97.5)
    l[12] = 97.8                          # adverse pré-TP 2.2 % : > flag 2 %, < flag 2.5 %
    h[15] = 102.0                         # TP touché à la 5e bougie du trade (1-based)
    l[16:90] = 94.0                       # crash POST-sortie (−6 %) — DOIT être exclu
                                          # (la barre du TP garde 99.0 du slice ci-dessus :
                                          #  TP+SL même bougie → SL-first, hors sujet T1)
    r = run(h, l, o, c)
    assert r["Y_TP_FIRST"] == 1 and r["TIME_TO_TP"] == 5
    # MAE_TRADE = max des adverses pré-sortie : l[12]=97.8 → 2.2 %
    assert abs(r["MAE_TRADE"] - 0.022) < 1e-12
    assert abs(r["MAE_TRADE_R"] - 0.022 / SL) < 1e-9
    assert r["FLAG_MAE_TRADE_GT_2PCT"] == 1 and r["FLAG_MAE_TRADE_GT_2P5PCT"] == 0
    assert r["FLAG_MAE_TRADE_R_GT_050"] == 1 and r["FLAG_MAE_TRADE_R_GT_075"] == 1
    # l'ancienne mesure pleine fenêtre capture bien le crash (diagnostic marché)
    assert abs(r["DRAWDOWN_48H"] - 0.060) < 1e-12
    assert r["FLAG_DRAWDOWN_48H_GT_2P5PCT"] == 1 and r["FLAG_DRAWDOWN_48H_GT_3PCT"] == 1
    assert r["MAE_TRADE_R"] < 1.0                                            # physique T5
    assert r["N_TP_SL_SAME_BAR"] == 0
    # TIME_TO_MAE_TRADE tombe DANS le trade (bougie 1..5), jamais post-sortie
    assert 1 <= r["TIME_TO_MAE_TRADE"] <= 5


def test_t2_sl_at_bar7_censored_at_exit_bar_inclusive():
    n = 200
    o, h, l, c = base_arrays(n)
    l[11:16] = 98.6                        # sous pressure mais au-dessus du stop
    o[17] = 95.0; l[17] = 94.0; c[17] = 96.0   # 7e bougie du trade : SL touché, gap down
    h[17] = 100.4                          # pas de TP
    r = run(h, l, o, c)
    assert r["Y_SL_FIRST"] == 1 and r["TIME_TO_SL"] == 7
    # slip de gap : sortie au PIRE de stop (97.5) et open (95.0) → 95.0
    assert abs(r["exit_price"] - 95.0) < 1e-12
    # barre de sortie INCLUSE : low 94 → 6 % ; post-sortie inchangé (pleine fenêtre)
    assert abs(r["MAE_TRADE"] - 0.060) < 1e-12
    assert abs(r["MAE_TRADE_R"] - 0.060 / SL) < 1e-9
    assert abs(r["DRAWDOWN_48H"] - 0.060) < 1e-12      # TimeSpan == MAE_TRADE ici (exit bar = dernière)
    assert r["N_TP_SL_SAME_BAR"] == 0


def test_t3_timeout_covers_full_horizon():
    n = 200
    o, h, l, c = base_arrays(n)
    l[11:91] = 98.0; h[11:91] = 100.9         # pas de TP (100.9 < 101.5), pas de SL
    r = run(h, l, o, c)
    assert r["TIMEOUT"] == 1 and r["TIME_TO_TP"] == 0 and r["TIME_TO_SL"] == 0
    # TIMEOUT : fenêtre complète → MAE_TRADE == DRAWDOWN_48H par construction
    assert abs(r["MAE_TRADE"] - r["DRAWDOWN_48H"]) < 1e-12
    assert abs(r["MAE_TRADE"] - 0.020) < 1e-12
    assert r["MAE_TRADE_R"] == r["DRAWDOWN_48H_R"]


def test_t4_same_bar_tp_and_sl_sl_first_conservative_counted():
    n = 200
    o, h, l, c = base_arrays(n)
    h[13] = 102.0                          # TP touché à la 3e bougie du trade
    l[13] = 96.0                           # SL touché sur la MÊME bougie
    r = run(h, l, o, c)
    assert r["Y_SL_FIRST"] == 1 and r["Y_TP_FIRST"] == 0   # convention conservatrice
    assert r["TIME_TO_TP"] == 3 and r["TIME_TO_SL"] == 3
    assert r["N_TP_SL_SAME_BAR"] == 1                     # ambiguïté COMPTRÉE
    # barre de sortie ambiguë incluse : low 96 → 4 %
    assert abs(r["MAE_TRADE"] - 0.040) < 1e-12


def test_t5_schema_units_signs_and_old_columns_absent():
    n = 200
    o, h, l, c = base_arrays(n)
    l[14] = 98.7
    h[15] = 102.0
    r = run(h, l, o, c)
    # renommages : anciens noms plefenêtre absents, DRAWDOWN_48H_* présents
    for old in ("MAE", "MAE_R", "TIME_TO_MAE", "FLAG_MAE_GT_2PCT",
                "FLAG_MAE_GT_2P5PCT", "FLAG_MAE_GT_3PCT", "MFE"):
        assert old not in r, f"ancienne colonne {old} encore exposée"
    for new in ("MAE_TRADE", "MAE_TRADE_R", "MFE_TRADE", "TIME_TO_MAE_TRADE",
                "FLAG_MAE_TRADE_GT_2PCT", "FLAG_MAE_TRADE_GT_2P5PCT",
                "FLAG_MAE_TRADE_GT_3PCT", "FLAG_MAE_TRADE_R_GT_050",
                "FLAG_MAE_TRADE_R_GT_075", "N_TP_SL_SAME_BAR",
                "DRAWDOWN_48H", "DRAWDOWN_48H_R", "TIME_TO_DRAWDOWN_48H",
                "FLAG_DRAWDOWN_48H_GT_2PCT", "FLAG_DRAWDOWN_48H_GT_2P5PCT",
                "FLAG_DRAWDOWN_48H_GT_3PCT", "MFE_48H"):
        assert new in r, f"colonne attendue {new} absente"
    # signes/units : excursions non-négatives, MAE_TRADE ≤ DRAWDOWN_48H toujours
    assert r["MAE_TRADE"] >= 0.0 and r["MFE_TRADE"] >= 0.0
    assert r["MAE_TRADE"] <= r["DRAWDOWN_48H"] + 1e-15
    assert abs(r["MAE_TRADE_R"] - r["MAE_TRADE"] / SL) < 1e-12
    # Y_* / NET_RETURN inchangés par le fix (labels outcome non touchés)
    assert set(("Y_WIN", "Y_TP_FIRST", "Y_SL_FIRST", "TIMEOUT", "NET_RETURN",
                "TIME_TO_TP", "TIME_TO_SL")) <= set(r)
