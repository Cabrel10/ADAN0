"""Tests unitaires de l'audit Event Trigger (Brique A/B).

Aucun accès aux gros parquets : tout est synthétique. Ces tests verrouillent
les propriétés qui rendent l'audit interprétable :
  - pas de fuite : modifier le futur au-delà de l'horizon ne change pas le label ;
  - barrière unique : SL écrêté au plancher FEES_R_MAX et au plafond contrat ;
  - sémantique des labels : TP-first, SL-first, timeout, ambiguïté SL-first ;
  - CUSUM séparé par signe (aucun mélange down/up) ;
  - unicité/N_eff : les fenêtres chevauchantes ne comptent pas double ;
  - BH : monotonie et contrôle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "validation"))

import event_trigger_audit as audit  # noqa: E402


def _bars(o, h, l, c, atr_frac=None):
    o = np.asarray(o, dtype=float)
    h = np.asarray(h, dtype=float)
    l = np.asarray(l, dtype=float)
    c = np.asarray(c, dtype=float)
    n = len(o)
    atr = np.full(n, 0.02) if atr_frac is None else np.asarray(atr_frac, float)
    idx = pd.date_range("2020-01-01", periods=n, freq="5min")
    return audit.Bars(idx=idx, ts=idx.to_numpy("datetime64[ns]").astype(np.int64),
                      o=o, h=h, l=l, c=c, v=np.ones(n), atr_frac=atr,
                      feats=pd.DataFrame(index=idx))


def test_sl_clip_floor_and_cap():
    atr = np.array([0.001, 0.005, 0.012, 0.05])
    sl = audit.sl_pct_from_atr(atr)
    assert sl[0] == pytest.approx(audit.SL_FLOOR)
    assert sl[1] == pytest.approx(audit.SL_FLOOR)
    assert sl[2] == pytest.approx(1.5 * 0.012)
    assert sl[3] == pytest.approx(audit.SL_CAP)
    # FEES_R_MAX respecté par construction
    assert (audit.FEES_RT_MAIN / sl <= audit.FEES_R_MAX + 1e-12).all()


def test_label_tp_first_sl_first_timeout(monkeypatch):
    monkeypatch.setattr(audit, "HORIZON", 4)

    # TP first : high perce 103 (target = 100 + 1.5*2), low ne touche pas 98
    b = _bars([100] * 8, [100, 104, 100, 100, 100, 100, 100, 100],
              [100, 99, 100, 100, 100, 100, 100, 100], [100] * 8,
              atr_frac=[0.02 / 1.5] * 8)
    out = audit.label_events(b, np.array([0]), 1.5, 0.005)
    assert out.loc[0, "Y_TP_FIRST"] == 1
    assert out.loc[0, "NET_RETURN"] == pytest.approx(1.5 - 0.005 / 0.02)

    # SL first : low perce 98
    b = _bars([100] * 8, [100, 100, 100, 100, 100, 100, 100, 100],
              [100, 97, 100, 100, 100, 100, 100, 100], [100] * 8,
              atr_frac=[0.02 / 1.5] * 8)
    out = audit.label_events(b, np.array([0]), 1.5, 0.005)
    assert out.loc[0, "Y_SL_FIRST"] == 1
    assert out.loc[0, "NET_RETURN"] == pytest.approx(-1.0 - 0.005 / 0.02)

    # Timeout : rien n'est touché, sortie au close de la barre horizon
    c = [100, 100, 100, 100, 101, 100, 100, 100]
    b = _bars([100] * 8, [100.5] * 8, [99.5] * 8, c, atr_frac=[0.02 / 1.5] * 8)
    out = audit.label_events(b, np.array([0]), 1.5, 0.005)
    assert out.loc[0, "TIMEOUT"] == 1
    assert out.loc[0, "NET_RETURN"] == pytest.approx((101 - 100) / 2 - 0.25)


def test_same_bar_ambiguity_is_sl_first(monkeypatch):
    monkeypatch.setattr(audit, "HORIZON", 4)
    b = _bars([100] * 8, [100, 104, 100, 100, 100, 100, 100, 100],
              [100, 97, 100, 100, 100, 100, 100, 100], [100] * 8,
              atr_frac=[0.02 / 1.5] * 8)
    out = audit.label_events(b, np.array([0]), 1.5, 0.005)
    assert out.loc[0, "Y_SL_FIRST"] == 1
    assert out.loc[0, "Y_TP_FIRST"] == 0


def test_no_lookahead_beyond_horizon(monkeypatch):
    monkeypatch.setattr(audit, "HORIZON", 4)
    o = [100] * 10
    h = [100, 101, 100, 100, 100, 100, 100, 100, 100, 100]
    l = [100, 99, 100, 100, 100, 100, 100, 100, 100, 100]
    c = [100] * 10
    a = audit.label_events(_bars(o, h, l, c), np.array([0]), 1.5, 0.005)
    h2 = list(h)
    h2[6] = 999.0  # strictement après pos+1+HORIZON = 5
    l2 = list(l)
    l2[7] = 1.0
    b = audit.label_events(_bars(o, h2, l2, c), np.array([0]), 1.5, 0.005)
    pd.testing.assert_frame_equal(a, b)


def test_cusum_sign_separation():
    n = 600
    r = np.zeros(n)
    r[100:120] = -0.01          # flush baissier
    r[400:420] = +0.01          # impulsion haussière
    price = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2020-01-01", periods=n, freq="5min")
    bars = audit.Bars(idx=idx, ts=idx.to_numpy("datetime64[ns]").astype(np.int64),
                      o=price, h=price * 1.001, l=price * 0.999, c=price,
                      v=np.ones(n), atr_frac=np.full(n, 0.02),
                      feats=pd.DataFrame(index=idx))
    down = audit.cusum_events(bars, 2.0, 24, "down")
    up = audit.cusum_events(bars, 2.0, 24, "up")
    assert down.size > 0 and up.size > 0
    assert (down < 300).all(), "un flush ne doit jamais produire E1_up"
    assert (up > 300).all(), "une impulsion ne doit jamais produire E1_down"
    assert not set(down.tolist()) & set(up.tolist())


def test_uniqueness_and_n_eff():
    n = 1200
    positions = np.array([0, 100])
    u = audit.uniqueness(positions, n)
    assert u["kappa_max"] == 2
    assert 1.0 < u["n_eff"] < 2.0
    assert u["mean_uniqueness"] == pytest.approx(0.587, abs=0.01)


def test_bh_monotone_and_control():
    q = audit.bh([0.001, 0.02, 0.5])
    assert q == pytest.approx([0.003, 0.03, 0.5])
    q2 = audit.bh([0.001, np.nan, 0.5])
    assert q2[0] == pytest.approx(0.002)
    assert np.isnan(q2[1])


def test_m1_excludes_geometry_levels():
    # atr_pct et bb_width encodent le niveau de volatilité dont SL dépend.
    assert any(tok in "1h.atr_pct" for tok in audit.EXCLUDE_M1)
    assert any(tok in "5m.bb_width_20_2" for tok in audit.EXCLUDE_M1)
    assert not any(tok in "5m.volatility_ratio_14_50" for tok in audit.EXCLUDE_M1)
