"""Tests unitaires de l'audit Event Trigger (TP fixe +1,5 %).

Tout est synthétique : aucun accès aux gros parquets. Ces tests verrouillent
les propriétés qui rendent la lecture « trader » interprétable :
  - TP = entrée × 1,015 (et non 1R / 1,5R) ;
  - contact intrabougie vs clôture au-dessus du TP ;
  - SL-first en cas d'ambiguïté intrabougie ;
  - pas de fuite au-delà de l'horizon ;
  - séquence exécutable sans position simultanée ;
  - CUSUM séparé par signe ;
  - unicité/N_eff et BH.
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

ATR_FOR_SL_2PCT = 0.02 / audit.SL_ATR_MULT


def _bars(o, h, l, c, atr_frac=None):
    o, h, l, c = (np.asarray(x, dtype=float) for x in (o, h, l, c))
    n = len(o)
    atr = np.full(n, ATR_FOR_SL_2PCT) if atr_frac is None else np.asarray(atr_frac, float)
    idx = pd.date_range("2020-01-01", periods=n, freq="5min")
    return audit.Bars(idx=idx, ts=idx.to_numpy("datetime64[ns]").astype(np.int64),
                      o=o, h=h, l=l, c=c, v=np.ones(n), atr_frac=atr,
                      feats=pd.DataFrame(index=idx))


def test_sl_clip_floor_and_cap():
    sl = audit.sl_pct_from_atr(np.array([0.001, 0.005, 0.012, 0.05]))
    assert sl[0] == pytest.approx(audit.SL_FLOOR)
    assert sl[1] == pytest.approx(audit.SL_FLOOR)
    assert sl[2] == pytest.approx(1.5 * 0.012)
    assert sl[3] == pytest.approx(audit.SL_CAP)
    assert (audit.FEES_RT_MAIN / sl <= audit.FEES_R_MAX + 1e-12).all()


def test_tp_is_fixed_price_not_r_multiple():
    b = _bars([100] * 6, [100] * 6, [100] * 6, [100] * 6)
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "target"] == pytest.approx(100 * 1.015)
    assert out.loc[0, "stop"] == pytest.approx(98.0)
    # tp_r varie avec le SL : ici 1,5 % / 2 % = 0,75, ni 1,0 ni 1,5
    assert out.loc[0, "tp_r"] == pytest.approx(0.015 / 0.02)


def test_tp_first_sl_first_timeout():
    # TP-first : high 102 > 101,5 ; low ne touche pas 98
    b = _bars([100] * 8, [100, 102, 100, 100, 100, 100, 100, 100],
              [100, 100, 100, 100, 100, 100, 100, 100], [100] * 8)
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "Y_TP_FIRST"] == 1
    assert out.loc[0, "NET_PCT"] == pytest.approx(0.015 - 0.005)

    # SL-first : low 97 < 98, high n'atteint pas 101,5
    b = _bars([100] * 8, [100] * 8, [100, 97, 100, 100, 100, 100, 100, 100],
              [100] * 8)
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "Y_SL_FIRST"] == 1
    assert out.loc[0, "NET_PCT"] == pytest.approx(-0.02 - 0.005)

    # Timeout : sortie au close de la barre horizon
    b = _bars([100] * 8, [100.5] * 8, [99.5] * 8,
              [100, 100, 100, 100, 101, 100, 100, 100])
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "TIMEOUT"] == 1
    assert out.loc[0, "NET_PCT"] == pytest.approx(0.01 - 0.005)
    assert out.loc[0, "EXIT_PRICE"] > out.loc[0, "entry"]


def test_contact_vs_close_are_distinct():
    # High touche 101,6 mais la clôture reste à 101,0 (< 101,5)
    b = _bars([100] * 8, [100, 101.6, 101.0, 101.0, 101.0, 101.0, 101.0, 101.0],
              [100] * 8, [100, 101.0, 101.0, 101.0, 101.0, 101.0, 101.0, 101.0])
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "TP_CONTACT"] == 1
    assert out.loc[0, "TP_CLOSE"] == 0
    assert out.loc[0, "TIME_TO_TP"] == 1
    assert out.loc[0, "TIME_TO_TP_CLOSE"] == 0


def test_close_target_uses_entry_open_and_records_next_open_fill():
    o = [100, 100, 102, 100, 100, 100, 100, 100]
    h = [100, 102, 103, 100, 100, 100, 100, 100]
    l = [100, 99, 101, 100, 100, 100, 100, 100]
    c = [100, 101.6, 102, 100, 100, 100, 100, 100]
    out = audit.label_fixed_tp(_bars(o, h, l, c), np.array([0]), 0.005,
                               horizon=4)
    row = out.iloc[0]
    assert row["entry"] == pytest.approx(100.0)
    assert row["Y_TARGET_CLOSE"] == 1
    assert row["TIME_TO_TP_CLOSE"] == 1
    assert row["Y_CLOSE_FIRST"] == 1
    assert row["CLOSE_TP_EXECUTABLE"] == 1
    assert row["CLOSE_TP_EXIT_POS"] == 2
    assert row["CLOSE_TP_EXIT_PRICE"] == pytest.approx(102.0)
    assert row["CLOSE_TP_NET_PCT"] == pytest.approx(0.015)
    assert row["MFE_CLOSE_48H"] == pytest.approx(0.02)
    assert row["MAE_48H"] == pytest.approx(-0.01)
    assert row["ENDPOINT_RETURN_48H"] == pytest.approx(0.0)


def test_same_bar_ambiguity_is_sl_first():
    b = _bars([100] * 8, [100, 102, 100, 100, 100, 100, 100, 100],
              [100, 97, 100, 100, 100, 100, 100, 100], [100] * 8)
    out = audit.label_fixed_tp(b, np.array([0]), 0.005, horizon=4)
    assert out.loc[0, "Y_SL_FIRST"] == 1
    assert out.loc[0, "Y_TP_FIRST"] == 0


def test_no_lookahead_beyond_horizon():
    o = [100] * 10
    h = [100, 101, 100, 100, 100, 100, 100, 100, 100, 100]
    l = [100, 99, 100, 100, 100, 100, 100, 100, 100, 100]
    c = [100] * 10
    a = audit.label_fixed_tp(_bars(o, h, l, c), np.array([0]), 0.005, horizon=4)
    h2, l2 = list(h), list(l)
    h2[6] = 999.0   # strictement après pos + 1 + horizon = 5
    l2[7] = 1.0
    b = audit.label_fixed_tp(_bars(o, h2, l2, c), np.array([0]), 0.005, horizon=4)
    pd.testing.assert_frame_equal(a, b)


def test_executable_sequence_skips_overlap():
    df = pd.DataFrame({
        "pos": [0, 10, 60],
        "EXIT_POS": [50, 60, 100],
        "NET_PCT": [0.01, 0.02, 0.03],
    })
    kept = audit.executable_sequence(df)
    assert kept["pos"].tolist() == [0, 60]


def test_cusum_sign_separation():
    n = 600
    r = np.zeros(n)
    r[100:120] = -0.01
    r[400:420] = +0.01
    price = 100 * np.exp(np.cumsum(r))
    idx = pd.date_range("2020-01-01", periods=n, freq="5min")
    bars = audit.Bars(idx=idx, ts=idx.to_numpy("datetime64[ns]").astype(np.int64),
                      o=price, h=price * 1.001, l=price * 0.999, c=price,
                      v=np.ones(n), atr_frac=np.full(n, ATR_FOR_SL_2PCT),
                      feats=pd.DataFrame(index=idx))
    down = audit.cusum_events(bars, 2.0, 24, "down")
    up = audit.cusum_events(bars, 2.0, 24, "up")
    assert down.size > 0 and up.size > 0
    assert (down < 300).all(), "un flush ne doit jamais produire E1_up"
    assert (up > 300).all(), "une impulsion ne doit jamais produire E1_down"
    assert not set(down.tolist()) & set(up.tolist())


def test_uniqueness_and_n_eff():
    u = audit.uniqueness(np.array([0, 100]), 1200)
    assert u["kappa_max"] == 2
    assert 1.0 < u["n_eff"] < 2.0
    assert u["mean_uniqueness"] == pytest.approx(0.587, abs=0.01)


def test_bh_monotone_and_control():
    assert audit.bh([0.001, 0.02, 0.5]) == pytest.approx([0.003, 0.03, 0.5])
    q2 = audit.bh([0.001, np.nan, 0.5])
    assert q2[0] == pytest.approx(0.002)
    assert np.isnan(q2[1])


def test_walk_forward_bounds_final_fold_and_supports_sl_target(monkeypatch):
    n = 8000
    train = pd.DataFrame({
        "Y_TP_FIRST": np.arange(n) % 2,
        "Y_SL_FIRST": (np.arange(n) // 2) % 2,
        "u": np.ones(n),
        "LABEL_START": np.arange(n),
        "LABEL_END": np.arange(n) + audit.HORIZON,
        "x": np.linspace(-1, 1, n),
    })
    val = pd.DataFrame({"x": np.linspace(-0.5, 0.5, 11)})
    test_sizes = []

    def fake_fit(xtr, ytr, wtr, xte, C=0.5):
        test_sizes.append(len(xte))
        return np.full(len(xte), 0.5)

    monkeypatch.setattr(audit, "_fit_logit", fake_fit)
    oof, pred = audit.walk_forward(train, val, ["x"], "logit",
                                   target="Y_SL_FIRST")
    assert np.isfinite(oof).sum() == 6400
    assert test_sizes == [1600, 1600, 1600, 1600, 11]
    assert pred.shape == (11,)


def test_calibration_preserves_unpredicted_oof_rows():
    oof = np.linspace(0.1, 0.9, 300)
    target = (oof > 0.5).astype(np.int8)
    raw = oof.copy()
    raw[:100] = np.nan
    calibrated = audit._calibrate_predictions(oof, target, raw)
    assert np.isnan(calibrated[:100]).all()
    assert np.isfinite(calibrated[100:]).all()


def test_random_baseline_same_n():
    candidates = _trade_frame(positions=(0, 30, 60, 90, 120, 150))
    candidates["EXIT_POS"] = candidates["pos"] + 20
    rng = np.random.default_rng(0)
    sample = audit._random_executable_sample(candidates, 2, rng)
    assert len(sample) == 2
    ordered = sample.sort_values("pos")
    for left, right in zip(ordered.iloc[:-1].itertuples(),
                           ordered.iloc[1:].itertuples()):
        assert right.pos + 1 > left.EXIT_POS

    out = audit.random_baseline(candidates, 2, 30.0, reps=3, seed=0)
    assert out["n_executable"] == 2
    assert "tp_first_rate" in out
    assert np.isfinite(out["tp_first_rate"]["mean"])
    assert out["tp_first_rate"]["ci95"][0] <= out["tp_first_rate"]["ci95"][1]


def test_m1_excludes_geometry_levels():
    assert any(tok in "1h.atr_pct" for tok in audit.EXCLUDE_M1)
    assert any(tok in "5m.bb_width_20_2" for tok in audit.EXCLUDE_M1)
    assert not any(tok in "5m.volatility_ratio_14_50" for tok in audit.EXCLUDE_M1)


def _trade_frame(positions=(0, 200)):
    rows = []
    for i, p in enumerate(positions):
        rows.append({
            "pos": p, "ts": pd.Timestamp("2022-03-01") + pd.Timedelta(minutes=5 * p),
            "entry": 100.0, "target": 101.5, "stop": 98.0, "sl_pct": 0.02,
            "EXIT_POS": p + 20, "EXIT_PRICE": 101.5 if i % 2 == 0 else 98.0,
            "Y_TP_FIRST": int(i % 2 == 0), "Y_SL_FIRST": int(i % 2 == 1),
            "TIMEOUT": 0, "TP_CONTACT": int(i % 2 == 0), "TP_CLOSE": int(i % 2 == 0),
            "Y_TARGET_CLOSE": int(i % 2 == 0),
            "Y_CLOSE_FIRST": int(i % 2 == 0), "TIME_TO_TP": 20 if i % 2 == 0 else 0,
            "CLOSE_TP_EXECUTABLE": int(i % 2 == 0),
            "CLOSE_TP_NET_PCT": 0.01 if i % 2 == 0 else np.nan,
            "TIME_TO_TP_CLOSE": 20 if i % 2 == 0 else 0, "TIME_TO_SL": 0 if i % 2 == 0 else 20,
            "MAE_PCT": 0.004, "MFE_PCT": 0.016,
            "MAE_48H": -0.01, "MFE_HIGH_48H": 0.02,
            "MFE_CLOSE_48H": 0.018, "ENDPOINT_RETURN_48H": 0.005,
            "GROSS_PCT": 0.015 if i % 2 == 0 else -0.02,
            "NET_PCT": 0.010 if i % 2 == 0 else -0.025,
            "NET_R": 0.5 if i % 2 == 0 else -1.25,
            "tp_r": 0.75, "u": 1.0, "config": "x", "event_id": f"x#{p}",
        })
    return pd.DataFrame(rows)


def test_plots_render(tmp_path, monkeypatch):
    n = 900
    price = np.linspace(100, 110, n)
    idx = pd.date_range("2022-03-01", periods=n, freq="5min")
    bars = audit.Bars(idx=idx, ts=idx.to_numpy("datetime64[ns]").astype(np.int64),
                      o=price, h=price * 1.002, l=price * 0.998, c=price,
                      v=np.ones(n), atr_frac=np.full(n, ATR_FOR_SL_2PCT),
                      feats=pd.DataFrame(index=idx))
    df = _trade_frame()
    monkeypatch.setattr(audit, "OUT", tmp_path)
    audit._plot_overview(tmp_path / "overview.png", df, df, "test")
    audit._plot_candles(tmp_path / "candles.png", bars, df, df)
    assert (tmp_path / "overview.png").stat().st_size > 1000
    assert (tmp_path / "candles.png").stat().st_size > 1000


def test_markdown_render(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUT", tmp_path)
    stats = audit.trade_stats(_trade_frame(), 30.0)
    trader = {
        "naive": {"val_all": stats, "val_2022": stats, "val_2023": stats,
                  "exec_2022": stats, "exec_2023": stats},
        "selected_raw_2022": stats, "selected_m2_2022": stats,
        "selected_m2_2022_exec": stats,
        "selected_raw_2023": stats, "selected_m2_2023": stats,
        "selected_m2_2023_exec": stats,
        "random_same_n_2022": {"tp_first_rate": {"mean": 0.5, "ci95": [0.4, 0.6]}},
    }
    summary = {"generated_utc": "now", "configs": [
        {"config": "E1_down|h=2.0", "delta_auc_M2_M0_val":
         {"delta_auc": 0.01, "ci95": [0.001, 0.02]}, "bh_q": 0.03}]}
    audit._write_markdown(summary, trader, "E1_down|h=2.0", trader["naive"])
    text = (tmp_path / "event_trigger_audit.md").read_text()
    assert "2022" in text and "2023" in text
    assert "Naïf exécutable" in text
