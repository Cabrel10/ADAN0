"""Test unitaire vérifiant le câblage des 9 champs System-One dans snapshot_values, layout.names, snapshot_to_z_features,
le refus d'état sans substitution par 0.0, et le nesting temporel (1h/4h running containers depuis le 5m courant)."""
import dataclasses
import numpy as np
import pandas as pd
import pytest

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.features.feature_registry import get_feature_registry, snapshot_values
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.models.grouped_perception import build_layout
from adan_trading_bot.models.system_one_core import (
    _extract_shape_vec,
    snapshot_to_z_features,
    Z_FEATURES_DIM,
    SYSTEM_ONE_9_FIELD_NAMES,
    Z_FEATURE_NAMES,
)


def _sample_df(n=600, seed=7):
    rng = np.random.default_rng(seed)
    mid = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    return pd.DataFrame(
        {
            "open": mid,
            "high": mid * 1.006,
            "low": mid * 0.994,
            "close": mid * 1.001,
            "volume": rng.uniform(1.0, 3.0, n),
        },
        index=pd.date_range("2020-01-01", periods=n, freq="5min"),
    )


def test_wire_9_fields_into_z_and_snapshot_values():
    df = _sample_df()
    builder = NestedStateBuilder(df)
    snap = builder.snapshot(400)
    assert snap.integrity_ok is True

    z = snapshot_to_z_features(snap)
    assert z.ndim == 2
    assert z.shape[0] == 1
    assert z.shape[1] > 88
    assert z.shape[1] == Z_FEATURES_DIM == len(Z_FEATURE_NAMES) == 174
    assert np.isfinite(z).all()

    reg = get_feature_registry()
    contract = FeatureAvailabilityContract(reg)
    layout = build_layout(contract.eligible_names(), contract)
    vals = snapshot_values(reg, snap)
    for col in SYSTEM_ONE_9_FIELD_NAMES:
        assert col in vals, f"Colonne manquante dans snapshot_values: {col}"
        assert np.isfinite(vals[col]), f"Valeur non finie pour {col}"
        assert col in layout.names, f"Colonne absente de layout.names: {col}"
        entry = contract.require(col)
        assert entry.future_safe == "VERIFIED"

    # Vérification causale sous mutation du futur (i > 400, x7 OHLC, x5 volume)
    df_mut = df.copy()
    df_mut.iloc[401:, :4] *= 7.0
    df_mut.iloc[401:, 4] *= 5.0
    snap_mut = NestedStateBuilder(df_mut).snapshot(400)
    z_mut = snapshot_to_z_features(snap_mut)
    vals_mut = snapshot_values(reg, snap_mut)
    np.testing.assert_array_equal(z, z_mut)
    assert vals == vals_mut


def test_extract_shape_vec_rejects_missing_or_none_never_zero():
    with pytest.raises(ValueError, match="Refus d'état"):
        _extract_shape_vec(None)
    with pytest.raises(ValueError, match="Refus d'état"):
        _extract_shape_vec({"body_signed": 0.1})

    df = _sample_df()
    snap = NestedStateBuilder(df).snapshot(400)
    partial_shapes = dict(snap.candle_shapes_5m)
    partial_shapes.pop(3)
    broken_snap = dataclasses.replace(snap, candle_shapes_5m=partial_shapes)
    with pytest.raises(ValueError, match="Refus d'état"):
        snapshot_to_z_features(broken_snap)


def test_temporal_nesting_1h_open_and_running_high_and_sweep():
    df = _sample_df(n=600, seed=11)
    # Trouver l'indice correspondant à 2020-01-02 11:00:00 (k=1) et 11:05:00 (k=2)
    idx_1100 = df.index.get_loc(pd.Timestamp("2020-01-02 11:00:00"))
    idx_1105 = idx_1100 + 1
    assert df.index[idx_1105] == pd.Timestamp("2020-01-02 11:05:00")

    # Manipuler 11:00 et 11:05 pour tester explicitement :
    # 1) open de la 1h à 11:05 == open de la 5m de 11:00
    # 2) running_high à 11:05 == max(high[11:00], high[11:05])
    # 3) sweep_high_1h mis à jour à la 5m courante (11:05 dépasse prev_1h.high et clôture sous prev_1h.high)
    prev_hour_slice = df.iloc[idx_1100 - 12:idx_1100]
    prev_1h_high = float(prev_hour_slice["high"].max())

    df.iloc[idx_1100, df.columns.get_loc("open")] = prev_1h_high - 1.0
    df.iloc[idx_1100, df.columns.get_loc("high")] = prev_1h_high - 0.2
    df.iloc[idx_1100, df.columns.get_loc("low")] = prev_1h_high - 1.5
    df.iloc[idx_1100, df.columns.get_loc("close")] = prev_1h_high - 0.5

    # À 11:05, mèche au-dessus de prev_1h_high (+0.8), clôture réintégrée sous prev_1h_high (-0.3)
    df.iloc[idx_1105, df.columns.get_loc("open")] = prev_1h_high - 0.5
    df.iloc[idx_1105, df.columns.get_loc("high")] = prev_1h_high + 0.8
    df.iloc[idx_1105, df.columns.get_loc("low")] = prev_1h_high - 1.2
    df.iloc[idx_1105, df.columns.get_loc("close")] = prev_1h_high - 0.3

    builder = NestedStateBuilder(df)
    snap_1100 = builder.snapshot(idx_1100)
    snap_1105 = builder.snapshot(idx_1105)

    # Test 1 : open de la 1h à 11:05 == open de 11:00
    assert np.isclose(snap_1105.running_1h[0], float(df["open"].iloc[idx_1100]))
    # Test 2 : running_high à 11:05 couvre 11:00–11:05
    expected_run_hi = max(float(df["high"].iloc[idx_1100]), float(df["high"].iloc[idx_1105]))
    assert np.isclose(snap_1105.running_1h[1], expected_run_hi)
    # Test 3 : sweep_high_1h est 0 à 11:00 et passe à 1 à la 5m courante (11:05)
    assert snap_1100.sweep_high_1h == 0
    assert snap_1105.sweep_high_1h == 1
