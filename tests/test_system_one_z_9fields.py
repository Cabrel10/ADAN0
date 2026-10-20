"""Test unitaire vérifiant le câblage des 9 champs System-One dans snapshot_values et snapshot_to_z_features."""
import numpy as np
import pandas as pd

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.features.feature_registry import get_feature_registry, snapshot_values
from adan_trading_bot.models.system_one_core import (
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
    vals = snapshot_values(reg, snap)
    for col in SYSTEM_ONE_9_FIELD_NAMES:
        assert col in vals, f"Colonne manquante dans snapshot_values: {col}"
        assert np.isfinite(vals[col]), f"Valeur non finie pour {col}"

    # Vérification causale sous mutation du futur (i > 400)
    df_mut = df.copy()
    df_mut.iloc[401:, :4] *= 1.5
    df_mut.iloc[401:, 4] *= 2.0
    snap_mut = NestedStateBuilder(df_mut).snapshot(400)
    z_mut = snapshot_to_z_features(snap_mut)
    vals_mut = snapshot_values(reg, snap_mut)
    np.testing.assert_array_equal(z, z_mut)
    assert vals == vals_mut
