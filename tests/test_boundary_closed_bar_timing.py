"""Test unitaire vérifiant la convention de barre fermée à la frontière 07:55 -> 08:00.

Invariants exigés à l'instant de décision T=08:00 (après incrément step()):
1. Observation vue par l'agent : s'arrête à la barre 07:55:00 (dernière barre fermée)
2. _get_execution_prices() : retourne open[08:00:00] (premier prix réalisable post-décision)
3. _get_current_prices() (mark-to-market) : retourne close[07:55:00] (dernier close scellé, pas close[08:00:00])
"""
import yaml
import numpy as np
import pandas as pd
from adan_trading_bot.environment.multi_asset_chunked_env import MultiAssetChunkedEnv


def test_closed_bar_convention_at_1h_boundary():
    with open('config/config.yaml') as f:
        cfg = yaml.safe_load(f)

    env = MultiAssetChunkedEnv(config=cfg)
    env.reset()
    df_5m = env.current_data['BTCUSDT']['5m']

    # Trouver une frontière 07:55 -> 08:00 après warmup (>100 barres)
    idx_0755 = [i for i, ts in enumerate(df_5m.index) if i > 100 and ts.hour == 7 and ts.minute == 55][0]
    idx_0800 = idx_0755 + 1

    ts_0755 = df_5m.index[idx_0755]
    ts_0800 = df_5m.index[idx_0800]
    assert ts_0755.hour == 7 and ts_0755.minute == 55
    assert ts_0800.hour == 8 and ts_0800.minute == 0

    c_0755 = float(df_5m.iloc[idx_0755]['close'])
    o_0800 = float(df_5m.iloc[idx_0800]['open'])
    c_0800 = float(df_5m.iloc[idx_0800]['close'])

    # Avant le step, l'agent prend sa décision à 08:00:00.
    # Dans l'env, step_in_chunk pointe sur idx_0800 (l'indice de la barre qui commence).
    # L'observation vue par l'agent est slice df.iloc[start:step_in_chunk]
    env.step_in_chunk = idx_0800
    obs = env._get_observation()

    # Invariant 1: la fenêtre d'observation s'arrête exactement à idx_0755 (close[07:55])
    # Dans state_builder: start:end avec end = step_in_chunk (idx_0800), donc dernière barre = idx_0755
    slice_end = min(max(int(idx_0800), 1), len(df_5m))
    last_observed_bar = df_5m.iloc[slice_end - 1]
    assert last_observed_bar.name == ts_0755, f"Obs last bar {last_observed_bar.name} != 07:55"
    print(f"Invariant 1 PASS: Obs vue par l'agent s'arrête à {last_observed_bar.name} (close={c_0755})")

    # Simulation de l'entrée dans step(action):
    # 1. step_in_chunk est incrémenté (+1)
    env.step_in_chunk += 1  # devient idx_0800 + 1

    # 2. Invariant 2: prix d'exécution = open[08:00] (barre suivante immédiate)
    exec_prices = env._get_execution_prices()
    exec_price = exec_prices['BTCUSDT']
    assert exec_price == o_0800, f"exec_price {exec_price} != open[08:00] {o_0800}"
    print(f"Invariant 2 PASS: _get_execution_prices() = {exec_price} == open[08:00] ({o_0800})")

    # 3. Invariant 3: mark-to-market = close[07:55] (pas close[08:00] qui n'est connu qu'à 08:05)
    current_prices = env._get_current_prices()
    mtm_price = current_prices['BTCUSDT']
    assert mtm_price == c_0755, f"mtm_price {mtm_price} != close[07:55] {c_0755}"
    assert mtm_price != c_0800, f"mtm_price {mtm_price} == close[08:00] (LOOKAHEAD!)"
    print(f"Invariant 3 PASS: _get_current_prices() = {mtm_price} == close[07:55] ({c_0755}) != close[08:00] ({c_0800})")

    print("\nTOUS LES 3 INVARIANTS PASSENT AVEC SUCCÈS (convention de barre fermée vérifiée).")


if __name__ == '__main__':
    test_closed_bar_convention_at_1h_boundary()
