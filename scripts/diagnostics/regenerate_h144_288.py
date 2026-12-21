"""Régénérer TRAIN et VAL avec horizons [144, 288] uniquement.
Sauvegarde dans data/plan_dataset/{train,val}_h144_288.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

import pandas as pd
from adan_trading_bot.offline.build_plan_dataset import build

bars = pd.read_parquet('data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet')

print("=" * 80)
print("RÉGÉNÉRATION TRAIN avec horizons [144, 288]")
print("=" * 80)

states_train, plans_train, manifest_train = build(
    bars,
    split='train',
    max_states=8000,
    stride=7,
    horizons=(144, 288),
    extended_sl_grid=True
)

out_train = Path('data/plan_dataset/train_h144_288')
out_train.mkdir(parents=True, exist_ok=True)
states_train.to_parquet(out_train / 'states.parquet')
plans_train.to_parquet(out_train / 'plans.parquet')
manifest_train.to_json(out_train / 'manifest.json', orient='records', indent=2)

print(f"\n✅ TRAIN sauvegardé dans {out_train}")
print(f"   États: {len(states_train)}")
print(f"   Plans: {len(plans_train)}")
print(f"   Horizons: {plans_train.horizon.value_counts().to_dict()}")

print("\n" + "=" * 80)
print("RÉGÉNÉRATION VAL avec horizons [144, 288]")
print("=" * 80)

states_val, plans_val, manifest_val = build(
    bars,
    split='val',
    max_states=6000,
    stride=7,
    horizons=(144, 288),
    extended_sl_grid=True
)

out_val = Path('data/plan_dataset/val_h144_288')
out_val.mkdir(parents=True, exist_ok=True)
states_val.to_parquet(out_val / 'states.parquet')
plans_val.to_parquet(out_val / 'plans.parquet')
manifest_val.to_json(out_val / 'manifest.json', orient='records', indent=2)

print(f"\n✅ VAL sauvegardé dans {out_val}")
print(f"   États: {len(states_val)}")
print(f"   Plans: {len(plans_val)}")
print(f"   Horizons: {plans_val.horizon.value_counts().to_dict()}")

print("\n" + "=" * 80)
print("VÉRIFICATION: Aucun horizon 48 ne doit être présent")
print("=" * 80)
assert 48 not in plans_train.horizon.unique(), "ERREUR: horizon 48 présent dans TRAIN"
assert 48 not in plans_val.horizon.unique(), "ERREUR: horizon 48 présent dans VAL"
print("✅ Contrat respecté: uniquement horizons 144 et 288")
