"""Sonde Ridge CORRIGÉE: vraies cibles + baseline z5m PUR (avant FiLM).

CORRECTIONS par rapport à ridge_probe.py:
1. Utilise les vraies cibles: slope_1h_8, slope_4h_6, range_ctx_4h.pos
2. Baseline z5m AVANT modulation FiLM (pas z5m_mod contaminé)
3. Log timestep de chaque vérification pour traçabilité
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from datetime import datetime

from adan_trading_bot.models.grouped_perception import (
    GroupedRelationalPerception, build_layout, encode_state
)
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.relation_graph import load_graph_window, RelationGraph

def timestamp():
    return datetime.now().isoformat(timespec='milliseconds')

print("=" * 80)
print("SONDE RIDGE CORRIGÉE: vraies cibles + z5m pur")
print(f"[{timestamp()}] Démarrage")
print("=" * 80)

# 1. Charger le checkpoint
ckpt_path = Path('models/plan_system_one_v2_long/cascade_seed1729/best_calibrated.pt')
if not ckpt_path.exists():
    print(f"❌ ERREUR: Checkpoint introuvable: {ckpt_path}")
    sys.exit(1)

ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
print(f"[{timestamp()}] ✅ Checkpoint chargé: {ckpt_path}")

# 2. Reconstruire le modèle
registry = get_feature_registry()
contract = FeatureAvailabilityContract(registry)
graph_window = load_graph_window()
graph = RelationGraph(registry).qualify_on_raw_train(graph_window, contract)
layout = build_layout(contract.eligible_names(), contract)

model = GroupedRelationalPerception(layout, graph, contract, dim=64, z_dim=128, flat=False)
model.load_state_dict(ckpt['perception'])
model.eval()
print(f"[{timestamp()}] ✅ Modèle chargé (perception_version={model.perception_version})")

# 3. Charger les datasets
train_states = pd.read_parquet('data/plan_dataset/train_v2_stride7/states.parquet')
val_states = pd.read_parquet('data/plan_dataset/val_v2_stride7/states.parquet')
print(f"[{timestamp()}] ✅ Datasets: TRAIN={len(train_states)}, VAL={len(val_states)}")

# 4. Extraire les représentations
def extract_representations(states_df, model, layout, max_states=2000):
    """Extrait z4h, z1h_mod, z5m (PUR, avant FiLM)."""
    z4h_list, z1h_mod_list, z5m_pure_list = [], [], []
    targets = {
        'slope_1h_8': [],
        'slope_4h_6': [],
        'range_ctx_4h.pos': [],
    }
    
    for idx in range(min(len(states_df), max_states)):
        if idx % 500 == 0:
            print(f"  [{timestamp()}] Processing {idx}/{min(len(states_df), max_states)}...", end='\r')
        
        row = states_df.iloc[idx]
        
        # Vérifier que les VRAIES cibles existent
        if 'slope_1h_8' not in row or 'slope_4h_6' not in row or 'range_ctx_4h.pos' not in row:
            continue
        
        try:
            # Filtrer les métadonnées
            state_dict = {k: v for k, v in row.to_dict().items() if k in layout.names}
            
            # Encoder l'état
            encoded = encode_state(layout, state_dict)
            bar = torch.tensor(encoded['bar'], dtype=torch.float32).unsqueeze(0)
            seq = torch.tensor(encoded['seq'], dtype=torch.float32).unsqueeze(0)
            c1h = torch.tensor(encoded['c1h'], dtype=torch.float32).unsqueeze(0)
            c4h = torch.tensor(encoded['c4h'], dtype=torch.float32).unsqueeze(0)
            
            # Forward partiel
            with torch.no_grad():
                z_bar = model.bar(bar)
                z_seq = model.seq(seq)
                z1h = model.c1h(c1h)
                z4h = model.c4h(c4h)
                
                # FiLM cascade
                gamma_1h, beta_1h = model.film_4h_to_1h(z4h).chunk(2, dim=-1)
                z1h_mod = model.norm_1h((1.0 + gamma_1h) * z1h + beta_1h)
                
                # z5m PUR (AVANT modulation FiLM)
                z5m_pure = model.fuse_5m(torch.cat([z_bar, z_seq], dim=-1))
            
            z4h_list.append(z4h.squeeze().numpy())
            z1h_mod_list.append(z1h_mod.squeeze().numpy())
            z5m_pure_list.append(z5m_pure.squeeze().numpy())  # ← BASELINE NON CONTAMINÉE
            
            targets['slope_1h_8'].append(float(row['slope_1h_8']))
            targets['slope_4h_6'].append(float(row['slope_4h_6']))
            targets['range_ctx_4h.pos'].append(float(row['range_ctx_4h.pos']))
            
        except Exception as e:
            if idx < 10:
                print(f"\n❌ État {idx} erreur: {e}")
            continue
    
    print()
    return {
        'z4h': np.array(z4h_list),
        'z1h_mod': np.array(z1h_mod_list),
        'z5m_pure': np.array(z5m_pure_list),
        'targets': {k: np.array(v) for k, v in targets.items()}
    }

print(f"\n[{timestamp()}] EXTRACTION TRAIN...")
train_data = extract_representations(train_states, model, layout, max_states=3000)
print(f"[{timestamp()}] ✅ TRAIN: {len(train_data['z4h'])} états extraits")

print(f"\n[{timestamp()}] EXTRACTION VAL...")
val_data = extract_representations(val_states, model, layout, max_states=2000)
print(f"[{timestamp()}] ✅ VAL: {len(val_data['z4h'])} états extraits")

# 5. Ridge pour chaque combinaison
print("\n" + "=" * 80)
print(f"[{timestamp()}] RÉGRESSION RIDGE")
print("=" * 80)

results = []

representations = {
    'z4h': ('z4h', train_data['z4h'], val_data['z4h']),
    'z1h_mod': ('z1h_mod', train_data['z1h_mod'], val_data['z1h_mod']),
    'z5m_pure': ('z5m_pure (baseline)', train_data['z5m_pure'], val_data['z5m_pure']),
}

targets = {
    'slope_1h_8': ('slope_1h_8', train_data['targets']['slope_1h_8'], val_data['targets']['slope_1h_8']),
    'slope_4h_6': ('slope_4h_6', train_data['targets']['slope_4h_6'], val_data['targets']['slope_4h_6']),
    'range_ctx_4h.pos': ('range_ctx_4h.pos', train_data['targets']['range_ctx_4h.pos'], val_data['targets']['range_ctx_4h.pos']),
}

for repr_name, (repr_label, X_train, X_val) in representations.items():
    for target_name, (target_label, y_train, y_val) in targets.items():
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        y_pred = ridge.predict(X_val)
        r2 = r2_score(y_val, y_pred)
        
        results.append({
            'representation': repr_label,
            'target': target_label,
            'r2_val': r2
        })
        
        print(f"[{timestamp()}] {repr_label:25s} → {target_label:20s}  R²={r2:7.4f}")

# 6. Calcul des deltas
print("\n" + "=" * 80)
print(f"[{timestamp()}] ANALYSE COMPARATIVE (ΔR² = R²(rep) - R²(z5m_pure))")
print("=" * 80)

baseline_r2 = {r['target']: r['r2_val'] for r in results if r['representation'] == 'z5m_pure (baseline)'}

for repr_name in ['z4h', 'z1h_mod']:
    print(f"\n{repr_name.upper()}:")
    for target in ['slope_1h_8', 'slope_4h_6', 'range_ctx_4h.pos']:
        r2_rep = next(r['r2_val'] for r in results if r['representation'] == repr_name and r['target'] == target)
        r2_base = baseline_r2[target]
        delta = r2_rep - r2_base
        
        interpretation = ""
        if delta > 0.20:
            interpretation = "✅ Information ENCODÉE (problème downstream)"
        elif delta > 0.05:
            interpretation = "⚠️  Zone grise"
        else:
            interpretation = "❌ Représentation MORTE (besoin supervision auxiliaire)"
        
        print(f"  {target:20s}: ΔR²={delta:+7.4f}  {interpretation}")

print("\n" + "=" * 80)
print(f"[{timestamp()}] CONCLUSION")
print("=" * 80)
print("Sonde CORRIGÉE terminée. Comparer avec ridge_probe.py (cibles proxies).")
