"""Sonde Ridge: mesurer si z4h et z1h encodent l'information 1h/4h.

Stratégie:
1. Charger checkpoint cascade_seed1729
2. Extraire z4h, z1h_mod, z5m_mod sur TRAIN et VAL
3. Ridge pour prédire slope_4h_6, range_ctx_4h.pos depuis z4h
4. Ridge pour prédire slope_1h_8 depuis z1h_mod
5. Baseline: prédire les mêmes cibles depuis z5m_mod (comparaison)
6. Rapporter R² VAL pour chaque (représentation, cible)

Si ΔR² = R²(z4h) - R²(z5m) > 0.20 sur cibles 4h => info encodée, problème downstream
Si ΔR² < 0.05 => représentation morte, besoin supervision auxiliaire
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from adan_trading_bot.models.grouped_perception import (
    GroupedRelationalPerception, build_layout, encode_state, encode_plan
)
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.relation_graph import load_graph_window, RelationGraph

print("=" * 80)
print("SONDE RIDGE: z4h, z1h_mod, z5m_mod")
print("=" * 80)

# 1. Charger le checkpoint
ckpt_path = Path('models/plan_system_one_v2_long/cascade_seed1729/best_calibrated.pt')
if not ckpt_path.exists():
    print(f"❌ ERREUR: Checkpoint introuvable: {ckpt_path}")
    sys.exit(1)

ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
print(f"✅ Checkpoint chargé: {ckpt_path}")
val_nll = ckpt.get('val_nll', 'N/A')
if val_nll != 'N/A':
    print(f"   NLL VAL: {val_nll:.6f}")
else:
    print(f"   NLL VAL: {val_nll}")

# 2. Reconstruire le modèle
registry = get_feature_registry()
contract = FeatureAvailabilityContract(registry)
graph_window = load_graph_window()
graph = RelationGraph(registry).qualify_on_raw_train(graph_window, contract)
layout = build_layout(contract.eligible_names(), contract)

model = GroupedRelationalPerception(layout, graph, contract, dim=64, z_dim=128, flat=False)
model.load_state_dict(ckpt['perception'])
model.eval()
print(f"✅ Modèle chargé (perception_version={model.perception_version})")

# 3. Charger les datasets
train_states = pd.read_parquet('data/plan_dataset/train_v2_stride7/states.parquet')
val_states = pd.read_parquet('data/plan_dataset/val_v2_stride7/states.parquet')
print(f"✅ Datasets: TRAIN={len(train_states)}, VAL={len(val_states)}")

# 4. Extraire les représentations
def extract_representations(states_df, model, layout, max_states=2000):
    """Extrait z4h, z1h_mod, z5m_mod pour chaque état."""
    z4h_list, z1h_mod_list, z5m_mod_list = [], [], []
    targets = {
        'pos_in_4h': [],      # proxy: position dans le range 4h (0-1)
        'pos_in_1h': [],      # proxy: position dans le range 1h (0-1)
        'phase_4h': [],       # phase 4h (0-11)
    }
    
    for idx in range(min(len(states_df), max_states)):
        if idx % 500 == 0:
            print(f"  Processing {idx}/{min(len(states_df), max_states)}...", end='\r')
        
        row = states_df.iloc[idx]
        
        # Vérifier que les cibles existent
        if 'c4h.pos_in_4h' not in row or 'c1h.pos_in_1h' not in row or 'c4h.phase_4h' not in row:
            continue
        
        try:
            # Filtrer les métadonnées (seules les features du layout)
            state_dict = {k: v for k, v in row.to_dict().items() if k in layout.names}
            
            # Encoder l'état
            encoded = encode_state(layout, state_dict)
            bar = torch.tensor(encoded['bar'], dtype=torch.float32).unsqueeze(0)
            seq = torch.tensor(encoded['seq'], dtype=torch.float32).unsqueeze(0)
            c1h = torch.tensor(encoded['c1h'], dtype=torch.float32).unsqueeze(0)
            c4h = torch.tensor(encoded['c4h'], dtype=torch.float32).unsqueeze(0)
            
            # Forward partiel pour extraire les représentations intermédiaires
            with torch.no_grad():
                z_bar = model.bar(bar)
                z_seq = model.seq(seq)
                z1h = model.c1h(c1h)
                z4h = model.c4h(c4h)
                
                # FiLM cascade
                gamma_1h, beta_1h = model.film_4h_to_1h(z4h).chunk(2, dim=-1)
                z1h_mod = model.norm_1h((1.0 + gamma_1h) * z1h + beta_1h)
                
                z5m = model.fuse_5m(torch.cat([z_bar, z_seq], dim=-1))
                gamma_5m, beta_5m = model.film_1h_to_5m(z1h_mod).chunk(2, dim=-1)
                z5m_mod = model.norm_5m((1.0 + gamma_5m) * z5m + beta_5m)
            
            z4h_list.append(z4h.squeeze().numpy())
            z1h_mod_list.append(z1h_mod.squeeze().numpy())
            z5m_mod_list.append(z5m_mod.squeeze().numpy())
            
            targets['pos_in_4h'].append(float(row['c4h.pos_in_4h']))
            targets['pos_in_1h'].append(float(row['c1h.pos_in_1h']))
            targets['phase_4h'].append(float(row['c4h.phase_4h']))
            
        except Exception as e:
            if idx < 10:  # Debug premiers états
                print(f"\n❌ État {idx} erreur: {e}")
            continue
    
    print()
    return {
        'z4h': np.array(z4h_list),
        'z1h_mod': np.array(z1h_mod_list),
        'z5m_mod': np.array(z5m_mod_list),
        'targets': {k: np.array(v) for k, v in targets.items()}
    }

print("\n5. EXTRACTION TRAIN...")
train_data = extract_representations(train_states, model, layout, max_states=3000)
print(f"✅ TRAIN: {len(train_data['z4h'])} états extraits")

print("\n6. EXTRACTION VAL...")
val_data = extract_representations(val_states, model, layout, max_states=2000)
print(f"✅ VAL: {len(val_data['z4h'])} états extraits")

# 7. Ridge pour chaque combinaison (représentation, cible)
print("\n" + "=" * 80)
print("7. RÉGRESSION RIDGE")
print("=" * 80)

results = []

representations = {
    'z4h': ('z4h', train_data['z4h'], val_data['z4h']),
    'z1h_mod': ('z1h_mod', train_data['z1h_mod'], val_data['z1h_mod']),
    'z5m_mod': ('z5m_mod (baseline)', train_data['z5m_mod'], val_data['z5m_mod']),
}

targets = {
    'pos_in_4h': ('pos_in_4h', train_data['targets']['pos_in_4h'], val_data['targets']['pos_in_4h']),
    'pos_in_1h': ('pos_in_1h', train_data['targets']['pos_in_1h'], val_data['targets']['pos_in_1h']),
    'phase_4h': ('phase_4h', train_data['targets']['phase_4h'], val_data['targets']['phase_4h']),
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
        
        print(f"{repr_label:20s} → {target_label:20s}  R²={r2:7.4f}")

# 8. Calcul des deltas critiques
print("\n" + "=" * 80)
print("8. ANALYSE COMPARATIVE (ΔR² = R²(rep) - R²(z5m_baseline))")
print("=" * 80)

baseline_r2 = {r['target']: r['r2_val'] for r in results if r['representation'] == 'z5m_mod (baseline)'}

for repr_name in ['z4h', 'z1h_mod']:
    print(f"\n{repr_name.upper()}:")
    for target in ['pos_in_4h', 'pos_in_1h', 'phase_4h']:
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
print("CONCLUSION")
print("=" * 80)
print("Sonde terminée. Transmettre les ΔR² pour décision architecturale.")
