# ADAN0 Training sur Colab GPU - film_cascade_v3_residual_fix

## Configuration Runtime
**IMPORTANT:** Menu Runtime → Change runtime type → GPU (T4 ou A100)

---

## 1. Setup Environnement

```python
# Monter Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Cloner le repo
!git clone https://github.com/YOUR_USERNAME/ADAN0.git
%cd ADAN0
!git pull origin main
!git checkout genspark_ai_developer

# Installer dépendances
!pip install -q -r requirements.txt torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 2. Préparer les Données

```python
# Créer structure de dossiers
!mkdir -p data/plan_dataset data/processed/BTCUSDT_binance

# Unzipper les datasets depuis Google Drive
# (Assumant que vous avez uploadé les zips dans MyDrive/adan0/)
!unzip -q /content/drive/MyDrive/adan0/train_v2_stride7_*.zip -d data/plan_dataset/
!unzip -q /content/drive/MyDrive/adan0/val_v2_stride7_*.zip -d data/plan_dataset/

# Vérifier
!ls -lh data/plan_dataset/train_v2_stride7/
!ls -lh data/plan_dataset/val_v2_stride7/
```

---

## 3. Vérifier GPU et Architecture

```python
import torch
print(f"GPU disponible: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"CUDA version: {torch.version.cuda}")

# Vérifier l'architecture corrigée
import sys
sys.path.insert(0, 'src')
from adan_trading_bot.models.grouped_perception import GroupedRelationalPerception
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.relation_graph import load_graph_window, RelationGraph
from adan_trading_bot.models.grouped_perception import build_layout

registry = get_feature_registry()
contract = FeatureAvailabilityContract(registry)
graph_window = load_graph_window()
graph = RelationGraph(registry).qualify_on_raw_train(graph_window, contract)
layout = build_layout(contract.eligible_names(), contract)

model = GroupedRelationalPerception(layout, graph, contract, dim=64, z_dim=128, flat=False)
print(f"\n✅ Architecture: {model.perception_version}")
print(f"   Paramètres: {sum(p.numel() for p in model.parameters()):,}")
```

---

## 4. Lancer Training 50K steps (GPU)

```bash
%%bash
export PYTHONPATH=/content/ADAN0/src

nohup python src/adan_trading_bot/offline/train_plan_system_one.py \
  --train data/plan_dataset/train_v2_stride7 \
  --val data/plan_dataset/val_v2_stride7 \
  --steps 50000 \
  --batch 128 \
  --lr 3e-4 \
  --eval-every 2500 \
  --ckpt-every 10000 \
  --seed 1729 \
  --out models/plan_v3_residual_fix/cascade_seed1729 \
  > training.log 2>&1 &

echo $! > training.pid
echo "Training lancé: PID $(cat training.pid)"
```

---

## 5. Monitoring en Temps Réel

```python
import time
import subprocess

def tail_log(n=30):
    try:
        result = subprocess.run(['tail', f'-{n}', 'training.log'], 
                              capture_output=True, text=True)
        print(result.stdout)
    except:
        print("Pas encore de log")

# Afficher les dernières lignes toutes les 60 secondes
for i in range(100):  # 100 minutes max
    print(f"\n{'='*80}")
    print(f"Monitoring - Itération {i+1}")
    print('='*80)
    tail_log(40)
    time.sleep(60)
```

---

## 6. Vérifier Checkpoints

```bash
!ls -lh models/plan_v3_residual_fix/cascade_seed1729/
```

---

## 7. Télécharger les Checkpoints vers Drive

```python
import shutil
from pathlib import Path

# Copier les checkpoints vers Google Drive
drive_output = Path('/content/drive/MyDrive/adan0/checkpoints_v3')
drive_output.mkdir(parents=True, exist_ok=True)

local_ckpts = Path('models/plan_v3_residual_fix/cascade_seed1729')
if local_ckpts.exists():
    for ckpt in local_ckpts.glob('*.pt'):
        shutil.copy(ckpt, drive_output / ckpt.name)
        print(f"✅ Copié: {ckpt.name}")
    
    # Copier aussi le log
    shutil.copy('training.log', drive_output / 'training.log')
    print(f"\n✅ Checkpoints sauvegardés dans: {drive_output}")
else:
    print("❌ Pas de checkpoints trouvés")
```

---

## 8. Test de Validation Post-Training

```python
# Une fois training terminé, tester le masquage
!PYTHONPATH=src python scripts/auto/masking_test.py \
  --split val \
  --checkpoint models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt
```

---

## NOTES

- **Durée estimée (50K steps, T4)**: ~6-8 heures
- **Durée estimée (50K steps, A100)**: ~2-3 heures
- **RAM requise**: ~12 GB
- **Storage**: ~2 GB (checkpoints + logs)

**Critère de succès:**
- NLL VAL doit descendre sous 0.45 (vs 0.487 du v2)
- Test masquage: ΔNL > +0.02 quand c1h/c4h masqués
- EV sur VAL: amélioration significative vs baseline 5m seul
