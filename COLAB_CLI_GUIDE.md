# ADAN0 V3 Training avec google-colab-cli

## Workflow Automatisé (Recommandé)

```bash
# Lancement one-liner
./colab_quick_start.sh T4 50000

# OU avec GPU plus puissant
./colab_quick_start.sh A100 50000
```

Le script gère automatiquement:
1. Provisioning GPU
2. Upload des datasets
3. Training
4. Download des checkpoints

---

## Workflow Manuel (Contrôle Total)

### 1. Provisionner GPU

```bash
colab new -s adan-v3 --gpu T4
colab status -s adan-v3
```

GPUs disponibles: `T4` (gratuit), `L4`, `A100`, `H100` (Pro)

### 2. Installer Dépendances

```bash
colab install -s adan-v3 torch numpy pandas pyarrow scikit-learn
```

### 3. Cloner le Repo

```bash
colab exec -s adan-v3 -c "git clone https://github.com/YOUR_USER/ADAN0.git /content/ADAN0 && cd /content/ADAN0 && git checkout genspark_ai_developer"
```

### 4. Upload Datasets

```bash
# Train
colab upload -s adan-v3 data/plan_dataset/train_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/states.parquet
colab upload -s adan-v3 data/plan_dataset/train_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/plans.parquet
colab upload -s adan-v3 data/plan_dataset/train_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/train_v2_stride7/manifest.json

# Val
colab upload -s adan-v3 data/plan_dataset/val_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/states.parquet
colab upload -s adan-v3 data/plan_dataset/val_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/plans.parquet
colab upload -s adan-v3 data/plan_dataset/val_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/val_v2_stride7/manifest.json

# Configs
colab upload -s adan-v3 config/feature_registry.json /content/ADAN0/config/feature_registry.json
colab upload -s adan-v3 config/config.yaml /content/ADAN0/config/config.yaml
```

### 5. Lancer Training

```bash
# Créer wrapper script
cat > /tmp/train_wrapper.py << 'EOF'
import sys, os, subprocess
os.chdir('/content/ADAN0')
sys.path.insert(0, '/content/ADAN0/src')
result = subprocess.run([
    sys.executable, 'src/adan_trading_bot/offline/train_plan_system_one.py',
    '--train', 'data/plan_dataset/train_v2_stride7',
    '--val', 'data/plan_dataset/val_v2_stride7',
    '--steps', '50000',
    '--batch', '128',
    '--lr', '3e-4',
    '--eval-every', '2500',
    '--ckpt-every', '10000',
    '--seed', '1729',
    '--out', 'models/plan_v3_residual_fix/cascade_seed1729'
], env={**os.environ, 'PYTHONPATH': '/content/ADAN0/src'})
sys.exit(result.returncode)
EOF

colab exec -s adan-v3 -f /tmp/train_wrapper.py
```

### 6. Monitoring

```bash
# Logs en temps réel (autre terminal)
colab log -s adan-v3 -n 50

# Status GPU/RAM
colab status -s adan-v3
```

### 7. Download Checkpoints

```bash
mkdir -p models/plan_v3_residual_fix/cascade_seed1729
colab download -s adan-v3 /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt
colab download -s adan-v3 /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/last.pt models/plan_v3_residual_fix/cascade_seed1729/last.pt
```

### 8. Arrêter VM

```bash
colab stop -s adan-v3
```

**IMPORTANT:** Toujours arrêter la VM après usage pour ne pas gaspiller compute units.

---

## Mode Éphémère (Ultra-Simple)

```bash
# Provisionne, exécute, détruit automatiquement
colab run --gpu T4 src/adan_trading_bot/offline/train_plan_system_one.py

# ⚠️  Limite: pas de contrôle sur les checkpoints, pas de monitoring
```

---

## Commandes Utiles

```bash
# Lister sessions actives
colab sessions

# Console interactive
colab console -s adan-v3

# Exécuter commande shell
colab exec -s adan-v3 -c "ls -lh /content/ADAN0/models/"

# Update CLI
colab update --install
```

---

## Durées Estimées

| GPU | 50K steps | 100K steps |
|---|---|---|
| T4 (gratuit) | 6-8h | 12-16h |
| L4 | 4-5h | 8-10h |
| A100 (Pro) | 2-3h | 4-6h |
| H100 (Pro) | 1-1.5h | 2-3h |

---

## Validation Post-Training

```bash
# Test masquage (critère principal)
PYTHONPATH=src python scripts/auto/masking_test.py \
  --split val \
  --checkpoint models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt

# ✅ SUCCÈS si: ΔNL > +0.02 quand c1h/c4h masqués

# Test EV
PYTHONPATH=src python scripts/auto/selection_test.py \
  --split val \
  --checkpoint models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt
```

---

## Troubleshooting

**Session n'existe pas:**
```bash
colab sessions  # Vérifier le nom exact
```

**Upload échoue:**
```bash
# Vérifier que le fichier existe localement
ls -lh data/plan_dataset/train_v2_stride7/states.parquet
```

**Training crash:**
```bash
colab log -s adan-v3 -n 100  # Voir les logs complets
```

**VM bloquée:**
```bash
colab stop -s adan-v3 --force
```
