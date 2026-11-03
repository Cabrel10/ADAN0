#!/bin/bash
# Workflow complet ADAN0 V3 training via google-colab-cli
# Usage: ./scripts/train_colab_v3.sh

set -e

SESSION="adan-v3"
GPU_TYPE="${1:-T4}"  # T4, L4, A100, ou H100
STEPS="${2:-50000}"

echo "═══════════════════════════════════════════════════════════════════"
echo "ADAN0 V3 TRAINING VIA COLAB CLI"
echo "Session: $SESSION | GPU: $GPU_TYPE | Steps: $STEPS"
echo "═══════════════════════════════════════════════════════════════════"

# 1. Provisionner GPU
echo ""
echo "[1/8] Provisioning GPU..."
colab new -s "$SESSION" --gpu "$GPU_TYPE"
sleep 5
colab status -s "$SESSION"

# 2. Installer dépendances
echo ""
echo "[2/8] Installing dependencies..."
colab install -s "$SESSION" torch numpy pandas pyarrow scikit-learn

# 3. Cloner le repo sur la VM
echo ""
echo "[3/8] Cloning ADAN0 repo on VM..."
colab exec -s "$SESSION" -- "git clone https://github.com/YOUR_USERNAME/ADAN0.git /content/ADAN0 && cd /content/ADAN0 && git checkout genspark_ai_developer"

# 4. Upload datasets
echo ""
echo "[4/8] Uploading datasets (4 files, ~65 MB)..."
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/states.parquet
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/plans.parquet
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/train_v2_stride7/manifest.json

colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/states.parquet
colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/plans.parquet
colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/val_v2_stride7/manifest.json

# 5. Upload feature_registry.json et autres configs nécessaires
echo ""
echo "[5/8] Uploading configs..."
colab upload -s "$SESSION" config/feature_registry.json /content/ADAN0/config/feature_registry.json
colab upload -s "$SESSION" config/config.yaml /content/ADAN0/config/config.yaml

# 6. Lancer training
echo ""
echo "[6/8] Starting training ($STEPS steps)..."
cat > /tmp/train_cmd.py << EOF
import sys
import os
os.chdir('/content/ADAN0')
sys.path.insert(0, '/content/ADAN0/src')

# Relancer avec subprocess pour avoir argparse
import subprocess
result = subprocess.run([
    sys.executable,
    'src/adan_trading_bot/offline/train_plan_system_one.py',
    '--train', 'data/plan_dataset/train_v2_stride7',
    '--val', 'data/plan_dataset/val_v2_stride7',
    '--steps', '$STEPS',
    '--batch', '128',
    '--lr', '3e-4',
    '--eval-every', '2500',
    '--ckpt-every', '10000',
    '--seed', '1729',
    '--out', 'models/plan_v3_residual_fix/cascade_seed1729'
], cwd='/content/ADAN0', env={**os.environ, 'PYTHONPATH': '/content/ADAN0/src'})
sys.exit(result.returncode)
EOF

colab exec -s "$SESSION" -f /tmp/train_cmd.py

# 7. Download checkpoints
echo ""
echo "[7/8] Downloading checkpoints..."
mkdir -p models/plan_v3_residual_fix/cascade_seed1729
colab download -s "$SESSION" /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt
colab download -s "$SESSION" /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/last.pt models/plan_v3_residual_fix/cascade_seed1729/last.pt || echo "No last.pt yet"

# 8. Stop VM
echo ""
echo "[8/8] Stopping VM..."
read -p "Arrêter la VM maintenant? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    colab stop -s "$SESSION"
    echo "✅ VM arrêtée"
else
    echo "⚠️  VM toujours active. Arrêtez-la avec: colab stop -s $SESSION"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "✅ WORKFLOW TERMINÉ"
echo "═══════════════════════════════════════════════════════════════════"
echo "Checkpoints dans: models/plan_v3_residual_fix/cascade_seed1729/"
echo ""
echo "VALIDATION:"
echo "  PYTHONPATH=src python scripts/auto/masking_test.py --split val --checkpoint models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt"
