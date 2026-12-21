#!/bin/bash
# Training ADAN0 V3 sur Colab - Version simplifiée fonctionnelle
set -e

SESSION="adan-v3"
GPU="T4"
STEPS="50000"

echo "═══════════════════════════════════════════════════════════════════"
echo "ADAN0 V3 TRAINING - $GPU - $STEPS steps"
echo "═══════════════════════════════════════════════════════════════════"

# 1. Provision GPU
echo "[1/7] Provisioning $GPU..."
colab new -s "$SESSION" --gpu "$GPU"
sleep 3

# 2. Install deps
echo "[2/7] Installing dependencies..."
colab install -s "$SESSION" torch numpy pandas pyarrow scikit-learn

# 3. Create directories and clone via Python script
echo "[3/7] Setting up environment..."
cat > /tmp/setup.py << 'EOF'
import subprocess, os
os.makedirs('/content/ADAN0/data/plan_dataset/train_v2_stride7', exist_ok=True)
os.makedirs('/content/ADAN0/data/plan_dataset/val_v2_stride7', exist_ok=True)
os.makedirs('/content/ADAN0/config', exist_ok=True)
os.makedirs('/content/ADAN0/src', exist_ok=True)
print("✅ Directories created")
EOF
colab exec -s "$SESSION" -f /tmp/setup.py

# 4. Upload datasets
echo "[4/7] Uploading datasets..."
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/states.parquet
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/train_v2_stride7/plans.parquet
colab upload -s "$SESSION" data/plan_dataset/train_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/train_v2_stride7/manifest.json

colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/states.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/states.parquet
colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/plans.parquet /content/ADAN0/data/plan_dataset/val_v2_stride7/plans.parquet
colab upload -s "$SESSION" data/plan_dataset/val_v2_stride7/manifest.json /content/ADAN0/data/plan_dataset/val_v2_stride7/manifest.json

# 5. Upload code
echo "[5/7] Uploading source code..."
colab upload -s "$SESSION" -r src/ /content/ADAN0/src/
colab upload -s "$SESSION" config/feature_registry.json /content/ADAN0/config/feature_registry.json
colab upload -s "$SESSION" config/config.yaml /content/ADAN0/config/config.yaml

# 6. Launch training
echo "[6/7] Starting training ($STEPS steps)..."
cat > /tmp/train.py << EOF
import sys, os, subprocess
os.chdir('/content/ADAN0')
sys.path.insert(0, '/content/ADAN0/src')
result = subprocess.run([
    sys.executable, 'src/adan_trading_bot/offline/train_plan_system_one.py',
    '--train', 'data/plan_dataset/train_v2_stride7',
    '--val', 'data/plan_dataset/val_v2_stride7',
    '--steps', '$STEPS',
    '--batch', '128',
    '--lr', '3e-4',
    '--eval-every', '2500',
    '--ckpt-every', '10000',
    '--seed', '1729',
    '--out', 'models/plan_v3_residual_fix/cascade_seed1729'
], env={**os.environ, 'PYTHONPATH': '/content/ADAN0/src'})
sys.exit(result.returncode)
EOF
colab exec -s "$SESSION" -f /tmp/train.py

# 7. Download checkpoints
echo "[7/7] Downloading checkpoints..."
mkdir -p models/plan_v3_residual_fix/cascade_seed1729
colab download -s "$SESSION" /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt || echo "No best_calibrated.pt yet"
colab download -s "$SESSION" /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/last.pt models/plan_v3_residual_fix/cascade_seed1729/last.pt || echo "No last.pt yet"

echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "✅ TRAINING COMPLETE"
echo "═══════════════════════════════════════════════════════════════════"
