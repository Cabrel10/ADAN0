#!/bin/bash
# Training ADAN0 V3 sur Colab - Syntaxe correcte basée sur --help
set -e

SESSION="adan-v3"
GPU="T4"
STEPS="50000"

echo "═══════════════════════════════════════════════════════════════════"
echo "ADAN0 V3 COLAB TRAINING - $GPU ($STEPS steps)"
echo "═══════════════════════════════════════════════════════════════════"

# 1. Provision GPU
echo "[1/6] Provisioning $GPU..."
colab new -s "$SESSION" --gpu "$GPU"
sleep 5

# 2. Install deps
echo "[2/6] Installing dependencies..."
colab install -s "$SESSION" torch numpy pandas pyarrow scikit-learn

# 3. Setup directories via Python script
echo "[3/6] Creating directories..."
cat > /tmp/setup_dirs.py << 'EOF'
import os
dirs = [
    '/content/ADAN0/data/plan_dataset/train_v2_stride7',
    '/content/ADAN0/data/plan_dataset/val_v2_stride7',
    '/content/ADAN0/config',
    '/content/ADAN0/src',
    '/content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729'
]
for d in dirs:
    os.makedirs(d, exist_ok=True)
print(f"✅ Created {len(dirs)} directories")
EOF
colab exec -s "$SESSION" -f /tmp/setup_dirs.py

# 4. Upload datasets (6 files)
echo "[4/6] Uploading datasets..."
for split in train val; do
    for file in states.parquet plans.parquet manifest.json; do
        echo "  Uploading $split/$file..."
        colab upload -s "$SESSION" \
            "data/plan_dataset/${split}_v2_stride7/$file" \
            "/content/ADAN0/data/plan_dataset/${split}_v2_stride7/$file"
    done
done

# 5. Upload code source (récursif)
echo "[5/6] Uploading source code..."
# Workaround: zip puis upload puis unzip (colab upload ne supporte pas -r)
cd src
tar czf /tmp/src.tar.gz .
cd ..
colab upload -s "$SESSION" /tmp/src.tar.gz /content/ADAN0/src.tar.gz

cat > /tmp/extract_src.py << 'EOF'
import tarfile
with tarfile.open('/content/ADAN0/src.tar.gz', 'r:gz') as tar:
    tar.extractall('/content/ADAN0/src')
print("✅ Source code extracted")
EOF
colab exec -s "$SESSION" -f /tmp/extract_src.py

# Upload configs
colab upload -s "$SESSION" config/feature_registry.json /content/ADAN0/config/feature_registry.json
colab upload -s "$SESSION" config/config.yaml /content/ADAN0/config/config.yaml

# 6. Launch training
echo "[6/6] Starting training ($STEPS steps)..."
cat > /tmp/train_v3.py << EOF
import sys, os, subprocess

os.chdir('/content/ADAN0')
sys.path.insert(0, '/content/ADAN0/src')

print("Starting training...")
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
], env={**os.environ, 'PYTHONPATH': '/content/ADAN0/src'})

print(f"Training finished with code {result.returncode}")
sys.exit(result.returncode)
EOF

colab exec -s "$SESSION" -f /tmp/train_v3.py --timeout 28800  # 8 heures max

# 7. Download checkpoints
echo ""
echo "═══════════════════════════════════════════════════════════════════"
echo "DOWNLOADING CHECKPOINTS"
echo "═══════════════════════════════════════════════════════════════════"
mkdir -p models/plan_v3_residual_fix/cascade_seed1729
colab download -s "$SESSION" \
    /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt \
    models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt

colab download -s "$SESSION" \
    /content/ADAN0/models/plan_v3_residual_fix/cascade_seed1729/last.pt \
    models/plan_v3_residual_fix/cascade_seed1729/last.pt || echo "No last.pt"

echo ""
echo "✅ Training complete! Checkpoints downloaded."
echo ""
echo "NEXT: Test de masquage"
echo "  PYTHONPATH=src python scripts/auto/masking_test.py --split val --checkpoint models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt"
