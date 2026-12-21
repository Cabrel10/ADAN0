#!/bin/bash
# Script de lancement training V3 - Architecture film_cascade_v3_residual_fix
# Usage: ./launch_training_v3.sh

cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0

# Kill any existing training
pkill -9 -f train_plan_system_one 2>/dev/null || true
sleep 2

echo "═══════════════════════════════════════════════════════════════════"
echo "LANCEMENT TRAINING V3 LOCAL"
echo "═══════════════════════════════════════════════════════════════════"
echo "Architecture: film_cascade_v3_residual_fix"
echo "Steps: 10000"
echo "Durée estimée: 3-4 heures"
echo ""

# Launch
export PYTHONPATH=/home/ubuntu/webapp/MORNINGSTAR/ADAN0/src
nohup /home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python -u \
  src/adan_trading_bot/offline/train_plan_system_one.py \
  --train data/plan_dataset/train_v2_stride7 \
  --val data/plan_dataset/val_v2_stride7 \
  --steps 10000 \
  --batch 96 \
  --lr 3e-4 \
  --eval-every 1000 \
  --ckpt-every 2500 \
  --seed 1729 \
  --out models/plan_v3_residual_fix/cascade_seed1729 \
  </dev/null > /tmp/train_v3_local.log 2>&1 &

PID=$!
echo $PID > /tmp/train_v3_local.pid

echo "✅ Training lancé (PID $PID)"
echo "📊 Logs: tail -f /tmp/train_v3_local.log"
echo ""
echo "Vérification dans 30s..."
sleep 30

if ps -p $PID > /dev/null 2>&1; then
  echo "✅ Training en cours"
  tail -20 /tmp/train_v3_local.log
else
  echo "❌ Training arrêté, logs:"
  tail -30 /tmp/train_v3_local.log
fi
