#!/bin/bash
# Quick start: provision VM, upload data, train, download
# Usage: ./colab_quick_start.sh [T4|A100] [steps]

GPU="${1:-T4}"
STEPS="${2:-50000}"

echo "🚀 Lancement ADAN0 V3 sur Colab $GPU ($STEPS steps)"
echo ""
echo "Étapes:"
echo "  1. Provision GPU $GPU"
echo "  2. Upload datasets (~65 MB)"
echo "  3. Train $STEPS steps"
echo "  4. Download checkpoints"
echo ""
read -p "Continuer? (y/N) " -n 1 -r
echo
[[ ! $REPLY =~ ^[Yy]$ ]] && exit 0

./scripts/train_colab_v3.sh "$GPU" "$STEPS"
