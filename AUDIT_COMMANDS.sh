#!/bin/bash
# Script d'audit complet des indicateurs techniques ADAN0
# Usage: bash AUDIT_COMMANDS.sh

set -e
cd "$(dirname "$0")"
PYTHON="/home/ubuntu/webapp/MORNINGSTAR/miniconda3/envs/trading_env/bin/python3"

echo "═══════════════════════════════════════════════════════════════════════════════"
echo "AUDIT INDICATEURS TECHNIQUES ADAN0"
echo "═══════════════════════════════════════════════════════════════════════════════"
echo ""

# Tâche 1: Lister colonnes parquet
echo "[1/3] Lister colonnes parquet (hors OHLCV)..."
$PYTHON -c "
import pandas as pd
df = pd.read_parquet('data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet')
cols = [c for c in df.columns if c not in ['open','high','low','close','volume']]
print(f'Nombre de colonnes indicateurs: {len(cols)}')
print('Liste:')
for i, c in enumerate(cols, 1):
    print(f'  {i:2d}. {c}')
"

echo ""
echo "[2/3] Vérifier NestedStateBuilder (grep indicateurs)..."
grep -c "rsi_14\|macdh\|atr_pct\|ema_20_ratio\|adx_14" \
  src/adan_trading_bot/data/nested_state_builder.py || echo "  → 0 correspondances (ATTENDU)"

echo ""
echo "[3/3] Lister indicateurs dans Feature Registry..."
PYTHONPATH=src $PYTHON -c "
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.models.grouped_perception import build_layout

reg = get_feature_registry()
contract = FeatureAvailabilityContract(reg)
layout = build_layout(contract.eligible_names(), contract)
indicators = ['rsi','macd','ema','atr','adx','bollinger','di_','volatility','volume_ratio']
matches = [n for n in layout.names if any(k in n.lower() for k in indicators)]
print(f'Features indicateurs dans layout: {len(matches)}')
if matches:
    print('Échantillons:')
    for m in matches[:10]:
        print(f'  - {m}')
" 2>&1 | grep -v "DEPRECATION\|WARNING\|INFO" || true

echo ""
echo "═══════════════════════════════════════════════════════════════════════════════"
echo "✅ Audit terminé"
echo ""
echo "LIVRABLES:"
echo "  • AUDIT_INDICATEURS.md (rapport complet, 26 lignes)"
echo "  • RAPPORT_AUDIT_10LIGNES.txt (synthèse condensée)"
echo "  • IMPLEMENTATION_GUIDE.md (guide d'implémentation, 3 étapes)"
echo "  • patch_inject_indicators.py (script patch automatique)"
echo ""
echo "PROCHAINE ÉTAPE:"
echo "  python patch_inject_indicators.py  # Applique les corrections"
echo "═══════════════════════════════════════════════════════════════════════════════"
