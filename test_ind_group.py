#!/usr/bin/env python
"""Test script to verify ind group wiring in GroupedRelationalPerception."""
import sys
sys.path.insert(0, 'src')

from adan_trading_bot.models.grouped_perception import build_layout
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract

# Get the real registry and contract
registry = get_feature_registry()
contract = FeatureAvailabilityContract(registry)

# Get eligible names (all admitted features)
eligible_names = contract.eligible_names()
print(f"📋 Total eligible features: {len(eligible_names)}")

# Check if any ind features are present
ind_count = sum(1 for n in eligible_names if n.startswith('ind_'))
print(f"📊 ind features in registry: {ind_count}")

# Test build_layout
layout = build_layout(eligible_names, contract)

print(f"\n✅ Layout built successfully!")
print(f"   bar:  {len(layout.bar)} features")
print(f"   seq:  {layout.seq_lags} lags × {len(layout.seq) // layout.seq_lags} fields = {len(layout.seq)} total")
print(f"   c1h:  {len(layout.c1h)} features")
print(f"   c4h:  {len(layout.c4h)} features")
print(f"   ind:  {len(layout.ind)} features")
print(f"\n📈 Total layout.names: {len(layout.names)}")
print(f"   Breakdown: {len(layout.bar)} + {len(layout.seq)} + {len(layout.c1h)} + {len(layout.c4h)} + {len(layout.ind)} = {len(layout.names)}")

# Verify ind group
assert hasattr(layout, 'ind'), "layout missing 'ind' attribute"
assert len(layout.ind) == 48, f"Expected 48 ind features, got {len(layout.ind)}"
print(f"\n✅ ind group verified: {len(layout.ind)} features")

# Verify names include ind features
ind_feature_count = sum(1 for n in layout.names if n.startswith('ind_'))
print(f"✅ Found {ind_feature_count} ind features in layout.names")
assert ind_feature_count == 48, f"Expected 48 ind features in names, got {ind_feature_count}"

# Verify increase from old layout (without ind)
# Old breakdown was: bar=68, seq=35*7=245, c1h=27, c4h=29 = 369
old_total = 68 + 245 + 27 + 29
new_total = len(layout.names)
increase = new_total - old_total
print(f"\n📊 Old layout total: {old_total}")
print(f"   New layout total: {new_total}")
print(f"   Increase: {increase} (expected: 48)")
assert increase == 48, f"Expected increase of 48, got {increase}"

print("\n✅ PASS: Groupe ind branché, layout.names += 48")
