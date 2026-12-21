#!/usr/bin/env python
"""Direct test of ind group wiring via import check."""
import sys
sys.path.insert(0, 'src')

# Just check that the GroupLayout has ind attribute and build_layout handles it
from adan_trading_bot.models.grouped_perception import GroupLayout

# Verify dataclass has all fields
layout = GroupLayout(
    bar=('bar_5m.close', 'bar_5m.volume'),
    seq=tuple(),
    seq_lags=1,
    c1h=('c1h.atr_1h',),
    c4h=('c4h.atr_4h',),
    ind=tuple([f'ind_5m.test_{i}' for i in range(16)] + 
              [f'ind_1h.test_{i}' for i in range(16)] +
              [f'ind_4h.test_{i}' for i in range(16)])
)

print(f"✅ GroupLayout dataclass instantiated successfully")
print(f"   bar: {len(layout.bar)}")
print(f"   seq: {len(layout.seq)}")
print(f"   c1h: {len(layout.c1h)}")
print(f"   c4h: {len(layout.c4h)}")
print(f"   ind: {len(layout.ind)}")
print(f"   names: {len(layout.names)}")

assert len(layout.ind) == 48, f"Expected 48 ind features, got {len(layout.ind)}"
assert len(layout.names) == 2 + 0 + 1 + 1 + 48, f"Expected 52 total names, got {len(layout.names)}"

print(f"\n✅ ind group added to GroupLayout:")
print(f"   layout.ind has {len(layout.ind)} features")
print(f"   layout.names += 48 (new total: {len(layout.names)})")

# Now check that the perception module has self.ind encoder
from adan_trading_bot.models.grouped_perception import GroupedRelationalPerception
import torch

# Create a mock graph
class MockGraph:
    def constraint_edges(self, contract):
        return []

# Create a minimal layout with ind
min_layout = GroupLayout(
    bar=('bar_5m.close',),
    seq=tuple(),
    seq_lags=1,
    c1h=('c1h.running_vol',),
    c4h=('c4h.atr_4h',),
    ind=tuple([f'ind_5m.{i}' for i in range(16)] + [f'ind_1h.{i}' for i in range(16)] + [f'ind_4h.{i}' for i in range(16)])
)

# Mock contract
class MockContract:
    def require(self, name):
        pass

try:
    perception = GroupedRelationalPerception(
        layout=min_layout,
        graph=MockGraph(),
        availability_contract=MockContract(),
        dim=64
    )
    
    print(f"\n✅ GroupedRelationalPerception instantiated successfully")
    assert hasattr(perception, 'ind'), "Missing self.ind encoder"
    print(f"   ✅ self.ind encoder present")
    assert hasattr(perception, 'cascade_proj'), "Missing cascade_proj"
    print(f"   ✅ cascade_proj present (4*dim input)")
    
    # Check forward signature
    import inspect
    sig = inspect.signature(perception.forward)
    params = list(sig.parameters.keys())
    print(f"   ✅ forward() parameters: {params}")
    assert 'ind' in params, "Missing 'ind' parameter in forward()"
    print(f"   ✅ 'ind' parameter in forward()")
    
except Exception as e:
    print(f"\n❌ Error creating GroupedRelationalPerception: {e}")
    raise

print(f"\n✅✅✅ PASS: Groupe ind branché, layout.names += 48")
print(f"        GroupLayout.ind: 48 features")
print(f"        GroupedRelationalPerception.self.ind: GroupScalarEncoder active")
print(f"        GroupedRelationalPerception.forward: 'ind' parameter wired")
