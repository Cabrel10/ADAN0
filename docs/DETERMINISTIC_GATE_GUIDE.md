# Deterministic Gate — Security Layer Guide

## Overview

`deterministic_gate.py` implements a security validation layer between PPO policy decisions and trade execution. It enforces sequential checks to ensure only economically-viable, structurally-sound trades reach the execution layer.

**Location**: `src/adan_trading_bot/policy/deterministic_gate.py`

## Architecture

### Core Components

#### 1. `OCOParams` (One-Cancels-Other Parameters)

The validated output from the gate. Represents a complete trade specification ready for execution:

```python
@dataclass(frozen=True)
class OCOParams:
    entry_price: float      # Entry price for order
    sl_price: float         # Stop-loss (invalidation level)
    tp_price: float         # Take-profit target
    size_usdt: float        # Position size in USDT
    horizon_bars: int       # Time horizon in bars (5m candles)
    direction: str          # Trade direction (LONG for SPOT only)
    order_type: str         # "OCO" designation
    timestamp_utc: str      # UTC timestamp of validation
```

**Invariants**:
- All prices must be strictly positive
- Position size must be positive
- Horizon must be positive bars
- For LONG: `SL < Entry < TP` (mandatory ordering)

#### 2. `DailyDrawdownTracker`

Manages per-day cumulative drawdown tracking via SQLite. Enforces capital preservation constraints.

```python
tracker = DailyDrawdownTracker(db_path=".adan/drawdown.db")

# Record trade outcome
tracker.record_trade_outcome(pnl_usd=-15.0, initial_balance=1000.0)

# Get current day's max drawdown
dd_pct = tracker.get_today_drawdown()  # Returns 0.015 (1.5%)
```

#### 3. `DeterministicGate`

Main orchestrator. Implements the sequential validation chain.

```python
from adan_trading_bot.policy.deterministic_gate import DeterministicGate

gate = DeterministicGate()  # Auto-loads market contract

# Validate PPO decision
is_valid, oco_params, reason = gate.validate_decision(
    action=1,           # PPO action index
    plans=plan_list,    # List of PlanCandidate
    state=market_state, # Current state Dict
)

if is_valid:
    # Execute with OCO params
    execute_order(oco_params)
else:
    # Log rejection reason
    logger.info(f"Trade rejected: {reason}")
```

## Validation Chain

Sequential checks (first rejection wins):

### 1. HOLD Action Check
```
if action == HOLD_ACTION_ID (0)
  ❌ Reject → reason="HOLD"
```

### 2. Action Index Bounds
```
if action not in range(0, len(plans))
  ❌ Reject → reason="action_id=X out of bounds"
```

### 3. Signal Viability: Net EV
```
if geometry.ev_nette_r < MIN_EV_THRESHOLD_R (0.05R)
  ❌ Reject → reason="ev_nette_insufficient: X < 0.05R"
```

**Config**: `MIN_EV_THRESHOLD_R = 0.05` (in `src/adan_trading_bot/policy/deterministic_gate.py`)

### 4. Structural SL Validation
```
if direction == LONG:
  if sl_price < support_1h
    ❌ Reject → reason="sl_structural_invalid_long"
```

The SL must be **above** the 1h support level to avoid false invalidations.

### 5. Structural TP Validation
```
if direction == LONG:
  if tp_price <= entry_price
    ❌ Reject → reason="tp_structural_invalid_long"
```

### 6. Daily Drawdown Budget
```
if today_drawdown >= MAX_DAILY_DRAWDOWN_PCT (2%)
  ❌ Reject → reason="daily_drawdown_exceeded"
```

**Config**: `MAX_DAILY_DRAWDOWN_PCT = 0.02`

### 7. Capital Floor
```
if balance_usdt < MIN_BALANCE_USDT (20 USDT)
  ❌ Reject → reason="insufficient_capital"
```

**Config**: `MIN_BALANCE_USDT = 20.0`

### ✅ All Checks Pass → Return OCOParams
```
oco = OCOParams(
  entry_price=geometry.entry,
  sl_price=geometry.stop_loss,
  tp_price=geometry.take_profit,
  size_usdt=state.get("size_usdt", balance * 0.1),
  horizon_bars=plan.horizon,
  direction=plan.direction,
)
return (True, oco, "OK")
```

## State Dictionary Format

The `validate_decision()` method expects a state Dict with:

```python
state = {
    # Market data
    "entry_price": float,           # Current price
    "balance_usdt": float,          # Available capital
    
    # Geometry (from signal evaluation)
    "geometry": TradeGeometry,      # Computed signal geometry
    
    # Structural levels
    "pivots_1h": {
        "support": float,           # 1h support level
        "resistance": float,        # 1h resistance level
    },
    
    # Position sizing (optional, defaults to 10% of balance)
    "size_usdt": float,
}
```

## Usage Example

### Basic Flow

```python
from adan_trading_bot.policy.deterministic_gate import DeterministicGate
from adan_trading_bot.policy.geometry_engine import TradeGeometry, PlanCandidate

# Initialize gate
gate = DeterministicGate()

# Assume PPO outputs action=1 with plan candidates
plans = [
    None,  # Index 0 is reserved
    PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0, horizon=288),
    PlanCandidate(direction="LONG", sl_pct=0.015, tp_r=3.5, horizon=288),
]

# Compute geometry (typically from signal analysis)
geometry = TradeGeometry(
    viable=True,
    direction="LONG",
    entry=50000.0,
    stop_loss=49400.0,
    take_profit=51800.0,
    sl_distance_pct=0.012,
    tp_distance_pct=0.036,
    ev_nette_r=0.40,  # 40% expected value
)

# Prepare state
state = {
    "entry_price": 50000.0,
    "balance_usdt": 1000.0,
    "size_usdt": 100.0,
    "geometry": geometry,
    "pivots_1h": {
        "support": 49000.0,
        "resistance": 52000.0,
    },
}

# Validate decision
is_valid, oco, reason = gate.validate_decision(
    action=1,
    plans=plans,
    state=state,
)

if is_valid:
    print(f"✅ Trade approved: {oco}")
    print(f"  Entry: ${oco.entry_price}")
    print(f"  SL: ${oco.sl_price}")
    print(f"  TP: ${oco.tp_price}")
    print(f"  Size: ${oco.size_usdt}")
    # → Submit to execution layer
else:
    print(f"❌ Trade rejected: {reason}")
```

### Handling Rejection Reasons

```python
rejection_reasons = {
    "HOLD": "PPO chose not to trade",
    "ev_nette_insufficient": "Expected value too low (< 0.05R)",
    "sl_structural_invalid_long": "SL would hit support (false invalidation risk)",
    "tp_structural_invalid_long": "TP not above entry",
    "daily_drawdown_exceeded": "Day's drawdown budget exhausted",
    "insufficient_capital": "Balance below $20 minimum",
    "pivots_1h.support unavailable": "Market data incomplete",
}

is_valid, oco, reason = gate.validate_decision(action, plans, state)
if not is_valid:
    logger.info(f"Rejection: {rejection_reasons.get(reason, reason)}")
```

## Constants & Configuration

```python
# In src/adan_trading_bot/policy/deterministic_gate.py

HOLD_ACTION_ID = 0                  # PPO action index for HOLD
MIN_EV_THRESHOLD_R = 0.05           # Min expected value (0.05R)
MAX_DAILY_DRAWDOWN_PCT = 0.02       # Max daily drawdown (2%)
MIN_BALANCE_USDT = 20.0             # Capital floor ($20)
PIVOT_K = 4                         # Pivot lookback period
DB_DRAWDOWN_TABLE = "daily_drawdown" # SQLite table name
```

To modify: Edit values at top of file, then rebuild/retrain.

## Database Schema

### Daily Drawdown Table

```sql
CREATE TABLE daily_drawdown (
    date TEXT PRIMARY KEY,
    realized_pnl_usd REAL NOT NULL,
    max_drawdown_pct REAL NOT NULL,
    updated_at TEXT NOT NULL
);
```

Location: `.adan/drawdown.db` (default)

## Testing

### Run Unit Tests

```bash
cd /home/ubuntu/webapp/MORNINGSTAR/ADAN0

# Full test suite
PYTHONPATH=src python -m pytest tests/test_deterministic_gate.py -v

# Inline smoke tests (from module)
PYTHONPATH=src python -m adan_trading_bot.policy.deterministic_gate
```

### Test Coverage

- **OCOParams validation**: 5 tests (prices, size, horizon, LONG ordering)
- **DrawdownTracker**: 4 tests (init, empty, single/multiple outcomes)
- **DeterministicGate**: 10 tests (HOLD, bounds, EV, SL/TP structural, drawdown, capital, valid)

**Current**: 19/19 PASSED ✅

## Integration Points

### Upstream (PPO → Gate)
- PPO policy outputs action index (0..N)
- Policy stores N plan candidates from signal analysis
- Gate receives action + plans + current state

### Downstream (Gate → Execution)
- Gate validates and returns `OCOParams` if approved
- Execution layer submits OCO orders using entry/sl/tp
- Lifecycle manager handles position monitoring/exit

### Dependencies
- `market_contract.py`: Central SPOT contract (fees, constraints)
- `geometry_engine.py`: Trade geometry validation (SL/TP bounds)
- `features`: ATR, pivots (via snapshot/availability contract)

## Performance

- **Latency**: <1ms per validation (inline SQL reads, no model inference)
- **Memory**: ~100KB per gate instance (SQLite connection + state)
- **Throughput**: 1000s validations/second (CPU-bound only)

## Error Handling

All exceptions during validation return `(False, None, reason_str)`:

```python
try:
    is_valid, oco, reason = gate.validate_decision(...)
except Exception as e:
    # Log structured error
    logger.error(f"Gate validation error: {type(e).__name__}: {e}")
    # Treat as rejection
    return False, None, f"validation_error: {e}"
```

## References

- **Spec**: MISSION spec in this repo
- **Workflow**: ADAN-System-One etape 5 (decision abstention + direction)
- **Risk**: Dynamic behavior engine (DBE) / regime adaptation
- **PnL**: Capital preservation via daily drawdown tracking
