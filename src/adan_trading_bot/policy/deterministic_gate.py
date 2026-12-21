"""Deterministic Gate — Couche de sécurité entre PPO et exécution.

Valide les décisions PPO avant de les envoyer à l'exchange :
- EV nette > seuil minimum
- SL structurel (sous dernier support 1h)
- TP structurel (sous dernière résistance 1h)
- Budget drawdown quotidien
- Capital minimum
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class OCOParams:
    """Paramètres ordre OCO (One-Cancels-Other)."""
    entry_price: float
    sl_price: float
    tp_price: float
    size_usdt: float
    horizon_bars: int
    plan_id: str


@dataclass
class Plan:
    """Plan candidat (simplifié pour gate)."""
    plan_id: str
    sl_pct: float
    tp_r: float
    horizon: int
    net_r_expected: float
    entry_price: float
    sl_price: float
    tp_price: float


class DeterministicGate:
    """Gate de validation déterministe."""
    
    def __init__(
        self,
        min_ev_r: float = 0.05,
        max_daily_dd: float = 0.02,
        min_capital_usdt: float = 20.0,
        fees_rt: float = 0.004,
    ):
        """
        Args:
            min_ev_r: EV minimum en R pour valider un trade
            max_daily_dd: Drawdown max quotidien (fraction du capital)
            min_capital_usdt: Capital minimum requis
            fees_rt: Frais round-trip (decimal)
        """
        self.min_ev_r = min_ev_r
        self.max_daily_dd = max_daily_dd
        self.min_capital_usdt = min_capital_usdt
        self.fees_rt = fees_rt
        self._daily_drawdown = 0.0  # Simplifié (devrait lire SQLite)
    
    def validate_decision(
        self,
        action: int,
        plans: list[Plan],
        state: dict,
        balance_usdt: float,
        last_support_1h: Optional[float] = None,
        last_resistance_1h: Optional[float] = None,
    ) -> Tuple[bool, Optional[OCOParams], str]:
        """Valide une décision PPO.
        
        Args:
            action: Index du plan (0..N-1) ou N pour HOLD
            plans: Liste des plans candidats
            state: État marché (dict)
            balance_usdt: Solde USDT disponible
            last_support_1h: Dernier pivot low 1h (None = skip check)
            last_resistance_1h: Dernier pivot high 1h (None = skip check)
        
        Returns:
            (execute, oco_params, reason)
        """
        HOLD_ACTION = len(plans)
        
        # HOLD toujours valide
        if action == HOLD_ACTION:
            return (False, None, "HOLD")
        
        # Plan invalide
        if action < 0 or action >= len(plans):
            return (False, None, f"ACTION_INVALID (action={action}, N_plans={len(plans)})")
        
        plan = plans[action]
        
        # Check 1: EV nette (net_r_expected déjà après frais dans dataset)
        ev_net = plan.net_r_expected
        if ev_net < self.min_ev_r:
            return (False, None, f"EV_TOO_LOW (ev={ev_net:.3f}R < {self.min_ev_r}R)")
        
        # Check 2: SL structurel (doit être SOUS le dernier support)
        if last_support_1h is not None:
            if plan.sl_price > last_support_1h:
                return (False, None, f"SL_NOT_STRUCTURAL (sl={plan.sl_price:.2f} > support={last_support_1h:.2f})")
        
        # Check 3: TP structurel
        if last_resistance_1h is not None:
            if plan.tp_price >= last_resistance_1h:
                return (False, None, f"TP_NOT_STRUCTURAL (tp={plan.tp_price:.2f} >= resistance={last_resistance_1h:.2f})")
        
        # Check 4: Budget drawdown
        if self._daily_drawdown >= self.max_daily_dd:
            return (False, None, f"MAX_DD_REACHED (dd={self._daily_drawdown:.3f} >= {self.max_daily_dd})")
        
        # Check 5: Capital minimum
        if balance_usdt < self.min_capital_usdt:
            return (False, None, f"CAPITAL_TOO_LOW (balance={balance_usdt:.2f} < {self.min_capital_usdt})")
        
        # Calcul size (Kelly simple : risque 1% du capital)
        risk_pct = 0.01
        size_usdt = (balance_usdt * risk_pct) / plan.sl_pct
        
        oco = OCOParams(
            entry_price=plan.entry_price,
            sl_price=plan.sl_price,
            tp_price=plan.tp_price,
            size_usdt=round(size_usdt, 2),
            horizon_bars=plan.horizon,
            plan_id=plan.plan_id,
        )
        
        return (True, oco, f"APPROVED (ev={ev_net:.3f}R, size={size_usdt:.2f}USDT)")


# ============================================================================
# SMOKE TEST
# ============================================================================

if __name__ == "__main__":
    gate = DeterministicGate(min_ev_r=0.05, max_daily_dd=0.02)
    
    # Plan valide (SL sous support)
    plan_valid = Plan(
        plan_id="test_001",
        sl_pct=0.02,
        tp_r=1.5,
        horizon=144,
        net_r_expected=0.15,
        entry_price=50000.0,
        sl_price=47500.0,  # Sous support 48000
        tp_price=51500.0,  # Sous résistance 52000
    )
    
    # Plan EV trop faible
    plan_low_ev = Plan(
        plan_id="test_002",
        sl_pct=0.05,
        tp_r=1.0,
        horizon=144,
        net_r_expected=0.02,
        entry_price=50000.0,
        sl_price=47500.0,
        tp_price=52500.0,
    )
    
    plans = [plan_valid, plan_low_ev]
    state = {}
    balance = 100.0
    
    # Test HOLD
    ok, oco, reason = gate.validate_decision(2, plans, state, balance)
    assert not ok and reason == "HOLD"
    print("✅ Test HOLD: PASS")
    
    # Test plan valide (SL sous support, TP sous résistance)
    ok, oco, reason = gate.validate_decision(0, plans, state, balance, last_support_1h=48000.0, last_resistance_1h=52000.0)
    assert ok and oco is not None
    print(f"✅ Test plan valide: PASS ({reason})")
    
    # Test EV trop faible
    ok, oco, reason = gate.validate_decision(1, plans, state, balance)
    assert not ok and "EV_TOO_LOW" in reason
    print(f"✅ Test EV faible: PASS ({reason})")
    
    # Test SL non structurel (SL au-dessus du support)
    ok, oco, reason = gate.validate_decision(0, plans, state, balance, last_support_1h=47000.0)
    assert not ok and "SL_NOT_STRUCTURAL" in reason
    print(f"✅ Test SL non structurel: PASS ({reason})")
    
    print("\n✅ Tous les tests passent")
