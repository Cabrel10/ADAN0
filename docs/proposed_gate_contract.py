# Proposed SQLite and geometry API. Historical specification, not implemented by the Plan gate.
"""
Comprehensive test suite for deterministic_gate.py

Tests the security validation layer between PPO decisions and trade execution,
covering all validation steps, edge cases, and error conditions.
"""

import unittest
import tempfile
import sqlite3
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from adan_trading_bot.policy.deterministic_gate import (
    DeterministicGate,
    DailyDrawdownTracker,
    OCOParams,
    HOLD_ACTION_ID,
    MIN_EV_THRESHOLD_R,
    MAX_DAILY_DRAWDOWN_PCT,
    MIN_BALANCE_USDT,
)
from adan_trading_bot.policy.geometry_engine import TradeGeometry, PlanCandidate
from adan_trading_bot.policy.market_contract import MarketContract


class TestOCOParams(unittest.TestCase):
    """Test OCOParams dataclass and validations."""
    
    def test_oco_params_long_valid(self):
        """OCOParams with valid LONG parameters should instantiate."""
        oco = OCOParams(
            entry_price=50000.0,
            sl_price=49400.0,
            tp_price=51800.0,
            size_usdt=100.0,
            horizon_bars=288,
            direction="LONG",
        )
        self.assertEqual(oco.entry_price, 50000.0)
        self.assertEqual(oco.direction, "LONG")
        self.assertTrue(49400.0 < 50000.0 < 51800.0)
    
    def test_oco_params_invalid_prices(self):
        """OCOParams with non-positive prices should raise ValueError."""
        with self.assertRaises(ValueError):
            OCOParams(
                entry_price=0.0,  # Invalid
                sl_price=49400.0,
                tp_price=51800.0,
                size_usdt=100.0,
                horizon_bars=288,
            )
    
    def test_oco_params_invalid_size(self):
        """OCOParams with non-positive size should raise ValueError."""
        with self.assertRaises(ValueError):
            OCOParams(
                entry_price=50000.0,
                sl_price=49400.0,
                tp_price=51800.0,
                size_usdt=-10.0,  # Invalid
                horizon_bars=288,
            )
    
    def test_oco_params_invalid_horizon(self):
        """OCOParams with non-positive horizon should raise ValueError."""
        with self.assertRaises(ValueError):
            OCOParams(
                entry_price=50000.0,
                sl_price=49400.0,
                tp_price=51800.0,
                size_usdt=100.0,
                horizon_bars=0,  # Invalid
            )
    
    def test_oco_params_long_ordering_violation(self):
        """OCOParams LONG trade with TP <= Entry should raise ValueError."""
        with self.assertRaises(ValueError):
            OCOParams(
                entry_price=50000.0,
                sl_price=49400.0,
                tp_price=50000.0,  # TP not > entry
                size_usdt=100.0,
                horizon_bars=288,
                direction="LONG",
            )


class TestDailyDrawdownTracker(unittest.TestCase):
    """Test daily drawdown tracking with SQLite backend."""
    
    def setUp(self):
        """Create temporary database for testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "test_drawdown.db")
    
    def tearDown(self):
        """Clean up temporary files."""
        self.temp_dir.cleanup()
    
    def test_tracker_initialization(self):
        """Tracker should create database and table on init."""
        tracker = DailyDrawdownTracker(self.db_path)
        self.assertTrue(Path(self.db_path).exists())
        
        # Verify table exists
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='daily_drawdown'"
            )
            self.assertIsNotNone(cursor.fetchone())
    
    def test_get_today_drawdown_empty(self):
        """get_today_drawdown should return 0.0 when no trades recorded."""
        tracker = DailyDrawdownTracker(self.db_path)
        dd = tracker.get_today_drawdown()
        self.assertEqual(dd, 0.0)
    
    def test_record_trade_outcome_loss(self):
        """record_trade_outcome should track realized losses."""
        tracker = DailyDrawdownTracker(self.db_path)
        
        # Record a -5 USD loss on 1000 USD balance
        tracker.record_trade_outcome(pnl_usd=-5.0, initial_balance=1000.0)
        
        dd = tracker.get_today_drawdown()
        self.assertAlmostEqual(dd, 0.005, places=6)  # 0.5%
    
    def test_record_trade_outcome_multiple(self):
        """record_trade_outcome should track max drawdown across multiple trades."""
        tracker = DailyDrawdownTracker(self.db_path)
        
        # Record first loss: -2 USD = 0.2%
        tracker.record_trade_outcome(pnl_usd=-2.0, initial_balance=1000.0)
        dd1 = tracker.get_today_drawdown()
        
        # Record second loss: -3 USD = 0.3% (becomes max)
        tracker.record_trade_outcome(pnl_usd=-3.0, initial_balance=1000.0)
        dd2 = tracker.get_today_drawdown()
        
        self.assertAlmostEqual(dd1, 0.002, places=6)
        self.assertAlmostEqual(dd2, 0.003, places=6)  # Max of the two


class TestDeterministicGate(unittest.TestCase):
    """Test DeterministicGate validation logic."""
    
    def setUp(self):
        """Set up gate instance for each test."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "test_drawdown.db")
        
        # Mock market contract
        self.market_contract = Mock(spec=MarketContract)
        self.market_contract.entry_directions = ("LONG",)
        self.market_contract.market = "SPOT"
        self.market_contract.cost_rt = 0.008
        self.market_contract.min_sl_for_costs = 0.012
        
        self.gate = DeterministicGate(
            market_contract=self.market_contract,
            db_path=self.db_path,
        )
    
    def tearDown(self):
        """Clean up temporary files."""
        self.temp_dir.cleanup()
    
    def test_hold_action_rejected(self):
        """HOLD action (index 0) should be rejected."""
        is_valid, oco, reason = self.gate.validate_decision(
            action=HOLD_ACTION_ID,
            plans=[],
            state={},
        )
        
        self.assertFalse(is_valid)
        self.assertIsNone(oco)
        self.assertEqual(reason, "HOLD")
    
    def test_action_out_of_bounds(self):
        """Action index out of plans bounds should be rejected."""
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=5,  # Out of bounds
            plans=[None, plan],  # Only 2 items
            state={},
        )
        
        self.assertFalse(is_valid)
        self.assertIsNone(oco)
        self.assertIn("out of bounds", reason)
    
    def test_missing_geometry(self):
        """Plan without geometry should be rejected."""
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        state = {"entry_price": 50000.0, "balance_usdt": 1000.0}
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIsNone(oco)
        self.assertIn("geometry", reason)
    
    def test_insufficient_ev(self):
        """Plan with EV below threshold should be rejected."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=50150.0,
            ev_nette_r=0.01,  # Below MIN_EV_THRESHOLD_R
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=0.25)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0, "resistance": 52000.0},
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("ev_nette_insufficient", reason)
    
    def test_missing_pivot_support(self):
        """Plan without support pivot should be rejected."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=51800.0,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "geometry": geometry,
            "pivots_1h": {"resistance": 52000.0},  # Missing support
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("support unavailable", reason)
    
    def test_sl_structural_violation(self):
        """Plan with SL below support should be rejected."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=48500.0,  # Below support
            take_profit=51800.0,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.030, tp_r=3.0)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0, "resistance": 52000.0},
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("sl_structural_invalid", reason)
    
    def test_missing_pivot_resistance(self):
        """Plan without resistance pivot should be rejected."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=51800.0,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0},  # Missing resistance
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("resistance unavailable", reason)
    
    def test_daily_drawdown_exceeded(self):
        """Plan should be rejected if daily drawdown exceeded."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=51800.0,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0, "resistance": 52000.0},
        }
        
        # Pre-record large drawdown
        self.gate.drawdown_tracker.record_trade_outcome(
            pnl_usd=-30.0, initial_balance=1000.0
        )  # 3% drawdown
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("daily_drawdown_exceeded", reason)
    
    def test_insufficient_capital(self):
        """Plan should be rejected if capital below minimum."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=51800.0,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 10.0,  # Below MIN_BALANCE_USDT
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0, "resistance": 52000.0},
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertFalse(is_valid)
        self.assertIn("insufficient_capital", reason)
    
    def test_valid_plan_passes_all_checks(self):
        """Valid plan should pass all validations and return OCOParams."""
        geometry = TradeGeometry(
            viable=True,
            direction="LONG",
            entry=50000.0,
            stop_loss=49400.0,
            take_profit=51800.0,
            sl_distance_pct=0.012,
            tp_distance_pct=0.036,
            ev_nette_r=0.4,
        )
        plan = PlanCandidate(direction="LONG", sl_pct=0.012, tp_r=3.0, horizon=288)
        
        state = {
            "entry_price": 50000.0,
            "balance_usdt": 1000.0,
            "size_usdt": 100.0,
            "geometry": geometry,
            "pivots_1h": {"support": 49000.0, "resistance": 52000.0},
        }
        
        is_valid, oco, reason = self.gate.validate_decision(
            action=1,
            plans=[None, plan],
            state=state,
        )
        
        self.assertTrue(is_valid, f"Expected valid, got reason: {reason}")
        self.assertIsNotNone(oco)
        self.assertIsInstance(oco, OCOParams)
        self.assertEqual(oco.entry_price, 50000.0)
        self.assertEqual(oco.sl_price, 49400.0)
        self.assertEqual(oco.tp_price, 51800.0)
        self.assertEqual(oco.size_usdt, 100.0)
        self.assertEqual(oco.horizon_bars, 288)
        self.assertEqual(reason, "OK")


if __name__ == "__main__":
    unittest.main()
