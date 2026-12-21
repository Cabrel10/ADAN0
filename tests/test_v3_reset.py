"""Exercise the archived reset body without initializing the trading engine."""
import ast
import hashlib
import logging
import subprocess
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts/validation"))
from v3_reset import resume_val

logger = logging.getLogger("reset_test")
logger.disabled = True


class Base:
    def reset(self, seed=None):
        self.gym_resets += 1


def archived_class():
    source = subprocess.check_output(["git","show",
        "0276778:src/adan_trading_bot/environment/multi_asset_chunked_env.py"],cwd=root)
    if hashlib.sha256(source).hexdigest() != "4f0ada5aa360d4a2ad0f4eff4597835085aa24fbc18cb3e24bb17673d2c1aba4":
        raise ValueError("unrecognized reset source")
    node = next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef)
                and n.name == "MultiAssetChunkedEnv")
    node.bases = [ast.Name(id="Base", ctx=ast.Load())]
    node.body = [m for m in node.body if isinstance(m,ast.FunctionDef)
                 and m.name in ("reset","_current_bar_ts_ns")]
    space = dict(globals())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 "0276778:MultiAssetChunkedEnv", "exec"),space)
    return space[node.name]


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = archived_class()

    def setUp(self):
        e = self.engine.__new__(self.engine)
        self.e = e
        e.worker_id = 0
        e.logger = logger
        e.receipts = []
        e.gym_resets = 0
        e.current_chunk_idx = 2
        e._episode_initialized = e._scalers_fitted = True
        e.config = {"environment":{"start_chunk_index":2}}
        e._kill_count = 1
        e.step_in_chunk = 2
        e.current_step = 18
        e.global_step = 44
        e._prob_sizer_rng = np.random.default_rng(1729)
        e.portfolio_manager = SimpleNamespace(positions={}, cash=20.5,
            initial_capital=20.5, get_portfolio_value=lambda: e.portfolio_manager.cash,
            get_current_tier=lambda: {"name":"test"})
        self.times = pd.date_range("2022-01-01", periods=8, freq="5min",tz="UTC").delete(3)
        e.current_data = {"BTCUSDT":{"5m":pd.DataFrame({"x":range(7)},index=self.times)}}
        e._get_initial_observation = lambda: e._current_bar_ts_ns()
        e._get_info = lambda: {}
        self.args = dict(chunk=2, terminal_ns=self.times[2].value,
                         next_ns=self.times[3].value,kill_before=0,seed=1729)

    def test_two_resets_and_market_gap(self):
        rng = self.e._prob_sizer_rng
        for i in range(2):
            self.e._kill_count=i+1
            self.args.update(terminal_ns=self.times[2+i].value,
                             next_ns=self.times[3+i].value,kill_before=i)
            result = resume_val(self.e,**self.args)
            self.assertEqual(result["resume_ns"],self.e._current_obs)
            self.assertIs(rng,self.e._prob_sizer_rng)
        self.assertEqual((self.e.step_in_chunk,self.e.current_step,self.e.global_step),(4,20,46))
        self.assertEqual(self.e.gym_resets,2)
        self.assertNotIn("_epoch_reset",vars(self.e))

    def test_sweep_loop(self):
        import sweep_v3_full_val as runner
        from unittest.mock import patch
        from importlib.util import spec_from_file_location, module_from_spec
        import types
        e = self.e
        e._kill_count = 0
        e.action_masks = lambda: [1,0,0,0]
        e._enter_plan_active = e._hard_enter_gates_ok = lambda: False
        e.close = lambda: None
        e.portfolio_manager.cash = 100.
        window = np.array([t.value for t in self.times[2:-1]])
        def step(action):
            if e.step_in_chunk in (3,4):
                e._kill_count += 1
                prior = e.portfolio_manager.cash * 0.8
                e.portfolio_manager.cash = 100.
                return None,-10.,True,False,dict(
                    kill_real_equity_pre_reset=prior,
                    action_chain=dict(result="kill_switch_terminal"))
            e.step_in_chunk += 1
            return None,0.,False,False,{}
        e.step = step
        inputs = {"windows": [{}, {}, {"order_sha256": hashlib.sha256(
            window.astype("<i8").tobytes()).hexdigest()}]}
        with patch.object(runner,"VAL_INPUTS",inputs,create=True), patch.object(runner,"RESUME_VAL",True), patch.object(
                runner,"_make_env",return_value=(e,window)),patch.dict(
                    "os.environ",{"ADAN_SWEEP_SMOKE_STEPS":"0"}):
            state,_,steps,resets=runner._run_rule(runner.RULES[0],2,1729)
        self.assertEqual(state["visit_order_ns"],list(window))
        self.assertEqual((steps,resets),(4,2))
        self.assertEqual([ev["resume_ns"] for ev in state["kill_events"]],list(window[2:]))
        spec=spec_from_file_location("growth",root/"src/adan_trading_bot/evaluation/growth.py")
        growth=module_from_spec(spec)
        with patch.dict(sys.modules,{"growth":growth}):
            spec.loader.exec_module(growth)
            result=growth.growth_metrics(growth.trajectory_from_trace(state["equity_trace"]))
        self.assertAlmostEqual(result.shadow_final,64.)
        self.assertAlmostEqual(result.max_drawdown,0.36)

    def test_revisit(self):
        self.args["next_ns"]=self.args["terminal_ns"]
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)

    def test_skip(self):
        self.args["next_ns"]=self.times[4].value
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)

    def test_chunk_change(self):
        self.e.config["environment"]["start_chunk_index"]=3
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)
        self.assertNotIn("_safe_load_chunk",vars(self.e))

    def test_capital_change(self):
        self.e._get_info=lambda: setattr(self.e.portfolio_manager,"cash",30)
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)

    def test_bad_kill(self):
        self.e._kill_count=0
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)

    def test_open(self):
        self.e.portfolio_manager.positions={"BTC": SimpleNamespace(is_open=True)}
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)

    def test_end(self):
        self.e.step_in_chunk=5
        self.args.update(terminal_ns=self.times[5].value,next_ns=self.times[6].value)
        self.assertRaises(RuntimeError,resume_val,self.e,**self.args)


if __name__=="__main__":
    unittest.main()
