"""Opt-in, TRAIN only. Run via the official launcher factories without creating a learner."""
import os
import runpy

import numpy as np
import pytest
import yaml


@pytest.mark.skipif(not os.getenv('BTC_TRAIN_MACRO'), reason='requires official BTC TRAIN inputs')
def test_native_btc_decision_path():
    from adan_trading_bot.training.btc_inputs import ROOT, configure, load_btc
    from adan_trading_bot.evaluation.btc_audit import Ledger
    from stable_baselines3.common.env_checker import check_env
    api = runpy.run_path(str(ROOT/'scripts/train_parallel_agents.py'), run_name='audit')
    cfg = configure(yaml.safe_load((ROOT/'config/config.yaml').read_text()), os.environ['BTC_TRAIN_MACRO'])
    cfg['dbe']['enabled'] = True
    cfg['environment']['max_steps'] = 250000
    cfg['environment'].setdefault('hard_constraints', {})['min_order_value_usdt'] = 11.
    cfg['trading_rules']['min_order_value_usdt'] = 11.
    cfg['data']['data_split'] = 'train'
    cfg['trading']['frequency'] = {'force_trade_steps': 500001}
    loader = api['ChunkedDataLoader'](config=cfg,worker_config=cfg['workers']['w1'],worker_id=0)
    vec = api['make_env'](cfg,worker_idx=0,envs_per_worker=1,use_subproc=False,preloaded_data=load_btc(loader))
    env = vec.venv.envs[0].unwrapped
    try:
        check_env(env,warn=True,skip_render_check=True)
        obs,_ = env.reset(seed=1729)
        ledger = Ledger()
        events = set()
        net = []
        for j in range(140):
            a = np.zeros(5,np.float32)
            a[0] = 1 if j%14 < 7 else -1
            p = obs['portfolio_state']
            assert p[6] == float(ledger.held)
            assert p[7] == pytest.approx(sum(x>0 for x in net)/max(1,len(net)))
            gains = sum(x for x in net if x>0)
            losses = -sum(x for x in net if x<0)
            assert p[8] == pytest.approx(min(1,gains/losses/5) if losses else float(gains>0))
            obs,reward,done,truncated,info = env.step(a)
            assert not done and not truncated and 'error' not in info
            r = info['btc']
            assert r['before']['readiness']==p[9]
            if r['closed']:
                net.append(r['net'])
            if r['entered']:
                assert p[9] == 1 and r['fee_gate']['round_trip'] == pytest.approx(.0044)
            if r['executed']==2:
                assert p[9] == -1
            ledger.consume(r)
            events.add(r['outcome'])
        assert events >= {'buy', 'sell', 'no_credit','buy_open','sell_flat'}
        assert ledger.trades==3 and ledger.equity==pytest.approx(20.25772551619979,abs=1e-7)
        assert ledger.fees==pytest.approx(.20798768061517034,abs=1e-8)
        assert env.arena.n_active and env.system_one.calls and env.dbe._hmm_fitted
    finally:
        vec.close()
