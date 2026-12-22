"""No optimisation, broker, network or protected data."""
from datetime import datetime,timedelta
from types import SimpleNamespace

from collections import Counter
import json
import math
import numpy as np
import pytest
import torch

from adan_trading_bot.evaluation.btc_audit import Ledger, report, digest
from adan_trading_bot.training.btc_decisions import outcome, critic_window, policy_step, complete


@pytest.mark.parametrize('held,free,valid,a,x,gates,expected', [
    (False, 3, True, 0, 0, {}, 'wait'),
    (True, 2, True, 0, 0, {}, 'hold'),
    (False, 3, True, 2, 0, {}, 'sell_flat'),
    (True, 0, True, 1, 0, {}, 'buy_open'),
    (False, 0, True, 1, 0, {}, 'no_credit'),
    (False, 0, False, 1, 0, {}, 'stale_plan'),
    (False, 1, True, 1, 0, {'fee_gate':1}, 'fee_gate'),
    (False, 1, True, 1, 0, {'cooldown_wait':1}, 'cooldown_wait'),
    (True, 0, True, 2, 0, {'cooldown_hold_min':1}, 'cooldown_hold_min'),
    (True, 0, False, 2, 2, {}, 'sell'),
    (False, 3, True, 1, 1, {}, 'buy'),
])
def test_intents(held,free,valid,a,x,gates,expected):
    assert outcome(dict(held=held,credits=free,valid=valid),a,x,gates)==expected


@pytest.mark.parametrize('requested,executed',[(1,0),(1,2),(2,2),(0,1)])
def test_fail_closed(requested,executed):
    with pytest.raises(RuntimeError):
        outcome(dict(held=False,credits=3,valid=True),requested,executed,{})


def test_action_boundary():
    before=dict(held=False,credits=3,valid=True)
    row=dict(timestamp='t',requested=1,executed=0)
    env=SimpleNamespace(_btc_record=dict(before=before,signal=[1,0,0,0,0],threshold=.05,
                                         decision_time='t'),
                        _btc_counters=Counter(fee_gate=2,cooldown_wait=4),
                        rejection_reasons={'fee_gate':3,'cooldown_wait':4})
    complete(env,row)
    assert row['outcome']=='fee_gate' and row['vetoes']=={'fee_gate':1}
    context=dict(actions=np.array([[4.,0.,0.,0.,0.]]), clipped_actions=np.array([row['signal']]),
                 values=torch.tensor([-.2]),log_probs=torch.tensor([-3.]))
    policy_step(row,context)
    assert row['policy_raw'][0]==4 and row['signal'][0]==1
    context['actions'][0,0]=-.2
    with pytest.raises(RuntimeError, match='handoff'):
        policy_step(row,context)


def test_critic():
    u=np.linspace(-1.,1.,100)
    buf=SimpleNamespace(values=u.reshape(-1,1),returns=u.reshape(-1,1))
    rows=[dict(value=v) for v in u]
    assert critic_window(buf,rows)['status']=='PASS'
    buf.returns=np.zeros_like(buf.values)
    assert critic_window(buf,rows)['status']=='NOT_MEASURABLE'
    buf.returns[10]=np.nan
    with pytest.raises(RuntimeError,match='alignment'):
        critic_window(buf,rows)


def flat(i):
    return dict(requested=2,executed=0,entered=False,closed=False,held=False,fees=0.,
                trades=0,credits=3,reward=0.,drawdown=0.,equity=20.5,
                timestamp=(datetime(2020,1,1)+timedelta(minutes=5*i)).isoformat())


@pytest.mark.parametrize('field,value',[('credits',2),('reward',.2),('held',True),('fees',1.),
                                       ('equity',21.),('timestamp','2022-01-01T00:00:00')])
def test_bad_ledger(field,value):
    with pytest.raises(ValueError):
        Ledger().consume(dict(flat(0),**{field:value}))


def test_release_at_open_and_automatic_close():
    for automatic in [False, True]:
        l=Ledger()
        l.consume(dict(flat(0),requested=1,executed=1,held=True,entered=True,credits=2,
                       fees=.03,equity=20.47,reward=math.log(20.47/20.5),drawdown=.03/20.5))
        l.consume(dict(flat(1),executed=0 if automatic else 2,closed=True,credits=2,
                       fees=.06,trades=1,equity=20.44,drawdown=.06/20.5,reward=math.log(20.44/20.47)))
        for i in range(2,579):
            row=dict(flat(i),fees=.06,equity=20.44,drawdown=.06/20.5,trades=1,
                     credits=2 if i<576+int(automatic) else 3)
            l.consume(row)
        assert l.locks==[]


def test_segments(tmp_path):
    for start,end in [(0,500),(500,5000)]:
        cp=tmp_path/f'step_{end:06d}'
        cp.mkdir()
        (cp/'model.zip').write_bytes(b'test')
        with (cp/'ledger.jsonl').open('w') as f:
            for i in range(start,end):
                print(json.dumps(flat(i)),file=f)
        gate=dict(steps=end,last=flat(end-1),stop=False,checkpoint=digest(cp/'model.zip'),
                  ledger_sha256=digest(cp/'ledger.jsonl'))
        (cp/'gate.json').write_text(json.dumps(gate))
    r,=report(tmp_path,gaps={})
    assert r['cumulative']['sell_flat']==5000 and r['window']['flat_free']==5000
    with (cp/'ledger.jsonl').open('a') as f:
        print('{}',file=f)
    with pytest.raises(ValueError,match='ledger digest'):
        list(report(tmp_path,gaps={}))


def test_gap_requires_exact_source_match():
    t = datetime.fromisoformat(flat(0)['timestamp'])
    l = Ledger({t:t+timedelta(minutes=65)})
    l.consume(flat(0))
    c = l.consume(flat(13))
    assert c['missing_bars']==12 and c['source_gaps']==1
    with pytest.raises(ValueError,match='non-contiguous'):
        l.consume(flat(15))


def test_readiness_strict():
    from adan_trading_bot.training.btc_decisions import readiness
    env = SimpleNamespace(config={'trading_rules':{}}, _buy_step_by_asset={'BTCUSDT':995},
                          _last_sell_step_by_asset={'BTCUSDT':1001})
    assert readiness(env,1000,0,False,True)==0
    assert readiness(env,1001,0,False,True)==-1
    assert readiness(env,1006,2,True,False)==0
    assert readiness(env,1007,2,True,False)==1
    assert readiness(env,1007,0,True,False)==0
    assert readiness(env,1007,2,False,False)==0


def test_noise_calibration_is_opt_in_and_fresh_only():
    from gymnasium import spaces
    from stable_baselines3.common.policies import MultiInputActorCriticPolicy
    from adan_trading_bot.training.btc_decisions import qualify_noise
    action = spaces.Box(-1.,1.,(5,),dtype=np.float32)
    obs = spaces.Dict({'x':spaces.Box(-1.,1.,(4,),dtype=np.float32)})
    policy = MultiInputActorCriticPolicy(obs,action,lambda _:1.e-4,use_sde=True,
                                         log_std_init=-.5,net_arch=[32])
    model = SimpleNamespace(policy=policy,num_timesteps=0,use_sde=True)
    samples = [{'x':np.full(4,.05*i,np.float32)} for i in range(1,17)]
    initial = policy.log_std.detach().clone()
    info = qualify_noise(model,samples)
    assert not info['calibrated'] and torch.equal(initial,policy.log_std)
    updated = qualify_noise(model,samples,calibrate=True)
    assert np.allclose(updated['calibrated_rms'],np.exp(-.5),atol=.001)
    assert policy.training and not policy.optimizer.state
    model.num_timesteps=1
    with pytest.raises(RuntimeError,match='before first update'):
        qualify_noise(model,samples,calibrate=True)


def test_duration_uses_actual_clock_through_gap():
    import yaml
    import pandas as pd
    from adan_trading_bot.training.btc_inputs import configure,ROOT,SYMBOL
    from adan_trading_bot.portfolio.portfolio_manager import PortfolioManager
    cfg = configure(yaml.safe_load((ROOT/'config/config.yaml').read_text()),ROOT)
    cfg['initial_capital'] = 20.5
    pm = PortfolioManager(config=cfg,worker_id=0,max_positions=1)
    pm.reset()
    pm.btc_open_price = 10000.
    px = {SYMBOL:10000.}
    start = pd.Timestamp('2020-02-09T00:00')
    assert pm.open_position(SYMBOL,10000.,.0012,.04,.08,timestamp=start,
                            current_prices=px,current_step=0,timeframe='5m')
    pm.register_market_timestamp(start + pd.Timedelta(hours=48,minutes=-5))
    pm.update_market_price(px,563,px,px)
    assert pm.btc_active
    pm.register_market_timestamp(start + pd.Timedelta(hours=48))
    pm.update_market_price(px,564,px,px)
    assert not pm.btc_active and pm.btc_exits[-1]['duration_seconds'] == 172800
