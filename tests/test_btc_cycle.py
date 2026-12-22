from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from adan_trading_bot.training.btc_cycle import (
    AdaptiveUnits, CyclePolicy, PRIOR, cycle_trace, position_context, prepare_update,
    isolated_auxiliary, SYMBOL)


def test_cycle_retains_bootstrap_discards_later_reward():
    # Close at t=1, V(next)=0.3. Change a later trade only.
    gamma = lam = .999
    for future in (3., -7.):
        td = np.array([-.01, .1 + gamma*.3, future])
        gae = td.copy()
        for t in (1,0):
            gae[t] += gamma*lam*gae[t+1]
        out = cycle_trace(gae, [1,0,0], [0,1,0], [0,0,0], gamma, lam)
        np.testing.assert_allclose(out, [td[0]+gamma*lam*td[1],td[1],future],rtol=1e-6)


def test_cycle_episode_boundary_and_wait():
    got = cycle_trace([1.81,1.,5.], [1,0,1], [0,0,0], [1,0,1], .9,.9)
    assert np.allclose(got, [1+.9*.97,1.,5.])
    with pytest.raises(RuntimeError):
        cycle_trace([np.nan],[1],[0],[0],.999,.999)


def test_normalisation_preserves_predictions_and_adam():
    head, units = nn.Linear(3,1), AdaptiveUnits()
    opt = torch.optim.Adam(head.parameters())
    x = torch.randn(7,3)
    units(head(x)).square().mean().backward()
    opt.step()
    old = units(head(x)).detach()
    v = opt.state[head.weight]['exp_avg_sq'].clone()
    sigma = units.calibrate(head,opt,torch.tensor([-.04,.06]))
    torch.testing.assert_close(units(head(x)), old,atol=1e-8,rtol=1e-6)
    assert .01 < sigma <= .05
    torch.testing.assert_close(opt.state[head.weight]['exp_avg_sq'],v*(.01/sigma)**2)
    with pytest.raises(RuntimeError):
        units.calibrate(head,opt,torch.tensor([float('nan'),.1]))


def test_value_and_gae_not_relabelled():
    raw = np.array([[.02],[.03]],np.float32)
    target = raw.copy()+.05
    buf = SimpleNamespace(n_envs=1,buffer_size=2,advantages=raw.copy(),
        observations={'portfolio_state':np.zeros((2,1,32))},
        episode_starts=np.array([[1],[0]]),returns=target.copy())
    net = nn.Sequential(nn.Linear(2,1),AdaptiveUnits())
    policy = SimpleNamespace(value_net=net,optimizer=torch.optim.Adam(net.parameters()))
    model = SimpleNamespace(policy=policy,rollout_buffer=buf,gamma=.999,gae_lambda=.999)
    rows = [dict(closed=True,choice=3),dict(closed=False,choice=0)]
    report = prepare_update(model,rows)
    assert report['closures']==1 and report['delta_rms']>0
    assert 0 < model.vf_coef < 600
    assert buf.advantages[0,0] < 0 and rows[0]['full_gae']>0
    np.testing.assert_array_equal(target,buf.returns)


def test_position_cost_and_peak_without_second_slot():
    pos=SimpleNamespace(is_open=True,entry_price=100.)
    pm=SimpleNamespace(btc_active=True,positions={SYMBOL:pos})
    env=SimpleNamespace(portfolio_manager=pm,_btc_sl=.02,_btc_tp=.05,
                        _btc_entry=2,current_step=7,_btc_high=101.)
    p=np.zeros(20)
    position_context(env,p,100.)
    assert np.allclose(p[15:20],[.2,.5,(.9998*.998-1.002)/.02,6/576.,0])
    assert not np.any(p[:15])
    with pytest.raises(RuntimeError):
        position_context(env,p,100.)
    pm.btc_active=False
    p=np.zeros(20)
    position_context(env,p,100.)
    assert not p.any()


def test_joint_logits_use_plan_and_position():
    policy=SimpleNamespace(action_net=nn.Identity(),mlp_extractor=SimpleNamespace(
        forward_actor=nn.Identity()),coefficients=lambda:torch.tensor(PRIOR))
    x={'chart_plan':torch.zeros(4,11),'portfolio_state':torch.zeros(4,32)}
    x['chart_plan'][1,6]=1.
    x['portfolio_state'][2,16]=1.
    x['portfolio_state'][3,17]=-1.
    y=CyclePolicy.decision_logits(policy,torch.zeros(4,5),x)
    assert torch.logsumexp(y[0,[1,4]],0).item()==pytest.approx(-5.)
    assert torch.logsumexp(y[1,[1,4]],0)>0
    assert y[2,3]>y[0,3] and y[3,3]>y[0,3]


def test_aux_does_not_update_either_backbone():
    class Fe(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk=nn.Linear(3,3)
            self.forward_predictor=nn.Linear(3,4)
        def forward(self,x):
            return self.trunk(x['v'])
    p=nn.Module()
    p.pi_features_extractor=Fe()
    p.vf_features_extractor=Fe()
    p.optimizer=torch.optim.Adam(p.parameters())
    targets=np.zeros((400,5),np.float32)
    targets[399,3:]=[.9,1.]
    batch=SimpleNamespace(buffer_size=400,market_targets=targets,
                         observations={'v':np.zeros((400,3),np.float32)})
    model=SimpleNamespace(rollout_buffer=batch,policy=p,device='cpu',aux_loss_coef=.01,
                          max_grad_norm=.5,_aux_loss_history=[])
    before={k:v.clone() for k,v in p.named_parameters()}
    isolated_auxiliary(model)
    diff={k for k,v in p.named_parameters() if not torch.equal(v,before[k])}
    assert diff and all(k.startswith('pi_features_extractor.forward_predictor') for k in diff)
    assert len(model._aux_loss_history)==1 and p.pi_features_extractor.training
