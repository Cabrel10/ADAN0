"""Offline D2 regression. No model learning or holdout access."""
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from adan_trading_bot.training.btc_hierarchical import (
    HierarchicalPolicy, direction_mode, joint, actor_advantages, masks)
from adan_trading_bot.training.btc_inputs import WINDOWS
from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor


def inputs():
    torch.manual_seed(19)
    x={k:torch.randn(9,n,21) for k,n in WINDOWS.items()}
    x.update(portfolio_state=torch.zeros(9,32), context_vector=torch.full((9,17),.7),
             chart_features=torch.randn(9,326), chart_plan=torch.zeros(9,8),
             s1_plan_scores=torch.randn(9,6))
    p=x['portfolio_state']
    p[:,[9,25,29]]=1
    x['chart_plan'][:,5]=1
    x['chart_plan'][1,6]=1
    x['chart_plan'][2:5,6:]=1
    p[3,25]=0
    p[4,29]=0
    p[5:8,6]=1
    p[5:7,9]=-1
    p[7,9]=0
    x['context_vector'][8,3]=0.
    return x


def test_joint_buy_not_penalized_by_sizes():
    prob=torch.tensor([[.4,.31,0.,0.,.29],[.4,.28,0.,0.,.32],
                       [.5,.25,0.,0.,.25],[0.,0.,.6,.4,0.]])
    assert direction_mode(prob).tolist()==[1,4,0,2]
    x=torch.tensor([[0.,.2,0.,0.,s] for s in (-20.,-1.,0.,1.,20.)])
    y=joint(x)
    q=y[:,[0,1,4]].softmax(1)
    torch.testing.assert_close(q[:,1:].sum(1),torch.sigmoid(x[:,1]))


def test_mask_and_actor_advantage_separation():
    x=inputs()
    b=SimpleNamespace(advantages=np.arange(9,dtype='f4')[:,None],
                      observations={k:v.numpy()[:,None] for k,v in x.items()})
    a=actor_advantages(b)
    b.advantages[[3,4,7,8],0]=1.e6
    np.testing.assert_array_equal(actor_advantages(b),a)
    assert a[[3,4,7,8]].tolist()==[0.]*4
    assert a[0]<a[1]<a[2] and a[5]<0<a[6]
    assert abs(a[:3].mean())<1.e-6


def test_native_policy_logprobs_and_gradients():
    torch.set_num_threads(1)
    x=inputs()
    space=gym.spaces.Dict({k:gym.spaces.Box(-10.,10.,tuple(v.shape[1:]),np.float32) for k,v in x.items()})
    pol=HierarchicalPolicy(space,gym.spaces.Discrete(5),lambda _:5e-5,net_arch=[256],
        features_extractor_class=ContextualTemporalFusionExtractor,share_features_extractor=False,
        features_extractor_kwargs=dict(strict_btc=True,context_dim=17,features_dim=256,
            cnn_hidden=128,lstm_hidden=128,use_temporal_lstm=True,s1_dim=6,dropout=0.))
    pol.eval()
    assert sum(p is pol.timing for g in pol.optimizer.param_groups for p in g['params'])==1
    m=masks(x)
    p=pol.get_distribution(x).distribution.probs
    assert (p[~m]==0.).all() and (p[m]>0.).all()
    assert ((p[2,1]+p[2,4])>.05) and p[0,0]>.95
    a,v,lp=pol(x,deterministic=True)
    assert torch.equal(a,direction_mode(p))
    assert torch.equal(a,pol._predict(x,deterministic=True))
    v2,lp2,_=pol.evaluate_actions(x,a)
    torch.testing.assert_close(lp,lp2)
    torch.testing.assert_close(v,v2)
    torch.testing.assert_close(v,pol.predict_values(x))
    v.sum().backward()
    assert all(p.grad is None for p in pol.pi_features_extractor.parameters())
    pol.zero_grad(set_to_none=True)
    pick=torch.tensor([0,1,4,0,0,2,3,2,0])
    _,log,_=pol.evaluate_actions(x,pick)
    (-log.sum()).backward()
    assert pol.timing.grad.abs().sum()>0
    assert pol.action_net.weight.grad.norm(dim=1).min()>0
    assert all(p.grad is None for p in pol.vf_features_extractor.parameters())
