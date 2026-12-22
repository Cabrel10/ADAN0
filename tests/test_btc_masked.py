"""Offline regression checks for the D observation and policy contracts."""
import gymnasium as gym
import torch
import pandas as pd
import numpy as np
import pytest
from adan_trading_bot.training.btc_masked import masks, command, LegalPolicy
from adan_trading_bot.training.btc_perception import Selection, grouping
from adan_trading_bot.features.btc_charts import names
from adan_trading_bot.features.btc_geometry import geometry, FIG
from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor
from adan_trading_bot.training.btc_inputs import WINDOWS

def example():
    obs={k:torch.randn(8,n,21) for k,n in WINDOWS.items()}
    obs.update(chart_features=torch.randn(8,len(names('D'))),
                portfolio_state=torch.zeros(8,32),s1_plan_scores=torch.randn(8,6),
                chart_plan=torch.zeros(8,6),context_vector=torch.randn(8,17))
    p=obs['portfolio_state']
    p[:,25]=1
    p[:,29]=1
    p[:,9]=torch.tensor([1,1,1,0,-1,0,1,1])
    p[1,25]=0
    p[2,29]=0
    p[4:6,6]=1
    obs['context_vector'][:,3]=.9
    obs['context_vector'][6,3]=.01
    obs['chart_plan'][:,5]=1
    obs['chart_plan'][7,5]=0
    return obs

def test_all_masks_and_commands():
    mask=masks(example())
    assert [torch.where(r)[0].tolist() for r in mask]==[[0,1,4],[0],[0],[0],[2,3],[2],[0],[0]]
    assert [command(i,[.1,-1])[0] for i in range(5)]==[0,1,0,-1,1]

def test_ppo_probabilities_and_isolation():
    torch.set_num_threads(1)
    torch.manual_seed(482)
    obs=example()
    space=gym.spaces.Dict({k:gym.spaces.Box(-10.,10.,tuple(x.shape[1:]),np.float32) for k,x in obs.items()})
    pi=LegalPolicy(space,gym.spaces.Discrete(5),lambda _:1.e-4,
        features_extractor_class=ContextualTemporalFusionExtractor,net_arch=[256],
        features_extractor_kwargs=dict(strict_btc=True,context_dim=17,features_dim=256,
            cnn_hidden=128,lstm_hidden=128,use_temporal_lstm=True,s1_dim=6,dropout=0.),share_features_extractor=False)
    pi.eval()
    a,v,log=pi(obs)
    mask=masks(obs)
    assert mask.gather(1,a[:,None]).all()
    dist=pi.get_distribution(obs).distribution
    assert (dist.probs[~mask]==0).all()
    assert (dist.probs[mask]>0).all()
    _,check,_=pi.evaluate_actions(obs,a)
    torch.testing.assert_close(log,check)
    with pytest.raises(RuntimeError):
        pi.evaluate_actions(obs,torch.full_like(a,3))
    v.sum().backward()
    assert all(p.grad is None for p in pi.pi_features_extractor.parameters())
    assert pi.vf_features_extractor.chart_proj.adapter[0].weight.grad.norm()>0
    pi.zero_grad()
    (-log.sum()).backward()
    assert all(p.grad is None for p in pi.vf_features_extractor.parameters())
    assert pi.pi_features_extractor.chart_proj.adapter[0].weight.grad.norm()>0

def test_causal_and_expired():
    n=160
    x=pd.DataFrame(index=pd.date_range('2019-01-01',periods=n,freq='5min'),
        data=dict(open=10.,close=10.,high=11.,low=9.,level_pivot_l=np.nan,level_pivot_h=np.nan,raw_atr=1.))
    x.loc[x.index[[6,16]],'level_pivot_h']=[12.,12.1]
    x.loc[x.index[10],'level_pivot_l']=8.
    y=geometry(x)
    assert y.double_top.iloc[16] and not y.double_top.iloc[15]
    assert y.support_known.iloc[106] and not y.support_known.iloc[107]
    assert not y.resistance_known.iloc[-1]
    x.loc[x.index[30]:,'close']=15.
    w=geometry(x)
    pd.testing.assert_frame_equal(y.iloc[:30],w.iloc[:30])
    assert w.bull_break.iloc[30]
    assert not w.resistance_known.iloc[30]
    assert set(FIG).issubset(w.columns)

def test_selection():
    assert len(names('C'))==218 and len(names('D'))==326
    assert sorted(sum(grouping(),[]))==list(range(326))
    x=torch.randn(9,326,requires_grad=True)
    y,p=Selection().select(x)
    torch.testing.assert_close(p.sum(1),torch.ones(9))
    assert p.std(0).min()>0
    y[:,0].sum().backward()
    assert x.grad.abs().sum(0).min()>0

