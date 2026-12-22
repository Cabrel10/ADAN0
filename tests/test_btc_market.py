"""Contracts for D3. Offline, no external orders."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import pytest
from adan_trading_bot.training.btc_market import (room_test,gate_receipt,MarketPolicy,prepare)
from adan_trading_bot.training.btc_barrier import (labels,HORIZON,ART,market)
from adan_trading_bot.training.btc_masked import masks


def test_mask_equals_execution_fee_gate():
    rng=np.random.default_rng(123)
    p=rng.uniform(-1,1,(300,11)).astype('f4')
    p[:,3]=np.arange(300)%2
    p[:,5]=1.
    p[:,8:]=np.array([.2,.5,.3])
    b=torch.zeros(300,32)
    b[:,[9,25,29]]=1
    obs=dict(portfolio_state=b,context_vector=torch.zeros(300,17),chart_plan=torch.tensor(p))
    out=masks(obs)
    obs['context_vector'][:,3]=1.
    assert torch.equal(masks(obs),out)
    for i,z in enumerate(p):
        sl=.03+.01*float(z[0]);rr=2.25+.75*float(z[1])
        receipt=gate_receipt(SimpleNamespace(_last_observation={'chart_plan':z}),sl,sl*rr,.0044)
        assert receipt['allowed']==bool(out[i,1])==bool(out[i,4])
    assert 0<int(out[:,1].sum())<300
    b[:,25]=0
    assert not masks(obs)[:,1].any()


def test_execution_rejects_inconsistent_plan():
    z=np.zeros(11)
    z[5]=1.
    env=SimpleNamespace(_last_observation={'chart_plan':z})
    with pytest.raises(RuntimeError):
        gate_receipt(env,.04,.09,.0044)
    with pytest.raises(RuntimeError):
        gate_receipt(env,.03,.0675,.002)


def test_first_touch_uses_next_open_and_gaps():
    t=pd.date_range('2018-01-01',periods=HORIZON+1,freq='5min')
    b=pd.DataFrame(dict(open=100.,low=100.,high=100.),index=t)
    b.loc[t[0],'high']=999.
    label=lambda x:labels(x,t[:1],np.array([.03]),np.array([2.]))[0]
    assert label(b)==2
    b.loc[t[1],'high']=107.
    assert label(b)==0
    b.loc[t[1],'low']=95.
    assert label(b)==1
    assert label(b.drop(t[3]))==-1


def test_no_calendar_determinism():
    from torch import nn
    pol=SimpleNamespace(action_net=lambda x:x,mlp_extractor=SimpleNamespace(forward_actor=lambda x:x),
        response=nn.Parameter(torch.tensor([[-5.6,2.4,1.,0.],[-5.6,-2.4,0.,-.6]])))
    obs={'portfolio_state':torch.zeros(3,32),'chart_plan':torch.zeros(3,11)}
    obs['chart_plan'][:,6]=torch.tensor([-1.,0.,1.])
    raw=torch.zeros(3,5,requires_grad=True)
    y=MarketPolicy.decision_logits(pol,raw,obs)
    buy=torch.logsumexp(y[:,[1,4]],1)-y[:,0]
    sell=y[:,3]-y[:,2]
    assert buy[0]<buy[1]<0<buy[2] and sell[0]>0>sell[1]>sell[2]
    (buy[-1]+sell[0]).backward()
    assert torch.isfinite(raw.grad).all() and pol.response.grad[:,1].abs().min()>0


def test_barriers_are_causal_and_fitted_only_before_ppo():
    meta=json.loads((ART/'plan.json').read_text())
    assert meta['fit_end']<'2019-07-01' and meta['last_label']<'2020-01-01'
    assert meta['brier']<meta['constant']
    t=pd.date_range('2020-01-05',periods=71,freq='5min')
    x=prepare(t)
    y=prepare(t[:48])
    np.testing.assert_array_equal(x[:48],y)
    assert x.shape==(71,11) and np.isfinite(x).all() and (np.abs(x)<=1).all()
    np.testing.assert_allclose(x[:,8:].sum(1),np.ones(len(x)),atol=1e-6)
