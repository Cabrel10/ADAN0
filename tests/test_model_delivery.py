"""New delivery contract checks on the actual trained artifact, not a synthetic network."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from adan_trading_bot.models.plan_inference import PlanModel

@pytest.fixture(scope='module')
def example():
    model=PlanModel('models/system_one_controlled_v1/best_calibrated.pt')
    states=pd.read_parquet('data/plan_dataset/spot_diagnostics/val_sample_v1/states.parquet')
    plans=pd.read_parquet('data/plan_dataset/spot_diagnostics/val_sample_v1/plans.parquet')
    row=plans.iloc[0];state=states.set_index('state_id').loc[row.state_id]
    named={n:float(state[n]) for n in model.layout.names}
    keys=('direction','sl_pct','tp_r','horizon','sl_min_bound','sl_max_bound')
    plan={k:row[k].item() if hasattr(row[k],'item') else row[k] for k in keys}
    return model,named,plan,json.loads(row.portfolio_context_json)

def test_actual_checkpoint_outputs_finite_and_reproducible(example):
    m,s,p,q=example;a=m.predict(s,[p],q);b=m.predict(s,[p],q)
    assert a==b and np.isfinite(list(a['scores'][0].values())).all()
    values=a['scores'][0]
    assert abs(values['p_tp_first']+values['p_sl_first']+values['p_timeout']-1)<1e-6
    assert a['fee_verified'] is False and not a['execution_authorized']

@pytest.mark.parametrize('bad',['Y_WIN','NET_RETURN','UNKNOWN'])
def test_unknown_state_not_zero_filled(example,bad):
    m,s,p,q=example
    with pytest.raises(ValueError):m.predict({**s,bad:0.},[p],q)

def test_outcome_never_enters_plan(example):
    m,s,p,q=example
    with pytest.raises(ValueError):m.predict(s,[{**p,'Y_WIN':1}],q)

def test_short_rejected(example):
    m,s,p,q=example
    with pytest.raises(ValueError):m.predict(s,[{**p,'direction':'SHORT'}],q)

def test_flat_sell_refused_and_owned_exit_only(example):
    m,s,p,q=example
    flat=m.predict(s,[p],q,exit_requested=True)
    assert flat['action']=='HOLD' and flat['reason']=='SELL_WITHOUT_INVENTORY'
    held={**q,'positions_open':1,'exposure_usd':12.}
    assert m.predict(s,[p],held)['action']=='HOLD'
    result=m.predict(s,[p],held,exit_requested=True)
    assert result['action']=='SELL_EXIT' and not result['execution_authorized']

def test_unavailable_portfolio_fails(example):
    m,s,p,q=example
    with pytest.raises(ValueError):m.predict(s,[p],{k:v for k,v in q.items() if k!='exposure_usd'})
    with pytest.raises(ValueError):m.predict(s,[p],{**q,'cash_usd':None})

def test_empty_plan_abstains(example):
    m,s,p,q=example
    assert m.predict(s,[],q)['action']=='HOLD'
