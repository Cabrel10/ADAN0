"""Contract tests. No broker, PPO optimization or protected evaluation sets."""
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from adan_trading_bot.training.btc_inputs import ROOT, WINDOWS, SYMBOL, configure, fit_observations
from adan_trading_bot.training.btc_checks import portfolio_test, verify_reward
from adan_trading_bot.environment.multi_asset_chunked_env import MultiAssetChunkedEnv
from adan_trading_bot.agent.feature_extractors import ContextualTemporalFusionExtractor


def config(tmp_path):
    return configure(yaml.safe_load((ROOT/'config/config.yaml').read_text()),tmp_path)


def test_train_scope_and_unavailable_inputs(tmp_path):
    cfg=config(tmp_path)
    assert list(cfg['workers'])==['w1']
    assert cfg['workers']['w1']['assets']==[SYMBOL]
    assert list(cfg['data']['data_dirs'])==['train']
    for live in (False,True):
        with pytest.raises(ValueError,match='offline TRAIN'):
            MultiAssetChunkedEnv(config=cfg,live_mode=live,data=None)


def test_tier_corruption_fails_closed(tmp_path):
    cfg=config(tmp_path)
    cfg['capital_tiers'][1]['max_position_size_pct']=75
    with pytest.raises(RuntimeError,match='five tiers'):
        configure(cfg,tmp_path)


def test_portfolio_receipts_and_duration(tmp_path):
    cfg=config(tmp_path)
    cfg['initial_capital']=20.50
    result=portfolio_test(SimpleNamespace(portfolio=SimpleNamespace(config=cfg)))
    assert result['exit']['duration_seconds']==48*3600
    assert result['exit']['exit_price']==pytest.approx(9998.)
    assert result['fees']==pytest.approx(.002*.0012*(10000+9998))


def test_legacy_and_strict_branches():
    torch.manual_seed(10)
    fields={k:gym.spaces.Box(-10.,10.,(n,21),dtype=np.float32) for k,n in WINDOWS.items()}
    fields['portfolio_state']=gym.spaces.Box(-10.,10.,(32,),dtype=np.float32)
    fields['context_vector']=gym.spaces.Box(-1.,1.,(17,),dtype=np.float32)
    fields['s1_plan_scores']=gym.spaces.Box(-10.,10.,(6,),dtype=np.float32)
    space=gym.spaces.Dict(fields)
    legacy=ContextualTemporalFusionExtractor(space)
    assert legacy.timeframe_keys==['5m','1h','4h'] and legacy.temporal_lstm is None
    assert set(legacy.cnn_layers)=={'5m','1h','4h'}
    strict=ContextualTemporalFusionExtractor(space,strict_btc=True,use_temporal_lstm=True)
    assert set(strict.cnn_layers)=={'1h','4h','1d'}
    assert isinstance(strict.temporal_lstm,torch.nn.LSTM)
    strict.eval()
    x={k:torch.randn((2,*v.shape)) for k,v in fields.items()}
    y=strict(x)
    assert torch.isfinite(y).all()
    assert not torch.allclose(y,strict(dict(x,**{'1d':x['1d'].flip(1)})))


def test_reward_rejects_double_fee():
    e=SimpleNamespace(_btc_audit=[{'equity':20.4}],_btc_reward_sum=0.,_btc_previous_equity=20.5,
                      _btc_total=0,_btc_dead=False,_btc_end=False)
    with pytest.raises(RuntimeError,match='log equity'):
        verify_reward(e,np.log(20.4/20.5)-.002,{})


def test_future_changes_do_not_affect_fitted_scaler(tmp_path):
    cfg=config(tmp_path)
    names=['open','high','low','close','volume']+cfg['data']['features_config']['timeframes']['4h']['indicators']
    dates=pd.date_range('2018-01-01','2020-02-01',freq='1D')
    sample=pd.DataFrame(np.random.default_rng(5).uniform(1.,2.,(len(dates),21)),index=dates,columns=names)
    def scale(frame):
        b=SimpleNamespace(features_config={'1d':names},scalers={})
        closed,x=fit_observations(b,{'1d':frame})['1d']
        assert closed[0]==frame.index[1]+pd.Timedelta(days=1)
        return b.scalers['1d'].transform(x.loc[:'2019-12-31'].values)
    changed=sample.copy()
    changed.loc['2020-01-01':]*=5
    np.testing.assert_array_equal(scale(sample),scale(changed))
