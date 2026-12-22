import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import yaml

from adan_trading_bot.training.btc_inputs import configure,ROOT,SYMBOL
from adan_trading_bot.training.btc_checks import close_on_limit
from adan_trading_bot.features.btc_charts import annotate, names, DATA
from adan_trading_bot.portfolio.portfolio_manager import PortfolioManager
from strategies.structural_chart_signals import compute_chart_features, compute_inter_timeframe_features


def bars(n=400):
    rng=np.random.default_rng(42)
    c=100+(rng.normal(size=n)).cumsum()
    return pd.DataFrame(dict(open=c-.12,close=c,high=c+1,low=c-1,volume=rng.uniform(2.,40.,n)),
                        index=pd.date_range('2019-01-01',periods=n,freq='5min'))


def test_same_primitives_and_ties():
    x=bars()
    x.iloc[100:125]=x.iloc[100].values
    a=compute_chart_features(x)
    b=compute_chart_features(x,streaming=True)
    pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_future_mutation():
    x=bars()
    first=annotate(x,1/12)[0]
    x.iloc[281:]*=8
    second=annotate(x,1/12)[0]
    pd.testing.assert_frame_equal(first.iloc[:281],second.iloc[:281],check_exact=True)
    assert len(names('B'))<len(names('C'))
    assert len(names('C'))==len(set(names('C')))


def test_pivot_only_known_after_confirmation():
    x=bars()
    x.iloc[41,x.columns.get_loc('high')]=1000
    f,_,z=annotate(x,1/12)
    assert z.pivot_h.iloc[43]==1000
    assert z.resistance.iloc[42]!=1000
    assert z.resistance.iloc[43]==1000


def test_inter_timeframes_prefix():
    d={tf:compute_chart_features(bars(),streaming=True) for tf in ['5m','1h','4h','1d']}
    a=compute_inter_timeframe_features(d)
    b=compute_inter_timeframe_features({k:x.iloc[:261] for k,x in d.items()})
    assert a.shape[1]==62
    pd.testing.assert_frame_equal(a.iloc[:261],b,check_exact=True)


def test_drawdown_settles_once_with_clock_and_fee():
    cfg=configure(yaml.safe_load((ROOT/'config/config.yaml').read_text()),ROOT)
    cfg['initial_capital']=20.5
    pm=PortfolioManager(config=cfg,worker_id=0,max_positions=1)
    pm.reset()
    now=pd.Timestamp('2020-02-02')
    env=SimpleNamespace(portfolio_manager=pm,config=cfg,_locked_tier=pm.get_current_tier(),_btc_end=False)
    assert pm.open_position(SYMBOL,10000.,.0012,.04,.08,timestamp=now,current_prices={SYMBOL:10000.},
                            current_step=0,timeframe='5m')
    assert not close_on_limit(env,now,{SYMBOL:10000.})
    close=now+pd.Timedelta(minutes=5)
    mark={SYMBOL:3000.}
    pm.register_market_timestamp(close)
    pm._update_equity(mark)
    assert close_on_limit(env,close,mark)
    assert not pm.btc_active and pm.available_credits(close)==2
    assert pm.available_credits(close+pd.Timedelta(hours=48))==3
    assert len(pm.btc_exits)==1 and pm.btc_exits[0]['close_reason']=='DRAWDOWN_KILL_FORCE_CLOSE'
    assert pm.btc_exits[0]['duration_seconds']==300
    assert pm.equity==pytest.approx(20.50+pm.btc_exits[0]['pnl_net'])
    assert pm.btc_fees==pytest.approx(.002*.0012*(10000+3000*.9998))
