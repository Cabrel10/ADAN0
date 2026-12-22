"""Causal inputs for the single-actor TRAIN profile of train_parallel_agents."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / 'data/processed/indicators/train/BTCUSDT'
SYMBOL = 'BTCUSDT'
START, END = pd.Timestamp('2020-01-01'), pd.Timestamp('2022-01-01')
WINDOWS = {'5m': 48, '1h': 24, '4h': 18, '1d': 20}
DURATIONS = {k: pd.Timedelta(k if k != '5m' else '5min') for k in WINDOWS}


def require(condition, reason):
    if not condition:
        raise RuntimeError('ADAN BTC STOP | ' + reason)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def macro_train(folder, btc):
    """Calendar-day alignment, identical to ExogenousRegimeOracle.fit, no bfill."""
    from adan_trading_bot.environment.exogenous_regime_oracle import ExogenousRegimeOracle
    quotes = {}
    for key, ticker in [('spy', 'SPY'), ('dxy', 'DX-Y.NYB'), ('gold', 'GC=F'), ('vix', '^VIX')]:
        path = Path(folder) / (key + '.json')
        data = json.loads(path.read_bytes())['chart']['result'][0]
        require(data['meta']['symbol'] == ticker, 'ticker ' + key)
        times = pd.to_datetime(data['timestamp'], unit='s').normalize()
        require(times.is_monotonic_increasing and times.max() < END, 'macro chronology ' + key)
        s = pd.Series(data['indicators']['quote'][0]['close'], index=times).dropna()
        s = s.groupby(level=0).last()
        require(len(s) >= 940 and s.min() > 0 and s.index.to_series().diff().max().days <= 7,
                'macro coverage ' + key)
        quotes[key] = s
    macro = pd.DataFrame(quotes).reindex(btc.index).ffill(limit=7)
    train = btc.loc['2018-01-01':'2019-12-31']
    require(train.size >= 720 and train.index.max() < START, 'Oracle fit period')
    require(np.isfinite(macro.loc['2018-02-01':].values).all(), 'macro missing')
    oracle = ExogenousRegimeOracle()
    oracle.fit(macro.loc[train.index], train)
    require(oracle.is_fitted and oracle.scaler.n_features_in_ == 13, 'Oracle 13 features')
    return oracle, macro


class LiveSystemOne:
    """Run the frozen OOF networks on causal state/plan features and current capital."""
    def __init__(self):
        from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
        from adan_trading_bot.features.feature_registry import get_feature_registry, registry_path
        from adan_trading_bot.features.relation_graph import RelationGraph, load_graph_window
        from adan_trading_bot.models.grouped_perception import GroupedRelationalPerception, build_layout
        from adan_trading_bot.models.plan_judgment_core import PlanJudgmentCore
        from adan_trading_bot.offline.train_plan_system_one import Standardizer
        registry = get_feature_registry()
        contract = FeatureAvailabilityContract(registry)
        self.layout = build_layout(contract.eligible_names(), contract)
        graph = RelationGraph(registry).qualify_on_raw_train(load_graph_window(TRAIN / '5m.parquet'), contract)
        self.folds = {}
        self.calls = 0
        self.cache = None
        for year in (2020, 2021):
            meta = json.loads((ROOT / f'data/s1_scores/s1_{year}_72h_pytorch_oof.meta.json').read_bytes())
            path = ROOT / f'models/plan_system_one_72h_pytorch/oof_{year}/best_calibrated.pt'
            require(digest(path) == meta['checkpoint_sha256'] and
                    digest(registry_path()) == meta['registry_sha256_current'], 'S1 provenance')
            ck = torch.load(path, map_location='cpu', weights_only=False)
            require(list(self.layout.names) == list(ck['layout_names']), 'S1 layout')
            cfg = ck['config']
            fold = f'data/plan_dataset/oof_72h_nested_fold_{year}'
            require(cfg['train'] == fold + '/train' and not cfg['flat'] and not cfg['control_v2'], 'S1 fold')
            perception = GroupedRelationalPerception(self.layout, graph, contract, flat=False, variant='v3_residual')
            core = PlanJudgmentCore()
            for module, key in [(perception, 'perception'), (core, 'core')]:
                module.load_state_dict(ck[key], strict=True)
                module.eval().requires_grad_(False)
            folder = ROOT / fold / 'score'
            for key in ('states', 'plans'):
                require(digest(folder / (key+'.parquet')) == meta[key+'_parquet_sha256'], 'S1 ' + key)
            states = pd.read_parquet(folder / 'states.parquet', columns=['state_id','decision_close_ts',
                                      'feature_available_at', *self.layout.names])
            plans = pd.read_parquet(folder / 'plans.parquet', columns=['state_id','direction','sl_pct',
                                      'tp_r','horizon','sl_min_bound','sl_max_bound','decision_timestamp'])
            frame = states.merge(plans, on='state_id', validate='one_to_one').set_index('decision_close_ts').sort_index()
            require(len(frame) == meta['n_states'] and frame.index.is_unique and
                    (frame.index.year == year).all() and (frame.feature_available_at <= frame.index).all()
                    and (frame.decision_timestamp + DURATIONS['5m'] == frame.index).all()
                    and (frame.direction == 'LONG').all() and (frame.horizon == 864).all(), 'S1 availability')
            self.folds[year] = frame, perception, core, Standardizer(state=ck['standardizer']), ck['temperatures']

    @torch.inference_mode()
    def score(self, now, allocation, held, candles):
        from adan_trading_bot.models.grouped_perception import encode_state
        frame, perception, core, norm, temp = self.folds[now.year]
        idx = int(frame.index.searchsorted(now, side='right')) - 1
        if idx < 0 and now.year == 2021:
            frame, perception, core, norm, temp = self.folds[2020]
            idx = len(frame)-1
        require(idx >= 0, 'no causal S1 plan')
        stamp = frame.index[idx]
        key = (stamp, float(allocation), bool(held))
        if self.cache is None or key != self.cache[0]:
            row = frame.iloc[idx]
            require(stamp <= now and np.isclose(candles.at[stamp - DURATIONS['5m'], 'close'],
                     row['bar_5m.close'], rtol=1e-5), 'S1 candle alignment '+str(stamp))
            state = encode_state(self.layout, {n: float(row[n]) for n in self.layout.names})
            x = norm({g: torch.as_tensor(v).unsqueeze(0) for g, v in state.items()})
            sl = float(row.sl_pct)
            plan = torch.tensor([[1., sl, float(row.tp_r), row.horizon / 288.,
                                  sl / row.sl_min_bound - 1, row.sl_max_bound / sl - 1]], dtype=torch.float32)
            portfolio = torch.tensor([[allocation, allocation*sl, allocation, float(held)]], dtype=torch.float32)
            pred = core(perception(x['bar'], x['seq'], x['c1h'], x['c4h'], x['ind'], plan, portfolio))
            outcome = (pred['outcome'] / float(temp['outcome'])).softmax(-1).reshape(-1)
            win = (pred['win'] / float(temp['win'])).sigmoid().item()
            result = np.array([*outcome.tolist(), win, pred['net_return'].item(), pred['mae_r'].item()], np.float32)
            require(result.shape == (6,) and np.isfinite(result).all(), 'S1 output')
            self.cache = key, result
            self.calls += 1
        age = (now-stamp).total_seconds()/3600
        require(age >= 0, 'future plan')
        if age > 72:
            return np.zeros(6, np.float32), age  # Explicit missing-plan mask, no entries allowed.
        return self.cache[1].copy(), age


def configure(cfg, folder):
    from copy import deepcopy
    require([(r['min_capital'],r['max_capital'],r['max_position_size_pct']) for r in cfg['capital_tiers']]
            == [(11,30,90),(30,100,65),(100,300,48),(300,1000,28),(1000,None,20)], 'five tiers')
    for r in cfg['capital_tiers']:
        r['exposure_range'][1] = r['max_position_size_pct']
        r['exposure_range'][0] = min(r['exposure_range'])
        r['max_concurrent_positions'] = 1
    cfg['btc_strict'] = str(Path(folder).resolve())
    cfg['dbe']['btc_strict'] = cfg['btc_strict']
    cfg['assets'] = cfg['data']['assets'] = [SYMBOL]
    cfg['data']['data_dirs'] = {'train':str(TRAIN.parent)}
    cfg['data']['timeframes'] = list(WINDOWS)
    features = cfg['data']['features_config']['timeframes']
    features['1d'] = deepcopy(features['4h'])
    wc = deepcopy(cfg['workers']['w1'])
    wc.update(profile='swing',name='BTC swing',assets=[SYMBOL],timeframes=list(WINDOWS),
              data_split='train',max_position_steps=576,max_positions=1)
    wc.pop('dbe',None)
    cfg['workers'] = {'w1':wc}
    cfg.setdefault('trading',{}).update(assets=[SYMBOL],timeframes=list(WINDOWS))
    cfg['portfolio']['initial_balance']=20.5
    cfg['environment'].update(initial_balance=20.5,commission=.002,max_positions=1,min_order_value=11.)
    cfg['environment'].setdefault('observation',{}).update(window_sizes=dict(WINDOWS),timeframes=list(WINDOWS))
    cfg['trading_rules'].update(commission_pct=.002,enable_position_cap=True,max_position_steps=576)
    cfg.setdefault('risk_management',{})['min_trade_value']=11.
    cfg['agent'].update(n_steps=500,batch_size=125,gamma=.998,gae_lambda=.97)
    cfg['reward_shaping']['future_reward']=dict(enabled=True, mode='future_guided',round_trip_fees=.004)
    return cfg


def load_btc(loader):
    """Use the official parquet reader before its optional master-clock upsampling."""
    from adan_trading_bot.data_processing.feature_engineer import FeatureEngineer
    require(loader.assets_list == [SYMBOL] and loader.data_split == 'train', 'BTC TRAIN only')
    frames = {}
    for tf in ('5m', '1h', '4h'):
        path = loader._get_data_path(SYMBOL,tf)
        require(path.resolve() == TRAIN / (tf+'.parquet') and
                digest(path) == path.with_suffix('.sha256').read_text().split()[0], 'TRAIN hash '+tf)
        frames[tf] = loader._load_asset_timeframe(SYMBOL,tf)
    daily = frames['5m'].resample('1D').agg(dict(open='first', high='max', low='min',
                                                  close='last', volume='sum')).dropna()
    if loader.config.get('chart_variant')=='D':
        t=frames['5m']
        t=t.loc[t.index==t.index.floor('5min')]
        g=t.resample('1D')
        daily=g.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
        daily=daily.loc[g.close.count()==288]
    fe = FeatureEngineer(data_config=loader.config, models_dir=loader.config['btc_strict'])
    # The 4h indicator periods are the longest ones in the repo. Use them on actual daily bars.
    frames['1d'] = fe.calculate_indicators_for_single_timeframe(daily, timeframe='4h')
    for tf, df in frames.items():
        require(df.index.is_unique and df.index.is_monotonic_increasing and df.index.max() < END
                and df.index.min() < START and df.index.max() >= pd.Timestamp('2021-12-31'), 'TRAIN times '+tf)
        cols = loader.features_by_timeframe[tf]
        require(len(cols)==21 and set(cols).issubset(df.columns), 'features '+tf+' '+str(cols))
        df = df.loc['2018-01-01':,cols].astype('float64')
        require(np.isfinite(df.values).all() and (df.close>0).all(), 'nonfinite '+tf)
        frames[tf] = df
    return {SYMBOL:frames}


def fit_observations(builder,frames,geometry=False):
    """Frozen scaling on completed bars preceding 2020. Transform OHLC to relative prices."""
    from sklearn.preprocessing import StandardScaler
    result = {}
    for tf, df in frames.items():
        x = df.copy()
        for k in ('open','high','low','close'):
            x[k] = np.log(df[k]/df.close.shift(1))
        if geometry:
            # Replace duplicate log-close channel by a dimensionless candle location.
            x.close=((2*df.close-df.low-df.high)/(df.high-df.low).replace(0,np.nan)).fillna(0.)
        x.volume = np.log1p(df.volume)
        x = x.iloc[1:]
        closed = x.index + DURATIONS[tf]
        history = x.loc[(closed < START) & (closed >= pd.Timestamp('2018-04-01'))]
        require(len(history)>400 and np.isfinite(x.values).all(), 'scaling '+tf)
        builder.scalers[tf] = StandardScaler().fit(history[builder.features_config[tf]].values)
        result[tf] = (closed,x)
    return result


def prepare_inputs(env):
    """Bind only to the existing environment, at its regular reset."""
    from ..environment.dynamic_behavior_engine import DynamicBehaviorEngine
    from ..future_arena.reward_bridge import RewardBridge
    require(not env.live_mode and env.assets == [SYMBOL] and list(env.data) == [SYMBOL]
            and env.timeframes == list(WINDOWS), 'offline single BTC')
    pm = env.portfolio_manager
    pm.reset()
    require(pm.cash==20.50 and pm.fee_pct==.002, 'initial balance or fee')
    if not hasattr(env,'system_one'):
        env._bars = env.data[SYMBOL]['5m']
        mode = env.config.get('chart_variant','A')
        if mode!='A':
            from ..features.btc_charts import ChartStore
            env.chart_store = ChartStore(mode,env._bars.index)
            if env.config.get('btc_market'):
                from .btc_market import prepare
                env._market_plan=prepare(env._bars.index[env.chart_store.start:])
        env._windows = fit_observations(env.state_builder,env.data[SYMBOL],mode=='D')
        env.system_one = LiveSystemOne()
        env._daily = env._bars.close.resample('1D').last().dropna()
        env._oracle,env._macro = macro_train(env.config['btc_strict'],env._daily)
        env._btc_gate = 0
        env._btc_total = 0
        env._btc_history = []
        env._btc_audit = []
    env.arena = RewardBridge.from_config(env.config,seed=1729)
    require(not env.arena.is_noop,'Future Arena unavailable')
    env._arena_score = 0.
    env._btc_previous_equity = 20.5
    env._btc_reward_sum = 0.
    env._btc_net = env._btc_fees = 0.
    env._btc_exit_count = 0
    env._btc_initial = int(env._bars.index.searchsorted(env.system_one.folds[2020][0].index[0]))
    if getattr(env,'_btc_calendar',False):
        from .btc_rolling import reset_clock
        reset_clock(env)
    env._btc_i = env._btc_initial
    env._btc_peak,env._btc_dd = 20.50,0.
    env._btc_held = 0
    env._btc_open = False
    env._btc_dead = env._btc_end = False
    env._btc_current = False
    env.system_one.cache = None
    env.dbe = env.dynamic_behavior_engine = DynamicBehaviorEngine(config=env.dbe.config,
                                                     finance_manager=pm,worker_id=env.worker_id)
    pm.dbe = env.dbe
    env.dbe._oracle,env.dbe._macro_df = env._oracle,env._macro
    env.dbe._btc_train = env._daily
    env.dbe.env = env
    for i in range(env._btc_i-125,env._btc_i-1):
        env.dbe.get_regime_probabilities(market_row(env,i))
    require(env.dbe._hmm_fitted,'HMM not fitted')
    env._scalers_fitted = True
    return {SYMBOL:{k:v.loc[env._bars.index[env._btc_initial]:] for k,v in env.data[SYMBOL].items()}}


def market_row(env,i):
    row = env._bars.iloc[i]
    return dict(observation_id=int(i), log_return=float(row.log_return),atr_pct=float(row.atr_pct),
                rsi_norm=float(row.rsi_14)/100.,volume_ratio_20=float(row.volume_ratio_20))


def closed_observation(env):
    now = env._bars.index[env._btc_i]
    pm = env.portfolio_manager
    env._locked_tier = pm.get_current_tier()
    cap = env._locked_tier['max_position_size_pct']/100.
    env.dbe.set_current_timestamp(now)
    hmm = env.dbe.get_regime_probabilities(market_row(env,env._btc_i-1))
    oracle = env.dbe.get_oracle_probs()
    require(env.dbe._hmm_fitted and np.isfinite(hmm).all() and np.isclose(hmm.sum(),1), 'HMM')
    env._btc_closes = {}
    views = {}
    for tf, (closed, frame) in env._windows.items():
        end = closed.searchsorted(now, side='right')
        n = WINDOWS[tf]
        require(end>=n and closed[end-1]<=now, 'window '+tf)
        env._btc_closes[tf] = closed[end-1]
        views[tf] = frame.iloc[end-n:end]

    obs = env.state_builder.build_observation(WINDOWS['5m'],{SYMBOL:views},
                   portfolio_manager=pm,hmm_probs=hmm,oracle_probs=oracle)
    bar = env._bars.iloc[env._btc_i-1]
    ctx = obs['context_vector']
    ctx[:3] = [np.clip(bar.atr_pct,0,1),np.clip(bar.ema_20_ratio,-1,1),np.clip(bar.adx_14/100,0,1)]
    require(np.allclose(ctx[3:6],hmm) and np.allclose(ctx[14:],oracle), 'FiLM input')
    for tf in WINDOWS:
        require(np.isfinite(obs[tf]).all() and np.ptp(obs[tf],axis=0)[:5].sum()>0,
                'bad StateBuilder view '+tf)
        obs[tf] = obs[tf].astype(np.float32)
    pm.current_step = env.current_step
    p = pm.get_state_vector()
    require(p.shape == (20,) and np.isclose(p[0],min(10,pm.cash/20.50),atol=1e-5), 'PM vector')
    scores,age = env.system_one.score(now,cap,pm.btc_active,env._bars)
    env._btc_valid = age <= 72
    env._btc_plan_age = age
    obs['s1_plan_scores'] = scores
    free = pm.available_credits(now)
    waits = sorted([(t+pd.Timedelta(hours=48)-now).total_seconds()/172800 for t in pm.btc_credits])
    tier = env.config['capital_tiers'].index(env._locked_tier)
    extra = [float(i==tier) for i in range(5)] + [free/3, *waits, *([0.]*(3-len(waits))),
                                                    float(env._btc_valid),min(1.,age/72),env._arena_score]
    # BTC observation v2. Slot 9 was reserved, the tensor stays 32-wide.
    from .btc_decisions import readiness
    p[9] = readiness(env, env.current_step + 1, free, env._btc_valid, pm.btc_active)
    if env.config.get('btc_cycle'):
        from .btc_cycle import position_context
        position_context(env,p,float(bar.close))
    obs['portfolio_state'] = np.r_[p,extra].astype(np.float32)
    if hasattr(env,'chart_store'):
        env._chart_times = env.state_builder.add_chart_features(obs,env.chart_store,env._btc_i,now)
    if env.config.get('btc_market'):
        obs['chart_plan']=env._market_plan[env._btc_i-env.chart_store.start].copy()
    elif env.config.get('chart_variant')=='D':
        from .btc_masked import chart_plan
        obs['chart_plan']=chart_plan(env,now)
        if env.config.get('btc_hierarchical'):
            # Exact close stamps only. No false 4h event when an aggregate is missing.
            fresh=[float(env._chart_times[t]==now.isoformat()) for t in ('1h','4h')]
            require(fresh[1]<=fresh[0],'inconsistent chart clock')
            obs['chart_plan']=np.r_[obs['chart_plan'],fresh].astype(np.float32)
    require(env.observation_space.contains(obs), 'observation space '+str({k:v.shape for k,v in obs.items()}))
    env._last_observation = obs
    return obs


