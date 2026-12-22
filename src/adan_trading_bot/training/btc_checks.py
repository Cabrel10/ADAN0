"""Qualification and reconciliation for the official ADAN BTC worker. No simulator."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from .btc_inputs import require, SYMBOL, ROOT, WINDOWS, configure, digest


def close_on_limit(env, closed_at, mark):
    # The strict worker must settle at the first breached mark, before reset.
    pm=env.portfolio_manager
    cap=float(pm.initial_capital)
    pct=float(env._locked_tier.get('max_drawdown_pct',
              env.config.get('risk_parameters',{}).get('max_drawdown_pct',40.)))
    require(cap==20.50 and 0<pct<=100,'drawdown configuration')
    killed = bool((cap-pm.equity)/cap >= pct/100. or pm.equity < 11.50)
    if (killed or env._btc_end) and pm.btc_active:
        reason='DRAWDOWN_KILL_FORCE_CLOSE' if killed else 'TRAIN_END'
        receipt=pm.close_position(SYMBOL,mark[SYMBOL]*.9998,timestamp=closed_at,
                                  current_prices=mark,reason=reason)
        require(receipt and not pm.btc_active, 'terminal BTC settlement')
    return killed


def reconcile(env, requested, executed):
    """At the end of the native order pass, mark t+1 through PortfolioManager and verify receipts."""
    pm = env.portfolio_manager
    i = env._btc_i
    require(env.current_step == i-env._btc_initial+1,'5m clock divergence')
    bar = env._bars.iloc[i]
    now = env._bars.index[i]
    pm.btc_open_price = float(bar.open)
    entered = not env._btc_open and pm.btc_active
    left = env._btc_open and not pm.btc_active
    require(executed == (1 if entered else 2 if left else 0), 'execution mismatch')
    pos = pm.positions.get(SYMBOL)
    if entered:
        require(requested == 1 and env._btc_valid,'unapproved entry')
        cost = pos.entry_price*pos.size
        cap = env._locked_tier['max_position_size_pct']/100.
        require(np.isclose(pos.entry_price,bar.open*1.0002,rtol=1e-9) and
                11.-1e-9<=cost<=env._btc_previous_equity*cap+1e-8, 'entry ledger')
        env._btc_fees += .002*cost
        env._btc_entry = env.current_step
        env._btc_high = env._btc_low = pos.entry_price
        env._btc_sl,env._btc_tp = pos.stop_loss_pct,pos.take_profit_pct
        env._btc_allocation = cost/env._btc_previous_equity
    if pm.btc_active:
        env._btc_high = max(env._btc_high,bar.high)
        env._btc_low = min(env._btc_low,bar.low)
        env._btc_held += 1
    mark = {SYMBOL:float(bar.close)}
    closed_at = now + pd.Timedelta(minutes=5)
    pm.register_market_timestamp(closed_at)
    pm.update_market_price(mark,env.current_step+1,{SYMBOL:float(bar.low)},{SYMBOL:float(bar.high)})
    env._btc_i += 1
    env._btc_end = env._btc_i >= len(env._bars)-2
    if getattr(env,'_btc_calendar',False) and not pm.btc_active and env._btc_i>=env._btc_boundary:
        env._btc_end = True
    killed = close_on_limit(env, closed_at, mark)
    require(len(pm.btc_exits)-env._btc_exit_count in (0,1),'exit count')
    closed = len(pm.btc_exits)>env._btc_exit_count
    if closed:
        r = pm.btc_exits[-1]
        env._btc_exit_count += 1
        entry,exit_,qty = r['entry_price'],r['exit_price'],r['size']
        fees = (entry+exit_)*qty*.002
        net = (exit_-entry)*qty-fees
        env._btc_net += net
        env._btc_fees += exit_*qty*.002
        require(abs(net-r['pnl_net'])<1e-8 and abs(fees-r['fees'])<1e-8,'close receipt')
        held = env.current_step-env._btc_entry+int(not left)
        elapsed = r['duration_seconds']
        require(0 <= held <= 576 and 0 <= elapsed <= 172800 and
                ('duration' not in r['close_reason'].lower() or elapsed == 172800), 'holding period')
        env._arena_score = env.arena.contribution(profile='swing',timeframe='5m',closed=True,
            pnl_gross=exit_/entry-1,steps_held=held,close_reason=r['close_reason'],direction=1.,
            size=env._btc_allocation,sl_chosen=env._btc_sl,tp_chosen=env._btc_tp,
            mfe=env._btc_high/entry-1,mae=1-env._btc_low/entry)
        require(not env.arena.last_error and np.isfinite(env._arena_score),'Future Arena')
        env._last_sell_step_by_asset[SYMBOL] = env.current_step
    pos = pm.positions.get(SYMBOL)
    active = bool(pos and pos.is_open)
    equity = 20.50 + env._btc_net
    if active:
        equity += pos.size*(bar.close-pos.entry_price*1.002)
    require(active==pm.btc_active and abs(pm.equity-equity)<1e-7 and
            abs(pm.btc_fees-env._btc_fees)<1e-7 and equity>0, 'equity/fees')
    free = pm.available_credits(closed_at)
    locked = sum((closed_at-pd.Timestamp(r['closed_at']).tz_localize(None))<pd.Timedelta(hours=48)
                 for r in pm.btc_exits[-3:])
    require(0<=free<=3 and free+locked+int(active)==3,'rolling credits')
    env._btc_open = active
    fee_delta = env._btc_fees-getattr(env,'_d2_last_fees',0.) if env.current_step>1 else env._btc_fees
    env._d2_last_fees=env._btc_fees
    env._btc_peak = max(env._btc_peak,equity)
    env._btc_dd = max(env._btc_dd,1-equity/env._btc_peak)
    env._btc_dead = killed or (not active and equity*.90 < 11)
    row = dict(equity=float(equity),fees=float(pm.btc_fees),credits=int(free),entered=bool(entered),
               requested=int(requested),executed=int(executed),closed=bool(closed),held=active,
               trades=len(pm.btc_exits),drawdown=float(env._btc_dd),timestamp=now.isoformat())
    if getattr(env,'_btc_calendar',False):
        row.update(episode_peak=float(env._btc_peak),episode_dd=float(1-equity/env._btc_peak))
    row['risk_terminal']=killed
    if entered:
        row.update(entry_price=float(bar.open)*1.0002,
                   stop_price=float(bar.open)*1.0002*(1-env._btc_sl),
                   target_price=float(bar.open)*1.0002*(1+env._btc_tp))
    if closed:
        row.update(entry_price=entry, exit_price=exit_, quantity=qty,trade_fees=fees,
                   mfe=float(env._btc_high/entry-1),mae=float(1-env._btc_low/entry),
                   opened_at=r['opened_at'],closed_at=r['closed_at'])
        row.update(reason=r['close_reason'],net=r['pnl_net'],duration=held,
                   duration_seconds=elapsed,arena=env._arena_score)
    from .btc_decisions import complete
    complete(env, row)
    if env.config.get('chart_variant')=='D':
        if env.config.get('btc_hierarchical'):
            require(fee_delta>=0 and (entered or closed or fee_delta==0.),'D2 fee event')
            row['fee_delta']=float(fee_delta)
        # Labels measured at t+1, only attached to the receipt after execution.
        prev=env._bars.close.iloc[i-1]
        row['market_target']=[float(np.clip(np.log(x/prev)*100.,-5.,5.)) for x in (bar.close,bar.high,bar.low)]
        row['market_target'] += [float(row.get('arena',0.)),float(closed)]
    env._btc_audit.append(row)


def verify_reward(env, reward, info):
    row = env._btc_audit[-1]
    equity = row['equity']
    env._btc_reward_sum += float(reward)
    require(abs(env._btc_reward_sum-np.log(equity/20.50))<1e-7,'log equity identity')
    require(abs(reward-np.log(equity/env._btc_previous_equity))<1e-9,'reward drift')
    env._btc_previous_equity = equity
    env._btc_total += 1
    row['reward'] = float(reward)
    info['btc'] = row
    if env._btc_dead or env._btc_end:
        env._btc_history.append(dict(row,dead=bool(env._btc_dead),steps=env.current_step))

def output(folder, name, value):
    print(json.dumps(value,allow_nan=False,default=str),flush=True)
    with (folder/name).open("x") as f:
        json.dump(value,f,indent=2,default=str,allow_nan=False)


def run_checks(args, worker_type):
    from stable_baselines3.common.env_checker import check_env
    from adan_trading_bot.environment.multi_asset_chunked_env import MultiAssetChunkedEnv
    from adan_trading_bot.agent.feature_extractors import WorldModelPPO, ContextualTemporalFusionExtractor
    from stable_baselines3.common.vec_env import VecNormalize
    import os, inspect, logging
    require(1<=args.num_cpus<=8,'cpu limit')
    torch.set_num_threads(min(args.num_cpus, max(1,len(os.sched_getaffinity(0))),4))
    folder = Path(args.checkpoint_dir).resolve()
    folder.mkdir(exist_ok=False,parents=True)
    config = configure(yaml.safe_load(Path(args.config).read_text()),args.macro_train_dir)
    config['dbe']['enabled'] = True
    config['chart_variant'] = args.btc_charts
    config['btc_hierarchical']=getattr(args,'btc_hierarchical',False)
    config['btc_market']=getattr(args,'btc_market',False)
    config['btc_cycle']=getattr(args,'btc_cycle',False)
    config['btc_rolling']=getattr(args,'btc_rolling',False)
    config['environment']['max_steps'] = 250000
    config['environment'].setdefault('hard_constraints',{})['min_order_value_usdt']=11.
    config['trading_rules']['min_order_value_usdt'] = 11.
    config['data']['data_split']='train'
    config['trading']['frequency']={'force_trade_steps':500001}
    logging.disable(logging.INFO)
    params = dict(adan_config=config,worker_idx=0,envs_per_worker=1,use_subproc=False,
                  gamma=.998,ent_coef=.001,learning_rate=.0001,interval_timesteps=5000,
                  btc_output=str(folder),_max_iterations=args.steps//5000)
    worker=worker_type(config=params)
    vec = worker.vec_env
    env=vec.venv.envs[0].unwrapped
    model=worker.model
    fe=model.policy.features_extractor
    require(type(model) is WorldModelPPO and type(fe) is ContextualTemporalFusionExtractor and
            type(env) is MultiAssetChunkedEnv and type(vec) is VecNormalize and vec.num_envs==1
            and model.n_steps==(1000 if config['btc_hierarchical'] else 500) and model.num_timesteps==0 and fe.use_temporal_lstm
            and fe.timeframe_keys==list(WINDOWS),'official architecture')
    if args.btc_charts=='D':
        from .btc_perception import install
        from .btc_masked import LegalPolicy,LegalActions
        require(isinstance(model.policy,LegalPolicy) and isinstance(vec.venv.envs[0],LegalActions)
                and not model.policy.share_features_extractor and not model.use_sde,'incorrect D path')
        if config['btc_hierarchical']:
            from .btc_hierarchical import HierarchicalPolicy
            if config['btc_cycle']:
                from .btc_cycle import CyclePolicy, SCHEMA
                require(type(model.policy) is CyclePolicy and model.btc_observation_schema==SCHEMA,
                        'D4 policy and schema')
            require(isinstance(model.policy,HierarchicalPolicy) and model.gamma==model.gae_lambda==.999
                    and not model.normalize_advantage and model.btc_observation_schema==(
                        SCHEMA if config['btc_cycle'] else 'btc32-v4-D3' if config['btc_market'] else 'btc32-v3-D2'),
                    'D2 PPO contract')
        output(folder,'supervision.json',install(model.policy))
    print('WORKER',type(worker).__name__,type(env).__name__,type(fe).__name__,type(model).__name__,flush=True)
    check_env(env,warn=True,skip_render_check=True)
    require(env._btc_total >= 10, 'checker did not complete native transitions')
    for frame,*_ in env.system_one.folds.values():
        close=env._bars.close.reindex(frame.index-pd.Timedelta(minutes=5))
        require(np.isclose(close,frame['bar_5m.close'],rtol=1e-5).all(),'S1 timestamps')
    obs,_=env.reset(seed=1729)
    print('NATIVE_CHECK_ENV',list(obs),env.dbe.get_hmm_diagnostics(),flush=True)
    qualify(worker,env,obs,folder,args)


def portfolio_test(env):
    from adan_trading_bot.portfolio.portfolio_manager import PortfolioManager
    import copy
    pm=PortfolioManager(config=copy.deepcopy(env.portfolio.config),worker_id=0,max_positions=1)
    pm.reset()
    base = pd.Timestamp('2020-02-01')
    pm.btc_open_price = 10000.
    limits = []
    for nav,want in [(20.50,90),(29.99,90),(30,65),(99.99,65),(100,48),(299.99,48),
                     (300,28),(999.99,28),(1000,20),(1001,20)]:
        pm.cash = nav
        pm._update_equity({})
        got = pm.get_current_tier()['max_position_size_pct']
        require(got==want,'tier transition at '+str(nav))
        limits.append([nav,got])
    pm.reset()
    prices = {SYMBOL:10000.}
    def enter(ts):
        return pm.open_position(SYMBOL,10000.,.0012,.04,.08,timestamp=ts,
                                current_prices=prices,current_step=0,timeframe='5m')
    for j in range(3):
        ts = base+pd.Timedelta(minutes=j*10)
        require(enter(ts) and pm.available_credits(ts)==2-j,'reserve credit')
        pm.close_position(SYMBOL,10000.,timestamp=ts+pd.Timedelta(minutes=5),current_prices=prices,reason='AUDIT')
        require(abs(pm.cash-(20.5-(j+1)*.048))<1e-9, 'double charge or missing fee')
    t = base+pd.Timedelta(hours=48,minutes=5)
    require(not enter(t-pd.Timedelta(seconds=1)) and pm.available_credits(t)==1
            and pm.available_credits(t+pd.Timedelta(minutes=10))==2
            and pm.available_credits(t+pd.Timedelta(minutes=20))==3,'rolling release')
    pm.reset()
    require(enter(base),'duration entry')
    for step in range(1,577):
        pm.register_market_timestamp(base+pd.Timedelta(minutes=5*step))
        pm.update_market_price(prices,step,prices,prices)
        require(pm.positions[SYMBOL].is_open == (step<576),'duration '+str(step))
    return dict(tiers=limits,exit=pm.btc_exits[-1],fees=pm.btc_fees)

def influence(model,obs):
    policy = model.policy
    policy.set_training_mode(False)
    x,_ = policy.obs_to_tensor(obs)
    def mu(inputs):
        if hasattr(policy,'masked'):
            # Pre-mask actor logits. The legal distribution is independently tested below.
            return policy.logits(inputs)
        return policy.get_distribution(inputs).distribution.mean
    base = mu(x)
    effects = {}
    with torch.no_grad():
        for key, v in x.items():
            altered = dict(x)
            altered[key] = torch.zeros_like(v)
            effects[key] = float((mu(altered)-base).norm())
        for key,start,end in [('ohlcv',0,5),('indicators',5,21),('hmm',3,6),('oracle',14,17),
                              ('credits',25,29),('arena',31,32)]:
            k = '5m' if key in ('ohlcv','indicators') else ('portfolio_state' if key in ('credits','arena') else 'context_vector')
            copy = x[k].clone()
            copy[...,start:end] += .25
            effects[key] = float((mu(dict(x,**{k:copy}))-base).norm())
        if 'chart_features' in x:
            from ..features.btc_charts import BASE, VOL, names
            v=x['chart_features']
            mode='D' if 'chart_plan' in x else ('C' if v.shape[-1]==len(names('C')) else 'B')
            width=(len(names(mode))-(5 if mode=='B' else 10))//4
            if mode=='D':
                from ..features.btc_geometry import FIG
                other=v.clone()
                for j in range(4):
                    other[:,(j+1)*width-len(FIG):(j+1)*width]+=.25
                effects['named_figures']=float((mu(dict(x,chart_features=other))-base).norm())
            for j,tf in enumerate(WINDOWS):
                other=v.clone()
                other[:,j*width:(j+1)*width]+=0.25
                effects['chart_'+tf]=float((mu(dict(x,chart_features=other))-base).norm())
            for key,cols in [('fib',['fib382','fib500','fib618']),('sr',BASE[:3]),
                             ('cross',[]),('swings',['HH','HL','LH','LL','BOS','CHoCH'])]:
                other=v.clone()
                if cols:
                    for t in range(4):
                        other[:,[t*width+BASE.index(col) for col in cols]]+=.25
                else:
                    other[:,width*4:]+=.25
                effects['chart_'+key]=float((mu(dict(x,chart_features=other))-base).norm())
        effects['order_5m'] = float((mu(dict(x,**{'5m':x['5m'].flip(1)}))-base).norm())
    require(all(np.isfinite(x) and x>1e-10 for x in effects.values()),'influence '+str(effects))
    policy.optimizer.zero_grad(set_to_none=True)
    base.sum().backward()
    groups = ['temporal_cnn','temporal_lstm','cnn_layers.1h','cnn_layers.4h','cnn_layers.1d',
              'cross_attention','film_layer','s1_proj','portfolio_proj','context_proj','fusion']
    if 'chart_features' in x:
        groups.append('chart_proj')
    gradients = {}
    for group in groups:
        gradients[group] = sum(float(p.grad.norm()) for name,p in policy.features_extractor.named_parameters()
                               if name.startswith(group+'.') and p.grad is not None)
    require(all(np.isfinite(g) and g>0. for g in gradients.values()),'actor gradients '+str(gradients))
    policy.optimizer.zero_grad(set_to_none=True)
    return dict(effects=effects, gradients=gradients)

def qualify(worker,env,obs,folder,args):
    report = dict(observation_schema=worker.model.btc_observation_schema,worker=type(worker).__name__,model=type(worker.model).__name__,
                  env=type(env).__name__,features=list(obs),shapes={k:v.shape for k,v in obs.items()},
                  hmm=env.dbe.get_hmm_diagnostics(),oof_calls=env.system_one.calls,
                  trainable=sum(p.numel() for p in worker.model.policy.parameters() if p.requires_grad))
    if hasattr(env,'chart_store'):
        report['chart_columns']=env.chart_store.columns
        report['chart_manifest']=env.chart_store.digest
        report['chart_closes']=env._chart_times
        report['actual_chart_features']=obs['chart_features'].tolist()
    report.update(influence(worker.model,obs))
    output(folder,'perception.json',report)
    output(folder,'portfolio.json',portfolio_test(env))
    gate=env._btc_gate
    before=env._btc_total
    samples = []
    for j in range(700):
        if env.config.get('btc_market') or len(samples) < 128:
            samples.append({key:v.copy() for key,v in obs.items()})
        a = np.zeros(5,np.float32)
        if j>4 and not env.portfolio.btc_active:
            a[0]=1.
        if env.portfolio.btc_active and env.current_step-env._btc_entry>12:
            a[0]=-1.
        if env.config.get('btc_market'):
            a[3:5]=obs['chart_plan'][:2]
        obs,r,done,truncated,info=env.step(a)
        require('error' not in info and 'btc' in info and env._btc_total==before+j+1,
                'native step '+str(j)+' '+str(info.get('error','unreconciled')))
        require(not (done or truncated),'early episode '+str(j))
        if j<5:
            require(abs(r)<1e-10 and env.portfolio.equity==20.50,'WAIT penalty')
        if j>=100 and env.arena.n_active and env._btc_gate>gate and env.system_one.calls>report['oof_calls']:
            break
    print('EXECUTION',j,env._btc_gate-gate,env.system_one.calls,env.arena.snapshot(),env.rejection_reasons,flush=True)
    require(env.arena.n_active and env._btc_gate>gate and env.system_one.calls>report['oof_calls'],
            'native entry, fee gate, live S1 and Future Arena required')
    from .btc_decisions import qualify_noise
    evidence=dict(fees=env.portfolio.btc_fees,ledger=list(env.portfolio.btc_exits),
                  arena=env.arena.snapshot(),S1=env.system_one.calls,
                  gate_calls=env._btc_gate-gate,hmm=env.dbe.get_hmm_diagnostics())
    test_steps=j+1
    if args.btc_charts=='D':
        from .btc_masked import trial
        noise=trial(worker.model,samples)
        # Test the actual wrapper and legal handoff without an optimizer step.
        wrapper=worker.vec_env.venv.envs[0]
        from .btc_masked import masks
        obs,_=wrapper.reset(seed=1729)
        choices=[]
        for j in range(1000 if env.config.get('btc_market') else 120):
            legal=masks({k:torch.as_tensor(obs[k])[None] for k in
                         ('portfolio_state','chart_plan','context_vector')})[0]
            if legal[1]:
                act=1 if 1 not in choices else 4
            elif legal[3] and 2 in choices:
                act=3
            else:
                act=2 if legal[2] else 0
            obs,_,done,trunc,info=wrapper.step(act)
            require(not (done or trunc) and info['btc']['choice']==act and
                    info['btc']['legal']==legal.tolist(), 'D native mask check')
            choices.append(act)
            if env.config.get('btc_market') and j>=119 and set(choices)==set(range(5)) and not env.portfolio.btc_active:
                break
        require(set(choices)==set(range(5)), 'incomplete native action coverage '+str(set(choices)))
        noise['native_choices']=[choices.count(i) for i in range(5)]
        if hasattr(worker.model.policy,'response'):
            from .btc_market import MarketPolicy
            require(isinstance(worker.model.policy,MarketPolicy),'unexpected D3 policy')
            pol=worker.model.policy
            batch=pol.obs_to_tensor({k:np.stack([r[k] for r in samples]) for k in samples[0]})[0]
            with torch.no_grad():
                pi=pol.get_distribution(batch)
                y=pi.distribution.probs
                mode=pi.get_actions(deterministic=True)
                require(torch.equal(mode,pol._predict(batch,deterministic=True)),'D3 predict')
                legal=masks(batch)
                buy=(y[:,1]+y[:,4])[legal[:,1]]
                sell=y[legal[:,3],3]
                require(len(buy) and len(sell) and (buy>0).all() and (buy<1).all()
                        and (sell>0).all() and (sell<1).all(),'D3 action coverage')
                noise['market_probe']={k:[len(v),v.min().item(),v.max().item()]
                                       for k,v in [('entry',buy),('exit',sell)]}
        elif hasattr(worker.model.policy, 'timing'):
            # No update. Inspect actual permitted decisions on TRAIN at each cadence.
            pol=worker.model.policy
            obs,_=wrapper.reset(seed=1729)
            flat=[]
            for j in range(576):
                if masks({k:torch.as_tensor(obs[k])[None] for k in
                          ('portfolio_state','chart_plan','context_vector')})[0,1]:
                    flat.append({k:v.copy() for k,v in obs.items()})
                obs,reward,done,trunc,_=wrapper.step(0)
                require(not (done or trunc) and abs(reward)<1e-10,'D2 flat control')
                if j>=144 and sum(a['chart_plan'][7] for a in flat)>=3:break
            require(len(flat)>5,'no real D2 candidates')
            x=pol.obs_to_tensor({k:np.stack([a[k] for a in flat]) for k in flat[0]})[0]
            with torch.no_grad():
                dist=pol.get_distribution(x)
                p=dist.distribution.probs
                buy=p[:,1]+p[:,4]
                mode=dist.get_actions(deterministic=True)
                again=pol._predict(x,deterministic=True)
                require(torch.equal(again.flatten(),mode.flatten()),'prediction path mismatch')
                require((buy>0).all() and (buy<1).all() and torch.isfinite(p).all(),
                        'impossible or forced entry')
                slots=x['chart_plan'][:,6:].sum(1).long()
                profile={}
                for key,slot in enumerate(('5m','1h','4h')):
                    v=buy[slots==key]
                    if len(v):
                        profile[slot]=dict(n=len(v),minimum=v.min().item(),mean=v.mean().item(),
                                           maximum=v.max().item(),decisions=int((v>.5).sum()))
                require('4h' in profile and profile['4h']['mean']>.05 and
                    profile['4h']['mean']<.95 and '5m' in profile, 'D2 timing saturation')
                noise['eligible_probe']=profile
            obs,_=wrapper.reset(seed=1729)
    else:
        noise = qualify_noise(worker.model, samples, calibrate=args.btc_calibrate_sde)
    if env.config.get('btc_rolling'):
        # Exercise two actual resets, with no optimizer or trading side effects.
        env._btc_calendar=True
        starts=[]
        try:
            env._btc_history.clear()
            for index in range(2):
                obs,_=wrapper.reset(seed=1729)
                time=env._bars.index[env._btc_i]
                starts.append(time.isoformat())
                require(time.year==2020+index and time.month==1,'TRAIN rotation')
                # An abbreviated flat month only in this qualification probe.
                env._btc_boundary=env._btc_i+2
                for tick in range(2):
                    obs,reward,done,trunc,info=wrapper.step(0)
                    require(done==(tick==1) and not trunc and abs(reward)<1e-10 and
                            info['btc']['before']['credits']==3,'flat reset contract')
            noise['calendar_probe']=starts
        finally:
            env._btc_calendar=False
            env._btc_history.clear()
            wrapper.reset(seed=1729)
    output(folder,'qualification.json',dict(steps=test_steps,noise=noise,**evidence))
    if not args.qualify_only:
        train_verified(worker,env,folder,args.steps)


def train_verified(worker, env, folder, budget):
    """One cumulative budget. No PBT population, random restarts or policy replacements."""
    from stable_baselines3.common.callbacks import BaseCallback
    from adan_trading_bot.agent.feature_extractors import WorldModelPPO
    import time, inspect
    from .btc_decisions import policy_step, critic_window
    from collections import Counter
    diagnostics = []
    class Guard(BaseCallback):
        def _on_rollout_end(self):
            buf = self.model.rollout_buffer
            rows = env._btc_audit[-buf.buffer_size:]
            diag = critic_window(buf, rows)
            if cycle:
                from .btc_cycle import prepare_update
                diag['cycle'] = prepare_update(self.model, rows)
            if discrete:
                buf.market_targets=np.array([r['market_target'] for r in rows],np.float32)
                advantages=np.asarray(buf.advantages).reshape(-1)
                for r,adv in zip(rows,advantages):
                    r['gae_advantage']=r['full_gae'] if cycle else float(adv)
                if hierarchical:
                    from .btc_hierarchical import actor_advantages
                    for r,a in zip(rows,actor_advantages(buf)):
                        r['actor_advantage']=float(a)
                diag['direction_clipped']=0
                diag['advantages']={k:float(np.mean([r['gae_advantage'] for r in rows if r['outcome']==k]))
                                    for k in set(r['outcome'] for r in rows)}
                with torch.no_grad():
                    policy=self.model.policy
                    x={k:torch.as_tensor(v[:,0],device=self.model.device) for k,v in buf.observations.items()}
                    if market:
                        # Same states before and after mechanical constraints.
                        captured=[]
                        def hook(_module,_inputs,outputs):
                            captured.append(outputs[1].detach().squeeze(1))
                        handle=policy.pi_features_extractor.cross_attention.attn.register_forward_hook(hook)
                        try:
                            logits=policy.logits(x)
                        finally:
                            handle.remove()
                        att=captured[0]
                        buy=torch.sigmoid(torch.logsumexp(logits[:,[1,4]],1)-logits[:,0])
                        ex=torch.sigmoid(logits[:,3]-logits[:,2])
                        require(torch.isfinite(att).all() and att.shape==(len(rows),3),'attention')
                        diag['attention']=att.mean(0).tolist()
                        diag['attention_std']=att.std(0).tolist()
                        for r,a,b,e in zip(rows,att.tolist(),buy.tolist(),ex.tolist()):
                            r.update(attention=a,unmasked_buy=b,unmasked_exit=e)
                    probs=policy.get_distribution(x).distribution.probs
                    legal=torch.as_tensor([r['legal'] for r in rows],device=probs.device)
                    require(torch.isfinite(probs).all() and (probs[~legal]==0).all(),'nonzero illegal probability')
                    pick=torch.as_tensor([r['choice'] for r in rows],device=probs.device)
                    logp=probs.gather(1,pick[:,None]).flatten().log().cpu().numpy()
                    require(np.allclose(logp,[r['log_prob'] for r in rows],atol=2e-5),'policy log probability drift')
                    mode=policy.get_distribution(x).get_actions(deterministic=True).flatten()
                    if hierarchical:
                        from .btc_hierarchical import direction_mode
                        require(torch.equal(mode,direction_mode(probs)) and
                            legal.gather(1,mode[:,None]).all().item(),'direction mode')
                    for row,dist,choice in zip(rows,probs.cpu().tolist(),mode.tolist()):
                        row['probabilities']=dist
                        row['deterministic_choice']=int(choice)
                        if hierarchical:
                            row['joint_argmax']=int(np.argmax(dist))
            else:
                diag['direction_clipped'] = sum(abs(r['policy_raw'][0])>1. for r in rows)
            diag['events'] = dict(Counter(r['outcome'] for r in rows))
            # Distinguish actual execution from requests and automatic exits.
            for event, count in diag['events'].items():
                vals = [r['reward'] for r in rows if r['outcome']==event]
                self.logger.record('btc/count_'+event, count)
                self.logger.record('btc/reward_'+event, float(np.mean(vals)))
            self.logger.record('btc/direction_clipped_fraction', diag['direction_clipped']/len(rows))
            if rolling is not None:
                diag['rolling'] = rolling.observe(rows, diag)
            diagnostics.append(diag)
        def _on_step(self):
            info, = self.locals['infos']
            require('btc' in info and 'error' not in info, 'unreconciled step '+str(info.get('error')))
            require(self.num_timesteps <= budget and env._btc_total == self.num_timesteps,'step budget')
            require(not self.locals['dones'][0] or len(env._btc_history)>self.episodes,'unexpected reset')
            self.episodes=len(env._btc_history)
            # DummyVecEnv returns a deep copy of info. Annotate the source ledger.
            row = env._btc_audit[-1]
            require(row == info['btc'], 'worker vs portfolio ledger')
            if hasattr(env,'chart_store'):
                import hashlib
                observed=self.model._last_obs['chart_features'][0]
                require(row['before']['chart_hash']==hashlib.sha256(observed.tobytes()).hexdigest(),
                        'chart mismatch after VecNormalize')
            if discrete:
                require(int(self.locals['actions'].reshape(-1)[0])==row['choice'] and
                    row['legal'][row['choice']],'mask handoff')
                row['value']=float(self.locals['values'].detach().cpu().item())
                row['log_prob']=float(self.locals['log_probs'].detach().cpu().item())
                require(np.isfinite([row['value'],row['log_prob']]).all(),'D nonfinite')
            else:
                policy_step(row, self.locals)
            if rolling is not None:
                row['month_id']=len(env._btc_history)-int(self.locals['dones'][0])
                reason=rolling.mark(row)
                if reason:
                    from .btc_rolling import risk_record
                    risk_record(folder,self.model,env._btc_audit,reason)
            if self.num_timesteps % 250 == 0:
                print('STEP',self.num_timesteps,{k:row[k] for k in
                      ('equity','fees','credits','trades','outcome','timestamp','drawdown')},flush=True)
            return self.num_timesteps<=budget
    model=worker.model
    guard=Guard()
    guard.episodes=0
    worker._callbacks.insert(0,guard)
    env._btc_total=env._btc_gate=0
    env._btc_history.clear()
    env._btc_audit.clear()
    env.system_one.calls=0
    start=time.monotonic()
    sources = {str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'scripts/train_parallel_agents.py',
            ROOT/'config/config.yaml',ROOT/'config/feature_registry.json',
            *[ROOT/'src/adan_trading_bot'/q for q in ['training/btc_inputs.py','training/btc_checks.py',
             'training/btc_decisions.py','evaluation/critic_diagnostics.py',
             'features/feature_availability_contract.py','features/relation_graph.py',
             'agent/feature_extractors.py','environment/multi_asset_chunked_env.py',
             'environment/dynamic_behavior_engine.py','data_processing/state_builder.py',
             'portfolio/portfolio_manager.py','models/grouped_perception.py','models/plan_judgment_core.py',
             'future_arena/reward_bridge.py','future_arena/reward_service.py']]]}
    if hasattr(env,'chart_store'):
        for path in ['strategies/structural_chart_signals.py','strategies/schema_annotation.json',
                     'src/adan_trading_bot/features/btc_charts.py','src/adan_trading_bot/features/btc_structure.py',
                     'reports/chart-dataset-v3/manifest.json']:
            sources[path]=digest(ROOT/path)
    discrete=hasattr(model.policy,'masked')
    if discrete:
        for path in ['src/adan_trading_bot/training/btc_masked.py','src/adan_trading_bot/training/btc_perception.py',
                     'src/adan_trading_bot/features/btc_geometry.py','reports/chart-dataset-D/manifest.json',
                     'reports/perception-D/report.json','reports/perception-D/perception.pt']:
            sources[path]=digest(ROOT/path)
    market=hasattr(model.policy,'response')
    cycle=env.config.get('btc_cycle',False)
    if cycle:
        path='src/adan_trading_bot/training/btc_cycle.py'
        sources[path]=digest(ROOT/path)
    hierarchical=hasattr(model.policy,'timing') or market
    if market:
        for path in ['src/adan_trading_bot/training/btc_market.py','src/adan_trading_bot/training/btc_barrier.py',
                     'reports/plan-D3/plan.json']:
            sources[path]=digest(ROOT/path)
    if hierarchical:
        path='src/adan_trading_bot/training/btc_hierarchical.py'
        sources[path]=digest(ROOT/path)
    rolling=None
    if env.config.get('btc_rolling'):
        from .btc_rolling import Rolling
        rolling=Rolling()
        env._btc_calendar=True
        path='src/adan_trading_bot/training/btc_rolling.py'
        sources[path]=digest(ROOT/path)
    output(folder,'sources.json',sources)
    worker.save_checkpoint(str(folder/'step_000000'))
    groups=['temporal_cnn','temporal_lstm','cnn_layers.1h','cnn_layers.4h','cnn_layers.1d',
            'cross_attention','film_layer','s1_proj','portfolio_proj','context_proj','fusion','forward_predictor']
    if hasattr(env,'chart_store'):
        groups.append('chart_proj')
    if discrete:
        groups.append('plan_proj')
    def weights():
        result={}
        for group in groups:
            result[group]=torch.cat([v.detach().cpu().flatten() for n,v in model.policy.features_extractor.named_parameters() if n.startswith(group+'.')])
        if market:
            result['market_response']=model.policy.response.detach().cpu().flatten().clone()
        if discrete:
            result['critic_encoder']=torch.cat([v.detach().cpu().flatten() for v in
                model.policy.vf_features_extractor.parameters() if v.requires_grad])
        for group in ('action_net','value_net'):
            result[group]=torch.cat([v.detach().cpu().flatten() for v in getattr(model.policy,group).parameters()])
        return result
    baseline = weights()
    require(model.num_timesteps==0 and not model.policy.optimizer.state,'fresh policy')
    worker._qualified = True
    first=model.n_steps
    worker.interval_timesteps = first
    last_checkpoint=0
    while model.num_timesteps < budget:
        worker.step()
        n = model.num_timesteps
        aux = model._aux_loss_history
        require(n==env._btc_total and len(aux)==n//first and np.isfinite(aux[-1]),'auxiliary update')
        if rolling is not None:
            require(rolling.count==n and rolling.last['end']==n, 'missing rolling check')
        if n!=first and n%5000 and not (rolling and rolling.last['stop']):
            continue
        after = weights()
        delta = {g:float((after[g]-v).norm()) for g,v in baseline.items()}
        require(all(d>0 and np.isfinite(d) for d in delta.values()),'weight deltas '+str(delta))
        baseline=after
        require(all(torch.isfinite(v).all() for v in model.policy.state_dict().values()),'nonfinite parameters')
        require(all(digest(ROOT/p)==v for p,v in sources.items()),'source drift')
        cp=folder/f'step_{n:06d}'
        if not (cp/'model.zip').exists():
            worker.save_checkpoint(str(cp))
        reloaded=WorldModelPPO.load(str(cp/'model.zip'),device='cpu')
        require(reloaded.num_timesteps==n and reloaded.btc_observation_schema==model.btc_observation_schema and
            all(torch.equal(t.cpu(),reloaded.policy.state_dict()[k]) for k,t in model.policy.state_dict().items()),
            'checkpoint mismatch')
        del reloaded
        rows=env._btc_audit
        require(len(rows)==n-last_checkpoint, 'ledger count')
        last_checkpoint=n
        with (cp/'ledger.jsonl').open('x') as f:
            for row in rows:
                f.write(json.dumps(row,default=str,allow_nan=False)+'\n')
        require(len(diagnostics)*model.n_steps == len(rows), 'missing critic rollout')
        trades=sum(r['closed'] for r in rows)
        recent=env._btc_history[-3:]
        collapse=(len(recent)==3 and all(r['dead'] for r in recent))
        inactive = n>=25000 and (len(set(r['requested'] for r in rows))==1 or
                                 (trades==0 and not any(r['held'] for r in rows)))
        safety=[]
        if discrete:
            from .btc_perception import OUT
            fixed=torch.load(OUT/'perception.pt',weights_only=True,map_location='cpu')['encoder']
            require(all(torch.equal(t.cpu(),fixed[k]) for fe in (model.policy.pi_features_extractor,
                model.policy.vf_features_extractor) for k,t in fe.chart_proj.encoder.state_dict().items()),'perception drift')
            if rolling is not None:
                safety.extend(rolling.last['stop'])
                inactive=False
            if n>=10000 and len(recent)>=1 and recent[-1]['dead']:
                safety.append('capital stop')
            if rolling is None and n>=25000 and all(c['status']=='FAIL' for c in diagnostics) and rows[-1]['drawdown']>.10:
                safety.append('critic failure and drawdown')
            candidates=[r for r in rows if r['legal'][1]]
            if rolling is None and n>=25000 and len(candidates)>=100 and not any(r['deterministic_choice'] in (1,4) for r in candidates):
                safety.append('no deterministic entry on eligible states')
            if market and rolling is None and n>=25000 and sum(r['legal'][3] for r in rows)>=500 and not any(
                    r['deterministic_choice']==3 for r in rows):
                safety.append('no deterministic exit on eligible states')
            if n>=10000 and rows[-1]['drawdown']>.20:
                safety.append('20 pct risk stop')
        summary=dict(observation_schema=model.btc_observation_schema,steps=n,seconds=time.monotonic()-start,episodes=len(env._btc_history),
                     updates=model._n_updates,auxiliary=len(aux),aux_loss=aux[-1],deltas=delta,
                     optimizer_steps=max(int(v['step']) for v in model.policy.optimizer.state.values()),
                     ledger_sha256=digest(cp/'ledger.jsonl'), critic=list(diagnostics),
                     outcomes=dict(Counter(r['outcome'] for r in rows)),
                     clipped_direction=0 if discrete else sum(abs(r['policy_raw'][0])>1. for r in rows),
                     last=rows[-1],trades=trades,S1=env.system_one.calls,fee_gate=env._btc_gate,
                     exposure=float(np.mean([r['held'] for r in rows])),recent=recent,
                     stop=bool(collapse or inactive or safety),checkpoint=digest(cp/'model.zip'))
        if discrete:
            summary.update(safety=safety,choices=dict(Counter(r['choice'] for r in rows)),
                 deterministic=dict(Counter(r['deterministic_choice'] for r in rows)),
                 blocked_mass=max(sum(p for p,m in zip(r['probabilities'],r['legal']) if not m) for r in rows))
        if hierarchical:
            from .btc_hierarchical import window_stats
            if market:
                from .btc_market import report
                summary['opportunities']=report(rows,model)
                if cycle:
                    summary['opportunities']['response']=model.policy.coefficients().detach().cpu().tolist()
                    summary['cycle']=dict(ppo_steps=int(model.policy.optimizer.state[model.policy.action_net.weight]['step']),
                        aux_steps=int(model.policy.optimizer.state[model.policy.pi_features_extractor.forward_predictor[0].weight]['step']),
                        flat_lambda=diagnostics[-1]['cycle']['flat_lambda'],
                        closures=sum(c['cycle']['closures'] for c in diagnostics),
                        peak=float(rows[-1].get('episode_peak',env._btc_peak)),
                        current_dd=1-rows[-1]['equity']/rows[-1].get('episode_peak',env._btc_peak))
                    require(summary['cycle']['closures']==trades and summary['cycle']['aux_steps']==len(aux),
                            'cycle counter mismatch')
            else:
                summary['opportunities']=window_stats(rows)
                summary['timing_logodds']=model.policy.timing.detach().cpu().tolist()
            summary['gamma']=model.gamma
            summary['gae_lambda']=model.gae_lambda
            summary['rollout_steps']=first
            require(0 <= summary['opportunities']['commissions'] and summary['blocked_mass']==0,
                    'invalid D2 receipts')
        if rolling:
            summary['rolling']=rolling.last
            summary['calendar']=dict(episodes=len(env._btc_history),fees=rolling.fees,
                closed=rolling.trades,linked_equity=rolling.chain,linked_max_dd=rolling.max_dd)
        output(cp,'gate.json',summary)
        require(not summary['stop'],'policy collapse '+str(safety))
        diagnostics.clear()
        rows.clear()
        if n%5000==0 and rolling is None:
            worker.interval_timesteps=5000
    require(model.num_timesteps==budget,'incomplete budget')
