"""Normalized state/plan/outcome dataset, NEVER an all-registry flat tensor.

TRAIN/VAL only. Hypothetical filled-next-open labels; maker fill probabilities,
exchange lot/tick filters and portfolio walk-forward performance remain gates.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.features.feature_registry import get_feature_registry, registry_path
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract, FeatureAvailabilityError
from adan_trading_bot.policy.geometry_engine import generate_candidate_grid, PlanCandidate, TP_GRID_R
from adan_trading_bot.policy.risk_engine import load_micro_capital_regime, size_micro_position
from adan_trading_bot.offline.labeler_mfe_mae import compute_plan_outcomes, PARQUET
from adan_trading_bot.policy.market_contract import load_market_contract
from adan_trading_bot.offline.h864_plan_contract import (
    H864_FEES_R_MAX,
    H864_SL_MAX,
    H864_SL_MIN,
    h864_geometry,
    read_authorized_parquet,
    source_split_sha256,
)

VERSION = 'plan-conditioned-spot-long-v2'
H864_VERSION = 'plan-conditioned-spot-long-h864-asym-v1'
RANGES = {'train': ('2017-01-01','2022-01-01'), 'val': ('2022-01-01','2024-01-01')}
BUILD_CHUNK = 200          # decisions materialised per outcome batch (memory bound)


def build(frame, *, split='train', max_states=5000, stride=12, horizons=(48,144,288), regime=None, market=None, count_only=False, asset="BTCUSDT", decision_timeframe="5m", extended_sl_grid=False, tp_grid=(3.5,), tp_pct_grid=None, h864_asym=False):
    if asset not in ('BTCUSDT','DOGEUSDT') or decision_timeframe not in ('5m','1h','4h'):
        raise ValueError('Unsupported diagnostic asset/decision clock')
    if split not in RANGES: raise ValueError('TEST dataset construction/evaluation is not authorized')
    if max_states <= 0 or stride <= 0 or not horizons or any(not isinstance(h,int) or h <= 0 for h in horizons):
        raise ValueError('Positive sample/stride/integer horizons required')
    if h864_asym and (tuple(horizons) != (864,) or tp_pct_grid is not None):
        raise ValueError('h864_asym requires horizon 864 and fixed R-multiple TP')
    if tp_pct_grid is not None:
        # PRICE_PCT research envelope (scan_tppct_v1): TP fixed in price, R derived
        # from SL. Mutually exclusive with the frozen R-multiple grid (tp_grid
        # must stay at its default singleton so the two modes never blend).
        from adan_trading_bot.policy.geometry_engine import TP_PCT_GRID
        if any(pct not in TP_PCT_GRID for pct in tp_pct_grid) or len(set(tp_pct_grid)) != len(tp_pct_grid) or not tp_pct_grid:
            raise ValueError(f'TP pct grid must be a unique subset of frozen {TP_PCT_GRID}')
    if not tp_grid or any(tp not in TP_GRID_R for tp in tp_grid):
        raise ValueError(f'TP grid must be a subset of frozen {TP_GRID_R}')
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Source clock must be unique and ordered')
    lo, hi = RANGES[split]
    frame = frame[(frame.index >= lo) & (frame.index < hi)]
    if frame.empty: raise ValueError('No rows in authorized partition')
    regime = load_micro_capital_regime() if regime is None else regime
    market = load_market_contract() if market is None else market
    fees_rt = market.cost_rt
    registry = get_feature_registry(); contract = FeatureAvailabilityContract(registry)
    names = contract.eligible_names()
    if not names: raise ValueError('No verified named features')
    clock = frame.index.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    cuts = np.r_[0,np.flatnonzero(np.diff(clock)!=300_000_000_000)+1,len(frame)]
    warmup, horizon_max = max(NestedStateBuilder.MIN_BARS, max(horizons)), max(horizons)
    segments = [frame.iloc[start:end] for start,end in zip(cuts[:-1],cuts[1:])]
    candidates = [(segment_id,i) for segment_id,segment in enumerate(segments)
                  for i in range(warmup,len(segment)-horizon_max-1,stride)
                  if decision_timeframe=='5m' or (segment.index[i].minute==55 and
                    (decision_timeframe=='1h' or segment.index[i].hour%4==3))]
    if not candidates: raise ValueError('No complete causal state/horizon window')
    # Deterministically cover the whole partition, not only early liquid/illiquid bars.
    if len(candidates)>max_states:
        candidates = [candidates[j] for j in np.linspace(0,len(candidates)-1,max_states,dtype=int)]
    grouped = {}
    for segment_id,i in candidates: grouped.setdefault(segment_id,[]).append(i)
    state_rows, plan_chunks, counters = [], [], {'selected_decisions':len(candidates),'integrity_veto':0,
        'atr_unavailable_veto':0,'sl_interval_veto':0,'risk_veto':0}
    admitted_states = admitted_plans = 0
    for segment_id, indices in grouped.items():
        segment=segments[segment_id];b=NestedStateBuilder(segment)
        # Bounded chunks: outcomes are materialised as compact DataFrames instead
        # of one dict per plan row, keeping peak RSS independent of max_states.
        for offset in range(0, len(indices), BUILD_CHUNK):
            chunk = indices[offset:offset + BUILD_CHUNK]
            pending_plans, pending_indices, pending_metadata = [], [], []
            for i in chunk:
                # This is an explicitly synthetic flat micro-capital SCENARIO, not a
                # claimed historical account ledger or 745 unknowns replaced by zeros.
                portfolio=np.array([regime.initial_capital,0.,0.,0.,0.])
                snapshot=b.snapshot(i,portfolio=portfolio)
                if not snapshot.integrity_ok: counters['integrity_veto']+=1;continue
                try: values=contract.materialize(snapshot,names)
                except FeatureAvailabilityError: counters['atr_unavailable_veto']+=1;continue
                state_id=f'{split}:{asset}:{snapshot.timestamp.isoformat()}'
                admitted=[]
                for direction in market.entry_directions:
                    for horizon in horizons:
                        if h864_asym:
                            if not snapshot.atr_1h or not snapshot.atr_1h.available:
                                counters['atr_unavailable_veto']+=1
                                continue
                            sl_pct, tp_r, fixed_horizon = h864_geometry(snapshot.atr_1h.fraction)
                            if fees_rt / sl_pct > min(H864_FEES_R_MAX, market.fees_r_max):
                                counters['risk_veto']+=1
                                continue
                            candidates_for_plan = [PlanCandidate(
                                direction=direction,
                                sl_pct=sl_pct,
                                tp_r=tp_r,
                                horizon=fixed_horizon,
                                execution_mode='CONDITIONAL_FILLED_NEXT_OPEN',
                                atr_observation=snapshot.atr_1h,
                                sl_min_bound=H864_SL_MIN,
                                sl_max_bound=H864_SL_MAX,
                                tp_status='H864_FIXED_TP_2R',
                            )]
                        else:
                            candidates_for_plan = generate_candidate_grid(
                                snapshot,direction,
                                availability_contract=contract,
                                horizon=horizon,
                                market_contract=market,
                                extended_sl_grid=extended_sl_grid,
                                tp_grid=tp_grid,
                                tp_pct_grid=tp_pct_grid,
                            )
                        for candidate in candidates_for_plan:
                            sizing=size_micro_position(regime,regime.initial_capital,candidate.sl_pct, direction=candidate.direction, market_contract=market)
                            if not sizing.ok: counters['risk_veto']+=1;continue
                            context={'scenario':'SYNTHETIC_FLAT_INITIAL_MICRO_CAPITAL',
                                'cash_usd':regime.initial_capital,'equity_usd':regime.initial_capital,
                                'exposure_usd':0.,'positions_open':0,'trades_today':0,'cooldown_bars':0,
                                'notional_usd':sizing.size_usd,'nominal_risk_usd':sizing.risk_usd,
                                'risk_budget_usd':regime.initial_capital*regime.risk_per_trade,
                                'allocation_fraction':sizing.f_applied,'min_order_usd':regime.effective_min_notional,
                                'config_sha256':regime.config_sha256}
                            candidate=replace(candidate,portfolio_state=context,execution_mode='CONDITIONAL_FILLED_NEXT_OPEN')
                            if h864_asym:
                                if (candidate.tp_r != 2.0 or candidate.horizon != 864
                                        or not H864_SL_MIN <= candidate.sl_pct <= H864_SL_MAX
                                        or fees_rt / candidate.sl_pct > H864_FEES_R_MAX):
                                    raise AssertionError('Invalid fixed h864 plan geometry')
                            else:
                                assert candidate.admissible(market)
                            admitted.append((candidate,context))
                if not admitted: counters['sl_interval_veto']+=1;continue
                admitted_states += 1; admitted_plans += len(admitted)
                if count_only:
                    continue
                state_rows.append({'state_id':state_id,'decision_open_ts':snapshot.timestamp,
                    'decision_close_ts':snapshot.timestamp+pd.Timedelta(minutes=5),
                    'segment_id':segment_id,'atr_available_at':snapshot.atr_1h.available_at,**values})
                if h864_asym:
                    feature_available_at = snapshot.timestamp + pd.Timedelta(minutes=5)
                    decision_open_ts = segment.index[i + 1]
                    if feature_available_at > decision_open_ts:
                        raise ValueError('h864 feature becomes available after next-open decision')
                    state_rows[-1].update({
                        'decision_open_ts': decision_open_ts,
                        'decision_close_ts': feature_available_at,
                        'feature_available_at': feature_available_at,
                    })
                for plan,context in admitted:
                    pending_plans.append(plan);pending_indices.append(i)
                    meta = {'state_id':state_id,'segment_id':segment_id,
                        'sl_min_bound':plan.sl_min_bound,'sl_max_bound':plan.sl_max_bound,
                        'tp_status':plan.tp_status,'portfolio_context_json':json.dumps(context,sort_keys=True)}
                    if getattr(plan,'tp_pct',None) is not None:
                        meta['tp_pct'] = plan.tp_pct
                    pending_metadata.append(meta)
            if pending_plans:
                outcomes=compute_plan_outcomes(b,pending_indices,pending_plans,fees_rt=fees_rt,market_contract=market)
                rows=[]
                for number,(row,metadata) in enumerate(zip(outcomes,pending_metadata)):
                    row=dict(row);row.pop('portfolio_state')
                    row.update(metadata)
                    key='|'.join(str(row[x]) for x in ('state_id','direction','sl_pct','tp_r','horizon','execution_mode','portfolio_context_json'))
                    row['plan_id']=hashlib.sha256(key.encode()).hexdigest()
                    row['outcome_end_ts']=segment.index[pending_indices[number]+pending_plans[number].horizon]
                    row['label_available_ts']=row['outcome_end_ts']+pd.Timedelta(minutes=5)
                    row['fees_rt']=fees_rt
                    rows.append(row)
                if rows:
                    plan_chunks.append(pd.DataFrame(rows))
    if count_only:
        return None, None, {'version':H864_VERSION if h864_asym else VERSION, 'split':split, 'count_only':True,'asset':asset,'decision_timeframe':decision_timeframe,
            'state_rows':admitted_states,'plan_rows':admitted_plans,'counters':counters,
            'max_states':max_states,'stride_bars':stride,'horizons':list(horizons),'extended_sl_grid':bool(extended_sl_grid),'tp_grid':[2.0] if h864_asym else list(tp_grid),
            'h864_asym':bool(h864_asym),
            'continuous_segments':len(segments),'feature_names':names,
            'registry_sha256':hashlib.sha256(Path(registry_path()).read_bytes()).hexdigest(),
            'market_contract':asdict(market),'market_contract_sha256':market.sha256(),
            'action_space_contract_sha256':market.action_space_sha256(),
            'fees_rt_assumption':market.cost_rt,'seed':None,'test_touched':False,
            'training_authorized':False,'live_trading_authorized':False,
            'interpretation':'Exact admissible State×Plan cardinality using the SAME factory, feature and risk gates; no outcomes computed. Config fees are diagnostic unless account-verified.'}
    states,plans=pd.DataFrame(state_rows),(pd.concat(plan_chunks,ignore_index=True) if plan_chunks else pd.DataFrame())
    if states.empty or plans.empty: raise ValueError('No admitted states/candidates; never fabricate rows')
    if not states.state_id.is_unique or not plans.plan_id.is_unique: raise AssertionError('Duplicate state/plan IDs')
    if not set(plans.state_id).issubset(set(states.state_id)): raise AssertionError('Missing relational state')
    if not np.isfinite(states[names].to_numpy()).all(): raise AssertionError('NaN/unknown feature injected')
    if (plans.label_available_ts >= pd.Timestamp(hi)).any(): raise AssertionError('Outcome availability reaches/crosses next partition boundary')
    if not ((plans.sl_min_bound<=plans.sl_pct)&(plans.sl_pct<=plans.sl_max_bound)).all(): raise AssertionError('Candidate violates bounds')
    if not ((plans.Y_TP_FIRST+plans.Y_SL_FIRST+plans.TIMEOUT)==1).all(): raise AssertionError('Outcome event partition invalid')
    if not set(plans.direction).issubset(set(market.entry_directions)): raise AssertionError(f'Inadmissible direction for {market.market}')
    source = hashlib.sha256(inspect.getsource(compute_plan_outcomes).encode()).hexdigest()
    metadata={'version':H864_VERSION if h864_asym else VERSION,'split':split,'asset':asset,'decision_timeframe':decision_timeframe,'state_rows':len(states),'plan_rows':len(plans),
        'feature_names':names,'registry_sha256':hashlib.sha256(Path(registry_path()).read_bytes()).hexdigest(),
        'micro_capital_regime':asdict(regime),                'max_states':max_states,'stride_bars':stride,'horizons':list(horizons),'extended_sl_grid':bool(extended_sl_grid),'tp_grid':[2.0] if h864_asym else list(tp_grid),
        'h864_asym':bool(h864_asym),
        'geometry_contract':({'sl':f'clip({1.5}*ATR_1h, {H864_SL_MIN}, {H864_SL_MAX})',
                              'tp_r':2.0,'horizon_bars':864,'fees_r_max':H864_FEES_R_MAX,
                              'entry_alignment':'close[t]->open[t+1]'}
                             if h864_asym else None),
        'tp_mode':('price_pct' if tp_pct_grid is not None else 'r_multiple'),'tp_pct_grid':list(tp_pct_grid) if tp_pct_grid is not None else [],
        'counters':counters,'warmup_bars':warmup,'purged_tail_bars_per_segment':horizon_max+1,
        'continuous_segments':len(segments),'start':str(states.decision_open_ts.min()),'end':str(states.decision_open_ts.max()),
        'outcome_function_sha256':source,'fees_rt_assumption':fees_rt,'market_contract':{**__import__('dataclasses').asdict(market),'cost_rt':market.cost_rt,'min_sl_for_costs':market.min_sl_for_costs},'market_contract_sha256':market.sha256(),'action_space_contract_sha256':market.action_space_sha256(),
        'entry_assumption':'FILLED_AT_NEXT_OPEN_CONDITIONAL_ONLY_NOT_A_MAKER_FILL_MODEL',
        'portfolio_assumption':'EXOGENOUS_SYNTHETIC_FLAT_MICRO_SCENARIO_NOT_HISTORICAL_LEDGER',
        'tp_status':('H864_FIXED_TP_2R' if h864_asym else
                     'BASELINE_3_5R_ONLY_CONDITIONAL_TP_MAX_UNRESOLVED'
                     if tuple(tp_grid)==(3.5,) else
                     'FROZEN_TP_GRID_'+'_'.join(str(x) for x in tp_grid)),
        'training_authorized':False,'live_trading_authorized':False,'test_touched':False,
        'seed':None,'selection':'deterministic evenly spaced causal decisions across authorized split',
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__},
        'label_rates':{key:float(plans[key].mean()) for key in ('Y_TP_FIRST','Y_SL_FIRST','Y_WIN','TIMEOUT')},
        'interpretation':'Rows are alternative hypothetical plans, NOT executed trades. Horizons overlap; purge prevents split/gap leakage but does not make within-TRAIN rows independent. No tuning or OOS alpha inference.'}
    market.validate_dataset(plans, metadata)
    return states,plans,metadata


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split',choices=tuple(RANGES),default='train')
    ap.add_argument('--max-states',type=int,default=5000);ap.add_argument('--stride',type=int,default=12)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--diagnostic-unverified-fees',action='store_true',help='Research only; not allowed for production train_v1/val_v1')
    ap.add_argument('--count-only',action='store_true')
    ap.add_argument('--asset',choices=('BTCUSDT','DOGEUSDT'),default='BTCUSDT')
    ap.add_argument('--decision-timeframe',choices=('5m','1h','4h'),default='5m')
    ap.add_argument('--extended-sl-grid',action='store_true',help='Include 4%% and 5%% SL grid points and lift ATR ceiling for this variant only')
    ap.add_argument('--tp-grid',default='3.5',help='Comma-separated subset of frozen TP grid 1.5,2.5,3.5 (default 3.5 baseline only)')
    ap.add_argument('--tp-pct-grid',default=None,help='PRICE_PCT mode: comma-separated subset of frozen TP price grid 0.010,0.015,0.020,0.025,0.030 (R is derived from SL; mutually exclusive with --tp-grid)')
    ap.add_argument('--horizons',default=None,help='Comma-separated integer horizons in 5m bars (default 48,144,288; requested: 576)')
    ap.add_argument('--h864-asym',action='store_true',help='Fixed SL=clip(1.5*ATR_1h,1.7%%,2.5%%), TP=2R, horizon=864')
    args=ap.parse_args()
    tp_grid=tuple(float(x) for x in args.tp_grid.split(','))
    tp_pct_grid=None
    if args.tp_pct_grid:
        tp_pct_grid=tuple(float(x) for x in args.tp_pct_grid.split(','))
        from adan_trading_bot.policy.geometry_engine import TP_PCT_GRID
        if any(pct not in TP_PCT_GRID for pct in tp_pct_grid) or not tp_pct_grid:
            ap.error(f'--tp-pct-grid must be a subset of {TP_PCT_GRID}')
    if any(tp not in TP_GRID_R for tp in tp_grid) or not tp_grid:
        ap.error(f'--tp-grid must be a subset of {TP_GRID_R}')
    horizons=(864,) if args.h864_asym else (48,144,288)
    if args.horizons:
        horizons=tuple(int(x) for x in args.horizons.split(',') if x)
        if not horizons or any(h<=0 for h in horizons) or max(horizons)>1440:
            ap.error('--horizons must be positive integer bar counts (max 1440)')
    output=args.output.resolve()
    if not output.is_relative_to(Path('/home/ubuntu/webapp')) or not output.parent.is_dir():raise ValueError('Output parent must exist within workspace')
    if output.exists():raise ValueError('Refuse overwriting versioned dataset directory')
    market=load_market_contract()
    if not args.diagnostic_unverified_fees or output.name in ('train_v1','val_v1'):
        market.require_verified_fees()
    import os, shutil
    free_disk=shutil.disk_usage(output.parent).free
    memory_available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    if free_disk < 4*1024**3 or memory_available < 2*1024**3:
        raise ValueError('Insufficient resources: require 4 GiB disk and 2 GiB available RAM before generation')
    print(json.dumps({'build_pid':os.getpid(),'free_disk_bytes':free_disk,'memory_available_bytes':memory_available,'market':'SPOT','fee_verified':market.fee_verified}),flush=True)
    generation_commit=subprocess.check_output(['git','rev-parse','HEAD']).decode().strip()
    code_paths=['src/adan_trading_bot/offline/build_plan_dataset.py','src/adan_trading_bot/offline/h864_plan_contract.py','src/adan_trading_bot/offline/labeler_mfe_mae.py',
                'src/adan_trading_bot/policy/market_contract.py','src/adan_trading_bot/policy/geometry_engine.py',
                'src/adan_trading_bot/policy/risk_engine.py','src/adan_trading_bot/features/feature_availability_contract.py',
                'src/adan_trading_bot/data/nested_state_builder.py','src/adan_trading_bot/data/canonical_atr.py']
    code_hashes={str(path):hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in code_paths}
    source_path=PARQUET if args.asset=='BTCUSDT' else f'data/processed/{args.asset}_binance/{args.asset}_5m_featured.parquet'
    # Load all columns including indicators (16 features per timeframe)
    raw=read_authorized_parquet(source_path,args.split)
    states,plans,metadata=build(raw,split=args.split,max_states=args.max_states,stride=args.stride,horizons=horizons,market=market,count_only=args.count_only,asset=args.asset,decision_timeframe=args.decision_timeframe,extended_sl_grid=args.extended_sl_grid,tp_grid=tp_grid,tp_pct_grid=tp_pct_grid,h864_asym=args.h864_asym)
    metadata['preflight']={'pid':os.getpid(),'free_disk_bytes':free_disk,'memory_available_bytes':memory_available}
    metadata['git_dirty']=bool(subprocess.check_output(['git','diff','--name-only']).strip())
    metadata['git_commit']=generation_commit
    metadata['source_code_sha256']=code_hashes
    metadata['dataset_path']=source_path
    metadata['source_split_sha256']=source_split_sha256(raw)
    output.mkdir()
    if not args.count_only:
        states.to_parquet(output/'states.parquet',index=False)
        plans.to_parquet(output/'plans.parquet',index=False)
        metadata['states_sha256']=hashlib.sha256((output/'states.parquet').read_bytes()).hexdigest()
        metadata['plans_sha256']=hashlib.sha256((output/'plans.parquet').read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='feature_names'},indent=2))
