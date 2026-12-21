"""Validate saved model datasets, stable State×Plan IDs and temporal boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from adan_trading_bot.offline.train_plan_system_one import sha
from adan_trading_bot.offline.build_plan_dataset import RANGES
from adan_trading_bot.policy.market_contract import load_market_contract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract


def validate(directory):
    d=Path(directory);m=json.loads((d/'manifest.json').read_text())
    if m['split'] not in RANGES or m.get('test_touched'):raise ValueError('Only TRAIN/VAL authorized')
    for name in ('states','plans'):
        if sha(d/(name+'.parquet'))!=m[name+'_sha256']:raise ValueError('Table hash mismatch')
    s=pd.read_parquet(d/'states.parquet');p=pd.read_parquet(d/'plans.parquet')
    if len(s)!=m['state_rows'] or len(p)!=m['plan_rows']:raise ValueError('Manifest row count mismatch')
    load_market_contract().validate_dataset(p,m)
    availability=FeatureAvailabilityContract(get_feature_registry())
    for n in m['feature_names']:availability.require(n)
    if not np.isfinite(s[m['feature_names']].to_numpy(dtype=float)).all():raise ValueError('Unknown/nonfinite feature')
    if not s.state_id.is_unique or not p.plan_id.is_unique:raise ValueError('Duplicate stable IDs')
    if not set(p.state_id).issubset(set(s.state_id)):raise ValueError('Orphan plan')
    pair_fields=('state_id','direction','sl_pct','tp_r','horizon','execution_mode','portfolio_context_json')
    if p.duplicated(list(pair_fields)).any():raise ValueError('Duplicated State×Plan pairs')
    for row in p.to_dict('records'):
        key='|'.join(str(row[f]) for f in pair_fields)
        if hashlib.sha256(key.encode()).hexdigest()!=row['plan_id']:raise ValueError('Unstable State×Plan hash')
    lo,hi=map(pd.Timestamp,RANGES[m['split']])
    if not ((s.decision_open_ts>=lo)&(s.decision_close_ts<hi)).all():raise ValueError('State partition violation')
    if (p.label_available_ts>=hi).any() or (p.entry_timestamp<=p.decision_timestamp).any():raise ValueError('Outcome boundary violation')
    if not (p.label_available_ts==p.outcome_end_ts+pd.Timedelta(minutes=5)).all():raise ValueError('Label clock mismatch')
    if not (p.outcome_end_ts==p.decision_timestamp+pd.to_timedelta(p.horizon*5,unit='min')).all():raise ValueError('Gap crossed by outcome')
    return {'status':'PASS','directory':str(d),'split':m['split'],'distinct_pairs':len(p),'distinct_states':len(s),
        'label_rates':m['label_rates'],'horizons':m['horizons'],'counters':m['counters'],
        'plans_sha256':m['plans_sha256'],'states_sha256':m['states_sha256'],'fee_verified':m['market_contract']['fee_verified'],
        'pair_id_contract':'sha256(state_id|direction|sl_pct|tp_r|horizon|execution_mode|portfolio_context_json)'},set(p.state_id),set(p.plan_id)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--train',required=True);a.add_argument('--val',required=True);a.add_argument('--report',required=True)
    args=a.parse_args();tr,ts,tp=validate(args.train);va,vs,vp=validate(args.val)
    if ts&vs or tp&vp:raise ValueError('TRAIN/VAL overlap')
    result={'train':tr,'val':va,'state_overlap':0,'pair_overlap':0,'test_touched':False}
    Path(args.report).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
