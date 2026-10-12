"""Causal TRAIN/VAL admission export; no model, fill, ledger or equity invented."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import pandas as pd
from .decision_trace import TraceRecorder, iter_rows
from .trace_schema import digest
from adan_trading_bot.policy.decision_pipeline import decide
from adan_trading_bot.policy.market_contract import load_market_contract
from adan_trading_bot.policy.risk_engine import load_micro_capital_regime
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.offline.build_plan_dataset import RANGES
from adan_trading_bot.offline.labeler_mfe_mae import PARQUET

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def replay(run_id, split='train', max_decisions=1000, stride=7, root='data/observability/runs', debug=False, equivalence_count=1000):
    if split not in RANGES: raise ValueError('TEST remains sealed')
    if stride<1 or max_decisions<1:raise ValueError('Positive count/stride required')
    market=load_market_contract();regime=load_micro_capital_regime()
    contract=FeatureAvailabilityContract(get_feature_registry());names=contract.eligible_names()
    names_hash=digest(names); groups=Counter(n.split('.')[0] for n in names)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    raw=pd.read_parquet(PARQUET,columns=['open','high','low','close','volume'])
    lo,hi=RANGES[split];raw=raw[(raw.index>=lo)&(raw.index<hi)]
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:raise ValueError('Invalid raw clock')
    clock=raw.index.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    cuts=np.r_[0,np.flatnonzero(np.diff(clock)!=300_000_000_000)+1,len(raw)]
    segments=[raw.iloc[a:b] for a,b in zip(cuts[:-1],cuts[1:])]
    candidates=[(s,i) for s,seg in enumerate(segments) for i in range(288,len(seg)-289,stride)]
    full=len(candidates)<=max_decisions
    if not full:candidates=[candidates[j] for j in np.linspace(0,len(candidates)-1,max_decisions,dtype=int)]
    manifest={'run_mode':'offline_replay','source':'offline_dataset_admission_recomputed','split':split,
        'code_commit':commit,'git_dirty':bool(subprocess.check_output(['git','diff','--name-only']).strip()),
        'dataset_sha256':sha_file(PARQUET),'dataset_path':PARQUET,'registry_sha256':sha_file('config/feature_registry.json'),
        'config_sha256':market.config_sha256,'market_contract_sha256':market.sha256(),
        'action_space_contract_sha256':market.action_space_sha256(),'fee_verified':market.fee_verified,'fees_rt':market.cost_rt,
        'financial_mode':'unavailable_no_executions','execution_authorized':False,'seed':1729,'stride':stride,
        'feature_names':names,'admitted_names_sha256':names_hash,'group_counts':dict(groups),'selected_decisions':len(candidates),
        'full_inventory':full,'model_available':False,'test_touched':False,
        'pipeline_scope':'Actual admission path only; judgment and trading pipeline are incomplete, not inferred from labels',
        'reason_taxonomy':__import__('adan_trading_bot.instrumentation.trace_schema',fromlist=['REASON_STATUS']).REASON_STATUS}
    admitted=Counter();routing=Counter();phases=Counter();plan_rows=0;checked=0;observer_ms=0.;baseline_ms=0.
    start=time.perf_counter(); builders={}
    with TraceRecorder(root,run_id,enabled=True) as recorder:
        recorder.start_run(manifest)
        for step,(segment_id,i) in enumerate(candidates):
            if segment_id not in builders:
                builders={segment_id:NestedStateBuilder(segments[segment_id])}
            snapshot=builders[segment_id].snapshot(i,portfolio=np.array([regime.initial_capital,0.,0.,0.,0.]))
            context={'run_id':run_id,'asset':'BTCUSDT','step':step,'bar_index':i,'market':market,
                'availability':contract,'regime':regime,'names':names,'names_hash':names_hash,'group_counts':dict(groups),
                'code_commit':commit,'bar_duration':pd.Timedelta(minutes=5),'debug':debug}
            before=time.perf_counter(); result=decide(snapshot,context,recorder);observer_ms+=(time.perf_counter()-before)*1000
            if checked<equivalence_count:
                before=time.perf_counter(); control=decide(snapshot,context);baseline_ms+=(time.perf_counter()-before)*1000
                for field in ('decision_id','trace_id','state_hash','admission_status','admission_reason','routing_status',
                    'routing_reason_code','action_requested','action_executed','plans_evaluated','plans_top'):
                    if getattr(result,field)!=getattr(control,field):raise AssertionError('Observer changed '+field)
                checked+=1
            admitted[result.admission_status.value]+=1;routing[result.routing_status.value]+=1
            phases[result.phase_1h]+=1;plan_rows+=result.plans_evaluated
        persisted=list_count=sum(1 for _ in iter_rows(recorder.directory,'decisions'))
        if persisted!=len(candidates):raise AssertionError('Lost/duplicate trace')
        summary={'selected_decisions':len(candidates),'admission_counts':dict(admitted),'routing_counts':dict(routing),
            'phase_1h':dict(phases),'plan_rows':plan_rows,'persisted_decisions':persisted,'equivalence_checked':checked,
            'observer_total_ms':observer_ms,'control_total_ms':baseline_ms,'wall_s':time.perf_counter()-start}
        if full and split=='train' and stride==12:
            known=json.loads(Path('data/plan_dataset/spot_diagnostics/inventory_train_stride12/manifest.json').read_text())
            assert persisted==known['counters']['selected_decisions']
            assert admitted['accepted']==known['state_rows'] and plan_rows==known['plan_rows']
            assert admitted['refused']==known['counters']['sl_interval_veto']
            summary['exact_inventory_reconciled']=True
        recorder.close_run(summary)
    Path(root,run_id,'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True);p.add_argument('--split',choices=('train','val'),default='train')
    p.add_argument('--max-decisions',type=int,default=1000);p.add_argument('--stride',type=int,default=7)
    p.add_argument('--root',default='data/observability/runs');p.add_argument('--debug',action='store_true')
    p.add_argument('--equivalence-count',type=int,default=1000)
    a=p.parse_args();print(json.dumps(replay(a.run_id,a.split,a.max_decisions,a.stride,a.root,a.debug,a.equivalence_count),indent=2))
