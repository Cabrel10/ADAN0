"""Pre-registered ridge/depth-3 gate on verified State×Plan; TEST forbidden."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.models.grouped_perception import build_layout,encode_state
from adan_trading_bot.offline.train_plan_system_one import sha
from adan_trading_bot.policy.market_contract import load_market_contract

SEED=1729

def data(directory):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['split'] not in ('train','val') or manifest.get('test_touched'):raise ValueError('TEST forbidden')
    for name in ('states','plans'):
        if sha(directory/(name+'.parquet'))!=manifest[name+'_sha256']:raise ValueError('Dataset SHA mismatch')
    states=pd.read_parquet(directory/'states.parquet');plans=pd.read_parquet(directory/'plans.parquet')
    load_market_contract().validate_dataset(plans,manifest)
    if not states.state_id.is_unique or not plans.plan_id.is_unique:raise ValueError('Duplicate IDs')
    availability=FeatureAvailabilityContract(get_feature_registry());layout=build_layout(manifest['feature_names'],availability)
    vectors=[]
    for r in states.to_dict('records'):
        enc=encode_state(layout,{n:float(r[n]) for n in layout.names})
        vectors.append(np.concatenate([enc[g].reshape(-1) for g in ('bar','seq','c1h','c4h')]))
    named=np.stack(vectors);index={id:i for i,id in enumerate(states.state_id)}
    x=np.column_stack([named[plans.state_id.map(index).to_numpy()],plans.sl_pct,plans.tp_r,plans.horizon/288,
                      plans.sl_pct/plans.sl_min_bound-1,plans.sl_max_bound/plans.sl_pct-1]).astype(np.float64)
    if not np.isfinite(x).all():raise ValueError('Nonfinite or unavailable features')
    return x,plans,manifest

def stats(selected,rng):
    # Temporal state blocks; alternative plans at one state stay together.
    grouped=selected.groupby('state_id',sort=False).NET_RETURN.agg(['sum','count'])
    n=len(grouped);arr=grouped.to_numpy();replicas=[]
    if n:
        block=min(20,n);block_count=(n+block-1)//block
        for _ in range(2000):
            starts=rng.integers(0,n,size=block_count)
            ids=np.concatenate([(s+np.arange(block))%n for s in starts])[:n]
            samples=arr[ids];replicas.append(float(samples[:,0].sum()/samples[:,1].sum()))
    mean=float(selected.NET_RETURN.mean()) if len(selected) else None
    lower=float(np.quantile(replicas,.025)) if replicas else None
    return {'plans':len(selected),'distinct_states':n,'ev_net_r':mean,'ci95_low':lower,
            'pass':bool(n>=200 and mean is not None and mean>0 and lower is not None and lower>0)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',required=True);p.add_argument('--val',required=True)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if not a.output.resolve().is_relative_to(Path('/home/ubuntu/webapp')):raise ValueError('Outside workspace')
    a.output.mkdir(parents=True,exist_ok=True)
    xtr,tr,tm=data(a.train);xva,va,vm=data(a.val)
    if tm['split']!='train' or vm['split']!='val' or pd.Timestamp(tm['end'])>=pd.Timestamp(vm['start']):raise ValueError('Temporal split contract')
    if set(tr.state_id)&set(va.state_id):raise ValueError('Split overlap')
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.)),
            'depth3_tree':DecisionTreeRegressor(max_depth=3,min_samples_leaf=50,random_state=SEED)}
    report={'criterion':'Top predicted decile, VAL net EV>0, state-block bootstrap IC95 low>0, >=200 distinct states, >=2/3 fixed horizons, same predictor',
        'fee_verified':False,'seed':SEED,'test_touched':False,'model_inputs':'verified encoded state plus explicit plan; no outcomes',
        'train_pairs':len(tr),'val_pairs':len(va),'models':{},'datasets':{'train':tm,'val':vm},'heavy_training_authorized':False}
    for name,model in models.items():
        model.fit(xtr,tr.NET_RETURN.to_numpy());pred=model.predict(xva)
        if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction')
        joblib.dump(model,a.output/(name+'.joblib'))
        reloaded=joblib.load(a.output/(name+'.joblib'));assert np.array_equal(pred,reloaded.predict(xva))
        cells=[]
        for horizon in sorted(va.horizon.unique()):
            ids=np.flatnonzero(va.horizon.to_numpy()==horizon);n=max(1,int(np.ceil(len(ids)*.1)))
            selected_ids=ids[np.argsort(pred[ids],kind='stable')[-n:]]
            selected=va.iloc[selected_ids].sort_values('decision_timestamp')
            rng=np.random.default_rng(SEED+int(horizon));cell=stats(selected,rng)
            random_means=[]
            for _ in range(100):random_means.append(float(va.iloc[rng.choice(ids,n,replace=False)].NET_RETURN.mean()))
            cell.update(horizon=int(horizon),all_buy_hypothetical_ev=float(va.iloc[ids].NET_RETURN.mean()),
                        random_100_ev_mean=float(np.mean(random_means)),random_100_ev_quantiles=np.quantile(random_means,[.025,.5,.975]).tolist(),
                        random_percentile=float(np.mean(np.array(random_means)<cell['ev_net_r'])))
            cells.append(cell)
        report['models'][name]={'cells':cells,'pass_horizons':sum(c['pass'] for c in cells),
            'pass':sum(c['pass'] for c in cells)>=2,'checkpoint':str(a.output/(name+'.joblib')),
            'reload_exact':True,'train_mse':float(np.mean((model.predict(xtr)-tr.NET_RETURN.to_numpy())**2)),
            'val_mse':float(np.mean((pred-va.NET_RETURN.to_numpy())**2))}
    report['heavy_training_authorized']=any(m['pass'] for m in report['models'].values())
    report['decision']='PASS' if report['heavy_training_authorized'] else 'FAIL_NO_HEAVY_TRAINING'
    (a.output/'gate_report.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    print(json.dumps({'decision':report['decision'],'models':report['models']},indent=2))
if __name__=='__main__':main()
