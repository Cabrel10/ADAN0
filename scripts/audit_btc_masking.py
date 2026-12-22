"""Read-only replay of a strictly TRAIN ledger through the official environment."""
import os,runpy,sys,hashlib,json,logging
from pathlib import Path
import numpy as np
import yaml
import torch as th
from adan_trading_bot.training.btc_inputs import ROOT, configure, load_btc, digest
from adan_trading_bot.agent.feature_extractors import WorldModelPPO

def replay(base, macro):
    api=runpy.run_path(str(ROOT/'scripts/train_parallel_agents.py'), run_name='audit')
    logging.disable(logging.WARNING)
    cfg=configure(yaml.safe_load((ROOT/'config/config.yaml').read_text()),macro)
    cfg.update(chart_variant='D',btc_hierarchical=True)
    cfg['dbe']['enabled']=True
    cfg['environment']['max_steps']=250000
    cfg['environment'].setdefault('hard_constraints',{})['min_order_value_usdt']=11.
    cfg['trading_rules']['min_order_value_usdt']=11.
    cfg['data']['data_split']='train'
    cfg['trading']['frequency']={'force_trade_steps':500001}
    loader=api['ChunkedDataLoader'](config=cfg,worker_config=cfg['workers']['w1'],worker_id=0)
    vec=api['make_env'](cfg,worker_idx=0,envs_per_worker=1,use_subproc=False,preloaded_data=load_btc(loader))
    env=vec.venv.envs[0]
    cp=base/'step_001000'
    assert digest(cp/'ledger.jsonl')==json.loads((cp/'gate.json').read_text())['ledger_sha256']
    obs,_=env.reset(seed=1729)
    hist=[]
    rows=[json.loads(s) for s in (cp/'ledger.jsonl').open()]
    for row in rows:
        hist.append({k:v.copy() for k,v in obs.items()})
        obs,r,end,trunc,info=env.step(row['choice'])
        actual=info['btc']
        assert not (end or trunc) and actual['before']['chart_hash']==row['before']['chart_hash']
        assert actual['legal']==row['legal'] and abs(actual['equity']-row['equity'])<1e-7
        assert actual['timestamp']==row['timestamp'] and np.allclose(actual['before']['hmm'],row['before']['hmm'],atol=1e-6)
    vec.close()
    return {k:th.as_tensor(np.stack([s[k] for s in hist])) for k in hist[0]},rows

@th.no_grad()
def audit(base,x,rows,n):
    cp=base/f'step_{n:06d}'
    if n:assert digest(cp/'model.zip')==json.loads((cp/'gate.json').read_text())['checkpoint']
    pol=WorldModelPPO.load(str(cp/'model.zip'),device='cpu').policy
    pol.eval()
    att=[]
    def collect(mod,a,y):
        att.append(y[1].squeeze(1).clone())
    hook=pol.pi_features_extractor.cross_attention.attn.register_forward_hook(collect)
    def raw(z):
        return th.cat([pol.logits({k:v[i:i+100] for k,v in z.items()}) for i in range(0,len(rows),100)])
    y=raw(x)
    hook.remove()
    a=th.cat(att)
    def odds(out):
        return th.stack([th.logsumexp(out[:,[1,4]],1)-out[:,0],out[:,3]-out[:,2]],1)
    z=odds(y)
    slot=x['chart_plan'][:,6:].sum(1).long()
    neutral=z-pol.timing[:,slot].T
    legal=th.tensor([r['legal'] for r in rows])
    ready=(x['portfolio_state'][:,9]>.5)&(x['chart_plan'][:,5]>.5)
    held=legal[:,3]
    blocked=ready & ~legal[:,1]
    report={'checkpoint':n,'mean_attention':a.mean(0).tolist(),'std':a.std(0).tolist(),
        'dominant':th.bincount(a.argmax(1),minlength=3).tolist(),'states':len(rows),
        'eligibility':[int(ready.sum()),int(blocked.sum()),int(legal[:,1].sum()),int(held.sum())],
        'eligible_buys':int((z[legal[:,1],0]>0).sum()),'hmm_prevented_buys':int((z[blocked,0]>0).sum()),
        'eligible_exits':int((z[held,1]>0).sum()),
        'no_offset_buys':int((neutral[legal[:,1],0]>0).sum()),'no_offset_exits':int((neutral[held,1]>0).sum())}
    if n==0:
        err=(th.softmax(y.masked_fill(~legal,-th.inf),1)-th.tensor([r['probabilities'] for r in rows])).abs().max().item()
        report['max_replay_error']=err
        assert err<3e-5,err
    for k in ('5m','1h','4h','1d','chart_features','s1_plan_scores'):
        change=odds(raw(dict(x,**{k:x[k].roll(97,0)})))-z
        report['shift_'+k]=[float(change[legal[:,1],0].abs().mean()),float(change[held,1].abs().mean())]
    print('PROBE',json.dumps(report),flush=True)

if __name__=='__main__':
    th.set_num_threads(1)
    b=Path(sys.argv[1])
    x,rows=replay(b,sys.argv[2])
    for n in [0,15000,20000]:
        if (b/f'step_{n:06d}/model.zip').exists():audit(b,x,rows,n)
