"""Chart-only auxiliary supervision. No simulated orders, no PPO-period labels."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import json
from ..features.btc_charts import BASE, VOL, ChartStore, TF, names
from ..features.btc_geometry import CUT, DEST, ADDED, FIG
from .btc_inputs import require, digest, ROOT

TASKS=('net4','net24','net48','net72','vol24','MFE48','MAE48','tp_before_sl',
       'hold_support4','break_resistance4','fib_recovery4','rising_low4','break_support4')
OUT=ROOT/'reports/perception-D'
GROUPS=('levels','candles','swings','fibonacci','volatility','trend','patterns','cross_tf')
def grouping():
    labels=BASE+VOL+ADDED
    groups=[[] for _ in GROUPS]
    for t in range(4):
        for i,c in enumerate(labels):
            if c in FIG:g=6
            elif c.startswith('fib'):g=3
            elif c in ('leg','HH','HL','LH','LL','BOS','CHoCH','swing_valid'):g=2
            elif c in ('body_ratio','inside_bar','engulfing_bullish','volume_ratio') or c.startswith('pin_bar'):g=1
            elif c.startswith('alligator') or c in ('lips','teeth','jaw','gann_line'):g=5
            elif c in VOL:g=4
            else:g=0
            groups[g].append(t*len(labels)+i)
    groups[-1]=list(range(4*len(labels),len(names('D'))))
    return groups

def scale_columns():
    return [i for i,n in enumerate(names('D')) if n.endswith(('_atr','_sigma','_bb_width'))
            and ('dist_' not in n and 'spread' not in n)]

class Selection(nn.Module):
    def __init__(self):
        super().__init__()
        gs=grouping()
        self.register_buffer('scale_ix',torch.tensor(scale_columns()))
        self.register_buffer('scale_coef',torch.zeros(len(scale_columns())+1,3))
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(len(g),24),nn.SiLU(),
             nn.Linear(24,16),nn.LayerNorm(16)) for g in gs])
        for n,g in enumerate(gs):
            self.register_buffer('idx'+str(n),torch.tensor(g,dtype=torch.long))
        self.router=nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,len(gs)))
        self.out=nn.Sequential(nn.Linear(128,61),nn.LayerNorm(61),nn.SiLU())
    def select(self,x):
        parts=torch.stack([layer(x.index_select(1,getattr(self,'idx'+str(n)))) for n,layer in enumerate(self.layers)],1)
        alpha=self.router(parts.flatten(1)).softmax(1)
        return self.out((parts*alpha.unsqueeze(-1)*len(self.layers)).flatten(1)),alpha
    def forward(self,x):
        # 61 nonlinear features plus three explicit regularized scale estimates.
        design=torch.cat([x.new_ones((len(x),1)),x.index_select(1,self.scale_ix).clamp(-3,3)],1)
        return torch.cat((self.select(x)[0][:,:61],design@self.scale_coef),1)

class ChartAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Selection().requires_grad_(False)
        self.adapter=nn.Sequential(nn.Linear(64,64),nn.LayerNorm(64),nn.SiLU())
    def forward(self,x):
        z=self.encoder(x)
        return z+self.adapter(z)

def targets(df):
    # Use 5m high/low paths for first touch. Same-bar ambiguity has no target.
    df=df.loc[:'2019-12-31 23:55']
    ix=df.index
    starts=np.flatnonzero((ix.minute==0)&(ix>=pd.Timestamp('2018-04-01'))&(ix<pd.Timestamp('2019-12-29')))
    c,h,l=(df[k].to_numpy() for k in ('close','high','low'))
    y=[];rows=[]
    for i in starts:
        if i+864>=len(c) or ix[i+864]-ix[i]!=pd.Timedelta(hours=72):continue
        p=c[i];u=h[i+1:i+577]/p-1;v=l[i+1:i+577]/p-1
        tp=np.flatnonzero(u>=.06);sl=np.flatnonzero(v<=-.03)
        t=tp[0] if tp.size else 577
        s=sl[0] if sl.size else 577
        hit=float(t<s) if t!=s else np.nan
        atr=df.feature_atr.iat[i]
        sup=-df.raw_dist_nearest_support_atr.iat[i]*atr
        res=df.raw_dist_nearest_resistance_atr.iat[i]*atr
        fib=df.feature_fib618.iat[i]*atr
        low=v[:48].min()
        ret=c[i+48]/p-1
        y.append([*[c[i+j*12]/p-1-.0044 for j in (4,24,48,72)],
                  np.std(np.diff(np.log(c[i:i+289]))),u.max(),-v.min(),hit,
                  float(low>=sup-.3*atr and ret>sup) if np.isfinite(sup) else np.nan,
                  float(ret>res) if np.isfinite(res) else np.nan,
                  float(ret>fib and ret>.0044) if low<=fib<=0 else np.nan,
                  float(low>l[i-47:i+1].min()/p-1),
                  float(ret<sup) if np.isfinite(sup) else np.nan])
        rows.append(i)
    return ix[rows],np.array(y)

def pretrain():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    cols=['close','high','low','feature_atr','raw_dist_nearest_support_atr',
          'raw_dist_nearest_resistance_atr','feature_fib618']
    candles=pd.read_parquet(DEST/'5m.parquet',columns=cols)
    times,y=targets(candles)
    require(times.max()+pd.Timedelta(hours=72)<pd.Timestamp('2020-01-01'),'labels into PPO')
    db=ChartStore('D',times,pretrain=True)
    x=torch.from_numpy(np.stack([db.at(i,t)[0] for i,t in enumerate(times)]))
    fit=times+pd.Timedelta(hours=72)<CUT
    test=times>=CUT
    require(fit.sum()>5000 and test.sum()>2000 and times[fit].max()+pd.Timedelta(hours=72)<times[test].min(),'purge')
    center=np.nanmean(y[fit],axis=0)
    sd=np.nanstd(y[fit],axis=0)
    require((sd>1e-9).all(),'constant target')
    target=torch.tensor((y-center)/sd,dtype=torch.float32)
    valid=torch.isfinite(target)
    target=target.nan_to_num()
    encoder=Selection()
    head=nn.Linear(61,len(TASKS))
    # Adjacent 48 h labels overlap. Fit a low-dimensional scale prior on past data
    # and constrain the nonlinear residual instead of fitting each path from scratch.
    scale_idx=scale_columns()
    scale_x=torch.cat((torch.ones(len(x),1),x[:,scale_idx].clamp(-3,3)),1)
    opt=torch.optim.AdamW([*encoder.parameters(),*head.parameters()],lr=.001)
    trainidx=torch.from_numpy(np.flatnonzero(fit))
    design=scale_x[fit]
    coef=torch.zeros((design.shape[1],len(TASKS)))
    coef[:,4:7]=torch.linalg.solve(design.T@design+500*torch.eye(design.shape[1]),design.T@target[fit,4:7])
    prior=scale_x@coef
    encoder.scale_coef.copy_(coef[:,4:7])
    nonlinear=torch.ones(len(TASKS))
    nonlinear[4:7]=0
    head.weight.data.mul_(.1)
    head.bias.data.zero_()
    for epoch in range(3):
        for rows in trainidx[torch.randperm(len(trainidx))].split(192):
            latent=encoder.select(nn.functional.dropout(x[rows],.25,training=True))[0]
            out=prior[rows]+.2*nonlinear*head(nn.functional.dropout(latent,.40,training=True))
            loss=((out-target[rows]).square()*valid[rows]).sum(0)/valid[rows].sum(0).clamp_min(1)
            require(torch.isfinite(loss).all(),'pretrain finite')
            opt.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    with torch.no_grad():
        z,a=encoder.select(x[test])
        forecast=prior[test]+.2*nonlinear*head(z)
        torch.testing.assert_close(encoder(x[test])[:,61:],forecast[:,4:7])
        delta=forecast-target[test]
        m=valid[test]
        skill=1-(m*delta.square()).sum(0)/(m*target[test].square()).sum(0)
        require(torch.isfinite(skill).all() and a.std(0).min()>1e-5,'router or holdout')
        report=dict(tasks=dict(zip(TASKS,skill.tolist())),n=dict(zip(TASKS,m.sum(0).tolist())),
           fit_end=str(times[fit].max()),holdout_start=str(times[test].min()),last_label=str(times[-1]+pd.Timedelta(hours=72)),
           rows=[int(fit.sum()),int(test.sum())],groups=list(GROUPS),mean_gates=a.mean(0).tolist(),
           chart=db.digest,source=digest(__file__),epochs=3,scale_idx=scale_idx,residual_weight=(.2*nonlinear).tolist(),
           scale_only_skill=(1-(prior[test,4:7]-target[test,4:7]).square().sum(0)/target[test,4:7].square().sum(0)).tolist())
        print(json.dumps(report),flush=True)
        require(skill[4]>0 and skill[5:7].mean()>0 and skill[8]>0 and skill[11]>0,'no gain over constant on volatility / excursions')
    OUT.mkdir(exist_ok=False)
    torch.save(dict(encoder=encoder.state_dict(),scale_prior=coef,head=head.state_dict(),mean=torch.tensor(center),
                    scale=torch.tensor(sd)),OUT/'perception.pt')
    report['sha']=digest(OUT/'perception.pt')
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))

def install(policy):
    data=json.loads((OUT/'report.json').read_text())
    path=OUT/'perception.pt'
    require(digest(path)==data['sha'] and data['source']==digest(__file__) and
            digest(DEST/'manifest.json')==data['chart'],'supervision provenance')
    weights=torch.load(path,weights_only=True,map_location='cpu')['encoder']
    for fe in (policy.pi_features_extractor,policy.vf_features_extractor):
        fe.chart_proj.encoder.load_state_dict(weights,strict=True)
        fe.chart_proj.encoder.requires_grad_(False)
    return data

if __name__=='__main__':
    pretrain()

