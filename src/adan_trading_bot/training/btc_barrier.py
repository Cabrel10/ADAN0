"""Frozen 48 h plan outcome model. TRAIN only, no access to portfolio or PPO labels."""
import json
import numpy as np
import pandas as pd
from .btc_inputs import ROOT, digest, require, DURATIONS
from ..features.btc_geometry import DEST

ART=ROOT/'reports/plan-D3'
COLUMNS=['close','feature_atr','feature_sigma','raw_dist_nearest_support_atr',
         'raw_dist_nearest_resistance_atr','feature_alligator_spread_atr','feature_bb_percent_b']
FEE=.002
SLIP=.0002
HORIZON=576


def economic_value(sl,rr,p):
    # Value per unit of filled notional. Both barrier levels are relative
    # to the actual entry fill. The third class settles at 48 h.
    win=(1+sl*rr)*(1-SLIP)*(1-FEE)-(1+FEE)
    loss=(1-sl)*(1-SLIP)*(1-FEE)-(1+FEE)
    flat=(1-SLIP)/(1+SLIP)*(1-FEE)-(1+FEE)
    return p[:,0]*win+p[:,1]*loss+p[:,2]*flat


def market(now):
    meta=json.loads((DEST/'manifest.json').read_text())
    def read(tf,cols):
        path=DEST/(tf+'.parquet')
        require(digest(path)==meta['blocks'][tf]['sha'],'barrier table '+tf)
        return pd.read_parquet(path,columns=cols)
    bars=read('5m',['open','high','low','close','feature_atr'])
    y=bars.reindex(now)
    price=y.close.to_numpy()
    blocks=[]
    for tf in ('1h','4h'):
        f=read(tf,COLUMNS)
        # Freeze absolute levels at their last closed price before marking
        # them to the 5m close. Do not extrapolate an old distance ratio.
        f=f.reindex(now,method='ffill',tolerance=DURATIONS[tf]-pd.Timedelta(seconds=1))
        rel=f.close.to_numpy()/price
        a=f.feature_atr.to_numpy()*rel
        sup=1-rel+f.raw_dist_nearest_support_atr.to_numpy()*a
        res=rel-1+f.raw_dist_nearest_resistance_atr.to_numpy()*a
        blocks.append((a,f.feature_sigma.to_numpy(),sup,res,
                       f.feature_alligator_spread_atr.to_numpy(),f.feature_bb_percent_b.to_numpy()))
    one,four=blocks
    atr,sigma,sup,res,trend,bb=[np.where(np.isfinite(v),v,u) for u,v in zip(one,four)]
    ok=np.isfinite(price+atr+sigma)&(atr>0)
    # Crossed support or resistance can no longer be used on its old side.
    sup=np.where(sup>0,sup,np.nan)
    res=np.where(res>0,res,np.nan)
    sl=np.clip(np.fmax(np.fmax(sup+.3*atr,atr),2*sigma),.02,.04)
    rr=np.where(np.isfinite(res),np.clip((res-.15*atr)/sl,1.5,3.),2.)
    room=res-(1+SLIP)*(1+FEE)/((1-SLIP)*(1-FEE))+1
    scale=np.fmax(sigma,atr*.5)
    design=np.column_stack([np.log(sl),np.log(rr),np.log(scale),np.log(sl/scale),
        np.log(np.fmax(one[1],.0001)),np.clip(trend,-3,3),np.clip(bb,-1,2)])
    # Prior ATR and the last closed candle. A gap invalidates an impulse.
    past=bars.index.to_series().diff().eq(pd.Timedelta(minutes=5))
    move=(bars.close.pct_change(fill_method=None)/bars.feature_atr.shift()).where(past,0.)
    impulse=move.reindex(now).fillna(0).clip(-3,3).to_numpy()
    return bars, np.nan_to_num(design,nan=0.,posinf=0.,neginf=0.),sl,rr,room,sup,ok,impulse


def labels(bars,now,sl,rr):
    # Use next open. An ambiguous double touch is a stop as in PortfolioManager.
    loc=bars.index.get_indexer(now)
    high,low,op=(bars[k].to_numpy() for k in ('high','low','open'))
    out=np.full(len(now),-1)
    for j,i in enumerate(loc):
        if i<0 or i+HORIZON>=len(bars) or bars.index[i+HORIZON]-now[j]!=pd.Timedelta(hours=48):
            continue
        ep=op[i+1]*(1+SLIP)
        end=i+HORIZON+1
        win=np.flatnonzero(high[i+1:end]>=ep*(1+sl[j]*rr[j]))
        loss=np.flatnonzero(low[i+1:end]<=ep*(1-sl[j]))
        out[j]=0 if win.size and (not loss.size or win[0]<loss[0]) else 1 if loss.size else 2
    return out


def predict(a,x):
    logits=((x-np.array(a['mean']))/np.array(a['std'])).clip(-5,5)@np.array(a['coef']).T+np.array(a['bias'])
    exp=np.exp(logits-logits.max(1,keepdims=True))
    return exp/exp.sum(1,keepdims=True)


def fit():
    from sklearn.linear_model import LogisticRegression
    now=pd.date_range('2018-04-01','2019-12-29 23:00',freq='h')
    bars,x,sl,rr,room,sup,ok,imp=market(now)
    y=labels(bars.loc[:'2019-12-31 23:55'],now,sl,rr)
    train=(now+pd.Timedelta(hours=72)<pd.Timestamp('2019-07-01'))&ok&(y>=0)
    dev=(now>=pd.Timestamp('2019-07-01'))&ok&(y>=0)
    require(train.sum()>5000 and dev.sum()>2000 and
            now[dev].max()+pd.Timedelta(hours=48)<pd.Timestamp('2020-01-01'),'split')
    mean=x[train].mean(0)
    std=x[train].std(0).clip(.001)
    clf=LogisticRegression(C=.005,max_iter=300)
    clf.fit(((x[train]-mean)/std).clip(-5,5),y[train])
    require(clf.classes_.tolist()==[0,1,2],'missing outcomes')
    report=dict(mean=mean.tolist(),std=std.tolist(),coef=clf.coef_.tolist(),bias=clf.intercept_.tolist(),
                train=int(train.sum()),dev=int(dev.sum()),fit_end=str(now[train].max()),
                last_label=str(now[dev].max()+pd.Timedelta(hours=48)),source=digest(__file__),
                chart=digest(DEST/'manifest.json'))
    prob=predict(report,x[dev])
    ref=np.bincount(y[train])/train.sum()
    target=np.eye(3)[y[dev]]
    err=lambda p: float(((target-p)**2).sum(1).mean())
    ev=economic_value(sl[dev],rr[dev],prob)
    report.update(brier=err(prob),constant=err(ref),passed_dev=float(np.mean((ev>0)&~(room[dev]<=0))),
                  outcome_mean=target.mean(0).tolist(),forecast_mean=prob.mean(0).tolist())
    print('BARRIER',json.dumps(report),flush=True)
    require(np.isfinite(prob).all() and err(prob)<err(ref),'barrier model no better than constant')
    ART.mkdir(exist_ok=False)
    (ART/'plan.json').write_text(json.dumps(report,allow_nan=False,indent=2))

if __name__=='__main__':
    fit()
