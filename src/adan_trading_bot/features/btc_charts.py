"""Chart annotations for the official worker. Closed bars, TRAIN only, no order path."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from strategies.structural_chart_signals import compute_chart_features, compute_inter_timeframe_features
from .btc_structure import structure, OHLCV, FIB
from ..training.btc_inputs import ROOT, TRAIN, DURATIONS, WINDOWS, digest, require

DATA = ROOT/'reports'/'chart-dataset-v3'
TF = tuple(WINDOWS)
BASE = ['dist_nearest_support_atr','dist_nearest_resistance_atr','support_touch_count',
        'pin_bar_bullish','pin_bar_bearish','engulfing_bullish','inside_bar','body_ratio',
        'support_known','resistance_known','leg','HH','HL','LH','LL','BOS','CHoCH',
        'retest','breakout','fib_bounce','slope_sup','slope_res','zone_wick',
        'volume_ratio','oblique_sup','oblique_res','swing_valid']+['fib'+str(q) for q in FIB]
VOL = ['atr','alligator_lips_gt_teeth','alligator_teeth_gt_jaw','alligator_spread_atr',
       'bb_percent_b','bb_width','ttm_squeeze_on','bb_slope','bb_expansion','bb_reentry',
       'envelope','sigma','lips','teeth','jaw','gann_line','upper','lower','env_low','env_high']
EXTRA = ['sr_count','bull_trigger','break_votes','leg_consensus','htf_hold_ltf_trigger']
MIXED = ['inter_alligator_aligned_bullish','inter_ttm_squeeze_on_count_positive',
         'general_bb_percent_b_mean','inter_bb_width_mean','inter_atr_mean']
RAW = [x['name'] for x in json.loads((ROOT/'strategies/schema_annotation.json').read_text())['per_timeframe_features']]


def names(mode):
    if mode=='D':
        from .btc_geometry import ADDED
        return [t+'_'+c for t in TF for c in BASE+VOL+ADDED]+EXTRA+MIXED
    require(mode in ('B','C'), 'chart variant')
    cols = BASE + (VOL if mode=='C' else [])
    return [tf+'_'+c for tf in TF for c in cols] + EXTRA + (MIXED if mode=='C' else [])


def annotate(x,hours):
    z = structure(x,hours)
    p = compute_chart_features(x,streaming=True)
    f = p.copy()
    a = p.atr.replace(0,np.nan)
    close = x.close
    i = pd.Series(np.arange(len(x)),index=x.index)
    for name,pivot,sign in [('sup',z.pivot_l,-1),('res',z.pivot_h,1)]:
        pts = pivot.dropna()
        slope = pts.diff()/i.loc[pts.index].diff()
        trend = slope.reindex(x.index).ffill()
        line = pivot.ffill() + trend*(i-i.where(pivot.notna()).ffill()+2)
        f['oblique_'+name] = (line-close)/a
        f['slope_'+name] = trend/a
        f['HH' if sign==1 else 'HL'] = (pivot>pivot.ffill().shift()).astype(float)
        f['LH' if sign==1 else 'LL'] = (pivot<pivot.ffill().shift()).astype(float)
    up=z.breakout
    dn=(close<z.support.shift()) & (close.shift()>=z.support.shift())
    cross=up.astype(int)-dn.astype(int)
    last=cross.where(cross!=0).ffill().shift().fillna(0)
    f['BOS']=cross.where(cross*last>=0,0)
    f['CHoCH']=cross.where(cross*last<0,0)
    f['support_known']=p.dist_nearest_support_atr.notna().astype(float)
    f['resistance_known']=p.dist_nearest_resistance_atr.notna().astype(float)
    f['swing_valid']=(z.leg!=0).astype(float)
    f['zone_wick']=((x.low<=z.support.shift()+.3*a.shift()) & (close>z.support.shift())).astype(float)
    f['bb_expansion']=p.bb_width.pct_change(fill_method=None)
    f['bb_slope']=z['mean'].diff()/a
    f['bb_reentry']=z.bb_return
    for col in ('leg','retest','breakout','fib_bounce','volume_ratio','envelope','sigma'):
        f[col]=z[col]
    for col in ['fib'+str(q) for q in FIB]+['lips','teeth','jaw','gann_line','upper','lower','env_low','env_high']:
        f[col]=(z[col]-close)/a
    f['atr']=p.atr/close
    for col in ('support_touch_count','volume_ratio'):
        f[col]=np.log1p(f[col].clip(lower=0))
    return f[BASE+VOL].astype(float),p,z


def read_source():
    path=TRAIN/'5m.parquet'
    require(digest(path)==path.with_suffix('.sha256').read_text().split()[0], '5m hash')
    x=pd.read_parquet(path,columns=OHLCV)
    require(x.index.max()<pd.Timestamp('2022-01-01') and x.index.is_unique and
            x.index.is_monotonic_increasing, 'TRAIN clock')
    return x.loc[x.index==x.index.floor('5min')]


def prepare(dest):
    dest.mkdir(parents=True,exist_ok=False)
    raw=read_source()
    manifest={'schema':'BTC_CHART_3','source':digest(TRAIN/'5m.parquet'),'blocks':{},
              'catalogue':{p.name:digest(p) for p in (ROOT/'strategies').glob('*.json')}}
    for tf in TF:
        dur=DURATIONS[tf]
        if tf=='5m':
            x=raw.copy()
            x.index=x.index+dur
        else:
            g=raw.resample(dur,label='right',closed='left')
            x=g.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
            x=x.loc[g.close.count()==int(dur/DURATIONS['5m'])]
        f,p,z=annotate(x,dur.total_seconds()/3600)
        start=np.searchsorted(x.index,pd.Timestamp('2020-02-01'))
        prefix=annotate(x.iloc[:start],dur.total_seconds()/3600)[0]
        np.testing.assert_allclose(prefix.values,f.iloc[:start].values,rtol=0,atol=0,equal_nan=True)
        stats=f.loc[(f.index>=pd.Timestamp('2018-04-01'))&(f.index<pd.Timestamp('2019-12-29'))]
        center=stats.mean()
        scale=stats.std().where(stats.std()>.00001,1.)
        require(np.isfinite(center).all() and np.isfinite(scale).all(),'normalization '+tf)
        path=dest/(tf+'.parquet')
        data=pd.concat([x, f.add_prefix('feature_'),p.add_prefix('raw_'),
              z[['leg','pivot_l','pivot_h','support','resistance','jaw','lips','teeth','lower','upper',
                'env_low','env_high','sigma','atr','gann_line']+['fib'+str(q) for q in FIB]].add_prefix('level_')],axis=1)
        data.to_parquet(path,compression='zstd')
        manifest['blocks'][tf]=dict(sha=digest(path),n=len(x),prefix=int(start),mean=center.tolist(),scale=scale.tolist())
        print('CHART',tf,len(x),start,flush=True)
        del data,f,p,z,prefix,stats
    (dest/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,allow_nan=False))


class ChartStore:
    """Small immutable per-timeframe arrays, aligned only on the decision clock."""
    def __init__(self, mode, decisions, dest=DATA, *, pretrain=False):
        extras=[]
        if mode=='D':
            from . import btc_geometry as geo
            if dest==DATA:
                dest=geo.DEST
            extras=geo.ADDED
        meta=json.loads((dest/'manifest.json').read_text())
        if mode=='D':
            require(meta['code']==digest(geo.__file__) and meta['columns']==BASE+VOL+extras, 'D schema mismatch')
        require(meta['schema']==('BTC_CHART_D' if mode=='D' else 'BTC_CHART_3') and digest(TRAIN/'5m.parquet')==meta['source'],'chart source')
        for k,v in meta['catalogue'].items():
            require(digest(ROOT/'strategies'/k)==v,'chart catalogue change')
        self.mode=mode
        self.clock=decisions
        self.columns=names(mode)
        self.features={}
        self.ts={}
        self.lookup={}
        self.raw={}
        self.num=len(BASE)+(len(VOL)+len(extras) if mode in ('C','D') else 0)
        start=0 if pretrain else decisions.searchsorted(pd.Timestamp('2020-01-01'))
        self.start=start
        self.digest=digest(dest/'manifest.json')
        for tf in TF:
            p=dest/(tf+'.parquet')
            m=meta['blocks'][tf]
            require(m['sha']==digest(p) and m['prefix']>400, 'chart file '+tf)
            cols=['feature_'+j for j in BASE+VOL+extras]
            x=pd.read_parquet(p,columns=cols+['raw_'+j for j in RAW])
            require(x.index.is_monotonic_increasing and x.index.is_unique and
                    len(x)==m['n'] and x.index.max()<=pd.Timestamp('2022-01-01'),'chart chronology')
            ix=x.index.searchsorted(decisions[start:],side='right')-1
            require(ix.min()>=0 and (x.index[ix]<=decisions[start:]).all(),'future chart')
            self.ts[tf]=x.index
            self.lookup[tf]=ix
            if mode=='D':
                if not hasattr(self,'levels'):
                    self.levels={}
                self.levels[tf]=x[['raw_dist_nearest_support_atr','raw_dist_nearest_resistance_atr',
                                   'feature_atr','feature_sigma']].to_numpy()
            block=x[cols].values
            norm=(block-np.array(m['mean']))/np.array(m['scale'])
            self.features[tf]=np.nan_to_num(norm[:,:self.num],nan=0.).clip(-6,6).astype('f4')
            raw=x[['raw_'+j for j in RAW]].copy()
            raw.columns=RAW
            raw['leg']=x.feature_leg
            raw['breakout']=x.feature_breakout
            raw['atr']=x.feature_atr
            self.raw[tf]=raw.astype('f4')
        self.inter=np.concatenate([self.combine(a,min(len(ix),a+16384))
                                  for a in range(0,len(ix),16384)])
        self.raw.clear()

    def combine(self,a,b):
        ix={tf:self.lookup[tf][a:b] for tf in TF}
        def stack(col):
            return np.stack([raw[tf][col].values for tf in TF],axis=1)
        raw={tf:self.raw[tf].iloc[idx].reset_index(drop=True) for tf,idx in ix.items()}
        close=np.stack([(d.dist_nearest_support_atr<=.5).values for d in raw.values()],axis=1)
        trigger=raw['5m'].pin_bar_bullish.eq(1)|raw['5m'].engulfing_bullish.eq(1)
        parts=[close.mean(1),trigger, (stack('breakout')>0).mean(1),
               np.sign(stack('leg')).mean(1),trigger & close[:,2:].any(1)]
        if self.mode in ('C','D'):
            agg=compute_inter_timeframe_features({tf:v[RAW] for tf,v in raw.items()})
            require(len(agg.columns)==62,'inter-timeframe schema')
            parts += [agg[MIXED[0]],agg[MIXED[1]]/4,agg[MIXED[2]],agg[MIXED[3]]*10,agg[MIXED[4]]*100]
        return np.nan_to_num(np.column_stack(parts),nan=0.).clip(-6,6).astype('f4')

    def at(self,index,now):
        i=index-self.start
        require(0<=i<len(self.inter) and self.clock[index]==now,'chart decision alignment')
        out=[]
        timestamps={}
        for tf in TF:
            j=self.lookup[tf][i]
            t=self.ts[tf][j]
            require(t<=now,'chart lookahead')
            timestamps[tf]=t.isoformat()
            # A missing aggregate contributes no stale chart signal.
            out.append(self.features[tf][j] if now-t<DURATIONS[tf] else np.zeros(self.num,'f4'))
        fresh=all(now-self.ts[tf][self.lookup[tf][i]]<DURATIONS[tf] for tf in TF)
        out.append(self.inter[i] if fresh else np.zeros_like(self.inter[i]))
        vec=np.concatenate(out)
        require(np.isfinite(vec).all() and vec.shape==(len(self.columns),),'chart width')
        return vec,timestamps
