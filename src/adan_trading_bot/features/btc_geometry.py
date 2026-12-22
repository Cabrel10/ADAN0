"""D: bounded zones and confirmed, causal pattern hypotheses. No future labels here."""
import numpy as np
import pandas as pd
from .btc_charts import DATA, BASE, VOL, RAW, TF, ROOT, TRAIN, digest, require
import json

DEST = ROOT / "reports/chart-dataset-D"
ZONE = ['support_age','resistance_age','resistance_touches','room_net','overlap']
FIG = ['double_top','double_bottom','triple_top','triple_bottom','head_shoulders',
       'inverse_head_shoulders','ascending_triangle','descending_triangle',
       'sym_triangle','rising_wedge','falling_wedge','rectangle','bull_flag',
       'bear_flag','hammer','shooting_star','morning_star','evening_star',
       'bearish_engulfing','doji','bull_break','bear_break']
ADDED = ZONE + FIG
CUT = pd.Timestamp('2019-07-01')
def geometry(x):
    """Prices indexed at close. A pivot is available at confirmation, 2 bars after the extremum."""
    c,h,l,o = x.close,x.high,x.low,x.open
    a = x.raw_atr.replace(0,np.nan)
    z = pd.DataFrame(index=x.index)
    seq=pd.Series(np.arange(len(x)),index=x.index)
    def chain(p):
        t=seq[p.notna()]
        return [(p.dropna().shift(k).reindex(x.index).ffill(),
                 t.shift(k).reindex(x.index).ffill()) for k in range(3)]
    (H,i),(H1,i1),(H2,i2)=chain(x.level_pivot_h)
    (L,j),(L1,j1),(L2,j2)=chain(x.level_pivot_l)
    # Use fresh, side-specific pivots. Discard broken levels. Count only distinct tests.
    def zones(p,side):
        ds=np.full(len(x),np.inf)
        age=np.zeros(len(x))
        nt=np.zeros(len(x))
        best=np.full(len(x),np.inf)
        points=p.dropna()
        candles=seq.loc[points.index]
        delta=x.index.to_series().diff().median()
        for k in range(10):
            v=points.shift(k).reindex(x.index).ffill()
            idx=candles.shift(k).reindex(x.index).ffill()
            dist=side*(v-c)/a
            elapsed=seq-idx
            duration=(x.index-x.index.take(idx.fillna(0).astype(int)))/delta
            ok=(elapsed<=96)&(duration<=96)&(dist>=0)&(dist<=8)
            # A confirmed pivot invalidated by a close through the level cannot be revived.
            anchor=idx.fillna(0).astype(int).to_numpy()
            invalid=np.zeros(len(x),bool)
            cv=c.to_numpy()
            vv=v.to_numpy()
            # Range minimum/maximum starting at confirmation, sparse table queries.
            for width in (1,2,4,8,16,32,64):
                series=c.rolling(width,min_periods=1)
                extrema=(series.min() if side<0 else series.max()).to_numpy()
                m=(elapsed>=width-1)&(elapsed<2*width-1)
                early=extrema[np.minimum(anchor+width-1,len(cv)-1)]
                invalid |= m.to_numpy() & ((side*(extrema-vv)>0)|(side*(early-vv)>0))
            score=dist+.012*elapsed
            use=(ok & ~invalid & (score<best)).to_numpy()
            ds[use]=dist.to_numpy()[use]
            age[use]=elapsed.to_numpy()[use]
            best[use]=score.to_numpy()[use]
        for k in range(10):
            v=points.shift(k).reindex(x.index).ffill()
            idx=candles.shift(k).reindex(x.index).ffill()
            nt+=((seq-idx<=96)&((x.index-x.index.take(idx.fillna(0).astype(int)))/delta<=96)&
                 ((side*(v-c)/a-ds).abs()<=.30)).to_numpy()
        ds[~np.isfinite(ds)]=np.nan
        return pd.Series(ds,index=x.index),age/96.,nt
    s,sa,st=zones(x.level_pivot_l,-1)
    r,ra,rt=zones(x.level_pivot_h,1)
    z['dist_nearest_support_atr']=s
    z['dist_nearest_resistance_atr']=r
    z['support_known']=s.notna()
    z['resistance_known']=r.notna()
    z['support_touch_count']=np.log1p(st)
    z['resistance_touches']=np.log1p(rt)
    z['support_age'],z['resistance_age']=sa,ra
    z['room_net']=r*a/c-.0044
    z['overlap']=(r<=.3)&(s<=.3)
    sup=c-s*a
    res=c+r*a
    z['zone_wick']=(l<=sup.shift()+.3*a.shift())&(c>sup.shift())
    z['retest']=z.zone_wick&(c>o)
    z['breakout']=(c>res.shift())&(c.shift()<=res.shift())
    # Only confirmed alternating pivots, bounded separation and a meaningful neckline.
    top=(i>j)&(j>i1)&(i-i1>=5)&(seq-i1<=64)&(seq-i<=12)&(np.minimum(H,H1)-L>=a)
    bottom=(j>i)&(i>j1)&(j-j1>=5)&(seq-j1<=64)&(seq-j<=12)&(H-np.maximum(L,L1)>=a)
    z['double_top']=top&((H-H1).abs()<=.45*a)
    z['double_bottom']=bottom&((L-L1).abs()<=.45*a)
    t3=top&(i1>j1)&(j1>i2)&(seq-i2<=96)&((H-H2).abs()<=.55*a)&(H2-L1>a)
    b3=bottom&(j1>i1)&(i1>j2)&(seq-j2<=96)&((L-L2).abs()<=.55*a)&(H1-L2>a)
    z['triple_top']=t3&z.double_top
    z['triple_bottom']=b3&z.double_bottom
    z['head_shoulders']=t3&(H1>np.maximum(H,H2)+.6*a)
    z['inverse_head_shoulders']=b3&(L1<np.minimum(L,L2)-.6*a)
    dh=(H-H1)/a
    dl=(L-L1)/a
    pair=((i>j)&(j>i1)&(i1>j1))|((j>i)&(i>j1)&(j1>i1))
    pair &= (seq-np.minimum(i1,j1)<=64)&(H-L>a)&(H1-L1>a)&(seq-np.maximum(i,j)<=10)
    tight=pair&(H-L<H1-L1-.45*a)
    z['ascending_triangle']=tight&(dh.abs()<=.3)&(dl>.5)
    z['descending_triangle']=tight&(dl.abs()<=.3)&(dh<-.5)
    z['sym_triangle']=tight&(dh<-.3)&(dl>.3)
    z['rising_wedge']=tight&(dh>.3)&(dl/(j-j1)>dh/(i-i1))
    z['falling_wedge']=tight&(dl<-.3)&(dl/(j-j1)>dh/(i-i1))
    z['rectangle']=pair&(dh.abs()<=.3)&(dl.abs()<=.3)
    move=(c.shift(6)-c.shift(18))/a.shift(6)
    rest=(c-c.shift(6))/a.shift(6)
    small=h.rolling(6).max()-l.rolling(6).min()<3*a.shift(6)
    z['bull_flag']=(move>4)&small&rest.between(-2,0)
    z['bear_flag']=(move< -4)&small&rest.between(0,2)
    body=(c-o).abs()
    down=c.shift(1)<c.shift(5)
    span=h-l
    z['hammer']=down&(body>.05*span)&(np.minimum(c,o)-l>=2*body)&(h-np.maximum(c,o)<=.15*span)
    z['shooting_star']=(~down)&(body>.05*span)&(h-np.maximum(c,o)>=2*body)&(np.minimum(c,o)-l<=.15*span)
    star=(body.shift(1)<.35*body.shift(2))&(body.shift(2)>.5*a.shift(2))&(body>.4*a)
    mid=(c+o).shift(2)/2
    z['morning_star']=star&(c.shift(2)<o.shift(2))&(c>o)&(c>mid)&(c.shift(1)<mid)
    z['evening_star']=star&(c.shift(2)>o.shift(2))&(c<o)&(c<mid)&(c.shift(1)>mid)
    z['bearish_engulfing']=(c<o)&(c.shift()>o.shift())&(o>=c.shift())&(c<=o.shift())
    z['doji']=(span>0)&(body<=.1*span)
    z['bull_break']=(c>H.shift())&(c.shift()<=H.shift())&(seq-i<=24)
    z['bear_break']=(c<L.shift())&(c.shift()>=L.shift())&(seq-j<=24)
    return z.astype(float)

def prepare_d():
    src=json.loads((DATA/'manifest.json').read_text())
    require(src['source']==digest(TRAIN/'5m.parquet'),'source D')
    dest=DEST
    dest.mkdir(parents=True,exist_ok=False)
    src.update(schema='BTC_CHART_D',code=digest(__file__),columns=BASE+VOL+ADDED)
    for tf in TF:
        path=DATA/(tf+'.parquet')
        require(digest(path)==src['blocks'][tf]['sha'],'C chart file')
        cols=['open','high','low','close','level_pivot_l','level_pivot_h']+['feature_'+j for j in BASE+VOL]+['raw_'+j for j in RAW]
        x=pd.read_parquet(path,columns=cols)
        require(x.index.max()<=pd.Timestamp('2022-01-01'),'D chronology')
        z=geometry(x)
        k=x.index.searchsorted(pd.Timestamp('2019-08-01'))
        np.testing.assert_allclose(geometry(x.iloc[:k]).values,z.iloc[:k].values,rtol=0,atol=0,equal_nan=True)
        for key in z:
            x['feature_'+key]=z[key]
            if key in RAW:
                x['raw_'+key]=np.expm1(z[key]) if key=='support_touch_count' else z[key]
        f=x[['feature_'+j for j in src['columns']]]
        stats=f.loc[(f.index>=pd.Timestamp('2018-04-01'))&(f.index<CUT-pd.Timedelta(hours=72))]
        mean=stats.mean()
        sd=stats.std().where(stats.std()>.00001,1.)
        require(np.isfinite(mean).all() and np.isfinite(sd).all(), 'D normalization')
        path=dest/path.name
        x.to_parquet(path,compression='zstd')
        src['blocks'][tf]=dict(sha=digest(path),n=len(x),prefix=int(k),mean=mean.tolist(),scale=sd.tolist(),
             hits={name:int(z[name].sum()) for name in FIG})
        print('D',tf,len(x),k,float(z.overlap.mean()),flush=True)
        del x,z,f,stats
    (dest/'manifest.json').write_text(json.dumps(src,allow_nan=False,sort_keys=True))

if __name__=='__main__':
    prepare_d()
