"""Causal price structure for completed BTC bars only. No fitting or orders."""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

FIB = (236, 382, 500, 618, 786)
OHLCV = ['open', 'high', 'low', 'close', 'volume']


def smma(x, n):
    out = x.astype(float).copy()
    out.iloc[:n] = np.nan
    if len(x) >= n:
        out.iloc[n-1] = x.iloc[:n].mean()
    return out.ewm(alpha=1/n,adjust=False).mean()


def structure(bars, hours):
    """Bars are indexed by close time. Never backdate confirmed pivots."""
    if not (bars.index.is_unique and bars.index.is_monotonic_increasing and hours in (1/12,1,4,24)):
        raise ValueError('invalid close clock')
    h,l,c = bars.high, bars.low, bars.close
    if bars[OHLCV].isna().any().any() or (l<=0).any() or (l>h).any():
        raise ValueError('invalid candle')
    z = pd.DataFrame(index=c.index)
    z['close'] = c
    mid = (h+l)/2
    z['jaw'],z['teeth'],z['lips'] = [smma(mid,n) for n in (13,8,5)]
    z['bull'] = (z.lips>z.teeth) & (z.teeth>z.jaw) & (z.jaw>z.jaw.shift())
    z['bear'] = (z.lips<z.teeth) & (z.teeth<z.jaw) & (z.jaw<z.jaw.shift())
    z['atr'] = smma(pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1),14)
    z['volume_ratio'] = bars.volume/bars.volume.shift().rolling(20).mean().replace(0,np.nan)
    z['mean'] = c.rolling(20).mean()
    z['upper'] = z['mean']+2*c.rolling(20).std(ddof=0)
    z['lower'] = 2*z['mean']-z.upper
    z['env_low'], z['env_high'] = z['mean']*.98,z['mean']*1.02
    # One-step GARCH(1,1) forecast. Fixed coefficients, no future fit.
    v = (.04**2)*hours/24
    r2 = np.log(c).diff().fillna(0).to_numpy()**2
    z['sigma'] = np.sqrt(lfilter([1.],[1.,-.90],.02*v+.08*r2,zi=[.90*v])[0])
    z['normal_vol'] = z.sigma.rolling(120).median()
    # Fractals with two closed bars on each side. Ignore ties and outside bars.
    hi = (h.shift(2)>h.shift(3).rolling(2).max()) & (h.shift(2)>h.rolling(2).max())
    lo = (l.shift(2)<l.shift(3).rolling(2).min()) & (l.shift(2)<l.rolling(2).min())
    z['pivot_h'] = h.shift(2).where(hi & ~lo)
    z['pivot_l'] = l.shift(2).where(lo & ~hi)
    z['support'] = z.pivot_l.ffill()
    z['resistance'] = z.pivot_h.ffill()
    ix = pd.Series(np.arange(len(z)),index=z.index)
    last_hi = ix.where(z.pivot_h.notna()).ffill()
    last_lo = ix.where(z.pivot_l.notna()).ffill()
    valid = z.resistance > z.support
    z['leg'] = np.where(valid,np.sign(last_hi-last_lo),0)
    for q in FIB:
        z['fib'+str(q)] = (z.support+(z.resistance-z.support)*
                           np.where(z.leg>0,1-q/1000,q/1000)).where(valid)
    prior = z.shift()
    z['retest'] = (l<=prior.support+.25*prior.atr) & (c>prior.support) & (c>bars.open)
    z['breakout'] = (c>prior.resistance) & (prior.close<=prior.resistance)
    z['fib_bounce'] = ((prior.leg==1) & (l<=prior.fib382) & (l>=prior.fib786) &
                       (c>=prior.fib500) & (c>bars.open))
    z['bb_return'] = (prior.close<prior.lower) & (c>=z.lower)
    z['envelope'] = (prior.close<prior.env_low) & (c>=z.env_low)
    z['pullback'] = (l<=prior['mean']) & (c>prior['mean'])
    z['high_volume'] = z.volume_ratio>1.25
    # Explicitly normalised Gann-inspired proxy. Slope fixed when pivot is known.
    age = ix-last_lo+2
    anchor_atr = z.atr.where(z.pivot_l.notna()).ffill()
    z['gann_line'] = z.support+age*anchor_atr/8
    z['gann'] = (c>z.gann_line) & age.isin([8,16,32])
    return z


def build_frames(bars):
    """Index source by 5m open. Exclude any incomplete aggregate, no filling."""
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError('5m clock')
    if not bars.index.equals(bars.index.floor('5min')):
        raise ValueError('off-grid bar')
    frames = {}
    for hours in (1/12,1,4,24):
        groups=bars.resample(f'{hours}h',label='right',closed='left')
        x = groups.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
        x = x.loc[groups.close.count()==hours*12]
        frames[hours]=pd.concat([x.drop(columns='close'),structure(x,hours)],axis=1)
    return frames


def snapshot(frames, decisions):
    """Latest known close, with an explicit per-timeframe freshness limit."""
    return {h:z.reindex(decisions,method='ffill',tolerance=pd.Timedelta(hours=h)-pd.Timedelta(seconds=1))
            for h,z in frames.items()}


def signals(views):
    h, f, d = (views[k] for k in (1,4,24))
    known = h.close.notna() & f.close.notna() & d.close.notna()
    s = lambda v: v.eq(True)
    trend = s(d.bull) & s(f.bull)
    quiet = (h.sigma<h.normal_vol) & (f.sigma<f.normal_vol)
    healthy = (f.sigma<1.5*f.normal_vol) & (h.sigma<1.5*h.normal_vol)
    z = pd.DataFrame(index=f.index)
    z['support'] = s(f.retest)
    z['breakout'] = s(f.breakout)
    z['fibonacci'] = s(f.fib_bounce)
    z['bollinger'] = s(h.bb_return) | s(f.bb_return)
    z['envelope'] = s(h.envelope) | s(f.envelope)
    z['alligator'] = trend
    z['volume'] = s(f.breakout) & s(f.high_volume)
    z['atr'] = s(f.breakout) & (f.atr/f.close<.03)
    z['garch'] = s(f.breakout) & healthy
    z['gann_proxy'] = s(f.gann)
    z['trend_pullback'] = trend & healthy & (s(h.pullback) | s(f.pullback) | z.envelope)
    z['range'] = ~s(f.bull) & ~s(f.bear) & ~s(d.bear) & quiet & s(h.bb_return)
    z['combined'] = ((trend & healthy & (s(h.pullback) | s(f.pullback) | z.envelope |
                      z.fibonacci | z.support | z.volume)) | z['range'])
    return z.where(known,False)
