"""TRAIN-only calendar and safety checks for the strict single-worker PPO."""
from collections import deque
import json
import math
import pandas as pd
from .btc_inputs import require, digest


def period(number):
    # Alternate years for each calendar month, without selecting by performance.
    year = 2020 + number % 2
    month = (number // 2) % 12 + 1
    start = pd.Timestamp(year, month, 1)
    return start, start + pd.offsets.MonthBegin(1)


def reset_clock(env):
    number = len(env._btc_history)
    start, end = period(number)
    idx = env._bars.index
    env._btc_initial = max(env._btc_initial, int(idx.searchsorted(start)))
    env._btc_boundary = int(idx.searchsorted(end))
    require(start <= idx[env._btc_initial] < end and env._btc_initial < env._btc_boundary,
            'missing TRAIN month')
    print('TRAIN_MONTH', number, str(start.date()), str(end.date()), flush=True)


class Rolling:
    """One close per risk check. Five completed rollouts per behavioural window."""
    def __init__(self):
        self.blocks = deque(maxlen=5)
        self.chain = self.peak = 20.5
        self.max_dd = self.fees = 0.
        self.trades = self.count = 0
        self.last = None

    def mark(self, r):
        self.count += 1
        self.chain *= r['equity']/r['before']['equity']
        self.peak = max(self.chain, self.peak)
        dd = 1 - self.chain/self.peak
        self.max_dd = max(self.max_dd, dd)
        self.fees += r['fee_delta']
        self.trades += int(r['closed'])
        require(math.isfinite(self.chain) and self.chain > 0, 'invalid linked equity')
        r.update(linked_equity=self.chain, linked_dd=dd,
                 linked_max_dd=self.max_dd, cumulative_fees=self.fees,
                 cumulative_closes=self.trades)
        if r['risk_terminal']:
            return 'capital stop'
        if max(dd, r['drawdown']) >= .20 - 1e-12:
            return '20 pct risk stop'
        return None

    def observe(self, rows, diag):
        require(len(rows)==1000, 'incomplete rolling block')
        def counts(idx, actions):
            eligible = [r for r in rows if r['legal'][idx]]
            mass = sum(sum(r['probabilities'][j] for j in actions) for r in eligible)
            require(math.isfinite(mass) and 0 <= mass <= len(eligible)+1e-4, 'action mass')
            return (len(eligible), mass, sum(r['choice'] in actions for r in eligible),
                    sum(r['deterministic_choice'] in actions for r in eligible))
        self.blocks.append((counts(1,(1,4)),counts(3,(3,)),diag['status'],
                            max(r['linked_dd'] for r in rows)))
        stop, warnings = [], []
        full = len(self.blocks)==5
        result = dict(end=self.count, bars=len(self.blocks)*1000, stop=stop, warnings=warnings)
        for k,label in enumerate(('entry','exit')):
            n, expected, sampled, modes = map(sum,zip(*(block[k] for block in self.blocks)))
            result[label]=dict(eligible=n, expected=expected, sampled=sampled, deterministic=modes)
            if not full or n < (100 if k==0 else 500):
                continue
            if not modes:
                warnings.append('no deterministic '+label)
            # One sampled action is not a mandate. Use two independent symptoms
            # of collapse: effectively absent mass or absent fills despite mass.
            if sampled == 0 and (expected < 1 or expected >= 5):
                stop.append('absent '+label+' mass' if expected < 1 else 'unsampled '+label)
        result['failed_critic_blocks']=sum(b[2]=='FAIL' for b in self.blocks)
        result['window_dd']=max(b[3] for b in self.blocks)
        if full and result['failed_critic_blocks']==5 and result['window_dd']>.10:
            stop.append('critic failure and drawdown')
        self.last = result
        return result


def risk_record(folder, model, rows, reason):
    """Preserve partial evidence without representing it as an optimized rollout."""
    path=folder/('stop_%06d'%model.num_timesteps)
    path.mkdir()
    with (path/'ledger.jsonl').open('x') as out:
        for row in rows:
            out.write(json.dumps(row,allow_nan=False,default=str)+'\n')
    model.save(str(path/'model.zip'))
    info=dict(stop=True,safety=[reason],steps=model.num_timesteps,partial=True,
              completed_updates=model._n_updates, last=rows[-1],
              checkpoint=digest(path/'model.zip'),ledger_sha256=digest(path/'ledger.jsonl'))
    with (path/'stop.json').open('x') as out:
        json.dump(info,out,allow_nan=False,default=str)
    raise RuntimeError('ADAN BTC STOP | '+reason+' at '+str(model.num_timesteps))
