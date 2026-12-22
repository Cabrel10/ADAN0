"""Offline diagnostics on D3 TRAIN states only. Does not simulate a D4 portfolio."""
import json
from pathlib import Path
import numpy as np
from adan_trading_bot.training.btc_inputs import ROOT, digest, require
from adan_trading_bot.training.btc_cycle import PRIOR, cycle_trace


def load_rows(path):
    rows = []
    for f in sorted(path.glob('step_*/gate.json')):
        gate = json.loads(f.read_text())
        if not gate['steps']:
            continue
        require(gate['observation_schema']=='btc32-v4-D3' and gate['episodes']==0
                and digest(f.parent/'ledger.jsonl')==gate['ledger_sha256']
                and digest(f.parent/'model.zip')==gate['checkpoint'], 'D3 provenance')
        with (f.parent/'ledger.jsonl').open() as ledger:
            rows.extend(map(json.loads, ledger))
        require(len(rows)==gate['steps'], 'missing rows')
    require(len(rows)==25000 and all(r['timestamp'][:4]=='2020' for r in rows), 'D3 scope')
    return rows


def evaluate(rows):
    # Only compare intents on exactly the same historically eligible states.
    eligible = [r for r in rows if r['legal'][1]]
    impulse = np.array([3*r['plan'][6] for r in eligible])
    edge = np.array([r['plan'][7] for r in eligible])
    def intent(bias, slope):
        prob = 1/(1+np.exp(-(bias+slope*impulse+edge)))
        return dict(expected=float(prob.sum()),median=float(np.median(prob)),
                    share_big_moves=float(prob[impulse>2].sum()/prob.sum()))
    obs = []
    for i in range(0,len(rows),1000):
        s = rows[i:i+1000]
        raw = np.array([r['gae_advantage'] for r in s])
        trace = cycle_trace(raw, [r['episode_start'] for r in s], [r['closed'] for r in s],
                            [r['choice']==0 for r in s], .999,.999)
        # Compare the trace before centering on cycles wholly inside this rollout.
        start = None
        for t,r in enumerate(s):
            if r['entered']:
                start = t
            if r['closed'] and start is not None:
                obs.append((r['net'],raw[start],trace[start]))
                start = None
    pnl, full, truncated = np.asarray(obs).T
    def score(v):
        return dict(agreement=int(((pnl>0)==(v>0)).sum()),
                    correlation=float(np.corrcoef(pnl,v)[0,1]))
    exits = [r for r in rows if r['closed']]
    fee = sum(r['trade_fees'] for r in exits)
    net = sum(r['net'] for r in exits)
    require(abs(net-rows[-1]['equity']+rows[0]['before']['equity'])<1e-7,'D3 settlement')
    return dict(states=len(rows),eligible=len(eligible),D3_prior=intent(-5.6,2.4),
                D4_prior=intent(*PRIOR[0][:2]),closed=len(exits),gross=net+fee,fees=fee,net=net,
                full_cycles=len(obs),full_gae=score(full),cycle_trace=score(truncated))


if __name__=='__main__':
    rows=load_rows(ROOT.parent/'integration-btc-D3/reports/btc-D3-01')
    print(json.dumps({'train_first':evaluate(rows[:20000]),
                      'train_last':evaluate(rows[20000:])},indent=2,allow_nan=False))
