"""D3: no timing lookup, independent price/fee check, actor and critic diagnostics."""
import json
import numpy as np
import torch as th
from torch import nn
from .btc_inputs import require, digest
from .btc_barrier import ART, DEST, market, predict, economic_value, FEE, SLIP
from . import btc_barrier
from .btc_hierarchical import HierarchicalPolicy, JointDistribution, joint, LogUnits
from stable_baselines3.common.policies import MultiInputActorCriticPolicy


def room_test(sl,rr,room,known):
    """Net reward through the nearer of resistance and target must fund a net stop.
    Inputs are distances relative to the latest closed mid-price, not a future fill.
    """
    cost=(1+SLIP)*(1+FEE)/((1-SLIP)*(1-FEE))-1
    barrier=(1+room+cost)*(1-SLIP)*(1-FEE)/((1+SLIP)*(1+FEE))-1
    limit=(1+sl*rr)*(1-SLIP)*(1-FEE)/(1+FEE)-1
    risk=1-(1-sl)*(1-SLIP)*(1-FEE)/(1+FEE)
    return (limit>risk+1e-6) & ((known<.5) | (barrier>risk+1e-6))


def prepare(clock):
    artifact=json.loads((ART/'plan.json').read_text())
    require(artifact['source']==digest(btc_barrier.__file__) and
            artifact['chart']==digest(DEST/'manifest.json') and
            artifact['brier']<artifact['constant'] and artifact['last_label']<'2020',
            'plan calibration provenance')
    bars,x,sl,rr,room,sup,ok,impulse=market(clock)
    prob=predict(artifact,x)
    ev=economic_value(sl,rr,prob)
    # Store only current information. No labels in PPO. Slots 6,7 previously
    # carried clock bits. A D2 checkpoint cannot load this new observation.
    known=np.isfinite(room)
    a=np.column_stack([100*sl-3,(rr-2.25)/.75,room*10,known,np.isfinite(sup),ok,
                       impulse/3,ev*20,prob])
    a[~ok]=0.
    a=np.nan_to_num(a,nan=0.).clip(-1,1).astype('f4')
    require(np.isfinite(a).all() and np.allclose(a[ok,8:].sum(1),1.),'D3 plan')
    return a


def gate_receipt(env,sl,tp,fee):
    z=env._last_observation['chart_plan']
    require(abs(fee-2*(FEE+SLIP))<1e-9 and z[5]>.5 and
            abs(.03+.01*z[0]-sl)<1e-6 and abs(tp/sl-(2.25+.75*z[1]))<1e-5,
            'plan/execution divergence')
    # Independent scalar computation in execution units.
    paid=(1+SLIP)*(1+FEE)
    target=(1+SLIP)*(1+tp)
    if z[3]>.5:
        target=min(target,float(z[2])/10+paid/((1-SLIP)*(1-FEE)))
    proceeds=target*(1-SLIP)*(1-FEE)
    stopped=(1+SLIP)*(1-sl)*(1-SLIP)*(1-FEE)
    room=proceeds/paid-1
    risk=1-stopped/paid
    return dict(net_room=room,net_stop=risk,allowed=bool(room>risk+1e-6),
                tp_sl_timeout=z[8:].tolist(),estimated_edge=float(z[7]/20))


class MarketPolicy(HierarchicalPolicy):
    """A learned signed impulse prior replaces the three UTC price-independent offsets."""
    def _build(self,lr_schedule):
        MultiInputActorCriticPolicy._build(self,lr_schedule)
        require(not self.share_features_extractor and not self.use_sde and
                self.observation_space['chart_plan'].shape==(11,), 'D3 contract')
        self.action_dist=JointDistribution(5)
        # Scale: ATRs per closed 5m candle, modeled margin, open PnL/SL.
        self.response=nn.Parameter(th.tensor([[-5.6,2.4,1.,0.],[-5.6,-2.4,0.,-.6]]))
        self.optimizer.add_param_group({'params':[self.response]})
        with th.no_grad():
            self.action_net.bias.zero_()
            self.action_net.weight.mul_(20.)
            self.value_net.weight.mul_(.15)
        self.value_net=nn.Sequential(self.value_net,LogUnits())

    def decision_logits(self,pi,obs):
        raw=self.action_net(self.mlp_extractor.forward_actor(pi))
        z=obs['chart_plan']
        state=obs['portfolio_state']
        rel=(state[:,10]/state[:,13].clamp_min(.02)).clamp(-2.,2.)
        features=th.stack([th.ones_like(rel),3*z[:,6],z[:,7],rel],1)
        entry,exit_=(features@self.response.T).unbind(1)
        w,b,h,e,s=raw.unbind(1)
        return joint(th.stack((w,b+entry,h,e+exit_,s),1))


def report(rows,model):
    ready=[r for r in rows if r['before']['readiness']==1 and r['before']['valid']
           and r['before']['credits'] and r['plan'][5]>.5 and not r['before']['held']]
    able=[r for r in rows if r['legal'][1]]
    prior=lambda r:max(.01,min(.99,r['before']['hmm'][0]))>(1+.0044/(.03+.01*r['plan'][0]))/(3.25+.75*r['plan'][1])+1e-6
    deterministic=[r for r in able if r['deterministic_choice'] in (1,4)]
    def slot(r):
        t=r['timestamp']
        return '5m' if t[14:16]!='00' else ('4h' if int(t[11:13])%4==0 else '1h')
    return dict(rows=len(rows),ready=len(ready),eligible=len(able),net_room_blocked=len(ready)-len(able),
                old_hmm_blocked_same_plan=sum(not prior(r) for r in ready),
                opened_by_change=sum(not prior(r) for r in able),
                raw_intents_blocked=sum(r['unmasked_buy']>.5 and not r['legal'][1] for r in ready),
                sampled_entries=sum(r['entered'] for r in rows),deterministic_entries=len(deterministic),
                deterministic_exits=sum(r['deterministic_choice']==3 for r in rows),
                deterministic_slots={t:sum(slot(r)==t for r in deterministic) for t in ('5m','1h','4h')},
                response=model.policy.response.detach().cpu().tolist(),
                wins=sum(r.get('net',0)>0 for r in rows),commissions=sum(r['fee_delta'] for r in rows))
