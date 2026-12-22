"""D: one masked actor. The only accounting path remains MultiAssetChunkedEnv."""
import gymnasium as gym
import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from .btc_inputs import require, DURATIONS

WAIT, ENTER, HOLD, EXIT, ENTER_SMALL = range(5)
def chart_plan(env,now):
    # Two alternative sizes, same structural stop and target. HMM remains a veto.
    store=env.chart_store
    data=[]
    for tf in ('1h','4h'):
        j=store.lookup[tf][env._btc_i-store.start]
        if now-store.ts[tf][j]>=DURATIONS[tf]:
            continue
        support,resistance,atr,sigma=store.levels[tf][j]
        data.append((support*atr,resistance*atr,atr,sigma))
    if not data:
        return np.array([0.,0.,0.,0.,0.,0.],np.float32)
    sup,res,atr,sigma=data[-1]
    # Use the 4h anchor if present, otherwise 1h. Only known levels enter pricing.
    if not np.isfinite(sup):
        sup=data[0][0]
    if not np.isfinite(res):
        res=data[0][1]
    stop=np.clip(max(sup+.3*atr if np.isfinite(sup) else 0.,atr,2*sigma),.02,.04)
    rr=np.clip((res-.15*atr)/stop if np.isfinite(res) else 2.,1.5,3.)
    # Flag a nearby barrier instead of pretending a clamped TP is that resistance.
    room=(res-.0044) if np.isfinite(res) else 0.
    return np.array([100*stop-3,(rr-2.25)/.75,np.clip(room*10,-1,1),float(np.isfinite(res)),
                    float(np.isfinite(sup)),1.],np.float32)

def masks(obs):
    p=obs['portfolio_state']
    plan=obs['chart_plan']
    held=p[:,6]>.5
    ready=p[:,9]
    sl=.03+.01*plan[:,0]
    rr=2.25+.75*plan[:,1]
    prior=obs['context_vector'][:,3].clamp(.01,.99)
    if plan.shape[1]==11:
        from .btc_market import room_test
        clear=room_test(sl.double(),rr.double(),plan[:,2].double()/10,plan[:,3])
    else:
        clear=prior>(1+.0044/sl)/(1+rr)+1e-6
    buy=(~held)&(ready>.5)&(p[:,25]>0)&(p[:,29]>.5)&(plan[:,5]>.5)&clear
    sell=held&(ready<-.5)
    return th.stack((~held,buy,held,sell,buy),1)

def command(action,plan):
    return np.array([1 if action in (ENTER,ENTER_SMALL) else -1 if action==EXIT else 0,
        1 if action==ENTER else -1,-1,plan[0],plan[1]],np.float32)

class LegalActions(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        self.action_space=gym.spaces.Discrete(5)
    def step(self,action):
        a=int(action)
        x=self.env._last_observation
        legal=masks({k:th.as_tensor(x[k])[None] for k in ('portfolio_state','chart_plan','context_vector')})[0]
        require(self.action_space.contains(a) and legal[a].item(),'blocked policy intention')
        y,r,term,trunc,info=self.env.step(command(a,x['chart_plan']))
        row=info['btc']
        require(row['requested']==[0,1,0,2,1][a],'native direction mismatch')
        require(row['outcome'] not in ('sell_flat','no_credit','buy_open','stale_plan','fee_gate',
                                        'cooldown_wait','cooldown_hold_min'),'mask versus gate')
        row.update(choice=a,legal=legal.tolist(),plan=x['chart_plan'].tolist())
        return y,r,term,trunc,info

class LegalPolicy(MultiInputActorCriticPolicy):
    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        require(not self.share_features_extractor and not self.use_sde,'D actor/critic')
        self.action_dist=MaskableCategoricalDistribution(5)
        # A neutral prior avoids 5m coin-flip churn. No holding-time bonus.
        with th.no_grad():
            self.action_net.bias.copy_(self.action_net.bias.new_tensor([0.,-5.5,0.,-5.,-5.5]))
            self.value_net.weight.mul_(.01)

    def logits(self,x):
        f=self.extract_features(x)[0]
        return self.action_net(self.mlp_extractor.forward_actor(f))

    def masked(self,features,obs):
        logits=self.action_net(self.mlp_extractor.forward_actor(features))
        dist=self.action_dist.proba_distribution(action_logits=logits)
        dist.apply_masking(masks(obs))
        return dist

    def forward(self,obs,deterministic=False):
        pi,vf=self.extract_features(obs)
        dist=self.masked(pi,obs)
        action=dist.get_actions(deterministic=deterministic)
        value=self.value_net(self.mlp_extractor.forward_critic(vf))
        return action.reshape(-1),value,dist.log_prob(action)

    def get_distribution(self,obs):
        return self.masked(self.pi_features_extractor(obs),obs)

    def evaluate_actions(self,obs,actions):
        pi,vf=self.extract_features(obs)
        dist=self.masked(pi,obs)
        a=actions.long().flatten()
        require(masks(obs).gather(1,a[:,None]).all().item(),'rollout mask mismatch')
        return self.value_net(self.mlp_extractor.forward_critic(vf)),dist.log_prob(a),dist.entropy()

def trial(model,samples):
    policy=model.policy
    policy.set_training_mode(False)
    with th.no_grad():
        x=policy.obs_to_tensor({k:np.stack([s[k] for s in samples]) for k in samples[0]})[0]
        mask=masks(x)
        probs=policy.get_distribution(x).distribution.probs.clone()
        require((probs[~mask]==0).all() and th.isfinite(probs).all(),'illegal mass')
        require(mask[:,1].any() and mask[:,3].any(),'missing legal choice')
        action,v,lp=policy(x)
        value,again,_=policy.evaluate_actions(x,action)
        th.testing.assert_close(again,lp)
        th.testing.assert_close(value,v)
        return dict(n=len(samples),legal=mask.sum(0).tolist(),
                    illegal_mass=probs[~mask].sum().item(),average=probs.mean(0).tolist())

def auxiliary(model):
    """Use only outcomes observed after the decision. No next-bar data in inference."""
    batch=model.rollout_buffer
    fe=model.policy.pi_features_extractor
    target=th.as_tensor(batch.market_targets,dtype=th.float32,device=model.device)
    require(target.shape==(batch.buffer_size,5),'market target shape')
    # SB3 flattens observations in env-major order. Only one env is allowed.
    obs={k:th.as_tensor(v,device=model.device) for k,v in batch.observations.items()}
    index=th.randperm(batch.buffer_size,device=model.device)[:250]
    fe({k:v[index] for k,v in obs.items()})
    pred=fe._last_aux_prediction
    t=target[index]
    term=nn.functional.smooth_l1_loss(pred[:,:3],t[:,:3])
    loss=term+((pred[:,3]-t[:,3]).square()*t[:,4]).sum()/t[:,4].sum().clamp_min(1)
    require(th.isfinite(loss).item(),'invalid independent auxiliary')
    optim=model.policy.optimizer
    optim.zero_grad(set_to_none=True)
    (model.aux_loss_coef*loss).backward()
    require(all(p.grad is None for p in model.policy.vf_features_extractor.parameters()),'critic leaked into auxiliary')
    th.nn.utils.clip_grad_norm_(fe.parameters(),model.max_grad_norm,error_if_nonfinite=True)
    optim.step()
    model._aux_loss_history.append(loss.item())

