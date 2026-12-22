"""D2. One actor, one joint likelihood. No action bypasses the portfolio."""
import math
import numpy as np
import torch as th
from torch import nn
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution
from stable_baselines3.common.policies import MultiInputActorCriticPolicy

from .btc_inputs import require
from .btc_masked import LegalPolicy, masks, WAIT, ENTER, ENTER_SMALL, HOLD, EXIT


def direction_mode(probs):
    # First choose whether to enter, then choose the most likely conditional size.
    # At equality leave the exposure unchanged.
    full, small = probs[:, ENTER], probs[:, ENTER_SMALL]
    enter = th.where(full >= small, ENTER, ENTER_SMALL)
    flat = th.where(full + small > probs[:, WAIT], enter, WAIT)
    held = th.where(probs[:, EXIT] > probs[:, HOLD], EXIT, HOLD)
    return th.where(probs[:, HOLD] + probs[:, EXIT] > 0, held, flat).long()


class JointDistribution(MaskableCategoricalDistribution):
    def mode(self):
        return direction_mode(self.distribution.probs)


def joint(raw):
    # Factor P(buy,size) = P(buy) * P(size|buy). Categorical log-prob,
    # entropy and PPO ratios are exact for the original five action codes.
    wait, buy, hold, sell, size = raw.unbind(1)
    return th.stack((wait, buy+nn.functional.logsigmoid(size), hold,
                     sell, buy+nn.functional.logsigmoid(-size)), dim=1)


class HierarchicalPolicy(LegalPolicy):
    def _build(self, lr_schedule):
        MultiInputActorCriticPolicy._build(self, lr_schedule)
        require(not self.share_features_extractor and not self.use_sde and
                self.observation_space['chart_plan'].shape == (8,), 'D2 observation schema')
        self.action_dist = JointDistribution(5)
        # Three learned log-odds offsets for timing, shared by the two sizes.
        # Only an initial prior, never a mask. At a fresh 4h close, initial
        # entry odds are neutral. Other times reflect a 48h planning horizon.
        self.timing = nn.Parameter(th.tensor([
            [-math.log(575.), -math.log(47.), 0.],
            [-math.log(575.), -math.log(47.), -math.log(11.)],
        ]))
        self.optimizer.add_param_group({'params':[self.timing]})
        with th.no_grad():
            self.action_net.bias.zero_()
            self.action_net.weight.mul_(20.)
            self.value_net.weight.mul_(.1)
        # Critic predicts in percentage units, converted back to log-equity
        # before SB3 bootstraps GAE. Parameter objects stay in the optimizer.
        self.value_net = nn.Sequential(self.value_net, LogUnits())

    def decision_logits(self, pi, obs):
        raw = self.action_net(self.mlp_extractor.forward_actor(pi))
        hour, four = obs['chart_plan'][:, 6:].unbind(1)
        slot = hour.long() + four.long()
        entry, exit_ = self.timing[:,slot]
        w,b,h,e,s = raw.unbind(1)
        return joint(th.stack((w,b+entry,h,e+exit_,s),dim=1))

    def logits(self, x):
        return self.decision_logits(self.pi_features_extractor(x),x)

    def masked(self, features, obs):
        logits = self.decision_logits(features,obs)
        dist = self.action_dist.proba_distribution(action_logits=logits)
        dist.apply_masking(masks(obs))
        return dist


class LogUnits(nn.Module):
    def forward(self,x):
        return x * .01


def actor_advantages(buf):
    """Normalize only genuine choices. Keep critic targets and rewards intact."""
    raw = buf.advantages.reshape(-1).copy()
    obs = {k:th.as_tensor(buf.observations[k][:,0]) for k in
           ('portfolio_state','chart_plan','context_vector')}
    legal = masks(obs).cpu().numpy()
    active = legal[:,ENTER] | legal[:,EXIT]
    result = np.zeros_like(raw)
    for decisions in (legal[:,ENTER], legal[:,EXIT]):
        subset = raw[decisions]
        if len(subset):
            center = subset.mean() if len(subset)>1 else 0.
            result[decisions] = (subset-center)/max(float(subset.std()),.001)
    require(np.isfinite(result).all() and np.all(result[~active]==0.),'invalid actor advantages')
    return result


def window_stats(rows):
    ready = [r for r in rows if not r['before']['held'] and r['before']['readiness']==1
             and r['before']['credits'] and r['before']['valid'] and r['plan'][5]>.5]
    eligible = [r for r in rows if r['legal'][ENTER]]
    require(len(eligible)<=len(ready),'eligibility drift')
    p = [r['probabilities'][ENTER]+r['probabilities'][ENTER_SMALL] for r in eligible]
    return dict(rows=len(rows), ready=len(ready), hmm_fee_blocked=len(ready)-len(eligible),
                eligible=len(p), mean_buy=float(np.mean(p)) if p else None,
                max_buy=max(p,default=None), expected_entries=sum(p),
                sampled_entries=sum(r['entered'] for r in rows),
                deterministic_entries=sum(r['deterministic_choice'] in (ENTER,ENTER_SMALL) for r in eligible),
                eligible_4h=sum(r['plan'][7]>.5 for r in eligible),
                only_one_action=sum(sum(r['legal'])==1 for r in rows),
                wins=sum(r.get('net',0.)>0 for r in rows),
                commissions=sum(r['fee_delta'] for r in rows))
