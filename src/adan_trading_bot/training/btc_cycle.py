"""D4 – temporal credit and value calibration for the official strict BTC worker."""
import numpy as np
import torch as th
from torch import nn
from .btc_inputs import require, SYMBOL
from .btc_market import MarketPolicy, joint, FEE, SLIP

SCHEMA = 'btc32-v5-D4'
# Trainable log odds on eligible decisions. No clock or action override.
PRIOR = ((-5., 1.9, 1., 0.), (-6.9, -2.35, .70, -.35))
FLAT_LAMBDA = .97


def cycle_trace(gae, starts, closed, waiting, gamma, lam):
    """Change only the actor trace. Retain the bootstrap V(next), including
    the final SB3 bootstrap and any time-limit correction. A closure never
    receives the realised TD errors of the next position.
    """
    a = np.asarray(gae, dtype=np.float64).reshape(-1)
    starts, closed, waiting = [np.asarray(v, dtype=bool).reshape(-1)
                               for v in (starts, closed, waiting)]
    require(len(a) and a.shape == starts.shape == closed.shape == waiting.shape
            and np.isfinite(a).all(), 'invalid trace')
    out = a.copy()
    for t in range(len(a)-2, -1, -1):
        if starts[t+1]:
            continue
        delta = a[t] - gamma * lam * a[t+1]
        continuation = 0. if closed[t] else (FLAT_LAMBDA if waiting[t] else lam)
        out[t] = delta + gamma * continuation * out[t+1]
    require(np.isfinite(out).all(), 'nonfinite cycle trace')
    return out.astype(np.float32)


def position_context(env, p, close):
    """Reuse the five permanently empty second-position fields for BTC only.
    The high, mark, stop, entry and duration were known on this closed bar.
    """
    pm = env.portfolio_manager
    require(not np.any(p[15:20]), 'unexpected second position')
    if pm.btc_active:
        pos = pm.positions[SYMBOL]
        sl, tp = env._btc_sl, env._btc_tp
        elapsed = env.current_step - env._btc_entry + 1
        require(pos.is_open and sl > 0 and tp > 0 and 0 <= elapsed <= 576 and
                env._btc_high >= close > 0, 'position context')
        price = close / pos.entry_price
        # Entry price already includes entry slippage. No charges to the ledger.
        liquidation = price*(1-SLIP)*(1-FEE) - (1+FEE)
        giveback = (env._btc_high-close)/pos.entry_price
        p[15:20] = np.clip([(env._btc_high/pos.entry_price-1)/tp,
                            giveback/sl, liquidation/sl, elapsed/576.,
                            (price-1)/tp], -1., 1.)
        require(np.isfinite(p[15:20]).all(), 'invalid position observation')


class AdaptiveUnits(nn.Module):
    """Running scale of past rollout targets. Inference always returns log-equity."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', th.zeros(()))
        self.register_buffer('scale', th.tensor(.01))
        self.register_buffer('second', th.tensor(.0001))

    def forward(self, x):
        return x*self.scale + self.mean

    @th.no_grad()
    def calibrate(self, head, optimizer, returns):
        y = th.as_tensor(returns, device=self.mean.device, dtype=self.mean.dtype)
        require(y.numel()>1 and th.isfinite(y).all().item(), 'invalid value targets')
        mu = self.mean.lerp(y.mean(), .10)
        second = self.second.lerp(y.square().mean(), .10)
        sigma = (second-mu.square()).clamp(.006**2, .05**2).sqrt()
        # PopArt compensation keeps every unnormalised forecast unchanged.
        ratio = self.scale/sigma
        head.weight.mul_(ratio)
        head.bias.mul_(ratio).add_((self.mean-mu)/sigma)
        for p in (head.weight,head.bias):
            state = optimizer.state.get(p,{})
            for k, factor in (('exp_avg',ratio), ('exp_avg_sq',ratio.square()),
                              ('max_exp_avg_sq',ratio.square())):
                if k in state:
                    state[k].mul_(factor)
        self.mean.copy_(mu)
        self.scale.copy_(sigma)
        self.second.copy_(second)
        return float(sigma)


class CyclePolicy(MarketPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net[1] = AdaptiveUnits()
        with th.no_grad():
            self.response.copy_(self.response.new_tensor(PRIOR))
        self.register_buffer('base_response', self.response.detach().clone())

    def coefficients(self):
        # A residual in log-odds units, with a larger effective learning rate
        # for this small matrix than for the backbone.
        return self.base_response + 5*(self.response-self.base_response)

    def decision_logits(self, pi, obs):
        w,b,h,e,s = self.action_net(self.mlp_extractor.forward_actor(pi)).unbind(1)
        z, p = obs['chart_plan'], obs['portfolio_state']
        impulse = 3*z[:,6]
        one = th.ones_like(impulse)
        entry, exit_ = self.coefficients().unbind(0)
        buy = th.stack([one,impulse,z[:,7],z[:,2]*z[:,3]],1) @ entry
        sell = th.stack([one,impulse,p[:,16],p[:,17]],1) @ exit_
        return joint(th.stack((w,b+buy,h,e+sell,s),1))


def prepare_update(model, rows):
    """Called after the original on-policy critic verdict, before PPO.train."""
    buf, policy = model.rollout_buffer, model.policy
    require(buf.n_envs == 1 and len(rows)==buf.buffer_size, 'cycle rollout')
    raw = buf.advantages[:,0].copy()
    unchanged = buf.returns.copy()
    closed = [r['closed'] for r in rows]
    waiting = [r['choice']==0 for r in rows]
    traced = cycle_trace(raw, buf.episode_starts, closed, waiting, model.gamma, model.gae_lambda)
    # actor_advantages will normalize this only over actual legal alternatives.
    buf.advantages[:,0] = traced
    for r,v,a,p in zip(rows,raw,traced,buf.observations['portfolio_state'][:,0]):
        r.update(full_gae=float(v),cycle_trace=float(a),position_context=p[15:20].tolist())
    units = policy.value_net[1]
    head = policy.value_net[0]
    old_w,old_b = [p.detach()*units.scale for p in (head.weight,head.bias)]
    old_b = old_b + units.mean
    scale = units.calibrate(head,policy.optimizer,buf.returns)
    require(th.allclose(old_w,head.weight*units.scale,atol=1e-7) and
            th.allclose(old_b,head.bias*units.scale+units.mean,atol=1e-7) and
            np.array_equal(unchanged,buf.returns),'value calibration drift')
    # SB3 computes MSE in log-equity units. Convert the loss to squared
    # standardized error without changing rollout values or the gate target.
    model.vf_coef = .02/(scale*scale)
    return dict(closures=sum(closed),flat_lambda=FLAT_LAMBDA,
                value_scale=scale,value_mean=float(units.mean),vf_coef=model.vf_coef,
                delta_rms=float(np.sqrt(np.mean((raw-traced)**2))))


def isolated_auxiliary(model):
    """Predict realised absolute move, high and low excursions, and Arena.
    Detached features keep this diagnostic objective out of both PPO trunks.
    """
    batch, policy = model.rollout_buffer, model.policy
    fe = policy.pi_features_extractor
    y = th.as_tensor(batch.market_targets, dtype=th.float32, device=model.device)
    require(y.shape==(batch.buffer_size,5) and th.isfinite(y).all().item(), 'cycle target')
    # Include all closures, even when there are few of them.
    idx = th.randperm(len(y),device=y.device)[:250]
    idx = th.unique(th.cat([idx, th.where(y[:,4]>.5)[0]]))
    obs = {k:th.as_tensor(v,device=y.device)[idx] for k,v in batch.observations.items()}
    was_training = fe.training
    try:
        fe.eval()
        with th.no_grad():
            embedding = fe(obs)
    finally:
        fe.train(was_training)
    pred = fe.forward_predictor(embedding.detach())
    t = y[idx]
    targets = th.stack([t[:,0].abs(),t[:,1].clamp_min(0),(-t[:,2]).clamp_min(0)],1)
    loss = nn.functional.smooth_l1_loss(pred[:,:3], targets)
    loss = loss + ((pred[:,3]-t[:,3]).square()*t[:,4]).sum()/t[:,4].sum().clamp_min(1)
    require(th.isfinite(loss).item(), 'invalid isolated auxiliary')
    opt = policy.optimizer
    opt.zero_grad(set_to_none=True)
    (model.aux_loss_coef*loss).backward()
    allowed = set(fe.forward_predictor.parameters())
    require(all(p.grad is None for p in policy.parameters() if p not in allowed),
            'auxiliary trunk leakage')
    norm = th.nn.utils.clip_grad_norm_(allowed,model.max_grad_norm,error_if_nonfinite=True)
    require(norm.item()>0, 'detached auxiliary head')
    opt.step()
    model._aux_loss_history.append(loss.item())
