"""Audit at the native BTC action boundary. No changes to positions or rewards."""
from collections import Counter

import numpy as np
import pandas as pd

from .btc_inputs import SYMBOL, WINDOWS, require
from ..evaluation.critic_diagnostics import calibration_report, critic_reliability_verdict


def readiness(env, step, free, valid, held):
    """Structural opportunity at the next decision. Price and fee tests remain downstream."""
    cooldown = env.config['trading_rules'].get('cooldown', {})
    if held:
        minimum = int(cooldown.get('hold_min_steps', {}).get('5m', 6))
        return -1 if step - env._buy_step_by_asset[SYMBOL] >= minimum else 0
    wait = int(cooldown.get('wait_steps_post_sell', {}).get('5m', 6))
    elapsed = step - env._last_sell_step_by_asset.get(SYMBOL, -9999)
    return int(bool(free and valid and elapsed >= wait))


def decision_input(env, action, threshold):
    """Read the state actually presented to the actor before native execution."""
    pm = env.portfolio_manager
    now = env._bars.index[env._btc_i]
    state = env._last_observation
    portfolio = state['portfolio_state']
    releases = sorted(t + pd.Timedelta(hours=48) for t in pm.btc_credits
                      if t + pd.Timedelta(hours=48) > now)
    held = bool(pm.btc_active)
    if held:
        # If the deadline itself is missing, a 48 h fill cannot be verified.
        elapsed = (now - pm.positions[SYMBOL].opened_at).total_seconds()
        require(0 <= elapsed < 172800, 'unobservable 48h deadline across TRAIN gap')
    free = 3 - len(releases) - int(held)
    waits = [(t-now).total_seconds()/172800 for t in releases]
    tier = env.config['capital_tiers'].index(env._locked_tier)
    plan = env.system_one.cache[0][0]
    age = (now-plan).total_seconds()/3600.
    valid = 0 <= age <= 72
    expected = [float(i == tier) for i in range(5)] + [free/3, *waits,
                *([0.]*(3-len(waits))), float(valid), min(1., age/72), env._arena_score]
    require(0 <= free <= 3 and held == env._btc_open and age >= 0 and
            valid == env._btc_valid and np.allclose(portfolio[20:], expected, atol=1e-6),
            'observation vs ledger')
    require(np.allclose(state['s1_plan_scores'], env.system_one.cache[1] if valid else 0.),
            'S1 observation vs cached plan')
    require(set(env._btc_closes) == set(WINDOWS) and
            all(t <= now for t in env._btc_closes.values()), 'future or missing candle')
    ready = readiness(env, env.current_step, free, valid, held)
    require(portfolio[6] == int(held) and portfolio[9] == ready and
            np.isclose(portfolio[1], min(10.,env._btc_previous_equity/20.5)) and
            np.isclose(portfolio[3], 1.-pm.cash/env._btc_previous_equity, atol=1e-6),
            'financial state drift')
    require(env.dbe._oracle_asof == now.normalize()-pd.Timedelta(days=1), 'Oracle date')
    signals = np.asarray(action).reshape(-1)
    require(signals.size == 5 and np.isfinite(signals).all() and
            np.all(np.abs(signals) <= 1) and 0 <= threshold < 1, 'action bounds')
    before = dict(held=held, credits=free, readiness=ready,
                  oracle_asof=env.dbe._oracle_asof.isoformat(),
                  gap_minutes=int((now-env._btc_closes['5m']).total_seconds()/60),
                  win_rate=float(portfolio[7]), profit_factor_norm=float(portfolio[8]), releases=[t.isoformat() for t in releases],
                  cash=float(pm.cash), equity=float(env._btc_previous_equity), tier=tier,
                  plan_time=plan.isoformat(), valid=bool(valid), age_hours=age,
                  plan_scores=state['s1_plan_scores'].tolist(),
                  hmm=state['context_vector'][3:6].tolist(),
                  macro=state['context_vector'][14:].tolist(), arena=float(env._arena_score),
                  closes={tf:t.isoformat() for tf,t in env._btc_closes.items()})
    if hasattr(env,'chart_store'):
        import hashlib
        before['charts']=env._chart_times
        before['chart_hash']=hashlib.sha256(state['chart_features'].tobytes()).hexdigest()
    env._btc_counters = Counter(env.rejection_reasons)
    env._btc_record = dict(before=before, signal=signals.tolist(), threshold=float(threshold),
                           decision_time=now.isoformat(), episode_start=env.current_step == 1)


def outcome(before, requested, executed, reasons):
    require(requested in (0, 1, 2) and executed in (0, requested), 'intent vs fill')
    if executed:
        require((executed == 2 and before['held']) or
                (executed == 1 and not before['held'] and before['credits'] and before['valid']),
                'structurally invalid trade')
        require(before.get('readiness',1 if executed == 1 else -1)==(1 if executed == 1 else -1),
                'execution outside readiness')
        require(not reasons, 'rejection on executed trade')
        return 'buy' if executed == 1 else 'sell'
    if not requested:
        return 'hold' if before['held'] else 'wait'
    if requested == 2 and not before['held']:
        return 'sell_flat'
    if requested == 1:
        if before['held']:
            return 'buy_open'
        if not before['valid']:
            return 'stale_plan'
        if not before['credits']:
            return 'no_credit'
    require(bool(reasons), 'unexplained unfilled action')
    return '+'.join(sorted(reasons))


def complete(env, row):
    data = env._btc_record
    require(row['timestamp'] == data['decision_time'], 'decision/execution clock')
    raw, thr = data['signal'][0], data['threshold']
    require(row['requested'] == (1 if raw > thr else 2 if raw < -thr else 0), 'intent drift')
    counts = Counter(env.rejection_reasons) - env._btc_counters
    data['vetoes'] = dict(counts)
    data['outcome'] = outcome(data['before'], row['requested'], row['executed'], counts)
    row.update(data)


def policy_step(row, context):
    """Record unbounded gSDE samples separately from what Gym received."""
    raw = np.asarray(context['actions'][0]).reshape(-1)
    clipped = np.asarray(context['clipped_actions'][0]).reshape(-1)
    require(raw.size == 5 and np.isfinite(raw).all() and np.allclose(clipped, row['signal'])
            and np.allclose(np.clip(raw,-1.,1.), clipped), 'PPO action handoff')
    row['policy_raw'] = raw.tolist()
    row['value'] = float(context['values'].detach().cpu().item())
    row['log_prob'] = float(context['log_probs'].detach().cpu().item())
    require(np.isfinite([row['value'],row['log_prob']]).all(), 'nonfinite policy output')


def critic_window(buffer, rows):
    """Report the on-policy, bootstrapped GAE target. Never call it realised PnL."""
    values = np.asarray(buffer.values).reshape(-1)
    targets = np.asarray(buffer.returns).reshape(-1)
    require(len(values)==len(targets)==len(rows) and np.isfinite(targets).all() and
            np.isfinite(values).all() and np.allclose(values,[r['value'] for r in rows]),
            'critic alignment')
    diag = calibration_report(values, targets).as_dict()
    require(diag['n_dropped']==0, 'dropped critic samples')
    verdict = critic_reliability_verdict(diag)
    stats = {k: (float(v) if np.isfinite(v) else None)
             for k,v in diag.items() if k != 'bins' and not isinstance(v, (bool,np.bool_))}
    return dict(target='rollout_buffer.returns', status=verdict['status'], metrics=stats)


def qualify_noise(model, observations, *, calibrate=False):
    """Measure projected gSDE noise on scripted TRAIN observations before PPO.

    log_std parametrises the weights of a state-dependent noise matrix. Its
    exponential is NOT the standard deviation on any one action. Optional
    one-shot calibration targets the launcher's nominal exp(-0.5) per axis.
    Never apply to an existing checkpoint. No optimiser step or reward input.
    """
    import torch

    policy = model.policy
    require(model.use_sde and not policy.squash_output, 'expected clipped gSDE')
    require(len(observations) >= 10, 'missing observations for gSDE')
    if calibrate:
        require(model.num_timesteps == 0 and not policy.optimizer.state,
                'calibration only before first update')
    training = policy.training
    try:
        policy.set_training_mode(False)
        with torch.no_grad():
            batch = {k:np.stack([obs[k] for obs in observations]) for k in observations[0]}
            x = policy.obs_to_tensor(batch)[0]
            def measure():
                dist = policy.get_distribution(x).distribution
                sigma = dist.stddev
                mu = dist.mean
                require(sigma.shape == (len(observations),5) and
                        torch.isfinite(mu).all() and torch.isfinite(sigma).all(), 'gSDE shape')
                rms = sigma.square().mean(dim=0).sqrt()
                saturation = (dist.cdf(mu.new_tensor(-1.)) + 1. -
                              dist.cdf(mu.new_tensor(1.))).mean(dim=0)
                return mu.clone(), rms, saturation
            before, rms, clipped = measure()
            target = float(np.exp(-.5))
            result = dict(n=len(observations), calibrated=calibrate, rms=rms.tolist(),
                          clip_probability=clipped.tolist(), target=target)
            if calibrate:
                require(policy.log_std.ndim == 2 and policy.log_std.shape[-1] == 5 and
                        torch.all(rms > 1.e-2), 'degenerate gSDE noise')
                policy.log_std.add_(torch.log(target/rms))
                after, actual, clipped_after = measure()
                require(torch.allclose(before,after,atol=1.e-6) and
                        torch.allclose(actual,torch.full_like(rms,target),rtol=.01),
                        'gSDE mean drift or variance calibration failed')
                policy.reset_noise(1)
                result.update(calibrated_rms=actual.tolist(),
                              calibrated_clip_probability=clipped_after.tolist())
            return result
    finally:
        policy.set_training_mode(training)
