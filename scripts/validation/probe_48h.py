"""48h VAL diagnostic only. No optimizer step, checkpoint load, or live adapter."""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = ROOT/'reports/adan_v3/bridge48'
sys.path.insert(0,str(ROOT/'scripts/validation'))
from v3_source import BRIDGE as SOURCE, prepare_bridge as prepare, verify_windows, ARCH_REV, ARCH_PATHS
from v3_source import CONTRACT48
if CONTRACT48:
    OUT = SOURCE.parent
status = dict(training=False,live=False,policy='random seed 1729',split='val',chunk=1,
              optimizer_step=False,horizon_hours=48,
              started=datetime.now(timezone.utc).isoformat())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_source_digest():
    files = sorted((SOURCE/'src').rglob("*.py"))
    files.extend([
        SOURCE/'config/config.yaml',
        SOURCE/'scripts/training/run_ppo_train.py',
    ])
    digest = hashlib.sha256()
    for path in sorted(set(files)):
        relative = path.relative_to(SOURCE).as_posix().encode()
        digest.update(relative)
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return {"file_count": len(set(files)), "sha256": digest.hexdigest()}


def load(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def require(condition,reason):
    if not condition:
        raise RuntimeError(reason)


def measure_logit_delta(policy, obs, key, replacements):
    import numpy as np
    import torch

    baseline_tensor, _ = policy.obs_to_tensor(obs)
    with torch.no_grad():
        baseline = policy.get_distribution(baseline_tensor).distributions[0].logits
    changed = dict(obs)
    changed[key] = np.asarray(replacements, dtype=np.float32)
    changed_tensor, _ = policy.obs_to_tensor(changed)
    with torch.no_grad():
        perturbed = policy.get_distribution(changed_tensor).distributions[0].logits
    return float((baseline - perturbed).abs().max().cpu())


def module_versions():
    modules = {
        "torch": ("torch", "torch"),
        "gymnasium": ("gymnasium", "gymnasium"),
        "stable_baselines3": ("stable_baselines3", "stable-baselines3"),
        "sb3_contrib": ("sb3_contrib", "sb3-contrib"),
        "pandas": ("pandas", "pandas"),
        "pyarrow": ("pyarrow", "pyarrow"),
        "yaml": ("yaml", "PyYAML"),
        "pandas_ta": ("pandas_ta", "pandas-ta"),
    }
    versions = {}
    for key, (module_name, distribution_name) in modules.items():
        module = importlib.import_module(module_name)
        try:
            version = importlib.metadata.version(distribution_name)
        except importlib.metadata.PackageNotFoundError:
            version = getattr(module, "__version__", "unknown")
        versions[key] = version
    return versions


def oracle_causality_probe(dbe):
    import numpy as np
    import pandas as pd

    macro = getattr(dbe, "_macro_df", None)
    timestamp = getattr(dbe, "_current_timestamp", None)
    if macro is None or timestamp is None:
        return {"status": "unavailable", "reason": "macro data or timestamp missing"}
    cutoff = pd.Timestamp(timestamp).tz_localize(None).normalize() - pd.Timedelta(days=1)
    future = macro.index > cutoff
    if not bool(np.any(future)):
        return {"status": "unavailable", "reason": "no future rows available to perturb"}

    original = dbe._macro_df
    baseline = dbe._build_oracle_features()
    if baseline is None:
        return {"status": "unavailable", "reason": "oracle features unavailable"}
    altered = original.copy(deep=True)
    numeric = altered.select_dtypes(include=[np.number]).columns
    altered.loc[future, numeric] = altered.loc[future, numeric] * 1_000_000.0 + 1_000_000.0
    try:
        dbe._macro_df = altered
        after = dbe._build_oracle_features()
    finally:
        dbe._macro_df = original
    unchanged = after is not None and np.array_equal(
        np.nan_to_num(baseline, nan=0.0),
        np.nan_to_num(after, nan=0.0),
    )
    return {
        "status": "pass" if unchanged else "fail",
        "cutoff_inclusive": cutoff.isoformat(),
        "future_rows_perturbed": int(np.count_nonzero(future)),
    }


def dbe_constraint_probe(dbe):
    original_regime = getattr(dbe, "current_regime", "sideways")
    scenarios = dbe.config.get("dbe", {}).get("regime_parameters", {})
    # Exercise the unmodified DBE even if it was passed a configuration subtree.
    nested = bool(scenarios)
    if not nested:
        scenarios = dbe.config.get("regime_parameters", {})
    outputs = {}
    try:
        for regime in sorted(scenarios):
            dbe.current_regime = regime
            result = dbe.compute_dynamic_modulation()
            outputs[regime] = {
                key: float(result[key])
                for key in ("sl_pct", "tp_pct", "position_size_pct")
                if key in result
            }
    finally:
        dbe.current_regime = original_regime
    fields = ("sl_pct", "tp_pct", "position_size_pct")
    spreads = {
        key: max((row.get(key, 0.0) for row in outputs.values()), default=0.0)
        - min((row.get(key, 0.0) for row in outputs.values()), default=0.0)
        for key in fields
    }
    return {
        "by_regime": outputs, "nested_config": nested,
        "absolute_spread": spreads,
        "influence_observed": any(value > 0.0 for value in spreads.values()),
    }


def main():
    import numpy as np
    status["phase"]="data"
    status["frozen_source_files_verified"] = prepare()
    status["provenance"] = {
        "diagnostic": str(Path(__file__).resolve()),
        "diagnostic_sha256": sha(Path(__file__).resolve()),
        "source_root": str(SOURCE.resolve()),
        "architecture_revision": ARCH_REV, "architecture_paths": ARCH_PATHS,
        "source_revision": __import__("v3_source").REV,
        "source_config_sha256": sha(SOURCE/'config/config.yaml'),
        "runner_sha256": sha(SOURCE/'scripts/training/run_ppo_train.py'),
        "extractor_sha256": sha(SOURCE/'src/adan_trading_bot/agent/feature_extractors.py'),
        "hourly_wrapper_sha256": sha(SOURCE/'src/adan_trading_bot/environment/hourly_decision_wrapper.py'),
        "source_tree": frozen_source_digest(),
    }
    window_report=verify_windows()
    status["market_data_sha256"] = window_report["files"]
    w=window_report["windows"][1]
    m=json.loads((ROOT/'reports/adan_v3/sweep_v3_val.json').read_text())['manifest']
    scores=ROOT/'data/s1_scores/s1_val_s2718.npz'
    require(sha(scores)==m['s1_scores_sha256'] and sha(SOURCE/'config/config.yaml')==m['config_sha256'],'input digest')
    status["s1_scores_sha256"] = sha(scores)
    status["sweep_manifest_sha256"] = sha(ROOT/'reports/adan_v3/sweep_v3_val.json')
    with np.load(scores,allow_pickle=False) as s:
        ts,values=s['ts_ns'],s['scores']
    require(values.shape==(len(ts),6) and np.isfinite(values).all() and
            (values.std(axis=0)>0).all() and (np.diff(ts)>0).all(),'scores')
    import pandas as pd
    market=pd.read_parquet(SOURCE/'data/processed/indicators/val/BTCUSDT/5m.parquet',columns=['timestamp'])
    times=pd.DatetimeIndex(market['timestamp'] if 'timestamp' in market else market.index).as_unit('ns').asi8
    bar=int(times[w['start']])
    i=int(ts.searchsorted(bar,side='right'))-1
    require(i>=0 and ts[i]<=bar,'no causal S1')
    status.update(scores=len(ts),bar_ns=bar,score_ns=int(ts[i]),age_minutes=(bar-int(ts[i]))/60e9)
    status["phase"]="dependencies"
    packages=['torch','gymnasium','stable_baselines3','sb3_contrib','pandas','pyarrow','yaml','pandas_ta']
    status['missing']=[p for p in packages if importlib.util.find_spec(p) is None]
    require(not status["missing"],'missing dependencies')
    status["dependency_versions"] = module_versions()
    for k in ('ADAN_PLAN_HORIZON_72H','ADAN_EVAL_SKIP_OBS'):
        os.environ.pop(k,None)
    os.environ.update({k:'1' for k in ('ADAN_THESIS_48H','ADAN_MTM_REWARD','ADAN_REWARD_PURE',
        'ADAN_TRAINING_SILENT','ADAN_CAPITAL_TIERS_SIZING','ADAN_S1_ENRICHED')})
    sys.path.insert(0,str(SOURCE/'src'))
    import logging
    logging.basicConfig(level=logging.WARNING)
    require(bool(logging.root.handlers), "failed to disable import-time log cleanup")
    status["import_side_effect_guard"] = "root logging initialized before frozen package import"
    import torch
    torch.set_num_threads(2)
    from sb3_contrib import MaskablePPO
    status["phase"]="environment"
    rpt=load('bridge_run_ppo_train',SOURCE/'scripts/training/run_ppo_train.py')
    rpt.WORKTREE=str(SOURCE)
    extractor=load('bridge_features',SOURCE/'src/adan_trading_bot/agent/feature_extractors.py')
    wrapper=load('bridge_hour',SOURCE/'src/adan_trading_bot/environment/hourly_decision_wrapper.py')
    import adan_trading_bot.environment.multi_asset_chunked_env as module
    module.REWARD_COLLECTOR_AVAILABLE=False
    env=rpt.build_env(str(scores),split='val')
    try:
        require(not getattr(env,'live_mode',False) and getattr(env,'dynamic_behavior_engine',None) is not None,'DBE unavailable')
        env.max_chunks_per_episode=1
        env.config['environment'].update(start_chunk_index=1,max_chunks_per_episode=1)
        hourly=wrapper.HourlyDecisionWrapper(env)
        obs,_=hourly.reset(seed=1729)
        require(env._current_bar_ts_ns()==bar,'bar mismatch')
        require(np.allclose(obs['s1_plan_scores'],values[i]),'S1 observation mismatch')
        require(obs['context_vector'].shape==(17,),'context dimension')
        require(all(k in obs for k in ('5m','1h','4h','portfolio_state')),'market observations')
        status['macro']=obs['context_vector'][14:17].tolist()
        status["hmm"] = {
            "probabilities": obs["context_vector"][3:6].astype(float).tolist(),
            "diagnostics": env.dbe.get_hmm_diagnostics(),
        }
        status["dbe_constraints"] = dbe_constraint_probe(env.dbe)
        status["oracle"] = {
            "probabilities": obs["context_vector"][14:17].astype(float).tolist(),
            "macro_data_loaded": getattr(env.dbe, "_macro_df", None) is not None,
            "model_loaded": bool(
                getattr(getattr(env.dbe, "_oracle", None), "is_fitted", False)
            ),
            "causal_probe": oracle_causality_probe(env.dbe),
        }
        require(
            status["oracle"]["causal_probe"]["status"] != "fail",
            "macro oracle future-perturbation causal check failed",
        )
        status['phase']='actor'
        kw=dict(features_extractor_class=extractor.ContextualTemporalFusionExtractor,
                features_extractor_kwargs=dict(features_dim=256,context_dim=17,cnn_hidden=128,
                use_temporal_lstm=True,lstm_hidden=128,s1_dim=6,dropout=0.2),
                net_arch=dict(pi=[128,64],vf=[128,64]))
        model=MaskablePPO('MultiInputPolicy',hourly,seed=1729,n_steps=16,batch_size=16,
                          policy_kwargs=kw,device='cpu',verbose=0)
        policy=model.policy
        policy.set_training_mode(False)
        status["parameter_count"] = sum(p.numel() for p in policy.parameters())
        status["input_influence_max_abs_logit_delta"] = {}
        for key in ("5m", "1h", "4h", "s1_plan_scores"):
            perturbed = np.array(obs[key], dtype=np.float32, copy=True)
            if key == "s1_plan_scores":
                perturbed[:] = 0.0
            else:
                perturbed[-1, 0] += 0.25
            status["input_influence_max_abs_logit_delta"][key] = measure_logit_delta(
                policy, obs, key, perturbed
            )
        for key, delta in status["input_influence_max_abs_logit_delta"].items():
            require(np.isfinite(delta) and delta > 0, f"{key} input is inert")
        for name, sl in (("hmm", slice(3, 6)), ("oracle", slice(14, 17))):
            context = np.array(obs["context_vector"], dtype=np.float32, copy=True)
            context[sl] = np.array([0.8, 0.1, 0.1], dtype=np.float32)
            status["input_influence_max_abs_logit_delta"][name] = measure_logit_delta(
                policy, obs, "context_vector", context
            )
        for name in ("hmm", "oracle"):
            delta = status["input_influence_max_abs_logit_delta"][name]
            require(np.isfinite(delta) and delta > 0, f"{name} context is inert")
        status["component_scope"] = {
            "dbe_risk_scenarios_change_constraints": status[
                "dbe_constraints"
            ]["influence_observed"],
            "hmm_fitted_on_reset": status["hmm"]["diagnostics"]["fitted"],
            "oracle_macro_data_and_model_loaded": (
                status["oracle"]["macro_data_loaded"]
                and status["oracle"]["model_loaded"]
            ),
            "future_arena_in_policy_observation": any(
                "future_arena" in key.lower() or "future_zone" in key.lower()
                for key in obs
            ),
            "ppo_optimizer_update": False,
            "check_env": "not_run",
            "policy_weights": "random initialization",
        }

        actor_obs, _ = policy.obs_to_tensor(obs)
        policy.zero_grad(set_to_none=True)
        actor_logits = policy.get_distribution(actor_obs).distributions[0].logits
        actor_logits.square().sum().backward()
        block_names = (
            "temporal_lstm", "temporal_cnn", "cnn_layers",
            "cross_attention", "film_layer", "s1_proj",
        )
        actor_gradients = {}
        for name in block_names:
            block = getattr(policy.features_extractor, name)
            actor_gradients[name] = sum(
                float(p.grad.norm()) for p in block.parameters() if p.grad is not None
            )
        status["actor_gradients"] = actor_gradients
        require(
            all(np.isfinite(x) and x > 0 for x in actor_gradients.values()),
            "actor gradient gate",
        )

        policy.zero_grad(set_to_none=True)
        values = policy.predict_values(actor_obs)
        status["critic_value"] = float(values.detach().reshape(-1)[0].cpu())
        require(np.isfinite(status["critic_value"]), "critic value is not finite")
        values.sum().backward()
        critic_gradients = {}
        for name in (*block_names, "mlp_extractor", "value_net"):
            block = (
                getattr(policy.features_extractor, name)
                if name in block_names
                else policy.mlp_extractor
                if name == "mlp_extractor"
                else policy.value_net
            )
            critic_gradients[name] = sum(
                float(p.grad.norm()) for p in block.parameters() if p.grad is not None
            )
        status["critic_gradients"] = critic_gradients
        require(
            all(np.isfinite(x) and x > 0 for x in critic_gradients.values()),
            "critic gradient gate",
        )
        status["optimizer_step"] = False
        status['phase']='simulated action'
        mask=hourly.action_masks()
        a,_=model.predict(obs,action_masks=mask,deterministic=True)
        if CONTRACT48:
            status["policy_choice"] = int(a.item())
            status["forced_enter_fixture"] = True
            a = np.full_like(a, 1)
            status["contract"] = dict(terms=env._contract48(), observed=obs["gates_state"][8:].tolist(),
                patch_sha256=sha(Path(__file__).with_name("contract48.patch")))
            require(np.allclose(obs["gates_state"][8:],env._contract48()),"contract observation")
            for key, idx in [("gates_state",8),("gates_state",9),("plan_state",3)]:
                sample=obs[key].copy()
                sample[idx]+=0.001
                change=measure_logit_delta(policy, obs, key, sample)
                status["contract"][key+str(idx)]=float(change)
                require(np.isfinite(change) and change>0,"contract disconnected")
        j=int(a.item())
        require(0<=j<len(mask) and mask[j]>0,'invalid mask')
        # Compare the exact forward pass with independent identities, no optimizer.
        math_check = status["math_checks"] = {}
        fx = policy.features_extractor
        seen = {}
        def capture(name):
            def hook(mod, inputs, out):
                seen[name] = (inputs, out)
            return hook
        hooks = [getattr(fx,k).register_forward_hook(capture(k))
                 for k in ("temporal_lstm","cross_attention","film_layer","s1_proj")]
        try:
            with torch.no_grad():
                xx,_ = policy.obs_to_tensor(obs)
                policy.get_distribution(xx)
                (seq,*_),_ = seen["temporal_lstm"]
                math_check["lstm_sequence_shape"] = list(seq.shape)
                (query,kv),att = seen["cross_attention"]
                cross = fx.cross_attention
                q,keys = cross.norm_q(query),cross.norm_kv(kv)
                av,weights = cross.attn(q,keys,keys,need_weights=True,average_attn_weights=False)
                res = query + av
                calc = (res + cross.ffn(cross.norm_out(res))).squeeze(1)
                math_check["attention_error"] = float((calc-att).abs().max())
                math_check["attention_sum_error"] = float((weights.sum(-1)-1).abs().max())
                (feat,context),film = seen["film_layer"]
                g,b = fx.film_layer.film_gen(context).chunk(2,dim=-1)
                math_check["film_error"] = float((feat*(1+g)+b-film).abs().max())
                probs = policy.get_distribution(xx,action_masks=mask).distributions[0].probs[0]
                math_check["probability_sum"] = float(probs.sum())
                math_check["invalid_mass"] = float(probs[torch.as_tensor(mask)==0].sum())
                math_check["mask"] = mask.tolist()
                math_check["probabilities"] = probs.tolist()
        finally:
            for h in hooks:
                h.remove()
        math_check["aligned"] = {}
        for tf,frame in next(iter(env.current_data.values())).items():
            if tf not in ("5m","1h","4h"):
                continue
            ix=env.step_in_chunk
            math_check["aligned"][tf]=dict(previous_ns=int(frame.index[ix-1].value),
                current_ns=int(frame.index[ix].value),matches_clock=bool(frame.index[ix].value==bar))
        math_check["steps"] = []
        original_step = env.step
        def measure_step(chosen):
            before=float(env.portfolio_manager.equity)
            tm=int(env._current_bar_ts_ns())
            legal=env.action_masks()
            result=original_step(chosen)
            after=float(env.portfolio_manager.equity)
            row=dict(time=tm,delta=after-before,reward=float(result[1]),
                     legal=bool(np.asarray(legal).reshape(-1)[int(chosen.item())]),
                     terminal=bool(result[2] or result[3]))
            for asset,pos in env.portfolio_manager.positions.items():
                if not pos.is_open:
                    continue
                candle=next(iter(env.current_data.values()))["5m"].iloc[env.step_in_chunk]
                row["position_probe"]=dict(entry=float(pos.entry_price),sl=float(pos.stop_loss_pct),
                    tp=float(pos.take_profit_pct),high=float(candle["high"]),low=float(candle["low"]),
                    close=float(candle["close"]),bar=int(env._current_bar_ts_ns()))
            math_check["steps"].append(row)
            return result
        env.step=measure_step
        next_obs,reward,terminated,truncated,_=hourly.step(a)
        if CONTRACT48:
            status["contract"].update(trace=getattr(env,"contract_trace",None),
                receipts=[{k:str(v) for k,v in r.items() if k in
                ("action","entry_price","exit_price","opened_at","closed_at","size","timestamp","pnl_net","entry_fee","exit_fee","close_reason","duration_hours","decision_open_ts")}
                for r in env.portfolio_manager.trade_log])
        math_check['first_hour_error']=float(abs(reward-sum(x['reward'] for x in math_check['steps'])))
        math_check['interpreter']=sys.executable
        require(np.isfinite(reward),'invalid reward')
        status.update(action=j,reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),
                      phase='one simulated decision completed')
        status["observed_signal_change_after_decision"] = {
            "hmm_l1": float(np.abs(
                next_obs["context_vector"][3:6] - obs["context_vector"][3:6]
            ).sum()),
            "oracle_l1": float(np.abs(
                next_obs["context_vector"][14:17] - obs["context_vector"][14:17]
            ).sum()),
        }
        # Bounded observation only. Do not open a new position or restart a terminal episode.
        follow = []
        status["hmm_followup"] = follow
        for hour in range(1, 9):
            diag = env.dbe.get_hmm_diagnostics()
            follow.append(dict(hour=hour,ts=int(env._current_bar_ts_ns()),
                               n=int(diag["buffer_length"]), fitted=bool(diag["fitted"]),
                               fallback=diag.get("fallback_reason"),
                               probs=next_obs["context_vector"][3:6].astype(float).tolist()))
            if terminated or truncated or hour == 8:
                break
            legal = hourly.action_masks()
            passive = 2 if legal[2] else 0
            if not legal[passive]:
                break
            next_obs,_,terminated,truncated,_ = hourly.step(np.array([passive],dtype=np.int64))
    finally:
        env.close()


if __name__=='__main__':
    try:
        main()
        status['ok']=True
    except Exception as e:
        status.update(ok=False,error=type(e).__name__,reason=str(e)[:200] if type(e)==RuntimeError else 'inspect local log')
        traceback.print_exc()
    finally:
        OUT.mkdir(parents=True, exist_ok=True)
        path=OUT/('probe_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f_')+str(os.getpid())+'.json')
        path.write_text(json.dumps(status,indent=2,allow_nan=False,default=int))
        print(path, status)
    sys.exit(0 if status['ok'] else 1)
