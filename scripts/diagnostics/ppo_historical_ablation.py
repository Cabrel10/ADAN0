"""Finite genuine PPO A/B/C subprocess experiment; historical arms are diagnostic only.

No active config edits, no live client, no TEST. Full historical src/config trees are
used, not a current environment mislabeled historical. Failures are preserved.
"""
import argparse
import copy
import hashlib
import json
import os
import logging

# Prevent legacy package-import log cleanup from deleting recovered evidence.
logging.basicConfig(level=logging.WARNING)
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]
EXPERIMENT=ROOT/'data/observability/ppo_historical_abc'
SEEDS=(1729,1730,1731)
FIELDS=('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','clip_range','ent_coef','vf_coef','max_grad_norm','target_kl','use_sde','sde_sample_freq')

def worker(arm,seed):
    import numpy as np
    import torch
    import yaml
    from stable_baselines3.common.callbacks import BaseCallback
    from adan_trading_bot.data_processing.data_loader import ChunkedDataLoader
    from adan_trading_bot.environment.multi_asset_chunked_env import MultiAssetChunkedEnv
    from adan_trading_bot.agent.ppo_agent import PPOAgent
    out=EXPERIMENT/f'{arm}_seed_{seed}';out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((EXPERIMENT/arm/'config/config.yaml').read_text())
    cfg.setdefault('environment',{})['rich_display_interval']=999999
    if EXPERIMENT.name.endswith('_sealed_v2'):
        cfg.setdefault('data',{}).setdefault('data_dirs',{})['train']=str(EXPERIMENT/'sealed_train')
    wc=copy.deepcopy(cfg['workers']['w1']);wc.update(worker_id=0,assets=['BTCUSDT'],data_split='train',data_split_override='train',timeframes=['5m','1h','4h'])
    data=ChunkedDataLoader(config=cfg,worker_config=wc,worker_id=0).load_chunk(0)
    source={asset:{tf:{'rows':len(df),'start':str(df.index.min()),'end':str(df.index.max()),
            'sha256':hashlib.sha256(__import__('pandas').util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest()}
            for tf,df in frames.items()} for asset,frames in data.items()}
    if any(v['end'][:4]>='2022' for a in source.values() for v in a.values()):raise ValueError('TRAIN window not sealed')
    env=MultiAssetChunkedEnv(data=data,config=cfg,worker_config=wc,worker_id=0,live_mode=False)
    obs,info=env.reset(seed=seed)
    hyper={k:cfg.get('agent',{})[k] for k in FIELDS if k in cfg.get('agent',{})}
    settings={'seed':seed,'ppo_params':hyper,'enable_sb3_logging':False}
    agent=PPOAgent(env,settings)
    torch.set_num_threads(2)
    initial_parameters=torch.cat([p.detach().cpu().flatten() for p in agent.model.policy.parameters()])
    rows=[]
    class Observe(BaseCallback):
        journal_seen=0
        def _on_step(self):
            infos=self.locals.get('infos',[{}]);info=infos[0]
            values=self.locals.get('values');critic=float(values.detach().cpu().flatten()[0]) if values is not None else None
            pm=env.portfolio_manager
            positions=[p for p in pm.positions.values() if getattr(p,'is_open',False)]
            for pos in positions:
                direction=str(getattr(pos,'direction',getattr(pos,'side','LONG'))).upper()
                if direction in ('SHORT','SELL_SHORT'):raise ValueError('SHORT violates historical diagnostic SPOT guard')
                if pos.size<0:raise ValueError('Negative inventory')
            action=np.asarray(self.locals['actions'][0]).tolist()
            market_ts = str(env.get_current_date()) if hasattr(env, 'get_current_date') else info.get('market_timestamp')
            row={'step':self.num_timesteps,'market_timestamp':market_ts,'decision_open_ts':market_ts,
                'proposed_action_vector':action,'cash_observed':float(pm.cash),
                'positions_open':len(positions),'reward':float(self.locals['rewards'][0]),'critic_value':critic,
                'reward_components':info.get('reward_components'),'routing_observation':{k:v for k,v in info.items()
                    if any(w in k.lower() for w in ('action','reject','route','execut','trade','reason'))},
                'execution_journal_count':len(pm.trade_log) if hasattr(pm.trade_log,'__len__') else 0,
                'inventory_observed':[{ 'asset':asset,'size':p.size,'current_price':p.current_price} for asset,p in pm.positions.items() if p.is_open],
                'execution_journal_delta':list(pm.trade_log)[self.journal_seen:] if hasattr(pm.trade_log,'__iter__') and hasattr(pm.trade_log,'__len__') and len(pm.trade_log)>=self.journal_seen else [],
                'environment_clipped_action_vector':np.asarray(self.locals['clipped_actions'][0]).tolist() if 'clipped_actions' in self.locals else None,
                'exposure_observed':float(sum(abs(p.size)*p.current_price for p in positions))}
            self.journal_seen=len(pm.trade_log) if hasattr(pm.trade_log,'__len__') else 0
            if not np.isfinite([row['cash_observed'],row['reward'],critic if critic is not None else 0]).all():raise ValueError('Nonfinite PPO observation')
            rows.append(row)
            with (out/'transitions.jsonl').open('a') as stream:
                stream.write(json.dumps(row,default=str)+'\n')
            if self.num_timesteps%128==0:self.model.save(str(out/'last'))
            return True
    budget=int(hyper.get('n_steps',2048))
    (out/'experiment.json').write_text(json.dumps({'arm':arm,'seed':seed,'budget':budget,'hyperparameters':hyper,
        'reward_unchanged_from_arm':True,'windows':source,'fee_verified':False,'live_mode':False,'test_touched':False},indent=2)+'\n')
    agent.model.learn(total_timesteps=budget,callback=Observe())
    agent.model.save(str(out/'trained'))
    final_parameters=torch.cat([p.detach().cpu().flatten() for p in agent.model.policy.parameters()])
    report={'status':'PASS' if agent.model._n_updates>0 and not torch.equal(initial_parameters,final_parameters) else 'FAIL','arm':arm,'seed':seed,'transitions':len(rows),'updates_actual':agent.model._n_updates,
        'checkpoint':str(out/'trained.zip'),'metric_observations':agent.model.logger.name_to_value,
        'parameter_delta_l2':float(torch.linalg.vector_norm(final_parameters-initial_parameters)),
        'reward_mean':float(np.mean([r['reward'] for r in rows])),
        'reward_std':float(np.std([r['reward'] for r in rows])),
        'proposed_direction_quantiles':np.quantile([r['proposed_action_vector'][0] for r in rows],[0,.1,.5,.9,1]).tolist(),
        'gradient_tensors_observed':sum(p.grad is not None for p in agent.model.policy.parameters()),
        'gradients_finite':all(torch.isfinite(p.grad).all().item() for p in agent.model.policy.parameters() if p.grad is not None),
        'fees':'configured/not verified','performance_authorized':False,'test_touched':False}
    (out/'report.json').write_text(json.dumps(report,indent=2,default=str)+'\n');env.close()


def prepare():
    import yaml
    EXPERIMENT.mkdir(parents=True,exist_ok=True)
    if EXPERIMENT.name.endswith('_sealed_v2'):
        import pandas as pd
        target=EXPERIMENT/'sealed_train/BTCUSDT';target.mkdir(parents=True,exist_ok=True)
        provenance={}
        for tf in ('5m','1h','4h'):
            source=ROOT/f'data/processed/indicators/train/BTCUSDT_BINANCE/{tf}.parquet'
            dest=target/f'{tf}.parquet'
            if not dest.exists():
                # Arrow predicate pushdown: do not load the later VAL-era rows.
                df=pd.read_parquet(source,filters=[('timestamp','>=',pd.Timestamp('2021-08-01')),('timestamp','<',pd.Timestamp('2021-10-01'))])
                if df.empty or df.index.max()>=pd.Timestamp('2022-01-01'):
                    raise ValueError('Explicit historical TRAIN source unavailable')
                df.to_parquet(dest,index=True)
            provenance[tf]={'source':str(source.relative_to(ROOT)), 'window':['2021-08-01','2021-10-01'],
                'sealed_file_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
        (EXPERIMENT/'sealed_sources.json').write_text(json.dumps(provenance,indent=2)+'\n')
    commits={'A':subprocess.check_output(['git','rev-parse','d325bdac^'],cwd=ROOT,text=True).strip(),
             'B':subprocess.check_output(['git','rev-parse','d325bdac'],cwd=ROOT,text=True).strip()}
    for arm,commit in commits.items():
        folder=EXPERIMENT/arm
        if not folder.exists():
            folder.mkdir();archive=EXPERIMENT/(arm+'.tar')
            with archive.open('wb') as out:subprocess.run(['git','archive',commit,'src','config'],cwd=ROOT,stdout=out,check=True)
            with tarfile.open(archive) as tar:tar.extractall(folder,filter='data')
        # Existing data are shared, not downloaded/fabricated/copied into old trees.
        link=folder/'data'
        if not link.exists():link.symlink_to(ROOT/'data',target_is_directory=True)
    folder=EXPERIMENT/'C'
    if not folder.exists():
        folder.mkdir();(folder/'src').symlink_to(EXPERIMENT/'B'/'src',target_is_directory=True)
        (folder/'data').symlink_to(ROOT/'data',target_is_directory=True);(folder/'config').mkdir()
        a=yaml.safe_load((EXPERIMENT/'A/config/config.yaml').read_text());b=yaml.safe_load((EXPERIMENT/'B/config/config.yaml').read_text())
        for parent,key in [('trading_rules','min_order_value_usdt'),('portfolio','min_order_value_usdt')]:
            if key in a.get(parent,{}):b.setdefault(parent,{})[key]=a[parent][key]
        if 'min_order_value_usdt' in a.get('environment',{}).get('hard_constraints',{}):
            b['environment']['hard_constraints']['min_order_value_usdt']=a['environment']['hard_constraints']['min_order_value_usdt']
        if 'min_order_value_usdt' in a.get('production',{}).get('validated',{}):
            b['production']['validated']['min_order_value_usdt']=a['production']['validated']['min_order_value_usdt']
        (folder/'config/config.yaml').write_text(yaml.safe_dump(b,sort_keys=False))
    (EXPERIMENT/'source_commits.json').write_text(json.dumps({'A':commits['A'],'B':commits['B'],'C_environment':commits['B'],
        'C_change':'Only historical minimum-order fields rolled back; Micro bounds/reward/hyperparameters unchanged',
        'current_supervised_boundary':'0f3212f and parent retained; not an environment removal commit'},indent=2)+'\n')


def main():
    global EXPERIMENT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',choices=('A','B','C'));p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--sealed-retry',action='store_true',help='Preserve initial failures; use explicitly sealed Binance TRAIN sources in versioned v2')
    args=p.parse_args()
    if args.sealed_retry:EXPERIMENT=ROOT/'data/observability/ppo_historical_abc_sealed_v2'
    if args.worker:worker(args.worker,args.seed);return
    prepare();results=[]
    for arm in ('A','B','C'):
        for seed in SEEDS:
            out=EXPERIMENT/f'{arm}_seed_{seed}';out.mkdir(exist_ok=True)
            if (out/'report.json').exists():results.append(json.loads((out/'report.json').read_text()));continue
            env={**os.environ,'PYTHONPATH':str(EXPERIMENT/arm/'src'),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                 'TMPDIR':str(ROOT/'data/observability')}
            with (out/'job.log').open('a') as log:
                command=[sys.executable,str(Path(__file__).resolve()),'--worker',arm,'--seed',str(seed)]
                if args.sealed_retry:command.append('--sealed-retry')
                run=subprocess.run(command,cwd=EXPERIMENT/arm,env=env,stdout=log,stderr=log)
            if run.returncode:
                failure={'status':'FAIL','arm':arm,'seed':seed,'exit_code':run.returncode,'log':str(out/'job.log'),
                         'conclusion':'Historical environment not proven runnable; do not relabel as successful training'}
                (out/'report.json').write_text(json.dumps(failure,indent=2)+'\n');results.append(failure)
            else:results.append(json.loads((out/'report.json').read_text()))
    (EXPERIMENT/'ablation_results.json').write_text(json.dumps({'experiments':results,'test_touched':False,
        'causal_conclusion':'Learning/capital causality requires matched windows and successful arms; failures are not proof that capital alone prevented learning'},indent=2)+'\n')
if __name__=='__main__':main()
