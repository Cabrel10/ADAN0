"""Load the existing trained System One architecture; no trading/order client.

Predictions are not an authorization. Unverified costs block BUY recommendations;
SELL_EXIT requires observed owned LONG inventory and an explicit exit request.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.relation_graph import RelationGraph
from adan_trading_bot.models.grouped_perception import build_layout,encode_state,encode_plan,GroupedRelationalPerception
from adan_trading_bot.models.plan_judgment_core import PlanJudgmentCore
from adan_trading_bot.offline.train_plan_system_one import Standardizer
from adan_trading_bot.offline.labeler_mfe_mae import PARQUET
from adan_trading_bot.policy.market_contract import load_market_contract
from adan_trading_bot.policy.risk_engine import load_micro_capital_regime,size_micro_position

class PlanModel:
    def __init__(self,checkpoint,market=None):
        path=Path(checkpoint).resolve()
        if not path.is_relative_to(Path('/home/ubuntu/webapp')):raise ValueError('Trusted workspace checkpoint required')
        self.checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        self.ck=torch.load(path,map_location='cpu',weights_only=False)
        # Param additive (éval post-hoc lecture seule) : injection d'un contrat market
        # déjà résolu (ex. éval quand la preuve de frais est hors fenêtre 24h). Defaut = chargé ici.
        self.market=market if market is not None else load_market_contract()
        config=self.ck['config']
        if config.get('market')!='SPOT' or config.get('market_contract_sha256')!=self.market.sha256():
            raise ValueError('Checkpoint SPOT contract mismatch (legacy mixed-direction smoke is invalid)')
        if config.get('perception_version') != GroupedRelationalPerception.PERCEPTION_VERSION:
            raise ValueError('Checkpoint System-One invalidé : architecture FiLM cascade requise (flat legacy rejeté)')
        registry_hash=hashlib.sha256(Path('config/feature_registry.json').read_bytes()).hexdigest()
        if config['registry_sha256']!=registry_hash:raise ValueError('Checkpoint registry hash mismatch')
        self.contract=FeatureAvailabilityContract(get_feature_registry())
        self.layout=build_layout(self.ck['layout_names'],self.contract)
        # Exactly the TRAIN graph window shared with the trainer. No VAL fit.
        from adan_trading_bot.features.relation_graph import load_graph_window
        graph_window=load_graph_window()
        graph=RelationGraph(get_feature_registry()).qualify_on_raw_train(graph_window,self.contract)
        self.perception=GroupedRelationalPerception(self.layout,graph,self.contract)
        self.core=PlanJudgmentCore(market=self.market)
        self.perception.load_state_dict(self.ck['perception']);self.core.load_state_dict(self.ck['core'])
        self.perception.eval();self.core.eval()
        self.norm=Standardizer(state=self.ck['standardizer'])
        self.regime=load_micro_capital_regime(market=self.market)

    @torch.no_grad()
    def predict(self,named_state,plans,portfolio_context,*,exit_requested=False):
        required=('cash_usd','equity_usd','exposure_usd','positions_open')
        if any(k not in portfolio_context or portfolio_context[k] is None for k in required):
            raise ValueError('Unavailable portfolio observation; no zero substitution')
        if not np.isfinite([float(portfolio_context[k]) for k in required]).all():
            raise ValueError('Nonfinite portfolio')
        inventory=float(portfolio_context['exposure_usd'])>0 and int(portfolio_context['positions_open'])>0
        if bool(portfolio_context['positions_open']) != bool(portfolio_context['exposure_usd']>0):
            raise ValueError('Inconsistent owned inventory')
        if not plans:
            return {'scores':[],'action':'SELL_EXIT' if exit_requested and inventory else 'HOLD',
                'reason':'OWNED_LONG_EXIT_REQUEST' if exit_requested and inventory else 'SELL_WITHOUT_INVENTORY' if exit_requested else 'NO_ADMISSIBLE_PLAN',
                'fee_verified':self.market.fee_verified,'execution_authorized':False,'checkpoint_sha256':self.checkpoint_sha256}
        enc=encode_state(self.layout,named_state)
        tensors={g:torch.tensor(v).unsqueeze(0).repeat(len(plans),*([1]*v.ndim)) for g,v in enc.items()}
        tensors=self.norm(tensors)
        encoded=[encode_plan(p,portfolio_context,self.market) for p in plans]
        plan=torch.tensor(np.stack([p for p,_ in encoded]));port=torch.tensor(np.stack([p for _,p in encoded]))
        z=self.perception(tensors['bar'],tensors['seq'],tensors['c1h'],tensors['c4h'],tensors['ind'],plan,port)
        predicted=self.core.calibrated_probabilities(self.core(z))
        if not all(torch.isfinite(v).all() for v in predicted.values()):raise ValueError('Nonfinite model prediction')
        scores=[{key:float(value[i]) for key,value in predicted.items()} for i in range(len(plans))]
        action='HOLD';reason='NO_POSITIVE_PREDICTED_NET_RETURN'
        if inventory:
            action='SELL_EXIT' if exit_requested else 'HOLD';reason='OWNED_LONG_EXIT_REQUEST' if exit_requested else 'POSITION_OPEN'
        elif exit_requested:reason='SELL_WITHOUT_INVENTORY'
        elif not self.market.fee_verified:reason='FEE_TIER_UNVERIFIED'
        elif scores:
            index=max(range(len(scores)),key=lambda i:scores[i]['expected_net_return_r'])
            size=size_micro_position(self.regime,float(portfolio_context['equity_usd']),float(plans[index]['sl_pct']),
                available_cash=float(portfolio_context['cash_usd']),market_contract=self.market)
            if size.ok and scores[index]['expected_net_return_r']>0:
                action='BUY';reason='POSITIVE_PREDICTED_RETURN_AND_SPOT_SIZING'
        return {'scores':scores,'action':action,'reason':reason,'fee_verified':self.market.fee_verified,
            'calibrated':bool(self.core.calibrated),'checkpoint_sha256':self.checkpoint_sha256,
            'execution_authorized':False,'mode':'mechanical_model_inference_NOT_executed_performance'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True)
    p.add_argument('--dataset',default='data/plan_dataset/spot_diagnostics/val_sample_v1');p.add_argument('--report',required=True)
    p.add_argument('--evaluate-val',action='store_true',help='Evaluate all saved VAL states with actual spot inference; never executed equity')
    args=p.parse_args();model=PlanModel(args.checkpoint)
    states=pd.read_parquet(Path(args.dataset)/'states.parquet');plans=pd.read_parquet(Path(args.dataset)/'plans.parquet')
    row=plans.iloc[0];state=states.set_index('state_id').loc[row.state_id]
    named={n:float(state[n]) for n in model.layout.names}
    fields=('direction','sl_pct','tp_r','horizon','sl_min_bound','sl_max_bound')
    clean={k:row[k].item() if hasattr(row[k],'item') else row[k] for k in fields}
    portfolio=json.loads(row.portfolio_context_json)
    first=model.predict(named,[clean],portfolio);second=model.predict(named,[clean],portfolio)
    assert first==second,'Inference must be deterministic'
    result={'checkpoint':args.checkpoint,'new_process_load_pass':True,'predictions_reproducible':True,
            'input_features':len(named),'plan_fields':list(fields),'state_id':row.state_id,'prediction':first,'test_touched':False}
    if args.evaluate_val:
        from collections import Counter
        manifest=json.loads((Path(args.dataset)/'manifest.json').read_text())
        if manifest['split']!='val':raise ValueError('Only sealed VAL recommendation evaluation is allowed')
        model.market.validate_dataset(plans,manifest)
        lookup=states.set_index('state_id');actions=Counter();reasons=Counter();predictions=[];exit_checks=Counter()
        for state_id,group in plans.groupby('state_id',sort=True):
            state=lookup.loc[state_id];named={n:float(state[n]) for n in model.layout.names}
            clean=[{k:r[k].item() if hasattr(r[k],'item') else r[k] for k in fields} for _,r in group.iterrows()]
            portfolio=json.loads(group.iloc[0].portfolio_context_json)
            out=model.predict(named,clean,portfolio);actions[out['action']]+=1;reasons[out['reason']]+=1
            exit_checks[model.predict(named,[],portfolio,exit_requested=True)['reason']]+=1
            for plan_id,score in zip(group.plan_id,out['scores']):predictions.append({'plan_id':plan_id,**score})
        scored=pd.DataFrame(predictions)
        coherent=(plans.sl_pct>=plans.sl_min_bound)&(plans.sl_pct<=plans.sl_max_bound)&((plans.fees_rt/plans.sl_pct)<=model.market.fees_r_max+1e-9)
        result['val_recommendations']={'distinct_states':len(actions) and sum(actions.values()),'plans_scored':len(scored),
            'action_counts':dict(actions),'reason_counts':dict(reasons),'flat_exit_refusals':dict(exit_checks),
            'admissible_stop_rows':int(coherent.sum()),'invalid_stop_rows':int((~coherent).sum()),
            'expected_net_return_r_quantiles':scored.expected_net_return_r.quantile([0,.1,.5,.9,1]).to_dict(),
            'refusal_rate':sum(v for k,v in reasons.items() if k=='FEE_TIER_UNVERIFIED')/sum(actions.values()),
            'executed_fills':None,'expectancy':None,'drawdown':None,'profit_factor':None,
            'finance_unavailable_reason':'No causal execution ledger. Hypothetical labels are not equity.',
            'cost_rt_configured':model.market.cost_rt,'fee_verified':False}
    target=Path(args.report).resolve()
    if not target.is_relative_to(Path('/home/ubuntu/webapp')):raise ValueError('Report outside workspace')
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
