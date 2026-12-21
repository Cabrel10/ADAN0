"""System One diagnostic admission orchestrator, not a validated trading agent.

Existing candidate/risk functions are used unchanged. Perception/judgment/EV are
unavailable without a validated SPOT model adapter. No ExecutionEngine is created.
Recorder failures are isolated from decisions; no side effect can authorize BUY.
"""
from __future__ import annotations
from dataclasses import asdict
import logging
import time
import uuid
from adan_trading_bot.instrumentation.trace_schema import Decision, Node, NodeStatus, Reason, REASON_STATUS, digest
from adan_trading_bot.instrumentation.decision_trace import stable_ids
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityError
from adan_trading_bot.policy.market_contract import MarketContractError
from adan_trading_bot.policy.geometry_engine import generate_candidate_grid, compute_sl_bounds
from adan_trading_bot.policy.risk_engine import size_micro_position

STAGES = ('STATE','AVAILABILITY','ATR_BOUNDS','MARKET_CONTRACT','PLAN_GRID','RISK',
          'PERCEPTION','Z','JUDGMENT','GATE','EXECUTION','LIFECYCLE')

def decide(snapshot, context, recorder=None):
    """Causal admission plus honest dependency stop; same result with/no observer."""
    market,contract,regime=context['market'],context['availability'],context['regime']
    nodes=[]; values={};plans=[];top=[];sizing=[]
    admission=Reason.OK;current='STATE'; started=time.perf_counter()
    def node(stage,outputs=None,status=NodeStatus.SUCCESS,reason=Reason.OK,inputs=None):
        nonlocal started
        now=time.perf_counter()
        nodes.append(Node(stage_id=stage,status=status,dependencies=[nodes[-1].stage_id] if nodes else [],
            reason_code=reason,inputs=inputs or {},outputs=outputs or {},duration_ms=(now-started)*1000))
        started=now
    try:
        if not snapshot.integrity_ok:
            admission=Reason.INTEGRITY_FAIL
            node('STATE',status=NodeStatus.SHORT_CIRCUITED,reason=admission)
        else:
            node('STATE',{'integrity_ok':True,'state_close':float(snapshot.price)},inputs={'bar_index':context['bar_index']})
            current='AVAILABILITY'
            values=contract.materialize(snapshot,context['names'])
            node('AVAILABILITY',{'admitted_count':len(values),'names_sha256':context['names_hash']})
            current='ATR_BOUNDS'
            lo,hi=compute_sl_bounds(snapshot.atr_1h.fraction)
            lo=max(lo,market.min_sl_for_costs)
            atr={'value':snapshot.atr_1h.value,'fraction':snapshot.atr_1h.fraction,
                 'available_at':str(snapshot.atr_1h.available_at),'definition':snapshot.atr_1h.definition,
                 'source_hours_sha256':digest(asdict(snapshot.atr_1h))}
            if lo>hi:
                admission=Reason.SL_INTERVAL_EMPTY
                node('ATR_BOUNDS',{'sl_min':lo,'sl_max':hi,'atr':atr},NodeStatus.SHORT_CIRCUITED,admission)
            else:
                node('ATR_BOUNDS',{'sl_min':lo,'sl_max':hi,'atr':atr})
                current='MARKET_CONTRACT'; market.require_direction('LONG')
                node('MARKET_CONTRACT',{'market':'SPOT','actions':list(market.actions),'fee_verified':market.fee_verified,
                    'fees_rt_configured':market.cost_rt,'contract_sha256':market.sha256()})
                current='PLAN_GRID'
                # Grid geometry is identical across horizons; retain all actual plans,
                # call existing factory for each horizon (never invent extra rows).
                for horizon in context.get('horizons',(48,144,288)):
                    plans.extend(generate_candidate_grid(snapshot,'LONG',availability_contract=contract,
                        horizon=horizon,market_contract=market))
                node('PLAN_GRID',{'candidate_count':len(plans),'tp_status':'BASELINE_ONLY_TP_MAX_UNRESOLVED'})
                current='RISK'
                for plan in plans:
                    size=size_micro_position(regime,regime.initial_capital,plan.sl_pct,market_contract=market)
                    if size.ok:
                        sizing.append(size)
                        if len(top)<5: top.append({'direction':'LONG','sl_pct':plan.sl_pct,'tp_r':plan.tp_r,
                            'horizon':plan.horizon,'sl_min':plan.sl_min_bound,'sl_max':plan.sl_max_bound,
                            'p_tp_first':None,'expected_net_return_r':None,'notional_usd_scenario':size.size_usd,
                            'risk_usd_scenario':size.risk_usd,'portfolio_source':'EXOGENOUS_FLAT_MICRO_SCENARIO'})
                if not sizing:
                    admission=Reason.BELOW_MIN_NOTIONAL
                    node('RISK',status=NodeStatus.SHORT_CIRCUITED,reason=admission)
                else:
                    node('RISK',{'admitted_plans':len(sizing),'sizing_source':'EXOGENOUS_FLAT_MICRO_SCENARIO_NOT_ACCOUNT'})
    except FeatureAvailabilityError:
        admission=Reason.ATR_UNAVAILABLE if not snapshot.atr_1h.available else Reason.FEATURE_UNKNOWN
        node(current,status=NodeStatus.SHORT_CIRCUITED,reason=admission)
    except MarketContractError:
        admission=Reason.SHORT_REJECTED_CONTRACT
        node(current,status=NodeStatus.SHORT_CIRCUITED,reason=admission)
    except Exception as error:
        admission=Reason.EXECUTION_ERROR
        node(current,{'exception_type':type(error).__name__},NodeStatus.FAILED,admission)
    routing=admission if admission!=Reason.OK else Reason.MODEL_UNAVAILABLE
    if admission==Reason.OK:
        nodes.append(Node(stage_id='PERCEPTION',status=NodeStatus.SHORT_CIRCUITED,
            dependencies=[nodes[-1].stage_id],reason_code=Reason.MODEL_UNAVAILABLE,
            unavailable={'model':'No validated SPOT perception/judgment checkpoint; old smoke invalid'}))
    seen={n.stage_id for n in nodes}
    for stage in STAGES:
        if stage not in seen:
            nodes.append(Node(stage_id=stage,status=NodeStatus.NOT_EXECUTED,
                dependencies=[nodes[-1].stage_id],reason_code=Reason.UPSTREAM_STOP))
    timestamp=(snapshot.timestamp + context['bar_duration']).isoformat()+'Z'
    trace_id,decision_id=stable_ids(context['run_id'],context['asset'],context['step'],timestamp)
    event_id='e_'+uuid.uuid5(uuid.NAMESPACE_URL,decision_id).hex
    result=Decision(run_id=context['run_id'],run_mode='offline_replay',source='offline_dataset_admission_recomputed',
        trace_id=trace_id,decision_id=decision_id,step=context['step'],timestamp=timestamp,asset=context['asset'],
        state_hash=digest(values) if values else digest({'timestamp':timestamp,'integrity':snapshot.integrity_ok}),
        config_sha256=market.config_sha256,code_commit=context['code_commit'],admitted_names_sha256=context['names_hash'],
        group_counts=context['group_counts'],phase_1h=snapshot.timestamp.minute//5+1,
        phase_4h=(snapshot.timestamp.hour%4)*12+snapshot.timestamp.minute//5+1,
        nodes=nodes,admission_status=REASON_STATUS[admission],admission_reason=admission,
        routing_status=REASON_STATUS[routing],routing_reason_code=routing,plans_evaluated=len(sizing),plans_top=top,
        event_ids=[event_id],unavailable={'judgment':'No validated model adapter','execution':'Not called; no order authorization',
            'equity':'Dataset scenarios are not observed balances','ledger':'No execution occurred','Z':'Not computed'})
    if recorder is not None:
        try:
            recorder.record_decision(result,{'variables':values,'atr_provenance':asdict(snapshot.atr_1h)} if context.get('debug') else None)
            recorder.record_event(event_id=event_id,type='DECISION_RECORDED',trace_id=trace_id,decision_id=decision_id,
                timestamp=timestamp,step=context['step'],asset=context['asset'],reason_code=routing,
                observations={'admission_status':REASON_STATUS[admission],'admission_reason':admission,'action_executed':'HOLD'})
        except Exception as error:
            logging.getLogger(__name__).error('Trace recorder failed: %s (decision unchanged)',type(error).__name__)
    return result
