import { useEffect, useState } from 'react';
import { ResponsiveContainer, LineChart, Line, CartesianGrid, XAxis, YAxis, Tooltip, ReferenceLine, BarChart, Bar } from 'recharts';
import { traceGet, TraceToolbar, useTrace } from '../TraceContext';
interface Ledger { ledger_entry_id:string; timestamp:string; type:string; cash_after:number; fee_quote:number; amount_quote:number; price:number|null; qty:number; trace_id:string|null; position_id:string|null; financial_mode:string; source_ref:string }
interface Flow { available:boolean; reason:string|null; financial_mode:string; rows:Ledger[]; equity_series:unknown[]; equity_unavailable_reason:string }
export default function FinancialFlow() {
  const {run,cursorTs,setCursorTs,select}=useTrace(); const [flow,setFlow]=useState<Flow|null>(null);
  const [coverage,setCoverage]=useState<{phase_1h:Record<string,number>;phase_4h:Record<string,number>}|null>(null);
  const [error,setError]=useState('');
  useEffect(()=>{let active=true;setFlow(null);setCoverage(null);if(!run)return;
    traceGet<Flow>(`/api/financial-flow?run=${encodeURIComponent(run.run_id)}`).then(r=>active&&setFlow(r)).catch(e=>active&&setError(String(e)));
    traceGet<typeof coverage>(`/api/runs/${encodeURIComponent(run.run_id)}/coverage`).then(r=>active&&setCoverage(r)).catch(e=>active&&setError(String(e)));
    return ()=>{active=false;};
  },[run?.run_id]);
  let fees=0;let reportedGross:number|null=null;
  const series=(flow?.rows||[]).map(row=>{fees+=row.fee_quote;if(row.type==='REALIZED_PNL')reportedGross=(reportedGross??0)+row.amount_quote;
    return {...row,fees_cumulative:fees,gross_realized:reportedGross,net_realized:reportedGross===null?null:reportedGross-fees};});
  const phase1=Object.entries(coverage?.phase_1h||{}).map(([phase,count])=>({phase,count}));
  const phase4=Object.entries(coverage?.phase_4h||{}).map(([phase,count])=>({phase,count}));
  function choosePoint(event:any) {const point=event?.activePayload?.[0]?.payload;if(point){setCursorTs(point.timestamp);if(point.trace_id)void select(point.trace_id);}}
  function lane(title:string,fields:{key:string;color:string}[]) {
    return <section className="p-3 border border-edge rounded bg-panel"><h3 className="text-sm">{title}</h3>
      {!series.length?<p className="text-xs text-muted py-6">Indisponible : aucune écriture comptable observée. Aucun NET_RETURN converti en equity.</p>:
        <ResponsiveContainer width="100%" height={150}><LineChart data={series} syncId="trace-finance" onClick={choosePoint}><CartesianGrid stroke="#293345" strokeDasharray="3 3"/><XAxis dataKey="timestamp" tick={{fontSize:9}} minTickGap={70}/><YAxis tick={{fontSize:9}}/><Tooltip contentStyle={{background:'#161e2c',borderColor:'#354052'}}/>{fields.map(f=><Line key={f.key} dataKey={f.key} stroke={f.color} dot={false} connectNulls={false}/>)}{cursorTs&&<ReferenceLine x={cursorTs} stroke="#e4c265"/>}</LineChart></ResponsiveContainer>}
    </section>;
  }
  return <div className="space-y-4"><TraceToolbar/>
    <section className="p-3 border border-edge rounded bg-panel"><h2 className="font-semibold">Écritures et rapprochement</h2>
      <p className="text-xs mt-2">Source financière: {flow?.financial_mode||'chargement'} · {flow?.reason||'journal avec références de source'}.</p>
      <p className="text-xs text-amber-300">Les plans hypothétiques ne sont pas des trades. Cash ≠ equity. Les frais de replay ne sont pas des frais compte réalisés.</p>
      <p className="text-xs mt-1">Curseur partagé UTC: {cursorTs||'aucune sélection'} · sélectionner dans le graphe ou les événements synchronise cette vue.</p>
      {error&&<p role="alert" className="text-red-300">{error}</p>}
    </section>
    <div className="grid lg:grid-cols-2 gap-4">
      <section className="border border-edge rounded bg-panel p-3"><h3>Couverture phase 1h · décisions réellement journalisées</h3><ResponsiveContainer width="100%" height={170}><BarChart data={phase1}><CartesianGrid stroke="#293345"/><XAxis dataKey="phase" tick={{fontSize:10}}/><YAxis tick={{fontSize:10}}/><Tooltip contentStyle={{background:'#161e2c'}}/><Bar dataKey="count" fill="#60a5fa"/></BarChart></ResponsiveContainer></section>
      <section className="border border-edge rounded bg-panel p-3"><h3>Couverture phase 4h</h3><ResponsiveContainer width="100%" height={170}><BarChart data={phase4}><XAxis dataKey="phase" tick={{fontSize:9}}/><YAxis tick={{fontSize:10}}/><Tooltip contentStyle={{background:'#161e2c'}}/><Bar dataKey="count" fill="#a78bfa"/></BarChart></ResponsiveContainer></section>
    </div>
    <section className="p-3 border border-edge rounded bg-panel"><h3>1 · Capital et repli</h3><p className="text-xs text-muted py-4">{flow?.equity_unavailable_reason||'Valuations de marché et solde requis ; série non disponible.'}</p></section>
    {lane('2 · Cash observé (distinct de l’equity)',[{key:'cash_after',color:'#34d399'}])}
    {lane('3 · Frais cumulés / P&L réalisé brut et net rapportés', [{key:'fees_cumulative',color:'#fbbf24'},{key:'gross_realized',color:'#60a5fa'},{key:'net_realized',color:'#34d399'}])}
    <section className="p-3 border border-edge rounded bg-panel"><h3>4 · Positions / fills observés</h3>
      {series.filter(r=>r.type==='BUY_FILL'||r.type==='SELL_FILL').length?<table className="text-xs w-full"><tbody>{series.filter(r=>r.type==='BUY_FILL'||r.type==='SELL_FILL').map(r=><tr key={r.ledger_entry_id} onClick={()=>r.trace_id&&void select(r.trace_id,true)} className="cursor-pointer"><td>{r.timestamp}</td><td>{r.type}</td><td>{r.position_id}</td><td>{r.qty} @ {r.price}</td><td>{r.financial_mode}</td></tr>)}</tbody></table>:<p className="text-xs text-muted py-4">Aucun fill ni position ouvert/fermé observé dans ce run.</p>}
    </section>
    <section className="p-3 border border-edge rounded bg-panel"><h3>5 · Risque, resets, régime</h3><p className="text-xs text-muted py-4">Régime non calculé par l'adaptateur diagnostic ; resets et mouvements financiers non exécutés. Les refus de risque restent liés aux nœuds et événements de décision.</p></section>
  </div>;
}
