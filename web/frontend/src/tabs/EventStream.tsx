import { useEffect, useState } from 'react';
import { traceGet, Trace, TraceToolbar, useTrace } from '../TraceContext';

export default function EventStream() {
  const {run,select}=useTrace(); const [rows,setRows]=useState<Trace[]>([]);
  const [status,setStatus]=useState('');const [reason,setReason]=useState('');const [asset,setAsset]=useState('');
  const [from,setFrom]=useState('');const [to,setTo]=useState('');const [cursor,setCursor]=useState<string|null>(null);
  const [next,setNext]=useState<string|null>(null);const [error,setError]=useState('');
  const [schema,setSchema]=useState<{reason_status:Record<string,string>}>({reason_status:{}});
  const [integrity,setIntegrity]=useState<{decision_count:number;admission_counts:Record<string,number>;routing_counts:Record<string,number>;duplicate_ids:number;orphan_events:number}|null>(null);
  useEffect(()=>{traceGet<typeof schema>('/api/trace/schema').then(setSchema).catch(e=>setError(String(e)));},[]);
  useEffect(()=>{setCursor(null);setRows([]);setNext(null);},[run?.run_id,status,reason,asset,from,to]);
  useEffect(()=>{let active=true;if(!run)return;
    const query=new URLSearchParams({run:run.run_id,limit:'100'});
    for(const [key,value] of Object.entries({status,reason,asset,from:from?from+':00Z':'',to:to?to+':00Z':''}))if(value)query.set(key,value);
    if(cursor)query.set('cursor',cursor);
    traceGet<{rows:Trace[];next_cursor:string|null}>(`/api/decisions?${query}`).then(r=>{if(active){setRows(r.rows);setNext(r.next_cursor);setError('');}}).catch(e=>active&&setError(String(e)));
    return ()=>{active=false;};
  },[run?.run_id,status,reason,asset,from,to,cursor]);
  useEffect(()=>{let active=true;if(!run)return;
    traceGet<typeof integrity>(`/api/runs/${encodeURIComponent(run.run_id)}/integrity`).then(r=>active&&setIntegrity(r)).catch(e=>active&&setError(String(e)));
    return ()=>{active=false;};
  },[run?.run_id]);
  const counts=rows.reduce<Record<string,number>>((c,row)=>({...c,[row.routing_status]:(c[row.routing_status]||0)+1}),{});
  return <div className="space-y-4"><TraceToolbar/>
    <section className="border border-edge rounded bg-panel p-3 space-y-3">
      <h2 className="font-semibold">Event Stream · décisions et événements liés</h2>
      <p className="text-xs text-muted">Chaque ligne est un résumé de décision journalisé. Cliquer ouvre le graphe et ses événements originaux. Les résultats d'admission ne sont pas des ordres acceptés.</p>
      {integrity&&<div className="flex gap-5 text-xs flex-wrap" data-testid="run-counters"><span>Journal entier: {integrity.decision_count} décisions</span><span>Admission: {Object.entries(integrity.admission_counts).map(([s,n])=>`${s}=${n}`).join(' · ')}</span><span>Routing: {Object.entries(integrity.routing_counts).map(([s,n])=>`${s}=${n}`).join(' · ')}</span><span>Doublons {integrity.duplicate_ids} · liens orphelins {integrity.orphan_events}</span></div>}
      <div className="flex flex-wrap gap-3 text-xs">
        <label>Routing <select aria-label="Routing status" className="bg-panel border border-edge p-1" value={status} onChange={e=>setStatus(e.target.value)}><option value="">Tous</option>{Array.from(new Set(Object.values(schema.reason_status))).map(s=><option key={s} value={s}>{s}</option>)}</select></label>
        <label>Motif <select aria-label="Reason" className="bg-panel border border-edge p-1 max-w-xs" value={reason} onChange={e=>setReason(e.target.value)}><option value="">Tous</option>{Object.keys(schema.reason_status).map(r=><option key={r}>{r}</option>)}</select></label>
        <label>Actif <input aria-label="Asset" className="bg-panel border border-edge p-1 w-24" value={asset} onChange={e=>setAsset(e.target.value)}/></label>
        <label>Depuis UTC <input aria-label="From UTC" type="datetime-local" className="bg-panel border border-edge p-1" value={from} onChange={e=>setFrom(e.target.value)}/></label>
        <label>Jusqu'à UTC <input aria-label="To UTC" type="datetime-local" className="bg-panel border border-edge p-1" value={to} onChange={e=>setTo(e.target.value)}/></label>
      </div>
      <p className="text-xs">Page filtrée ({rows.length} lignes, somme vérifiable): {Object.entries(counts).map(([s,n])=>`${s}=${n}`).join(' · ')||'aucune ligne'} · pages bornées à 100, sans chargement intégral.</p>
      {error&&<p role="alert" className="text-red-300">{error}</p>}
      <div className="overflow-auto max-h-[520px]"><table className="w-full text-xs text-left"><thead className="sticky top-0 bg-panel"><tr>{['Step / UTC','Actif','Demandée → exécutée','Admission','Routing / motif','Plans','trace_id'].map(h=><th className="p-2 border-b border-edge" key={h}>{h}</th>)}</tr></thead>
        <tbody>{rows.map(row=><tr key={row.trace_id} className="cursor-pointer hover:bg-white/5 border-b border-edge/50" onClick={()=>void select(row.trace_id,true)}>
          <td className="p-2">{row.step}<br/>{row.timestamp}</td><td>{row.asset}</td><td>{row.action_requested} → {row.action_executed}</td><td>{row.admission_status}<br/>{row.admission_reason}</td><td><span className={row.routing_status==='refused'?'text-amber-300':row.routing_status==='blocked'?'text-red-300':'text-green-300'}>{row.routing_status}</span><br/>{row.routing_reason_code}</td><td>{row.plans_evaluated}</td><td className="font-mono text-[10px]">{row.trace_id.slice(0,16)}…</td>
        </tr>)}</tbody></table></div>
      <div className="flex gap-4"><button className="text-info text-xs" disabled={!cursor} onClick={()=>setCursor(null)}>Première page</button><button className="text-info text-xs disabled:text-muted" disabled={!next} onClick={()=>setCursor(next)}>Page suivante</button></div>
    </section>
  </div>;
}
