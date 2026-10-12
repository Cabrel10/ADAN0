import { useEffect, useMemo, useState } from 'react';
import { ReactFlow, Background, Controls, Node, Edge, MarkerType } from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { traceGet, Trace, TraceToolbar, useTrace, technicalColor } from '../TraceContext';

export default function DecisionGraph() {
  const {run,selected,select}=useTrace(); const [traces,setTraces]=useState<Trace[]>([]);
  const [stage,setStage]=useState(''); const [error,setError]=useState('');
  useEffect(()=>{let active=true;if(!run)return;
    traceGet<{rows:Trace[]}>(`/api/decisions?run=${encodeURIComponent(run.run_id)}&limit=50`).then(r=>{
      if(active){setTraces(r.rows);if(!selected&&r.rows[0])void select(r.rows[0].trace_id);}
    }).catch(e=>active&&setError(String(e)));return ()=>{active=false;};
  },[run?.run_id]);
  useEffect(()=>{setStage(selected?.nodes.find(n=>n.status==='SHORT_CIRCUITED'||n.status==='FAILED')?.stage_id||selected?.nodes[0]?.stage_id||'');},[selected?.trace_id]);
  const nodes:Node[] = useMemo(()=>selected?.nodes.map((n,i)=>({id:n.stage_id,position:{x:(i%4)*230,y:Math.floor(i/4)*125},
    data:{label:<div className="text-left"><strong>{n.stage_id}</strong><div className="text-[10px] mt-1">{n.status}</div><div className="text-[9px] break-all mt-1">{n.reason_code==='OK'?'Output observed':n.reason_code}</div></div>},
    style:{width:195,minHeight:78,background:'#161e2c',color:'#e5edf6',border:`2px ${n.status==='NOT_EXECUTED'?'dashed':'solid'} ${technicalColor(n.status)}`,borderRadius:9}}))||[],[selected]);
  const edges:Edge[]=useMemo(()=>selected?.nodes.flatMap(n=>n.dependencies.map(d=>({id:d+'-'+n.stage_id,source:d,target:n.stage_id,
    style:{stroke:technicalColor(n.status),strokeDasharray:'5 4'},markerEnd:{type:MarkerType.ArrowClosed}})))||[],[selected]);
  const inspected=selected?.nodes.find(n=>n.stage_id===stage);
  return <div className="space-y-4"><TraceToolbar/>
    <section className="rounded border border-edge bg-panel p-3 space-y-2">
      <div className="flex gap-3 items-center flex-wrap"><h2>Decision Graph</h2>
        <select aria-label="Past decision" className="bg-panel border border-edge rounded max-w-lg p-1" value={selected?.trace_id||''} onChange={e=>void select(e.target.value)}>
          {selected&&!traces.some(t=>t.trace_id===selected.trace_id)&&<option value={selected.trace_id}>{selected.timestamp} · selected event</option>}
          {traces.map(t=><option key={t.trace_id} value={t.trace_id}>{t.step} · {t.timestamp} · {t.routing_reason_code}</option>)}
        </select><button className="text-info text-xs" onClick={()=>useNavigatePlaceholder()}>Read-only trace</button>
      </div>
      {selected&&<p className="text-xs text-muted" data-testid="selected-trace">trace_id: {selected.trace_id} · Admission: {selected.admission_status} / {selected.admission_reason} · Routing: {selected.routing_status} / {selected.routing_reason_code} · {selected.action_requested} → {selected.action_executed}</p>}
      <p className="text-xs">Technical status: <span style={{color:technicalColor('SUCCESS')}}>green SUCCESS</span> · <span style={{color:technicalColor('SHORT_CIRCUITED')}}>amber SHORT_CIRCUITED</span> · <span style={{color:technicalColor('FAILED')}}>red FAILED</span> · grey NOT_EXECUTED. HOLD is not a software error.</p>
      {error&&<p role="alert">{error}</p>}
    </section>
    <div className="flex flex-col xl:flex-row gap-4">
      <div className="bg-panel border border-edge rounded flex-1" style={{height:490,minWidth:0}}>
        <ReactFlow nodes={nodes} edges={edges} fitView minZoom={0.2} nodesDraggable={false} nodesConnectable={false} onNodeClick={(_,n)=>setStage(n.id)} colorMode="dark" aria-label="Causal decision graph"><Background/><Controls showInteractive={false}/></ReactFlow>
      </div>
      <aside className="border border-edge bg-panel rounded p-3 xl:w-[390px] space-y-3 max-h-[490px] overflow-auto" aria-label="Node inspector">
        <h3 className="font-semibold">{inspected?.stage_id||'Select a real trace node'}</h3>
        {inspected&&<><div className="flex gap-2"><span style={{color:technicalColor(inspected.status)}}>{inspected.status}</span><span className="text-xs">{inspected.reason_code}</span></div>
          <p className="text-xs">Duration {inspected.duration_ms.toFixed(3)} ms · {selected?.timestamp}</p>
          <h4 className="text-sm">Inputs / outputs / unavailable</h4><pre className="text-[10px] whitespace-pre-wrap break-all">{JSON.stringify({inputs:inspected.inputs,outputs:inspected.outputs,unavailable:inspected.unavailable,rules:inspected.rule_ids},null,2)}</pre>
          <details><summary>Admitted variables and provenance</summary><pre className="text-[10px] whitespace-pre-wrap break-all">{JSON.stringify({groups:run?.group_counts,names:run?.feature_names,state_hash:selected?.state_hash,available_debug_details:selected?.details??null},null,2)}</pre></details>
          <details><summary>Actual candidates (not a predicted ranking)</summary><pre className="text-[10px] whitespace-pre-wrap">{JSON.stringify(selected?.plans_top,null,2)}</pre></details>
          <details><summary>Linked events / orders / positions / ledger</summary><pre className="text-[10px] whitespace-pre-wrap break-all">{JSON.stringify({events:selected?.events,order_ids:selected?.order_ids,position_ids:selected?.position_ids,ledger:selected?.ledger,unavailable:selected?.unavailable},null,2)}</pre></details>
        </>}
      </aside>
    </div>
  </div>;
}
function useNavigatePlaceholder() { /* deliberately no command/action path */ }
