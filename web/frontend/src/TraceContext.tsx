import { createContext, useContext, useEffect, useState, ReactNode } from 'react';

export type View = 'Decision Graph' | 'Event Stream' | 'Financial Flow';
export type Routing = 'accepted' | 'refused' | 'blocked';
export interface TraceNode { stage_id: string; status: string; reason_code: string; dependencies: string[]; inputs: Record<string,unknown>; outputs: Record<string,unknown>; duration_ms: number; unavailable: Record<string,string>; rule_ids: string[] }
export interface Trace { trace_id: string; decision_id: string; run_id: string; timestamp: string; step: number; asset: string; admission_status: Routing; admission_reason: string; routing_status: Routing; routing_reason_code: string; nodes: TraceNode[]; plans_top: unknown[]; plans_evaluated: number; action_requested: string; action_executed: string; state_hash: string; event_ids: string[]; order_ids: string[]; position_ids: string[]; ledger_entry_ids: string[]; unavailable: Record<string,string>; details?: unknown; events?: unknown[]; ledger?: unknown[]; phase_1h: number }
export interface Run { run_id: string; run_mode: string; source: string; code_commit: string; fee_verified: boolean; fees_rt: number; financial_mode: string; selected_decisions: number; feature_names: string[]; group_counts: Record<string,number>; pipeline_scope: string }
export async function traceGet<T>(path: string): Promise<T> {
  const response = await fetch(path, { credentials: 'same-origin' });
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`);
  return response.json() as Promise<T>;
}
interface Selection { runs: Run[]; run: Run | null; chooseRun: (id:string)=>void; selected: Trace | null; select: (id:string,open?:boolean)=>Promise<void>; cursorTs: string | null; setCursorTs: (ts:string|null)=>void; error: string | null; navigate: (view:View)=>void }
const Context = createContext<Selection | null>(null);
export function TraceProvider({children,navigate}: {children:ReactNode;navigate:(view:View)=>void}) {
  const [runs,setRuns] = useState<Run[]>([]); const [runId,setRunId] = useState('');
  const [selected,setSelected] = useState<Trace|null>(null); const [cursorTs,setCursorTs] = useState<string|null>(null);
  const [error,setError] = useState<string|null>(null);
  useEffect(()=>{ let active=true;
    const refresh=()=>traceGet<{runs:Run[]}>('/api/observability/runs').then(r=>{ if(active){setRuns(r.runs);setRunId(id=>id || r.runs[0]?.run_id || '');setError(null);}}).catch(e=>active&&setError(String(e)));
    refresh(); const timer=setInterval(refresh,15000); return ()=>{active=false;clearInterval(timer);};
  },[]);
  const run=runs.find(r=>r.run_id===runId)||null;
  function chooseRun(id:string) {setRunId(id);setSelected(null);setCursorTs(null);setError(null);}
  async function select(id:string,open=false) {
    if(!run)return;
    try {const trace=await traceGet<Trace>(`/api/decisions/${encodeURIComponent(id)}?run=${encodeURIComponent(run.run_id)}`);
      setSelected(trace);setCursorTs(trace.timestamp);setError(null);if(open)navigate('Decision Graph');
    } catch(e){setError(String(e));}
  }
  return <Context.Provider value={{runs,run,chooseRun,selected,select,cursorTs,setCursorTs,error,navigate}}>{children}</Context.Provider>;
}
export function useTrace() {const value=useContext(Context);if(!value)throw new Error('Shared trace provider required');return value;}
export const technicalColor = (status:string) => ({SUCCESS:'#16865c',SHORT_CIRCUITED:'#b67f15',FAILED:'#bb354d',NOT_EXECUTED:'#596273'}[status] || '#596273');
export function TraceToolbar() {
  const {runs,run,chooseRun,error}=useTrace();
  return <section className="p-3 rounded border border-edge bg-panel space-y-2">
    <div className="flex gap-3 items-center flex-wrap"><strong>ADAN0 · Trace cockpit</strong>
      <label>Run <select aria-label="Trace run" value={run?.run_id||''} onChange={e=>chooseRun(e.target.value)} className="bg-panel border border-edge rounded p-1">{runs.map(r=><option key={r.run_id} value={r.run_id}>{r.run_id}</option>)}</select></label>
      <span className="text-xs text-muted">SPOT · BUY / SELL_EXIT / HOLD · READ ONLY</span>
    </div>
    {run && <><p className="text-xs">Mode: <b>{run.run_mode}</b> · Source: {run.source} · Code: <code>{run.code_commit.slice(0,12)}</code></p>
      <p className="text-xs text-amber-300">{run.fee_verified?'Account fee evidence verified':'FEE_TIER_UNVERIFIED — configured costs only; no performance claim'} · {run.pipeline_scope}</p></>}
    {!runs.length&&!error&&<p>No trace runs available. No demonstration data injected.</p>}
    {error&&<p role="alert" className="text-red-300">{error}</p>}
  </section>;
}
