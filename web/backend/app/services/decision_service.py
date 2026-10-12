"""Read-only streaming trace repository; never consumes outcome labels as money."""
from __future__ import annotations
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from adan_trading_bot.instrumentation.trace_schema import ID_RE, REASON_STATUS, NodeStatus, canonical, digest
from adan_trading_bot.instrumentation.decision_trace import iter_rows
from ..settings import REPO_ROOT

ROOT = REPO_ROOT/'data'/'observability'/'runs'

def root_path():
    root=Path(os.getenv('ADAN_TRACE_ROOT',str(ROOT))).resolve()
    if not root.is_relative_to(REPO_ROOT): raise ValueError('Trace root outside repository')
    return root

def directory(run_id):
    if not ID_RE.fullmatch(run_id): raise ValueError('Invalid run ID')
    root=root_path();path=root/run_id
    if path.is_symlink() or not path.is_dir() or not path.resolve().is_relative_to(root):
        raise FileNotFoundError('Unknown run')
    return path

def file_path(folder,name):
    path=folder/name
    if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):raise ValueError('Escaping artifact')
    return path

def manifest(run_id):
    return json.loads(file_path(directory(run_id),'manifest.json').read_text())

def runs():
    root=root_path()
    if not root.exists():return []
    rows=[]
    for path in sorted(root.iterdir()):
        if path.is_dir() and not path.is_symlink() and ID_RE.fullmatch(path.name):
            try:
                m=manifest(path.name)
                rows.append({'run_id':path.name,'id':path.name,'name':path.name,**m})
            except (ValueError,FileNotFoundError):continue
    return rows

def page(run_id, kind='decisions', limit=100, cursor=None, **filters):
    folder=directory(run_id)
    files=sorted(folder.glob(kind+'*.jsonl'),key=lambda p:(p.name!=kind+'.jsonl',p.name))
    fingerprint=digest({'run':run_id,'kind':kind,'filters':filters})
    idx=offset=0
    if cursor:
        try:
            c=json.loads(base64.urlsafe_b64decode(cursor+'='*(-len(cursor)%4)))
            if c['fingerprint']!=fingerprint:raise ValueError('Cursor filters/run changed')
            idx=int(c['file']);offset=int(c['offset'])
            if idx<0 or idx>=len(files) or offset<0 or offset>files[idx].stat().st_size:raise ValueError('Cursor bounds')
        except Exception:raise ValueError('Invalid cursor') from None
    rows=[];errors=[]
    def matches(r):
        for key,value in filters.items():
            if value is None or value=='':continue
            if key=='status' and r.get('routing_status',r.get('status'))!=value:return False
            if key=='admission_status' and r.get('admission_status')!=value:return False
            if key=='reason' and r.get('routing_reason_code',r.get('reason_code'))!=value:return False
            if key=='from_ts' and r.get('timestamp','')<value:return False
            if key=='to_ts' and r.get('timestamp','')>value:return False
            if key not in ('status','admission_status','reason','from_ts','to_ts') and r.get(key)!=value:return False
        return True
    for i in range(idx,len(files)):
        path=file_path(folder,files[i].name)
        with path.open('rb') as h:
            h.seek(offset if i==idx else 0)
            while True:
                raw=h.readline(2*1024*1024)
                if not raw:break
                if len(raw)>=2*1024*1024:raise ValueError('Oversized trace line')
                try:
                    if not raw.endswith(b'\n'):raise ValueError('incomplete_tail')
                    row=json.loads(raw)
                except ValueError:
                    if len(errors)<10:errors.append({'file':path.name,'offset':h.tell()-len(raw)})
                    continue
                if matches(row):rows.append(row)
                if len(rows)==limit:
                    cursor=base64.urlsafe_b64encode(canonical({'fingerprint':fingerprint,'file':i,'offset':h.tell()}).encode()).decode().rstrip('=')
                    return {'rows':rows,'next_cursor':cursor,'incomplete_records':errors}
    return {'rows':rows,'next_cursor':None,'incomplete_records':errors}

def detail(run_id, identifier):
    if not ID_RE.fullmatch(identifier):raise ValueError('Invalid trace/decision ID')
    folder=directory(run_id)
    for row in iter_rows(folder,'decisions'):
        if identifier not in (row['trace_id'],row['decision_id']):continue
        if row.get('details_ref'):
            relative=Path(row['details_ref'])
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid details reference')
            target=file_path(folder,str(relative))
            if target.stat().st_size>8*1024*1024:raise ValueError('Oversized details')
            row['details']=json.loads(target.read_text())
        row['events']=[e for e in iter_rows(folder,'events') if e.get('decision_id')==row['decision_id']]
        row['ledger']=[e for e in iter_rows(folder,'ledger') if e.get('decision_id')==row['decision_id']]
        row['manifest']=manifest(run_id)
        return row
    raise FileNotFoundError('Trace not found')

def integrity(run_id):
    folder=directory(run_id); errors=[];ids=set();traces=set();routing=Counter();admission=Counter();phases=Counter();phases4=Counter()
    plan_rows=duplicates=0
    for d in iter_rows(folder,'decisions',errors):
        duplicates+=int(d['decision_id'] in ids or d['trace_id'] in traces)
        ids.add(d['decision_id']);traces.add(d['trace_id']);routing[d['routing_status']]+=1
        admission[d['admission_status']]+=1;phases[d['phase_1h']]+=1;phases4[d['phase_4h']]+=1;plan_rows+=d['plans_evaluated']
    event_ids=set();orphans=0;closed=False;last=None
    for e in iter_rows(folder,'events',errors):
        duplicates+=int(e['event_id'] in event_ids);event_ids.add(e['event_id'])
        orphans+=int(bool(e.get('decision_id')) and e['decision_id'] not in ids)
        closed=closed or e['type']=='RUN_CLOSED';last=e
    seq=0;prev='0'*64;cash=None;ledger_errors=0;ledger_count=0
    for e in iter_rows(folder,'ledger',errors):
        ledger_count+=1
        expected=dict(e);stored=expected.pop('hash')
        ledger_errors+=int(e['seq']!=seq+1 or e['prev_hash']!=prev or digest(expected)!=stored)
        expected_cash=cash
        if e['type']=='INIT' and seq==0:expected_cash=e['cash_after']
        elif expected_cash is not None:
            if e['type']=='BUY_FILL':expected_cash-=e['amount_quote']+e['fee_quote']
            elif e['type']=='SELL_FILL':expected_cash+=e['amount_quote']-e['fee_quote']
            elif e['type']=='FEE':expected_cash-=e['fee_quote']
        ledger_errors+=int(expected_cash is None or abs(expected_cash-e['cash_after'])>1e-8)
        seq=e['seq'];prev=e['hash'];cash=e['cash_after']
    return {'decision_count':len(ids),'event_count':len(event_ids),'routing_counts':dict(routing),'admission_counts':dict(admission),
        'plan_rows':plan_rows,'phase_1h':{str(k):phases[k] for k in range(1,13)},'phase_4h':{str(k):phases4[k] for k in range(1,49)},
        'duplicate_ids':duplicates,'orphan_events':orphans,'ledger_count':ledger_count,'ledger_errors':ledger_errors,
        'cash_reconciled':ledger_count>0 and ledger_errors==0,'last_cash':cash,'incomplete_records':errors,
        'closed':closed,'last_event':last,'financial_available':ledger_count>0 and ledger_errors==0}

def financial_flow(run_id, limit=1000, cursor=None):
    m=manifest(run_id);p=page(run_id,'ledger',limit,cursor)
    return {**p,'run_id':run_id,'run_mode':m['run_mode'],'fee_verified':m['fee_verified'],
        'financial_mode':m['financial_mode'],'available':bool(p['rows']),
        'reason':None if p['rows'] else 'No executions or ledger observations; dataset outcomes are not equity',
        'series':p['rows'],'equity_series':[], 'equity_unavailable_reason':'Cash is not equity; market valuation observations required'}
