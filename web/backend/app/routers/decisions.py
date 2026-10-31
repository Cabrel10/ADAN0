"""GET-only observability API. Closed schemas are shared with the recorder."""
from datetime import datetime, timezone
import hmac
import json
import os
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from ..services import decision_service as store
from adan_trading_bot.instrumentation.trace_schema import Reason, RoutingStatus, NodeStatus, REASON_STATUS

async def admission(request: Request):
    token=os.getenv('ADAN_OBSERVABILITY_TOKEN')
    if token:
        if not hmac.compare_digest(request.headers.get('authorization',''), 'Bearer '+token):
            raise HTTPException(401,'Observability authentication required')
    # Requests arriving on loopback (direct or via local Nginx HTTP Basic Auth proxy on 8890)
    # are admitted. If --proxy-headers rewrites request.client.host to the remote IP, we also
    # allow requests when ADAN_ALLOW_PROXIED_READONLY=1 (default 1 for the read-only cockpit).
    allow_proxied=os.getenv('ADAN_ALLOW_PROXIED_READONLY','1')=='1'
    client_host=request.client.host if request.client else None
    if not token and not allow_proxied and client_host not in ('127.0.0.1','::1','testclient'):
        raise HTTPException(403,'Loopback-only diagnostic API; configure authentication for remote access')
    origin=request.headers.get('origin')
    host_hdr=request.headers.get('host','')
    allowed=set(os.getenv('ADAN_OBSERVABILITY_ORIGINS','http://localhost:5180,http://127.0.0.1:5180,http://127.0.0.1:8770,http://127.0.0.1:8890,http://localhost:8890').split(','))
    if origin and origin not in allowed:
        # Also allow same-host origin (e.g. http://<vps-ip>:8890 -> Host: <vps-ip>:8890)
        if not (host_hdr and origin in (f'http://{host_hdr}', f'https://{host_hdr}')):
            raise HTTPException(403,'Origin not allowed')

router=APIRouter(tags=['Decision observability'],dependencies=[Depends(admission)])

def run_or_default(run):
    if run:return run
    rows=store.runs()
    if not rows:raise HTTPException(404,'No diagnostic runs')
    return max(rows,key=lambda r:r.get('created_at',''))['run_id']

def guard(function,*args,**kwargs):
    try:return function(*args,**kwargs)
    except FileNotFoundError:raise HTTPException(404,'Run or trace not found') from None
    except (ValueError,KeyError):raise HTTPException(422,'Invalid trace request/artifact') from None

def iso(value):
    if value is None:return None
    if value.tzinfo is None:value=value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace('+00:00','Z')

@router.get('/api/trace/schema')
def schema():
    return {'schema_version':1,'routing_statuses':[s.value for s in RoutingStatus],
            'node_statuses':[s.value for s in NodeStatus],'reason_status':{k.value:v.value for k,v in REASON_STATUS.items()}}

@router.get('/api/observability/runs')
def runs():return {'runs':guard(store.runs)}

@router.get('/api/runs/{run}/manifest')
def manifest(run:str):return guard(store.manifest,run)

@router.get('/api/decisions')
@router.get('/api/runs/{run}/decisions')
def decisions(run:str,status:RoutingStatus|None=None,admission_status:RoutingStatus|None=None,
    reason:Reason|None=None,asset:str|None=None,from_ts:datetime|None=Query(None,alias='from'),
    to_ts:datetime|None=Query(None,alias='to'),limit:int=Query(100,ge=1,le=500),cursor:str|None=Query(None,max_length=2048)):
    if from_ts and to_ts and from_ts>to_ts:raise HTTPException(422,'Reversed temporal interval')
    return guard(store.page,run_or_default(run),limit=limit,cursor=cursor,status=status.value if status else None,
        admission_status=admission_status.value if admission_status else None,reason=reason.value if reason else None,
        asset=asset,from_ts=iso(from_ts),to_ts=iso(to_ts))

@router.get('/api/decision/{identifier}')
@router.get('/api/decisions/{identifier}')
@router.get('/api/runs/{run}/decisions/{identifier}')
def decision(identifier:str,run:str):return guard(store.detail,run_or_default(run),identifier)

@router.get('/api/runs/{run}/events')
def events(run:str,decision_id:str|None=None,status:RoutingStatus|None=None,reason:Reason|None=None,
           limit:int=Query(100,ge=1,le=500),cursor:str|None=None):
    return guard(store.page,run,'events',limit,cursor,decision_id=decision_id,status=status.value if status else None,
                 reason=reason.value if reason else None)

@router.get('/api/runs/{run}/integrity')
def integrity(run:str):return guard(store.integrity,run)

@router.get('/api/runs/{run}/coverage')
def coverage(run:str):
    info=guard(store.integrity,run)
    return {key:info[key] for key in ('phase_1h','phase_4h','admission_counts','routing_counts','decision_count','plan_rows')}

@router.get('/api/financial-flow')
@router.get('/api/runs/{run}/flow')
def financial_flow(run:str,limit:int=Query(1000,ge=1,le=5000),cursor:str|None=None):
    return guard(store.financial_flow,run_or_default(run),limit,cursor)

@router.get('/api/runs/{run}/orders/{order_id}')
def order(run:str,order_id:str):
    from adan_trading_bot.instrumentation.decision_trace import iter_rows
    from adan_trading_bot.instrumentation.trace_schema import ID_RE
    if not ID_RE.fullmatch(order_id):raise HTTPException(422,'Invalid order ID')
    folder=guard(store.directory,run)
    rows=[r for r in iter_rows(folder,'ledger') if r.get('order_id')==order_id]
    if not rows:raise HTTPException(404,'No observed order with this ID')
    return {'order_id':order_id,'ledger':rows,'decision_ids':sorted({r['decision_id'] for r in rows if r.get('decision_id')})}

@router.get('/api/session/current')
def session():
    rows=guard(store.runs)
    if not rows:return {'status':'unavailable','run':None,'last_event':None,'metrics':None}
    run=max(rows,key=lambda r:r.get('created_at',''));folder=guard(store.directory,run['run_id'])
    summary_path=store.file_path(folder,'summary.json')
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else None
    last=None
    files=sorted(folder.glob('events*.jsonl'),key=lambda p:(p.name!='events.jsonl',p.name))
    if files:
        with store.file_path(folder,files[-1].name).open('rb') as f:
            f.seek(max(0,files[-1].stat().st_size-2*1024*1024))
            lines=f.read().splitlines()
            for line in reversed(lines):
                try:last=json.loads(line);break
                except ValueError:continue
    return {'status':'closed' if summary else 'recording_or_interrupted','run':run,'last_event':last,
            'stage_reached':last.get('type') if last else None,'metrics':summary}
