"""Isolated synthetic fixtures only; real replay evidence lives under data/observability."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from adan_trading_bot.instrumentation.trace_schema import Decision, Node, Reason, REASON_STATUS, RoutingStatus, digest
from adan_trading_bot.instrumentation.decision_trace import TraceRecorder, iter_rows, stable_ids
from app.routers.decisions import router
from app.services import decision_service as service

@pytest.fixture
def root(tmp_path,monkeypatch):
    monkeypatch.setenv('ADAN_TRACE_ROOT',str(tmp_path))
    monkeypatch.delenv('ADAN_OBSERVABILITY_TOKEN',raising=False)
    return tmp_path

def manifest():return {'run_mode':'diagnostic_fixture','source':'ISOLATED_SYNTHETIC_TEST','config_sha256':'c'*64,
    'dataset_sha256':'d'*64,'fee_verified':False,'financial_mode':'unavailable_no_executions'}

def decision(step=0,reason=Reason.OK):
    trace,identifier=stable_ids('unit-run','BTCUSDT',step,'2020-01-01T00:05:00Z')
    return Decision(run_id='unit-run',run_mode='diagnostic_fixture',source='ISOLATED_SYNTHETIC_TEST',
        trace_id=trace,decision_id=identifier,step=step,timestamp='2020-01-01T00:05:00Z',asset='BTCUSDT',
        state_hash='a'*64,config_sha256='c'*64,code_commit='unit',admitted_names_sha256='b'*64,
        group_counts={'bar_5m':8},phase_1h=1,phase_4h=1,nodes=[Node(stage_id='STATE',status='SUCCESS')],
        admission_status=REASON_STATUS[reason],admission_reason=reason,routing_status=REASON_STATUS[reason],routing_reason_code=reason)

def populate(root,n=3):
    with TraceRecorder(root,'unit-run',enabled=True,max_bytes=5000) as r:
        r.start_run(manifest())
        for step in range(n):
            d=decision(step,Reason.SL_INTERVAL_EMPTY if step%2 else Reason.MODEL_UNAVAILABLE)
            r.record_decision(d)
            r.record_event(type='DECISION_RECORDED',decision_id=d.decision_id,trace_id=d.trace_id,reason_code=d.routing_reason_code)
    return r

@pytest.mark.parametrize('reason',list(Reason))
def test_reason_has_one_status(reason):
    assert REASON_STATUS[reason] in RoutingStatus
    assert decision(reason=reason).routing_status==REASON_STATUS[reason]

@pytest.mark.parametrize('bad', ['SHORT','SELL','BUY_SHORT'])
def test_nonspot_actions_rejected(bad):
    with pytest.raises(ValueError):Decision.model_validate({**decision().model_dump(),'action_requested':bad})

def test_sell_without_inventory_rejected():
    with pytest.raises(ValueError):Decision.model_validate({**decision().model_dump(),'action_executed':'SELL_EXIT'})

def test_closed_taxonomy():
    with pytest.raises(ValueError):Decision.model_validate({**decision().model_dump(),'routing_reason_code':'unknown'})
    with pytest.raises(ValueError):Decision.model_validate({**decision().model_dump(),'routing_status':'blocked'})

def test_roundtrip_unavailable_and_stable_ids(root):
    r=populate(root)
    row=list(iter_rows(r.directory,'decisions'))[0]
    assert row['equity_after'] is None and row['fees'] is None
    assert row['trace_id']==decision().trace_id
    assert len(list(iter_rows(r.directory,'ledger')))==0

def test_duplicate_and_writer_lease(root):
    with TraceRecorder(root,'unit-run',enabled=True) as r:
        r.start_run(manifest());r.record_decision(decision())
        with pytest.raises(ValueError):r.record_decision(decision())
        with pytest.raises(ValueError):TraceRecorder(root,'unit-run',enabled=True)

@pytest.mark.parametrize('id',['../outside','a/b','..','/etc/passwd'])
def test_invalid_run_id(root,id):
    with pytest.raises(ValueError):TraceRecorder(root,id,enabled=True)

def test_disabled_by_default(root):
    with pytest.raises(ValueError):TraceRecorder(root,'unit-run')

def test_nonfinite_and_secrets(root):
    with TraceRecorder(root,'unit-run',enabled=True) as r:
        r.start_run(manifest())
        with pytest.raises(ValueError):r.record_event(type='DATA_RECEIVED',observations={'x':float('nan')})
        r.record_event(type='DATA_RECEIVED',observations={'api_key':'DO_NOT_EXPORT','nested':{'password':'DO_NOT_EXPORT'}})
    assert 'DO_NOT_EXPORT' not in (r.directory/'events.jsonl').read_text()

def test_rotation_threaded_writes(root):
    with TraceRecorder(root,'unit-run',enabled=True,max_bytes=1000) as r:
        r.start_run(manifest())
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda _:r.record_event(type='DATA_RECEIVED'),range(40)))
    rows=list(iter_rows(r.directory,'events'))
    assert len(rows)==42 and len({row['event_id'] for row in rows})==42
    assert len(list(r.directory.glob('events*.jsonl')))>1

def test_incomplete_tail_preserved_on_resume(root):
    r=populate(root)
    file=r.directory/'events.jsonl'
    original=file.read_bytes()
    with file.open('ab') as h:h.write(b'{"interrupted":')
    with TraceRecorder(root,'unit-run',enabled=True) as recovered:
        recovered.start_run(manifest())
        recovered.record_event(type='DATA_RECEIVED')
    assert file.read_bytes().startswith(original+b'{"interrupted":')
    errors=[];rows=list(iter_rows(r.directory,'events',errors))
    assert errors and any(row['type']=='RECOVERY' for row in rows)

def test_ledger_requires_real_source_and_reconciles(root):
    source=root/'source.json';source.write_text('{"fixture":true}')
    sourcehash=hashlib.sha256(source.read_bytes()).hexdigest()
    base={'timestamp':'2020-01-01T00:00:00Z','source_ref':str(source),'source_sha256':sourcehash,
          'financial_mode':'hypothetical_replay','asset':'BTCUSDT'}
    with TraceRecorder(root,'unit-run',enabled=True) as r:
        r.start_run(manifest())
        r.record_ledger_entry({**base,'ledger_entry_id':'l_init','type':'INIT','cash_after':20.5})
        r.record_ledger_entry({**base,'ledger_entry_id':'l_buy','type':'BUY_FILL','cash_after':9.4,
            'amount_quote':11.,'fee_quote':.1,'qty':.11,'price':100.,'position_id':'p1','order_id':'o1'})
        with pytest.raises(ValueError):r.record_ledger_entry({**base,'ledger_entry_id':'l_bad','type':'FEE','fee_quote':1.,'cash_after':9.4})
    result=service.integrity('unit-run')
    assert result['cash_reconciled'] and result['ledger_errors']==0
    path=r.directory/'ledger.jsonl';s=path.read_text();path.write_text(s.replace('20.5','20.6',1))
    assert service.integrity('unit-run')['ledger_errors']>0

@pytest.fixture
def client(root):
    populate(root,7)
    app=FastAPI();app.include_router(router)
    return TestClient(app)

def test_api_cursor_filters_links_counts(client):
    first=client.get('/api/decisions',params={'run':'unit-run','limit':2}).json()
    second=client.get('/api/decisions',params={'run':'unit-run','limit':2,'cursor':first['next_cursor']}).json()
    assert not {r['trace_id'] for r in first['rows']} & {r['trace_id'] for r in second['rows']}
    filtered=client.get('/api/decisions',params={'run':'unit-run','status':'refused'}).json()
    assert len(filtered['rows'])==3
    row=first['rows'][0]
    trace=client.get('/api/decisions/'+row['trace_id'],params={'run':'unit-run'}).json()
    assert trace['decision_id']==row['decision_id'] and len(trace['events'])==1
    integrity=client.get('/api/runs/unit-run/integrity').json()
    assert integrity['decision_count']==7 and integrity['duplicate_ids']==0 and integrity['orphan_events']==0
    assert sum(integrity['routing_counts'].values())==7

def test_api_unavailable_finance_never_synthesizes(client):
    r=client.get('/api/financial-flow',params={'run':'unit-run'}).json()
    assert r['rows']==[] and not r['available'] and r['equity_series']==[]

@pytest.mark.parametrize('path',['/api/runs/../manifest','/api/runs/%2e%2e/manifest','/api/runs/unknown/manifest'])
def test_api_traversal(client,path):assert client.get(path).status_code in (404,422)

def test_api_symlink(root,client):
    (root/'escaped').symlink_to(Path('/home/ubuntu'),target_is_directory=True)
    assert client.get('/api/runs/escaped/manifest').status_code==404

def test_api_unauthorized_and_origin(client,monkeypatch):
    monkeypatch.setenv('ADAN_OBSERVABILITY_TOKEN','unit-only-token')
    assert client.get('/api/observability/runs').status_code==401
    assert client.get('/api/observability/runs',headers={'Authorization':'Bearer unit-only-token'}).status_code==200
    assert client.get('/api/observability/runs',headers={'Authorization':'Bearer unit-only-token','Origin':'https://untrusted.invalid'}).status_code==403

def test_api_invalid_cursor_and_closed_enum(client):
    assert client.get('/api/decisions',params={'run':'unit-run','cursor':'../bad'}).status_code==422
    assert client.get('/api/decisions',params={'run':'unit-run','status':'bad'}).status_code==422
    assert client.post('/api/decisions').status_code==405
