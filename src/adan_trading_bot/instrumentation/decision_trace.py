"""Explicitly enabled diagnostic recorder. Never calls exchange/training code."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import threading
import uuid
from datetime import datetime, timezone
from .trace_schema import Decision, Event, LedgerEntry, Node, ID_RE, Reason, REASON_STATUS, canonical, digest, safe

WORKSPACE = Path('/home/ubuntu/webapp').resolve()

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def stable_ids(run_id, asset, step, timestamp):
    key = f'{run_id}|{asset}|{step}|{timestamp}'
    trace = uuid.uuid5(uuid.NAMESPACE_URL, key).hex
    return trace, 'd_' + trace

def iter_rows(directory, kind, errors=None):
    """Streaming, bounded line reader; partial tails remain on disk as evidence."""
    files = sorted(Path(directory).glob(kind + '*.jsonl'), key=lambda p: (p.name != kind+'.jsonl', p.name))
    for file in files:
        if file.is_symlink(): raise ValueError('Symlinked journal forbidden')
        with file.open('rb') as handle:
            while True:
                offset = handle.tell()
                raw = handle.readline(2*1024*1024)
                if not raw: break
                if len(raw) >= 2*1024*1024: raise ValueError('Journal line exceeds bound')
                try:
                    if not raw.endswith(b'\n'): raise ValueError('incomplete tail')
                    row = json.loads(raw)
                    if not isinstance(row,dict): raise ValueError('Not an object')
                except (ValueError,UnicodeError) as error:
                    if errors is not None: errors.append({'file':file.name,'offset':offset,'error':str(error)[:100]})
                    continue
                yield row

class TraceRecorder:
    def __init__(self, root, run_id, *, enabled=False, max_bytes=64*1024*1024):
        if not enabled: raise ValueError('Recorder must be explicitly enabled for diagnostics')
        if not ID_RE.fullmatch(run_id): raise ValueError('Invalid run identifier')
        self.root = Path(root).resolve()
        if not self.root.is_relative_to(WORKSPACE): raise ValueError('Write outside workspace')
        self.root.mkdir(parents=True,exist_ok=True)
        raw_dir = self.root/run_id
        if raw_dir.is_symlink(): raise ValueError('Symlink run forbidden')
        raw_dir.mkdir(exist_ok=True)
        self.directory = raw_dir.resolve()
        if not self.directory.is_relative_to(self.root): raise ValueError('Run escaped root')
        self.run_id = run_id
        self.max_bytes = max_bytes
        self.lock = threading.RLock()
        self.lease = (self.directory/'.writer.lock').open('a+b')
        try: fcntl.flock(self.lease.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.lease.close(); raise ValueError('Run already has an active writer') from None
        self.closed = False
        self.ids = {'decisions':set(), 'events':set(), 'ledger':set()}
        self.errors = []
        self.ledger_seq = 0; self.prev_hash = '0'*64; self.cash = None; self.inventory = {}
        for kind,key in [('decisions','decision_id'),('events','event_id'),('ledger','ledger_entry_id')]:
            for row in iter_rows(self.directory,kind,self.errors):
                if row[key] in self.ids[kind]: raise ValueError('Existing duplicate ID')
                self.ids[kind].add(row[key])
                if kind=='ledger':
                    self.ledger_seq=row['seq']; self.prev_hash=row['hash']; self.cash=row['cash_after']
                    position=row.get('position_id')
                    if row['type']=='BUY_FILL':self.inventory[position]=self.inventory.get(position,0)+row['qty']
                    elif row['type']=='SELL_FILL':self.inventory[position]=self.inventory.get(position,0)-row['qty']
        # Append a separator instead of truncating/replacing an interrupted line.
        for path in self.directory.glob('*.jsonl'):
            if path.is_symlink(): raise ValueError('Symlink journal forbidden')
            if path.stat().st_size:
                with path.open('rb') as h:
                    h.seek(-1,os.SEEK_END); tail=h.read(1)
                if tail!=b'\n':
                    with path.open('ab') as h: h.write(b'\n'); h.flush(); os.fsync(h.fileno())

    def start_run(self, manifest):
        with self.lock:
            data=safe({'schema_version':1,'run_id':self.run_id,'created_at':utcnow(),**manifest})
            target=self.directory/'manifest.json'
            if target.exists():
                old=json.loads(target.read_text())
                for key in ('run_id','run_mode','config_sha256','dataset_sha256'):
                    if old.get(key)!=data.get(key): raise ValueError('Resume manifest mismatch')
                self.manifest=old
                if self.errors:
                    self.record_event(type='RECOVERY',reason_code=Reason.RECOVERED_INCOMPLETE_RECORD,
                                      observations={'records':self.errors})
                return old
            with target.open('x') as h:
                h.write(canonical(data)+'\n');h.flush();os.fsync(h.fileno())
            self.manifest=data
            for kind in ('decisions','events','ledger'):
                (self.directory/(kind+'.jsonl')).touch(exist_ok=True)
            self.record_event(type='RUN_STARTED',reason_code=Reason.OK)
            return data

    def _append(self, kind, row, key):
        with self.lock:
            if self.closed: raise ValueError('Recorder closed')
            if row[key] in self.ids[kind]: raise ValueError('Duplicate '+key)
            payload=(canonical(safe(row))+'\n').encode()
            if len(payload)>1024*1024: raise ValueError('Store large details separately')
            files=sorted(self.directory.glob(kind+'*.jsonl'),key=lambda p:(p.name!=kind+'.jsonl',p.name))
            path=files[-1] if files else self.directory/(kind+'.jsonl')
            if path.stat().st_size+len(payload)>self.max_bytes and path.stat().st_size:
                path=self.directory/f'{kind}.{len(files):06d}.jsonl'
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            try:
                written=os.write(fd,payload)
                if written!=len(payload): raise OSError('Partial append')
                os.fsync(fd)
            finally: os.close(fd)
            self.ids[kind].add(row[key])
        return row

    def record_node(self, **values):
        return Node.model_validate(safe(values)).model_dump(mode='json')

    def record_decision(self, decision, details=None):
        with self.lock:
            row=decision.model_dump(mode='json') if isinstance(decision,Decision) else safe(decision)
            if row['decision_id'] in self.ids['decisions']: raise ValueError('Duplicate decision_id')
            if details is not None:
                detail_dir=self.directory/'details';detail_dir.mkdir(exist_ok=True)
                if not ID_RE.fullmatch(row['trace_id']): raise ValueError('Invalid trace')
                relative='details/'+row['trace_id']+'.json'
                with (self.directory/relative).open('x') as h:
                    h.write(canonical(safe(details))+'\n');h.flush();os.fsync(h.fileno())
                row={**row,'details_ref':relative}
            row=Decision.model_validate(row).model_dump(mode='json')
            if row['run_id']!=self.run_id: raise ValueError('Run mismatch')
            return self._append('decisions',row,'decision_id')

    def record_event(self, **values):
        reason=Reason(values.pop('reason_code',Reason.OK))
        row=Event.model_validate(safe({'run_id':self.run_id,'event_id':uuid.uuid4().hex,
            'timestamp':utcnow(),'status':REASON_STATUS[reason], 'reason_code':reason,**values})).model_dump(mode='json')
        if row['run_id']!=self.run_id: raise ValueError('Run mismatch')
        return self._append('events',row,'event_id')

    def record_ledger_entry(self, observation):
        """Caller supplies a real source_ref+hash; never create fills from outcomes."""
        with self.lock:
            row=safe(dict(observation))
            source=Path(row['source_ref']).resolve()
            if not source.is_relative_to(WORKSPACE) or not source.is_file(): raise ValueError('Existing journal source required')
            import hashlib
            if hashlib.sha256(source.read_bytes()).hexdigest()!=row['source_sha256']:
                raise ValueError('Ledger source hash mismatch')
            row.update(run_id=self.run_id,seq=self.ledger_seq+1,prev_hash=self.prev_hash)
            row['hash']='0'*64
            valid=LedgerEntry.model_validate(row).model_dump(mode='json')
            valid['hash']=digest({k:v for k,v in valid.items() if k!='hash'})
            expected=valid['cash_after'] if self.cash is None and valid['type']=='INIT' else self.cash
            if expected is None: raise ValueError('Ledger must start with observed INIT')
            if valid['type']=='BUY_FILL': expected-=valid['amount_quote']+valid['fee_quote']
            elif valid['type']=='SELL_FILL': expected+=valid['amount_quote']-valid['fee_quote']
            elif valid['type']=='FEE': expected-=valid['fee_quote']
            # REALIZED_PNL is informational: proceeds already include PNL.
            if abs(expected-valid['cash_after'])>1e-8: raise ValueError('Cash reconciliation failed')
            position=valid['position_id']
            if valid['type'] in ('BUY_FILL','SELL_FILL') and (not position or not valid['order_id'] or valid['qty']<=0):
                raise ValueError('Fill requires order/position references and positive quantity')
            if valid['type']=='SELL_FILL' and self.inventory.get(position,0)<valid['qty']:
                raise ValueError('SELL exceeds owned inventory')
            self._append('ledger',valid,'ledger_entry_id')
            self.ledger_seq=valid['seq'];self.prev_hash=valid['hash'];self.cash=valid['cash_after']
            if valid['type']=='BUY_FILL':self.inventory[position]=self.inventory.get(position,0)+valid['qty']
            elif valid['type']=='SELL_FILL':self.inventory[position]-=valid['qty']
            return valid

    def close_run(self, summary=None):
        with self.lock:
            if not self.closed:
                self.record_event(type='RUN_CLOSED',reason_code=Reason.OK,observations=summary or {})
                self.closed=True
                fcntl.flock(self.lease.fileno(),fcntl.LOCK_UN);self.lease.close()

    def __enter__(self): return self
    def __exit__(self, exc_type, exc, tb):
        self.close_run({'terminated_with_error':exc_type is not None})
