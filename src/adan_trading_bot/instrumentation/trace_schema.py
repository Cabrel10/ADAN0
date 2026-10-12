"""Closed diagnostic trace contract; routing result is not technical node status."""
from __future__ import annotations
import hashlib
import json
import math
import re
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class RoutingStatus(str, Enum):
    ACCEPTED = 'accepted'
    REFUSED = 'refused'
    BLOCKED = 'blocked'

class NodeStatus(str, Enum):
    SUCCESS = 'SUCCESS'
    SHORT_CIRCUITED = 'SHORT_CIRCUITED'
    FAILED = 'FAILED'
    NOT_EXECUTED = 'NOT_EXECUTED'

class Reason(str, Enum):
    OK = 'OK'
    SL_INTERVAL_EMPTY = 'SL_INTERVAL_EMPTY'
    ATR_UNAVAILABLE = 'ATR_UNAVAILABLE'
    QUOTA_DAILY = 'QUOTA_DAILY'
    COOLDOWN = 'COOLDOWN'
    ANOMALY = 'ANOMALY'
    TRAP_REGIME = 'TRAP_REGIME'
    SWEEP_ABSENT = 'SWEEP_ABSENT'
    SWEEP_NOT_CONFIRMED = 'SWEEP_NOT_CONFIRMED'
    SHORT_FORBIDDEN_SPOT = 'SHORT_FORBIDDEN_SPOT'
    SHORT_REJECTED_CONTRACT = 'SHORT_REJECTED_CONTRACT'
    EV_NONPOSITIVE = 'EV_NONPOSITIVE'
    FEES_R_EXCEEDED = 'FEES_R_EXCEEDED'
    BELOW_MIN_NOTIONAL = 'BELOW_MIN_NOTIONAL'
    POSITION_OPEN = 'POSITION_OPEN'
    SELL_WITHOUT_INVENTORY = 'SELL_WITHOUT_INVENTORY'
    FEE_TIER_UNVERIFIED = 'FEE_TIER_UNVERIFIED'
    FEATURE_UNKNOWN = 'FEATURE_UNKNOWN'
    CONTRACT_HASH_MISMATCH = 'CONTRACT_HASH_MISMATCH'
    INTEGRITY_FAIL = 'INTEGRITY_FAIL'
    MODEL_UNAVAILABLE = 'MODEL_UNAVAILABLE'
    TRAINING_NOT_AUTHORIZED = 'TRAINING_NOT_AUTHORIZED'
    EXECUTION_ERROR = 'EXECUTION_ERROR'
    UPSTREAM_STOP = 'UPSTREAM_STOP'
    RECOVERED_INCOMPLETE_RECORD = 'RECOVERED_INCOMPLETE_RECORD'

REFUSALS = {Reason.SL_INTERVAL_EMPTY, Reason.QUOTA_DAILY, Reason.COOLDOWN,
    Reason.ANOMALY, Reason.TRAP_REGIME, Reason.SWEEP_ABSENT, Reason.SWEEP_NOT_CONFIRMED,
    Reason.SHORT_FORBIDDEN_SPOT, Reason.SHORT_REJECTED_CONTRACT, Reason.EV_NONPOSITIVE,
    Reason.FEES_R_EXCEEDED, Reason.BELOW_MIN_NOTIONAL, Reason.POSITION_OPEN,
    Reason.SELL_WITHOUT_INVENTORY}
REASON_STATUS = {r: (RoutingStatus.ACCEPTED if r == Reason.OK else
    RoutingStatus.REFUSED if r in REFUSALS else RoutingStatus.BLOCKED) for r in Reason}
ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$')
SECRET_RE = re.compile(r'api.?key|secret|password|authorization|credential|access.?token', re.I)

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False, default=str)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def safe(value):
    """Redact credentials recursively; forbid nonfinite numeric observations."""
    if isinstance(value, dict):
        return {str(k): '[REDACTED]' if SECRET_RE.search(str(k)) else safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite trace observation; use null with unavailable reason')
    if isinstance(value, str) and (re.search(r'\b(?:sk-|ghp_|github_pat_|Bearer )[A-Za-z0-9_\-]{12,}', value)):
        return '[REDACTED]'
    return value

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)

class Node(StrictModel):
    stage_id: str
    status: NodeStatus
    dependencies: list[str] = Field(default_factory=list)
    reason_code: Reason = Reason.OK
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    unavailable: dict[str, str] = Field(default_factory=dict)
    duration_ms: float = Field(default=0, ge=0)
    rule_ids: list[str] = Field(default_factory=list)

class Decision(StrictModel):
    schema_version: Literal[1] = 1
    run_id: str
    run_mode: Literal['offline_replay','mechanical_ppo','diagnostic_fixture','live_observer']
    source: str
    trace_id: str
    decision_id: str
    step: int = Field(ge=0)
    timestamp: str
    asset: str
    state_hash: str
    config_sha256: str
    code_commit: str
    admitted_names_sha256: str
    group_counts: dict[str,int]
    phase_1h: int = Field(ge=1, le=12)
    phase_4h: int = Field(ge=1, le=48)
    nodes: list[Node]
    admission_status: RoutingStatus
    admission_reason: Reason
    routing_status: RoutingStatus
    routing_reason_code: Reason
    action_requested: Literal['BUY','SELL_EXIT','HOLD'] = 'HOLD'
    action_executed: Literal['BUY','SELL_EXIT','HOLD'] = 'HOLD'
    plans_evaluated: int = Field(default=0, ge=0)
    plans_top: list[dict[str, Any]] = Field(default_factory=list, max_length=5)
    position_before: dict[str, Any] | None = None
    position_after: dict[str, Any] | None = None
    equity_before: float | None = None
    equity_after: float | None = None
    fees: float | None = None
    pnl: float | None = None
    event_ids: list[str] = Field(default_factory=list)
    order_ids: list[str] = Field(default_factory=list)
    position_ids: list[str] = Field(default_factory=list)
    ledger_entry_ids: list[str] = Field(default_factory=list)
    details_ref: str | None = None
    unavailable: dict[str,str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def consistency(self):
        for value in (self.run_id,self.trace_id,self.decision_id):
            if not ID_RE.fullmatch(value): raise ValueError('Invalid identifier')
        if self.routing_status != REASON_STATUS[self.routing_reason_code]:
            raise ValueError('Reason has exactly one routing status')
        if self.admission_status != REASON_STATUS[self.admission_reason]:
            raise ValueError('Reason has exactly one admission status')
        if self.action_executed == 'SELL_EXIT' and not self.position_before:
            raise ValueError('SELL without inventory')
        stages = [n.stage_id for n in self.nodes]
        if len(stages) != len(set(stages)): raise ValueError('Duplicate stage')
        seen = set()
        for n in self.nodes:
            if not set(n.dependencies) <= seen: raise ValueError('Noncausal stage dependency')
            seen.add(n.stage_id)
        return self

class Event(StrictModel):
    schema_version: Literal[1] = 1
    run_id: str
    event_id: str
    trace_id: str | None = None
    decision_id: str | None = None
    timestamp: str
    step: int | None = None
    asset: str | None = None
    type: Literal['RUN_STARTED','DATA_RECEIVED','DECISION_RECORDED','RUN_CLOSED','RECOVERY','ORDER_SENT','ORDER_FILLED','ORDER_REJECTED','POSITION_CLOSED','RISK_EVENT','RESET']
    status: RoutingStatus
    reason_code: Reason
    parent_event_ids: list[str] = Field(default_factory=list)
    observations: dict[str,Any] = Field(default_factory=dict)
    @model_validator(mode='after')
    def consistency(self):
        if self.status != REASON_STATUS[self.reason_code]: raise ValueError('Event reason/status mismatch')
        if not ID_RE.fullmatch(self.event_id): raise ValueError('Invalid event identifier')
        return self

class LedgerEntry(StrictModel):
    """Mirror of an actually journaled transaction, never inferred from labels."""
    ledger_entry_id: str
    run_id: str
    seq: int = Field(ge=1)
    timestamp: str
    source_ref: str
    source_sha256: str
    financial_mode: Literal['observed_virtual','observed_real','hypothetical_replay']
    type: Literal['INIT','BUY_FILL','SELL_FILL','FEE','REALIZED_PNL']
    decision_id: str | None = None
    trace_id: str | None = None
    order_id: str | None = None
    position_id: str | None = None
    asset: str
    qty: float = Field(default=0, ge=0)
    price: float | None = None
    amount_quote: float = 0
    fee_quote: float = Field(default=0, ge=0)
    cash_after: float = Field(ge=0)
    prev_hash: str
    hash: str
