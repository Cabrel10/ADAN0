# ADAN0 observability — architecture inspected 2026-10-12

## Existing web application
React 18.3.1 / Vite 5.4.21, TypeScript; `web/frontend/src/App.tsx` owns tabs.
Recharts 2.15.4 and lightweight-charts 4.2.0 already installed: reuse Recharts
for synchronized diagnostic lanes, add React Flow only for the decision graph.
No second frontend, no second chart library. Shared React context suffices for
selection; no redundant state-management package required. Table uses bounded
cursor pages (never loads the full journal into the browser).
FastAPI + Pydantic v2: `web/backend/app/main.py`, settings and services.
Existing API has NO authentication, wildcard CORS, and POST control/launch/stop
routes despite its read-only description. New observability router is GET-only;
new diagnostic server explicitly hides/disables legacy control writes, binds
loopback, rejects non-loopback origins. External publication needs authenticated
proxy; the loopback-only diagnostic API is not a production access-control claim.
Startup script expects missing `.venv`; reuse the existing trading_env Python.

## Real decision/finance paths
`MultiAssetChunkedEnv.step()` is legacy PPO, not System One. DO NOT hook the
System One recorder there. PortfolioManager stores actual virtual transactions;
ExecutionEngine has paper/live paths, with BUY inventory and SELL_EXIT. Its
journals are not a canonical hash-chained ledger. No live client will be created.
System One snapshot, availability, candidate factory, judgment core, gate,
risk, execution and lifecycle modules exist separately; no production orchestration
combines them. Existing smoke checkpoint was trained on invalid mixed-direction
dataset; not a validated SPOT policy. `require_training`, actual account fees and
production training gates remain unresolved.
Saved diagnostic datasets are hypothetical State×Plan alternatives, with synthetic
flat micro portfolio contexts. They are NOT executions; their NET_RETURN cannot
be turned into an equity history or ledger. Rejected states were NOT saved:
vetos must be recomputed from original causal OHLCV, not invented from totals.

## Integration boundary / planned files
- `instrumentation/trace_schema.py`: closed reason→routing taxonomy (accepted,
  refused, blocked), separate technical node status and strict Pydantic schemas.
- `instrumentation/decision_trace.py`: optional append-only JSONL recorder,
  stable IDs, single-writer/process lock, threaded serialization, tail recovery,
  rotation and integrity checks; references (not replacements) for actual ledgers.
- `policy/decision_pipeline.py`: small diagnostic orchestrator calls CURRENT
  snapshot/availability/factory/risk. Stops honestly before unavailable perception/
  judgment; future injected judgment adapter must provide real outputs. No orders.
- `instrumentation/replay_trace.py`: TRAIN/VAL raw causal replay and dataset
  admission export, including vetos. Mode/source and incomplete pipeline visible.
- Backend `routers/decisions.py`: stream readers, bounded cursor pages, same
  trace IDs across detail/events/flow; authorized root, symlink/traversal rejection.
- Frontend DecisionGraph/EventStream/FinancialFlow and shared selection context.
- Pytest/API + React/Vitest + browser tests. Financial panels stay unavailable
  unless journaled account/virtual execution observations actually exist.

## PPO study boundary
Git evidence must use the preserved pre-squash tag, not date correlation. Current
legacy PPO code remains in the tree; pivot was a documentary change, not removal
of its environment. A runnable legacy probe is needed before labeling a commit
"last functional". Mechanical small diagnostics may use configured fees; no
performance signoff, no TEST, no 500K, no live orders. Never mutate reward/settings
silently to make an ablation look successful. A/B/C and supervised comparison
must state whether equal-arm controls, training or only transition probes ran.
