"""ADAN0 Terminal — FastAPI backend (MVP).

Read-only Mission Control over the real training artifacts:
  - logs/training/train_v4_500k.log
  - logs/training/diagnostic_collapse_v4.csv
  - checkpoints/*.zip
  - config/config.yaml  (fees surfaced, never modified)

Serves the built frontend (web/frontend/dist) when present.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from . import settings
from .services import (
    analytics_service,
    checkpoint_service,
    config_service,
    control_service,
    log_service,
    metrics_engine,
    quant_research_service,
    system_service,
    telemetry_service,
)

OPENAPI_TAGS = [
    {"name": "Health", "description": "Liveness / readiness du backend."},
    {"name": "Training", "description": "Suivi temps réel du run 500k V4 : "
     "statut process, télémétrie collapse, verdict, log."},
    {"name": "Models", "description": "Checkpoints SB3 (checkpoints/*.zip)."},
    {"name": "Config", "description": "Extrait read-only de config.yaml — "
     "expose les frais (verrouillés) sans jamais les modifier."},
    {"name": "System", "description": "CPU / RAM / swap du VPS via psutil."},
    {"name": "Runs", "description": "Runs détectés (log + checkpoints)."},
    {"name": "Analytics", "description": "Trades, equity, matrices de métriques "
     "(Sharpe/Sortino/Calmar/PF/VaR/CVaR), registre de modèles, bougies OHLCV."},
    {"name": "Control", "description": "Pilotage de l'entraînement : "
     "Hyperparameter Lab, choix du worker, launch/stop. FRAIS VERROUILLÉS."},
    {"name": "Metrics", "description": "Metrics Engine fiable : métriques "
     "RECALCULÉES depuis les données brutes, avec provenance "
     "(value/computed_at/source/window) + Validator (dashboard vs recompute)."},
    {"name": "Agent", "description": "Endpoint unique machine-readable : un agent "
     "IA peut lire TOUT l'état fiable du système avec une seule URL."},
]

DESCRIPTION = """
**ADAN0 Terminal — Mission Control API** (lecture seule).

Observe les artefacts RÉELS produits par `scripts/train_parallel_agents.py` :
- `logs/training/train_v4_500k.log`
- `logs/training/diagnostic_collapse_v4.csv`
- `checkpoints/*.zip`
- `config/config.yaml` (frais exposés, **jamais modifiés** : commission 0.0025,
  round_trip_fees 0.005).

WebSocket temps réel : `ws://<host>/ws/training` (push toutes les 3 s).
"""

app = FastAPI(
    title="ADAN0 Terminal API",
    version="0.1.0",
    description=DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Observability additions are read-only; diagnostic server never launches training.
from .routers.decisions import router as decisions_router
app.include_router(decisions_router)

@app.middleware("http")
async def diagnostic_readonly(request, call_next):
    if os.getenv("ADAN_OBSERVABILITY_READONLY", "1") == "1" and request.method not in ("GET", "HEAD", "OPTIONS"):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail":"Read-only diagnostic server; commands disabled"},status_code=405)
    return await call_next(request)

@app.get("/api/health", tags=["Health"], summary="Statut du service")
def health() -> dict:
    return {"status": "ok", "service": "adan0-terminal"}


@app.get("/api/schema", tags=["Schema"],
         summary="Version du schéma d'observation (obs_schema) + fichiers actifs")
def schema() -> dict:
    """Expose the observation schema version + which telemetry/log files the
    dashboard is currently reading. Lets the frontend show a Schema/Version
    panel and detect obs_schema_v1(20) vs obs_schema_v2(28) checkpoints, so a
    stale/incompatible run can never be displayed silently."""
    import zipfile, glob as _glob, io, pickle
    try:
        import torch  # optional; precise dim inspection if present
    except Exception:
        torch = None

    def _ckpt_dim(path: str):
        """Return the portfolio_state input dim of a SB3 checkpoint.

        Strategy 1 (preferred, torch present): read policy.pth weights and
        take portfolio_proj.0.weight.shape[1].
        Strategy 2 (torch-free): unpickle the observation_space stored in the
        zip's 'data' member and read spaces['portfolio_state'].shape[0].
        Returns None if neither works.
        """
        # Strategy 1: torch weights
        if torch is not None:
            try:
                with zipfile.ZipFile(path) as z:
                    names = [n for n in z.namelist() if n.endswith("policy.pth")]
                    if names:
                        sd = torch.load(io.BytesIO(z.open(names[0]).read()), map_location="cpu")
                        for k, v in sd.items():
                            if k.endswith("portfolio_proj.0.weight") and hasattr(v, "shape"):
                                return int(v.shape[1])
            except Exception:
                pass
        # Strategy 2: torch-free / gymnasium-free. SB3 stores a human-readable
        # 'spaces' string in the zip's JSON 'data' member, e.g.
        #   'portfolio_state': Box(-inf, inf, (28,), float32)
        # Parse the dim straight out of that string.
        try:
            import json as _json, re as _re
            with zipfile.ZipFile(path) as z:
                if "data" not in z.namelist():
                    return None
                obj = _json.loads(z.read("data").decode("utf-8", "ignore"))
            osp = obj.get("observation_space", {})
            spaces_str = osp.get("spaces") if isinstance(osp, dict) else None
            if isinstance(spaces_str, str):
                m = _re.search(r"'portfolio_state':\s*Box\([^)]*?\(\s*(\d+)\s*,", spaces_str)
                if m:
                    return int(m.group(1))
        except Exception:
            return None
        return None

    active_ckpts = []
    try:
        for p in sorted(_glob.glob(str(settings.CHECKPOINTS_DIR / "*.zip")),
                        key=os.path.getmtime, reverse=True)[:5]:
            d = _ckpt_dim(p)
            active_ckpts.append({
                "name": os.path.basename(p),
                "portfolio_dim": d,
                "schema": ("obs_schema_v2" if d == 28 else
                           "obs_schema_v1" if d == 20 else "unknown"),
                "compatible": (d == settings.OBS_PORTFOLIO_DIM) if d is not None else None,
            })
    except Exception:
        pass

    return {
        "obs_schema_version": settings.OBS_SCHEMA_VERSION,
        "obs_portfolio_dim": settings.OBS_PORTFOLIO_DIM,
        "obs_total_layout": {
            "base": 20,
            "acm_capability_vector": 8,
            "acm_slots": ["can_open", "can_close", "free_slots_ratio",
                          "cash_ratio_for_trade", "risk_budget_remaining",
                          "max_size_remaining", "cooldown_active",
                          "capital_self_caused"],
        },
        "active_telemetry_csv": settings.resolve_telemetry_csv().name,
        "active_train_log": settings.resolve_train_log().name,
        "active_checkpoints": active_ckpts,
    }


@app.get("/api/training/status", tags=["Training"],
         summary="Statut du process d'entraînement + progression")
def training_status() -> dict:
    proc = system_service.training_process()
    prog = log_service.parse_progress()
    last_ts = prog.get("last_timestep")
    kind = proc.get("kind")
    target_steps = 3000 if kind and "system_one" in kind else settings.TARGET_TOTAL_STEPS
    if kind and "system_one" in kind:
        last_ts = None
    elapsed = proc.get("elapsed_sec") or 0
    steps_per_min = None
    if last_ts and elapsed:
        steps_per_min = round(last_ts / (elapsed / 60.0), 1)
    return {
        "process": proc,
        "last_timestep": last_ts,
        "target_steps": target_steps,
        "progress_pct": round(100.0 * (last_ts or 0) / target_steps, 2),
        "steps_per_min": steps_per_min,
        "has_errors": prog.get("has_errors"),
        "error_count": prog.get("error_count"),
        "last_error": prog.get("last_error"),
    }


@app.get("/api/training/telemetry", tags=["Training"],
         summary="Lignes de télémétrie collapse (CSV) après le step `since`")
def telemetry(since: int = 0) -> dict:
    rows = telemetry_service.read_telemetry(since=since)
    return {"rows": rows, "count": len(rows)}


@app.get("/api/training/collapse", tags=["Training"],
         summary="Verdict de collapse basé sur les FAITS (a0_std, HOLD%, illegal)")
def collapse() -> dict:
    return telemetry_service.collapse_verdict()


@app.get("/api/training/log", tags=["Training"],
         summary="N dernières lignes du log d'entraînement")
def log(tail: int = 200) -> dict:
    return {"lines": log_service.tail_lines(tail)}


@app.get("/api/checkpoints", tags=["Models"],
         summary="Liste des checkpoints SB3 (.zip)")
def checkpoints() -> dict:
    cks = checkpoint_service.list_checkpoints()
    return {"checkpoints": cks, "count": len(cks)}


@app.get("/api/config", tags=["Config"],
         summary="Config sûre (frais verrouillés + reward shaping + sandbox)")
def config() -> dict:
    return config_service.safe_config()


@app.get("/api/system", tags=["System"],
         summary="Stats système VPS (CPU/RAM/swap)")
def system() -> dict:
    return system_service.system_stats()


@app.get("/api/runs", tags=["Runs"],
         summary="Runs détectés (log + checkpoints)")
def runs() -> dict:
    """Detected runs = present log + checkpoints, summarized as one active run."""
    prog = log_service.parse_progress()
    proc = system_service.training_process()
    cks = checkpoint_service.list_checkpoints()
    # Derive run identity from the ACTIVE training log filename instead of a
    # hardcoded V4 label (the dashboard kept showing "DIAGNOSTIC-V4" long after
    # V29/V30 runs took over — see settings.resolve_train_log()).
    log_name = settings.resolve_train_log().name  # e.g. v30_500k.log
    run_id = log_name.rsplit(".", 1)[0] or "unknown_run"
    run_label = run_id.replace("_", " ").upper()
    return {
        "runs": [
            {
                "id": run_id,
                "name": f"{run_label} (scalper, BTC/USDT)",
                "status": "training" if proc.get("running") else "stopped",
                "last_timestep": prog.get("last_timestep"),
                "checkpoints": len(cks),
            }
        ]
    }


# ------------------------------- Analytics -------------------------------- #
@app.get("/api/analytics/registry", tags=["Analytics"],
         summary="Registre de modèles : backtests par checkpoint")
def analytics_registry() -> dict:
    return {"models": analytics_service.model_registry(),
            "named": analytics_service.named_backtests()}


@app.get("/api/analytics/named", tags=["Analytics"],
         summary="Backtests nommés (logs/validation/backtest_*.json)")
def analytics_named() -> dict:
    return {"backtests": analytics_service.named_backtests()}


@app.get("/api/analytics/equity", tags=["Analytics"],
         summary="Courbe d'equity reconstruite depuis les trades")
def analytics_equity() -> dict:
    data = analytics_service.load_trades(limit=5000)
    eq = analytics_service.equity_curve_from_trades(data["trades"])
    return {"points": eq, "file": data["file"]}


@app.get("/api/analytics/trades", tags=["Analytics"],
         summary="Trades trade-par-trade + courbe d'equity")
def analytics_trades(limit: int = 2000) -> dict:
    data = analytics_service.load_trades(limit=limit)
    eq = analytics_service.equity_curve_from_trades(data["trades"])
    return {**data, "equity": eq}


@app.get("/api/analytics/metrics", tags=["Analytics"],
         summary="Matrices de métriques (Sharpe/Sortino/Calmar/PF/VaR/CVaR…)")
def analytics_metrics(limit: int = 5000) -> dict:
    data = analytics_service.load_trades(limit=limit)
    return {
        "file": data["file"],
        "metrics": analytics_service.compute_metrics(data["trades"]),
        "confusion": analytics_service.confusion_buy_sell(data["trades"]),
    }


@app.get("/api/analytics/candles", tags=["Analytics"],
         summary="Bougies OHLCV par timeframe (5m/1h/4h) pour TradingView")
def analytics_candles(timeframe: str = "5m", limit: int = 500) -> dict:
    return analytics_service.candles(timeframe=timeframe, limit=limit)


# ----------------------------- Quant Research (A-E) ----------------------- #
@app.get("/api/quant/overview", tags=["QuantResearch"],
         summary="Section A & B : État des expériences, qualité d'entraînement, ablations MTF et challengers")
def quant_overview() -> dict:
    return metrics_engine.cached("quant_overview", 4.0, quant_research_service.get_experiments_overview)


@app.get("/api/quant/selection", tags=["QuantResearch"],
         summary="Section C : Qualité de sélection des trades, espérance en R, IC95 par blocs, scan et frais")
def quant_selection() -> dict:
    return metrics_engine.cached("quant_selection", 5.0, quant_research_service.get_selection_and_scan)


@app.get("/api/quant/data-audit", tags=["QuantResearch"],
         summary="Section E : Audit des données, manifests, oracle indépendant et non-fuite TRAIN/VAL/TEST")
def quant_data_audit() -> dict:
    return metrics_engine.cached("quant_data_audit", 10.0, quant_research_service.get_data_audit)


@app.get("/api/quant/mtf-state", tags=["QuantResearch"],
         summary="Section D : Diagnostic temporel et multi-timeframe 5m/1h/4h + plans candidats d'un état")
def quant_mtf_state(split: str = "val", state_index: int = 0) -> dict:
    return quant_research_service.inspect_mtf_state(split=split, state_index=state_index)


@app.get("/api/quant/trade-index", tags=["QuantResearch"],
         summary="Section D : index des états par issue réalisée (TP/SL/TIMEOUT) pour naviguer")
def quant_trade_index(split: str = "val") -> dict:
    return metrics_engine.cached("quant_trade_index_" + split, 30.0,
                                 lambda: quant_research_service.get_trade_index(split=split))


@app.get("/api/quant/plan-window", tags=["QuantResearch"],
         summary="Section D : bougies 5m réelles + marqueurs entrée/sortie/SL/TP/MFE/MAE d'un plan, et fenêtres 1h/4h réelles")
def quant_plan_window(split: str = "val", state_index: int = 0, plan_id: str | None = None) -> dict:
    return quant_research_service.get_plan_window(split=split, state_index=state_index, plan_id=plan_id)


@app.get("/api/quant/cell-states", tags=["QuantResearch"],
         summary="Section D : états d'une cellule de scan (tp × horizon × bucket SL) — pont scan → fenêtre visuelle")
def quant_cell_states(split: str = "val_tppct", tp_pct: float | None = None, tp_r: float | None = None,
                      horizon: int = 144, sl_lo: float | None = None, sl_hi: float | None = None,
                      outcome: str | None = None, limit: int = 12, offset: int = 0) -> dict:
    ckey = "quant_cell_states|%s|%s|%s|%s|%s|%s|%s|%s|%s" % (
        split, tp_pct, tp_r, horizon, sl_lo, sl_hi, outcome, limit, offset)
    return metrics_engine.cached(ckey, 300.0,
        lambda: quant_research_service.get_cell_states(split=split, tp_pct=tp_pct, tp_r=tp_r,
                                                       horizon=horizon, sl_lo=sl_lo, sl_hi=sl_hi,
                                                       outcome=outcome, limit=limit, offset=offset))


@app.get("/api/quant/model-inspect", tags=["QuantResearch"],
         summary="Phase 6 : forward réel du checkpoint (logits, probabilités, FiLM, top features par gradient)")
def quant_model_inspect(split: str = "val", state_index: int = 250, plan_id: str | None = None,
                        checkpoint: str = "models/plan_system_one_v2_long/cascade_seed1729/best_calibrated.pt") -> dict:
    return quant_research_service.inspect_model_decision(
        split=split, state_index=state_index, plan_id=plan_id, checkpoint=checkpoint)


@app.get("/api/quant/trades-journal", tags=["QuantResearch"],
         summary="Phase 4 : journal des plans retenus TP=1.5R (entry/exit/SL/TP/MFE/MAE, R net aux 2 scénarios de frais)")
def quant_trades_journal(split: str = "val", limit: int = 100, year: int | None = None,
                         outcome_filter: str | None = None) -> dict:
    return quant_research_service.get_selected_trades_journal(split=split, limit=limit, year=year, outcome_filter=outcome_filter)


@app.get("/api/quant/validate", tags=["QuantResearch"],
         summary="Validateur indépendant : valeurs affichées vs valeurs recalculées depuis les artefacts bruts")
def quant_validate() -> dict:
    return metrics_engine.cached("quant_validate", 60.0, quant_research_service.validate_quant_artifacts)


@app.get("/api/quant/rl-episode", tags=["QuantResearch"],
         summary="Transitions RL réelles par step (PPO training replay, reward décomposé)")
def quant_rl_episode(variant: str = "A", seed: int = 1729, start: int = 0, limit: int = 250) -> dict:
    return quant_research_service.get_rl_episode(variant=variant, seed=seed, start=start, limit=limit)


# ----------------------------- Metrics Engine ----------------------------- #
@app.get("/api/metrics/performance", tags=["Metrics"],
         summary="Bloc performance+risque RECALCULÉ depuis le CSV brut (avec provenance)")
def metrics_performance() -> dict:
    return metrics_engine.cached(
        "perf", 5.0, lambda: metrics_engine.performance_block())


@app.get("/api/metrics/rl", tags=["Metrics"],
         summary="Métriques RL (entropy/illegal/HOLD/std/histo) avec provenance")
def metrics_rl() -> dict:
    return metrics_engine.cached("rl", 3.0, metrics_engine.rl_block)


@app.get("/api/metrics/validate", tags=["Metrics"],
         summary="Validator : dashboard vs recompute indépendant (match/mismatch)")
def metrics_validate() -> dict:
    return metrics_engine.cached("validate", 5.0, lambda: metrics_engine.validate())


@app.get("/api/metrics/markers", tags=["Metrics"],
         summary="Validation des marqueurs de trade (prix dans la plage marché)")
def metrics_markers(timeframe: str = "5m") -> dict:
    return metrics_engine.validate_markers(timeframe=timeframe)


@app.get("/api/metrics/equity_drawdown", tags=["Metrics"],
         summary="Courbes equity + drawdown reconstruites depuis les trades")
def metrics_equity_drawdown() -> dict:
    return metrics_engine.cached(
        "eqdd", 5.0, lambda: metrics_engine.equity_and_drawdown())


# -------------------------------- Agent ----------------------------------- #
@app.get("/api/agent/snapshot", tags=["Agent"],
         summary="État COMPLET et fiable du système en une seule URL (pour agent IA)")
def agent_snapshot() -> dict:
    """Single machine-readable snapshot. Everything an AI agent needs to reason
    about ADAN's state — training progress, collapse verdict, reliable metrics
    (with provenance), validation result, fees (locked), system — in one call."""
    def build() -> dict:
        status = training_status()
        collapse = telemetry_service.collapse_verdict()
        perf = metrics_engine.performance_block()
        rl = metrics_engine.rl_block()
        val = metrics_engine.validate()
        cfg = config_service.safe_config()
        return {
            "service": "adan0-mission-control",
            "generated_at": metrics_engine._now_iso(),
            "schema": "agent.snapshot.v1",
            "training": status,
            "collapse": collapse,
            "metrics_reliable": {
                "performance": perf,
                "rl": rl,
            },
            "validation": val,
            "fees_locked": {
                "commission": cfg.get("fees", {}).get("commission"),
                "round_trip_fees": cfg.get("fees", {}).get("round_trip_fees"),
                "editable": False,
            },
            "system": system_service.system_stats(),
            "checkpoints_count": len(checkpoint_service.list_checkpoints()),
            "notes": [
                "All metrics are recomputed from raw CSV with provenance.",
                "validation.all_match must be true to trust the numbers.",
                "Fees are immutable at 0.5% (commission 0.0025 / round_trip 0.005).",
            ],
        }
    return metrics_engine.cached("agent_snapshot", 4.0, build)


# -------------------------------- Control --------------------------------- #
class LaunchRequest(BaseModel):
    steps: int = 50000
    worker: str = "scalper"
    hyperparams: dict = {}
    diag: bool = True


@app.get("/api/control/status", tags=["Control"],
         summary="État du process d'entraînement (pilotage)")
def control_status() -> dict:
    return {"status": control_service.status(),
            "workers": control_service.WORKERS,
            "editable_hyperparams": list(control_service.HYPERPARAM_ENV.keys()),
            "forbidden": sorted(control_service.FORBIDDEN_KEYS),
            "fees_locked": True}


@app.post("/api/control/launch", tags=["Control"],
          summary="Lancer un run (worker + hyperparams sûrs). FRAIS VERROUILLÉS.")
def control_launch(req: LaunchRequest) -> dict:
    return control_service.launch(
        steps=req.steps, worker=req.worker,
        hyperparams=req.hyperparams, diag=req.diag)


@app.post("/api/control/stop", tags=["Control"],
          summary="Arrêter le run d'entraînement actif")
def control_stop() -> dict:
    return control_service.stop()


@app.websocket("/ws/training")
async def ws_training(ws: WebSocket) -> None:
    await ws.accept()
    last_sent_ts = 0
    try:
        while True:
            status = training_status()
            new_rows = telemetry_service.read_telemetry(since=last_sent_ts)
            if new_rows:
                last_sent_ts = new_rows[-1]["timesteps"]
            payload = {
                "type": "tick",
                "status": status,
                "telemetry": new_rows,
                "collapse": telemetry_service.collapse_verdict(),
                "system": system_service.system_stats(),
            }
            await ws.send_text(json.dumps(payload, default=str))
            await asyncio.sleep(3)
    except WebSocketDisconnect:
        return
    except Exception:
        return


# --- Serve built frontend if present ---
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST / "assets")), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(_DIST / "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        # Never let the SPA fallback swallow API/WS/doc routes.
        if full_path.startswith(("api/", "ws/", "docs", "redoc", "openapi")):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        target = _DIST / full_path
        if target.exists() and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(_DIST / "index.html"))
