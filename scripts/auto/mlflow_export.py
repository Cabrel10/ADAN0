"""Import existing ADAN0 observability artifacts into MLflow.

Read-only w.r.t. research artifacts: nothing is recomputed, every metric logged
here is copied verbatim from the JSON/JSONL files under data/observability/.
Purpose: give the MLflow UI (experiments + artifact browser) a canonical view of
who-won-what, without touching the sealed TEST split or the selection protocol.

Run AFTER mlflow server has a sqlite backend at data/mlflow/mlflow.db:
    .venv-mlflow/bin/python scripts/auto/mlflow_export.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[2]
OBS = ROOT / "data" / "observability"
DB_URI = f"sqlite:///{ROOT / 'data' / 'mlflow' / 'mlflow.db'}"
ART_ROOT = (ROOT / "data" / "mlflow" / "artifacts").resolve()

COMMON_TAGS = {
    "project": "ADAN0",
    "test_split_touched": "false",
    "fee_verified": "false",
    "source": "data/observability",
}


def parse_ts(value):
    if not value:
        return None
    try:
        if isinstance(value, (int, float)) and value > 1e12:
            return int(value)
        return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp() * 1000)
    except Exception:
        return None


def log_file_artifact(client, run_id, path: Path):
    client.log_artifact(run_id, str(path), artifact_path="source_artifact")


def main():
    client = MlflowClient(tracking_uri=DB_URI, registry_uri=DB_URI)
    exp = client.get_experiment_by_name("ADAN0_research")
    if exp is None:
        exp_id = client.create_experiment(
            "ADAN0_research",
            artifact_location=f"file://{ART_ROOT}",
        )
    else:
        exp_id = exp.experiment_id

    def start(tags, params, metrics, start_time=None, artifacts=()):
        run = client.create_run(
            exp_id,
            tags={**COMMON_TAGS, **tags},
            start_time=start_time or parse_ts(datetime.utcnow().isoformat()),
        )
        rid = run.info.run_id
        for k, v in (params or {}).items():
            if v is not None:
                client.log_param(rid, k, v)
        for k, v in (metrics or {}).items():
            if isinstance(v, (int, float)):
                client.log_metric(rid, k, float(v))
        for src in artifacts:
            if Path(src).exists():
                log_file_artifact(client, rid, Path(src))
        client.set_terminated(rid, status="FINISHED")
        return rid

    # ---------------- 1) Challenger benchmark (MTF ablations + baselines) -------
    cb_path = OBS / "challenger_benchmark.json"
    if cb_path.exists():
        cb = json.load(open(cb_path))
        for ch in cb.get("challengers", []):
            p = ch.get("prediction_metrics") or {}
            m50 = p.get("50k_subset") or {}
            mfull = p.get("full_val") or {}
            sel = ch.get("selection") or {}
            sel_rows = sel.get("rows") if isinstance(sel, dict) else sel
            metrics = {
                "nll_outcome_50k": m50.get("nll_outcome"),
                "brier_outcome_50k": m50.get("brier_outcome"),
                "nll_outcome_full_val": mfull.get("nll_outcome"),
                "brier_outcome_full_val": mfull.get("brier_outcome"),
                "ece_tp_first": m50.get("ece_tp_first"),
                "mae_net_return": m50.get("mae_net_return"),
            }
            if isinstance(sel_rows, list) and sel_rows:
                for row in sel_rows:
                    scenario = f"{row.get('year')}/fee{row.get('fee_rt')}/gate={row.get('gate')}"
                    rid = start(
                        tags={
                            "family": f"benchmark:{ch.get('family')}",
                            "challenger": ch.get("id"),
                            "selection_scenario": scenario,
                        },
                        params={
                            "challenger": ch.get("name") or ch.get("id"),
                            "timeframes": ch.get("timeframes"),
                            "seed": ch.get("seed"),
                            "train_dataset": cb.get("train_dataset", {}).get("path"),
                            "val_dataset": cb.get("val_dataset", {}).get("path"),
                            "protocol_path": cb.get("protocol"),
                        },
                        metrics={
                            **metrics,
                            "target_ev_r": row.get("ev_target") or row.get("selected_ev_r"),
                            "target_pf": row.get("pf") or row.get("profit_factor"),
                            "target_max_dd_r": row.get("max_dd_r") or row.get("max_drawdown_r"),
                        },
                        start_time=parse_ts(ch.get("finished_at") or cb.get("generated_at")),
                        artifacts=[cb_path],
                    )
                    print("run", scenario, rid)
            else:
                rid = start(
                    tags={
                        "family": f"benchmark:{ch.get('family')}",
                        "challenger": ch.get("id"),
                    },
                    params={
                        "challenger": ch.get("name") or ch.get("id"),
                        "timeframes": ch.get("timeframes"),
                        "seed": ch.get("seed"),
                        "train_dataset": cb.get("train_dataset", {}).get("path"),
                        "val_dataset": cb.get("val_dataset", {}).get("path"),
                        "protocol_path": cb.get("protocol"),
                    },
                    metrics=metrics,
                    start_time=parse_ts(ch.get("finished_at") or cb.get("generated_at")),
                    artifacts=[cb_path],
                )
                print("run", ch.get("id"), rid)

    # ---------------- 2) Directional metric (TP before SL, resolved plans) -----
    dm_path = OBS / "directional_metric.json"
    if dm_path.exists():
        dm = json.load(open(dm_path))
        for name, v in (dm.get("variants") or {}).items():
            auc = v.get("auc") or {}
            cmp = (dm.get("comparisons_vs_5m_only") or {}).get(name) or {}
            metrics = {
                "auc_2022": auc.get("2022"),
                "auc_2023": auc.get("2023"),
                "auc_all_val": auc.get("ALL_VAL"),
                "binary_nll": v.get("nll"),
                "brier": v.get("brier"),
                "n_resolved_val": v.get("n_resolved_val"),
            }
            if name != "5m_only" and cmp:
                metrics.update(
                    {
                        "delta_auc_vs_5m_only": cmp.get("delta_auc_vs_5m_only"),
                        "delta_auc_ci95_lo": (cmp.get("delta_auc_ci95") or [None])[0],
                        "delta_auc_ci95_hi": (cmp.get("delta_auc_ci95") or [None, None])[1],
                        "delta_nll_vs_5m_only": cmp.get("delta_nll_vs_5m_only"),
                        "delta_nll_ci95_lo": (cmp.get("delta_nll_ci95") or [None])[0],
                        "delta_nll_ci95_hi": (cmp.get("delta_nll_ci95") or [None, None])[1],
                    }
                )
            rid = start(
                tags={
                    "family": "directional_tp_first",
                    "variant": name,
                    "protocol": "AUC/NLL on resolved VAL plans, day-block bootstrap vs 5m_only",
                },
                params={
                    "fit": "TRAIN < 2021-03-01",
                    "early_stop": "TRAIN >= 2021-03-01",
                    "eval": "VAL 2022/2023 resolved plans",
                    "wall_s": dm.get("wall_s"),
                },
                metrics=metrics,
                start_time=parse_ts(dm.get("generated_at")),
                artifacts=[dm_path],
            )
            print("run", name, rid)

    # ---------------- 3) Interaction A/B (constrained vs free) -----------------
    ab_files = [OBS / "interaction_ab.json"] + sorted(OBS.glob("interaction_ab_seed*.json"))
    for ab_path in ab_files:
        if not ab_path.exists():
            continue
        ab = json.load(open(ab_path))
        seed_txt = (ab.get("design") or {}).get("seed") or (ab.get("design") or {}).get("learner", "")
        seed = str(seed_txt).split("seed")[-1].strip(" ()") or ab_path.stem
        nll = ab.get("nll") or {}
        eco = ab.get("economics") or {}
        metrics = {
            "nll_outcome_50k": nll.get("A_constrained", {}).get("nll_outcome_50k"),
            "nll_free_50k": nll.get("B_free", {}).get("nll_outcome_50k"),
            "delta_B_minus_A": nll.get("delta_B_minus_A_50k"),
            "delta_B_minus_A_ci95_lo": (nll.get("delta_B_minus_A_ci95") or [None])[0],
            "delta_B_minus_A_ci95_hi": (nll.get("delta_B_minus_A_ci95") or [None, None])[1],
            "fraction_rows_B_better": nll.get("fraction_rows_B_better"),
            "eco_delta_B_minus_A_r": eco.get("paired_delta_B_minus_A_r"),
            "eco_delta_ci95_lo": (eco.get("paired_delta_ci95") or [None])[0],
            "eco_delta_ci95_hi": (eco.get("paired_delta_ci95") or [None, None])[1],
        }
        rid = start(
            tags={
                "family": "interaction_ab",
                "seed": seed,
                "protocol": "A: 5m+plan|1h+plan|4h+plan blocks, B: free, same 181 features",
                "verdict": nll.get("verdict"),
            },
            params={
                "learner": (ab.get("design") or {}).get("learner"),
                "fit": (ab.get("design") or {}).get("fit"),
                "eval": (ab.get("design") or {}).get("eval"),
                "wall_s": ab.get("wall_s"),
            },
            metrics=metrics,
            start_time=parse_ts(ab.get("generated_at")),
            artifacts=[ab_path],
        )
        print("run", ab_path.name, rid)

    # ---------------- 4) Masking (5m / 1h / 4h dependency = NLL degradation) ----
    for mt_path in [OBS / "masking_test.jsonl", OBS / "long5000" / "masking_test.jsonl"]:
        if not mt_path.exists():
            continue
        rows = [json.loads(l) for l in open(mt_path) if l.strip()]
        identity = [(r.get("nll_outcome"), r.get("nll_win")) for r in rows if r.get("case") == "identity"]
        for r in rows:
            if r.get("case") == "identity":
                continue
            base = identity[-1] if identity else (None, None)
            d_out = (r.get("nll_outcome") - base[0]) if base[0] is not None and r.get("nll_outcome") is not None else None
            rid = start(
                tags={
                    "family": "masking",
                    "file": str(mt_path.relative_to(OBS)),
                    "protocol": "mask feature group, delta_nll > 0 => group actually read",
                },
                params={"case": r.get("case"), "rows": r.get("rows")},
                metrics={
                    "nll_outcome": r.get("nll_outcome"),
                    "brier_outcome": r.get("brier_outcome"),
                    "nll_win": r.get("nll_win"),
                    "delta_nll_outcome_vs_identity": d_out,
                },
                artifacts=[mt_path],
            )
            print("run", "masking", r.get("case"), rid)

    # ---------------- 5) Locked selection economics (cascade@5000 / VAL) ------
    for sel_path in [OBS / "long5000" / "selection_test_extended.jsonl", OBS / "long5000" / "selection_test.jsonl"]:
        if not sel_path.exists():
            continue
        seen = set()
        for line in open(sel_path):
            if not line.strip():
                continue
            row = json.loads(line)
            scen = (row.get("year"), row.get("fee_rt"), row.get("gate"))
            if scen in seen:
                continue
            seen.add(scen)
            rid = start(
                tags={
                    "family": "selection_protocol",
                    "model": "cascade_seed1729@5000",
                    "year": str(row.get("year")),
                    "scenario": f"{scen[0]}/fee{scen[1]}/gate={scen[2]}",
                },
                params={
                    "threshold_r": row.get("threshold_r"),
                    "n_states": row.get("n_states"),
                    "n_days": row.get("n_days"),
                    "fee_verified": row.get("fee_verified", False),
                },
                metrics={
                    "selected_ev_r": row.get("selected_ev_r"),
                    "random_ev_r": row.get("random_ev_r"),
                    "delta_r": row.get("delta_r"),
                    "delta_ci95_lo_r": row.get("ci95_low_r"),
                    "delta_ci95_hi_r": row.get("ci95_high_r"),
                    "profit_factor": row.get("pf") or row.get("profit_factor"),
                    "max_drawdown_r": row.get("max_dd_r") or row.get("max_drawdown_r"),
                    "win_rate": row.get("win_rate"),
                    "avg_win_r": row.get("avg_win_r"),
                    "avg_loss_r": row.get("avg_loss_r"),
                },
                start_time=parse_ts(row.get("generated_at")),
                artifacts=[sel_path],
            )
            print("run", "selection", scen, rid)

    exp_now = client.get_experiment_by_name("ADAN0_research")
    runs = client.search_runs([exp_now.experiment_id], max_results=500)
    print(f"TOTAL_runs={len(runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
