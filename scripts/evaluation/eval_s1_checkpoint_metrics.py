#!/usr/bin/env python
"""Évaluateur D3 / critère conjoint pour les checkpoints System One.

Mandat 2026-11-10 : calculer par checkpoint les métriques manquantes des
rapports (auc_tp_first) et produire la sélection au CRITÈRE CONJOINT de
l'instruction n°2 :

    max AUC_TP  sous contrainte AUC_MAE_TRADE_GT_2PCT >= 0.60

Métriques produites par checkpoint (sur VAL du split du checkpoint, jamais
TEST) :
    - auc_tp_first       : ROC-AUC de p(tp_first) vs Y_TP_FIRST==1
    - auc_mae_gt_2pct    : contrainte (via t.evaluate, standard du trainer)
    - nll_outcome / nll_win / ece_tp_first / ece_win  (calibré si temperatures)
    - ev_top10pct_raw / ev_top10pct_fee_005 / ev_top10pct_fee_00875 :
      NET_RETURN moyen du décile top p(tp_first) — brut, puis net des deux
      scénarios de frais aller-retour (0.005 = 0.50%, 0.00875 = 0.875%).
      NET_RETURN étant la réalisation du dataset, la soustraction des frais
      est déclarée explicitement (définition conservatrice, pas une preuve).

La propriété (registry/fee) est en mode ÉVALUATION POST-HOC :
    ADAN_REGISTRY_SHA256_ALLOWED doit contenir le sha du registry courant
    (la voie admettant le ré-audit 6dac1c39 n'use aucun octet scellé ;
    l'égalité feature_names == layout reste enforcée par load_split).

Usage :
    PYTHONPATH=src python scripts/evaluation/eval_s1_checkpoint_metrics.py \
        --ckpt models/plan_system_one_final_s1729/best_calibrated.pt [ ... ] \
        --steps 500,1000,1500,2000,2500,3000   # 'step_NNNN.pt' d'un même --out
Sortie : data/observability/s1_d3_metrics_<UTC>.json + tableau stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from sklearn.metrics import roc_auc_score  # noqa: E402

from adan_trading_bot.features.feature_availability_contract import (  # noqa: E402
    FeatureAvailabilityContract,
)
from adan_trading_bot.features.relation_graph import (  # noqa: E402
    RelationGraph,
    load_graph_window,
)
from adan_trading_bot.models.grouped_perception import (  # noqa: E402
    build_layout,
    GroupedRelationalPerception,
)
from adan_trading_bot.models.plan_judgment_core import PlanJudgmentCore  # noqa: E402
from adan_trading_bot.offline.train_plan_system_one import (  # noqa: E402
    evaluate,
    get_feature_registry,
    load_split,
    registry_path,
    sha as sha_file,
    Standardizer,
)


def load_candidate_checkpoints(specs, steps=None):
    sims = []
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            if steps is None:
                cands = sorted(p.glob("step_*.pt"))
            else:
                cands = []
                for sc in steps:
                    ck_st = p / f"step_{int(sc)}.pt"
                    if ck_st.exists():
                        cands.append(ck_st)
                    else:
                        print(f"[skip] {ck_st} absent", flush=True)
                if steps and not cands:
                    print(f"[skip] {p}: aucun step_{steps[0]}.pt — "
                          "best_calibrated seul sera évalué", flush=True)
            if (p / "best_calibrated.pt").exists():
                cands.append(p / "best_calibrated.pt")
            sims.extend(cands)
        else:
            sims.append(p)
    out = []
    for p in sims:
        if not p.exists():
            raise FileNotFoundError(f"checkpoint introuvable: {p}")
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[],
                    help="fichier checkpoint ou répertoire d'un run")
    ap.add_argument("--steps", default=None,
                    help="si répertoire : liste des step_NNNN.pt à évaluer")
    ap.add_argument("--max-rows", type=int, default=50000)
    args = ap.parse_args()
    steps = [int(s) for s in args.steps.split(",")] if args.steps else None

    registry = get_feature_registry()
    contract = FeatureAvailabilityContract(registry)

    reg_sha = sha_file(registry_path())
    allowed = [s.strip() for s in os.environ.get("ADAN_REGISTRY_SHA256_ALLOWED", "").split(",") if s.strip()]
    within_gate = reg_sha in allowed
    if not within_gate:
        print(f"[GATE] ADAN_REGISTRY_SHA256_ALLOWED absent/égal: {reg_sha}", file=sys.stderr)
        return 2

    sims = load_candidate_checkpoints(args.ckpt, steps)
    dataset_cache: dict = {}
    graph_cache: dict = {}
    results = []

    device = torch.device("cpu")
    for ck_path in sims:
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        config = ck["config"]
        registry = get_feature_registry()
        layout = build_layout(contract.eligible_names(), contract)
        names = list(layout.names)
        saved_names = list(ck.get("layout_names") or [])
        if saved_names and names != saved_names:
            raise ValueError(f"{ck_path}: layout names divergent du checkpoint")
        gkey = str(config.get("flat")) + str(config.get("control_v2"))
        if gkey not in graph_cache:
            graph = load_graph_window()
            from adan_trading_bot.features.relation_graph import RelationGraph  # noqa: E402
            graph_cache[gkey] = RelationGraph(registry).qualify_on_raw_train(graph, contract)
        graph = graph_cache[gkey]

        dkey = (config["val"], config.get("crash_policy", "legacy_absolute"))
        if dkey not in dataset_cache:
            print(f"[load] VAL {config['val']} (crash_policy={config.get('crash_policy')})", flush=True)
            va_t, va, va_m = load_split(config["val"], layout,
                                        crash_policy=config.get("crash_policy", "legacy_absolute"))
            dataset_cache[dkey] = (va_t, va, va_m)
        va_t, va, va_m = dataset_cache[dkey]

        norm = Standardizer(state=ck["standardizer"])
        va_t = norm(va_t)

        perception = GroupedRelationalPerception(
            layout, graph, contract,
            flat=bool(config.get("flat")),
            variant=("v2_film_legacy" if config.get("control_v2") else "v3_residual"),
        ).to(device)
        perception.load_state_dict(ck["perception"])
        core = PlanJudgmentCore().to(device)
        core.load_state_dict(ck["core"])
        temps = ck.get("temperatures")
        temps = (temps["outcome"], temps["win"]) if temps else None

        metrics, logits, y = evaluate(perception, core, va_t, va, device,
                                      temps=temps, max_rows=args.max_rows)
        t_out, _ = temps if temps else (None, None)
        p_out = torch.softmax(logits["outcome"] / (t_out if t_out else 1.0), -1)
        p_tp = p_out[:, 0].numpy()
        a_tp = (y["outcome"].numpy() == 0).astype(int)
        auc_tp = float(roc_auc_score(a_tp, p_tp)) if len(np.unique(a_tp)) > 1 else None

        nr = y["net_return"].numpy()
        k = max(10, int(np.ceil(0.1 * len(nr))))
        top = np.argsort(-p_tp)[:k]
        ev_raw = float(nr[top].mean())
        ev_fee005 = float((nr[top] - 0.005).mean())
        ev_fee00875 = float((nr[top] - 0.00875).mean())

        row = {
            "checkpoint": str(ck_path),
            "run_dir": str(Path(ck_path).parent.name),
            "step_int": int(ck.get("step", -1)),
            "dataset_val": config["val"],
            "fee_verified": config.get("fee_verified"),
            "auc_tp_first": auc_tp,
            "auc_mae_gt_2pct": metrics.get("auc_mae_gt_2pct"),
            "nll_outcome": metrics.get("nll_outcome"),
            "nll_win": metrics.get("nll_win"),
            "ece_tp_first": metrics.get("ece_tp_first"),
            "ece_win": metrics.get("ece_win"),
            "brier_win": metrics.get("brier_win"),
            "ev_top10pct_raw": ev_raw,
            "ev_top10pct_fee_005": ev_fee005,
            "ev_top10pct_fee_00875": ev_fee00875,
            "rows": int(y["outcome"].shape[0]),
            "registry_sha_dataset_manifest": va_m["registry_sha256"],
            "registry_sha_current": reg_sha,
            "perception_version": config.get("perception_version"),
        }
        results.append(row)
        rec = {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in row.items()}
        print(json.dumps(rec), flush=True)

    # ── Sélection : critère conjoint instruction n°2 ──
    admissible = [r for r in results
                  if r["auc_mae_gt_2pct"] is not None and r["auc_mae_gt_2pct"] >= 0.60]
    winner = None
    if admissible:
        winner = max(admissible, key=lambda r: (r["auc_tp_first"] or -1.0))
    selection = {
        "rule": "max AUC_TP under AUC_MAE_TRADE_GT_2PCT >= 0.60 (instruction n°2, 2026-11-10)",
        "n_candidates": len(results),
        "n_admissible": len(admissible),
        "winner_checkpoint": winner["checkpoint"] if winner else None,
        "winner_run": winner["run_dir"] if winner else None,
        "constraint_unmet_by_all": winner is None,
    }
    stamp = __import__("datetime").datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_path = REPO / "data" / "observability" / f"s1_d3_metrics_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"schema": "S1_D3_METRICS_V1", "created_utc": stamp,
           "fee_ev_definition": "NET_RETURN dataset - fee_rt (0.005 / 0.875 pct), declared conservative",
           "registry_sha256": reg_sha, "eval_gate_honest": "ADAN_REGISTRY_SHA256_ALLOWED (post-hoc, warn emitted)",
           "results": results, "selection": selection}
    out_path.write_text(json.dumps(out, indent=1))
    print(json.dumps(selection, indent=1))
    print(f"[OK] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
