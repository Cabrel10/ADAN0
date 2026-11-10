#!/usr/bin/env python
"""Précalcul des scores System One par décision — branchement observations PPO.

Mandat 2026-11-10 (CLI terrain) : « Charger réellement le checkpoint System
One choisi dans le processus PPO et vérifier que ses sorties alimentent les
observations ». L'env PPO n'inférence PAS torch à chaque pas : ce script
précalcule, en processus neuf, les scores du checkpoint System One choisi sur
le dataset TRAIN choisi, et écrit un tableau indexé par `decision_open_ts`
(barres 5m) que l'env injecte dans l'observation `s1_plan_scores`.

Contraintes :
  - TRAIN uniquement (le split VAL/TEST du checkpoint n'est jamais touché ici) ;
  - mêmes encodeurs/layout/standardizer/calibration que le trainer — aucun
    chemin d'inférence différent ;
  - scores par état = plan au plus haut p(tp_first) parmi les plans candidats
    de l'état (7-tête : outcome 3 probas + p_win + 2 régressions) ;
  - reproductible : sha256 du checkpoint, du dataset et du npz consignés.

Sortie :
    <out>.npz : ts_ns (int64, ns) + scores (float32, N×6)
        dims = [p_tp_first, p_sl_first, p_timeout, p_win,
                net_return_pred, mae_r_pred]
    <out>.meta.json : provenance + hexdigests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from adan_trading_bot.features.feature_availability_contract import (  # noqa: E402
    FeatureAvailabilityContract,
)
from adan_trading_bot.features.feature_registry import (  # noqa: E402
    get_feature_registry,
    registry_path,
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
    load_split,
    sha as sha_file,
    Standardizer,
)


def sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def forward_all(perception, core, tensors, data, batch=4096):
    n = len(data["outcome"])
    outs = []
    for chunk in torch.arange(n).split(batch):
        s = data["state_idx"][chunk]
        g = {k: tensors[k][s] for k in ("bar", "seq", "c1h", "c4h", "ind")}
        logits = core(perception(g["bar"], g["seq"], g["c1h"], g["c4h"], g["ind"],
                                 data["plan"][chunk], data["portfolio"][chunk]))
        outs.append({k: v.float().cpu() for k, v in logits.items()})
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True,
                   help="répertoire dataset TRAIN (states/plans parquet)")
    ap.add_argument("--out", required=True, help="chemin .npz de sortie")
    ap.add_argument("--batch", type=int, default=2048)
    args = ap.parse_args()

    ck_path = Path(args.ckpt)
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    config = ck["config"]
    temps = ck.get("temperatures") or {"outcome": None, "win": None}
    t_out = temps.get("outcome")
    t_win = temps.get("win")

    registry = get_feature_registry()
    contract = FeatureAvailabilityContract(registry)
    layout = build_layout(contract.eligible_names(), contract)
    saved_names = list(ckpt.get("layout_names") or [])
    if saved_names and list(layout.names) != saved_names:
        raise ValueError("Layout divergent du checkpoint : abort")
    graph = load_graph_window()
    graph = RelationGraph(registry).qualify_on_raw_train(graph, contract)

    print(f"[load] TRAIN split {args.dataset} "
          f"(crash_policy={config.get('crash_policy')})", flush=True)
    try:
        tensors, data, manifest = load_split(
            args.dataset, layout,
            crash_policy=config.get("crash_policy", "legacy_absolute"))
    except ValueError as exc:
        if "Registry hash mismatch" not in str(exc):
            raise
        import os as _os
        allowed = [s.strip() for s in _os.environ.get(
            "ADAN_REGISTRY_SHA256_ALLOWED", "").split(",") if s.strip()]
        cur = sha_file(registry_path())
        if cur not in allowed:
            print(f"[GATE] registry courant {cur[:12]} non admis", file=sys.stderr)
            return 2
        os.environ.setdefault("ADAN_REGISTRY_SHA256_ALLOWED", cur)
        tensors, data, manifest = load_split(
            args.dataset, layout,
            crash_policy=config.get("crash_policy", "legacy_absolute"))

    norm = Standardizer(state=ck["standardizer"])
    tensors = norm(tensors)

    perception = GroupedRelationalPerception(
        layout, graph, contract,
        flat=bool(config.get("flat")),
        variant=("v2_film_legacy" if config.get("control_v2") else "v3_residual"))
    perception.load_state_dict(ck["perception"])
    perception.eval()
    core = PlanJudgmentCore()
    core.load_state_dict(ck["core"])
    if t_out is not None and hasattr(core, "temp_outcome"):
        pass  # calibration appliquée manuellement ci-dessous (logits/temps)
    core.eval()

    logits, n = forward_all(perception, core, tensors, data, batch=args.batch)

    p_out = F.softmax(logits["outcome"] / (float(t_out) if t_out else 1.0), -1).numpy()
    p_win = torch.sigmoid(logits["win"] / (float(t_win) if t_win else 1.0)).numpy()
    nr_pred = logits["net_return"].numpy()
    mae_pred = logits["mae_r"].numpy()

    state_idx = data["state_idx"].numpy()
    states = pd.read_parquet(Path(args.dataset) / "states.parquet",
                             columns=["state_id", "decision_open_ts"])
    ts_us = states["decision_open_ts"].to_numpy()

    # Par état : plan au plus haut p(tp_first) (définition du score d'état)
    best = {}
    for pi in range(n):
        si = int(state_idx[pi])
        v = p_out[pi, 0]
        if si not in best or v > best[si][0]:
            best[si] = (v, pi)
    ordered = sorted(best.keys())
    ts_ns = (ts_us[ordered].astype("datetime64[ns]") -
             np.datetime64("1970-01-01T00:00:00", "ns")).astype(np.int64)
    pick = np.array([best[si][1] for si in ordered])
    scores = np.stack([
        p_out[pick, 0],   # p_tp_first
        p_out[pick, 1],   # p_sl_first
        p_out[pick, 2],   # p_timeout
        p_win[pick],      # p_win
        nr_pred[pick],    # net_return_pred
        mae_pred[pick],   # mae_r_pred
    ], axis=1).astype(np.float32)
    if not np.isfinite(scores).all():
        raise SystemExit("Scores non finis — abort")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ts_ns=ts_ns, scores=scores)
    meta = {
        "schema": "S1_SCORES_TABLE_V1",
        "checkpoint": str(ck_path),
        "checkpoint_sha256": sha256_bytes(ck_path),
        "dataset": str(args.dataset),
        "states_parquet_sha256": sha256_bytes(Path(args.dataset) / "states.parquet"),
        "plans_parquet_sha256": sha256_bytes(Path(args.dataset) / "plans.parquet"),
        "registry_sha256": str(manifest["registry_sha256"]),
        "registry_sha256_current": sha_file(registry_path()),
        "n_states": int(len(ts_ns)),
        "score_dims": ["p_tp_first", "p_sl_first", "p_timeout", "p_win",
                       "net_return_pred", "mae_r_pred"],
        "best_plan_rule": "argmax p_tp_first among state plans",
        "npz_sha256": sha256_bytes(out_path),
        "created_utc": pd.Timestamp.utcnow().isoformat(),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "npz_sha256"} | {"ts_first": str(ts_ns.min()), "ts_last": str(ts_ns.max())}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
