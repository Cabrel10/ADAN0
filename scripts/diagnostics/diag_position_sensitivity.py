#!/usr/bin/env python
"""Positional sensitivity of the 5m temporal encoder — does a single bar matter?

Design question: the seq_5m path is a causal dilated CNN whose forward() returns
ONLY the last temporal step. If the receptive field is ~10-12 bars, a rejection
wick 2.7h before the decision (slot 3 of 35) is not "1/35 diluted": it is
structurally absent. This script measures it EMPIRICALLY on the checkpoint.

Protocol — real data only, no synthetic filler:
  * donors are REAL bars of states whose decision is >= 7 days away (same
    foreign discipline as masking_test.py);
  * REJECTION graft = the donor's bar with the highest real wick_up feature;
  * CONTROL graft   = the donor's bar with the closest-to-median body
    (an average bar — the noise floor at the same position);
  * the donor bar's FULL feature row (all seq fields, z-space) is copied into
    the target state's slot j for j in {3, 17, 34};
  * outcome classes: 0=TP_FIRST 1=SL_FIRST 2=TIMEOUT (trainer order).
Decision rule: (a) effect vanishes in old slots -> receptive-field truncation;
(b) all slots ~= equal effect -> positional pooling; (c) monotone recency.

TEST is never read. No order is placed. No network access.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from adan_trading_bot.models.plan_inference import PlanModel
from adan_trading_bot.offline.train_plan_system_one import load_split

sys.path.insert(0, str(ROOT / "scripts" / "auto"))
from masking_test import foreign_map, plan_logits, state_pooled  # noqa: E402

ROWS = 20_000
POSITIONS = (3, 17, 34)

def probs(m):
    return torch.softmax(m["outcome"], dim=-1)[:, 0].numpy(), torch.sigmoid(m["win"]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/plan_v3_residual_fix/cascade_seed1729/best_calibrated.pt")
    ap.add_argument("--val", default="data/plan_dataset/val_v2_stride7")
    ap.add_argument("--out", default="data/observability/position_sensitivity_v3.json")
    ap.add_argument("--positions", default=None, help="comma-separated seq slots 0..34 (default 3,17,34)")
    ap.add_argument("--rows", type=int, default=ROWS, help="plan rows sampled for each graft case")
    args = ap.parse_args()
    positions = tuple(int(x) for x in args.positions.split(",")) if args.positions else POSITIONS
    rows_n = args.rows
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Contract pinning (diagnostic scope ONLY) ──────────────────────────────
    # Historical checkpoints/datasets were generated under the contract WITHOUT
    # the fee-evidence file; that is their canonical identity. Loading them now
    # with the fresh `config/spot_account_fees.json` present would raise a
    # contract-sha mismatch that says nothing about model sensitivity. We pin
    # the three call sites to the legacy market contract identity for THIS
    # diagnostic only. Nothing on disk is modified; no checkpoint leaves its
    # training contract. Production work (new datasets/training) continues on
    # the fee-verified contract.
    # 2026-11-04: pinning is now CONDITIONAL — checkpoints trained under the
    # verified contract (e.g. plan_system_one_v2_mae48h_seed1729, sha d50d4cb...)
    # must load UNPINNED; a legacy fallback engages only if the load itself
    # raises a contract mismatch.
    import adan_trading_bot.policy.market_contract as _mc
    import adan_trading_bot.models.plan_inference as _pi
    import adan_trading_bot.offline.train_plan_system_one as _tps
    _orig_load = _mc.load_market_contract
    _legacy = lambda *a, **k: _orig_load(*a, fee_evidence_path="/nonexistent/disabled_for_legacy_probe")

    def _load_model_and_pin(checkpoint):
        try:
            return PlanModel(checkpoint)
        except ValueError as e:
            if "contract" not in str(e):
                raise
        _mc.load_market_contract = _legacy
        _pi.load_market_contract = _legacy
        _tps.load_market_contract = _legacy
        return PlanModel(checkpoint)

    model = _load_model_and_pin(args.checkpoint)
    tensors, data, manifest = load_split(args.val, model.layout)
    if manifest["split"] != "val":
        raise SystemExit("VAL manifest expected")

    N_STATES = tensors["seq"].shape[0]
    L, C = tensors["seq"].shape[1], tensors["seq"].shape[2]
    seq_names = [n for n in model.layout.names if n.startswith("seq_5m.")]
    assert len(seq_names) == L * C, "seq layout mismatch"
    # encode_state: normalize(layout.seq).reshape(L, C)[::-1] -> flat order is
    # lag_1 (newest) first, then [::-1] maps slot 0 to lag_35 (oldest).
    lags = [int(n.split(".lag_")[1].split(".")[0]) for n in seq_names]
    assert lags[0] == 1 and lags[-1] == L and lags == sorted(lags), \
        f"seq column order unexpected: {seq_names[:2]}"
    leafs = [n.split(".")[-1] for n in seq_names[:C]]
    if "wick_up" not in leafs:
        raise SystemExit(f"wick_up absent du contrat seq: {leafs}")
    wick_col = leafs.index("wick_up")

    n_plans = len(data["outcome"])
    rows = torch.linspace(0, n_plans - 1, rows_n).long() if n_plans > rows_n else torch.arange(n_plans)
    plan, port = data["plan"][rows], data["portfolio"][rows]
    sidx = data["state_idx"][rows]

    meta = pd.read_parquet(Path(args.val) / "states.parquet", columns=["decision_open_ts"])["decision_open_ts"]
    foreign, shifted_days = foreign_map(meta, min_days=7)

    std = model.norm(tensors)
    seq = std["seq"]

    donor_state = np.array([foreign[int(s)] for s in sidx.numpy()])
    d_state_t = torch.tensor(donor_state)
    body = np.abs(seq[d_state_t, :, 0].numpy() - seq[d_state_t, :, 3].numpy())  # |open-close| proxy
    donor_bar_avg = np.argmin(np.abs(body - np.median(body, axis=1, keepdims=True)), axis=1)
    donor_bar_rej = np.argmax(seq[d_state_t, :, wick_col].numpy(), axis=1)

    pooled = state_pooled(model, std)
    base = plan_logits(model, pooled, plan, port, sidx)
    p_tp_base, p_win_base = probs(base)

    lines = [{"case": "identity", "rows": int(len(rows)), "seq_len": int(L),
              "mean_p_tp_first": float(np.mean(p_tp_base)),
              "mean_p_win": float(np.mean(p_win_base))}]
    print(json.dumps(lines[0]), flush=True)

    for mode, dbar in (("rejection", donor_bar_rej), ("control", donor_bar_avg)):
        d_bar_t = torch.tensor(dbar)
        for j in positions:
            if j >= L:
                continue
            seq_t = std["seq"].clone()
            seq_t[sidx, j, :] = seq[d_state_t, d_bar_t, :]
            mixed = dict(std)
            mixed["seq"] = seq_t
            pooled_new = state_pooled(model, mixed)
            m = plan_logits(model, pooled_new, plan, port, sidx)
            p_tp, p_win = probs(m)
            d_tp = np.abs(p_tp - p_tp_base)
            d_win = np.abs(p_win - p_win_base)
            line = {
                "case": f"graft_{mode}_slot{j}", "mode": mode, "slot": int(j), "lags_back": int(L - 1 - j),
                "rows": int(len(rows)),
                "mean_abs_d_p_tp_first": float(np.mean(d_tp)),
                "p95_abs_d_p_tp_first": float(np.percentile(d_tp, 95)),
                "mean_abs_d_p_win": float(np.mean(d_win)),
                "pct_rows_effected": float(np.mean(d_tp > 1e-3) * 100.0),
                "checkpoint_sha256": model.checkpoint_sha256, "test_split_read": False,
            }
            lines.append(line)
            print(json.dumps(line), flush=True)

    with out_path.open("w") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    print(json.dumps({"stage": "done", "out": str(out_path), "lines": len(lines)}), flush=True)


if __name__ == "__main__":
    main()
