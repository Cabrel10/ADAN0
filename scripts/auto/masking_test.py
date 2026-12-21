#!/usr/bin/env python
"""What does the checkpoint actually read? Foreign-state and group-masking test.

Baseline: uncalibrated NLL on the same 50k evenly spaced VAL plan rows as the
trainer's evaluate(). Perturbations replace real feature groups with the real
window of another state whose decision date is at least 7 days away. No zeros,
no synthetic noise: every substituted value is observed data.

Reported: delta NLL outcome / win (positive = degradation) and delta Brier.
TEST is never read. No order is placed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from adan_trading_bot.models.plan_inference import PlanModel
from adan_trading_bot.offline.train_plan_system_one import load_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection_test import state_pooled  # noqa: E402

ROWS = 50_000


def plan_logits(model, pooled, plan, portfolio, state_idx, batch=8192):
    out = {k: [] for k in ('outcome', 'win', 'net_return')}
    with torch.no_grad():
        for start in range(0, len(plan), batch):
            sl = slice(start, start + batch)
            g, b = model.perception.film(torch.cat([plan[sl], portfolio[sl]], dim=-1)).chunk(2, dim=-1)
            z = model.perception.head((1.0 + g) * pooled[state_idx[sl]] + b)
            logits = model.core(z)
            for k in out:
                out[k].append(logits[k])
    return {k: torch.cat(v) for k, v in out.items()}


def metrics(logits, outcome, win):
    p = F.softmax(logits['outcome'], dim=-1)
    onehot = F.one_hot(outcome, 3).float()
    pw = torch.sigmoid(logits['win'])
    return {
        'nll_outcome': float(F.cross_entropy(logits['outcome'], outcome)),
        'brier_outcome': float(((p - onehot) ** 2).sum(-1).mean()),
        'nll_win': float(F.binary_cross_entropy_with_logits(logits['win'], win)),
        'brier_win': float(((pw - win) ** 2).mean()),
    }


def foreign_map(timestamps, min_days=7):
    ts = pd.to_datetime(timestamps).to_numpy()
    if not np.all(np.diff(ts) >= np.timedelta64(0, 's')):
        raise SystemExit('State timestamps must be chronological')
    n = len(ts)
    foreign = np.empty(n, dtype=int)
    shifted = np.empty(n, dtype=float)
    for i in range(n):
        j = int(np.searchsorted(ts, ts[i] + np.timedelta64(min_days, 'D')))
        if j >= n:
            j = 0
        if j == i:
            j = (i + n // 2) % n
        foreign[i] = j
        shifted[i] = abs((ts[j] - ts[i]) / np.timedelta64(1, 'D'))
    return foreign, shifted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='models/plan_system_one_v2/cascade_seed1729/best_calibrated.pt')
    ap.add_argument('--val', default='data/plan_dataset/val_v2_stride7')
    ap.add_argument('--out', default='data/observability/masking_test.jsonl')
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = PlanModel(args.checkpoint)
    tensors, data, manifest = load_split(args.val, model.layout)
    if manifest['split'] != 'val':
        raise SystemExit('VAL manifest expected')
    meta = pd.read_parquet(Path(args.val) / 'states.parquet', columns=['state_id', 'decision_open_ts'])
    foreign, shifted = foreign_map(meta.decision_open_ts)
    print(json.dumps({'stage': 'baseline', 'checkpoint_sha256': model.checkpoint_sha256,
                      'states': int(tensors['bar'].shape[0]), 'foreign_min_days': float(shifted.min()),
                      'foreign_median_days': float(np.median(shifted))}), flush=True)

    n_plans = len(data['outcome'])
    rows = torch.linspace(0, n_plans - 1, ROWS).long() if n_plans > ROWS else torch.arange(n_plans)
    plan, port = data['plan'][rows], data['portfolio'][rows]
    sidx = data['state_idx'][rows]
    outcome, win = data['outcome'][rows], data['win'][rows]
    std = model.norm(tensors)
    pooled = state_pooled(model, std)
    base = metrics(plan_logits(model, pooled, plan, port, sidx), outcome, win)
    print(json.dumps({'case': 'identity', **base, 'delta_nll_outcome': 0.0, 'delta_nll_win': 0.0}), flush=True)

    cases = {
        'foreign_state': ('bar', 'seq', 'c1h', 'c4h'),
        'mask_c1h': ('c1h',),
        'mask_c4h': ('c4h',),
        'mask_seq_5m': ('seq',),
        'mask_bar_5m': ('bar',),
        'mask_1h_4h': ('c1h', 'c4h'),
        'mask_5m_block': ('bar', 'seq'),
    }
    lines = []
    for name, groups in cases.items():
        mixed = {g: (v[foreign] if g in groups else v) for g, v in std.items()}
        pooled_new = state_pooled(model, mixed)
        m = metrics(plan_logits(model, pooled_new, plan, port, sidx), outcome, win)
        line = {'case': name, 'replaced_groups': list(groups), 'rows': int(len(rows)),
                **m, 'delta_nll_outcome': m['nll_outcome'] - base['nll_outcome'],
                'delta_nll_win': m['nll_win'] - base['nll_win'],
                'delta_brier_outcome': m['brier_outcome'] - base['brier_outcome'],
                'delta_brier_win': m['brier_win'] - base['brier_win'],
                'checkpoint_sha256': model.checkpoint_sha256, 'test_split_read': False}
        lines.append(line)
        print(json.dumps(line), flush=True)
    with out.open('w') as handle:
        handle.write(json.dumps({'case': 'identity', 'rows': int(len(rows)), **base}) + '\n')
        for line in lines:
            handle.write(json.dumps(line) + '\n')
    print(json.dumps({'stage': 'done', 'out': str(out), 'lines': len(lines) + 1}), flush=True)


if __name__ == '__main__':
    main()
