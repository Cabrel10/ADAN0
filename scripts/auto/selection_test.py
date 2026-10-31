#!/usr/bin/env python
"""Model-selection test on the existing supervised checkpoint.

Question: among the plans of a VAL state, does the model pick one whose realised
net return is better than a plan drawn at random from the SAME state?

Protocol (written before any VAL label is read):
  * action space = TP_FIRST plans at TP=1.5R only (the live grid is 3.5R, but
    3.5R is reached by ~4% of states; 1.5R is the only test with room);
  * score = the checkpoint's expected_net_return_r head (Huber regression of
    NET_RETURN, trained at the 0.5% RT reference fee);
  * per state, chosen plan = argmax score;
  * primary gate = chosen score >= median of the TRAIN per-state argmax scores,
    computed on TRAIN and persisted before VAL is loaded;
  * random control = 200 plans drawn with replacement from the same state's
    1.5R plans; the statistic is the paired delta (chosen - random mean);
  * CI95 = block bootstrap over decision days, 2000 draws, VAL 2022 and 2023
    reported separately, at 0.5% and 0.2% RT. Selection is never re-fitted
    per fee: only the realised net is re-priced.

TEST is never read. No order is placed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from adan_trading_bot.models.plan_inference import PlanModel
from adan_trading_bot.offline.train_plan_system_one import GROUPS, load_split

PROTOCOL = {
    'protocol_version': 1,
    'tp_filter_r': 1.5,
    'score': 'expected_net_return_r (Huber head, 0.5% RT training target)',
    'choice': 'argmax score within each state',
    'primary_gate': 'score >= median(TRAIN per-state argmax score)',
    'random_control': '200 draws with replacement from the same state 1.5R plans',
    'statistic': 'paired delta chosen_net - mean(random_net), per state',
    'ci': 'block bootstrap over decision days, 2000 draws, 95%',
    'fees_rt': [0.005, 0.002],
    'selection_fee': 0.005,
    'years': [2022, 2023],
    'test_split_read': False,
    'orders_placed': 0,
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_pooled(model, tensors, batch: int = 512) -> torch.Tensor:
    """Run the expensive state encoders once per state (the FiLM plan part is later)."""
    p = model.perception
    out = []
    n = tensors['bar'].shape[0]
    with torch.no_grad():
        for start in range(0, n, batch):
            sl = slice(start, start + batch)
            z_bar = p.bar(tensors['bar'][sl])
            z_seq = p.seq(tensors['seq'][sl])
            z1h = p.c1h(tensors['c1h'][sl])
            z4h = p.c4h(tensors['c4h'][sl])
            if p.flat:
                tokens = torch.stack([z_bar, z_seq, z1h, z4h], dim=1) + p.group_id.weight.unsqueeze(0)
                attended, _ = p.attn(tokens, tokens, tokens)
                pooled = p.norm(tokens + attended).mean(dim=1)
            else:
                g1, b1 = p.film_4h_to_1h(z4h).chunk(2, dim=-1)
                z1m = p.norm_1h((1.0 + g1) * z1h + b1)
                z5 = p.fuse_5m(torch.cat([z_bar, z_seq], dim=-1))
                g5, b5 = p.film_1h_to_5m(z1m).chunk(2, dim=-1)
                z5m = p.norm_5m((1.0 + g5) * z5 + b5)
                pooled = p.cascade_proj(torch.cat([z4h, z1m, z5m], dim=-1))
            out.append(pooled)
    return torch.cat(out)


def plan_scores(model, pooled, plan, portfolio, state_idx, batch: int = 8192) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for start in range(0, len(plan), batch):
            sl = slice(start, start + batch)
            gamma, beta = model.perception.film(torch.cat([plan[sl], portfolio[sl]], dim=-1)).chunk(2, dim=-1)
            z = model.perception.head((1.0 + gamma) * pooled[state_idx[sl]] + beta)
            logits = model.core(z)
            out.append(model.core.calibrated_probabilities(logits)['expected_net_return_r'])
    return torch.cat(out)


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def per_state_selection(ev, net05, sl, state_idx, n_states):
    """Pick argmax score once per state; realised nets are re-priced per fee later."""
    chosen = np.full(n_states, -1, dtype=int)
    chosen_ev = np.full(n_states, np.nan)
    chosen_pct = np.full(n_states, np.nan)
    chosen_spear = np.full(n_states, np.nan)
    groups = {}
    for i, s in enumerate(state_idx):
        groups.setdefault(int(s), []).append(i)
    for s, idx in groups.items():
        idx = np.array(idx)
        e, r = ev[idx], net05[idx]
        pick = int(np.argmax(e))
        chosen[s] = idx[pick]
        chosen_ev[s] = e[pick]
        chosen_pct[s] = float((r < r[pick]).mean())
        chosen_spear[s] = float(np.corrcoef(rankdata(e), rankdata(r))[0, 1]) if len(idx) > 2 and np.std(r) > 0 else np.nan
    return chosen, chosen_ev, chosen_pct, chosen_spear, groups


def bootstrap_days(days, delta, draws=2000, seed=2720):
    frame = pd.DataFrame({'day': days, 'delta': delta}).dropna()
    if frame.empty:
        return float('nan'), float('nan'), float('nan'), 0
    per_day = frame.groupby('day')['delta'].mean()
    values = per_day.to_numpy()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[picks].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(means.mean()), len(values)


def evaluate(model, tensors, data, states_meta, threshold, threshold_top, draws):
    n_states = tensors['bar'].shape[0]
    std = model.norm(tensors)
    pooled = state_pooled(model, std)
    plan_all = data['plan']
    mask = plan_all[:, 2] == PROTOCOL['tp_filter_r']
    idx = torch.nonzero(mask).squeeze(1)
    plan = plan_all[idx]
    port = data['portfolio'][idx]
    sidx = data['state_idx'][idx]
    ev = plan_scores(model, pooled, plan, port, sidx).numpy()
    net05 = data['net_return'][idx].numpy()
    sl = plan[:, 1].numpy()
    sidx_np = sidx.numpy()
    chosen, chosen_ev, chosen_pct, chosen_spear, groups = per_state_selection(
        ev, net05, sl, sidx_np, n_states)
    present = chosen >= 0
    gate = chosen_ev >= threshold
    top = chosen_ev >= threshold_top
    out = []
    for fee in PROTOCOL['fees_rt']:
        net_fee = net05 + (0.005 - fee) / sl
        rng = np.random.default_rng(1729)
        # One fixed random control per state and fee, shared by every gate.
        random_mean = np.full(n_states, np.nan)
        for s, idx_s in groups.items():
            nets = net_fee[np.array(idx_s)]
            if len(nets) >= 2:
                random_mean[s] = float(rng.choice(nets, size=draws, replace=True).mean())
        for year in PROTOCOL['years']:
            year_mask = present & (states_meta['year'].to_numpy() == year)
            for gate_name, gate_mask in (('train_median', gate), ('train_top_decile', top), ('all_states', present)):
                keep = year_mask & gate_mask
                if keep.sum() == 0:
                    out.append({'year': year, 'fee_rt': fee, 'gate': gate_name, 'n_states': 0,
                                'checkpoint_sha256': model.checkpoint_sha256, 'test_split_read': False})
                    continue
                chosen_vals, random_vals, deltas, pcts, spears, gaps = [], [], [], [], [], []
                for s in np.flatnonzero(keep):
                    idx_s = np.array(groups[int(s)])
                    if len(idx_s) < 2:
                        continue
                    nets = net_fee[idx_s]
                    chosen_vals.append(float(net_fee[chosen[s]]))
                    random_vals.append(float(random_mean[s]))
                    deltas.append(float(net_fee[chosen[s]]) - float(random_mean[s]))
                    pcts.append(chosen_pct[s])
                    spears.append(chosen_spear[s])
                    gaps.append(float(nets.max()) - float(net_fee[chosen[s]]))
                kept_states = [s for s in np.flatnonzero(keep) if len(groups[int(s)]) >= 2]
                days = states_meta.loc[kept_states, 'day'].to_numpy()
                low, high, mean_boot, n_days = bootstrap_days(days, np.array(deltas))
                # Descriptive economics of the *realised* selected trades, in R.
                # Selection rule is untouched: these are post-hoc aggregates only.
                cv = np.array(chosen_vals, dtype=float)
                wins = cv[cv > 0]
                losses = cv[cv < 0]
                cum = np.cumsum(cv)
                peak = np.maximum.accumulate(cum) if len(cum) else np.array([0.0])
                max_dd = float(np.max(peak - cum)) if len(cum) else float('nan')
                gross_win = float(wins.sum()) if len(wins) else 0.0
                gross_loss = float(-losses.sum()) if len(losses) else 0.0
                out.append({
                    'year': year, 'fee_rt': fee, 'gate': gate_name,
                    'n_states': int(len(deltas)), 'n_days': n_days,
                    'threshold_r': float(threshold if gate_name == 'train_median' else threshold_top if gate_name == 'train_top_decile' else float('nan')),
                    'selected_ev_r': float(np.mean(chosen_vals)),
                    'random_ev_r': float(np.mean(random_vals)),
                    'delta_r': float(np.mean(deltas)),
                    'ci95_low_r': low, 'ci95_high_r': high,
                    'fraction_states_delta_gt_0': float(np.mean(np.array(deltas) > 0)) if deltas else float('nan'),
                    'mean_chosen_percentile': float(np.nanmean(pcts)),
                    'mean_spearman_pred_vs_realised': float(np.nanmean(spears)),
                    'mean_gap_to_state_oracle_r': float(np.nanmean(gaps)),
                    'win_rate': float((cv > 0).mean()) if len(cv) else float('nan'),
                    'avg_win_r': float(wins.mean()) if len(wins) else float('nan'),
                    'avg_loss_r': float(losses.mean()) if len(losses) else float('nan'),
                    'profit_factor': float(gross_win / gross_loss) if gross_loss > 0 else float('nan'),
                    'max_drawdown_r': max_dd,
                    'expectancy_r': float(cv.mean()) if len(cv) else float('nan'),
                    'checkpoint_sha256': model.checkpoint_sha256,
                    'test_split_read': False,
                })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='models/plan_system_one_v2/cascade_seed1729/best_calibrated.pt')
    ap.add_argument('--train', default='data/plan_dataset/train_v2_stride7')
    ap.add_argument('--val', default='data/plan_dataset/val_v2_stride7')
    ap.add_argument('--out', default='data/observability/selection_test.jsonl')
    ap.add_argument('--draws', type=int, default=200)
    args = ap.parse_args()
    global model_path
    model_path = str(Path(args.checkpoint).resolve())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / 'selection_protocol.json').write_text(json.dumps(PROTOCOL, indent=2) + '\n')

    model = PlanModel(args.checkpoint)
    print(json.dumps({'checkpoint': args.checkpoint, 'sha256': model.checkpoint_sha256,
                      'protocol': 'selection_protocol.json', 'stage': 'train_threshold'}), flush=True)

    # ---- TRAIN only: lock the gate, then free the split ----
    tr_t, tr, tr_m = load_split(args.train, model.layout)
    if tr_m['split'] != 'train':
        raise SystemExit('TRAIN manifest expected')
    tr_std = model.norm(tr_t)
    tr_pooled = state_pooled(model, tr_std)
    tr_idx = torch.nonzero(tr['plan'][:, 2] == PROTOCOL['tp_filter_r']).squeeze(1)
    tr_ev = plan_scores(model, tr_pooled, tr['plan'][tr_idx], tr['portfolio'][tr_idx], tr['state_idx'][tr_idx]).numpy()
    tr_sidx = tr['state_idx'][tr_idx].numpy()
    n_tr = tr_t['bar'].shape[0]
    tr_arg = np.full(n_tr, np.nan)
    for i, s in enumerate(tr_sidx):
        if not np.isfinite(tr_arg[s]) or tr_ev[i] > tr_arg[s]:
            tr_arg[s] = tr_ev[i]
    tr_arg = tr_arg[np.isfinite(tr_arg)]
    threshold = float(np.median(tr_arg))
    threshold_top = float(np.quantile(tr_arg, 0.90))
    lock = {'locked_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'checkpoint_sha256': model.checkpoint_sha256, 'train_manifest': tr_m['plans_sha256'],
            'n_train_states': int(len(tr_arg)), 'train_argmax_median_r': threshold,
            'train_argmax_q90_r': threshold_top, 'rule': PROTOCOL['primary_gate'],
            'val_read_after_lock': True}
    (out.parent / 'selection_threshold.json').write_text(json.dumps(lock, indent=2) + '\n')
    print(json.dumps(lock), flush=True)
    del tr_t, tr, tr_std, tr_pooled, tr_ev, tr_sidx
    gc.collect()

    # ---- VAL: apply the locked gate, never re-fit ----
    va_t, va, va_m = load_split(args.val, model.layout)
    if va_m['split'] != 'val':
        raise SystemExit('VAL manifest expected')
    meta = pd.read_parquet(Path(args.val) / 'states.parquet', columns=['state_id', 'decision_open_ts'])
    meta['day'] = pd.to_datetime(meta.decision_open_ts).dt.floor('D')
    meta['year'] = pd.to_datetime(meta.decision_open_ts).dt.year
    if len(meta) != va_t['bar'].shape[0]:
        raise SystemExit('state meta length mismatch')
    lines = evaluate(model, va_t, va, meta, threshold, threshold_top, args.draws)
    with out.open('w') as handle:
        for line in lines:
            handle.write(json.dumps(line) + '\n')
            if line.get('gate') == 'train_median':
                print(json.dumps(line), flush=True)
    print(json.dumps({'stage': 'done', 'out': str(out), 'lines': len(lines)}), flush=True)


if __name__ == '__main__':
    main()
