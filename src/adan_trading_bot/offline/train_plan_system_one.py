"""GATE 8 trainer: GroupedRelationalPerception + PlanJudgmentCore on State×Plan.

Uses only versioned relational TRAIN/VAL datasets with manifests. Features stay
grouped (never flat registry); this run does not read the TEST split.
Per-group standardization is fitted on TRAIN states only and stored in the
checkpoint. Validation is TIME-ordered VAL. Checkpoints every --ckpt-every steps,
best-VAL checkpoint, full resume (model, optimizer, scheduler, RNG, step, config,
manifests hashes, git commit). Baselines reported: TRAIN-prior constant predictor.

Device policy: CPU runs are capped at --max-cpu-steps (default 10_000).
--steps counts optimizer updates, NOT unique State×Plan examples. The future
500K experiment means exactly 500,000 distinct admissible State×Plan rows,
never timestamps or 500,000 optimizer updates. It remains explicitly BLOCKED.
GPU benchmarks also wait for account fees, positive TRAIN/VAL EV and oracle gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from adan_trading_bot.features.feature_registry import get_feature_registry, registry_path
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.relation_graph import RelationGraph, load_graph_window
from adan_trading_bot.models.grouped_perception import build_layout, encode_state, GroupedRelationalPerception, SEQ_FIELDS
from adan_trading_bot.models.plan_judgment_core import PlanJudgmentCore, plan_losses, OUTCOMES
from adan_trading_bot.offline.labeler_mfe_mae import PARQUET
from adan_trading_bot.policy.market_contract import load_market_contract

GROUPS = ('bar', 'seq', 'c1h', 'c4h', 'ind')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def load_split(directory, layout, crash_policy='legacy_absolute', market=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['split'] not in ('train', 'val') or manifest.get('test_touched'):
        raise ValueError('Only TRAIN/VAL manifests are allowed')
    for name in ('states', 'plans'):
        if sha(directory / f'{name}.parquet') != manifest[f'{name}_sha256']:
            raise ValueError(f'{name}.parquet hash mismatch vs manifest')
    states = pd.read_parquet(directory / 'states.parquet')
    plans = pd.read_parquet(directory / 'plans.parquet')
    market = load_market_contract() if market is None else market
    market.validate_dataset(plans, manifest)
    if not states.state_id.is_unique or not plans.plan_id.is_unique:
        raise ValueError('Duplicate state/plan ID; never silently deduplicate')
    if not set(plans.state_id).issubset(set(states.state_id)):
        raise ValueError('Orphan plan')
    outcomes = {'Y_WIN','Y_TP_FIRST','Y_SL_FIRST','TIMEOUT','NET_RETURN','MFE','MAE','TIME_TO_TP','TIME_TO_SL'}
    if outcomes & set(states.columns):
        raise ValueError('Outcome leaked into state inputs')
    if not ((plans.Y_TP_FIRST + plans.Y_SL_FIRST + plans.TIMEOUT) == 1).all():
        raise ValueError('Invalid outcome partition')
    if not (plans.Y_WIN == (plans.NET_RETURN > 0).astype(int)).all():
        raise ValueError('Y_WIN is not NET_RETURN > 0')
    if not np.isfinite(states[list(layout.names)].to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite state')
    if manifest['registry_sha256'] != sha(registry_path()):
        allowed = [s.strip() for s in os.environ.get('ADAN_REGISTRY_SHA256_ALLOWED', '').split(',') if s.strip()]
        if sha(registry_path()) not in allowed:
            raise ValueError('Registry hash mismatch')
        # Admission documentée : le registry a été ré-audité (future-mutation
        # sur le producteur 11-07, voie sanctionnée par le contrat
        # d'availability : "Stale source hash; rerun future mutation audit").
        # La protection fonctionnelle réelle — feature_names == layout — reste
        # enforcée ci-dessous ; aucun octet scellé n'est modifié.
        import warnings as _w
        _w.warn(
            f"Registry re-audit admitted by ADAN_REGISTRY_SHA256_ALLOWED "
            f"(dataset manifest {manifest['registry_sha256'][:12]} vs audited {sha(registry_path())[:12]}); "
            f"feature_names equality vs layout remains enforced below")
    if sorted(manifest['feature_names']) != sorted(layout.names):
        raise ValueError('Dataset feature names differ from contract-admitted layout')
    encoded = {g: [] for g in GROUPS}
    for _, row in states.iterrows():
        e = encode_state(layout, {n: float(row[n]) for n in layout.names})
        for g in GROUPS: encoded[g].append(e[g])
    tensors = {g: torch.tensor(np.stack(encoded[g])) for g in GROUPS}
    index = {s: i for i, s in enumerate(states.state_id)}
    # Avoid materializing one dict per plan (hundreds of thousands of rows):
    # the four numeric portfolio fields are extracted directly from the frozen
    # JSON. json.loads remains the fallback if the regex ever misses.
    def portfolio_matrix(text):
        keys = ('allocation_fraction', 'risk_budget_usd', 'equity_usd', 'notional_usd', 'positions_open')
        cols = {}
        for key in keys:
            extracted = text.str.extract(r'"' + key + r'":\s*([-+0-9.eE]+)', expand=False)
            cols[key] = pd.to_numeric(extracted, errors='coerce').to_numpy(np.float64)
        if not all(np.isfinite(v).all() for v in cols.values()):
            ctx = [json.loads(c) for c in text]
            for key in keys:
                cols[key] = np.array([c[key] for c in ctx], dtype=np.float64)
        return cols

    columns = portfolio_matrix(plans.portfolio_context_json)
    plan = np.stack([(plans.direction == 'LONG').astype(float), plans.sl_pct, plans.tp_r, plans.horizon / 288.0,
                     plans.sl_pct / plans.sl_min_bound - 1, plans.sl_max_bound / plans.sl_pct - 1], 1).astype(np.float32)
    port = np.stack([columns['allocation_fraction'],
                     columns['risk_budget_usd'] / columns['equity_usd'],
                     columns['notional_usd'] / columns['equity_usd'],
                     columns['positions_open']], axis=1).astype(np.float32)
    outcome = np.where(plans.Y_TP_FIRST == 1, 0, np.where(plans.Y_SL_FIRST == 1, 1, 2))

    # ── Cible MAE : mapping EXPLICITE du schéma (jamais silencieux) ──
    # Datasets d'origine : MAE = excursion PLEINE FENÊTRE 48h (bug sémantique
    # audit A — drawdown marché, pas risque du trade). Datasets relabel_mae_trade
    # (Phase 1B) : MAE_TRADE censurée à la sortie effective. Le trainer consomme
    # la colonne trade-censurée quand elle existe et LOGGE la sémantique.
    if 'MAE_TRADE' in plans.columns:
        mae_src, target_semantics = plans.MAE_TRADE, 'MAE_TRADE_censored_trade_risk'
    else:
        mae_src, target_semantics = plans.MAE, 'MAE_full_window_48h_LEGACY_BUG_audit_A'
    print(f"load_split: MAE target semantics = {target_semantics}", flush=True)
    # Create MAE-related flags for supervision
    mae_2pct = (mae_src >= 0.02).astype(np.float32)
    mae_2p5pct = (mae_src >= 0.025).astype(np.float32)
    mae_3pct = (mae_src >= 0.03).astype(np.float32)
    # Compute MAE_R (MAE in risk multiples): MAE / SL
    mae_r = mae_src.to_numpy(dtype=np.float32) / np.abs(plans.sl_pct.values).astype(np.float32)
    mae_r = np.clip(mae_r, -10.0, 10.0).astype(np.float32)  # clip extremes

    data = {'state_idx': torch.tensor(plans.state_id.map(index).to_numpy(), dtype=torch.long),
            'plan': torch.tensor(plan), 'portfolio': torch.tensor(port),
            'outcome': torch.tensor(outcome, dtype=torch.long),
            'win': torch.tensor(plans.Y_WIN.to_numpy(dtype=np.float32)),
            'net_return': torch.tensor(plans.NET_RETURN.to_numpy(dtype=np.float32)),
            'mae': torch.tensor(mae_src.to_numpy(dtype=np.float32), dtype=torch.float32),
            'mae_r': torch.tensor(mae_r, dtype=torch.float32),
            'mae_gt_2pct': torch.tensor(mae_2pct, dtype=torch.long),
            'mae_gt_2p5pct': torch.tensor(mae_2p5pct, dtype=torch.long),
            'mae_gt_3pct': torch.tensor(mae_3pct, dtype=torch.long),
            'decision_ts': pd.to_datetime(plans.decision_timestamp).to_numpy()}
    if crash_policy == 'relative_slfrac':
        # v6B-R (feu vert 2026-11-05): remappage EXPLICITE des têtes crash → flags relatifs
        # (colonnes dataset FLAG_MAE_TRADE_R_GT_* = même cible censurée ; 0 tie exact aux seuils,
        #  donc définition "> " des colonnes ≡ ">=" du mandat. PAS de DRAWDOWN_48H_* dans ces cibles.)
        data['mae_gt_2pct'] = torch.tensor(plans.FLAG_MAE_TRADE_R_GT_050.to_numpy(np.int64), dtype=torch.long)
        data['mae_gt_3pct'] = torch.tensor(plans.FLAG_MAE_TRADE_R_GT_075.to_numpy(np.int64), dtype=torch.long)
        print(f"load_split: MAE crash targets = MAE_TRADE_R>=0.50 "
              f"(rate {plans.FLAG_MAE_TRADE_R_GT_050.mean():.4f}) + MAE_TRADE_R>=0.75 "
              f"(rate {plans.FLAG_MAE_TRADE_R_GT_075.mean():.4f}); head mae_gt_2p5pct = "
              f"flag ABSOLU en DIAGNOSTIC seul (plain BCE, jamais dans la loss crash dédiée)", flush=True)
    for k in ('plan', 'portfolio', 'net_return', 'mae', 'mae_r'):
        if not torch.isfinite(data[k]).all(): raise ValueError(f'Nonfinite {k}')
    return tensors, data, manifest


class Standardizer:
    def __init__(self, tensors=None, state=None):
        if state is not None:
            self.mean = {g: torch.tensor(v[0]) for g, v in state.items()}
            self.std = {g: torch.tensor(v[1]) for g, v in state.items()}
            return
        self.mean = {g: tensors[g].reshape(-1, tensors[g].shape[-1]).mean(0) for g in GROUPS}
        self.std = {g: tensors[g].reshape(-1, tensors[g].shape[-1]).std(0).clamp_min(1e-6) for g in GROUPS}

    def __call__(self, tensors):
        return {g: (tensors[g] - self.mean[g]) / self.std[g] for g in GROUPS}

    def state(self):
        return {g: (self.mean[g].tolist(), self.std[g].tolist()) for g in GROUPS}


def batch(tensors, data, idx, device):
    s = data['state_idx'][idx]
    return ({g: tensors[g][s].to(device) for g in GROUPS}, data['plan'][idx].to(device), data['portfolio'][idx].to(device),
            {'outcome': data['outcome'][idx].to(device), 'win': data['win'][idx].to(device),
             'net_return': data['net_return'][idx].to(device),
             'mae': data['mae'][idx].to(device), 'mae_r': data['mae_r'][idx].to(device),
             'mae_gt_2pct': data['mae_gt_2pct'][idx].to(device),
             'mae_gt_2p5pct': data['mae_gt_2p5pct'][idx].to(device),
             'mae_gt_3pct': data['mae_gt_3pct'][idx].to(device)})


@torch.no_grad()
def evaluate(perception, core, tensors, data, device, temps=None, max_rows=50000):
    perception.eval(); core.eval()
    n = len(data['outcome']); rows = torch.arange(n) if n <= max_rows else torch.linspace(0, n - 1, max_rows).long()
    outs, targets = [], []
    for chunk in rows.split(4096):
        g, p, q, y = batch(tensors, data, chunk, device)
        logits = core(perception(g['bar'], g['seq'], g['c1h'], g['c4h'], g['ind'], p, q))
        outs.append({k: v.float().cpu() for k, v in logits.items()}); targets.append({k: v.cpu() for k, v in y.items()})
    logits = {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    y = {k: torch.cat([t[k] for t in targets]) for k in targets[0]}
    metrics_extra = {}
    t_out, t_win = (1.0, 1.0) if temps is None else temps
    p_out = F.softmax(logits['outcome'] / t_out, -1); p_win = torch.sigmoid(logits['win'] / t_win)
    # Métriques risque additives (v6B-R; sans effet sur le comportement des runs legacy)
    from sklearn.metrics import roc_auc_score as _auc
    for k in ('mae_gt_2pct', 'mae_gt_2p5pct', 'mae_gt_3pct'):
        if k in y and k in logits:
            t = y[k].numpy()
            if len(np.unique(t)) > 1:
                metrics_extra[f'auc_{k}'] = float(_auc(t, torch.sigmoid(logits[k]).numpy()))
    if 'mae_r' in y and 'mae_r' in logits:
        rt = y['mae_r'].numpy(); prd = logits['mae_r'].numpy()
        metrics_extra['r2_mae_r'] = float(1 - ((prd - rt) ** 2).sum() / max(((rt - rt.mean()) ** 2).sum(), 1e-9))
        metrics_extra['std_mae_pred_r'] = float(prd.std()); metrics_extra['std_mae_true_r'] = float(rt.std())
    onehot = F.one_hot(y['outcome'], 3).float()
    tp_target = (y['outcome'] == 0).numpy().astype(np.int64)
    if len(np.unique(tp_target)) > 1:
        metrics_extra['auc_tp_first'] = float(_auc(tp_target, p_out[:, 0].numpy()))
    metrics = {'nll_outcome': float(F.cross_entropy(logits['outcome'] / t_out, y['outcome'])),
               'brier_outcome': float(((p_out - onehot) ** 2).sum(-1).mean()),
               'nll_win': float(F.binary_cross_entropy_with_logits(logits['win'] / t_win, y['win'])),
               'brier_win': float(((p_win - y['win']) ** 2).mean()),
               'ece_win': ece(p_win.numpy(), y['win'].numpy()), 'ece_tp_first': ece(p_out[:, 0].numpy(), (y['outcome'] == 0).float().numpy()),
               'mae_net_return': float((logits['net_return'] - y['net_return']).abs().mean()), 'rows': len(rows),
               'logit_abs_max': float(max(logits['outcome'].abs().max(), logits['win'].abs().max()))}
    metrics.update(metrics_extra)
    perception.train(); core.train()
    return metrics, logits, y


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any(): total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def prior_baseline(train, val):
    prior = torch.bincount(train['outcome'], minlength=3).float(); prior /= prior.sum()
    pw = float(train['win'].mean())
    onehot = F.one_hot(val['outcome'], 3).float()
    return {'nll_outcome': float(-(onehot * prior.log()).sum(-1).mean()),
            'brier_outcome': float(((prior - onehot) ** 2).sum(-1).mean()),
            'nll_win': float(F.binary_cross_entropy(torch.full_like(val['win'], pw), val['win'])),
            'brier_win': float(((pw - val['win']) ** 2).mean()), 'train_prior_outcome': prior.tolist(), 'train_prior_win': pw}


def fit_temperature(logits, target, kind, iters=300):
    log_t = torch.zeros((), requires_grad=True); opt = torch.optim.Adam([log_t], lr=0.05)
    for _ in range(iters):
        t = log_t.exp().clamp(0.05, 10.0); opt.zero_grad()
        loss = F.cross_entropy(logits / t, target) if kind == 'ce' else F.binary_cross_entropy_with_logits(logits / t, target)
        loss.backward(); opt.step()
    return float(log_t.exp().clamp(0.05, 10.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', default='data/plan_dataset/train_v1'); ap.add_argument('--val', default='data/plan_dataset/val_v1')
    ap.add_argument('--steps', type=int, required=True); ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--eval-every', type=int, default=1000); ap.add_argument('--ckpt-every', type=int, default=50000)
    ap.add_argument('--out', default='models/plan_system_one'); ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', type=int, default=1729); ap.add_argument('--max-cpu-steps', type=int, default=10000)
    ap.add_argument('--require-cuda', action='store_true'); ap.add_argument('--amp', action='store_true')
    ap.add_argument('--early-stopping-evals',type=int,default=0,help='Zero disables; consecutive unimproved VAL evaluations')
    ap.add_argument('--checkpoint-selection', choices=['val_nll', 'joint_auc_tp_mae'],
                    default='val_nll',
                    help='joint_auc_tp_mae requires VAL AUC(MAE_TRADE>=2%%) >= 0.60 and maximizes AUC(TP_FIRST)')
    # MANDAT v5 "réveil anti-chute" (2026-11-04): opt-in; défauts = comportement v4 exact.
    ap.add_argument('--mae-r-weight', type=float, default=0.5,
                    help='Poids de la régression MAE_R (v5 réveil-chute: 1.0)')
    ap.add_argument('--mae-r-clip', type=float, default=0.0,
                    help='Clippe la cible MAE_R à [0, clip] (v5: 3.0; 0 = pas de clip, héritage v4)')
    ap.add_argument('--crash-flag-weight', type=float, default=0.0,
                    help='Poids PROPRE du BCE FLAG_MAE_GT_2P5PCT (la chute) sorti de la moyenne des flags (v5: 1.0; 0 = héritage v4)')
    ap.add_argument('--crash-pos-weight', type=float, default=-1.0,
                    help='pos_weight du BCE crash: <0 = auto depuis TRAIN (neg/pos), >0 = valeur fixe')
    ap.add_argument('--crash-policy', choices=['legacy_absolute', 'relative_slfrac'], default='legacy_absolute',
                    help="v6B-R: relative_slfrac = crash supervisé sur FLAG_MAE_TRADE_R_GT_050/075 "
                         "(pos_weight auto PAR TÊTE depuis TRAIN) ; flag absolu 2.5%% = diagnostic seul")
    ap.add_argument('--flat',action='store_true',help='Control arm: flat attention pooling instead of the FiLM 4h->1h->5m cascade')
    ap.add_argument('--control-v2',action='store_true',help='Diagnostic control arm: pre-residual v2 cascade (z5m FiLM-modulated in cascade_proj). Checkpoint is NOT live-admissible (perception_version film_cascade_v2_film_mod_legacy).')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_cuda and device.type != 'cuda': raise SystemExit('CUDA required but unavailable')
    if device.type == 'cpu' and args.steps > args.max_cpu_steps:
        raise SystemExit(f'CPU training capped at {args.max_cpu_steps} steps; use GPU for {args.steps}')
    if args.steps > 10000:
        bench = Path(args.out) / 'gpu_benchmarks.json'
        if not bench.exists() or not all(json.loads(bench.read_text()).get(str(k), {}).get('passed') for k in (1000, 5000, 10000)):
            raise SystemExit('Runs >10K require passing 1K/5K/10K GPU benchmarks recorded in gpu_benchmarks.json')
    market = load_market_contract()
    if args.steps <= 0 or args.batch <= 0:
        raise SystemExit('Positive optimizer updates and batch size required')
    planned_example_presentations = args.steps * args.batch
    if args.steps > 10000 or planned_example_presentations >= 500000:
        market.require_verified_fees()
        raise SystemExit('500K blocked: LONG-only TRAIN/VAL EV, dataset oracle, mandatory baselines and example-count gates are not yet signed off')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    registry = get_feature_registry(); contract = FeatureAvailabilityContract(registry)
    layout = build_layout(contract.eligible_names(), contract)
    graph_window = load_graph_window()
    graph = RelationGraph(registry).qualify_on_raw_train(graph_window, contract)
    tr_t, tr, tr_m = load_split(args.train, layout, crash_policy=args.crash_policy)
    va_t, va, va_m = load_split(args.val, layout, crash_policy=args.crash_policy)
    if tr_m['split'] != 'train' or va_m['split'] != 'val': raise ValueError('Split manifest mismatch')
    if pd.Timestamp(tr_m['end']) >= pd.Timestamp(va_m['start']): raise ValueError('TRAIN must precede VAL')
    norm = Standardizer(tr_t); tr_t, va_t = norm(tr_t), norm(va_t)

    # MANDAT v5 réveil-chute: pos_weight du crash calculé AUTO depuis TRAIN
    # (déséquilibre neg/pos du FLAG_MAE_GT_2P5PCT — pénalise les faux négatifs).
    crash_pos_w_t = None
    crash_pos_weights = None
    if args.crash_policy == 'relative_slfrac':
        if args.crash_flag_weight <= 0:
            raise SystemExit('v6B-R exige --crash-flag-weight > 0')
        r50 = float(tr['mae_gt_2pct'].float().mean().item())
        r75 = float(tr['mae_gt_3pct'].float().mean().item())
        pw50, pw75 = (1 - r50) / r50, (1 - r75) / r75
        crash_pos_weights = (pw50, pw75)
        print(f"v6br_relative: TRAIN rates 0.50={r50:.4f} (pos_weight auto {pw50:.4f}) "
              f"0.75={r75:.4f} (pos_weight auto {pw75:.4f}) — pos_weight PAR TÊTE depuis TRAIN, "
              f"jamais le 4.46 de l'ancien flag absolu", flush=True)
    if args.crash_flag_weight > 0 and args.crash_policy != 'relative_slfrac':
        rate = float(tr['mae_gt_2p5pct'].float().mean().item())
        if args.crash_pos_weight > 0:
            pw_val = args.crash_pos_weight
        elif args.crash_pos_weight < 0:            # auto
            pw_val = (1.0 - rate) / max(rate, 1e-6)
        else:
            pw_val = None                          # 0 -> pas de pos_weight
        if pw_val is not None:
            crash_pos_w_t = torch.tensor(pw_val, device=device, dtype=torch.float32)
        print(f"v5_chute: crash_rate_train={rate:.4f} pos_weight={pw_val} "
              f"mae_r_clip={args.mae_r_clip if args.mae_r_clip > 0 else 'off'} "
              f"crash_w={args.crash_flag_weight} mae_r_w={args.mae_r_weight}", flush=True)

    perception = GroupedRelationalPerception(
        layout, graph, contract, flat=args.flat,
        variant='v2_film_legacy' if getattr(args, 'control_v2', False) else 'v3_residual').to(device)
    core = PlanJudgmentCore().to(device)
    params = list(perception.parameters()) + list(core.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warm = max(1, min(2000, args.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
    config = {**vars(args), 'device': str(device), 'git_commit': commit, 'train_manifest': tr_m['plans_sha256'],
              'val_manifest': va_m['plans_sha256'], 'registry_sha256': tr_m['registry_sha256'], 'torch': torch.__version__,
              'market': market.market, 'market_contract_sha256': market.sha256(),
              'action_space_contract_sha256': market.action_space_sha256(), 'fee_verified': market.fee_verified,
              'perception_version': perception.perception_version,
              'planned_example_presentations': planned_example_presentations,
              'steps_unit': 'optimizer_updates_not_unique_examples', 'experiment_500k_authorized': False,
              'checkpoint_selection': args.checkpoint_selection,
              'params': sum(p.numel() for p in params), 'train_plans': len(tr['outcome']), 'val_plans': len(va['outcome'])}
    step, best, history = 0, float('inf'), []
    bad_evals=0
    best_joint_auc = float('-inf')
    best_joint_metrics = None
    best_risk = {'score': float('-inf')}
    generator = torch.Generator().manual_seed(args.seed)
    last = out / 'last.pt'
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck['config']['train_manifest'] != config['train_manifest'] or ck['config']['val_manifest'] != config['val_manifest']:
            raise SystemExit('Resume refused: dataset manifests changed')
        perception.load_state_dict(ck['perception']); core.load_state_dict(ck['core'])
        opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        step, best, history = ck['step'], ck['best'], ck['history']
        torch.set_rng_state(ck['rng_cpu'].cpu()); np.random.set_state(ck['rng_np']); random.setstate(ck['rng_py'])
        norm=Standardizer(state=ck['standardizer'])
        bad_evals=ck.get('bad_evals',0)
        if (out / 'best_joint.pt').exists():
            joint_ck = torch.load(out / 'best_joint.pt', map_location='cpu', weights_only=False)
            best_joint_auc = float(joint_ck.get('best_joint_auc_tp_first', float('-inf')))
            best_joint_metrics = joint_ck.get('best_joint_metrics')
        if 'generator_state' in ck: generator.set_state(ck['generator_state'].cpu())
        else:
            # Reproduce sampling of older checkpoints, never seed+step and claim exact resume.
            for _ in range(step): torch.randint(0,len(tr['outcome']),(ck['config']['batch'],),generator=generator)
        if 'grad_scaler' in ck:scaler.load_state_dict(ck['grad_scaler'])
        if device.type=='cuda' and ck.get('rng_cuda'):torch.cuda.set_rng_state_all(ck['rng_cuda'])
    baseline = prior_baseline(tr, va)
    print(json.dumps({'config': config, 'val_prior_baseline': baseline}, indent=2, default=str), flush=True)

    def save(path, extra=None):
        torch.save({'perception': perception.state_dict(), 'core': core.state_dict(), 'optimizer': opt.state_dict(),
                    'scheduler': sched.state_dict(), 'step': step, 'best': best, 'history': history, 'config': config,
                    'standardizer': norm.state(), 'layout_names': list(layout.names), 'rng_cpu': torch.get_rng_state(),
                    'rng_np': np.random.get_state(), 'rng_py': random.getstate(),
                    'generator_state':generator.get_state(),'grad_scaler':scaler.state_dict(),'bad_evals':bad_evals,
                    'rng_cuda':torch.cuda.get_rng_state_all() if device.type=='cuda' else None, **(extra or {})}, path)

    n = len(tr['outcome']); t0 = time.time(); t_last = t0
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
    while step < args.steps:
        idx = torch.randint(0, n, (args.batch,), generator=generator)
        g, p, q, y = batch(tr_t, tr, idx, device)
        with torch.autocast(device.type, enabled=args.amp and device.type == 'cuda'):
            logits = core(perception(g['bar'], g['seq'], g['c1h'], g['c4h'], g['ind'], p, q))
        loss, parts = plan_losses({k: v.float() for k, v in logits.items()}, y,
                                  mae_r_weight=args.mae_r_weight,
                                  mae_r_clip=args.mae_r_clip if args.mae_r_clip > 0 else None,
                                  crash_flag_weight=args.crash_flag_weight if args.crash_flag_weight > 0 else None,
                                  crash_pos_weight=crash_pos_w_t,
                                  crash_policy=args.crash_policy,
                                  crash_pos_weights=crash_pos_weights)
        if not torch.isfinite(loss): raise SystemExit(f'Nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not math.isfinite(grad):raise SystemExit(f'Nonfinite gradient at step {step}')
        scaler.step(opt); scaler.update(); sched.step(); step += 1
        if step % args.eval_every == 0 or step == args.steps:
            metrics, _, _ = evaluate(perception, core, va_t, va, device)
            now = time.time()
            record = {'step': step, 'train_loss': float(loss.detach()), **{f'train_{k}': v for k, v in parts.items()}, 'grad_norm': grad,
                      'lr': sched.get_last_lr()[0], 'steps_per_s': args.eval_every / max(now - t_last, 1e-9),
                      'gpu_mem_gb': torch.cuda.max_memory_allocated() / 1e9 if device.type == 'cuda' else None,
                      **{f'val_{k}': v for k, v in metrics.items()}}
            t_last = now; history.append(record); print(json.dumps(record), flush=True)
            score = metrics['nll_outcome'] + metrics['nll_win']
            if score < best:
                best = score;bad_evals=0;save(out / 'best.pt')
            else:bad_evals+=1
            if args.checkpoint_selection == 'joint_auc_tp_mae':
                tp_auc = metrics.get('auc_tp_first')
                mae_auc = metrics.get('auc_mae_gt_2pct')
                if mae_auc is not None and mae_auc >= 0.60 and tp_auc is not None and tp_auc > best_joint_auc:
                    best_joint_auc = tp_auc
                    best_joint_metrics = {
                        'step': step,
                        'auc_tp_first': tp_auc,
                        'auc_mae_gt_2pct': mae_auc,
                    }
                    save(out / 'best_joint.pt', extra={
                        'best_joint_auc_tp_first': best_joint_auc,
                        'best_joint_metrics': best_joint_metrics,
                    })
            if args.crash_policy == 'relative_slfrac' and 'auc_mae_gt_2pct' in metrics:
                rs = 0.5 * metrics['auc_mae_gt_2pct'] + 0.5 * metrics['auc_mae_gt_3pct'] \
                     + 0.1 * metrics.get('r2_mae_r', 0.0)      # moyenne des AUC relatives + R² (jamais une seule AUC)
                if rs > best_risk['score']:
                    best_risk['score'] = rs
                    save(out / 'best_risk.pt', extra={'best_risk_score': rs})
        if step % args.ckpt_every == 0: save(out / f'step_{step}.pt')
        if step % args.eval_every == 0: save(last)
        if args.early_stopping_evals and bad_evals>=args.early_stopping_evals:break
    save(last)
    selected_checkpoint = out / 'best.pt'
    if args.checkpoint_selection == 'joint_auc_tp_mae':
        selected_checkpoint = out / 'best_joint.pt'
        if not selected_checkpoint.exists():
            raise SystemExit(
                'No VAL checkpoint met AUC(MAE_TRADE>=2%) >= 0.60; '
                'refusing NLL fallback'
            )
    best_ck = torch.load(selected_checkpoint, map_location=device, weights_only=False)
    perception.load_state_dict(best_ck['perception']); core.load_state_dict(best_ck['core'])
    _, logits, y = evaluate(perception, core, va_t, va, device)
    t_out = fit_temperature(logits['outcome'], y['outcome'], 'ce'); t_win = fit_temperature(logits['win'], y['win'], 'bce')
    calibrated, _, _ = evaluate(perception, core, va_t, va, device, temps=(t_out, t_win))
    yearly_auc = {}
    years = pd.DatetimeIndex(va['decision_ts']).year
    from sklearn.metrics import roc_auc_score
    for year in (2022, 2023):
        indices = np.flatnonzero(years == year)
        if not len(indices):
            continue
        idx = torch.as_tensor(indices, dtype=torch.long)
        target_tp = (y['outcome'][idx] == 0).numpy().astype(np.int64)
        if len(np.unique(target_tp)) < 2:
            continue
        model_tp = F.softmax(logits['outcome'][idx] / t_out, -1)[:, 0].numpy()
        baseline_sl = -va['plan'][idx, 1].numpy()
        mae_target = y['mae_gt_2pct'][idx].numpy().astype(np.int64)
        yearly_auc[str(year)] = {
            'rows': int(len(indices)),
            'auc_tp_first_model': float(roc_auc_score(target_tp, model_tp)),
            'auc_tp_first_sl_pct_only': float(roc_auc_score(target_tp, baseline_sl)),
            'auc_mae_trade_gt_2pct_model': (
                float(roc_auc_score(mae_target, torch.sigmoid(logits['mae_gt_2pct'][idx]).numpy()))
                if len(np.unique(mae_target)) > 1 and 'mae_gt_2pct' in logits else None
            ),
        }
    core.temp_outcome.fill_(t_out); core.temp_win.fill_(t_win); core.calibrated.fill_(True)
    save(out / 'best_calibrated.pt', {'temperatures': {'outcome': t_out, 'win': t_win}})
    beats = {k: calibrated[k] < baseline[k] for k in ('nll_outcome', 'brier_outcome', 'nll_win', 'brier_win')}
    train_metrics, _, _ = evaluate(perception,core,tr_t,tr,device,temps=(t_out,t_win))
    report = {'config': config,'train_metrics':train_metrics,'early_stopped':step<args.steps, 'steps': step, 'wall_s': time.time() - t0, 'best_val_score': best,
              'selected_checkpoint': str(selected_checkpoint),
              'best_joint_metrics': best_joint_metrics,
              'val_yearly_auc': yearly_auc,
              'val_prior_baseline': baseline,
              'val_calibrated': calibrated, 'temperatures': {'outcome': t_out, 'win': t_win}, 'beats_prior_baseline': beats,
              'history': history, 'test_evaluated': False, 'test_procedurally_sealed': False,
              'note': ('This run reads TRAIN/VAL only; TEST was not evaluated by this run. '
                       'Earlier session history records TEST access, so no end-to-end procedural-seal claim is made. '
                       'VAL is used for model selection and temperature; temperature alone does not prove calibration.')}
    (out / f'report_{step}.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps({'final_val_calibrated': calibrated, 'baseline': baseline, 'beats': beats}, indent=2))


if __name__ == '__main__':
    main()
