#!/usr/bin/env python
"""Resumable ADAN pipeline: D build -> S scan -> M supervised -> P guarded PPO.

No LLM calls, no order placement, TEST split is never read. Every stage writes
an artefact and a line in data/observability/AUTO_STATE.json (atomic replace).
Long jobs are meant to run detached:

    setsid nohup env PYTHONPATH=src python scripts/auto/pipeline.py \
        --stages dsm > logs/pipeline.log 2>&1 &

Resume by running the same command: completed stages whose artefacts still match
their manifests are skipped, a stage interrupted mid-way is redone from scratch
in a temporary directory and atomically renamed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from adan_trading_bot.data.nested_state_builder import NestedStateBuilder
from adan_trading_bot.features.feature_availability_contract import FeatureAvailabilityContract
from adan_trading_bot.features.feature_registry import get_feature_registry
from adan_trading_bot.offline.build_plan_dataset import PARQUET, RANGES, build
from adan_trading_bot.offline.validate_plan_dataset import validate as validate_dataset
from adan_trading_bot.policy.geometry_engine import TP_GRID_R
from adan_trading_bot.policy.market_contract import load_market_contract

STATE_PATH = ROOT / 'data/observability/AUTO_STATE.json'
LOG_DIR = ROOT / 'logs'

CONFIG = {
    # Dataset caps. Measured on 500 real TRAIN states: 23.2 s and ~58 plans/state.
    # 8k/6k keeps peak RSS under the ~1.5 GiB actually available in this host.
    'train_states': 8000,
    'val_states': 6000,
    'stride': 7,                      # coprime with 12 -> all 12 hourly phases
    'horizons': [144, 288],           # 12h et 24h uniquement (48=4h retiré, trop court pour TP 1.5R)
    'extended_sl_grid': True,         # 4% and 5% stops, account rule 4% x 80%
    'tp_grid': list(TP_GRID_R),       # frozen {1.5, 2.5, 3.5} R
    'train_dir': 'data/plan_dataset/train_v2_stride7',
    'val_dir': 'data/plan_dataset/val_v2_stride7',
    'oracle_states': 1000,
    # Scan gates, frozen BEFORE looking at VAL.
    'scan_min_states': 200,
    'scan_min_plans': 500,
    'scan_bootstrap': 1000,
    'scan_permutations': 200,
    'scan_alpha': 0.05,
    # Supervised long run. Batch 96 x 5000 = 480k presentations, below the
    # 500k fee-verification gate; the 300-step pilot is preserved in
    # models/plan_system_one_v2.
    'seeds': [1729, 2718],
    'steps': 5000,
    'batch': 96,
    'lr': 3e-4,
    'model_root': 'models/plan_system_one_v2_long',
    'min_available_bytes': 350 * 1024 ** 2,
    'min_combined_bytes': 1200 * 1024 ** 2,
    # Price-pct research envelope (scan_tppct_v1). TP is fixed in PRICE percent
    # and R is derived from the SL (tp_r = tp_pct / sl_pct, sane band [0.5, 6]).
    # Freeze BEFORE looking at VAL; touched only by stages dt/st.
    'tp_pct_grid': [0.010, 0.015, 0.020, 0.025, 0.030],
    'tp_pct_horizons': [48, 144, 288, 360],
    'tp_pct_train_dir': 'data/plan_dataset/train_tppct_v1',
    'tp_pct_val_dir': 'data/plan_dataset/val_tppct_v1',
    'tp_pct_extended_sl_grid': True,
    'scan_fees_tppct': [0.004, 0.002, 0.005],   # central 0.4% RT, optimistic 0.2%, legacy 0.5%
    'scan_report_tppct': 'data/observability/scan_tppct_v1.json',
}


# --------------------------------------------------------------------------- state
def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 ** 2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def record(stage: str, status: str, **payload) -> None:
    state = load_state()
    pipeline = state.setdefault('pipeline', {})
    entry = {'status': status, 'updated_at': now(), **payload}
    pipeline[stage] = entry
    state['pipeline'] = pipeline
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_PATH.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(state, indent=2) + '\n')
    temporary.replace(STATE_PATH)
    print(json.dumps({'stage': stage, 'status': status, **payload}, default=str), flush=True)


def available_bytes() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


def swap_free_bytes() -> int:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('SwapFree:'):
            return int(line.split()[1]) * 1024
    return 0


def guard_memory(stage: str) -> None:
    available, swap = available_bytes(), swap_free_bytes()
    # The host runs the agent runtime itself (~8 GiB). MemAvailable alone is
    # misleading when swap is free; require both a hard floor and combined room,
    # and record both numbers so a stop is auditable.
    if available < CONFIG['min_available_bytes'] or available + swap < CONFIG['min_combined_bytes']:
        record(stage, 'blocked_memory', available_bytes=available, swap_free_bytes=swap,
               required_bytes=CONFIG['min_available_bytes'],
               required_combined_bytes=CONFIG['min_combined_bytes'],
               note='clean stop: host memory below measured build/train need')
        raise SystemExit(f'BLOCKED_MEMORY available={available} swap={swap}')


def run(command, *, check=True, env=None):
    print(f'$ {" ".join(map(str, command))}', flush=True)
    result = subprocess.run(list(map(str, command)), cwd=ROOT, check=check,
                            env={**os.environ, 'PYTHONPATH': 'src', **(env or {})})
    return result.returncode


# --------------------------------------------------------------------------- stage D
def _write_dataset(directory: Path, states: pd.DataFrame, plans: pd.DataFrame,
                   metadata: dict, raw_path: Path) -> None:
    staging = directory.with_name(directory.name + '.tmp')
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    states.to_parquet(staging / 'states.parquet', index=False)
    plans.to_parquet(staging / 'plans.parquet', index=False)
    metadata = dict(metadata)
    metadata['states_sha256'] = sha256(staging / 'states.parquet')
    metadata['plans_sha256'] = sha256(staging / 'plans.parquet')
    raw_path = Path(raw_path).resolve()
    try:
        dataset_label = str(raw_path.relative_to(ROOT))
    except ValueError:
        dataset_label = str(raw_path)
    metadata['dataset_path'] = dataset_label
    metadata['dataset_sha256'] = sha256(raw_path)
    metadata['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    metadata['git_dirty'] = bool(subprocess.check_output(['git', 'diff', '--name-only'], cwd=ROOT).strip())
    metadata['generated_at'] = now()
    (staging / 'manifest.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    if directory.exists():
        raise ValueError(f'refuse overwrite {directory}; remove it explicitly to rebuild')
    staging.rename(directory)


def valid_dataset(directory: Path, split: str) -> bool:
    manifest = directory / 'manifest.json'
    if not manifest.exists():
        return False
    meta = json.loads(manifest.read_text())
    if meta.get('split') != split or meta.get('test_touched') or meta.get('version') != 'plan-conditioned-spot-long-v2':
        return False
    if list(meta.get('tp_grid', [])) != CONFIG['tp_grid'] or not meta.get('extended_sl_grid'):
        return False
    if meta.get('stride_bars') != CONFIG['stride']:
        return False
    for name in ('states', 'plans'):
        if not (directory / f'{name}.parquet').exists():
            return False
        if sha256(directory / f'{name}.parquet') != meta.get(f'{name}_sha256'):
            return False
    return True


def stage_d() -> None:
    guard_memory('D')
    raw_path = Path(PARQUET)
    raw = pd.read_parquet(raw_path, columns=['open', 'high', 'low', 'close', 'volume'])
    market = load_market_contract()
    for split, cap, name in (('train', CONFIG['train_states'], CONFIG['train_dir']),
                             ('val', CONFIG['val_states'], CONFIG['val_dir'])):
        directory = ROOT / name
        if valid_dataset(directory, split):
            record('D', 'reused', split=split, directory=name,
                   states=int(json.loads((directory / 'manifest.json').read_text())['state_rows']))
            continue
        started = time.time()
        states, plans, meta = build(
            raw, split=split, max_states=cap, stride=CONFIG['stride'],
            horizons=tuple(CONFIG['horizons']), extended_sl_grid=CONFIG['extended_sl_grid'],
            tp_grid=tuple(CONFIG['tp_grid']), market=market)
        _write_dataset(directory, states, plans, meta, raw_path)
        phased = pd.to_datetime(states.decision_open_ts).dt.minute // 5 + 1
        shares = phased.value_counts(normalize=True)
        payload = {
            'split': split, 'directory': name, 'states': len(states), 'plans': len(plans),
            'seconds': round(time.time() - started, 1),
            'counters': meta['counters'], 'admitted_fraction': round(len(states) / meta['counters']['selected_decisions'], 4),
            'phase_min_share': round(float(shares.min()), 4), 'phase_count': int(shares.size),
            'reachability': [{'tp_r': float(tp), 'horizon': int(h),
                              'tp_first': round(float(g.Y_TP_FIRST.mean()), 4),
                              'sl_first': round(float(g.Y_SL_FIRST.mean()), 4),
                              'timeout': round(float(g.TIMEOUT.mean()), 4),
                              'net_mean_R': round(float(g.NET_RETURN.mean()), 4), 'n': int(len(g))}
                             for (tp, h), g in plans.groupby(['tp_r', 'horizon'])],
        }
        if shares.size != 12 or shares.min() < 0.05:
            record('D', 'failed_phase_coverage', **payload)
            raise SystemExit('D failed: 12 hourly phases must each hold >= 5% of states')
        # Independent scalar oracle on a bounded temporal sample.
        report = validate_dataset(min(CONFIG['oracle_states'], len(states)), CONFIG['stride'],
                                  tuple(CONFIG['horizons']), split=split, dataset_dir=directory)
        (directory / 'oracle_report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
        bad = {k: v for k, v in report['field_divergences'].items() if v}
        bad_checks = {k: v for k, v in report['contract_checks'].items() if v}
        payload.update(oracle_states=report['states'], oracle_divergences=bad,
                       oracle_contract_checks=bad_checks,
                       oracle_report=str((directory / 'oracle_report.json').relative_to(ROOT)))
        if bad or bad_checks:
            record('D', 'failed_oracle', **payload)
            raise SystemExit(f'D failed oracle: {bad} {bad_checks}')
        record('D', 'done', **payload)


# --------------------------------------------------------------------------- stage S
SL_EDGES = [0.0, 0.018, 0.022, 0.026, 0.030, 0.036, 0.042, 0.0501]


def _cell_frame(directory: Path, split: str) -> pd.DataFrame:
    states = pd.read_parquet(directory / 'states.parquet', columns=['state_id', 'decision_open_ts'])
    plans = pd.read_parquet(directory / 'plans.parquet',
                            columns=['state_id', 'tp_r', 'horizon', 'sl_pct', 'NET_RETURN',
                                     'Y_TP_FIRST', 'Y_SL_FIRST', 'TIMEOUT', 'Y_WIN'])
    frame = plans.merge(states, on='state_id', how='left')
    frame['phase'] = pd.to_datetime(frame.decision_open_ts).dt.minute // 5 + 1
    frame['day'] = pd.to_datetime(frame.decision_open_ts).dt.floor('D')
    frame['sl_bucket'] = pd.cut(frame.sl_pct, SL_EDGES, right=False)
    frame['year'] = pd.to_datetime(frame.decision_open_ts).dt.year
    frame['split'] = split
    return frame


def _net_at_fee(frame: pd.DataFrame, fee_rt: float) -> np.ndarray:
    """Dataset labels use 0.5% RT. Re-price NET_R analytically, never relabel."""
    gross = frame.NET_RETURN.to_numpy() + 0.005 / frame.sl_pct.to_numpy()
    return gross - fee_rt / frame.sl_pct.to_numpy()


def _cell_means(frame: pd.DataFrame, value: str, columns) -> pd.DataFrame:
    return frame.groupby(list(columns), observed=True)[value].mean().reset_index()


def _block_bootstrap_ci(frame: pd.DataFrame, cell_mask: np.ndarray, value: str,
                        draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    subset = frame.loc[cell_mask, ['day', value]]
    per_day = subset.groupby('day', observed=True)[value].agg(['sum', 'count'])
    sums = per_day['sum'].to_numpy()
    counts = per_day['count'].to_numpy()
    n_days = len(sums)
    if n_days < 2:
        return float('nan'), float('nan'), float('nan')
    picks = rng.integers(0, n_days, size=(draws, n_days))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(means.mean())


def _scan_split(frame: pd.DataFrame, *, label: str, value: str) -> dict:
    keys = ['tp_r', 'horizon', 'sl_bucket', 'phase']
    cells = frame.groupby(keys, observed=True).agg(
        n=('NET_RETURN', 'size'), states=('state_id', 'nunique'),
        ev=(value, 'mean'), tp_first=('Y_TP_FIRST', 'mean'),
        sl_first=('Y_SL_FIRST', 'mean'), timeout=('TIMEOUT', 'mean'), win=('Y_WIN', 'mean')).reset_index()
    # Unconditional reference for the same TP/horizon/SL bucket, all phases.
    marginal = frame.groupby(['tp_r', 'horizon', 'sl_bucket'], observed=True)[value].mean().rename('ev_unconditional')
    cells = cells.merge(marginal, on=['tp_r', 'horizon', 'sl_bucket'], how='left')
    cells['excess'] = cells.ev - cells.ev_unconditional
    rng = np.random.default_rng(1729)
    boots = []
    for _, row in cells.iterrows():
        mask = ((frame.tp_r == row.tp_r) & (frame.horizon == row.horizon)
                & (frame.sl_bucket == row.sl_bucket) & (frame.phase == row.phase)).to_numpy()
        low, high, _ = _block_bootstrap_ci(frame, mask, value, CONFIG['scan_bootstrap'], rng)
        boots.append((low, high))
    cells['ci_low'] = [b[0] for b in boots]
    cells['ci_high'] = [b[1] for b in boots]
    eligible = cells[(cells.states >= CONFIG['scan_min_states']) & (cells.n >= CONFIG['scan_min_plans'])].copy()
    eligible['passes'] = (eligible.excess > 0) & (eligible.ci_low > 0)
    return {'label': label, 'cells': len(cells), 'eligible_cells': len(eligible),
            'passing_cells': int(eligible.passes.sum()), 'top': eligible.sort_values('excess', ascending=False).head(15).to_dict('records')}


def _permutation_null(frame: pd.DataFrame, value: str, observed_max: float) -> dict:
    """Assign a random phase per STATE, preserving within-state plan correlation.

    The null is "no phase-conditional edge": the state's plan outcomes stay intact,
    only its phase label moves. Max excess over all eligible cells is recomputed so
    the p-value accounts for searching many cells.
    """
    keys = ['tp_r', 'horizon', 'sl_bucket']
    frame = frame.copy()
    frame['cell'] = frame.tp_r.astype(str) + '|' + frame.horizon.astype(str) + '|' + frame.sl_bucket.astype(str)
    per_state = frame.groupby(['state_id', 'cell'], observed=True)[value].mean().reset_index()
    states = per_state.state_id.unique()
    phases = frame.groupby('state_id', observed=True).phase.first().reindex(states).to_numpy()
    pivot = per_state.pivot(index='state_id', columns='cell', values=value).reindex(states)
    matrix = pivot.to_numpy(dtype=float)
    valid = np.isfinite(matrix)
    rng = np.random.default_rng(2720)
    maxima = np.empty(CONFIG['scan_permutations'])
    for index in range(CONFIG['scan_permutations']):
        shuffled = rng.permutation(phases)
        cell_excess = np.full(matrix.shape[1], -np.inf)
        for phase in range(1, 13):
            mask = (shuffled[:, None] == phase) & valid
            counts = mask.sum(axis=0)
            sums = np.where(mask, matrix, 0.0).sum(axis=0)
            means = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
            # Excess vs the phase-pooled marginal for this cell.
            pooled = np.divide(np.where(valid, matrix, 0).sum(0), valid.sum(0))
            cell_excess = np.fmax(cell_excess, means - pooled)
        maxima[index] = np.nanmax(cell_excess)
    p_value = float((np.sum(maxima >= observed_max) + 1) / (len(maxima) + 1))
    return {'observed_max_excess': float(observed_max), 'permutations': int(len(maxima)),
            'null_max_quantile_95': float(np.quantile(maxima, 0.95)), 'p_value': p_value}


def stage_s() -> None:
    guard_memory('S')
    train = _cell_frame(ROOT / CONFIG['train_dir'], 'train')
    val = _cell_frame(ROOT / CONFIG['val_dir'], 'val')
    reports = {}
    for fee in (0.005, 0.002):
        train['net'] = _net_at_fee(train, fee)
        val['net'] = _net_at_fee(val, fee)
        train_report = _scan_split(train, label=f'train_fee_{fee}', value='net')
        observed = max((row['excess'] for row in train_report['top']), default=float('nan'))
        null = _permutation_null(train, 'net', observed) if np.isfinite(observed) else {'p_value': float('nan')}
        selected = [row for row in train_report['top'] if row.get('passes')]
        validation = []
        for subset, name in ((val[val.year == 2022], 'val_2022'), (val[val.year == 2023], 'val_2023')):
            if subset.empty:
                continue
            validation.append(_scan_split(subset, label=f'{name}_fee_{fee}', value='net'))
        key = f'fee_{fee}'
        reports[key] = {'train': {k: v for k, v in train_report.items() if k != 'top'},
                        'train_top': train_report['top'], 'permutation_null': null,
                        'selected_count': len(selected),
                        'val_2022': {'passing_cells': validation[0]['passing_cells'], 'cells': validation[0]['eligible_cells']} if validation else None,
                        'val_2023': {'passing_cells': validation[1]['passing_cells'], 'cells': validation[1]['eligible_cells']} if len(validation) > 1 else None,
                        'selected_cells': selected}
    out = ROOT / 'data/observability/scan_v2.json'
    out.write_text(json.dumps(reports, indent=2, default=str) + '\n')
    summary = {fee: {'train_passing': r['train']['passing_cells'],
                     'p_value': r['permutation_null'].get('p_value'),
                     'val_2022_passing': (r['val_2022'] or {}).get('passing_cells'),
                     'val_2023_passing': (r['val_2023'] or {}).get('passing_cells')}
               for fee, r in reports.items()}
    record('S', 'done', report='data/observability/scan_v2.json', summary=summary)
    print(json.dumps(summary, indent=2), flush=True)


# --------------------------------------------------------------------------- stage stppct
TPPCT_KEYS = ['tp_pct', 'horizon', 'sl_bucket']


def _tppct_cell_frame(directory: Path, split: str) -> pd.DataFrame:
    states = pd.read_parquet(directory / 'states.parquet', columns=['state_id', 'decision_open_ts'])
    plans = pd.read_parquet(directory / 'plans.parquet',
                            columns=['state_id', 'tp_r', 'tp_pct', 'horizon', 'sl_pct', 'NET_RETURN',
                                     'Y_TP_FIRST', 'Y_SL_FIRST', 'TIMEOUT', 'Y_WIN', 'MFE'])
    frame = plans.merge(states, on='state_id', how='left')
    frame['phase'] = pd.to_datetime(frame.decision_open_ts).dt.minute // 5 + 1
    frame['day'] = pd.to_datetime(frame.decision_open_ts).dt.floor('D')
    frame['sl_bucket'] = pd.cut(frame.sl_pct, SL_EDGES, right=False)
    frame['year'] = pd.to_datetime(frame.decision_open_ts).dt.year
    frame['split'] = split
    return frame


def _tppct_reprice(frame: pd.DataFrame, fee_rt: float, stored_fee: float) -> np.ndarray:
    """Gross is defined as stored NET + stored_fee/sl; never relabel, just re-price."""
    gross = frame.NET_RETURN.to_numpy() + stored_fee / frame.sl_pct.to_numpy()
    return gross - fee_rt / frame.sl_pct.to_numpy()


def _tppct_cells(frame: pd.DataFrame, *, label: str, value: str) -> dict:
    """Absolute gate scan: EV > 0 AND CI95_low > 0 (user envelope test).

    Bootstrap is day-blocked exactly like stage_s; gates (>=200 states,
    >=500 plans per cell) are the pre-registered stage_s values, restated.
    """
    cells = frame.groupby(TPPCT_KEYS, observed=True).agg(
        n=('NET_RETURN', 'size'), states=('state_id', 'nunique'),
        ev=(value, 'mean'), tp_first=('Y_TP_FIRST', 'mean'),
        sl_first=('Y_SL_FIRST', 'mean'), timeout=('TIMEOUT', 'mean'), win=('Y_WIN', 'mean')).reset_index()
    marginal = frame.groupby(['tp_pct', 'horizon', 'sl_bucket'], observed=True)[value].mean().rename('ev_unconditional')
    cells = cells.merge(marginal, on=['tp_pct', 'horizon', 'sl_bucket'], how='left')
    cells['excess'] = cells.ev - cells.ev_unconditional
    rng = np.random.default_rng(1729)
    boots = []
    for _, row in cells.iterrows():
        mask = ((frame.tp_pct == row.tp_pct) & (frame.horizon == row.horizon)
                & (frame.sl_pct <= row.sl_bucket.right if pd.notna(row.sl_bucket.right) else True)
                & (frame.sl_pct >= row.sl_bucket.left if pd.notna(row.sl_bucket.left) else True)).to_numpy()
        low, high, _ = _block_bootstrap_ci(frame, mask, value, CONFIG['scan_bootstrap'], rng)
        boots.append((low, high))
    cells['ci_low'] = [b[0] for b in boots]
    cells['ci_high'] = [b[1] for b in boots]
    eligible = cells[(cells.states >= CONFIG['scan_min_states']) & (cells.n >= CONFIG['scan_min_plans'])].copy()
    eligible['passes_abs'] = (eligible.ev > 0) & (eligible.ci_low > 0)
    eligible['passes_excess'] = (eligible.excess > 0) & (eligible.ci_low > 0)
    return {'label': label, 'cells': len(cells), 'eligible_cells': len(eligible),
            'passing_abs': int(eligible.passes_abs.sum()), 'passing_excess': int(eligible.passes_excess.sum()),
            'gate': {'min_states': CONFIG['scan_min_states'], 'min_plans': CONFIG['scan_min_plans']},
            'best_abs': eligible.sort_values('ev', ascending=False).head(10).to_dict('records'),
            'best_excess': eligible.sort_values('excess', ascending=False).head(10).to_dict('records')}


def _tppct_best_sl(frame: pd.DataFrame, value: str) -> list:
    """Best SL per (tp_pct, horizon): the SL is the degree of freedom here."""
    grid = frame.groupby(['tp_pct', 'horizon', 'sl_pct'], observed=True).agg(
        n=('NET_RETURN', 'size'), states=('state_id', 'nunique'),
        ev=(value, 'mean'), tp_first=('Y_TP_FIRST', 'mean'), sl_first=('Y_SL_FIRST', 'mean')).reset_index()
    rng = np.random.default_rng(1729)
    rows = []
    for _, row in grid.iterrows():
        mask = ((frame.tp_pct == row.tp_pct) & (frame.horizon == row.horizon)
                & (np.isclose(frame.sl_pct, row.sl_pct, rtol=0, atol=1e-12))).to_numpy()
        low, high, _ = _block_bootstrap_ci(frame, mask, value, CONFIG['scan_bootstrap'], rng)
        rows.append({**row.to_dict(), 'ci_low': low, 'ci_high': high})
    out = pd.DataFrame(rows)
    return out.sort_values('ev', ascending=False).groupby(['tp_pct', 'horizon']).head(1).to_dict('records')


def _tppct_hit_rate(frame: pd.DataFrame) -> list:
    """TP touch rate independent of TP/SL ORDER: MFE is uncensored over the full
    horizon (no stop at first resolution), so hit = MFE >= tp_pct is exact."""
    hit = frame.assign(hit=frame.MFE >= frame.tp_pct)
    return (hit.groupby(['tp_pct', 'horizon', 'year'], observed=True).hit.agg(['mean', 'size']).reset_index()
            .rename(columns={'mean': 'hit_rate', 'size': 'n'}).to_dict('records'))


def stage_st() -> None:
    """Scan in the price-pct envelope: tp_pct grid, horizons 48-360, fees 0.4/0.2/0.5%."""
    guard_memory('st')
    stored_fee = None
    frame_train = _tppct_cell_frame(ROOT / CONFIG['tp_pct_train_dir'], 'train')
    frame_val = _tppct_cell_frame(ROOT / CONFIG['tp_pct_val_dir'], 'val')
    manifests = {}
    for name in (CONFIG['tp_pct_train_dir'], CONFIG['tp_pct_val_dir']):
        m = json.loads((ROOT / name / 'manifest.json').read_text())
        manifests[name] = m
        if stored_fee is None:
            stored_fee = float(m['fees_rt_assumption'])
    reports = {}
    for fee in CONFIG['scan_fees_tppct']:
        tr, va = frame_train.copy(), frame_val.copy()
        tr['net'] = _tppct_reprice(tr, fee, stored_fee)
        va['net'] = _tppct_reprice(va, fee, stored_fee)
        per_year = {}
        for year in (2022, 2023):
            subset = va[va.year == year]
            if len(subset):
                per_year[str(year)] = _tppct_cells(subset, label=f'val_{year}_fee_{fee}', value='net')
        best = _tppct_best_sl(va, value='net')
        take = _tppct_hit_rate(va[['tp_pct', 'horizon', 'year', 'MFE']])
        reports[f'fee_{fee}'] = {'train': _tppct_cells(tr, label=f'train_fee_{fee}', value='net'),
                                 'val_by_year': per_year,
                                 'best_sl_per_cell_val_full': best,
                                 'tp_hit_rate_val_by_year': take,
                                 'stored_fee': stored_fee}
    verdict = {}
    for fee_key, rep in reports.items():
        verdict[fee_key] = {
            'train_passing_abs': rep['train']['passing_abs'],
            'val_2022_passing_abs': (rep['val_by_year'].get('2022') or {}).get('passing_abs'),
            'val_2023_passing_abs': (rep['val_by_year'].get('2023') or {}).get('passing_abs'),
        }
    payload = {'protocol': {
        'envelope': {'tp_pct_grid': CONFIG['tp_pct_grid'], 'horizons': CONFIG['tp_pct_horizons'],
                     'extended_sl_grid': CONFIG['tp_pct_extended_sl_grid'],
                     'tp_r_limits': [0.5, 6.0],
                     'note': 'TP fixed in price; R derived from SL (SL is the degree of freedom)'},
        'fees_scenario': CONFIG['scan_fees_tppct'], 'stored_fee': stored_fee,
        'bootstrap': {'draws': CONFIG['scan_bootstrap'], 'block': 'decision day'},
        'gates': {'min_states': CONFIG['scan_min_states'], 'min_plans': CONFIG['scan_min_plans'],
                  'pass_criterion': 'ABSOLUTE EV > 0 AND CI95_low > 0; legacy relative excess gate reported separately'},
        'test_split_read': False,
    }, 'reports': reports, 'verdict_summary': verdict}
    out = ROOT / CONFIG['scan_report_tppct']
    out.write_text(json.dumps(payload, indent=2, default=str) + '\n')
    record('st', 'done', report=str(out.relative_to(ROOT)), summary=verdict)
    print(json.dumps(verdict, indent=2), flush=True)


def stage_dt() -> None:
    """Build TRAIN/VAL in the PRICE_PCT research envelope (tp_r derived from SL).

    Mirrors stage_d gates (phase coverage, independent oracle) on the new
    versioned directories; the frozen tp_r canon paths stay untouched.
    """
    from adan_trading_bot.policy.geometry_engine import TP_MIN_R
    guard_memory('dt')
    raw_path = Path(PARQUET)
    raw = pd.read_parquet(raw_path, columns=['open', 'high', 'low', 'close', 'volume'])
    market = load_market_contract()
    for split, cap, name in (('train', CONFIG['train_states'], CONFIG['tp_pct_train_dir']),
                             ('val', CONFIG['val_states'], CONFIG['tp_pct_val_dir'])):
        directory = ROOT / name
        if valid_dataset(directory, split):
            record('dt', 'reused', split=split, directory=name,
                   states=int(json.loads((directory / 'manifest.json').read_text())['state_rows']))
            continue
        started = time.time()
        states, plans, meta = build(
            raw, split=split, max_states=cap, stride=CONFIG['stride'],
            horizons=tuple(CONFIG['tp_pct_horizons']),
            extended_sl_grid=CONFIG['tp_pct_extended_sl_grid'],
            tp_grid=(TP_MIN_R,),
            tp_pct_grid=tuple(CONFIG['tp_pct_grid']), market=market)
        _write_dataset(directory, states, plans, meta, raw_path)
        phased = pd.to_datetime(states.decision_open_ts).dt.minute // 5 + 1
        shares = phased.value_counts(normalize=True)
        payload = {
            'split': split, 'directory': name, 'states': len(states), 'plans': len(plans),
            'seconds': round(time.time() - started, 1),
            'counters': meta['counters'], 'admitted_fraction': round(len(states) / meta['counters']['selected_decisions'], 4),
            'phase_min_share': round(float(shares.min()), 4), 'phase_count': int(shares.size),
            'reachability': [{'tp_pct': float(tp), 'horizon': int(h),
                              'tp_first': round(float(g.Y_TP_FIRST.mean()), 4),
                              'sl_first': round(float(g.Y_SL_FIRST.mean()), 4),
                              'timeout': round(float(g.TIMEOUT.mean()), 4),
                              'net_mean_R': round(float(g.NET_RETURN.mean()), 4), 'n': int(len(g))}
                             for (tp, h), g in plans.groupby(['tp_pct', 'horizon'])],
        }
        if shares.size != 12 or shares.min() < 0.05:
            record('dt', 'failed_phase_coverage', **payload)
            raise SystemExit('dt failed: 12 hourly phases must each hold >= 5% of states')
        # Independent scalar oracle on a bounded temporal sample (PRICE_PCT aware).
        report = validate_dataset(min(CONFIG['oracle_states'], len(states)), CONFIG['stride'],
                                  tuple(CONFIG['tp_pct_horizons']), split=split, dataset_dir=directory)
        (directory / 'oracle_report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
        bad = {k: v for k, v in report['field_divergences'].items() if v}
        bad_checks = {k: v for k, v in report['contract_checks'].items() if v}
        payload.update(oracle_states=report['states'], oracle_divergences=bad,
                       oracle_contract_checks=bad_checks,
                       oracle_report=str((directory / 'oracle_report.json').relative_to(ROOT)))
        if bad or bad_checks:
            record('dt', 'failed_oracle', **payload)
            raise SystemExit(f'dt failed oracle: {bad} {bad_checks}')
        record('dt', 'done', **payload)


def _plan_only_baseline(train_dir: Path, val_dir: Path, out: Path) -> dict:
    """Trivial baseline: plan features only, no market state. If the network does
    not beat this, the extra perception is not demonstrated."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score

    def load(directory):
        plans = pd.read_parquet(directory / 'plans.parquet',
                                columns=['sl_pct', 'tp_r', 'horizon', 'Y_TP_FIRST', 'Y_SL_FIRST', 'TIMEOUT'])
        x = np.stack([plans.sl_pct, plans.tp_r, plans.horizon / 288.0], axis=1)
        y = np.where(plans.Y_TP_FIRST == 1, 0, np.where(plans.Y_SL_FIRST == 1, 1, 2))
        return x, y

    xtr, ytr = load(train_dir)
    xva, yva = load(val_dir)
    model = LogisticRegression(max_iter=500)
    model.fit(xtr, ytr)
    proba = model.predict_proba(xva)
    metrics = {'nll_outcome': float(log_loss(yva, proba, labels=[0, 1, 2])),
               'auc_tp_first': float(roc_auc_score((yva == 0).astype(int), proba[:, 0])),
               'auc_sl_first': float(roc_auc_score((yva == 1).astype(int), proba[:, 1])),
               'train_rows': int(len(ytr)), 'val_rows': int(len(yva))}
    (out / 'plan_only_baseline.json').write_text(json.dumps(metrics, indent=2) + '\n')
    return metrics


def stage_m() -> None:
    guard_memory('M')
    root = ROOT / CONFIG['model_root']
    root.mkdir(parents=True, exist_ok=True)
    baseline = _plan_only_baseline(ROOT / CONFIG['train_dir'], ROOT / CONFIG['val_dir'], root)
    runs = {}
    for arm, extra in (('cascade', []), ('flat', ['--flat'])):
        for seed in CONFIG['seeds']:
            out = root / f'{arm}_seed{seed}'
            report = out / f'report_{CONFIG["steps"]}.json'
            if report.exists():
                runs[f'{arm}_{seed}'] = json.loads(report.read_text())
                continue
            command = [sys.executable, '-m', 'adan_trading_bot.offline.train_plan_system_one',
                       '--train', CONFIG['train_dir'], '--val', CONFIG['val_dir'],
                       '--steps', CONFIG['steps'], '--batch', CONFIG['batch'], '--lr', CONFIG['lr'],
                       '--eval-every', 1000, '--ckpt-every', 1000,
                       '--seed', seed, '--out', out, *extra]
            code = run(command)
            if code != 0 or not report.exists():
                record('M', 'failed_training', arm=arm, seed=seed, exit_code=code)
                raise SystemExit(f'M failed: {arm} seed {seed}')
            runs[f'{arm}_{seed}'] = json.loads(report.read_text())
    summary = {}
    for arm in ('cascade', 'flat'):
        for seed in CONFIG['seeds']:
            result = runs[f'{arm}_{seed}']
            summary[f'{arm}_{seed}'] = {
                'val_calibrated': result['val_calibrated'],
                'beats_prior': result['beats_prior_baseline'],
                'train_loss_first': result['history'][0]['train_loss'] if result['history'] else None,
                'train_loss_last': result['history'][-1]['train_loss'] if result['history'] else None,
                'wall_s': result['wall_s'],
            }
    record('M', 'done', plan_only_baseline=baseline, runs=summary,
           note='pilot: 300 optimizer steps/seed, VAL used for selection only, TEST untouched')
    print(json.dumps({'plan_only_baseline': baseline, 'runs': summary}, indent=2), flush=True)


# --------------------------------------------------------------------------- stage P
def _find_ppo_entry() -> Path | None:
    for candidate in ('scripts/train_ppo.py', 'scripts/training/train_ppo.py',
                      'scripts/launch_500k_prod.sh', 'src/adan_trading_bot/training/trainer.py'):
        path = ROOT / candidate
        if path.exists():
            return path
    return None


def stage_p() -> None:
    entry = _find_ppo_entry()
    if entry is None:
        record('P', 'not_run_no_entrypoint',
               note='No verified PPO entrypoint in tree; refusing to invent one.')
        return
    guard_memory('P')
    indicators = ROOT / 'data/processed/indicators/train/BTCUSDT_BINANCE'
    if not indicators.exists():
        record('P', 'not_run_missing_indicators', path=str(indicators))
        return
    record('P', 'ready_not_launched', entrypoint=str(entry.relative_to(ROOT)),
           indicators=str(indicators.relative_to(ROOT)),
           note='PPO is deliberately gated behind a passing supervised pilot; launch manually after reading stage M.')


STAGES = {'d': stage_d, 's': stage_s, 'm': stage_m, 'p': stage_p,
          'dt': stage_dt, 'st': stage_st}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages', default='dsm', help='subset of d,s,m,p (canon) + dt,dt-build price-pct scan stages: dt,st')
    parser.add_argument('--reset', action='store_true', help='clear the pipeline state section only')
    args = parser.parse_args()
    if args.reset:
        state = load_state(); state.pop('pipeline', None)
        STATE_PATH.write_text(json.dumps(state, indent=2) + '\n')
    LOG_DIR.mkdir(exist_ok=True)
    record('run', 'started', stages=args.stages, pid=os.getpid(),
           mem_available=available_bytes(), config=CONFIG)
    tokens = args.stages.replace(',', ' ').split()
    stages_to_run = []
    for token in tokens:
        if token in STAGES:
            stages_to_run.append(token)
        elif all((c in STAGES) for c in token):        # legacy char form: 'dsm'
            stages_to_run.extend(list(token))
    failures = [token for token in tokens if token not in stages_to_run and not all((c in STAGES) for c in token)]
    for stage in stages_to_run:
        print(f'=== stage {stage.upper()} {now()} ===', flush=True)
        STAGES[stage]()
    record('run', 'finished', stages=args.stages, pid=os.getpid())


if __name__ == '__main__':
    main()
