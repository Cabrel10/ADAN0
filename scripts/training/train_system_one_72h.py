#!/usr/bin/env python
"""Train causal System One scores for the asymmetric 1h/72h SPOT barrier."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / "src/adan_trading_bot/environment/clock_1h_72h_env.py"
ASSET_PATHS = {
    "BTCUSDT": ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
    "DOGEUSDT": ROOT / "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet",
}
TRAIN_START = pd.Timestamp("2018-01-01")
TRAIN_END = pd.Timestamp("2022-01-01")
VAL_WARMUP_START = pd.Timestamp("2021-08-01")
VAL_END = pd.Timestamp("2024-01-01")
BAR_NS = 5 * 60 * 1_000_000_000
HORIZON_BARS = 72 * 12
SL_MIN = 0.017
SL_MAX = 0.025
TP_R = 2.0
BE_TRIGGER_R = 1.0
BE_STOP_RETURN = 0.006
FEE_RT = 0.005
SLIPPAGE_PER_FILL = 0.0002
FEATURE_NAMES = (
    "h1_close_ema20_rel", "h1_close_ema50_rel", "h1_rsi",
    "h1_atr_fraction", "h4_close_ema50_rel", "d1_close_ema50_rel",
    "d1_ema20_ema50_rel", "h1_return", "h4_return",
    "sl_fraction",
)
OUTCOME_NAMES = ("TARGET", "STOP", "BREAK_EVEN", "TIMEOUT")
FIT_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 100,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 50,
    "l2_regularization": 2.0,
    "early_stopping": False,
}


def _load_environment():
    spec = importlib.util.spec_from_file_location("clock_1h_72h_s1", ENV_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load environment module from {ENV_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_frame(asset: str, split: str) -> pd.DataFrame:
    if asset not in ASSET_PATHS:
        raise ValueError(f"Unsupported asset: {asset}")
    if split == "train":
        start, end = pd.Timestamp("2017-09-01"), TRAIN_END
    elif split == "val":
        start, end = VAL_WARMUP_START, VAL_END
    else:
        raise ValueError("Only TRAIN and VAL are permitted")
    path = ASSET_PATHS[asset]
    if not path.is_file():
        raise FileNotFoundError(f"Local featured parquet not found: {path}")
    dataset = ds.dataset(str(path), format="parquet")
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required.difference(dataset.schema.names)
    if missing:
        raise ValueError(f"{asset} parquet missing columns: {sorted(missing)}")
    table = dataset.to_table(
        columns=sorted(required),
        filter=(
            (ds.field("timestamp") >= start.to_pydatetime())
            & (ds.field("timestamp") < end.to_pydatetime())
        ),
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    elif frame.index.name != "timestamp":
        raise ValueError(f"{asset} parquet read omitted its timestamp index")
    frame = frame.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.empty:
        raise ValueError(f"Invalid or empty {split.upper()} timestamp index")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Input timestamps must be unique and increasing")
    if frame.index.max() >= end:
        raise ValueError(f"Input crossed exclusive {split.upper()} boundary {end}")
    timestamps = frame.index.as_unit("ns").asi8
    if (np.diff(timestamps) <= 0).any():
        raise ValueError("Input timestamps must be strictly increasing")
    return frame


def _decision_positions(frame: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(((frame.index + pd.Timedelta(minutes=5)).minute == 0))


def _uniqueness_weights(starts: np.ndarray, ends: np.ndarray, n_bars: int) -> np.ndarray:
    delta = np.zeros(n_bars + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, np.minimum(ends + 1, n_bars), -1)
    concurrency = np.cumsum(delta[:-1])
    inverse = np.divide(
        1.0, concurrency, out=np.zeros(n_bars, dtype=np.float64),
        where=concurrency > 0,
    )
    inverse_sum = np.concatenate(([0.0], np.cumsum(inverse)))
    widths = ends - starts + 1
    return ((inverse_sum[ends + 1] - inverse_sum[starts]) / widths).astype(np.float32)


def _simulate_barrier(entry_pos: int, o: np.ndarray, h: np.ndarray,
                      l: np.ndarray, c: np.ndarray, gap_prefix: np.ndarray,
                      sl_fraction: float) -> tuple[int, int, float, float] | None:
    entry = float(o[entry_pos])
    stop = entry * (1.0 - sl_fraction)
    target = entry * (1.0 + TP_R * sl_fraction)
    be_active = False
    active_stop = stop
    exit_pos = entry_pos + HORIZON_BARS
    exit_price = float(o[exit_pos])
    outcome = 3
    mae = 0.0
    baseline_gaps = gap_prefix[entry_pos - 1]

    for bar_pos in range(entry_pos, entry_pos + HORIZON_BARS):
        if gap_prefix[bar_pos] != baseline_gaps:
            return None
        mae = max(mae, (entry - float(l[bar_pos])) / entry)
        stop_hit = l[bar_pos] <= active_stop
        target_hit = h[bar_pos] >= target
        if stop_hit:
            exit_pos = bar_pos
            exit_price = min(float(active_stop), float(o[bar_pos]))
            outcome = 2 if be_active else 1
            break
        if target_hit:
            exit_pos = bar_pos
            exit_price = target
            outcome = 0
            break
        if not be_active and c[bar_pos] >= entry * (1.0 + BE_TRIGGER_R * sl_fraction):
            be_active = True
            active_stop = max(active_stop, entry * (1.0 + BE_STOP_RETURN))
    if gap_prefix[exit_pos] != baseline_gaps:
        return None
    return outcome, exit_pos, exit_price, float(max(0.0, mae))


def _build_train_rows(asset: str) -> dict[str, np.ndarray | dict]:
    frame = _read_frame(asset, "train")
    env = _load_environment()
    market_features = env._market_features(frame)
    positions = _decision_positions(frame)
    timestamps = frame.index.as_unit("ns").asi8
    o = frame.open.to_numpy(np.float64)
    h = frame.high.to_numpy(np.float64)
    l = frame.low.to_numpy(np.float64)
    c = frame.close.to_numpy(np.float64)
    misaligned = timestamps % BAR_NS != 0
    gap = (
        (np.diff(timestamps) != BAR_NS)
        | misaligned[:-1]
        | misaligned[1:]
    )
    gap_prefix = np.concatenate(([0], np.cumsum(gap, dtype=np.int32)))
    train_cutoff_pos = int(np.searchsorted(timestamps, TRAIN_END.value))
    records: list[tuple[int, int, int, int, float, float, int]] = []

    for pos in positions:
        decision_ts = pd.Timestamp(timestamps[pos])
        if decision_ts < TRAIN_START or pos + 1 >= train_cutoff_pos:
            continue
        entry_pos = int(pos + 1)
        if entry_pos + HORIZON_BARS >= train_cutoff_pos:
            continue
        atr_fraction = float(market_features[pos, 3])
        if not np.isfinite(atr_fraction) or atr_fraction <= 0:
            continue
        sl_fraction = float(np.clip(1.5 * atr_fraction, SL_MIN, SL_MAX))
        barrier_result = _simulate_barrier(entry_pos, o, h, l, c, gap_prefix, sl_fraction)
        if barrier_result is None:
            continue
        outcome, exit_pos, exit_price, mae = barrier_result

        entry = float(o[entry_pos])
        buy = entry * (1.0 + SLIPPAGE_PER_FILL) * (1.0 + FEE_RT / 2.0)
        sell = exit_price * (1.0 - SLIPPAGE_PER_FILL) * (1.0 - FEE_RT / 2.0)
        net_return = sell / buy - 1.0
        records.append((
            int(pos), entry_pos, int(exit_pos), outcome,
            float(net_return), float(max(0.0, mae)), int(round(sl_fraction * 100_000_000)),
        ))

    if not records:
        raise ValueError(f"No valid TRAIN barrier outcomes for {asset}")
    rows = np.asarray(records, dtype=np.float64)
    pos = rows[:, 0].astype(np.int64)
    starts = rows[:, 1].astype(np.int64)
    ends = rows[:, 2].astype(np.int64)
    return {
        "features": np.column_stack([
            market_features[pos],
            rows[:, 6].astype(np.float32) / 100_000_000.0,
        ]).astype(np.float32),
        "timestamps_ns": timestamps[pos].astype(np.int64),
        "entry_positions": starts,
        "exit_positions": ends,
        "outcome": rows[:, 3].astype(np.int64),
        "ev_net": rows[:, 4].astype(np.float32),
        "mae": rows[:, 5].astype(np.float32),
        "weights": _uniqueness_weights(starts, ends, len(frame)),
        "bar_timestamps_ns": timestamps,
        "frame_meta": {
            "first": frame.index.min().isoformat(),
            "last": frame.index.max().isoformat(),
            "rows": len(frame),
            "valid_events": len(records),
            "gap_count": int(gap.sum()),
            "misaligned_rows": int(misaligned.sum()),
            "cutoff_exclusive": TRAIN_END.isoformat(),
        },
    }


def _fit_bundle(x: np.ndarray, y: np.ndarray, ev: np.ndarray, mae: np.ndarray,
                weights: np.ndarray, fit_idx: np.ndarray,
                calibration_idx: np.ndarray) -> dict:
    if len(fit_idx) < 500 or len(calibration_idx) < 100:
        raise ValueError("Insufficient temporally separated rows for fit/calibration")
    y_fit = y[fit_idx]
    if len(np.unique(y_fit)) < 3:
        raise ValueError("Training fold lacks three barrier outcome classes")
    classifier = HistGradientBoostingClassifier(**FIT_PARAMS, random_state=1729)
    classifier.fit(x[fit_idx], y_fit, sample_weight=weights[fit_idx])
    ev_model = HistGradientBoostingRegressor(**FIT_PARAMS, random_state=1729)
    ev_model.fit(x[fit_idx], ev[fit_idx], sample_weight=weights[fit_idx])
    mae_model = HistGradientBoostingRegressor(**FIT_PARAMS, random_state=1729)
    mae_model.fit(x[fit_idx], mae[fit_idx], sample_weight=weights[fit_idx])

    calibration_proba = classifier.predict_proba(x[calibration_idx])
    class_to_col = {int(cls): col for col, cls in enumerate(classifier.classes_)}
    calibrators = {}
    for outcome_id, name in ((0, "tp"), (1, "sl")):
        target = (y[calibration_idx] == outcome_id).astype(np.int8)
        if len(np.unique(target)) != 2 or outcome_id not in class_to_col:
            raise ValueError(f"Calibration fold cannot calibrate p_{name}")
        calibrator = IsotonicRegression(out_of_bounds="clip")
        calibrator.fit(
            calibration_proba[:, class_to_col[outcome_id]], target,
            sample_weight=weights[calibration_idx],
        )
        calibrators[name] = calibrator
    return {
        "classifier": classifier,
        "ev_model": ev_model,
        "mae_model": mae_model,
        "calibrators": calibrators,
        "classes": classifier.classes_.astype(int),
    }


def _predict_bundle(bundle: dict, x: np.ndarray) -> np.ndarray:
    proba = bundle["classifier"].predict_proba(x)
    class_to_col = {int(cls): col for col, cls in enumerate(bundle["classes"])}
    p_tp = bundle["calibrators"]["tp"].predict(proba[:, class_to_col[0]])
    p_sl = bundle["calibrators"]["sl"].predict(proba[:, class_to_col[1]])
    mass = p_tp + p_sl
    over = mass > 1.0
    p_tp[over] /= mass[over]
    p_sl[over] /= mass[over]
    ev = np.clip(bundle["ev_model"].predict(x), -1.0, 1.0)
    mae = np.clip(bundle["mae_model"].predict(x), 0.0, 1.0)
    return np.column_stack([p_tp, p_sl, ev, mae]).astype(np.float32)


def _fit_calibrated_fold(data: dict, cutoff_ns: int) -> tuple[dict, np.ndarray]:
    ts = data["timestamps_ns"]
    ends = data["bar_timestamps_ns"][data["exit_positions"]]
    eligible = np.flatnonzero((ts < cutoff_ns) & (ends < cutoff_ns))
    if len(eligible) < 1000:
        raise ValueError(f"Insufficient pre-cutoff TRAIN events: {len(eligible)}")
    ordered = eligible[np.argsort(ts[eligible])]
    split = int(len(ordered) * 0.8)
    calibration_start = int(ts[ordered[split]])
    purge_ns = HORIZON_BARS * BAR_NS
    fit_idx = ordered[(ts[ordered] < calibration_start - purge_ns)]
    calibration_idx = ordered[split:]
    bundle = _fit_bundle(
        data["features"], data["outcome"], data["ev_net"], data["mae"],
        data["weights"], fit_idx, calibration_idx,
    )
    return bundle, eligible


def _write_scores(path: Path, timestamps_ns: np.ndarray, scores: np.ndarray,
                  manifest: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite score artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        timestamps_ns=np.asarray(timestamps_ns, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float32),
        feature_names=np.asarray(FEATURE_NAMES, dtype="U"),
        score_names=np.asarray(
            ["p_tp_72h", "p_sl_72h", "ev_net_pred_72h", "mae_pred_72h"],
            dtype="U",
        ),
        manifest_json=np.asarray(json.dumps(manifest, sort_keys=True)),
    )


def _write_model_card(path: Path, report: dict) -> None:
    lines = [
        f"# System One 72h — {report['asset']}",
        "",
        f"- **Model:** `{report['model_path']}`",
        f"- **Model SHA-256:** `{report['model_sha256']}`",
        f"- **Source parquet SHA-256:** `{report['source_parquet_sha256']}`",
        f"- **TRAIN outcomes:** {report['training_events']:,}",
        f"- **OOF coverage:** {report['oof']['oof_first_timestamp']} to "
        f"{report['oof']['oof_last_timestamp']}; "
        f"{report['oof']['unscored_early_train_rows']:,} early TRAIN events "
        "have no past-only model and are intentionally unscored.",
        f"- **VAL inference:** {report['val']['rows']:,} decisions from "
        f"{report['val']['first']} to {report['val']['last']}; no VAL labels "
        "were used for fitting or calibration.",
        f"- **OOF scores SHA-256:** `{report['train_oof_scores_sha256']}`",
        f"- **VAL scores SHA-256:** `{report['val_scores_sha256']}`",
        "",
        "## Barrier outcomes",
        "",
        "| TARGET | STOP | BREAK_EVEN | TIMEOUT |",
        "|---:|---:|---:|---:|",
        "| " + " | ".join(
            str(report["outcome_counts"][name])
            for name in OUTCOME_NAMES
        ) + " |",
        "",
        "## Forward-only TRAIN folds",
        "",
        "| Fold | OOF rows | M0 AUC (SL only) | M2 AUC (all causal features) | ΔAUC | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for fold in report["oof"]["folds"]:
        if fold.get("skipped"):
            lines.append(
                f"| {fold['start']} – {fold['end']} | {fold['oof_rows']} | — | — | — | "
                f"Skipped: {fold['skipped']} |"
            )
        else:
            values = [
                fold.get("auc_tp_sl_only_m0"),
                fold.get("auc_tp_full_features_m2"),
                fold.get("delta_auc_m2_minus_m0"),
            ]
            rendered = [
                f"{value:.4f}" if value is not None else "—"
                for value in values
            ]
            lines.append(
                f"| {fold['start']} – {fold['end']} | {fold['oof_rows']} | "
                f"{rendered[0]} | {rendered[1]} | {rendered[2]} | "
                "labels matured before fold |"
            )
    lines += [
        "",
        "## Contract and limitations",
        "",
        "- 1h decision, closed-bar features, 5m barrier path, maximum 864 bars "
        "(72h), `SL=clip(1.5×ATR_1h, 1.7%, 2.5%)`, `TP=2×SL`, BE at +1R with "
        "stop at +0.6%; same-bar stop/target resolves conservatively to stop.",
        "- Features contain no `tp_r` or future label. OOF folds are forward-only, "
        "purged/embargoed 72h, and uniqueness-weighted. Unscored early rows are "
        "not imputed.",
        "- 0.5% round-trip fees and 2 bps per fill are used for net-return labels. "
        "TEST was not read.",
        "- These metrics establish prediction behavior, not positive trading EV "
        "or paper promotion. Use the independent PPO evaluation gates.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _causal_oof(asset: str, data: dict, output: Path,
                source_sha256: str) -> dict:
    ts = data["timestamps_ns"]
    x, y = data["features"], data["outcome"]
    oof_scores = np.full((len(ts), 4), np.nan, dtype=np.float32)
    fold_reports = []
    first = pd.Timestamp("2018-07-01")
    last = TRAIN_END
    boundaries = pd.date_range(first, last, freq="6MS")
    if not len(boundaries) or boundaries[0] != first:
        boundaries = boundaries.insert(0, first)
    boundaries = list(boundaries) + [last]
    bar_ts = data["bar_timestamps_ns"]
    exit_ts = bar_ts[data["exit_positions"]]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        mask = (ts >= start.value) & (ts < end.value)
        valid_idx = np.flatnonzero(mask)
        if not len(valid_idx):
            continue
        try:
            bundle, eligible = _fit_calibrated_fold(data, start.value)
        except ValueError as exc:
            if str(exc).startswith("Insufficient pre-cutoff TRAIN events"):
                fold_reports.append({
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "oof_rows": int(len(valid_idx)),
                    "skipped": str(exc),
                })
                continue
            raise
        scores = _predict_bundle(bundle, x[valid_idx])
        oof_scores[valid_idx] = scores
        # Compare the full feature model with an SL-only TRAIN baseline on this
        # forward fold; neither fit nor calibration sees the fold labels.
        eligible_sorted = eligible[np.argsort(ts[eligible])]
        split = int(len(eligible_sorted) * 0.8)
        cal_start = int(ts[eligible_sorted[split]])
        fit_idx = eligible_sorted[
            ts[eligible_sorted] < cal_start - HORIZON_BARS * BAR_NS
        ]
        if len(np.unique(y[fit_idx])) > 1 and len(np.unique(y[valid_idx])) > 1:
            baseline = LogisticRegression(max_iter=1000, random_state=1729)
            baseline.fit(
                x[fit_idx][:, [-1]], (y[fit_idx] == 0).astype(int),
                sample_weight=data["weights"][fit_idx],
            )
            baseline_auc = float(roc_auc_score(
                (y[valid_idx] == 0).astype(int),
                baseline.predict_proba(x[valid_idx][:, [-1]])[:, 1],
            ))
            m2_auc = float(roc_auc_score(
                (y[valid_idx] == 0).astype(int), scores[:, 0]
            ))
        else:
            baseline_auc = None
            m2_auc = None
        fold_reports.append({
            "start": start.isoformat(),
            "end": end.isoformat(),
            "train_rows": int(len(eligible)),
            "oof_rows": int(len(valid_idx)),
            "train_labels_end_before_cutoff": bool(np.all(exit_ts[eligible] < start.value)),
            "auc_tp_sl_only_m0": baseline_auc,
            "auc_tp_full_features_m2": m2_auc,
            "delta_auc_m2_minus_m0": (
                m2_auc - baseline_auc
                if m2_auc is not None and baseline_auc is not None else None
            ),
        })
    valid = np.isfinite(oof_scores).all(axis=1)
    if not valid.any():
        raise ValueError(f"No causal OOF rows generated for {asset}")
    manifest = {
        "schema": "ADAN0_SYSTEM_ONE_72H_SCORES_v1",
        "asset": asset,
        "source_parquet_sha256": source_sha256,
        "split": "train_oof",
        "train_start": TRAIN_START.isoformat(),
        "train_end_exclusive": TRAIN_END.isoformat(),
        "oof_first_timestamp": pd.Timestamp(ts[valid].min()).isoformat(),
        "oof_last_timestamp": pd.Timestamp(ts[valid].max()).isoformat(),
        "unscored_early_train_rows": int((~valid).sum()),
        "outcome_names": OUTCOME_NAMES,
        "feature_names": FEATURE_NAMES,
        "fees_rt": FEE_RT,
        "slippage_per_fill": SLIPPAGE_PER_FILL,
        "horizon_bars_5m": HORIZON_BARS,
        "purge_embargo_hours": 72,
        "oof_is_forward_only": True,
        "test_touched": False,
        "folds": fold_reports,
    }
    _write_scores(output, ts[valid], oof_scores[valid], manifest)
    return manifest


def _val_features(asset: str) -> tuple[np.ndarray, np.ndarray, dict]:
    frame = _read_frame(asset, "val")
    env = _load_environment()
    features = env._market_features(frame)
    positions = _decision_positions(frame)
    years = frame.index.year.to_numpy()
    positions = positions[
        (years[positions] >= 2022) & (years[positions] <= 2023)
    ]
    if not len(positions):
        raise ValueError(f"No 2022-2023 VAL decision rows for {asset}")
    market = features[positions]
    sl = np.clip(1.5 * market[:, 3], SL_MIN, SL_MAX)
    x = np.column_stack([market, sl]).astype(np.float32)
    return frame.index.as_unit("ns").asi8[positions], x, {
        "rows": int(len(positions)),
        "first": frame.index[positions[0]].isoformat(),
        "last": frame.index[positions[-1]].isoformat(),
        "exclusive_cutoff": VAL_END.isoformat(),
    }


def train_asset(asset: str, root_output: Path) -> dict:
    output_dir = root_output / asset.removesuffix("USDT").lower()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite model directory: {output_dir}")
    output_dir.mkdir(parents=True)
    data = _build_train_rows(asset)
    source_sha256 = _sha256_file(ASSET_PATHS[asset])
    scores_dir = ROOT / "data/s1_72h_scores" / asset.removesuffix("USDT").lower()
    if scores_dir.exists():
        raise FileExistsError(f"Refusing to overwrite score directory: {scores_dir}")
    scores_dir.mkdir(parents=True)

    oof_manifest = _causal_oof(
        asset, data, scores_dir / "train_oof.npz", source_sha256
    )
    final_bundle, eligible = _fit_calibrated_fold(data, TRAIN_END.value)
    model_path = output_dir / "system_one_72h.joblib"
    joblib.dump(final_bundle, model_path, compress=3)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()

    val_ts, val_x, val_meta = _val_features(asset)
    val_scores = _predict_bundle(final_bundle, val_x)
    val_manifest = {
        "schema": "ADAN0_SYSTEM_ONE_72H_SCORES_v1",
        "asset": asset,
        "source_parquet_sha256": source_sha256,
        "split": "val",
        "train_cutoff_exclusive": TRAIN_END.isoformat(),
        "val": val_meta,
        "feature_names": FEATURE_NAMES,
        "model_sha256": model_sha,
        "fees_rt": FEE_RT,
        "slippage_per_fill": SLIPPAGE_PER_FILL,
        "horizon_bars_5m": HORIZON_BARS,
        "test_touched": False,
    }
    _write_scores(scores_dir / "val.npz", val_ts, val_scores, val_manifest)
    train_oof_scores_sha256 = _sha256_file(scores_dir / "train_oof.npz")
    val_scores_sha256 = _sha256_file(scores_dir / "val.npz")

    report = {
        "schema": "ADAN0_SYSTEM_ONE_72H_TRAINING_v1",
        "asset": asset,
        "source_parquet_sha256": source_sha256,
        "data": data["frame_meta"],
        "training_events": int(len(eligible)),
        "outcome_counts": {
            name: int(np.sum(data["outcome"][eligible] == class_id))
            for class_id, name in enumerate(OUTCOME_NAMES)
        },
        "unique_weight_range": [
            float(np.min(data["weights"][eligible])),
            float(np.max(data["weights"][eligible])),
        ],
        "oof": oof_manifest,
        "val": val_meta,
        "model_path": str(model_path.relative_to(ROOT)),
        "model_sha256": model_sha,
        "train_oof_scores_sha256": train_oof_scores_sha256,
        "val_scores_sha256": val_scores_sha256,
        "feature_names": FEATURE_NAMES,
        "test_touched": False,
        "model_note": (
            "The classifier/regressors are trained on the earlier 80% temporal "
            "block; the later 20% of TRAIN calibrates p_tp/p_sl. Final model "
            "uses only labels matured before the TRAIN cutoff."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_model_card(output_dir / "FICHE_S1.md", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=("BTCUSDT", "DOGEUSDT", "both"), default="BTCUSDT")
    parser.add_argument("--out", type=Path, default=ROOT / "models/system_one_72h_final")
    args = parser.parse_args()
    os.environ["ADAN_CLOCK_1H_72H"] = "1"
    if args.asset == "both":
        assets = ("BTCUSDT", "DOGEUSDT")
    else:
        assets = (args.asset,)
    args.out.mkdir(parents=True, exist_ok=True)
    reports = [train_asset(asset, args.out) for asset in assets]
    summary = {"schema": "ADAN0_SYSTEM_ONE_72H_RUN_v1", "assets": reports}
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
