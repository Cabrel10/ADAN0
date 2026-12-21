#!/usr/bin/env python
"""TRAIN-only G2/G3 swing probe and purged entry-feature separability check."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

if __package__:
    from scripts.validation import swing_macro_probe as probe
else:
    import swing_macro_probe as probe


ROOT = Path(__file__).resolve().parents[2]
PRICE_PATH = probe.PRICE_PATH
REPORT_DIR = ROOT / "reports/adan_event_research"
TRAIN_START = pd.Timestamp("2018-01-01")
TRAIN_END = pd.Timestamp("2022-01-01")
WARMUP_START = pd.Timestamp("2017-09-01")
YEARS = (2018, 2019, 2020, 2021)
GEOMETRIES = (probe.GEOMETRIES[1], probe.GEOMETRIES[2])
FEATURE_COLUMNS = (
    "ema200_4h_distance",
    "ema50_1d_distance",
    "rsi_14",
    "macdh_12_26_9",
    "adx_14",
    "range_pos_5m_4h",
    "atr_ratio_50",
)
EMBARGO = pd.Timedelta(days=10)


def load_train_data(path: Path = PRICE_PATH) -> pd.DataFrame:
    """Scan only warm-up and TRAIN rows; never load bars dated 2022 or later."""
    dataset = ds.dataset(str(path), format="parquet")
    required = {
        "timestamp", "open", "high", "low", "close",
        "rsi_14", "macdh_12_26_9", "adx_14", "atr_pct",
    }
    missing = required.difference(dataset.schema.names)
    if missing:
        raise ValueError(f"TRAIN parquet is missing required columns: {sorted(missing)}")
    table = dataset.to_table(
        columns=sorted(required),
        filter=(
            (ds.field("timestamp") >= WARMUP_START.to_pydatetime())
            & (ds.field("timestamp") < TRAIN_END.to_pydatetime())
        ),
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("TRAIN timestamps did not decode as a DatetimeIndex")
    frame = frame.sort_index()
    if frame.empty or frame.index.max() >= TRAIN_END:
        raise ValueError("TRAIN scan crossed the exclusive 2022-01-01 cutoff")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("TRAIN 5m timestamps must be unique and increasing")
    return frame


def build_entry_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate feature values available at each 5m close, without future bars."""
    index = frame.index
    decision_times = index + probe.BAR

    four_hour = probe.completed_bars(frame, "4h", 48)
    daily = probe.completed_bars(frame, "1D", 288)
    ema200_4h = four_hour["close"].ewm(
        span=200, adjust=False, min_periods=200
    ).mean()
    ema50_1d = daily["close"].ewm(
        span=50, adjust=False, min_periods=50
    ).mean()

    close4h = probe.map_available(
        four_hour.set_index("available_at")["close"], decision_times
    )
    ema200_at = pd.Series(
        ema200_4h.to_numpy(), index=four_hour["available_at"]
    )
    ema200_values = probe.map_available(ema200_at, decision_times)
    close1d = probe.map_available(
        daily.set_index("available_at")["close"], decision_times
    )
    ema50_at = pd.Series(ema50_1d.to_numpy(), index=daily["available_at"])
    ema50_values = probe.map_available(ema50_at, decision_times)

    range_low = frame["low"].rolling(48, min_periods=48).min()
    range_high = frame["high"].rolling(48, min_periods=48).max()
    range_span = (range_high - range_low).replace(0.0, np.nan)
    atr_mean = frame["atr_pct"].rolling(50, min_periods=50).mean()

    return pd.DataFrame({
        "ema200_4h_distance": close4h / ema200_values - 1.0,
        "ema50_1d_distance": close1d / ema50_values - 1.0,
        "rsi_14": frame["rsi_14"].to_numpy(dtype=np.float64),
        "macdh_12_26_9": frame["macdh_12_26_9"].to_numpy(dtype=np.float64),
        "adx_14": frame["adx_14"].to_numpy(dtype=np.float64),
        "range_pos_5m_4h": (
            (frame["close"] - range_low) / range_span
        ).to_numpy(dtype=np.float64),
        "atr_ratio_50": (
            frame["atr_pct"] / atr_mean.replace(0.0, np.nan)
        ).to_numpy(dtype=np.float64),
    }, index=index)


def _year_bounds(index: pd.DatetimeIndex, year: int) -> tuple[int, int, float]:
    index_ns = index.as_unit("ns").asi8
    start = int(np.searchsorted(index_ns, pd.Timestamp(f"{year}-01-01").value))
    end = int(np.searchsorted(index_ns, pd.Timestamp(f"{year + 1}-01-01").value))
    seconds = (
        pd.Timestamp(f"{year + 1}-01-01") - pd.Timestamp(f"{year}-01-01")
    ).total_seconds()
    return start, end, seconds


def _classifier_rows(
    trades: pd.DataFrame, entry_features: pd.DataFrame, index: pd.DatetimeIndex
) -> tuple[pd.DataFrame, dict]:
    """Keep only resolved TP-before-SL vs SL-before-TP outcomes."""
    if trades.empty:
        return pd.DataFrame(columns=[
            *FEATURE_COLUMNS, "label", "signal_time", "exit_time",
        ]), {"target": 0, "stop": 0, "timeout_excluded": 0, "invalid_feature_excluded": 0}

    selected = trades[trades["reason"].isin(["TARGET", "STOP"])].copy()
    timeout_excluded = int((trades["reason"] == "TIMEOUT").sum())
    signal_positions = selected["signal_pos"].to_numpy(dtype=np.int64)
    features = entry_features.iloc[signal_positions].reset_index(drop=True)
    valid = np.isfinite(features.to_numpy(dtype=np.float64)).all(axis=1)
    rows = features.loc[valid].copy()
    rows["label"] = (selected.loc[valid, "reason"].to_numpy() == "TARGET").astype(np.int8)
    rows["signal_time"] = [
        index[pos] + probe.BAR for pos in signal_positions[valid]
    ]
    rows["exit_time"] = selected.loc[valid, "exit_time"].to_numpy()
    counts = {
        "target": int(rows["label"].sum()),
        "stop": int((rows["label"] == 0).sum()),
        "timeout_excluded": timeout_excluded,
        "invalid_feature_excluded": int((~valid).sum()),
    }
    return rows, counts


def _walk_forward_folds(rows: pd.DataFrame) -> list[dict]:
    """Yearly forward validation; purge training labels through the embargo."""
    if not rows.empty:
        rows = rows.copy()
        rows["label"] = rows["label"].astype(np.int8)
    folds = []
    for year in YEARS:
        test_start = pd.Timestamp(f"{year}-01-01")
        test_end = pd.Timestamp(f"{year + 1}-01-01")
        cutoff = test_start - EMBARGO
        test_mask = rows["signal_time"].ge(test_start) & rows["signal_time"].lt(test_end)
        train_mask = rows["signal_time"].lt(cutoff) & rows["exit_time"].le(cutoff)
        train = rows.loc[train_mask]
        test = rows.loc[test_mask]
        if test.empty:
            folds.append({
                "test_year": year, "status": "no resolved TP/SL test trades",
                "train_n": int(len(train)), "test_n": 0,
                "embargo_days": int(EMBARGO.days),
            })
            continue
        if train.empty or train["label"].nunique() < 2:
            folds.append({
                "test_year": year,
                "status": "insufficient prior training classes",
                "train_n": int(len(train)), "test_n": int(len(test)),
                "test_positive": int(test["label"].sum()),
                "test_negative": int((test["label"] == 0).sum()),
                "m0_auc": 0.5 if test["label"].nunique() == 2 else None,
                "m2_auc": None, "delta_auc": None,
                "embargo_days": int(EMBARGO.days),
            })
            continue
        if test["label"].nunique() < 2:
            folds.append({
                "test_year": year, "status": "single-class test fold; AUC undefined",
                "train_n": int(len(train)), "test_n": int(len(test)),
                "test_positive": int(test["label"].sum()),
                "test_negative": int((test["label"] == 0).sum()),
                "m0_auc": None, "m2_auc": None, "delta_auc": None,
                "embargo_days": int(EMBARGO.days),
            })
            continue

        model = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_leaf_nodes=7,
            min_samples_leaf=10, l2_regularization=1.0,
            early_stopping=False, random_state=1729,
        )
        with threadpool_limits(limits=1):
            model.fit(train.loc[:, FEATURE_COLUMNS], train["label"])
            probabilities = model.predict_proba(
                test.loc[:, FEATURE_COLUMNS]
            )[:, 1]
        m2_auc = float(roc_auc_score(test["label"], probabilities))
        folds.append({
            "test_year": year, "status": "evaluated",
            "train_n": int(len(train)), "train_positive": int(train["label"].sum()),
            "train_negative": int((train["label"] == 0).sum()),
            "test_n": int(len(test)), "test_positive": int(test["label"].sum()),
            "test_negative": int((test["label"] == 0).sum()),
            "m0_auc": 0.5, "m2_auc": m2_auc, "delta_auc": m2_auc - 0.5,
            "embargo_days": int(EMBARGO.days),
            "latest_train_exit": train["exit_time"].max().isoformat(),
            "earliest_test_signal": test["signal_time"].min().isoformat(),
        })
    return folds


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def run(output_dir: Path = REPORT_DIR) -> dict:
    frame = load_train_data()
    index = frame.index
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    regimes, trigger_map, h1_available, h1_closes, h1_event_map = (
        probe.macro_and_triggers(frame)
    )
    entry_features = build_entry_features(frame)
    index_ns = index.as_unit("ns").asi8
    results: dict[str, dict] = {}
    classifier_rows = pd.DataFrame(columns=[
        *FEATURE_COLUMNS, "label", "signal_time", "exit_time",
    ])
    classifier_counts: dict = {}

    for year in YEARS:
        year_start, year_end, year_seconds = _year_bounds(index, year)
        year_positions = np.arange(year_start, year_end, dtype=np.int64)
        year_results = {}
        for regime_name, allowed in regimes.items():
            regime_results = {}
            for geometry in GEOMETRIES:
                geometry_results = {}
                for trigger_name, all_signals in trigger_map.items():
                    base = all_signals[
                        (all_signals >= year_start) & (all_signals < year_end)
                    ]
                    signals = base[allowed[base]]
                    execution = probe.simulate_trades(
                        index, open_, high, low, signals, year_end, geometry,
                        h1_available, h1_closes, h1_event_map,
                    )
                    summary = probe.summarize_trades(execution, year_seconds)
                    summary["signals_after_regime"] = int(signals.size)
                    summary["regime_allowed_bars"] = int(
                        allowed[year_positions].sum()
                    )
                    geometry_results[trigger_name] = summary
                    if (regime_name == "R_NONE"
                            and geometry.name == "G2_TP6_SL3_10D"
                            and trigger_name == "PERIODIC_4H"):
                        rows, counts = _classifier_rows(
                            execution["trades"], entry_features, index
                        )
                        if not rows.empty:
                            classifier_rows = pd.concat(
                                [classifier_rows, rows], ignore_index=True
                            )
                        for key, value in counts.items():
                            classifier_counts[key] = (
                                classifier_counts.get(key, 0) + value
                            )
                regime_results[geometry.name] = geometry_results
            year_results[regime_name] = regime_results
        results[str(year)] = year_results

    folds = _walk_forward_folds(classifier_rows)
    gap_count = int(np.sum(np.diff(index_ns) != probe.BAR_NS))
    payload = {
        "title": "BTCUSDT TRAIN — G2/G3 macro swing and entry-feature check",
        "status": "Exploratory TRAIN diagnostic; no rows dated 2022 or later loaded",
        "data": {
            "source": str(PRICE_PATH.relative_to(ROOT)),
            "warmup_start": WARMUP_START.isoformat(),
            "train_start": TRAIN_START.isoformat(),
            "train_end_exclusive": TRAIN_END.isoformat(),
            "first_loaded_timestamp": index.min().isoformat(),
            "last_loaded_timestamp": index.max().isoformat(),
            "loaded_rows": int(len(frame)),
            "gap_edges": gap_count,
            "filter": "timestamp >= 2017-09-01 and timestamp < 2022-01-01",
            "year_end_policy": "censor unresolved trades at each calendar year boundary",
        },
        "execution_contract": {
            "reused_from": "scripts/validation/swing_macro_probe.py",
            "signal_time": "close[t]",
            "entry": "open[t+1]",
            "one_position": True,
            "same_bar_stop_and_target": "STOP first",
            "fees_round_trip": {"0.5pct": 0.005, "0.2pct": 0.002},
            "slippage_per_fill": probe.SLIPPAGE_PER_SIDE,
            "geometries": {
                geometry.name: {
                    "horizon_bars": geometry.horizon,
                    "stop_pct": geometry.stop_pct,
                    "target_pct": geometry.target_pct,
                    "trail_pct": geometry.trail_pct,
                } for geometry in GEOMETRIES
            },
        },
        "results": results,
        "classifier": {
            "universe": "R_NONE × G2_TP6_SL3_10D × PERIODIC_4H",
            "label": "TARGET before STOP vs STOP before TARGET; TIMEOUT excluded",
            "features": list(FEATURE_COLUMNS),
            "feature_contract": {
                "ema200_4h_distance": "completed 4h close / EMA200_4h - 1",
                "ema50_1d_distance": "completed 1d close / EMA50_1d - 1",
                "range_pos_5m_4h": "close within trailing 48 complete 5m bars' low-high range",
                "atr_ratio_50": "atr_pct / trailing 50-bar mean atr_pct",
                "indicator_columns": (
                    "rsi_14, macdh_12_26_9 and adx_14 from the signal candle"
                ),
                "m0": "constant geometry-only baseline, AUC=0.5 where test fold has both classes",
                "m2": "single-thread HistGradientBoosting with the listed market features",
            },
            "embargo_days": EMBARGO.days,
            "outcome_counts": classifier_counts,
            "binary_resolved_trades": int(len(classifier_rows)),
            "folds": folds,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "swing_macro_train_2018_2021.json"
    md_path = output_dir / "swing_macro_train_2018_2021.md"
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8"
    )
    headers = [
        "Année", "Régime", "Géométrie", "Déclencheur", "Trades",
        "Exposition %", "Win %", "Gain moy. %", "Perte moy. %",
        "EV 0,5 % RT", "EV 0,2 % RT", "Index 0,5 %", "DD 0,5 %",
        "DD 0,2 %", "Censurés gap", "Censurés année",
    ]
    lines = [
        "# Swing macro TRAIN 2018–2021 — BTCUSDT",
        "",
        "> Diagnostic exploratoire TRAIN uniquement; aucun timestamp à partir du "
        "2022-01-01 n'a été chargé.",
        "",
        "G2/G3, 4 régimes, 2 déclencheurs, simulation chronologique à une position. "
        "Les indicateurs supérieurs sont disponibles uniquement après clôture; "
        "les gaps et fins d'année censurent les chemins non résolus.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for year, year_results in results.items():
        for regime_name, regime_results in year_results.items():
            for geometry_name, geometry_results in regime_results.items():
                for trigger_name, stats in geometry_results.items():
                    def fmt(key):
                        value = stats.get(key)
                        return "—" if value is None else f"{value:.2f}"
                    lines.append("| " + " | ".join([
                        year, regime_name, geometry_name, trigger_name,
                        str(stats["trades_executed"]),
                        fmt("exposure_pct"), fmt("win_rate_0_5pct_pct"),
                        fmt("mean_win_0_5pct_pct"), fmt("mean_loss_0_5pct_pct"),
                        fmt("EV_net_0_5pct_rt_pct"), fmt("EV_net_0_2pct_rt_pct"),
                        fmt("return_index_100_0_5pct"),
                        fmt("max_drawdown_0_5pct_pct"),
                        fmt("max_drawdown_0_2pct_pct"),
                        str(stats["censored_gap"]), str(stats["censored_year_end"]),
                    ]) + " |")
    lines.extend(["", "## Séparabilité des résultats G2 PERIODIC", "",
                  "M0 est constant (géométrie seule); son AUC est 0,5 si le fold "
                  "contient les deux classes. M2 ajoute les 7 features causales. "
                  "Les timeouts sont décrits mais exclus du label primaire.", "",
                  "| Test | État | Train n | Train + | Test n | Test + | Test - | M0 AUC | M2 AUC | ΔAUC |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for fold in folds:
        def fold_fmt(key):
            value = fold.get(key)
            return "—" if value is None else f"{value:.3f}" if "auc" in key else str(value)
        lines.append("| " + " | ".join([
            str(fold["test_year"]), fold["status"], str(fold["train_n"]),
            str(fold.get("train_positive", "—")), str(fold["test_n"]),
            str(fold.get("test_positive", "—")), str(fold.get("test_negative", "—")),
            fold_fmt("m0_auc"), fold_fmt("m2_auc"), fold_fmt("delta_auc"),
        ]) + " |")
    lines.extend([
        "",
        f"Label counts after execution: {json.dumps(classifier_counts, ensure_ascii=False)}.",
        "AUCs are chronological walk-forward estimates on TRAIN, not independent validation.",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    payload = run()
    print(json.dumps({
        "years": list(payload["results"]),
        "regimes": list(payload["results"]["2018"]),
        "geometries": list(payload["execution_contract"]["geometries"]),
        "rows_loaded": payload["data"]["loaded_rows"],
        "last_loaded_timestamp": payload["data"]["last_loaded_timestamp"],
        "classifier_folds": payload["classifier"]["folds"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
