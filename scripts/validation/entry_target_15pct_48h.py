#!/usr/bin/env python
"""Gap-aware measurement of a +1.5% close target within 48 hours.

Signals are observed at close[t], entered at open[t+1], and evaluated over
the next 576 five-minute bars. This is a read-only VAL diagnostic: it does not
train models, touch TEST, or change portfolio sizing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PRICE_PATH = ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet"
SCORE_PATH = ROOT / "data/s1_scores/s1_val_s2718.npz"
PLAN_PATH = ROOT / "data/plan_dataset/val_v3_mae_trade_h576_tp15_20/plans.parquet"
REPORT_DIR = ROOT / "reports/adan_event_research"
START, STOP = pd.Timestamp("2022-01-01"), pd.Timestamp("2024-01-01")
HORIZON = 576
BAR_NS = 5 * 60 * 1_000_000_000
TARGET_PCT = 0.015
RT_FEES = (0.005, 0.002)
SLIPPAGE_PER_SIDE = 0.0002
S1_TRAIN_PTP_Q4 = 0.631989
RANDOM_REPS = 200
RANDOM_SEED = 1729
MIN_SPACING = 48
CHUNK_SIZE = 4096


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _fee_adjusted_return(entry: np.ndarray, exit_price: np.ndarray,
                         round_trip_fee: float, slippage: float) -> np.ndarray:
    fee_side = round_trip_fee / 2.0
    buy_fill = entry * (1.0 + slippage)
    sell_fill = exit_price * (1.0 - slippage)
    return sell_fill * (1.0 - fee_side) / (buy_fill * (1.0 + fee_side)) - 1.0


def label_candidates(index: pd.DatetimeIndex, open_: np.ndarray,
                     high: np.ndarray, low: np.ndarray, close: np.ndarray,
                     positions: np.ndarray, horizon: int = HORIZON,
                     round_trip_fees: tuple[float, ...] = RT_FEES,
                     slippage: float = SLIPPAGE_PER_SIDE) -> pd.DataFrame:
    """Label candidate bars while retaining gap/tail censorship explicitly."""
    positions = np.asarray(positions, dtype=np.int64)
    n = len(index)
    ts_ns = index.as_unit("ns").asi8
    gap_edges = np.diff(ts_ns) != BAR_NS
    gap_prefix = np.r_[0, np.cumsum(gap_edges, dtype=np.int64)]

    has_horizon = positions + horizon < n
    has_entry = positions + 1 < n
    gap_count = np.zeros(positions.size, dtype=np.int64)
    has_horizon_idx = np.flatnonzero(has_horizon)
    gap_count[has_horizon_idx] = (
        gap_prefix[positions[has_horizon_idx] + horizon]
        - gap_prefix[positions[has_horizon_idx]]
    )
    path_ok = has_horizon & has_entry & (gap_count == 0)

    n_rows = positions.size
    entry = np.full(n_rows, np.nan)
    target = np.full(n_rows, np.nan)
    close_step = np.zeros(n_rows, dtype=np.int32)
    high_step = np.zeros(n_rows, dtype=np.int32)
    max_close = np.full(n_rows, np.nan)
    max_high = np.full(n_rows, np.nan)
    max_close_price = np.full(n_rows, np.nan)
    max_high_price = np.full(n_rows, np.nan)
    endpoint = np.full(n_rows, np.nan)
    mae_before = np.full(n_rows, np.nan)
    exit_pos = np.full(n_rows, -1, dtype=np.int64)
    exit_price = np.full(n_rows, np.nan)
    exit_available = np.zeros(n_rows, dtype=bool)

    valid_rows = np.flatnonzero(path_ok)
    for start in range(0, valid_rows.size, CHUNK_SIZE):
        rows = valid_rows[start:start + CHUNK_SIZE]
        pos = positions[rows]
        entry_values = open_[pos + 1]
        target_values = entry_values * (1.0 + TARGET_PCT)
        offsets = np.arange(1, horizon + 1, dtype=np.int64)
        hi = high[pos[:, None] + offsets]
        lo = low[pos[:, None] + offsets]
        cl = close[pos[:, None] + offsets]

        close_hits = cl >= target_values[:, None]
        high_hits = hi >= target_values[:, None]
        local_close_step = np.where(
            close_hits.any(axis=1), close_hits.argmax(axis=1) + 1, 0
        )
        local_high_step = np.where(
            high_hits.any(axis=1), high_hits.argmax(axis=1) + 1, 0
        )
        close_step[rows] = local_close_step
        high_step[rows] = local_high_step
        entry[rows] = entry_values
        target[rows] = target_values
        max_close[rows] = cl.max(axis=1) / entry_values - 1.0
        max_high[rows] = hi.max(axis=1) / entry_values - 1.0
        max_close_price[rows] = cl.max(axis=1)
        max_high_price[rows] = hi.max(axis=1)
        endpoint[rows] = cl[:, -1] / entry_values - 1.0

        until_step = np.where(local_close_step > 0, local_close_step, horizon)
        cumulative_low = np.minimum.accumulate(lo, axis=1)
        low_at_end = cumulative_low[
            np.arange(rows.size), np.maximum(until_step - 1, 0)
        ]
        mae_before[rows] = low_at_end / entry_values - 1.0

        local_exit_pos = np.where(
            local_close_step > 0, pos + local_close_step + 1, pos + horizon + 1
        )
        exit_pos[rows] = local_exit_pos
        available = local_exit_pos < n
        valid_exit_rows = rows[available]
        valid_exit_pos = local_exit_pos[available]
        if valid_exit_rows.size:
            is_consecutive = (
                ts_ns[valid_exit_pos] - ts_ns[valid_exit_pos - 1] == BAR_NS
            )
            valid_exit_rows = valid_exit_rows[is_consecutive]
            valid_exit_pos = valid_exit_pos[is_consecutive]
            exit_available[valid_exit_rows] = True
            exit_price[valid_exit_rows] = open_[valid_exit_pos]

    exit_net_05 = np.full(n_rows, np.nan)
    exit_net_02 = np.full(n_rows, np.nan)
    can_exit = exit_available & np.isfinite(entry)
    if len(round_trip_fees) != 2:
        raise ValueError("round_trip_fees must contain the 0.5% and 0.2% rates")
    for fee, output in zip(round_trip_fees, (exit_net_05, exit_net_02)):
        output[can_exit] = _fee_adjusted_return(
            entry[can_exit], exit_price[can_exit], fee, slippage
        )

    entry_ts = np.full(n_rows, None, dtype=object)
    first_close_ts = np.full(n_rows, None, dtype=object)
    first_high_ts = np.full(n_rows, None, dtype=object)
    exit_ts = np.full(n_rows, None, dtype=object)
    if has_entry.any():
        entry_ts[has_entry] = index[positions[has_entry] + 1].astype(str)
    close_hit_rows = np.flatnonzero(close_step > 0)
    if close_hit_rows.size:
        close_bar_pos = positions[close_hit_rows] + close_step[close_hit_rows]
        first_close_ts[close_hit_rows] = (
            index[close_bar_pos] + pd.Timedelta(minutes=5)
        ).astype(str)
    high_hit_rows = np.flatnonzero(high_step > 0)
    if high_hit_rows.size:
        high_bar_pos = positions[high_hit_rows] + high_step[high_hit_rows]
        first_high_ts[high_hit_rows] = index[high_bar_pos].astype(str)
    known_exit = exit_available
    if known_exit.any():
        exit_ts[known_exit] = index[exit_pos[known_exit]].astype(str)

    return pd.DataFrame({
        "pos": positions,
        "decision_ts": index[positions].astype(str),
        "entry_ts": entry_ts,
        "path_complete": path_ok,
        "censored_gap": has_horizon & (gap_count > 0),
        "censored_tail": ~has_horizon,
        "entry_price": entry,
        "target_price": target,
        "Y_TARGET_CLOSE": np.where(path_ok, (close_step > 0).astype(float), np.nan),
        "first_close_hit_step": np.where(path_ok & (close_step > 0), close_step, np.nan),
        "first_close_hit_time": first_close_ts,
        "high_contact": np.where(path_ok, (high_step > 0).astype(float), np.nan),
        "first_high_contact_step": np.where(path_ok & (high_step > 0), high_step, np.nan),
        "first_high_contact_time": first_high_ts,
        "maximum_future_close_return": max_close,
        "maximum_future_high_return": max_high,
        "maximum_future_close_price": max_close_price,
        "maximum_future_high_price": max_high_price,
        "MFE_close": max_close,
        "MFE_high": max_high,
        "MAE_before_target": mae_before,
        "endpoint_return_48h": endpoint,
        "exit_pos": exit_pos,
        "exit_ts": exit_ts,
        "exit_price": exit_price,
        "exit_executable": exit_available,
        "net_return_0_5pct_rt": exit_net_05,
        "net_return_0_2pct_rt": exit_net_02,
    })


def _spaced(events: np.ndarray, spacing: int = MIN_SPACING) -> np.ndarray:
    kept: list[int] = []
    last = -10**12
    for event in np.asarray(events, dtype=np.int64):
        if event - last >= spacing:
            kept.append(int(event))
            last = int(event)
    return np.asarray(kept, dtype=np.int64)


def _cusum_down(close: np.ndarray, h: float = 1.5,
                vol_bars: int = 48) -> np.ndarray:
    logc = np.log(close)
    returns = np.r_[np.nan, np.diff(logc)]
    sigma = pd.Series(returns).rolling(
        vol_bars, min_periods=vol_bars
    ).std().shift(1).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        z = returns / sigma
    score = 0.0
    hits: list[int] = []
    for i, value in enumerate(z):
        if not np.isfinite(value):
            continue
        score = min(0.0, score + float(value))
        if abs(score) >= h:
            hits.append(i)
            score = 0.0
    return _spaced(np.asarray(hits, dtype=np.int64))


def _structure_breaks(index: pd.DatetimeIndex, high: np.ndarray,
                      low: np.ndarray, close: np.ndarray,
                      timeframe: str) -> np.ndarray:
    duration = pd.Timedelta(timeframe)
    width = 12 if timeframe == "1h" else 48
    lookback = 24 if timeframe == "1h" else 6
    frame = pd.DataFrame({"high": high, "low": low}, index=index)
    grouped = frame.resample(timeframe, label="left", closed="left")
    hi = grouped["high"].max()
    lo = grouped["low"].min()
    count = grouped["low"].count()
    complete = count == width
    prior_low = lo.where(complete).rolling(
        lookback, min_periods=lookback
    ).min().shift(1)
    available_low = prior_low.copy()
    available_low.index = available_low.index + duration
    level = available_low.reindex(index, method="ffill").to_numpy()
    previous_level = np.r_[np.nan, level[:-1]]
    previous_close = np.r_[np.nan, close[:-1]]
    events = np.flatnonzero(
        np.isfinite(level) & np.isfinite(previous_level)
        & (close < level) & (previous_close >= previous_level)
    )
    return _spaced(events)


def _load_scores(index: pd.DatetimeIndex) -> np.ndarray:
    archive = np.load(SCORE_PATH)
    score_ts = archive["ts_ns"].astype(np.int64)
    scores = archive["scores"]
    if scores.ndim != 2 or scores.shape[1] < 1:
        raise ValueError(f"Unexpected score shape: {scores.shape}")
    if score_ts.size != scores.shape[0] or np.unique(score_ts).size != score_ts.size:
        raise ValueError("S1 timestamps are missing or duplicated")

    plan_ts = pd.read_parquet(PLAN_PATH, columns=["decision_timestamp"])
    plan_ns = pd.DatetimeIndex(
        plan_ts["decision_timestamp"].drop_duplicates()
    ).as_unit("ns").asi8
    if not np.array_equal(np.sort(plan_ns), np.sort(score_ts)):
        raise ValueError("Saved S1 score timestamps do not exactly match VAL plans")

    price_ns = index.as_unit("ns").asi8
    score_pos = np.searchsorted(price_ns, score_ts)
    exact = (score_pos < price_ns.size)
    exact[exact] &= price_ns[score_pos[exact]] == score_ts[exact]
    if not exact.all():
        raise ValueError("Some saved S1 score timestamps do not map to 5m bars")
    result = np.full(len(index), np.nan)
    in_range = (index[score_pos] >= START) & (index[score_pos] < STOP)
    result[score_pos[in_range]] = scores[in_range, 0]
    return result


def _mean(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def signal_stats(frame: pd.DataFrame, offered: int | None = None) -> dict:
    valid = frame[frame["path_complete"]].copy()
    executable = valid[valid["exit_executable"]]
    winners = valid[valid["Y_TARGET_CLOSE"] == 1]
    return {
        "signals_offered": int(len(frame) if offered is None else offered),
        "complete_paths": int(len(valid)),
        "censored_gap": int(frame["censored_gap"].sum()),
        "censored_tail": int(frame["censored_tail"].sum()),
        "target_close_rate": _mean(valid["Y_TARGET_CLOSE"]) if len(valid) else float("nan"),
        "high_contact_rate": _mean(valid["high_contact"]) if len(valid) else float("nan"),
        "mean_time_to_close_target_hours": (
            _mean(winners["first_close_hit_step"]) / 12.0 if len(winners) else float("nan")
        ),
        "median_time_to_close_target_hours": (
            float(winners["first_close_hit_step"].median() / 12.0)
            if len(winners) else float("nan")
        ),
        "target_not_reached_rate": (
            float((valid["Y_TARGET_CLOSE"] == 0).mean()) if len(valid) else float("nan")
        ),
        "mean_MAE_before_target_pct": (
            _mean(valid["MAE_before_target"]) * 100 if len(valid) else float("nan")
        ),
        "median_MAE_before_target_pct": (
            float(valid["MAE_before_target"].median() * 100)
            if len(valid) else float("nan")
        ),
        "mean_MFE_close_pct": _mean(valid["MFE_close"]) * 100 if len(valid) else float("nan"),
        "median_MFE_close_pct": (
            float(valid["MFE_close"].median() * 100) if len(valid) else float("nan")
        ),
        "mean_MFE_high_pct": _mean(valid["MFE_high"]) * 100 if len(valid) else float("nan"),
        "median_MFE_high_pct": (
            float(valid["MFE_high"].median() * 100) if len(valid) else float("nan")
        ),
        "mean_endpoint_return_48h_pct": (
            _mean(valid["endpoint_return_48h"]) * 100 if len(valid) else float("nan")
        ),
        "executable_trades": int(len(executable)),
        "EV_net_0_5pct_rt_pct": (
            _mean(executable["net_return_0_5pct_rt"]) * 100
            if len(executable) else float("nan")
        ),
        "EV_net_0_2pct_rt_pct": (
            _mean(executable["net_return_0_2pct_rt"]) * 100
            if len(executable) else float("nan")
        ),
    }


def one_position_stats(frame: pd.DataFrame, days: float) -> dict:
    candidates = frame[
        frame["path_complete"] & frame["exit_executable"]
    ].sort_values("pos", kind="stable")
    chosen: list[int] = []
    last_exit = -1
    for row_i, row in candidates.iterrows():
        entry_pos = int(row["pos"]) + 1
        if entry_pos <= last_exit:
            continue
        chosen.append(row_i)
        last_exit = int(row["exit_pos"])
    trades = candidates.loc[chosen]
    net = trades["net_return_0_5pct_rt"].to_numpy(dtype=float)
    equity = 100.0 + np.cumsum(net * 100.0)
    peak = np.maximum.accumulate(np.r_[100.0, equity])
    drawdown = (peak[1:] - equity) / np.maximum(peak[1:], 1e-12)
    return {
        "executed_trades": int(len(trades)),
        "trade_frequency_per_day": float(len(trades) / max(days, 1e-12)),
        "EV_net_0_5pct_rt_pct": _mean(net) * 100 if len(net) else float("nan"),
        "fixed_notional_PnL_per_100_usd": float(net.sum() * 100.0),
        "max_drawdown_fixed_notional_index_pct": (
            float(drawdown.max() * 100.0) if len(drawdown) else 0.0
        ),
    }


def _period_days(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    times = pd.to_datetime(frame["decision_ts"])
    return max((times.max() - times.min()).total_seconds() / 86400.0, 1.0)


def _aggregate_population(frame: pd.DataFrame, offered: int | None = None) -> dict:
    days = _period_days(frame)
    return {
        "candidate_outcomes": signal_stats(frame, offered=offered),
        "single_position_portfolio": one_position_stats(frame, days),
    }


def _random_controls(naive: pd.DataFrame, selected: pd.DataFrame,
                     reps: int = RANDOM_REPS) -> tuple[dict, list[pd.DataFrame]]:
    eligible = naive[naive["path_complete"] & naive["exit_executable"]].copy()
    selected_eligible = selected[
        selected["path_complete"] & selected["exit_executable"]
    ].copy()
    month_counts = (
        pd.to_datetime(selected_eligible["decision_ts"]).dt.to_period("M")
        .value_counts().sort_index()
    )
    rng = np.random.default_rng(RANDOM_SEED)
    samples: list[pd.DataFrame] = []
    for _ in range(reps):
        draws: list[pd.DataFrame] = []
        months = pd.to_datetime(eligible["decision_ts"]).dt.to_period("M")
        for month, count in month_counts.items():
            pool = eligible.loc[months == month]
            if len(pool) < int(count):
                raise ValueError(f"Random pool too small for {month}: {len(pool)} < {count}")
            draws.append(pool.iloc[rng.choice(len(pool), size=int(count), replace=False)])
        sample = pd.concat(draws).sort_values("pos").reset_index(drop=True)
        samples.append(sample)

    metric_keys = list(signal_stats(samples[0]).keys()) if samples else []
    signal_draws = {key: [] for key in metric_keys}
    portfolio_draws: dict[str, list[float]] = {}
    days = _period_days(selected_eligible)
    for sample in samples:
        stats = signal_stats(sample, offered=len(sample))
        portfolio = one_position_stats(sample, days)
        for key in metric_keys:
            signal_draws[key].append(stats.get(key, float("nan")))
        for key, value in portfolio.items():
            portfolio_draws.setdefault(key, []).append(value)

    def summarize(draws: dict[str, list[float]]) -> dict:
        output = {}
        for key, values in draws.items():
            arr = np.asarray(values, dtype=float)
            finite = arr[np.isfinite(arr)]
            output[key] = {
                "mean": float(finite.mean()) if finite.size else None,
                "ci95": (
                    [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]
                    if finite.size else [None, None]
                ),
            }
        return output

    return {
        "repetitions": reps,
        "seed": RANDOM_SEED,
        "matched_signal_count": int(len(selected_eligible)),
        "monthly_matched_counts": {str(k): int(v) for k, v in month_counts.items()},
        "candidate_outcomes": summarize(signal_draws),
        "single_position_portfolio": summarize(portfolio_draws),
    }, samples


def _monthly_summary(populations: dict[str, pd.DataFrame],
                     random_samples: list[pd.DataFrame]) -> list[dict]:
    records: list[dict] = []
    months = pd.period_range("2022-01", "2023-12", freq="M")
    for month in months:
        for name, frame in populations.items():
            group = frame[pd.to_datetime(frame["decision_ts"]).dt.to_period("M") == month]
            stats = signal_stats(group)
            records.append({
                "month": str(month), "population": name,
                "signals": stats["signals_offered"],
                "complete_paths": stats["complete_paths"],
                "target_close_rate_pct": (
                    stats["target_close_rate"] * 100
                    if stats["target_close_rate"] is not None
                    and np.isfinite(stats["target_close_rate"]) else None
                ),
                "high_contact_rate_pct": (
                    stats["high_contact_rate"] * 100
                    if stats["high_contact_rate"] is not None
                    and np.isfinite(stats["high_contact_rate"]) else None
                ),
                "EV_net_0_5pct_rt_pct": stats["EV_net_0_5pct_rt_pct"],
                "EV_net_0_2pct_rt_pct": stats["EV_net_0_2pct_rt_pct"],
            })
        if random_samples:
            sample_stats = [
                signal_stats(sample[
                    pd.to_datetime(sample["decision_ts"]).dt.to_period("M") == month
                ])
                for sample in random_samples
            ]
            random_record = {
                "month": str(month), "population": "RANDOM_CONTROL",
                "signals": int(np.nanmean([s["signals_offered"] for s in sample_stats]))
                if sample_stats else 0,
                "complete_paths": int(np.nanmean([s["complete_paths"] for s in sample_stats]))
                if sample_stats else 0,
            }
            for key, metric in (
                ("target_close_rate_pct", "target_close_rate"),
                ("high_contact_rate_pct", "high_contact_rate"),
                ("EV_net_0_5pct_rt_pct", "EV_net_0_5pct_rt_pct"),
                ("EV_net_0_2pct_rt_pct", "EV_net_0_2pct_rt_pct"),
            ):
                vals = np.asarray([s[metric] for s in sample_stats], dtype=float)
                vals = vals[np.isfinite(vals)]
                multiplier = 100 if metric.endswith("rate") else 1
                random_record[key] = (
                    float(vals.mean() * multiplier) if vals.size else None
                )
            records.append(random_record)
    return records


def _annual_summary(populations: dict[str, pd.DataFrame],
                    random_samples: list[pd.DataFrame]) -> dict:
    output: dict[str, dict] = {}
    for year in ("2022", "2023"):
        year_data: dict[str, dict] = {}
        for name, frame in populations.items():
            year_frame = frame[
                pd.to_datetime(frame["decision_ts"]).dt.year == int(year)
            ]
            year_data[name] = _aggregate_population(year_frame, offered=len(year_frame))
        yearly_random = [
            sample[pd.to_datetime(sample["decision_ts"]).dt.year == int(year)]
            for sample in random_samples
        ]
        if yearly_random:
            signal_draws: dict[str, list[float]] = {}
            portfolio_draws: dict[str, list[float]] = {}
            year_days = _period_days(populations["SELECTED_S1_PTP_Q4"][
                pd.to_datetime(populations["SELECTED_S1_PTP_Q4"]["decision_ts"])
                .dt.year == int(year)
            ])
            for sample in yearly_random:
                for key, value in signal_stats(sample, offered=len(sample)).items():
                    if isinstance(value, (int, float)):
                        signal_draws.setdefault(key, []).append(float(value))
                for key, value in one_position_stats(sample, year_days).items():
                    portfolio_draws.setdefault(key, []).append(float(value))

            def summarize(draws: dict[str, list[float]]) -> dict:
                result = {}
                for key, values in draws.items():
                    arr = np.asarray(values, dtype=float)
                    arr = arr[np.isfinite(arr)]
                    result[key] = {
                        "mean": float(arr.mean()) if arr.size else None,
                        "ci95": (
                            [float(np.percentile(arr, 2.5)),
                             float(np.percentile(arr, 97.5))]
                            if arr.size else [None, None]
                        ),
                    }
                return result

            year_data["RANDOM_CONTROL"] = {
                "matched_signal_count": int(len(yearly_random[0])),
                "candidate_outcomes": summarize(signal_draws),
                "single_position_portfolio": summarize(portfolio_draws),
            }
        output[year] = year_data
    return output


def _plot_monthly(monthly: list[dict], path: Path) -> None:
    frame = pd.DataFrame(monthly)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    colors = {
        "NAIVE": "#777777", "SELECTED_S1_PTP_Q4": "#1769aa",
        "RANDOM_CONTROL": "#e67e22", "CUSUM_DOWN": "#7d3c98",
        "STRUCTURE_1H_DOWN": "#148f77", "STRUCTURE_4H_DOWN": "#c0392b",
        "REGIME_7D_NEGATIVE": "#34495e",
    }
    for name in frame["population"].unique():
        group = frame[frame["population"] == name].copy()
        group["month_dt"] = pd.PeriodIndex(group["month"], freq="M").to_timestamp()
        color = colors.get(name, None)
        axes[0].plot(
            group["month_dt"], group["target_close_rate_pct"], marker=".",
            markersize=3, linewidth=1.1, label=name, color=color,
        )
        axes[1].plot(
            group["month_dt"], group["EV_net_0_5pct_rt_pct"], marker=".",
            markersize=3, linewidth=1.1, label=name, color=color,
        )
    axes[0].set_ylabel("Clôture +1,5 % (%)")
    axes[0].set_title("Atteinte de la cible et EV exécutée par mois")
    axes[1].set_ylabel("EV nette à 0,5 % RT (%)")
    axes[1].set_xlabel("Mois de décision (VAL)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_example(index: pd.DatetimeIndex, high: np.ndarray, close: np.ndarray,
                  row: pd.Series, path: Path) -> None:
    pos = int(row["pos"])
    horizon = int(row["first_close_hit_step"])
    stop = min(pos + HORIZON + 1, len(index))
    start = pos + 1
    xs = index[start:stop]
    bars = np.arange(len(xs))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(xs, close[start:stop], label="Clôture 5m", color="#1f77b4", linewidth=1.2)
    ax.plot(xs, high[start:stop], label="High 5m", color="#8db7d9", alpha=0.65, linewidth=0.8)
    ax.axhline(row["entry_price"], color="#333333", linestyle="--", label="Entrée open[t+1]")
    ax.axhline(row["target_price"], color="#2ca02c", linestyle="--", label="TP +1,5 %")
    ax.axvline(index[pos + HORIZON], color="#d62728", linestyle=":", label="Horizon 576 barres")
    ax.axvline(index[pos + horizon], color="#2ca02c", alpha=0.45, linestyle=":")
    ax.set_title(f"Exemple sélectionné — décision {row['decision_ts']}")
    ax.set_ylabel("Prix BTCUSDT")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _md_table(rows: list[dict], keys: list[str], labels: list[str]) -> str:
    lines = ["| " + " | ".join(labels) + " |", "|" + "|".join(["---"] * len(labels)) + "|"]
    for row in rows:
        vals = []
        for key in keys:
            value = row.get(key)
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                vals.append("—")
            elif isinstance(value, float):
                vals.append(f"{value:.2f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run(output_dir: Path = REPORT_DIR, random_reps: int = RANDOM_REPS) -> dict:
    frame = pd.read_parquet(PRICE_PATH, columns=["open", "high", "low", "close"])
    frame = frame[(frame.index >= pd.Timestamp("2021-12-01"))
                  & (frame.index < pd.Timestamp("2024-01-10"))]
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("5m price index must be unique and increasing")
    index = frame.index
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)

    val_mask = (index >= START) & (index < STOP)
    positions = np.flatnonzero(val_mask)
    labels = label_candidates(index, open_, high, low, close, positions)
    labels_by_pos = labels.set_index("pos", drop=False)

    s1_scores = _load_scores(index)
    selected_mask = np.isfinite(s1_scores[positions]) & (
        s1_scores[positions] >= S1_TRAIN_PTP_Q4
    )
    selected_positions = positions[selected_mask]
    plan_grid_positions = positions[np.isfinite(s1_scores[positions])]
    if plan_grid_positions.size != 2996:
        raise ValueError(
            f"Expected 2,996 unique VAL plan-grid points, got {plan_grid_positions.size}"
        )

    cusum_positions = _cusum_down(close)
    structure_1h_positions = _structure_breaks(index, high, low, close, "1h")
    structure_4h_positions = _structure_breaks(index, high, low, close, "4h")
    regime_return = close / np.roll(close, 2016) - 1.0
    regime_return[:2016] = np.nan
    regime_positions = positions[
        np.isfinite(regime_return[positions]) & (regime_return[positions] < 0)
    ]

    def rows_at(candidate_positions: np.ndarray) -> pd.DataFrame:
        candidate_positions = np.asarray(candidate_positions, dtype=np.int64)
        candidate_positions = candidate_positions[
            (candidate_positions >= positions[0]) & (candidate_positions <= positions[-1])
        ]
        candidate_positions = np.unique(candidate_positions)
        if candidate_positions.size == 0:
            return labels.iloc[:0].copy()
        return labels_by_pos.loc[candidate_positions].reset_index(drop=True)

    populations = {
        "NAIVE": rows_at(plan_grid_positions),
        "SELECTED_S1_PTP_Q4": rows_at(selected_positions),
        "CUSUM_DOWN": rows_at(cusum_positions),
        "STRUCTURE_1H_DOWN": rows_at(structure_1h_positions),
        "STRUCTURE_4H_DOWN": rows_at(structure_4h_positions),
        "REGIME_7D_NEGATIVE": rows_at(regime_positions),
    }
    selected = populations["SELECTED_S1_PTP_Q4"]
    random_result, random_samples = _random_controls(
        populations["NAIVE"], selected, reps=random_reps
    )
    population_results = {
        name: _aggregate_population(pop, offered=len(pop))
        for name, pop in populations.items()
    }
    population_results["RANDOM_CONTROL"] = random_result

    monthly = _monthly_summary(populations, random_samples)
    annual = _annual_summary(populations, random_samples)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "entry_target_15pct_48h.json"
    md_path = output_dir / "entry_target_15pct_48h.md"
    monthly_png = output_dir / "entry_target_15pct_48h_monthly.png"
    example_png = output_dir / "entry_target_15pct_48h_path_example.png"
    _plot_monthly(monthly, monthly_png)

    selected_winners = selected[
        selected["path_complete"] & (selected["Y_TARGET_CLOSE"] == 1)
    ].sort_values("pos")
    example = selected_winners.iloc[0] if not selected_winners.empty else None
    if example is None:
        naive_winners = populations["NAIVE"][
            populations["NAIVE"]["path_complete"]
            & (populations["NAIVE"]["Y_TARGET_CLOSE"] == 1)
        ].sort_values("pos")
        example = naive_winners.iloc[0] if not naive_winners.empty else None
    if example is not None:
        _plot_example(index, high, close, example, example_png)

    gap_count = int(np.sum(np.diff(index.as_unit("ns").asi8) != BAR_NS))
    val_gap_count = int(np.sum(
        (np.diff(index.as_unit("ns").asi8) != BAR_NS)
        & (index[1:] >= START) & (index[1:] < STOP)
    ))
    gap_audit_all_5m = {
        "candidate_bars": int(len(labels)),
        "complete_paths": int(labels["path_complete"].sum()),
        "censored_gap": int(labels["censored_gap"].sum()),
        "censored_tail": int(labels["censored_tail"].sum()),
        "E0_plan_grid_censored_gap": int(
            populations["NAIVE"]["censored_gap"].sum()
        ),
    }
    payload = {
        "title": "BTCUSDT — clôture +1,5 % dans les 48h",
        "status": "VAL diagnostic; development data, not independent final validation",
        "contract": {
            "signal": "close[t]",
            "entry": "open[t+1]",
            "target": "entry_reference * 1.015",
            "horizon_bars": HORIZON,
            "bar_size": "5m",
            "close_target_exit": "open of the bar after the first qualifying close",
            "no_target_exit": "open of the bar after the 576th future bar",
            "no_stop": True,
            "fees_round_trip": {"0.5pct": RT_FEES[0], "0.2pct": RT_FEES[1]},
            "slippage_per_side": SLIPPAGE_PER_SIDE,
            "execution_cost_method": "side-specific fee and slippage applied to fills",
            "single_position_sizing": "fixed-notional diagnostic index only; no ADAN sizing change",
            "drawdown": "peak-to-trough drawdown of the fixed-$100-notional PnL index; not account-equity drawdown",
        },
        "filter_definitions": {
            "NAIVE": "all 2,996 unique E0 plan decision timestamps",
            "CUSUM_DOWN": {
                "h": 1.5, "volatility_lookback_bars": 48,
                "minimum_spacing_bars": MIN_SPACING,
            },
            "STRUCTURE_1H_DOWN": {
                "condition": "5m close breaks below prior 24 complete 1h lows",
                "minimum_spacing_bars": MIN_SPACING,
            },
            "STRUCTURE_4H_DOWN": {
                "condition": "5m close breaks below prior 6 complete 4h lows",
                "minimum_spacing_bars": MIN_SPACING,
            },
            "REGIME_7D_NEGATIVE": "close[t] below close[t-2016]",
        },
        "selection_rule": {
            "source": str(SCORE_PATH.relative_to(ROOT)),
            "score": "p_tp_first",
            "threshold": S1_TRAIN_PTP_Q4,
            "threshold_source": "frozen TRAIN ptp_q4 in reports/adan_v3/sweep_v3_report.md",
            "score_plan_timestamp_matches": int(len(np.load(SCORE_PATH)["ts_ns"])),
            "selection_rows": int(len(selected)),
            "naive_plan_grid_rows": int(plan_grid_positions.size),
        },
        "data": {
            "source": str(PRICE_PATH.relative_to(ROOT)),
            "decision_range": [START.isoformat(), STOP.isoformat()],
            "loaded_rows": int(len(frame)),
            "loaded_from": index.min().isoformat(),
            "loaded_to": index.max().isoformat(),
            "gap_edges_loaded": gap_count,
            "gap_edges_in_val": val_gap_count,
            "gaps_are_censored_not_failures": True,
        },
        "gap_audit_all_5m_bars": gap_audit_all_5m,
        "populations": population_results,
        "annual": annual,
        "monthly": monthly,
        "random_control": random_result,
        "artifacts": {
            "monthly_chart": monthly_png.name,
            "representative_path_chart": example_png.name if example is not None else None,
        },
        "interpretation": [
            "Candidate outcomes overlap in time and are descriptive, not independent trades.",
            "Single-position results use chronological entry and next-open exit, without a stop.",
            "High contact is reported separately; only a qualifying close confirms the target.",
            "An exit open can occur one bar beyond the 48-hour observation window.",
            "The saved S1 scores and VAL are development diagnostics; no TEST data was read.",
        ],
    }
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8"
    )

    table_rows = []
    for name, result in population_results.items():
        stats = result["candidate_outcomes"] if "candidate_outcomes" in result else {}
        if name == "RANDOM_CONTROL":
            metrics = result["candidate_outcomes"]
            def mean_of(key):
                return metrics.get(key, {}).get("mean")
            table_rows.append({
                "name": name, "signals_offered": result["matched_signal_count"],
                "target_close_rate": mean_of("target_close_rate"),
                "high_contact_rate": mean_of("high_contact_rate"),
                "EV_net_0_5pct_rt_pct": mean_of("EV_net_0_5pct_rt_pct"),
                "EV_net_0_2pct_rt_pct": mean_of("EV_net_0_2pct_rt_pct"),
                "executed_trades": result["single_position_portfolio"]
                    .get("executed_trades", {}).get("mean"),
                "max_drawdown_fixed_notional_index_pct": result["single_position_portfolio"]
                    .get("max_drawdown_fixed_notional_index_pct", {}).get("mean"),
            })
        else:
            portfolio = result["single_position_portfolio"]
            table_rows.append({
                "name": name, "signals_offered": stats.get("signals_offered"),
                "target_close_rate": stats.get("target_close_rate"),
                "high_contact_rate": stats.get("high_contact_rate"),
                "EV_net_0_5pct_rt_pct": stats.get("EV_net_0_5pct_rt_pct"),
                "EV_net_0_2pct_rt_pct": stats.get("EV_net_0_2pct_rt_pct"),
                "executed_trades": portfolio.get("executed_trades"),
                "max_drawdown_fixed_notional_index_pct": portfolio.get(
                    "max_drawdown_fixed_notional_index_pct"
                ),
            })
    md = [
        "# BTCUSDT — clôture +1,5 % dans les 48h",
        "",
        "> VAL 2022–2023 de développement/diagnostic, pas une validation finale indépendante. "
        "Aucun entraînement, PPO, sweep_v3 ou accès au TEST.",
        "",
        "## Définition et exécution",
        "",
        "- Signal à `close[t]`, entrée de référence à `open[t+1]`, cible `entry × 1,015`.",
        "- `NAIVE` désigne les 2 996 timestamps du plan E0 (univers de décision "
        "commun aux scores S1), pas chaque bougie 5m.",
        "- 576 bougies 5m; premier close cible, contact par High, MFE et endpoint sont séparés.",
        "- Sortie réellement mesurée à l'open suivant le close cible; sans cible, open suivant "
        "la 576e bougie. Aucun stop n'est ajouté.",
        "- Les rendements nets appliquent 0,5 % RT (référence 0,2 % RT) et 2 bps de slippage "
        "par fill. Les résultats monétaires sont un index fixe de 100 $, pas un changement "
        "du sizing ADAN.",
        "- Tout chemin qui traverse un écart de timestamp de 5m est censuré, jamais classé "
        "comme un échec.",
        f"- Audit complet des bougies VAL : {gap_audit_all_5m['censored_gap']} fenêtres "
        "candidates traversent le gap et sont censurées; le plan E0 en compte "
        f"{gap_audit_all_5m['E0_plan_grid_censored_gap']}.",
        "",
        "## Comparaison",
        "",
        _md_table(
            table_rows,
            ["name", "signals_offered", "target_close_rate", "high_contact_rate",
             "EV_net_0_5pct_rt_pct", "EV_net_0_2pct_rt_pct", "executed_trades",
             "max_drawdown_fixed_notional_index_pct"],
            ["Population", "Signaux", "Close TP", "Contact High", "EV nette %",
             "EV nette @0,2 %", "Trades 1 pos.", "DD index fixe %"],
        ),
        "",
        "Les taux et EV de la première étape portent sur des signaux potentiellement "
        "chevauchants. La colonne « Trades 1 pos. » provient séparément d'une simulation "
        "chronologique. Le DD est celui d'un index à notionnel fixe de 100 $, pas l'equity "
        "d'un compte ADAN et ne constitue pas un sizing réel.",
        "",
        f"Le contrôle aléatoire utilise {random_reps} répétitions, avec le même nombre de "
        f"signaux sélectionnés dans chaque mois; graine {RANDOM_SEED}. Les nombres de signaux "
        "sont identiques, mais la contrainte d'une position peut réduire les trades exécutés.",
        "",
        "## Sélection S1",
        "",
        f"Scores System One existants (`p_tp_first`), seuil gelé TRAIN "
        f"`ptp_q4={S1_TRAIN_PTP_Q4:.6f}`; aucun ajustement sur VAL. "
        f"{len(selected)} des {len(populations['NAIVE'])} timestamps du plan E0 "
        "correspondent au seuil dans la plage demandée.",
        "",
        "## Résultats mensuels",
        "",
        "| Mois | Population | Signaux | Chemins complets | Close TP % | Contact High % | EV nette 0,5 % RT % | EV nette 0,2 % RT % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in monthly:
        def fmt(key):
            value = row.get(key)
            return "—" if value is None or not np.isfinite(value) else f"{value:.2f}"
        md.append(
            f"| {row['month']} | {row['population']} | {row['signals']} | "
            f"{row['complete_paths']} | {fmt('target_close_rate_pct')} | "
            f"{fmt('high_contact_rate_pct')} | {fmt('EV_net_0_5pct_rt_pct')} | "
            f"{fmt('EV_net_0_2pct_rt_pct')} |"
        )
    md.extend([
        "",
        "## Filtres diagnostiques",
        "",
        "- `CUSUM_DOWN`: h=1,5, volatilité glissante 48 barres, espacement minimal 48 barres.",
        "- `STRUCTURE_1H_DOWN`: cassure sous les plus bas des 24 dernières bougies 1h complètes.",
        "- `STRUCTURE_4H_DOWN`: cassure sous les plus bas des 6 dernières bougies 4h complètes.",
        "- `REGIME_7D_NEGATIVE`: close[t] sous close[t−2016]. Seuils fixes, non optimisés sur TEST.",
    ])
    md.extend([
        "",
        "## Résultats annuels",
        "",
        "Les populations sont évaluées séparément par année; le contrôle aléatoire "
        "apparie le nombre de signaux sélectionnés dans chaque mois.",
        "",
    ])
    annual_rows = []
    for year, year_populations in annual.items():
        for name, result in year_populations.items():
            if name == "RANDOM_CONTROL":
                stats = result["candidate_outcomes"]
                signals = result["matched_signal_count"]
                close_rate = stats.get("target_close_rate", {}).get("mean")
                high_rate = stats.get("high_contact_rate", {}).get("mean")
                ev = stats.get("EV_net_0_5pct_rt_pct", {}).get("mean")
                ev02 = stats.get("EV_net_0_2pct_rt_pct", {}).get("mean")
                trades = result["single_position_portfolio"].get(
                    "executed_trades", {}
                ).get("mean")
                drawdown = result["single_position_portfolio"].get(
                    "max_drawdown_fixed_notional_index_pct", {}
                ).get("mean")
            else:
                stats = result["candidate_outcomes"]
                signals = stats["signals_offered"]
                close_rate = stats["target_close_rate"]
                high_rate = stats["high_contact_rate"]
                ev = stats["EV_net_0_5pct_rt_pct"]
                ev02 = stats["EV_net_0_2pct_rt_pct"]
                trades = result["single_position_portfolio"]["executed_trades"]
                drawdown = result["single_position_portfolio"][
                    "max_drawdown_fixed_notional_index_pct"
                ]
            annual_rows.append({
                "year": year, "population": name, "signals": signals,
                "target_close_rate_pct": (
                    close_rate * 100 if close_rate is not None
                    and np.isfinite(close_rate) else None
                ),
                "high_contact_rate_pct": (
                    high_rate * 100 if high_rate is not None
                    and np.isfinite(high_rate) else None
                ),
                "EV_net_0_5pct_rt_pct": ev,
                "EV_net_0_2pct_rt_pct": ev02,
                "executed_trades": trades,
                "max_drawdown_fixed_notional_index_pct": drawdown,
            })
    md.append(_md_table(
        annual_rows,
        ["year", "population", "signals", "target_close_rate_pct",
         "high_contact_rate_pct", "EV_net_0_5pct_rt_pct",
         "EV_net_0_2pct_rt_pct", "executed_trades",
         "max_drawdown_fixed_notional_index_pct"],
        ["Année", "Population", "Signaux", "Close TP %", "Contact High %",
         "EV nette @0,5 %", "EV nette @0,2 %", "Trades 1 pos.",
         "DD index fixe %"],
    ))
    md.append("")
    md.append("## Graphiques")
    md.append("")
    md.append(f"![Taux et EV mensuels]({monthly_png.name})")
    md.append("")
    if example is not None:
        md.append(f"![Exemple de chemin de prix]({example_png.name})")
    md.extend([
        "",
        "Le détail JSON contient la censure gap/tail, les statistiques annuelles "
        "par population, les mesures de portefeuille et les paramètres d'exécution.",
        "",
    ])
    md_path.write_text("\n".join(md), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--random-reps", type=int, default=RANDOM_REPS)
    args = parser.parse_args()
    if args.random_reps < 1:
        parser.error("--random-reps must be >= 1")
    result = run(args.output_dir, args.random_reps)
    print(json.dumps({
        "populations": list(result["populations"]),
        "selected_signals": result["selection_rule"]["selection_rows"],
        "gap_edges_in_val": result["data"]["gap_edges_in_val"],
        "artifacts": result["artifacts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
