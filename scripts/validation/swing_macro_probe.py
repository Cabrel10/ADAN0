#!/usr/bin/env python
"""Read-only causal probe of macro filters and wider swing trade geometries."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


ROOT = Path(__file__).resolve().parents[2]
PRICE_PATH = ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet"
REPORT_DIR = ROOT / "reports/adan_event_research"
DATA_CUTOFF = dt.datetime(2024, 1, 1)
BAR = pd.Timedelta(minutes=5)
BAR_NS = int(BAR.value)
RT_FEES = (0.005, 0.002)
SLIPPAGE_PER_SIDE = 0.0002
PERIODIC_HOURS = (0, 4, 8, 12, 16, 20)
TRIGGERS = ("PERIODIC_4H", "BREAKOUT_4H")
REGIMES = ("R_NONE", "R_EMA200_4H", "R_EMA50_1D", "R_CROSS_1D")


@dataclass(frozen=True)
class Geometry:
    name: str
    horizon: int
    stop_pct: float
    target_pct: float | None = None
    trail_pct: float | None = None
    trail_activate_pct: float | None = None


GEOMETRIES = (
    Geometry("G1_TP15_SL25_48H", 576, 0.025, target_pct=0.015),
    Geometry("G2_TP6_SL3_10D", 2880, 0.03, target_pct=0.06),
    Geometry("G3_TRAIL3_14D", 4032, 0.03, trail_pct=0.03,
             trail_activate_pct=0.03),
)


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


def load_price_data(path: Path = PRICE_PATH) -> pd.DataFrame:
    """Apply the TEST cutoff in the parquet scan before converting to pandas."""
    dataset = ds.dataset(str(path), format="parquet")
    table = dataset.to_table(
        columns=["timestamp", "open", "high", "low", "close"],
        filter=ds.field("timestamp") < DATA_CUTOFF,
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    elif not (isinstance(frame.index, pd.DatetimeIndex)
              and frame.index.name == "timestamp"):
        raise ValueError("Filtered parquet scan did not return its timestamp index")
    frame = frame.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Parquet timestamp column did not decode as a DatetimeIndex")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("5m timestamps must be unique and increasing")
    if frame.empty or frame.index.max() >= pd.Timestamp(DATA_CUTOFF):
        raise ValueError("TEST cutoff failed; refusing to process post-2023 bars")
    return frame


def completed_bars(frame: pd.DataFrame, frequency: str,
                   expected_count: int) -> pd.DataFrame:
    """Aggregate only complete candles; label availability at candle close."""
    duration = pd.Timedelta(frequency)
    grouped = frame.resample(frequency, label="left", closed="left")
    out = grouped.agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    })
    counts = grouped["close"].count()
    out["complete"] = counts == expected_count
    for column in ("open", "high", "low", "close"):
        out.loc[~out["complete"], column] = np.nan
    out["available_at"] = out.index + duration
    return out


def map_available(values: pd.Series, decision_times: pd.DatetimeIndex) -> np.ndarray:
    """Forward-fill completed values only after their available_at timestamp."""
    values = values.dropna().sort_index()
    if values.empty:
        return np.full(len(decision_times), np.nan)
    return values.reindex(decision_times, method="ffill").to_numpy(dtype=float)


def macro_and_triggers(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray],
                                                       dict[str, np.ndarray],
                                                       np.ndarray,
                                                       np.ndarray,
                                                       np.ndarray]:
    index = frame.index
    decision_times = index + BAR
    four_hour = completed_bars(frame, "4h", 48)
    daily = completed_bars(frame, "1D", 288)

    ema200_4h = four_hour["close"].ewm(
        span=200, adjust=False, min_periods=200
    ).mean()
    ema20_day = daily["close"].ewm(
        span=20, adjust=False, min_periods=20
    ).mean()
    ema50_day = daily["close"].ewm(
        span=50, adjust=False, min_periods=50
    ).mean()

    four_close_at = four_hour.set_index("available_at")["close"]
    ema200_at = pd.Series(ema200_4h.to_numpy(), index=four_hour["available_at"])
    daily_close_at = daily.set_index("available_at")["close"]
    ema20_at = pd.Series(ema20_day.to_numpy(), index=daily["available_at"])
    ema50_at = pd.Series(ema50_day.to_numpy(), index=daily["available_at"])

    close4h = map_available(four_close_at, decision_times)
    ema2004h_values = map_available(ema200_at, decision_times)
    close1d = map_available(daily_close_at, decision_times)
    ema20_values = map_available(ema20_at, decision_times)
    ema50_values = map_available(ema50_at, decision_times)
    regimes = {
        "R_NONE": np.ones(len(index), dtype=bool),
        "R_EMA200_4H": np.isfinite(close4h) & np.isfinite(ema2004h_values)
        & (close4h > ema2004h_values),
        "R_EMA50_1D": np.isfinite(close1d) & np.isfinite(ema50_values)
        & (close1d > ema50_values),
        "R_CROSS_1D": np.isfinite(ema20_values) & np.isfinite(ema50_values)
        & (ema20_values > ema50_values),
    }

    periodic_time = (
        (decision_times.minute == 0)
        & np.isin(decision_times.hour, PERIODIC_HOURS)
    )
    triggers = {"PERIODIC_4H": np.flatnonzero(periodic_time)}

    prior_high = four_hour["high"].rolling(
        24, min_periods=24
    ).max().shift(1)
    breakout = four_hour["complete"] & (four_hour["close"] > prior_high)
    breakout_times = four_hour.loc[breakout, "available_at"]
    positions = pd.Index(decision_times).get_indexer(pd.DatetimeIndex(breakout_times))
    triggers["BREAKOUT_4H"] = np.unique(positions[positions >= 0].astype(np.int64))

    h1 = completed_bars(frame, "1h", 12)
    h1_available_ns = (h1.loc[h1["complete"], "available_at"]
                       .to_numpy(dtype="datetime64[ns]").astype(np.int64))
    h1_close_values = h1.loc[h1["complete"], "close"].to_numpy(dtype=np.float64)
    price_ns = index.as_unit("ns").asi8
    h1_event_by_bar = np.searchsorted(h1_available_ns, price_ns, side="right") - 1
    return regimes, triggers, h1_available_ns, h1_close_values, h1_event_by_bar


def fee_adjusted_return(entry: float, exit_price: float, round_trip_fee: float,
                        slippage: float = SLIPPAGE_PER_SIDE) -> float:
    side_fee = round_trip_fee / 2.0
    buy_fill = entry * (1.0 + slippage)
    sell_fill = exit_price * (1.0 - slippage)
    return float(
        sell_fill * (1.0 - side_fee) / (buy_fill * (1.0 + side_fee)) - 1.0
    )


def simulate_trades(index: pd.DatetimeIndex, open_: np.ndarray,
                    high: np.ndarray, low: np.ndarray,
                    signal_positions: np.ndarray, year_end_pos: int,
                    geometry: Geometry, h1_available_ns: np.ndarray | None = None,
                    h1_close_values: np.ndarray | None = None,
                    h1_event_by_bar: np.ndarray | None = None) -> dict:
    """Execute signals chronologically, censoring unresolved paths at gaps."""
    n = len(index)
    ts_ns = index.as_unit("ns").asi8
    gap_edges = np.diff(ts_ns) != BAR_NS
    signals = np.unique(np.asarray(signal_positions, dtype=np.int64))
    trades: list[dict] = []
    censored_gap = 0
    censored_year_end = 0
    skipped_while_open = 0
    last_exit_pos = -1

    for signal_pos in signals:
        entry_pos = int(signal_pos) + 1
        if entry_pos <= last_exit_pos:
            skipped_while_open += 1
            continue
        if entry_pos >= year_end_pos or entry_pos >= n:
            censored_year_end += 1
            last_exit_pos = year_end_pos - 1
            continue
        if gap_edges[signal_pos]:
            censored_gap += 1
            last_exit_pos = entry_pos
            continue

        entry = float(open_[entry_pos])
        initial_stop = entry * (1.0 - geometry.stop_pct)
        target = (
            entry * (1.0 + geometry.target_pct)
            if geometry.target_pct is not None else None
        )
        max_path_end = min(entry_pos + geometry.horizon, year_end_pos)
        peak_hour_close = -np.inf
        last_hour_event = -1
        exited = False
        censored = False

        for bar_pos in range(entry_pos, max_path_end):
            if bar_pos > entry_pos and gap_edges[bar_pos - 1]:
                censored_gap += 1
                last_exit_pos = bar_pos
                censored = True
                break

            active_stop = initial_stop
            trailing_active = False
            if geometry.trail_pct is not None:
                if (h1_event_by_bar is None or h1_available_ns is None
                        or h1_close_values is None):
                    raise ValueError("G3 requires completed 1h close data")
                event_id = int(h1_event_by_bar[bar_pos])
                if (event_id >= 0 and event_id > last_hour_event
                        and h1_available_ns[event_id] > ts_ns[entry_pos]):
                    peak_hour_close = max(
                        peak_hour_close, float(h1_close_values[event_id])
                    )
                    last_hour_event = event_id
                if (peak_hour_close >= entry * (1.0 + geometry.trail_activate_pct)):
                    active_stop = max(
                        initial_stop, peak_hour_close * (1.0 - geometry.trail_pct)
                    )
                    trailing_active = active_stop > initial_stop

            stop_hit = low[bar_pos] <= active_stop
            target_hit = target is not None and high[bar_pos] >= target
            if stop_hit or target_hit:
                if stop_hit:
                    exit_price = min(active_stop, float(open_[bar_pos]))
                    reason = "TRAIL_STOP" if trailing_active else "STOP"
                else:
                    exit_price = float(target)
                    reason = "TARGET"
                exit_pos = bar_pos
                exit_time = index[bar_pos] + BAR
                duration = (exit_time - index[entry_pos]).total_seconds()
                trades.append({
                    "signal_pos": int(signal_pos), "entry_pos": entry_pos,
                    "exit_pos": exit_pos, "entry_time": index[entry_pos],
                    "exit_time": exit_time, "entry_price": entry,
                    "exit_price": exit_price, "reason": reason,
                    "exposure_seconds": duration,
                })
                last_exit_pos = exit_pos
                exited = True
                break

        if exited or censored:
            continue
        if entry_pos + geometry.horizon >= year_end_pos:
            censored_year_end += 1
            last_exit_pos = year_end_pos - 1
            continue

        timeout_pos = entry_pos + geometry.horizon
        if timeout_pos >= n:
            censored_year_end += 1
            last_exit_pos = year_end_pos - 1
            continue
        if gap_edges[timeout_pos - 1]:
            censored_gap += 1
            last_exit_pos = timeout_pos
            continue
        exit_price = float(open_[timeout_pos])
        duration = (index[timeout_pos] - index[entry_pos]).total_seconds()
        trades.append({
            "signal_pos": int(signal_pos), "entry_pos": entry_pos,
            "exit_pos": timeout_pos, "entry_time": index[entry_pos],
            "exit_time": index[timeout_pos], "entry_price": entry,
            "exit_price": exit_price, "reason": "TIMEOUT",
            "exposure_seconds": duration,
        })
        last_exit_pos = timeout_pos

    trade_frame = pd.DataFrame(trades)
    if not trade_frame.empty:
        for fee, label in ((RT_FEES[0], "0_5pct"), (RT_FEES[1], "0_2pct")):
            trade_frame[f"net_{label}"] = [
                fee_adjusted_return(entry, exit_price, fee)
                for entry, exit_price in zip(
                    trade_frame["entry_price"], trade_frame["exit_price"]
                )
            ]
    return {
        "trades": trade_frame,
        "censored_gap": censored_gap,
        "censored_year_end": censored_year_end,
        "signals_skipped_while_open": skipped_while_open,
    }


def summarize_trades(result: dict, year_seconds: float) -> dict:
    trades = result["trades"]
    if trades.empty:
        return {
            "trades_executed": 0,
            "signals_skipped_while_open": result["signals_skipped_while_open"],
            "censored_gap": result["censored_gap"],
            "censored_year_end": result["censored_year_end"],
            "exposure_pct": 0.0,
            "win_rate_0_5pct_pct": None,
            "mean_win_0_5pct_pct": None,
            "mean_loss_0_5pct_pct": None,
            "EV_net_0_5pct_rt_pct": None,
            "EV_net_0_2pct_rt_pct": None,
            "return_index_100_0_5pct": 100.0,
            "max_drawdown_0_5pct_pct": 0.0,
            "return_index_100_0_2pct": 100.0,
            "max_drawdown_0_2pct_pct": 0.0,
            "exit_reasons": {},
        }

    output = {
        "trades_executed": int(len(trades)),
        "signals_skipped_while_open": int(result["signals_skipped_while_open"]),
        "censored_gap": int(result["censored_gap"]),
        "censored_year_end": int(result["censored_year_end"]),
        "exposure_pct": float(trades["exposure_seconds"].sum() / year_seconds * 100.0),
        "exit_reasons": {
            str(k): int(v) for k, v in trades["reason"].value_counts().items()
        },
    }
    for fee_label in ("0_5pct", "0_2pct"):
        returns = trades[f"net_{fee_label}"].to_numpy(dtype=np.float64)
        wins, losses = returns[returns > 0], returns[returns <= 0]
        equity = 100.0 * np.cumprod(1.0 + returns)
        running_peak = np.maximum.accumulate(np.r_[100.0, equity])
        drawdown = (running_peak[1:] - equity) / running_peak[1:]
        output[f"EV_net_{fee_label}_rt_pct"] = float(returns.mean() * 100.0)
        output[f"mean_win_{fee_label}_pct"] = (
            float(wins.mean() * 100.0) if wins.size else None
        )
        output[f"mean_loss_{fee_label}_pct"] = (
            float(losses.mean() * 100.0) if losses.size else None
        )
        output[f"win_rate_{fee_label}_pct"] = float(
            np.mean(returns > 0) * 100.0
        )
        output[f"return_index_100_{fee_label}"] = float(equity[-1])
        output[f"max_drawdown_{fee_label}_pct"] = (
            float(drawdown.max() * 100.0) if drawdown.size else 0.0
        )
    return output


def run(output_dir: Path = REPORT_DIR) -> dict:
    frame = load_price_data()
    index = frame.index
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)

    regimes, trigger_map, h1_available, h1_closes, h1_event_map = macro_and_triggers(frame)
    index_ns = index.as_unit("ns").asi8
    gap_count = int(np.sum(np.diff(index_ns) != BAR_NS))

    results: dict[str, dict] = {}
    for year in (2022, 2023):
        year_start = int(np.searchsorted(index_ns, pd.Timestamp(f"{year}-01-01").value))
        year_end = int(np.searchsorted(index_ns, pd.Timestamp(f"{year + 1}-01-01").value))
        year_seconds = (
            pd.Timestamp(f"{year + 1}-01-01") - pd.Timestamp(f"{year}-01-01")
        ).total_seconds()
        year_results: dict[str, dict] = {}
        year_positions = np.arange(year_start, year_end, dtype=np.int64)
        for regime_name, allowed in regimes.items():
            regime_results: dict[str, dict] = {}
            for geometry in GEOMETRIES:
                geometry_results: dict[str, dict] = {}
                for trigger_name, all_signals in trigger_map.items():
                    base = all_signals[
                        (all_signals >= year_start) & (all_signals < year_end)
                    ]
                    signals = base[allowed[base]]
                    execution = simulate_trades(
                        index, open_, high, low, signals, year_end, geometry,
                        h1_available, h1_closes, h1_event_map,
                    )
                    summary = summarize_trades(execution, year_seconds)
                    summary["signals_after_regime"] = int(signals.size)
                    summary["regime_allowed_bars"] = int(allowed[year_positions].sum())
                    geometry_results[trigger_name] = summary
                regime_results[geometry.name] = geometry_results
            year_results[regime_name] = regime_results
        results[str(year)] = year_results

    payload = {
        "title": "BTCUSDT — causal macro regimes and asymmetric swing probe",
        "status": "Exploratory VAL diagnostic; TEST rows excluded at parquet scan",
        "data": {
            "source": str(PRICE_PATH.relative_to(ROOT)),
            "loaded_rows_before_2024_cutoff": int(len(frame)),
            "first_timestamp": index.min().isoformat(),
            "last_timestamp": index.max().isoformat(),
            "test_cutoff_exclusive": DATA_CUTOFF.isoformat(),
            "gap_edges": gap_count,
            "gap_policy": "censor open trade at first missing 5m interval; do not score it",
        },
        "execution_contract": {
            "signal_time": "close[t]",
            "entry": "open[t+1]",
            "one_position": True,
            "same_bar_stop_and_target": "STOP first",
            "stop_gap_fill": "worse of stop price and bar open",
            "target_fill": "target price",
            "timeout_exit": "open after the final horizon bar",
            "timeout_beyond_year_end": "censored; no following-year bars used",
            "fees_round_trip": {"0.5pct": RT_FEES[0], "0.2pct": RT_FEES[1]},
            "slippage_per_fill": SLIPPAGE_PER_SIDE,
            "index_100": "compounded diagnostic index; not a change to ADAN sizing",
            "trailing_stop": (
                "initial -3%; after a completed 1h close is >= entry +3%, "
                "ratchet to 3% below the highest post-entry completed 1h close"
            ),
        },
        "regimes": {
            "R_NONE": "always allowed",
            "R_EMA200_4H": "completed 4h close > EMA200_4h",
            "R_EMA50_1D": "completed 1d close > EMA50_1d",
            "R_CROSS_1D": "EMA20_1d > EMA50_1d on completed daily candles",
        },
        "geometries": {
            "G1_TP15_SL25_48H": {"tp_pct": 0.015, "sl_pct": 0.025, "horizon_bars": 576},
            "G2_TP6_SL3_10D": {"tp_pct": 0.06, "sl_pct": 0.03, "horizon_bars": 2880},
            "G3_TRAIL3_14D": {
                "tp_pct": None, "initial_sl_pct": 0.03,
                "trail_pct": 0.03, "trail_activation_pct": 0.03,
                "horizon_bars": 4032,
            },
        },
        "triggers": {
            "PERIODIC_4H": "decision close at 00/04/08/12/16/20 UTC; enter only when flat and regime allowed",
            "BREAKOUT_4H": "completed 4h close > highest high of prior 24 complete 4h bars",
        },
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "swing_macro_probe.json"
    md_path = output_dir / "swing_macro_probe.md"
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8"
    )

    headers = [
        "Année", "Régime", "Géométrie", "Déclencheur", "Trades",
        "Exposition %", "Win %", "Gain moy. %", "Perte moy. %",
        "EV 0,5 % RT", "EV 0,2 % RT", "Index 0,5 %", "DD 0,5 %", "DD 0,2 %",
        "Censurés gap", "Censurés année",
    ]
    lines = [
        "# Swing macro probe — BTCUSDT",
        "",
        "> Diagnostic exploratoire, SPOT long-only, années évaluées séparément. "
        "Aucune donnée à partir du 2024-01-01 n'est incluse.",
        "",
        "Les bougies 4h/1d ne sont disponibles qu'à leur clôture; les EMA et "
        "cassures n'utilisent que des barres complètes. Entrée à l'open suivant, "
        "une position à la fois, STOP prioritaire si stop et TP sont touchés dans "
        "la même bougie. Le timeout utilise l'open suivant la dernière bougie "
        "d'horizon; une sortie qui nécessiterait l'année suivante est censurée.",
        "",
        "Frais RT: 0,5 % et 0,2 %; slippage: 2 bps par fill. L'index de 100 $ est "
        "un indice composé de comparaison et ne modifie pas le sizing ADAN.",
        "",
        "## Résultats par année, régime, géométrie et déclencheur",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for year, year_results in results.items():
        for regime_name, regime_results in year_results.items():
            for geometry_name, geometry_results in regime_results.items():
                for trigger_name, stats in geometry_results.items():
                    def fmt(key, precision=2):
                        value = stats.get(key)
                        return "—" if value is None else f"{value:.{precision}f}"
                    lines.append("| " + " | ".join([
                        year, regime_name, geometry_name, trigger_name,
                        str(stats["trades_executed"]),
                        fmt("exposure_pct"), fmt("win_rate_0_5pct_pct"),
                        fmt("mean_win_0_5pct_pct"), fmt("mean_loss_0_5pct_pct"),
                        fmt("EV_net_0_5pct_rt_pct"), fmt("EV_net_0_2pct_rt_pct"),
                        fmt("return_index_100_0_5pct"),
                        fmt("max_drawdown_0_5pct_pct"),
                        fmt("max_drawdown_0_2pct_pct"), str(stats["censored_gap"]),
                        str(stats["censored_year_end"]),
                    ]) + " |")
    lines.extend([
        "",
        "Les trades censurés ne sont pas inclus dans le win rate, l'EV ni l'index. "
        "« Gain/perte moyen » se base sur les rendements nets après frais RT à 0,5 %.",
        "",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    print(json.dumps({
        "years": list(payload["results"]),
        "regimes": list(payload["regimes"]),
        "geometries": list(payload["geometries"]),
        "triggers": list(payload["triggers"]),
        "data_rows": payload["data"]["loaded_rows_before_2024_cutoff"],
        "gap_edges": payload["data"]["gap_edges"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
