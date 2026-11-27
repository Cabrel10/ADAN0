#!/usr/bin/env python
"""Causal 72h ATR/TP/SL/BE baseline on local TRAIN data."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


ROOT = Path(__file__).resolve().parents[2]
PRICE_PATH = ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet"
ASSET_PATHS = {
    "BTCUSDT": PRICE_PATH,
    "DOGEUSDT": ROOT / "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet",
}
REPORT_DIR = ROOT / "reports/adan_event_research"
WARMUP_START = dt.datetime(2017, 9, 1)
TRAIN_START = pd.Timestamp("2018-01-01")
TRAIN_END = dt.datetime(2022, 1, 1)
BAR = pd.Timedelta(minutes=5)
BAR_NS = int(BAR.value)
HORIZON_BARS = 72 * 12
ATR_PERIOD_HOURS = 14
SL_ATR_MULTIPLIER = 1.5
SL_MIN = 0.017
SL_MAX = 0.025
TP_R_MULTIPLE = 2.0
BE_TRIGGER_R = 1.0
BE_STOP_RETURN = 0.006
FEES_RT = (0.005, 0.002)
SLIPPAGE_PER_FILL = 0.0002
YEARS = (2018, 2019, 2020, 2021)


def load_train_data(path: Path = PRICE_PATH) -> pd.DataFrame:
    dataset = ds.dataset(str(path), format="parquet")
    needed = {"timestamp", "open", "high", "low", "close"}
    missing = needed.difference(dataset.schema.names)
    if missing:
        raise ValueError(f"Market parquet missing required columns: {sorted(missing)}")
    table = dataset.to_table(
        columns=sorted(needed),
        filter=(
            (ds.field("timestamp") >= WARMUP_START)
            & (ds.field("timestamp") < TRAIN_END)
        ),
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("Market timestamp did not decode as DatetimeIndex")
    frame = frame.sort_index()
    if frame.empty or frame.index.max() >= pd.Timestamp(TRAIN_END):
        raise ValueError("Market scan crossed the exclusive 2022-01-01 cutoff")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Market 5m timestamps must be unique and increasing")
    return frame


def completed_hourly_atr(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.resample("1h", label="left", closed="left")
    hourly = grouped.agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    })
    counts = grouped["close"].count()
    hourly["complete"] = counts == 12
    for column in ("open", "high", "low", "close"):
        hourly.loc[~hourly["complete"], column] = np.nan
    previous_close = hourly["close"].shift(1)
    true_range = pd.concat([
        hourly["high"] - hourly["low"],
        (hourly["high"] - previous_close).abs(),
        (hourly["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    hourly["atr_1h"] = true_range.ewm(
        alpha=1.0 / ATR_PERIOD_HOURS,
        adjust=False,
        min_periods=ATR_PERIOD_HOURS,
    ).mean()
    hourly["atr_fraction"] = hourly["atr_1h"] / hourly["close"]
    hourly["available_at"] = hourly.index + pd.Timedelta(hours=1)
    return hourly


def map_closed_hourly_atr(frame: pd.DataFrame) -> np.ndarray:
    hourly = completed_hourly_atr(frame)
    decision_times = frame.index + BAR
    available = hourly.loc[hourly["complete"], "atr_fraction"]
    available.index = hourly.loc[hourly["complete"], "available_at"]
    return available.reindex(decision_times, method="ffill").to_numpy(dtype=float)


def sl_fraction(atr_fraction: float) -> float:
    if not np.isfinite(atr_fraction) or atr_fraction <= 0:
        raise ValueError("ATR fraction must be finite and positive")
    return float(np.clip(SL_ATR_MULTIPLIER * atr_fraction, SL_MIN, SL_MAX))


def fee_adjusted_return(
    entry: float, exit_price: float, fee_rt: float,
    slippage_per_fill: float = SLIPPAGE_PER_FILL,
) -> float:
    side_fee = fee_rt / 2.0
    buy = entry * (1.0 + slippage_per_fill) * (1.0 + side_fee)
    sell = exit_price * (1.0 - slippage_per_fill) * (1.0 - side_fee)
    return float(sell / buy - 1.0)


def simulate_year(
    frame: pd.DataFrame,
    year: int,
    atr_by_bar: np.ndarray | None = None,
) -> dict:
    index = frame.index
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    if atr_by_bar is None:
        atr_by_bar = map_closed_hourly_atr(frame)
    if len(atr_by_bar) != len(index):
        raise ValueError("ATR array must align with 5m bars")

    index_ns = index.as_unit("ns").asi8
    gap_edges = np.diff(index_ns) != BAR_NS
    decision_times = index + BAR
    hourly_decisions = np.flatnonzero(
        (decision_times.minute == 0) & np.isfinite(atr_by_bar)
    )
    start = int(np.searchsorted(index_ns, pd.Timestamp(f"{year}-01-01").value))
    end = int(np.searchsorted(index_ns, pd.Timestamp(f"{year + 1}-01-01").value))
    signals = hourly_decisions[
        (hourly_decisions >= start) & (hourly_decisions < end)
    ]

    trades = []
    censored_gap = 0
    censored_year_end = 0
    skipped_while_open = 0
    last_exit_pos = start - 1
    for signal_pos in signals:
        entry_pos = int(signal_pos) + 1
        if entry_pos <= last_exit_pos:
            skipped_while_open += 1
            continue
        if entry_pos >= end or entry_pos >= len(index):
            censored_year_end += 1
            last_exit_pos = end - 1
            continue
        if gap_edges[signal_pos]:
            censored_gap += 1
            last_exit_pos = entry_pos
            continue

        entry = float(open_[entry_pos])
        distance = sl_fraction(float(atr_by_bar[signal_pos]))
        initial_stop = entry * (1.0 - distance)
        target = entry * (1.0 + TP_R_MULTIPLE * distance)
        stop = initial_stop
        be_active = False
        path_end = min(entry_pos + HORIZON_BARS, end)
        exited = False
        censored = False

        for bar_pos in range(entry_pos, path_end):
            if bar_pos > entry_pos and gap_edges[bar_pos - 1]:
                censored_gap += 1
                last_exit_pos = bar_pos
                censored = True
                break

            stop_hit = low[bar_pos] <= stop
            target_hit = high[bar_pos] >= target
            if stop_hit or target_hit:
                if stop_hit:
                    exit_price = min(stop, float(open_[bar_pos]))
                    reason = "BREAK_EVEN" if be_active else "STOP"
                else:
                    exit_price = target
                    reason = "TARGET"
                exit_time = index[bar_pos] + BAR
                trades.append({
                    "signal_time": decision_times[signal_pos],
                    "entry_time": index[entry_pos],
                    "exit_time": exit_time,
                    "entry_price": entry,
                    "exit_price": exit_price,
                    "sl_fraction": distance,
                    "tp_fraction": TP_R_MULTIPLE * distance,
                    "reason": reason,
                    "bars_held": int(bar_pos - entry_pos + 1),
                })
                last_exit_pos = bar_pos
                exited = True
                break

            if not be_active and close[bar_pos] >= entry * (
                1.0 + BE_TRIGGER_R * distance
            ):
                be_active = True
                stop = max(stop, entry * (1.0 + BE_STOP_RETURN))

        if exited or censored:
            continue
        timeout_pos = entry_pos + HORIZON_BARS
        if timeout_pos >= end or timeout_pos >= len(index):
            censored_year_end += 1
            last_exit_pos = end - 1
            continue
        if gap_edges[timeout_pos - 1]:
            censored_gap += 1
            last_exit_pos = timeout_pos
            continue
        trades.append({
            "signal_time": decision_times[signal_pos],
            "entry_time": index[entry_pos],
            "exit_time": index[timeout_pos],
            "entry_price": entry,
            "exit_price": float(open_[timeout_pos]),
            "sl_fraction": distance,
            "tp_fraction": TP_R_MULTIPLE * distance,
            "reason": "TIMEOUT",
            "bars_held": HORIZON_BARS,
        })
        last_exit_pos = timeout_pos

    trade_frame = pd.DataFrame(trades)
    if not trade_frame.empty:
        for fee, label in ((FEES_RT[0], "0_5pct"), (FEES_RT[1], "0_2pct")):
            trade_frame[f"net_{label}"] = [
                fee_adjusted_return(entry, exit_price, fee)
                for entry, exit_price in zip(
                    trade_frame["entry_price"], trade_frame["exit_price"]
                )
            ]
    return {
        "year": year,
        "trades": trade_frame,
        "signals": int(len(signals)),
        "skipped_while_open": skipped_while_open,
        "censored_gap": censored_gap,
        "censored_year_end": censored_year_end,
    }


def summarize_year(result: dict) -> dict:
    trades = result["trades"]
    year = int(result["year"])
    year_bars = int(
        (pd.Timestamp(f"{year+1}-01-01") - pd.Timestamp(f"{year}-01-01")) / BAR
    )
    output = {
        "signals": result["signals"],
        "trades_executed": int(len(trades)),
        "skipped_while_open": result["skipped_while_open"],
        "censored_gap": result["censored_gap"],
        "censored_year_end": result["censored_year_end"],
        "target_count": int((trades["reason"] == "TARGET").sum()) if len(trades) else 0,
        "stop_count": int((trades["reason"] == "STOP").sum()) if len(trades) else 0,
        "break_even_count": int((trades["reason"] == "BREAK_EVEN").sum()) if len(trades) else 0,
        "timeout_count": int((trades["reason"] == "TIMEOUT").sum()) if len(trades) else 0,
        "sl_fraction_mean_pct": (
            float(trades["sl_fraction"].mean() * 100.0) if len(trades) else None
        ),
        "exposure_pct": (
            float(trades["bars_held"].sum() / year_bars * 100.0)
            if len(trades) else 0.0
        ),
    }
    for label in ("0_5pct", "0_2pct"):
        returns = trades[f"net_{label}"].to_numpy(dtype=float) if len(trades) else np.array([])
        winners = returns[returns > 0]
        losers = returns[returns <= 0]
        equity_path = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
        peaks = np.maximum.accumulate(equity_path)
        drawdown = equity_path / peaks - 1.0
        output[f"win_rate_{label}_pct"] = (
            float((returns > 0).mean() * 100.0) if len(returns) else None
        )
        output[f"break_even_rate_{label}_pct"] = (
            float((trades["reason"] == "BREAK_EVEN").mean() * 100.0)
            if len(trades) else None
        )
        output[f"mean_gain_{label}_pct"] = (
            float(winners.mean() * 100.0) if winners.size else None
        )
        output[f"mean_loss_{label}_pct"] = (
            float(losers.mean() * 100.0) if losers.size else None
        )
        output[f"EV_net_{label}_pct"] = (
            float(returns.mean() * 100.0) if returns.size else None
        )
        output[f"compounded_return_{label}_pct"] = (
            float((equity_path[-1] - 1.0) * 100.0) if returns.size else None
        )
        output[f"max_drawdown_{label}_pct"] = (
            float(drawdown.min() * 100.0) if returns.size else None
        )
    return output


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def run(asset: str = "BTCUSDT") -> dict:
    if asset not in ASSET_PATHS:
        raise ValueError(f"Unsupported asset: {asset}")
    price_path = ASSET_PATHS[asset]
    asset_slug = asset.removesuffix("USDT").lower()
    frame = load_train_data(price_path)
    atr_by_bar = map_closed_hourly_atr(frame)
    results = {}
    for year in YEARS:
        result = simulate_year(frame, year, atr_by_bar)
        summary = summarize_year(result)
        year_start = pd.Timestamp(f"{year}-01-01")
        year_end = pd.Timestamp(f"{year + 1}-01-01")
        year_rows = frame.loc[(frame.index >= year_start) & (frame.index < year_end)]
        summary["data_coverage"] = {
            "available": not year_rows.empty,
            "first_timestamp": year_rows.index.min().isoformat() if not year_rows.empty else None,
            "last_timestamp": year_rows.index.max().isoformat() if not year_rows.empty else None,
            "complete_calendar_year": (
                not year_rows.empty
                and year_rows.index.min() <= year_start
                and year_rows.index.max() >= year_end - BAR
            ),
        }
        summary["exit_reasons"] = {
            str(k): int(v)
            for k, v in result["trades"]["reason"].value_counts().items()
        } if len(result["trades"]) else {}
        results[str(year)] = summary

    payload = {
        "title": f"{asset} 72h asymmetric ATR baseline",
        "status": "TRAIN only; no rows dated 2022 or later loaded",
        "data": {
            "asset": asset,
            "source": str(price_path.relative_to(ROOT)),
            "warmup_start": WARMUP_START.isoformat(),
            "train_start": TRAIN_START.isoformat(),
            "train_end_exclusive": pd.Timestamp(TRAIN_END).isoformat(),
            "first_loaded_timestamp": frame.index.min().isoformat(),
            "last_loaded_timestamp": frame.index.max().isoformat(),
            "rows_loaded": int(len(frame)),
            "years_available": sorted(map(int, frame.index.year.unique())),
            "gap_edges": int(np.sum(np.diff(frame.index.as_unit("ns").asi8) != BAR_NS)),
        },
        "rules": {
            "signal": "each completed 1h close with finite ATR_1h",
            "entry": "next 5m bar open",
            "sl": "clip(1.5 * ATR_1h / completed_1h_close, 1.7%, 2.5%)",
            "tp": "2.0 * SL distance",
            "break_even": (
                "after a completed 5m close reaches entry + 1.0 * SL, "
                "raise the stop to entry +0.6%; effective starting next bar"
            ),
            "horizon": "maximum 864 5m bars (72h), timeout at next open",
            "same_bar_stop_and_target": "STOP first",
            "gap_policy": "censor unresolved trade at first missing 5m interval",
            "year_boundary": "censor unresolved trades; no next-year bars used",
            "fees_round_trip": {"0.5pct": FEES_RT[0], "0.2pct": FEES_RT[1]},
            "slippage_per_fill": SLIPPAGE_PER_FILL,
            "max_positions": 1,
        },
        "results_by_year": results,
    }
    report_dir = REPORT_DIR
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"72h_asym_baseline_{asset_slug}.json"
    md_path = report_dir / f"72h_asym_baseline_{asset_slug}.md"
    json_path.write_text(
        json.dumps(_json_safe(payload), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    headers = [
        "Année", "Couverture", "Trades", "Exposition %", "Win % 0,5%",
        "Gain moy. 0,5%", "Perte moy. 0,5%", "EV 0,5%", "Rend. composé 0,5%",
        "Max DD 0,5%", "Win % 0,2%", "Gain moy. 0,2%", "Perte moy. 0,2%",
        "EV 0,2%", "Rend. composé 0,2%", "Max DD 0,2%", "Sorties",
    ]
    lines = [
        f"# Baseline asymétrique {asset} — horizon maximal 72h",
        "",
        "> TRAIN au plus tard au 2021-12-31; aucune barre datée de 2022 ou après n'a été chargée.",
        "",
        "Signal à chaque clôture 1h complète, entrée à l'open 5m suivant; une seule position. "
        "SL = clip(1,5 × ATR_1h, 1,7 %, 2,5 %), TP = 2 × SL; BE à +1R en clôture 5m, "
        "stop à +0,6 % appliqué à partir de la barre suivante. Horizon 72h; stop prioritaire.",
        "",
        "Gain/perte moyens et win rate sont calculés nets de frais RT et slippage. "
        "Les trades censurés ne sont pas inclus. Le rendement composé et le Max DD "
        "sont des séries diagnostiques à notionnel fixe 1×, pas l'equity de compte "
        "avec sizing Micro.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for year, row in results.items():
        def fmt(key):
            value = row.get(key)
            return "—" if value is None else f"{value:.3f}"
        coverage = row["data_coverage"]
        coverage_text = (
            f"{coverage['first_timestamp'][:10]}–{coverage['last_timestamp'][:10]}"
            if coverage["available"] else "absente"
        )
        lines.append("| " + " | ".join([
            year, coverage_text, str(row["trades_executed"]), fmt("exposure_pct"),
            fmt("win_rate_0_5pct_pct"), fmt("mean_gain_0_5pct_pct"),
            fmt("mean_loss_0_5pct_pct"), fmt("EV_net_0_5pct_pct"),
            fmt("compounded_return_0_5pct_pct"), fmt("max_drawdown_0_5pct_pct"),
            fmt("win_rate_0_2pct_pct"), fmt("mean_gain_0_2pct_pct"),
            fmt("mean_loss_0_2pct_pct"), fmt("EV_net_0_2pct_pct"),
            fmt("compounded_return_0_2pct_pct"), fmt("max_drawdown_0_2pct_pct"),
            str(row["exit_reasons"]),
        ]) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=tuple(ASSET_PATHS), default="BTCUSDT")
    args = parser.parse_args()
    report = run(args.asset)
    print(json.dumps({
        "data": report["data"],
        "results_by_year": report["results_by_year"],
    }, indent=2, ensure_ascii=False))
