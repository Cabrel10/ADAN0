#!/usr/bin/env python
"""Evaluate BTC/DOGE PPO, asymmetric baseline, and HOLD on VAL 2022/2023."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT / "src/adan_trading_bot/environment/clock_1h_72h_env.py"
BASELINE_PATH = ROOT / "scripts/validation/check_72h_asym_baseline.py"
ASSET_PATHS = {
    "BTCUSDT": ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
    "DOGEUSDT": ROOT / "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet",
}
VAL_START = pd.Timestamp("2021-08-01")
VAL_END = pd.Timestamp("2024-01-01")
WAIT, ENTER, HOLD = 0, 1, 2
ACTION_NAMES = ("WAIT", "ENTER", "HOLD", "EXIT")
FEES = {"0_5pct": 0.005, "0_2pct": 0.002}

os.environ["ADAN_CLOCK_1H_72H"] = "1"
os.environ["ADAN_REWARD_PURE"] = "1"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_val_frame(asset: str) -> pd.DataFrame:
    if asset not in ASSET_PATHS:
        raise ValueError(f"Unsupported asset: {asset}")
    dataset = ds.dataset(str(ASSET_PATHS[asset]), format="parquet")
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required.difference(dataset.schema.names)
    if missing:
        raise ValueError(f"{asset} parquet missing columns: {sorted(missing)}")
    table = dataset.to_table(
        columns=sorted(required),
        filter=(
            (ds.field("timestamp") >= VAL_START.to_pydatetime())
            & (ds.field("timestamp") < VAL_END.to_pydatetime())
        ),
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(f"{asset} VAL timestamp did not decode as DatetimeIndex")
    frame = frame.sort_index()
    if frame.empty or frame.index.max() >= VAL_END:
        raise ValueError("VAL scan is empty or crossed the exclusive 2024 cutoff")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("VAL timestamps must be unique and increasing")
    return frame


def _new_vec_env(env_class, asset: str, fee_rt: float,
                 s1_scores_path: Path | None = None):
    from stable_baselines3.common.vec_env import DummyVecEnv

    return DummyVecEnv([
        lambda: env_class(
            split="val", asset=asset, fee_rt=fee_rt,
            s1_scores_path=s1_scores_path,
        )
    ])


def _year_start(index: pd.DatetimeIndex, decisions: np.ndarray, year: int) -> int:
    year_start = pd.Timestamp(f"{year}-01-01")
    positions = decisions[(index[decisions] >= year_start)]
    positions = positions[
        index[positions] + pd.Timedelta(minutes=5)
        < pd.Timestamp(f"{year+1}-01-01")
    ]
    if not len(positions):
        raise ValueError(f"No closed-hour decision bars for VAL {year}")
    return int(positions[0])


def _run_policy(
    vec_env,
    *,
    year: int,
    policy,
    initial_capital: float,
    preserve_equity: bool = False,
) -> dict:
    index = vec_env.get_attr("index")[0]
    decisions = vec_env.get_attr("decision_positions")[0]
    year_end = pd.Timestamp(f"{year+1}-01-01")
    start_pos = _year_start(index, decisions, year)
    equity_start = initial_capital if not preserve_equity else float(
        vec_env.get_attr("equity")[0]
    )
    trade_pnls: list[float] = []
    trade_returns: list[float] = []
    exit_reasons: dict[str, int] = {}
    action_counts = {name: 0 for name in ACTION_NAMES}
    entries = 0
    segments = 0
    censored_gaps = 0
    stopped_by_kill_switch = False
    exposure_bars = 0
    equity_curve = [equity_start]
    obs, _ = vec_env.env_method(
        "reset",
        options={"start_pos": start_pos, "preserve_equity": preserve_equity},
    )[0]
    segments += 1
    done = False

    while not done:
        mask = vec_env.env_method("action_masks")[0]
        action = int(policy(obs, mask))
        action_counts[ACTION_NAMES[action]] += 1
        obs, _, terminated, truncated, info = vec_env.env_method("step", action)[0]
        exposure_bars += int(info.get("exposure_bars", 0))
        if info.get("entry_status") == "entered":
            entries += 1
        if "exit_delta_equity" in info:
            pnl = float(info["exit_delta_equity"])
            trade_pnls.append(pnl)
            reason = str(info.get("exit_reason", "UNKNOWN"))
            if reason == "AGENT_EXIT":
                reason = "EXIT_PPO"
            exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        if "trade_net_return" in info:
            trade_returns.append(float(info["trade_net_return"]))
        equity_curve.append(float(info["equity"]))
        if info.get("censored_gap"):
            censored_gaps += 1
        if info.get("kill_switch"):
            stopped_by_kill_switch = True
        if terminated:
            done = True
        elif truncated:
            cursor = int(vec_env.get_attr("_cursor")[0])
            if index[cursor] + pd.Timedelta(minutes=5) >= year_end:
                done = True
            else:
                next_positions = decisions[decisions >= cursor]
                next_positions = next_positions[
                    index[next_positions] + pd.Timedelta(minutes=5) < year_end
                ]
                if not len(next_positions):
                    done = True
                else:
                    obs, _ = vec_env.env_method(
                        "reset",
                        options={
                            "start_pos": int(next_positions[0]),
                            "preserve_equity": True,
                        },
                    )[0]
                    segments += 1

    equity_end = float(vec_env.get_attr("equity")[0])
    returns = np.asarray(trade_returns, dtype=float)
    year_bars = int(
        (year_end - pd.Timestamp(f"{year}-01-01")) / pd.Timedelta(minutes=5)
    )
    peaks = np.maximum.accumulate(np.asarray(equity_curve, dtype=float))
    drawdown = np.asarray(equity_curve, dtype=float) / peaks - 1.0
    total_actions = sum(action_counts.values())
    return {
        "year": year,
        "initial_equity": equity_start,
        "ending_equity": equity_end,
        "net_pnl": equity_end - equity_start,
        "return_pct": (equity_end / equity_start - 1.0) * 100.0,
        "entries": entries,
        "closed_trades": len(trade_pnls),
        "exposure_pct": exposure_bars / year_bars * 100.0,
        "win_rate_pct": float(np.mean(returns > 0) * 100.0) if returns.size else None,
        "mean_gain_pct": (
            float(returns[returns > 0].mean() * 100.0)
            if np.any(returns > 0) else None
        ),
        "mean_loss_pct": (
            float(returns[returns <= 0].mean() * 100.0)
            if np.any(returns <= 0) else None
        ),
        "ev_net_per_trade_pct": float(returns.mean() * 100.0) if returns.size else None,
        "mean_pnl_per_closed_trade": (
            float(np.mean(trade_pnls)) if trade_pnls else None
        ),
        "max_drawdown_realized_pct": float(drawdown.min() * 100.0),
        "exit_reasons": exit_reasons,
        "action_counts": action_counts,
        "action_percentages_pct": {
            name: action_counts[name] / total_actions * 100.0
            if total_actions else 0.0
            for name in ACTION_NAMES
        },
        "censored_gaps": censored_gaps,
        "market_segments": segments,
        "stopped_by_kill_switch": stopped_by_kill_switch,
        "reached_year_end": (
            index[min(int(vec_env.get_attr("_cursor")[0]), len(index) - 1)]
            + pd.Timedelta(minutes=5) >= year_end
        ),
        "end_timestamp": str(index[min(
            int(vec_env.get_attr("_cursor")[0]), len(index) - 1
        )]),
    }


def _fixed_notional_metrics(result: dict, fee_label: str, year: int) -> dict:
    trades = result["trades"]
    returns = (
        trades[f"net_{fee_label}"].to_numpy(dtype=float)
        if len(trades) else np.asarray([], dtype=float)
    )
    equity_curve = np.concatenate(([1.0], np.cumprod(1.0 + returns)))
    drawdown = equity_curve / np.maximum.accumulate(equity_curve) - 1.0
    winners = returns[returns > 0]
    losers = returns[returns <= 0]
    year_bars = int(
        (pd.Timestamp(f"{year+1}-01-01") - pd.Timestamp(f"{year}-01-01"))
        / pd.Timedelta(minutes=5)
    )
    reasons = (
        {str(key): int(value) for key, value in trades["reason"].value_counts().items()}
        if len(trades) else {}
    )
    return {
        "trades": len(trades),
        "exposure_pct": (
            float(trades["bars_held"].sum() / year_bars * 100.0)
            if len(trades) else 0.0
        ),
        "win_rate_pct": float(np.mean(returns > 0) * 100.0) if returns.size else None,
        "mean_gain_pct": float(winners.mean() * 100.0) if winners.size else None,
        "mean_loss_pct": float(losers.mean() * 100.0) if losers.size else None,
        "ev_net_per_trade_pct": float(returns.mean() * 100.0) if returns.size else None,
        "compounded_return_pct": float((equity_curve[-1] - 1.0) * 100.0),
        "max_drawdown_realized_pct": float(drawdown.min() * 100.0),
        "exit_reasons": reasons,
        "skipped_while_open": result["skipped_while_open"],
        "censored_gap": result["censored_gap"],
        "censored_year_end": result["censored_year_end"],
    }


def _write_markdown(output: Path, payload: dict) -> None:
    lines = [
        f"# {payload['data']['asset']} PPO 1h / 72h — VAL",
        "",
        f"VAL rows: `{payload['data']['first_loaded_timestamp']}` through "
        f"`{payload['data']['last_loaded_timestamp']}`; exclusive cutoff "
        f"`{payload['data']['exclusive_cutoff']}`.",
        "",
        "Drawdown is realized-equity drawdown (not marked-to-market). Exposure "
        "is 5m occupied bars divided by all calendar 5m bars in the year.",
        "",
        "| Year | Fee RT | Policy | Trades | Exposure % | Win % | Mean gain % | "
        "Mean loss % | Total return % | EV/trade % | Max DD % | Exit counts | "
        "Actions WAIT/ENTER/HOLD/EXIT |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for fee_label, fee_rt in FEES.items():
        for year, rows in payload["results_by_fee"][fee_label].items():
            for policy in ("ppo", "asymmetric_baseline_policy", "hold"):
                row = rows[policy]
                counts = row["exit_reasons"]
                action = row["action_counts"]
                lines.append(
                    f"| {year} | {fee_rt:.3%} | {policy} | "
                    f"{row['closed_trades']} | {row['exposure_pct']:.4f} | "
                    f"{row['win_rate_pct'] if row['win_rate_pct'] is not None else '—'} | "
                    f"{row['mean_gain_pct'] if row['mean_gain_pct'] is not None else '—'} | "
                    f"{row['mean_loss_pct'] if row['mean_loss_pct'] is not None else '—'} | "
                    f"{row['return_pct']:.4f} | "
                    f"{row['ev_net_per_trade_pct'] if row['ev_net_per_trade_pct'] is not None else '—'} | "
                    f"{row['max_drawdown_realized_pct']:.4f} | `{counts}` | `{action}` |"
                )
            fixed = rows["asymmetric_baseline_fixed_notional"]
            lines.append(
                f"| {year} | {fee_rt:.3%} | baseline_fixed_notional | "
                f"{fixed['trades']} | {fixed['exposure_pct']:.4f} | "
                f"{fixed['win_rate_pct'] if fixed['win_rate_pct'] is not None else '—'} | "
                f"{fixed['mean_gain_pct'] if fixed['mean_gain_pct'] is not None else '—'} | "
                f"{fixed['mean_loss_pct'] if fixed['mean_loss_pct'] is not None else '—'} | "
                f"{fixed['compounded_return_pct']:.4f} | "
                f"{fixed['ev_net_per_trade_pct'] if fixed['ev_net_per_trade_pct'] is not None else '—'} | "
                f"{fixed['max_drawdown_realized_pct']:.4f} | `{fixed['exit_reasons']}` | — |"
            )
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=tuple(ASSET_PATHS), default="BTCUSDT")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--vecnormalize", type=Path)
    parser.add_argument("--s1-scores", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    slug = args.asset.removesuffix("USDT").lower()
    model_dir = ROOT / (
        "models/ppo_1h_72h_v1" if args.asset == "BTCUSDT"
        else f"models/ppo_1h_72h_{slug}_v1"
    )
    args.model = args.model or model_dir / "ppo_1h_72h_final.zip"
    args.vecnormalize = args.vecnormalize or model_dir / "vecnormalize.pkl"
    args.output = args.output or (
        ROOT / "reports/adan_event_research/ppo_1h_72h_val.json"
        if args.asset == "BTCUSDT"
        else ROOT / f"reports/adan_event_research/ppo_1h_72h_{slug}_val.json"
    )
    if not args.model.is_file() or not args.vecnormalize.is_file():
        parser.error("Provide an existing trained model and VecNormalize file")

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import VecNormalize

    env_module = _load_module("clock_1h_72h_eval", ENV_PATH)
    baseline = _load_module("baseline_72h_eval", BASELINE_PATH)
    frame = _load_val_frame(args.asset)
    if frame.index.max() >= VAL_END:
        raise ValueError("Loaded rows include data outside the VAL cutoff")
    atr = baseline.map_closed_hourly_atr(frame)
    model = MaskablePPO.load(str(args.model), device="cpu")
    results_by_fee = {}

    def always_enter(obs, mask):
        del obs
        return ENTER if mask[ENTER] else HOLD

    def always_hold(obs, mask):
        del obs
        return HOLD if mask[HOLD] else WAIT

    for fee_label, fee_rt in FEES.items():
        base_vec = _new_vec_env(
            env_module.Clock1h72hEnv, args.asset, fee_rt, args.s1_scores
        )
        vec = VecNormalize.load(str(args.vecnormalize), base_vec)
        vec.training = False
        vec.norm_reward = False
        initial_capital = float(vec.get_attr("initial_capital")[0])

        def predict(obs, mask):
            batched = {key: value[np.newaxis, :] for key, value in obs.items()}
            normalized = vec.normalize_obs(batched)
            action, _ = model.predict(
                normalized,
                deterministic=True,
                action_masks=np.asarray(mask, dtype=bool)[np.newaxis, :],
            )
            return int(action[0])

        yearly = {}
        try:
            for year in (2022, 2023):
                yearly_rows = {}
                for name, policy in (
                    ("ppo", predict),
                    ("asymmetric_baseline_policy", always_enter),
                    ("hold", always_hold),
                ):
                    yearly_rows[name] = _run_policy(
                        vec,
                        year=year,
                        policy=policy,
                        initial_capital=initial_capital,
                    )
                fixed = baseline.simulate_year(frame, year, atr)
                yearly_rows["asymmetric_baseline_fixed_notional"] = (
                    _fixed_notional_metrics(fixed, fee_label, year)
                )
                yearly[str(year)] = yearly_rows
        finally:
            vec.close()
        results_by_fee[fee_label] = yearly

    payload = {
        "schema": f"{args.asset}_PPO_1H_72H_VAL_v2",
        "data": {
            "asset": args.asset,
            "split": "VAL 2022-01-01 through 2023-12-31",
            "source": str(ASSET_PATHS[args.asset].relative_to(ROOT)),
            "first_loaded_timestamp": frame.index.min().isoformat(),
            "last_loaded_timestamp": frame.index.max().isoformat(),
            "exclusive_cutoff": VAL_END.isoformat(),
            "rows_loaded": len(frame),
            "model": str(args.model),
            "vecnormalize": str(args.vecnormalize),
            "s1_scores": str(args.s1_scores) if args.s1_scores else None,
        },
        "comparison": (
            "PPO and always-enter baseline use matching simulated sizing, "
            "barriers, fees, and slippage for each fee scenario; HOLD stays flat. "
            "Fixed-notional baseline compounds one unit of notional per trade. "
            "Max drawdown is realized-only; no mark-to-market exposure is included."
        ),
        "fees_round_trip": FEES,
        "results_by_fee": results_by_fee,
        "results_by_year": results_by_fee["0_5pct"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    _write_markdown(args.output, payload)
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
