"""Opt-in 1h-decision environment with 5m execution barriers and 72h cap."""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml
from gymnasium import spaces


ROOT = Path(__file__).resolve().parents[3]
ASSET_PATHS = {
    "BTCUSDT": ROOT / "data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet",
    "DOGEUSDT": ROOT / "data/processed/DOGEUSDT_binance/DOGEUSDT_5m_featured.parquet",
}
BTC_PATH = ASSET_PATHS["BTCUSDT"]
BAR = pd.Timedelta(minutes=5)
BAR_NS = int(BAR.value)
TRAIN_START = pd.Timestamp("2018-01-01")
TRAIN_END = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2024-01-01")
WARMUP_START = pd.Timestamp("2017-09-01")
VAL_WARMUP_START = pd.Timestamp("2021-08-01")
HORIZON_BARS = 72 * 12
MIN_HOLD_BARS = 4 * 12
RT_FEE = 0.005
SLIPPAGE_PER_FILL = 0.0002
BE_TRIGGER_R = 1.0
BE_STOP_RETURN = 0.006
ATR_PERIOD = 14
SL_MULTIPLIER = 1.5
SL_MIN = 0.017
SL_MAX = 0.025
TP_R_MULTIPLE = 2.0

WAIT, ENTER, HOLD, EXIT = range(4)


def _read_market_frame(
    split: str, path: Path | None = None, asset: str = "BTCUSDT"
) -> pd.DataFrame:
    if asset not in ASSET_PATHS:
        raise ValueError(f"Unsupported asset: {asset}")
    path = path or ASSET_PATHS[asset]
    if split == "train":
        start, end = WARMUP_START, TRAIN_END
    elif split == "val":
        start, end = VAL_WARMUP_START, VAL_END
    else:
        raise ValueError(f"Unsupported data split: {split}")
    dataset = ds.dataset(str(path), format="parquet")
    columns = {
        "timestamp", "open", "high", "low", "close",
    }
    missing = columns.difference(dataset.schema.names)
    if missing:
        raise ValueError(f"{asset} parquet missing columns: {sorted(missing)}")
    table = dataset.to_table(
        columns=sorted(columns),
        filter=(
            (ds.field("timestamp") >= start.to_pydatetime())
            & (ds.field("timestamp") < end.to_pydatetime())
        ),
    )
    frame = table.to_pandas()
    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(f"{asset} timestamp did not decode as DatetimeIndex")
    frame = frame.sort_index()
    if frame.empty or frame.index.max() >= end:
        raise ValueError(f"{split.upper()} scan crossed {end.date()} cutoff")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{asset} 5m timestamps must be unique and increasing")
    return frame


def _complete_bars(frame: pd.DataFrame, rule: str, expected: int) -> pd.DataFrame:
    grouped = frame.resample(rule, label="left", closed="left")
    bars = grouped.agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    })
    complete = grouped["close"].count() == expected
    for column in ("open", "high", "low", "close"):
        bars.loc[~complete, column] = np.nan
    bars["complete"] = complete
    bars["available_at"] = bars.index + pd.Timedelta(rule)
    return bars


def _map_closed(series: pd.Series, decision_times: pd.DatetimeIndex) -> np.ndarray:
    series = series.dropna().sort_index()
    return series.reindex(decision_times, method="ffill").to_numpy(dtype=float)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, min_periods=period,
                                    adjust=False).mean()
    loss = -change.clip(upper=0).ewm(alpha=1 / period, min_periods=period,
                                    adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _market_features(frame: pd.DataFrame) -> np.ndarray:
    index = frame.index
    decision_times = index + BAR
    h1 = _complete_bars(frame, "1h", 12)
    h4 = _complete_bars(frame, "4h", 48)
    d1 = _complete_bars(frame, "1D", 288)

    h1_close = h1["close"]
    h1_ema20 = h1_close.ewm(span=20, min_periods=20, adjust=False).mean()
    h1_ema50 = h1_close.ewm(span=50, min_periods=50, adjust=False).mean()
    h1_atr = pd.concat([
        h1["high"] - h1["low"],
        (h1["high"] - h1["close"].shift()).abs(),
        (h1["low"] - h1["close"].shift()).abs(),
    ], axis=1).max(axis=1).ewm(
        alpha=1 / ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False
    ).mean()
    h1_rsi = _rsi(h1_close)

    h4_close = h4["close"]
    h4_ema50 = h4_close.ewm(span=50, min_periods=50, adjust=False).mean()
    d1_close = d1["close"]
    d1_ema20 = d1_close.ewm(span=20, min_periods=20, adjust=False).mean()
    d1_ema50 = d1_close.ewm(span=50, min_periods=50, adjust=False).mean()

    def available(values: pd.Series, bars: pd.DataFrame) -> np.ndarray:
        mapped = values.copy()
        mapped.index = bars["available_at"]
        return _map_closed(mapped, decision_times)

    c1 = available(h1_close, h1)
    e20_1 = available(h1_ema20, h1)
    e50_1 = available(h1_ema50, h1)
    atr_1 = available(h1_atr, h1)
    rsi_1 = available(h1_rsi, h1)
    c4 = available(h4_close, h4)
    e50_4 = available(h4_ema50, h4)
    cD = available(d1_close, d1)
    e20_D = available(d1_ema20, d1)
    e50_D = available(d1_ema50, d1)

    ret1 = pd.Series(c1).pct_change().to_numpy()
    ret4 = available(h4_close.pct_change(), h4)
    feature_rows = np.column_stack([
        c1 / e20_1 - 1.0,
        c1 / e50_1 - 1.0,
        rsi_1 / 100.0,
        atr_1 / c1,
        c4 / e50_4 - 1.0,
        cD / e50_D - 1.0,
        e20_D / e50_D - 1.0,
        ret1,
        ret4,
    ])
    feature_rows = np.nan_to_num(
        feature_rows, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    return feature_rows


def _load_tiers() -> tuple[float, list[dict], float]:
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    initial = float(config["sandbox"]["initial_capital"])
    tiers = config["capital_tiers"]
    if not tiers:
        raise ValueError("No capital tiers configured")
    minimum_notional = float(config["trading_rules"]["min_order_value_usdt"])
    return initial, tiers, minimum_notional


def _net_return(entry: float, exit_price: float, fee_rt: float = RT_FEE) -> float:
    side_fee = fee_rt / 2.0
    buy = entry * (1.0 + SLIPPAGE_PER_FILL) * (1.0 + side_fee)
    sell = exit_price * (1.0 - SLIPPAGE_PER_FILL) * (1.0 - side_fee)
    return float(sell / buy - 1.0)


class Clock1h72hEnv(gym.Env):
    """Single-asset paper/backtest env; decisions hourly, fills on 5m bars.

    Requires ADAN_CLOCK_1H_72H=1 to prevent accidental default-path activation.
    Raw reward is exactly the change in realized equity, including simulated
    commission and per-fill slippage.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        frame: pd.DataFrame | None = None,
        *,
        asset: str = "BTCUSDT",
        split: str = "train",
        seed: int | None = None,
        initial_capital: float | None = None,
        fee_rt: float = RT_FEE,
        s1_scores_path: str | Path | None = None,
        require_opt_in: bool = True,
    ):
        super().__init__()
        if require_opt_in and os.environ.get("ADAN_CLOCK_1H_72H") != "1":
            raise RuntimeError("Set ADAN_CLOCK_1H_72H=1 to opt into this environment")
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if asset not in ASSET_PATHS:
            raise ValueError(f"Unsupported asset: {asset}")
        if not np.isfinite(fee_rt) or fee_rt < 0 or fee_rt >= 1:
            raise ValueError("fee_rt must be finite and in [0, 1)")
        self.asset = asset
        self.split = split
        self.frame = (
            _read_market_frame(split, asset=asset) if frame is None else frame.copy()
        )
        self.fee_rt = float(fee_rt)
        split_end = TRAIN_END if split == "train" else VAL_END
        if self.frame.index.max() >= split_end:
            raise ValueError(f"Environment accepts {split.upper()} rows only")
        if not self.frame.index.is_monotonic_increasing or not self.frame.index.is_unique:
            raise ValueError("5m index must be unique and increasing")
        self.index = self.frame.index
        self.open = self.frame["open"].to_numpy(dtype=np.float64)
        self.high = self.frame["high"].to_numpy(dtype=np.float64)
        self.low = self.frame["low"].to_numpy(dtype=np.float64)
        self.close_prices = self.frame["close"].to_numpy(dtype=np.float64)
        self.index_ns = self.index.as_unit("ns").asi8
        self.gap_edges = np.diff(self.index_ns) != BAR_NS
        self.features = _market_features(self.frame)
        self.decision_positions = np.flatnonzero(
            ((self.index + BAR).minute == 0)
        ).astype(np.int64)
        self.s1_scores: np.ndarray | None = None
        self._s1_score_mask: np.ndarray | None = None
        if s1_scores_path is not None:
            with np.load(Path(s1_scores_path), allow_pickle=False) as scores_file:
                timestamps_ns = np.asarray(scores_file["timestamps_ns"], dtype=np.int64)
                scores = np.asarray(scores_file["scores"], dtype=np.float32)
                score_names = tuple(str(v) for v in scores_file["score_names"])
                score_manifest = json.loads(str(scores_file["manifest_json"]))
            expected_names = (
                "p_tp_72h", "p_sl_72h", "ev_net_pred_72h", "mae_pred_72h",
            )
            if score_names != expected_names:
                raise ValueError(f"S1 score names mismatch: {score_names}")
            expected_split = "train_oof" if split == "train" else "val"
            if (score_manifest.get("asset") != asset
                    or score_manifest.get("split") != expected_split
                    or score_manifest.get("test_touched") is not False):
                raise ValueError("S1 score manifest asset/split/test contract mismatch")
            if scores.shape != (len(timestamps_ns), len(expected_names)):
                raise ValueError("S1 score matrix does not match timestamp count")
            if not np.isfinite(scores).all() or len(np.unique(timestamps_ns)) != len(timestamps_ns):
                raise ValueError("S1 scores must be finite with unique timestamps")
            if ((scores[:, :2] < 0).any() or (scores[:, :2] > 1).any()
                    or (scores[:, 3] < 0).any()):
                raise ValueError("S1 probabilities and MAE predictions are out of range")
            positions = np.searchsorted(self.index_ns, timestamps_ns)
            if (positions >= len(self.index_ns)).any() or not np.array_equal(
                self.index_ns[positions], timestamps_ns
            ):
                raise ValueError("S1 scores contain timestamps absent from this split")
            if not np.isin(positions, self.decision_positions).all():
                raise ValueError("S1 scores must align to closed-hour decision bars")
            self.s1_scores = np.zeros((len(self.index), len(expected_names)), dtype=np.float32)
            self._s1_score_mask = np.zeros(len(self.index), dtype=bool)
            self.s1_scores[positions] = scores
            self._s1_score_mask[positions] = True
        self.initial_capital, self.tiers, self._min_notional = _load_tiers()
        if initial_capital is not None:
            self.initial_capital = float(initial_capital)
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Dict({
            "market": spaces.Box(
                -1e6, 1e6,
                shape=(9 + (4 if self.s1_scores is not None else 0),),
                dtype=np.float32,
            ),
            "position": spaces.Box(-1e6, 1e6, shape=(7,), dtype=np.float32),
            "account": spaces.Box(-1e6, 1e6, shape=(3,), dtype=np.float32),
        })
        self._closed = False
        self._position: dict[str, Any] | None = None
        self._cursor = 0
        self._year_end = len(self.index)
        self.equity = self.initial_capital
        self._peak_equity = self.initial_capital
        self._last_exit = "RESET"

    def _valid_starts(self) -> np.ndarray:
        valid = []
        index_ns = self.index_ns
        years = (2018, 2019, 2020, 2021) if self.split == "train" else (2022, 2023)
        for year in years:
            year_start = int(np.searchsorted(index_ns, pd.Timestamp(f"{year}-01-01").value))
            year_end = int(np.searchsorted(index_ns, pd.Timestamp(f"{year+1}-01-01").value))
            candidates = self.decision_positions[
                (self.decision_positions >= year_start)
                & (self.decision_positions + HORIZON_BARS + 1 < year_end)
            ]
            if self._s1_score_mask is not None:
                candidates = candidates[self._s1_score_mask[candidates]]
            valid.extend(candidates.tolist())
        if not valid:
            raise ValueError("No valid TRAIN reset positions with 72h of data")
        return np.asarray(valid, dtype=np.int64)

    def _tier(self) -> dict:
        for tier in self.tiers:
            minimum = float(tier["min_capital"])
            maximum = tier.get("max_capital")
            if self.equity >= minimum and (
                maximum is None or self.equity < float(maximum)
            ):
                return tier
        return self.tiers[-1]

    def _position_return(self, price: float) -> float:
        if self._position is None:
            return 0.0
        return _net_return(self._position["entry"], price, self.fee_rt)

    def _observation(self) -> dict[str, np.ndarray]:
        p = self._position
        if p is None:
            position = np.zeros(7, dtype=np.float32)
        else:
            current_return = self._position_return(
                float(self.close_prices[self._cursor])
            )
            position = np.asarray([
                1.0,
                current_return,
                float(p["be_active"]),
                min(p["bars_held"] / HORIZON_BARS, 1.0),
                p["sl_fraction"],
                max((p["target"] / self.close_prices[self._cursor]) - 1.0, -1.0),
                float(p["notional"] / max(self.equity, 1e-8)),
            ], dtype=np.float32)
        tier = self._tier()
        account = np.asarray([
            self.equity / self.initial_capital,
            self.equity / max(float(tier.get("max_capital") or self.equity), 1e-8),
            float(tier["risk_per_trade_pct"]) / 100.0,
        ], dtype=np.float32)
        market = self.features[self._cursor].copy()
        if self.s1_scores is not None:
            market = np.concatenate([market, self.s1_scores[self._cursor]])
        return {
            "market": market,
            "position": position,
            "account": account,
        }

    def action_masks(self) -> np.ndarray:
        if self._position is None:
            return np.asarray([True, True, False, False], dtype=bool)
        can_exit = self._position["bars_held"] >= MIN_HOLD_BARS
        return np.asarray([False, False, True, can_exit], dtype=bool)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        preserve_equity = bool(options and options.get("preserve_equity"))
        if preserve_equity and self._position is not None:
            raise ValueError("Cannot preserve equity while a position is open")
        if options and "start_pos" in options:
            self._cursor = int(options["start_pos"])
        else:
            self._cursor = int(self.rng.choice(self._valid_starts()))
        if self._cursor not in self.decision_positions:
            raise ValueError("start_pos must be a closed-hour decision bar")
        if (self._s1_score_mask is not None
                and not self._s1_score_mask[self._cursor]):
            raise ValueError("start_pos has no causal System One score")
        year = int(self.index[self._cursor].year)
        self._year_end = int(np.searchsorted(
            self.index_ns, pd.Timestamp(f"{year+1}-01-01").value
        ))
        self._position = None
        if not preserve_equity:
            self.equity = self.initial_capital
            self._peak_equity = self.initial_capital
        self._last_exit = "RESET"
        self._closed = False
        return self._observation(), {"timestamp": self._decision_time()}

    def _decision_time(self) -> pd.Timestamp:
        return self.index[self._cursor] + BAR

    def _close_position(self, exit_price: float, reason: str) -> float:
        assert self._position is not None
        p = self._position
        pnl = p["notional"] * _net_return(p["entry"], exit_price, self.fee_rt)
        self.equity += pnl
        self._peak_equity = max(self._peak_equity, self.equity)
        self._last_exit = reason
        self._position = None
        return pnl

    def _open_position(self, signal_pos: int, entry_pos: int) -> tuple[bool, str]:
        if entry_pos >= self._year_end or entry_pos >= len(self.index):
            return False, "no next-bar entry available"
        atr = float(self.features[signal_pos, 3])
        if not np.isfinite(atr) or atr <= 0:
            return False, "invalid completed 1h ATR"
        sl_fraction = float(np.clip(SL_MULTIPLIER * atr, SL_MIN, SL_MAX))
        tier = self._tier()
        risk = self.equity * float(tier["risk_per_trade_pct"]) / 100.0
        cap = float(tier.get("max_position_size_pct", 100.0)) / 100.0
        notional = min(
            risk / sl_fraction,
            cap * self.equity,
            self.equity,
        )
        if notional < self._min_notional:
            return False, "position below exchange minimum"
        entry = float(self.open[entry_pos])
        self._position = {
            "entry": entry,
            "entry_pos": entry_pos,
            "notional": notional,
            "sl_fraction": sl_fraction,
            "stop": entry * (1.0 - sl_fraction),
            "target": entry * (1.0 + TP_R_MULTIPLE * sl_fraction),
            "be_active": False,
            "bars_held": 0,
        }
        return True, "entered"

    def _advance_one_bar(self, bar_pos: int) -> tuple[float, bool, dict]:
        p = self._position
        if p is None:
            return 0.0, False, {}
        if bar_pos > p["entry_pos"] and self.gap_edges[bar_pos - 1]:
            # Missing-path outcomes are unscored and end the episode.
            self._position = None
            return 0.0, True, {"censored_gap": True}
        p["bars_held"] += 1
        stop_hit = self.low[bar_pos] <= p["stop"]
        target_hit = self.high[bar_pos] >= p["target"]
        if stop_hit or target_hit:
            if stop_hit:
                exit_price = min(p["stop"], float(self.open[bar_pos]))
                reason = "BREAK_EVEN" if p["be_active"] else "STOP"
            else:
                exit_price = p["target"]
                reason = "TARGET"
            trade_net_return = _net_return(p["entry"], exit_price, self.fee_rt)
            reward = self._close_position(exit_price, reason)
            return reward, False, {
                "exit_reason": reason,
                "exit_price": exit_price,
                "trade_net_return": trade_net_return,
            }
        if (not p["be_active"]
                and self.close_prices[bar_pos] >= p["entry"] * (
                    1.0 + BE_TRIGGER_R * p["sl_fraction"]
                )):
            p["be_active"] = True
            p["stop"] = max(p["stop"], p["entry"] * (1.0 + BE_STOP_RETURN))
        if p["bars_held"] >= HORIZON_BARS:
            exit_pos = bar_pos + 1
            if exit_pos >= self._year_end or exit_pos >= len(self.index):
                self._position = None
                return 0.0, True, {"censored_year_end": True}
            exit_price = float(self.open[exit_pos])
            trade_net_return = _net_return(p["entry"], exit_price, self.fee_rt)
            reward = self._close_position(exit_price, "TIMEOUT")
            return reward, False, {
                "exit_reason": "TIMEOUT",
                "trade_net_return": trade_net_return,
            }
        return 0.0, False, {}

    def step(self, action: int):
        if self._closed:
            raise RuntimeError("Episode terminated; call reset() before step()")
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        allowed = self.action_masks()
        info: dict[str, Any] = {"decision_time": self._decision_time().isoformat()}
        equity_before = self.equity
        start_pos = self._cursor

        if not allowed[action]:
            info["invalid_action_masked"] = True
            action = HOLD if self._position is not None else WAIT
        if self._position is None and action == ENTER:
            _, reason = self._open_position(start_pos, start_pos + 1)
            info["entry_status"] = reason
        elif self._position is not None and action == EXIT:
            exit_pos = start_pos + 1
            if exit_pos >= self._year_end or exit_pos >= len(self.index):
                self._position = None
                info["censored_year_end"] = True
            elif self.gap_edges[start_pos]:
                self._position = None
                info["censored_gap"] = True
            else:
                trade_net_return = _net_return(
                    self._position["entry"], float(self.open[exit_pos]), self.fee_rt
                )
                reward_delta = self._close_position(
                    float(self.open[exit_pos]), "AGENT_EXIT"
                )
                info["exit_reason"] = "AGENT_EXIT"
                info["exit_delta_equity"] = reward_delta
                info["trade_net_return"] = trade_net_return

        next_cursor = start_pos + 12
        terminated = False
        truncated = False
        exposure_bars = 0
        if next_cursor >= self._year_end or next_cursor >= len(self.index):
            next_cursor = min(self._year_end - 1, len(self.index) - 1)
            truncated = True
        else:
            for bar_pos in range(start_pos + 1, next_cursor + 1):
                if self.gap_edges[bar_pos - 1]:
                    info["censored_gap"] = True
                    if self._position is not None:
                        self._position = None
                    truncated = True
                    next_cursor = bar_pos
                    break
                if self._position is not None:
                    exposure_bars += 1
                    reward_delta, censored, details = self._advance_one_bar(bar_pos)
                    info.update(details)
                    if censored:
                        truncated = True
                        next_cursor = bar_pos
                        break
                    if details:
                        info["exit_delta_equity"] = reward_delta
                if self.equity <= 0.60 * self.initial_capital:
                    terminated = True
                    next_cursor = bar_pos
                    info["kill_switch"] = "equity_drawdown_40pct"
                    break
        self._cursor = next_cursor
        if self._position is not None:
            info["bars_held"] = int(self._position["bars_held"])
        if terminated or truncated:
            self._closed = True
            if self._position is not None:
                self._position = None
                info["censored_episode_end"] = True
        reward = float(self.equity - equity_before)
        info["exposure_bars"] = exposure_bars
        info["equity"] = float(self.equity)
        info["reward_is_delta_equity"] = reward == float(self.equity - equity_before)
        info["last_exit"] = self._last_exit
        return self._observation(), reward, terminated, truncated, info

    def close(self):
        self._closed = True
