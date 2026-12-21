#!/usr/bin/env python
"""BTC-only paper loop: public Binance kline feed, no exchange order API."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import signal
import sqlite3
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
import websockets

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "reports/paper_live/paper_72h.db"
DEFAULT_STREAM = "wss://stream.binance.com:9443/ws/btcusdt@kline_5m"
FIVE_MINUTES_MS = 5 * 60 * 1000
HORIZON_BARS = 72 * 12
ATR_PERIOD_HOURS = 14
FEES_RT = 0.005
SLIPPAGE_PER_FILL = 0.0002
SL_MIN = 0.017
SL_MAX = 0.025
TP_R = 2.0
BE_TRIGGER_R = 1.0
BE_STOP_RETURN = 0.006
INITIAL_CAPITAL = 20.50
KILL_DRAWDOWN = 0.40

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOG = logging.getLogger("paper_live_72h")


def _net_return(entry: float, exit_price: float) -> float:
    fee = FEES_RT / 2.0
    buy = entry * (1.0 + SLIPPAGE_PER_FILL) * (1.0 + fee)
    sell = exit_price * (1.0 - SLIPPAGE_PER_FILL) * (1.0 - fee)
    return sell / buy - 1.0


def _tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS candles (
            open_time_ms INTEGER PRIMARY KEY,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            signal_time_ms INTEGER NOT NULL,
            entry_time_ms INTEGER NOT NULL,
            exit_time_ms INTEGER NOT NULL,
            entry REAL NOT NULL,
            exit REAL NOT NULL,
            sl_fraction REAL NOT NULL,
            tp_fraction REAL NOT NULL,
            notional REAL NOT NULL,
            reason TEXT NOT NULL,
            net_pnl REAL NOT NULL,
            equity_after REAL NOT NULL
        );
    """)
    conn.commit()


def _event(conn: sqlite3.Connection, kind: str, payload: dict) -> None:
    conn.execute(
        "INSERT INTO events(event_time, kind, payload) VALUES(?,?,?)",
        (datetime.now(timezone.utc).isoformat(), kind,
         json.dumps(payload, sort_keys=True)),
    )
    conn.commit()


class PaperEngine:
    """Single-BTC deterministic strategy with a virtual wallet."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        config_path: Path = ROOT / "config/config.yaml",
        initial_capital: float = INITIAL_CAPITAL,
    ):
        self.conn = conn
        cfg = yaml.safe_load(config_path.read_text())
        self.tiers = cfg["capital_tiers"]
        self.minimum_order = float(cfg["trading_rules"]["min_order_value_usdt"])
        self.initial_capital = float(initial_capital)
        self.equity = float(initial_capital)
        self.high_water = self.equity
        self.closed_bars: deque[dict] = deque(maxlen=ATR_PERIOD_HOURS * 12 + 12)
        self.hourly_bars: deque[dict] = deque(maxlen=ATR_PERIOD_HOURS + 2)
        self.atr_1h: float | None = None
        self.last_open_ms: int | None = None
        self.last_completed_hour_close: float | None = None
        self.pending_entry: dict | None = None
        self.position: dict | None = None
        self.halted = False

    def _tier(self) -> dict:
        for tier in self.tiers:
            max_capital = tier.get("max_capital")
            if self.equity >= float(tier["min_capital"]) and (
                max_capital is None or self.equity < float(max_capital)
            ):
                return tier
        return self.tiers[-1]

    def _record_trade(self, exit_price: float, exit_time_ms: int, reason: str) -> dict:
        assert self.position is not None
        p = self.position
        net_pnl = p["notional"] * _net_return(p["entry"], exit_price)
        self.equity += net_pnl
        self.high_water = max(self.high_water, self.equity)
        record = {
            "signal_time_ms": p["signal_time_ms"],
            "entry_time_ms": p["entry_time_ms"],
            "exit_time_ms": exit_time_ms,
            "entry": p["entry"],
            "exit": exit_price,
            "sl_fraction": p["sl_fraction"],
            "tp_fraction": p["tp_fraction"],
            "notional": p["notional"],
            "reason": reason,
            "net_pnl": net_pnl,
            "equity_after": self.equity,
        }
        self.conn.execute(
            """INSERT INTO trades(signal_time_ms,entry_time_ms,exit_time_ms,
               entry,exit,sl_fraction,tp_fraction,notional,reason,net_pnl,equity_after)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            tuple(record[k] for k in (
                "signal_time_ms", "entry_time_ms", "exit_time_ms", "entry",
                "exit", "sl_fraction", "tp_fraction", "notional", "reason",
                "net_pnl", "equity_after",
            )),
        )
        self.conn.commit()
        self.position = None
        LOG.info("PAPER EXIT %-12s pnl=%+.4f equity=%.4f", reason, net_pnl, self.equity)
        _event(self.conn, "trade_exit", record)
        if self.equity <= self.initial_capital * (1.0 - KILL_DRAWDOWN):
            self.halted = True
            _event(self.conn, "kill_switch", {"equity": self.equity, "threshold": 0.60 * self.initial_capital})
            LOG.error("PAPER KILL SWITCH: equity %.4f", self.equity)
        return record

    def _open_position(self, candle: dict) -> None:
        assert self.pending_entry is not None
        signal = self.pending_entry
        tier = self._tier()
        sl_fraction = float(np.clip(1.5 * signal["atr_fraction"], SL_MIN, SL_MAX))
        risk = self.equity * float(tier["risk_per_trade_pct"]) / 100.0
        cap = float(tier.get("max_position_size_pct", 100.0)) / 100.0
        notional = min(risk / sl_fraction, cap * self.equity, self.equity)
        if notional < self.minimum_order:
            _event(self.conn, "entry_rejected", {"reason": "below_min_order", "notional": notional})
            self.pending_entry = None
            return
        entry = float(candle["open"])
        self.position = {
            "signal_time_ms": signal["signal_time_ms"],
            "entry_time_ms": int(candle["open_time_ms"]),
            "entry": entry,
            "notional": notional,
            "sl_fraction": sl_fraction,
            "tp_fraction": TP_R * sl_fraction,
            "stop": entry * (1.0 - sl_fraction),
            "target": entry * (1.0 + TP_R * sl_fraction),
            "be_active": False,
            "bars_held": 0,
        }
        LOG.info("PAPER ENTRY BTCUSDT %.2f sl=%.3f%% tp=%.3f%%",
                 entry, sl_fraction * 100.0, TP_R * sl_fraction * 100.0)
        _event(self.conn, "trade_entry", self.position.copy())
        self.pending_entry = None

    def _update_atr_and_signal(self, candle: dict) -> None:
        close_time_ms = candle["open_time_ms"] + FIVE_MINUTES_MS
        if close_time_ms % (60 * 60 * 1000) != 0:
            return
        bars = list(self.closed_bars)
        if len(bars) < 12:
            return
        last12 = bars[-12:]
        if any(
            last12[i]["open_time_ms"] - last12[i - 1]["open_time_ms"]
            != FIVE_MINUTES_MS
            for i in range(1, len(last12))
        ):
            _event(self.conn, "hour_candle_incomplete", {"close_time_ms": close_time_ms})
            return
        hourly = {
            "open_time_ms": last12[0]["open_time_ms"],
            "high": max(b["high"] for b in last12),
            "low": min(b["low"] for b in last12),
            "close": last12[-1]["close"],
        }
        previous_close = (
            self.hourly_bars[-1]["close"] if self.hourly_bars else None
        )
        tr = hourly["high"] - hourly["low"]
        if previous_close is not None:
            tr = max(
                tr,
                abs(hourly["high"] - previous_close),
                abs(hourly["low"] - previous_close),
            )
        hourly["tr"] = tr
        self.hourly_bars.append(hourly)
        if len(self.hourly_bars) < ATR_PERIOD_HOURS:
            _event(self.conn, "atr_warmup", {
                "completed_hours": len(self.hourly_bars),
                "required_hours": ATR_PERIOD_HOURS,
            })
            return
        if self.atr_1h is None:
            trs = np.asarray([h["tr"] for h in self.hourly_bars], dtype=float)
            self.atr_1h = float(np.mean(trs[:ATR_PERIOD_HOURS]))
        else:
            self.atr_1h = (
                (ATR_PERIOD_HOURS - 1) * self.atr_1h + tr
            ) / ATR_PERIOD_HOURS
        atr_fraction = self.atr_1h / hourly["close"]
        self.last_completed_hour_close = hourly["close"]
        if self.position is None and self.pending_entry is None and not self.halted:
            self.pending_entry = {
                "signal_time_ms": close_time_ms,
                "atr_fraction": atr_fraction,
            }
            _event(self.conn, "entry_signal", self.pending_entry.copy())

    def on_candle_update(self, candle: dict, closed: bool) -> None:
        open_ms = int(candle["open_time_ms"])
        gap_detected = False
        if self.last_open_ms is not None and open_ms - self.last_open_ms > FIVE_MINUTES_MS:
            gap_detected = True
            self.pending_entry = None
            if self.position is not None:
                # First returned open after a missing interval is the paper fill.
                self._record_trade(float(candle["open"]), open_ms, "GAP_EXIT")
                _event(self.conn, "data_gap", {
                    "from_open_ms": self.last_open_ms, "to_open_ms": open_ms,
                })
        self.last_open_ms = open_ms
        if (not gap_detected and self.pending_entry
                and open_ms >= self.pending_entry["signal_time_ms"]):
            self._open_position(candle)
        if not closed:
            return

        self.conn.execute(
            """INSERT OR REPLACE INTO candles(open_time_ms,open,high,low,close,volume)
               VALUES(?,?,?,?,?,?)""",
            (open_ms, candle["open"], candle["high"], candle["low"],
             candle["close"], candle["volume"]),
        )
        self.conn.commit()
        self.closed_bars.append(candle.copy())
        if self.position is not None:
            p = self.position
            p["bars_held"] += 1
            stop_hit = candle["low"] <= p["stop"]
            target_hit = candle["high"] >= p["target"]
            if stop_hit or target_hit:
                if stop_hit:
                    px = min(p["stop"], candle["open"])
                    reason = "BREAK_EVEN" if p["be_active"] else "STOP"
                else:
                    px, reason = p["target"], "TARGET"
                self._record_trade(float(px), open_ms + FIVE_MINUTES_MS, reason)
            elif (not p["be_active"]
                  and candle["close"] >= p["entry"] * (
                      1.0 + BE_TRIGGER_R * p["sl_fraction"]
                  )):
                p["be_active"] = True
                p["stop"] = max(p["stop"], p["entry"] * (1.0 + BE_STOP_RETURN))
                _event(self.conn, "break_even_activated", {
                    "entry_time_ms": p["entry_time_ms"],
                    "bar_time_ms": open_ms,
                    "new_stop": p["stop"],
                })
            elif p["bars_held"] >= HORIZON_BARS:
                self._record_trade(float(candle["close"]), open_ms + FIVE_MINUTES_MS, "TIMEOUT")
        self._update_atr_and_signal(candle)


def _parse_kline(message: str) -> tuple[dict, bool]:
    raw = json.loads(message)
    if "k" not in raw:
        raise ValueError("Unexpected Binance stream payload: missing kline")
    k = raw["k"]
    if k.get("s") != "BTCUSDT" or k.get("i") != "5m":
        raise ValueError("Unexpected symbol or interval on public stream")
    return ({
        "open_time_ms": int(k["t"]),
        "open": float(k["o"]),
        "high": float(k["h"]),
        "low": float(k["l"]),
        "close": float(k["c"]),
        "volume": float(k["v"]),
    }, bool(k["x"]))


async def run_live(db_path: Path, url: str, stop_event: asyncio.Event) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    _tables(conn)
    conn.execute(
        "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
        ("configuration", json.dumps({
            "asset": "BTCUSDT", "mode": "paper_only",
            "orders_enabled": False, "horizon_bars": HORIZON_BARS,
            "fee_rt": FEES_RT, "slippage_per_fill": SLIPPAGE_PER_FILL,
            "initial_capital": INITIAL_CAPITAL,
        }, sort_keys=True)),
    )
    conn.commit()
    engine = PaperEngine(conn)
    _event(conn, "process_started", {
        "pid": __import__("os").getpid(),
        "public_feed": url,
        "orders_enabled": False,
        "equity": engine.equity,
    })
    delay = 1
    try:
        while not stop_event.is_set():
            try:
                async with websockets.connect(
                    url, ping_interval=20, ping_timeout=20, open_timeout=15
                ) as ws:
                    LOG.info("Connected to public BTCUSDT 5m stream; no order endpoint configured")
                    _event(conn, "feed_connected", {"url": url})
                    delay = 1
                    while not stop_event.is_set():
                        try:
                            message = await asyncio.wait_for(ws.recv(), timeout=60)
                        except asyncio.TimeoutError:
                            raise ConnectionError("public kline stream timed out after 60s")
                        candle, closed = _parse_kline(message)
                        engine.on_candle_update(candle, closed)
                        if engine.halted:
                            LOG.error("Paper loop halted by 40%% drawdown switch")
                            return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.error("Public feed disconnected: %s", exc)
                _event(conn, "feed_disconnected", {
                    "error": f"{type(exc).__name__}: {exc}",
                    "retry_in_seconds": delay,
                })
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
                delay = min(delay * 2, 30)
    finally:
        _event(conn, "process_stopped", {"equity": engine.equity})
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--url", default=DEFAULT_STREAM)
    args = parser.parse_args()
    pid_file = args.pid_file or args.db.with_suffix(".pid")
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_handle = pid_file.open("a+")
    try:
        fcntl.flock(pid_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        pid_handle.close()
        raise RuntimeError(f"Paper loop already running: {pid_file}") from exc
    pid_handle.seek(0)
    pid_handle.truncate()
    pid_handle.write(f"{__import__('os').getpid()}\n")
    pid_handle.flush()
    stop_event = asyncio.Event()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)
    try:
        loop.run_until_complete(run_live(args.db, args.url, stop_event))
    finally:
        loop.close()
        pid_handle.close()
        try:
            pid_file.unlink()
        except FileNotFoundError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
