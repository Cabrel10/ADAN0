import sqlite3

from scripts.monitoring.paper_live_72h import PaperEngine, _tables


def _candle(open_time_ms, *, open_=100.0, high=100.5, low=99.5, close=100.0):
    return {
        "open_time_ms": open_time_ms,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": 1.0,
    }


def test_paper_engine_warms_up_only_from_completed_hourly_bars():
    conn = sqlite3.connect(":memory:")
    _tables(conn)
    engine = PaperEngine(conn)
    start = 1_672_531_200_000

    for i in range(13 * 12):
        engine.on_candle_update(_candle(start + i * 300_000), closed=True)
    assert engine.pending_entry is None

    for i in range(13 * 12, 14 * 12):
        engine.on_candle_update(_candle(start + i * 300_000), closed=True)
    assert engine.pending_entry is not None
    assert engine.position is None
    conn.close()


def test_paper_entry_be_and_exit_are_written_to_sqlite():
    conn = sqlite3.connect(":memory:")
    _tables(conn)
    engine = PaperEngine(conn)
    start = 1_672_531_200_000

    for i in range(14 * 12):
        engine.on_candle_update(_candle(start + i * 300_000), closed=True)
    entry_time = start + 14 * 12 * 300_000
    engine.on_candle_update(_candle(entry_time), closed=False)
    assert engine.position is not None

    engine.on_candle_update(
        _candle(entry_time, high=103.0, low=99.5, close=103.0), closed=True
    )
    assert engine.position["be_active"]
    assert engine.position["stop"] > engine.position["entry"]

    engine.on_candle_update(
        _candle(entry_time + 300_000, open_=100.8, high=101.0,
                low=100.5, close=100.8),
        closed=True,
    )
    row = conn.execute(
        "SELECT reason, exit, net_pnl FROM trades"
    ).fetchone()
    assert row is not None
    assert row[0] == "BREAK_EVEN"
    assert row[1] > 100.0
    conn.close()
