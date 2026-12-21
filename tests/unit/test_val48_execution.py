"""Offline acceptance against the exact bridge and its latest VAL48 receipt."""
import hashlib
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

if os.getenv("ADAN_VALIDATE_CONTRACT48") != "1":
    pytest.skip("requires the isolated VAL48 snapshot", allow_module_level=True)

import pandas as pd
import yaml
import v3_source as source

logging.basicConfig(level=logging.WARNING)
from adan_trading_bot.portfolio import portfolio_manager as ledger

ROOT = source.BRIDGE
SYMBOL = "BTCUSDT"
START = datetime(2022,6,23,18,50)


@pytest.fixture(scope="module")
def evidence():
    assert Path(ledger.__file__).resolve().is_relative_to(ROOT.resolve())
    source.prepare_bridge()
    report = json.loads(max(ROOT.parent.glob("probe_*.json")).read_text())
    assert report["ok"] and not any(report[k] for k in ("training","live","optimizer_step"))
    assert Path(report["provenance"]["source_root"]) == ROOT
    for path, digest in [
        ("contract48.patch",report["contract"]["patch_sha256"]),
        ("probe_48h.py",report["provenance"]["diagnostic_sha256"]),
    ]:
        assert hashlib.sha256((source.ROOT/"scripts/validation"/path).read_bytes()).hexdigest() == digest
    return report


def test_propagation(evidence):
    c = evidence["contract"]
    sl,tp,f,s,b = c["terms"]
    assert [sl,tp,f,s] == [.008,.015,.002,.0002]
    assert c["observed"] == pytest.approx(c["terms"])
    assert c["trace"]["dbe"] == [sl,tp]
    assert c["trace"]["profile"] == [.025,.05]
    assert all(c[k] > 0 for k in ("gates_state8","gates_state9","plan_state3"))
    assert (1-sl+(sl+tp)*b)*(1-s)*(1-f) == pytest.approx(1+f)
    step = evidence["math_checks"]["steps"][0]["position_probe"]
    assert [step["sl"],step["tp"]] == [sl,tp]


def test_raw_bars_and_cash(evidence):
    bars = pd.read_parquet(ROOT/source.DATA/"5m.parquet")
    if "timestamp" in bars:
        bars = bars.set_index("timestamp")
    steps = evidence["math_checks"]["steps"]
    assert len(steps)==96 and all(r["legal"] and r["reward"]==r["delta"] for r in steps)
    t = pd.Timestamp(steps[0]["time"])
    assert t == START
    fill = t + pd.Timedelta(minutes=5)
    entry = bars.loc[fill,"open"]*1.0002
    opened,r = evidence["contract"]["receipts"]
    assert pd.Timestamp(r["opened_at"]) == fill
    assert float(r["entry_price"]) == pytest.approx(entry)
    window = bars.loc[fill:t+pd.Timedelta(hours=48)]
    hit = window[(window.high>=entry*1.015)|(window.low<=entry*.992)].iloc[0]
    assert hit.low > entry*.992 and r["close_reason"]=="take_profit"
    assert pd.Timestamp(r["closed_at"]) == hit.name + pd.Timedelta(minutes=5)
    exit_px = entry*1.015*.9998
    assert float(r["exit_price"]) == pytest.approx(exit_px)
    size = float(r["size"])
    assert float(r["entry_fee"]) == pytest.approx(entry*size*.002)
    assert float(r["exit_fee"]) == pytest.approx(exit_px*size*.002)
    net = size*(exit_px*.998-entry*1.002)
    assert float(r["pnl_net"]) == pytest.approx(net)
    assert sum(row["reward"] for row in steps) == pytest.approx(net)


@pytest.mark.parametrize("low,high,elapsed,reason,price",[
    (99.2,102,2,"stop_loss",99.2),
    (99,100,2,"stop_loss",99.2),
    (100,102,2,"take_profit",101.5),
    (100,100,575,None,None),
    (100,100,576,"MaxDuration",100),
    (100,102,576,"take_profit",101.5),
    (100,100,5,"AGENT_CLOSE",100),
])
def test_ledger(evidence,low,high,elapsed,reason,price):
    cfg = yaml.safe_load((ROOT/"config/config.yaml").read_text())
    cfg.update(initial_capital=1000.,assets=[SYMBOL])
    pm = ledger.PortfolioManager(cfg)
    assert pm.open_position(SYMBOL,100.,1.,.008,.015,START+timedelta(minutes=5),
        {SYMBOL:100.},current_step=1,max_duration_steps=576,decision_timestamp=START)
    now = START+timedelta(minutes=elapsed*5)
    pm.register_market_timestamp(now)
    _,rows = pm.update_market_price({SYMBOL:100.},elapsed,{SYMBOL:low},{SYMBOL:high})
    if reason is None:
        assert not rows and pm.positions[SYMBOL].is_open
        return
    if reason=="AGENT_CLOSE":
        assert not rows
        rows = [pm.close_position(SYMBOL,price*.9998,timestamp=now,current_prices={SYMBOL:100.},reason=reason)]
    r, = rows
    assert r["close_reason"]==reason
    assert r["duration_seconds"]==elapsed*300
    assert r["exit_price"]==pytest.approx(price*.9998)
    assert r["pnl_net"]==pytest.approx(price*.9998*.998-100.2)
    assert pm.cash==pytest.approx(1000+r["pnl_net"])

