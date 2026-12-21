"""Offline source and VAL input checks for the archived 48h sweep."""
import hashlib
import json
from pathlib import Path
import subprocess

REV = "0276778e3118937fe684600172502743a402d16e"
ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "reports/adan_v3"
SOURCE = BASE / "chronology_v3/source"
DATA = Path("data/processed/indicators/val/BTCUSDT")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def prepare():
    # Materialize only Python source and the frozen market configuration.
    files = git(
        "ls-tree",
        "-r",
        "--name-only",
        REV,
        "src",
        "config/config.yaml",
        "scripts/training/run_ppo_train.py",
    ).decode().splitlines()
    checked = 0
    for name in files:
        if not (name.endswith(".py") or name == "config/config.yaml"):
            continue
        p = SOURCE / name
        if not p.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = git("show",REV+":"+name)
        if not p.exists():
            with p.open("xb") as f:
                f.write(raw)
        if p.read_bytes() != raw:
            raise ValueError("Unexpected source drift: "+name)
        checked += 1
    extra = {str(p.relative_to(SOURCE)) for p in (SOURCE/"src").rglob("*.py")} - set(files)
    if extra:
        raise ValueError("Untracked code in VAL snapshot")
    link = SOURCE/DATA
    link.parent.mkdir(parents=True,exist_ok=True)
    if not link.exists() and not link.is_symlink():
        link.symlink_to(ROOT/DATA, target_is_directory=True)
    if link.resolve(strict=True) != (ROOT/DATA).resolve(strict=True):
        raise ValueError("Unexpected split")
    return checked


def verify_windows():
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    old = json.loads((BASE/"sweep_v3_val.json").read_text())
    series = pq.read_table(ROOT/DATA/"5m.parquet",columns=["timestamp"])["timestamp"]
    ts = pd.DatetimeIndex(series.to_pandas()).as_unit("ns").asi8
    if np.any(np.diff(ts)<=0):
        raise ValueError("Non-monotone VAL timestamps")
    out = []
    for idx in range(5):
        c = old["chunks"][str(idx)]["coverage"]
        start = int(ts.searchsorted(c["start_ts"]))
        end = int(ts.searchsorted(c["end_ts"],side="right"))
        times = ts[start:end]
        gaps = int(np.sum(np.diff(times)//300000000000-1))
        if (not len(times) or times[0]!=c["start_ts"] or times[-1]!=c["end_ts"]
                or len(times)!=c["expected_bars"] or gaps!=c["holes_5m"]
                or (out and start < out[-1]["exclusive_end"])):
            raise ValueError(f"VAL window {idx} disagrees with reference")
        out.append(dict(chunk=idx,start=start,exclusive_end=end,bars=len(times),gaps=gaps,
                        order_sha256=hashlib.sha256(times.astype("<i8").tobytes()).hexdigest()))
    return dict(rows=len(ts),windows=out,covered=sum(x["bars"] for x in out),
                files={tf:hashlib.sha256((ROOT/DATA/(tf+".parquet")).read_bytes()).hexdigest()
                       for tf in ("5m","1h","4h")})


if __name__ == "__main__":
    print(json.dumps(dict(revision=REV,source_files=prepare(),**verify_windows()),indent=2))


# Separate, reproducible integration tree. Never change the archival C9 snapshot.
import os
CONTRACT48 = os.getenv("ADAN_VALIDATE_CONTRACT48") == "1"
BRIDGE = BASE / ("contract48_20261215/source_v2" if CONTRACT48 else "bridge48/source_hmm_v1")


def contract_overlay(name, raw):
    # Patch only the pinned, isolated in-memory source, never a checkout.
    data = Path(__file__).with_name("contract48.patch").read_bytes()
    parts = data.split(b"--- a/")[1:]
    matches = [part for part in parts if part.splitlines()[0] == name.encode()]
    if not matches:
        return raw
    if len(matches) != 1:
        raise ValueError(name)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/"original").write_bytes(raw)
        return subprocess.check_output(["patch", "--batch", "--silent", "--fuzz=0",
                                        "--output=-", "original"], cwd=tmp,
                                       input=b"--- a/"+matches[0])

ARCH_REV = "8d077a404a62111c86fd4459f66947858e7c27fe"
ARCH_PATHS = ("scripts/training/run_ppo_train.py",
              "src/adan_trading_bot/agent/feature_extractors.py",
              "src/adan_trading_bot/environment/hourly_decision_wrapper.py")


def prepare_bridge():
    prepare()
    names = set(git("ls-tree","-r","--name-only",REV,"src","config/config.yaml").decode().splitlines())
    names = {n for n in names if n.endswith(".py") or n == "config/config.yaml"}
    names.update(ARCH_PATHS)
    for name in sorted(names):
        path = BRIDGE / name
        if not path.resolve().is_relative_to(BRIDGE.resolve()):
            raise ValueError(name)
        raw = git("show", ARCH_REV + ":" + name) if name in ARCH_PATHS else (SOURCE/name).read_bytes()
        if name.endswith("/environment/multi_asset_chunked_env.py"):
            raw = repair_hmm_input(raw)
        if CONTRACT48:
            raw = contract_overlay(name, raw)
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with path.open("xb") as out:
                out.write(raw)
        if path.read_bytes() != raw:
            raise ValueError("bridge source drift: "+name)
    if any(str(p.relative_to(BRIDGE)) not in names for p in BRIDGE.rglob("*.py")):
        raise ValueError("unexpected bridge source")
    data = BRIDGE/DATA
    data.parent.mkdir(parents=True,exist_ok=True)
    if not data.exists() and not data.is_symlink():
        data.symlink_to(ROOT/DATA,target_is_directory=True)
    if data.resolve(strict=True) != (ROOT/DATA).resolve(strict=True):
        raise ValueError("wrong split")
    return len(names)


def repair_hmm_input(raw):
    # A DataFrame has no truth value. Use the real 5m bar and deduplicate reads.
    old = b'df = tfs.get("5m") or tfs.get("1h") or tfs.get("4h")'
    new = b'df = tfs.get("5m")'
    key = b'                result["prev_close"] = prev_close'
    if raw.count(old) != 1 or raw.count(key) != 1:
        raise ValueError("HMM adapter source changed")
    return raw.replace(old,new).replace(key,key+b'\n                result["observation_id"] = int(pd.Timestamp(df.index[safe_idx]).value)')
