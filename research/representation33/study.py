"""Reproducible attribution and execution stress tests for R33. Offline."""

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from dataset import load
from replay import DAY, DECISION, EXIT, INITIAL, TIERS, simulate
from settings import OLD, OUT


@dataclass
class Trial:
    stats: dict
    trades: pd.DataFrame
    decisions: np.ndarray
    curve: np.ndarray


def stamp(data, tick):
    return data.days[0] + pd.Timedelta(minutes=int(tick) * 5)


def run(
    data,
    btc,
    orders,
    start,
    end,
    gate=None,
    rt=0.44,
    split=False,
    slots=1,
    sl=0.04,
    rules=None,
):
    if rules is None:
        rules = np.tile([0.0, 0.0, np.inf], (len(data.names), 1))
    if gate is None:
        gate = np.zeros((len(data.days), len(data.names)), dtype=bool)
    curve, t, actions, dd, dm, both, post = simulate(
        data.op,
        data.low,
        data.close,
        orders,
        data.btc_down,
        data.days.month.to_numpy(dtype=np.int64),
        data.corr,
        gate,
        start,
        end,
        btc,
        round(rt / 200 - 0.0002, 7),
        split,
        slots,
        sl,
        rules,
    )
    daily = np.diff(np.r_[INITIAL, curve]) / np.r_[INITIAL, curve[:-1]]
    returns = curve[-1] / INITIAL
    years = (end - start) / 365.25
    cagr = returns ** (1 / years) - 1
    sharpe = (
        daily.mean() / daily.std(ddof=1) * np.sqrt(365) if daily.std() > 0 else np.nan
    )
    calmar = cagr / dd if dd > 0 else np.nan
    stats = {
        "capital": curve[-1],
        "n": len(t),
        "dd": dd,
        "monthly": dm,
        "cagr": cagr,
        "sharpe": sharpe,
        "calmar": calmar,
        "both": both,
        "time_in_market": post / ((end - start) * DAY),
        "veto": sum(actions == 10),
        "blocked_risk": sum(actions == 8),
        "blocked_credit": sum(actions == 3),
    }
    return Trial(
        stats,
        pd.DataFrame(
            t,
            columns=[
                "symbol",
                "first",
                "last",
                "tier",
                "cost",
                "entry",
                "sale",
                "net",
                "exit_code",
                "quantity",
            ],
        ),
        actions,
        curve,
    )


def admissible(data, btc):
    if not btc:
        return data.orders.copy()
    return np.where(data.btc_up[:, None], 0, -1).astype(np.int64)


def gates(data, score):
    # Input t contains the most recently CLOSED bar, never a return from t.
    daily = pd.DataFrame(data.returns)
    vol = daily.shift(1).rolling(30).std()
    mom = daily.shift(1).rolling(7).sum()
    valid = np.isfinite(score) & vol.notna().values & mom.notna().values
    mask = valid.copy()
    flags = {}
    for name, signal in [("S1", score), ("S2", -vol.values), ("S3", mom.values)]:
        obs = pd.DataFrame(np.where(valid, signal, np.nan))
        floor = obs.shift(1).rolling(90, min_periods=30).quantile(0.20)
        mask &= floor.notna().values
        flags[name] = (obs < floor).values
    return {key: (z & mask) for key, z in flags.items()}, mask


def describe(data, result, score):
    rows = []
    total = result.stats["capital"] - INITIAL
    for t in result.trades.itertuples():
        s, a, b, reason = map(int, (t.symbol, t.first, t.last, t.exit_code))
        # Exits at the open never use that candle. On a stop the path within the candle
        # is unknown. Use previous candles + execution, flag this conservative bound.
        limit = b - int(reason == 6)
        sell_quote = t.sale / 0.9998
        high = max(sell_quote, np.nanmax(data.high[a:limit, s], initial=data.op[a, s]))
        low = min(sell_quote, np.nanmin(data.low[a:limit, s], initial=data.op[a, s]))
        d = a // DAY
        trend = data.returns[d - 30 : d, 0].sum()
        rows.append(
            {
                "asset": data.names[s],
                "entry_utc": stamp(data, a),
                "exit_utc": stamp(data, b),
                "tier": TIERS[int(t.tier)],
                "cost": t.cost,
                "profit": t.net,
                "net_pct": 100 * t.net / t.cost,
                "share_pct": 100 * t.net / total,
                "hours": (b - a) / 12,
                "regime": "up" if trend > 0 else "down",
                "btc_30d_log": trend,
                "score_E48": score[d, s],
                "underlying_mfe_pct": (high / t.entry - 1) * 100,
                "underlying_mae_pct": (low / t.entry - 1) * 100,
                "net_peak": high * t.quantity * 0.9998 * 0.998 - t.cost,
                "net_trough": low * t.quantity * 0.9998 * 0.998 - t.cost,
                "missing_bars": int((~np.isfinite(data.op[a:b, s])).sum()),
                "reason": EXIT[reason],
            }
        )
    return pd.DataFrame(rows)


def reproduce(trial, name, data, rt):
    orig = pd.read_csv(OLD / "fixed_ledger.csv")
    o = orig[
        (orig.name == name)
        & (orig.period == "full")
        & (orig.rt == rt)
        & (orig.delay == 0)
    ]
    t = trial.trades
    assert len(t) == len(o), (name, len(t), len(o))
    assert np.allclose(o.net, t.net, atol=1.0e-9, rtol=0)
    assert o.asset.tolist() == [data.names[int(s)] for s in t.symbol]
    for times, field in [(o.entry, t["first"]), (o.exit, t["last"])]:
        assert pd.to_datetime(times).tolist() == [stamp(data, x) for x in field]
    assert o.reason.tolist() == [EXIT[int(r)] for r in t.exit_code]


def controls(data, name, btc, original, start, end, flags):
    rows = []
    old = pd.read_csv(OLD / "fixed_controls.csv")
    ref = old[old.name == ("shift" if btc else "random")].set_index("seed")
    for seed in range(32000, 32100):
        rng = np.random.default_rng(seed)
        ids = original.copy()
        if btc:
            ids[start:] = np.roll(
                ids[start:], rng.integers(21, end - start - 21), axis=0
            )
        else:
            for d in np.flatnonzero(ids[:, 0] >= 0):
                eligible = ids[d, ids[d] >= 0]
                ids[d] = -1
                ids[d, 0] = rng.choice(eligible)
        trial = run(data, btc, ids, start, end)
        assert abs(ref.loc[seed, "capital"] - trial.stats["capital"]) < 1e-7, (
            name,
            seed,
            trial.stats["capital"],
            ref.loc[seed, "capital"],
        )
        rows.append(dict(control="R32", model=name, seed=seed, **trial.stats))
    cuts = np.arange(0, end - start, 7)[1:]
    for seed in range(33000, 33100):
        rng = np.random.default_rng(seed)
        veto = flags["S1"].copy()
        blocks = np.split(veto[start:end], cuts)
        veto[start:end] = np.concatenate(
            [blocks[i] for i in rng.permutation(len(blocks))]
        )
        trial = run(data, btc, original, start, end, gate=veto)
        rows.append(dict(control="S4", model=name, seed=seed, **trial.stats))
    return pd.DataFrame(rows)


def periods(data, early=False):
    first = 0 if early else 61
    year = 2019 if early else 2021
    jan = data.days.get_loc(f"{year}-01-01")
    out = {
        "full": (first, len(data.days)),
        str(year - 1): (first, jan),
        str(year): (jan, len(data.days)),
    }
    if not early:
        out["stress"] = (
            data.days.get_loc("2021-05-01"),
            data.days.get_loc("2021-08-01"),
        )
    return out


def experiment(early=False):
    data = load(early)
    windows = periods(data, early)
    a, b = windows["full"]
    summary = []
    if not early:
        score = np.load(OUT / "score.npy", allow_pickle=False)
        flags, valid = gates(data, score)
    for name, btc in [("BTC", True), ("Multi", False)]:
        ids = admissible(data, btc)

        def add(code, period="full", orders=ids, rt=0.44, btc=btc, name=name, **kw):
            u, v = windows[period]
            result = run(data, btc, orders, u, v, rt=rt, **kw)
            summary.append(
                dict(model=name, code=code, period=period, rt=rt, **result.stats)
            )
            return result

        base = add("S0")
        print(name, base.stats, flush=True)
        for key in list(windows)[1:]:
            add("S0", key)
        if early:
            base.trades.to_csv(OUT / (name + "_early.csv"), index=False)
            continue
        reproduce(base, name, data, 0.44)
        for rt in (0.24, 0.60, 0.80):
            stress = add("S0", rt=rt)
            if rt == 0.24:
                reproduce(stress, name, data, rt)
        detailed = describe(data, base, score)
        detailed.to_csv(OUT / (name + "_trades.csv"), index=False)
        pd.DataFrame(
            {
                "day": data.days[a:b],
                "equity": base.curve,
                "decision": [DECISION[k] for k in base.decisions],
            }
        ).to_csv(OUT / (name + "_daily.csv"), index=False)
        for count in (1, 3, 5):
            excluded = (
                base.trades.nlargest(count, "net")["first"].to_numpy(dtype=int) // DAY
            )
            drop = ids.copy()
            drop[excluded] = -1
            res = add(f"drop{count}", orders=drop)
            assert not set(res.trades["first"].values.astype(int) // DAY) & set(
                excluded
            )
            res.trades.to_csv(OUT / f"{name}_drop{count}.csv", index=False)
        for key, g in flags.items():
            for period in windows:
                add(key, period, gate=g)
        if not btc:
            for sl in (0.04, 0.025):
                for slots in (1, 2):
                    trial = add(f"small_{slots}_{sl}", split=True, slots=slots, sl=sl)
                    trial.trades.to_csv(OUT / f"small_{slots}_{sl}.csv", index=False)
        coverage = [
            valid[int(t.first) // DAY, int(t.symbol)] for t in base.trades.itertuples()
        ]
        print(
            "scored",
            detailed.score_E48.notna().sum(),
            "veto comparable",
            sum(coverage),
            flush=True,
        )
        ctrl = controls(data, name, btc, ids, a, b, flags)
        ctrl.to_csv(OUT / f"{name}_controls.csv", index=False)
        for group, table in ctrl.groupby("control"):
            row = next(
                s
                for s in summary
                if s["period"] == "full"
                and s["rt"] == 0.44
                and s["model"] == name
                and s["code"] == ("S0" if group == "R32" else "S1")
            )
            print(
                group,
                {
                    m: (round(table[m].median(), 4), int((table[m] < row[m]).sum()))
                    for m in ["capital", "dd", "sharpe", "calmar"]
                },
                flush=True,
            )
    results = pd.DataFrame(summary)
    assert not results.duplicated(["model", "code", "period", "rt"]).any()
    results.to_csv(OUT / ("early_results.csv" if early else "results.csv"), index=False)
    print(
        results[results.period == "full"][
            [
                "model",
                "code",
                "rt",
                "capital",
                "n",
                "dd",
                "monthly",
                "both",
                "sharpe",
                "calmar",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("DONE")


if __name__ == "__main__":
    experiment("--early" in sys.argv)
