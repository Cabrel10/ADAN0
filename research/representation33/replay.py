"""Pure 5-minute portfolio kernel. All entry scores are fixed before the open."""

import numpy as np
from numba import njit

DAY = 288
HOLD_OFF = 2 * DAY
CAPS = (0.90, 0.65, 0.48, 0.28, 0.20)
TARGETS = (0.70, 0.35, 0.45, 0.20, 0.05)
RISKS = (0.04, 0.02, 0.0225, 0.0275, 0.03)
TIERS = ("Micro", "Small", "Medium", "High", "Enterprise")
EXIT = ("none", "halt", "cap", "gap", "time", "channel", "stop", "end")
DECISION = (
    "no_signal",
    "halt",
    "held",
    "credit",
    "slots",
    "correlation",
    "gap",
    "size",
    "risk",
    "enter",
    "veto",
    "rounding",
)
SLIP = 0.0002
INITIAL = 20.5


@njit
def tier(equity):
    return (
        int(equity >= 30)
        + int(equity >= 100)
        + int(equity >= 300)
        + int(equity >= 1000)
    )


@njit
def size_for(equity, level, split, step, price, minimum):
    target = 0.325 if split and level == 1 else TARGETS[level]
    amount = max(11.0, equity * target)
    if step > 0:
        lot = price * step
        amount = (
            max(
                np.ceil(max(11.0, minimum) / lot - 1.0e-10),
                np.floor(amount / lot + 1.0e-10),
            )
            * lot
        )
    return amount


@njit
def simulate(
    op,
    low,
    close,
    orders,
    exits,
    months,
    corr,
    gate,
    start,
    end,
    btc,
    fee,
    split,
    slots,
    stop_dist,
    rules,
):
    # Columns of the event log are documented in study.py.
    trades = np.empty((end - start, 10))
    decisions = np.zeros(end - start, np.int64)
    curve = np.empty(end - start)
    cash = peak = monthly = equity = INITIAL
    halt = False
    worst = month_dd = 0.0
    n = both = active = 0
    symbols = np.full(2, -1, np.int64)
    qty = np.zeros(2)
    entry = np.zeros(2, np.int64)
    entry_level = entry.copy()
    buy = np.zeros(2)
    mark = np.zeros(2)
    cost = np.zeros(2)
    next_free = np.zeros(3, np.int64)
    tickets = np.zeros(2, np.int64)
    sell = (1 - SLIP) * (1 - fee)
    post = 0
    for day in range(start, end):
        origin = day * DAY
        at = origin + 1
        if day == start or months[day] != months[day - 1]:
            halt = False
            monthly = cash
            for h, s in enumerate(symbols):
                if s >= 0:
                    monthly += qty[h] * (
                        op[origin, s] if np.isfinite(op[origin, s]) else mark[h]
                    )
        for j in range(origin, origin + DAY):
            if not active and j != at:
                if j > at:
                    break
                continue
            # Exposure is observed on the previous close, before any new decision.
            unwind = active > 0 and equity - cash > CAPS[tier(equity)] * equity
            if j == at:
                asset = -1
                for candidate in orders[day]:
                    if candidate < 0:
                        break
                    if candidate != symbols[0] and candidate != symbols[1]:
                        asset = candidate
                        break
                ticket = -1
                for z in range(3):
                    if next_free[z] <= j:
                        ticket = z
                        break
                current = cash
                risk = 0.0
                blocked = False
                correlated = False
                for h, s in enumerate(symbols):
                    if s < 0:
                        continue
                    px = op[j, s]
                    if not np.isfinite(px):
                        blocked = True
                        px = mark[h]
                    current += qty[h] * px
                    risk += qty[h] * max(0.0, px - buy[h] * (1 - stop_dist) * sell)
                    if asset >= 0:
                        rho = corr[day, s, asset]
                        if not np.isfinite(rho) or rho > 0.80:
                            correlated = True
                level = tier(current)
                why = 0
                if orders[day, 0] < 0:
                    why = 0
                elif halt:
                    why = 1
                elif asset < 0:
                    why = 2
                elif ticket < 0:
                    why = 3
                elif active >= min(level + 1, slots) or unwind:
                    why = 4
                elif correlated:
                    why = 5
                elif not np.isfinite(op[j, asset]) or blocked:
                    why = 6
                elif gate[day, asset]:
                    why = 10
                else:
                    px = op[j, asset] * (1 + SLIP)
                    step, minimum, maximum = rules[asset]
                    amount = size_for(current, level, split, step, px, minimum)
                    loss = amount * (1 + fee - (1 - stop_dist) * sell)
                    if amount < max(11.0, minimum) - 1.0e-8 or amount / px > maximum:
                        why = 11
                    elif (
                        current - cash + amount > CAPS[level] * current + 1.0e-9
                        or amount * (1 + fee) > cash
                    ):
                        why = 7
                    elif (
                        risk + loss > RISKS[level] * current
                        or current - risk - loss < 0.605 * monthly
                    ):
                        why = 8
                    else:
                        why = 9
                        h = int(symbols[0] >= 0)
                        assert symbols[h] == -1 and active < slots
                        symbols[h] = asset
                        qty[h] = amount / px
                        entry[h] = j
                        entry_level[h] = level
                        buy[h] = px
                        mark[h] = op[j, asset]
                        cost[h] = amount * (1 + fee)
                        cash -= cost[h]
                        tickets[h] = ticket
                        next_free[ticket] = end * DAY + 1
                        active += 1
                        both += int(active == 2)
                        assert cash >= 0
                decisions[day - start] = why
            if not active:
                break
            for h, s in enumerate(symbols):
                if s < 0 or not np.isfinite(op[j, s]):
                    continue
                price = op[j, s]
                sl = buy[h] * (1 - stop_dist)
                guard = (
                    (0.605 * monthly - cash) / (qty[h] * sell) if active == 1 else 0.0
                )
                stop = max(sl, guard)
                reason = 0
                if halt:
                    reason = 1
                elif unwind and j > entry[h]:
                    reason = 2
                elif not btc and j > entry[h] and not np.isfinite(op[j - 1, s]):
                    reason = 3
                elif not btc and j - entry[h] >= 3 * DAY:
                    reason = 4
                elif btc and j == at and j > entry[h] and exits[day]:
                    reason = 5
                elif low[j, s] <= stop:
                    reason = 6
                    price = min(stop, price)
                    if guard > sl:
                        halt = True
                elif j == end * DAY - 1:
                    reason = 7
                    price = close[j, s]
                else:
                    mark[h] = close[j, s]
                    continue
                proceeds = qty[h] * price * sell
                cash += proceeds
                tick = j + int(reason >= 6)
                next_free[tickets[h]] = tick + HOLD_OFF
                trades[n, 0] = s
                trades[n, 1] = entry[h]
                trades[n, 2] = tick
                trades[n, 3] = entry_level[h]
                trades[n, 4] = cost[h]
                trades[n, 5] = buy[h]
                trades[n, 6] = price * (1 - SLIP)
                trades[n, 7] = proceeds - cost[h]
                trades[n, 8] = reason
                trades[n, 9] = qty[h]
                n += 1
                symbols[h] = -1
                active -= 1
            equity = cash
            for h, s in enumerate(symbols):
                if s >= 0:
                    equity += mark[h] * qty[h]
            post += int(active > 0)
            peak = max(equity, peak)
            monthly = max(equity, monthly)
            worst = max(worst, 1 - equity / peak)
            month_dd = max(month_dd, 1 - equity / monthly)
            if equity <= 0.605 * monthly:
                halt = True
        curve[day - start] = equity
    assert active == 0 and abs(cash - INITIAL - trades[:n, 7].sum()) < 1.0e-7
    for i in range(3, n):
        assert trades[i, 2] - trades[i - 3, 2] >= HOLD_OFF
    return curve, trades[:n], decisions, worst, month_dd, both, post
