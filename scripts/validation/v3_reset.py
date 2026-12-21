"""VAL v3 only. Resume Gymnasium after an already executed economic reset."""
import math
from contextlib import contextmanager


@contextmanager
def _local_hooks(env, **hooks):
    # Instance-only overrides during reset. Never patch a shared class.
    saved = vars(env).copy()
    try:
        for key, value in hooks.items():
            setattr(env, key, value)
        yield
    finally:
        for key in hooks:
            if key in saved:
                setattr(env, key, saved[key])
            else:
                vars(env).pop(key, None)


def resume_val(env, *, chunk, terminal_ns, next_ns, kill_before, seed):
    """Retain market data and the sizer RNG. Only the portfolio episode changes."""
    pm = env.portfolio_manager
    def require(ok, label):
        if not ok:
            raise RuntimeError("VAL post-kill: " + label)
    def flat():
        return not any(p.is_open for p in pm.positions.values())

    require(not getattr(env, "live_mode", False), "live environment")
    require(env.current_chunk_idx == chunk and env._current_bar_ts_ns() == terminal_ns,
            "wrong terminal cursor")
    require(env._kill_count == kill_before + 1 and flat(), "economic reset not confirmed")
    capital = float(pm.get_portfolio_value())
    require(math.isfinite(capital) and capital > 0, "invalid reset capital")
    data = env.current_data
    frame = next(iter(data.values()))["5m"]
    target = int(env.step_in_chunk) + 1
    require(target < len(frame)-1 and next_ns > terminal_ns
            and int(frame.index[target].value) == next_ns, "not the next tradable bar")
    step = env.current_step
    global_step = env.global_step
    rng = env._prob_sizer_rng
    count = len(getattr(env, "_closed_trades_global", []) or [])
    calls = []

    def keep_capital(*, force, new_epoch):
        require(not force and not new_epoch and not calls, "unexpected epoch reset")
        calls.append("portfolio")

    def keep_chunk(index):
        require(index == chunk and calls == ["portfolio"], "chunk changed")
        calls.append("market")
        return data

    def seek():
        require(calls == ["portfolio", "market"], "unexpected reset order")
        env.step_in_chunk = target
        env.current_step = step + 1
        env.global_step = global_step + 1
        env._prob_sizer_rng = rng
        calls.append("cursor")

    with _local_hooks(env, _epoch_reset=keep_capital, _safe_load_chunk=keep_chunk,
                      _set_start_step_for_chunk=seek):
        _, _info = env.reset(seed=seed)
    require(calls == ["portfolio", "market", "cursor"], "incomplete reset")
    require(env.current_data is data and env.current_chunk_idx == chunk
            and env.step_in_chunk == target and env._current_bar_ts_ns() == next_ns,
            "cursor mismatch")
    require(env.portfolio_manager is pm and flat() and env._kill_count == kill_before+1
            and float(pm.get_portfolio_value()) == capital, "second capital change")
    require(len(getattr(env, "_closed_trades_global", []) or []) == count,
            "receipt ledger changed")
    return {"resume_ns": int(next_ns), "resume_index": target,
            "equity_post_reset": capital}
