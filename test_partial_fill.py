"""Tests for the live-mode partial-fill fix (bot.apply_sell_fill).

No network, no API keys: the exchange is simulated by calling
apply_sell_fill directly with the executedQty values Binance would
report. Run:  python test_partial_fill.py

Background: a market SELL can return executedQty smaller than the
requested quantity (PARTIALLY_FILLED). The old code reset the
position to zero after any SELL, so the unfilled remainder stayed on
the exchange while the bot believed it held nothing.
"""

import sys

from bot import TraderState, apply_sell_fill

STEP = 0.001
MIN_NOTIONAL = 10.0
PRICE = 60_000.0


def make_state(qty, entry_price=60_000.0, cash=1_000.0):
    cfg = {
        "account": {"starting_balance_usdt": 1_000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 10.0,
                 "max_daily_loss_pct": 2.0},
        "strategy": {"stop_loss_pct": 2.0, "take_profit_pct": 4.0,
                     "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0},
    }
    state = TraderState(cfg)
    state.cash = cash
    state.qty = qty
    state.entry_price = entry_price
    state.peak_price = entry_price
    return state


def round_qty(qty):
    return float(int(qty / STEP + 1e-9) * STEP)


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        check.failures += 1


check.failures = 0


def test_full_fill_closes_position():
    state = make_state(0.10)
    remaining, pnl = apply_sell_fill(state, 0.10, PRICE, MIN_NOTIONAL,
                                     round_qty)
    check("full fill: remaining is 0", remaining == 0.0, f"got {remaining}")
    check("full fill: qty reset", state.qty == 0.0)
    check("full fill: entry/peak reset",
          state.entry_price == 0.0 and state.peak_price == 0.0)
    check("full fill: pending_exit cleared", state.pending_exit is False)
    check("full fill: cash credited (0.10 BTC @ 60000, 0.1% fee)",
          abs(state.cash - (1_000.0 + 0.10 * PRICE * 0.999)) < 0.01,
          f"cash={state.cash}")


def test_partial_fill_keeps_remainder():
    state = make_state(0.10)
    remaining, pnl = apply_sell_fill(state, 0.05, PRICE, MIN_NOTIONAL,
                                     round_qty)
    check("partial fill: remaining is 0.05", remaining == 0.05,
          f"got {remaining}")
    check("partial fill: qty kept at 0.05", state.qty == 0.05)
    check("partial fill: entry price kept", state.entry_price == 60_000.0)
    check("partial fill: peak kept", state.peak_price == 60_000.0)
    check("partial fill: pending_exit set", state.pending_exit is True)
    check("partial fill: cash only for the filled half",
          abs(state.cash - (1_000.0 + 0.05 * PRICE * 0.999)) < 0.01,
          f"cash={state.cash}")


def test_zero_fill_keeps_everything():
    state = make_state(0.10)
    remaining, _ = apply_sell_fill(state, 0.0, PRICE, MIN_NOTIONAL,
                                   round_qty)
    check("zero fill: remaining is 0.10", remaining == 0.10,
          f"got {remaining}")
    check("zero fill: qty untouched", state.qty == 0.10)
    check("zero fill: pending_exit set", state.pending_exit is True)
    check("zero fill: cash untouched", state.cash == 1_000.0)


def test_dust_remainder_closes():
    # 0.0001 BTC left, worth $6 < $10 min notional: untradeable dust.
    state = make_state(0.10)
    remaining, _ = apply_sell_fill(state, 0.0999, PRICE, MIN_NOTIONAL,
                                   round_qty)
    check("dust remainder: treated as closed", remaining == 0.0,
          f"got {remaining}")
    check("dust remainder: qty reset", state.qty == 0.0)
    check("dust remainder: pending_exit cleared",
          state.pending_exit is False)


def test_second_fill_closes_remainder():
    state = make_state(0.10)
    apply_sell_fill(state, 0.05, PRICE, MIN_NOTIONAL, round_qty)
    remaining, _ = apply_sell_fill(state, 0.05, PRICE, MIN_NOTIONAL,
                                   round_qty)
    check("second fill: remainder closed", remaining == 0.0,
          f"got {remaining}")
    check("second fill: qty reset", state.qty == 0.0)
    check("second fill: pending_exit cleared", state.pending_exit is False)


def test_pnl_only_on_filled_part():
    # Entry 60000, sell half at 66000 (+10%): P&L only on the 0.05 sold.
    state = make_state(0.10, entry_price=60_000.0)
    _, pnl = apply_sell_fill(state, 0.05, 66_000.0, MIN_NOTIONAL, round_qty)
    expected = 0.05 * 66_000.0 * 0.999 - 0.05 * 60_000.0 * 1.001
    check("pnl: only the filled half counts",
          abs(pnl - expected) < 0.01, f"pnl={pnl:.2f} expected={expected:.2f}")


def test_float_noise_does_not_lose_a_step():
    # 0.3 - 0.2 is 0.09999999999999998 in floats; the remainder must
    # still round to 0.1, not down to 0.099.
    state = make_state(0.30)
    remaining, _ = apply_sell_fill(state, 0.20, PRICE, MIN_NOTIONAL,
                                   round_qty)
    check("float noise: 0.3-0.2 rounds to 0.1", remaining == 0.10,
          f"got {remaining}")


if __name__ == "__main__":
    test_full_fill_closes_position()
    test_partial_fill_keeps_remainder()
    test_zero_fill_keeps_everything()
    test_dust_remainder_closes()
    test_second_fill_closes_remainder()
    test_pnl_only_on_filled_part()
    test_float_noise_does_not_lose_a_step()
    print(f"\n{7 - check.failures}/7 checks passed"
          if check.failures == 0 else
          f"\n{7 - check.failures}/7 passed, {check.failures} FAILED")
    sys.exit(1 if check.failures else 0)
