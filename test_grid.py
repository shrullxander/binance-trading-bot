"""Tests for the grid trading strategy (backtest.run_grid_backtest,
strategy.grid_levels).

No network, no API keys: klines are fabricated from explicit OHLC
tuples passed in as a DataFrame. Run:  python test_grid.py
"""

import sys
from datetime import datetime, timedelta, timezone

from backtest import run_backtest, run_grid_backtest
from market import klines_to_df
from strategy import grid_levels

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


def make_df(candles, start=datetime(2026, 11, 1, tzinfo=timezone.utc)):
    """candles: list of (hour_offset, open, high, low, close)."""
    rows = []
    for off, o, h, l, c in candles:
        t = start + timedelta(hours=off)
        close_time = t + timedelta(hours=1, milliseconds=-1)
        rows.append([
            int(t.timestamp() * 1000),
            f"{o:.2f}", f"{h:.2f}", f"{l:.2f}", f"{c:.2f}", "10.0",
            int(close_time.timestamp() * 1000),
            "1000.0", 50, "5.0", "500.0", "0",
        ])
    return klines_to_df(rows)


def _cfg(grid=None, max_daily_loss_pct=2.0):
    g = {"levels": 10, "spacing_pct": 1.0, "capital_per_grid_pct": 10.0}
    if grid:
        g.update(grid)
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 10.0,
                 "max_daily_loss_pct": max_daily_loss_pct},
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 60, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0,
                     "rsi_macd": {"macd_fast": 12, "macd_slow": 26,
                                  "macd_signal": 9, "rsi_period": 14,
                                  "rsi_oversold": 30,
                                  "rsi_overbought": 70},
                     "grid": g},
    }


def test_grid_levels():
    lv = grid_levels(100.0, levels=10, spacing_pct=1.0)
    check("levels: 5 buy levels below the anchor",
          len(lv) == 5, f"got {len(lv)}")
    check("levels: buy levels spaced 1% apart",
          [round(b, 2) for b, _ in lv] == [99.0, 98.0, 97.0, 96.0, 95.0],
          f"got {[round(b, 2) for b, _ in lv]}")
    check("levels: each sell is one spacing above its buy",
          all(abs(s - b * 1.01) < 1e-9 for b, s in lv))
    lv2 = grid_levels(100.0, levels=6, spacing_pct=2.0)
    check("levels: 6 levels -> 3 below at 2%",
          [round(b, 2) for b, _ in lv2] == [98.0, 96.0, 94.0],
          f"got {[round(b, 2) for b, _ in lv2]}")


def test_grid_no_trades_above_anchor():
    # Price only rises: no level is ever touched, nothing trades.
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 101, 101, 101, 101),
                  (2, 102, 102, 102, 102),
                  (3, 103, 103, 103, 103)])
    summary, trades = run_grid_backtest(_cfg(), "TESTUSDT", "1h", df)
    check("above anchor: no trades", summary["trades"] == 0,
          f"got {summary['trades']}")
    check("above anchor: balance untouched",
          summary["final_balance_usdt"] == 1000.0,
          f"got {summary['final_balance_usdt']}")
    check("above anchor: buy & hold still reported",
          summary["buy_and_hold_pct"] == 3.0,
          f"got {summary['buy_and_hold_pct']}")


def test_grid_round_trip_profit():
    # Dip to 99 (buy at the 99 level), recover to 100 (sell at 99.99).
    # The recovery candle's low stays above 99, so the sold slot
    # does NOT rebuy on the same candle (see the test below for the
    # case where it does).
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 99.5, 99.95, 99.0, 99.0),
                  (2, 99.5, 100.0, 99.5, 100.0)])
    summary, trades = run_grid_backtest(_cfg(), "TESTUSDT", "1h", df)
    check("round trip: 1 trade", summary["trades"] == 1,
          f"got {summary['trades']}")
    check("round trip: reason is grid-sell",
          len(trades) == 1 and trades.iloc[0]["reason"] == "grid-sell",
          f"got {list(trades['reason']) if len(trades) else []}")
    check("round trip: bought at the level, sold one spacing up",
          len(trades) == 1 and trades.iloc[0]["entry_price"] == 99.0
          and trades.iloc[0]["exit_price"] == 99.99,
          f"got {trades.iloc[0][['entry_price', 'exit_price']].tolist() if len(trades) else []}")
    # $100 lot: cost is exactly $100 by construction; proceeds are
    # qty * 99.99 * 0.999, i.e. 100 * (99.99/99) * (0.999/1.001)
    # = $100.80 — a 1% spacing minus 0.2% round-trip fees.
    expected_pnl = 100.0 * (99.99 / 99.0) * (0.999 / 1.001) - 100.0
    check("round trip: pnl is spacing minus fees (~+0.80)",
          abs(trades.iloc[0]["pnl_usdt"] - round(expected_pnl, 2)) < 0.01,
          f"got {trades.iloc[0]['pnl_usdt']}, expected {expected_pnl:.2f}")
    check("round trip: final balance ~1000.80",
          abs(summary["final_balance_usdt"] - 1000.80) < 0.02,
          f"got {summary['final_balance_usdt']}")
    check("round trip: summary carries the grid parameters",
          (summary["strategy"] == "grid"
           and summary["grid_levels"] == 10
           and summary["grid_spacing_pct"] == 1.0
           and summary["grid_anchor_price"] == 100.0),
          f"got {summary.get('grid_levels')}/{summary.get('grid_spacing_pct')}")


def test_grid_same_candle_sell_and_rebuy():
    """A candle whose range covers both a sell level and the buy
    level below it sells the lot AND rebuys it: the backtester
    assumes the candle's full range was traversed (the same
    convention as the stop-loss / take-profit checks, which use the
    candle's low/high). So the round trip banks +0.80 and the
    rebought lot closes at the last close for another +0.81."""
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 99.5, 99.95, 99.0, 99.0),
                  (2, 99.0, 100.0, 99.0, 100.0)])
    summary, trades = run_grid_backtest(_cfg(), "TESTUSDT", "1h", df)
    check("same candle: sell then rebuy is 2 trades",
          summary["trades"] == 2, f"got {summary['trades']}")
    check("same candle: grid-sell then close-at-end",
          list(trades["reason"]) == ["grid-sell", "close-at-end"],
          f"got {list(trades['reason'])}")
    check("same candle: final ~1001.61",
          abs(summary["final_balance_usdt"] - 1001.61) < 0.03,
          f"got {summary['final_balance_usdt']}")


def test_grid_rebuys_after_sell():
    # Two identical dip-and-recover cycles: the same level trades twice.
    # Recovery candles keep their low above 99, so each cycle is one
    # clean round trip with no same-candle rebuy.
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 99.5, 99.95, 99.0, 99.0),
                  (2, 99.5, 100.0, 99.5, 100.0),
                  (3, 99.5, 99.95, 99.0, 99.0),
                  (4, 99.5, 100.0, 99.5, 100.0)])
    summary, trades = run_grid_backtest(_cfg(), "TESTUSDT", "1h", df)
    check("rebuy: the level trades twice",
          summary["trades"] == 2, f"got {summary['trades']}")
    check("rebuy: both exits are grid-sells",
          list(trades["reason"]) == ["grid-sell", "grid-sell"],
          f"got {list(trades['reason'])}")
    check("rebuy: two round trips bank ~1.60",
          abs(summary["final_balance_usdt"] - 1001.60) < 0.03,
          f"got {summary['final_balance_usdt']}")


def test_grid_falls_through_all_levels():
    # One candle gaps to 94: all 5 levels fill, none sells (the
    # lowest sell level is 95.95). The lots sit until close-at-end.
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 95, 95.5, 94.0, 94.5),
                  (2, 94.5, 94.6, 94.4, 94.5)])
    summary, trades = run_grid_backtest(_cfg(), "TESTUSDT", "1h", df)
    check("all levels: 5 lots closed at end",
          summary["trades"] == 5, f"got {summary['trades']}")
    check("all levels: all exits are close-at-end",
          list(trades["reason"]) == ["close-at-end"] * 5,
          f"got {list(trades['reason'])}")
    # $500 deployed across 5 lots; each lot sells at 94.50, so the
    # final cash is 1000 - 500 + the five lots' proceeds, where a
    # lot's proceeds are 100 * (94.5/level) * (0.999/1.001).
    expected = 1000.0 - 500.0
    for level in (99.0, 98.0, 97.0, 96.0, 95.0):
        expected += 100.0 * (94.5 / level) * (0.999 / 1.001)
    check("all levels: final matches the per-lot maths",
          abs(summary["final_balance_usdt"] - round(expected, 2)) < 0.05,
          f"got {summary['final_balance_usdt']}, expected {expected:.2f}")
    check("all levels: a losing run (bags held into a downtrend)",
          summary["total_return_pct"] < 0,
          f"got {summary['total_return_pct']}")
    check("all levels: drawdown is negative",
          summary["max_drawdown_pct"] < 0,
          f"got {summary['max_drawdown_pct']}")


def test_grid_cash_limit():
    # 60% per level ($600): a two-level dip fills only the first
    # level — the second cannot be afforded with $400 left.
    cfg = _cfg(grid={"levels": 10, "spacing_pct": 1.0,
                     "capital_per_grid_pct": 60.0})
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 99, 99.5, 98.0, 98.5),
                  (2, 98.5, 98.6, 98.4, 98.5)])
    summary, trades = run_grid_backtest(cfg, "TESTUSDT", "1h", df)
    check("cash limit: only one lot fits",
          summary["trades"] == 1, f"got {summary['trades']}")
    check("cash limit: the filled lot is the 99 level",
          len(trades) == 1 and trades.iloc[0]["entry_price"] == 99.0,
          f"got {trades.iloc[0]['entry_price'] if len(trades) else None}")


def test_grid_halt_blocks_rebuy():
    """Max-daily-loss halt applies to grid buys too. With a 0.1%
    spacing the round trip loses money (spacing < 2x fee): the
    losing sell trips the $0.01 halt, so the same-day re-dip buys
    nothing, and buying resumes the next day."""
    cfg = _cfg(grid={"levels": 10, "spacing_pct": 0.1,
                     "capital_per_grid_pct": 10.0},
               max_daily_loss_pct=0.001)
    df = make_df([(0, 100, 100, 100, 100),        # anchor (day 1)
                  (1, 99.95, 99.95, 99.9, 99.9),  # buy at 99.9
                  (2, 99.9, 100.0, 99.9, 100.0),  # sell at 99.9999 (-0.10)
                  (3, 99.85, 99.85, 99.8, 99.8),  # re-dip, same day: halted
                  (24, 99.95, 99.95, 99.9, 99.9)])  # next day: buy resumes
    summary, trades = run_grid_backtest(cfg, "TESTUSDT", "1h", df)
    # 1 grid-sell + 1 close-at-end (the day-2 lot). If the halt had
    # failed, the day-1 re-dip would have bought two more lots and
    # there would be 4 trades, not 2.
    check("halt: losing sell + one close-at-end only",
          summary["trades"] == 2, f"got {summary['trades']}")
    check("halt: reasons are grid-sell then close-at-end",
          list(trades["reason"]) == ["grid-sell", "close-at-end"],
          f"got {list(trades['reason'])}")
    # Cash: 1000 - 100 + 99.90 (sell) - 100 (day-2 buy) + 99.80 (close)
    check("halt: final ~999.70",
          abs(summary["final_balance_usdt"] - 999.70) < 0.03,
          f"got {summary['final_balance_usdt']}")


def test_grid_via_run_backtest():
    """run_backtest dispatches to the grid engine and returns the
    same summary shape; an unknown strategy still raises."""
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 99.5, 99.95, 99.0, 99.0),
                  (2, 99.0, 100.0, 99.0, 100.0)])
    summary, trades = run_backtest(_cfg(), df=df, strategy_name="grid")
    check("dispatch: strategy field is grid",
          summary["strategy"] == "grid", f"got {summary['strategy']}")
    check("dispatch: no warm-up candles dropped",
          summary["candles"] == 3, f"got {summary['candles']}")
    check("dispatch: buy & hold over the grid period",
          summary["buy_and_hold_pct"] == 0.0,
          f"got {summary['buy_and_hold_pct']}")
    check("dispatch: period starts at the first candle",
          summary["period_start"].startswith("2026-11-01T00:00"),
          summary["period_start"])
    try:
        run_backtest(_cfg(), df=df, strategy_name="nope")
        check("dispatch: unknown strategy raises ValueError", False,
              "no exception")
    except ValueError:
        check("dispatch: unknown strategy raises ValueError", True)
    try:
        run_backtest(_cfg(), df=df.iloc[0:0], strategy_name="grid")
        check("dispatch: empty frame raises ValueError", False,
              "no exception")
    except ValueError:
        check("dispatch: empty frame raises ValueError", True)


if __name__ == "__main__":
    test_grid_levels()
    test_grid_no_trades_above_anchor()
    test_grid_round_trip_profit()
    test_grid_same_candle_sell_and_rebuy()
    test_grid_rebuys_after_sell()
    test_grid_falls_through_all_levels()
    test_grid_cash_limit()
    test_grid_halt_blocks_rebuy()
    test_grid_via_run_backtest()
    total = 29
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
