"""Tests for the DCA strategy (backtest.run_dca_backtest,
strategy.dca_params / dca_take_profit_level, CLI overrides, the
joint portfolio-breaker engine) and for the grid_levels
invalid-input fix in strategy.grid_levels.

No network, no API keys: klines are fabricated from explicit OHLC
tuples passed in as a DataFrame. Run:  python test_dca.py
"""

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

from backtest import (add_dca_arguments, apply_dca_overrides,
                      load_config, run_backtest, run_dca_backtest,
                      run_multi_symbol_backtest)
from market import klines_to_df
from strategy import dca_params, dca_take_profit_level, grid_levels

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


def _cfg(dca=None, max_daily_loss_pct=2.0, breaker=None):
    d = {"interval_candles": 24, "amount_pct": 2.0,
         "take_profit_pct": 10.0, "max_buys_per_cycle": 0}
    if dca:
        d.update(dca)
    risk = {"fee_pct": 0.1, "position_size_pct": 10.0,
            "max_daily_loss_pct": max_daily_loss_pct}
    if breaker is not None:
        risk["portfolio_breaker"] = breaker
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": risk,
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 60, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0,
                     "dca": d},
    }


def test_dca_params():
    check("params: absent section gives the defaults",
          dca_params({}) == (24, 2.0, 10.0, 0),
          f"got {dca_params({})}")
    check("params: partial section fills the rest",
          dca_params({"strategy": {"dca": {"interval_candles": 12}}})
          == (12, 2.0, 10.0, 0))
    check("params: take-profit 0 (accumulate only) is allowed",
          dca_params(_cfg({"take_profit_pct": 0}))[2] == 0.0)
    for name, bad in [
            ("interval 0", {"interval_candles": 0}),
            ("interval -1", {"interval_candles": -1}),
            ("amount 0", {"amount_pct": 0}),
            ("amount negative", {"amount_pct": -2.0}),
            ("take-profit negative", {"take_profit_pct": -1.0}),
            ("max buys negative", {"max_buys_per_cycle": -1})]:
        try:
            dca_params(_cfg(bad))
            check(f"params: {name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"params: {name} raises ValueError", True)
    check("tp level: +10% over average cost",
          abs(dca_take_profit_level(100.0, 10.0) - 110.0) < 1e-9)
    check("tp level: 0 disables it",
          dca_take_profit_level(100.0, 0) is None)
    check("tp level: unusable inputs give None",
          dca_take_profit_level(None, 10.0) is None
          and dca_take_profit_level(-5.0, 10.0) is None
          and dca_take_profit_level(100.0, float("nan")) is None)


def test_dca_schedule_and_blended_cost():
    # Buy $100 (10%) every 2 candles at 100, 80, 50; no take-profit.
    # The blended average cost is $300 / total qty (fees included),
    # and the stack closes at the last close.
    cfg = _cfg({"interval_candles": 2, "amount_pct": 10.0,
                "take_profit_pct": 0})
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 90, 90, 90, 90),
                  (2, 80, 80, 80, 80),
                  (3, 80, 80, 80, 80),
                  (4, 50, 50, 50, 50)])
    summary, trades = run_dca_backtest(cfg, "TESTUSDT", "1h", df)
    qty = sum(100.0 / (p * 1.001) for p in (100.0, 80.0, 50.0))
    check("schedule: buys on candles 0/2/4 only",
          summary["dca_buys"] == 3, f"got {summary['dca_buys']}")
    check("schedule: one closed cycle",
          summary["trades"] == 1 and summary["dca_cycles"] == 1,
          f"got {summary['trades']}")
    check("schedule: exit is close-at-end",
          trades.iloc[0]["reason"] == "close-at-end",
          f"got {trades.iloc[0]['reason']}")
    check("schedule: entry price is the blended average cost",
          abs(trades.iloc[0]["entry_price"] - round(300.0 / qty, 2)) < 0.01,
          f"got {trades.iloc[0]['entry_price']}, "
          f"expected {300.0 / qty:.2f}")
    expected_final = 700.0 + qty * 50.0 * 0.999
    check("schedule: final balance matches the stack maths",
          abs(summary["final_balance_usdt"] - round(expected_final, 2))
          < 0.02,
          f"got {summary['final_balance_usdt']}, "
          f"expected {expected_final:.2f}")
    check("schedule: summary carries the DCA parameters",
          (summary["strategy"] == "dca"
           and summary["dca_interval_candles"] == 2
           and summary["dca_amount_pct"] == 10.0
           and summary["dca_amount_usdt"] == 100.0
           and summary["dca_take_profit_pct"] == 0.0),
          f"got {summary.get('dca_interval_candles')}/"
          f"{summary.get('dca_amount_pct')}")
    check("schedule: a falling market loses (no stop-loss)",
          summary["total_return_pct"] < 0,
          f"got {summary['total_return_pct']}")


def test_dca_take_profit_cycle_restarts():
    # Buy $100 at 100 (avg cost 100.10 with fee, TP level 110.11);
    # next candle's high 111 sells the stack at the level, and the
    # same candle's scheduled buy starts a fresh cycle at 110.
    cfg = _cfg({"interval_candles": 1, "amount_pct": 10.0,
                "take_profit_pct": 10.0})
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 110, 111, 110, 110),
                  (2, 110, 110, 110, 110)])
    # Candle 2 also has a scheduled buy (interval 1): it adds $100
    # at 110 to the second cycle before close-at-end.
    summary, trades = run_dca_backtest(cfg, "TESTUSDT", "1h", df)
    check("tp cycle: take-profit then close-at-end",
          list(trades["reason"]) == ["dca-take-profit", "close-at-end"],
          f"got {list(trades['reason'])}")
    check("tp cycle: sold at the level over average cost",
          abs(trades.iloc[0]["exit_price"] - 110.11) < 0.01,
          f"got {trades.iloc[0]['exit_price']}")
    qty1 = 100.0 / (100.0 * 1.001)
    expected_pnl = qty1 * 110.11 * 0.999 - 100.0
    check("tp cycle: pnl is the take-profit minus fees",
          abs(trades.iloc[0]["pnl_usdt"] - round(expected_pnl, 2)) < 0.02,
          f"got {trades.iloc[0]['pnl_usdt']}, "
          f"expected {expected_pnl:.2f}")
    check("tp cycle: buys continue after the sale (3 buys, 2 cycles)",
          summary["dca_buys"] == 3 and summary["dca_cycles"] == 2,
          f"got {summary['dca_buys']} buys / {summary['dca_cycles']}")


def test_dca_cash_remainder_and_cap():
    # $600 buys: first spends $600, second spends the $400
    # remainder instead of skipping, third finds no cash.
    cfg = _cfg({"interval_candles": 1, "amount_pct": 60.0,
                "take_profit_pct": 0})
    df = make_df([(i, 100, 100, 100, 100) for i in range(3)])
    summary, trades = run_dca_backtest(cfg, "TESTUSDT", "1h", df)
    check("cash: remainder is spent, then buys stop",
          summary["dca_buys"] == 2, f"got {summary['dca_buys']}")
    # $1000 deployed at 100, sold at 100: only the round-trip fees.
    check("cash: flat price loses only the fees (~998.00)",
          abs(summary["final_balance_usdt"] - 998.00) < 0.02,
          f"got {summary['final_balance_usdt']}")
    # max_buys_per_cycle caps the cycle even with cash left.
    cfg = _cfg({"interval_candles": 1, "amount_pct": 10.0,
                "take_profit_pct": 0, "max_buys_per_cycle": 2})
    df = make_df([(i, 100, 100, 100, 100) for i in range(5)])
    summary, _ = run_dca_backtest(cfg, "TESTUSDT", "1h", df)
    check("cap: max_buys_per_cycle stops the cycle's buys",
          summary["dca_buys"] == 2, f"got {summary['dca_buys']}")


def test_dca_daily_loss_halt():
    # A 0.01% take-profit sells below the fee-inclusive cost: the
    # realised loss trips the $0.01 daily halt, so no buy opens
    # again that day; buying resumes the next day.
    cfg = _cfg({"interval_candles": 1, "amount_pct": 10.0,
                "take_profit_pct": 0.01},
               max_daily_loss_pct=0.001)
    candles = [(0, 100, 100, 100, 100),        # buy
               (1, 100, 101, 100, 100),        # TP sell (-0.09), halted
               (2, 100, 100, 100, 100),        # same day: halted
               (24, 100, 100, 100, 100)]       # next day: buy resumes
    summary, trades = run_dca_backtest(cfg, "TESTUSDT", "1h",
                                       make_df(candles))
    check("halt: only the first and next-day buys happen",
          summary["dca_buys"] == 2, f"got {summary['dca_buys']}")
    check("halt: losing TP then close-at-end",
          list(trades["reason"]) == ["dca-take-profit", "close-at-end"],
          f"got {list(trades['reason'])}")


def test_dca_via_run_backtest_and_joint_breaker():
    df = make_df([(0, 100, 100, 100, 100),
                  (1, 100, 100, 100, 100)])
    summary, _ = run_backtest(_cfg(), df=df, strategy_name="dca")
    check("dispatch: strategy field is dca",
          summary["strategy"] == "dca", f"got {summary['strategy']}")
    check("dispatch: no warm-up candles dropped",
          summary["candles"] == 2, f"got {summary['candles']}")
    try:
        run_backtest(_cfg(), df=df.iloc[0:0], strategy_name="dca")
        check("dispatch: empty frame raises ValueError", False,
              "no exception")
    except ValueError:
        check("dispatch: empty frame raises ValueError", True)

    # Joint engine: both symbols halve after a $500 buy each; the
    # 10% portfolio breaker trips, closes both stacks and latches.
    cfg = _cfg({"interval_candles": 1, "amount_pct": 50.0,
                "take_profit_pct": 0},
               breaker={"enabled": True, "max_drawdown_pct": 10.0})
    falling = make_df([(0, 100, 100, 100, 100),
                       (1, 50, 50, 50, 50),
                       (2, 50, 50, 50, 50)])
    results, aggregate = run_multi_symbol_backtest(
        cfg, symbols=["AAAUSDT", "BBBUSDT"], strategy_name="dca",
        dfs={"AAAUSDT": falling.copy(), "BBBUSDT": falling.copy()})
    check("joint: breaker triggered",
          aggregate["portfolio_breaker_triggered"] is True)
    check("joint: both stacks closed by the breaker, no later buys",
          all(s["dca_buys"] == 1 for s, _ in results)
          and all(list(t["reason"]) == ["portfolio-breaker"]
                  for _, t in results),
          f"got {[(s['dca_buys'], list(t['reason'])) for s, t in results]}")


def test_dca_cli_and_config():
    cfg = _cfg()
    out = apply_dca_overrides(cfg, interval_candles=12, amount_pct=5.0)
    check("cli: overrides land on the copy",
          out["strategy"]["dca"]["interval_candles"] == 12
          and out["strategy"]["dca"]["amount_pct"] == 5.0
          and out["strategy"]["dca"]["take_profit_pct"] == 10.0)
    check("cli: input config is never mutated",
          cfg["strategy"]["dca"]["interval_candles"] == 24
          and cfg["strategy"]["dca"]["amount_pct"] == 2.0)
    check("cli: no flags is a no-op",
          apply_dca_overrides(cfg) is cfg)
    parser = add_dca_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--dca-interval-candles", "6",
                              "--dca-take-profit-pct", "0"])
    check("cli: flags parse",
          args.dca_interval_candles == 6
          and args.dca_take_profit_pct == 0.0
          and args.dca_amount_pct is None)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    check("config: dca section ships the documented defaults",
          dca_params(real) == (24, 2.0, 10.0, 0),
          f"got {dca_params(real)}")
    check("config: live stays off (triple gate untouched)",
          real["live"]["enabled"] is False
          and real["live"]["confirm"] == "")


def test_grid_levels_invalid_fix():
    """Regression (2026-12-15): grid_levels used to accept nonsense
    — negative spacing put buy levels above the anchor with sell
    levels below them, zero spacing stacked every level on the
    anchor, wide spacing pushed buy levels to zero/negative
    prices, levels < 2 silently gave no levels. All raise now;
    valid grids are unchanged."""
    for name, args in [
            ("negative spacing", (100.0, 10, -1.0)),
            ("zero spacing", (100.0, 10, 0.0)),
            ("spacing to/below zero", (100.0, 10, 25.0)),
            ("levels 1", (100.0, 1, 1.0)),
            ("negative anchor", (-100.0, 10, 1.0)),
            ("NaN spacing", (100.0, 10, float("nan")))]:
        try:
            grid_levels(*args)
            check(f"grid fix: {name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"grid fix: {name} raises ValueError", True)
    lv = grid_levels(100.0, levels=10, spacing_pct=1.0)
    check("grid fix: valid grid unchanged",
          [round(b, 2) for b, _ in lv] == [99.0, 98.0, 97.0, 96.0, 95.0],
          f"got {[round(b, 2) for b, _ in lv]}")


if __name__ == "__main__":
    test_dca_params()
    test_dca_schedule_and_blended_cost()
    test_dca_take_profit_cycle_restarts()
    test_dca_cash_remainder_and_cap()
    test_dca_daily_loss_halt()
    test_dca_via_run_backtest_and_joint_breaker()
    test_dca_cli_and_config()
    test_grid_levels_invalid_fix()
    total = 41
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
