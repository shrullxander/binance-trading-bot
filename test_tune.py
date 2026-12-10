"""Tests for parameter tuning (tune.py) + the empty-symbol-list fix
(backtest.aggregate_summaries / run_multi_symbol_backtest /
print_multi_symbol).

No network, no API keys: tuning runs on fabricated klines passed in
as a DataFrame, and the empty-list checks never fetch anything.
Run:  python test_tune.py
"""

import random
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from backtest import (aggregate_summaries, load_config,
                      print_multi_symbol, run_backtest,
                      run_multi_symbol_backtest)
from market import klines_to_df
from tune import (apply_params, check_grid_size, ema_param_grid,
                  format_params, parse_number_list, profit_factor,
                  rsi_macd_param_grid, tune_strategy)

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


def make_df(prices, start=datetime(2026, 11, 1, tzinfo=timezone.utc)):
    """Fabricate klines from a close-price series (choppy OHLC)."""
    rows = []
    for i, c in enumerate(prices):
        t = start + timedelta(hours=i)
        close_time = t + timedelta(hours=1, milliseconds=-1)
        o = prices[i - 1] if i else c
        rows.append([
            int(t.timestamp() * 1000),
            f"{o:.2f}", f"{max(o, c) * 1.002:.2f}",
            f"{min(o, c) * 0.998:.2f}", f"{c:.2f}", "10.0",
            int(close_time.timestamp() * 1000),
            "1000.0", 50, "5.0", "500.0", "0",
        ])
    return klines_to_df(rows)


def _cfg():
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 10.0,
                 "max_daily_loss_pct": 2.0},
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 60, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0,
                     "rsi_macd": {"macd_fast": 12, "macd_slow": 26,
                                  "macd_signal": 9, "rsi_period": 14,
                                  "rsi_oversold": 30,
                                  "rsi_overbought": 70},
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0}},
    }


def _walk(n, start=100.0, drift=0.0, vol=0.01, seed=7):
    rng = random.Random(seed)
    prices = [start]
    for _ in range(n - 1):
        prices.append(prices[-1] * (1 + drift + rng.gauss(0, vol)))
    return prices


# --------------------------------------------------------------------------
# Grid parsing / construction
# --------------------------------------------------------------------------
def test_parse_number_list():
    check("parse: ints from comma list",
          parse_number_list("8,12,20", int) == [8, 12, 20])
    check("parse: floats with spaces",
          parse_number_list("2.0, 1.5") == [2.0, 1.5])
    check("parse: single value",
          parse_number_list("14", int) == [14])
    for bad in ("", " , ", "8,xx,20"):
        try:
            parse_number_list(bad, int)
            check(f"parse: {bad!r} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"parse: {bad!r} raises ValueError", True)


def test_param_grids():
    ema = ema_param_grid()
    check("grid: default EMA grid is 24 combos",
          len(ema) == 24, f"got {len(ema)}")
    check("grid: EMA combos carry all keys",
          all(set(c) == {"ema_fast", "ema_slow", "rsi_period",
                         "rsi_overbought", "stop_loss_pct",
                         "take_profit_pct", "trailing_stop_pct",
                         "trailing_activation_pct"} for c in ema))
    check("grid: EMA first combo is the grid's first corner",
          ema[0] == {"ema_fast": 8, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 60, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 0.0,
                     "trailing_activation_pct": 2.0},
          f"got {ema[0]}")
    check("grid: EMA grid covers both trailing settings",
          {c["trailing_stop_pct"] for c in ema} == {0.0, 1.0})
    rm = rsi_macd_param_grid()
    check("grid: default RSI+MACD grid is 16 combos",
          len(rm) == 16, f"got {len(rm)}")
    check("grid: RSI+MACD combos carry all keys",
          all(set(c) == {"macd_fast", "macd_slow", "macd_signal",
                         "rsi_period", "rsi_oversold", "rsi_overbought",
                         "stop_loss_pct", "take_profit_pct",
                         "trailing_stop_pct", "trailing_activation_pct"}
              for c in rm))
    try:
        check_grid_size(ema_param_grid(ema_fast=(1, 2, 3, 4, 5, 6, 7, 8),
                                       ema_slow=(26, 50),
                                       rsi_overbought=(60, 70),
                                       trailing_stop_pct=(0.0, 1.0)),
                        max_combos=10)
        check("grid: oversized grid raises ValueError", False,
              "no exception")
    except ValueError:
        check("grid: oversized grid raises ValueError", True)


def test_apply_params():
    cfg = _cfg()
    tuned = apply_params(cfg, "ema", {
        "ema_fast": 8, "ema_slow": 50, "rsi_period": 7,
        "rsi_overbought": 70, "stop_loss_pct": 3.0,
        "take_profit_pct": 6.0, "trailing_stop_pct": 0.0,
        "trailing_activation_pct": 1.5})
    check("apply: EMA keys land at strategy top level",
          (tuned["strategy"]["ema_fast"],
           tuned["strategy"]["ema_slow"],
           tuned["strategy"]["rsi_period"],
           tuned["strategy"]["rsi_overbought"]) == (8, 50, 7, 70))
    check("apply: exits land at strategy top level",
          (tuned["strategy"]["stop_loss_pct"],
           tuned["strategy"]["take_profit_pct"],
           tuned["strategy"]["trailing_stop_pct"],
           tuned["strategy"]["trailing_activation_pct"])
          == (3.0, 6.0, 0.0, 1.5))
    check("apply: base config is not mutated",
          cfg["strategy"]["ema_fast"] == 12
          and cfg["strategy"]["stop_loss_pct"] == 2.0)
    tuned_rm = apply_params(cfg, "rsi_macd", {
        "macd_fast": 9, "macd_slow": 19, "macd_signal": 14,
        "rsi_period": 10, "rsi_oversold": 25, "rsi_overbought": 75,
        "stop_loss_pct": 1.0, "take_profit_pct": 3.0,
        "trailing_stop_pct": 2.0, "trailing_activation_pct": 3.0})
    check("apply: RSI+MACD keys land under strategy.rsi_macd",
          (tuned_rm["strategy"]["rsi_macd"]["macd_fast"],
           tuned_rm["strategy"]["rsi_macd"]["macd_slow"],
           tuned_rm["strategy"]["rsi_macd"]["macd_signal"],
           tuned_rm["strategy"]["rsi_macd"]["rsi_oversold"])
          == (9, 19, 14, 25))
    check("apply: RSI+MACD exits still land at top level",
          (tuned_rm["strategy"]["stop_loss_pct"],
           tuned_rm["strategy"]["trailing_stop_pct"]) == (1.0, 2.0))
    try:
        apply_params(cfg, "grid", {})
        check("apply: unknown strategy raises ValueError", False,
              "no exception")
    except ValueError:
        check("apply: unknown strategy raises ValueError", True)


# --------------------------------------------------------------------------
# Profit factor
# --------------------------------------------------------------------------
def test_profit_factor():
    trades = pd.DataFrame([{"pnl_usdt": 10.0}, {"pnl_usdt": 5.0},
                           {"pnl_usdt": -5.0}, {"pnl_usdt": -10.0}])
    check("pf: 15 gross win / 15 gross loss = 1.0",
          profit_factor(trades) == 1.0,
          f"got {profit_factor(trades)}")
    check("pf: no losing trades -> None, not infinity",
          profit_factor(pd.DataFrame([{"pnl_usdt": 3.0}])) is None)
    check("pf: no trades -> None",
          profit_factor(pd.DataFrame(columns=["pnl_usdt"])) is None)
    check("pf: all losses -> 0.0",
          profit_factor(pd.DataFrame([{"pnl_usdt": -4.0}])) == 0.0)


# --------------------------------------------------------------------------
# Tuning on synthetic data
# --------------------------------------------------------------------------
def test_tune_strategy():
    cfg = _cfg()
    df = make_df(_walk(400, drift=0.0005, vol=0.012))
    combos = ema_param_grid(ema_fast=(8, 12), ema_slow=(26,),
                            rsi_overbought=(60,),
                            trailing_stop_pct=(0.0,))
    rows = tune_strategy(cfg, df, "TESTUSDT", "1h", "ema", combos)
    check("tune: one row per combination",
          len(rows) == 2, f"got {len(rows)}")
    check("tune: rows ranked by return, best first",
          rows[0]["total_return_pct"] >= rows[1]["total_return_pct"],
          f"{[r['total_return_pct'] for r in rows]}")
    check("tune: best row is the max return",
          rows[0]["total_return_pct"]
          == max(r["total_return_pct"] for r in rows))
    check("tune: rows carry params + profit factor + drawdown",
          all("params" in r and "profit_factor" in r
              and "max_drawdown_pct" in r for r in rows))
    check("tune: params in the rows are the grid combos",
          {r["params"]["ema_fast"] for r in rows} == {8, 12})
    # The default-config combination must reproduce run_backtest
    # exactly — tuning is the same engine, only the parameters move.
    base = tune_strategy(cfg, df, "TESTUSDT", "1h", "ema",
                         [{"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                           "rsi_overbought": 60, "stop_loss_pct": 2.0,
                           "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                           "trailing_activation_pct": 2.0}])
    summary, _ = run_backtest(cfg, symbol="TESTUSDT", strategy_name="ema",
                              df=df.copy())
    check("tune: default combo matches plain run_backtest",
          base[0]["total_return_pct"] == summary["total_return_pct"]
          and base[0]["trades"] == summary["trades"],
          f"tune {base[0]['total_return_pct']}%/{base[0]['trades']} vs "
          f"backtest {summary['total_return_pct']}%/{summary['trades']}")
    # Determinism: the same frame + grid gives identical rows.
    rows2 = tune_strategy(cfg, df, "TESTUSDT", "1h", "ema", combos)
    check("tune: deterministic — same input, same rows",
          rows == rows2)
    # RSI + MACD tunes on the same frame too.
    rm_rows = tune_strategy(cfg, df, "TESTUSDT", "1h", "rsi_macd",
                            rsi_macd_param_grid(
                                macd_fast=(12,), macd_slow=(26,),
                                macd_signal=(9,), rsi_oversold=(30,),
                                rsi_overbought=(70,),
                                trailing_stop_pct=(0.0,)))
    check("tune: RSI+MACD single combo runs",
          len(rm_rows) == 1 and "params" in rm_rows[0]
          and rm_rows[0]["params"]["macd_fast"] == 12)
    # Too few candles: the backtester's ValueError propagates
    # instead of an empty table.
    try:
        tune_strategy(cfg, make_df(_walk(10)), "TESTUSDT", "1h", "ema",
                      ema_param_grid(ema_fast=(12,), ema_slow=(26,),
                                     rsi_overbought=(60,),
                                     trailing_stop_pct=(0.0,)))
        check("tune: short data raises ValueError", False, "no exception")
    except ValueError:
        check("tune: short data raises ValueError", True)


def test_format_params():
    ema_s = format_params("ema", {
        "ema_fast": 8, "ema_slow": 26, "rsi_period": 14,
        "rsi_overbought": 60, "stop_loss_pct": 2.0,
        "take_profit_pct": 4.0, "trailing_stop_pct": 0.0,
        "trailing_activation_pct": 2.0})
    check("format: EMA trailing off reads 'off'",
          ema_s == "fast=8 slow=26 rsi=14 ob=60 sl=2 tp=4 trail=off",
          f"got {ema_s!r}")
    rm_s = format_params("rsi_macd", {
        "macd_fast": 9, "macd_slow": 26, "macd_signal": 14,
        "rsi_period": 14, "rsi_oversold": 25, "rsi_overbought": 70,
        "stop_loss_pct": 1.0, "take_profit_pct": 3.0,
        "trailing_stop_pct": 1.0, "trailing_activation_pct": 2.0})
    check("format: RSI+MACD trailing reads '1@2'",
          rm_s == "macd=9/26/14 rsi=14 os=25 ob=70 sl=1 tp=3 trail=1@2",
          f"got {rm_s!r}")


# --------------------------------------------------------------------------
# Empty-symbol-list fix (backtest.py)
# --------------------------------------------------------------------------
def test_empty_symbol_list():
    for fn_name, fn in (
            ("aggregate_summaries", lambda: aggregate_summaries([])),
            ("run_multi_symbol_backtest",
             lambda: run_multi_symbol_backtest(_cfg(), symbols=[])),
            ("print_multi_symbol",
             lambda: print_multi_symbol([], {"symbols": []}))):
        try:
            fn()
            check(f"empty list: {fn_name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"empty list: {fn_name} raises ValueError", True)
        except Exception as exc:  # noqa: BLE001 - the old crash was IndexError
            check(f"empty list: {fn_name} raises ValueError", False,
                  f"raised {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    test_parse_number_list()
    test_param_grids()
    test_apply_params()
    test_profit_factor()
    test_tune_strategy()
    test_format_params()
    test_empty_symbol_list()
    total = 37
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
