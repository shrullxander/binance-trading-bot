"""Tests for walk-forward validation (walkforward.py) + the
trailing-stop invalid-percent fix (strategy.trailing_stop_level).

No network, no API keys: walk-forward runs on fabricated klines
passed in as a DataFrame with a small parameter grid.
Run:  python test_walkforward.py
"""

import argparse
import math
import sys
from datetime import datetime, timedelta, timezone

from backtest import run_backtest
from market import klines_to_df
from strategy import trailing_stop_level
from tune import ema_param_grid
from walkforward import (_compound_pct, add_walkforward_arguments,
                         fold_windows, walk_forward)

failures = 0
total = 0


def check(name, cond, detail=""):
    global failures, total
    total += 1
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
                                  "rsi_overbought": 70}},
    }


def _prices(n=600):
    # Overlapping sine waves: repeated EMA crosses in both
    # directions, so tuning and both test folds actually trade.
    return [100.0 + 8.0 * math.sin(i / 25.0) + 3.0 * math.sin(i / 7.0)
            for i in range(n)]


def test_fold_windows():
    windows = fold_windows(1000, folds=3, train_pct=50.0)
    check("windows: 1000 candles / 3 folds / 50% train",
          windows == [(0, 500, 500, 666), (166, 666, 666, 832),
                      (332, 832, 832, 1000)], f"got {windows}")
    check("windows: train ends exactly where its test starts "
          "(no lookahead, no gap)",
          all(train_end == test_start
              for _, train_end, test_start, _ in windows))
    check("windows: test windows sequential, non-overlapping, "
          "cover to the last candle",
          windows[0][3] == windows[1][2]
          and windows[1][3] == windows[2][2]
          and windows[-1][3] == 1000)
    check("windows: fixed-size rolling train",
          all(train_end - train_start == 500
              for train_start, train_end, _, _ in windows))
    for name, kwargs in (
            ("folds=0", {"folds": 0}),
            ("folds=2.5", {"folds": 2.5}),
            ("train_pct=0", {"train_pct": 0}),
            ("train_pct=100", {"train_pct": 100}),
            ("train_pct=nan", {"train_pct": float("nan")}),
            ("too few candles", {"folds": 3})):
        n = 120 if name == "too few candles" else 1000
        try:
            fold_windows(n, **kwargs)
            check(f"windows: {name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"windows: {name} raises ValueError", True)


def test_compound():
    check("compound: +10% then -10% is -1%, not 0%",
          _compound_pct([10.0, -10.0]) == -1.0)
    check("compound: no folds is 0%", _compound_pct([]) == 0.0)


def test_walk_forward():
    cfg = _cfg()
    df = make_df(_prices())
    columns_before = list(df.columns)
    combos = ema_param_grid(ema_fast=(8, 12), ema_slow=(26,),
                            rsi_overbought=(60,),
                            trailing_stop_pct=(0.0, 1.0))
    report = walk_forward(cfg, df, "TESTUSDT", "1h", folds=2,
                          train_pct=50.0, combos=combos)
    check("wf: one report entry per fold", len(report["folds"]) == 2)
    check("wf: input frame not mutated",
          list(df.columns) == columns_before and len(df) == 600)
    check("wf: winning params come from the swept grid",
          all(f["params"] in combos for f in report["folds"]))
    check("wf: every test window starts after its train window ends",
          all(f["test_period_start"] > f["train_period_end"]
              for f in report["folds"]))
    check("wf: fold sizes are train 300 / test 150",
          all(f["train_candles"] == 300 and f["test_candles"] == 150
              for f in report["folds"]))
    agg = report["aggregate"]
    expected = _compound_pct(
        [f["out_of_sample"]["total_return_pct"]
         for f in report["folds"]])
    check("wf: aggregate OOS compounds the fold returns",
          agg["compounded_out_of_sample_return_pct"] == expected,
          f"{agg['compounded_out_of_sample_return_pct']} != {expected}")
    check("wf: aggregate OOS trades sum the folds",
          agg["out_of_sample_trades"] == sum(
              f["out_of_sample"]["trades"] for f in report["folds"]))
    check("wf: aggregate carries baseline + buy-and-hold compounds",
          "compounded_baseline_return_pct" in agg
          and "compounded_buy_and_hold_pct" in agg)
    # The fold-1 baseline is the untouched default config on that
    # exact test slice — the same number a plain backtest gives.
    summary, _ = run_backtest(cfg, symbol="TESTUSDT", interval="1h",
                              df=df.iloc[300:450].copy())
    check("wf: fold-1 baseline equals plain default backtest",
          report["folds"][0]["baseline_default"]["total_return_pct"]
          == summary["total_return_pct"])
    again = walk_forward(cfg, df, "TESTUSDT", "1h", folds=2,
                         train_pct=50.0, combos=combos)
    check("wf: deterministic on the same frame",
          again["aggregate"] == agg
          and [f["params"] for f in again["folds"]]
          == [f["params"] for f in report["folds"]])
    try:
        walk_forward(cfg, df, "TESTUSDT", "1h", strategy_name="grid",
                     combos=combos)
        check("wf: grid strategy raises ValueError", False,
              "no exception")
    except ValueError:
        check("wf: grid strategy raises ValueError", True)


def test_cli_defaults():
    parser = argparse.ArgumentParser()
    add_walkforward_arguments(parser)
    args = parser.parse_args([])
    check("cli: defaults are ema / 3 folds / 50% train",
          args.strategy == "ema" and args.folds == 3
          and args.train_pct == 50.0)


def test_trailing_stop_fix():
    check("trailing: valid level unchanged (1% below peak)",
          trailing_stop_level(100.0, 110.0, 1.0, 2.0) == 108.9)
    check("trailing: before activation still None",
          trailing_stop_level(100.0, 101.0, 1.0, 2.0) is None)
    check("trailing: 0 still disables",
          trailing_stop_level(100.0, 110.0, 0.0, 2.0) is None)
    # The bug: 100%+ put the stop at/below zero, where no candle
    # low can touch it — reported as on, protecting nothing.
    check("trailing: 100% is None, not a stop at zero",
          trailing_stop_level(100.0, 110.0, 100.0, 2.0) is None)
    check("trailing: 150% is None, not a negative stop",
          trailing_stop_level(100.0, 110.0, 150.0, 2.0) is None)
    check("trailing: negative activation is None",
          trailing_stop_level(100.0, 90.0, 1.0, -20.0) is None)
    check("trailing: NaN percent is None",
          trailing_stop_level(100.0, 110.0, float("nan"), 2.0) is None)
    check("trailing: inf peak is None",
          trailing_stop_level(100.0, float("inf"), 1.0, 2.0) is None)
    check("trailing: zero entry is None",
          trailing_stop_level(0.0, 110.0, 1.0, 2.0) is None)
    check("trailing: non-numeric percent is None, not a crash",
          trailing_stop_level(100.0, 110.0, "x", 2.0) is None)
    # End to end: a mistyped 150% trailing stop now behaves exactly
    # like trailing off (fixed stop-loss still applies), instead of
    # arming a stop below zero.
    df = make_df(_prices(400))
    cfg_off = _cfg()
    cfg_off["strategy"]["trailing_stop_pct"] = 0.0
    cfg_bad = _cfg()
    cfg_bad["strategy"]["trailing_stop_pct"] = 150.0
    off, _ = run_backtest(cfg_off, symbol="TESTUSDT", interval="1h",
                          df=df.copy())
    bad, _ = run_backtest(cfg_bad, symbol="TESTUSDT", interval="1h",
                          df=df.copy())
    check("trailing: 150% backtest == trailing-off backtest",
          bad["total_return_pct"] == off["total_return_pct"]
          and bad["trades"] == off["trades"],
          f"{bad['total_return_pct']}/{bad['trades']} vs "
          f"{off['total_return_pct']}/{off['trades']}")


if __name__ == "__main__":
    test_fold_windows()
    test_compound()
    test_walk_forward()
    test_cli_defaults()
    test_trailing_stop_fix()
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
