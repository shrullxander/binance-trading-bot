"""Tests for the Ichimoku Cloud variant
(strategy.compute_ichimoku / ichimoku_params /
add_ichimoku_signals, backtest integration, CLI overrides) and
for the unusable-fee fix (strategy.validate_fee_pct, every
backtest engine + paper/live state).

No network, no API keys: klines are fabricated from explicit
close prices passed in as a DataFrame. Run:  python test_ichimoku.py
"""

import argparse
import math
import os
import sys
from datetime import datetime, timedelta, timezone

from backtest import (STRATEGIES, add_ichimoku_arguments,
                      apply_ichimoku_overrides, load_config,
                      run_backtest, run_multi_symbol_backtest)
from bot import TraderState
from market import klines_to_df
from strategy import (add_ichimoku_indicators, add_ichimoku_signals,
                      compute_ichimoku, ichimoku_params,
                      validate_fee_pct)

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
    """Flat OHLC candles (open=high=low=close) from close prices."""
    rows = []
    for i, p in enumerate(prices):
        t = start + timedelta(hours=i)
        close_time = t + timedelta(hours=1, milliseconds=-1)
        rows.append([
            int(t.timestamp() * 1000),
            f"{p:.2f}", f"{p:.2f}", f"{p:.2f}", f"{p:.2f}", "1",
            int(close_time.timestamp() * 1000),
            "1000.0", 50, "5.0", "500.0", "0",
        ])
    return klines_to_df(rows)


def _cfg(ichimoku=None, vwap=None, breaker=None, fee_pct=0.1):
    ichi = {"tenkan_period": 2, "kijun_period": 3,
            "senkou_b_period": 4, "displacement": 2}
    if ichimoku:
        ichi.update(ichimoku)
    v = {"enabled": False, "mode": "rolling", "period": 5,
         "side": "above", "band_pct": 0.0}
    if vwap:
        v.update(vwap)
    risk = {"fee_pct": fee_pct, "position_size_pct": 10.0,
            "max_daily_loss_pct": 2.0}
    if breaker is not None:
        risk["portfolio_breaker"] = breaker
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": risk,
        "strategy": {"ema_fast": 3, "ema_slow": 8, "rsi_period": 5,
                     "rsi_overbought": 90,
                     "stop_loss_pct": 50.0,
                     "take_profit_pct": 50.0,
                     "trailing_stop_pct": 0.0,
                     "trailing_activation_pct": 2.0,
                     "ichimoku": ichi, "vwap": v,
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0},
                     "dca": {"interval_candles": 1, "amount_pct": 10.0,
                             "take_profit_pct": 0,
                             "max_buys_per_cycle": 0}},
    }


# Flat, then a rise through the cloud, then a fall back through it.
TREND = [100] * 10 + [101, 102, 104, 107, 110, 108, 105, 102, 99, 96]


def test_compute_lines():
    # Closes 10/12/14/16/18/20, windows 2/3/4, displacement 2.
    df = make_df([10, 12, 14, 16, 18, 20])
    lines = compute_ichimoku(df["high"], df["low"], df["close"],
                             tenkan_period=2, kijun_period=3,
                             senkou_b_period=4, displacement=2)
    check("lines: Tenkan is the 2-candle midpoint",
          lines["ichimoku_tenkan"].iloc[3] == 15.0)
    check("lines: Kijun is the 3-candle midpoint",
          lines["ichimoku_kijun"].iloc[3] == 14.0)
    check("lines: warm-up candles are NaN",
          math.isnan(lines["ichimoku_tenkan"].iloc[0])
          and math.isnan(lines["ichimoku_kijun"].iloc[1]))
    # Span A raw at candle 2 is (13 + 12) / 2 = 12.5, displaced
    # 2 forward to candle 4; Span B raw at candle 3 is the
    # 4-candle midpoint 13, displaced to candle 5.
    check("lines: Senkou A displaced forward, not look-ahead",
          lines["ichimoku_senkou_a"].iloc[4] == 12.5
          and math.isnan(lines["ichimoku_senkou_a"].iloc[3]))
    check("lines: Senkou B displaced forward",
          lines["ichimoku_senkou_b"].iloc[5] == 13.0)
    # Candle 4 has Span A but no Span B yet: no cloud, never a
    # one-edged cloud made of Span A alone.
    check("lines: cloud is NaN until both spans exist",
          math.isnan(lines["ichimoku_cloud_top"].iloc[4])
          and math.isnan(lines["ichimoku_cloud_bottom"].iloc[4]))
    check("lines: cloud top/bottom are the span max/min",
          lines["ichimoku_cloud_top"].iloc[5] == 14.5
          and lines["ichimoku_cloud_bottom"].iloc[5] == 13.0)
    check("lines: Chikou holds the current close (plotted back)",
          list(lines["ichimoku_chikou"]) == [10, 12, 14, 16, 18, 20])
    # Textbook defaults: Tenkan from candle 8, Kijun from 25,
    # Span A from 51, the full cloud only from 52-1+26 = 77.
    df = make_df([100] * 100)
    lines = compute_ichimoku(df["high"], df["low"], df["close"])
    check("lines: default warm-ups (9/26/52/26)",
          math.isnan(lines["ichimoku_tenkan"].iloc[7])
          and lines["ichimoku_tenkan"].iloc[8] == 100.0
          and math.isnan(lines["ichimoku_kijun"].iloc[24])
          and lines["ichimoku_kijun"].iloc[25] == 100.0
          and math.isnan(lines["ichimoku_senkou_a"].iloc[50])
          and lines["ichimoku_senkou_a"].iloc[51] == 100.0
          and math.isnan(lines["ichimoku_cloud_top"].iloc[76])
          and lines["ichimoku_cloud_top"].iloc[77] == 100.0)
    out = add_ichimoku_indicators(make_df(TREND), 2, 3, 4, 2)
    check("add_ichimoku_indicators adds the columns",
          {"ichimoku_tenkan", "ichimoku_kijun", "ichimoku_senkou_a",
           "ichimoku_senkou_b", "ichimoku_cloud_top",
           "ichimoku_cloud_bottom", "ichimoku_chikou"}
          <= set(out.columns))
    for name, kwargs in [("tenkan 1", {"tenkan_period": 1}),
                         ("tenkan = kijun", {"tenkan_period": 26}),
                         ("kijun > senkou_b", {"kijun_period": 60}),
                         ("displacement 0", {"displacement": 0}),
                         ("displacement 2.5", {"displacement": 2.5})]:
        try:
            compute_ichimoku(df["high"], df["low"], df["close"],
                             **kwargs)
            check(f"lines: {name} raises", False)
        except ValueError:
            check(f"lines: {name} raises", True)


def _signal_df(closes, tenkan, kijun, cloud_top, cloud_bottom):
    df = make_df(closes)
    df["ichimoku_tenkan"] = tenkan
    df["ichimoku_kijun"] = kijun
    df["ichimoku_cloud_top"] = cloud_top
    df["ichimoku_cloud_bottom"] = cloud_bottom
    return add_ichimoku_signals(df, displacement=2)


def test_params_and_signals():
    check("params: absent section = textbook 9/26/52/26",
          ichimoku_params({}) == (9, 26, 52, 26)
          and ichimoku_params(_cfg()) == (2, 3, 4, 2))
    for name, section in [("tenkan bool", {"tenkan_period": True}),
                          ("kijun text", {"kijun_period": "slow"}),
                          ("inverted windows",
                           {"tenkan_period": 26, "kijun_period": 9}),
                          ("displacement 0", {"displacement": 0})]:
        try:
            ichimoku_params({"strategy": {"ichimoku": section}})
            check(f"params: {name} raises", False)
        except ValueError:
            check(f"params: {name} raises", True)

    df = add_ichimoku_signals(
        add_ichimoku_indicators(make_df(TREND), 2, 3, 4, 2), 2)
    sig = list(df["signal"])
    check("signals: no BUY on the flat stretch / first uptick",
          "BUY" not in sig[:11], f"got {sig[:11]}")
    check("signals: BUY on the Tenkan/Kijun cross above the cloud",
          sig[11] == "BUY", f"got {sig[11]}")
    check("signals: SELL on the bearish cross / cloud breakdown",
          sig[16] == "SELL", f"got {sig[16]}")
    check("signals: exactly one BUY in the trend",
          sig.count("BUY") == 1, f"got {sig}")
    # Flat market: every line equals the price, nothing crosses.
    df = add_ichimoku_signals(
        add_ichimoku_indicators(make_df([100] * 30), 2, 3, 4, 2), 2)
    check("signals: flat market never signals",
          set(df["signal"]) == {"HOLD"})

    # Fabricated lines pin the signal rules one at a time.
    # Cross up but close still below the cloud top: weak signal,
    # no BUY. (Chikou is fine: 105 > 100 two candles ago.)
    df = _signal_df([100, 102, 105], [99, 100, 103], [100, 100, 102],
                    [110, 110, 110], [108, 108, 108])
    check("signals: cross below the cloud never buys",
          df["signal"].iloc[2] == "HOLD")
    # Cloud breakout with Tenkan already above Kijun (no fresh
    # cross): BUY once the close clears the cloud top.
    df = _signal_df([100, 103, 106], [104, 105, 106],
                    [102, 103, 104], [105, 105, 105],
                    [103, 103, 103])
    check("signals: cloud breakout buys",
          df["signal"].iloc[2] == "BUY")
    # Same breakout, but the close is below the close 2 candles
    # ago: Chikou does not confirm, no BUY.
    df = _signal_df([110, 103, 106], [104, 105, 106],
                    [102, 103, 104], [105, 105, 105],
                    [103, 103, 103])
    check("signals: Chikou blocks the unconfirmed breakout",
          df["signal"].iloc[2] == "HOLD")
    # Close crossing below the cloud bottom sells even with no
    # Tenkan/Kijun cross.
    df = _signal_df([110, 108, 104], [109, 108, 107],
                    [106, 106, 106], [107, 107, 107],
                    [105, 105, 105])
    check("signals: cloud breakdown sells",
          df["signal"].iloc[2] == "SELL")
    try:
        add_ichimoku_signals(make_df(TREND), displacement=0)
        check("signals: displacement 0 raises", False)
    except ValueError:
        check("signals: displacement 0 raises", True)


def test_backtest_integration():
    summary, trades = run_backtest(_cfg(), df=make_df(TREND),
                                   strategy_name="ichimoku")
    check("backtest: one trend round trip",
          summary["trades"] == 1 and summary["wins"] == 1,
          f"got {summary['trades']} trades")
    check("backtest: entry on the cross, signal exit on the way down",
          len(trades) == 1
          and trades.iloc[0]["entry_price"] == 102.0
          and trades.iloc[0]["exit_price"] == 105.0
          and trades.iloc[0]["reason"] == "signal",
          f"got {trades.to_dict('records')}")
    check("backtest: summary records the ichimoku parameters",
          summary["strategy"] == "ichimoku"
          and summary["ichimoku_tenkan_period"] == 2
          and summary["ichimoku_kijun_period"] == 3
          and summary["ichimoku_senkou_b_period"] == 4
          and summary["ichimoku_displacement"] == 2)
    check("backtest: warm-up drops senkou_b + displacement + 2",
          summary["candles"] == len(TREND) - 8,
          f"got {summary['candles']}")
    check("backtest: ichimoku is a --compare variant",
          "ichimoku" in STRATEGIES)
    # The VWAP entry filter composes: side=below demands the BUY
    # close (102) at/below the rolling-5 VWAP (~100.6), so the
    # entry is filtered and counted.
    summary, _ = run_backtest(
        _cfg(vwap={"enabled": True, "side": "below"}),
        df=make_df(TREND), strategy_name="ichimoku")
    check("backtest: VWAP filter gates ichimoku entries",
          summary["vwap_enabled"] and summary["vwap_filtered_buys"] == 1
          and summary["trades"] == 0,
          f"got filtered {summary['vwap_filtered_buys']}, "
          f"trades {summary['trades']}")
    # Joint multi-symbol engine (portfolio breaker on) likewise.
    cfg = _cfg(breaker={"enabled": True, "max_drawdown_pct": 50.0})
    results, aggregate = run_multi_symbol_backtest(
        cfg, symbols=["AAAUSDT", "BBBUSDT"],
        strategy_name="ichimoku",
        dfs={"AAAUSDT": make_df(TREND), "BBBUSDT": make_df(TREND)})
    check("backtest: joint engine runs ichimoku per symbol",
          len(results) == 2
          and all(s["strategy"] == "ichimoku" and s["trades"] == 1
                  for s, _ in results)
          and aggregate["ichimoku_tenkan_period"] == 2
          and aggregate["ichimoku_displacement"] == 2)
    # A bad ichimoku config fails loudly, naming the key.
    try:
        run_backtest(_cfg(ichimoku={"tenkan_period": 3}),
                     df=make_df(TREND), strategy_name="ichimoku")
        check("backtest: non-nesting windows raise", False)
    except ValueError as exc:
        check("backtest: non-nesting windows raise",
              "tenkan" in str(exc))


def test_cli_and_config():
    cfg = _cfg()
    out = apply_ichimoku_overrides(cfg, tenkan_period=9,
                                   displacement=13)
    check("cli: overrides land on the copy",
          out["strategy"]["ichimoku"]["tenkan_period"] == 9
          and out["strategy"]["ichimoku"]["displacement"] == 13
          and out["strategy"]["ichimoku"]["kijun_period"] == 3)
    check("cli: input config is never mutated",
          cfg["strategy"]["ichimoku"]["tenkan_period"] == 2)
    check("cli: no flags is a no-op",
          apply_ichimoku_overrides(cfg) is cfg)
    parser = add_ichimoku_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--ichimoku-tenkan-period", "9",
                              "--ichimoku-kijun-period", "26",
                              "--ichimoku-senkou-b-period", "52",
                              "--ichimoku-displacement", "26"])
    check("cli: flags parse",
          (args.ichimoku_tenkan_period, args.ichimoku_kijun_period,
           args.ichimoku_senkou_b_period,
           args.ichimoku_displacement) == (9, 26, 52, 26))
    args = parser.parse_args([])
    check("cli: flags default to None (config wins)",
          args.ichimoku_tenkan_period is None
          and args.ichimoku_displacement is None)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    check("config: ichimoku ships textbook 9/26/52/26",
          ichimoku_params(real) == (9, 26, 52, 26),
          f"got {ichimoku_params(real)}")
    check("config: live stays off (triple gate untouched)",
          real["live"]["enabled"] is False
          and real["live"]["confirm"] == "")


def test_unusable_fee_fix():
    """Regression (2026-12-27): risk.fee_pct was never validated.
    A negative fee bought more than the spend paid for
    (qty = spend / (price * (1 + fee))) and sold above market
    value (proceeds = qty * price * (1 - fee)) — a backtest
    printing profit from a typo; 100%+ made exit proceeds zero
    or negative; NaN/inf poisoned every balance. Unusable values
    now refuse to start in every backtest engine (signal, grid,
    DCA, joint) and in paper/live TraderState. 0 stays valid:
    a fee-free run is a legitimate what-if."""
    check("fix: valid fees pass through (0 included)",
          validate_fee_pct(0.1) == 0.1 and validate_fee_pct(0) == 0.0)
    for name, fee in [("negative fee", -10.0),
                      ("fee 100", 100.0),
                      ("fee 150", 150.0),
                      ("NaN fee", float("nan")),
                      ("inf fee", float("inf")),
                      ("text fee", "free")]:
        try:
            validate_fee_pct(fee)
            check(f"fix: {name} raises", False)
        except ValueError:
            check(f"fix: {name} raises", True)
    # Every backtest engine refuses a negative fee.
    for strategy_name in ("ichimoku", "ema", "grid", "dca"):
        try:
            run_backtest(_cfg(fee_pct=-10.0), df=make_df(TREND),
                         strategy_name=strategy_name)
            check(f"fix: {strategy_name} refuses negative fee", False)
        except ValueError as exc:
            check(f"fix: {strategy_name} refuses negative fee",
                  "fee_pct" in str(exc))
    # Joint multi-symbol engine likewise.
    cfg = _cfg(fee_pct=100.0,
               breaker={"enabled": True, "max_drawdown_pct": 50.0})
    try:
        run_multi_symbol_backtest(
            cfg, symbols=["AAAUSDT", "BBBUSDT"],
            strategy_name="ichimoku",
            dfs={"AAAUSDT": make_df(TREND),
                 "BBBUSDT": make_df(TREND)})
        check("fix: joint engine refuses fee 100", False)
    except ValueError as exc:
        check("fix: joint engine refuses fee 100",
              "fee_pct" in str(exc))
    # Paper/live state refuses at construction; fee 0 still runs.
    try:
        TraderState(_cfg(fee_pct=-0.1))
        check("fix: paper/live state refuses negative fee", False)
    except ValueError as exc:
        check("fix: paper/live state refuses negative fee",
              "fee_pct" in str(exc))
    summary, _ = run_backtest(_cfg(fee_pct=0.0), df=make_df(TREND),
                              strategy_name="ichimoku")
    check("fix: fee 0 backtest still runs",
          summary["trades"] == 1 and summary["total_pnl_usdt"] > 0)


if __name__ == "__main__":
    test_compute_lines()
    test_params_and_signals()
    test_backtest_integration()
    test_cli_and_config()
    test_unusable_fee_fix()
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
