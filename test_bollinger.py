"""Tests for the Bollinger Bands mean-reversion variant
(strategy.compute_bollinger_bands / bollinger_params /
add_bollinger_signals, backtest integration, CLI overrides) and
for the inverted fixed-exit fix
(strategy.validate_fixed_exit_pcts, backtest + paper/live state).

No network, no API keys: klines are fabricated from explicit
close prices passed in as a DataFrame. Run:  python test_bollinger.py
"""

import argparse
import math
import os
import sys
from datetime import datetime, timedelta, timezone

from backtest import (STRATEGIES, add_bollinger_arguments,
                      apply_bollinger_overrides, load_config,
                      run_backtest, run_multi_symbol_backtest)
from bot import TraderState
from market import klines_to_df
from strategy import (add_bollinger_indicators, add_bollinger_signals,
                      bollinger_params, compute_bollinger_bands,
                      validate_fixed_exit_pcts)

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


def _cfg(bollinger=None, vwap=None, breaker=None,
         stop_loss_pct=50.0, take_profit_pct=50.0):
    bb = {"period": 5, "num_std": 1.0}
    if bollinger:
        bb.update(bollinger)
    v = {"enabled": False, "mode": "rolling", "period": 5,
         "side": "above", "band_pct": 0.0}
    if vwap:
        v.update(vwap)
    risk = {"fee_pct": 0.1, "position_size_pct": 10.0,
            "max_daily_loss_pct": 2.0}
    if breaker is not None:
        risk["portfolio_breaker"] = breaker
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": risk,
        "strategy": {"ema_fast": 3, "ema_slow": 8, "rsi_period": 5,
                     "rsi_overbought": 90,
                     "stop_loss_pct": stop_loss_pct,
                     "take_profit_pct": take_profit_pct,
                     "trailing_stop_pct": 0.0,
                     "trailing_activation_pct": 2.0,
                     "bollinger": bb, "vwap": v,
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0},
                     "dca": {"interval_candles": 1, "amount_pct": 10.0,
                             "take_profit_pct": 0,
                             "max_buys_per_cycle": 0}},
    }


# Dip below the lower band, re-cross above it, revert to the mean.
DIP = [100] * 10 + [92, 90, 93, 96, 99, 102]


def test_compute_bands():
    # Closes 10/12/14, period 3, 1 std: middle 12, POPULATION std
    # sqrt(8/3) = 1.633 (sample std would be 2.0 and widen bands).
    df = make_df([10, 12, 14])
    bands = compute_bollinger_bands(df["close"], period=3, num_std=1.0)
    check("bands: warm-up candles are NaN",
          math.isnan(bands["bb_middle"].iloc[0])
          and math.isnan(bands["bb_middle"].iloc[1]))
    check("bands: middle is the SMA",
          abs(bands["bb_middle"].iloc[2] - 12.0) < 1e-9)
    check("bands: population std (ddof=0), not sample std",
          abs(bands["bb_upper"].iloc[2] - (12 + math.sqrt(8 / 3))) < 1e-9
          and abs(bands["bb_lower"].iloc[2] - (12 - math.sqrt(8 / 3))) < 1e-9,
          f"got upper {bands['bb_upper'].iloc[2]}")
    check("bands: %B positions the close inside the bands",
          abs(bands["bb_percent_b"].iloc[2]
              - (14 - bands["bb_lower"].iloc[2])
              / (bands["bb_upper"].iloc[2]
                 - bands["bb_lower"].iloc[2])) < 1e-9)
    # Flat window: zero width, %B undefined (NaN), never fabricated.
    bands = compute_bollinger_bands(make_df([100] * 6)["close"],
                                    period=5, num_std=2.0)
    check("bands: flat window collapses, %B is NaN",
          bands["bb_upper"].iloc[5] == bands["bb_lower"].iloc[5] == 100.0
          and math.isnan(bands["bb_percent_b"].iloc[5]))
    out = add_bollinger_indicators(make_df(DIP), period=5, num_std=1.0)
    check("add_bollinger_indicators adds the columns",
          {"bb_middle", "bb_upper", "bb_lower", "bb_percent_b"}
          <= set(out.columns))
    for name, kwargs in [("period 1", {"period": 1}),
                         ("period 2.5", {"period": 2.5}),
                         ("num_std 0", {"num_std": 0}),
                         ("num_std negative", {"num_std": -2.0}),
                         ("num_std NaN", {"num_std": float("nan")})]:
        try:
            compute_bollinger_bands(df["close"], **kwargs)
            check(f"bands: {name} raises", False)
        except ValueError:
            check(f"bands: {name} raises", True)


def test_params_and_signals():
    check("params: absent section = textbook 20 / 2.0",
          bollinger_params({}) == (20, 2.0)
          and bollinger_params(_cfg()) == (5, 1.0))
    for name, section in [("period 1", {"period": 1}),
                          ("period bool", {"period": True}),
                          ("num_std 0", {"num_std": 0}),
                          ("num_std text", {"num_std": "wide"})]:
        try:
            bollinger_params({"strategy": {"bollinger": section}})
            check(f"params: {name} raises", False)
        except ValueError:
            check(f"params: {name} raises", True)

    df = add_bollinger_signals(
        add_bollinger_indicators(make_df(DIP), period=5, num_std=1.0))
    sig = list(df["signal"])
    check("signals: no BUY while closing under the lower band",
          sig[10] == "HOLD" and sig[11] == "HOLD",
          f"got {sig[10]}, {sig[11]}")
    check("signals: BUY on the re-cross above the lower band",
          sig[12] == "BUY", f"got {sig[12]}")
    check("signals: SELL when the close reaches the middle band",
          sig[13] == "SELL", f"got {sig[13]}")
    check("signals: exactly one BUY in the dip",
          sig.count("BUY") == 1, f"got {sig}")
    # Flat market then a one-tick uptick: bands were collapsed, so
    # the uptick is not a re-cross.
    df = add_bollinger_signals(add_bollinger_indicators(
        make_df([100] * 10 + [101]), period=5, num_std=2.0))
    check("signals: flat window never buys the uptick",
          "BUY" not in list(df["signal"]))
    # Textbook defaults on a longer dip: BUY then mean-reached SELL.
    prices = [100 + i * 0.1 for i in range(25)] + [95, 93, 96, 99, 103]
    df = add_bollinger_signals(
        add_bollinger_indicators(make_df(prices), period=20, num_std=2.0))
    sig = list(df["signal"])
    check("signals: 20/2.0 dip buys the re-cross, sells at the mean",
          sig[27] == "BUY" and sig[29] == "SELL",
          f"got {sig[25:]}")


def test_backtest_integration():
    summary, trades = run_backtest(_cfg(), df=make_df(DIP),
                                   strategy_name="bollinger")
    check("backtest: one mean-reversion round trip",
          summary["trades"] == 1 and summary["wins"] == 1,
          f"got {summary['trades']} trades")
    check("backtest: entry on re-cross, signal exit at the mean",
          len(trades) == 1
          and trades.iloc[0]["entry_price"] == 93.0
          and trades.iloc[0]["exit_price"] == 96.0
          and trades.iloc[0]["reason"] == "signal",
          f"got {trades.to_dict('records')}")
    check("backtest: summary records the bollinger parameters",
          summary["strategy"] == "bollinger"
          and summary["bollinger_period"] == 5
          and summary["bollinger_num_std"] == 1.0)
    check("backtest: warm-up drops period + 2 candles",
          summary["candles"] == len(DIP) - 7,
          f"got {summary['candles']}")
    check("backtest: bollinger is a --compare variant",
          "bollinger" in STRATEGIES)
    # The VWAP entry filter composes: BUY close 93 is below the
    # rolling-5 VWAP (95), so the entry is filtered and counted.
    summary, _ = run_backtest(_cfg(vwap={"enabled": True}),
                              df=make_df(DIP),
                              strategy_name="bollinger")
    check("backtest: VWAP filter gates bollinger entries",
          summary["vwap_enabled"] and summary["vwap_filtered_buys"] == 1
          and summary["trades"] == 0,
          f"got filtered {summary['vwap_filtered_buys']}, "
          f"trades {summary['trades']}")
    # Joint multi-symbol engine (portfolio breaker on) likewise.
    cfg = _cfg(breaker={"enabled": True, "max_drawdown_pct": 50.0})
    results, aggregate = run_multi_symbol_backtest(
        cfg, symbols=["AAAUSDT", "BBBUSDT"], strategy_name="bollinger",
        dfs={"AAAUSDT": make_df(DIP), "BBBUSDT": make_df(DIP)})
    check("backtest: joint engine runs bollinger per symbol",
          len(results) == 2
          and all(s["strategy"] == "bollinger" and s["trades"] == 1
                  for s, _ in results)
          and aggregate["bollinger_period"] == 5
          and aggregate["bollinger_num_std"] == 1.0)
    # A bad bollinger config fails loudly, naming the key.
    try:
        run_backtest(_cfg(bollinger={"num_std": 0}), df=make_df(DIP),
                     strategy_name="bollinger")
        check("backtest: num_std 0 raises", False)
    except ValueError as exc:
        check("backtest: num_std 0 raises", "num_std" in str(exc))


def test_cli_and_config():
    cfg = _cfg()
    out = apply_bollinger_overrides(cfg, period=10, num_std=2.5)
    check("cli: overrides land on the copy",
          out["strategy"]["bollinger"] == {"period": 10, "num_std": 2.5})
    check("cli: input config is never mutated",
          cfg["strategy"]["bollinger"] == {"period": 5, "num_std": 1.0})
    check("cli: no flags is a no-op",
          apply_bollinger_overrides(cfg) is cfg)
    parser = add_bollinger_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--bollinger-period", "10",
                              "--bollinger-num-std", "2.5"])
    check("cli: flags parse",
          args.bollinger_period == 10 and args.bollinger_num_std == 2.5)
    args = parser.parse_args([])
    check("cli: flags default to None (config wins)",
          args.bollinger_period is None and args.bollinger_num_std is None)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    check("config: bollinger ships textbook 20 / 2.0",
          bollinger_params(real) == (20, 2.0),
          f"got {bollinger_params(real)}")
    check("config: live stays off (triple gate untouched)",
          real["live"]["enabled"] is False
          and real["live"]["confirm"] == "")


def test_inverted_exit_fix():
    """Regression (2026-12-23): unusable fixed-exit percents used
    to invert the exits — stop_loss_pct -2 exited ABOVE the entry
    in profit labelled "stop-loss", take_profit_pct -4 exited
    BELOW it at a loss labelled "take-profit", take_profit_pct 0
    exited at the entry for a fee-only loss, and stop_loss_pct
    >= 100 put the stop at/below zero where it could never
    trigger. They now raise at startup in the backtester (signal
    strategies) and in paper/live state; grid/DCA, which never
    use these percents, are unaffected."""
    check("fix: valid percents pass through",
          validate_fixed_exit_pcts(2.0, 4.0) == (2.0, 4.0))
    for name, sl, tp in [("negative stop-loss", -2.0, 4.0),
                         ("zero stop-loss", 0.0, 4.0),
                         ("stop-loss 100", 100.0, 4.0),
                         ("stop-loss 150", 150.0, 4.0),
                         ("negative take-profit", 2.0, -4.0),
                         ("zero take-profit", 2.0, 0.0),
                         ("NaN stop-loss", float("nan"), 4.0),
                         ("text take-profit", 2.0, "soon")]:
        try:
            validate_fixed_exit_pcts(sl, tp)
            check(f"fix: {name} raises", False)
        except ValueError:
            check(f"fix: {name} raises", True)
    # Backtester: signal strategy refuses, grid still runs.
    try:
        run_backtest(_cfg(stop_loss_pct=-2.0), df=make_df(DIP),
                     strategy_name="bollinger")
        check("fix: backtest refuses negative stop-loss", False)
    except ValueError as exc:
        check("fix: backtest refuses negative stop-loss",
              "stop_loss_pct" in str(exc))
    summary, _ = run_backtest(_cfg(stop_loss_pct=-2.0,
                                   take_profit_pct=-4.0),
                              df=make_df(DIP), strategy_name="grid")
    check("fix: grid ignores the unused fixed-exit percents",
          summary["strategy"] == "grid")
    # Paper/live state refuses at construction.
    try:
        TraderState(_cfg(take_profit_pct=0.0))
        check("fix: paper/live state refuses zero take-profit", False)
    except ValueError as exc:
        check("fix: paper/live state refuses zero take-profit",
              "take_profit_pct" in str(exc))
    state = TraderState(_cfg(stop_loss_pct=2.0, take_profit_pct=4.0))
    check("fix: valid state keeps the same exit fractions",
          state.sl_pct == 0.02 and state.tp_pct == 0.04)


if __name__ == "__main__":
    test_compute_bands()
    test_params_and_signals()
    test_backtest_integration()
    test_cli_and_config()
    test_inverted_exit_fix()
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
