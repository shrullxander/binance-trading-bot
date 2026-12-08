"""Tests for multi-symbol backtests + the forming-candle fix, the
short-data warm-up guard, and the multi-symbol paper-trading step.

No network, no API keys: symbol resolution, aggregation and the
forming-candle drop are checked on synthetic data, and run_backtest
is exercised on fabricated klines passed in as a DataFrame.
Run:  python test_multi_symbol.py
"""

import random
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from backtest import (aggregate_summaries, parse_symbols, resolve_symbols,
                      run_backtest)
from bot import TraderState, paper_step
from market import drop_forming_candle, klines_to_df

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# --------------------------------------------------------------------------
# Symbol parsing / resolution
# --------------------------------------------------------------------------
def test_parse_symbols():
    check("parse: comma list upper-cased",
          parse_symbols("btcusdt,ETHUSDT") == ["BTCUSDT", "ETHUSDT"])
    check("parse: blanks and dupes dropped",
          parse_symbols(" BTCUSDT , ,ETHUSDT,BTCUSDT ") == ["BTCUSDT", "ETHUSDT"])
    check("parse: single symbol",
          parse_symbols("solusdt") == ["SOLUSDT"])
    check("parse: None returns None", parse_symbols(None) is None)
    try:
        parse_symbols(" , ,")
        check("parse: empty raises ValueError", False, "no exception")
    except ValueError:
        check("parse: empty raises ValueError", True)


def test_resolve_symbols():
    cfg = {"symbol": "BTCUSDT",
           "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]}
    check("resolve: --symbols wins over everything",
          resolve_symbols(cfg, "XRPUSDT", "ETHUSDT") == ["XRPUSDT"])
    check("resolve: --symbol wins over config list",
          resolve_symbols(cfg, None, "ethusdt") == ["ETHUSDT"])
    check("resolve: config symbols list used by default",
          resolve_symbols(cfg) == ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    check("resolve: falls back to config symbol when no list",
          resolve_symbols({"symbol": "DOGEUSDT"}) == ["DOGEUSDT"])
    check("resolve: string config list is parsed",
          resolve_symbols({"symbol": "BTCUSDT",
                           "symbols": "ETHUSDT, SOLUSDT"})
          == ["ETHUSDT", "SOLUSDT"])


# --------------------------------------------------------------------------
# Aggregation math
# --------------------------------------------------------------------------
def test_aggregate_summaries():
    summaries = [
        {"symbol": "BTCUSDT", "strategy": "ema", "interval": "1h",
         "candles": 972, "period_start": "2026-10-25T16:00:00+00:00",
         "starting_balance_usdt": 1000.0, "final_balance_usdt": 990.0,
         "total_return_pct": -1.0, "buy_and_hold_pct": -40.0,
         "trades": 10, "wins": 4, "losses": 6, "win_rate_pct": 40.0,
         "max_drawdown_pct": -1.2, "total_pnl_usdt": -10.0},
        {"symbol": "ETHUSDT", "strategy": "ema", "interval": "1h",
         "candles": 972, "period_start": "2026-10-25T16:00:00+00:00",
         "starting_balance_usdt": 1000.0, "final_balance_usdt": 980.0,
         "total_return_pct": -2.0, "buy_and_hold_pct": -30.0,
         "trades": 8, "wins": 2, "losses": 6, "win_rate_pct": 25.0,
         "max_drawdown_pct": -2.5, "total_pnl_usdt": -20.0},
    ]
    agg = aggregate_summaries(summaries)
    check("aggregate: candles summed",
          agg["candles"] == 1944, f"got {agg['candles']}")
    check("aggregate: period start is the earliest",
          agg["period_start"] == "2026-10-25T16:00:00+00:00")
    check("aggregate: starting is n x per-symbol",
          agg["starting_balance_usdt"] == 2000.0)
    check("aggregate: final is the sum",
          agg["final_balance_usdt"] == 1970.0)
    check("aggregate: total return on combined capital",
          agg["total_return_pct"] == -1.5, f"got {agg['total_return_pct']}")
    check("aggregate: buy & hold is the mean",
          agg["buy_and_hold_pct"] == -35.0)
    check("aggregate: trades/wins/losses summed",
          (agg["trades"], agg["wins"], agg["losses"]) == (18, 6, 12))
    check("aggregate: win rate recomputed on totals",
          agg["win_rate_pct"] == 33.33, f"got {agg['win_rate_pct']}")
    check("aggregate: drawdown is the worst single-symbol one",
          agg["max_drawdown_pct"] == -2.5)


# --------------------------------------------------------------------------
# Forming-candle fix
# --------------------------------------------------------------------------
def make_raw_klines(n, start, step_hours=1, last_open_in_future=False):
    """Fabricate Binance-style raw klines with a choppy price path."""
    rng = random.Random(42)
    price = 100.0
    rows = []
    for i in range(n):
        open_time = start + timedelta(hours=i * step_hours)
        close_time = open_time + timedelta(hours=step_hours,
                                           milliseconds=-1)
        if last_open_in_future and i == n - 1:
            open_time = datetime.now(timezone.utc).replace(
                minute=0, second=0, microsecond=0)
            close_time = open_time + timedelta(hours=1, milliseconds=-1)
        price *= 1.0 + rng.uniform(-0.02, 0.022)
        close = price
        rows.append([
            int(open_time.timestamp() * 1000),
            f"{close * 0.999:.2f}", f"{close * 1.005:.2f}",
            f"{close * 0.995:.2f}", f"{close:.2f}", "10.0",
            int(close_time.timestamp() * 1000),
            "1000.0", 50, "5.0", "500.0", "0",
        ])
    return rows


def test_drop_forming_candle():
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    df = klines_to_df(make_raw_klines(10, start))
    check("drop: all-closed frame untouched",
          len(drop_forming_candle(df)) == 10)
    df2 = klines_to_df(make_raw_klines(10, start, last_open_in_future=True))
    dropped = drop_forming_candle(df2)
    check("drop: forming last candle removed",
          len(dropped) == 9, f"got {len(dropped)}")
    check("drop: kept rows end at the last closed candle",
          dropped.index[-1] == df2.index[-2])
    check("drop: empty frame returned as-is",
          drop_forming_candle(df.iloc[0:0]).empty)


def test_run_backtest_on_synthetic_df():
    """run_backtest with a passed-in df uses it as-is (no fetch, and
    the forming-candle drop only applies to freshly fetched data)."""
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    df = klines_to_df(make_raw_klines(60, start))
    cfg = {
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
    summary, trades = run_backtest(cfg, df=df)
    # EMA warm-up is max(26, 14) + 2 = 28 candles.
    check("backtest: warm-up candles dropped",
          summary["candles"] == 60 - 28, f"got {summary['candles']}")
    check("backtest: period ends at the last passed candle",
          summary["period_end"].startswith("2026-11-03T11:00"),
          summary["period_end"])
    check("backtest: symbol carried through",
          summary["symbol"] == "TESTUSDT")
    check("backtest: starting balance honoured",
          summary["starting_balance_usdt"] == 1000.0)
    check("backtest: trades is a DataFrame",
          isinstance(trades, pd.DataFrame))


def _paper_cfg():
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


def test_run_backtest_short_data():
    """Fewer candles than the warm-up must fail loudly (ValueError),
    not crash with a bare IndexError in the summary."""
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    cfg = _paper_cfg()
    for n, label in ((10, "10 candles"), (28, "exactly warm-up")):
        df = klines_to_df(make_raw_klines(n, start))
        try:
            run_backtest(cfg, df=df)
            check(f"short data: {label} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"short data: {label} raises ValueError", True)
    df = klines_to_df(make_raw_klines(29, start))
    try:
        summary, _ = run_backtest(cfg, df=df)
        check("short data: warm-up + 1 runs", summary["candles"] == 1,
              f"got {summary['candles']}")
    except ValueError as exc:
        check("short data: warm-up + 1 runs", False, str(exc))


def test_paper_step():
    """paper_step is the per-symbol state machine multi-symbol paper
    trading runs: BUY opens, SELL / stop-loss closes, the daily-loss
    halt blocks entries, and the log rows carry the symbol."""
    logged = []

    def fake_log(side, symbol, price, qty, reason):
        logged.append((side, symbol, price, qty, reason))

    state = TraderState(_paper_cfg())
    check("paper: HOLD with no position does nothing",
          paper_step(state, "ETHUSDT", 3000.0, "HOLD", fake_log,
                     "00:00:00") == "HOLD"
          and state.qty == 0.0 and state.trades == 0)
    check("paper: BUY opens a position",
          paper_step(state, "ETHUSDT", 3000.0, "BUY", fake_log,
                     "00:00:01") == "BUY signal"
          and state.qty > 0 and state.trades == 1
          and abs(state.cash - 900.0) < 0.01, f"cash={state.cash}")
    check("paper: log row carries the symbol",
          logged and logged[0][1] == "ETHUSDT", f"logged={logged}")
    check("paper: HOLD keeps the position",
          paper_step(state, "ETHUSDT", 3050.0, "HOLD", fake_log,
                     "00:00:02") == "HOLD"
          and state.qty > 0)
    check("paper: SELL signal closes the position",
          paper_step(state, "ETHUSDT", 3050.0, "SELL", fake_log,
                     "00:00:03") == "SELL signal"
          and state.qty == 0.0)
    # Stop-loss: fresh position at 3000, price 2930 is below the -2%
    # stop (2940).
    state2 = TraderState(_paper_cfg())
    paper_step(state2, "SOLUSDT", 3000.0, "BUY", fake_log, "00:00:04")
    check("paper: stop-loss exits below the stop level",
          paper_step(state2, "SOLUSDT", 2930.0, "HOLD", fake_log,
                     "00:00:05") == "SELL stop-loss"
          and state2.qty == 0.0)
    # Daily-loss halt: book a -2% day, then a BUY must be refused.
    state3 = TraderState(_paper_cfg())
    state3.daily_pnl[state3._today()] = -20.0  # -2% of $1000
    check("paper: daily-loss halt blocks a BUY",
          paper_step(state3, "BTCUSDT", 60000.0, "BUY", fake_log,
                     "00:00:06") == "HOLD"
          and state3.qty == 0.0 and state3.trades == 0)


def test_paper_step_no_cash():
    """A BUY signal with no cash to spend must not open a phantom
    zero-quantity position, count a trade, or log a BUY row (fixed
    2026-12-08 — the backtester already guarded this with
    `spend > 0`; paper mode did not). Reachable when the balance is
    exhausted, e.g. a 100% position size spent everything on the
    previous buy."""
    logged = []

    def fake_log(side, symbol, price, qty, reason):
        logged.append((side, symbol, price, qty, reason))

    cfg = _paper_cfg()
    cfg["account"] = {"starting_balance_usdt": 0.0}
    state = TraderState(cfg)
    check("paper: zero balance BUY is ignored, not a trade",
          paper_step(state, "BTCUSDT", 60000.0, "BUY", fake_log,
                     "00:00:00") == "HOLD"
          and state.qty == 0.0 and state.trades == 0
          and logged == [], f"logged={logged}")
    # Organic path: 100% position size spends the whole balance on
    # the first buy; after the position closes with nothing left
    # (e.g. the exit returned nothing), the next BUY must be ignored.
    cfg2 = _paper_cfg()
    cfg2["risk"] = {"fee_pct": 0.1, "position_size_pct": 100.0,
                    "max_daily_loss_pct": 2.0}
    state2 = TraderState(cfg2)
    paper_step(state2, "BTCUSDT", 60000.0, "BUY", fake_log, "00:00:01")
    check("paper: 100% size spends the whole balance",
          abs(state2.cash) < 0.01 and state2.trades == 1)
    state2.qty, state2.entry_price, state2.peak_price = 0.0, 0.0, 0.0
    state2.cash = 0.0  # exit returned nothing
    n_logged = len(logged)
    check("paper: exhausted balance BUY is ignored",
          paper_step(state2, "BTCUSDT", 60000.0, "BUY", fake_log,
                     "00:00:02") == "HOLD"
          and state2.trades == 1 and len(logged) == n_logged,
          f"trades={state2.trades} logged={len(logged)}")


if __name__ == "__main__":
    test_parse_symbols()
    test_resolve_symbols()
    test_aggregate_summaries()
    test_drop_forming_candle()
    test_run_backtest_on_synthetic_df()
    test_run_backtest_short_data()
    test_paper_step()
    test_paper_step_no_cash()
    total = 40
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
