"""Tests for dynamic position sizing by volatility
(strategy.risk_based_position_fraction, the backtest + paper/live
wiring, CLI overrides, and the config default) and for the
ATR stop-at-or-below-zero fix in strategy.atr_exit_levels.

No network, no API keys: sizing math is checked on hand-computed
values, and run_backtest / paper_step are exercised on fabricated
klines passed in as a DataFrame. Run:  python test_dynamic_sizing.py
"""

import math
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from backtest import (apply_dynamic_sizing_overrides, load_config,
                      run_backtest)
from bot import TraderState, paper_step
from strategy import (add_atr, add_indicators, add_signals,
                      atr_exit_levels, risk_based_position_fraction)

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# --------------------------------------------------------------------------
# Sizing math
# --------------------------------------------------------------------------
def test_fraction_math():
    # Baseline equivalence: price 100, ATR 1, stop 2x ATR = 2% stop
    # distance; risk 0.2% of equity / 2% = 10% position — exactly
    # the fixed position_size_pct x fixed stop-loss risk.
    check("sizing: baseline-equivalent inputs give the fixed 10%",
          risk_based_position_fraction(100.0, 1.0, 0.2, 2.0, 2.0, 25.0)
          == 0.10)
    # Calm market (half the ATR) doubles the position; volatile
    # market (double the ATR) halves it — same dollar risk.
    check("sizing: calm market sizes up",
          risk_based_position_fraction(100.0, 0.5, 0.2, 2.0, 2.0, 25.0)
          == 0.20)
    check("sizing: volatile market sizes down",
          risk_based_position_fraction(100.0, 2.0, 0.2, 2.0, 2.0, 25.0)
          == 0.05)
    # Clamps: raw 100% (ATR 0.1) caps at max 25%; raw 0.5%
    # (ATR 20) floors at min 2%.
    check("sizing: max clamp binds in a very calm market",
          risk_based_position_fraction(100.0, 0.1, 0.2, 2.0, 2.0, 25.0)
          == 0.25)
    check("sizing: min clamp binds in a very volatile market",
          risk_based_position_fraction(100.0, 20.0, 0.2, 2.0, 2.0, 25.0)
          == 0.02)
    # Never above 100% even if max_position_pct is set past it:
    # long-only spot, no leverage.
    check("sizing: fraction never exceeds 100% (no leverage)",
          risk_based_position_fraction(100.0, 0.1, 0.2, 2.0, 2.0, 150.0)
          == 1.0)
    check("sizing: missing/NaN/zero ATR or price falls back (None)",
          risk_based_position_fraction(100.0, None, 0.2, 2.0, 2.0, 25.0)
          is None
          and risk_based_position_fraction(
              100.0, float("nan"), 0.2, 2.0, 2.0, 25.0) is None
          and risk_based_position_fraction(100.0, 0.0, 0.2, 2.0, 2.0, 25.0)
          is None
          and risk_based_position_fraction(0.0, 1.0, 0.2, 2.0, 2.0, 25.0)
          is None)
    check("sizing: bad parameters fall back (None)",
          risk_based_position_fraction(100.0, 1.0, 0.0, 2.0, 2.0, 25.0)
          is None
          and risk_based_position_fraction(100.0, 1.0, 0.2, 0.0, 2.0, 25.0)
          is None
          and risk_based_position_fraction(100.0, 1.0, 0.2, 2.0, 30.0, 25.0)
          is None
          and risk_based_position_fraction(
              100.0, float("inf"), 0.2, 2.0, 2.0, 25.0) is None)


# --------------------------------------------------------------------------
# Backtest integration
# --------------------------------------------------------------------------
def _cfg(sizing_enabled, atr_enabled=False):
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 10.0,
                 "max_daily_loss_pct": 2.0,
                 "dynamic_sizing": {"enabled": sizing_enabled,
                                    "risk_pct": 0.2,
                                    "min_position_pct": 2.0,
                                    "max_position_pct": 25.0}},
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 90, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0,
                     "rsi_macd": {"macd_fast": 12, "macd_slow": 26,
                                  "macd_signal": 9, "rsi_period": 14,
                                  "rsi_oversold": 30, "rsi_overbought": 70},
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0},
                     "atr": {"enabled": atr_enabled, "period": 14,
                             "stop_mult": 2.0, "take_profit_mult": 3.0}},
    }


def _frame():
    """Flat, a 20-candle slide, a sharp 6-candle rise (EMA crossover
    + BUY), then flat — same construction as test_atr.py."""
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    closes = [100.0] * 14
    price = 100.0
    for _ in range(20):
        price -= 0.25
        closes.append(round(price, 2))
    for _ in range(6):
        price += 1.5
        closes.append(round(price, 2))
    closes += [closes[-1]] * 10
    rows = [{"open_time": start + timedelta(hours=i), "open": cl,
             "high": cl + 0.25, "low": cl - 0.25, "close": cl,
             "volume": 1.0,
             "close_time": start + timedelta(hours=i, minutes=59)}
            for i, cl in enumerate(closes)]
    df = pd.DataFrame(rows).set_index("open_time").sort_index()
    ind = add_atr(add_signals(add_indicators(df, 12, 26, 14), 90), 14)
    buys = ind.index[ind["signal"] == "BUY"]
    assert len(buys) >= 1, "synthetic frame has no BUY signal"
    buy_ts = buys[0]
    entry = float(ind.loc[buy_ts, "close"])
    atr = float(ind.loc[buy_ts, "atr"])
    fraction = risk_based_position_fraction(entry, atr, 0.2, 2.0, 2.0, 25.0)
    assert fraction is not None and 0.02 < fraction < 0.25, (
        f"frame does not exercise unclamped sizing: fraction {fraction}")
    return df, entry, fraction


def test_backtest_sizing():
    df, entry, fraction = _frame()
    s_off, t_off = run_backtest(_cfg(False), df=df.copy())
    s_on, t_on = run_backtest(_cfg(True), df=df.copy())
    check("backtest sizing: summary records the sizing settings when on",
          s_on["dynamic_sizing_enabled"] is True
          and s_on["sizing_risk_pct"] == 0.2
          and s_on["sizing_min_position_pct"] == 2.0
          and s_on["sizing_max_position_pct"] == 25.0)
    check("backtest sizing: summary records sizing off by default",
          s_off["dynamic_sizing_enabled"] is False)
    check("backtest sizing: same entry, sized quantity",
          len(t_on) == 1 and len(t_off) == 1
          and t_on.iloc[0]["entry_time"] == t_off.iloc[0]["entry_time"]
          and t_on.iloc[0]["entry_price"] == round(entry, 2),
          f"on={t_on.to_dict('records')} off={t_off.to_dict('records')}")
    # Same cash, same entry price: qty ratio = fraction / fixed 10%.
    ratio = float(t_on.iloc[0]["qty"]) / float(t_off.iloc[0]["qty"])
    check("backtest sizing: qty scales by fraction / fixed 10%",
          abs(ratio - fraction / 0.10) < 0.01,
          f"ratio {ratio}, expected {fraction / 0.10}")
    # The grid ignores dynamic sizing: identical result on and off.
    g_off, _ = run_backtest(_cfg(False), strategy_name="grid",
                            df=df.copy())
    g_on, _ = run_backtest(_cfg(True), strategy_name="grid", df=df.copy())
    check("backtest sizing: grid ignores dynamic sizing",
          g_on["dynamic_sizing_enabled"] is False
          and g_on["final_balance_usdt"] == g_off["final_balance_usdt"]
          and g_on["trades"] == g_off["trades"])


# --------------------------------------------------------------------------
# Paper / live state machine + CLI overrides + config default
# --------------------------------------------------------------------------
def test_paper_sizing():
    logged = []

    def log_trade(side, symbol, price, qty, reason):
        logged.append((side, reason))

    state_off = TraderState(_cfg(False))
    check("paper sizing: fixed percent by default",
          state_off.position_spend(1000.0, 100.0, atr=0.5) == 100.0)
    state_on = TraderState(_cfg(True))
    check("paper sizing: calm ATR spends more, volatile spends less",
          state_on.position_spend(1000.0, 100.0, atr=0.5) == 200.0
          and state_on.position_spend(1000.0, 100.0, atr=2.0) == 50.0)
    check("paper sizing: missing/NaN ATR falls back to fixed percent",
          state_on.position_spend(1000.0, 100.0, atr=None) == 100.0
          and state_on.position_spend(
              1000.0, 100.0, atr=float("nan")) == 100.0)
    # End to end: BUY at 100 with ATR 0.5 spends 20% ($200 of $1,000).
    action = paper_step(state_on, "TESTUSDT", 100.0, "BUY", log_trade,
                        "00:00:00", atr=0.5)
    check("paper sizing: BUY spends the dynamic fraction",
          action == "BUY signal" and abs(state_on.cash - 800.0) < 1e-9
          and state_on.qty > 0, f"cash {state_on.cash}")


def test_cli_overrides_and_config():
    cfg = _cfg(False)
    out = apply_dynamic_sizing_overrides(cfg, risk_pct=0.5)
    check("cli sizing: a parameter flag implies enabling",
          out["risk"]["dynamic_sizing"]["enabled"] is True
          and out["risk"]["dynamic_sizing"]["risk_pct"] == 0.5)
    out = apply_dynamic_sizing_overrides(cfg, enabled=False, risk_pct=0.5)
    check("cli sizing: --no-dynamic-sizing wins over parameter flags",
          out["risk"]["dynamic_sizing"]["enabled"] is False
          and out["risk"]["dynamic_sizing"]["risk_pct"] == 0.5)
    check("cli sizing: input config is never mutated",
          cfg["risk"]["dynamic_sizing"]["enabled"] is False
          and cfg["risk"]["dynamic_sizing"]["risk_pct"] == 0.2)
    check("cli sizing: no flags is a no-op",
          apply_dynamic_sizing_overrides(cfg) is cfg)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    sizing = real["risk"].get("dynamic_sizing", {})
    check("sizing config: disabled by default (baseline unchanged)",
          sizing.get("enabled") is False)
    check("sizing config: risk / clamps present",
          sizing.get("risk_pct") == 0.2
          and sizing.get("min_position_pct") == 2.0
          and sizing.get("max_position_pct") == 25.0)


# --------------------------------------------------------------------------
# Fix: ATR stop at or below zero must fall back to the fixed exits
# --------------------------------------------------------------------------
def test_atr_stop_below_zero_fix():
    # Entry 100, ATR 60, stop 2x: the old code returned a stop of
    # -20, which no candle low can ever touch — the position rode
    # with no stop protection. Now it falls back (None, None).
    check("fix: ATR stop below zero falls back (None, None)",
          atr_exit_levels(100.0, 60.0, 2.0, 3.0) == (None, None))
    check("fix: ATR stop exactly zero falls back (None, None)",
          atr_exit_levels(100.0, 50.0, 2.0, 3.0) == (None, None))
    check("fix: NaN/inf entry price falls back (None, None)",
          atr_exit_levels(float("nan"), 2.0, 2.0, 3.0) == (None, None)
          and atr_exit_levels(float("inf"), 2.0, 2.0, 3.0) == (None, None))
    check("fix: usable ATR levels unchanged",
          atr_exit_levels(100.0, 2.0, 2.0, 3.0) == (96.0, 106.0))
    # Paper: ATR exits on, entry ATR 60 — the fixed 2% stop (98)
    # must protect the trade instead of the impossible -20 stop.
    logged = []

    def log_trade(side, symbol, price, qty, reason):
        logged.append((side, reason))

    state = TraderState(_cfg(False, atr_enabled=True))
    paper_step(state, "TESTUSDT", 100.0, "BUY", log_trade, "00:00:00",
               atr=60.0)
    check("fix: paper stop falls back to fixed when ATR stop <= 0",
          state.stop_level() == 98.0 and state.tp_level() == 104.0,
          f"got {state.stop_level()}/{state.tp_level()}")
    action = paper_step(state, "TESTUSDT", 97.5, "HOLD", log_trade,
                        "00:00:01")
    check("fix: paper exits on the fixed stop, not rides unprotected",
          action == "SELL stop-loss" and state.qty == 0,
          f"got {action}")


if __name__ == "__main__":
    test_fraction_math()
    test_backtest_sizing()
    test_paper_sizing()
    test_cli_overrides_and_config()
    test_atr_stop_below_zero_fix()
    total = 29
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
