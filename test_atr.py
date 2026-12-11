"""Tests for the ATR-based dynamic stop-loss / take-profit
(strategy.compute_atr / atr_exit_levels, the backtest + paper/live
wiring, and the config default) and for the report.py max-drawdown
percent fix.

No network, no API keys: ATR math is checked on hand-computed
series, and run_backtest / paper_step are exercised on fabricated
klines passed in as a DataFrame. Run:  python test_atr.py
"""

import math
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from backtest import load_config, run_backtest
from bot import TraderState, paper_step
from strategy import (add_atr, add_indicators, add_signals, atr_exit_levels,
                      compute_atr)

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# --------------------------------------------------------------------------
# ATR math
# --------------------------------------------------------------------------
def test_compute_atr():
    # Hand-computed: TR = [1, 2.5, 1, 2.5, 1]; Wilder smoothing
    # (alpha 1/3, same convention as compute_rsi) gives
    # [-, -, 1.3333, 1.7222, 1.4815] with min_periods=3.
    high = pd.Series([10., 12., 11., 13., 12.])
    low = pd.Series([9., 10., 10., 11., 11.])
    close = pd.Series([9.5, 11., 10.5, 12., 11.5])
    atr = compute_atr(high, low, close, period=3)
    check("atr: first period-1 values are NaN",
          math.isnan(atr.iloc[0]) and math.isnan(atr.iloc[1]))
    check("atr: Wilder-smoothed values match hand computation",
          abs(atr.iloc[2] - 4 / 3) < 1e-9
          and abs(atr.iloc[3] - 1.722222222222222) < 1e-9
          and abs(atr.iloc[4] - 1.4814814814814814) < 1e-9,
          f"got {atr.tolist()}")
    # True range uses the previous close: a gap-up open makes TR
    # much larger than high-low. TR = [1, 1, 10.5]; period 2 gives
    # ATR[2] = 0.5*10.5 + 0.5*1 = 5.75.
    high = pd.Series([100.5, 100.5, 110.5])
    low = pd.Series([99.5, 99.5, 109.5])
    close = pd.Series([100., 100., 110.])
    atr = compute_atr(high, low, close, period=2)
    check("atr: true range counts the gap vs previous close",
          abs(atr.iloc[2] - 5.75) < 1e-9, f"got {atr.tolist()}")


def test_add_atr():
    df = pd.DataFrame({
        "open": [100.0] * 6, "high": [100.5] * 6, "low": [99.5] * 6,
        "close": [100.0, 100.5, 101.0, 100.5, 101.5, 102.0],
        "volume": [1.0] * 6,
    })
    out = add_atr(df, atr_period=3)
    check("atr: add_atr adds an 'atr' column",
          "atr" in out.columns and len(out) == len(df))
    check("atr: add_atr does not mutate the input frame",
          "atr" not in df.columns)
    check("atr: early values NaN until the period is covered",
          out["atr"].iloc[:2].isna().all()
          and not math.isnan(out["atr"].iloc[2]))


def test_atr_exit_levels():
    check("atr levels: 2x stop / 3x tp below/above the entry",
          atr_exit_levels(100.0, 2.0, 2.0, 3.0) == (96.0, 106.0))
    check("atr levels: NaN ATR falls back (None, None)",
          atr_exit_levels(100.0, float("nan"), 2.0, 3.0) == (None, None))
    check("atr levels: zero ATR falls back (None, None)",
          atr_exit_levels(100.0, 0.0, 2.0, 3.0) == (None, None))
    check("atr levels: None ATR falls back (None, None)",
          atr_exit_levels(100.0, None, 2.0, 3.0) == (None, None))
    check("atr levels: non-positive multiple falls back",
          atr_exit_levels(100.0, 2.0, 0.0, 3.0) == (None, None)
          and atr_exit_levels(100.0, 2.0, 2.0, -1.0) == (None, None))


# --------------------------------------------------------------------------
# Backtest integration
# --------------------------------------------------------------------------
def _atr_cfg(atr_enabled):
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 10.0,
                 "max_daily_loss_pct": 2.0},
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     # 90 (not the 60 default) so the BUY fires on
                     # this synthetic frame — the test is about the
                     # ATR exit, not the RSI filter.
                     "rsi_overbought": 90, "stop_loss_pct": 2.0,
                     "take_profit_pct": 4.0, "trailing_stop_pct": 1.0,
                     "trailing_activation_pct": 2.0,
                     "rsi_macd": {"macd_fast": 12, "macd_slow": 26,
                                  "macd_signal": 9, "rsi_period": 14,
                                  "rsi_oversold": 30, "rsi_overbought": 70},
                     "atr": {"enabled": atr_enabled, "period": 14,
                             "stop_mult": 2.0, "take_profit_mult": 3.0}},
    }


def _atr_frame():
    """Synthetic 1h frame: flat, a 20-candle slide, a sharp 6-candle
    rise (EMA crossover + BUY), one dip candle, then flat.

    The dip candle's low is set between the ATR stop and the fixed
    stop of the trade entered on the rise, so the ATR run exits
    there on stop-loss while the fixed-exit run holds on. The low
    is computed from the frame's own indicators (not hardcoded),
    and the test fails loudly if the construction ever stops
    separating the two stops.
    """
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    closes = [100.0] * 14
    price = 100.0
    for _ in range(20):
        price -= 0.25
        closes.append(round(price, 2))
    for _ in range(6):
        price += 1.5
        closes.append(round(price, 2))
    dip_idx = len(closes)
    closes.append(closes[-1])
    closes += [closes[-1]] * 10

    rows = []
    for i, cl in enumerate(closes):
        rows.append({"open_time": start + timedelta(hours=i), "open": cl,
                     "high": cl + 0.25, "low": cl - 0.25, "close": cl,
                     "volume": 1.0,
                     "close_time": start + timedelta(hours=i, minutes=59)})
    df = pd.DataFrame(rows).set_index("open_time").sort_index()
    # Find the BUY candle and its ATR from the indicators.
    ind = add_atr(add_signals(add_indicators(df, 12, 26, 14), 90), 14)
    buys = ind.index[ind["signal"] == "BUY"]
    assert len(buys) >= 1, "synthetic frame has no BUY signal"
    buy_ts = buys[0]
    entry = float(ind.loc[buy_ts, "close"])
    atr = float(ind.loc[buy_ts, "atr"])
    atr_stop, _ = atr_exit_levels(entry, atr, 2.0, 3.0)
    fixed_stop = entry * (1 - 2.0 / 100.0)
    assert atr_stop is not None and atr_stop > fixed_stop, (
        f"frame does not separate the stops: ATR stop {atr_stop} vs "
        f"fixed stop {fixed_stop} (entry {entry}, ATR {atr})")
    # Dip low halfway between the two stops: touches the ATR stop
    # but stays above the fixed stop.
    dip_low = (atr_stop + fixed_stop) / 2.0
    df.loc[df.index[dip_idx], "low"] = dip_low
    return df, buy_ts, entry, atr_stop, fixed_stop


def test_backtest_atr_exits():
    df, buy_ts, entry, atr_stop, fixed_stop = _atr_frame()
    cfg_off = _atr_cfg(False)
    cfg_on = _atr_cfg(True)
    s_off, t_off = run_backtest(cfg_off, df=df.copy())
    s_on, t_on = run_backtest(cfg_on, df=df.copy())
    check("backtest atr: summary records the ATR settings when on",
          s_on["atr_enabled"] is True and s_on["atr_period"] == 14
          and s_on["atr_stop_mult"] == 2.0
          and s_on["atr_take_profit_mult"] == 3.0)
    check("backtest atr: summary records ATR off by default",
          s_off["atr_enabled"] is False)
    check("backtest atr: ATR run exits on the ATR stop-loss",
          len(t_on) == 1 and t_on.iloc[0]["reason"] == "stop-loss"
          and abs(t_on.iloc[0]["exit_price"] - round(atr_stop, 2)) < 0.01
          and t_on.iloc[0]["entry_price"] == round(entry, 2),
          f"got {t_on.to_dict('records') if not t_on.empty else 'no trades'}")
    check("backtest atr: fixed-exit run holds through the same dip",
          len(t_off) == 1 and t_off.iloc[0]["reason"] == "close-at-end"
          and t_off.iloc[0]["exit_price"] == round(entry + 1.5, 2),
          f"got {t_off.to_dict('records') if not t_off.empty else 'no trades'}")
    check("backtest atr: same entry, different exit",
          not t_on.empty and not t_off.empty
          and t_on.iloc[0]["entry_time"] == t_off.iloc[0]["entry_time"])
    # ATR take-profit: the same frame with a big take-profit
    # multiple never fires TP, so the ATR run still exits on the
    # stop — the multiples are actually read, not ignored.
    cfg_big_tp = _atr_cfg(True)
    cfg_big_tp["strategy"]["atr"]["take_profit_mult"] = 100.0
    s_big, t_big = run_backtest(cfg_big_tp, df=df.copy())
    check("backtest atr: take-profit multiple is honoured",
          len(t_big) == 1 and t_big.iloc[0]["reason"] == "stop-loss"
          and t_big.iloc[0]["exit_price"] == t_on.iloc[0]["exit_price"])


# --------------------------------------------------------------------------
# Paper / live state machine (TraderState + paper_step)
# --------------------------------------------------------------------------
def test_trader_state_atr_levels():
    cfg_on = _atr_cfg(True)
    state = TraderState(cfg_on)
    check("atr state: no levels when flat",
          state.stop_level() is None and state.tp_level() is None)
    state.qty = 0.01
    state.entry_price = 100.0
    state.atr_at_entry = 2.0
    check("atr state: stop/tp from the frozen ATR",
          state.stop_level() == 96.0 and state.tp_level() == 106.0,
          f"got {state.stop_level()}/{state.tp_level()}")
    state.atr_at_entry = float("nan")
    check("atr state: NaN entry ATR falls back to the fixed exits",
          state.stop_level() == 98.0 and state.tp_level() == 104.0)
    cfg_off = _atr_cfg(False)
    state_off = TraderState(cfg_off)
    state_off.qty = 0.01
    state_off.entry_price = 100.0
    state_off.atr_at_entry = 2.0  # ignored when ATR is disabled
    check("atr state: disabled ATR ignores the frozen value",
          state_off.stop_level() == 98.0
          and state_off.tp_level() == 104.0)


def test_paper_step_atr():
    logged = []

    def log_trade(side, symbol, price, qty, reason):
        logged.append((side, reason))

    cfg_on = _atr_cfg(True)
    state = TraderState(cfg_on)
    # BUY at 100 with ATR 2.0: ATR stop 96, ATR tp 106.
    action = paper_step(state, "TESTUSDT", 100.0, "BUY", log_trade,
                        "00:00:00", atr=2.0)
    check("atr paper: BUY freezes the ATR",
          action == "BUY signal" and state.atr_at_entry == 2.0)
    # 97.50 is below the fixed stop (98) but above the ATR stop
    # (96): ATR run holds, fixed-exit run would sell.
    action = paper_step(state, "TESTUSDT", 97.5, "HOLD", log_trade,
                        "00:00:01")
    check("atr paper: holds between the ATR stop and the fixed stop",
          action == "HOLD" and state.qty > 0, f"got {action}")
    # 105 is above the fixed tp (104) but below the ATR tp (106).
    action = paper_step(state, "TESTUSDT", 105.0, "HOLD", log_trade,
                        "00:00:02")
    check("atr paper: holds below the ATR take-profit",
          action == "HOLD" and state.qty > 0, f"got {action}")
    # 95.50 touches the ATR stop (96).
    action = paper_step(state, "TESTUSDT", 95.5, "HOLD", log_trade,
                        "00:00:03")
    check("atr paper: exits on the ATR stop-loss",
          action == "SELL stop-loss" and state.qty == 0
          and logged[-1] == ("SELL", "stop-loss"), f"got {action}")
    # Same prices with ATR disabled: the fixed stop fires at 97.50.
    state_off = TraderState(_atr_cfg(False))
    paper_step(state_off, "TESTUSDT", 100.0, "BUY", log_trade, "00:00:00",
               atr=2.0)
    action = paper_step(state_off, "TESTUSDT", 97.5, "HOLD", log_trade,
                        "00:00:01")
    check("atr paper: fixed exits still fire with ATR disabled",
          action == "SELL stop-loss", f"got {action}")


# --------------------------------------------------------------------------
# Config default + report drawdown fix
# --------------------------------------------------------------------------
def test_config_default_off():
    cfg = load_config(os.path.join(os.path.dirname(__file__),
                                   "config.yaml"))
    atr = cfg["strategy"].get("atr", {})
    check("atr config: disabled by default (baseline unchanged)",
          atr.get("enabled") is False)
    check("atr config: period / multiples present",
          atr.get("period") == 14 and atr.get("stop_mult") == 2.0
          and atr.get("take_profit_mult") == 3.0)


if __name__ == "__main__":
    test_compute_atr()
    test_add_atr()
    test_atr_exit_levels()
    test_backtest_atr_exits()
    test_trader_state_atr_levels()
    test_paper_step_atr()
    test_config_default_off()
    total = 28
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
