"""Tests for the portfolio-level max-drawdown circuit breaker
(strategy.PortfolioBreaker, the backtest + paper/live wiring, CLI
overrides, and the config default) and for the position_size_pct
above-100 clamp fix.

No network, no API keys: breaker math is checked on hand-computed
equity readings, and run_backtest / run_multi_symbol_backtest /
paper_step are exercised on fabricated klines passed in as
DataFrames. Run:  python test_portfolio_breaker.py
"""

import copy
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from backtest import (apply_portfolio_breaker_overrides, load_config,
                      run_backtest, run_multi_symbol_backtest)
from bot import TraderState, paper_step
from strategy import PortfolioBreaker, portfolio_breaker_from_config

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# --------------------------------------------------------------------------
# Breaker math
# --------------------------------------------------------------------------
def test_breaker_math():
    b = PortfolioBreaker(enabled=True, max_drawdown_pct=10.0,
                         starting_equity=1000.0)
    check("breaker: seeded peak is the starting equity",
          b.peak_equity == 1000.0 and not b.halted)
    check("breaker: new equity high raises the peak, no trip",
          b.update(1100.0) is False and b.peak_equity == 1100.0
          and b.current_drawdown_pct == 0.0)
    # 1000 is 9.09% below the 1100 peak: under the 10% threshold.
    check("breaker: drawdown below threshold does not trip",
          b.update(1000.0) is False and not b.halted
          and abs(b.current_drawdown_pct - 9.0909) < 0.001)
    # 990 is exactly 10% below the peak: trips (>= threshold).
    check("breaker: drawdown at threshold trips exactly once",
          b.update(990.0, timestamp="t-trip") is True and b.halted
          and b.triggered_at == "t-trip"
          and b.update(1200.0) is False and b.halted)
    check("breaker: worst drawdown is remembered after recovery",
          abs(b.worst_drawdown_pct - 10.0) < 1e-9)
    fields = b.summary_fields()
    check("breaker: summary fields record the trip",
          fields["portfolio_breaker_enabled"] is True
          and fields["portfolio_max_drawdown_pct"] == 10.0
          and fields["portfolio_breaker_triggered"] is True
          and fields["portfolio_breaker_triggered_at"] == "t-trip"
          and fields["portfolio_peak_equity_usdt"] == 1200.0)
    # Peak is measured from the start, not the first tick: a
    # portfolio that only loses trips off its starting equity.
    b2 = PortfolioBreaker(enabled=True, max_drawdown_pct=5.0,
                          starting_equity=1000.0)
    check("breaker: all-loss run trips off the starting equity",
          b2.update(960.0) is False and b2.update(950.0) is True)
    # Disabled / unusable thresholds never halt.
    for bad in (0.0, -5.0, float("nan"), float("inf"), "soon", None,
                100.1):
        bb = PortfolioBreaker(enabled=True, max_drawdown_pct=bad,
                              starting_equity=1000.0)
        if bb.enabled or bb.update(0.0) or bb.halted:
            check(f"breaker: threshold {bad!r} disables it", False)
            break
    else:
        check("breaker: 0/negative/NaN/inf/non-number/>100% disables it",
              True)
    off = PortfolioBreaker(enabled=False, max_drawdown_pct=1.0,
                           starting_equity=1000.0)
    check("breaker: disabled breaker never trips",
          off.update(1.0) is False and not off.halted
          and off.summary_fields()["portfolio_breaker_enabled"] is False)
    b3 = PortfolioBreaker(enabled=True, max_drawdown_pct=10.0,
                          starting_equity=1000.0)
    check("breaker: unusable equity readings are ignored",
          b3.update(None) is False and b3.update(float("nan")) is False
          and b3.update(-50.0) is False and not b3.halted
          and b3.peak_equity == 1000.0)
    check("breaker: from_config absent section is disabled",
          portfolio_breaker_from_config({}).enabled is False
          and portfolio_breaker_from_config(
              {"risk": {"portfolio_breaker": {"enabled": True,
                                              "max_drawdown_pct": 7.5}}},
              500.0).threshold_pct == 7.5)


# --------------------------------------------------------------------------
# Backtest integration (single symbol, grid, joint multi-symbol)
# --------------------------------------------------------------------------
def _cfg(breaker_pct=None):
    """Wide exits + 50% size so only the breaker can close the
    synthetic trade (fixed stop/TP at 50%, trailing off)."""
    cfg = {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": {"fee_pct": 0.1, "position_size_pct": 50.0,
                 "max_daily_loss_pct": 50.0},
        "strategy": {"ema_fast": 12, "ema_slow": 26, "rsi_period": 14,
                     "rsi_overbought": 90, "stop_loss_pct": 50.0,
                     "take_profit_pct": 50.0, "trailing_stop_pct": 0.0,
                     "trailing_activation_pct": 2.0,
                     "rsi_macd": {"macd_fast": 12, "macd_slow": 26,
                                  "macd_signal": 9, "rsi_period": 14,
                                  "rsi_oversold": 30, "rsi_overbought": 70},
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0},
                     "atr": {"enabled": False, "period": 14,
                             "stop_mult": 2.0, "take_profit_mult": 3.0}},
    }
    if breaker_pct is not None:
        cfg["risk"]["portfolio_breaker"] = {
            "enabled": True, "max_drawdown_pct": breaker_pct}
    return cfg


def _frame():
    """Slide, sharp rise (BUY at 102.50), 8-candle drop to 96, then a
    long rise with a second BUY — the second BUY must be refused
    once the breaker has tripped on the drop."""
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    closes = [100.0] * 14
    price = 100.0
    for _ in range(20):
        price -= 0.25
        closes.append(round(price, 2))
    for _ in range(6):
        price += 1.5
        closes.append(round(price, 2))
    for _ in range(8):
        price -= 1.0
        closes.append(round(price, 2))
    for _ in range(20):
        price += 1.0
        closes.append(round(price, 2))
    closes += [price] * 5
    rows = [{"open_time": start + timedelta(hours=i), "open": cl,
             "high": cl + 0.25, "low": cl - 0.25, "close": cl,
             "volume": 1.0,
             "close_time": start + timedelta(hours=i, minutes=59)}
            for i, cl in enumerate(closes)]
    return pd.DataFrame(rows).set_index("open_time").sort_index()


def test_backtest_breaker():
    df = _frame()
    s_off, t_off = run_backtest(_cfg(), df=df.copy())
    check("backtest breaker: off by default, both BUYs trade",
          s_off["portfolio_breaker_enabled"] is False
          and s_off["portfolio_breaker_triggered"] is False
          and len(t_off) == 2, f"trades={t_off.to_dict('records')}")
    alerts = []
    s_on, t_on = run_backtest(_cfg(2.0), df=df.copy(),
                              alert=alerts.append)
    check("backtest breaker: trips on the drop and closes the position",
          s_on["portfolio_breaker_triggered"] is True
          and s_on["portfolio_breaker_triggered_at"] is not None
          and len(t_on) == 1
          and t_on.iloc[0]["reason"] == "portfolio-breaker",
          f"summary={s_on} trades={t_on.to_dict('records')}")
    check("backtest breaker: later BUY refused (no second trade)",
          s_on["trades"] == 1
          and s_on["final_balance_usdt"] < s_off["final_balance_usdt"])
    check("backtest breaker: halt + exit alerts carry the reasons",
          any(a["event"] == "halt"
              and a["reason"] == "portfolio-drawdown" for a in alerts)
          and any(a["event"] == "exit"
                  and a["reason"] == "portfolio-breaker" for a in alerts))
    check("backtest breaker: summary records peak and worst drawdown",
          s_on["portfolio_peak_equity_usdt"] > 1000.0
          and s_on["portfolio_worst_drawdown_pct"] >= 2.0
          and s_on["portfolio_max_drawdown_pct"] == 2.0)
    # A threshold the drop never reaches changes nothing.
    s_far, t_far = run_backtest(_cfg(50.0), df=df.copy())
    check("backtest breaker: unreachable threshold = baseline result",
          s_far["portfolio_breaker_triggered"] is False
          and s_far["final_balance_usdt"] == s_off["final_balance_usdt"]
          and len(t_far) == 2
          and 0.0 < s_far["portfolio_worst_drawdown_pct"] < 50.0)
    # Threshold 0 disables even when enabled: true in config.
    cfg0 = _cfg(0.0)
    s0, t0 = run_backtest(cfg0, df=df.copy())
    check("backtest breaker: threshold 0 disables it",
          s0["portfolio_breaker_enabled"] is False and len(t0) == 2)


def test_grid_breaker():
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    closes = [float(100 - i) for i in range(11)] + [90.0] * 3
    rows = [{"open_time": start + timedelta(hours=i), "open": cl,
             "high": cl + 0.1, "low": cl - 0.1, "close": cl,
             "volume": 1.0,
             "close_time": start + timedelta(hours=i, minutes=59)}
            for i, cl in enumerate(closes)]
    df = pd.DataFrame(rows).set_index("open_time").sort_index()
    s_on, t_on = run_backtest(_cfg(2.0), strategy_name="grid",
                              df=df.copy())
    check("grid breaker: tripping closes every open lot",
          s_on["portfolio_breaker_triggered"] is True
          and len(t_on) >= 1
          and set(t_on["reason"]) == {"portfolio-breaker"},
          f"trades={t_on.to_dict('records')}")
    s_off, _ = run_backtest(_cfg(), strategy_name="grid", df=df.copy())
    check("grid breaker: off keeps the lots to close-at-end",
          s_off["portfolio_breaker_triggered"] is False)


def test_joint_multi_symbol():
    df = _frame()
    dfs = {"AAAUSDT": df.copy(), "BBBUSDT": df.copy()}
    alerts = []
    results, agg = run_multi_symbol_backtest(
        _cfg(2.0), symbols=["AAAUSDT", "BBBUSDT"], dfs=dfs,
        alert=alerts.append)
    check("joint breaker: halt closes BOTH symbols' positions",
          agg["portfolio_breaker_triggered"] is True
          and all(len(t) == 1
                  and t.iloc[0]["reason"] == "portfolio-breaker"
                  for _, t in results),
          f"agg={agg}")
    check("joint breaker: aggregate peak is the combined equity peak",
          agg["portfolio_peak_equity_usdt"] > 2000.0
          and agg["starting_balance_usdt"] == 2000.0
          and agg["max_drawdown_pct"] < 0.0)
    check("joint breaker: one ALL halt alert for the portfolio",
          sum(1 for a in alerts if a["event"] == "halt"
              and a["symbol"] == "ALL"
              and a["reason"] == "portfolio-drawdown") == 1)
    # No trip: joint stepping must reproduce the independent runs.
    res_joint, agg_joint = run_multi_symbol_backtest(
        _cfg(50.0), symbols=["AAAUSDT", "BBBUSDT"],
        dfs={"AAAUSDT": df.copy(), "BBBUSDT": df.copy()})
    res_indep, _ = run_multi_symbol_backtest(
        _cfg(), symbols=["AAAUSDT", "BBBUSDT"],
        dfs={"AAAUSDT": df.copy(), "BBBUSDT": df.copy()})
    check("joint breaker: no trip = independent per-symbol results",
          [s["final_balance_usdt"] for s, _ in res_joint]
          == [s["final_balance_usdt"] for s, _ in res_indep]
          and [s["trades"] for s, _ in res_joint]
          == [s["trades"] for s, _ in res_indep]
          and agg_joint["portfolio_breaker_triggered"] is False)


# --------------------------------------------------------------------------
# Paper state machine + CLI overrides + config default
# --------------------------------------------------------------------------
def test_paper_breaker():
    logged = []

    def log_trade(side, symbol, price, qty, reason):
        logged.append((side, reason))

    cfg = _cfg(2.0)
    cfg["risk"]["position_size_pct"] = 10.0
    cfg["strategy"]["stop_loss_pct"] = 2.0
    cfg["strategy"]["take_profit_pct"] = 4.0
    state = TraderState(cfg)
    alerts = []
    action = paper_step(state, "TESTUSDT", 100.0, "BUY", log_trade,
                        "00:00:00", alert=alerts.append,
                        breaker_halted=True)
    check("paper breaker: halted BUY is refused with a halt alert",
          action == "HOLD" and state.qty == 0
          and state.cash == 1000.0
          and alerts and alerts[0]["event"] == "halt"
          and alerts[0]["reason"] == "portfolio-drawdown")
    paper_step(state, "TESTUSDT", 100.0, "BUY", log_trade, "00:00:01")
    check("paper breaker: unhalted BUY still opens",
          state.qty > 0 and state.cash < 1000.0)
    action = paper_step(state, "TESTUSDT", 99.0, "HOLD", log_trade,
                        "00:00:02", alert=alerts.append,
                        force_exit_reason="portfolio-breaker")
    check("paper breaker: force exit flattens at the current price",
          action == "SELL portfolio-breaker" and state.qty == 0
          and logged[-1] == ("SELL", "portfolio-breaker"))


def test_cli_overrides_and_config():
    cfg = _cfg()
    out = apply_portfolio_breaker_overrides(cfg, max_drawdown_pct=5.0)
    check("cli breaker: a threshold flag implies enabling",
          out["risk"]["portfolio_breaker"]["enabled"] is True
          and out["risk"]["portfolio_breaker"]["max_drawdown_pct"] == 5.0)
    out = apply_portfolio_breaker_overrides(
        cfg, enabled=False, max_drawdown_pct=5.0)
    check("cli breaker: --no-portfolio-breaker wins over the threshold",
          out["risk"]["portfolio_breaker"]["enabled"] is False
          and out["risk"]["portfolio_breaker"]["max_drawdown_pct"] == 5.0)
    check("cli breaker: input config is never mutated",
          "portfolio_breaker" not in cfg["risk"])
    check("cli breaker: no flags is a no-op",
          apply_portfolio_breaker_overrides(cfg) is cfg)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    section = real["risk"].get("portfolio_breaker", {})
    check("breaker config: disabled by default (baseline unchanged)",
          section.get("enabled") is False)
    check("breaker config: conservative 10% threshold present",
          section.get("max_drawdown_pct") == 10.0)


# --------------------------------------------------------------------------
# Fix: position_size_pct above 100 must not spend past the balance
# --------------------------------------------------------------------------
def test_position_size_clamp_fix():
    cfg = _cfg()
    cfg["risk"]["position_size_pct"] = 150.0
    state = TraderState(cfg)
    # Before the fix this returned 1500.0 from a $1,000 balance:
    # paper cash went to -$500, a live order exceeded free USDT.
    check("fix: paper/live spend clamps at the available balance",
          state.position_spend(1000.0, 100.0) == 1000.0)
    logged = []
    paper_step(state, "TESTUSDT", 100.0, "BUY",
               lambda *a: logged.append(a), "00:00:00")
    check("fix: paper BUY at 150% leaves cash at zero, not negative",
          state.cash == 0.0 and state.qty > 0,
          f"cash {state.cash}")
    # Backtest: 150% and 100% must now buy the identical quantity.
    df = _frame()
    cfg100 = copy.deepcopy(cfg)
    cfg100["risk"]["position_size_pct"] = 100.0
    _, t150 = run_backtest(cfg, df=df.copy())
    _, t100 = run_backtest(cfg100, df=df.copy())
    check("fix: backtest 150% sizes exactly like 100%",
          len(t150) == len(t100) >= 1
          and float(t150.iloc[0]["qty"]) == float(t100.iloc[0]["qty"]),
          f"150={t150.to_dict('records')} 100={t100.to_dict('records')}")
    cfg_neg = copy.deepcopy(cfg)
    cfg_neg["risk"]["position_size_pct"] = -10.0
    check("fix: negative position size spends nothing",
          TraderState(cfg_neg).position_spend(1000.0, 100.0) == 0.0)


if __name__ == "__main__":
    test_breaker_math()
    test_backtest_breaker()
    test_grid_breaker()
    test_joint_multi_symbol()
    test_paper_breaker()
    test_cli_overrides_and_config()
    test_position_size_clamp_fix()
    total = 32
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
