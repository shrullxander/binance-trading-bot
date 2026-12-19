"""Tests for the VWAP entry filter (strategy.compute_vwap /
vwap_params / vwap_entry_allowed, backtest integration, CLI
overrides, paper mode) and for the max-daily-loss 0-threshold
fix (backtest._daily_loss_halted, bot.TraderState.daily_loss_hit).

No network, no API keys: klines are fabricated from explicit
OHLCV tuples passed in as a DataFrame. Run:  python test_vwap.py
"""

import argparse
import math
import os
import sys
from datetime import datetime, timedelta, timezone

from backtest import (_daily_loss_halted, add_vwap_arguments,
                      apply_vwap_overrides, load_config, run_backtest,
                      run_dca_backtest, run_grid_backtest,
                      run_multi_symbol_backtest)
from bot import TraderState, paper_step
from market import klines_to_df
from strategy import (add_vwap, compute_vwap, vwap_entry_allowed,
                      vwap_params)

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


def make_df(candles, start=datetime(2026, 11, 1, tzinfo=timezone.utc)):
    """candles: list of (hour_offset, open, high, low, close, volume)."""
    rows = []
    for off, o, h, l, c, v in candles:
        t = start + timedelta(hours=off)
        close_time = t + timedelta(hours=1, milliseconds=-1)
        rows.append([
            int(t.timestamp() * 1000),
            f"{o:.2f}", f"{h:.2f}", f"{l:.2f}", f"{c:.2f}", str(v),
            int(close_time.timestamp() * 1000),
            "1000.0", 50, "5.0", "500.0", "0",
        ])
    return klines_to_df(rows)


def _cfg(vwap=None, max_daily_loss_pct=2.0, breaker=None):
    v = {"enabled": False, "mode": "rolling", "period": 24,
         "side": "above", "band_pct": 0.0}
    if vwap:
        v.update(vwap)
    risk = {"fee_pct": 0.1, "position_size_pct": 10.0,
            "max_daily_loss_pct": max_daily_loss_pct}
    if breaker is not None:
        risk["portfolio_breaker"] = breaker
    return {
        "symbol": "TESTUSDT", "interval": "1h", "limit": 1000,
        "account": {"starting_balance_usdt": 1000.0},
        "risk": risk,
        "strategy": {"ema_fast": 3, "ema_slow": 8, "rsi_period": 5,
                     "rsi_overbought": 90, "stop_loss_pct": 50.0,
                     "take_profit_pct": 50.0, "trailing_stop_pct": 0.0,
                     "trailing_activation_pct": 2.0,
                     "vwap": v,
                     "grid": {"levels": 10, "spacing_pct": 1.0,
                              "capital_per_grid_pct": 10.0},
                     "dca": {"interval_candles": 1, "amount_pct": 10.0,
                             "take_profit_pct": 0,
                             "max_buys_per_cycle": 0}},
    }


def _cross_df(volumes):
    """Decline 100 -> 80 then rise to 95: one EMA BUY crossover on
    the rise. Whether it clears the VWAP depends on where the
    volume sat (heavy early = VWAP stranded near the old highs)."""
    prices = [100 - i for i in range(21)] + [81 + i for i in range(15)]
    return make_df([(i, p, p, p, p, v)
                    for i, (p, v) in enumerate(zip(prices, volumes))])


def test_compute_vwap():
    # Typical prices 100 and 110, volumes 1 and 3:
    # rolling-2 VWAP = (100*1 + 110*3) / 4 = 107.5.
    df = make_df([(0, 100, 110, 90, 100, 1),
                  (1, 110, 120, 100, 110, 3),
                  (2, 110, 120, 100, 110, 0)])
    vwap = compute_vwap(df["high"], df["low"], df["close"],
                        df["volume"], period=2, mode="rolling")
    check("rolling: warm-up candle is NaN", math.isnan(vwap.iloc[0]))
    check("rolling: volume-weighted typical price",
          abs(vwap.iloc[1] - 107.5) < 1e-9, f"got {vwap.iloc[1]}")
    check("rolling: zero-volume candle adds no weight",
          abs(vwap.iloc[2] - 110.0) < 1e-9, f"got {vwap.iloc[2]}")
    # Session mode accumulates per UTC day and resets at midnight.
    df = make_df([(0, 100, 100, 100, 100, 1),
                  (1, 110, 110, 110, 110, 3),
                  (24, 50, 50, 50, 50, 2),
                  (25, 60, 60, 60, 60, 2)])
    vwap = compute_vwap(df["high"], df["low"], df["close"],
                        df["volume"], mode="session")
    check("session: accumulates within the day",
          abs(vwap.iloc[1] - 107.5) < 1e-9, f"got {vwap.iloc[1]}")
    check("session: resets on the next UTC day",
          abs(vwap.iloc[2] - 50.0) < 1e-9
          and abs(vwap.iloc[3] - 55.0) < 1e-9,
          f"got {vwap.iloc[2]}, {vwap.iloc[3]}")
    # No volume at all: VWAP is undefined, not a fabricated price.
    df = make_df([(0, 100, 100, 100, 100, 0),
                  (1, 100, 100, 100, 100, -5)])
    vwap = compute_vwap(df["high"], df["low"], df["close"],
                        df["volume"], period=1, mode="rolling")
    check("zero/negative volume gives NaN",
          math.isnan(vwap.iloc[0]) and math.isnan(vwap.iloc[1]))
    out = add_vwap(df, period=1)
    check("add_vwap adds the column", "vwap" in out.columns)
    for name, kwargs in [("bad mode", {"mode": "weekly"}),
                         ("period 0", {"period": 0}),
                         ("period fractional", {"period": 2.5})]:
        try:
            compute_vwap(df["high"], df["low"], df["close"],
                         df["volume"], **kwargs)
            check(f"compute: {name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"compute: {name} raises ValueError", True)


def test_vwap_params_and_allowed():
    check("params: absent section is disabled with defaults",
          vwap_params({}) == (False, "rolling", 24, "above", 0.0),
          f"got {vwap_params({})}")
    check("params: partial section fills the rest",
          vwap_params({"strategy": {"vwap": {"enabled": True,
                                             "side": "below"}}})
          == (True, "rolling", 24, "below", 0.0))
    for name, bad in [("mode", {"mode": "weekly"}),
                      ("side", {"side": "sideways"}),
                      ("period 0", {"period": 0}),
                      ("band 100", {"band_pct": 100.0}),
                      ("band negative", {"band_pct": -0.5}),
                      ("band NaN", {"band_pct": float("nan")})]:
        try:
            vwap_params(_cfg(bad))
            check(f"params: bad {name} raises ValueError", False,
                  "no exception")
        except ValueError:
            check(f"params: bad {name} raises ValueError", True)
    check("allowed: above passes at/above VWAP",
          vwap_entry_allowed(101.0, 100.0)
          and vwap_entry_allowed(100.0, 100.0)
          and not vwap_entry_allowed(99.0, 100.0))
    check("allowed: below is the mirror image",
          vwap_entry_allowed(99.0, 100.0, side="below")
          and not vwap_entry_allowed(101.0, 100.0, side="below"))
    check("allowed: band demands a margin past the VWAP",
          not vwap_entry_allowed(100.5, 100.0, band_pct=1.0)
          and vwap_entry_allowed(101.0, 100.0, band_pct=1.0)
          and not vwap_entry_allowed(99.5, 100.0, side="below",
                                     band_pct=1.0))
    check("allowed: unavailable VWAP fails closed",
          not vwap_entry_allowed(100.0, None)
          and not vwap_entry_allowed(100.0, float("nan"))
          and not vwap_entry_allowed(100.0, 0.0)
          and not vwap_entry_allowed(100.0, 100.0, side="sideways"))


def test_vwap_backtest_filter():
    heavy_early = [1000] * 21 + [1] * 15
    # Baseline: filter off, the crossover trades.
    summary, _ = run_backtest(_cfg(), df=_cross_df(heavy_early))
    check("backtest: filter off keeps the BUY",
          summary["trades"] == 1 and summary["vwap_enabled"] is False
          and summary["vwap_filtered_buys"] == 0,
          f"got {summary['trades']} trades")
    # Heavy volume at the old highs strands the rolling VWAP
    # above the recovering close: the BUY is filtered out.
    summary, trades = run_backtest(
        _cfg({"enabled": True}), df=_cross_df(heavy_early))
    check("backtest: close below VWAP blocks the entry",
          summary["trades"] == 0 and len(trades) == 0,
          f"got {summary['trades']} trades")
    check("backtest: summary counts the filtered BUY",
          summary["vwap_enabled"] is True
          and summary["vwap_mode"] == "rolling"
          and summary["vwap_period"] == 24
          and summary["vwap_side"] == "above"
          and summary["vwap_filtered_buys"] == 1,
          f"got {summary.get('vwap_filtered_buys')}")
    # The same data passes the mean-reversion (below) reading.
    summary, _ = run_backtest(
        _cfg({"enabled": True, "side": "below"}),
        df=_cross_df(heavy_early))
    check("backtest: side=below lets the same BUY through",
          summary["trades"] == 1
          and summary["vwap_filtered_buys"] == 0,
          f"got {summary['trades']} trades")
    # Volume concentrated on the rise pulls the VWAP under the
    # close: the trend-confirmation reading passes.
    heavy_late = [1] * 21 + [1000] * 15
    summary, _ = run_backtest(
        _cfg({"enabled": True}), df=_cross_df(heavy_late))
    check("backtest: close above VWAP lets the BUY through",
          summary["trades"] == 1
          and summary["vwap_filtered_buys"] == 0,
          f"got {summary['trades']} trades")
    # Session VWAP on this single-day frame accumulates from the
    # first candle; the crossover close clears it.
    summary, _ = run_backtest(
        _cfg({"enabled": True, "mode": "session"}),
        df=_cross_df(heavy_early))
    check("backtest: session mode runs and reports itself",
          summary["vwap_mode"] == "session"
          and summary["trades"] == 1,
          f"got {summary['trades']} trades")
    # Grid/DCA have no signals: the filter is ignored there.
    df = make_df([(0, 100, 100, 100, 100, 10),
                  (1, 99, 99, 98.9, 99, 10)])
    summary, _ = run_grid_backtest(
        _cfg({"enabled": True}), "TESTUSDT", "1h", df)
    check("backtest: grid ignores the filter",
          summary["vwap_enabled"] is False
          and summary["vwap_filtered_buys"] == 0)
    summary, _ = run_dca_backtest(
        _cfg({"enabled": True}), "TESTUSDT", "1h", df)
    check("backtest: DCA ignores the filter",
          summary["vwap_enabled"] is False and summary["dca_buys"] == 2,
          f"got {summary['dca_buys']} buys")
    # Joint portfolio-breaker engine: filter still applies and
    # the aggregate sums the blocked BUYs.
    cfg = _cfg({"enabled": True},
               breaker={"enabled": True, "max_drawdown_pct": 50.0})
    results, aggregate = run_multi_symbol_backtest(
        cfg, symbols=["AAAUSDT", "BBBUSDT"], strategy_name="ema",
        dfs={"AAAUSDT": _cross_df(heavy_early),
             "BBBUSDT": _cross_df(heavy_early)})
    check("joint: filter blocks both symbols, aggregate sums it",
          all(s["trades"] == 0 for s, _ in results)
          and aggregate["vwap_enabled"] is True
          and aggregate["vwap_filtered_buys"] == 2,
          f"got {aggregate.get('vwap_filtered_buys')}")


def test_vwap_paper_step():
    log = []
    alerts = []

    def fake_log(side, symbol, price, qty, reason):
        log.append((side, reason))

    cfg = _cfg({"enabled": True})
    state = TraderState(cfg)
    action = paper_step(state, "TESTUSDT", 90.0, "BUY", fake_log,
                        "00:00:00", alert=alerts.append, vwap=100.0)
    check("paper: BUY below VWAP is refused",
          action == "HOLD" and state.qty == 0 and not log,
          f"got {action}")
    check("paper: refusal emits a vwap-filter halt alert",
          len(alerts) == 1 and alerts[0]["event"] == "halt"
          and alerts[0]["reason"] == "vwap-filter",
          f"got {alerts}")
    action = paper_step(state, "TESTUSDT", 110.0, "BUY", fake_log,
                        "00:00:01", alert=alerts.append, vwap=100.0)
    check("paper: BUY above VWAP opens",
          action == "BUY signal" and state.qty > 0, f"got {action}")
    # No VWAP reading at all (warm-up) also refuses, fail-closed.
    state2 = TraderState(cfg)
    action = paper_step(state2, "TESTUSDT", 110.0, "BUY", fake_log,
                        "00:00:02", vwap=float("nan"))
    check("paper: missing VWAP refuses the BUY",
          action == "HOLD" and state2.qty == 0, f"got {action}")
    # Filter off: VWAP is irrelevant.
    state3 = TraderState(_cfg())
    action = paper_step(state3, "TESTUSDT", 90.0, "BUY", fake_log,
                        "00:00:03", vwap=100.0)
    check("paper: filter off ignores VWAP",
          action == "BUY signal" and state3.qty > 0, f"got {action}")


def test_vwap_cli_and_config():
    cfg = _cfg()
    out = apply_vwap_overrides(cfg, period=48, side="below")
    check("cli: parameter flags imply enabling",
          out["strategy"]["vwap"]["enabled"] is True
          and out["strategy"]["vwap"]["period"] == 48
          and out["strategy"]["vwap"]["side"] == "below")
    check("cli: input config is never mutated",
          cfg["strategy"]["vwap"]["enabled"] is False
          and cfg["strategy"]["vwap"]["period"] == 24)
    out = apply_vwap_overrides(cfg, enabled=False, period=48)
    check("cli: explicit --no-vwap wins over parameter flags",
          out["strategy"]["vwap"]["enabled"] is False
          and out["strategy"]["vwap"]["period"] == 48)
    check("cli: no flags is a no-op", apply_vwap_overrides(cfg) is cfg)
    parser = add_vwap_arguments(argparse.ArgumentParser())
    args = parser.parse_args(["--vwap", "--vwap-mode", "session",
                              "--vwap-band-pct", "0.5"])
    check("cli: flags parse",
          args.vwap is True and args.vwap_mode == "session"
          and args.vwap_band_pct == 0.5 and args.vwap_period is None)
    real = load_config(os.path.join(os.path.dirname(__file__),
                                    "config.yaml"))
    check("config: vwap ships disabled with documented defaults",
          vwap_params(real) == (False, "rolling", 24, "above", 0.0),
          f"got {vwap_params(real)}")
    check("config: live stays off (triple gate untouched)",
          real["live"]["enabled"] is False
          and real["live"]["confirm"] == "")


def test_daily_loss_zero_threshold_fix():
    """Regression (2026-12-19): max_daily_loss_pct 0 (or negative)
    used to halt entries from the first candle — daily_pnl 0
    satisfies 0 <= -0 — so a config meaning "no daily halt"
    silently blocked every trade. 0 now disables the halt, the
    repo's 0-means-off convention; a positive threshold still
    halts exactly as before."""
    check("halt helper: zero threshold never halts",
          not _daily_loss_halted({}, "2026-11-01", 0.0)
          and not _daily_loss_halted({"2026-11-01": -500.0},
                                     "2026-11-01", 0.0))
    check("halt helper: negative/NaN threshold never halts",
          not _daily_loss_halted({}, "2026-11-01", -20.0)
          and not _daily_loss_halted({}, "2026-11-01", float("nan")))
    check("halt helper: positive threshold still halts",
          _daily_loss_halted({"2026-11-01": -20.0}, "2026-11-01", 20.0)
          and not _daily_loss_halted({"2026-11-01": -19.0},
                                     "2026-11-01", 20.0)
          and not _daily_loss_halted({}, "2026-11-01", 20.0))
    # DCA scheduled buys happen again at threshold 0 (was: 0 buys).
    df = make_df([(i, 100, 100, 100, 100, 10) for i in range(3)])
    summary, _ = run_dca_backtest(
        _cfg(max_daily_loss_pct=0.0), "TESTUSDT", "1h", df)
    check("fix: DCA buys with max_daily_loss_pct 0",
          summary["dca_buys"] == 3, f"got {summary['dca_buys']}")
    summary, _ = run_dca_backtest(
        _cfg(max_daily_loss_pct=-1.0), "TESTUSDT", "1h", df)
    check("fix: DCA buys with a negative threshold",
          summary["dca_buys"] == 3, f"got {summary['dca_buys']}")
    # Grid dip buys likewise.
    df = make_df([(0, 100, 100, 100, 100, 10),
                  (1, 99, 99, 98.9, 99, 10)])
    summary, _ = run_grid_backtest(
        _cfg(max_daily_loss_pct=0.0), "TESTUSDT", "1h", df)
    check("fix: grid buys the dip with max_daily_loss_pct 0",
          summary["trades"] >= 1, f"got {summary['trades']} trades")
    # Paper/live state: no halt at 0, even after a recorded loss;
    # the shipped 2% threshold still halts.
    state = TraderState(_cfg(max_daily_loss_pct=0.0))
    check("fix: paper state not halted at threshold 0",
          not state.daily_loss_hit())
    state.record_exit(-500.0)
    check("fix: paper state still not halted after a loss at 0",
          not state.daily_loss_hit())
    state = TraderState(_cfg(max_daily_loss_pct=2.0))
    state.record_exit(-20.0)
    check("fix: positive threshold still halts paper entries",
          state.daily_loss_hit())


if __name__ == "__main__":
    test_compute_vwap()
    test_vwap_params_and_allowed()
    test_vwap_backtest_filter()
    test_vwap_paper_step()
    test_vwap_cli_and_config()
    test_daily_loss_zero_threshold_fix()
    total = 43
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
