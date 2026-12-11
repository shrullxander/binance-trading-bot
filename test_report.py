"""Tests for the performance report (report.py).

No network, no API keys: trade logs are fabricated in temp files,
and the real backtest CSVs are only used when present. Run:
    python test_report.py
"""

import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

from report import (build_report, detect_format, load_backtest_trades,
                    load_paper_trades, load_trades, print_report, run)

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


def _write(content):
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(content)
    return path


BACKTEST_CSV = """entry_time,exit_time,exit_price,entry_price,qty,pnl_usdt,reason
2026-11-01T00:00:00+00:00,2026-11-02T14:00:00+00:00,77869.12,77690.41,0.001286,0.03,signal
2026-11-04T06:00:00+00:00,2026-11-04T14:00:00+00:00,78869.00,78007.91,0.001281,0.90,trailing-stop
2026-11-17T14:00:00+00:00,2026-11-17T15:00:00+00:00,63717.65,65018.01,0.001531,-2.19,stop-loss
"""

PAPER_CSV = """symbol,time_utc,side,price,qty,value_usdt,fee_usdt,cash_usdt,position_qty,reason
BTCUSDT,2026-12-08T00:00:00+00:00,BUY,90000.00,0.001111,100.00,0.10,900.00,0.001111,signal
BTCUSDT,2026-12-08T01:00:00+00:00,SELL,91800.00,0.001111,102.00,0.10,1001.90,0.000000,take-profit
ETHUSDT,2026-12-08T02:00:00+00:00,BUY,3000.00,0.033333,100.00,0.10,900.00,0.033333,signal
ETHUSDT,2026-12-08T03:00:00+00:00,SELL,2940.00,0.033333,98.00,0.10,997.90,0.000000,stop-loss
SOLUSDT,2026-12-08T04:00:00+00:00,BUY,150.00,0.666667,100.00,0.10,900.00,0.666667,signal
BTCUSDT,2026-12-08T05:00:00+00:00,SELL,92000.00,0.001000,92.00,0.09,1093.81,0.000000,signal
"""


def test_detect_format():
    check("detect: backtest header recognised",
          detect_format(list(BACKTEST_CSV.splitlines()[0].split(",")))
          == "backtest")
    check("detect: paper header recognised",
          detect_format(list(PAPER_CSV.splitlines()[0].split(",")))
          == "paper")
    try:
        detect_format(["a", "b", "c"])
        check("detect: unknown header raises ValueError", False)
    except ValueError:
        check("detect: unknown header raises ValueError", True)


def test_load_backtest_trades():
    path = _write(BACKTEST_CSV)
    try:
        trades, meta = load_backtest_trades(path)
        check("backtest load: 3 trades", len(trades) == 3, f"got {len(trades)}")
        check("backtest load: pnl kept as-is",
              [t["pnl_usdt"] for t in trades] == [0.03, 0.9, -2.19])
        check("backtest load: reasons kept",
              [t["reason"] for t in trades]
              == ["signal", "trailing-stop", "stop-loss"])
        check("backtest load: meta format", meta["format"] == "backtest")
        check("backtest load: no open/unmatched",
              meta["open_positions"] == 0 and meta["unmatched_sells"] == 0)
    finally:
        os.unlink(path)


def test_load_paper_trades():
    path = _write(PAPER_CSV)
    try:
        trades, meta = load_paper_trades(path)
        check("paper load: 2 closed round trips",
              len(trades) == 2, f"got {len(trades)}")
        by_symbol = {t["symbol"]: t["pnl_usdt"] for t in trades}
        # BTC: (102.00 - 0.10) - (100.00 + 0.10) = +1.80
        # ETH: (98.00 - 0.10) - (100.00 + 0.10) = -2.20
        check("paper load: BTC round-trip pnl is +1.80",
              by_symbol.get("BTCUSDT") == 1.8, f"got {by_symbol}")
        check("paper load: ETH round-trip pnl is -2.20",
              by_symbol.get("ETHUSDT") == -2.2, f"got {by_symbol}")
        check("paper load: open SOL leg counted",
              meta["open_positions"] == 1, f"got {meta}")
        check("paper load: orphan SELL counted, not invented",
              meta["unmatched_sells"] == 1, f"got {meta}")
        check("paper load: meta format", meta["format"] == "paper")
    finally:
        os.unlink(path)


def test_paper_partial_sell_splits_leg():
    """A SELL smaller than its BUY leg closes part of the leg and
    leaves the rest open (proportional cost / proceeds)."""
    csv_text = """symbol,time_utc,side,price,qty,value_usdt,fee_usdt,cash_usdt,position_qty,reason
BTCUSDT,2026-12-08T00:00:00+00:00,BUY,10000.00,0.010000,100.00,0.10,900.00,0.010000,signal
BTCUSDT,2026-12-08T01:00:00+00:00,SELL,11000.00,0.004000,44.00,0.04,943.96,0.006000,signal
"""
    path = _write(csv_text)
    try:
        trades, meta = load_paper_trades(path)
        check("partial sell: one closed trade",
              len(trades) == 1, f"got {len(trades)}")
        # Closed 0.004 of the 0.010 leg: proceeds are already for the
        # sold qty (44.00 - 0.04 = 43.96); cost share is
        # 100.10 * 0.4 = 40.04 -> pnl 3.92.
        check("partial sell: pnl is proceeds minus cost share",
              trades and trades[0]["pnl_usdt"] == 3.92,
              f"got {trades[0]['pnl_usdt'] if trades else None}")
        check("partial sell: remainder stays open",
              meta["open_positions"] == 1, f"got {meta}")
    finally:
        os.unlink(path)


def test_paper_zero_qty_buy_skipped():
    """A zero-quantity BUY row (paper mode's pre-2026-12-08 phantom
    BUY) opens no leg: a later SELL pairs against the real BUY, and
    the report does not crash dividing by the empty leg's qty."""
    csv_text = """symbol,time_utc,side,price,qty,value_usdt,fee_usdt,cash_usdt,position_qty,reason
BTCUSDT,2026-12-07T10:00:00+00:00,BUY,90000.00,0.000000,0.00,0.00,0.00,0.000000,signal
BTCUSDT,2026-12-07T10:05:00+00:00,BUY,90000.00,0.001111,100.00,0.10,900.00,0.001111,signal
BTCUSDT,2026-12-07T11:00:00+00:00,SELL,91000.00,0.001111,101.10,0.10,1001.00,0.000000,signal
"""
    path = _write(csv_text)
    try:
        trades, meta = load_paper_trades(path)
        check("zero-qty BUY: no crash, one closed round trip",
              len(trades) == 1, f"got {len(trades)}")
        # (101.10 - 0.10) - (100.00 + 0.10) = +0.90
        check("zero-qty BUY: SELL pairs against the real leg",
              trades and trades[0]["pnl_usdt"] == 0.9,
              f"got {trades[0]['pnl_usdt'] if trades else None}")
        check("zero-qty BUY: no open leg or unmatched SELL left",
              meta["open_positions"] == 0 and meta["unmatched_sells"] == 0,
              f"got {meta}")
    finally:
        os.unlink(path)


def test_build_report():
    path = _write(BACKTEST_CSV)
    try:
        trades, _ = load_backtest_trades(path)
        rep = build_report(trades, starting_balance=1000.0)
        check("report: 3 trades, 2 wins / 1 loss",
              (rep["trades"], rep["wins"], rep["losses"]) == (3, 2, 1),
              f"got {rep['trades'], rep['wins'], rep['losses']}")
        check("report: win rate 66.67",
              rep["win_rate_pct"] == 66.67, f"got {rep['win_rate_pct']}")
        check("report: total pnl -1.26",
              rep["total_pnl_usdt"] == -1.26, f"got {rep['total_pnl_usdt']}")
        check("report: total return -0.13%",
              rep["total_return_pct"] == -0.13,
              f"got {rep['total_return_pct']}")
        check("report: best trade is +0.90 trailing-stop",
              rep["best_trade"]["pnl_usdt"] == 0.9
              and rep["best_trade"]["reason"] == "trailing-stop")
        check("report: worst trade is -2.19 stop-loss",
              rep["worst_trade"]["pnl_usdt"] == -2.19
              and rep["worst_trade"]["reason"] == "stop-loss")
        check("report: exits by reason",
              rep["by_reason"]
              == {"signal": 1, "stop-loss": 1, "trailing-stop": 1},
              f"got {rep['by_reason']}")
        # Realised drawdown: cumulative 0.03, 0.93, -1.26; peak
        # 1000.93, trough 998.74 -> -2.19 USDT (-0.22%).
        check("report: realised max drawdown -2.19 USDT",
              rep["max_drawdown_usdt"] == -2.19,
              f"got {rep['max_drawdown_usdt']}")
        check("report: realised max drawdown -0.22%",
              rep["max_drawdown_pct"] == -0.22,
              f"got {rep['max_drawdown_pct']}")
        check("report: profit factor 0.42",
              rep["profit_factor"] == 0.42, f"got {rep['profit_factor']}")
        rep_no_balance = build_report(trades)
        check("report: no balance -> return/drawdown pct are None",
              rep_no_balance["total_return_pct"] is None
              and rep_no_balance["max_drawdown_pct"] is None)
        check("report: no balance -> pnl still reported",
              rep_no_balance["total_pnl_usdt"] == -1.26)
    finally:
        os.unlink(path)


def test_build_report_empty():
    rep = build_report([])
    check("report: empty log is all zeros, no crash",
          rep["trades"] == 0 and rep["win_rate_pct"] == 0.0
          and rep["total_pnl_usdt"] == 0.0
          and rep["best_trade"] is None and rep["worst_trade"] is None
          and rep["max_drawdown_usdt"] == 0.0)


def test_build_report_max_drawdown_pct():
    # Start 1000, lose 100 (-10%), win 500, lose 120 (-8.57% from
    # the 1400 peak): the worst USDT drop is -120 but the worst
    # percent drawdown is -10.00 (the first trade). The percent
    # used to be read off the worst dollar trough (-8.57%), which
    # understated it (fixed 2026-12-11).
    trades = [
        {"entry_time": "2026-01-01T00:00", "exit_time": "2026-01-01T01:00",
         "entry_price": 100, "exit_price": 90, "qty": 1,
         "pnl_usdt": -100.0, "reason": "stop-loss", "symbol": "BTCUSDT"},
        {"entry_time": "2026-01-02T00:00", "exit_time": "2026-01-02T01:00",
         "entry_price": 100, "exit_price": 150, "qty": 1,
         "pnl_usdt": 500.0, "reason": "take-profit", "symbol": "BTCUSDT"},
        {"entry_time": "2026-01-03T00:00", "exit_time": "2026-01-03T01:00",
         "entry_price": 100, "exit_price": 88, "qty": 1,
         "pnl_usdt": -120.0, "reason": "stop-loss", "symbol": "BTCUSDT"},
    ]
    rep = build_report(trades, starting_balance=1000.0)
    check("report dd: worst USDT drawdown is -120",
          rep["max_drawdown_usdt"] == -120.0,
          f"got {rep['max_drawdown_usdt']}")
    check("report dd: worst percent drawdown is -10.00, not the "
          "percent of the worst USDT trough (-8.57)",
          rep["max_drawdown_pct"] == -10.0,
          f"got {rep['max_drawdown_pct']}")


def test_run_cli():
    path = _write(BACKTEST_CSV)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run(path, starting_balance=1000.0)
        out = buf.getvalue()
        check("run: exit 0 on a good log", code == 0, f"got {code}")
        check("run: prints win rate and drawdown",
              "Win rate:" in out and "Max drawdown:" in out)
        check("run: prints best/worst trade",
              "Best trade:" in out and "Worst trade:" in out)
        check("run: missing file returns 2",
              run("/tmp/does-not-exist-report.csv") == 2)
        bad = _write("a,b,c\n1,2,3\n")
        try:
            check("run: bad header returns 2", run(bad) == 2)
        finally:
            os.unlink(bad)
        empty = _write(BACKTEST_CSV.splitlines()[0] + "\n")
        try:
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code = run(empty, starting_balance=1000.0)
            check("run: header-only log exits 0 with a plain message",
                  code == 0 and "no closed trades" in buf2.getvalue())
        finally:
            os.unlink(empty)
    finally:
        os.unlink(path)


def test_cross_check_with_summary():
    """--summary cross-checks the report against the backtest's own
    numbers (return and win rate agree; drawdowns differ by
    construction)."""
    trades_path = _write(BACKTEST_CSV)
    summary = {"starting_balance_usdt": 1000.0, "total_return_pct": -0.13,
               "win_rate_pct": 66.67, "max_drawdown_pct": -0.25}
    fd, summary_path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run(trades_path, summary_path=summary_path)
        out = buf.getvalue()
        check("summary: exit 0", code == 0, f"got {code}")
        check("summary: starting balance taken from the JSON",
              "Starting balance:  $1,000.00" in out)
        check("summary: cross-check section printed",
              "cross-check vs backtest summary" in out
              and "Summary total return: -0.13%" in out)
    finally:
        os.unlink(trades_path)
        os.unlink(summary_path)


def test_cross_check_missing_summary_keys():
    """A --summary JSON missing the cross-checked numbers must not
    crash the report: the old code formatted the "?" fallback with
    a numeric spec (ValueError: Unknown format code 'f'), killing
    a report it already had. Missing figures now print as "?"."""
    trades_path = _write(BACKTEST_CSV)
    summary = {"starting_balance_usdt": 1000.0}  # no return/win/DD keys
    fd, summary_path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run(trades_path, summary_path=summary_path)
        out = buf.getvalue()
        check("summary: missing keys still exit 0", code == 0, f"got {code}")
        check("summary: missing return prints ?",
              "Summary total return: ?%" in out, out)
        check("summary: missing win rate / drawdown print ?",
              "Summary win rate:     ?%" in out
              and "Summary max drawdown: ?%" in out, out)
    finally:
        os.unlink(trades_path)
        os.unlink(summary_path)


if __name__ == "__main__":
    test_detect_format()
    test_load_backtest_trades()
    test_load_paper_trades()
    test_paper_partial_sell_splits_leg()
    test_paper_zero_qty_buy_skipped()
    test_build_report()
    test_build_report_empty()
    test_build_report_max_drawdown_pct()
    test_run_cli()
    test_cross_check_with_summary()
    test_cross_check_missing_summary_keys()
    total = 47
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
