"""Tests for trade alerts (alerts.py) + the paper SELL-log fix.

No network, no API keys: the webhook failure path is checked against
a closed localhost port, and run_backtest is exercised on fabricated
klines passed in as a DataFrame. Run:  python test_alerts.py
"""

import io
import json
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone

from alerts import AlertSink, build_alert
from backtest import run_backtest
from bot import TraderState, paper_step
from market import klines_to_df
from test_multi_symbol import _paper_cfg, make_raw_klines

failures = 0


def check(name, cond, detail=""):
    global failures
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        failures += 1


# --------------------------------------------------------------------------
# Payload shape
# --------------------------------------------------------------------------
def test_build_alert():
    alert = build_alert("entry", "btcusdt", mode="paper", side="BUY",
                        price=60123.456, qty=0.001665001, reason="signal",
                        cash_usdt=900.0)
    check("alert: type/event/mode/symbol present",
          alert["type"] == "trade_alert" and alert["event"] == "entry"
          and alert["mode"] == "paper" and alert["symbol"] == "BTCUSDT",
          str(alert))
    check("alert: symbol upper-cased", alert["symbol"] == "BTCUSDT")
    check("alert: price rounded to cents, qty to 6dp",
          alert["price"] == 60123.46 and alert["qty"] == 0.001665,
          str(alert))
    check("alert: timestamp is an ISO string",
          isinstance(alert["timestamp"], str)
          and "T" in alert["timestamp"])
    check("alert: fields that do not apply are omitted",
          "pnl_usdt" not in alert and "remaining_qty" not in alert)
    halt = build_alert("halt", "BTCUSDT", mode="live", side="BUY",
                       reason="max-daily-loss")
    check("alert: halt carries no price/qty/pnl",
          "price" not in halt and "qty" not in halt
          and "pnl_usdt" not in halt and halt["reason"] == "max-daily-loss")
    extra = build_alert("exit", "BTCUSDT", mode="live", side="SELL",
                        price=60000.0, qty=0.05, reason="signal",
                        extra={"remaining_qty": 0.05})
    check("alert: extra fields merged in",
          extra.get("remaining_qty") == 0.05)
    try:
        build_alert("boom", "BTCUSDT", mode="paper")
        check("alert: unknown event raises ValueError", False, "no exception")
    except ValueError:
        check("alert: unknown event raises ValueError", True)
    fixed = build_alert("entry", "BTCUSDT", mode="backtest",
                        timestamp=datetime(2026, 12, 7, 3, 0,
                                           tzinfo=timezone.utc))
    check("alert: datetime timestamp becomes ISO",
          fixed["timestamp"] == "2026-12-07T03:00:00+00:00",
          fixed["timestamp"])


# --------------------------------------------------------------------------
# Sink: disabled / enabled / webhook failure
# --------------------------------------------------------------------------
def test_sink_disabled():
    with tempfile.TemporaryDirectory() as tmp:
        log = f"{tmp}/alerts.log"
        sink = AlertSink({}, enabled=False, log_file=log)
        out = io.StringIO()
        with redirect_stdout(out):
            delivered = sink.emit(build_alert("entry", "BTCUSDT",
                                              mode="paper"))
        check("sink disabled: emit returns False", delivered is False)
        check("sink disabled: nothing printed", out.getvalue() == "")
        import os
        check("sink disabled: no log file created",
              not os.path.exists(log))


def test_sink_enabled():
    with tempfile.TemporaryDirectory() as tmp:
        log = f"{tmp}/alerts.log"
        sink = AlertSink({}, enabled=True, log_file=log)
        out = io.StringIO()
        with redirect_stdout(out):
            delivered = sink.emit(build_alert(
                "exit", "ETHUSDT", mode="paper", side="SELL",
                price=3050.0, qty=0.03, reason="take-profit",
                pnl_usdt=1.83, cash_usdt=1001.83))
        check("sink enabled: emit returns True", delivered is True)
        line = out.getvalue().strip()
        parsed = json.loads(line)
        check("sink enabled: stdout line is one JSON alert",
              parsed["type"] == "trade_alert"
              and parsed["event"] == "exit"
              and parsed["reason"] == "take-profit"
              and parsed["pnl_usdt"] == 1.83, line)
        with open(log, encoding="utf-8") as fh:
            logged = fh.read().strip()
        check("sink enabled: same line appended to the log file",
              logged == line)


def test_sink_webhook_failure_never_raises():
    # Closed localhost port: connection refused immediately, no
    # external network. A dead webhook must not take the bot down.
    with tempfile.TemporaryDirectory() as tmp:
        sink = AlertSink({}, enabled=True, log_file=f"{tmp}/a.log",
                         webhook_url="http://127.0.0.1:1/hook")
        err = io.StringIO()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            delivered = sink.emit(build_alert("entry", "BTCUSDT",
                                              mode="paper"))
        check("webhook dead: emit still returns True", delivered is True)
        check("webhook dead: failure reported on stderr, not raised",
              "webhook POST failed" in err.getvalue(), err.getvalue())


# --------------------------------------------------------------------------
# paper_step emits alerts (and the SELL-log fix)
# --------------------------------------------------------------------------
def test_paper_step_alerts():
    state = TraderState(_paper_cfg())
    alerts = []
    logged = []

    def fake_log(side, symbol, price, qty, reason):
        # Mirrors run_paper's log_trade: reads state.qty at call time,
        # so this is what actually lands in paper_trades.csv.
        logged.append({"side": side, "position_qty": state.qty,
                       "qty": qty})

    action = paper_step(state, "BTCUSDT", 60000.0, "BUY", fake_log,
                        "00:00:01", alert=alerts.append)
    check("paper alert: BUY emits one entry alert",
          len(alerts) == 1 and alerts[0]["event"] == "entry"
          and alerts[0]["side"] == "BUY"
          and alerts[0]["symbol"] == "BTCUSDT"
          and alerts[0]["mode"] == "paper", str(alerts))
    check("paper log: BUY row position_qty is the open position",
          logged[0]["position_qty"] == logged[0]["qty"] > 0, str(logged[0]))
    action = paper_step(state, "BTCUSDT", 61000.0, "SELL", fake_log,
                        "00:00:02", alert=alerts.append)
    check("paper alert: SELL emits one exit alert with reason + pnl",
          len(alerts) == 2 and alerts[1]["event"] == "exit"
          and alerts[1]["reason"] == "signal"
          and "pnl_usdt" in alerts[1], str(alerts))
    check("paper log FIX: SELL row position_qty is 0 (position closed)",
          logged[1]["position_qty"] == 0.0,
          f"got {logged[1]['position_qty']}")
    # Halt: book a -2% day, then a BUY must be refused + alerted.
    state3 = TraderState(_paper_cfg())
    state3.daily_pnl[state3._today()] = -20.0  # -2% of $1000
    halted = []
    action = paper_step(state3, "BTCUSDT", 60000.0, "BUY", fake_log,
                        "00:00:03", alert=halted.append)
    check("paper alert: halted BUY emits a halt alert, no trade",
          action == "HOLD" and len(halted) == 1
          and halted[0]["event"] == "halt"
          and halted[0]["reason"] == "max-daily-loss", str(halted))
    # HOLD with no position emits nothing.
    quiet = []
    paper_step(TraderState(_paper_cfg()), "BTCUSDT", 60000.0, "HOLD",
               fake_log, "00:00:04", alert=quiet.append)
    check("paper alert: HOLD emits nothing", quiet == [])


# --------------------------------------------------------------------------
# Backtest emits alerts on synthetic klines
# --------------------------------------------------------------------------
def test_backtest_alerts():
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    df = klines_to_df(make_raw_klines(60, start))
    alerts = []
    summary, trades = run_backtest(_paper_cfg(), df=df,
                                   alert=alerts.append)
    check("backtest alert: at least one alert fired",
          len(alerts) > 0, f"got {len(alerts)}")
    check("backtest alert: every event is entry/exit/halt",
          all(a["event"] in ("entry", "exit", "halt") for a in alerts))
    check("backtest alert: every alert is JSON-serialisable",
          all(json.dumps(a) for a in alerts))
    entries = [a for a in alerts if a["event"] == "entry"]
    exits = [a for a in alerts if a["event"] == "exit"]
    check("backtest alert: every entry has a matching exit",
          len(entries) == len(exits) and len(entries) == len(trades),
          f"entries={len(entries)} exits={len(exits)} "
          f"trades={len(trades)}")
    check("backtest alert: exits carry pnl, entries do not",
          all("pnl_usdt" in a for a in exits)
          and all("pnl_usdt" not in a for a in entries))
    check("backtest alert: timestamps are the candle times",
          all(a["timestamp"].startswith("2026-11-") for a in alerts),
          alerts[0]["timestamp"] if alerts else "no alerts")


if __name__ == "__main__":
    test_build_alert()
    test_sink_disabled()
    test_sink_enabled()
    test_sink_webhook_failure_never_raises()
    test_paper_step_alerts()
    test_backtest_alerts()
    total = 25
    print(f"\n{total - failures}/{total} checks passed"
          if failures == 0 else
          f"\n{total - failures}/{total} passed, {failures} FAILED")
    sys.exit(1 if failures else 0)
