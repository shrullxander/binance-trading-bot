"""Trade alerts — structured, webhook-ready JSON events.

Every trade entry, exit (stop-loss / take-profit / trailing stop /
signal / close-at-end) and max-daily-loss halt emits one alert: a
single JSON object printed as one line on stdout and appended to
``alerts.log`` (config: ``alerts.log_file``). The JSON object IS the
webhook payload — POST it to any endpoint that accepts JSON
(Discord/Slack webhook, n8n, your own server) by setting
``alerts.webhook_url`` in config.yaml; empty means no POST and the
alerts stay local only. A failed webhook POST never stops the bot:
it is logged to stderr and the trade continues.

Payload shape (fields that do not apply are omitted, e.g. ``pnl_usdt``
only appears on exits and ``qty`` is absent on halt alerts)::

    {"type": "trade_alert", "event": "entry", "timestamp": "2026-12-07T03:00:00+00:00",
     "mode": "paper", "symbol": "BTCUSDT", "side": "BUY", "price": 60123.45,
     "qty": 0.001665, "reason": "signal", "cash_usdt": 900.0}

    {"type": "trade_alert", "event": "exit", "timestamp": "...",
     "mode": "paper", "symbol": "BTCUSDT", "side": "SELL", "price": 61234.56,
     "qty": 0.001665, "reason": "take-profit", "pnl_usdt": 1.83, "cash_usdt": 1001.83}

    {"type": "trade_alert", "event": "halt", "timestamp": "...",
     "mode": "live", "symbol": "BTCUSDT", "side": "BUY",
     "reason": "max-daily-loss", "cash_usdt": 980.0}

Events: ``entry`` (a buy filled), ``exit`` (a sell filled, ``reason``
names which exit fired), ``halt`` (a buy signal refused because the
max-daily-loss limit for the day was reached). ``mode`` is
``backtest`` / ``paper`` / ``live``. No API keys or secrets are ever
included in an alert.

Paper and live mode follow ``alerts.enabled`` in config.yaml
(default on); ``--alerts`` / ``--no-alerts`` override it for one run.
Backtests only emit alerts with ``--alerts`` (their result tables
stay clean otherwise).
"""

import json
import sys
from datetime import datetime, timezone
from urllib import request as _urlrequest

EVENTS = ("entry", "exit", "halt")


def build_alert(event, symbol, mode, side=None, price=None, qty=None,
                reason=None, pnl_usdt=None, cash_usdt=None,
                timestamp=None, extra=None):
    """Build one alert payload dict.

    ``event`` is one of ``entry`` / ``exit`` / ``halt``; ``timestamp``
    is a datetime (defaults to now, UTC), an ISO string, or None.
    ``extra`` merges additional fields into the payload (e.g. a
    partial fill's ``remaining_qty``). Values that are None are left
    out, so a halt alert carries no price/qty/pnl it does not have.
    """
    if event not in EVENTS:
        raise ValueError(f"unknown alert event {event!r} "
                         f"(expected one of {EVENTS})")
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    if isinstance(timestamp, datetime):
        timestamp = timestamp.isoformat()
    alert = {
        "type": "trade_alert",
        "event": event,
        "timestamp": timestamp,
        "mode": mode,
        "symbol": str(symbol).upper(),
    }
    if side is not None:
        alert["side"] = side
    if price is not None:
        alert["price"] = round(float(price), 2)
    if qty is not None:
        alert["qty"] = round(float(qty), 6)
    if reason is not None:
        alert["reason"] = reason
    if pnl_usdt is not None:
        alert["pnl_usdt"] = round(float(pnl_usdt), 2)
    if cash_usdt is not None:
        alert["cash_usdt"] = round(float(cash_usdt), 2)
    if extra:
        alert.update(extra)
    return alert


class AlertSink:
    """Where alerts go: stdout (one JSON line each), a log file, and
    optionally a webhook POST. Disabled sinks swallow everything."""

    def __init__(self, cfg=None, enabled=None, log_file=None,
                 webhook_url=None):
        section = (cfg or {}).get("alerts", {}) or {}
        self.enabled = (bool(section.get("enabled", True))
                        if enabled is None else bool(enabled))
        self.log_file = (section.get("log_file", "alerts.log")
                         if log_file is None else log_file)
        self.webhook_url = ((section.get("webhook_url") or "").strip()
                            if webhook_url is None
                            else (webhook_url or "").strip())

    def emit(self, alert):
        """Deliver one alert dict. Returns True when delivered,
        False when alerts are disabled. Never raises: a bad log path
        or a dead webhook is reported on stderr and skipped."""
        if not self.enabled:
            return False
        line = json.dumps(alert, separators=(",", ":"))
        print(line, flush=True)
        if self.log_file:
            try:
                with open(self.log_file, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                print(f"[alerts] could not write {self.log_file}: {exc}",
                      file=sys.stderr)
        if self.webhook_url:
            self._post(line)
        return True

    def _post(self, line):
        """Best-effort webhook POST. Any failure is reported on
        stderr; the caller (and the trade) never sees it."""
        try:
            req = _urlrequest.Request(
                self.webhook_url, data=line.encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with _urlrequest.urlopen(req, timeout=5) as resp:
                resp.read()
        except Exception as exc:  # noqa: BLE001 - alerts must not kill trades
            print(f"[alerts] webhook POST failed: {exc}", file=sys.stderr)


def resolve_alerts(cfg, cli_flag):
    """AlertSink for paper/live mode: ``cli_flag`` is True/False from
    ``--alerts`` / ``--no-alerts`` (None when neither was given), and
    overrides ``alerts.enabled`` in config.yaml for one run."""
    if cli_flag is not None:
        return AlertSink(cfg, enabled=cli_flag)
    return AlertSink(cfg)
