"""Performance report — a summary from trade logs.

Reads a trade log and prints total return, win rate, trade count,
best / worst trade and max drawdown, plus a per-exit-reason breakdown.

Two log formats are supported (auto-detected from the header, or
forced with --format):

* ``backtest`` — the round-trip CSV written by
  ``backtest.py --save-trades``: one row per closed trade with
  ``entry_time, exit_time, exit_price, entry_price, qty, pnl_usdt,
  reason``. ``pnl_usdt`` is already net of fees.
* ``paper`` — the per-order log written by paper mode
  (``paper_trades.csv``): one row per BUY / SELL with ``symbol,
  time_utc, side, price, qty, value_usdt, fee_usdt, cash_usdt,
  position_qty, reason``. BUY and SELL rows are paired FIFO per
  symbol into round trips; a SELL with no open BUY is reported as
  unmatched and skipped, and BUYs still open at the end of the log
  are reported as open positions (not counted as trades).

Max drawdown here is computed from the *realised* P&L curve (the
running total of closed-trade P&L), not from a mark-to-market equity
curve: it only moves when a trade closes, so it can differ from the
backtest summary's drawdown, which also reflects open positions.
The USDT and percent figures are each the worst in their own unit
and can come from different troughs (a -$100 drop from a $1,000
peak is a worse percent drawdown than a -$120 drop from a $1,400
peak, even though the dollar drop is smaller).
Pass ``--summary`` with a ``--save-summary`` JSON to print both side
by side. Per-trade ``pnl_usdt`` in the CSV is rounded to cents, so
the report total can differ from the summary total by a few cents.

Run standalone:
    python report.py --trades backtest_trades_BTCUSDT_ema.csv
    python report.py --trades paper_trades.csv --starting-balance 1000
    python report.py --trades backtest_trades_BTCUSDT_ema.csv \\
        --starting-balance 1000 --summary backtest_summary_BTCUSDT_ema.json

Or as a bot subcommand:
    python bot.py report --trades backtest_trades_BTCUSDT_ema.csv
"""

import argparse
import csv
import json
import sys

BACKTEST_COLUMNS = {
    "entry_time", "exit_time", "exit_price", "entry_price", "qty",
    "pnl_usdt", "reason",
}
PAPER_COLUMNS = {
    "symbol", "time_utc", "side", "price", "qty", "value_usdt",
    "fee_usdt", "cash_usdt", "position_qty", "reason",
}


def detect_format(header):
    """'backtest' or 'paper' from a CSV header, else ValueError."""
    columns = {c.strip() for c in header if c.strip()}
    if BACKTEST_COLUMNS <= columns:
        return "backtest"
    if PAPER_COLUMNS <= columns:
        return "paper"
    raise ValueError(
        "unrecognised trade log: header has neither the backtest "
        "columns (entry_time, exit_time, ..., pnl_usdt, reason) nor "
        "the paper columns (symbol, time_utc, side, price, qty, "
        f"value_usdt, ...); got {sorted(columns)}")


def _float(row, field, path, lineno):
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"{path}:{lineno}: bad {field} value {row.get(field)!r}")


def load_backtest_trades(path):
    """Read a backtest --save-trades CSV into round-trip dicts."""
    trades = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file (no header row)")
        detect_format(reader.fieldnames)  # raises on a wrong file
        for lineno, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values() if v):
                continue  # blank line
            trades.append({
                "symbol": (row.get("symbol") or "").strip() or None,
                "entry_time": (row.get("entry_time") or "").strip(),
                "exit_time": (row.get("exit_time") or "").strip(),
                "entry_price": _float(row, "entry_price", path, lineno),
                "exit_price": _float(row, "exit_price", path, lineno),
                "qty": _float(row, "qty", path, lineno),
                "pnl_usdt": _float(row, "pnl_usdt", path, lineno),
                "reason": (row.get("reason") or "").strip(),
            })
    meta = {"format": "backtest", "symbols": sorted(
        {t["symbol"] for t in trades if t["symbol"]}),
        "open_positions": 0, "unmatched_sells": 0, "rows": len(trades)}
    return trades, meta


def load_paper_trades(path):
    """Pair paper-mode BUY/SELL rows FIFO per symbol into round trips.

    A SELL closes the earliest still-open BUY leg for its symbol.
    When a SELL is smaller than the leg it closes, the leg is split
    proportionally and the remainder stays open; a SELL larger than
    the open legs closes them all and the excess is unmatched.
    Returns (trades, meta); meta counts open positions and
    unmatched SELLs instead of silently dropping them.
    """
    trades = []
    open_legs = {}  # symbol -> list of legs, oldest first
    unmatched_sells = 0
    rows = 0
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: empty file (no header row)")
        detect_format(reader.fieldnames)  # raises on a wrong file
        for lineno, row in enumerate(reader, start=2):
            if not any((v or "").strip() for v in row.values() if v):
                continue
            rows += 1
            symbol = (row.get("symbol") or "").strip()
            side = (row.get("side") or "").strip().upper()
            time_utc = (row.get("time_utc") or "").strip()
            price = _float(row, "price", path, lineno)
            qty = _float(row, "qty", path, lineno)
            value = _float(row, "value_usdt", path, lineno)
            fee = _float(row, "fee_usdt", path, lineno)
            reason = (row.get("reason") or "").strip()
            if side == "BUY":
                # A zero-quantity BUY opens no position: paper mode
                # wrote such rows before the 2026-12-08 phantom-BUY
                # fix (a BUY signal with no cash to spend). Pairing
                # a later SELL against one divided by zero below
                # (frac = 0 / 0) and crashed the report, so skip it
                # here instead of opening an empty leg.
                if qty <= 0:
                    continue
                open_legs.setdefault(symbol, []).append({
                    "entry_time": time_utc, "entry_price": price,
                    "qty": qty, "cost": value + fee,
                })
            elif side == "SELL":
                remaining = qty
                proceeds = value - fee
                while remaining > 0 and open_legs.get(symbol):
                    leg = open_legs[symbol][0]
                    close_qty = min(remaining, leg["qty"])
                    frac = close_qty / leg["qty"]
                    trades.append({
                        "symbol": symbol or None,
                        "entry_time": leg["entry_time"],
                        "exit_time": time_utc,
                        "entry_price": leg["entry_price"],
                        "exit_price": price,
                        "qty": round(close_qty, 6),
                        "pnl_usdt": round(
                            proceeds * (close_qty / qty)
                            - leg["cost"] * frac, 2),
                        "reason": reason,
                    })
                    remaining -= close_qty
                    leg["qty"] -= close_qty
                    leg["cost"] *= (1.0 - frac)
                    if leg["qty"] <= 0:
                        open_legs[symbol].pop(0)
                if remaining > 0:
                    # No open BUY covered this part of the SELL
                    # (log started mid-position, or a partial-fill
                    # retry). Count it; do not invent a trade.
                    unmatched_sells += 1
            else:
                raise ValueError(
                    f"{path}:{lineno}: unknown side {side!r} "
                    "(expected BUY or SELL)")
    open_positions = sum(len(legs) for legs in open_legs.values())
    meta = {"format": "paper", "symbols": sorted(
        {t["symbol"] for t in trades if t["symbol"]}
        | {s for s, legs in open_legs.items() if legs and s}),
        "open_positions": open_positions,
        "unmatched_sells": unmatched_sells, "rows": rows}
    return trades, meta


def load_trades(path, format=None):
    """Read either trade-log format; sniff the header when the
    format is not given. Returns (trades, meta)."""
    if format is None:
        with open(path, "r", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh), None)
        if header is None:
            raise ValueError(f"{path}: empty file (no header row)")
        format = detect_format(header)
    if format == "backtest":
        return load_backtest_trades(path)
    if format == "paper":
        return load_paper_trades(path)
    raise ValueError(f"unknown format {format!r} "
                     "(expected 'backtest' or 'paper')")


def build_report(trades, starting_balance=None):
    """Summarise closed round-trip trades.

    ``starting_balance`` (USDT) turns the total P&L into a return
    and the drawdown into a percent; without it the report still
    gives P&L in USDT and the drawdown in USDT. Max drawdown is
    realised-only: it is measured on the running total of closed
    P&L, so open positions do not move it (see the module
    docstring).
    """
    ordered = sorted(trades, key=lambda t: t["exit_time"])
    wins = [t for t in ordered if t["pnl_usdt"] > 0]
    losses = [t for t in ordered if t["pnl_usdt"] <= 0]
    total_pnl = round(sum(t["pnl_usdt"] for t in ordered), 2)
    n = len(ordered)

    # Realised drawdown: walk the cumulative P&L in exit order.
    # The USDT and percent maxima are tracked independently: the
    # percent figure used to be read off the worst dollar trough,
    # which understates the worst percent drawdown whenever the
    # biggest dollar drop happens off a higher peak (fixed
    # 2026-12-11: -$100 from a $1,000 peak is -10%, worse than
    # -$120 from a $1,400 peak at -8.57%).
    equity = float(starting_balance) if starting_balance else 0.0
    peak = equity
    max_dd_usdt = 0.0
    max_dd_pct = None
    for t in ordered:
        equity += t["pnl_usdt"]
        peak = max(peak, equity)
        dd = equity - peak
        if dd < max_dd_usdt:
            max_dd_usdt = round(dd, 2)
        if starting_balance and peak:
            dd_pct = dd / peak * 100.0
            if max_dd_pct is None or dd_pct < max_dd_pct:
                max_dd_pct = round(dd_pct, 2)
    if starting_balance and max_dd_pct is None:
        max_dd_pct = 0.0

    gross_win = round(sum(t["pnl_usdt"] for t in wins), 2)
    gross_loss = round(sum(t["pnl_usdt"] for t in losses), 2)
    by_reason = {}
    for t in ordered:
        by_reason[t["reason"]] = by_reason.get(t["reason"], 0) + 1
    best = max(ordered, key=lambda t: t["pnl_usdt"]) if ordered else None
    worst = min(ordered, key=lambda t: t["pnl_usdt"]) if ordered else None
    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / n, 2) if n else 0.0,
        "total_pnl_usdt": total_pnl,
        "total_return_pct": (
            round(total_pnl / float(starting_balance) * 100.0, 2)
            if starting_balance else None),
        "starting_balance_usdt": (
            float(starting_balance) if starting_balance else None),
        "best_trade": best,
        "worst_trade": worst,
        "avg_win_usdt": round(gross_win / len(wins), 2) if wins else None,
        "avg_loss_usdt": round(gross_loss / len(losses), 2)
        if losses else None,
        "profit_factor": (
            round(gross_win / abs(gross_loss), 2)
            if gross_loss < 0 else None),
        "max_drawdown_usdt": max_dd_usdt,
        "max_drawdown_pct": max_dd_pct,
        "by_reason": dict(sorted(by_reason.items())),
        "period_start": ordered[0]["entry_time"] if ordered else None,
        "period_end": ordered[-1]["exit_time"] if ordered else None,
    }


def _trade_line(label, trade):
    if trade is None:
        return f"{label:<20}—"
    symbol = f" {trade['symbol']}" if trade.get("symbol") else ""
    return (f"{label:<20}${trade['pnl_usdt']:+,.2f}{symbol} "
            f"({trade['entry_time'][:16].replace('T', ' ')} -> "
            f"{trade['exit_time'][:16].replace('T', ' ')}"
            f"{', ' + trade['reason'] if trade['reason'] else ''})")


def _fmt_num(value, spec):
    """Format a number with ``spec`` (e.g. "+.2f"), or "?" when the
    value is missing or not a number.

    The cross-check below reads its figures from a --save-summary
    JSON the user supplies; a hand-written or older summary may
    lack a key, and formatting the "?" fallback with a numeric spec
    used to crash the whole report with ValueError instead of
    printing the report it already had.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "?"
    return format(value, spec)


def print_report(report, meta=None, summary=None):
    """Print a performance report in the backtest-table style."""
    fmt = (meta or {}).get("format", "?")
    print(f"\n===== Performance report [{fmt}] =====")
    symbols = (meta or {}).get("symbols") or []
    if symbols:
        print(f"Symbols:           {', '.join(symbols)}")
    if report["period_start"]:
        print(f"Period:            {report['period_start'][:16].replace('T', ' ')}"
              f" -> {report['period_end'][:16].replace('T', ' ')}")
    if report["starting_balance_usdt"] is not None:
        print(f"Starting balance:  "
              f"${report['starting_balance_usdt']:,.2f}")
    print(f"Trades:            {report['trades']} "
          f"({report['wins']} wins / {report['losses']} losses)")
    print(f"Win rate:          {report['win_rate_pct']:.1f}%")
    print(f"Total P&L:         ${report['total_pnl_usdt']:+,.2f}")
    if report["total_return_pct"] is not None:
        print(f"Total return:      {report['total_return_pct']:+.2f}%")
    print(_trade_line("Best trade:", report["best_trade"]))
    print(_trade_line("Worst trade:", report["worst_trade"]))
    avg_win = report["avg_win_usdt"]
    avg_loss = report["avg_loss_usdt"]
    print(f"Avg win / loss:    "
          f"{('$' + format(avg_win, ',.2f')) if avg_win is not None else '—'}"
          f" / "
          f"{('$' + format(avg_loss, ',.2f')) if avg_loss is not None else '—'}")
    print(f"Profit factor:     "
          f"{report['profit_factor']:.2f}" if report["profit_factor"] is not None
          else "Profit factor:     — (no losing trades)")
    print(f"Max drawdown:      ${report['max_drawdown_usdt']:+,.2f}"
          + (f" ({report['max_drawdown_pct']:.2f}%)"
             if report["max_drawdown_pct"] is not None else "")
          + " (realised P&L only — open positions excluded)")
    if report["by_reason"]:
        print("Exits by reason:   "
              + ", ".join(f"{reason} {count}"
                          for reason, count in report["by_reason"].items()))
    if meta:
        if meta.get("open_positions"):
            print(f"Open positions:    {meta['open_positions']} BUY leg(s) "
                  f"still open at the end of the log (not counted above)")
        if meta.get("unmatched_sells"):
            print(f"Unmatched SELLs:   {meta['unmatched_sells']} SELL row(s) "
                  f"with no open BUY leg (skipped, not counted above)")
    if summary is not None:
        # Cross-check against the backtest summary the log came
        # from. Totals agree to within cents (per-trade pnl in the
        # CSV is rounded); the drawdowns differ by construction —
        # the summary is mark-to-market, this report is realised-only.
        print("--- cross-check vs backtest summary ---")
        print(f"Summary total return: "
              f"{_fmt_num(summary.get('total_return_pct'), '+.2f')}% | "
              f"report: {report['total_return_pct']:+.2f}%"
              if report["total_return_pct"] is not None
              else f"Summary total return: "
                   f"{_fmt_num(summary.get('total_return_pct'), '+.2f')}%")
        print(f"Summary win rate:     "
              f"{_fmt_num(summary.get('win_rate_pct'), '.1f')}% | "
              f"report: {report['win_rate_pct']:.1f}%")
        print(f"Summary max drawdown: "
              f"{_fmt_num(summary.get('max_drawdown_pct'), '.2f')}% "
              f"(mark-to-market) | report: "
              f"{report['max_drawdown_pct']:.2f}% (realised)"
              if report["max_drawdown_pct"] is not None
              else f"Summary max drawdown: "
                   f"{_fmt_num(summary.get('max_drawdown_pct'), '.2f')}% "
                   f"(mark-to-market)")
    print("=" * 40 + "\n")


def load_summary(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def run(trades_path, format=None, starting_balance=None, summary_path=None):
    """Load a trade log, build the report and print it. Returns 0,
    or 2 when the log cannot be read."""
    try:
        trades, meta = load_trades(trades_path, format=format)
    except (OSError, ValueError) as exc:
        print(f"[report] cannot read {trades_path}: {exc}", file=sys.stderr)
        return 2
    if not trades:
        print(f"[report] {trades_path}: no closed trades in the log.")
        if meta.get("open_positions"):
            print(f"[report] {meta['open_positions']} BUY leg(s) still open.")
        return 0
    if starting_balance is None and summary_path:
        try:
            starting_balance = load_summary(summary_path).get(
                "starting_balance_usdt")
        except (OSError, ValueError) as exc:
            print(f"[report] cannot read summary {summary_path}: {exc}",
                  file=sys.stderr)
            return 2
    report = build_report(trades, starting_balance=starting_balance)
    summary = None
    if summary_path:
        try:
            summary = load_summary(summary_path)
        except (OSError, ValueError) as exc:
            print(f"[report] cannot read summary {summary_path}: {exc}",
                  file=sys.stderr)
            return 2
    print_report(report, meta=meta, summary=summary)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Performance report from a backtest or paper "
                    "trade log.")
    parser.add_argument("--trades", required=True,
                        help="Trade log CSV: a backtest --save-trades "
                             "file or a paper_trades.csv log.")
    parser.add_argument("--format", default=None,
                        choices=["backtest", "paper"],
                        help="Log format (default: auto-detect from the "
                             "header).")
    parser.add_argument("--starting-balance", type=float, default=None,
                        help="Starting balance in USDT, for total return "
                             "and drawdown percent (default: taken from "
                             "--summary when given, else P&L in USDT only).")
    parser.add_argument("--summary", default=None,
                        help="Optional --save-summary JSON to cross-check "
                             "against (also supplies the starting balance).")
    args = parser.parse_args(argv)
    return run(args.trades, format=args.format,
               starting_balance=args.starting_balance,
               summary_path=args.summary)


if __name__ == "__main__":
    sys.exit(main())
