"""Backtester for the EMA-crossover + RSI and RSI + MACD strategies.

Fetches historical klines from Binance's PUBLIC market-data endpoint
(no API keys needed) and simulates the strategy candle by candle,
including taker fees, stop-loss / take-profit / trailing-stop exits
and a max-daily-loss halt.

Run standalone:
    python backtest.py [--config config.yaml] [--symbol BTCUSDT]
                       [--interval 1h] [--limit 1000]
                       [--strategy ema|rsi_macd] [--compare]
                       [--no-trailing-stop]

Or import run_backtest() / compare_backtests() from bot.py.

--strategy picks one variant (default: ema, the original behaviour).
--compare runs BOTH variants on the same fetched klines and prints a
side-by-side table, so the comparison is apples-to-apples: same data,
same fees, same stop-loss / take-profit / trailing stop, same position
sizing — only the entry/exit signal logic differs.
--no-trailing-stop disables the trailing stop for that run (same as
setting strategy.trailing_stop_pct: 0 in config.yaml), so the default
strategy can be compared with and without it on identical data.
"""

import argparse
import copy
import json
from datetime import datetime, timezone

import pandas as pd

from market import DEFAULT_BASE_URL, get_klines, klines_to_df
from strategy import (add_indicators, add_rsi_macd_indicators,
                      add_rsi_macd_signals, add_signals,
                      trailing_stop_level)

STRATEGIES = ("ema", "rsi_macd")


def _apply_strategy(df, cfg, strategy_name):
    """Add indicator + signal columns for one variant. Returns
    (df_with_signals, warmup_candles)."""
    strat = cfg["strategy"]
    if strategy_name == "rsi_macd":
        rm = strat.get("rsi_macd", {})
        df = add_rsi_macd_indicators(
            df,
            rm.get("macd_fast", 12), rm.get("macd_slow", 26),
            rm.get("macd_signal", 9), rm.get("rsi_period", 14),
        )
        df = add_rsi_macd_signals(
            df, rm.get("rsi_oversold", 30), rm.get("rsi_overbought", 70))
        # MACD signal line is an EMA of the MACD line, so it needs the
        # slow EMA's history plus its own span before it is meaningful.
        warmup = max(rm.get("macd_slow", 26) + rm.get("macd_signal", 9),
                     rm.get("rsi_period", 14)) + 2
    elif strategy_name == "ema":
        df = add_indicators(df, strat["ema_fast"], strat["ema_slow"],
                            strat["rsi_period"])
        df = add_signals(df, strat["rsi_overbought"])
        warmup = max(strat["ema_slow"], strat["rsi_period"]) + 2
    else:
        raise ValueError(f"unknown strategy {strategy_name!r} "
                         f"(expected one of {STRATEGIES})")
    return df, warmup


def run_backtest(cfg, symbol=None, interval=None, limit=None, base_url=None,
                 strategy_name="ema", df=None):
    """Run the backtest. Returns (summary dict, trades DataFrame).

    Pass ``df`` (a klines DataFrame from klines_to_df) to reuse already
    fetched candles — used by compare_backtests so both variants run
    on identical data. Otherwise klines are fetched from Binance.
    """
    symbol = symbol or cfg["symbol"]
    interval = interval or cfg["interval"]
    limit = limit or cfg.get("limit", 1000)
    base_url = base_url or cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)

    strat = cfg["strategy"]
    risk = cfg["risk"]
    start_balance = float(cfg["account"]["starting_balance_usdt"])
    fee = float(risk.get("fee_pct", 0.1)) / 100.0
    pos_pct = float(risk["position_size_pct"]) / 100.0
    sl_pct = float(strat["stop_loss_pct"]) / 100.0
    tp_pct = float(strat["take_profit_pct"]) / 100.0
    # Trailing stop (0 = disabled; absent keys keep the old behaviour).
    trailing_pct = float(strat.get("trailing_stop_pct", 0.0))
    activation_pct = float(strat.get("trailing_activation_pct", 2.0))
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 * start_balance

    if df is None:
        raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
        df = klines_to_df(raw)
    df, warmup = _apply_strategy(df, cfg, strategy_name)
    # Warm-up: indicators need history before signals are meaningful.
    df = df.iloc[warmup:]

    cash = start_balance
    qty = 0.0
    entry_price = 0.0
    peak_price = 0.0  # highest high since entry; the trailing stop trails it
    entry_time = None
    trades = []
    equity_curve = []
    daily_pnl = {}  # date -> realised pnl that day

    def day_key(ts):
        return ts.date().isoformat()

    for ts, row in df.iterrows():
        price = float(row["close"])

        if qty > 0:
            # The trailing stop trails the best price reached since
            # entry (this candle's high counts: the price rose to it
            # before falling to the low within the same candle).
            peak_price = max(peak_price, float(row["high"]))
            trail = trailing_stop_level(entry_price, peak_price,
                                        trailing_pct, activation_pct)
            # Stop-loss / trailing-stop / take-profit checked against
            # the candle range; a signal exit uses the close. The
            # fixed stop is checked first: it is the lowest of the
            # three levels, so it is the conservative exit when a
            # candle's range covers more than one of them.
            exit_price, reason = None, None
            if float(row["low"]) <= entry_price * (1 - sl_pct):
                exit_price, reason = entry_price * (1 - sl_pct), "stop-loss"
            elif trail is not None and float(row["low"]) <= trail:
                exit_price, reason = trail, "trailing-stop"
            elif float(row["high"]) >= entry_price * (1 + tp_pct):
                exit_price, reason = entry_price * (1 + tp_pct), "take-profit"
            elif row["signal"] == "SELL":
                exit_price, reason = price, "signal"
            if exit_price is not None:
                proceeds = qty * exit_price * (1 - fee)
                pnl = proceeds - (qty * entry_price * (1 + fee))
                cash += proceeds
                trades.append({
                    "entry_time": entry_time.isoformat(),
                    "exit_time": ts.isoformat(), "exit_price": round(exit_price, 2),
                    "entry_price": round(entry_price, 2), "qty": round(qty, 6),
                    "pnl_usdt": round(pnl, 2), "reason": reason,
                })
                daily_pnl[day_key(ts)] = daily_pnl.get(day_key(ts), 0.0) + pnl
                qty, entry_price, peak_price, entry_time = 0.0, 0.0, 0.0, None
        elif row["signal"] == "BUY":
            # Max-daily-loss halt: no new entries for the rest of the
            # day. A skipped entry still records this candle's equity
            # below — the old code used `continue` here, which dropped
            # the equity point and shifted every later point one
            # candle early relative to its timestamp.
            halted = daily_pnl.get(day_key(ts), 0.0) <= -max_daily_loss
            spend = cash * pos_pct
            if not halted and spend > 0:
                buy_qty = spend / (price * (1 + fee))
                cash -= spend
                qty = buy_qty
                entry_price = price
                peak_price = price
                entry_time = ts

        # Mark-to-market equity AFTER this candle's trades, so the
        # drawdown reflects post-trade equity (incl. fees paid).
        equity_curve.append(cash + qty * price)

    # Close any open position at the last close (for reporting only).
    if qty > 0:
        last_price = float(df["close"].iloc[-1])
        proceeds = qty * last_price * (1 - fee)
        pnl = proceeds - (qty * entry_price * (1 + fee))
        cash += proceeds
        trades.append({
            "entry_time": entry_time.isoformat(),
            "exit_time": df.index[-1].isoformat(), "exit_price": round(last_price, 2),
            "entry_price": round(entry_price, 2), "qty": round(qty, 6),
            "pnl_usdt": round(pnl, 2), "reason": "close-at-end",
        })
        qty = 0.0
    # Final equity point: cash after the close-at-end exit.
    equity_curve.append(cash)

    closed = trades
    wins = [t for t in closed if t["pnl_usdt"] > 0]
    losses = [t for t in closed if t["pnl_usdt"] <= 0]
    equity = pd.Series(equity_curve)
    peak = equity.cummax()
    max_dd = float(((equity - peak) / peak.replace(0, float("nan"))).min() * 100.0)
    first_close = float(df["close"].iloc[0])
    last_close = float(df["close"].iloc[-1])
    buy_hold = (last_close / first_close - 1.0) * 100.0

    summary = {
        "strategy": strategy_name,
        "symbol": symbol,
        "interval": interval,
        "candles": int(len(df)),
        "period_start": df.index[0].isoformat(),
        "period_end": df.index[-1].isoformat(),
        "trailing_stop_pct": trailing_pct,
        "trailing_activation_pct": activation_pct,
        "starting_balance_usdt": start_balance,
        "final_balance_usdt": round(cash, 2),
        "total_return_pct": round((cash / start_balance - 1.0) * 100.0, 2),
        "buy_and_hold_pct": round(buy_hold, 2),
        "trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / len(closed), 2) if closed else 0.0,
        "max_drawdown_pct": round(max_dd, 2) if pd.notna(max_dd) else 0.0,
        "total_pnl_usdt": round(cash - start_balance, 2),
    }
    return summary, pd.DataFrame(trades)


def print_summary(summary):
    print(f"\n===== Backtest [{summary['strategy']}]: "
          f"{summary['symbol']} {summary['interval']} =====")
    print(f"Period:            {summary['period_start']} -> {summary['period_end']}")
    print(f"Candles:           {summary['candles']}")
    trail = summary.get("trailing_stop_pct", 0.0)
    act = summary.get("trailing_activation_pct", 0.0)
    print(f"Trailing stop:     "
          f"{'off' if trail <= 0 else f'{trail:.1f}% after +{act:.1f}%'}")
    print(f"Starting balance:  ${summary['starting_balance_usdt']:,.2f}")
    print(f"Final balance:     ${summary['final_balance_usdt']:,.2f}")
    print(f"Total return:      {summary['total_return_pct']:+.2f}%")
    print(f"Buy & hold:        {summary['buy_and_hold_pct']:+.2f}%")
    print(f"Trades:            {summary['trades']} "
          f"({summary['wins']} wins / {summary['losses']} losses)")
    print(f"Win rate:          {summary['win_rate_pct']:.1f}%")
    print(f"Max drawdown:      {summary['max_drawdown_pct']:.2f}%")
    print(f"Total P&L:         ${summary['total_pnl_usdt']:+,.2f}")
    print("====================================================\n")


def compare_backtests(cfg, symbol=None, interval=None, limit=None,
                      base_url=None):
    """Run every strategy in STRATEGIES on the SAME fetched klines.

    Returns a list of (summary, trades) in STRATEGIES order. Fetching
    once guarantees the comparison is apples-to-apples.
    """
    symbol = symbol or cfg["symbol"]
    interval = interval or cfg["interval"]
    limit = limit or cfg.get("limit", 1000)
    base_url = base_url or cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
    df = klines_to_df(raw)
    results = []
    for name in STRATEGIES:
        # Fresh copy per variant: _apply_strategy adds different columns.
        summary, trades = run_backtest(cfg, symbol=symbol, interval=interval,
                                       limit=limit, base_url=base_url,
                                       strategy_name=name, df=df.copy())
        results.append((summary, trades))
    return results


def print_comparison(results):
    """Print a side-by-side table of backtest summaries."""
    summaries = [s for s, _ in results]
    first = summaries[0]
    print(f"\n===== Strategy comparison: {first['symbol']} "
          f"{first['interval']} =====")
    print("Same fetched klines for both; each variant drops its own "
          "warm-up candles, so periods differ by a few candles.")
    trail = first.get("trailing_stop_pct", 0.0)
    act = first.get("trailing_activation_pct", 0.0)
    print("Trailing stop: "
          + ("off" if trail <= 0 else f"{trail:.1f}% after +{act:.1f}%"))
    print(f"Starting balance: ${first['starting_balance_usdt']:,.2f}")
    rows = [
        ("Candles", lambda s: str(s["candles"])),
        ("Period start",
         lambda s: s["period_start"][:16].replace("T", " ")),
        ("Final balance ($)", lambda s: f"{s['final_balance_usdt']:,.2f}"),
        ("Total return (%)", lambda s: f"{s['total_return_pct']:+.2f}"),
        ("Buy & hold (%)", lambda s: f"{s['buy_and_hold_pct']:+.2f}"),
        ("Trades", lambda s: str(s["trades"])),
        ("Wins / losses", lambda s: f"{s['wins']} / {s['losses']}"),
        ("Win rate (%)", lambda s: f"{s['win_rate_pct']:.1f}"),
        ("Max drawdown (%)", lambda s: f"{s['max_drawdown_pct']:.2f}"),
        ("Total P&L ($)", lambda s: f"{s['total_pnl_usdt']:+,.2f}"),
    ]
    header = f"{'Metric':<20}" + "".join(f"{s['strategy']:>17}" for s in summaries)
    print(header)
    print("-" * len(header))
    for label, fmt in rows:
        print(f"{label:<20}" + "".join(f"{fmt(s):>17}" for s in summaries))
    best = max(summaries, key=lambda s: s["total_return_pct"])
    print(f"\nBest return: {best['strategy']} "
          f"({best['total_return_pct']:+.2f}%)")
    print("=" * len(header) + "\n")


def load_config(path="config.yaml"):
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _suffixed(path, strategy_name):
    """Insert _<strategy> before the file extension, e.g. out.csv -> out_ema.csv."""
    base, _, ext = path.rpartition(".")
    return f"{base}_{strategy_name}.{ext}" if base else f"{path}_{strategy_name}"


def main():
    parser = argparse.ArgumentParser(
        description="Backtest the EMA+RSI and RSI+MACD strategies.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--interval", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strategy", default="ema", choices=STRATEGIES,
                        help="Which variant to run (default: ema).")
    parser.add_argument("--compare", action="store_true",
                        help="Run both variants on the same klines and "
                             "print a side-by-side comparison.")
    parser.add_argument("--no-trailing-stop", action="store_true",
                        help="Disable the trailing stop for this run "
                             "(compare with/without on the same data).")
    parser.add_argument("--save-trades", default=None,
                        help="Optional CSV path to save the trade list.")
    parser.add_argument("--save-summary", default=None,
                        help="Optional JSON path to save the summary.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.no_trailing_stop:
        cfg = copy.deepcopy(cfg)
        cfg["strategy"]["trailing_stop_pct"] = 0.0
    if args.compare:
        results = compare_backtests(cfg, symbol=args.symbol,
                                    interval=args.interval, limit=args.limit)
        print_comparison(results)
        for summary, trades in results:
            if args.save_trades is not None and not trades.empty:
                path = _suffixed(args.save_trades, summary["strategy"])
                trades.to_csv(path, index=False)
                print(f"Trades ({summary['strategy']}) saved to {path}")
            if args.save_summary is not None:
                path = _suffixed(args.save_summary, summary["strategy"])
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(summary, fh, indent=2)
                print(f"Summary ({summary['strategy']}) saved to {path}")
        return

    summary, trades = run_backtest(cfg, symbol=args.symbol,
                                   interval=args.interval, limit=args.limit,
                                   strategy_name=args.strategy)
    print_summary(summary)
    if args.save_trades is not None and not trades.empty:
        trades.to_csv(args.save_trades, index=False)
        print(f"Trades saved to {args.save_trades}")
    if args.save_summary is not None:
        with open(args.save_summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"Summary saved to {args.save_summary}")


if __name__ == "__main__":
    main()
