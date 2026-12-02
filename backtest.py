"""Backtester for the EMA-crossover + RSI strategy.

Fetches historical klines from Binance's PUBLIC market-data endpoint
(no API keys needed) and simulates the strategy candle by candle,
including taker fees, stop-loss / take-profit exits and a max-daily-loss
halt.

Run standalone:
    python backtest.py [--config config.yaml] [--symbol BTCUSDT]
                       [--interval 1h] [--limit 1000]

Or import run_backtest() from bot.py.
"""

import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from market import DEFAULT_BASE_URL, get_klines, klines_to_df
from strategy import add_indicators, add_signals


def run_backtest(cfg, symbol=None, interval=None, limit=None, base_url=None):
    """Run the backtest. Returns (summary dict, trades DataFrame)."""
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
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 * start_balance

    raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
    df = klines_to_df(raw)
    df = add_indicators(df, strat["ema_fast"], strat["ema_slow"], strat["rsi_period"])
    df = add_signals(df, strat["rsi_overbought"])
    # Warm-up: indicators need history before signals are meaningful.
    warmup = max(strat["ema_slow"], strat["rsi_period"]) + 2
    df = df.iloc[warmup:]

    cash = start_balance
    qty = 0.0
    entry_price = 0.0
    entry_time = None
    trades = []
    equity_curve = []
    daily_pnl = {}  # date -> realised pnl that day

    def day_key(ts):
        return ts.date().isoformat()

    for ts, row in df.iterrows():
        price = float(row["close"])
        # Mark-to-market equity for the drawdown calculation.
        equity_curve.append(cash + qty * price)

        if qty > 0:
            # Stop-loss / take-profit checked against the candle range.
            exit_price, reason = None, None
            if float(row["low"]) <= entry_price * (1 - sl_pct):
                exit_price, reason = entry_price * (1 - sl_pct), "stop-loss"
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
                qty, entry_price, entry_time = 0.0, 0.0, None
        elif row["signal"] == "BUY":
            # Max-daily-loss halt: no new entries for the rest of the day.
            if daily_pnl.get(day_key(ts), 0.0) <= -max_daily_loss:
                continue
            spend = cash * pos_pct
            if spend <= 0:
                continue
            buy_qty = spend / (price * (1 + fee))
            cash -= spend
            qty = buy_qty
            entry_price = price
            entry_time = ts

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
        "symbol": symbol,
        "interval": interval,
        "candles": int(len(df)),
        "period_start": df.index[0].isoformat(),
        "period_end": df.index[-1].isoformat(),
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
    print(f"\n===== Backtest: {summary['symbol']} {summary['interval']} =====")
    print(f"Period:            {summary['period_start']} -> {summary['period_end']}")
    print(f"Candles:           {summary['candles']}")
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


def load_config(path="config.yaml"):
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main():
    parser = argparse.ArgumentParser(description="Backtest the EMA+RSI strategy.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--interval", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--save-trades", default=None,
                        help="Optional CSV path to save the trade list.")
    parser.add_argument("--save-summary", default=None,
                        help="Optional JSON path to save the summary.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary, trades = run_backtest(cfg, symbol=args.symbol,
                                   interval=args.interval, limit=args.limit)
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
