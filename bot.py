"""Binance trading bot — backtest / paper / live.

Usage:
    python bot.py backtest [--config config.yaml]
    python bot.py paper [--config config.yaml] [--iterations N]
                        [--poll-seconds S]
    python bot.py live [--config config.yaml]

Modes
-----
backtest : historical simulation on public klines, no keys needed.
paper    : (default) live prices, virtual balance, simulated orders.
           Nothing real is bought or sold.
live     : REAL orders with real money. Triple-gated and OFF by default:
             1. config.yaml -> live.enabled must be true
             2. .env -> LIVE_TRADING=true
             3. config.yaml -> live.confirm must read exactly
                "I UNDERSTAND THE RISK"
           With binance.testnet=true (the default) orders go to the
           Binance Spot Testnet, where funds are fake. Set testnet=false
           only when you really mean mainnet.

API keys are loaded from .env and are NEVER printed or logged.
"""

import argparse
import copy
import csv
import os
import sys
import time
from datetime import datetime, timezone

from backtest import (STRATEGIES, compare_backtests, load_config,
                      print_comparison, print_multi_symbol, print_summary,
                      resolve_symbols, run_backtest,
                      run_multi_symbol_backtest)
from market import DEFAULT_BASE_URL, get_klines, get_price, klines_to_df
from strategy import add_indicators, add_signals, trailing_stop_level

LIVE_CONFIRM_PHRASE = "I UNDERSTAND THE RISK"


# --------------------------------------------------------------------------
# Shared trading state (used by both paper and live)
# --------------------------------------------------------------------------
class TraderState:
    """Tracks cash, position and daily P&L; enforces the risk limits."""

    def __init__(self, cfg):
        self.start_balance = float(cfg["account"]["starting_balance_usdt"])
        self.cash = self.start_balance
        self.qty = 0.0
        self.entry_price = 0.0
        self.entry_time = None
        self.fee = float(cfg["risk"].get("fee_pct", 0.1)) / 100.0
        self.pos_pct = float(cfg["risk"]["position_size_pct"]) / 100.0
        self.sl_pct = float(cfg["strategy"]["stop_loss_pct"]) / 100.0
        self.tp_pct = float(cfg["strategy"]["take_profit_pct"]) / 100.0
        self.trailing_pct = float(
            cfg["strategy"].get("trailing_stop_pct", 0.0))
        self.trailing_activation_pct = float(
            cfg["strategy"].get("trailing_activation_pct", 2.0))
        self.peak_price = 0.0  # highest price since entry; trails the stop
        self.max_daily_loss = (
            float(cfg["risk"]["max_daily_loss_pct"]) / 100.0 * self.start_balance
        )
        self.daily_pnl = {}
        self.trades = 0
        self.halted_today = None
        # Set after a SELL only partly fills: the remainder is still held
        # and must be sold on the next poll, even if the exit signal has
        # flipped by then. Cleared when the position is fully closed.
        self.pending_exit = False

    def _today(self):
        return datetime.now(timezone.utc).date().isoformat()

    def daily_loss_hit(self):
        return self.daily_pnl.get(self._today(), 0.0) <= -self.max_daily_loss

    def record_exit(self, pnl):
        day = self._today()
        self.daily_pnl[day] = self.daily_pnl.get(day, 0.0) + pnl

    def trailing_stop(self):
        """Current trailing stop price, or None if not armed/disabled."""
        if self.qty <= 0:
            return None
        return trailing_stop_level(self.entry_price, self.peak_price,
                                   self.trailing_pct,
                                   self.trailing_activation_pct)

    def equity(self, price):
        return self.cash + self.qty * price


def apply_sell_fill(state, filled, price, min_notional, round_qty):
    """Apply a SELL fill to the live position; return (remaining, pnl).

    `filled` is the exchange-reported executedQty, which can be less
    than the requested quantity when an order only partly fills.
    The old code unconditionally reset the position to zero after any
    SELL, so a partial fill silently orphaned the remaining coins:
    they stayed on the exchange while the bot believed it held nothing.

    A partial fill now keeps the position open at the remaining
    quantity (same entry price and peak) and sets state.pending_exit,
    so the remainder is sold on the next poll. A dust remainder
    (rounds to zero, or worth less than the minimum notional) is
    treated as fully closed. Realised P&L is booked on the filled
    part only, in both cases.
    """
    filled = float(filled)
    proceeds = filled * price * (1 - state.fee)
    pnl = proceeds - filled * state.entry_price * (1 + state.fee)
    state.cash += proceeds
    state.record_exit(pnl)
    remaining = round_qty(state.qty - filled)
    if remaining <= 0 or remaining * price < min_notional:
        state.qty, state.entry_price, state.peak_price = 0.0, 0.0, 0.0
        state.pending_exit = False
        remaining = 0.0
    else:
        state.qty = remaining
        state.pending_exit = True
    return remaining, pnl


# --------------------------------------------------------------------------
# Paper trading (simulated, no real money)
# --------------------------------------------------------------------------
def run_paper(cfg, iterations=None, poll_seconds=None):
    symbol = cfg["symbol"]
    interval = cfg["interval"]
    base_url = cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    poll = poll_seconds if poll_seconds is not None else int(
        cfg.get("paper", {}).get("poll_seconds", 10)
    )
    log_file = cfg.get("paper", {}).get("log_file", "paper_trades.csv")
    strat = cfg["strategy"]
    state = TraderState(cfg)

    print(f"[paper] {symbol} {interval} | virtual balance "
          f"${state.start_balance:,.2f} | polling every {poll}s")
    print("[paper] No real orders are placed in this mode. "
          "Ctrl+C to stop.\n")

    log_exists = os.path.exists(log_file)
    log_fh = open(log_file, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_fh)
    if not log_exists:
        writer.writerow(["time_utc", "side", "price", "qty", "value_usdt",
                         "fee_usdt", "cash_usdt", "position_qty", "reason"])

    def log_trade(side, price, qty, reason):
        value = qty * price
        fee_paid = value * state.fee
        writer.writerow([
            datetime.now(timezone.utc).isoformat(), side, f"{price:.2f}",
            f"{qty:.6f}", f"{value:.2f}", f"{fee_paid:.2f}",
            f"{state.cash:.2f}", f"{state.qty:.6f}", reason,
        ])
        log_fh.flush()

    n = 0
    last_price = None
    try:
        while iterations is None or n < iterations:
            n += 1
            try:
                price = get_price(symbol, base_url=base_url)
                last_price = price
                raw = get_klines(symbol, interval, limit=100, base_url=base_url)
                df = klines_to_df(raw)
                df = add_indicators(df, strat["ema_fast"], strat["ema_slow"],
                                    strat["rsi_period"])
                df = add_signals(df, strat["rsi_overbought"])
                closed = df.iloc[:-1]  # last candle is still forming
                signal = str(closed["signal"].iloc[-1])
                rsi = float(closed["rsi"].iloc[-1])
            except Exception as exc:  # noqa: BLE001 - keep polling on errors
                print(f"[paper] data error: {exc} (retrying in {poll}s)")
                time.sleep(poll)
                continue

            now = datetime.now(timezone.utc).strftime("%H:%M:%S")
            action = "HOLD"
            if state.qty > 0:
                # Trail the highest price seen since entry; the stop
                # only moves up, never down. Exit checks run in the
                # same order as the backtester: fixed stop-loss, then
                # trailing stop, then take-profit, then signal.
                state.peak_price = max(state.peak_price, price)
                trail = state.trailing_stop()
                exit_reason = None
                if price <= state.entry_price * (1 - state.sl_pct):
                    exit_reason = "stop-loss"
                elif trail is not None and price <= trail:
                    exit_reason = "trailing-stop"
                elif price >= state.entry_price * (1 + state.tp_pct):
                    exit_reason = "take-profit"
                elif signal == "SELL":
                    exit_reason = "signal"
                if exit_reason is not None:
                    proceeds = state.qty * price * (1 - state.fee)
                    pnl = proceeds - state.qty * state.entry_price * (1 + state.fee)
                    state.cash += proceeds
                    log_trade("SELL", price, state.qty, exit_reason)
                    state.record_exit(pnl)
                    print(f"[{now}] SELL ({exit_reason}) {state.qty:.6f} @ ${price:,.2f} "
                          f"| P&L ${pnl:+.2f} | cash ${state.cash:,.2f}")
                    state.qty, state.entry_price, state.peak_price = 0.0, 0.0, 0.0
                    action = f"SELL {exit_reason}"
            elif signal == "BUY":
                if state.daily_loss_hit():
                    print(f"[{now}] BUY signal ignored: max daily loss reached.")
                else:
                    spend = state.cash * state.pos_pct
                    buy_qty = spend / (price * (1 + state.fee))
                    state.cash -= spend
                    state.qty = buy_qty
                    state.entry_price = price
                    state.peak_price = price
                    state.trades += 1
                    log_trade("BUY", price, buy_qty, "signal")
                    print(f"[{now}] BUY {buy_qty:.6f} @ ${price:,.2f} "
                          f"| spent ${spend:,.2f} | cash ${state.cash:,.2f}")
                    action = "BUY signal"

            if action == "HOLD":
                print(f"[{now}] {symbol} ${price:,.2f} | RSI {rsi:.1f} | "
                      f"signal {signal} | equity ${state.equity(price):,.2f} "
                      f"| cash ${state.cash:,.2f} | pos {state.qty:.6f}")
            if iterations is None or n < iterations:
                time.sleep(poll)
    except KeyboardInterrupt:
        print("\n[paper] stopped by user.")
    finally:
        log_fh.close()

    try:
        final_price = get_price(symbol, base_url=base_url)
    except Exception:  # noqa: BLE001 - fall back to the last polled price
        final_price = last_price
    if final_price is None:
        print(f"[paper] done: {state.trades} simulated trade(s) "
              f"(trades logged to {log_file})")
    else:
        print(f"[paper] done: {state.trades} simulated trade(s), "
              f"final equity ${state.equity(final_price):,.2f} "
              f"(trades logged to {log_file})")


# --------------------------------------------------------------------------
# Live trading (REAL orders — triple-gated)
# --------------------------------------------------------------------------
def live_gates_pass(cfg):
    """All three gates must pass before any real order is possible."""
    live_cfg = cfg.get("live", {})
    if not live_cfg.get("enabled", False):
        return False, "live.enabled is not true in config.yaml"
    if os.environ.get("LIVE_TRADING", "").lower() != "true":
        return False, "LIVE_TRADING=true is not set in .env"
    if live_cfg.get("confirm", "") != LIVE_CONFIRM_PHRASE:
        return False, ('live.confirm in config.yaml must read exactly '
                       f'"{LIVE_CONFIRM_PHRASE}"')
    return True, ""


def run_live(cfg):
    # Load .env FIRST: gate 2 (LIVE_TRADING=true) is documented as
    # living in .env, so it must be visible to the gate check below.
    # Keys are still only read after all three gates pass.
    from dotenv import load_dotenv

    load_dotenv()

    ok, reason = live_gates_pass(cfg)
    if not ok:
        print("[live] REFUSED — live trading is OFF.")
        print(f"[live] Reason: {reason}")
        print("[live] To enable: set all three gates (see README: "
              "config live.enabled + .env LIVE_TRADING=true + typed "
              "confirmation). Test on backtest / paper / testnet first.")
        return 2

    # Keys are read from the environment only; they are never printed.
    api_key = os.environ.get("BINANCE_API_KEY", "")
    api_secret = os.environ.get("BINANCE_API_SECRET", "")
    if not api_key or not api_secret:
        print("[live] REFUSED — BINANCE_API_KEY / BINANCE_API_SECRET "
              "missing from .env (see .env.example).")
        return 2

    from binance.client import Client

    use_testnet = bool(cfg.get("binance", {}).get("testnet", True))
    client = Client(api_key, api_secret, testnet=use_testnet)
    venue = "Binance Spot Testnet (fake funds)" if use_testnet else \
        "Binance MAINNET (REAL MONEY)"
    print(f"[live] !!! LIVE MODE — {venue} !!!")
    print("[live] Real market orders WILL be placed. Ctrl+C to stop.")

    symbol = cfg["symbol"]
    interval = cfg["interval"]
    base_url = cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    strat = cfg["strategy"]
    state = TraderState(cfg)

    # Symbol filters: step size and minimum notional, for valid orders.
    info = client.get_symbol_info(symbol)
    lot = next(f for f in info["filters"] if f["filterType"] == "LOT_SIZE")
    step = float(lot["stepSize"])
    min_notional = 10.0
    for f in info["filters"]:
        if f["filterType"] in ("MIN_NOTIONAL", "NOTIONAL"):
            min_notional = float(f.get("minNotional", f.get("notional", 10.0)))

    def round_qty(qty):
        # Round DOWN to the exchange step size. The +1e-9 rescues
        # float noise (e.g. 0.3 - 0.2 = 0.09999999999999998) so a
        # remainder that is exactly on a step boundary is not rounded
        # down a whole step by mistake.
        return float(int(qty / step + 1e-9) * step)

    def place_market(side, qty):
        qty = round_qty(qty)
        if qty <= 0:
            print(f"[live] skip {side}: quantity rounds to 0.")
            return None
        order = client.create_order(symbol=symbol, side=side,
                                    type="MARKET", quantity=qty)
        return order

    print(f"[live] {symbol} | min notional ${min_notional:.2f} | "
          f"step size {step}")
    try:
        while True:
            try:
                price = get_price(symbol, base_url=base_url)
                raw = get_klines(symbol, interval, limit=100, base_url=base_url)
                df = klines_to_df(raw)
                df = add_indicators(df, strat["ema_fast"], strat["ema_slow"],
                                    strat["rsi_period"])
                df = add_signals(df, strat["rsi_overbought"])
                signal = str(df.iloc[:-1]["signal"].iloc[-1])
            except Exception as exc:  # noqa: BLE001 - keep polling on errors
                print(f"[live] data error: {exc} (retrying)")
                time.sleep(10)
                continue

            now = datetime.now(timezone.utc).strftime("%H:%M:%S")
            if state.qty > 0:
                state.peak_price = max(state.peak_price, price)
                trail = state.trailing_stop()
                exit_now, reason = False, ""
                if price <= state.entry_price * (1 - state.sl_pct):
                    exit_now, reason = True, "stop-loss"
                elif trail is not None and price <= trail:
                    exit_now, reason = True, "trailing-stop"
                elif price >= state.entry_price * (1 + state.tp_pct):
                    exit_now, reason = True, "take-profit"
                elif signal == "SELL":
                    exit_now, reason = True, "signal"
                if state.pending_exit and not exit_now:
                    # A previous SELL only partly filled: keep selling
                    # the remainder even if the signal has flipped.
                    exit_now, reason = True, "partial-fill-retry"
                if exit_now:
                    order = place_market("SELL", state.qty)
                    if order:
                        filled = float(order.get("executedQty", state.qty))
                        remaining, pnl = apply_sell_fill(
                            state, filled, price, min_notional, round_qty)
                        if remaining > 0:
                            print(f"[{now}] PARTIAL FILL: sold {filled:.6f}, "
                                  f"{remaining:.6f} left — retrying next poll "
                                  f"({reason}) | P&L so far ${pnl:+.2f}")
                        else:
                            print(f"[{now}] SOLD {filled:.6f} @ ${price:,.2f} "
                                  f"({reason}) | P&L ${pnl:+.2f}")
            elif signal == "BUY":
                if state.daily_loss_hit():
                    print(f"[{now}] BUY ignored: max daily loss reached.")
                else:
                    # Refresh real USDT balance before sizing the order.
                    balance = client.get_asset_balance(asset="USDT")
                    free_usdt = float(balance["free"])
                    spend = min(state.cash, free_usdt) * state.pos_pct
                    if spend < min_notional:
                        print(f"[{now}] BUY skipped: ${spend:.2f} below "
                              f"min notional ${min_notional:.2f}.")
                    else:
                        qty = spend / (price * (1 + state.fee))
                        order = place_market("BUY", qty)
                        if order:
                            filled = float(order.get("executedQty", qty))
                            state.cash -= filled * price * (1 + state.fee)
                            state.qty = filled
                            state.entry_price = price
                            state.peak_price = price
                            state.trades += 1
                            print(f"[{now}] BOUGHT {filled:.6f} @ ${price:,.2f} "
                                  f"| spent ${filled * price:,.2f}")
            time.sleep(10)
    except KeyboardInterrupt:
        print("\n[live] stopped by user.")
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Binance trading bot: backtest, paper, live.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_back = sub.add_parser("backtest", help="Historical simulation (no keys).")
    p_back.add_argument("--config", default="config.yaml")
    p_back.add_argument("--symbol", default=None,
                        help="Single symbol (default: config symbol).")
    p_back.add_argument("--symbols", default=None,
                        help="Comma-separated symbols to backtest, e.g. "
                             "BTCUSDT,ETHUSDT,SOLUSDT (default: config "
                             "symbols list).")
    p_back.add_argument("--interval", default=None)
    p_back.add_argument("--limit", type=int, default=None)
    p_back.add_argument("--strategy", default="ema", choices=STRATEGIES,
                        help="Which variant to run (default: ema).")
    p_back.add_argument("--compare", action="store_true",
                        help="Run both variants on the same klines and "
                             "print a side-by-side comparison.")
    p_back.add_argument("--no-trailing-stop", action="store_true",
                        help="Disable the trailing stop for this run.")

    p_paper = sub.add_parser("paper", help="Simulated live trading (default).")
    p_paper.add_argument("--config", default="config.yaml")
    p_paper.add_argument("--iterations", type=int, default=None,
                         help="Stop after N polls (default: run forever).")
    p_paper.add_argument("--poll-seconds", type=int, default=None)

    p_live = sub.add_parser("live", help="REAL orders (triple-gated).")
    p_live.add_argument("--config", default="config.yaml")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.mode == "backtest":
        if args.no_trailing_stop:
            cfg = copy.deepcopy(cfg)
            cfg["strategy"]["trailing_stop_pct"] = 0.0
        symbols = resolve_symbols(cfg, args.symbols, args.symbol)
        if args.compare:
            for symbol in symbols:
                results = compare_backtests(cfg, symbol=symbol,
                                            interval=args.interval,
                                            limit=args.limit)
                print_comparison(results)
            return 0
        if len(symbols) > 1:
            results, aggregate = run_multi_symbol_backtest(
                cfg, symbols=symbols, interval=args.interval,
                limit=args.limit, strategy_name=args.strategy)
            print_multi_symbol(results, aggregate)
            return 0
        summary, _ = run_backtest(cfg, symbol=symbols[0],
                                  interval=args.interval, limit=args.limit,
                                  strategy_name=args.strategy)
        print_summary(summary)
        return 0
    if args.mode == "paper":
        run_paper(cfg, iterations=args.iterations,
                  poll_seconds=args.poll_seconds)
        return 0
    if args.mode == "live":
        return run_live(cfg)
    return 2


if __name__ == "__main__":
    sys.exit(main())
