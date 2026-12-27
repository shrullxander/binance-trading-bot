"""Binance trading bot — backtest / paper / live.

Usage:
    python bot.py backtest [--config config.yaml]
    python bot.py paper [--config config.yaml] [--iterations N]
                        [--poll-seconds S]
    python bot.py live [--config config.yaml]
    python bot.py tune [--strategy ema|rsi_macd|both] [--symbol BTCUSDT]
    python bot.py walkforward [--strategy ema|rsi_macd] [--folds 3]
    python bot.py report --trades backtest_trades.csv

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

from alerts import AlertSink, build_alert, resolve_alerts
from backtest import (STRATEGIES, add_bollinger_arguments,
                      add_dca_arguments, add_dynamic_sizing_arguments,
                      add_ichimoku_arguments,
                      add_portfolio_breaker_arguments, add_vwap_arguments,
                      apply_bollinger_overrides, apply_dca_overrides,
                      apply_ichimoku_overrides,
                      apply_dynamic_sizing_overrides,
                      apply_portfolio_breaker_overrides,
                      apply_vwap_overrides, compare_backtests,
                      load_config, print_comparison, print_multi_symbol,
                      print_summary, resolve_symbols, run_backtest,
                      run_multi_symbol_backtest)
from market import DEFAULT_BASE_URL, get_klines, get_price, klines_to_df
from report import run as report_run
from strategy import (add_atr, add_indicators, add_signals, add_vwap,
                      atr_exit_levels, portfolio_breaker_from_config,
                      risk_based_position_fraction, trailing_stop_level,
                      validate_fee_pct, validate_fixed_exit_pcts,
                      vwap_entry_allowed,
                      vwap_params)
from tune import add_tune_arguments
from tune import run_from_args as tune_run
from walkforward import add_walkforward_arguments
from walkforward import run_from_args as walkforward_run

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
        # Refuse an unusable fee at startup (fixed 2026-12-27): a
        # negative fee_pct bought more than the spend paid for
        # and sold above market value (fabricated profit), and
        # 100%+ made exit proceeds zero/negative. See
        # strategy.validate_fee_pct; every backtest engine
        # validates the same way.
        self.fee = validate_fee_pct(
            cfg["risk"].get("fee_pct", 0.1)) / 100.0
        # Clamp to [0, 100%]: position_size_pct above 100 used to
        # spend more than the available balance (paper cash went
        # negative; a live order would exceed the free USDT) —
        # silent leverage on a long-only spot bot, while dynamic
        # sizing was already capped at 100% (fixed 2026-12-13;
        # the backtester clamps the same way).
        self.pos_pct = min(
            max(float(cfg["risk"]["position_size_pct"]) / 100.0, 0.0), 1.0)
        # Refuse inverted fixed exits at startup (fixed
        # 2026-12-23): a negative stop-loss put the stop above
        # the entry (exit in profit labelled "stop-loss"), a
        # negative/zero take-profit put the target at/below it
        # (exit at a loss labelled "take-profit"), and a
        # stop-loss >= 100% put the stop at/below zero where it
        # could never trigger. See
        # strategy.validate_fixed_exit_pcts; the backtester
        # validates the same way for signal strategies.
        _sl, _tp = validate_fixed_exit_pcts(
            cfg["strategy"]["stop_loss_pct"],
            cfg["strategy"]["take_profit_pct"])
        self.sl_pct = _sl / 100.0
        self.tp_pct = _tp / 100.0
        self.trailing_pct = float(
            cfg["strategy"].get("trailing_stop_pct", 0.0))
        self.trailing_activation_pct = float(
            cfg["strategy"].get("trailing_activation_pct", 2.0))
        # ATR exits (see strategy.atr_exit_levels): when enabled,
        # the fixed stop_loss_pct / take_profit_pct above are
        # replaced by levels from the ATR frozen at entry.
        atr_cfg = cfg["strategy"].get("atr", {}) or {}
        self.atr_enabled = bool(atr_cfg.get("enabled", False))
        self.atr_period = int(atr_cfg.get("period", 14))
        self.atr_sl_mult = float(atr_cfg.get("stop_mult", 2.0))
        self.atr_tp_mult = float(atr_cfg.get("take_profit_mult", 3.0))
        self.atr_at_entry = None  # ATR frozen at entry; None = fixed exits
        # Dynamic sizing (see strategy.risk_based_position_fraction):
        # when enabled, position_size_pct is replaced by target risk
        # % of equity / ATR stop distance, clamped to a min/max
        # fraction. The stop distance reuses the ATR stop multiple
        # above, whether or not the ATR exits themselves are on.
        sizing_cfg = cfg["risk"].get("dynamic_sizing", {}) or {}
        self.sizing_enabled = bool(sizing_cfg.get("enabled", False))
        self.sizing_risk_pct = float(sizing_cfg.get("risk_pct", 0.2))
        self.sizing_min_pct = float(
            sizing_cfg.get("min_position_pct", 2.0))
        self.sizing_max_pct = float(
            sizing_cfg.get("max_position_pct", 25.0))
        # VWAP entry filter (see strategy.vwap_entry_allowed):
        # when enabled, a BUY signal only opens a position when
        # the live price clears the VWAP of the last closed
        # candle on the configured side. Exits are untouched.
        (self.vwap_enabled, self.vwap_mode, self.vwap_period,
         self.vwap_side, self.vwap_band_pct) = vwap_params(cfg)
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
        # A threshold of 0 (or negative / NaN) disables the halt —
        # the 0-means-off convention of the trailing stop / DCA
        # take-profit / portfolio breaker. The bare comparison
        # used to halt from the first poll at threshold 0
        # (0 <= -0), blocking every entry while reporting a
        # normal run (fixed 2026-12-19; the backtester guards
        # the same way in backtest._daily_loss_halted).
        return (self.max_daily_loss > 0
                and self.daily_pnl.get(self._today(), 0.0)
                <= -self.max_daily_loss)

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

    def stop_level(self):
        """Current stop-loss price, or None when flat.

        ATR-based (entry - stop_mult * ATR frozen at entry) when
        ATR exits are enabled and the entry ATR is usable, else
        the fixed stop_loss_pct below the entry.
        """
        if self.qty <= 0:
            return None
        if self.atr_enabled:
            sl, _ = atr_exit_levels(self.entry_price, self.atr_at_entry,
                                    self.atr_sl_mult, self.atr_tp_mult)
            if sl is not None:
                return sl
        return self.entry_price * (1 - self.sl_pct)

    def tp_level(self):
        """Current take-profit price, or None when flat.

        ATR-based (entry + take_profit_mult * ATR frozen at entry)
        when ATR exits are enabled and the entry ATR is usable,
        else the fixed take_profit_pct above the entry.
        """
        if self.qty <= 0:
            return None
        if self.atr_enabled:
            _, tp = atr_exit_levels(self.entry_price, self.atr_at_entry,
                                    self.atr_sl_mult, self.atr_tp_mult)
            if tp is not None:
                return tp
        return self.entry_price * (1 + self.tp_pct)

    def equity(self, price):
        return self.cash + self.qty * price

    def position_spend(self, base, price, atr=None):
        """USDT to spend on a new position from ``base`` available.

        Fixed ``position_size_pct`` of base by default. With dynamic
        sizing enabled, the risk-based fraction from the current
        ATR instead — falling back to the fixed percent when the
        ATR is missing/unusable, so a data gap never sizes a trade
        on a meaningless volatility reading.
        """
        if self.sizing_enabled:
            fraction = risk_based_position_fraction(
                price, atr, self.sizing_risk_pct, self.atr_sl_mult,
                self.sizing_min_pct, self.sizing_max_pct)
            if fraction is not None:
                return base * fraction
        return base * self.pos_pct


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
        state.atr_at_entry = None
        state.pending_exit = False
        remaining = 0.0
    else:
        state.qty = remaining
        state.pending_exit = True
    return remaining, pnl


# --------------------------------------------------------------------------
# Paper trading (simulated, no real money)
# --------------------------------------------------------------------------
def paper_step(state, symbol, price, signal, log_trade, now, alert=None,
               atr=None, breaker_halted=False, force_exit_reason=None,
               vwap=None):
    """One poll for one symbol: exits first, then entries.

    The same state machine the single-symbol paper loop always ran —
    fixed stop-loss, then trailing stop, then take-profit, then signal
    exit; BUY on a buy signal unless the max-daily-loss halt is hit.
    When ATR exits are enabled in the config, the stop-loss /
    take-profit levels come from ``state.stop_level()`` /
    ``state.tp_level()`` (ATR frozen at entry) instead of the fixed
    percents; ``atr`` is the current candle's ATR, frozen into the
    state on a BUY for the ATR exits and used at entry for dynamic
    sizing when either feature is enabled.
    Returns the action string ("HOLD", "BUY signal", "SELL <reason>").
    ``log_trade`` takes (side, symbol, price, qty, reason).
    ``alert`` takes one alert dict (see alerts.build_alert) and is
    called on every entry, exit and halted buy; None disables it.
    ``vwap`` is the last closed candle's VWAP; with the VWAP
    entry filter enabled (``strategy.vwap``) a BUY whose live
    price does not clear it on the configured side is refused
    (halt alert, reason "vwap-filter"). ``breaker_halted``
    (portfolio max-drawdown breaker latched)
    refuses every BUY; ``force_exit_reason`` closes an open
    position at ``price`` immediately, whatever the signal — the
    breaker uses it to flatten every symbol when it trips.
    """
    action = "HOLD"
    if state.qty > 0:
        # Trail the highest price seen since entry; the stop only
        # moves up, never down. Exit checks run in the same order as
        # the backtester: fixed stop-loss, then trailing stop, then
        # take-profit, then signal.
        state.peak_price = max(state.peak_price, price)
        trail = state.trailing_stop()
        sl_price = state.stop_level()
        tp_price = state.tp_level()
        exit_reason = None
        if force_exit_reason is not None:
            exit_reason = force_exit_reason
        elif price <= sl_price:
            exit_reason = "stop-loss"
        elif trail is not None and price <= trail:
            exit_reason = "trailing-stop"
        elif price >= tp_price:
            exit_reason = "take-profit"
        elif signal == "SELL":
            exit_reason = "signal"
        if exit_reason is not None:
            sold_qty = state.qty
            proceeds = sold_qty * price * (1 - state.fee)
            pnl = proceeds - sold_qty * state.entry_price * (1 + state.fee)
            state.cash += proceeds
            state.record_exit(pnl)
            # Reset the position BEFORE logging: log_trade reads
            # state.qty/state.cash at call time, so logging first
            # wrote the pre-sale quantity into the CSV's position_qty
            # column on every SELL row even though the position was
            # already closed (fixed 2026-12-07).
            state.qty, state.entry_price, state.peak_price = 0.0, 0.0, 0.0
            state.atr_at_entry = None
            log_trade("SELL", symbol, price, sold_qty, exit_reason)
            if alert is not None:
                alert(build_alert("exit", symbol, mode="paper", side="SELL",
                                  price=price, qty=sold_qty,
                                  reason=exit_reason, pnl_usdt=pnl,
                                  cash_usdt=state.cash))
            print(f"[{now}] {symbol} SELL ({exit_reason}) {sold_qty:.6f} "
                  f"@ ${price:,.2f} | P&L ${pnl:+.2f} | "
                  f"cash ${state.cash:,.2f}")
            action = f"SELL {exit_reason}"
    elif signal == "BUY":
        if breaker_halted:
            print(f"[{now}] {symbol} BUY signal ignored: portfolio "
                  f"max-drawdown breaker halted.")
            if alert is not None:
                alert(build_alert("halt", symbol, mode="paper", side="BUY",
                                  price=price,
                                  reason="portfolio-drawdown",
                                  cash_usdt=state.cash))
        elif state.vwap_enabled and not vwap_entry_allowed(
                price, vwap, side=state.vwap_side,
                band_pct=state.vwap_band_pct):
            print(f"[{now}] {symbol} BUY signal ignored: VWAP filter "
                  f"(price ${price:,.2f} not "
                  f"{state.vwap_side} VWAP "
                  f"{'$' + format(vwap, ',.2f') if vwap is not None and vwap == vwap else 'n/a'}).")
            if alert is not None:
                alert(build_alert("halt", symbol, mode="paper", side="BUY",
                                  price=price, reason="vwap-filter",
                                  cash_usdt=state.cash))
        elif state.daily_loss_hit():
            print(f"[{now}] {symbol} BUY signal ignored: max daily loss "
                  f"reached.")
            if alert is not None:
                alert(build_alert("halt", symbol, mode="paper", side="BUY",
                                  price=price, reason="max-daily-loss",
                                  cash_usdt=state.cash))
        else:
            spend = state.position_spend(state.cash, price, atr)
            # No cash, no trade: with an exhausted balance (e.g. a
            # 100% position size spent everything on the last buy)
            # the buy below used to open a zero-quantity "position",
            # count a trade and write a BUY row with qty 0.000000 to
            # the paper log. The backtester already guards this with
            # `spend > 0`; paper mode now does the same (fixed
            # 2026-12-08).
            if spend <= 0:
                print(f"[{now}] {symbol} BUY signal ignored: no cash "
                      f"to spend.")
            else:
                buy_qty = spend / (price * (1 + state.fee))
                state.cash -= spend
                state.qty = buy_qty
                state.entry_price = price
                state.peak_price = price
                # Freeze this poll's ATR for the ATR exits (ignored
                # when ATR exits are disabled; a missing/NaN ATR
                # leaves the fixed exits in place for this trade).
                state.atr_at_entry = atr
                state.trades += 1
                log_trade("BUY", symbol, price, buy_qty, "signal")
                if alert is not None:
                    alert(build_alert("entry", symbol, mode="paper", side="BUY",
                                      price=price, qty=buy_qty, reason="signal",
                                      cash_usdt=state.cash))
                print(f"[{now}] {symbol} BUY {buy_qty:.6f} @ ${price:,.2f} "
                      f"| spent ${spend:.2f} | cash ${state.cash:,.2f}")
                action = "BUY signal"
    return action


def run_paper(cfg, iterations=None, poll_seconds=None, symbols_arg=None,
              symbol_arg=None, alerts_flag=None):
    """Paper-trade every resolved symbol at once (default: the `symbols`
    list in config.yaml — BTCUSDT, ETHUSDT, SOLUSDT).

    Each symbol gets its own TraderState with the full starting
    balance, the same convention as the multi-symbol backtest
    aggregate — so a paper run is directly comparable with
    ``bot.py backtest`` on the same symbols. Live mode still trades
    only config ``symbol``; it is untouched by this.
    """
    symbols = resolve_symbols(cfg, symbols_arg, symbol_arg)
    interval = cfg["interval"]
    base_url = cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    poll = poll_seconds if poll_seconds is not None else int(
        cfg.get("paper", {}).get("poll_seconds", 10)
    )
    log_file = cfg.get("paper", {}).get("log_file", "paper_trades.csv")
    strat = cfg["strategy"]
    states = {sym: TraderState(cfg) for sym in symbols}
    sink = resolve_alerts(cfg, alerts_flag)
    # Portfolio breaker over the COMBINED equity of every paper
    # symbol (each starts with the full balance, as in the
    # multi-symbol backtest). Disabled unless
    # risk.portfolio_breaker.enabled — then a drawdown from peak
    # combined equity closes every position and halts every
    # symbol for the rest of the run.
    breaker = portfolio_breaker_from_config(
        cfg, sum(s.start_balance for s in states.values()))
    if breaker.enabled:
        print(f"[paper] Portfolio breaker on: halt all symbols at "
              f"{breaker.threshold_pct:g}% drawdown from peak "
              f"combined equity.")

    print(f"[paper] {', '.join(symbols)} {interval} | virtual balance "
          f"${sum(s.start_balance for s in states.values()):,.2f} "
          f"(${states[symbols[0]].start_balance:,.2f} per symbol) | "
          f"polling every {poll}s")
    print("[paper] No real orders are placed in this mode. "
          "Ctrl+C to stop.")
    if sink.enabled:
        print(f"[paper] Trade alerts on: JSON lines to stdout + "
              f"{sink.log_file}"
              + (f" + webhook {sink.webhook_url}" if sink.webhook_url
                 else "") + ".")

    log_exists = os.path.exists(log_file)
    log_fh = open(log_file, "a", newline="", encoding="utf-8")
    writer = csv.writer(log_fh)
    if not log_exists:
        writer.writerow(["symbol", "time_utc", "side", "price", "qty",
                         "value_usdt", "fee_usdt", "cash_usdt",
                         "position_qty", "reason"])

    def log_trade(side, symbol, price, qty, reason):
        state = states[symbol]
        value = qty * price
        fee_paid = value * state.fee
        writer.writerow([
            symbol, datetime.now(timezone.utc).isoformat(), side,
            f"{price:.2f}", f"{qty:.6f}", f"{value:.2f}",
            f"{fee_paid:.2f}", f"{state.cash:.2f}",
            f"{state.qty:.6f}", reason,
        ])
        log_fh.flush()

    n = 0
    last_prices = {}
    try:
        while iterations is None or n < iterations:
            n += 1
            now = datetime.now(timezone.utc).strftime("%H:%M:%S")
            for symbol in symbols:
                state = states[symbol]
                try:
                    price = get_price(symbol, base_url=base_url)
                    last_prices[symbol] = price
                    # Fetch enough candles for a long rolling
                    # VWAP window too (the +1 is the forming
                    # candle dropped below).
                    raw = get_klines(
                        symbol, interval,
                        limit=max(100, state.vwap_period + 1),
                        base_url=base_url)
                    df = klines_to_df(raw)
                    df = add_indicators(df, strat["ema_fast"],
                                        strat["ema_slow"], strat["rsi_period"])
                    df = add_signals(df, strat["rsi_overbought"])
                    atr_period = int(
                        (strat.get("atr", {}) or {}).get("period", 14))
                    df = add_atr(df, atr_period)
                    df = add_vwap(df, period=state.vwap_period,
                                  mode=state.vwap_mode)
                    closed = df.iloc[:-1]  # last candle is still forming
                    signal = str(closed["signal"].iloc[-1])
                    rsi = float(closed["rsi"].iloc[-1])
                    atr_value = float(closed["atr"].iloc[-1])
                    vwap_value = float(closed["vwap"].iloc[-1])
                except Exception as exc:  # noqa: BLE001 - keep polling
                    print(f"[paper] {symbol} data error: {exc} "
                          f"(retrying in {poll}s)")
                    continue

                action = paper_step(
                    state, symbol, price, signal, log_trade, now,
                    alert=sink.emit if sink.enabled else None,
                    atr=atr_value, breaker_halted=breaker.halted,
                    vwap=vwap_value)
                if action == "HOLD":
                    print(f"[{now}] {symbol} ${price:,.2f} | RSI {rsi:.1f} | "
                          f"signal {signal} | equity "
                          f"${state.equity(price):,.2f} "
                          f"| cash ${state.cash:,.2f} | pos {state.qty:.6f}")
            # Mark combined equity once per poll round (prices are
            # fetched symbol by symbol, so this is the round's
            # closing snapshot). Tripping flattens every symbol at
            # its last price; the latch then blocks every BUY.
            if breaker.enabled and len(last_prices) == len(symbols):
                combined = sum(states[sym].equity(last_prices[sym])
                               for sym in symbols)
                if breaker.update(combined):
                    print(f"[paper] PORTFOLIO BREAKER TRIPPED: "
                          f"drawdown {breaker.current_drawdown_pct:.2f}% "
                          f"from peak ${breaker.peak_equity:,.2f} — "
                          f"closing all positions, halting all symbols.")
                    if sink.enabled:
                        sink.emit(build_alert(
                            "halt", "ALL", mode="paper", side="BUY",
                            reason="portfolio-drawdown",
                            cash_usdt=sum(s.cash
                                          for s in states.values()),
                            extra={"drawdown_pct": round(
                                       breaker.current_drawdown_pct, 4),
                                   "peak_equity_usdt": round(
                                       breaker.peak_equity, 2),
                                   "symbols": list(symbols)}))
                    for sym in symbols:
                        if states[sym].qty > 0:
                            paper_step(
                                states[sym], sym, last_prices[sym],
                                "HOLD", log_trade, now,
                                alert=sink.emit if sink.enabled else None,
                                force_exit_reason="portfolio-breaker")
            if iterations is None or n < iterations:
                time.sleep(poll)
    except KeyboardInterrupt:
        print("\n[paper] stopped by user.")
    finally:
        log_fh.close()

    total_trades = sum(s.trades for s in states.values())
    print(f"[paper] done: {total_trades} simulated trade(s) "
          f"(trades logged to {log_file})")
    for symbol in symbols:
        state = states[symbol]
        try:
            final_price = get_price(symbol, base_url=base_url)
        except Exception:  # noqa: BLE001 - fall back to last polled price
            final_price = last_prices.get(symbol)
        if final_price is None:
            print(f"[paper] {symbol}: no final price available.")
        else:
            print(f"[paper] {symbol}: final equity "
                  f"${state.equity(final_price):,.2f} "
                  f"({state.trades} trade(s))")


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


def run_live(cfg, alerts_flag=None):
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
    # Portfolio breaker (single live symbol, so its tracked equity
    # is the portfolio): tripping sells the position and halts new
    # entries for the rest of the run. Still behind the triple
    # gate above — the breaker can only ever reduce trading.
    breaker = portfolio_breaker_from_config(cfg, state.start_balance)
    if breaker.enabled:
        print(f"[live] Portfolio breaker on: halt at "
              f"{breaker.threshold_pct:g}% drawdown from peak equity.")
    sink = resolve_alerts(cfg, alerts_flag)
    if sink.enabled:
        print(f"[live] Trade alerts on: JSON lines to stdout + "
              f"{sink.log_file}"
              + (f" + webhook {sink.webhook_url}" if sink.webhook_url
                 else "") + ".")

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
                raw = get_klines(symbol, interval,
                                 limit=max(100, state.vwap_period + 1),
                                 base_url=base_url)
                df = klines_to_df(raw)
                df = add_indicators(df, strat["ema_fast"], strat["ema_slow"],
                                    strat["rsi_period"])
                df = add_signals(df, strat["rsi_overbought"])
                atr_period = int(
                    (strat.get("atr", {}) or {}).get("period", 14))
                df = add_atr(df, atr_period)
                df = add_vwap(df, period=state.vwap_period,
                              mode=state.vwap_mode)
                closed = df.iloc[:-1]  # last candle is still forming
                signal = str(closed["signal"].iloc[-1])
                atr_value = float(closed["atr"].iloc[-1])
                vwap_value = float(closed["vwap"].iloc[-1])
            except Exception as exc:  # noqa: BLE001 - keep polling on errors
                print(f"[live] data error: {exc} (retrying)")
                time.sleep(10)
                continue

            now = datetime.now(timezone.utc).strftime("%H:%M:%S")
            if breaker.update(state.equity(price)):
                print(f"[{now}] PORTFOLIO BREAKER TRIPPED: drawdown "
                      f"{breaker.current_drawdown_pct:.2f}% from peak "
                      f"${breaker.peak_equity:,.2f} — closing the "
                      f"position, halting new entries.")
                if sink.enabled:
                    sink.emit(build_alert(
                        "halt", symbol, mode="live", side="BUY",
                        price=price, reason="portfolio-drawdown",
                        cash_usdt=state.cash,
                        extra={"drawdown_pct": round(
                                   breaker.current_drawdown_pct, 4),
                               "peak_equity_usdt": round(
                                   breaker.peak_equity, 2)}))
            if state.qty > 0:
                state.peak_price = max(state.peak_price, price)
                trail = state.trailing_stop()
                sl_price = state.stop_level()
                tp_price = state.tp_level()
                exit_now, reason = False, ""
                if breaker.halted:
                    exit_now, reason = True, "portfolio-breaker"
                elif price <= sl_price:
                    exit_now, reason = True, "stop-loss"
                elif trail is not None and price <= trail:
                    exit_now, reason = True, "trailing-stop"
                elif price >= tp_price:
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
                        if sink.enabled:
                            sink.emit(build_alert(
                                "exit", symbol, mode="live", side="SELL",
                                price=price, qty=filled, reason=reason,
                                pnl_usdt=pnl, cash_usdt=state.cash,
                                extra={"remaining_qty": round(remaining, 6)}
                                if remaining > 0 else None))
                        if remaining > 0:
                            print(f"[{now}] PARTIAL FILL: sold {filled:.6f}, "
                                  f"{remaining:.6f} left — retrying next poll "
                                  f"({reason}) | P&L so far ${pnl:+.2f}")
                        else:
                            print(f"[{now}] SOLD {filled:.6f} @ ${price:,.2f} "
                                  f"({reason}) | P&L ${pnl:+.2f}")
            elif signal == "BUY":
                if breaker.halted:
                    print(f"[{now}] BUY ignored: portfolio max-drawdown "
                          f"breaker halted.")
                    if sink.enabled:
                        sink.emit(build_alert(
                            "halt", symbol, mode="live", side="BUY",
                            price=price, reason="portfolio-drawdown",
                            cash_usdt=state.cash))
                elif state.vwap_enabled and not vwap_entry_allowed(
                        price, vwap_value, side=state.vwap_side,
                        band_pct=state.vwap_band_pct):
                    print(f"[{now}] BUY ignored: VWAP filter "
                          f"(price ${price:,.2f} not "
                          f"{state.vwap_side} VWAP).")
                    if sink.enabled:
                        sink.emit(build_alert(
                            "halt", symbol, mode="live", side="BUY",
                            price=price, reason="vwap-filter",
                            cash_usdt=state.cash))
                elif state.daily_loss_hit():
                    print(f"[{now}] BUY ignored: max daily loss reached.")
                    if sink.enabled:
                        sink.emit(build_alert(
                            "halt", symbol, mode="live", side="BUY",
                            price=price, reason="max-daily-loss",
                            cash_usdt=state.cash))
                else:
                    # Refresh real USDT balance before sizing the order.
                    balance = client.get_asset_balance(asset="USDT")
                    free_usdt = float(balance["free"])
                    spend = state.position_spend(
                        min(state.cash, free_usdt), price, atr_value)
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
                            state.atr_at_entry = atr_value
                            state.trades += 1
                            if sink.enabled:
                                sink.emit(build_alert(
                                    "entry", symbol, mode="live", side="BUY",
                                    price=price, qty=filled, reason="signal",
                                    cash_usdt=state.cash))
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
                        help="Run all variants on the same klines and "
                             "print a side-by-side comparison.")
    p_back.add_argument("--no-trailing-stop", action="store_true",
                        help="Disable the trailing stop for this run.")
    p_back.add_argument("--atr", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable (--atr) or disable (--no-atr) the "
                             "ATR-based stop-loss / take-profit for this "
                             "run (overrides strategy.atr.enabled).")
    p_back.add_argument("--atr-stop-mult", type=float, default=None,
                        help="ATR stop multiple for this run, e.g. 2.0 "
                             "(implies --atr unless --no-atr is given).")
    p_back.add_argument("--atr-take-profit-mult", type=float, default=None,
                        help="ATR take-profit multiple for this run, "
                             "e.g. 3.0 (implies --atr unless --no-atr is "
                             "given).")
    add_dynamic_sizing_arguments(p_back)
    add_vwap_arguments(p_back)
    add_portfolio_breaker_arguments(p_back)
    add_dca_arguments(p_back)
    add_bollinger_arguments(p_back)
    add_ichimoku_arguments(p_back)
    p_back.add_argument("--alerts", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Emit trade alerts (JSON lines to stdout + "
                             "alerts.log) for this backtest; --no-alerts "
                             "silences them (default: off for backtests).")

    p_paper = sub.add_parser("paper", help="Simulated live trading (default).")
    p_paper.add_argument("--config", default="config.yaml")
    p_paper.add_argument("--alerts", action=argparse.BooleanOptionalAction,
                         default=None,
                         help="Emit trade alerts for this run "
                              "(default: alerts.enabled in config.yaml).")
    p_paper.add_argument("--iterations", type=int, default=None,
                         help="Stop after N polls (default: run forever).")
    p_paper.add_argument("--poll-seconds", type=int, default=None)
    p_paper.add_argument("--symbol", default=None,
                         help="Single symbol (default: config symbol).")
    p_paper.add_argument("--symbols", default=None,
                         help="Comma-separated symbols to paper trade, e.g. "
                              "BTCUSDT,ETHUSDT,SOLUSDT (default: config "
                              "symbols list).")

    p_live = sub.add_parser("live", help="REAL orders (triple-gated).")
    p_live.add_argument("--config", default="config.yaml")
    p_live.add_argument("--alerts", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Emit trade alerts for this run "
                             "(default: alerts.enabled in config.yaml).")

    p_report = sub.add_parser(
        "report", help="Performance report from a trade log (no keys).")
    p_report.add_argument("--trades", required=True,
                          help="Trade log CSV: a backtest --save-trades "
                               "file or a paper_trades.csv log.")
    p_report.add_argument("--format", default=None,
                          choices=["backtest", "paper"],
                          help="Log format (default: auto-detect from the "
                               "header).")
    p_report.add_argument("--starting-balance", type=float, default=None,
                          help="Starting balance in USDT, for total return "
                               "and drawdown percent (default: taken from "
                               "--summary when given).")
    p_report.add_argument("--summary", default=None,
                          help="Optional --save-summary JSON to cross-check "
                               "against.")
    p_report.add_argument("--config", default="config.yaml",
                          help="Config file (only read for its starting "
                               "balance when neither --starting-balance nor "
                               "--summary is given).")

    p_tune = sub.add_parser(
        "tune",
        help="Grid-sweep strategy parameters over real klines and "
             "rank the combinations by backtest return (no keys).")
    add_tune_arguments(p_tune)

    p_wf = sub.add_parser(
        "walkforward",
        help="Walk-forward validation: tune on each train window, "
             "test unchanged on the window that follows (no keys).")
    add_walkforward_arguments(p_wf)

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.mode == "report":
        balance = args.starting_balance
        if balance is None and args.summary is None:
            balance = float(
                cfg.get("account", {}).get("starting_balance_usdt", 1000.0))
        return report_run(args.trades, format=args.format,
                          starting_balance=balance,
                          summary_path=args.summary)

    if args.mode == "tune":
        return tune_run(args, cfg)

    if args.mode == "walkforward":
        return walkforward_run(args, cfg)

    if args.mode == "backtest":
        if args.no_trailing_stop:
            cfg = copy.deepcopy(cfg)
            cfg["strategy"]["trailing_stop_pct"] = 0.0
        if (args.atr is not None or args.atr_stop_mult is not None
                or args.atr_take_profit_mult is not None):
            # Deep-copy once if the trailing-stop override above did
            # not already do it, so the loaded config is never mutated.
            if not args.no_trailing_stop:
                cfg = copy.deepcopy(cfg)
            atr_cfg = cfg["strategy"].setdefault("atr", {})
            if args.atr is not None:
                atr_cfg["enabled"] = bool(args.atr)
            elif (args.atr_stop_mult is not None
                  or args.atr_take_profit_mult is not None):
                atr_cfg["enabled"] = True
            if args.atr_stop_mult is not None:
                atr_cfg["stop_mult"] = args.atr_stop_mult
            if args.atr_take_profit_mult is not None:
                atr_cfg["take_profit_mult"] = args.atr_take_profit_mult
        cfg = apply_dynamic_sizing_overrides(
            cfg, enabled=args.dynamic_sizing,
            risk_pct=args.sizing_risk_pct,
            min_position_pct=args.sizing_min_pct,
            max_position_pct=args.sizing_max_pct)
        cfg = apply_vwap_overrides(
            cfg, enabled=args.vwap, mode=args.vwap_mode,
            period=args.vwap_period, side=args.vwap_side,
            band_pct=args.vwap_band_pct)
        cfg = apply_portfolio_breaker_overrides(
            cfg, enabled=args.portfolio_breaker,
            max_drawdown_pct=args.portfolio_max_drawdown_pct)
        cfg = apply_dca_overrides(
            cfg, interval_candles=args.dca_interval_candles,
            amount_pct=args.dca_amount_pct,
            take_profit_pct=args.dca_take_profit_pct)
        cfg = apply_bollinger_overrides(
            cfg, period=args.bollinger_period,
            num_std=args.bollinger_num_std)
        cfg = apply_ichimoku_overrides(
            cfg, tenkan_period=args.ichimoku_tenkan_period,
            kijun_period=args.ichimoku_kijun_period,
            senkou_b_period=args.ichimoku_senkou_b_period,
            displacement=args.ichimoku_displacement)
        symbols = resolve_symbols(cfg, args.symbols, args.symbol)
        # Backtests only emit alerts with --alerts (their tables stay
        # clean otherwise); the config switch does not turn them on
        # here. Paper/live follow the config switch instead.
        alert_cb = None
        if args.alerts:
            alert_cb = AlertSink(cfg, enabled=True).emit
        if args.compare:
            for symbol in symbols:
                results = compare_backtests(cfg, symbol=symbol,
                                            interval=args.interval,
                                            limit=args.limit,
                                            alert=alert_cb)
                print_comparison(results)
            return 0
        if len(symbols) > 1:
            results, aggregate = run_multi_symbol_backtest(
                cfg, symbols=symbols, interval=args.interval,
                limit=args.limit, strategy_name=args.strategy,
                alert=alert_cb)
            print_multi_symbol(results, aggregate)
            return 0
        summary, _ = run_backtest(cfg, symbol=symbols[0],
                                  interval=args.interval, limit=args.limit,
                                  strategy_name=args.strategy, alert=alert_cb)
        print_summary(summary)
        return 0
    if args.mode == "paper":
        run_paper(cfg, iterations=args.iterations,
                  poll_seconds=args.poll_seconds,
                  symbols_arg=args.symbols, symbol_arg=args.symbol,
                  alerts_flag=args.alerts)
        return 0
    if args.mode == "live":
        return run_live(cfg, alerts_flag=args.alerts)
    return 2


if __name__ == "__main__":
    sys.exit(main())
