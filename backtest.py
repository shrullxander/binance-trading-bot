"""Backtester for the EMA-crossover + RSI, RSI + MACD, Bollinger
Bands mean-reversion, Ichimoku Cloud, grid and DCA strategies.

Fetches historical klines from Binance's PUBLIC market-data endpoint
(no API keys needed) and simulates the strategy candle by candle,
including taker fees, stop-loss / take-profit / trailing-stop exits
and a max-daily-loss halt. The grid and DCA strategies run their
own engines (run_grid_backtest / run_dca_backtest): the grid holds
one lot per grid level and DCA holds one blended stack built by
scheduled buys, instead of a single signal position, so neither
goes through the signal-based loop below.

Run standalone:
    python backtest.py [--config config.yaml] [--symbol BTCUSDT]
                       [--symbols BTCUSDT,ETHUSDT,SOLUSDT]
                       [--interval 1h] [--limit 1000]
                       [--strategy ema|rsi_macd|bollinger|ichimoku|grid|dca] [--compare]
                       [--no-trailing-stop] [--atr] [--dynamic-sizing]
                       [--vwap] [--portfolio-breaker] [--alerts]

Or import run_backtest() / compare_backtests() /
run_multi_symbol_backtest() from bot.py.

--symbols runs one backtest per symbol (each with the full starting
balance) and prints a per-symbol table plus a combined total; it
defaults to config.yaml's `symbols` list when given there. A single
--symbol still runs the classic one-symbol backtest.

--strategy picks one variant (default: ema, the original behaviour).
--compare runs ALL variants on the same fetched klines and prints a
side-by-side table, so the comparison is apples-to-apples: same data,
same fees, same position sizing — only the entry/exit logic differs.
(The grid has no stop-loss / take-profit / trailing stop of its own;
its exits are its sell levels and the close-at-end. DCA likewise has
no stop-loss / trailing stop; its exits are the take-profit over the
blended average cost and the close-at-end. --dca-interval-candles /
--dca-amount-pct / --dca-take-profit-pct override strategy.dca for
one run, mirroring the --atr flags. Bollinger is a signal variant
like EMA / RSI + MACD — same exits, sizing, ATR / dynamic-sizing /
VWAP options — buying the close's re-cross above the lower band
and selling at the middle band; --bollinger-period /
--bollinger-num-std override strategy.bollinger for one run.
Ichimoku is likewise a signal variant: Tenkan/Kijun cross or a
cloud breakout, only above the cloud (Senkou spans displaced
forward, so no look-ahead) with Chikou confirmation, selling on
a bearish cross or a close below the cloud bottom;
--ichimoku-tenkan-period / --ichimoku-kijun-period /
--ichimoku-senkou-b-period / --ichimoku-displacement override
strategy.ichimoku for one run.)
--no-trailing-stop disables the trailing stop for that run (same as
setting strategy.trailing_stop_pct: 0 in config.yaml), so the default
strategy can be compared with and without it on identical data.
--atr enables the ATR-based stop-loss / take-profit for that run
(same as strategy.atr.enabled: true; --atr-stop-mult /
--atr-take-profit-mult override the multiples) — the fixed percent
exits are replaced by levels from the ATR frozen at entry.
--dynamic-sizing enables risk-based position sizing for that run
(same as risk.dynamic_sizing.enabled: true; --sizing-risk-pct /
--sizing-min-pct / --sizing-max-pct override the parameters) —
the fixed position_size_pct is replaced by target risk % of equity
divided by the ATR stop distance, clamped to a min/max fraction.
--vwap enables the VWAP entry filter for that run (same as
strategy.vwap.enabled: true; --vwap-mode rolling|session,
--vwap-period, --vwap-side above|below and --vwap-band-pct
override the parameters): a BUY signal from a signal variant
variants only becomes an entry when the close clears the
volume-weighted average price on the configured side (default:
at or above the rolling 24-candle VWAP). Exits, the grid and
DCA are untouched; the summary records how many BUY signals the
filter blocked.
--portfolio-breaker enables the portfolio-level max-drawdown
circuit breaker for that run (same as risk.portfolio_breaker.enabled:
true; --portfolio-max-drawdown-pct overrides the threshold): the
combined equity of all symbols is tracked against its running peak
and, once the drawdown from the peak reaches the threshold, every
open position is closed and no new entry opens on any symbol for
the rest of the run. With several symbols and the breaker on, the
backtest steps all symbols together candle by candle (instead of
one independent run per symbol) so the combined equity — and the
halt — are real; with it off, multi-symbol runs stay independent
exactly as before.
"""

import argparse
import copy
import json
from datetime import datetime, timezone

import pandas as pd

from alerts import AlertSink, build_alert
from market import (DEFAULT_BASE_URL, drop_forming_candle, get_klines,
                    klines_to_df)
from strategy import (add_atr, add_bollinger_indicators,
                      add_bollinger_signals, add_ichimoku_indicators,
                      add_ichimoku_signals, add_indicators,
                      add_rsi_macd_indicators, add_rsi_macd_signals,
                      add_signals, add_vwap, atr_exit_levels,
                      bollinger_params, dca_params,
                      dca_take_profit_level, grid_levels,
                      ichimoku_params,
                      portfolio_breaker_from_config,
                      risk_based_position_fraction, trailing_stop_level,
                      validate_fee_pct, validate_fixed_exit_pcts,
                      vwap_entry_allowed, vwap_params)

def _daily_loss_halted(daily_pnl, day, max_daily_loss):
    """True when the day's realised P&L hit the max-daily-loss halt.

    A threshold of 0 (or negative / NaN, via a mistyped
    ``max_daily_loss_pct``) disables the halt — the same
    0-means-off convention as the trailing stop, the DCA
    take-profit and the portfolio breaker. Before this guard
    (fixed 2026-12-19) the bare ``daily_pnl <= -max_daily_loss``
    comparison was true from the very first candle when the
    threshold was 0 (``0 <= -0``), so a config that meant "no
    daily halt" silently blocked every entry for the whole run
    while reporting a normal strategy result.
    """
    return (max_daily_loss > 0
            and daily_pnl.get(day, 0.0) <= -max_daily_loss)


STRATEGIES = ("ema", "rsi_macd", "bollinger", "ichimoku",
              "grid", "dca")
# Strategies driven by BUY/SELL signals through the shared engine
# (fixed/ATR exits, trailing stop, dynamic sizing, VWAP filter).
_SIGNAL_STRATEGIES = ("ema", "rsi_macd", "bollinger", "ichimoku")
# Strategies with their own engine (no signals, no ATR exits, no
# dynamic sizing, no trailing stop): the grid and DCA.
_ENGINE_STRATEGIES = ("grid", "dca")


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
    elif strategy_name == "bollinger":
        period, num_std = bollinger_params(cfg)
        df = add_bollinger_indicators(df, period, num_std)
        df = add_bollinger_signals(df)
        # First full band is candle period - 1 and a re-cross needs
        # the previous candle's band too; +2 matches the other
        # signal variants' conservative warm-up.
        warmup = period + 2
    elif strategy_name == "ichimoku":
        tenkan, kijun, senkou_b, displacement = ichimoku_params(cfg)
        df = add_ichimoku_indicators(df, tenkan, kijun, senkou_b,
                                     displacement)
        df = add_ichimoku_signals(df, displacement)
        # First full cloud is candle senkou_b - 1 + displacement
        # (Span B's midpoint, displaced forward) and a breakout
        # needs the previous candle's cloud too; +2 matches the
        # other signal variants' conservative warm-up.
        warmup = senkou_b + displacement + 2
    elif strategy_name == "ema":
        df = add_indicators(df, strat["ema_fast"], strat["ema_slow"],
                            strat["rsi_period"])
        df = add_signals(df, strat["rsi_overbought"])
        warmup = max(strat["ema_slow"], strat["rsi_period"]) + 2
    elif strategy_name in _ENGINE_STRATEGIES:
        # No indicators and no signals: the grid is anchored at the
        # first candle's close and DCA buys on a candle schedule
        # (see run_grid_backtest / run_dca_backtest), so nothing is
        # dropped. _apply_strategy only validates the name here;
        # run_backtest dispatches to the strategy's engine below.
        warmup = 0
    else:
        raise ValueError(f"unknown strategy {strategy_name!r} "
                         f"(expected one of {STRATEGIES})")
    if strategy_name in _SIGNAL_STRATEGIES:
        # ATR exits and dynamic sizing both need the ATR column
        # (and its warm-up) on the signal strategies; the grid and
        # DCA have neither (fixed capital per level / per buy).
        atr_cfg = strat.get("atr", {}) or {}
        sizing_cfg = (cfg.get("risk", {}) or {}).get(
            "dynamic_sizing", {}) or {}
        if atr_cfg.get("enabled", False) or sizing_cfg.get(
                "enabled", False):
            df = add_atr(df, int(atr_cfg.get("period", 14)))
            warmup = max(warmup, int(atr_cfg.get("period", 14)) + 2)
        # VWAP entry filter: a BUY signal whose close does not
        # clear the VWAP (configured side/band) is downgraded to
        # HOLD before the engine ever sees it, and marked in
        # vwap_blocked so the summary can count what the filter
        # removed. SELL signals are never filtered — the filter
        # gates entries only. The grid and DCA have no signals
        # and ignore it, like the ATR exits / dynamic sizing.
        vwap_enabled, vwap_mode, vwap_period, vwap_side, \
            vwap_band = vwap_params(cfg)
        if vwap_enabled:
            df = add_vwap(df, period=vwap_period, mode=vwap_mode)
            blocked = []
            for _, row in df.iterrows():
                blocked.append(
                    row["signal"] == "BUY"
                    and not vwap_entry_allowed(
                        row["close"], row["vwap"],
                        side=vwap_side, band_pct=vwap_band))
            df["vwap_blocked"] = blocked
            df.loc[df["vwap_blocked"], "signal"] = "HOLD"
            if vwap_mode == "rolling":
                # First valid rolling VWAP is candle period - 1;
                # with the default period 24 the EMA warm-up (28)
                # already covers it, so the traded window — and
                # the buy-and-hold figure — stay identical to the
                # unfiltered run.
                warmup = max(warmup, vwap_period - 1)
    return df, warmup


def _vwap_summary_fields(cfg, strategy_name, df=None):
    """VWAP-filter state as summary-dict fields.

    The grid and DCA ignore the filter (no signals), so they
    report it off, like dynamic sizing. ``df`` is the traded
    (post-warm-up) frame; its vwap_blocked column counts the BUY
    signals the filter removed from the traded window.
    """
    enabled, mode, period, side, band_pct = vwap_params(cfg)
    if strategy_name in _ENGINE_STRATEGIES:
        enabled = False
    blocked = 0
    if enabled and df is not None and "vwap_blocked" in df.columns:
        blocked = int(df["vwap_blocked"].sum())
    return {
        "vwap_enabled": enabled,
        "vwap_mode": mode,
        "vwap_period": period,
        "vwap_side": side,
        "vwap_band_pct": band_pct,
        "vwap_filtered_buys": blocked,
    }


def run_grid_backtest(cfg, symbol, interval, df, alert=None):
    """Grid backtest: buy each dip level, sell one spacing above it.

    The grid is anchored at the first candle's close: ``levels // 2``
    buy levels below it (see strategy.grid_levels), each deploying
    ``capital_per_grid_pct`` of the starting balance. A level fills
    when a candle's low touches it (limit-order semantics — the fill
    is at the level price, not the close); the lot sells when a later
    candle's high touches its sell level, one spacing above the buy
    level. A sold slot re-arms, so the same level can trade again.
    Sells are checked before buys within a candle, so a lot bought
    on a candle cannot sell on that same candle — but a lot sold on
    a candle CAN rebuy on it if the candle's low touches its level
    again: the backtester assumes the candle's full range was
    traversed (the same convention as the stop-loss / take-profit
    checks, which use the candle's low/high).

    The grid has no stop-loss / take-profit / trailing stop — its
    only exits are the sell levels and the close-at-end. It shares
    the other risk controls with the signal strategies: the 0.1%
    taker fee on both sides and the max-daily-loss halt (a losing
    round trip only happens when ``spacing_pct`` is below twice the
    fee, or via close-at-end, so the halt rarely fires — but it is
    enforced on new buys all the same). Returns the same
    (summary, trades) shape as run_backtest, plus the grid
    parameters, so the comparison table stays apples-to-apples.
    """
    strat = cfg["strategy"]
    risk = cfg["risk"]
    grid_cfg = strat.get("grid", {}) or {}
    levels = int(grid_cfg.get("levels", 10))
    spacing_pct = float(grid_cfg.get("spacing_pct", 1.0))
    capital_pct = float(grid_cfg.get("capital_per_grid_pct", 10.0))
    start_balance = float(cfg["account"]["starting_balance_usdt"])
    fee = validate_fee_pct(risk.get("fee_pct", 0.1)) / 100.0
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 * start_balance

    if len(df) < 1:
        raise ValueError(
            f"not enough candles for {symbol}: no candles fetched, "
            f"but the grid strategy needs at least 1 to anchor on")
    anchor = float(df["close"].iloc[0])
    buy_levels = grid_levels(anchor, levels, spacing_pct)
    capital = start_balance * capital_pct / 100.0

    cash = start_balance
    # Portfolio breaker (absent/disabled section = never halts):
    # this run's equity is the portfolio (one symbol here; the
    # joint multi-symbol engine shares one breaker across symbols).
    breaker = portfolio_breaker_from_config(cfg, start_balance)
    # One slot per buy level: None when empty, else the open lot
    # (entry_price, sell level, qty, entry_time).
    slots = [None] * len(buy_levels)
    trades = []
    equity_curve = []
    daily_pnl = {}  # date -> realised pnl that day

    def day_key(ts):
        return ts.date().isoformat()

    for ts, row in df.iterrows():
        price = float(row["close"])
        low = float(row["low"])
        high = float(row["high"])

        # Sells first: a filled slot whose sell level was touched
        # sells at the level, freeing the slot (and the cash) for
        # a later re-buy.
        for i, slot in enumerate(slots):
            if slot is not None and high >= slot["sell"]:
                qty = slot["qty"]
                proceeds = qty * slot["sell"] * (1 - fee)
                pnl = proceeds - qty * slot["entry_price"] * (1 + fee)
                cash += proceeds
                trades.append({
                    "entry_time": slot["entry_time"].isoformat(),
                    "exit_time": ts.isoformat(),
                    "exit_price": round(slot["sell"], 2),
                    "entry_price": round(slot["entry_price"], 2),
                    "qty": round(qty, 6),
                    "pnl_usdt": round(pnl, 2), "reason": "grid-sell",
                })
                if alert is not None:
                    alert(build_alert("exit", symbol, mode="backtest",
                                      side="SELL", price=slot["sell"],
                                      qty=qty, reason="grid-sell",
                                      pnl_usdt=pnl, cash_usdt=cash,
                                      timestamp=ts))
                daily_pnl[day_key(ts)] = daily_pnl.get(day_key(ts), 0.0) + pnl
                slots[i] = None

        # Portfolio breaker: mark the combined equity (cash + lots
        # at this close) after the sells above. On the candle it
        # trips, every open lot is closed at the close and no grid
        # buy opens again this run — the latch outranks the
        # max-daily-loss halt below, which only pauses one day.
        holdings_now = sum(s_["qty"] for s_ in slots if s_ is not None)
        if breaker.update(cash + holdings_now * price, ts):
            if alert is not None:
                alert(build_alert(
                    "halt", symbol, mode="backtest", side="BUY",
                    price=price, reason="portfolio-drawdown",
                    cash_usdt=cash, timestamp=ts,
                    extra={"drawdown_pct": round(
                               breaker.current_drawdown_pct, 4),
                           "peak_equity_usdt": round(
                               breaker.peak_equity, 2)}))
            for i, slot in enumerate(slots):
                if slot is None:
                    continue
                proceeds = slot["qty"] * price * (1 - fee)
                pnl = proceeds - slot["qty"] * slot["entry_price"] * (1 + fee)
                cash += proceeds
                trades.append({
                    "entry_time": slot["entry_time"].isoformat(),
                    "exit_time": ts.isoformat(),
                    "exit_price": round(price, 2),
                    "entry_price": round(slot["entry_price"], 2),
                    "qty": round(slot["qty"], 6),
                    "pnl_usdt": round(pnl, 2),
                    "reason": "portfolio-breaker",
                })
                if alert is not None:
                    alert(build_alert("exit", symbol, mode="backtest",
                                      side="SELL", price=price,
                                      qty=slot["qty"],
                                      reason="portfolio-breaker",
                                      pnl_usdt=pnl, cash_usdt=cash,
                                      timestamp=ts))
                daily_pnl[day_key(ts)] = daily_pnl.get(
                    day_key(ts), 0.0) + pnl
                slots[i] = None

        # Buys: every empty slot whose level this candle touched.
        halted = _daily_loss_halted(daily_pnl, day_key(ts),
                                    max_daily_loss)
        halt_alerted = False
        for i, (buy_level, sell_level) in enumerate(buy_levels):
            if slots[i] is not None or low > buy_level:
                continue
            if breaker.halted:
                if alert is not None and not halt_alerted:
                    alert(build_alert("halt", symbol, mode="backtest",
                                      side="BUY", price=price,
                                      reason="portfolio-drawdown",
                                      cash_usdt=cash, timestamp=ts))
                    halt_alerted = True
                continue
            if halted:
                if alert is not None and not halt_alerted:
                    alert(build_alert("halt", symbol, mode="backtest",
                                      side="BUY", price=price,
                                      reason="max-daily-loss",
                                      cash_usdt=cash, timestamp=ts))
                    halt_alerted = True
                continue
            if capital <= 0 or cash < capital:
                continue
            buy_qty = capital / (buy_level * (1 + fee))
            cash -= capital
            slots[i] = {"entry_price": buy_level, "sell": sell_level,
                        "qty": buy_qty, "entry_time": ts}
            if alert is not None:
                alert(build_alert("entry", symbol, mode="backtest",
                                  side="BUY", price=buy_level, qty=buy_qty,
                                  reason="grid-buy", cash_usdt=cash,
                                  timestamp=ts))

        # Mark-to-market equity AFTER this candle's trades.
        holdings = sum(s["qty"] for s in slots if s is not None)
        equity_curve.append(cash + holdings * price)

    # Close any open lots at the last close (for reporting only).
    if any(s is not None for s in slots):
        last_price = float(df["close"].iloc[-1])
        for slot in slots:
            if slot is None:
                continue
            proceeds = slot["qty"] * last_price * (1 - fee)
            pnl = (proceeds
                   - slot["qty"] * slot["entry_price"] * (1 + fee))
            cash += proceeds
            trades.append({
                "entry_time": slot["entry_time"].isoformat(),
                "exit_time": df.index[-1].isoformat(),
                "exit_price": round(last_price, 2),
                "entry_price": round(slot["entry_price"], 2),
                "qty": round(slot["qty"], 6),
                "pnl_usdt": round(pnl, 2), "reason": "close-at-end",
            })
            if alert is not None:
                alert(build_alert("exit", symbol, mode="backtest",
                                  side="SELL", price=last_price,
                                  qty=slot["qty"], reason="close-at-end",
                                  pnl_usdt=pnl, cash_usdt=cash,
                                  timestamp=df.index[-1]))
    # Final equity point: cash after the close-at-end exits.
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
        "strategy": "grid",
        "symbol": symbol,
        "interval": interval,
        "candles": int(len(df)),
        "period_start": df.index[0].isoformat(),
        "period_end": df.index[-1].isoformat(),
        # The grid uses no trailing stop; the keys are kept so the
        # shared print_summary shows it as off.
        "trailing_stop_pct": 0.0,
        "trailing_activation_pct": float(
            strat.get("trailing_activation_pct", 2.0)),
        "grid_levels": levels,
        "grid_spacing_pct": spacing_pct,
        "grid_capital_per_grid_pct": capital_pct,
        "grid_anchor_price": round(anchor, 2),
        # The grid sizes by capital_per_grid_pct, never dynamically;
        # the keys keep print_summary uniform across strategies.
        "dynamic_sizing_enabled": False,
        "sizing_risk_pct": 0.0,
        "sizing_min_position_pct": 0.0,
        "sizing_max_position_pct": 0.0,
        **breaker.summary_fields(),
        **_vwap_summary_fields(cfg, "grid"),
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


def run_dca_backtest(cfg, symbol, interval, df, alert=None):
    """DCA backtest: fixed-amount buys on a candle schedule.

    Spends ``amount_pct`` of the STARTING balance (a fixed dollar
    amount, the classic DCA budget) on the first candle and then
    every ``interval_candles`` candles, at that candle's close,
    whatever the price — no indicators, no signals. Buys blend
    into one stack: total qty and total spent (fee-inclusive, so
    the blended average cost is spent / qty). When a candle's high
    reaches ``take_profit_pct`` above that average cost the whole
    stack sells at the take-profit level (limit-order semantics,
    like the grid's sell levels; 0 disables it) and the next
    scheduled buy starts a fresh cycle. The take-profit is
    checked before the scheduled buy within a candle, so a stack
    sold on a candle can start re-accumulating on that same
    candle, but a buy never sells on its own candle.

    There is no stop-loss and no trailing stop: in a market that
    falls and stays down the buys keep coming — that is the
    strategy, and its risk. The shared controls still apply: the
    taker fee on both sides, the max-daily-loss halt on new buys,
    the portfolio breaker (tripping closes the stack at the close
    and latches), and ``max_buys_per_cycle`` caps how many buys
    one cycle may make (0 = no cap). When the cash left is less
    than the fixed amount, the remainder is spent instead of
    skipping the buy — the budget is deployed, not stranded — and
    once the cash is gone no further buy opens. Returns the same
    (summary, trades) shape as run_backtest, plus the DCA
    parameters and buy/cycle counts; one trade row per closed
    cycle, entry_price the blended average cost.
    """
    strat = cfg["strategy"]
    risk = cfg["risk"]
    interval_candles, amount_pct, take_profit_pct, max_buys = \
        dca_params(cfg)
    start_balance = float(cfg["account"]["starting_balance_usdt"])
    fee = validate_fee_pct(risk.get("fee_pct", 0.1)) / 100.0
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 * start_balance
    amount = start_balance * amount_pct / 100.0

    if len(df) < 1:
        raise ValueError(
            f"not enough candles for {symbol}: no candles fetched, "
            f"but the dca strategy needs at least 1 to schedule "
            f"its first buy on")

    cash = start_balance
    breaker = portfolio_breaker_from_config(cfg, start_balance)
    qty = 0.0          # units in the current stack
    spent = 0.0        # fee-inclusive USDT spent on the stack
    buys_in_cycle = 0
    cycle_start = None
    total_buys = 0
    trades = []
    equity_curve = []
    daily_pnl = {}

    def day_key(ts):
        return ts.date().isoformat()

    def close_stack(ts, exit_price, reason):
        nonlocal cash, qty, spent, buys_in_cycle, cycle_start
        proceeds = qty * exit_price * (1 - fee)
        pnl = proceeds - spent
        cash += proceeds
        trades.append({
            "entry_time": cycle_start.isoformat(),
            "exit_time": ts.isoformat(),
            "exit_price": round(exit_price, 2),
            "entry_price": round(spent / qty, 2),
            "qty": round(qty, 6),
            "pnl_usdt": round(pnl, 2), "reason": reason,
        })
        if alert is not None:
            alert(build_alert("exit", symbol, mode="backtest",
                              side="SELL", price=exit_price, qty=qty,
                              reason=reason, pnl_usdt=pnl,
                              cash_usdt=cash, timestamp=ts))
        daily_pnl[day_key(ts)] = daily_pnl.get(day_key(ts), 0.0) + pnl
        qty, spent, buys_in_cycle, cycle_start = 0.0, 0.0, 0, None

    for idx, (ts, row) in enumerate(df.iterrows()):
        price = float(row["close"])
        high = float(row["high"])

        # Take-profit first (see docstring): the whole stack sells
        # when the candle's high reaches the level over the blended
        # average cost.
        if qty > 0:
            tp_level = dca_take_profit_level(spent / qty,
                                             take_profit_pct)
            if tp_level is not None and high >= tp_level:
                close_stack(ts, tp_level, "dca-take-profit")

        # Portfolio breaker: mark equity after any take-profit
        # above, before any buy below. Tripping closes the stack
        # at the close and latches — no later buy opens.
        if breaker.update(cash + qty * price, ts):
            if alert is not None:
                alert(build_alert(
                    "halt", symbol, mode="backtest", side="BUY",
                    price=price, reason="portfolio-drawdown",
                    cash_usdt=cash, timestamp=ts,
                    extra={"drawdown_pct": round(
                               breaker.current_drawdown_pct, 4),
                           "peak_equity_usdt": round(
                               breaker.peak_equity, 2)}))
            if qty > 0:
                close_stack(ts, price, "portfolio-breaker")

        # Scheduled buy: first candle, then every interval_candles.
        if idx % interval_candles == 0:
            halted = _daily_loss_halted(daily_pnl, day_key(ts),
                                    max_daily_loss)
            capped = max_buys > 0 and buys_in_cycle >= max_buys
            if breaker.halted or halted:
                if alert is not None:
                    alert(build_alert(
                        "halt", symbol, mode="backtest", side="BUY",
                        price=price,
                        reason=("portfolio-drawdown" if breaker.halted
                                else "max-daily-loss"),
                        cash_usdt=cash, timestamp=ts))
            elif not capped and cash > 0 and price > 0:
                spend = min(amount, cash)
                buy_qty = spend / (price * (1 + fee))
                cash -= spend
                if qty == 0:
                    cycle_start = ts
                qty += buy_qty
                spent += spend
                buys_in_cycle += 1
                total_buys += 1
                if alert is not None:
                    alert(build_alert("entry", symbol, mode="backtest",
                                      side="BUY", price=price,
                                      qty=buy_qty, reason="dca-buy",
                                      cash_usdt=cash, timestamp=ts))

        equity_curve.append(cash + qty * price)

    if qty > 0:
        close_stack(df.index[-1], float(df["close"].iloc[-1]),
                    "close-at-end")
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
        "strategy": "dca",
        "symbol": symbol,
        "interval": interval,
        "candles": int(len(df)),
        "period_start": df.index[0].isoformat(),
        "period_end": df.index[-1].isoformat(),
        # DCA uses no trailing stop; keys kept for print_summary.
        "trailing_stop_pct": 0.0,
        "trailing_activation_pct": float(
            strat.get("trailing_activation_pct", 2.0)),
        "dca_interval_candles": interval_candles,
        "dca_amount_pct": amount_pct,
        "dca_amount_usdt": round(amount, 2),
        "dca_take_profit_pct": take_profit_pct,
        "dca_max_buys_per_cycle": max_buys,
        "dca_buys": total_buys,
        "dca_cycles": len(closed),
        # DCA sizes by amount_pct, never dynamically.
        "dynamic_sizing_enabled": False,
        "sizing_risk_pct": 0.0,
        "sizing_min_position_pct": 0.0,
        "sizing_max_position_pct": 0.0,
        **breaker.summary_fields(),
        **_vwap_summary_fields(cfg, "dca"),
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


def run_backtest(cfg, symbol=None, interval=None, limit=None, base_url=None,
                 strategy_name="ema", df=None, alert=None):
    """Run the backtest. Returns (summary dict, trades DataFrame).

    Pass ``df`` (a klines DataFrame from klines_to_df) to reuse already
    fetched candles — used by compare_backtests so both variants run
    on identical data. Otherwise klines are fetched from Binance.
    Pass ``alert`` (a callable taking one alert dict, see
    alerts.build_alert) to emit a structured alert for every entry,
    exit and max-daily-loss halt in the simulation; None disables it.
    """
    symbol = symbol or cfg["symbol"]
    interval = interval or cfg["interval"]
    limit = limit or cfg.get("limit", 1000)
    base_url = base_url or cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)

    strat = cfg["strategy"]
    risk = cfg["risk"]
    start_balance = float(cfg["account"]["starting_balance_usdt"])
    fee = validate_fee_pct(risk.get("fee_pct", 0.1)) / 100.0
    # Clamp to [0, 100%]: position_size_pct above 100 used to spend
    # more than the cash balance (cash went negative — silent
    # leverage on a long-only spot bot), while dynamic sizing was
    # already capped at 100% for exactly that reason (fixed
    # 2026-12-13; paper/live TraderState clamps the same way).
    pos_pct = min(max(float(risk["position_size_pct"]) / 100.0, 0.0), 1.0)
    sl_pct = float(strat["stop_loss_pct"]) / 100.0
    tp_pct = float(strat["take_profit_pct"]) / 100.0
    # Trailing stop (0 = disabled; absent keys keep the old behaviour).
    trailing_pct = float(strat.get("trailing_stop_pct", 0.0))
    activation_pct = float(strat.get("trailing_activation_pct", 2.0))
    # ATR exits (absent section keeps the fixed exits below).
    atr_cfg = strat.get("atr", {}) or {}
    atr_enabled = bool(atr_cfg.get("enabled", False))
    atr_period = int(atr_cfg.get("period", 14))
    atr_sl_mult = float(atr_cfg.get("stop_mult", 2.0))
    atr_tp_mult = float(atr_cfg.get("take_profit_mult", 3.0))
    # Dynamic sizing (absent section keeps the fixed pos_pct below).
    # The stop distance is the ATR stop's (atr stop_mult x ATR), so
    # the sizing needs the ATR column _apply_strategy added.
    sizing_cfg = risk.get("dynamic_sizing", {}) or {}
    sizing_enabled = bool(sizing_cfg.get("enabled", False))
    sizing_risk_pct = float(sizing_cfg.get("risk_pct", 0.2))
    sizing_min_pct = float(sizing_cfg.get("min_position_pct", 2.0))
    sizing_max_pct = float(sizing_cfg.get("max_position_pct", 25.0))
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 * start_balance
    # Portfolio breaker (absent/disabled section = never halts).
    # One symbol here, so this run's equity is the portfolio; the
    # joint multi-symbol engine shares one breaker across symbols.
    breaker = portfolio_breaker_from_config(cfg, start_balance)

    if df is None:
        raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
        # The last fetched kline is the still-forming candle (its
        # close_time is in the future); drop it so the backtest only
        # ever sees closed candles, like paper/live mode do.
        df = drop_forming_candle(klines_to_df(raw))
    df, warmup = _apply_strategy(df, cfg, strategy_name)
    # Warm-up: indicators need history before signals are meaningful.
    # With fewer candles than the warm-up (a newly listed symbol, or a
    # small --limit) the slice below used to come back empty and the
    # summary crashed with a bare IndexError. Fail loudly instead.
    if len(df) <= warmup:
        if warmup == 0:
            raise ValueError(
                f"not enough candles for {symbol}: no candles fetched, "
                f"but the {strategy_name} strategy needs at least 1 "
                f"to start on (fetch more with --limit, or use a "
                f"symbol with more history)")
        raise ValueError(
            f"not enough candles for {symbol}: {len(df)} fetched, but the "
            f"{strategy_name} indicators need {warmup} warm-up candles "
            f"before the first signal (fetch more with --limit, or use a "
            f"symbol with more history)")
    df = df.iloc[warmup:]
    if strategy_name == "grid":
        # The grid holds one lot per level, not a single position,
        # so it runs its own engine on the same (warm-up-free) frame.
        return run_grid_backtest(cfg, symbol, interval, df, alert=alert)
    if strategy_name == "dca":
        # DCA holds one blended stack built by scheduled buys, so
        # it likewise runs its own engine.
        return run_dca_backtest(cfg, symbol, interval, df, alert=alert)
    # Signal strategies only (grid/DCA returned above): refuse
    # inverted fixed exits instead of trading them (see
    # strategy.validate_fixed_exit_pcts).
    validate_fixed_exit_pcts(strat["stop_loss_pct"],
                             strat["take_profit_pct"])

    cash = start_balance
    qty = 0.0
    entry_price = 0.0
    peak_price = 0.0  # highest high since entry; the trailing stop trails it
    atr_at_entry = None  # ATR frozen at entry; None = ATR exits unavailable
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
            # ATR exits replace the fixed percents when enabled and
            # the entry ATR is usable; otherwise the fixed levels
            # below apply (also the fallback when the ATR column is
            # missing or NaN on a short frame). Exit priority is
            # unchanged: stop-loss, then trailing stop, then
            # take-profit, then signal.
            sl_price, tp_price = (None, None)
            if atr_enabled:
                sl_price, tp_price = atr_exit_levels(
                    entry_price, atr_at_entry, atr_sl_mult, atr_tp_mult)
            if sl_price is None:
                sl_price = entry_price * (1 - sl_pct)
            if tp_price is None:
                tp_price = entry_price * (1 + tp_pct)
            # Stop-loss / trailing-stop / take-profit checked against
            # the candle range; a signal exit uses the close. The
            # stop is checked first: it is the lowest of the three
            # levels, so it is the conservative exit when a candle's
            # range covers more than one of them.
            exit_price, reason = None, None
            if float(row["low"]) <= sl_price:
                exit_price, reason = sl_price, "stop-loss"
            elif trail is not None and float(row["low"]) <= trail:
                exit_price, reason = trail, "trailing-stop"
            elif float(row["high"]) >= tp_price:
                exit_price, reason = tp_price, "take-profit"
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
                if alert is not None:
                    alert(build_alert("exit", symbol, mode="backtest",
                                      side="SELL", price=exit_price,
                                      qty=qty, reason=reason, pnl_usdt=pnl,
                                      cash_usdt=cash, timestamp=ts))
                daily_pnl[day_key(ts)] = daily_pnl.get(day_key(ts), 0.0) + pnl
                qty, entry_price, peak_price, entry_time = 0.0, 0.0, 0.0, None
                atr_at_entry = None
        # Portfolio breaker: mark equity (cash + position at this
        # close) after any exit above, before any entry below — so
        # the per-trade exits get first say on this candle, and a
        # tripped breaker still blocks this candle's BUY. On the
        # tripping candle an open position is closed at the close
        # (reason "portfolio-breaker"); the latch then refuses
        # every later entry for the rest of the run.
        if breaker.update(cash + qty * price, ts):
            if alert is not None:
                alert(build_alert(
                    "halt", symbol, mode="backtest", side="BUY",
                    price=price, reason="portfolio-drawdown",
                    cash_usdt=cash, timestamp=ts,
                    extra={"drawdown_pct": round(
                               breaker.current_drawdown_pct, 4),
                           "peak_equity_usdt": round(
                               breaker.peak_equity, 2)}))
            if qty > 0:
                proceeds = qty * price * (1 - fee)
                pnl = proceeds - (qty * entry_price * (1 + fee))
                cash += proceeds
                trades.append({
                    "entry_time": entry_time.isoformat(),
                    "exit_time": ts.isoformat(),
                    "exit_price": round(price, 2),
                    "entry_price": round(entry_price, 2),
                    "qty": round(qty, 6),
                    "pnl_usdt": round(pnl, 2),
                    "reason": "portfolio-breaker",
                })
                if alert is not None:
                    alert(build_alert("exit", symbol, mode="backtest",
                                      side="SELL", price=price, qty=qty,
                                      reason="portfolio-breaker",
                                      pnl_usdt=pnl, cash_usdt=cash,
                                      timestamp=ts))
                daily_pnl[day_key(ts)] = daily_pnl.get(
                    day_key(ts), 0.0) + pnl
                qty, entry_price, peak_price, entry_time = 0.0, 0.0, 0.0, None
                atr_at_entry = None
        if qty == 0 and row["signal"] == "BUY":
            # Max-daily-loss halt: no new entries for the rest of the
            # day. A skipped entry still records this candle's equity
            # below — the old code used `continue` here, which dropped
            # the equity point and shifted every later point one
            # candle early relative to its timestamp.
            halted = _daily_loss_halted(daily_pnl, day_key(ts),
                                    max_daily_loss)
            spend = cash * pos_pct
            if sizing_enabled and "atr" in df.columns:
                # Risk-based fraction from this candle's ATR; a
                # missing/NaN ATR (or bad parameters) returns None
                # and the fixed position size above applies instead.
                try:
                    atr_now = float(row["atr"])
                except (TypeError, ValueError):
                    atr_now = None
                fraction = risk_based_position_fraction(
                    price, atr_now, sizing_risk_pct, atr_sl_mult,
                    sizing_min_pct, sizing_max_pct)
                if fraction is not None:
                    spend = cash * fraction
            if breaker.halted:
                if alert is not None:
                    alert(build_alert("halt", symbol, mode="backtest",
                                      side="BUY", price=price,
                                      reason="portfolio-drawdown",
                                      cash_usdt=cash, timestamp=ts))
            elif halted:
                if alert is not None:
                    alert(build_alert("halt", symbol, mode="backtest",
                                      side="BUY", price=price,
                                      reason="max-daily-loss",
                                      cash_usdt=cash, timestamp=ts))
            elif spend > 0:
                buy_qty = spend / (price * (1 + fee))
                cash -= spend
                qty = buy_qty
                entry_price = price
                peak_price = price
                # Freeze this candle's ATR for the ATR exits; a
                # missing/NaN ATR leaves atr_at_entry None and the
                # fixed exits apply to this trade instead.
                atr_at_entry = None
                if atr_enabled and "atr" in df.columns:
                    try:
                        atr_at_entry = float(row["atr"])
                    except (TypeError, ValueError):
                        atr_at_entry = None
                entry_time = ts
                if alert is not None:
                    alert(build_alert("entry", symbol, mode="backtest",
                                      side="BUY", price=price, qty=buy_qty,
                                      reason="signal", cash_usdt=cash,
                                      timestamp=ts))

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
        if alert is not None:
            alert(build_alert("exit", symbol, mode="backtest", side="SELL",
                              price=last_price, qty=qty,
                              reason="close-at-end", pnl_usdt=pnl,
                              cash_usdt=cash, timestamp=df.index[-1]))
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
        "atr_enabled": atr_enabled,
        "atr_period": atr_period,
        "atr_stop_mult": atr_sl_mult,
        "atr_take_profit_mult": atr_tp_mult,
        "dynamic_sizing_enabled": sizing_enabled,
        "sizing_risk_pct": sizing_risk_pct,
        "sizing_min_position_pct": sizing_min_pct,
        "sizing_max_position_pct": sizing_max_pct,
        **breaker.summary_fields(),
        **_vwap_summary_fields(cfg, strategy_name, df),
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
    if strategy_name == "bollinger":
        period, num_std = bollinger_params(cfg)
        summary.update({"bollinger_period": period,
                        "bollinger_num_std": num_std})
    if strategy_name == "ichimoku":
        tenkan, kijun, senkou_b, displacement = ichimoku_params(cfg)
        summary.update({"ichimoku_tenkan_period": tenkan,
                        "ichimoku_kijun_period": kijun,
                        "ichimoku_senkou_b_period": senkou_b,
                        "ichimoku_displacement": displacement})
    return summary, pd.DataFrame(trades)


def _breaker_line(summary):
    if summary.get("portfolio_breaker_enabled"):
        line = (f"on, halt all symbols at "
                f"{summary.get('portfolio_max_drawdown_pct'):g}% "
                f"drawdown from peak equity")
        if summary.get("portfolio_breaker_triggered"):
            line += (f" — TRIGGERED at "
                     f"{summary.get('portfolio_breaker_triggered_at')}")
        else:
            line += (f" — not triggered (worst drawdown "
                     f"{summary.get('portfolio_worst_drawdown_pct', 0.0):.2f}%)")
        return line
    return "off"


def _vwap_line(summary):
    if summary.get("vwap_enabled"):
        mode = summary.get("vwap_mode", "rolling")
        window = (f"rolling {summary.get('vwap_period')}-candle"
                  if mode == "rolling" else "session (UTC day)")
        band = summary.get("vwap_band_pct", 0.0)
        band_txt = f" by {band:g}%" if band else ""
        return (f"on, entries only "
                f"{'at/above' if summary.get('vwap_side') == 'above' else 'at/below'}"
                f" the {window} VWAP{band_txt} — "
                f"{summary.get('vwap_filtered_buys', 0)} BUY "
                f"signal(s) filtered")
    return "off"


def _sizing_line(summary):
    if summary.get("dynamic_sizing_enabled"):
        return (f"risk {summary.get('sizing_risk_pct'):g}% of equity / "
                f"ATR stop distance, clamped "
                f"{summary.get('sizing_min_position_pct'):g}-"
                f"{summary.get('sizing_max_position_pct'):g}%")
    return "off (fixed position_size_pct)"


def print_summary(summary):
    print(f"\n===== Backtest [{summary['strategy']}]: "
          f"{summary['symbol']} {summary['interval']} =====")
    print(f"Period:            {summary['period_start']} -> {summary['period_end']}")
    print(f"Candles:           {summary['candles']}")
    trail = summary.get("trailing_stop_pct", 0.0)
    act = summary.get("trailing_activation_pct", 0.0)
    print(f"Trailing stop:     "
          f"{'off' if trail <= 0 else f'{trail:.1f}% after +{act:.1f}%'}")
    if summary.get("atr_enabled"):
        print(f"ATR stops:       "
              f"{summary.get('atr_stop_mult'):.1f}x / "
              f"{summary.get('atr_take_profit_mult'):.1f}x "
              f"(period {summary.get('atr_period')})")
    else:
        print("ATR stops:       off (fixed stop-loss / take-profit)")
    print(f"Dynamic sizing:  {_sizing_line(summary)}")
    print(f"VWAP filter:     {_vwap_line(summary)}")
    if summary.get("strategy") == "dca":
        tp = summary.get("dca_take_profit_pct", 0.0)
        print(f"DCA:             buy ${summary.get('dca_amount_usdt'):,.2f} "
              f"({summary.get('dca_amount_pct'):g}% of starting balance) "
              f"every {summary.get('dca_interval_candles')} candles, "
              + (f"sell stack at +{tp:g}% over average cost"
                 if tp > 0 else "no take-profit (accumulate only)")
              + f" — {summary.get('dca_buys')} buys, "
                f"{summary.get('dca_cycles')} cycle(s)")
    if summary.get("strategy") == "bollinger":
        print(f"Bollinger:       period {summary.get('bollinger_period')}, "
              f"{summary.get('bollinger_num_std'):g} std — buy the "
              f"re-cross above the lower band, sell at the middle band")
    if summary.get("strategy") == "ichimoku":
        print(f"Ichimoku:        Tenkan {summary.get('ichimoku_tenkan_period')} / "
              f"Kijun {summary.get('ichimoku_kijun_period')} / "
              f"Senkou B {summary.get('ichimoku_senkou_b_period')}, "
              f"displacement {summary.get('ichimoku_displacement')} — "
              f"buy a Tenkan/Kijun cross or cloud breakout above "
              f"the cloud (Chikou-confirmed), sell on a bearish "
              f"cross or below the cloud")
    print(f"Portfolio breaker: {_breaker_line(summary)}")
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
                      base_url=None, alert=None):
    """Run every strategy in STRATEGIES on the SAME fetched klines.

    Returns a list of (summary, trades) in STRATEGIES order. Fetching
    once guarantees the comparison is apples-to-apples.
    """
    symbol = symbol or cfg["symbol"]
    interval = interval or cfg["interval"]
    limit = limit or cfg.get("limit", 1000)
    base_url = base_url or cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
    df = drop_forming_candle(klines_to_df(raw))
    results = []
    for name in STRATEGIES:
        # Fresh copy per variant: _apply_strategy adds different columns.
        summary, trades = run_backtest(cfg, symbol=symbol, interval=interval,
                                       limit=limit, base_url=base_url,
                                       strategy_name=name, df=df.copy(),
                                       alert=alert)
        results.append((summary, trades))
    return results


def print_comparison(results):
    """Print a side-by-side table of backtest summaries."""
    summaries = [s for s, _ in results]
    first = summaries[0]
    print(f"\n===== Strategy comparison: {first['symbol']} "
          f"{first['interval']} =====")
    print("Same fetched klines for every variant; each variant drops "
          "its own warm-up candles, so periods differ by a few "
          "candles (the grid and DCA drop none — the grid anchors "
          "at the first candle, DCA buys from it).")
    trail = first.get("trailing_stop_pct", 0.0)
    act = first.get("trailing_activation_pct", 0.0)
    print("Trailing stop: "
          + ("off" if trail <= 0 else f"{trail:.1f}% after +{act:.1f}%"))
    if first.get("atr_enabled"):
        print(f"ATR stops: {first.get('atr_stop_mult'):.1f}x / "
              f"{first.get('atr_take_profit_mult'):.1f}x "
              f"(period {first.get('atr_period')})")
    else:
        print("ATR stops: off (fixed stop-loss / take-profit)")
    print(f"Dynamic sizing: {_sizing_line(first)}")
    print(f"VWAP filter: {_vwap_line(first)}")
    print(f"Portfolio breaker: {_breaker_line(first)}")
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


# --------------------------------------------------------------------------
# Multi-symbol backtests
# --------------------------------------------------------------------------
def parse_symbols(value):
    """Parse a comma-separated --symbols value into a deduped list.

    Symbols are upper-cased; blanks and repeats are dropped. Raises
    ValueError when nothing usable remains.
    """
    if value is None:
        return None
    symbols = []
    for part in str(value).split(","):
        sym = part.strip().upper()
        if sym and sym not in symbols:
            symbols.append(sym)
    if not symbols:
        raise ValueError("--symbols needs at least one symbol, "
                         "e.g. --symbols BTCUSDT,ETHUSDT")
    return symbols


def resolve_symbols(cfg, symbols_arg=None, symbol_arg=None):
    """Which symbols a backtest run covers, in priority order:

    1. --symbols (comma-separated, overrides everything)
    2. --symbol (a single symbol)
    3. config.yaml `symbols` list (string or list)
    4. config.yaml `symbol` (the single-symbol default)

    Paper mode uses this too (one TraderState per symbol, each with
    the full starting balance); live mode ignores it and still trades
    only config `symbol`.
    """
    if symbols_arg:
        return parse_symbols(symbols_arg)
    if symbol_arg:
        return [symbol_arg.strip().upper()]
    configured = cfg.get("symbols")
    if configured:
        if isinstance(configured, str):
            return parse_symbols(configured)
        symbols = []
        for item in configured:
            sym = str(item).strip().upper()
            if sym and sym not in symbols:
                symbols.append(sym)
        if symbols:
            return symbols
    return [str(cfg["symbol"]).strip().upper()]


def aggregate_summaries(summaries):
    """Combine per-symbol summaries into one portfolio view.

    Each symbol was backtested independently with the FULL starting
    balance (not a split of it), so the aggregate starting balance
    is n x the per-symbol one — the total return is the return on
    that combined capital. Buy & hold is the plain mean of the
    per-symbol figures, and max drawdown is the worst single-symbol
    drawdown (the combined equity curve is not tracked, so no
    portfolio-level drawdown is claimed).
    """
    if not summaries:
        # An empty symbol list used to crash here with a bare
        # IndexError on summaries[0] (and the same in
        # run_multi_symbol_backtest / print_multi_symbol below) —
        # e.g. a caller filtering the config symbol list down to
        # nothing. Fail with a message naming the cause instead.
        raise ValueError(
            "aggregate_summaries needs at least one per-symbol "
            "summary (got an empty list — no symbols to aggregate)")
    n = len(summaries)
    starting = sum(s["starting_balance_usdt"] for s in summaries)
    final = sum(s["final_balance_usdt"] for s in summaries)
    trades = sum(s["trades"] for s in summaries)
    wins = sum(s["wins"] for s in summaries)
    losses = sum(s["losses"] for s in summaries)
    return {
        "symbols": [s["symbol"] for s in summaries],
        "strategy": summaries[0]["strategy"],
        "interval": summaries[0]["interval"],
        "candles": sum(s["candles"] for s in summaries),
        "period_start": min(s["period_start"] for s in summaries),
        "starting_balance_usdt": starting,
        "final_balance_usdt": round(final, 2),
        "total_return_pct": round((final / starting - 1.0) * 100.0, 2),
        "buy_and_hold_pct": round(
            sum(s["buy_and_hold_pct"] for s in summaries) / n, 2),
        "trades": trades,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / trades, 2) if trades else 0.0,
        # Worst single-symbol drawdown (see docstring). The joint
        # portfolio-breaker engine replaces this with the combined
        # equity curve's drawdown, which it actually tracks.
        "max_drawdown_pct": min(s["max_drawdown_pct"] for s in summaries),
        "total_pnl_usdt": round(final - starting, 2),
        # Breaker state: enabled/threshold from the runs, triggered
        # if any run tripped. Peak/drawdown stay None here — summed
        # independent runs have no combined equity curve to claim
        # them from; the joint engine fills in the real figures.
        "portfolio_breaker_enabled": bool(
            summaries[0].get("portfolio_breaker_enabled", False)),
        "portfolio_max_drawdown_pct": summaries[0].get(
            "portfolio_max_drawdown_pct"),
        "portfolio_breaker_triggered": any(
            s.get("portfolio_breaker_triggered", False) for s in summaries),
        "portfolio_breaker_triggered_at": min(
            (s["portfolio_breaker_triggered_at"] for s in summaries
             if s.get("portfolio_breaker_triggered_at")), default=None),
        "portfolio_peak_equity_usdt": None,
        "portfolio_drawdown_pct": None,
        "portfolio_worst_drawdown_pct": None,
        # VWAP filter state from the runs; blocked BUYs sum.
        "vwap_enabled": bool(summaries[0].get("vwap_enabled", False)),
        "vwap_mode": summaries[0].get("vwap_mode", "rolling"),
        "vwap_period": summaries[0].get("vwap_period", 24),
        "vwap_side": summaries[0].get("vwap_side", "above"),
        "vwap_band_pct": summaries[0].get("vwap_band_pct", 0.0),
        "vwap_filtered_buys": sum(
            s.get("vwap_filtered_buys", 0) for s in summaries),
        # Bollinger parameters from the runs (None for other
        # strategies, whose summaries carry no such keys).
        "bollinger_period": summaries[0].get("bollinger_period"),
        "bollinger_num_std": summaries[0].get("bollinger_num_std"),
        # Ichimoku parameters likewise.
        "ichimoku_tenkan_period": summaries[0].get(
            "ichimoku_tenkan_period"),
        "ichimoku_kijun_period": summaries[0].get(
            "ichimoku_kijun_period"),
        "ichimoku_senkou_b_period": summaries[0].get(
            "ichimoku_senkou_b_period"),
        "ichimoku_displacement": summaries[0].get(
            "ichimoku_displacement"),
    }


def _run_joint_portfolio_backtest(cfg, symbols, interval, limit, base_url,
                                  strategy_name, alert=None, dfs=None):
    """Multi-symbol backtest with the portfolio breaker ON.

    All symbols step together candle by candle over the union of
    their timestamps (a symbol with no candle at a timestamp keeps
    its last price for marking equity and does not trade), sharing
    ONE PortfolioBreaker over the combined equity — each symbol
    still starts with the full starting balance, as in the
    independent multi-symbol run. Per candle: exits on every
    symbol first, then the breaker marks combined equity (tripping
    closes every open position at the last price and latches), then
    entries on every symbol unless halted. With a threshold that
    never trips, per-symbol results match the independent runs;
    the aggregate max drawdown is the combined equity curve's.
    """
    strat = cfg["strategy"]
    risk = cfg["risk"]
    start_balance = float(cfg["account"]["starting_balance_usdt"])
    fee = validate_fee_pct(risk.get("fee_pct", 0.1)) / 100.0
    pos_pct = min(max(float(risk["position_size_pct"]) / 100.0, 0.0), 1.0)
    sl_pct = float(strat["stop_loss_pct"]) / 100.0
    tp_pct = float(strat["take_profit_pct"]) / 100.0
    trailing_pct = float(strat.get("trailing_stop_pct", 0.0))
    activation_pct = float(strat.get("trailing_activation_pct", 2.0))
    atr_cfg = strat.get("atr", {}) or {}
    atr_enabled = bool(atr_cfg.get("enabled", False))
    atr_period = int(atr_cfg.get("period", 14))
    atr_sl_mult = float(atr_cfg.get("stop_mult", 2.0))
    atr_tp_mult = float(atr_cfg.get("take_profit_mult", 3.0))
    sizing_cfg = risk.get("dynamic_sizing", {}) or {}
    sizing_enabled = bool(sizing_cfg.get("enabled", False)) \
        and strategy_name not in _ENGINE_STRATEGIES
    sizing_risk_pct = float(sizing_cfg.get("risk_pct", 0.2))
    sizing_min_pct = float(sizing_cfg.get("min_position_pct", 2.0))
    sizing_max_pct = float(sizing_cfg.get("max_position_pct", 25.0))
    max_daily_loss = float(risk["max_daily_loss_pct"]) / 100.0 \
        * start_balance
    grid_cfg = strat.get("grid", {}) or {}
    grid_levels_n = int(grid_cfg.get("levels", 10))
    grid_spacing = float(grid_cfg.get("spacing_pct", 1.0))
    grid_capital_pct = float(grid_cfg.get("capital_per_grid_pct", 10.0))
    (dca_interval, dca_amount_pct, dca_tp_pct,
     dca_max_buys) = dca_params(cfg)
    if strategy_name not in _ENGINE_STRATEGIES:
        validate_fixed_exit_pcts(strat["stop_loss_pct"],
                                 strat["take_profit_pct"])
    dca_amount = start_balance * dca_amount_pct / 100.0

    states = {}
    all_ts = set()
    for symbol in symbols:
        if dfs is not None and symbol in dfs:
            df = dfs[symbol].copy()
        else:
            raw = get_klines(symbol, interval, limit=limit,
                             base_url=base_url)
            df = drop_forming_candle(klines_to_df(raw))
        df, warmup = _apply_strategy(df, cfg, strategy_name)
        if len(df) <= warmup:
            raise ValueError(
                f"not enough candles for {symbol}: {len(df)} fetched, "
                f"but the {strategy_name} indicators need {warmup} "
                f"warm-up candles before the first signal (fetch more "
                f"with --limit, or use a symbol with more history)")
        df = df.iloc[warmup:]
        rows = {ts: row for ts, row in df.iterrows()}
        all_ts.update(rows)
        state = {
            "df": df, "rows": rows, "cash": start_balance, "qty": 0.0,
            "entry_price": 0.0, "peak_price": 0.0, "atr_at_entry": None,
            "entry_time": None, "trades": [], "equity_curve": [],
            "daily_pnl": {}, "last_price": None, "slots": None,
            "buy_levels": None,
            # DCA stack state (unused by the other strategies).
            "spent": 0.0, "buys_in_cycle": 0, "cycle_start": None,
            "total_buys": 0, "candle_idx": 0,
        }
        if strategy_name == "grid":
            anchor = float(df["close"].iloc[0])
            state["anchor"] = anchor
            state["buy_levels"] = grid_levels(
                anchor, grid_levels_n, grid_spacing)
            state["slots"] = [None] * len(state["buy_levels"])
        states[symbol] = state

    breaker = portfolio_breaker_from_config(
        cfg, start_balance * len(symbols))
    combined_curve = []

    def day_key(ts):
        return ts.date().isoformat()

    def holdings_qty(state):
        if strategy_name == "grid":
            return sum(s["qty"] for s in state["slots"] if s is not None)
        return state["qty"]

    def equity_of(state):
        price = state["last_price"]
        if price is None:
            return state["cash"]
        return state["cash"] + holdings_qty(state) * price

    def close_signal_position(symbol, state, ts, price, reason):
        proceeds = state["qty"] * price * (1 - fee)
        pnl = proceeds - state["qty"] * state["entry_price"] * (1 + fee)
        state["cash"] += proceeds
        state["trades"].append({
            "entry_time": state["entry_time"].isoformat(),
            "exit_time": ts.isoformat(), "exit_price": round(price, 2),
            "entry_price": round(state["entry_price"], 2),
            "qty": round(state["qty"], 6),
            "pnl_usdt": round(pnl, 2), "reason": reason})
        if alert is not None:
            alert(build_alert("exit", symbol, mode="backtest",
                              side="SELL", price=price, qty=state["qty"],
                              reason=reason, pnl_usdt=pnl,
                              cash_usdt=state["cash"], timestamp=ts))
        state["daily_pnl"][day_key(ts)] = state["daily_pnl"].get(
            day_key(ts), 0.0) + pnl
        state["qty"] = 0.0
        state["entry_price"] = 0.0
        state["peak_price"] = 0.0
        state["entry_time"] = None
        state["atr_at_entry"] = None

    def close_grid_lot(symbol, state, ts, price, slot, reason):
        proceeds = slot["qty"] * price * (1 - fee)
        pnl = proceeds - slot["qty"] * slot["entry_price"] * (1 + fee)
        state["cash"] += proceeds
        state["trades"].append({
            "entry_time": slot["entry_time"].isoformat(),
            "exit_time": ts.isoformat(), "exit_price": round(price, 2),
            "entry_price": round(slot["entry_price"], 2),
            "qty": round(slot["qty"], 6),
            "pnl_usdt": round(pnl, 2), "reason": reason})
        if alert is not None:
            alert(build_alert("exit", symbol, mode="backtest",
                              side="SELL", price=price, qty=slot["qty"],
                              reason=reason, pnl_usdt=pnl,
                              cash_usdt=state["cash"], timestamp=ts))
        state["daily_pnl"][day_key(ts)] = state["daily_pnl"].get(
            day_key(ts), 0.0) + pnl

    def close_dca_stack(symbol, state, ts, price, reason):
        proceeds = state["qty"] * price * (1 - fee)
        pnl = proceeds - state["spent"]
        state["cash"] += proceeds
        state["trades"].append({
            "entry_time": state["cycle_start"].isoformat(),
            "exit_time": ts.isoformat(), "exit_price": round(price, 2),
            "entry_price": round(state["spent"] / state["qty"], 2),
            "qty": round(state["qty"], 6),
            "pnl_usdt": round(pnl, 2), "reason": reason})
        if alert is not None:
            alert(build_alert("exit", symbol, mode="backtest",
                              side="SELL", price=price, qty=state["qty"],
                              reason=reason, pnl_usdt=pnl,
                              cash_usdt=state["cash"], timestamp=ts))
        state["daily_pnl"][day_key(ts)] = state["daily_pnl"].get(
            day_key(ts), 0.0) + pnl
        state["qty"] = 0.0
        state["spent"] = 0.0
        state["buys_in_cycle"] = 0
        state["cycle_start"] = None

    for ts in sorted(all_ts):
        present = {}
        for symbol in symbols:
            row = states[symbol]["rows"].get(ts)
            if row is not None:
                present[symbol] = row
                states[symbol]["last_price"] = float(row["close"])

        # Phase 1: exits on every symbol with a candle here.
        for symbol, row in present.items():
            state = states[symbol]
            price = float(row["close"])
            if strategy_name == "grid":
                high = float(row["high"])
                for i, slot in enumerate(state["slots"]):
                    if slot is not None and high >= slot["sell"]:
                        close_grid_lot(symbol, state, ts, slot["sell"],
                                       slot, "grid-sell")
                        state["slots"][i] = None
            elif strategy_name == "dca" and state["qty"] > 0:
                tp_level = dca_take_profit_level(
                    state["spent"] / state["qty"], dca_tp_pct)
                if tp_level is not None \
                        and float(row["high"]) >= tp_level:
                    close_dca_stack(symbol, state, ts, tp_level,
                                    "dca-take-profit")
            elif state["qty"] > 0:
                state["peak_price"] = max(state["peak_price"],
                                          float(row["high"]))
                trail = trailing_stop_level(
                    state["entry_price"], state["peak_price"],
                    trailing_pct, activation_pct)
                sl_price, tp_price = (None, None)
                if atr_enabled:
                    sl_price, tp_price = atr_exit_levels(
                        state["entry_price"], state["atr_at_entry"],
                        atr_sl_mult, atr_tp_mult)
                if sl_price is None:
                    sl_price = state["entry_price"] * (1 - sl_pct)
                if tp_price is None:
                    tp_price = state["entry_price"] * (1 + tp_pct)
                exit_price, reason = None, None
                if float(row["low"]) <= sl_price:
                    exit_price, reason = sl_price, "stop-loss"
                elif trail is not None and float(row["low"]) <= trail:
                    exit_price, reason = trail, "trailing-stop"
                elif float(row["high"]) >= tp_price:
                    exit_price, reason = tp_price, "take-profit"
                elif row["signal"] == "SELL":
                    exit_price, reason = price, "signal"
                if exit_price is not None:
                    close_signal_position(symbol, state, ts,
                                          exit_price, reason)

        # Phase 2: the breaker marks COMBINED equity; tripping
        # closes every open position on every symbol at its last
        # price and latches the halt for the rest of the run.
        combined = sum(equity_of(states[s]) for s in symbols)
        if breaker.update(combined, ts):
            if alert is not None:
                alert(build_alert(
                    "halt", "ALL", mode="backtest", side="BUY",
                    reason="portfolio-drawdown",
                    cash_usdt=sum(states[s]["cash"] for s in symbols),
                    timestamp=ts,
                    extra={"drawdown_pct": round(
                               breaker.current_drawdown_pct, 4),
                           "peak_equity_usdt": round(
                               breaker.peak_equity, 2),
                           "symbols": list(symbols)}))
            for symbol in symbols:
                state = states[symbol]
                price = state["last_price"]
                if price is None:
                    continue
                if strategy_name == "grid":
                    for i, slot in enumerate(state["slots"]):
                        if slot is not None:
                            close_grid_lot(symbol, state, ts, price,
                                           slot, "portfolio-breaker")
                            state["slots"][i] = None
                elif strategy_name == "dca" and state["qty"] > 0:
                    close_dca_stack(symbol, state, ts, price,
                                    "portfolio-breaker")
                elif state["qty"] > 0:
                    close_signal_position(symbol, state, ts, price,
                                          "portfolio-breaker")

        # Phase 3: entries, unless the breaker has latched.
        for symbol, row in present.items():
            state = states[symbol]
            price = float(row["close"])
            if strategy_name == "grid":
                low = float(row["low"])
                halted_day = _daily_loss_halted(
                    state["daily_pnl"], day_key(ts), max_daily_loss)
                halt_alerted = False
                capital = start_balance * grid_capital_pct / 100.0
                for i, (buy_level, sell_level) in enumerate(
                        state["buy_levels"]):
                    if state["slots"][i] is not None or low > buy_level:
                        continue
                    if breaker.halted or halted_day:
                        if alert is not None and not halt_alerted:
                            alert(build_alert(
                                "halt", symbol, mode="backtest",
                                side="BUY", price=price,
                                reason=("portfolio-drawdown"
                                        if breaker.halted
                                        else "max-daily-loss"),
                                cash_usdt=state["cash"], timestamp=ts))
                            halt_alerted = True
                        continue
                    if capital <= 0 or state["cash"] < capital:
                        continue
                    buy_qty = capital / (buy_level * (1 + fee))
                    state["cash"] -= capital
                    state["slots"][i] = {
                        "entry_price": buy_level, "sell": sell_level,
                        "qty": buy_qty, "entry_time": ts}
                    if alert is not None:
                        alert(build_alert(
                            "entry", symbol, mode="backtest", side="BUY",
                            price=buy_level, qty=buy_qty,
                            reason="grid-buy", cash_usdt=state["cash"],
                            timestamp=ts))
            elif strategy_name == "dca":
                if state["candle_idx"] % dca_interval == 0:
                    halted_day = _daily_loss_halted(
                        state["daily_pnl"], day_key(ts),
                        max_daily_loss)
                    capped = (dca_max_buys > 0
                              and state["buys_in_cycle"] >= dca_max_buys)
                    if breaker.halted or halted_day:
                        if alert is not None:
                            alert(build_alert(
                                "halt", symbol, mode="backtest",
                                side="BUY", price=price,
                                reason=("portfolio-drawdown"
                                        if breaker.halted
                                        else "max-daily-loss"),
                                cash_usdt=state["cash"], timestamp=ts))
                    elif not capped and state["cash"] > 0 and price > 0:
                        spend = min(dca_amount, state["cash"])
                        buy_qty = spend / (price * (1 + fee))
                        state["cash"] -= spend
                        if state["qty"] == 0:
                            state["cycle_start"] = ts
                        state["qty"] += buy_qty
                        state["spent"] += spend
                        state["buys_in_cycle"] += 1
                        state["total_buys"] += 1
                        if alert is not None:
                            alert(build_alert(
                                "entry", symbol, mode="backtest",
                                side="BUY", price=price, qty=buy_qty,
                                reason="dca-buy",
                                cash_usdt=state["cash"], timestamp=ts))
            elif state["qty"] == 0 and row["signal"] == "BUY":
                halted_day = _daily_loss_halted(
                    state["daily_pnl"], day_key(ts), max_daily_loss)
                spend = state["cash"] * pos_pct
                if sizing_enabled and "atr" in state["df"].columns:
                    try:
                        atr_now = float(row["atr"])
                    except (TypeError, ValueError):
                        atr_now = None
                    fraction = risk_based_position_fraction(
                        price, atr_now, sizing_risk_pct, atr_sl_mult,
                        sizing_min_pct, sizing_max_pct)
                    if fraction is not None:
                        spend = state["cash"] * fraction
                if breaker.halted or halted_day:
                    if alert is not None:
                        alert(build_alert(
                            "halt", symbol, mode="backtest", side="BUY",
                            price=price,
                            reason=("portfolio-drawdown"
                                    if breaker.halted
                                    else "max-daily-loss"),
                            cash_usdt=state["cash"], timestamp=ts))
                elif spend > 0:
                    buy_qty = spend / (price * (1 + fee))
                    state["cash"] -= spend
                    state["qty"] = buy_qty
                    state["entry_price"] = price
                    state["peak_price"] = price
                    state["atr_at_entry"] = None
                    if atr_enabled and "atr" in state["df"].columns:
                        try:
                            state["atr_at_entry"] = float(row["atr"])
                        except (TypeError, ValueError):
                            state["atr_at_entry"] = None
                    state["entry_time"] = ts
                    if alert is not None:
                        alert(build_alert(
                            "entry", symbol, mode="backtest", side="BUY",
                            price=price, qty=buy_qty, reason="signal",
                            cash_usdt=state["cash"], timestamp=ts))

        for symbol in present:
            states[symbol]["candle_idx"] += 1
        for symbol in symbols:
            states[symbol]["equity_curve"].append(
                equity_of(states[symbol]))
        combined_curve.append(
            sum(equity_of(states[s]) for s in symbols))

    # Close anything still open at each symbol's last close.
    results = []
    for symbol in symbols:
        state = states[symbol]
        df = state["df"]
        last_ts = df.index[-1]
        last_price = float(df["close"].iloc[-1])
        if strategy_name == "grid":
            for i, slot in enumerate(state["slots"]):
                if slot is not None:
                    close_grid_lot(symbol, state, last_ts, last_price,
                                   slot, "close-at-end")
                    state["slots"][i] = None
        elif strategy_name == "dca" and state["qty"] > 0:
            close_dca_stack(symbol, state, last_ts, last_price,
                            "close-at-end")
        elif state["qty"] > 0:
            close_signal_position(symbol, state, last_ts, last_price,
                                  "close-at-end")
        state["equity_curve"].append(state["cash"])
        closed = state["trades"]
        wins = [t for t in closed if t["pnl_usdt"] > 0]
        losses = [t for t in closed if t["pnl_usdt"] <= 0]
        equity = pd.Series(state["equity_curve"])
        peak = equity.cummax()
        max_dd = float(((equity - peak)
                        / peak.replace(0, float("nan"))).min() * 100.0)
        first_close = float(df["close"].iloc[0])
        summary = {
            "strategy": strategy_name,
            "symbol": symbol,
            "interval": interval,
            "candles": int(len(df)),
            "period_start": df.index[0].isoformat(),
            "period_end": df.index[-1].isoformat(),
            "trailing_stop_pct": (
                0.0 if strategy_name in _ENGINE_STRATEGIES
                else trailing_pct),
            "trailing_activation_pct": activation_pct,
            "atr_enabled": atr_enabled
            and strategy_name not in _ENGINE_STRATEGIES,
            "atr_period": atr_period,
            "atr_stop_mult": atr_sl_mult,
            "atr_take_profit_mult": atr_tp_mult,
            "dynamic_sizing_enabled": sizing_enabled,
            "sizing_risk_pct": (sizing_risk_pct
                                if strategy_name
                                not in _ENGINE_STRATEGIES else 0.0),
            "sizing_min_position_pct": (
                sizing_min_pct
                if strategy_name not in _ENGINE_STRATEGIES else 0.0),
            "sizing_max_position_pct": (
                sizing_max_pct
                if strategy_name not in _ENGINE_STRATEGIES else 0.0),
            **breaker.summary_fields(),
            **_vwap_summary_fields(cfg, strategy_name, df),
            "starting_balance_usdt": start_balance,
            "final_balance_usdt": round(state["cash"], 2),
            "total_return_pct": round(
                (state["cash"] / start_balance - 1.0) * 100.0, 2),
            "buy_and_hold_pct": round(
                (last_price / first_close - 1.0) * 100.0, 2),
            "trades": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(
                100.0 * len(wins) / len(closed), 2) if closed else 0.0,
            "max_drawdown_pct": round(max_dd, 2)
            if pd.notna(max_dd) else 0.0,
            "total_pnl_usdt": round(state["cash"] - start_balance, 2),
        }
        if strategy_name == "grid":
            summary.update({
                "grid_levels": grid_levels_n,
                "grid_spacing_pct": grid_spacing,
                "grid_capital_per_grid_pct": grid_capital_pct,
                "grid_anchor_price": round(state["anchor"], 2),
            })
        if strategy_name == "bollinger":
            period, num_std = bollinger_params(cfg)
            summary.update({"bollinger_period": period,
                            "bollinger_num_std": num_std})
        if strategy_name == "ichimoku":
            tenkan, kijun, senkou_b, displacement = \
                ichimoku_params(cfg)
            summary.update({"ichimoku_tenkan_period": tenkan,
                            "ichimoku_kijun_period": kijun,
                            "ichimoku_senkou_b_period": senkou_b,
                            "ichimoku_displacement": displacement})
        if strategy_name == "dca":
            summary.update({
                "dca_interval_candles": dca_interval,
                "dca_amount_pct": dca_amount_pct,
                "dca_amount_usdt": round(dca_amount, 2),
                "dca_take_profit_pct": dca_tp_pct,
                "dca_max_buys_per_cycle": dca_max_buys,
                "dca_buys": state["total_buys"],
                "dca_cycles": len(closed),
            })
        results.append((summary, pd.DataFrame(closed)))

    combined_curve.append(sum(states[s]["cash"] for s in symbols))
    aggregate = aggregate_summaries([s for s, _ in results])
    combined = pd.Series(combined_curve)
    peak = combined.cummax()
    combined_dd = float(((combined - peak)
                         / peak.replace(0, float("nan"))).min() * 100.0)
    aggregate["max_drawdown_pct"] = round(combined_dd, 2) \
        if pd.notna(combined_dd) else 0.0
    aggregate.update(breaker.summary_fields())
    return results, aggregate


def run_multi_symbol_backtest(cfg, symbols=None, interval=None, limit=None,
                              base_url=None, strategy_name="ema", alert=None,
                              dfs=None):
    """Run one backtest per symbol; return (results, aggregate).

    ``results`` is a list of (summary, trades) in ``symbols`` order;
    ``aggregate`` is the combined view from aggregate_summaries().
    Each symbol fetches its own klines and runs with the full
    starting balance, so per-symbol numbers stay directly comparable
    with a single-symbol run. ``dfs`` optionally supplies pre-fetched
    klines per symbol (tests / callers reusing one fetch).

    With the portfolio breaker enabled and more than one symbol,
    the symbols instead step together in the joint engine
    (_run_joint_portfolio_backtest) so the breaker sees the real
    combined equity and halts every symbol at once.
    """
    interval = interval or cfg["interval"]
    limit = limit or cfg.get("limit", 1000)
    base_url = base_url or cfg.get("binance", {}).get("base_url", DEFAULT_BASE_URL)
    if symbols is None:
        symbols = resolve_symbols(cfg)
    elif isinstance(symbols, str):
        symbols = parse_symbols(symbols)
    if not symbols:
        raise ValueError(
            "run_multi_symbol_backtest needs at least one symbol "
            "(got an empty list — check the symbols passed in, or "
            "the `symbols` list in config.yaml)")
    breaker = portfolio_breaker_from_config(cfg)
    if breaker.enabled and len(symbols) > 1:
        return _run_joint_portfolio_backtest(
            cfg, symbols, interval, limit, base_url, strategy_name,
            alert=alert, dfs=dfs)
    results = []
    for symbol in symbols:
        summary, trades = run_backtest(
            cfg, symbol=symbol, interval=interval, limit=limit,
            base_url=base_url, strategy_name=strategy_name, alert=alert,
            df=(dfs[symbol].copy()
                if dfs is not None and symbol in dfs else None))
        results.append((summary, trades))
    return results, aggregate_summaries([s for s, _ in results])


def print_multi_symbol(results, aggregate):
    """Print a per-symbol table plus the combined total."""
    if not results:
        raise ValueError(
            "print_multi_symbol needs at least one result (got an "
            "empty list — no symbols were backtested)")
    summaries = [s for s, _ in results]
    first = summaries[0]
    print(f"\n===== Multi-symbol backtest [{first['strategy']}]: "
          f"{first['interval']} =====")
    print(("All symbols stepped together with the full starting "
           if aggregate.get("portfolio_breaker_enabled") else
           "Each symbol ran independently with the full starting ")
          + f"balance (${first['starting_balance_usdt']:,.2f}); the TOTAL "
          "column sums them, so it is the return on "
          f"${aggregate['starting_balance_usdt']:,.2f} combined capital.")
    print("Buy & hold (total) is the mean of the per-symbol figures; "
          "max drawdown (total) is the worst single-symbol drawdown"
          + (" — except with the portfolio breaker on, when all "
             "symbols step together and the total drawdown is the "
             "combined equity curve's."
             if aggregate.get("portfolio_breaker_enabled") else "."))
    print(f"Portfolio breaker: {_breaker_line(aggregate)}")
    print(f"VWAP filter: {_vwap_line(aggregate)}")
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
    cols = summaries + [aggregate]
    header = (f"{'Metric':<20}"
              + "".join(f"{c['symbol'] if 'symbol' in c else 'TOTAL':>17}"
                        for c in cols))
    print(header)
    print("-" * len(header))
    for label, fmt in rows:
        print(f"{label:<20}" + "".join(f"{fmt(c):>17}" for c in cols))
    best = max(summaries, key=lambda s: s["total_return_pct"])
    print(f"\nBest symbol: {best['symbol']} "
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


def _suffixed_symbol(path, symbol, strategy_name=None):
    """Insert _<symbol> (and optionally _<strategy>) before the
    extension, e.g. out.csv -> out_BTCUSDT_ema.csv."""
    base, _, ext = path.rpartition(".")
    suffix = f"_{symbol}" + (f"_{strategy_name}" if strategy_name else "")
    return f"{base}{suffix}.{ext}" if base else f"{path}{suffix}"


def apply_dynamic_sizing_overrides(cfg, enabled=None, risk_pct=None,
                                   min_position_pct=None,
                                   max_position_pct=None):
    """Apply --dynamic-sizing CLI overrides; return the config to use.

    Any sizing parameter flag implies enabling (unless an explicit
    --no-dynamic-sizing was given), mirroring the --atr flags. The
    input config is never mutated: overrides land on a deep copy.
    Shared by backtest.py and bot.py backtest.
    """
    if (enabled is None and risk_pct is None
            and min_position_pct is None and max_position_pct is None):
        return cfg
    cfg = copy.deepcopy(cfg)
    sizing_cfg = cfg.setdefault("risk", {}).setdefault(
        "dynamic_sizing", {})
    if enabled is not None:
        sizing_cfg["enabled"] = bool(enabled)
    else:
        sizing_cfg["enabled"] = True
    if risk_pct is not None:
        sizing_cfg["risk_pct"] = risk_pct
    if min_position_pct is not None:
        sizing_cfg["min_position_pct"] = min_position_pct
    if max_position_pct is not None:
        sizing_cfg["max_position_pct"] = max_position_pct
    return cfg


def add_dynamic_sizing_arguments(parser):
    """Shared --dynamic-sizing flags for backtest.py / bot.py."""
    parser.add_argument("--dynamic-sizing",
                        action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable (--dynamic-sizing) or disable "
                             "(--no-dynamic-sizing) risk-based "
                             "position sizing for this run (overrides "
                             "risk.dynamic_sizing.enabled).")
    parser.add_argument("--sizing-risk-pct", type=float, default=None,
                        help="Target risk per trade, %% of equity, "
                             "e.g. 0.2 (implies --dynamic-sizing "
                             "unless --no-dynamic-sizing is given).")
    parser.add_argument("--sizing-min-pct", type=float, default=None,
                        help="Minimum position, %% of equity, e.g. 2.0 "
                             "(implies --dynamic-sizing unless "
                             "--no-dynamic-sizing is given).")
    parser.add_argument("--sizing-max-pct", type=float, default=None,
                        help="Maximum position, %% of equity, e.g. 25.0 "
                             "(implies --dynamic-sizing unless "
                             "--no-dynamic-sizing is given).")
    return parser


def apply_vwap_overrides(cfg, enabled=None, mode=None, period=None,
                         side=None, band_pct=None):
    """Apply --vwap CLI overrides; return the config to use.

    Any parameter flag implies enabling (unless an explicit
    --no-vwap was given), mirroring the --atr flags. The input
    config is never mutated: overrides land on a deep copy.
    Values are validated by strategy.vwap_params when a signal
    strategy runs, so a bad flag fails with the same message as
    a bad config value. Shared by backtest.py and bot.py.
    """
    if (enabled is None and mode is None and period is None
            and side is None and band_pct is None):
        return cfg
    cfg = copy.deepcopy(cfg)
    vwap_cfg = cfg.setdefault("strategy", {}).setdefault("vwap", {})
    if enabled is not None:
        vwap_cfg["enabled"] = bool(enabled)
    else:
        vwap_cfg["enabled"] = True
    if mode is not None:
        vwap_cfg["mode"] = mode
    if period is not None:
        vwap_cfg["period"] = period
    if side is not None:
        vwap_cfg["side"] = side
    if band_pct is not None:
        vwap_cfg["band_pct"] = band_pct
    return cfg


def add_vwap_arguments(parser):
    """Shared --vwap flags for backtest.py / bot.py."""
    parser.add_argument("--vwap",
                        action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable (--vwap) or disable (--no-vwap) "
                             "the VWAP entry filter for this run "
                             "(overrides strategy.vwap.enabled; "
                             "EMA / RSI + MACD entries only).")
    parser.add_argument("--vwap-mode", default=None,
                        choices=["rolling", "session"],
                        help="VWAP window: rolling (last "
                             "--vwap-period candles) or session "
                             "(from each UTC day's first candle). "
                             "Implies --vwap unless --no-vwap is "
                             "given.")
    parser.add_argument("--vwap-period", type=int, default=None,
                        help="Rolling VWAP window in candles, e.g. "
                             "24 (implies --vwap unless --no-vwap "
                             "is given).")
    parser.add_argument("--vwap-side", default=None,
                        choices=["above", "below"],
                        help="Entries only at/above (default) or "
                             "at/below the VWAP (implies --vwap "
                             "unless --no-vwap is given).")
    parser.add_argument("--vwap-band-pct", type=float, default=None,
                        help="Demand the close clear the VWAP by "
                             "this %% margin, e.g. 0.5 (implies "
                             "--vwap unless --no-vwap is given).")
    return parser


def apply_portfolio_breaker_overrides(cfg, enabled=None,
                                      max_drawdown_pct=None):
    """Apply --portfolio-breaker CLI overrides; return config to use.

    A threshold flag implies enabling (unless an explicit
    --no-portfolio-breaker was given), mirroring the --atr /
    --dynamic-sizing flags. The input config is never mutated.
    Shared by backtest.py and bot.py backtest.
    """
    if enabled is None and max_drawdown_pct is None:
        return cfg
    cfg = copy.deepcopy(cfg)
    breaker_cfg = cfg.setdefault("risk", {}).setdefault(
        "portfolio_breaker", {})
    if enabled is not None:
        breaker_cfg["enabled"] = bool(enabled)
    else:
        breaker_cfg["enabled"] = True
    if max_drawdown_pct is not None:
        breaker_cfg["max_drawdown_pct"] = max_drawdown_pct
    return cfg


def add_portfolio_breaker_arguments(parser):
    """Shared --portfolio-breaker flags for backtest.py / bot.py."""
    parser.add_argument("--portfolio-breaker",
                        action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable (--portfolio-breaker) or disable "
                             "(--no-portfolio-breaker) the portfolio "
                             "max-drawdown circuit breaker for this "
                             "run (overrides "
                             "risk.portfolio_breaker.enabled).")
    parser.add_argument("--portfolio-max-drawdown-pct", type=float,
                        default=None,
                        help="Halt all symbols at this %% drawdown "
                             "from peak combined equity, e.g. 10.0 "
                             "(implies --portfolio-breaker unless "
                             "--no-portfolio-breaker is given).")
    return parser


def apply_bollinger_overrides(cfg, period=None, num_std=None):
    """Apply --bollinger-* CLI overrides; return the config to use.

    The input config is never mutated: overrides land on a deep
    copy. Shared by backtest.py and bot.py backtest. Values are
    validated by strategy.bollinger_params when the Bollinger
    variant runs, so a bad flag fails with the same message as a
    bad config value.
    """
    if period is None and num_std is None:
        return cfg
    cfg = copy.deepcopy(cfg)
    bb_cfg = cfg.setdefault("strategy", {}).setdefault("bollinger", {})
    if period is not None:
        bb_cfg["period"] = period
    if num_std is not None:
        bb_cfg["num_std"] = num_std
    return cfg


def add_bollinger_arguments(parser):
    """Shared --bollinger-* flags for backtest.py / bot.py."""
    parser.add_argument("--bollinger-period", type=int, default=None,
                        help="Bollinger SMA window in candles, e.g. "
                             "20 (overrides strategy.bollinger.period; "
                             "only affects --strategy bollinger / "
                             "--compare).")
    parser.add_argument("--bollinger-num-std", type=float, default=None,
                        help="Bollinger band width in standard "
                             "deviations, e.g. 2.0 (overrides "
                             "strategy.bollinger.num_std).")
    return parser


def apply_ichimoku_overrides(cfg, tenkan_period=None,
                             kijun_period=None,
                             senkou_b_period=None,
                             displacement=None):
    """Apply --ichimoku-* CLI overrides; return the config to use.

    The input config is never mutated: overrides land on a deep
    copy. Shared by backtest.py and bot.py backtest. Values are
    validated by strategy.ichimoku_params when the Ichimoku
    variant runs, so a bad flag fails with the same message as
    a bad config value.
    """
    if (tenkan_period is None and kijun_period is None
            and senkou_b_period is None and displacement is None):
        return cfg
    cfg = copy.deepcopy(cfg)
    ichi_cfg = cfg.setdefault("strategy", {}).setdefault(
        "ichimoku", {})
    if tenkan_period is not None:
        ichi_cfg["tenkan_period"] = tenkan_period
    if kijun_period is not None:
        ichi_cfg["kijun_period"] = kijun_period
    if senkou_b_period is not None:
        ichi_cfg["senkou_b_period"] = senkou_b_period
    if displacement is not None:
        ichi_cfg["displacement"] = displacement
    return cfg


def add_ichimoku_arguments(parser):
    """Shared --ichimoku-* flags for backtest.py / bot.py."""
    parser.add_argument("--ichimoku-tenkan-period", type=int,
                        default=None,
                        help="Ichimoku Tenkan-sen window in "
                             "candles, e.g. 9 (overrides "
                             "strategy.ichimoku.tenkan_period; "
                             "only affects --strategy ichimoku / "
                             "--compare).")
    parser.add_argument("--ichimoku-kijun-period", type=int,
                        default=None,
                        help="Ichimoku Kijun-sen window in "
                             "candles, e.g. 26 (overrides "
                             "strategy.ichimoku.kijun_period).")
    parser.add_argument("--ichimoku-senkou-b-period", type=int,
                        default=None,
                        help="Ichimoku Senkou Span B window in "
                             "candles, e.g. 52 (overrides "
                             "strategy.ichimoku.senkou_b_period).")
    parser.add_argument("--ichimoku-displacement", type=int,
                        default=None,
                        help="Ichimoku displacement in candles, "
                             "e.g. 26: Senkou spans are plotted "
                             "this far forward, Chikou this far "
                             "back (overrides "
                             "strategy.ichimoku.displacement).")
    return parser


def apply_dca_overrides(cfg, interval_candles=None, amount_pct=None,
                        take_profit_pct=None):
    """Apply --dca-* CLI overrides; return the config to use.

    The input config is never mutated: overrides land on a deep
    copy. Shared by backtest.py and bot.py backtest. Values are
    validated by strategy.dca_params when the DCA engine runs, so
    a bad flag fails with the same message as a bad config value.
    """
    if (interval_candles is None and amount_pct is None
            and take_profit_pct is None):
        return cfg
    cfg = copy.deepcopy(cfg)
    dca_cfg = cfg.setdefault("strategy", {}).setdefault("dca", {})
    if interval_candles is not None:
        dca_cfg["interval_candles"] = interval_candles
    if amount_pct is not None:
        dca_cfg["amount_pct"] = amount_pct
    if take_profit_pct is not None:
        dca_cfg["take_profit_pct"] = take_profit_pct
    return cfg


def add_dca_arguments(parser):
    """Shared --dca-* flags for backtest.py / bot.py."""
    parser.add_argument("--dca-interval-candles", type=int, default=None,
                        help="DCA: buy every N candles, e.g. 24 "
                             "(overrides strategy.dca.interval_candles; "
                             "only affects --strategy dca / --compare).")
    parser.add_argument("--dca-amount-pct", type=float, default=None,
                        help="DCA: %% of the starting balance spent "
                             "per buy, e.g. 2.0 (overrides "
                             "strategy.dca.amount_pct).")
    parser.add_argument("--dca-take-profit-pct", type=float, default=None,
                        help="DCA: sell the stack this %% above its "
                             "blended average cost, e.g. 10.0; 0 "
                             "disables it (overrides "
                             "strategy.dca.take_profit_pct).")
    return parser


def main():
    parser = argparse.ArgumentParser(
        description="Backtest the EMA+RSI, RSI+MACD, Bollinger, "
                    "Ichimoku, grid and DCA strategies.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", default=None,
                        help="Single symbol (default: config symbol).")
    parser.add_argument("--symbols", default=None,
                        help="Comma-separated symbols to backtest, e.g. "
                             "BTCUSDT,ETHUSDT,SOLUSDT (overrides --symbol "
                             "and config symbols).")
    parser.add_argument("--interval", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strategy", default="ema", choices=STRATEGIES,
                        help="Which variant to run (default: ema).")
    parser.add_argument("--compare", action="store_true",
                        help="Run all variants on the same klines and "
                             "print a side-by-side comparison "
                             "(per symbol when --symbols is given).")
    parser.add_argument("--no-trailing-stop", action="store_true",
                        help="Disable the trailing stop for this run "
                             "(compare with/without on the same data).")
    parser.add_argument("--atr", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable (--atr) or disable (--no-atr) the "
                             "ATR-based stop-loss / take-profit for this "
                             "run (overrides strategy.atr.enabled).")
    parser.add_argument("--atr-stop-mult", type=float, default=None,
                        help="ATR stop multiple for this run, e.g. 2.0 "
                             "(implies --atr unless --no-atr is given).")
    parser.add_argument("--atr-take-profit-mult", type=float, default=None,
                        help="ATR take-profit multiple for this run, "
                             "e.g. 3.0 (implies --atr unless --no-atr is "
                             "given).")
    add_dynamic_sizing_arguments(parser)
    add_vwap_arguments(parser)
    add_portfolio_breaker_arguments(parser)
    add_dca_arguments(parser)
    add_bollinger_arguments(parser)
    add_ichimoku_arguments(parser)
    parser.add_argument("--alerts", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Emit trade alerts (JSON lines to stdout + "
                             "alerts.log) for this backtest; --no-alerts "
                             "silences them (default: off for backtests).")
    parser.add_argument("--save-trades", default=None,
                        help="Optional CSV path to save the trade list "
                             "(one file per symbol / variant).")
    parser.add_argument("--save-summary", default=None,
                        help="Optional JSON path to save the summary "
                             "(one file per symbol / variant).")
    args = parser.parse_args()

    cfg = load_config(args.config)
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
    # Backtests only emit alerts with --alerts (their tables stay clean
    # otherwise); the config switch does not turn them on here.
    alert_cb = None
    if args.alerts:
        alert_cb = AlertSink(cfg, enabled=True).emit
    if args.compare:
        for symbol in symbols:
            results = compare_backtests(cfg, symbol=symbol,
                                        interval=args.interval,
                                        limit=args.limit, alert=alert_cb)
            print_comparison(results)
            for summary, trades in results:
                if args.save_trades is not None and not trades.empty:
                    # One symbol keeps the old names (trades_ema.csv);
                    # several symbols get the symbol in the name.
                    if len(symbols) == 1:
                        path = _suffixed(args.save_trades,
                                         summary["strategy"])
                    else:
                        path = _suffixed_symbol(args.save_trades, symbol,
                                                summary["strategy"])
                    trades.to_csv(path, index=False)
                    print(f"Trades ({symbol}, {summary['strategy']}) "
                          f"saved to {path}")
                if args.save_summary is not None:
                    if len(symbols) == 1:
                        path = _suffixed(args.save_summary,
                                         summary["strategy"])
                    else:
                        path = _suffixed_symbol(args.save_summary, symbol,
                                                summary["strategy"])
                    with open(path, "w", encoding="utf-8") as fh:
                        json.dump(summary, fh, indent=2)
                    print(f"Summary ({symbol}, {summary['strategy']}) "
                          f"saved to {path}")
        return

    if len(symbols) > 1:
        results, aggregate = run_multi_symbol_backtest(
            cfg, symbols=symbols, interval=args.interval, limit=args.limit,
            strategy_name=args.strategy, alert=alert_cb)
        print_multi_symbol(results, aggregate)
        for summary, trades in results:
            if args.save_trades is not None and not trades.empty:
                path = _suffixed_symbol(args.save_trades, summary["symbol"],
                                        summary["strategy"])
                trades.to_csv(path, index=False)
                print(f"Trades ({summary['symbol']}) saved to {path}")
            if args.save_summary is not None:
                path = _suffixed_symbol(args.save_summary, summary["symbol"],
                                        summary["strategy"])
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(summary, fh, indent=2)
                print(f"Summary ({summary['symbol']}) saved to {path}")
        if args.save_summary is not None:
            path = _suffixed(args.save_summary, "multi")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(aggregate, fh, indent=2)
            print(f"Aggregate summary saved to {path}")
        return

    summary, trades = run_backtest(cfg, symbol=symbols[0],
                                   interval=args.interval, limit=args.limit,
                                   strategy_name=args.strategy, alert=alert_cb)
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
