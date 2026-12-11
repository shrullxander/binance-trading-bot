"""Strategies (long-only, spot). Pure functions: they take a DataFrame
and return signals, so the same code drives the backtester, paper
trading and live trading.

1. EMA (default): fast/slow EMA crossover with an RSI filter.
   BUY  when the fast EMA crosses above the slow EMA AND the RSI is below
        the overbought level (i.e. the move is not already exhausted).
   SELL when the fast EMA crosses back below the slow EMA.

2. RSI + MACD: MACD crossover confirmed by RSI.
   BUY  when MACD crosses above its signal line AND RSI is inside the
        oversold..overbought band (momentum turning up, with room to run
        and not in freefall).
   SELL when MACD crosses back below its signal line OR RSI reaches the
        overbought level (momentum exhausted).

3. Grid (see ``grid_levels``; the engine lives in
   backtest.run_grid_backtest): buy the dip in fixed steps.
   ``levels // 2`` buy levels sit below the anchor price (the first
   candle's close), spaced ``spacing_pct`` apart; each filled level
   sells one spacing above its buy level. No indicators, no signals
   — the grid trades every touch of a level.

Exits also happen on stop-loss / take-profit (handled by the caller),
or on the trailing stop: once the price has risen ``activation_pct``
above the entry, the stop trails the highest price since entry by
``trailing_stop_pct`` (see ``trailing_stop_level``).

ATR exits (see ``compute_atr`` / ``atr_exit_levels``): when the
``atr`` section of the config is enabled, the fixed stop-loss /
take-profit percents are replaced by levels derived from the
Average True Range frozen at entry — stop at
``entry - stop_mult * ATR`` and take-profit at
``entry + take_profit_mult * ATR`` — so the exits widen in volatile
markets and tighten in calm ones instead of using one fixed percent
for every regime. The trailing stop still applies on top, and the
exit priority stays stop-loss → trailing stop → take-profit → signal.
"""

import math

import pandas as pd


def compute_atr(high, low, close, period=14):
    """Average True Range using Wilder's smoothing.

    True range is max(high - low, |high - prev_close|,
    |low - prev_close|) per candle; ATR is its exponentially
    smoothed average (alpha = 1 / period, same convention as
    compute_rsi). The first ``period - 1`` values are NaN — the
    caller must have at least ``period`` candles of history
    (the backtester folds ``period`` into the warm-up) or treat a
    NaN ATR as "unavailable" and fall back to the fixed exits.
    """
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period,
                  adjust=False).mean()


def add_atr(df, atr_period=14):
    """Add an 'atr' column to a candle DataFrame."""
    out = df.copy()
    out["atr"] = compute_atr(out["high"], out["low"], out["close"],
                             period=atr_period)
    return out


def atr_exit_levels(entry_price, atr, stop_mult, take_profit_mult):
    """ATR-based stop-loss / take-profit prices for a long position.

    Returns (stop_price, take_profit_price): the stop sits
    ``stop_mult`` ATRs below the entry and the take-profit
    ``take_profit_mult`` ATRs above it. Returns (None, None) when
    the ATR is missing / not positive or either multiple is not
    positive — the caller then falls back to the fixed percent
    exits instead of trading on a meaningless level.
    """
    if atr is None or stop_mult is None or take_profit_mult is None:
        return None, None
    try:
        atr = float(atr)
        stop_mult = float(stop_mult)
        take_profit_mult = float(take_profit_mult)
    except (TypeError, ValueError):
        return None, None
    if (math.isnan(atr) or atr <= 0 or stop_mult <= 0
            or take_profit_mult <= 0):
        return None, None
    return (entry_price - stop_mult * atr,
            entry_price + take_profit_mult * atr)


def compute_rsi(close, period=14):
    """RSI using Wilder's smoothing (exponential moving averages)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # No losses at all (avg_loss == 0) with some gains means every move
    # was up: RSI is 100, not neutral. (Previously the 0/NaN above made
    # this case fall through to fillna(50), so the overbought filter was
    # blind during a pure rally.) Flat market (no gains AND no losses)
    # still falls through to the neutral 50 below.
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return rsi.fillna(50.0)


def add_indicators(df, ema_fast=12, ema_slow=26, rsi_period=14):
    """Add ema_fast, ema_slow and rsi columns to a candle DataFrame."""
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=ema_slow, adjust=False).mean()
    out["rsi"] = compute_rsi(out["close"], period=rsi_period)
    return out


def add_signals(df, rsi_overbought=70):
    """Add a 'signal' column: 'BUY', 'SELL' or 'HOLD' per candle.

    A BUY needs a bullish EMA crossover on this candle plus RSI below
    the overbought threshold. A SELL needs a bearish EMA crossover.
    """
    out = df.copy()
    out["signal"] = "HOLD"
    prev_fast = out["ema_fast"].shift(1)
    prev_slow = out["ema_slow"].shift(1)
    bullish_cross = (out["ema_fast"] > out["ema_slow"]) & (prev_fast <= prev_slow)
    bearish_cross = (out["ema_fast"] < out["ema_slow"]) & (prev_fast >= prev_slow)
    out.loc[bullish_cross & (out["rsi"] < rsi_overbought), "signal"] = "BUY"
    out.loc[bearish_cross, "signal"] = "SELL"
    return out


def compute_macd(close, fast=12, slow=26, signal=9):
    """MACD line, signal line and histogram.

    Returns a DataFrame with 'macd', 'macd_signal' and 'macd_hist'
    (macd - macd_signal), aligned to ``close``.
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame(
        {"macd": macd, "macd_signal": macd_signal,
         "macd_hist": macd - macd_signal}
    )


def add_rsi_macd_indicators(df, macd_fast=12, macd_slow=26, macd_signal=9,
                            rsi_period=14):
    """Add macd, macd_signal, macd_hist and rsi columns to a candle DataFrame."""
    out = df.copy()
    macd = compute_macd(out["close"], macd_fast, macd_slow, macd_signal)
    out["macd"] = macd["macd"]
    out["macd_signal"] = macd["macd_signal"]
    out["macd_hist"] = macd["macd_hist"]
    out["rsi"] = compute_rsi(out["close"], period=rsi_period)
    return out


def add_rsi_macd_signals(df, rsi_oversold=30, rsi_overbought=70):
    """Add a 'signal' column for the RSI + MACD variant.

    BUY needs a bullish MACD crossover on this candle plus RSI inside
    the (oversold, overbought) band. SELL needs a bearish MACD crossover
    or RSI at/above the overbought level.
    """
    out = df.copy()
    out["signal"] = "HOLD"
    prev_macd = out["macd"].shift(1)
    prev_sig = out["macd_signal"].shift(1)
    bullish_cross = (out["macd"] > out["macd_signal"]) & (prev_macd <= prev_sig)
    bearish_cross = (out["macd"] < out["macd_signal"]) & (prev_macd >= prev_sig)
    in_band = (out["rsi"] > rsi_oversold) & (out["rsi"] < rsi_overbought)
    out.loc[bullish_cross & in_band, "signal"] = "BUY"
    out.loc[bearish_cross | (out["rsi"] >= rsi_overbought), "signal"] = "SELL"
    return out


def trailing_stop_level(entry_price, peak_price, trailing_pct,
                        activation_pct):
    """Trailing stop price for a long position, or None if not armed.

    ``trailing_pct`` / ``activation_pct`` are percents (1.0 = 1%), as
    stored in config.yaml. The stop arms once ``peak_price`` (the
    highest price since entry) is ``activation_pct`` above the entry;
    it then sits ``trailing_pct`` below that peak, rising as the peak
    rises and never moving down. Returns None when disabled
    (``trailing_pct`` <= 0) or before activation — the caller still
    applies the fixed stop-loss in that case.
    """
    if trailing_pct <= 0:
        return None
    if peak_price < entry_price * (1.0 + activation_pct / 100.0):
        return None
    return peak_price * (1.0 - trailing_pct / 100.0)


def grid_levels(anchor_price, levels=10, spacing_pct=1.0):
    """Buy/sell level pairs of a spot grid anchored at ``anchor_price``.

    Returns ``levels // 2`` (buy_level, sell_level) pairs, lowest
    first: buy levels sit below the anchor, spaced ``spacing_pct``
    apart, and each buy level's sell level is one spacing above it
    (a lot bought at a level is sold when the price climbs one
    spacing above that level). The anchor itself is not a level —
    the grid only buys dips below where it started, never the
    opening price itself.
    """
    n_below = levels // 2
    step = spacing_pct / 100.0
    out = []
    for i in range(1, n_below + 1):
        buy = anchor_price * (1.0 - i * step)
        out.append((buy, buy * (1.0 + step)))
    return out


def latest_signal(df):
    """Return the signal of the most recent *closed* candle.

    The last row of a live kline fetch is the still-forming candle, so
    callers should pass a frame that already excludes it (or accept
    that the value may repaint). Returns 'BUY', 'SELL' or 'HOLD'.
    """
    if df.empty or "signal" not in df.columns:
        return "HOLD"
    return str(df["signal"].iloc[-1])
