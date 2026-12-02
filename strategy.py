"""Strategy: EMA fast/slow crossover with an RSI filter (long-only, spot).

Rules
-----
BUY  when the fast EMA crosses above the slow EMA AND the RSI is below
     the overbought level (i.e. the move is not already exhausted).
SELL when the fast EMA crosses back below the slow EMA.
Exits also happen on stop-loss / take-profit (handled by the caller).

All functions here are pure: they take a DataFrame and return signals,
so the same code drives the backtester, paper trading and live trading.
"""

import pandas as pd


def compute_rsi(close, period=14):
    """RSI using Wilder's smoothing (exponential moving averages)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Flat market (no gains and no losses) -> neutral 50.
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


def latest_signal(df):
    """Return the signal of the most recent *closed* candle.

    The last row of a live kline fetch is the still-forming candle, so
    callers should pass a frame that already excludes it (or accept
    that the value may repaint). Returns 'BUY', 'SELL' or 'HOLD'.
    """
    if df.empty or "signal" not in df.columns:
        return "HOLD"
    return str(df["signal"].iloc[-1])
