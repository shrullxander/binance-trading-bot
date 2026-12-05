"""Public market-data helpers (no API keys needed).

Uses Binance's public market-data endpoint (data-api.binance.vision),
which serves klines and ticker prices without authentication. The main
api.binance.com host is geo-restricted in some regions, so the public
data endpoint is the default here. Any other Binance-compatible base
URL can be passed in (e.g. https://api.binance.us).
"""

from datetime import datetime, timezone

import requests

DEFAULT_BASE_URL = "https://data-api.binance.vision"


def drop_forming_candle(df):
    """Drop the last row when it is the still-forming candle.

    Binance's klines endpoint returns the current interval's candle
    as the last row, with a close_time still in the future and a
    close price that keeps moving. Treating it as a closed candle
    (the backtester used to do exactly that) lets a half-formed
    price decide the final exit and the buy-and-hold figure, and it
    disagrees with paper/live mode, which already skip it
    (``df.iloc[:-1]``). Only drops when the last close_time is in
    the future — a fully historical frame is returned untouched —
    so callers that pass in their own closed candles are unaffected.
    """
    import pandas as pd

    if df.empty or "close_time" not in df.columns:
        return df
    last_close = pd.to_datetime(df["close_time"].iloc[-1], utc=True)
    if last_close > datetime.now(timezone.utc):
        return df.iloc[:-1]
    return df


def get_klines(symbol, interval, limit=1000, base_url=DEFAULT_BASE_URL):
    """Fetch raw kline/candlestick data from the public endpoint.

    Returns the raw JSON list, each item:
    [open_time, open, high, low, close, volume, close_time,
     quote_volume, trades, taker_buy_base, taker_buy_quote, ignore]
    """
    url = f"{base_url.rstrip('/')}/api/v3/klines"
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_price(symbol, base_url=DEFAULT_BASE_URL):
    """Fetch the latest price for a symbol from the public endpoint."""
    url = f"{base_url.rstrip('/')}/api/v3/ticker/price"
    params = {"symbol": symbol.upper()}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    return float(resp.json()["price"])


def klines_to_df(raw_klines):
    """Convert raw kline JSON into a pandas DataFrame with a datetime index."""
    import pandas as pd

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw_klines, columns=cols)
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df = df.set_index("open_time").sort_index()
    return df
