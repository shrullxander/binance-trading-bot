"""Public market-data helpers (no API keys needed).

Uses Binance's public market-data endpoint (data-api.binance.vision),
which serves klines and ticker prices without authentication. The main
api.binance.com host is geo-restricted in some regions, so the public
data endpoint is the default here. Any other Binance-compatible base
URL can be passed in (e.g. https://api.binance.us).
"""

import requests

DEFAULT_BASE_URL = "https://data-api.binance.vision"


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
