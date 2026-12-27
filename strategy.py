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

4. Bollinger Bands mean reversion: buy a stretched dip only once
   it starts reverting, sell when the mean is reached.
   BUY  when the previous close was at/below the lower band
        (middle - num_std * population std of the last ``period``
        closes) and this close is back above it — the re-cross,
        not the first touch, so a falling knife that keeps
        closing under the band never buys.
   SELL when the close reaches the middle band (the SMA): the
        mean the trade bet on reverting to.
   A flat window (std 0, all bands equal) signals nothing.

5. Ichimoku Cloud (Kinko Hyo): trend-following with the cloud
   as support/resistance. Tenkan-sen is the midpoint of the
   highest high / lowest low over ``tenkan_period`` (9) candles,
   Kijun-sen the same over ``kijun_period`` (26); Senkou Span A
   is the Tenkan/Kijun midpoint and Span B the
   ``senkou_b_period`` (52) midpoint, both displaced
   ``displacement`` (26) candles FORWARD — the cloud value on a
   candle was computed ``displacement`` candles earlier, so it
   is known at that candle with no look-ahead. Chikou Span is
   the close plotted ``displacement`` candles BACK; as a
   confirmation it reads "current close above the close
   ``displacement`` candles ago".
   BUY  on a bullish Tenkan/Kijun cross, or on the close
        crossing above the cloud top while Tenkan is already
        above Kijun — either way only with the close above
        the cloud top AND Chikou confirmation, so crosses
        inside/below the cloud (the classic weak/neutral
        signals) never buy.
   SELL on a bearish Tenkan/Kijun cross, or on the close
        crossing below the cloud bottom.
   Backtest-only, like Bollinger — paper/live still run EMA.

6. DCA (see ``dca_params`` / ``dca_take_profit_level``; the engine
   lives in backtest.run_dca_backtest): dollar-cost averaging.
   Spend a fixed amount (``amount_pct`` of the starting balance)
   every ``interval_candles`` candles whatever the price, blending
   the average cost down (or up) over time; sell the whole stack
   when the price reaches ``take_profit_pct`` above that blended
   average cost, then start a fresh cycle. No indicators, no
   signals, no stop-loss — like the grid, the only other exits
   are the portfolio breaker and the close-at-end, which is
   exactly the risk: in a market that falls and stays down the
   buys keep coming until the cash (or ``max_buys_per_cycle``)
   runs out.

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

Dynamic position sizing (see ``risk_based_position_fraction``): when
``risk.dynamic_sizing`` is enabled, the fixed ``position_size_pct``
is replaced by a risk-based fraction — target risk (% of equity) /
stop distance (``stop_mult`` × ATR as a fraction of price), clamped
to a min/max position percent — so a volatile market gets a smaller
position and a calm one a larger position for the same dollar risk
if the stop is hit.

VWAP entry filter (see ``compute_vwap`` / ``vwap_entry_allowed``):
when the ``vwap`` section of the config is enabled, a BUY signal
from a signal strategy (EMA, RSI + MACD, Bollinger, Ichimoku)
only becomes an
entry when the candle's close is on the configured side of the
Volume-Weighted Average Price — by default at or above the
rolling 24-candle VWAP (a day on the default 1h interval), i.e.
the volume-weighted trend agrees with the crossover instead of
the bot buying into a volume-backed downtrend. ``mode: session``
anchors the VWAP at each UTC day's first candle (the classic
intraday VWAP) instead of a rolling window; ``side: below``
flips the test (buy only under VWAP, a mean-reversion reading);
``band_pct`` demands the close clear the VWAP by that margin.
The filter gates entries only — exits, the grid and DCA are
untouched. A candle whose VWAP is unavailable (warm-up, or zero
volume in the window) blocks the entry rather than trading
unfiltered: an enabled filter that silently passes is worse
than no filter.

Portfolio max-drawdown circuit breaker (see ``PortfolioBreaker``):
when ``risk.portfolio_breaker`` is enabled, the COMBINED equity of
every symbol is tracked against its running peak; once the drawdown
from that peak reaches ``max_drawdown_pct`` the breaker latches —
the caller closes every open position and opens no new entry on any
symbol for the rest of the run. It is a portfolio-level kill switch
on top of the per-trade exits and the per-symbol max-daily-loss
halt, which cannot see losses adding up across symbols.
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
    the ATR is missing / not positive, either multiple is not
    positive, or the stop would sit at or below zero — the caller
    then falls back to the fixed percent exits instead of trading
    on a meaningless level. That last case is real: with an ATR
    over half the entry price (a violent low-priced coin, or a big
    stop multiple), ``entry - 2 * ATR`` goes negative, and a
    negative stop-loss can never trigger — the position would ride
    with no stop protection at all while the fixed exits would
    have protected it (fixed 2026-12-12).
    """
    if atr is None or stop_mult is None or take_profit_mult is None:
        return None, None
    try:
        entry_price = float(entry_price)
        atr = float(atr)
        stop_mult = float(stop_mult)
        take_profit_mult = float(take_profit_mult)
    except (TypeError, ValueError):
        return None, None
    if (not math.isfinite(entry_price) or entry_price <= 0
            or not math.isfinite(atr) or atr <= 0
            or not math.isfinite(stop_mult) or stop_mult <= 0
            or not math.isfinite(take_profit_mult)
            or take_profit_mult <= 0):
        return None, None
    stop_price = entry_price - stop_mult * atr
    if stop_price <= 0:
        return None, None
    return (stop_price, entry_price + take_profit_mult * atr)


def validate_fixed_exit_pcts(stop_loss_pct, take_profit_pct):
    """Validated (stop_loss_pct, take_profit_pct) percents.

    The fixed exits are ``entry * (1 - sl/100)`` and
    ``entry * (1 + tp/100)``, so unusable percents invert them
    (fixed 2026-12-23): a negative stop-loss put the stop ABOVE
    the entry, so the first candle exited in profit labelled
    "stop-loss"; a negative (or zero) take-profit put the target
    at/below the entry, so the first candle exited at a loss
    labelled "take-profit"; a stop-loss of 100% or more put the
    stop at/below zero, where no candle low can ever trigger it
    — no stop protection at all while the config reported one
    (the same failure the ATR / trailing stops already guard).
    Unlike the trailing stop / DCA take-profit, 0 is NOT a
    documented "off" for these two, so it raises like the other
    unusable values: a mistyped config should fail loudly at
    startup (backtest, paper and live all call this), not trade
    inverted exits. The grid and DCA never use these percents
    and do not call this.
    """
    try:
        stop_loss_pct = float(stop_loss_pct)
        take_profit_pct = float(take_profit_pct)
    except (TypeError, ValueError):
        raise ValueError(
            f"stop_loss_pct and take_profit_pct must be numbers, "
            f"got stop_loss_pct={stop_loss_pct!r}, "
            f"take_profit_pct={take_profit_pct!r}")
    if not math.isfinite(stop_loss_pct) \
            or not 0.0 < stop_loss_pct < 100.0:
        raise ValueError(
            f"stop_loss_pct must be > 0 and < 100 (a stop at or "
            f"below zero can never trigger), got {stop_loss_pct!r}")
    if not math.isfinite(take_profit_pct) or take_profit_pct <= 0:
        raise ValueError(
            f"take_profit_pct must be positive, "
            f"got {take_profit_pct!r}")
    return stop_loss_pct, take_profit_pct


def validate_fee_pct(fee_pct):
    """Validated taker-fee percent (``risk.fee_pct``).

    Every engine applies the fee as ``qty = spend / (price *
    (1 + fee))`` on entry and ``proceeds = qty * price *
    (1 - fee)`` on exit, so an unusable percent fabricates or
    destroys money instead of charging a fee (fixed
    2026-12-27): a negative fee (``fee_pct: -10``) bought MORE
    than the spend paid for and sold for MORE than the market
    value — a backtest that prints profit from a typo — a fee
    of 100% or more made exit proceeds zero/negative (and at
    exactly -100 the entry division is by zero), and NaN/inf
    poisoned every balance it touched. 0 stays valid (a
    fee-free run is a legitimate what-if, unlike the fixed
    exits where 0 is not an "off"). Refuse the rest loudly at
    startup, in every backtest engine and in paper/live state,
    like ``validate_fixed_exit_pcts``.
    """
    try:
        fee_pct = float(fee_pct)
    except (TypeError, ValueError):
        raise ValueError(
            f"fee_pct must be a number, got {fee_pct!r}")
    if not math.isfinite(fee_pct) or not 0.0 <= fee_pct < 100.0:
        raise ValueError(
            f"fee_pct must be >= 0 and < 100 (a negative fee "
            f"fabricates profit; 100% or more makes exit "
            f"proceeds zero or negative), got {fee_pct!r}")
    return fee_pct


def risk_based_position_fraction(price, atr, risk_pct, stop_mult,
                                 min_position_pct, max_position_pct):
    """Position fraction of equity for a fixed dollar risk per trade.

    The stop sits ``stop_mult`` ATRs below the entry (the same
    distance the ATR stop-loss uses), i.e. a fraction
    ``stop_mult * atr / price`` of the position value. Sizing so
    that hitting that stop loses ``risk_pct`` of equity gives

        fraction = (risk_pct / 100) / (stop_mult * atr / price)

    clamped to [``min_position_pct``, ``max_position_pct``] percent
    of equity (and never above 100% — this is long-only spot, no
    leverage). Volatile market (big ATR) → smaller position; calm
    market → larger position, same dollar risk either way. Note
    the clamp bounds the risk too: at the max clamp in a very calm
    market the realised risk is below target, at the min clamp in
    a very volatile market it is above target.

    Returns None when any input is missing / not finite / not
    positive (or the clamps are inverted) — the caller then falls
    back to the fixed ``position_size_pct`` instead of sizing on a
    meaningless volatility reading.
    """
    if None in (price, atr, risk_pct, stop_mult,
                min_position_pct, max_position_pct):
        return None
    try:
        price = float(price)
        atr = float(atr)
        risk_pct = float(risk_pct)
        stop_mult = float(stop_mult)
        min_position_pct = float(min_position_pct)
        max_position_pct = float(max_position_pct)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in
               (price, atr, risk_pct, stop_mult,
                min_position_pct, max_position_pct)):
        return None
    if (price <= 0 or atr <= 0 or risk_pct <= 0 or stop_mult <= 0
            or min_position_pct < 0 or max_position_pct <= 0
            or min_position_pct > max_position_pct):
        return None
    stop_distance_frac = stop_mult * atr / price
    fraction = (risk_pct / 100.0) / stop_distance_frac
    fraction = max(min_position_pct / 100.0,
                   min(max_position_pct / 100.0, fraction))
    return min(fraction, 1.0)


VWAP_MODES = ("rolling", "session")
VWAP_SIDES = ("above", "below")


def compute_vwap(high, low, close, volume, period=24, mode="rolling"):
    """Volume-Weighted Average Price from candle typical prices.

    Typical price is (high + low + close) / 3, the textbook VWAP
    input. ``mode="rolling"`` averages the last ``period`` candles
    (the first ``period - 1`` values are NaN — the caller folds
    the period into the warm-up, like the ATR). ``mode="session"``
    accumulates from each UTC calendar day's first candle (the
    index must be datetimes, as klines_to_df produces; the first
    day of a fetched window may start mid-day, so its VWAP is a
    partial session) and ``period`` is ignored. Candles with
    missing or negative volume contribute nothing; a window /
    session-so-far with zero total volume gives NaN (no VWAP is
    defined), never a fabricated price.
    """
    if mode not in VWAP_MODES:
        raise ValueError(
            f"vwap mode must be one of {VWAP_MODES}, got {mode!r}")
    if isinstance(period, bool) \
            or not isinstance(period, (int, float)) \
            or int(period) != period or period < 1:
        raise ValueError(
            f"vwap period must be a positive integer, got {period!r}")
    period = int(period)
    typical = (high + low + close) / 3.0
    vol = volume.where(volume > 0, 0.0).fillna(0.0)
    pv = typical * vol
    if mode == "rolling":
        cum_pv = pv.rolling(period, min_periods=period).sum()
        cum_vol = vol.rolling(period, min_periods=period).sum()
    else:
        day = pd.Series(close.index.date, index=close.index)
        cum_pv = pv.groupby(day).cumsum()
        cum_vol = vol.groupby(day).cumsum()
    return cum_pv / cum_vol.replace(0, float("nan"))


def add_vwap(df, period=24, mode="rolling"):
    """Add a 'vwap' column to a candle DataFrame."""
    out = df.copy()
    out["vwap"] = compute_vwap(out["high"], out["low"], out["close"],
                               out["volume"], period=period, mode=mode)
    return out


def vwap_params(cfg):
    """Validated VWAP-filter parameters from ``strategy.vwap``.

    Returns (enabled, mode, period, side, band_pct). Absent
    section = disabled with the defaults (rolling 24, above,
    no band), matching the ATR / dynamic-sizing sections.
    Unusable values raise ValueError naming the key, like
    ``dca_params``: an unknown mode/side or a non-positive period
    would otherwise filter on nonsense, and a band of 100% or
    more on the ``below`` side demands a close at or below zero,
    which no candle can satisfy — the filter would silently
    block every entry forever while reporting itself as on.
    """
    section = ((cfg or {}).get("strategy", {}) or {}).get(
        "vwap", {}) or {}
    mode = section.get("mode", "rolling")
    if mode not in VWAP_MODES:
        raise ValueError(
            f"vwap mode must be one of {VWAP_MODES}, got {mode!r}")
    side = section.get("side", "above")
    if side not in VWAP_SIDES:
        raise ValueError(
            f"vwap side must be one of {VWAP_SIDES}, got {side!r}")
    period = section.get("period", 24)
    if isinstance(period, bool) \
            or not isinstance(period, (int, float)) \
            or int(period) != period or period < 1:
        raise ValueError(
            f"vwap period must be a positive integer, got {period!r}")
    try:
        band_pct = float(section.get("band_pct", 0.0))
    except (TypeError, ValueError):
        raise ValueError(
            f"vwap band_pct must be a number, "
            f"got {section.get('band_pct')!r}")
    if not math.isfinite(band_pct) or not 0.0 <= band_pct < 100.0:
        raise ValueError(
            f"vwap band_pct must be >= 0 and < 100, got {band_pct!r}")
    return (bool(section.get("enabled", False)), mode, int(period),
            side, band_pct)


def vwap_entry_allowed(price, vwap, side="above", band_pct=0.0):
    """True when ``price`` clears the VWAP filter for a long entry.

    ``side="above"`` (trend confirmation) needs
    ``price >= vwap * (1 + band_pct / 100)``; ``side="below"``
    (mean reversion) needs ``price <= vwap * (1 - band_pct /
    100)``. An unavailable VWAP (None / NaN — warm-up or a
    zero-volume window) or any unusable input returns False:
    the filter is opt-in, so failing closed (skip this entry)
    is the honest reading, unlike the ATR exits where falling
    back to the fixed levels still protects the position.
    """
    if side not in VWAP_SIDES:
        return False
    try:
        price = float(price)
        vwap = float(vwap)
        band_pct = float(band_pct)
    except (TypeError, ValueError):
        return False
    if (not math.isfinite(price) or price <= 0
            or not math.isfinite(vwap) or vwap <= 0
            or not math.isfinite(band_pct)
            or not 0.0 <= band_pct < 100.0):
        return False
    if side == "above":
        return price >= vwap * (1.0 + band_pct / 100.0)
    return price <= vwap * (1.0 - band_pct / 100.0)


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


def bollinger_params(cfg):
    """Validated Bollinger parameters from ``strategy.bollinger``.

    Returns (period, num_std). Absent section = the textbook
    defaults (20-candle SMA, 2 standard deviations). Unusable
    values raise ValueError naming the key, like ``dca_params`` /
    ``vwap_params``: a period under 2 has no dispersion to
    measure, and a non-positive ``num_std`` collapses or inverts
    the bands (lower at/above the middle), which would signal on
    nonsense instead of failing loudly.
    """
    section = ((cfg or {}).get("strategy", {}) or {}).get(
        "bollinger", {}) or {}
    period = section.get("period", 20)
    if isinstance(period, bool) \
            or not isinstance(period, (int, float)) \
            or int(period) != period or period < 2:
        raise ValueError(
            f"bollinger period must be an integer >= 2, "
            f"got {period!r}")
    try:
        num_std = float(section.get("num_std", 2.0))
    except (TypeError, ValueError):
        raise ValueError(
            f"bollinger num_std must be a number, "
            f"got {section.get('num_std')!r}")
    if not math.isfinite(num_std) or num_std <= 0:
        raise ValueError(
            f"bollinger num_std must be positive, got {num_std!r}")
    return int(period), num_std


def compute_bollinger_bands(close, period=20, num_std=2.0):
    """Bollinger Bands of ``close``: middle / upper / lower / %B.

    Middle is the ``period``-candle simple moving average; the
    bands sit ``num_std`` POPULATION standard deviations
    (ddof=0, Bollinger's original definition — pandas' rolling
    std defaults to the sample std, ddof=1, which widens the
    bands) either side of it. The first ``period - 1`` values
    are NaN (the caller folds the period into the warm-up).
    ``bb_percent_b`` is where the close sits inside the bands,
    (close - lower) / (upper - lower): 0 at the lower band,
    0.5 at the middle, 1 at the upper; NaN when the window is
    flat (zero width), never a fabricated position.
    """
    if isinstance(period, bool) \
            or not isinstance(period, (int, float)) \
            or int(period) != period or period < 2:
        raise ValueError(
            f"bollinger period must be an integer >= 2, "
            f"got {period!r}")
    try:
        num_std = float(num_std)
    except (TypeError, ValueError):
        raise ValueError(
            f"bollinger num_std must be a number, got {num_std!r}")
    if not math.isfinite(num_std) or num_std <= 0:
        raise ValueError(
            f"bollinger num_std must be positive, got {num_std!r}")
    period = int(period)
    middle = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    width = (upper - lower).replace(0, float("nan"))
    return pd.DataFrame(
        {"bb_middle": middle, "bb_upper": upper, "bb_lower": lower,
         "bb_percent_b": (close - lower) / width})


def add_bollinger_indicators(df, period=20, num_std=2.0):
    """Add bb_middle / bb_upper / bb_lower / bb_percent_b columns."""
    out = df.copy()
    bands = compute_bollinger_bands(out["close"], period, num_std)
    for col in bands.columns:
        out[col] = bands[col]
    return out


def add_bollinger_signals(df):
    """Add a 'signal' column for the Bollinger mean-reversion variant.

    BUY on the re-cross: the previous close was at/below the
    previous lower band and this close is back above the lower
    band (the dip is reverting, not still falling). SELL when
    the close reaches the middle band — the mean is reached, so
    the reversion the trade bet on is done; a BUY candle that
    jumps straight to the middle in one candle is a SELL (no
    reversion left to buy), because the SELL assignment runs
    last. Both need a non-flat window (lower strictly below
    middle): with std 0 every band equals the price and any
    one-tick uptick would otherwise read as a re-cross.
    """
    out = df.copy()
    out["signal"] = "HOLD"
    prev_close = out["close"].shift(1)
    prev_lower = out["bb_lower"].shift(1)
    prev_middle = out["bb_middle"].shift(1)
    re_cross = (
        (prev_close <= prev_lower)
        & (out["close"] > out["bb_lower"])
        & (prev_lower < prev_middle)
        & (out["bb_lower"] < out["bb_middle"]))
    mean_reached = (
        (out["close"] >= out["bb_middle"])
        & (out["bb_lower"] < out["bb_middle"]))
    out.loc[re_cross, "signal"] = "BUY"
    out.loc[mean_reached, "signal"] = "SELL"
    return out


def _validate_ichimoku_periods(tenkan_period, kijun_period,
                               senkou_b_period, displacement):
    """Validated (tenkan, kijun, senkou_b, displacement) ints.

    The windows must nest (tenkan < kijun < senkou_b): equal or
    inverted windows make the Tenkan/Kijun cross and the cloud
    meaningless — Tenkan at/above the Kijun window is no longer
    the faster line — so they raise instead of signalling on
    nonsense, like the other parameter validators here.
    """
    values = (("tenkan_period", tenkan_period, 2),
              ("kijun_period", kijun_period, 2),
              ("senkou_b_period", senkou_b_period, 2),
              ("displacement", displacement, 1))
    out = []
    for name, value, minimum in values:
        if isinstance(value, bool) \
                or not isinstance(value, (int, float)) \
                or int(value) != value or value < minimum:
            raise ValueError(
                f"ichimoku {name} must be an integer >= {minimum}, "
                f"got {value!r}")
        out.append(int(value))
    tenkan_period, kijun_period, senkou_b_period, displacement = out
    if not tenkan_period < kijun_period < senkou_b_period:
        raise ValueError(
            f"ichimoku periods must nest (tenkan_period < "
            f"kijun_period < senkou_b_period), got "
            f"{tenkan_period} / {kijun_period} / {senkou_b_period}")
    return tenkan_period, kijun_period, senkou_b_period, displacement


def ichimoku_params(cfg):
    """Validated Ichimoku parameters from ``strategy.ichimoku``.

    Returns (tenkan_period, kijun_period, senkou_b_period,
    displacement). Absent section = the textbook 9 / 26 / 52 /
    26. Unusable values raise ValueError naming the key, like
    ``bollinger_params`` / ``dca_params``.
    """
    section = ((cfg or {}).get("strategy", {}) or {}).get(
        "ichimoku", {}) or {}
    return _validate_ichimoku_periods(
        section.get("tenkan_period", 9),
        section.get("kijun_period", 26),
        section.get("senkou_b_period", 52),
        section.get("displacement", 26))


def compute_ichimoku(high, low, close, tenkan_period=9,
                     kijun_period=26, senkou_b_period=52,
                     displacement=26):
    """Ichimoku Cloud lines aligned to the candle they apply to.

    Tenkan-sen / Kijun-sen are rolling midpoints — (highest
    high + lowest low) / 2 over the last ``tenkan_period`` /
    ``kijun_period`` candles. Senkou Span A is the Tenkan/Kijun
    midpoint and Span B the ``senkou_b_period`` midpoint; both
    are shifted ``displacement`` candles forward, so the value
    on candle i was computed from data up to candle
    i - displacement and is genuinely known at candle i (the
    cloud is the one part of Ichimoku that is plotted ahead,
    which is exactly why it can act as support/resistance
    without look-ahead). ``ichimoku_cloud_top`` / ``_bottom``
    are the max/min of the two spans — the cloud's edges,
    whichever span is on top. ``ichimoku_chikou`` holds the
    current close: the Chikou Span value, which a chart plots
    ``displacement`` candles back; storing it unshifted keeps
    every column free of future data, and the confirmation
    test compares it against the close ``displacement``
    candles ago. Warm-up NaNs: Tenkan from candle
    tenkan-1, Kijun from kijun-1, the full cloud only from
    senkou_b-1+displacement (77 with the defaults) — the
    caller folds that into the warm-up.
    """
    (tenkan_period, kijun_period, senkou_b_period,
     displacement) = _validate_ichimoku_periods(
        tenkan_period, kijun_period, senkou_b_period, displacement)

    def midpoint(period):
        highest = high.rolling(period, min_periods=period).max()
        lowest = low.rolling(period, min_periods=period).min()
        return (highest + lowest) / 2.0

    tenkan = midpoint(tenkan_period)
    kijun = midpoint(kijun_period)
    senkou_a = ((tenkan + kijun) / 2.0).shift(displacement)
    senkou_b = midpoint(senkou_b_period).shift(displacement)
    return pd.DataFrame({
        "ichimoku_tenkan": tenkan,
        "ichimoku_kijun": kijun,
        "ichimoku_senkou_a": senkou_a,
        "ichimoku_senkou_b": senkou_b,
        # NaN until BOTH spans exist (a bare max/min would skip
        # the missing Span B and present Span A alone as a
        # one-edged "cloud" for displacement candles).
        "ichimoku_cloud_top": pd.concat(
            [senkou_a, senkou_b], axis=1).max(axis=1).where(
                senkou_a.notna() & senkou_b.notna()),
        "ichimoku_cloud_bottom": pd.concat(
            [senkou_a, senkou_b], axis=1).min(axis=1).where(
                senkou_a.notna() & senkou_b.notna()),
        "ichimoku_chikou": close,
    })


def add_ichimoku_indicators(df, tenkan_period=9, kijun_period=26,
                            senkou_b_period=52, displacement=26):
    """Add the ichimoku_* columns to a candle DataFrame."""
    out = df.copy()
    lines = compute_ichimoku(
        out["high"], out["low"], out["close"], tenkan_period,
        kijun_period, senkou_b_period, displacement)
    for col in lines.columns:
        out[col] = lines[col]
    return out


def add_ichimoku_signals(df, displacement=26):
    """Add a 'signal' column for the Ichimoku Cloud variant.

    BUY needs a bullish trigger — a Tenkan/Kijun cross up, or
    the close crossing above the cloud top while Tenkan is
    already above Kijun (a cloud breakout after a cross that
    happened inside the cloud) — AND both confirmations: the
    close above the cloud top (the strong-bullish location;
    crosses inside or below the cloud are the classic
    neutral/weak signals and never buy) and Chikou
    confirmation (the close above the close ``displacement``
    candles ago, i.e. the Chikou Span clear of the price it
    is plotted against). SELL on a bearish Tenkan/Kijun cross
    or the close crossing below the cloud bottom; a candle
    that somehow triggers both is a SELL, because the SELL
    assignment runs last (like the Bollinger variant). NaN
    warm-up values compare False throughout, so nothing
    signals before the cloud exists.
    """
    if isinstance(displacement, bool) \
            or not isinstance(displacement, (int, float)) \
            or int(displacement) != displacement or displacement < 1:
        raise ValueError(
            f"ichimoku displacement must be a positive integer, "
            f"got {displacement!r}")
    displacement = int(displacement)
    out = df.copy()
    out["signal"] = "HOLD"
    tenkan = out["ichimoku_tenkan"]
    kijun = out["ichimoku_kijun"]
    cloud_top = out["ichimoku_cloud_top"]
    cloud_bottom = out["ichimoku_cloud_bottom"]
    tk_cross_up = (tenkan > kijun) \
        & (tenkan.shift(1) <= kijun.shift(1))
    tk_cross_down = (tenkan < kijun) \
        & (tenkan.shift(1) >= kijun.shift(1))
    cloud_breakout = (out["close"].shift(1) <= cloud_top.shift(1)) \
        & (out["close"] > cloud_top) & (tenkan > kijun)
    cloud_breakdown = \
        (out["close"].shift(1) >= cloud_bottom.shift(1)) \
        & (out["close"] < cloud_bottom)
    chikou_ok = out["close"] > out["close"].shift(displacement)
    buy = (tk_cross_up | cloud_breakout) \
        & (out["close"] > cloud_top) & chikou_ok
    sell = tk_cross_down | cloud_breakdown
    out.loc[buy, "signal"] = "BUY"
    out.loc[sell, "signal"] = "SELL"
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

    Unusable inputs also return None (fixed 2026-12-14): a
    ``trailing_pct`` of 100 or more used to produce a stop at or
    below zero, which no candle low can ever touch — the summary
    still reported the trailing stop as on while it silently gave
    no protection at all (the same failure the ATR stop had before
    its below-zero guard). A negative ``activation_pct`` armed the
    stop before the price had risen at all, and NaN/inf prices or
    percents produced a NaN stop that likewise never triggered.
    Falling back to the fixed stop-loss is the safe reading of a
    mistyped config value, matching ``atr_exit_levels``.
    """
    try:
        entry_price = float(entry_price)
        peak_price = float(peak_price)
        trailing_pct = float(trailing_pct)
        activation_pct = float(activation_pct)
    except (TypeError, ValueError):
        return None
    if (not math.isfinite(entry_price) or entry_price <= 0
            or not math.isfinite(peak_price) or peak_price <= 0
            or not math.isfinite(trailing_pct)
            or not 0.0 < trailing_pct < 100.0
            or not math.isfinite(activation_pct)
            or activation_pct < 0):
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

    Unusable inputs raise ValueError (fixed 2026-12-15): a negative
    ``spacing_pct`` used to put the buy levels ABOVE the anchor
    with sell levels below them (every lot a guaranteed loss,
    bought above the market), a zero spacing stacked every level
    on the anchor itself (fee churn on every touch), a spacing so
    wide that ``(levels // 2) * spacing_pct >= 100`` pushed the
    deepest buy levels to zero or negative prices (a division by
    the level price, or a negative quantity), and ``levels < 2``
    silently produced no levels at all. A mistyped grid config
    should fail loudly at the start of the run, not trade nonsense
    — the same fail-loudly convention as the empty-frame and
    empty-symbol-list guards in the backtester.
    """
    try:
        anchor_price = float(anchor_price)
        spacing_pct = float(spacing_pct)
    except (TypeError, ValueError):
        raise ValueError(
            f"grid anchor_price and spacing_pct must be numbers, got "
            f"anchor_price={anchor_price!r}, "
            f"spacing_pct={spacing_pct!r}")
    if isinstance(levels, bool) or not isinstance(levels, (int, float)) \
            or int(levels) != levels or levels < 2:
        raise ValueError(
            f"grid levels must be an integer >= 2 (levels // 2 buy "
            f"levels below the anchor), got {levels!r}")
    levels = int(levels)
    if not math.isfinite(anchor_price) or anchor_price <= 0:
        raise ValueError(
            f"grid anchor_price must be positive, got {anchor_price!r}")
    if not math.isfinite(spacing_pct) or spacing_pct <= 0:
        raise ValueError(
            f"grid spacing_pct must be positive, got {spacing_pct!r}")
    if (levels // 2) * spacing_pct >= 100.0:
        raise ValueError(
            f"grid spacing_pct {spacing_pct:g} with {levels} levels "
            f"puts the deepest buy level at or below zero "
            f"({levels // 2} levels x {spacing_pct:g}% >= 100% below "
            f"the anchor) — narrow the spacing or use fewer levels")
    n_below = levels // 2
    step = spacing_pct / 100.0
    out = []
    for i in range(1, n_below + 1):
        buy = anchor_price * (1.0 - i * step)
        out.append((buy, buy * (1.0 + step)))
    return out


def dca_params(cfg):
    """Validated DCA parameters from ``strategy.dca`` in config.

    Returns (interval_candles, amount_pct, take_profit_pct,
    max_buys_per_cycle). Absent section = the defaults (buy 2% of
    the starting balance every 24 candles — daily on the default
    1h interval, so a 1000-candle backtest deploys at most ~84%
    of the balance if the take-profit never fires — sell the
    stack at +10% over the blended average cost, no per-cycle
    buy cap). Unusable values raise ValueError naming the key,
    like ``grid_levels``: a zero/negative interval would buy on
    every candle (or crash the schedule modulo), a non-positive
    amount buys nothing while reporting a strategy run, and a
    negative take-profit would sell the stack below its average
    cost on the first candle (0 disables the take-profit: pure
    accumulation until the breaker / close-at-end).
    """
    section = ((cfg or {}).get("strategy", {}) or {}).get(
        "dca", {}) or {}
    interval = section.get("interval_candles", 24)
    if isinstance(interval, bool) \
            or not isinstance(interval, (int, float)) \
            or int(interval) != interval or interval < 1:
        raise ValueError(
            f"dca interval_candles must be a positive integer, "
            f"got {interval!r}")
    max_buys = section.get("max_buys_per_cycle", 0)
    if isinstance(max_buys, bool) \
            or not isinstance(max_buys, (int, float)) \
            or int(max_buys) != max_buys or max_buys < 0:
        raise ValueError(
            f"dca max_buys_per_cycle must be an integer >= 0 "
            f"(0 = no cap), got {max_buys!r}")
    try:
        amount_pct = float(section.get("amount_pct", 2.0))
        take_profit_pct = float(section.get("take_profit_pct", 10.0))
    except (TypeError, ValueError):
        raise ValueError(
            f"dca amount_pct and take_profit_pct must be numbers, "
            f"got amount_pct={section.get('amount_pct')!r}, "
            f"take_profit_pct={section.get('take_profit_pct')!r}")
    if not math.isfinite(amount_pct) or amount_pct <= 0:
        raise ValueError(
            f"dca amount_pct must be positive, got {amount_pct!r}")
    if not math.isfinite(take_profit_pct) or take_profit_pct < 0:
        raise ValueError(
            f"dca take_profit_pct must be >= 0 (0 disables it), "
            f"got {take_profit_pct!r}")
    return int(interval), amount_pct, take_profit_pct, int(max_buys)


def dca_take_profit_level(avg_cost, take_profit_pct):
    """Sell price for a DCA stack, or None when disabled/unusable.

    ``avg_cost`` is the blended, fee-inclusive cost per unit
    (total spent / total qty); the level sits
    ``take_profit_pct`` above it. A take-profit of 0 disables
    the exit (pure accumulation); unusable inputs also return
    None rather than a level at or below the cost, matching the
    trailing-stop / ATR fall-back convention.
    """
    try:
        avg_cost = float(avg_cost)
        take_profit_pct = float(take_profit_pct)
    except (TypeError, ValueError):
        return None
    if (not math.isfinite(avg_cost) or avg_cost <= 0
            or not math.isfinite(take_profit_pct)
            or take_profit_pct <= 0):
        return None
    return avg_cost * (1.0 + take_profit_pct / 100.0)


def latest_signal(df):
    """Return the signal of the most recent *closed* candle.

    The last row of a live kline fetch is the still-forming candle, so
    callers should pass a frame that already excludes it (or accept
    that the value may repaint). Returns 'BUY', 'SELL' or 'HOLD'.
    """
    if df.empty or "signal" not in df.columns:
        return "HOLD"
    return str(df["signal"].iloc[-1])


class PortfolioBreaker:
    """Portfolio-level max-drawdown circuit breaker (latched).

    Feed it the combined mark-to-market equity of ALL symbols
    (cash + open positions at current prices) via ``update()``.
    It tracks the running peak equity; when the drawdown from
    that peak reaches ``max_drawdown_pct`` percent it latches
    ``halted`` for good — there is no auto-reset, because a
    breaker that re-arms into the same drawdown would just
    re-enter the losing regime. The caller reacts to the latch:
    close every open position, refuse every new entry, on every
    symbol, for the rest of the run.

    Disabled unless ``enabled`` is true AND the threshold is a
    usable percent (finite, > 0, <= 100): a threshold of 0, a
    negative, NaN/inf or a non-number leaves the breaker off
    instead of halting on the first tick or crashing the run —
    the same fall-back-don't-crash convention as the ATR exits
    and dynamic sizing. ``starting_equity`` seeds the peak so a
    portfolio that only ever loses still measures drawdown from
    where it started, not from its first (already lower) tick.
    """

    def __init__(self, enabled=False, max_drawdown_pct=10.0,
                 starting_equity=None):
        try:
            threshold = float(max_drawdown_pct)
        except (TypeError, ValueError):
            threshold = float("nan")
        self.threshold_pct = threshold
        self.enabled = bool(enabled) and math.isfinite(threshold) \
            and 0.0 < threshold <= 100.0
        self.halted = False
        self.triggered_at = None
        self.current_drawdown_pct = 0.0
        self.worst_drawdown_pct = 0.0
        self.peak_equity = None
        if starting_equity is not None:
            try:
                start = float(starting_equity)
            except (TypeError, ValueError):
                start = float("nan")
            if math.isfinite(start) and start > 0:
                self.peak_equity = start

    def update(self, equity, timestamp=None):
        """Record one combined-equity reading.

        Returns True only on the reading that trips the breaker
        (so the caller alerts / closes positions exactly once);
        ``halted`` stays True afterwards. Unusable readings
        (None / NaN / inf / negative equity) are ignored.
        """
        if not self.enabled:
            return False
        try:
            equity = float(equity)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(equity) or equity < 0:
            return False
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        if self.peak_equity > 0:
            drawdown = (self.peak_equity - equity) \
                / self.peak_equity * 100.0
        else:
            drawdown = 0.0
        self.current_drawdown_pct = drawdown
        self.worst_drawdown_pct = max(self.worst_drawdown_pct, drawdown)
        if not self.halted and drawdown >= self.threshold_pct:
            self.halted = True
            self.triggered_at = timestamp
            return True
        return False

    def summary_fields(self):
        """Breaker state as summary-dict fields (backtest results)."""
        triggered_at = self.triggered_at
        if triggered_at is not None and not isinstance(triggered_at, str):
            triggered_at = triggered_at.isoformat()
        return {
            "portfolio_breaker_enabled": self.enabled,
            "portfolio_max_drawdown_pct": (
                round(self.threshold_pct, 4)
                if math.isfinite(self.threshold_pct) else None),
            "portfolio_breaker_triggered": self.halted,
            "portfolio_breaker_triggered_at": triggered_at,
            "portfolio_peak_equity_usdt": (
                round(self.peak_equity, 2)
                if self.peak_equity is not None else None),
            "portfolio_drawdown_pct": round(
                self.current_drawdown_pct, 4),
            "portfolio_worst_drawdown_pct": round(
                self.worst_drawdown_pct, 4),
        }


def portfolio_breaker_from_config(cfg, starting_equity=None):
    """Build the breaker from ``risk.portfolio_breaker`` in config.

    Absent section = disabled (the historical behaviour), matching
    the ATR / dynamic-sizing sections.
    """
    section = ((cfg or {}).get("risk", {}) or {}).get(
        "portfolio_breaker", {}) or {}
    return PortfolioBreaker(
        enabled=section.get("enabled", False),
        max_drawdown_pct=section.get("max_drawdown_pct", 10.0),
        starting_equity=starting_equity)
