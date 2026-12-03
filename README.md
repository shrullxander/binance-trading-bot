# Binance Trading Bot

A simple, configurable crypto trading bot for Binance Spot: **backtest** a
strategy on real historical data, **paper trade** it against live prices
with virtual money, and — only if you explicitly enable it — **live trade**
it with real orders.

Strategy: **EMA fast/slow crossover with an RSI filter** (default), or
the **RSI + MACD** variant — plus stop-loss, take-profit, per-trade
position sizing and a max-daily-loss halt. Run both on the same data
with `backtest.py --compare`.

> ⚠️ **Risk warning — read this first.**
> Trading cryptocurrency carries a substantial risk of loss and is not
> suitable for everyone. **This bot guarantees no profit.** Past backtest
> results do not predict future returns, and a strategy that wins in a
> backtest can still lose real money. Always test on **backtest → paper →
> Binance Spot Testnet** before risking any real funds, start small, and
> never trade money you cannot afford to lose. You are responsible for
> your own trades and for complying with the laws and Binance terms in
> your jurisdiction.

## Features

- **Three modes**: `backtest`, `paper` (default), `live`
- **No keys needed** for backtest and paper — they use Binance public
  market data only
- **EMA crossover + RSI filter** strategy, fully tunable in `config.yaml`
- **RSI + MACD strategy variant** (`--strategy rsi_macd`) with a
  side-by-side backtest comparison (`--compare`) against the EMA default
- **Risk controls**: stop-loss, take-profit, max position size per trade,
  max daily loss halt, 0.1% taker fee accounted for in every simulation
- **Live mode is triple-gated and OFF by default** — it cannot place a
  real order by accident (see [Live trading](#live-trading))
- **Testnet-first**: live mode defaults to the Binance Spot Testnet,
  where all funds are fake
- **Paper trade log** (`paper_trades.csv`) so you can review every
  simulated trade

## Quick start

```bash
git clone https://github.com/shrullxander/binance-trading-bot.git
cd binance-trading-bot
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.10+.

## Modes

### 1. Backtest — test the strategy on history

```bash
python bot.py backtest
# or: python backtest.py
```

Fetches the last 1000 1-hour BTC/USDT candles from Binance public data
and prints total return, win rate, max drawdown, trade count and a
buy-and-hold comparison. Options:

```bash
python bot.py backtest --symbol ETHUSDT --interval 4h --limit 500
python backtest.py --save-trades backtest_trades.csv --save-summary backtest_summary.json
# Run the RSI + MACD variant instead of the EMA default:
python backtest.py --strategy rsi_macd
# ...or compare both variants on the same fetched klines:
python backtest.py --compare
python bot.py backtest --compare
```

With `--compare`, `--save-trades` / `--save-summary` write one file per
variant (`backtest_trades_ema.csv`, `backtest_trades_rsi_macd.csv`, …).
Both variants share the same fees, stop-loss / take-profit, position
sizing and max-daily-loss halt — only the entry/exit signal logic
differs, so the comparison is apples-to-apples (each variant drops its
own warm-up candles, so their periods differ by a few candles).

### 2. Paper trading — live prices, virtual money (default)

```bash
python bot.py paper
```

Connects to the live price feed, evaluates the strategy on every poll,
and simulates buys/sells against a virtual balance. Trades are appended
to `paper_trades.csv`. Stop with Ctrl+C.

```bash
python bot.py paper --iterations 6 --poll-seconds 5   # short demo run
```

### 3. Live trading — real orders (triple-gated)

Live mode is **off by default** and requires all three gates:

1. `config.yaml`: `live.enabled: true`
2. `.env`: `LIVE_TRADING=true`
3. `config.yaml`: `live.confirm: "I UNDERSTAND THE RISK"` (exact phrase)

```bash
cp .env.example .env
# edit .env with YOUR OWN Binance API keys (never share them)
python bot.py live
```

With `binance.testnet: true` (the default), orders go to the
**Binance Spot Testnet** — free fake funds, no real money at risk.
Get testnet keys and funds at <https://testnet.binance.vision/>.
Only set `testnet: false` when you really mean mainnet.

Recommended key restrictions: Spot trading only, **withdrawals disabled**,
IP whitelist if your IP is static. The bot never prints or logs your keys.

## Configuration (`config.yaml`)

| Setting | Default | What it does |
|---|---|---|
| `symbol` | `BTCUSDT` | Spot pair to trade |
| `interval` | `1h` | Candle size (`1m 5m 15m 1h 4h 1d` …) |
| `limit` | `1000` | Candles fetched for backtest / warm-up |
| `strategy.ema_fast` | `12` | Fast EMA period |
| `strategy.ema_slow` | `26` | Slow EMA period |
| `strategy.rsi_period` | `14` | RSI period |
| `strategy.rsi_overbought` | `60` | Only buy when RSI is below this |
| `strategy.rsi_macd.macd_fast` | `12` | MACD fast EMA period (RSI+MACD variant) |
| `strategy.rsi_macd.macd_slow` | `26` | MACD slow EMA period |
| `strategy.rsi_macd.macd_signal` | `9` | MACD signal-line EMA period |
| `strategy.rsi_macd.rsi_period` | `14` | RSI period (RSI+MACD variant) |
| `strategy.rsi_macd.rsi_oversold` | `30` | BUY only when RSI is above this |
| `strategy.rsi_macd.rsi_overbought` | `70` | SELL when RSI reaches this; BUY only below it |
| `strategy.stop_loss_pct` | `2.0` | Exit at −2% from entry |
| `strategy.take_profit_pct` | `4.0` | Exit at +4% from entry |
| `risk.position_size_pct` | `10.0` | % of balance used per trade |
| `risk.max_daily_loss_pct` | `2.0` | Halt new trades for the day past this loss |
| `risk.fee_pct` | `0.1` | Taker fee applied in simulations |
| `account.starting_balance_usdt` | `1000.0` | Virtual / backtest starting cash |
| `binance.base_url` | `https://data-api.binance.vision` | Public market-data endpoint |
| `binance.testnet` | `true` | Live mode uses the Spot Testnet |
| `live.enabled` / `live.confirm` | `false` / `""` | Live-trading gates (see above) |
| `paper.poll_seconds` | `10` | Seconds between price checks |
| `paper.log_file` | `paper_trades.csv` | Simulated-trade log |

## How the strategies work

### EMA crossover + RSI (default)

- **Buy** when the fast EMA crosses above the slow EMA **and** RSI is
  below the overbought level (the move is not already exhausted).
- **Sell** when the fast EMA crosses back below the slow EMA, or when
  the price hits the stop-loss / take-profit.

### RSI + MACD (`--strategy rsi_macd`)

- **Buy** when MACD crosses above its signal line **and** RSI is inside
  the oversold..overbought band (momentum turning up, with room to run
  and not in freefall).
- **Sell** when MACD crosses back below its signal line **or** RSI
  reaches the overbought level (momentum exhausted), or when the price
  hits the stop-loss / take-profit.

Both variants share the same risk controls:

- **Position size**: each buy uses `position_size_pct` of the available
  balance, so no single trade risks everything.
- **Daily loss halt**: if realised losses in one UTC day reach
  `max_daily_loss_pct` of the starting balance, no new trades open until
  the next day.

They are long-only spot strategies: they never short and never use leverage.

## Backtest results (honest numbers)

Measured 2026-12-02 on real BTC/USDT 1h klines, 972 candles
(23 Oct 02:00 UTC → 2 Dec 13:00 UTC), starting balance $1,000:

| Metric | Result |
|---|---|
| Final balance | **$991.33 (−0.87%)** |
| Buy & hold over the same period | −26.8% |
| Trades | 12 (2 wins / 10 losses) |
| Win rate | 16.7% |
| Max drawdown | −1.16% |

**Read this plainly: with the default parameters the strategy lost
money in this period.** It lost far less than holding BTC through the
same downtrend, but a backtest that ends negative is not a winning
strategy — it is a losing one that happened to lose slowly. Do not
trade real money on the strength of these numbers.

How the parameters got here: 12 EMA fast/slow + RSI threshold
combinations were tested on this same window. RSI overbought 60
(replacing 70) was the only change adopted — it improved both return
(−1.52% → −0.87%) and max drawdown (−1.64% → −1.16%) in-sample *and*
held up on the preceding 1000-candle window (−0.12% vs −0.56% for
RSI 70). Other combos that looked better in-sample (e.g. EMA 15/30,
−0.75%) did **not** beat the baseline on that earlier window, so they
were rejected as overfitting to one 40-day stretch. Even so, one
downtrend window is thin evidence: re-run the backtest on fresh data
before trusting any of these settings.

### RSI + MACD vs EMA — comparison (2026-12-03)

`python backtest.py --compare`, real BTC/USDT 1h klines from Binance
public data, starting balance $1,000, 0.1% taker fee, 2% stop-loss /
4% take-profit, 10% position size. Both variants ran on the same
fetched klines; each drops its own warm-up, so the RSI + MACD window
starts 9 candles later.

| Metric | EMA (default) | RSI + MACD |
|---|---:|---:|
| Period | 23 Oct 16:00 → 3 Dec 03:00 UTC (972 candles) | 24 Oct 01:00 → 3 Dec 03:00 UTC (963 candles) |
| Final balance | **$991.33 (−0.87%)** | **$985.73 (−1.43%)** |
| Buy & hold | −27.42% | −26.72% |
| Trades | 12 (2 wins / 10 losses) | 35 (7 wins / 28 losses) |
| Win rate | 16.7% | 20.0% |
| Max drawdown | −1.16% | −1.89% |

**Read this plainly: the new variant trades far more often (35 vs 12
trades) for a slightly better win rate — and still loses more money.**
MACD crossovers whipsaw in this choppy downtrend, so the extra trades
mostly pay fees and take small losses. Neither variant is a winning
strategy in this window; both just lose much less than holding BTC.
The RSI + MACD variant is kept as an alternative to test on other
windows, not as a replacement for the default. (Also fixed in this
update: `compute_rsi` returned 50 instead of 100 on a pure rally with
zero down closes — see `strategy.py`. On this window the fix changes
nothing, because the post-warm-up data always contains down closes;
it only corrects the indicator itself.)

## Notes

- **Geo-restrictions:** the main `api.binance.com` host is blocked in
  some regions (including some cloud/VPN exits). Public market data here
  defaults to `data-api.binance.vision`, which serves the same klines
  and ticker prices without authentication. If Binance is restricted
  where you live, use the testnet or another region-appropriate endpoint
  in `binance.base_url`.
- Backtests use closed candles only and assume fills at the close
  (stop-loss / take-profit are checked against each candle's low/high).
  Real fills can differ (slippage, partial fills, downtime).
- The bot polls with REST requests (no websocket), so it is simple and
  robust, but it reacts at most once per poll interval.

## Files

| File | Purpose |
|---|---|
| `bot.py` | CLI: `backtest` / `paper` / `live` modes |
| `backtest.py` | Backtest engine (also runnable standalone); `--strategy` / `--compare` |
| `strategy.py` | EMA + RSI and RSI + MACD indicators and signals |
| `market.py` | Public Binance market-data helpers |
| `config.yaml` | All strategy, risk and account settings |
| `.env.example` | Template for API keys (copy to `.env`) |
| `requirements.txt` | Pinned dependencies |

## License

MIT — see [LICENSE](LICENSE).
