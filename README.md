# Binance Trading Bot

A simple, configurable crypto trading bot for Binance Spot: **backtest** a
strategy on real historical data, **paper trade** it against live prices
with virtual money, and — only if you explicitly enable it — **live trade**
it with real orders.

Strategy: **EMA fast/slow crossover with an RSI filter**, plus stop-loss,
take-profit, per-trade position sizing and a max-daily-loss halt.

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
```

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
| `strategy.rsi_overbought` | `70` | Only buy when RSI is below this |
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

## How the strategy works

- **Buy** when the fast EMA crosses above the slow EMA **and** RSI is
  below the overbought level (the move is not already exhausted).
- **Sell** when the fast EMA crosses back below the slow EMA, or when
  the price hits the stop-loss / take-profit.
- **Position size**: each buy uses `position_size_pct` of the available
  balance, so no single trade risks everything.
- **Daily loss halt**: if realised losses in one UTC day reach
  `max_daily_loss_pct` of the starting balance, no new trades open until
  the next day.

It is a long-only spot strategy: it never shorts and never uses leverage.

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
| `backtest.py` | Backtest engine (also runnable standalone) |
| `strategy.py` | EMA + RSI indicators and signals |
| `market.py` | Public Binance market-data helpers |
| `config.yaml` | All strategy, risk and account settings |
| `.env.example` | Template for API keys (copy to `.env`) |
| `requirements.txt` | Pinned dependencies |

## License

MIT — see [LICENSE](LICENSE).
