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
- **Multi-symbol backtests** (`--symbols BTCUSDT,ETHUSDT,SOLUSDT` or
  the `symbols` list in `config.yaml`): one run per symbol, each with
  the full starting balance, plus a combined total
- **Multi-symbol paper trading** (`bot.py paper`, same `symbols` list):
  one virtual state per symbol, each with the full starting balance,
  so a paper run is directly comparable with the multi-symbol
  backtest; `--symbols` / `--symbol` override it. Live mode still
  trades only `symbol`.
- **Risk controls**: stop-loss, take-profit, trailing stop-loss,
  max position size per trade, max daily loss halt, 0.1% taker fee
  accounted for in every simulation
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
# Backtest several symbols at once (defaults to the `symbols` list
# in config.yaml: BTCUSDT, ETHUSDT, SOLUSDT). Each symbol runs
# independently with the full $1,000 starting balance; the table
# ends with a TOTAL column (return on the combined capital) and a
# best-symbol line. Live mode still trades only `symbol`.
python bot.py backtest --symbols BTCUSDT,ETHUSDT,SOLUSDT
python backtest.py --symbols ETHUSDT,SOLUSDT --strategy rsi_macd
# Run the RSI + MACD variant instead of the EMA default:
python backtest.py --strategy rsi_macd
# ...or compare both variants on the same fetched klines:
python backtest.py --compare
python bot.py backtest --compare
# --compare also works per symbol with --symbols:
python backtest.py --compare --symbols BTCUSDT,ETHUSDT
# Run with the trailing stop disabled (compare with/without on the
# same data — the summary also records the trailing-stop settings):
python backtest.py --no-trailing-stop
python bot.py backtest --no-trailing-stop

### Multi-symbol backtest — BTC, ETH, SOL (2026-12-05)

`python bot.py backtest` (defaults to the `symbols` list in
`config.yaml`), real 1h klines from Binance public data, starting
balance $1,000 per symbol, 0.1% taker fee, 2% stop-loss / 4%
take-profit, 1% trailing stop after +2%, 10% position size. EMA
period 25 Oct 16:00 → 5 Dec 02:00 UTC (971 candles); RSI + MACD
period 26 Oct 01:00 → 5 Dec 02:00 UTC (962 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **EMA — final balance** | **$987.91 (−1.21%)** | **$991.12 (−0.89%)** | **$991.46 (−0.85%)** | **$2,970.49 (−0.98%)** |
| EMA — buy & hold | −45.53% | −41.14% | −44.88% | −43.85% (mean) |
| EMA — trades | 13 (2 wins / 11 losses) | 10 (4 / 6) | 11 (4 / 7) | 34 (10 / 24) |
| EMA — win rate / max DD | 15.4% / −1.27% | 40.0% / −1.00% | 36.4% / −1.05% | 29.4% / −1.27% (worst) |
| **RSI + MACD — final balance** | **$982.98 (−1.70%)** | **$973.71 (−2.63%)** | **$980.09 (−1.99%)** | **$2,936.78 (−2.11%)** |
| RSI + MACD — buy & hold | −44.81% | −40.07% | −44.39% | −43.09% (mean) |
| RSI + MACD — trades | 34 (9 / 25) | 34 (11 / 23) | 41 (14 / 27) | 109 (34 / 75) |
| RSI + MACD — win rate / max DD | 26.5% / −2.01% | 32.4% / −2.75% | 34.1% / −2.06% | 31.2% / −2.75% (worst) |

**Read this plainly: adding symbols did not fix the strategy —
all three symbols lose money with both variants in this window.**
The loss is smallest on SOL with EMA (−0.85%) and worst on ETH
with RSI + MACD (−2.63%). The one consistent pattern is the same
as before: every variant loses far less than buying and holding
through the same downtrend (−40% to −46%), because the stop-loss
keeps cutting losers short — but cutting losers short is not the
same as winning. The TOTAL columns are the return on $3,000 of
combined capital ($1,000 per symbol, not a split); the RSI + MACD
variant again trades 3x as often for a worse result. Nothing here
justifies live trading.

(Also fixed in this update: the backtester used to include the
still-forming last candle — Binance returns the current hour's
in-progress candle as the final kline, with a close price that
keeps moving — while paper/live mode already skipped it
(`df.iloc[:-1]`). Fresh backtest fetches now drop that candle
(`market.drop_forming_candle`), so every run only ever sees closed
candles. On this window the fix changes no strategy P&L (no trade
fired on the forming candle: BTC stays $987.91 / −1.21%), but it
does change the buy-and-hold figures — BTC −45.01% → −45.53%,
ETH −40.83% → −41.14%, SOL −44.05% → −44.88% — and the candle
count 972 → 971. The earlier result sections above were measured
with the forming candle included, so their buy-and-hold numbers
are very slightly flattered; the strategy returns are unaffected.)
```

### Multi-symbol backtest, fresh window + multi-symbol paper (2026-12-06)

`python bot.py backtest` and `python bot.py backtest --compare
--symbols BTCUSDT,ETHUSDT,SOLUSDT`, real 1h klines, starting balance
$1,000 per symbol, 0.1% taker fee, 2% stop-loss / 4% take-profit, 1%
trailing stop after +2%, 10% position size. EMA period 26 Oct 16:00 →
6 Dec 02:00 UTC (971 candles); RSI + MACD period 27 Oct 01:00 → 6 Dec
02:00 UTC (962 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **EMA — final balance** | **$988.48 (−1.15%)** | **$991.12 (−0.89%)** | **$994.06 (−0.59%)** | **$2,973.66 (−0.88%)** |
| EMA — buy & hold | −45.48% | −40.99% | −41.68% | −42.72% (mean) |
| EMA — trades | 12 (2 wins / 10 losses) | 10 (4 / 6) | 9 (4 / 5) | 31 (10 / 21) |
| EMA — win rate / max DD | 16.7% / −1.27% | 40.0% / −1.00% | 44.4% / −0.94% | 32.3% / −1.27% (worst) |
| **RSI + MACD — final balance** | **$979.89 (−2.01%)** | **$973.08 (−2.69%)** | **$979.30 (−2.07%)** | **$2,932.27 (−2.26%)** |
| RSI + MACD — buy & hold | −45.37% | −41.05% | −41.27% | −42.56% (mean) |
| RSI + MACD — trades | 34 (9 / 25) | 33 (11 / 22) | 41 (14 / 27) | 108 (34 / 74) |
| RSI + MACD — win rate / max DD | 26.5% / −2.20% | 33.3% / −3.17% | 34.1% / −2.27% | 31.5% / −3.17% (worst) |

**Read this plainly: the extra day changed nothing — both variants
still lose on every symbol.** EMA's loss narrowed slightly versus the
5 Dec window (TOTAL −0.98% → −0.88%) only because the window now ends
a day later; RSI + MACD got worse (−2.11% → −2.26%). The pattern is
unchanged: EMA trades ~3x less often and loses ~2.5x less than
RSI + MACD, and both lose far less than buy & hold (−41% to −45%).
Nothing here justifies live trading.

(Also in this update: paper mode now trades all configured symbols at
once — one virtual state per symbol, each with the full $1,000, the
same convention as the backtest aggregate — verified with a live
1-iteration run polling BTC/ETH/SOL and printing a per-symbol final
equity; the trade log gains a leading `symbol` column. And the
backtester no longer crashes with a bare `IndexError` when the fetched
frame is shorter than the indicator warm-up — a newly listed symbol,
or `--limit 20` — it now raises a `ValueError` naming the symbol, the
candles fetched, and the warm-up needed. Covered by
`test_multi_symbol.py`, now 37 checks; `test_partial_fill.py` still
7/7.)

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

By default paper mode trades every symbol in the `symbols` list in
`config.yaml` (BTCUSDT, ETHUSDT, SOLUSDT), each with its own virtual
state and the full $1,000 starting balance — the same convention as
the multi-symbol backtest, so the two are directly comparable.
`--symbols` / `--symbol` override the list, e.g.
`python bot.py paper --symbol ETHUSDT` for a single-symbol run.
The trade log has a `symbol` column first, so rows from different
symbols stay separate.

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
| `symbol` | `BTCUSDT` | Spot pair to trade (live mode; paper trades the `symbols` list by default) |
| `symbols` | `[BTCUSDT, ETHUSDT, SOLUSDT]` | Symbols a backtest or paper run covers by default; `--symbols` / `--symbol` override it |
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
| `strategy.trailing_stop_pct` | `1.0` | Trailing stop distance below the peak since entry; `0` disables it |
| `strategy.trailing_activation_pct` | `2.0` | Trailing stop arms only after the price rises this far above entry |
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
- **Trailing stop-loss**: once the price has risen
  `trailing_activation_pct` (default +2%) above the entry, the stop
  trails the highest price since entry by `trailing_stop_pct`
  (default 1%) — it only ever moves up, never down. The fixed
  stop-loss still applies before activation (and below the trailing
  stop once armed). Exit priority in the backtester is fixed
  stop-loss, then trailing stop, then take-profit, then signal; in
  paper/live mode the same order is checked against the live price.
  Set `trailing_stop_pct: 0` (or run with `--no-trailing-stop`) to
  disable it.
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

### Trailing stop-loss — with vs without (2026-12-04)

`python backtest.py --strategy <variant>` vs `--no-trailing-stop`,
same fetched BTC/USDT 1h klines, starting balance $1,000, 0.1% taker
fee, 2% stop-loss / 4% take-profit, 10% position size. Trailing stop:
1% below the peak once the price is +2% above entry. Period
24 Oct 16:00 → 4 Dec 03:00 UTC (EMA, 972 candles) and 25 Oct 01:00 →
4 Dec 03:00 UTC (RSI + MACD, 963 candles).

| Metric | EMA, no trailing | EMA, trailing | RSI + MACD, no trailing | RSI + MACD, trailing |
|---|---:|---:|---:|---:|
| Final balance | **$991.33 (−0.87%)** | **$988.48 (−1.15%)** | **$983.96 (−1.60%)** | **$982.14 (−1.79%)** |
| Buy & hold | −34.50% | −34.50% | −35.05% | −35.05% |
| Trades | 12 (2 wins / 10 losses) | 12 (2 wins / 10 losses) | 35 (7 wins / 28 losses) | 35 (9 wins / 26 losses) |
| Win rate | 16.7% | 16.7% | 20.0% | 25.7% |
| Max drawdown | −1.16% | −1.27% | −1.81% | −2.03% |
| Trailing-stop exits | 0 | 1 | 0 | 6 |

**Read this plainly: in this window the trailing stop made both
variants slightly worse.** It did what it is supposed to do — it
banked small wins (the RSI + MACD win rate rose 20.0% → 25.7%, with
6 trailing-stop exits) — but in this choppy downtrend the trades it
cut short were the ones that would have run further: the EMA trade of
4 Nov exited at +1.1% via the trailing stop instead of +4% at the
take-profit, and the RSI + MACD trailing exits replaced 2 take-profit
and 4 signal exits. The trailing stop protects a gain once it exists;
it cannot create one, and on this window the gains it protected were
smaller than the upside it gave up. It stays enabled by default
because the protection is the point on a real account (a +1% banked
win beats a round-trip back to the stop-loss), but the numbers above
are the evidence that it is not a free improvement — test it on
another window before deciding it helps. Run any comparison yourself
with `backtest.py --no-trailing-stop`.

(Also fixed in this update: the backtest's equity curve lost a point
whenever the max-daily-loss halt skipped a buy — the `continue` in
the buy branch skipped the per-candle equity append, so every later
point sat one candle early relative to its timestamp. The buy branch
no longer uses `continue`; the equity curve now has exactly one point
per candle plus the final cash point. On this window the halt never
fires, so the fix changes no number above — the no-trailing EMA trade
list is identical to the pre-fix run — it only corrects the curve.)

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
- **Partial fills (fixed 2026-12-04):** a live market SELL can return
  `executedQty` smaller than the requested quantity. The bot now keeps
  the unfilled remainder as an open position (same entry price) and
  retries selling it on the next poll (`pending_exit`); only a dust
  remainder (below the minimum notional) is treated as closed. Before
  this fix the position was reset to zero after any SELL, silently
  orphaning the remaining coins on the exchange. Covered by
  `test_partial_fill.py` (7 checks, no keys or network needed).
  A market SELL on the Testnet almost always fills in full, so the
  Testnet run only proves the bot works end-to-end with the new code;
  the partial-fill logic itself is proven by the mock test.
- The bot polls with REST requests (no websocket), so it is simple and
  robust, but it reacts at most once per poll interval.

## Files

| File | Purpose |
|---|---|
| `bot.py` | CLI: `backtest` / `paper` / `live` modes |
| `test_partial_fill.py` | Mock tests for the live partial-fill fix (no keys/network) |
| `test_multi_symbol.py` | Offline tests for multi-symbol backtests + the forming-candle fix, the short-data warm-up guard, and the multi-symbol paper step (no keys/network) |
| `backtest.py` | Backtest engine (also runnable standalone); `--strategy` / `--compare` / `--symbols` |
| `strategy.py` | EMA + RSI and RSI + MACD indicators and signals |
| `market.py` | Public Binance market-data helpers |
| `config.yaml` | All strategy, risk and account settings |
| `.env.example` | Template for API keys (copy to `.env`) |
| `requirements.txt` | Pinned dependencies |

## License

MIT — see [LICENSE](LICENSE).
