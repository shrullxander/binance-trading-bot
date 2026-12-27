# Binance Trading Bot

A simple, configurable crypto trading bot for Binance Spot: **backtest** a
strategy on real historical data, **paper trade** it against live prices
with virtual money, and — only if you explicitly enable it — **live trade**
it with real orders.

Strategy: **EMA fast/slow crossover with an RSI filter** (default),
the **RSI + MACD** variant, the **Bollinger Bands mean-reversion**
variant, the **Ichimoku Cloud** variant, the **grid** variant,
or the **DCA** (dollar-cost averaging) variant — plus stop-loss,
take-profit, per-trade position sizing and a max-daily-loss
halt. Run all six on the
same data with `backtest.py --compare`.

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
- **Grid trading strategy** (`--strategy grid`): 10 levels at 1%
  spacing, 10% of the balance per level — buys each 1% dip below
  the starting price and sells one spacing above it; also covered
  by `--compare` and the multi-symbol backtest
- **DCA strategy** (`--strategy dca`, backtest-only like the grid):
  spend a fixed 2% of the starting balance every 24 candles
  whatever the price, sell the whole stack at +10% over its
  blended average cost, then start a fresh cycle; no stop-loss —
  `--dca-interval-candles` / `--dca-amount-pct` /
  `--dca-take-profit-pct` override `strategy.dca` for one run;
  also covered by `--compare`, the multi-symbol backtest and the
  portfolio breaker
- **Bollinger Bands mean-reversion strategy**
  (`--strategy bollinger`, backtest-only like RSI + MACD / grid /
  DCA): middle band = 20-candle SMA of closes, upper/lower at
  ±2 population standard deviations; BUY when the close re-crosses
  back above the lower band after closing at/below it (the
  re-cross, not the first touch — a dip still falling through
  the band never buys), SELL when the close reaches the middle
  band. Same stop-loss / take-profit / trailing stop / sizing /
  fees as the EMA variant, and the ATR exits, dynamic sizing and
  VWAP filter compose with it the same way;
  `--bollinger-period` / `--bollinger-num-std` override
  `strategy.bollinger` for one run; also covered by `--compare`,
  the multi-symbol backtest and the portfolio breaker
- **Ichimoku Cloud strategy** (`--strategy ichimoku`,
  backtest-only like RSI + MACD / Bollinger / grid / DCA):
  Tenkan-sen (9) / Kijun-sen (26) rolling midpoints, Senkou
  Span A/B (52) displaced 26 candles forward as the cloud,
  Chikou confirmation against the close 26 candles ago; BUY
  on a Tenkan/Kijun cross up or a close crossing above the
  cloud top, only with the close above the cloud and Chikou
  confirming (crosses inside/below the cloud never buy),
  SELL on a bearish cross or a close below the cloud bottom.
  Same stop-loss / take-profit / trailing stop / sizing /
  fees as the EMA variant, and the ATR exits, dynamic sizing
  and VWAP filter compose with it the same way;
  `--ichimoku-tenkan-period` / `--ichimoku-kijun-period` /
  `--ichimoku-senkou-b-period` / `--ichimoku-displacement`
  override `strategy.ichimoku` for one run; also covered by
  `--compare`, the multi-symbol backtest and the portfolio
  breaker
- **Parameter tuning** (`bot.py tune` / `tune.py`): grid-sweep EMA
  windows, RSI thresholds, MACD settings, stop-loss / take-profit
  and trailing-stop parameters over the same real klines and print
  a ranked table (total return, win rate, profit factor, max
  drawdown, trades) with the best set per strategy — see
  [Parameter tuning](#parameter-tuning)
- **Walk-forward validation** (`bot.py walkforward` /
  `walkforward.py`): the overfitting check tuning asks for — cut
  the klines into sequential folds, tune on each rolling train
  window only, then run the winning set unchanged on the window
  that follows (out-of-sample), against the untouched default
  config and buy & hold on that same test slice — see
  [Walk-forward validation](#walk-forward-validation-2026-12-14)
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
- **ATR-based stop-loss / take-profit** (`strategy.atr`, off by
  default): when enabled, the fixed stop/take-profit percents are
  replaced by levels from the Average True Range frozen at entry —
  stop at `entry − stop_mult × ATR`, take-profit at
  `entry + take_profit_mult × ATR` — so exits widen in volatile
  markets and tighten in calm ones; `--atr` / `--no-atr` (plus
  `--atr-stop-mult` / `--atr-take-profit-mult`) override it for
  one backtest run
- **Dynamic position sizing by volatility** (`risk.dynamic_sizing`,
  off by default): when enabled, the fixed `position_size_pct` is
  replaced by a risk-based fraction — target risk % of equity
  divided by the ATR stop distance (`strategy.atr.stop_mult` × ATR
  as a fraction of price), clamped to a min/max position percent —
  so volatile markets get smaller positions and calm ones larger
  positions for the same dollar risk if the stop is hit;
  `--dynamic-sizing` / `--no-dynamic-sizing` (plus
  `--sizing-risk-pct` / `--sizing-min-pct` / `--sizing-max-pct`)
  override it for one backtest run
- **Portfolio max-drawdown circuit breaker**
  (`risk.portfolio_breaker`, off by default): the combined
  mark-to-market equity of all symbols is tracked against its
  running peak; once the drawdown from that peak reaches
  `max_drawdown_pct` (default 10%), every open position is closed
  and no new entry opens on any symbol for the rest of the run
  (latched, no auto-reset; a `portfolio-drawdown` halt alert
  fires). `--portfolio-breaker` / `--no-portfolio-breaker` (plus
  `--portfolio-max-drawdown-pct`) override it for one backtest
  run; multi-symbol backtests then step all symbols together
  candle by candle so the combined equity is real
- **VWAP entry filter** (`strategy.vwap`, off by default): a BUY
  signal from a signal variant (EMA / RSI + MACD / Bollinger /
  Ichimoku) only becomes an entry when the close clears the Volume-Weighted Average Price on the
  configured side — default at/above the rolling 24-candle VWAP
  (typical price weighted by candle volume), so the
  volume-weighted trend has to agree with the crossover;
  `mode: session` anchors at each UTC day's first candle,
  `side: below` flips the test (mean-reversion), `band_pct`
  demands a margin past the VWAP. Entries only (exits, grid and
  DCA untouched; paper/live gate the same way), a missing VWAP
  blocks the entry, and the summary counts the BUY signals
  filtered. `--vwap` / `--no-vwap` (plus `--vwap-mode` /
  `--vwap-period` / `--vwap-side` / `--vwap-band-pct`) override
  it for one backtest run
- **Live mode is triple-gated and OFF by default** — it cannot place a
  real order by accident (see [Live trading](#live-trading))
- **Testnet-first**: live mode defaults to the Binance Spot Testnet,
  where all funds are fake
- **Paper trade log** (`paper_trades.csv`) so you can review every
  simulated trade
- **Performance report** (`bot.py report` / `report.py`): total
  return, win rate, trade count, best / worst trade, max drawdown
  and exits by reason from a backtest `--save-trades` CSV or a
  `paper_trades.csv` log — see [Performance report](#performance-report)
- **Trade alerts** (`alerts.py`): every entry, exit and max-daily-loss
  halt emits one structured JSON line to stdout and `alerts.log`,
  ready to POST to a webhook (Discord/Slack/n8n/your own endpoint) —
  see [Trade alerts](#trade-alerts)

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
# Bollinger mean-reversion variant (flags override config):
python backtest.py --strategy bollinger
python bot.py backtest --strategy bollinger --bollinger-period 20 --bollinger-num-std 2.0
# Ichimoku Cloud variant (flags override config):
python backtest.py --strategy ichimoku
python bot.py backtest --strategy ichimoku --ichimoku-tenkan-period 9 --ichimoku-kijun-period 26
# DCA variant (fixed-amount scheduled buys; flags override config):
python backtest.py --strategy dca
python bot.py backtest --strategy dca --dca-interval-candles 168 --dca-amount-pct 5
# ...or compare all variants on the same fetched klines:
python backtest.py --compare
python bot.py backtest --compare
# --compare also works per symbol with --symbols:
python backtest.py --compare --symbols BTCUSDT,ETHUSDT
# Run with the trailing stop disabled (compare with/without on the
# same data — the summary also records the trailing-stop settings):
python backtest.py --no-trailing-stop
python bot.py backtest --no-trailing-stop
# Portfolio max-drawdown circuit breaker: halt ALL symbols (close
# every position, no new entries) once combined equity falls this
# far from its peak. Multi-symbol runs then step together:
python bot.py backtest --portfolio-breaker
python backtest.py --portfolio-max-drawdown-pct 5.0
# VWAP entry filter: BUY signals only become entries at/above
# the rolling 24-candle VWAP (session = UTC-day anchored):
python bot.py backtest --vwap
python backtest.py --vwap-mode session --strategy rsi_macd
# Grid-sweep strategy parameters on the same real klines and rank
# the combinations by return (24 EMA + 16 RSI+MACD combos by
# default, ~5 seconds on 1000 candles):
python bot.py tune --symbol BTCUSDT
python bot.py tune --strategy ema --ema-fast 8,12,20 --ema-slow 26,50
python tune.py --symbol BTCUSDT --save-json tune_results.json
# Walk-forward validation: tune on each rolling train window, test
# the winning set unchanged on the next window (defaults: config
# symbols, EMA, 3 folds, 50% train; 24 combos tuned per fold):
python bot.py walkforward
python bot.py walkforward --symbol BTCUSDT --strategy rsi_macd --folds 4
python walkforward.py --symbols BTCUSDT,ETHUSDT --save-json wf_results.json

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

### Multi-symbol backtest, fresh window + performance report (2026-12-08)

`python bot.py backtest` and `python bot.py backtest --compare
--symbols BTCUSDT,ETHUSDT,SOLUSDT`, real 1h klines, starting balance
$1,000 per symbol, 0.1% taker fee, 2% stop-loss / 4% take-profit, 1%
trailing stop after +2%, 10% position size. EMA period 28 Oct 16:00 →
8 Dec 02:00 UTC (971 candles); RSI + MACD period 29 Oct 01:00 → 8 Dec
02:00 UTC (962 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **EMA — final balance** | **$989.41 (−1.06%)** | **$989.93 (−1.01%)** | **$996.11 (−0.39%)** | **$2,975.45 (−0.82%)** |
| EMA — buy & hold | −41.92% | −38.80% | −41.55% | −40.76% (mean) |
| EMA — trades | 11 (2 wins / 9 losses) | 11 (4 / 7) | 9 (4 / 5) | 31 (10 / 21) |
| EMA — win rate / max DD | 18.2% / −1.17% | 36.4% / −1.24% | 44.4% / −0.94% | 32.3% / −1.24% (worst) |
| **RSI + MACD — final balance** | **$980.52 (−1.95%)** | **$975.02 (−2.50%)** | **$977.96 (−2.20%)** | **$2,933.50 (−2.22%)** |
| RSI + MACD — buy & hold | −41.48% | −38.24% | −40.75% | −40.16% (mean) |
| RSI + MACD — trades | 32 (8 / 24) | 32 (11 / 21) | 40 (13 / 27) | 104 (32 / 72) |
| RSI + MACD — win rate / max DD | 25.0% / −2.01% | 34.4% / −3.20% | 32.5% / −2.39% | 30.8% / −3.20% (worst) |

**Read this plainly: the window rolled forward another day and the
verdict is the same — both variants still lose on every symbol.**
BTC's EMA result is identical to the 7 Dec window to the cent
($989.41, −1.06%, 11 trades): the extra day added no BTC trade, so
only ETH and SOL moved the TOTAL (−0.70% → −0.82%). RSI + MACD got
better on BTC (−2.13% → −1.95%) and worse everywhere else; it still
trades ~3x as often as EMA (104 vs 31 trades) for a worse result.
Both still lose far less than buy & hold (−38% to −42%). Nothing
here justifies live trading.

(Also in this update: the performance report — see
[Performance report](#performance-report) — and a paper-mode fix:
`paper_step` used to open a zero-quantity "position", count a trade
and log a BUY row with qty 0.000000 when a BUY signal arrived with
no cash to spend (e.g. a 100% position size had spent the whole
balance). The backtester already guarded this with `spend > 0`;
paper mode now does the same. Covered by `test_multi_symbol.py`,
now 40 checks. The fix touches only paper mode, so the backtest
numbers above are identical before and after it — verified by
re-running the full multi-symbol backtest on both sides of the
change: EMA TOTAL $2,975.45 (−0.82%) in both runs.)

### Grid trading strategy — first backtest (2026-12-09)

`python bot.py backtest --strategy grid` and `python bot.py backtest
--compare --symbol BTCUSDT`, real 1h klines, starting balance
$1,000 per symbol, 0.1% taker fee, grid 10 levels / 1.0% spacing /
10% of the balance per level. Grid period 28 Oct 12:00 → 9 Dec
02:00 UTC (999 candles); EMA period 29 Oct 16:00 → 9 Dec 02:00 UTC
(971 candles); RSI + MACD period 30 Oct 01:00 → 9 Dec 02:00 UTC
(962 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **Grid — final balance** | **$813.28 (−18.67%)** | **$830.92 (−16.91%)** | **$806.54 (−19.35%)** | **$2,450.74 (−18.31%)** |
| Grid — buy & hold | −41.75% | −39.57% | −41.82% | −41.05% (mean) |
| Grid — trades | 22 (17 wins / 5 losses) | 30 (25 / 5) | 14 (9 / 5) | 66 (51 / 15) |
| Grid — win rate / max DD | 77.3% / −23.32% | 83.3% / −21.35% | 64.3% / −22.12% | 77.3% / −23.32% (worst) |
| **EMA — final balance** | **$987.87 (−1.21%)** | **$994.29 (−0.57%)** | **$996.11 (−0.39%)** | **$2,978.27 (−0.72%)** |
| EMA — buy & hold | −42.12% | −39.90% | −42.03% | −41.35% (mean) |
| EMA — trades | 12 (2 wins / 10 losses) | 9 (4 / 5) | 9 (4 / 5) | 30 (10 / 20) |
| EMA — win rate / max DD | 16.7% / −1.32% | 44.4% / −1.03% | 44.4% / −0.93% | 33.3% / −1.32% (worst) |
| **RSI + MACD — final balance** | **$980.94 (−1.91%)** | **$970.28 (−2.97%)** | **$972.74 (−2.73%)** | **$2,923.96 (−2.53%)** |
| RSI + MACD — buy & hold | −38.79% | −35.58% | −37.14% | −37.17% (mean) |
| RSI + MACD — trades | 33 (8 wins / 25 losses) | 33 (10 / 23) | 41 (12 / 29) | 107 (30 / 77) |
| RSI + MACD — win rate / max DD | 24.2% / −1.95% | 30.3% / −3.47% | 29.3% / −2.73% | 28.0% / −3.47% (worst) |

**Read this plainly: the grid loses by far the most — −18.31%
total against −0.72% (EMA) and −2.53% (RSI + MACD) — and it does
it with the best win rate in the repo (77.3%).** The 51 winning
trades are all the same +$0.80 scalp (1% spacing minus 0.2%
round-trip fees); the 15 losing trades are the five bag-holding
lots per symbol, closed at the end for about −$40 each (BTC's
worst: −$41.28, entered 5 Nov, closed 9 Dec). The grid buys every
1% dip in a market that fell ~40% and never came back, so by 5 Nov
all five buy levels on BTC were filled and $500 sat in falling
coins until the end. A 77% win rate made of eighty-cent wins cannot
pay for forty-dollar bags — profit factor 0.07 on BTC
(`bot.py report` on the grid trade log). The grid is a
range-trading strategy and this window is a waterfall; it would
need a sideways market, wider spacing, or a stop on the whole grid
to survive a trend like this. Nothing here justifies live trading —
least of all the grid.

(Also fixed in this update: `bot.py report --summary` used to crash
with `ValueError: Unknown format code 'f'` when the summary JSON
lacked one of the cross-checked numbers — the `"?"` fallback was
formatted with a numeric spec. Missing figures now print as `?`
and the report prints. Covered by `test_report.py`, now 42 checks.
The fix touches only the report's cross-check print lines, which
the backtester never calls, so it cannot change any backtest
number above. The grid itself is covered by `test_grid.py`,
29 checks, no keys/network.)

### Parameter tuning + fresh multi-symbol backtest (2026-12-10)

`python bot.py tune --symbol BTCUSDT` (klines fetched once, closed
candles only) and `python bot.py backtest` / `--compare --symbols
BTCUSDT,ETHUSDT,SOLUSDT`, real 1h klines, starting balance $1,000
per symbol, 0.1% taker fee, 2% stop-loss / 4% take-profit, 10%
position size. Backtest window 30 Oct 16:00 → 10 Dec 02:00 UTC
(EMA 971 candles; RSI + MACD 962; grid 999). Tuning window is the
same fetched klines; each combination drops its own warm-up, so
EMA rows span 947–971 candles and RSI + MACD rows 957–962.

**Tuning — EMA, best 5 of 24** (buy & hold −36.97%):

| # | Parameters | Return | Win rate | PF | Max DD | Trades |
|---|---:|---:|---:|---:|---:|---:|
| 1 | fast=12 slow=50 ob=60 trail=off | **+0.38%** | 100.0% | — | −0.06% | 1 |
| 2 | fast=8 slow=50 ob=60 trail=off | +0.24% | 33.3% | 2.83 | −0.29% | 3 |
| 3 | fast=12 slow=50 ob=70 trail=1@2 | +0.22% | 50.0% | 1.39 | −0.40% | 8 |
| 4 | fast=12 slow=50 ob=60 trail=1@2 | +0.08% | 100.0% | — | −0.06% | 1 |
| 5 | fast=8 slow=26 ob=60 trail=off | +0.00% | 23.1% | 1.00 | −1.13% | 13 |

The shipped default (fast=12 slow=26 ob=60 trail=1@2) ranks 22nd
of 24 at −0.86% — the same number the plain backtest prints, which
is the consistency check that tuning runs the same engine. Range
across all 24: +0.38% to −1.24%.

**Tuning — RSI + MACD, best 5 of 16** (buy & hold −36.77%):

| # | Parameters | Return | Win rate | PF | Max DD | Trades |
|---|---:|---:|---:|---:|---:|---:|
| 1 | macd=12/26/14 os=30 trail=off | **−0.61%** | 30.8% | 0.76 | −1.71% | 26 |
| 2 | macd=9/26/14 os=25 trail=off | −0.72% | 23.3% | 0.73 | −1.69% | 30 |
| 3 | macd=9/26/14 os=30 trail=off | −0.72% | 23.3% | 0.73 | −1.69% | 30 |
| 4 | macd=12/26/14 os=25 trail=off | −0.83% | 29.6% | 0.70 | −1.76% | 27 |
| 5 | macd=12/26/14 os=30 trail=1@2 | −1.09% | 34.6% | 0.57 | −1.85% | 26 |

The shipped default (macd=12/26/9 os=30 trail=1@2) ranks 11th of
16 at −1.79%. Every RSI + MACD combination loses; a 14-period
signal line beats 9 in all 8 head-to-head pairs, and trailing-off
beats trailing-on in all 8.

**Read this plainly: the tuning found no edge, only noise.** The
best EMA set (+0.38%) made exactly one trade — a single winning
trade is not a strategy, it is a coin flip that landed well — and
the next two best made 3 and 8 trades. The slow=50 window looks
better than slow=26 (the top 4 are all slow=50), but the whole
spread from best to worst is 1.6 points on a window where buy &
hold fell 37%, so none of this clears a "better than luck" bar.
The config defaults are **unchanged**: a tuned set should first
prove itself on a different window (`tune` again with another
`--limit`) before it earns a place in `config.yaml`. Full ranked
tables: `bot.py tune --save-json tune_results.json`.

**Fresh multi-symbol backtest, same window:**

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **EMA — final balance** | **$991.42 (−0.86%)** | **$995.45 (−0.46%)** | **$998.90 (−0.11%)** | **$2,985.77 (−0.47%)** |
| EMA — buy & hold | −36.74% | −33.66% | −35.67% | −35.36% (mean) |
| EMA — trades | 12 (3 wins / 9 losses) | 10 (5 / 5) | 9 (5 / 4) | 31 (13 / 18) |
| EMA — win rate / max DD | 25.0% / −1.31% | 50.0% / −1.03% | 55.6% / −0.80% | 41.9% / −1.31% (worst) |
| **RSI + MACD — final balance** | **$982.12 (−1.79%)** | **$970.80 (−2.92%)** | **$976.89 (−2.31%)** | **$2,929.81 (−2.34%)** |
| RSI + MACD — buy & hold | −36.79% | −33.98% | −36.86% | −35.88% (mean) |
| RSI + MACD — trades | 32 (8 / 24) | 33 (10 / 23) | 40 (13 / 27) | 105 (31 / 74) |
| RSI + MACD — win rate / max DD | 25.0% / −1.96% | 30.3% / −3.49% | 32.5% / −2.57% | 29.5% / −3.49% (worst) |
| **Grid — final balance** | **$825.66 (−17.43%)** | **$844.95 (−15.50%)** | **$823.77 (−17.62%)** | **$2,494.38 (−16.85%)** |
| Grid — buy & hold | −38.88% | −36.22% | −39.25% | −38.12% (mean) |
| Grid — trades | 19 (14 / 5) | 26 (21 / 5) | 19 (14 / 5) | 64 (49 / 15) |
| Grid — win rate / max DD | 73.7% / −23.09% | 80.8% / −21.04% | 73.7% / −21.73% | 76.6% / −23.09% (worst) |

The window rolled forward a day and the verdict is unchanged:
every variant still loses on every symbol, EMA still loses least
(−0.47% total, its best window yet — SOL at −0.11% with a 55.6%
win rate), RSI + MACD still trades ~3x as often for a worse
result, and the grid still bleeds the most (−16.85%) with the best
win rate (76.6%). All three still lose far less than buy & hold
(−34% to −39%). Nothing here justifies live trading.

(Also in this update: the tuning command itself — see
[Parameter tuning](#parameter-tuning) below — and a fix:
`aggregate_summaries`, `run_multi_symbol_backtest` and
`print_multi_symbol` used to crash with a bare `IndexError`
when given an empty symbol list (e.g. a caller filtering the
config list down to nothing); they now raise `ValueError`
naming the cause. Covered by `test_tune.py`, now 37 checks;
the full suite is 183 checks. The fix touches only the
empty-list guard, so the backtest numbers above are identical
before and after it.)

### ATR-based stop-loss / take-profit (2026-12-11)

`python bot.py backtest --atr` vs the same run without it — both
on the SAME fetched klines (real 1h klines, 30 Oct 12:00 → 11 Dec
02:00 UTC, 999 candles per symbol, $1,000 per symbol, 0.1% taker
fee, 10% position size, trailing stop 1% after +2%). ATR exits:
stop 2.0× ATR, take-profit 3.0× ATR, period 14. The grid has no
ATR exits, so its row is identical in both runs (shown once).

| Metric | EMA fixed | EMA ATR 2/3× | RSI + MACD fixed | RSI + MACD ATR | Grid |
|---|---:|---:|---:|---:|---:|
| **TOTAL — final balance** | **$2,984.89 (−0.50%)** | **$2,988.98 (−0.37%)** | **$2,929.10 (−2.36%)** | **$2,936.40 (−2.12%)** | **$2,487.53 (−17.08%)** |
| TOTAL — buy & hold | −38.35% (mean) | −38.35% (mean) | −38.52% (mean) | −38.52% (mean) | −38.35% (mean) |
| TOTAL — trades | 29 (11 / 18) | 29 (12 / 17) | 107 (31 / 76) | 107 (36 / 71) | 60 (45 / 15) |
| TOTAL — win rate / max DD | 37.9% / −1.30% | 41.4% / −1.27% | 29.0% / −3.49% | 33.6% / −3.20% | 75.0% / −21.95% |
| BTCUSDT | −0.86% (11 tr) | −0.83% (11 tr) | −1.82% (32 tr) | −1.79% (32 tr) | −17.83% (19 tr) |
| ETHUSDT | −0.54% (9 tr) | −0.14% (9 tr) | −2.86% (33 tr) | −2.35% (33 tr) | −15.94% (14 tr) |
| SOLUSDT | −0.11% (9 tr) | −0.13% (9 tr) | −2.40% (42 tr) | −2.22% (42 tr) | −17.48% (27 tr) |

**Read this plainly: the ATR exits help a little and change
nothing fundamental.** EMA improves from −0.50% to −0.37% and
RSI + MACD from −2.36% to −2.12% — same trade counts, one extra
win per variant, slightly better win rates and drawdowns. The
improvement is 0.13–0.24 points on a single 42-day window, which
is noise-sized: the same window a day earlier gave EMA −0.47%
with the fixed exits, so the day-to-day wobble is as big as the
ATR effect. Both variants still lose on every symbol, and the
grid still bleeds the most. The ATR multiples (2.0× / 3.0×) are
the textbook defaults, not tuned values — sweeping them is a
later step, and any tuned set would need a second window before
it earns a place in `config.yaml`. Defaults are **unchanged**
(ATR stays off) until then. Nothing here justifies live trading.

(Also in this update: a fix in `report.py` — `build_report`
used to read the max-drawdown *percent* off the worst *dollar*
trough, which understated it whenever the biggest dollar drop
happened off a higher peak (e.g. −$100 from a $1,000 peak is
−10%, worse than −$120 from a $1,400 peak at −8.57%, but the
report printed −8.57%). The USDT and percent figures are now
each the worst in their own unit. Covered by a new check in
`test_report.py`; the ATR feature itself is covered by the new
`test_atr.py` — 28 checks, hand-computed ATR values plus a
synthetic frame where the ATR stop fires and the fixed stop
does not. The full suite is 240 checks, all passing.)

### Dynamic position sizing by volatility (2026-12-12)

`python bot.py backtest --dynamic-sizing` vs the same run without
it — both on the SAME fetched klines (real 1h klines from
`data-api.binance.vision`, 31 Oct 12:00 → 12 Dec 02:00 UTC, 999
candles per symbol, $1,000 per symbol, 0.1% taker fee, trailing
stop 1% after +2%, fixed exits). Dynamic sizing: risk 0.2% of
equity per trade (the baseline's own risk: 10% position × 2% fixed
stop), stop distance 2.0× ATR (period 14), position clamped to
2–25% of equity. The grid sizes by `capital_per_grid_pct`, so its
row is identical in both runs (shown once).

| Metric | EMA fixed 10% | EMA dynamic | RSI + MACD fixed | RSI + MACD dynamic | Grid |
|---|---:|---:|---:|---:|---:|
| **TOTAL — final balance** | **$2,984.89 (−0.50%)** | **$2,979.89 (−0.67%)** | **$2,923.98 (−2.53%)** | **$2,929.73 (−2.34%)** | **$2,485.13 (−17.16%)** |
| TOTAL — buy & hold | −38.18% (mean) | −38.18% (mean) | −38.47% (mean) | −38.47% (mean) | −38.15% (mean) |
| TOTAL — trades | 29 (11 / 18) | 29 (11 / 18) | 111 (34 / 77) | 111 (34 / 77) | 53 (38 / 15) |
| TOTAL — win rate / max DD | 37.9% / −1.30% | 37.9% / −1.57% | 30.6% / −3.61% | 30.6% / −3.18% | 71.7% / −21.89% |
| BTCUSDT | −0.86% (11 tr) | −1.15% (11 tr) | −1.90% (33 tr) | −1.88% (33 tr) | −17.35% (20 tr) |
| ETHUSDT | −0.54% (9 tr) | −0.62% (9 tr) | −3.09% (35 tr) | −2.58% (35 tr) | −16.45% (9 tr) |
| SOLUSDT | −0.11% (9 tr) | −0.24% (9 tr) | −2.61% (43 tr) | −2.56% (43 tr) | −17.69% (24 tr) |

**Read this plainly: dynamic sizing is an exposure dial, not an
edge, and on this window it cuts both ways.** Same entries, same
exits, same trade counts — only the size of each position changes
(mostly 5–15% of equity at these entries, vs the fixed 10%). EMA
gets worse (−0.50% → −0.67%, max drawdown −1.30% → −1.57%): its
calm-market entries, sized up, were the losers. RSI + MACD gets
better (−2.53% → −2.34%) for the mirror-image reason. Combining
dynamic sizing with the ATR exits (`--dynamic-sizing --atr`) gave
EMA −0.58% — between the two, still behind the plain fixed
baseline. One 42-day window cannot separate any of this from
noise, and note the sizing targets risk at the *ATR* stop: with
the fixed 2% exits used above, a position sized up in a calm
market risks more than 0.2% if the fixed stop is hit. Defaults
are **unchanged** (dynamic sizing stays off). Nothing here
justifies live trading.

(Also in this update: a fix in `strategy.atr_exit_levels` — when
the ATR at entry is over half the entry price (a violent
low-priced coin, or a large stop multiple), `entry − 2×ATR` goes
to zero or negative, and a non-positive stop-loss can never
trigger: the position rode with no stop protection at all instead
of falling back to the fixed exits. It now returns the fallback
`(None, None)` in that case, as it already did for a missing/NaN
ATR. Covered, with the sizing feature, by the new
`test_dynamic_sizing.py` — 29 checks. The full suite is 242
checks across 8 test files, all passing.)

### Portfolio max-drawdown circuit breaker (2026-12-13)

`python bot.py backtest --portfolio-breaker` vs the same run
without it — both on the SAME fetched klines (real 1h klines from
`data-api.binance.vision`, 1 Nov 12:00 → 13 Dec 02:00 UTC, 999
candles per symbol, $1,000 per symbol, 0.1% taker fee, trailing
stop 1% after +2%, fixed exits, 10% position size). With the
breaker on and several symbols, all symbols step together candle
by candle and one breaker watches the combined $3,000 equity
against its peak; tripping closes every position and blocks every
later entry. The summary records the peak, the worst drawdown and
whether/when it tripped.

| Metric | EMA no breaker | EMA breaker 10% | EMA breaker 0.5% | RSI + MACD | Grid | Grid breaker 10% |
|---|---:|---:|---:|---:|---:|---:|
| **TOTAL — final balance** | **$2,985.59 (−0.48%)** | **$2,985.59 (−0.48%)** | **$2,982.63 (−0.58%)** | **$2,926.81 (−2.44%)** | **$2,494.97 (−16.83%)** | **$2,706.56 (−9.78%)** |
| TOTAL — buy & hold | −37.21% (mean) | −37.21% (mean) | −37.21% (mean) | −36.76% (mean) | −37.56% (mean) | −37.56% (mean) |
| TOTAL — trades | 32 (13 / 19) | 32 (13 / 19) | 18 (4 / 14) | 109 (34 / 75) | 54 (39 / 15) | 54 (39 / 15) |
| TOTAL — win rate / max DD | 40.6% / −1.30% | 40.6% / −0.89% | 22.2% / −0.60% | 31.2% / −3.61% | 72.2% / −22.06% | 72.2% / −10.36% |
| Breaker | off | not triggered (worst DD 0.89%) | **triggered 19 Nov 15:00 UTC** | off | off | **triggered 15 Nov 01:00 UTC** |
| BTCUSDT | −0.78% (12 tr) | −0.78% | −0.84% (9 tr) | −2.01% (34 tr) | — | −7.59% (18 tr) |
| ETHUSDT | −0.49% (10 tr) | −0.49% | −0.48% (4 tr) | −3.03% (34 tr) | — | −10.15% (11 tr) |
| SOLUSDT | −0.17% (10 tr) | −0.17% | −0.41% (5 tr) | −2.28% (41 tr) | — | −11.60% (25 tr) |

(Max DD with the breaker on is the combined equity curve's; without
it, the worst single symbol's, as before.)

**Read this plainly: the threshold has to match the exposure, or
the breaker is decoration.** At 10% position size the EMA
portfolio's worst combined drawdown on this window was 0.89%, so
the default 10% threshold never came close — identical result,
which is the honest outcome, not a bug. Forcing a trip with a
0.5% threshold (19 Nov) made EMA *worse* (−0.48% → −0.58%): it
latched during a dip and sat out the later trades that recovered
part of the loss. Where the breaker earns its keep is the grid,
which deploys up to half the balance into falling prices: at 10%
it tripped on 15 Nov and cut the grid's loss from −16.83% to
−9.78% (max DD −22.06% → −10.36%). A breaker caps the tail; it
does not create an edge, and a too-tight one just locks in a dip.
Defaults are **unchanged** (breaker stays off). Nothing here
justifies live trading.

(Also in this update: a fix for `position_size_pct` above 100 —
the fixed sizing spent more than the available balance (paper cash
went negative; a live order would have exceeded the free USDT),
silent leverage on a long-only spot bot, while dynamic sizing was
already capped at 100% for exactly that reason. The fixed percent
now clamps to [0, 100%] in the backtester and in paper/live
`TraderState`. Covered, with the breaker feature, by the new
`test_portfolio_breaker.py` — 32 checks. The full suite is 274
checks across 9 test files, all passing.)

### Walk-forward validation (2026-12-14)

`python bot.py walkforward` (defaults: config `symbols`, EMA,
3 folds, each train window 50% of the fetched candles rolling
forward, tune.py's 24-combination EMA grid per fold) on real 1h
klines from `data-api.binance.vision`, 2 Nov 12:00 → 14 Dec 02:00
UTC, 999 closed candles per symbol, $1,000 per fold, 0.1% taker
fee, 10% position size. Each fold tunes on 499 train candles,
then runs the winning set unchanged on the next 166–168 candles;
the default config and buy & hold cover that same test slice
(each run drops its own indicator warm-up first). The aggregate
compounds the sequential test windows.

| Symbol | Fold | Train (in-sample) | Test (out-of-sample) | Default EMA | Buy & hold |
|---|---:|---:|---:|---:|---:|
| BTCUSDT | 1 | +0.07% (1 tr) | −0.36% (3 tr, 33.3% win, DD −0.54%) | +0.00% | +2.89% |
| BTCUSDT | 2 | +0.26% (5 tr) | +0.00% (0 tr) | +0.00% | −20.87% |
| BTCUSDT | 3 | +0.18% (5 tr) | +0.12% (1 tr, 100% win, DD −0.10%) | +0.24% | −1.20% |
| ETHUSDT | 1 | +0.11% (1 tr) | +0.12% (2 tr, 50.0% win, DD −0.10%) | −0.08% | +2.47% |
| ETHUSDT | 2 | +0.14% (3 tr) | −0.10% (2 tr, 0% win, DD −0.10%) | +0.20% | −11.86% |
| ETHUSDT | 3 | +0.27% (2 tr) | +0.10% (1 tr, 100% win, DD −0.23%) | +0.12% | +3.03% |
| SOLUSDT | 1 | +0.26% (6 tr) | +0.00% (0 tr) | +0.00% | +1.50% |
| SOLUSDT | 2 | +0.38% (1 tr) | +0.00% (0 tr) | +0.36% | −14.73% |
| SOLUSDT | 3 | +0.44% (7 tr) | +0.12% (4 tr, 25.0% win, DD −0.29%) | −0.13% | −2.91% |
| **BTCUSDT compounded OOS** | | mean IS +0.17% | **−0.24%** (4 tr, 50.0% win) | **+0.24%** (2 tr) | **−19.56%** |
| **ETHUSDT compounded OOS** | | mean IS +0.17% | **+0.12%** (5 tr, 40.0% win) | **+0.24%** (5 tr) | **−6.95%** |
| **SOLUSDT compounded OOS** | | mean IS +0.36% | **+0.12%** (4 tr, 25.0% win) | **+0.23%** (5 tr) | **−15.97%** |

Test windows: fold 1 = 23 Nov 07:00 → 30 Nov 04:00 UTC, fold 2 =
30 Nov 05:00 → 7 Dec 02:00, fold 3 = 7 Dec 03:00 → 14 Dec 02:00.
Winning sets were mostly slow-EMA-50 variants (`fast=20 slow=50`
on 6 of 9 folds) that trade rarely — three folds took no
out-of-sample trade at all.

**Read this plainly: tuning did not beat the defaults
out-of-sample on any symbol.** In-sample winners averaged
+0.17/+0.17/+0.36% per fold (BTC/ETH/SOL) and delivered
−0.08/+0.04/+0.04% out-of-sample; compounded, the tuned sets
made −0.24/+0.12/+0.12% against the untouched default's
+0.24/+0.24/+0.23% on the same test slices. That is the
overfitting the tuning warning describes, measured instead of
asserted — and exactly why no tuned set was adopted: defaults
are **unchanged**. Both still crushed buy & hold (−19.56/−6.95/
−15.97% compounded over the test windows) only by mostly
sitting in cash during a crash, which is capital preservation,
not an edge. Nothing here justifies live trading.

Same fetched window, full-window comparison for context (each
symbol $1,000, totals sum the three): EMA −0.46% (33 trades,
36.4% win, worst DD −1.30%, buy & hold −37.48% mean), RSI + MACD
−2.51% (109 trades, 30.3% win, worst DD −3.61%, B&H −36.62%),
grid −16.72% (57 trades, 73.7% win, worst DD −22.03%, B&H
−37.50%).

(Also in this update: a fix for an invalid trailing stop — a
`trailing_stop_pct` of 100 or more put the stop at or below
zero, where no candle low can touch it, so the summary reported
the trailing stop as on while it gave no protection at all; a
negative `trailing_activation_pct` armed it before the price had
risen, and NaN/inf values produced a stop that never triggered.
`strategy.trailing_stop_level` now returns None for unusable
inputs and the fixed stop-loss applies instead, matching the ATR
exits' below-zero guard. Covered, with walk-forward, by the new
`test_walkforward.py` — 35 checks. The full suite is 309 checks
across 10 test files, all passing.)

### DCA strategy — first backtest (2026-12-15)

`python bot.py backtest --compare --symbols BTCUSDT,ETHUSDT,SOLUSDT`,
real 1h klines from `data-api.binance.vision`, 3 Nov 12:00 → 15 Dec
02:00 UTC, 999 closed candles per symbol, $1,000 per symbol, 0.1%
taker fee. DCA defaults: buy $20 (2% of the starting balance) on
the first candle and every 24 candles after, sell the stack at
+10% over its blended average cost. EMA drops its 28-candle
warm-up, so its period starts 4 Nov 16:00 (971 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **DCA — final balance** | **$798.19 (−20.18%)** | **$830.06 (−16.99%)** | **$812.44 (−18.76%)** | **$2,440.69 (−18.64%)** |
| DCA — buy & hold | −41.56% | −39.47% | −40.55% | −40.53% (mean) |
| DCA — buys / cycles | 42 / 1 | 42 / 1 | 42 / 1 | 126 / 3 |
| DCA — win rate / max DD | 0.0% / −23.39% | 0.0% / −19.77% | 0.0% / −18.96% | 0.0% / −23.39% (worst) |
| **EMA — final balance** | **$991.94 (−0.81%)** | **$993.26 (−0.67%)** | **$996.25 (−0.38%)** | **$2,981.45 (−0.62%)** |
| EMA — buy & hold | −43.82% | −43.25% | −42.76% | −43.28% (mean) |
| EMA — trades | 11 (2 wins / 9 losses) | 10 (4 / 6) | 11 (4 / 7) | 32 (10 / 22) |
| EMA — win rate / max DD | 18.2% / −1.30% | 40.0% / −0.97% | 36.4% / −0.71% | 31.3% / −1.30% (worst) |

**Read this plainly: on this window DCA is the worst variant in
the repo — −18.64% total, a hair behind even the grid's −18.52%
on the same klines, against EMA's −0.62%.** The take-profit never
fired on any symbol: 42 buys deployed $840 of each $1,000 into a
market that fell ~40% and never recovered 10% over the blended
cost, so every stack closed at the end underwater (win rate 0%).
That is DCA working exactly as designed — it averages into
whatever the market does, with no stop-loss to cut it — and this
window is the regime that punishes it. It still lost less than
buy & hold (−40.53% mean) only because $160 per symbol never got
deployed and the later buys were cheaper than the first. A
weekly schedule (`--dca-interval-candles 168 --dca-amount-pct 5`,
6 buys) lost less on BTC (−8.42%) purely by deploying less
capital ($300 vs $840) — exposure, not edge. Defaults are
**unchanged** (EMA stays the default strategy; DCA is
backtest-only, like the grid). Nothing here justifies live
trading — least of all DCA into a downtrend.

(Also in this update: a fix in `strategy.grid_levels` — invalid
grid inputs used to produce nonsense levels instead of failing:
a negative `spacing_pct` put buy levels above the anchor with
sell levels below them (every lot a guaranteed loss), zero
spacing stacked all levels on the anchor (fee churn), a spacing
with `(levels // 2) * spacing_pct >= 100` pushed the deepest buy
levels to zero/negative prices, and `levels < 2` silently gave
no levels at all. All now raise `ValueError` naming the bad
value; valid grids are unchanged. Covered, with the DCA
strategy, by the new `test_dca.py` — 41 checks. The full suite
is 350 checks across 11 test files, all passing.)

### VWAP entry filter (2026-12-19)

`python bot.py backtest --vwap` vs the same run without it —
both on the SAME fetched klines (real 1h klines from
`data-api.binance.vision`, 7 Nov 12:00 → 19 Dec 02:00 UTC, 999
closed candles per symbol, $1,000 per symbol, 0.1% taker fee,
2% stop-loss / 4% take-profit, 1% trailing stop after +2%, 10%
position size). VWAP defaults: rolling 24 candles, entries only
at/above the VWAP. EMA drops its 28-candle warm-up (971 candles
traded, from 8 Nov 16:00); RSI + MACD drops 37 (962, from 9 Nov
01:00) — the VWAP window fits inside both warm-ups, so filtered
and unfiltered runs trade the identical window.

| Metric | EMA default | EMA + VWAP | RSI + MACD default | RSI + MACD + VWAP |
|---|---:|---:|---:|---:|
| **TOTAL — final balance** | **$2,984.16 (−0.53%)** | **$2,984.16 (−0.53%)** | **$2,923.43 (−2.55%)** | **$2,977.70 (−0.74%)** |
| TOTAL — buy & hold | −33.99% (mean) | −33.99% (mean) | −32.54% (mean) | −32.54% (mean) |
| TOTAL — trades | 32 (11 / 21) | 32 (11 / 21) | 112 (36 / 76) | 57 (21 / 36) |
| TOTAL — win rate / max DD | 34.4% / −1.25% | 34.4% / −1.25% | 32.1% / −3.61% | 36.8% / −1.40% |
| BUY signals filtered | — | 0 of 32 | — | 55 of 112 |
| BTCUSDT | −0.53% (11 tr) | −0.53% (11 tr) | −2.29% (35 tr) | −0.34% (17 tr) |
| ETHUSDT | −0.67% (10 tr) | −0.67% (10 tr) | −2.90% (36 tr) | −1.23% (19 tr) |
| SOLUSDT | −0.38% (11 tr) | −0.38% (11 tr) | −2.47% (41 tr) | −0.66% (21 tr) |

**Read this plainly: for the EMA default the filter is a no-op
on this window, and for RSI + MACD it halves the damage without
creating an edge.** Every one of EMA's 32 crossover BUYs already
closed at/above the rolling 24-candle VWAP — a fast/slow EMA
cross up is itself a short-term trend confirmation, so the VWAP
test had nothing left to reject (identical result to the cent;
the session-anchored variant filtered exactly 1 BTC signal and
moved the total to −0.51%, and `side: below` filtered all 32,
i.e. EMA crossovers on this data never happen under the VWAP).
RSI + MACD crosses far more often and much of it is churn below
the VWAP: the filter removed 55 of its 112 entries and the loss
shrank from −2.55% to −0.74% (win rate 32.1% → 36.8%, worst
drawdown −3.61% → −1.40%) — the best RSI + MACD number in this
README, and still a loss on every symbol. One 42-day downtrend
window cannot tell whether the filtered-out half was noise or
the filter just sat out a falling market (sitting out is worth
a lot when buy & hold is −33%); the honest claim is narrower:
the filter removes counter-VWAP entries, which on this window
were the losing half of RSI + MACD's churn. Defaults are
**unchanged** (VWAP stays off) until a second window says
otherwise. Nothing here justifies live trading.

(Also in this update: a fix for `max_daily_loss_pct: 0` — the
halt comparison `daily_pnl <= -max_daily_loss` is true from the
first candle at a zero threshold (`0 <= -0`), so a config
meaning "no daily halt" silently blocked every entry for the
whole run while reporting a normal strategy result (a DCA
backtest at threshold 0 made 0 buys). A threshold of 0, negative
or NaN now disables the halt — the same 0-means-off convention
as the trailing stop, the DCA take-profit and the portfolio
breaker — in every backtest engine and in paper/live
`TraderState`; a positive threshold halts exactly as before.
Covered, with the VWAP filter, by the new `test_vwap.py` — 43
checks. The full suite is 393 checks across 12 test files, all
passing. The shipped config keeps the 2% threshold, so the
numbers above are identical before and after the fix.)

### Bollinger Bands mean-reversion variant (2026-12-23)

`python backtest.py --strategy bollinger` vs the EMA default on
the SAME fetched klines (real 1h klines from
`data-api.binance.vision`, 11 Nov 12:00 → 23 Dec 02:00 UTC, 999
closed candles per symbol, $1,000 per symbol, 0.1% taker fee,
2% stop-loss / 4% take-profit, 1% trailing stop after +2%, 10%
position size). Bollinger defaults: period 20, 2.0 population
standard deviations; BUY on the close's re-cross above the lower
band, SELL at the middle band. Each variant drops its own
warm-up (Bollinger 977 candles traded from 12 Nov 10:00, EMA 971
from 12 Nov 16:00), so buy & hold differs by a few candles.

| Metric | BTC EMA | BTC Bollinger | ETH EMA | ETH Bollinger | SOL EMA | SOL Bollinger |
|---|---:|---:|---:|---:|---:|---:|
| **Final balance** | **$995.09 (−0.49%)** | **$974.23 (−2.58%)** | **$994.23 (−0.58%)** | **$980.50 (−1.95%)** | **$998.44 (−0.16%)** | **$971.39 (−2.86%)** |
| Buy & hold | −33.85% | −35.39% | −23.86% | −25.24% | −27.57% | −28.90% |
| Trades (W / L) | 10 (3 / 7) | 33 (14 / 19) | 10 (4 / 6) | 33 (15 / 18) | 10 (4 / 6) | 35 (13 / 22) |
| Win rate / max DD | 30.0% / −1.09% | 42.4% / −2.58% | 40.0% / −0.81% | 45.5% / −2.03% | 40.0% / −0.61% | 37.1% / −2.99% |
| Exits | 5 signal, 3 trailing, 2 stop | 18 stop, 9 signal, 6 trailing | 3 signal, 4 trailing, 3 stop | 16 stop, 11 signal, 6 trailing | 4 signal, 4 trailing, 2 stop | 20 stop, 9 signal, 6 trailing |

**Read this plainly: Bollinger loses to the EMA default on all
three symbols on this window, while still losing far less than
buy & hold.** The mechanism is visible in the exit mix: in a
six-week downtrend the lower band keeps getting re-crossed on
the way down, and the shared 2% stop-loss — not the middle-band
signal — ends most trades (18 of 33 on BTC, 20 of 35 on SOL)
before any reversion to the mean completes. It trades ~3.3× as
often as EMA, so fees and stop churn compound. That is the
expected failure mode of mean reversion in a trending market,
not a bug: the variant is doing what it says, and what it says
does not suit this regime. Whether it earns its keep in a
sideways window is untested — one downtrend window cannot say —
so defaults are **unchanged** (EMA stays the default, paper/live
still run EMA) and nothing here justifies live trading.

(Also in this update: a fix for inverted fixed exits. Unusable
`stop_loss_pct` / `take_profit_pct` values used to invert the
exit levels silently: `stop_loss_pct: -2` put the stop above the
entry and exited in profit labelled "stop-loss",
`take_profit_pct: -4` (or `0`) put the target at/below the entry
and exited at a loss labelled "take-profit", and
`stop_loss_pct: 100`+ put the stop at/below zero where no candle
could ever trigger it — no stop protection while the config
reported one. `strategy.validate_fixed_exit_pcts` now refuses
those values at startup in the backtester (signal strategies;
grid/DCA never use the percents and are unaffected) and in
paper/live `TraderState`. Unlike the trailing stop, `0` is not
an "off" switch for these two. Covered, with the Bollinger
variant, by the new `test_bollinger.py` — 50 checks. The full
suite is 443 checks across 13 test files, all passing. The
shipped config (2% / 4%) is valid, so the numbers above are
identical before and after the fix.)

### Ichimoku Cloud variant (2026-12-27)

`python backtest.py --strategy ichimoku` vs the EMA default on
the SAME fetched klines (real 1h klines from
`data-api.binance.vision`, 15 Nov 12:00 → 27 Dec 02:00 UTC, 999
closed candles per symbol, $1,000 per symbol, 0.1% taker fee,
2% stop-loss / 4% take-profit, 1% trailing stop after +2%, 10%
position size). Ichimoku defaults: Tenkan 9 / Kijun 26 / Senkou
B 52, displacement 26; BUY on a Tenkan/Kijun cross up or a
cloud breakout, only above the cloud with Chikou confirmation,
SELL on a bearish cross or below the cloud bottom. Each
variant drops its own warm-up (Ichimoku 919 candles traded from
18 Nov 20:00, EMA 971 from 16 Nov 16:00), so buy & hold differs
by the ~2 days Ichimoku spends warming up.

| Metric | BTC EMA | BTC Ichimoku | ETH EMA | ETH Ichimoku | SOL EMA | SOL Ichimoku |
|---|---:|---:|---:|---:|---:|---:|
| **Final balance** | **$994.92 (−0.51%)** | **$996.40 (−0.36%)** | **$992.78 (−0.72%)** | **$1,002.78 (+0.28%)** | **$998.38 (−0.16%)** | **$997.24 (−0.28%)** |
| Buy & hold | −24.19% | −21.41% | −13.79% | −10.12% | −16.56% | −18.48% |
| Trades (W / L) | 11 (3 / 8) | 10 (5 / 5) | 12 (4 / 8) | 16 (8 / 8) | 10 (4 / 6) | 16 (9 / 7) |
| Win rate / max DD | 27.3% / −1.01% | 50.0% / −0.87% | 33.3% / −0.87% | 50.0% / −0.56% | 40.0% / −0.60% | 56.3% / −0.58% |
| Exits | 6 signal, 3 trailing, 2 stop | 5 trailing, 4 stop, 1 signal | 4 stop, 4 trailing, 3 signal, 1 close-at-end | 8 trailing, 5 signal, 3 stop | 4 trailing, 4 signal, 2 stop | 9 trailing, 6 stop, 1 signal |

**Read this plainly: Ichimoku loses less than the EMA default
in aggregate on this window (−0.12% vs −0.46% on the combined
$3,000) and ETH is the only positive cell (+0.28%) — but it
still loses money overall, and part of the edge is a warm-up
artifact.** Ichimoku's 80-candle warm-up skips the first ~2
days, where EMA took several of its early losses; the
buy-and-hold columns show the traded windows are not identical.
The exit mix is the other honest signal: the shared trailing
stop / stop-loss end 35 of Ichimoku's 42 trades, so what is
really being measured is mostly "cloud-filtered entries +
the same exits", not the cloud exit itself. One six-week
downtrend window cannot say whether the cloud filter earns its
keep in a trending-up or sideways market, so defaults are
**unchanged** (EMA stays the default, paper/live still run EMA)
and nothing here justifies live trading.

(Also in this update: a fix for an unusable `risk.fee_pct`. The
fee was never validated, and every engine applies it as
`qty = spend / (price * (1 + fee))` on entry and
`proceeds = qty * price * (1 - fee)` on exit — so
`fee_pct: -10` bought more than the spend paid for and sold
above market value, a backtest printing profit from a typo;
`fee_pct: 100`+ made exit proceeds zero or negative; NaN/inf
poisoned every balance. `strategy.validate_fee_pct` now
refuses those values at startup in every backtest engine
(signal, grid, DCA, joint multi-symbol) and in paper/live
`TraderState`. `0` stays valid — a fee-free run is a legitimate
what-if. Covered, with the Ichimoku variant, by the new
`test_ichimoku.py` — 59 checks. The full suite is 502 checks
across 14 test files, all passing. The shipped config (0.1%)
is valid, so the numbers above are identical before and after
the fix.)

### Parameter tuning

```bash
python bot.py tune --symbol BTCUSDT
python bot.py tune --strategy ema --ema-fast 8,12,20 --ema-slow 26,50
python tune.py --symbol BTCUSDT --save-json tune_results.json
```

Grid-sweeps strategy parameters on the same fetched klines (loaded
once, closed candles only) and prints a ranked table per strategy:
total return, win rate, profit factor, max drawdown and trade count,
plus the best parameter set per strategy. Sweepable parameters:

- **EMA**: `--ema-fast`, `--ema-slow`, `--rsi-period`,
  `--rsi-overbought`, `--stop-loss`, `--take-profit`, `--trailing`
  (distance; `0` = off), `--trailing-activation`.
- **RSI + MACD**: `--macd-fast`, `--macd-slow`, `--macd-signal`,
  `--rsi-period`, `--rsi-oversold`, `--rsi-macd-overbought`, plus
  the same exit flags.

Defaults sweep 24 EMA combinations (fast 8/12/20, slow 26/50,
overbought 60/70, trailing off/1%) and 16 RSI + MACD combinations
(MACD fast 9/12, signal 9/14, oversold 25/30, trailing off/1%) —
40 runs, ~5 seconds on 1000 candles. `--max-combos` (default 200)
refuses a grid bigger than that instead of running for an hour;
narrow the lists or raise it to sweep more finely. `--save-json`
writes the full ranked results (one entry per strategy, best first)
to a JSON file. Every combination shares the same fees, position
sizing and max-daily-loss halt as the backtest — only the swept
parameters differ — and the default-config combination reproduces
the plain backtest exactly, so tuning is the same engine with the
parameters moved. Covered by `test_tune.py` (37 checks, no
keys/network): grid construction and size cap, parameter
application (and that the base config is never mutated), profit
factor, ranking / determinism / consistency with `run_backtest` on
synthetic data, and the empty-symbol-list fix above.

One warning, worth repeating: tuning picks the best parameters *on
this window*. A set that wins here by a tenth of a percent is
usually noise, not an edge — check a tuned set on a different
window before trusting it, the way the defaults were checked
before they were adopted.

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

### Multi-symbol backtest, fresh window + trade alerts (2026-12-07)

`python bot.py backtest` and `python bot.py backtest --compare
--symbols BTCUSDT,ETHUSDT,SOLUSDT`, real 1h klines, starting balance
$1,000 per symbol, 0.1% taker fee, 2% stop-loss / 4% take-profit, 1%
trailing stop after +2%, 10% position size. EMA period 27 Oct 16:00 →
7 Dec 02:00 UTC (971 candles); RSI + MACD period 28 Oct 01:00 → 7 Dec
02:00 UTC (962 candles).

| Metric | BTCUSDT | ETHUSDT | SOLUSDT | TOTAL |
|---|---:|---:|---:|---:|
| **EMA — final balance** | **$989.41 (−1.06%)** | **$992.11 (−0.79%)** | **$997.38 (−0.26%)** | **$2,978.90 (−0.70%)** |
| EMA — buy & hold | −41.42% | −37.47% | −38.93% | −39.27% (mean) |
| EMA — trades | 11 (2 wins / 9 losses) | 10 (4 / 6) | 10 (5 / 5) | 31 (11 / 20) |
| EMA — win rate / max DD | 18.2% / −1.17% | 40.0% / −1.03% | 50.0% / −0.94% | 35.5% / −1.17% (worst) |
| **RSI + MACD — final balance** | **$978.75 (−2.13%)** | **$970.85 (−2.91%)** | **$977.81 (−2.22%)** | **$2,927.41 (−2.42%)** |
| RSI + MACD — buy & hold | −41.63% | −37.57% | −39.29% | −39.50% (mean) |
| RSI + MACD — trades | 33 (8 / 25) | 34 (10 / 24) | 40 (13 / 27) | 107 (31 / 76) |
| RSI + MACD — win rate / max DD | 24.2% / −2.13% | 29.4% / −3.19% | 32.5% / −2.27% | 29.0% / −3.19% (worst) |

**Read this plainly: the window rolled forward another day and the
verdict is the same — both variants still lose on every symbol, and
the market fell further (BTC ~$46,900 at the end of the window, down
from ~$78,000 at the start of November).** EMA's TOTAL loss improved
slightly versus the 6 Dec window (−0.88% → −0.70%) only because SOL
hit a 50% win rate this window; RSI + MACD got worse again (−2.26% →
−2.42%). The strategy still loses far less than buy & hold (−37% to
−42%), but that is the stop-loss doing its job, not the strategy
winning. Nothing here justifies live trading.

(Also in this update: trade alerts — see [Trade alerts](#trade-alerts)
— and a paper-log fix: `paper_trades.csv` SELL rows used to record
the pre-sale quantity in the `position_qty` column even though the
position was already closed; the position is now reset before the row
is written, so SELL rows log `position_qty` 0. Covered by
`test_alerts.py`, 25 checks. The fix touches only the paper log, so
the backtest numbers above are identical before and after it —
verified by running the full multi-symbol backtest on both sides of
the change: EMA TOTAL $2,978.90 (−0.70%), RSI + MACD TOTAL $2,927.41
(−2.42%) in both runs.)

With `--compare`, `--save-trades` / `--save-summary` write one file per
variant (`backtest_trades_ema.csv`, `backtest_trades_rsi_macd.csv`, …).
Both variants share the same fees, stop-loss / take-profit, position
sizing and max-daily-loss halt — only the entry/exit signal logic
differs, so the comparison is apples-to-apples (each variant drops its
own warm-up candles, so their periods differ by a few candles).

### Performance report — summarise a trade log

```bash
python bot.py report --trades backtest_trades_BTCUSDT_ema.csv
python bot.py report --trades paper_trades.csv
python report.py --trades backtest_trades_BTCUSDT_ema.csv \
    --summary backtest_summary_BTCUSDT_ema.json
```

Reads a trade log and prints total return, win rate, trade count,
best / worst trade, average win / loss, profit factor, max drawdown
and exits by reason. Two log formats, auto-detected from the header:

- **Backtest** — the round-trip CSV from `backtest.py --save-trades`
  (`entry_time, exit_time, exit_price, entry_price, qty, pnl_usdt,
  reason`). `--format backtest` forces it.
- **Paper** — the per-order `paper_trades.csv` log. BUY and SELL rows
  are paired FIFO per symbol into round trips; a SELL with no open
  BUY is reported as unmatched and skipped, and BUYs still open at
  the end of the log are reported as open positions, not counted as
  trades. `--format paper` forces it.

`--starting-balance` (default: the `starting_balance_usdt` in
`config.yaml`, or from `--summary` when given) turns the total P&L
into a return and the drawdown into a percent; without it the report
still gives P&L in USDT. `--summary` also cross-checks the report
against the backtest's own numbers. Two honest caveats, printed in
the report: max drawdown here is **realised-only** — it is measured
on the running total of closed-trade P&L, so it does not move while a
position is open, and it can differ from the backtest summary's
mark-to-market drawdown (BTC EMA on the 8 Dec window: −1.15%
realised vs −1.17% mark-to-market). And per-trade `pnl_usdt` in the
CSV is rounded to cents, so the report total can differ from the
summary total by a few cents (−$10.60 vs −$10.59 on that same run).
Covered by `test_report.py` (39 checks, no keys/network).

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

### Trade alerts

Every entry, exit and max-daily-loss halt emits one structured alert:
a JSON object printed as one line on stdout and appended to
`alerts.log` (config: `alerts.log_file`). The JSON object **is** the
webhook payload — point `alerts.webhook_url` at any endpoint that
accepts JSON (a Discord/Slack webhook, n8n, your own server) and the
bot POSTs each alert there. With the URL empty (the default) alerts
stay local only. A failed webhook POST never stops the bot; it is
reported on stderr and the trade continues. No keys or secrets are
ever included in an alert.

```bash
python bot.py paper --alerts        # alerts on (default: alerts.enabled in config.yaml)
python bot.py paper --no-alerts     # silence alerts for this run
python bot.py backtest --alerts     # alerts for a backtest run (off by default there)
python backtest.py --alerts --symbol BTCUSDT
```

Paper and live mode follow `alerts.enabled` in `config.yaml`
(default `true`); `--alerts` / `--no-alerts` override it for one run.
Backtests only emit alerts with `--alerts`, so their result tables
stay clean otherwise. Alert events:

| Event | When it fires | Extra fields |
|---|---|---|
| `entry` | a BUY fills | `price`, `qty`, `reason: "signal"`, `cash_usdt` |
| `exit` | a SELL fills | `price`, `qty`, `reason`, `pnl_usdt`, `cash_usdt` |
| `halt` | a BUY signal is refused — max daily loss reached | `reason: "max-daily-loss"`, `cash_usdt` |

Exit `reason` is one of `stop-loss`, `take-profit`, `trailing-stop`,
`signal`, `close-at-end` (backtest only) or `partial-fill-retry`
(live only). A live partial fill also carries `remaining_qty`.
Real alert lines from a BTC backtest (`--alerts`):

```json
{"type":"trade_alert","event":"entry","timestamp":"2026-11-04T06:00:00+00:00","mode":"backtest","symbol":"BTCUSDT","side":"BUY","price":78007.91,"qty":0.001281,"reason":"signal","cash_usdt":900.03}
{"type":"trade_alert","event":"exit","timestamp":"2026-11-04T14:00:00+00:00","mode":"backtest","symbol":"BTCUSDT","side":"SELL","price":78869.0,"qty":0.001281,"reason":"trailing-stop","pnl_usdt":0.9,"cash_usdt":1000.93}
{"type":"trade_alert","event":"exit","timestamp":"2026-11-17T15:00:00+00:00","mode":"backtest","symbol":"BTCUSDT","side":"SELL","price":63717.65,"qty":0.001531,"reason":"stop-loss","pnl_usdt":-2.19,"cash_usdt":994.29}
```

Covered by `test_alerts.py` (25 checks, no keys/network): payload
shape, disabled/enabled sink, dead-webhook handling, paper-step
entry/exit/halt alerts, and backtest alerts on synthetic klines.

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
| `strategy.bollinger.period` | `20` | Bollinger SMA window in candles (Bollinger variant) |
| `strategy.bollinger.num_std` | `2.0` | Bollinger band width in population standard deviations |
| `strategy.ichimoku.tenkan_period` | `9` | Tenkan-sen midpoint window in candles (Ichimoku variant; windows must nest: tenkan < kijun < senkou_b) |
| `strategy.ichimoku.kijun_period` | `26` | Kijun-sen midpoint window in candles |
| `strategy.ichimoku.senkou_b_period` | `52` | Senkou Span B midpoint window in candles |
| `strategy.ichimoku.displacement` | `26` | Senkou spans plotted this many candles forward; Chikou confirmation looks this many candles back |
| `strategy.grid.levels` | `10` | Total grid levels: `levels // 2` buy levels below the anchor price (the first candle's close), spaced `spacing_pct` apart |
| `strategy.grid.spacing_pct` | `1.0` | Distance between adjacent grid levels, in percent; each filled level sells one spacing above its buy level |
| `strategy.grid.capital_per_grid_pct` | `10.0` | % of the starting balance deployed per filled grid level |
| `strategy.dca.interval_candles` | `24` | Buy on the first candle, then every N candles (24 = daily on 1h) |
| `strategy.dca.amount_pct` | `2.0` | % of the starting balance spent per DCA buy (fixed dollar amount; the last buy spends whatever cash remains) |
| `strategy.dca.take_profit_pct` | `10.0` | Sell the whole stack this % above its blended average cost; `0` disables it (accumulate only) |
| `strategy.dca.max_buys_per_cycle` | `0` | Cap on buys per DCA cycle; `0` = no cap |
| `strategy.stop_loss_pct` | `2.0` | Exit at −2% from entry (must be > 0 and < 100; unusable values refuse to start — see the 2026-12-23 fix) |
| `strategy.take_profit_pct` | `4.0` | Exit at +4% from entry (must be positive; `0` is not an off switch) |
| `strategy.trailing_stop_pct` | `1.0` | Trailing stop distance below the peak since entry; `0` disables it |
| `strategy.trailing_activation_pct` | `2.0` | Trailing stop arms only after the price rises this far above entry |
| `strategy.atr.enabled` | `false` | When `true`, the fixed `stop_loss_pct` / `take_profit_pct` are replaced by ATR-based levels (see below); `false` keeps the fixed exits |
| `strategy.atr.period` | `14` | ATR period (candles) |
| `strategy.atr.stop_mult` | `2.0` | Stop-loss sits this many ATRs below the entry |
| `strategy.atr.take_profit_mult` | `3.0` | Take-profit sits this many ATRs above the entry |
| `strategy.vwap.enabled` | `false` | When `true`, signal-variant (EMA / RSI + MACD / Bollinger / Ichimoku) BUY signals only become entries when the close clears the VWAP (see below); `false` keeps every signal |
| `strategy.vwap.mode` | `rolling` | `rolling` = last `period` candles; `session` = anchored at each UTC day's first candle |
| `strategy.vwap.period` | `24` | Rolling VWAP window (candles) |
| `strategy.vwap.side` | `above` | Entries only at/above the VWAP; `below` flips it (mean-reversion) |
| `strategy.vwap.band_pct` | `0.0` | Extra margin the close must clear the VWAP by, in percent |
| `risk.position_size_pct` | `10.0` | % of balance used per trade (clamped to 0–100%: never spends past the balance) |
| `risk.dynamic_sizing.enabled` | `false` | When `true`, `position_size_pct` is replaced by risk-based sizing (see below); `false` keeps the fixed size |
| `risk.dynamic_sizing.risk_pct` | `0.2` | Target loss, % of equity, if the ATR stop is hit |
| `risk.dynamic_sizing.min_position_pct` | `2.0` | Smallest position dynamic sizing will take, % of equity |
| `risk.dynamic_sizing.max_position_pct` | `25.0` | Largest position dynamic sizing will take, % of equity (never above 100%) |
| `risk.portfolio_breaker.enabled` | `false` | When `true`, halt ALL symbols (close every position, no new entries) at the drawdown below; `false` keeps trading (see below) |
| `risk.portfolio_breaker.max_drawdown_pct` | `10.0` | Combined-equity drawdown from peak that trips the breaker; `0`/invalid disables it |
| `risk.max_daily_loss_pct` | `2.0` | Halt new trades for the day past this loss; `0`/negative disables the halt |
| `risk.fee_pct` | `0.1` | Taker fee applied in simulations (must be >= 0 and < 100; unusable values refuse to start — see the 2026-12-27 fix) |
| `account.starting_balance_usdt` | `1000.0` | Virtual / backtest starting cash |
| `binance.base_url` | `https://data-api.binance.vision` | Public market-data endpoint |
| `binance.testnet` | `true` | Live mode uses the Spot Testnet |
| `live.enabled` / `live.confirm` | `false` / `""` | Live-trading gates (see above) |
| `paper.poll_seconds` | `10` | Seconds between price checks |
| `paper.log_file` | `paper_trades.csv` | Simulated-trade log |
| `alerts.enabled` | `true` | Emit trade alerts in paper/live mode (`--alerts` / `--no-alerts` override for one run; backtests need `--alerts`) |
| `alerts.log_file` | `alerts.log` | Alert JSON lines are appended here (in addition to stdout) |
| `alerts.webhook_url` | `""` | Optional webhook URL: each alert JSON is POSTed here; empty = no POST, alerts stay local |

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

### Bollinger Bands mean reversion (`--strategy bollinger`)

- **Buy** when the previous close was at/below the lower band
  (20-candle SMA − 2 population standard deviations of closes)
  and this close is back above it — the re-cross, not the first
  touch, so a dip still falling through the band never buys. A
  flat window (std 0, all bands equal) signals nothing.
- **Sell** when the close reaches the middle band (the SMA): the
  mean the trade bet on reverting to — or when the price hits
  the stop-loss / take-profit / trailing stop, which on the
  2026-12-23 downtrend window ended most trades first.
  Backtest-only, like RSI + MACD / grid / DCA — paper/live still
  run the EMA strategy.

### Ichimoku Cloud (`--strategy ichimoku`)

- **Lines**: Tenkan-sen = midpoint of the highest high / lowest
  low over 9 candles, Kijun-sen the same over 26; Senkou Span A
  = the Tenkan/Kijun midpoint and Span B the 52-candle
  midpoint, both displaced 26 candles **forward** — the cloud
  on a candle was computed 26 candles earlier, so it is known
  in advance and there is no look-ahead. Chikou Span is the
  close plotted 26 candles back; as a confirmation it reads
  "close above the close 26 candles ago".
- **Buy** on a Tenkan/Kijun cross up, or on the close crossing
  above the cloud top while Tenkan is already above Kijun —
  either way only with the close **above the cloud top** and
  Chikou confirming. Crosses inside or below the cloud (the
  classic neutral/weak signals) never buy.
- **Sell** on a Tenkan/Kijun cross down or the close crossing
  below the cloud bottom — or when the price hits the
  stop-loss / take-profit / trailing stop, which on the
  2026-12-27 window ended most trades first. Backtest-only,
  like RSI + MACD / Bollinger / grid / DCA — paper/live still
  run the EMA strategy. Its warm-up is the longest here
  (52 + 26 + 2 = 80 candles before the first traded candle).

### Grid (`--strategy grid`)

- **Buy** when a candle's low touches an empty buy level below the
  anchor price (the first candle's close): the lot fills at the
  level price, deploying `capital_per_grid_pct` of the starting
  balance.
- **Sell** when a later candle's high touches that lot's sell
  level, one spacing above its buy level. The slot re-arms, so the
  same level can trade again — including in the same candle, when
  the candle's range covers both the sell level and the buy level
  below it (the backtester assumes the full range was traversed,
  the same convention as the stop-loss / take-profit checks).
- **No stop-loss / take-profit / trailing stop**: the only exits
  are the sell levels and the close-at-end. The max-daily-loss
  halt still applies to new grid buys, and the 0.1% fee applies on
  both sides — so a round trip nets `spacing_pct` minus 0.2% in
  fees, and a spacing below 0.2% loses money on every round trip.

### DCA (`--strategy dca`)

- **Buy** a fixed amount (`amount_pct` of the starting balance)
  on the first candle and then every `interval_candles` candles,
  at that candle's close, whatever the price. Buys blend into one
  stack; its average cost is total spent / total qty, fees
  included. When the cash left is less than the fixed amount the
  remainder is spent instead of skipping the buy.
- **Sell** the whole stack when a candle's high reaches
  `take_profit_pct` above that average cost (at the level, like
  the grid's sell levels); the next scheduled buy — including
  one on that same candle — starts a fresh cycle.
  `take_profit_pct: 0` disables the exit (pure accumulation).
- **No stop-loss / trailing stop**: in a falling market the buys
  keep coming until the cash runs out or `max_buys_per_cycle`
  caps the cycle. The max-daily-loss halt and the portfolio
  breaker still apply to new buys. Backtest-only, like the grid —
  paper/live still run the EMA strategy.

The signal variants (EMA, RSI + MACD, Bollinger, Ichimoku) share the same risk controls:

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
- **ATR-based stop-loss / take-profit** (2026-12-11, off by
  default): with `strategy.atr.enabled: true` (or `bot.py backtest
  --atr` / `backtest.py --atr`), the fixed stop-loss / take-profit
  percents are replaced by levels from the Average True Range
  frozen at entry — stop at `entry − stop_mult × ATR` (default
  2.0×), take-profit at `entry + take_profit_mult × ATR` (default
  3.0×), ATR period 14. The exits widen in volatile markets and
  tighten in calm ones instead of one fixed percent for every
  regime. The trailing stop still applies on top, and the exit
  priority stays stop-loss → trailing stop → take-profit → signal.
  When the ATR at entry is missing or not positive (e.g. too few
  candles), that trade falls back to the fixed exits. The grid
  strategy has no ATR exits — its only exits are its sell levels.
  `--atr-stop-mult` / `--atr-take-profit-mult` override the
  multiples for one run (and imply `--atr`).
- **Dynamic position sizing by volatility** (2026-12-12, off by
  default): with `risk.dynamic_sizing.enabled: true` (or
  `bot.py backtest --dynamic-sizing` / `backtest.py
  --dynamic-sizing`), the fixed `position_size_pct` is replaced by
  `risk_pct` of equity divided by the stop distance
  (`strategy.atr.stop_mult` × ATR as a fraction of price, ATR
  period `strategy.atr.period`), clamped to
  `[min_position_pct, max_position_pct]` of equity and never above
  100% (long-only spot, no leverage). A volatile market gets a
  smaller position, a calm one a larger position, for the same
  dollar loss if the ATR stop is hit; at the clamps the realised
  risk sits below/above target instead. It composes with the ATR
  exits but does not require them — with fixed exits the ATR stop
  distance is still the volatility measure, so a sized-up position
  can risk more than `risk_pct` at the fixed stop. When the ATR is
  missing or not positive, that trade falls back to the fixed
  percent. The grid strategy ignores it (each level deploys
  `capital_per_grid_pct`). `--sizing-risk-pct` /
  `--sizing-min-pct` / `--sizing-max-pct` override the parameters
  for one run (and imply `--dynamic-sizing`).
- **Portfolio max-drawdown circuit breaker** (2026-12-13, off by
  default): with `risk.portfolio_breaker.enabled: true` (or
  `bot.py backtest --portfolio-breaker` / `backtest.py
  --portfolio-breaker`), the combined mark-to-market equity of
  every symbol — paper: all `symbols`, checked once per poll
  round; backtest: all `--symbols`, stepped together candle by
  candle; live: the single symbol's tracked equity — is measured
  against its running peak, seeded with the combined starting
  balance. When the drawdown from the peak reaches
  `max_drawdown_pct` (default 10%), the breaker latches for the
  rest of the run: every open position is closed at the current
  price (exit reason `portfolio-breaker`), a halt alert with
  reason `portfolio-drawdown` fires, and no new entry opens on
  any symbol. There is no auto-reset; restart the run to re-arm
  it. A threshold of 0, negative or invalid disables it instead
  of halting on the first tick. Backtest summaries record
  `portfolio_breaker_triggered`, the trigger time, the peak
  equity and the worst drawdown. It composes with every strategy
  (grid lots are closed too) and sits on top of the per-trade
  exits and the daily halt below, which cannot see losses adding
  up across symbols. `--portfolio-max-drawdown-pct` overrides the
  threshold for one backtest run (and implies
  `--portfolio-breaker`).
- **VWAP entry filter** (2026-12-19, off by default): with
  `strategy.vwap.enabled: true` (or `bot.py backtest --vwap` /
  `backtest.py --vwap`), a BUY signal from a signal variant
  (EMA / RSI + MACD / Bollinger / Ichimoku) only becomes an
  entry when the candle's close clears
  the Volume-Weighted Average Price on the configured side —
  default at/above the rolling 24-candle VWAP (typical price
  (high+low+close)/3 weighted by candle volume), so the
  volume-weighted trend has to agree with the crossover instead
  of buying into a volume-backed downtrend. `mode: session`
  anchors the VWAP at each UTC day's first candle (the classic
  intraday VWAP; the first day of a fetched window may be a
  partial session), `side: below` buys only under the VWAP
  (mean-reversion), and `band_pct` demands a margin past it.
  Entries only: exits are never filtered, the grid and DCA
  ignore it (no signals), and paper/live gate BUYs the same way
  against the last closed candle's VWAP (halt alert reason
  `vwap-filter`). A candle with no VWAP — warm-up, or zero
  volume in the window — blocks the entry rather than trading
  unfiltered. Backtest summaries record `vwap_filtered_buys`,
  how many BUY signals the filter removed. `--vwap-mode` /
  `--vwap-period` / `--vwap-side` / `--vwap-band-pct` override
  the parameters for one run (and imply `--vwap`).
- **Daily loss halt**: if realised losses in one UTC day reach
  `max_daily_loss_pct` of the starting balance, no new trades open until
  the next day. A threshold of `0` (or negative) disables the halt.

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
- **Paper phantom BUY (fixed 2026-12-08):** a BUY signal arriving
  with no cash to spend (e.g. a 100% position size had spent the
  whole balance) opened a zero-quantity "position", counted a trade
  and wrote a BUY row with qty 0.000000 to `paper_trades.csv`. The
  backtester already guarded this with `spend > 0`; paper mode now
  ignores the signal instead. Covered by `test_multi_symbol.py`
  (now 40 checks, no keys/network). The fix touches only paper
  mode; backtest numbers are unchanged.
- **Paper log SELL rows (fixed 2026-12-07):** `paper_trades.csv`
  SELL rows used to log the pre-sale quantity in `position_qty`
  even though the position was already closed — the row was written
  before the position state was reset. SELL rows now log
  `position_qty` 0.000000. The trade itself (cash, P&L) was always
  correct; only the logged position column was wrong. Covered by
  `test_alerts.py` (25 checks, no keys/network).
- The bot polls with REST requests (no websocket), so it is simple and
  robust, but it reacts at most once per poll interval.

## Files

| File | Purpose |
|---|---|
| `bot.py` | CLI: `backtest` / `paper` / `live` / `report` / `tune` / `walkforward` modes |
| `report.py` | Performance report from a backtest or paper trade log (`bot.py report`) |
| `test_report.py` | Offline tests for the performance report (no keys/network) |
| `alerts.py` | Trade alerts: structured JSON entry/exit/halt events to stdout, `alerts.log`, optional webhook |
| `test_alerts.py` | Offline tests for trade alerts + the paper SELL-log fix (no keys/network) |
| `test_partial_fill.py` | Mock tests for the live partial-fill fix (no keys/network) |
| `test_multi_symbol.py` | Offline tests for multi-symbol backtests + the forming-candle fix, the short-data warm-up guard, and the multi-symbol paper step (no keys/network) |
| `backtest.py` | Backtest engine (also runnable standalone); `--strategy` / `--compare` / `--symbols` |
| `test_grid.py` | Offline tests for the grid strategy (no keys/network) |
| `tune.py` | Parameter tuning: grid-sweep EMA / RSI + MACD parameters over the same klines and rank the combinations (`bot.py tune` / `tune.py`) |
| `test_tune.py` | Offline tests for parameter tuning + the empty-symbol-list fix (no keys/network) |
| `walkforward.py` | Walk-forward validation: tune on each rolling train window, test unchanged on the next (`bot.py walkforward` / `walkforward.py`) |
| `test_walkforward.py` | Offline tests for walk-forward validation + the trailing-stop invalid-percent fix (no keys/network) |
| `test_atr.py` | Offline tests for the ATR-based stop-loss / take-profit (no keys/network) |
| `test_dynamic_sizing.py` | Offline tests for dynamic position sizing + the ATR stop-below-zero fix (no keys/network) |
| `test_portfolio_breaker.py` | Offline tests for the portfolio max-drawdown circuit breaker + the position-size clamp fix (no keys/network) |
| `test_dca.py` | Offline tests for the DCA strategy + the grid-levels invalid-input fix (no keys/network) |
| `test_vwap.py` | Offline tests for the VWAP entry filter + the max-daily-loss zero-threshold fix (no keys/network) |
| `test_bollinger.py` | Offline tests for the Bollinger variant + the inverted fixed-exit fix (no keys/network) |
| `test_ichimoku.py` | Offline tests for the Ichimoku variant + the unusable-fee fix (no keys/network) |
| `strategy.py` | EMA + RSI, RSI + MACD, Bollinger and Ichimoku indicators and signals, plus shared exit/sizing helpers |
| `market.py` | Public Binance market-data helpers |
| `config.yaml` | All strategy, risk and account settings |
| `.env.example` | Template for API keys (copy to `.env`) |
| `requirements.txt` | Pinned dependencies |

## License

MIT — see [LICENSE](LICENSE).
