"""Parameter tuning — grid-sweep strategy parameters over real klines.

Runs the backtester once per parameter combination on the SAME fetched
candles (the klines are loaded once and reused), then prints a ranked
table per strategy: total return, win rate, profit factor, max
drawdown and trade count, plus the best parameter set per strategy.

    python tune.py [--strategy ema|rsi_macd|both] [--symbol BTCUSDT]
                   [--limit 1000] [--save-json tune_results.json]
    python bot.py tune [--strategy ...] [...]

Swept parameters
----------------
EMA: ema_fast / ema_slow windows, RSI period and overbought
threshold, stop-loss / take-profit, trailing-stop distance and
activation. RSI + MACD: MACD fast / slow / signal, RSI period and
oversold / overbought band, plus the same exits. Every combination
shares the same fees, position sizing and max-daily-loss halt as the
backtest — only the swept parameters differ.

The grid is a cartesian product, so its size multiplies fast: the
defaults are 24 EMA combos + 16 RSI + MACD combos (40 runs, well
under a minute on 1000 candles). --max-combos (default 200) refuses
a grid bigger than that instead of silently running for an hour —
narrow the lists with the --*-flags to sweep more finely.

An honest warning, carried over from the README: tuning picks the
best parameters *on this window*. A set that wins here by a tenth
of a percent is usually noise, not an edge — the default parameters
were kept because they also held up on the preceding 1000-candle
window, and a tuned set should be checked the same way (re-run
``tune`` on a different --limit / window) before anyone trusts it.
"""

import argparse
import copy
import itertools
import json

from backtest import load_config, run_backtest
from market import (DEFAULT_BASE_URL, drop_forming_candle, get_klines,
                    klines_to_df)

TUNE_STRATEGIES = ("ema", "rsi_macd")
DEFAULT_MAX_COMBOS = 200

# Exit keys shared by both variants; they live at strategy top level.
_EXIT_KEYS = ("stop_loss_pct", "take_profit_pct", "trailing_stop_pct",
              "trailing_activation_pct")
_EMA_KEYS = ("ema_fast", "ema_slow", "rsi_period", "rsi_overbought")
_RSI_MACD_KEYS = ("macd_fast", "macd_slow", "macd_signal", "rsi_period",
                  "rsi_oversold", "rsi_overbought")


def parse_number_list(value, cast=float):
    """Parse a comma-separated list like "8,12,20" into numbers.

    ``cast`` is int for periods (EMA/MACD/RSI windows) and float for
    percents. Raises ValueError on an empty list or a value that does
    not parse — a mistyped grid should fail loudly, not silently run
    with one combination.
    """
    if value is None:
        raise ValueError("parameter list must not be empty")
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(cast(part))
        except (TypeError, ValueError):
            raise ValueError(
                f"bad parameter value {part!r} in {value!r}")
    if not out:
        raise ValueError(f"empty parameter list {value!r}")
    return out


def _product(sweeps):
    """Cartesian product of {name: [values]} as a list of dicts."""
    names = list(sweeps)
    return [dict(zip(names, combo))
            for combo in itertools.product(*(sweeps[n] for n in names))]


def ema_param_grid(ema_fast=(8, 12, 20), ema_slow=(26, 50),
                   rsi_period=(14,), rsi_overbought=(60, 70),
                   stop_loss_pct=(2.0,), take_profit_pct=(4.0,),
                   trailing_stop_pct=(0.0, 1.0),
                   trailing_activation_pct=(2.0,)):
    """EMA parameter combinations (default: 24)."""
    return _product({
        "ema_fast": list(ema_fast), "ema_slow": list(ema_slow),
        "rsi_period": list(rsi_period),
        "rsi_overbought": list(rsi_overbought),
        "stop_loss_pct": list(stop_loss_pct),
        "take_profit_pct": list(take_profit_pct),
        "trailing_stop_pct": list(trailing_stop_pct),
        "trailing_activation_pct": list(trailing_activation_pct),
    })


def rsi_macd_param_grid(macd_fast=(9, 12), macd_slow=(26,),
                        macd_signal=(9, 14), rsi_period=(14,),
                        rsi_oversold=(25, 30), rsi_overbought=(70,),
                        stop_loss_pct=(2.0,), take_profit_pct=(4.0,),
                        trailing_stop_pct=(0.0, 1.0),
                        trailing_activation_pct=(2.0,)):
    """RSI + MACD parameter combinations (default: 16)."""
    return _product({
        "macd_fast": list(macd_fast), "macd_slow": list(macd_slow),
        "macd_signal": list(macd_signal),
        "rsi_period": list(rsi_period),
        "rsi_oversold": list(rsi_oversold),
        "rsi_overbought": list(rsi_overbought),
        "stop_loss_pct": list(stop_loss_pct),
        "take_profit_pct": list(take_profit_pct),
        "trailing_stop_pct": list(trailing_stop_pct),
        "trailing_activation_pct": list(trailing_activation_pct),
    })


def check_grid_size(combos, max_combos=DEFAULT_MAX_COMBOS):
    """Refuse an oversized grid instead of running it for an hour."""
    if len(combos) > max_combos:
        raise ValueError(
            f"parameter grid has {len(combos)} combinations, over the "
            f"--max-combos limit of {max_combos} — narrow the swept "
            f"lists (e.g. fewer --ema-fast values) or raise --max-combos")
    return len(combos)


def apply_params(cfg, strategy_name, params):
    """Return a copy of cfg with one parameter combination applied.

    EMA keys go to strategy top level; RSI + MACD keys go under
    strategy.rsi_macd; the exit keys (stop-loss / take-profit /
    trailing stop) are top level for both. The input cfg is never
    mutated, so the same base config can be swept repeatedly.
    """
    if strategy_name not in TUNE_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy_name!r} "
                         f"(expected one of {TUNE_STRATEGIES})")
    tuned = copy.deepcopy(cfg)
    strat = tuned["strategy"]
    if strategy_name == "ema":
        for key in _EMA_KEYS:
            strat[key] = params[key]
    else:
        rm = strat.setdefault("rsi_macd", {})
        for key in _RSI_MACD_KEYS:
            rm[key] = params[key]
    for key in _EXIT_KEYS:
        strat[key] = params[key]
    return tuned


def profit_factor(trades):
    """Gross wins / gross losses from a trades DataFrame.

    Mirrors report.build_report: None when there are no losing
    trades (the factor is undefined, not infinite) or no trades at
    all, so the tuning table prints "—" instead of inventing a
    number.
    """
    if trades is None or trades.empty:
        return None
    gross_win = sum(float(t) for t in trades["pnl_usdt"] if t > 0)
    gross_loss = sum(float(t) for t in trades["pnl_usdt"] if t <= 0)
    if gross_loss >= 0:
        return None
    return round(gross_win / abs(gross_loss), 2)


def tune_strategy(cfg, df, symbol, interval, strategy_name, combos,
                  max_combos=DEFAULT_MAX_COMBOS):
    """Run every combination on the same frame; return ranked rows.

    Each row is the backtest summary for that combination plus its
    ``params`` dict and ``profit_factor``. Rows are sorted by total
    return, best first (the sort is stable, so ties keep grid
    order). ``df`` is copied per run — run_backtest slices it for
    warm-up, and the caller's frame must stay intact for the next
    combination. A too-short frame raises the same ValueError
    run_backtest raises, instead of returning an empty table.
    """
    check_grid_size(combos, max_combos)
    rows = []
    for params in combos:
        tuned = apply_params(cfg, strategy_name, params)
        summary, trades = run_backtest(tuned, symbol=symbol,
                                       interval=interval,
                                       strategy_name=strategy_name,
                                       df=df.copy())
        rows.append({
            "params": dict(params),
            "total_return_pct": summary["total_return_pct"],
            "final_balance_usdt": summary["final_balance_usdt"],
            "buy_and_hold_pct": summary["buy_and_hold_pct"],
            "trades": summary["trades"],
            "wins": summary["wins"],
            "losses": summary["losses"],
            "win_rate_pct": summary["win_rate_pct"],
            "max_drawdown_pct": summary["max_drawdown_pct"],
            "profit_factor": profit_factor(trades),
            "total_pnl_usdt": summary["total_pnl_usdt"],
            "candles": summary["candles"],
            "period_start": summary["period_start"],
            "period_end": summary["period_end"],
        })
    rows.sort(key=lambda r: r["total_return_pct"], reverse=True)
    return rows


def format_params(strategy_name, params):
    """One compact string for a parameter combination, for tables."""
    trail = params["trailing_stop_pct"]
    trail_s = ("off" if trail <= 0 else
               f"{trail:g}@{params['trailing_activation_pct']:g}")
    exits = (f"sl={params['stop_loss_pct']:g} "
             f"tp={params['take_profit_pct']:g} trail={trail_s}")
    if strategy_name == "ema":
        return (f"fast={params['ema_fast']} slow={params['ema_slow']} "
                f"rsi={params['rsi_period']} "
                f"ob={params['rsi_overbought']} {exits}")
    return (f"macd={params['macd_fast']}/{params['macd_slow']}/"
            f"{params['macd_signal']} rsi={params['rsi_period']} "
            f"os={params['rsi_oversold']} "
            f"ob={params['rsi_overbought']} {exits}")


def print_tuning_table(strategy_name, rows, symbol, interval):
    """Print one strategy's ranked table plus its best combination."""
    if not rows:
        print(f"[tune] {strategy_name}: no combinations ran.")
        return
    first = rows[0]
    print(f"\n===== Parameter tuning [{strategy_name}]: {symbol} "
          f"{interval} =====")
    print(f"Period: {first['period_start'][:16].replace('T', ' ')} -> "
          f"{first['period_end'][:16].replace('T', ' ')} "
          f"({first['candles']} candles; buy & hold "
          f"{first['buy_and_hold_pct']:+.2f}%)")
    print("Each combination drops its own warm-up candles, so periods "
          "differ by a few candles between rows (the header shows the "
          "best row's period).")
    print(f"Combinations: {len(rows)}, ranked by total return "
          f"(best first).")
    header = (f"{'#':>3}  {'Parameters':<52} {'Return %':>9} "
              f"{'Win %':>6} {'PF':>6} {'Max DD %':>9} {'Trades':>6}")
    print(header)
    print("-" * len(header))
    for i, row in enumerate(rows, start=1):
        pf = (f"{row['profit_factor']:.2f}"
              if row["profit_factor"] is not None else "—")
        print(f"{i:>3}  "
              f"{format_params(strategy_name, row['params']):<52} "
              f"{row['total_return_pct']:+9.2f} "
              f"{row['win_rate_pct']:6.1f} {pf:>6} "
              f"{row['max_drawdown_pct']:9.2f} {row['trades']:6d}")
    best = rows[0]
    pf = (f"{best['profit_factor']:.2f}"
          if best["profit_factor"] is not None else "—")
    print(f"\nBest {strategy_name}: {format_params(strategy_name, best['params'])} "
          f"({best['total_return_pct']:+.2f}%, win rate "
          f"{best['win_rate_pct']:.1f}%, profit factor {pf}, max "
          f"drawdown {best['max_drawdown_pct']:.2f}%, "
          f"{best['trades']} trades)")
    print("=" * len(header) + "\n")


def load_tuning_frame(cfg, symbol, interval, limit, base_url=None):
    """Fetch the klines once (closed candles only) for a tuning run."""
    base_url = base_url or cfg.get("binance", {}).get(
        "base_url", DEFAULT_BASE_URL)
    raw = get_klines(symbol, interval, limit=limit, base_url=base_url)
    return drop_forming_candle(klines_to_df(raw))


def build_grids(args):
    """Parameter grids for the requested strategies, from CLI flags."""
    grids = {}
    if args.strategy in ("ema", "both"):
        grids["ema"] = ema_param_grid(
            ema_fast=parse_number_list(args.ema_fast, int),
            ema_slow=parse_number_list(args.ema_slow, int),
            rsi_period=parse_number_list(args.rsi_period, int),
            rsi_overbought=parse_number_list(args.rsi_overbought, int),
            stop_loss_pct=parse_number_list(args.stop_loss),
            take_profit_pct=parse_number_list(args.take_profit),
            trailing_stop_pct=parse_number_list(args.trailing),
            trailing_activation_pct=parse_number_list(
                args.trailing_activation),
        )
    if args.strategy in ("rsi_macd", "both"):
        grids["rsi_macd"] = rsi_macd_param_grid(
            macd_fast=parse_number_list(args.macd_fast, int),
            macd_slow=parse_number_list(args.macd_slow, int),
            macd_signal=parse_number_list(args.macd_signal, int),
            rsi_period=parse_number_list(args.rsi_period, int),
            rsi_oversold=parse_number_list(args.rsi_oversold, int),
            rsi_overbought=parse_number_list(args.rsi_macd_overbought,
                                             int),
            stop_loss_pct=parse_number_list(args.stop_loss),
            take_profit_pct=parse_number_list(args.take_profit),
            trailing_stop_pct=parse_number_list(args.trailing),
            trailing_activation_pct=parse_number_list(
                args.trailing_activation),
        )
    return grids


def add_tune_arguments(parser):
    """Shared --tune flags for `tune.py` and `bot.py tune`."""
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", default=None,
                        help="Single symbol (default: config symbol).")
    parser.add_argument("--interval", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--strategy", default="both",
                        choices=["ema", "rsi_macd", "both"],
                        help="Which variant(s) to tune (default: both).")
    parser.add_argument("--ema-fast", default="8,12,20",
                        help="EMA fast windows to sweep (default: 8,12,20).")
    parser.add_argument("--ema-slow", default="26,50",
                        help="EMA slow windows to sweep (default: 26,50).")
    parser.add_argument("--rsi-period", default="14",
                        help="RSI period(s) to sweep (default: 14).")
    parser.add_argument("--rsi-overbought", default="60,70",
                        help="EMA RSI overbought threshold(s) to sweep "
                             "(default: 60,70).")
    parser.add_argument("--macd-fast", default="9,12",
                        help="MACD fast windows to sweep (default: 9,12).")
    parser.add_argument("--macd-slow", default="26",
                        help="MACD slow windows to sweep (default: 26).")
    parser.add_argument("--macd-signal", default="9,14",
                        help="MACD signal windows to sweep (default: 9,14).")
    parser.add_argument("--rsi-oversold", default="25,30",
                        help="RSI + MACD oversold threshold(s) to sweep "
                             "(default: 25,30).")
    parser.add_argument("--rsi-macd-overbought", default="70",
                        help="RSI + MACD overbought threshold(s) to sweep "
                             "(default: 70).")
    parser.add_argument("--stop-loss", default="2.0",
                        help="Stop-loss percent(s) to sweep (default: 2.0).")
    parser.add_argument("--take-profit", default="4.0",
                        help="Take-profit percent(s) to sweep "
                             "(default: 4.0).")
    parser.add_argument("--trailing", default="0,1.0",
                        help="Trailing-stop distance(s) in percent; 0 "
                             "means off (default: 0,1.0).")
    parser.add_argument("--trailing-activation", default="2.0",
                        help="Trailing-stop activation percent(s) to sweep "
                             "(default: 2.0).")
    parser.add_argument("--max-combos", type=int,
                        default=DEFAULT_MAX_COMBOS,
                        help="Refuse a grid bigger than this many "
                             f"combinations (default: {DEFAULT_MAX_COMBOS}).")
    parser.add_argument("--save-json", default=None,
                        help="Optional JSON path to save the full ranked "
                             "results (one entry per strategy).")
    return parser


def run_from_args(args, cfg):
    """Shared entry point for `tune.py` and `bot.py tune`."""
    symbol = (args.symbol.strip().upper() if args.symbol
              else str(cfg["symbol"]).strip().upper())
    interval = args.interval or cfg["interval"]
    limit = args.limit or cfg.get("limit", 1000)
    grids = build_grids(args)
    for name, combos in grids.items():
        check_grid_size(combos, args.max_combos)
    df = load_tuning_frame(cfg, symbol, interval, limit)
    results = {}
    for name in ("ema", "rsi_macd"):
        if name not in grids:
            continue
        rows = tune_strategy(cfg, df, symbol, interval, name,
                             grids[name], max_combos=args.max_combos)
        print_tuning_table(name, rows, symbol, interval)
        results[name] = rows
    if args.save_json:
        payload = {
            "symbol": symbol,
            "interval": interval,
            "candles": int(len(df)),
            "period_start": df.index[0].isoformat(),
            "period_end": df.index[-1].isoformat(),
            "strategies": {
                name: {"combos": rows, "best": rows[0] if rows else None}
                for name, rows in results.items()
            },
        }
        with open(args.save_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"[tune] Full ranked results saved to {args.save_json}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Grid-sweep strategy parameters over real klines "
                    "and rank the combinations by backtest return.")
    add_tune_arguments(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return run_from_args(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
