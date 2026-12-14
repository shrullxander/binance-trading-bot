"""Walk-forward validation — tune on the past, test on what follows.

Parameter tuning (tune.py) picks the best parameter set *on the
window it swept*, which is exactly how a strategy gets overfit: a
set that wins in-sample by a tenth of a percent is usually noise.
Walk-forward validation is the check that warning asks for. The
fetched candles are cut into sequential folds; for each fold the
parameters are tuned on a rolling train window only, then the
winning set is run unchanged on the test window that immediately
follows it (out-of-sample — data the tuning never saw). The next
fold's train window rolls forward over the previous test window,
as it would in real use: by then, that data is history.

    python walkforward.py [--symbol BTCUSDT]
                          [--symbols BTCUSDT,ETHUSDT,SOLUSDT]
                          [--strategy ema|rsi_macd] [--folds 3]
                          [--train-pct 50] [--limit 1000]
                          [--save-json walkforward_results.json]
    python bot.py walkforward [...]

Defaults: the config `symbols` list, EMA strategy, 3 folds, each
train window 50% of the fetched candles, so on the default 1000
1h candles each fold tunes on 500 candles and is tested on the
next ~166. The swept grid is tune.py's default grid for the
strategy (24 EMA / 16 RSI + MACD combinations per fold). Every
fold also runs the untouched default config on the same test
window, plus that window's buy & hold, so the tuned set has to
beat two honest baselines out-of-sample, not just in-sample.

Reading the aggregate: the out-of-sample return compounds the
per-fold test returns (the test windows are sequential and
non-overlapping, so compounding is the return of carrying capital
fold to fold). Each fold still starts from the config starting
balance, drops its own indicator warm-up candles, and closes any
open position at the fold's last candle (the backtester's
close-at-end), so the compounded figure is an approximation of a
continuous run, not an exact replay of one. The worst fold
max-drawdown is reported as-is; no combined equity curve is
claimed. And the standing warning still applies: walk-forward
shrinks the overfitting risk, it does not remove it — a set that
survives three folds on one symbol in one regime has earned a
paper-trading look, not live money.
"""

import argparse
import json
import math

from backtest import load_config, resolve_symbols, run_backtest
from tune import (DEFAULT_MAX_COMBOS, TUNE_STRATEGIES, apply_params,
                  ema_param_grid, format_params, load_tuning_frame,
                  rsi_macd_param_grid, tune_strategy)

DEFAULT_FOLDS = 3
DEFAULT_TRAIN_PCT = 50.0
# A train or test segment shorter than this cannot carry the
# indicator warm-up (EMA needs 28 candles, RSI + MACD 37) plus any
# meaningful trading after it.
MIN_SEGMENT_CANDLES = 50


def fold_windows(n_candles, folds=DEFAULT_FOLDS,
                 train_pct=DEFAULT_TRAIN_PCT,
                 min_segment=MIN_SEGMENT_CANDLES):
    """Rolling (train_start, train_end, test_start, test_end) index
    windows over ``n_candles`` candles.

    Each train window is ``train_pct`` percent of the whole frame,
    fixed in size and rolling forward by one test window per fold;
    each test window starts exactly where its train window ends
    (no gap, no overlap — tuning never sees its own test data),
    and the test windows are sequential and non-overlapping. The
    last test window absorbs the remainder candles when the split
    is not exact, so no fetched candle after the first train
    window is left untested. Raises ValueError on an unusable
    fold count / train percent, or when a segment would be
    shorter than ``min_segment`` candles.
    """
    if isinstance(folds, bool) or int(folds) != folds or folds < 1:
        raise ValueError(
            f"folds must be a positive integer, got {folds!r}")
    folds = int(folds)
    try:
        train_pct = float(train_pct)
    except (TypeError, ValueError):
        raise ValueError(
            f"train-pct must be a number, got {train_pct!r}")
    if not math.isfinite(train_pct) or not 0.0 < train_pct < 100.0:
        raise ValueError(
            f"train-pct must be between 0 and 100 (exclusive), "
            f"got {train_pct!r}")
    n_candles = int(n_candles)
    train_size = int(n_candles * train_pct / 100.0)
    test_size = (n_candles - train_size) // folds
    if train_size < min_segment or test_size < min_segment:
        raise ValueError(
            f"not enough candles for {folds} walk-forward fold(s): "
            f"{n_candles} fetched gives a {train_size}-candle train "
            f"window and {test_size}-candle test windows, but each "
            f"segment needs at least {min_segment} (indicator "
            f"warm-up plus trading room) — fetch more with --limit, "
            f"use fewer --folds, or move --train-pct")
    windows = []
    for i in range(folds):
        test_start = train_size + i * test_size
        test_end = n_candles if i == folds - 1 else test_start + test_size
        windows.append((test_start - train_size, test_start,
                        test_start, test_end))
    return windows


def _compound_pct(returns_pct):
    """Compound sequential percent returns into one percent."""
    factor = 1.0
    for ret in returns_pct:
        factor *= 1.0 + ret / 100.0
    return round((factor - 1.0) * 100.0, 2)


def _segment_fields(summary):
    """The comparable numbers of one backtest summary."""
    return {
        "total_return_pct": summary["total_return_pct"],
        "final_balance_usdt": summary["final_balance_usdt"],
        "trades": summary["trades"],
        "wins": summary["wins"],
        "losses": summary["losses"],
        "win_rate_pct": summary["win_rate_pct"],
        "max_drawdown_pct": summary["max_drawdown_pct"],
        "buy_and_hold_pct": summary["buy_and_hold_pct"],
        "candles": summary["candles"],
        "period_start": summary["period_start"],
        "period_end": summary["period_end"],
    }


def walk_forward(cfg, df, symbol, interval, strategy_name="ema",
                 folds=DEFAULT_FOLDS, train_pct=DEFAULT_TRAIN_PCT,
                 combos=None, max_combos=DEFAULT_MAX_COMBOS):
    """Run walk-forward validation on one fetched frame.

    Per fold: tune ``combos`` (default: tune.py's grid for the
    strategy) on the train window, run the winning set unchanged
    on the following test window, and run the untouched default
    config on that same test window as the baseline. Returns a
    report dict with one entry per fold plus an aggregate whose
    out-of-sample / baseline / buy-and-hold returns compound the
    sequential test windows. ``df`` is never mutated.
    """
    if strategy_name not in TUNE_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy_name!r} "
                         f"(expected one of {TUNE_STRATEGIES}; the "
                         f"grid has no tuned parameters to validate)")
    if combos is None:
        combos = (ema_param_grid() if strategy_name == "ema"
                  else rsi_macd_param_grid())
    windows = fold_windows(len(df), folds=folds, train_pct=train_pct)
    fold_reports = []
    for i, (train_start, train_end, test_start, test_end) in enumerate(
            windows, start=1):
        train_df = df.iloc[train_start:train_end]
        test_df = df.iloc[test_start:test_end]
        rows = tune_strategy(cfg, train_df.copy(), symbol, interval,
                             strategy_name, combos,
                             max_combos=max_combos)
        best = rows[0]
        tuned_cfg = apply_params(cfg, strategy_name, best["params"])
        oos_summary, _ = run_backtest(
            tuned_cfg, symbol=symbol, interval=interval,
            strategy_name=strategy_name, df=test_df.copy())
        base_summary, _ = run_backtest(
            cfg, symbol=symbol, interval=interval,
            strategy_name=strategy_name, df=test_df.copy())
        fold_reports.append({
            "fold": i,
            "train_candles": int(train_end - train_start),
            "test_candles": int(test_end - test_start),
            "train_period_start": train_df.index[0].isoformat(),
            "train_period_end": train_df.index[-1].isoformat(),
            "test_period_start": test_df.index[0].isoformat(),
            "test_period_end": test_df.index[-1].isoformat(),
            "params": dict(best["params"]),
            "params_str": format_params(strategy_name, best["params"]),
            "in_sample": {
                "total_return_pct": best["total_return_pct"],
                "trades": best["trades"],
                "wins": best["wins"],
                "losses": best["losses"],
                "win_rate_pct": best["win_rate_pct"],
                "max_drawdown_pct": best["max_drawdown_pct"],
                "profit_factor": best["profit_factor"],
                "buy_and_hold_pct": best["buy_and_hold_pct"],
            },
            "out_of_sample": _segment_fields(oos_summary),
            "baseline_default": _segment_fields(base_summary),
        })
    oos = [f["out_of_sample"] for f in fold_reports]
    base = [f["baseline_default"] for f in fold_reports]
    trades = sum(s["trades"] for s in oos)
    wins = sum(s["wins"] for s in oos)
    aggregate = {
        "folds": len(fold_reports),
        "combos_per_fold": len(combos),
        "mean_in_sample_return_pct": round(
            sum(f["in_sample"]["total_return_pct"]
                for f in fold_reports) / len(fold_reports), 2),
        "mean_out_of_sample_return_pct": round(
            sum(s["total_return_pct"] for s in oos) / len(oos), 2),
        "compounded_out_of_sample_return_pct": _compound_pct(
            [s["total_return_pct"] for s in oos]),
        "compounded_baseline_return_pct": _compound_pct(
            [s["total_return_pct"] for s in base]),
        "compounded_buy_and_hold_pct": _compound_pct(
            [s["buy_and_hold_pct"] for s in oos]),
        "out_of_sample_trades": trades,
        "out_of_sample_wins": wins,
        "out_of_sample_losses": sum(s["losses"] for s in oos),
        "out_of_sample_win_rate_pct": (
            round(100.0 * wins / trades, 2) if trades else 0.0),
        "worst_out_of_sample_max_drawdown_pct": min(
            s["max_drawdown_pct"] for s in oos),
        "baseline_trades": sum(s["trades"] for s in base),
    }
    return {
        "strategy": strategy_name,
        "symbol": symbol,
        "interval": interval,
        "candles": int(len(df)),
        "period_start": df.index[0].isoformat(),
        "period_end": df.index[-1].isoformat(),
        "train_pct": float(train_pct),
        "folds": fold_reports,
        "aggregate": aggregate,
    }


def print_walk_forward(report):
    """Print one symbol's walk-forward report."""
    agg = report["aggregate"]
    print(f"\n===== Walk-forward [{report['strategy']}]: "
          f"{report['symbol']} {report['interval']} =====")
    print(f"Period: {report['period_start'][:16].replace('T', ' ')} -> "
          f"{report['period_end'][:16].replace('T', ' ')} "
          f"({report['candles']} candles, {agg['folds']} fold(s), "
          f"train {report['train_pct']:g}% rolling, "
          f"{agg['combos_per_fold']} combos tuned per fold)")
    print("Each fold tunes on its train window only, then runs the "
          "winning set unchanged on the next window; the default "
          "config and buy & hold cover that same test slice (each "
          "run drops its own indicator warm-up candles first, so "
          "effective starts differ by a few candles).")
    header = (f"{'Fold':>4}  {'Train ret %':>11} {'(tr)':>5}  "
              f"{'OOS ret %':>9} {'(tr)':>5} {'Win %':>6} "
              f"{'OOS maxDD %':>11}  {'Default %':>9} {'B&H %':>8}")
    print(header)
    print("-" * len(header))
    for fold in report["folds"]:
        ins = fold["in_sample"]
        oos = fold["out_of_sample"]
        base = fold["baseline_default"]
        print(f"{fold['fold']:>4}  {ins['total_return_pct']:+11.2f} "
              f"{ins['trades']:>5}  {oos['total_return_pct']:+9.2f} "
              f"{oos['trades']:>5} {oos['win_rate_pct']:6.1f} "
              f"{oos['max_drawdown_pct']:11.2f}  "
              f"{base['total_return_pct']:+9.2f} "
              f"{oos['buy_and_hold_pct']:+8.2f}")
        print(f"      train {fold['train_period_start'][:16]} -> "
              f"{fold['train_period_end'][:16]} "
              f"({fold['train_candles']} candles); test "
              f"{fold['test_period_start'][:16]} -> "
              f"{fold['test_period_end'][:16]} "
              f"({fold['test_candles']} candles)")
        print(f"      best on train: {fold['params_str']}")
    print(f"\nMean return: in-sample "
          f"{agg['mean_in_sample_return_pct']:+.2f}% -> out-of-sample "
          f"{agg['mean_out_of_sample_return_pct']:+.2f}% per fold")
    print(f"Compounded OOS (tuned):   "
          f"{agg['compounded_out_of_sample_return_pct']:+.2f}% "
          f"({agg['out_of_sample_trades']} trades, "
          f"{agg['out_of_sample_wins']} wins / "
          f"{agg['out_of_sample_losses']} losses, win rate "
          f"{agg['out_of_sample_win_rate_pct']:.1f}%, worst fold "
          f"max DD {agg['worst_out_of_sample_max_drawdown_pct']:.2f}%)")
    print(f"Compounded OOS (default): "
          f"{agg['compounded_baseline_return_pct']:+.2f}% "
          f"({agg['baseline_trades']} trades)")
    print(f"Compounded buy & hold:    "
          f"{agg['compounded_buy_and_hold_pct']:+.2f}%")
    print("=" * len(header) + "\n")


def add_walkforward_arguments(parser):
    """Shared --walkforward flags for `walkforward.py` / `bot.py`."""
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--symbol", default=None,
                        help="Single symbol (default: config symbols "
                             "list).")
    parser.add_argument("--symbols", default=None,
                        help="Comma-separated symbols, e.g. "
                             "BTCUSDT,ETHUSDT,SOLUSDT (overrides "
                             "--symbol and config symbols).")
    parser.add_argument("--interval", default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="Candles to fetch per symbol (default: "
                             "config limit, 1000).")
    parser.add_argument("--strategy", default="ema",
                        choices=list(TUNE_STRATEGIES),
                        help="Which variant to validate (default: ema).")
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS,
                        help="Sequential train/test folds "
                             f"(default: {DEFAULT_FOLDS}).")
    parser.add_argument("--train-pct", type=float,
                        default=DEFAULT_TRAIN_PCT,
                        help="Each rolling train window as %% of the "
                             f"fetched candles (default: "
                             f"{DEFAULT_TRAIN_PCT:g}).")
    parser.add_argument("--max-combos", type=int,
                        default=DEFAULT_MAX_COMBOS,
                        help="Refuse a tuning grid bigger than this "
                             f"many combinations (default: "
                             f"{DEFAULT_MAX_COMBOS}).")
    parser.add_argument("--save-json", default=None,
                        help="Optional JSON path to save the full "
                             "per-symbol reports.")
    return parser


def run_from_args(args, cfg):
    """Shared entry point for `walkforward.py` and `bot.py`."""
    symbols = resolve_symbols(cfg, args.symbols, args.symbol)
    interval = args.interval or cfg["interval"]
    limit = args.limit or cfg.get("limit", 1000)
    reports = {}
    for symbol in symbols:
        df = load_tuning_frame(cfg, symbol, interval, limit)
        report = walk_forward(cfg, df, symbol, interval,
                              strategy_name=args.strategy,
                              folds=args.folds,
                              train_pct=args.train_pct,
                              max_combos=args.max_combos)
        print_walk_forward(report)
        reports[symbol] = report
    if args.save_json:
        with open(args.save_json, "w", encoding="utf-8") as fh:
            json.dump(reports, fh, indent=2)
        print(f"[walkforward] Full reports saved to {args.save_json}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Walk-forward validation: tune parameters on "
                    "each train window, test them unchanged on the "
                    "window that follows.")
    add_walkforward_arguments(parser)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    return run_from_args(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
