#!/usr/bin/env python3
"""Run the whole pipeline: load -> clean -> strategy -> metrics -> report.

Examples
    python main.py
    python main.py --strategy sma --fast 10 --slow 30 --capital 50000
    python main.py --source yfinance --symbol AAPL NVDA --start 2022-01-01 --end 2024-12-31
    python main.py --sweep
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

import data_loader
import metrics as mx
import strategy as st

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SYMBOLS = ["AAPL", "MSFT", "GOOGL"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _csv_ints(text: str) -> list[int]:
    try:
        vals = sorted({int(x) for x in text.replace(" ", "").split(",") if x})
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' must be comma-separated whole numbers, e.g. 5,10,20")
    if not vals or min(vals) < 1:
        raise argparse.ArgumentTypeError("grid values must be positive whole numbers")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Backtest trading strategies (SMA crossover, RSI mean reversion) on daily stock data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("data")
    g.add_argument("--source", choices=["csv", "yfinance"], default="csv",
                   help="csv = the raw broker file (cleaned); yfinance = live download")
    g.add_argument("--input", default=os.path.join(HERE, "prices.csv"), help="raw CSV (when --source csv)")
    g.add_argument("--symbol", nargs="+", metavar="TICKER",
                   help="tickers to run, e.g. --symbol AAPL MSFT (default: all in the CSV; "
                        "AAPL MSFT GOOGL for yfinance)")
    g.add_argument("--start", help="first date, YYYY-MM-DD (yfinance default: 3 years ago)")
    g.add_argument("--end", help="last date, YYYY-MM-DD, inclusive (yfinance default: today)")

    g = p.add_argument_group("strategy")
    g.add_argument("--strategy", choices=["sma", "rsi", "both"], default="both",
                   help="sma = SMA crossover, rsi = RSI mean reversion, both = run and compare")
    g.add_argument("--fast", type=int, default=20, help="fast SMA period (days)")
    g.add_argument("--slow", type=int, default=50, help="slow SMA period (days)")
    g.add_argument("--rsi-period", type=int, default=14, help="RSI look-back (days)")
    g.add_argument("--rsi-entry", type=float, default=30.0, help="buy when RSI falls below this")
    g.add_argument("--rsi-exit", type=float, default=55.0, help="sell when RSI rises above this")

    g = p.add_argument_group("simulation")
    g.add_argument("--capital", type=float, default=100_000.0, help="starting cash PER STOCK (USD)")
    g.add_argument("--cost", type=float, default=0.001, help="cost per buy and per sell (0.001 = 0.1%%)")
    g.add_argument("--risk-free", type=float, default=0.04, help="annual risk-free rate for Sharpe")
    g.add_argument("--execution", choices=["next_open", "close"], default="next_open",
                   help="next_open = fill at next day's open (no look-ahead); close = fill at signal-day close")
    g.add_argument("--fractional-shares", action="store_true", help="allow fractional shares (default: whole shares)")

    g = p.add_argument_group("parameter sweep (SMA crossover)")
    g.add_argument("--sweep", action="store_true", help="grid-search fast/slow SMA periods instead of a normal run")
    g.add_argument("--fast-grid", type=_csv_ints, default=[5, 10, 15, 20, 25, 30], help="fast periods to try")
    g.add_argument("--slow-grid", type=_csv_ints, default=[40, 50, 75, 100, 150, 200], help="slow periods to try")
    g.add_argument("--sweep-metric", choices=["sharpe_ratio", "total_return_pct", "cagr_pct"],
                   default="sharpe_ratio", help="what 'best' means")

    g = p.add_argument_group("output")
    g.add_argument("--output", default=os.path.join(HERE, "output"), help="output folder (created if missing)")
    g.add_argument("--no-plot", action="store_true", help="skip the PNG chart")
    return p


def _flatten_symbols(items):
    if not items:
        return None
    out = []
    for item in items:
        out += [s for s in item.replace(",", " ").split() if s]
    return out or None


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load_data(args) -> tuple[pd.DataFrame, dict]:
    symbols = _flatten_symbols(args.symbol)
    if args.source == "yfinance":
        start = args.start or (date.today() - timedelta(days=3 * 365)).isoformat()
        end = args.end or date.today().isoformat()
        symbols = symbols or DEFAULT_SYMBOLS
        print(f"Downloading {', '.join(symbols)} from Yahoo Finance ({start} to {end}) ...")
        df, report = data_loader.fetch_yfinance_with_report(symbols, start, end)
    else:
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"Input file not found: {args.input}")
        df, report = data_loader.load_prices_with_report(args.input)
        df = data_loader.filter_prices(df, symbols, args.start, args.end)
    return df, report


def describe_cleaning(report: dict) -> str:
    kept = report["rows_out"]
    bits = [f"{report[k]} {label}" for k, label in [
        ("dropped_bad_symbol_or_date", "bad symbol/date"),
        ("dropped_missing_or_nonpositive_price", "missing/zero/negative price"),
        ("dropped_inconsistent_ohlc", "impossible high/low/close"),
        ("dropped_duplicates", "duplicates"),
    ] if report.get(k)]
    dropped = report["rows_in"] - kept
    msg = f"Data: {report['rows_in']:,} rows read -> {kept:,} clean rows"
    if dropped:
        msg += f" (dropped {dropped}: " + ", ".join(bits) + ")"
    return msg


# --------------------------------------------------------------------------- #
# Normal run
# --------------------------------------------------------------------------- #

def strategy_params(args) -> dict:
    return {
        "sma": {"fast": args.fast, "slow": args.slow},
        "rsi": {"period": args.rsi_period, "entry": args.rsi_entry, "exit": args.rsi_exit},
    }


def run_all(df: pd.DataFrame, args) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run each chosen strategy on each stock. Returns (report, trades, equity)."""
    names = ["sma", "rsi"] if args.strategy == "both" else [args.strategy]
    all_params = strategy_params(args)
    params = {n: st.resolve_params(n, all_params[n]) for n in names}
    symbols = sorted(df["symbol"].unique())

    results: dict = {n: {} for n in names}
    trade_frames, equity_frames = [], []
    period = {}
    for sym in symbols:
        px = df[df["symbol"] == sym].sort_values("date").reset_index(drop=True)
        period[sym] = {"start": px["date"].iloc[0], "end": px["date"].iloc[-1], "bars": int(len(px))}
        bh = st.run_buy_and_hold(px, args.capital, args.cost, args.fractional_shares)
        bench = mx.compute_benchmark(bh, args.capital, args.risk_free)
        for n in names:
            if n == "sma" and len(px) <= params["sma"]["slow"]:
                print(f"Warning: {sym} has only {len(px)} bars, fewer than the slow SMA "
                      f"({params['sma']['slow']}); no trades are possible.", file=sys.stderr)
            trades, eq = st.run_backtest(px, n, params[n], args.capital, args.cost,
                                         args.execution, args.fractional_shares)
            m = mx.compute_metrics(trades, eq, args.capital, args.risk_free)
            m["buy_and_hold"] = bench
            m["excess_vs_buy_and_hold_pct"] = m["total_return_pct"] - bench["total_return_pct"]
            results[n][sym] = m

            t = trades.copy()
            t["strategy"] = n
            trade_frames.append(t)
            e = eq.copy()
            e["symbol"], e["strategy"] = sym, n
            e["buy_hold_equity"] = bh["equity"].to_numpy()
            e["drawdown_pct"] = (e["equity"] / e["equity"].cummax() - 1.0) * 100.0
            equity_frames.append(e)

    trades_all = pd.concat(trade_frames, ignore_index=True)
    trades_all = trades_all.sort_values(["strategy", "symbol", "entry_date"]).reset_index(drop=True)
    equity_all = pd.concat(equity_frames, ignore_index=True)
    equity_all = equity_all[["date", "symbol", "equity", "drawdown_pct", "buy_hold_equity",
                             "cash", "shares", "close", "strategy"]]

    report = {
        "config": {
            "source": args.source,
            "symbols": symbols,
            "capital": args.capital,
            "cost_pct": args.cost * 100.0,
            "risk_free_pct": args.risk_free * 100.0,
            "trading_days_per_year": mx.TRADING_DAYS,
            "execution": args.execution,
            "fractional_shares": bool(args.fractional_shares),
            "strategies": names,
            "params": params,
        },
        "strategy_labels": {n: st.strategy_label(n) for n in names},
        "data_period": period,
        "results": results,
    }
    if len(names) > 1:
        report["comparison"] = {
            sym: {
                **{n: {"total_return_pct": results[n][sym]["total_return_pct"],
                       "sharpe_ratio": results[n][sym]["sharpe_ratio"],
                       "max_drawdown_pct": results[n][sym]["max_drawdown_pct"]} for n in names},
                "buy_and_hold": results[names[0]][sym]["buy_and_hold"],
            } for sym in symbols
        }
    return report, trades_all, equity_all


def write_outputs(report, trades, equity, out_dir, plot=True) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    files = []
    mx.save_trades(trades[st.TRADE_COLUMNS + ["strategy"]], os.path.join(out_dir, "trades.csv"))
    files.append("trades.csv")
    mx.save_equity_curve(equity, os.path.join(out_dir, "equity_curve.csv"))
    files.append("equity_curve.csv")
    if plot:
        names = ", ".join(report["strategy_labels"].values())
        mx.plot_equity(equity, os.path.join(out_dir, "equity_curve.png"),
                       title=f"{names} vs buy & hold  |  ${report['config']['capital']:,.0f} per stock")
        files.append("equity_curve.png")
    mx.save_report(report, os.path.join(out_dir, "report.json"))
    files.append("report.json")
    return files


# --------------------------------------------------------------------------- #
# Sweep (B3)
# --------------------------------------------------------------------------- #

def run_sweep(df: pd.DataFrame, args) -> tuple[dict, pd.DataFrame]:
    combos = [(f, s) for f in args.fast_grid for s in args.slow_grid if f < s]
    if not combos:
        raise ValueError("No valid (fast, slow) pairs: every fast value must be smaller than a slow value.")
    metric = args.sweep_metric
    symbols = sorted(df["symbol"].unique())
    rows = []
    bench = {}
    for sym in symbols:
        px = df[df["symbol"] == sym].sort_values("date").reset_index(drop=True)
        bench[sym] = mx.compute_benchmark(
            st.run_buy_and_hold(px, args.capital, args.cost, args.fractional_shares), args.capital, args.risk_free)
        for f, s in combos:
            trades, eq = st.run_backtest(px, "sma", {"fast": f, "slow": s}, args.capital, args.cost,
                                         args.execution, args.fractional_shares)
            m = mx.compute_metrics(trades, eq, args.capital, args.risk_free)
            rows.append({"symbol": sym, "fast": f, "slow": s,
                         "total_return_pct": m["total_return_pct"], "cagr_pct": m["cagr_pct"],
                         "sharpe_ratio": m["sharpe_ratio"], "max_drawdown_pct": m["max_drawdown_pct"],
                         "num_trades": m["num_trades"], "win_rate_pct": m["win_rate_pct"],
                         "buy_and_hold_return_pct": bench[sym]["total_return_pct"]})
    res = pd.DataFrame(rows)

    def best_row(frame: pd.DataFrame) -> pd.Series:
        key = frame[metric].fillna(-np.inf)
        return frame.loc[key.idxmax()]

    per_symbol = {}
    for sym in symbols:
        sub = res[res["symbol"] == sym]
        b = best_row(sub)
        per_symbol[sym] = {
            "fast": int(b["fast"]), "slow": int(b["slow"]),
            **{k: b[k] for k in ["total_return_pct", "cagr_pct", "sharpe_ratio", "max_drawdown_pct",
                                 "num_trades", "win_rate_pct"]},
            "buy_and_hold_return_pct": b["buy_and_hold_return_pct"],
            "combos_profitable": int((sub["total_return_pct"] > 0).sum()),
            "combos_beating_buy_and_hold": int((sub["total_return_pct"] > sub["buy_and_hold_return_pct"]).sum()),
            "combos_tested": int(len(sub)),
        }

    # Best single (fast, slow) to use on ALL stocks: highest average of the chosen metric
    avg = res.groupby(["fast", "slow"], as_index=False)[
        ["total_return_pct", "cagr_pct", "sharpe_ratio", "max_drawdown_pct"]].mean()
    avg_best = best_row(avg)
    f_b, s_b = int(avg_best["fast"]), int(avg_best["slow"])
    overall_rows = res[(res["fast"] == f_b) & (res["slow"] == s_b)]
    overall = {
        "fast": f_b, "slow": s_b,
        f"average_{metric}": avg_best[metric],
        "per_symbol_total_return_pct": dict(zip(overall_rows["symbol"], overall_rows["total_return_pct"])),
        "per_symbol_buy_and_hold_pct": {s: bench[s]["total_return_pct"] for s in symbols},
    }
    default = res[(res["fast"] == args.fast) & (res["slow"] == args.slow)]
    report = {
        "config": {"capital": args.capital, "cost_pct": args.cost * 100.0, "risk_free_pct": args.risk_free * 100.0,
                   "execution": args.execution, "metric": metric, "fast_grid": args.fast_grid,
                   "slow_grid": args.slow_grid, "combos_per_stock": len(combos), "symbols": symbols},
        "best_per_symbol": per_symbol,
        "best_overall": overall,
        "warning": "Best-of-grid results are measured on the same data used to pick them (in-sample). "
                   "Expect real-world results to be worse.",
    }
    if len(default):
        report["default_params_for_reference"] = {
            "fast": args.fast, "slow": args.slow,
            "per_symbol_total_return_pct": dict(zip(default["symbol"], default["total_return_pct"]))}
    return report, res


def plot_sweep(res: pd.DataFrame, metric: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    symbols = sorted(res["symbol"].unique())
    panels = symbols + ["AVERAGE"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4), squeeze=False)
    fasts, slows = sorted(res["fast"].unique()), sorted(res["slow"].unique())
    vmin, vmax = res[metric].min(), res[metric].max()
    for ax, name in zip(axes[0], panels):
        sub = res if name == "AVERAGE" else res[res["symbol"] == name]
        grid = sub.pivot_table(index="fast", columns="slow", values=metric, aggfunc="mean").reindex(index=fasts, columns=slows)
        im = ax.imshow(grid.to_numpy(float), cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(slows)), slows)
        ax.set_yticks(range(len(fasts)), fasts)
        ax.set_xlabel("slow SMA")
        ax.set_ylabel("fast SMA")
        ax.set_title(name, fontweight="bold")
        for i in range(len(fasts)):
            for j in range(len(slows)):
                v = grid.iloc[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.2f}" if "sharpe" in metric else f"{v:.0f}", ha="center", va="center", fontsize=8)
    fig.suptitle(f"SMA sweep: {metric}", fontsize=12)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def format_sweep(report: dict) -> str:
    cfg = report["config"]
    metric = cfg["metric"]
    L = ["", "=" * 78, f"PARAMETER SWEEP - SMA crossover  ({cfg['combos_per_stock']} fast/slow pairs per stock)",
         f"Best = highest {metric}.  Capital ${cfg['capital']:,.0f} | cost {cfg['cost_pct']:.2f}% | fills: {cfg['execution']}",
         "=" * 78, "", "  Best pair for each stock:"]
    L.append(f"    {'Stock':<8}{'Fast':>5}{'Slow':>6}{'Return':>10}{'Sharpe':>9}{'MaxDD':>9}{'Trades':>8}{'B&H':>10}{'Beat B&H':>11}")
    for sym, b in report["best_per_symbol"].items():
        L.append(f"    {sym:<8}{b['fast']:>5}{b['slow']:>6}{mx._f(b['total_return_pct'], '+.1f', '%'):>10}"
                 f"{mx._f(b['sharpe_ratio'], '.2f'):>9}{mx._f(b['max_drawdown_pct'], '.1f', '%'):>9}{b['num_trades']:>8}"
                 f"{mx._f(b['buy_and_hold_return_pct'], '+.1f', '%'):>10}"
                 f"{str(b['combos_beating_buy_and_hold']) + '/' + str(b['combos_tested']):>11}")
    o = report["best_overall"]
    L += ["", f"  Best single pair across all stocks: fast={o['fast']}, slow={o['slow']} "
              f"(average {metric} = {mx._f(o['average_' + metric], '.2f')})"]
    for sym, r in o["per_symbol_total_return_pct"].items():
        L.append(f"    {sym:<8}{mx._f(r, '+.2f', '%'):>10}   (buy & hold {mx._f(o['per_symbol_buy_and_hold_pct'][sym], '+.2f', '%')})")
    if "default_params_for_reference" in report:
        d = report["default_params_for_reference"]
        L += ["", f"  For reference, fast={d['fast']}, slow={d['slow']}: " +
              ", ".join(f"{s} {mx._f(r, '+.2f', '%')}" for s, r in d["per_symbol_total_return_pct"].items())]
    L += ["", "  NOTE: " + report["warning"]]
    return "\n".join(L)


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        df, clean_report = load_data(args)
        print(describe_cleaning(clean_report))
        syms = sorted(df["symbol"].unique())
        print(f"Symbols: {', '.join(syms)} | {df['date'].min().date()} -> {df['date'].max().date()}")

        if args.sweep:
            if args.strategy == "rsi":
                raise ValueError("--sweep tunes the SMA crossover; drop '--strategy rsi'.")
            report, res = run_sweep(df, args)
            report["data_cleaning"] = clean_report
            os.makedirs(args.output, exist_ok=True)
            res_out = res.copy()
            for c in res_out.select_dtypes("float").columns:
                res_out[c] = res_out[c].round(4)
            res_out.to_csv(os.path.join(args.output, "sweep_results.csv"), index=False)
            mx.save_report(report, os.path.join(args.output, "sweep_report.json"))
            files = ["sweep_results.csv", "sweep_report.json"]
            if not args.no_plot:
                plot_sweep(res, args.sweep_metric, os.path.join(args.output, "sweep_heatmap.png"))
                files.append("sweep_heatmap.png")
            print(format_sweep(report))
        else:
            report, trades, equity = run_all(df, args)
            report["data_cleaning"] = clean_report
            files = write_outputs(report, trades, equity, args.output, plot=not args.no_plot)
            print(mx.format_summary(report))

        print(f"\nSaved to {os.path.abspath(args.output)}: {', '.join(files)}")
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
