"""Performance metrics, terminal summary, and output files."""
from __future__ import annotations

import json
import math
import os
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #

def _nan() -> float:
    return float("nan")


def equity_stats(equity: pd.DataFrame, capital: float, risk_free: float = 0.04,
                 trading_days: int = TRADING_DAYS) -> dict:
    """Return / risk numbers that only need the equity curve (used for strategy AND benchmark)."""
    eq = equity["equity"].astype(float).reset_index(drop=True)
    dates = pd.to_datetime(equity["date"]).reset_index(drop=True)
    final = float(eq.iloc[-1])
    total_return = final / capital - 1.0

    days = (dates.iloc[-1] - dates.iloc[0]).days
    years = days / 365.25
    cagr = (final / capital) ** (1.0 / years) - 1.0 if years > 0 and final > 0 else _nan()

    # Sharpe: mean(daily excess return) / std(daily excess return) * sqrt(252)
    rets = eq.pct_change().dropna()
    excess = rets - risk_free / trading_days
    sd = excess.std(ddof=1) if len(excess) > 1 else _nan()
    sharpe = float(excess.mean() / sd * math.sqrt(trading_days)) if sd and sd > 0 else _nan()

    # Max drawdown: worst fall from a previous peak, plus when it happened
    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    trough_i = int(dd.idxmin())
    peak_i = int(eq.iloc[: trough_i + 1].idxmax())
    mdd = float(dd.iloc[trough_i])
    recovered = eq.iloc[trough_i:] >= eq.iloc[peak_i]
    rec_date = dates.iloc[trough_i + int(np.argmax(recovered.to_numpy()))] if recovered.any() else None
    if mdd == 0:
        peak_date = trough_date = rec_date = None
    else:
        peak_date, trough_date = dates.iloc[peak_i], dates.iloc[trough_i]

    def d(x: Optional[pd.Timestamp]) -> Optional[str]:
        return None if x is None else pd.Timestamp(x).date().isoformat()

    return {
        "start_date": d(dates.iloc[0]),
        "end_date": d(dates.iloc[-1]),
        "start_equity": float(capital),
        "final_equity": final,
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": mdd * 100.0,
        "max_drawdown_start": d(peak_date),   # the peak before the fall
        "max_drawdown_end": d(trough_date),   # the bottom
        "max_drawdown_recovery": d(rec_date), # first day back at the old peak (None = not yet)
    }


def trade_stats(trades: pd.DataFrame) -> dict:
    """Numbers that need the trade log."""
    n = len(trades)
    out = {"num_trades": int(n)}
    if n == 0:
        out.update(win_rate_pct=_nan(), avg_win_pct=_nan(), avg_loss_pct=_nan(),
                   win_loss_ratio=_nan(), profit_factor=_nan(), gross_profit=0.0, gross_loss=0.0)
        return out
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] < 0]
    gross_profit = float(wins["pnl"].sum())
    gross_loss = float(-losses["pnl"].sum())  # positive number
    avg_win = float(wins["return_pct"].mean()) if len(wins) else _nan()
    avg_loss = float(losses["return_pct"].mean()) if len(losses) else _nan()  # negative number
    out.update(
        win_rate_pct=len(wins) / n * 100.0,
        avg_win_pct=avg_win,
        avg_loss_pct=avg_loss,
        win_loss_ratio=(avg_win / abs(avg_loss)) if len(wins) and len(losses) else _nan(),
        profit_factor=(gross_profit / gross_loss) if gross_loss > 0 else _nan(),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
    )
    return out


def compute_metrics(trades: pd.DataFrame, equity: pd.DataFrame, capital: float,
                    risk_free: float = 0.04, trading_days: int = TRADING_DAYS) -> dict:
    """All strategy metrics for one stock."""
    m = equity_stats(equity, capital, risk_free, trading_days)
    m.update(trade_stats(trades))
    return m


def compute_benchmark(bh_equity: pd.DataFrame, capital: float, risk_free: float = 0.04,
                      trading_days: int = TRADING_DAYS) -> dict:
    s = equity_stats(bh_equity, capital, risk_free, trading_days)
    keep = ["total_return_pct", "cagr_pct", "sharpe_ratio", "max_drawdown_pct", "final_equity"]
    return {k: s[k] for k in keep}


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #

def jsonable(obj, ndigits: int = 4):
    """Make nested data JSON safe: numpy -> python, NaN/inf -> null, Timestamp -> str."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, ndigits) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, ndigits)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.date().isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_report(report: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(jsonable(report), fh, indent=2)
        fh.write("\n")


# --------------------------------------------------------------------------- #
# CSV + chart outputs
# --------------------------------------------------------------------------- #

def save_trades(trades: pd.DataFrame, path: str) -> None:
    out = trades.copy()
    if len(out):
        if np.allclose(out["shares"], np.round(out["shares"])):
            out["shares"] = out["shares"].round().astype(int)
        out["pnl"] = out["pnl"].round(2)
        out["return_pct"] = out["return_pct"].round(4)
        out["entry_price"] = out["entry_price"].round(4)
        out["exit_price"] = out["exit_price"].round(4)
    out.to_csv(path, index=False)


def save_equity_curve(equity: pd.DataFrame, path: str) -> None:
    out = equity.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date.astype(str)
    for col in ["equity", "buy_hold_equity", "cash"]:
        out[col] = out[col].round(2)
    out["drawdown_pct"] = out["drawdown_pct"].round(4)
    out["close"] = out["close"].round(4)
    if np.allclose(out["shares"], np.round(out["shares"])):
        out["shares"] = out["shares"].round().astype(int)
    out.to_csv(path, index=False)


def plot_equity(equity: pd.DataFrame, path: str, title: str = "") -> None:
    """Top row: equity vs buy-and-hold per stock. Bottom row: strategy drawdowns."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    symbols = list(dict.fromkeys(equity["symbol"]))
    strategies = list(dict.fromkeys(equity["strategy"]))
    fig, axes = plt.subplots(2, len(symbols), figsize=(6.2 * len(symbols), 7.4),
                             squeeze=False, sharex="col", gridspec_kw={"height_ratios": [3, 1.4]})
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for c, sym in enumerate(symbols):
        ax, ax_dd = axes[0][c], axes[1][c]
        sub = equity[equity["symbol"] == sym]
        for k, strat in enumerate(strategies):
            s = sub[sub["strategy"] == strat].sort_values("date")
            d = pd.to_datetime(s["date"])
            ax.plot(d, s["equity"], color=colors[k % 4], lw=1.6, label=strat)
            ax_dd.plot(d, s["drawdown_pct"], color=colors[k % 4], lw=1.1, label=strat)
            ax_dd.fill_between(d, s["drawdown_pct"], 0, color=colors[k % 4], alpha=0.12)
            if k == 0:
                ax.plot(d, s["buy_hold_equity"], color="grey", lw=1.4, ls="--", label="Buy & hold")
        ax.set_title(sym, fontsize=13, fontweight="bold")
        ax.set_ylabel("Equity (USD)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        ax_dd.set_ylabel("Drawdown (%)")
        ax_dd.grid(alpha=0.3)
        ax_dd.tick_params(axis="x", rotation=30)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97 if title else 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Terminal summary
# --------------------------------------------------------------------------- #

def _f(x, spec: str, suffix: str = "", na: str = "n/a") -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return na
    return format(x, spec) + suffix


def _rows(m: dict) -> list[tuple[str, str]]:
    dd = "none"
    if m.get("max_drawdown_start"):
        dd = f"{_f(m['max_drawdown_pct'], '.2f', '%')}  ({m['max_drawdown_start']} -> {m['max_drawdown_end']})"
    pf = _f(m["profit_factor"], ".2f", na="n/a (no losing trades)" if m["num_trades"] and m["gross_loss"] == 0 else "n/a")
    return [
        ("Total return", _f(m["total_return_pct"], "+.2f", "%")),
        ("CAGR", _f(m["cagr_pct"], "+.2f", "%")),
        ("Sharpe ratio", _f(m["sharpe_ratio"], ".2f")),
        ("Max drawdown", dd),
        ("Number of trades", str(m["num_trades"])),
        ("Win rate", _f(m["win_rate_pct"], ".1f", "%")),
        ("Avg win / avg loss", f"{_f(m['avg_win_pct'], '+.2f', '%')} / {_f(m['avg_loss_pct'], '+.2f', '%')}"
                               f"  (ratio {_f(m['win_loss_ratio'], '.2f')})"),
        ("Profit factor", pf),
        ("Buy & hold return", _f(m["buy_and_hold"]["total_return_pct"], "+.2f", "%")),
        ("Strategy minus B&H", _f(m["excess_vs_buy_and_hold_pct"], "+.2f", " pts")),
        ("Final equity", "$" + _f(m["final_equity"], ",.2f")),
    ]


def format_summary(report: dict) -> str:
    cfg = report["config"]
    lines: list[str] = []
    fills = "next day's open" if cfg["execution"] == "next_open" else "same-day close"
    header = (f"Capital ${cfg['capital']:,.0f} per stock | cost {cfg['cost_pct']:.2f}% per trade | "
              f"fills at {fills} | risk-free {cfg['risk_free_pct']:.1f}%")
    for strat, per_symbol in report["results"].items():
        symbols = list(per_symbol)
        p = cfg["params"][strat]
        title = f"{report['strategy_labels'][strat].upper()}  ({', '.join(f'{k}={v}' for k, v in p.items())})"
        lines += ["", "=" * 78, title, header, "=" * 78]
        for sym in symbols:
            m = per_symbol[sym]
            lines.append(f"\n  {sym}   {m['start_date']} -> {m['end_date']}")
            for label, value in _rows(m):
                lines.append(f"    {label:<22}{value}")
    if len(report["results"]) > 1:
        lines += ["", "=" * 78, "COMPARISON - total return over the full period", "=" * 78]
        strats = list(report["results"])
        symbols = list(report["results"][strats[0]])
        head = f"  {'':<8}" + "".join(f"{report['strategy_labels'][s]:>22}" for s in strats) + f"{'Buy & hold':>14}"
        lines.append(head)
        for sym in symbols:
            row = f"  {sym:<8}"
            for s in strats:
                row += f"{_f(report['results'][s][sym]['total_return_pct'], '+.2f', '%'):>22}"
            row += f"{_f(report['results'][strats[0]][sym]['buy_and_hold']['total_return_pct'], '+.2f', '%'):>14}"
            lines.append(row)
        lines.append(f"\n  {'Sharpe':<8}")
        for sym in symbols:
            row = f"  {sym:<8}"
            for s in strats:
                row += f"{_f(report['results'][s][sym]['sharpe_ratio'], '.2f'):>22}"
            row += f"{_f(report['results'][strats[0]][sym]['buy_and_hold']['sharpe_ratio'], '.2f'):>14}"
            lines.append(row)
    return "\n".join(lines)
