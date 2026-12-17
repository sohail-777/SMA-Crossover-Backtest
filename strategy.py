"""Strategies and the backtest engine.

Rules applied to EVERY strategy (set in the task brief):
  - long only, no leverage, no shorting
  - all available cash is used on each buy
  - 0.1% trading cost on each buy and each sell (cost is a parameter)
  - every stock is run independently with its own starting capital

Timing (no look-ahead):
  - signals are computed from the CLOSE of day t
  - execution="next_open" (default): the order fills at the OPEN of day t+1
  - execution="close": the order fills at the CLOSE of day t (optimistic)
  - a position still open on the last day is sold at the last close (with cost),
    so the trade log and the final equity always agree.

Shares are whole shares by default; leftover cash stays idle (fractional=True lifts this).
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

TRADE_COLUMNS = [
    "symbol", "entry_date", "entry_price", "exit_date", "exit_price",
    "shares", "pnl", "return_pct",
]

# --------------------------------------------------------------------------- #
# Signal generators: each returns (entries, exits) as boolean Series.
# The engine only acts on an entry when flat and on an exit when long.
# --------------------------------------------------------------------------- #

def sma_signals(close: pd.Series, fast: int = 20, slow: int = 50) -> tuple[pd.Series, pd.Series]:
    """Buy when the fast SMA crosses ABOVE the slow SMA; sell when it crosses BELOW.

    A cross is an event: fast was <= slow yesterday and is > slow today (and the reverse
    for a sell). Nothing is traded while the slow SMA is still warming up.
    """
    fast, slow = int(fast), int(slow)
    if fast < 1 or slow < 2:
        raise ValueError("SMA periods must be positive integers (fast >= 1, slow >= 2).")
    if fast >= slow:
        raise ValueError(f"fast SMA ({fast}) must be smaller than slow SMA ({slow}).")
    f = close.rolling(fast, min_periods=fast).mean()
    s = close.rolling(slow, min_periods=slow).mean()
    f_prev, s_prev = f.shift(1), s.shift(1)
    # comparisons against NaN are False, so nothing fires during warm-up
    entries = (f > s) & (f_prev <= s_prev)
    exits = (f < s) & (f_prev >= s_prev)
    return entries.fillna(False), exits.fillna(False)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return out.where(avg_gain.notna() & avg_loss.notna())


def rsi_signals(
    close: pd.Series, period: int = 14, entry: float = 30.0, exit: float = 55.0
) -> tuple[pd.Series, pd.Series]:
    """Mean reversion: buy when RSI is oversold (< entry), sell once it recovers (> exit)."""
    period = int(period)
    if period < 2:
        raise ValueError("RSI period must be >= 2.")
    if not (0 < entry < exit < 100):
        raise ValueError("RSI levels must satisfy 0 < entry < exit < 100.")
    r = rsi(close, period)
    return (r < entry).fillna(False), (r > exit).fillna(False)


STRATEGIES: dict[str, dict] = {
    "sma": {
        "label": "SMA crossover",
        "func": sma_signals,
        "defaults": {"fast": 20, "slow": 50},
    },
    "rsi": {
        "label": "RSI mean reversion",
        "func": rsi_signals,
        "defaults": {"period": 14, "entry": 30.0, "exit": 55.0},
    },
}


def strategy_label(name: str) -> str:
    return STRATEGIES[name]["label"]


def resolve_params(name: str, params: dict | None) -> dict:
    """Defaults for a strategy, overridden by any non-None values in `params`."""
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Choose from {sorted(STRATEGIES)}.")
    out = dict(STRATEGIES[name]["defaults"])
    out.update({k: v for k, v in (params or {}).items() if v is not None and k in out})
    return out


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #

def _validate_money(capital: float, cost: float) -> None:
    if not (capital > 0):
        raise ValueError("Starting capital must be > 0.")
    if not (0 <= cost < 1):
        raise ValueError("Trading cost must be between 0 and 1 (0.001 = 0.1%).")


def _shares_for(cash: float, price: float, cost: float, fractional: bool) -> float:
    raw = cash / (price * (1.0 + cost))
    return raw if fractional else float(math.floor(raw + 1e-12))


def run_backtest(
    prices: pd.DataFrame,
    strategy: str = "sma",
    params: dict | None = None,
    capital: float = 100_000.0,
    cost: float = 0.001,
    execution: str = "next_open",
    fractional: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest ONE stock. `prices` is clean data for a single symbol.

    Returns (trades, equity_curve).
      trades        : TRADE_COLUMNS, one row per closed round trip (pnl is net of costs)
      equity_curve  : date, equity, cash, shares, close  (one row per trading day)
    """
    _validate_money(capital, cost)
    if execution not in ("next_open", "close"):
        raise ValueError("execution must be 'next_open' or 'close'.")
    if prices["symbol"].nunique() != 1:
        raise ValueError("run_backtest expects data for exactly one symbol.")

    p = resolve_params(strategy, params)
    df = prices.sort_values("date").reset_index(drop=True)
    symbol = str(df["symbol"].iloc[0])
    dates = df["date"].to_numpy()
    opens, closes = df["open"].to_numpy(float), df["close"].to_numpy(float)
    entries, exits = STRATEGIES[strategy]["func"](df["close"], **p)
    entries, exits = entries.to_numpy(bool), exits.to_numpy(bool)
    n = len(df)

    cash, shares, basis, entry_i, entry_px = float(capital), 0.0, 0.0, -1, 0.0
    pending = None  # "buy" / "sell" waiting for the next open
    trades: list[dict] = []
    eq_rows = []

    def do_buy(i: int, px: float) -> None:
        nonlocal cash, shares, basis, entry_i, entry_px
        sh = _shares_for(cash, px, cost, fractional)
        if sh <= 0:
            return  # cannot afford a single share
        basis = sh * px * (1.0 + cost)
        cash = max(cash - basis, 0.0)
        shares, entry_i, entry_px = sh, i, px

    def do_sell(i: int, px: float) -> None:
        nonlocal cash, shares, basis
        proceeds = shares * px * (1.0 - cost)
        pnl = proceeds - basis
        trades.append({
            "symbol": symbol,
            "entry_date": pd.Timestamp(dates[entry_i]).date().isoformat(),
            "entry_price": entry_px,
            "exit_date": pd.Timestamp(dates[i]).date().isoformat(),
            "exit_price": px,
            "shares": shares,
            "pnl": pnl,
            "return_pct": pnl / basis * 100.0,
        })
        cash += proceeds
        shares, basis = 0.0, 0.0

    for i in range(n):
        if execution == "next_open" and pending is not None:
            if pending == "buy" and shares == 0:
                do_buy(i, opens[i])
            elif pending == "sell" and shares > 0:
                do_sell(i, opens[i])
            pending = None

        if execution == "close":
            if shares == 0 and entries[i]:
                do_buy(i, closes[i])
            elif shares > 0 and exits[i]:
                do_sell(i, closes[i])
        else:
            if shares == 0 and entries[i]:
                pending = "buy"
            elif shares > 0 and exits[i]:
                pending = "sell"

        eq_rows.append((dates[i], cash + shares * closes[i], cash, shares, closes[i]))

    # Close any open position on the last day so trades and equity agree.
    if shares > 0:
        do_sell(n - 1, closes[-1])
        last = eq_rows[-1]
        eq_rows[-1] = (last[0], cash, cash, 0.0, last[4])

    equity = pd.DataFrame(eq_rows, columns=["date", "equity", "cash", "shares", "close"])
    trade_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return trade_df, equity


def run_buy_and_hold(
    prices: pd.DataFrame, capital: float = 100_000.0, cost: float = 0.001, fractional: bool = False
) -> pd.DataFrame:
    """Benchmark for ONE stock: buy at the first close, sell at the last close, same costs.

    Returns an equity curve with the same columns as run_backtest().
    """
    _validate_money(capital, cost)
    df = prices.sort_values("date").reset_index(drop=True)
    closes = df["close"].to_numpy(float)
    sh = _shares_for(capital, closes[0], cost, fractional)
    cash = capital - sh * closes[0] * (1.0 + cost)
    equity = cash + sh * closes
    equity[-1] = cash + sh * closes[-1] * (1.0 - cost)  # pay the exit cost on the last day
    return pd.DataFrame({
        "date": df["date"], "equity": equity, "cash": cash, "shares": sh, "close": closes,
    })
