"""Data loading and cleaning.

Two entry points return the SAME clean schema
(symbol, date, open, high, low, close, volume):

    load_prices(path)                      -> DataFrame   (raw broker CSV, cleaned)
    fetch_yfinance(symbols, start, end)    -> DataFrame   (live data, validated)

Use the *_with_report variants if you also want the cleaning counts.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd

COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]

# Date formats found in the raw file. Each pattern is matched strictly, then
# parsed with one explicit format, so nothing is guessed row by row.
#   2023-10-10  -> ISO   (YYYY-MM-DD)
#   12/13/2023  -> US    (MM/DD/YYYY)  - in the file, 103 of 150 rows have a 2nd field > 12
#                                         and none have a 1st field > 12
#   27-06-2025  -> EU    (DD-MM-YYYY)  - 33 of 59 rows have a 1st field > 12
#                                         and none have a 2nd field > 12
_DATE_FORMATS = [
    (re.compile(r"^\d{4}-\d{2}-\d{2}$"), "%Y-%m-%d"),
    (re.compile(r"^\d{2}/\d{2}/\d{4}$"), "%m/%d/%Y"),
    (re.compile(r"^\d{2}-\d{2}-\d{4}$"), "%d-%m-%Y"),
]

# A bar's close may sit slightly outside [low, high] after rounding/adjustment.
_OHLC_TOLERANCE = 0.001  # 0.1%


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse mixed-format date strings into datetime64 (NaT where unparseable)."""
    s = series.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for pattern, fmt in _DATE_FORMATS:
        mask = s.str.match(pattern).fillna(False).astype(bool)
        if mask.any():
            out.loc[mask] = pd.to_datetime(s[mask], format=fmt, errors="coerce")
    return out


def _to_number(series: pd.Series) -> pd.Series:
    """'1,234,567' / ' 12.5 ' / '' -> float (NaN when not a number)."""
    s = series.astype("string").str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _drop(df: pd.DataFrame, mask: pd.Series, report: dict, key: str) -> pd.DataFrame:
    """Drop rows where mask is True and record how many went."""
    mask = mask.fillna(False).astype(bool)
    report[key] = int(mask.sum())
    return df.loc[~mask].copy()


def _clean(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Shared cleaning rules. Input must have COLUMNS with date already datetime."""
    # Rows with an invalid price: missing, zero or negative (e.g. 0 and -100 placeholders).
    bad_price = df[PRICE_COLS].isna().any(axis=1) | (df[PRICE_COLS] <= 0).any(axis=1)
    df = _drop(df, bad_price, report, "dropped_missing_or_nonpositive_price")

    # Impossible candles: high must be the top of the bar and low the bottom.
    # This is what catches the ~5x "spike" closes (e.g. AAPL close 820 vs high 166).
    hi_bound = df[["open", "close", "low"]].max(axis=1)
    lo_bound = df[["open", "close", "high"]].min(axis=1)
    inconsistent = (df["high"] < hi_bound * (1 - _OHLC_TOLERANCE)) | (
        df["low"] > lo_bound * (1 + _OHLC_TOLERANCE)
    )
    df = _drop(df, inconsistent, report, "dropped_inconsistent_ohlc")

    # Duplicate (symbol, date): keep one row, preferring the one that has volume.
    df = df.assign(_has_vol=df["volume"].notna())
    df = df.sort_values(["symbol", "date", "_has_vol"], kind="mergesort")
    dup = df.duplicated(["symbol", "date"], keep="last")
    df = _drop(df, dup, report, "dropped_duplicates")
    df = df.drop(columns="_has_vol")

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    report["rows_out"] = int(len(df))
    report["missing_volume_kept"] = int(df["volume"].isna().sum())
    return df[COLUMNS]


def clean_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean a raw price table (all-string columns are fine). Returns (df, report)."""
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Input is missing required column(s): {missing}")

    report: dict = {"rows_in": int(len(raw))}
    df = raw[COLUMNS].copy()

    df["symbol"] = df["symbol"].astype("string").str.strip().str.upper()
    df["date"] = _parse_dates(df["date"])
    for col in PRICE_COLS + ["volume"]:
        df[col] = _to_number(df[col])

    df["symbol"] = df["symbol"].astype(object)
    unusable = df["symbol"].isna() | (df["symbol"] == "") | df["date"].isna()
    df = _drop(df, unusable, report, "dropped_bad_symbol_or_date")

    df = _clean(df, report)
    return df, report


def load_prices_with_report(path: str) -> tuple[pd.DataFrame, dict]:
    """Read the raw CSV (everything as text, so nothing is silently mangled) and clean it."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return clean_prices(raw)


def load_prices(path: str) -> pd.DataFrame:
    """Read the raw broker CSV and return a clean DataFrame."""
    return load_prices_with_report(path)[0]


def fetch_yfinance_with_report(
    symbols: Iterable[str], start: Optional[str] = None, end: Optional[str] = None
) -> tuple[pd.DataFrame, dict]:
    """Download daily bars from Yahoo Finance and return them in the CSV schema.

    - `end` is INCLUSIVE here (Yahoo treats it as exclusive, so we add one day).
    - Prices are split/dividend adjusted (auto_adjust=True).
    - Raises a clear error if nothing comes back (bad ticker, no internet, ...).
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "yfinance is not installed. Run: pip install yfinance  (or use --source csv)"
        ) from exc

    symbols = [s.strip().upper() for s in symbols if s and s.strip()]
    if not symbols:
        raise ValueError("No symbols given. Use --symbol AAPL MSFT ...")

    end_excl = None
    if end:
        end_ts = pd.to_datetime(end, errors="raise")
        end_excl = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    frames, failed = [], []
    for sym in symbols:
        try:
            hist = yf.Ticker(sym).history(start=start, end=end_excl, interval="1d", auto_adjust=True)
        except Exception as exc:  # network / ticker errors
            failed.append(f"{sym} ({exc})")
            continue
        if hist is None or hist.empty:
            failed.append(f"{sym} (no data returned)")
            continue
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else hist.columns[0]
        dates = pd.to_datetime(hist[date_col])
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "date": dates.dt.normalize(),
                    "open": hist["Open"].astype(float),
                    "high": hist["High"].astype(float),
                    "low": hist["Low"].astype(float),
                    "close": hist["Close"].astype(float),
                    "volume": hist["Volume"].astype(float),
                }
            )
        )
    if failed:
        raise RuntimeError("Could not fetch: " + "; ".join(failed))

    df = pd.concat(frames, ignore_index=True)
    report: dict = {"rows_in": int(len(df)), "dropped_bad_symbol_or_date": 0}
    return _clean(df, report), report


def fetch_yfinance(symbols: Iterable[str], start: Optional[str] = None, end: Optional[str] = None) -> pd.DataFrame:
    """Live data fetch (B1). Same output schema as load_prices()."""
    return fetch_yfinance_with_report(symbols, start, end)[0]


def filter_prices(
    df: pd.DataFrame,
    symbols: Optional[Iterable[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Restrict a clean DataFrame to some symbols and/or an inclusive date window."""
    out = df
    if symbols:
        wanted = [s.strip().upper() for s in symbols]
        unknown = sorted(set(wanted) - set(out["symbol"].unique()))
        if unknown:
            raise ValueError(f"Symbol(s) not in data: {unknown}. Available: {sorted(out['symbol'].unique())}")
        out = out[out["symbol"].isin(wanted)]
    if start:
        out = out[out["date"] >= pd.to_datetime(start)]
    if end:
        out = out[out["date"] <= pd.to_datetime(end)]
    out = out.reset_index(drop=True)
    if out.empty:
        raise ValueError("No data left after applying --symbol/--start/--end filters.")
    return out


if __name__ == "__main__":  # quick manual check: python data_loader.py prices.csv
    import sys, json

    frame, rep = load_prices_with_report(sys.argv[1] if len(sys.argv) > 1 else "prices.csv")
    print(json.dumps(rep, indent=2))
    print(frame.groupby("symbol")["date"].agg(["count", "min", "max"]))
