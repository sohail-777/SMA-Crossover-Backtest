# SMA Crossover Backtest

Tests a moving-average crossover on AAPL, MSFT and GOOGL (about 3 years of daily data, Jan 2023 - Nov 2025).
Also includes an RSI strategy for comparison, a parameter sweep, and a live-data option.

## 1. Setup

- Python **3.10 or newer** (built and tested on 3.12).

```bash
pip install -r requirements.txt
```

- `yfinance` is only needed for `--source yfinance`. The CSV run works without it.

## 2. How to run

Default run: both strategies, all 3 stocks, 20/50-day SMA, $100,000 per stock, 0.1% cost.

```bash
python main.py
```

Examples:

```bash
# SMA only, custom periods and capital
python main.py --strategy sma --fast 10 --slow 30 --capital 50000 --output results

# One or two stocks, date window
python main.py --symbol AAPL MSFT --start 2024-01-01 --end 2025-06-30

# Live data from Yahoo Finance (needs internet)
python main.py --source yfinance --symbol NVDA TSLA --start 2022-01-01 --end 2024-12-31

# Try many fast/slow pairs and report the best
python main.py --sweep --fast-grid 5,10,20,30 --slow-grid 50,100,200 --sweep-metric total_return_pct
```

All options: `python main.py --help`. The ones you will use most:

| Option | Default | Meaning |
|---|---|---|
| `--strategy` | `both` | `sma`, `rsi`, or `both` (compared in the report) |
| `--fast` / `--slow` | 20 / 50 | SMA periods in days |
| `--capital` | 100000 | Starting cash **per stock** |
| `--cost` | 0.001 | Cost per buy and per sell (0.001 = 0.1%) |
| `--execution` | `next_open` | `next_open` = fill at next day's open; `close` = fill at signal-day close |
| `--source` | `csv` | `csv` or `yfinance` |
| `--symbol --start --end` | all / all / all | Filter or choose what to fetch (`--end` is inclusive) |
| `--sweep` | off | Grid search instead of a normal run |
| `--output` | `output/` | Where files go |

## 3. Project structure

```
main.py          one command: load -> clean -> strategy -> metrics -> report (+ sweep mode)
data_loader.py   reads and cleans the CSV; fetches live data from yfinance
strategy.py      SMA crossover, RSI strategy, backtest engine, buy-and-hold benchmark
metrics.py       performance numbers, terminal summary, CSV/JSON/PNG output
prices.csv       the raw input file (unchanged)
output/
  trades.csv         every closed trade (has a `strategy` column on the end)
  equity_curve.csv   daily equity per stock and strategy, plus buy-and-hold
  equity_curve.png   equity and drawdown charts
  report.json        all metrics, settings and data-cleaning counts
```

`--sweep` writes `sweep_results.csv`, `sweep_report.json` and `sweep_heatmap.png` instead.

## 4. Data cleaning decisions

The raw file had 2,271 rows; 2,172 are left.

- **Mixed date formats** (`2023-10-10`, `12/13/2023`, `27-06-2025`): parsed with a fixed rule per format. Slash dates are month-first and dash dates are day-first; the file proves it (no slash date has a first number above 12, no dash date has a second number above 12).
- **Bad prices, 54 rows dropped**: 39 had a blank, zero or `-100` close, and 15 had a close about 5x too high (e.g. AAPL close 820 on a day with high 166). The second kind is caught because a close can never be above the day's high.
- **Duplicates, 45 rows dropped**: same stock and date twice. I kept the copy that has volume.
- **Volume**: `"1,798,228"` converted to a number. 51 rows have no volume; kept, because no strategy uses volume.
- **Dropped, not filled**: I did not invent prices for removed days. About 2% of days are missing, so averages span a few more calendar days.

## 5. Results summary

Default settings (20/50 SMA, fills at next open, costs included):

| | SMA return | Buy & hold | SMA Sharpe |
|---|---|---|---|
| AAPL | -23.7% | -30.4% | -0.73 |
| GOOGL | -1.2% | +13.9% | -0.08 |
| MSFT | +7.8% | -26.5% | 0.01 |

- **Did it make money?** Only on MSFT. It lost money on AAPL, and lagged buy-and-hold on GOOGL. It "beat" buy-and-hold on AAPL and MSFT only because those stocks fell over this period.
- **Would I trade it?** No. All Sharpe ratios are about zero or negative (below the 4% cash rate), and each stock had only 6-8 trades, too few to prove anything. The crossover keeps buying after moves have started and selling after they have turned.
- **Sweep**: only 8 of 36 fast/slow pairs beat buy-and-hold on GOOGL, and the best pairs differ by stock. That looks like noise, not a real edge.
- **RSI strategy** (buy RSI < 30, sell RSI > 55) looked better (AAPL +36.6%, MSFT +23.2%), but it also made only 4-6 trades per stock. Treat it as worth a longer test, not as proof.

## Assumptions worth knowing

- Signals use the day's close; trades fill at the **next day's open**, so there is no look-ahead.
- A "cross" is an actual crossing event. Nothing is traded while the 50-day average is still warming up (first ~50 days).
- Whole shares only; leftover cash sits idle. Long only, no leverage, each stock uses its own capital.
- A position still open on the last day is sold at the last close, with cost. Buy-and-hold also pays both costs.
- PnL and `return_pct` in `trades.csv` are **after** costs.
- Sharpe = mean daily excess return / its standard deviation x sqrt(252), risk-free 4%. CAGR uses calendar days / 365.25.
- Max drawdown is shown as negative, with the peak date and the date of the bottom.
- `--source yfinance` uses split/dividend-adjusted prices. It needs internet, so I could only test it here with a simulated Yahoo response.
