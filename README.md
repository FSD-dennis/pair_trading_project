# Pairs Trading Backtrader Project

A modular Python 3.12 project for rolling cointegration screening and Backtrader-based pairs-trading backtests.

This project is intentionally **not** a single script. It separates configuration, data download, cleaning, rolling pair screening, Backtrader strategy execution, metrics, plots, and report generation.

## Important methodology

This project is designed to avoid the common pairs-trading look-ahead trap:

- It does **not** select pairs using the full historical dataset.
- At each quarterly rebalance date, it uses only data **strictly before** that date.
- It selects the top cointegrated pairs from that historical window.
- It then trades those selected pairs only in the next forward quarter.
- Hedge ratio and initial training statistics are estimated only from past data.
- In-strategy rolling spread statistics are computed from prior observations before the current bar is appended.

This is slower than a naive full-sample screen, but it is much closer to a realistic trader workflow.

## Requirements

- Python 3.12
- Internet access for the first data download
- A public market data source through `yfinance`
- Backtrader

## Setup

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install -e .
```

## Recommended first run

Use a small ticker limit first. Full S&P 500 pairwise screening is expensive.

```bash
python -m pairs_trading.cli run --ticker-limit 40 --start 2018-01-01 --end 2025-12-31
```

Then try a larger universe:

```bash
python -m pairs_trading.cli run --ticker-limit 100 --start 2018-01-01 --end 2025-12-31
```

Full S&P 500:

```bash
python -m pairs_trading.cli run --start 2018-01-01 --end 2025-12-31
```

## Useful commands

Download or refresh data only:

```bash
python -m pairs_trading.cli download --ticker-limit 50 --start 2018-01-01 --end 2025-12-31
```

Run rolling screen only:

```bash
python -m pairs_trading.cli screen --ticker-limit 50 --start 2018-01-01 --end 2025-12-31
```

Run full pipeline:

```bash
python -m pairs_trading.cli run --ticker-limit 50 --start 2018-01-01 --end 2025-12-31
```

## Output folders

The project uses `pathlib.Path` and relative project folders. It does not expose or hard-code your real local directory.

```text
data/raw/          cached raw OHLCV files
data/processed/    cleaned OHLCV files and close-price matrix
outputs/screens/   quarterly selected pairs
outputs/results/   backtest trades, equity curves, metrics
outputs/plots/     equity, drawdown, spread plots
outputs/report/    markdown report
logs/              run logs
```

These folders are created automatically.

## Main configuration

Edit `configs/default.yaml` if needed:

```yaml
initial_cash: 100000
commission: 0.001
screening_lookback_days: 756
trade_lookback_days: 60
top_n_pairs: 5
rebalance_frequency: QE
```

## Notes about yfinance

`yfinance` can be rate-limited. This project caches one CSV per ticker in `data/raw/`. If a ticker has already been downloaded, the project reuses it unless `--force-download` is passed.

## Project structure

```text
pairs_trading_project/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   └── default.yaml
├── src/
│   └── pairs_trading/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── paths.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── clean.py
│       │   ├── download.py
│       │   └── universe.py
│       ├── research/
│       │   ├── __init__.py
│       │   ├── cointegration.py
│       │   └── rebalance.py
│       ├── backtest/
│       │   ├── __init__.py
│       │   ├── runner.py
│       │   └── strategy.py
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   └── plots.py
│       ├── report/
│       │   ├── __init__.py
│       │   └── report.py
│       └── utils/
│           ├── __init__.py
│           ├── logging.py
│           └── seed.py
└── tests/
    └── test_smoke.py
```

## What to submit

For a class or work submission, include:

1. The full code folder.
2. `outputs/report/pairs_trading_report.md`.
3. `outputs/results/combined_metrics.csv`.
4. `outputs/screens/rolling_selected_pairs.csv`.
5. Plots from `outputs/plots/`.

## Warning

This is educational backtesting code, not financial advice. Public Yahoo data can have symbol changes, missing values, survivorship bias, split/dividend adjustment issues, and API instability. For production trading research, use survivorship-bias-free data from a professional vendor.
