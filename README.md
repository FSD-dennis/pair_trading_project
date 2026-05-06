# Pairs Trading Backtrader Project

A modular Python 3.12 project for rolling cointegration screening, Backtrader-based pairs-trading backtests, and an optional machine-learning filter that decides whether a baseline spread signal is worth taking.

This project is intentionally **not** a single script. It separates configuration, data download, cleaning, rolling pair screening, Backtrader strategy execution, trade-level feature generation, ML training, performance aggregation, plots, and report generation.

## Important methodology

This project is designed to avoid the common pairs-trading look-ahead trap:

- It does **not** select pairs using the full historical dataset.
- At each quarterly rebalance date, it uses only data **strictly before** that date.
- It selects the top cointegrated pairs from that historical window.
- It then trades those selected pairs only in the next forward quarter.
- Hedge ratio and initial training statistics are estimated only from past data.
- In-strategy rolling spread statistics are computed from prior observations before the current bar is appended.
- The ML layer trains on earlier completed trades only and evaluates on a later held-out time window.

This is slower than a naive full-sample screen, but it is much closer to a realistic trader workflow.

## ML extension

The project now adds an ML filter on top of the original threshold-based strategy.

- The baseline signal is still generated from cointegration and z-score rules.
- For each entered trade, the strategy records features such as z-score, recent spread volatility, pair correlation, sector match, rolling beta to SPY, and recent stock returns.
- A chronological split is used: the first 70% of completed trades train the model and the last 30% form the held-out evaluation window.
- The filtered backtest trades only when the baseline signal fires and the model predicts a profitable outcome.

The default model is `LogisticRegression`, and `RandomForest` is also supported through configuration.

## Requirements

- Python 3.12
- Internet access for the first data download
- A public market data source through `yfinance`
- Backtrader
- scikit-learn
- pytest

## Setup

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install -e .
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install -e .
```

The editable install is important because this repository uses a `src/` layout. Without it, `python -m pairs_trading.cli` will not be importable from a fresh environment.

## Recommended first run

Use a moderate ticker limit first. Full S&P 500 pairwise screening is expensive, and extremely small universes may not generate enough completed trades for the ML train/test split.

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

The `run` command now does two things when enough labeled trades exist:

- Runs the original rolling pairs strategy.
- Trains the ML filter and reruns the held-out test window with the filter enabled.

If there are too few completed trades for a time-based split, the baseline backtest still runs and the ML stage is skipped with a log warning.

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

Run tests:

```bash
python -m pytest
```

## Output folders

The project uses `pathlib.Path` and relative project folders. It does not expose or hard-code your real local directory.

```text
data/raw/          cached raw OHLCV files
data/processed/    cleaned OHLCV files and close-price matrix
outputs/screens/   quarterly selected pairs
outputs/results/   baseline trades, ML trade dataset, predictions, equity curves, metrics
outputs/plots/     baseline and ML comparison plots
outputs/report/    markdown report summarizing baseline and ML runs
logs/              run logs
```

These folders are created automatically.

Typical result files now include:

- `outputs/results/trade_dataset.csv`
- `outputs/results/ml_predictions.csv`
- `outputs/results/comparison_metrics.csv`
- `outputs/results/ml_filtered_combined_metrics.csv`
- `outputs/plots/equity_curve_comparison.png`
- `outputs/plots/trade_pnl_distribution.png`
- `outputs/plots/prediction_accuracy.png`

## Main configuration

Edit `configs/default.yaml` if needed:

```yaml
portfolio:
    initial_cash: 100000
    commission: 0.001

screening:
    screening_lookback_days: 756
    top_n_pairs: 5
    rebalance_frequency: QE

strategy:
    trade_lookback_days: 60
    entry_z: 2.0
    exit_z: 0.0
    stop_z: 4.0

ml:
    enabled: true
    market_ticker: SPY
    model_type: logistic_regression
    train_fraction: 0.70
    probability_threshold: 0.50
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
│       ├── ml/
│       │   ├── __init__.py
│       │   └── pipeline.py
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
4. `outputs/results/comparison_metrics.csv`.
5. `outputs/results/trade_dataset.csv`.
6. `outputs/screens/rolling_selected_pairs.csv`.
7. Plots from `outputs/plots/`.

## Warning

This is educational backtesting code, not financial advice. Public Yahoo data can have symbol changes, missing values, survivorship bias, split/dividend adjustment issues, and API instability. For production trading research, use survivorship-bias-free data from a professional vendor.
