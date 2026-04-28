# Pairs Trading Backtest Report

## 1. Methodology

This project implements a rolling quarterly cointegration pairs-trading workflow.

At each rebalance date, the system uses only historical prices before that date. It screens candidate pairs with an Engle-Granger cointegration test, estimates a hedge ratio using OLS, selects the top pairs by p-value, and trades those pairs only in the next forward quarter.

This avoids the incorrect approach of selecting pairs once using the full sample and then pretending those pairs were known in earlier years.

## 2. Data

Data is downloaded from Yahoo Finance through yfinance and cached locally. OHLCV files are cleaned, aligned, forward-filled after each ticker begins trading, and filtered by missing-value ratio.

Limitation: using current S&P 500 constituents can introduce survivorship bias. A production-grade study should use point-in-time constituents.

## 3. Strategy

For each selected pair:

- Spread = log(A) - intercept - hedge_ratio * log(B)
- If spread z-score > +2: short A and long B
- If spread z-score < -2: long A and short B
- Exit when spread reverts to the rolling mean
- Position sizes are designed to be approximately dollar-neutral

Rolling z-score statistics are based on prior observations only.

## 4. Results

|   total_return |        cagr |   annualized_sharpe |   max_drawdown |   signal_exit_rate_proxy |   n_days |
|---------------:|------------:|--------------------:|---------------:|-------------------------:|---------:|
|    7.58407e-05 | 1.31904e-05 |           0.0191735 |    -0.00145982 |                0.0357143 |     1446 |

## 5. Selected Pair Samples

| rebalance_date      | trade_start         | trade_end           |   rank | ticker_a   | ticker_b   |      pvalue |   hedge_ratio |
|:--------------------|:--------------------|:--------------------|-------:|:-----------|:-----------|------------:|--------------:|
| 2020-03-31 00:00:00 | 2020-03-31 00:00:00 | 2020-06-30 00:00:00 |      1 | CAT        | GS         | 8.29724e-05 |     0.627846  |
| 2020-03-31 00:00:00 | 2020-03-31 00:00:00 | 2020-06-30 00:00:00 |      2 | CAT        | GE         | 0.000434901 |     0.353745  |
| 2020-03-31 00:00:00 | 2020-03-31 00:00:00 | 2020-06-30 00:00:00 |      3 | CAT        | MS         | 0.000853751 |     0.690419  |
| 2020-03-31 00:00:00 | 2020-03-31 00:00:00 | 2020-06-30 00:00:00 |      4 | LIN        | MA         | 0.0011514   |     0.604485  |
| 2020-03-31 00:00:00 | 2020-03-31 00:00:00 | 2020-06-30 00:00:00 |      5 | ORCL       | PEP        | 0.00180787  |     0.559095  |
| 2020-06-30 00:00:00 | 2020-06-30 00:00:00 | 2020-09-30 00:00:00 |      1 | CAT        | GE         | 0.000197293 |     0.320385  |
| 2020-06-30 00:00:00 | 2020-06-30 00:00:00 | 2020-09-30 00:00:00 |      2 | LIN        | MA         | 0.000639043 |     0.60463   |
| 2020-06-30 00:00:00 | 2020-06-30 00:00:00 | 2020-09-30 00:00:00 |      3 | ORCL       | PG         | 0.0019303   |     0.330767  |
| 2020-06-30 00:00:00 | 2020-06-30 00:00:00 | 2020-09-30 00:00:00 |      4 | CAT        | MSFT       | 0.00194084  |    -0.160052  |
| 2020-06-30 00:00:00 | 2020-06-30 00:00:00 | 2020-09-30 00:00:00 |      5 | CAT        | PG         | 0.00216686  |    -0.181322  |
| 2020-09-30 00:00:00 | 2020-09-30 00:00:00 | 2020-12-31 00:00:00 |      1 | ACN        | QCOM       | 0.000966916 |     0.559746  |
| 2020-09-30 00:00:00 | 2020-09-30 00:00:00 | 2020-12-31 00:00:00 |      2 | AVGO       | ORCL       | 0.00102158  |     1.59003   |
| 2020-09-30 00:00:00 | 2020-09-30 00:00:00 | 2020-12-31 00:00:00 |      3 | ORCL       | PG         | 0.00115525  |     0.343498  |
| 2020-09-30 00:00:00 | 2020-09-30 00:00:00 | 2020-12-31 00:00:00 |      4 | ORCL       | PEP        | 0.00189649  |     0.587793  |
| 2020-09-30 00:00:00 | 2020-09-30 00:00:00 | 2020-12-31 00:00:00 |      5 | JNJ        | MSFT       | 0.00227914  |     0.219615  |
| 2020-12-31 00:00:00 | 2020-12-31 00:00:00 | 2021-03-31 00:00:00 |      1 | QCOM       | SPY        | 0.00020413  |     2.61183   |
| 2020-12-31 00:00:00 | 2020-12-31 00:00:00 | 2021-03-31 00:00:00 |      2 | AVGO       | ORCL       | 0.00049149  |     1.80949   |
| 2020-12-31 00:00:00 | 2020-12-31 00:00:00 | 2021-03-31 00:00:00 |      3 | ACN        | LIN        | 0.00145485  |     0.891161  |
| 2020-12-31 00:00:00 | 2020-12-31 00:00:00 | 2021-03-31 00:00:00 |      4 | IBM        | JNJ        | 0.00202135  |    -0.119766  |
| 2020-12-31 00:00:00 | 2020-12-31 00:00:00 | 2021-03-31 00:00:00 |      5 | ORCL       | PEP        | 0.00229176  |     0.637699  |
| 2021-03-31 00:00:00 | 2021-03-31 00:00:00 | 2021-06-30 00:00:00 |      1 | AVGO       | ORCL       | 0.000401868 |     1.96633   |
| 2021-03-31 00:00:00 | 2021-03-31 00:00:00 | 2021-06-30 00:00:00 |      2 | ACN        | LIN        | 0.00136128  |     0.935217  |
| 2021-03-31 00:00:00 | 2021-03-31 00:00:00 | 2021-06-30 00:00:00 |      3 | MA         | PEP        | 0.00153929  |     1.58421   |
| 2021-03-31 00:00:00 | 2021-03-31 00:00:00 | 2021-06-30 00:00:00 |      4 | QCOM       | SPY        | 0.00172839  |     2.52133   |
| 2021-03-31 00:00:00 | 2021-03-31 00:00:00 | 2021-06-30 00:00:00 |      5 | IBM        | MA         | 0.00271058  |     0.0506444 |
| 2021-06-30 00:00:00 | 2021-06-30 00:00:00 | 2021-09-30 00:00:00 |      1 | HD         | META       | 0.000495882 |     0.794015  |
| 2021-06-30 00:00:00 | 2021-06-30 00:00:00 | 2021-09-30 00:00:00 |      2 | BLK        | GOOGL      | 0.000642568 |     1.02673   |
| 2021-06-30 00:00:00 | 2021-06-30 00:00:00 | 2021-09-30 00:00:00 |      3 | BLK        | GOOG       | 0.000788756 |     0.997841  |
| 2021-06-30 00:00:00 | 2021-06-30 00:00:00 | 2021-09-30 00:00:00 |      4 | LIN        | META       | 0.000914088 |     0.819411  |
| 2021-06-30 00:00:00 | 2021-06-30 00:00:00 | 2021-09-30 00:00:00 |      5 | ACN        | LIN        | 0.00140403  |     0.961997  |

## 6. Interpretation Notes

Discuss:

- Which pairs had stable mean reversion.
- Which pairs broke down.
- Whether pairs came from related sectors.
- Whether earnings, macro shocks, or sector rotation caused structural breaks.
- Whether the hedge ratio stayed stable.

## 7. Generated Files

- `outputs/screens/rolling_selected_pairs.csv`
- `outputs/results/combined_metrics.csv`
- `outputs/results/combined_equity_curve.csv`
- `outputs/plots/combined_equity_curve.png`
- `outputs/plots/combined_drawdown.png`

## 8. References to mention in final write-up

- Engle-Granger cointegration test
- Backtrader Cerebro, data feeds, analyzers, commission
- yfinance data download and caching
