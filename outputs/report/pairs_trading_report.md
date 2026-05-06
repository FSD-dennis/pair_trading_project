# Pairs Trading Backtest Report

This report evaluates a rolling pairs-trading strategy on S&P 500 equities from 2018-01-01 through 2025-12-31 and then adds a machine-learning filter on top of the baseline entry rule. The baseline strategy screens pairs with an Engle-Granger cointegration test, estimates hedge ratios with OLS, and trades the top-ranked pairs in the next quarter. The ML layer is a second-stage filter: it does not replace the spread signal, but decides whether a valid baseline entry is worth taking.

## 1. Why ML May Help Pairs Trading

Pairs trading is a relative-value strategy: instead of predicting market direction, it bets that a temporary spread between related assets will revert. The standard version is simple and appealing. If the spread z-score becomes large enough, enter the trade; when the spread returns toward its mean, exit.

The problem is that identical z-scores can mean very different things in different regimes. A spread may be noisy, trending, structurally broken, or heavily exposed to macro moves even if it still passes a statistical screen. ML may help because it can convert the entry decision from a fixed threshold into a conditional probability estimate. In this project, the model scores only the information available at entry time and acts as a trade-quality filter rather than a price forecaster.

## 2. Feature Design

The feature set was designed to capture why a spread might revert or fail. All features are measured at entry time only, which avoids look-ahead bias.

- `zscore`: distance of the spread from its rolling mean.
- `spread_vol`: recent spread volatility, which helps identify unstable setups.
- `hedge_ratio`: relative loading between the two legs.
- `pair_corr`: short-run co-movement of the assets.
- `sector_match`: crude proxy for economic relatedness.
- `market_beta`: sensitivity of spread returns to SPY.
- `ret_a_10d` and `ret_b_10d`: short-term momentum in each leg.

Together these features move the decision beyond spread distance alone. They add information about stability, co-movement, market regime, and whether the divergence looks more like temporary mispricing or trend continuation.

## 3. Model Choice

The default model is logistic regression, with a random forest available as a configuration option. Logistic regression is the better default here because the dataset is small: the final run produced 24 completed trades, with 18 used for training and 6 held out for testing. A simple classifier with direct probability output is more defensible than a high-variance nonlinear model on a sample this small.

It also fits the actual task. The strategy does not need a precise profit forecast; it only needs to decide whether a trade is more likely than not to be profitable. The pipeline therefore uses constant-value imputation, feature scaling, and logistic regression, then accepts trades only when predicted profit probability is at least 0.50. Training and testing are split chronologically rather than randomly so the evaluation remains out of sample.

## 4. Backtest Results

The backtest uses a rolling quarterly design. At each rebalance, the strategy uses only prior data to test cointegration, estimate hedge ratios, and select the top five pairs. Those pairs are then traded only in the next quarter, which avoids the unrealistic shortcut of choosing pairs once on the full sample.

These numbers show that the baseline strategy found some profitable trades, but not a robust edge across the full sample. Stable and economically intuitive pairs did appear, yet the portfolio as a whole remained nearly flat. That is exactly the setting where an ML filter may add value: not by inventing signals, but by being more selective about which baseline signals deserve capital.

The held-out comparison was more encouraging. The ML filter reduced held-out trades from 6 to 2, raised win rate from 50.0% to 100.0%, and achieved 83.33% prediction accuracy on the out-of-sample trades. The headline return stayed unchanged at the reported precision, so this should be treated as promising evidence rather than definitive proof.

| metric            | value    |
|:------------------|:---------|
| Total return      | 0.0076%  |
| CAGR              | 0.0013%  |
| Annualized Sharpe | 0.0135   |
| Max drawdown      | -0.1946% |
| Completed trades  | 24       |
| Win rate          | 37.5%    |

| strategy                | return   |   Sharpe | max drawdown   |   trades | win rate   |
|:------------------------|:---------|---------:|:---------------|---------:|:-----------|
| original test window    | 0.0076%  |   0.0816 | -0.0488%       |        6 | 50.0%      |
| ml filtered test window | 0.0076%  |   0.0857 | -0.0488%       |        2 | 100.0%     |

![Figure 1. Original vs ML-Filtered Equity Curve](../plots/equity_curve_comparison.png)

*Figure 1. Original vs ML-filtered equity curve in the held-out test window.*

## 5. When ML Helped

The clearest success case for ML was trade rejection. In the held-out window, the classifier correctly filtered out losing trades that the baseline strategy would have taken.

The strongest accepted winner was XLE/XLV 2025 Q2 with PnL 292.20. The most valuable rejection was BRK-B/JPM 2025 Q1, a losing trade with PnL -100.06.

| trade              |   predicted probability | model action   |   realized PnL | interpretation                    |
|:-------------------|------------------------:|:---------------|---------------:|:----------------------------------|
| GOOG/GOOGL 2024 Q3 |                  0.0902 | reject         |         -15.21 | Correctly avoided a losing trade  |
| BLK/WMT 2025 Q1    |                  0.1794 | reject         |         -38.05 | Correctly avoided a losing trade  |
| BRK-B/JPM 2025 Q1  |                  0.3238 | reject         |        -100.06 | Correctly avoided a losing trade  |
| GOOG/GOOGL 2025 Q1 |                  0.0875 | reject         |          44.33 | Missed a profitable trade         |
| XLE/XLV 2025 Q2    |                  0.6193 | accept         |         292.2  | Correctly kept a profitable trade |
| MA/NFLX 2025 Q3    |                  0.8243 | accept         |          37.92 | Correctly kept a profitable trade |

## 6. When ML Failed

The main failure case was a false negative. The model rejected GOOG/GOOGL 2025 Q1 with predicted profit probability 0.0875, yet the trade finished with PnL 44.33. That miss shows the filter can become too conservative when training data are scarce.

There are broader limits as well. A small training sample is not much information for learning robust decision rules in finance, some losses are driven by regime shifts rather than ordinary spread noise, and features such as `sector_match` carried little information in this run because executed trades showed almost no variation on that signal. The result is a filter that improved hit rate but may still over-prune the opportunity set.

![Figure 2. Prediction Accuracy Confusion Matrix](../plots/prediction_accuracy.png)

*Figure 2. Prediction accuracy confusion matrix on the held-out trades.*

## 7. Conclusion

This project shows why ML can be a useful supplement to pairs trading but not a replacement for sound statistical design. The baseline rolling strategy was nearly flat, which supports the idea that a simple z-score rule is not selective enough on its own. The ML layer improved out-of-sample trade quality by avoiding losers and keeping winners, but it also missed at least one profitable trade and was trained on a very small sample. The right conclusion is therefore moderate: ML looks useful as a trade-selection layer, but it needs more data and longer out-of-sample testing before it can be treated as a robust source of edge.
