"""Cointegration and spread estimation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint
from tqdm import tqdm


@dataclass(frozen=True)
class PairStats:
    ticker_a: str
    ticker_b: str
    pvalue: float
    test_stat: float
    hedge_ratio: float
    intercept: float
    spread_mean: float
    spread_std: float
    n_obs: int


def estimate_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """Estimate y = intercept + beta*x using OLS on historical data."""
    aligned = pd.concat([y, x], axis=1).dropna()
    yv = aligned.iloc[:, 0]
    xv = sm.add_constant(aligned.iloc[:, 1])
    model = sm.OLS(yv, xv).fit()
    intercept = float(model.params.iloc[0])
    beta = float(model.params.iloc[1])
    return beta, intercept


def compute_spread(y: pd.Series, x: pd.Series, hedge_ratio: float, intercept: float) -> pd.Series:
    """Spread = y - intercept - hedge_ratio*x."""
    return y - intercept - hedge_ratio * x


def test_pair(
    close_window: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    min_obs: int,
) -> PairStats | None:
    """Run Engle-Granger test and estimate spread parameters on one historical window."""
    pair = close_window[[ticker_a, ticker_b]].dropna()
    if len(pair) < min_obs:
        return None

    y = np.log(pair[ticker_a])
    x = np.log(pair[ticker_b])

    try:
        test_stat, pvalue, _ = coint(y, x, trend="c", autolag="aic")
        hedge_ratio, intercept = estimate_hedge_ratio(y, x)
        spread = compute_spread(y, x, hedge_ratio, intercept)
        spread_std = float(spread.std(ddof=1))
        if not np.isfinite(pvalue) or spread_std <= 0:
            return None
    except Exception:
        return None

    return PairStats(
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        pvalue=float(pvalue),
        test_stat=float(test_stat),
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        spread_mean=float(spread.mean()),
        spread_std=spread_std,
        n_obs=int(len(pair)),
    )


def screen_cointegrated_pairs(
    close_window: pd.DataFrame,
    top_n: int,
    min_obs: int,
    max_pairs_to_test: int | None = None,
) -> pd.DataFrame:
    """Screen all pairs in a historical window and return top pairs by p-value."""
    tickers = close_window.columns.tolist()
    pairs = list(combinations(tickers, 2))
    if max_pairs_to_test is not None:
        pairs = pairs[:max_pairs_to_test]

    rows: list[dict[str, object]] = []
    for a, b in tqdm(pairs, desc="Cointegration tests", leave=False):
        stats = test_pair(close_window, a, b, min_obs=min_obs)
        if stats is None:
            continue
        rows.append(stats.__dict__)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows).sort_values(["pvalue", "test_stat"], ascending=[True, True])
    return result.head(top_n).reset_index(drop=True)
