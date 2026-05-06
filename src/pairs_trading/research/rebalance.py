"""Rolling quarterly pair selection without time-series leakage."""

from __future__ import annotations

import pandas as pd

from pairs_trading.paths import SCREEN_DIR, ensure_directories
from pairs_trading.research.cointegration import screen_cointegrated_pairs


def quarterly_rebalance_dates(index: pd.DatetimeIndex, frequency: str = "QE") -> list[pd.Timestamp]:
    """Create quarter-end rebalance dates that exist inside the data range."""
    dates = pd.Series(index=index, data=index)
    quarter_ends = dates.resample(frequency).last().dropna()
    return [pd.Timestamp(d) for d in quarter_ends.values]


def build_rolling_pair_schedule(
    close_matrix: pd.DataFrame,
    screening_lookback_days: int,
    top_n_pairs: int,
    min_obs: int,
    rebalance_frequency: str = "QE",
    max_pairs_to_test: int | None = None,
) -> pd.DataFrame:
    """For each quarter, select pairs using only data before that rebalance date."""
    ensure_directories()
    schedules: list[pd.DataFrame] = []
    dates = quarterly_rebalance_dates(close_matrix.index, rebalance_frequency)

    for i, rebalance_date in enumerate(dates[:-1]):
        trade_start = rebalance_date
        trade_end = dates[i + 1]

        train = close_matrix.loc[close_matrix.index < rebalance_date].tail(screening_lookback_days)
        if len(train) < min_obs:
            continue

        selected = screen_cointegrated_pairs(
            train,
            top_n=top_n_pairs,
            min_obs=min_obs,
            max_pairs_to_test=max_pairs_to_test,
        )
        if selected.empty:
            continue

        selected.insert(0, "rebalance_date", trade_start)
        selected["trade_start"] = trade_start
        selected["trade_end"] = trade_end
        selected["rank"] = range(1, len(selected) + 1)
        schedules.append(selected)

    if not schedules:
        return pd.DataFrame()

    schedule = pd.concat(schedules, ignore_index=True)
    schedule.to_csv(SCREEN_DIR / "rolling_selected_pairs.csv", index=False)
    return schedule
