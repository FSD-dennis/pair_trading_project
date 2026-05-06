"""Performance metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pairs_trading.paths import RESULTS_DIR, ensure_directories


def _result_path(filename: str, output_prefix: str | None = None) -> Path:
    if output_prefix:
        return RESULTS_DIR / f"{output_prefix}_{filename}"
    return RESULTS_DIR / filename


def max_drawdown(equity: pd.Series) -> float:
    """Calculate maximum drawdown as a negative decimal."""
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    return float(dd.min())


def cagr(equity: pd.Series, dates: pd.Series) -> float:
    """Calculate CAGR."""
    if len(equity) < 2:
        return 0.0
    start_value = float(equity.iloc[0])
    end_value = float(equity.iloc[-1])
    years = max((pd.Timestamp(dates.iloc[-1]) - pd.Timestamp(dates.iloc[0])).days / 365.25, 1e-9)
    return float((end_value / start_value) ** (1 / years) - 1)


def annualized_sharpe(daily_returns: pd.Series, risk_free_daily: float = 0.0) -> float:
    """Calculate annualized Sharpe ratio."""
    excess = daily_returns.dropna() - risk_free_daily
    if excess.std(ddof=1) == 0 or excess.empty:
        return 0.0
    return float(np.sqrt(252) * excess.mean() / excess.std(ddof=1))


def combine_equal_weight_equity(pair_equity: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pair-level equity curves into an equal-weight portfolio.

    Each pair-period is normalized to 1.0 and averaged by date.
    """
    if pair_equity.empty:
        return pd.DataFrame()

    df = pair_equity.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["normalized"] = df.groupby("label")["value"].transform(lambda s: s / s.iloc[0])
    combined = df.groupby("date", as_index=False)["normalized"].mean()
    combined = combined.rename(columns={"normalized": "equity"})
    return combined


def summarize_performance(
    combined: pd.DataFrame,
    signals: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    output_prefix: str | None = None,
) -> pd.DataFrame:
    """Create summary metrics."""
    ensure_directories()
    if combined.empty:
        return pd.DataFrame()

    combined = combined.sort_values("date").copy()
    combined["return"] = combined["equity"].pct_change().fillna(0)

    total_return = float(combined["equity"].iloc[-1] / combined["equity"].iloc[0] - 1)
    num_trades = 0
    win_rate = 0.0
    win_rate = 0.0
    if trades is not None and not trades.empty:
        num_trades = int(len(trades))
        win_rate = float(trades["profit_label"].mean()) if "profit_label" in trades else 0.0

    signal_exit_rate_proxy = 0.0
    if not signals.empty:
        exits = signals[signals["signal"].str.startswith("EXIT", na=False)]
        entries = signals[signals["signal"].str.startswith("ENTER", na=False)]
        signal_exit_rate_proxy = float(len(exits) / max(len(entries), 1))
        if num_trades == 0:
            num_trades = int(len(entries))

    metrics = pd.DataFrame(
        [
            {
                "total_return": total_return,
                "cagr": cagr(combined["equity"], combined["date"]),
                "annualized_sharpe": annualized_sharpe(combined["return"]),
                "max_drawdown": max_drawdown(combined["equity"]),
                "signal_exit_rate_proxy": signal_exit_rate_proxy,
                "num_trades": num_trades,
                "win_rate": win_rate,
                "n_days": int(len(combined)),
            }
        ]
    )

    combined.to_csv(_result_path("combined_equity_curve.csv", output_prefix), index=False)
    metrics.to_csv(_result_path("combined_metrics.csv", output_prefix), index=False)
    return metrics
