"""Backtest execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import backtrader as bt
import pandas as pd

from pairs_trading.backtest.strategy import PairTradingStrategy
from pairs_trading.paths import RESULTS_DIR, ensure_directories


@dataclass(frozen=True)
class PairRunResult:
    equity: pd.DataFrame
    signals: pd.DataFrame
    trades: pd.DataFrame
    metrics_raw: dict[str, object]
    label: str


def build_pair_label(ticker_a: str, ticker_b: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Create a stable label for a pair-period run."""
    return f"{ticker_a}_{ticker_b}_{start.date()}_{end.date()}"


def _result_path(filename: str, output_prefix: str | None = None) -> Path:
    if output_prefix:
        return RESULTS_DIR / f"{output_prefix}_{filename}"
    return RESULTS_DIR / filename


def _to_bt_feed(df: pd.DataFrame, fromdate: pd.Timestamp, todate: pd.Timestamp) -> bt.feeds.PandasData | None:
    """Convert cleaned OHLCV frame to Backtrader feed."""
    segment = df.loc[(df.index >= fromdate) & (df.index <= todate)].copy()
    if segment.empty:
        return None
    return bt.feeds.PandasData(
        dataname=segment,
        datetime=None,
        open="Open",
        high="High",
        low="Low",
        close="Close",
        volume="Volume",
        openinterest=None,
    )


class ValueRecorder(bt.Analyzer):
    """Record broker value each bar."""

    def start(self) -> None:
        self.rows = []

    def next(self) -> None:
        self.rows.append(
            {
                "date": self.strategy.datas[0].datetime.date(0).isoformat(),
                "value": float(self.strategy.broker.getvalue()),
            }
        )

    def get_analysis(self) -> list[dict[str, object]]:
        return self.rows


def run_pair_period(
    cleaned_data: dict[str, pd.DataFrame],
    row: pd.Series,
    initial_cash: float,
    commission: float,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    allocation: float,
    market_ticker: str = "SPY",
    sector_match: int = 0,
    ml_model: object | None = None,
    ml_feature_columns: tuple[str, ...] = (),
    ml_probability_threshold: float = 0.5,
    use_ml_filter: bool = False,
) -> PairRunResult | None:
    """Run one selected pair over one forward quarter."""
    ticker_a = str(row["ticker_a"])
    ticker_b = str(row["ticker_b"])
    start = pd.Timestamp(row["trade_start"])
    end = pd.Timestamp(row["trade_end"])

    if ticker_a not in cleaned_data or ticker_b not in cleaned_data:
        return None

    feed_a = _to_bt_feed(cleaned_data[ticker_a], start, end)
    feed_b = _to_bt_feed(cleaned_data[ticker_b], start, end)
    if feed_a is None or feed_b is None:
        return None

    label = build_pair_label(ticker_a, ticker_b, start, end)

    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(float(initial_cash))
    cerebro.broker.setcommission(commission=float(commission))

    cerebro.adddata(feed_a, name=ticker_a)
    cerebro.adddata(feed_b, name=ticker_b)

    if market_ticker in cleaned_data and market_ticker not in {ticker_a, ticker_b}:
        market_feed = _to_bt_feed(cleaned_data[market_ticker], start, end)
        if market_feed is not None:
            cerebro.adddata(market_feed, name=market_ticker)

    cerebro.addstrategy(
        PairTradingStrategy,
        ticker_a=ticker_a,
        ticker_b=ticker_b,
        trade_start=start.date().isoformat(),
        trade_end=end.date().isoformat(),
        hedge_ratio=float(row["hedge_ratio"]),
        intercept=float(row["intercept"]),
        lookback=int(lookback),
        entry_z=float(entry_z),
        exit_z=float(exit_z),
        stop_z=float(stop_z),
        allocation=float(allocation),
        market_ticker=market_ticker,
        sector_match=int(sector_match),
        ml_model=ml_model,
        ml_feature_columns=tuple(ml_feature_columns),
        ml_probability_threshold=float(ml_probability_threshold),
        use_ml_filter=bool(use_ml_filter),
    )

    cerebro.addanalyzer(ValueRecorder, _name="values")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")

    results = cerebro.run()
    strat = results[0]

    equity = pd.DataFrame(strat.analyzers.values.get_analysis())
    if not equity.empty:
        equity["date"] = pd.to_datetime(equity["date"])
        equity["label"] = label

    signals = pd.DataFrame(strat.trade_rows)
    trades = pd.DataFrame(strat.completed_trades)
    if not trades.empty:
        trades["label"] = label

    return PairRunResult(
        equity=equity,
        signals=signals,
        trades=trades,
        metrics_raw={
            "returns": strat.analyzers.returns.get_analysis(),
            "sharpe": strat.analyzers.sharpe.get_analysis(),
            "drawdown": strat.analyzers.drawdown.get_analysis(),
            "trades": strat.analyzers.trades.get_analysis(),
        },
        label=label,
    )


def run_rolling_backtests(
    cleaned_data: dict[str, pd.DataFrame],
    schedule: pd.DataFrame,
    initial_cash: float,
    commission: float,
    allocation_per_pair: float,
    lookback: int,
    entry_z: float,
    exit_z: float,
    stop_z: float,
    sector_map: dict[str, str] | None = None,
    market_ticker: str = "SPY",
    ml_model: object | None = None,
    ml_feature_columns: tuple[str, ...] = (),
    ml_probability_threshold: float = 0.5,
    use_ml_filter: bool = False,
    output_prefix: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all selected pair-period backtests and save raw outputs."""
    ensure_directories()
    equity_rows = []
    signal_rows = []
    trade_rows = []

    for _, row in schedule.iterrows():
        ticker_a = str(row["ticker_a"])
        ticker_b = str(row["ticker_b"])
        sector_a = sector_map.get(ticker_a, "") if sector_map else ""
        sector_b = sector_map.get(ticker_b, "") if sector_map else ""
        sector_match = int(bool(sector_a) and sector_a == sector_b)

        result = run_pair_period(
            cleaned_data=cleaned_data,
            row=row,
            initial_cash=initial_cash,
            commission=commission,
            lookback=lookback,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            allocation=allocation_per_pair,
            market_ticker=market_ticker,
            sector_match=sector_match,
            ml_model=ml_model,
            ml_feature_columns=ml_feature_columns,
            ml_probability_threshold=ml_probability_threshold,
            use_ml_filter=use_ml_filter,
        )
        if result is None:
            continue

        if not result.equity.empty:
            equity_rows.append(result.equity)
        if not result.signals.empty:
            result.signals["label"] = result.label
            signal_rows.append(result.signals)
        if not result.trades.empty:
            trade_rows.append(result.trades)

    equity = pd.concat(equity_rows, ignore_index=True) if equity_rows else pd.DataFrame()
    signals = pd.concat(signal_rows, ignore_index=True) if signal_rows else pd.DataFrame()
    trades = pd.concat(trade_rows, ignore_index=True) if trade_rows else pd.DataFrame()

    equity.to_csv(_result_path("pair_equity_curves.csv", output_prefix), index=False)
    signals.to_csv(_result_path("signals.csv", output_prefix), index=False)
    trades.to_csv(_result_path("trades.csv", output_prefix), index=False)

    return equity, signals, trades
