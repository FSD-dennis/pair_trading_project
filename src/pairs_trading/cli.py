"""Command-line interface for the pairs trading project."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pairs_trading.analysis.metrics import combine_equal_weight_equity, summarize_performance
from pairs_trading.analysis.plots import (
    plot_drawdown,
    plot_equity_curve,
    plot_equity_curve_comparison,
    plot_prediction_accuracy,
    plot_signal_counts,
    plot_trade_pnl_distribution,
)
from pairs_trading.backtest.runner import build_pair_label, run_rolling_backtests
from pairs_trading.config import load_config
from pairs_trading.data.clean import build_clean_data
from pairs_trading.data.download import download_universe
from pairs_trading.data.universe import get_sp500_sector_map, get_sp500_tickers
from pairs_trading.ml.pipeline import train_profit_filter_model
from pairs_trading.paths import PROCESSED_DATA_DIR, RESULTS_DIR, SCREEN_DIR, ensure_directories, safe_display_path
from pairs_trading.report.report import generate_report
from pairs_trading.research.rebalance import build_rolling_pair_schedule
from pairs_trading.utils.logging import setup_logging
from pairs_trading.utils.seed import set_global_seed


def _labels_for_schedule(schedule: pd.DataFrame) -> set[str]:
    labels = set()
    for _, row in schedule.iterrows():
        labels.add(
            build_pair_label(
                ticker_a=str(row["ticker_a"]),
                ticker_b=str(row["ticker_b"]),
                start=pd.Timestamp(row["trade_start"]),
                end=pd.Timestamp(row["trade_end"]),
            )
        )
    return labels


def _subset_by_labels(df: pd.DataFrame, labels: set[str]) -> pd.DataFrame:
    if df.empty or "label" not in df.columns:
        return df.copy()
    return df[df["label"].isin(labels)].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rolling cointegration pairs trading backtest")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ["download", "screen", "run"]:
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=None)
        p.add_argument("--start", type=str, default=None)
        p.add_argument("--end", type=str, default=None)
        p.add_argument("--ticker-limit", type=int, default=None)
        p.add_argument("--force-download", action="store_true")
        p.add_argument("--max-pairs-to-test", type=int, default=None)

    return parser.parse_args()


def prepare_data(args: argparse.Namespace, cfg) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[str]]:
    tickers = get_sp500_tickers(limit=args.ticker_limit)
    start = args.start or cfg.data["start"]
    end = args.end or cfg.data["end"]

    successful = download_universe(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=bool(cfg.data["auto_adjust"]),
        force=bool(args.force_download),
    )

    cleaned, close_matrix = build_clean_data(
        successful,
        min_non_missing_ratio=float(cfg.data["min_non_missing_ratio"]),
    )
    return cleaned, close_matrix, successful


def main() -> None:
    ensure_directories()
    logger = setup_logging()
    args = parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.seed)

    logger.info("Command: %s", args.command)

    if args.command == "download":
        _, close_matrix, successful = prepare_data(args, cfg)
        logger.info("Downloaded/loaded %d tickers", len(successful))
        logger.info("Close matrix saved to %s", safe_display_path(PROCESSED_DATA_DIR / "close_matrix.csv"))
        logger.info("Close matrix shape: %s", close_matrix.shape)
        return

    cleaned, close_matrix, successful = prepare_data(args, cfg)
    logger.info("Prepared %d tickers after cleaning", len(cleaned))

    max_pairs_to_test = args.max_pairs_to_test
    if max_pairs_to_test is None:
        max_pairs_to_test = cfg.screening.get("max_pairs_to_test")

    schedule = build_rolling_pair_schedule(
        close_matrix=close_matrix,
        screening_lookback_days=int(cfg.screening["screening_lookback_days"]),
        top_n_pairs=int(cfg.screening["top_n_pairs"]),
        min_obs=int(cfg.screening["min_obs"]),
        rebalance_frequency=str(cfg.screening["rebalance_frequency"]),
        max_pairs_to_test=max_pairs_to_test,
    )
    logger.info("Rolling schedule rows: %d", len(schedule))
    logger.info("Schedule saved to %s", safe_display_path(SCREEN_DIR / "rolling_selected_pairs.csv"))

    if args.command == "screen":
        return

    sector_map = get_sp500_sector_map()
    market_ticker = str(cfg.ml.get("market_ticker", "SPY"))

    equity, signals, trades = run_rolling_backtests(
        cleaned_data=cleaned,
        schedule=schedule,
        initial_cash=float(cfg.portfolio["initial_cash"]),
        commission=float(cfg.portfolio["commission"]),
        allocation_per_pair=float(cfg.portfolio["allocation_per_pair"]),
        lookback=int(cfg.strategy["trade_lookback_days"]),
        entry_z=float(cfg.strategy["entry_z"]),
        exit_z=float(cfg.strategy["exit_z"]),
        stop_z=float(cfg.strategy["stop_z"]),
        sector_map=sector_map,
        market_ticker=market_ticker,
    )

    combined = combine_equal_weight_equity(equity)
    metrics = summarize_performance(combined, signals, trades=trades)
    plot_equity_curve(combined)
    plot_drawdown(combined)
    plot_signal_counts(signals)

    comparison = pd.DataFrame()
    predictions = pd.DataFrame()
    probability_threshold = float(cfg.ml.get("probability_threshold", 0.5))
    if bool(cfg.ml.get("enabled", True)):
        trades.to_csv(RESULTS_DIR / "trade_dataset.csv", index=False)
        training = train_profit_filter_model(
            trades=trades,
            model_type=str(cfg.ml.get("model_type", "logistic_regression")),
            train_fraction=float(cfg.ml.get("train_fraction", 0.7)),
            random_state=cfg.seed,
            probability_threshold=probability_threshold,
        )

        if training is not None:
            predictions = training.predictions.copy()
            predictions.to_csv(RESULTS_DIR / "ml_predictions.csv", index=False)

            schedule_test = schedule.loc[pd.to_datetime(schedule["trade_start"]) >= training.test_period_start].copy()
            test_labels = _labels_for_schedule(schedule_test)

            original_test_equity = _subset_by_labels(equity, test_labels)
            original_test_signals = _subset_by_labels(signals, test_labels)
            original_test_trades = _subset_by_labels(trades, test_labels)
            original_test_combined = combine_equal_weight_equity(original_test_equity)
            original_test_metrics = summarize_performance(
                original_test_combined,
                original_test_signals,
                trades=original_test_trades,
                output_prefix="original_test",
            )

            filtered_equity, filtered_signals, filtered_trades = run_rolling_backtests(
                cleaned_data=cleaned,
                schedule=schedule_test,
                initial_cash=float(cfg.portfolio["initial_cash"]),
                commission=float(cfg.portfolio["commission"]),
                allocation_per_pair=float(cfg.portfolio["allocation_per_pair"]),
                lookback=int(cfg.strategy["trade_lookback_days"]),
                entry_z=float(cfg.strategy["entry_z"]),
                exit_z=float(cfg.strategy["exit_z"]),
                stop_z=float(cfg.strategy["stop_z"]),
                sector_map=sector_map,
                market_ticker=market_ticker,
                ml_model=training.model,
                ml_feature_columns=training.feature_columns,
                ml_probability_threshold=probability_threshold,
                use_ml_filter=True,
                output_prefix="ml_filtered",
            )
            filtered_combined = combine_equal_weight_equity(filtered_equity)
            filtered_metrics = summarize_performance(
                filtered_combined,
                filtered_signals,
                trades=filtered_trades,
                output_prefix="ml_filtered",
            )

            plot_equity_curve(
                filtered_combined,
                output_name="ml_filtered_equity_curve.png",
                title="ML-Filtered Equity Curve",
            )
            plot_drawdown(
                filtered_combined,
                output_name="ml_filtered_drawdown.png",
                title="ML-Filtered Drawdown",
            )
            plot_signal_counts(
                filtered_signals,
                output_name="ml_filtered_signal_counts.png",
                title="ML-Filtered Signal Counts",
            )
            plot_equity_curve_comparison(original_test_combined, filtered_combined)
            plot_trade_pnl_distribution(original_test_trades, filtered_trades)
            plot_prediction_accuracy(predictions)

            comparison = pd.concat(
                [
                    original_test_metrics.assign(strategy="original_test_window"),
                    filtered_metrics.assign(strategy="ml_filtered_test_window"),
                ],
                ignore_index=True,
            )
            comparison = comparison[["strategy", *[col for col in comparison.columns if col != "strategy"]]]
            comparison.to_csv(RESULTS_DIR / "comparison_metrics.csv", index=False)
            logger.info("ML comparison metrics:\n%s", comparison.to_string(index=False))
        else:
            logger.warning("Skipping ML filter because there were not enough labeled trades to train/test split.")

    generate_report(schedule, metrics, comparison_metrics=comparison, predictions=predictions)

    logger.info("Backtest complete.")
    logger.info("Metrics:\n%s", metrics.to_string(index=False) if not metrics.empty else "No metrics")


if __name__ == "__main__":
    main()
